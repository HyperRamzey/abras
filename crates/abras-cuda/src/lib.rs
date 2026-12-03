//! Optional zero-FMA CUDA / Multi-Architecture Tensor Core GPU backend and real
//! `nvcc --fmad=false` + `cuobjdump --dump-sass` hardware SASS auditor for ABRAS.
//!
//! - Uses `cudarc` with dynamic loading (`libcuda.so.1` loaded at runtime via `dlopen`) so binaries
//!   built with `--features cuda` still run cleanly on CPU-only machines and fall back gracefully.
//! - Embeds and loads ALL 22 real CUDA C++ kernels into [`AbrasCudaRuntime`]:
//!   1. `fdtd_3d.cu` — zero-FMA 3D SRL FDTD acoustic wave solver (`f64`),
//!   2. `raytrace_hoa.cu` — zero-FMA deterministic PCG32 stochastic ray tracer (`f64`),
//!   3. `stockham_fft_f64.cu` — zero-FMA Stockham radix-2 complex FFT (`f64`),
//!   4. `fft_dit_f64.cu` — zero-FMA CPU-order radix-2 DIT complex FFT (`f64`),
//!      bit-identical to `abras_core::fft::FftPlan` and backing its GPU plan,
//!   5. `goldilocks_ntt.cu` — exact 64-bit Goldilocks prime NTT convolution (pure integer, 0 ULP),
//!   6. `bem_matvec.cu` — zero-FMA complex Helmholtz BEM matvec (`f64`),
//!   7. `ozaki2_blackwell_mma.cu` — full 4-stage device-side Ozaki-II CRT FP64-on-Tensor-Core
//!      pipeline supporting:
//!      - Blackwell (`sm_120a`): NVFP4 E2M1 Base-13 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` → `u128` CRT → `f64`,
//!      - Hopper/Ada (`sm_90`/`sm_89`): FP8 E4M3 Base-16 `mma.m16n8k32.f32.e4m3` → `u128` CRT → `f64`,
//!      - Ampere (`sm_80`/`sm_86`): INT8 `IMMA.16832` & FP16 `HMMA.16816` → `u128` CRT → `f64`,
//!      - Turing (`sm_75`): INT8 `IMMA.8816` & FP16 `HMMA.1688` → `u128` CRT → `f64`.
//!   8. `ozaki2_optimal_q.cu` — runtime-schedule optimal-Q FP4/FP8/INT8 Ozaki-II MMA,
//!   9. `fdn_bins.cu` — FP64 room-FDN frequency-sampled response (Gauss-Jordan per bin),
//!  10. `nupola_mac.cu` — term-ordered spectral MAC (`f64` complex and exact Goldilocks),
//!  11. `fdn_tail.cu` — bit-exact paraunitary scattering-FDN late-tail recursion,
//!  12. `velvet_noise.cu` — bit-exact velvet noise replaying the CPU PCG64 stream,
//!  13. `fdtd_rlc.cu` — per-voxel constant-admittance and parallel-RLC FDTD boundaries
//!      bit-identical to `FdtdSolver3d::simulate_with_beta_map` / `run_rlc`,
//!  14. `bem_aca.cu` — zero-FMA ACA H-matrix BEM matvec (forward and exact adjoint),
//!      bit-identical to `AcaHMatrix::apply`,
//!  15. `pose_bus.cu` — World-Space NUPOLA late bus: resident folded-filter spectral MAC
//!      over 17 speaker feeds into 128 HOA groups plus the pose-folded MagLS decode,
//!      bit-identical to the `plus.rs` `LateHoaBus` CPU reference.
//!  16. `upmix_pae.cu` — batched per-bin PAE primary/ambient split (`upmix.rs`), both the
//!      quadrature-ambient variant and the He residual split, including the 5-bin
//!      covariance smoothing; parity bounded by the documented `hypot` tolerance,
//!  17. `magls_diffuse.cu` — batched solid-angle-weighted MagLS decoder diffuse power,
//!      bit-identical to `magls::decoder_diffuse_power`,
//!  18. `hoa_rotate.cu` — batched order-7 HOA hop rotation, bit-identical to
//!      `hoa::HoARotation::apply_hop`,
//!  19. `hoa_bed_decode.cu` — order-7 HOA bed decode, bit-identical to
//!      `hoa::HoaBedDecoder::decode_interleaved`.
//!      The remaining three kernels are the mastering true-peak / loudness / limiter
//!      stage scans registered in [`ALL_CUDA_KERNELS`].
//! - Provides real `nvcc --fmad=false` PTX + `cuobjdump --dump-sass` verification over all 23
//!   kernels AND across every GPU architecture the installed `nvcc` accepts (`sm_120a`,
//!   `sm_120`, `sm_100`, `sm_103`, `sm_90`, `sm_89`, `sm_86`, `sm_80`, `sm_75`),
//!   plus a mandatory `--fmad=true` sabotage negative control.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig,
    PushKernelArg, sys,
};
use cudarc::nvrtc::Ptx;

pub mod bem_assemble;
pub mod bem_rhs;
pub mod hoa_bed_decode;
pub mod hoa_bed_encode;
pub mod hoa_encode;
pub mod hoa_sh;
pub mod mastering;
pub mod pae_upmix;
pub mod pan;
pub mod stn;
pub mod tuning;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
/// Unique runtime-instance ids for the per-thread GPU state registry.
static INSTANCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Declare a test-only ablation switch for a validation invariant. The unit tests set
/// `ABRAS_SABOTAGE_*=1` to prove the invariant test discriminates; shipped builds
/// compile the predicate to `false`, so an exported flag can never perturb production.
/// Only an explicit `"1"` / `"true"` enables the ablation, matching the crate-wide rule.
macro_rules! sabotage_switch {
    ($fn_name:ident, $env:literal) => {
        #[cfg(test)]
        #[inline]
        fn $fn_name() -> bool {
            matches!(std::env::var($env).as_deref(), Ok("1") | Ok("true"))
        }
        #[cfg(not(test))]
        #[inline]
        fn $fn_name() -> bool {
            false
        }
    };
}

sabotage_switch!(arch_resolution_sabotage, "ABRAS_SABOTAGE_ARCH_RESOLUTION");
sabotage_switch!(fdtd_geometry_sabotage, "ABRAS_SABOTAGE_FDTD_GEOMETRY");
sabotage_switch!(fdtd_tb_halo_sabotage, "ABRAS_SABOTAGE_FDTD_TB_HALO");
sabotage_switch!(fdtd_force_legacy, "ABRAS_FDTD_FORCE_LEGACY");

/// Runtime opt-in for the temporal-blocked FDTD launch path (`ABRAS_FDTD_TB4=1`).
///
/// This is a performance selector, not an ablation: both paths are bit-identical.
/// The per-step loop stays the default because the Tb=4 kernel redundantly
/// recomputes its halo (2.44x the per-voxel updates of the per-step path) and this
/// GPU runs both kernels at the same ~10 G voxel-updates/s f64 roofline, so the
/// tiled path is a measured 2.4x regression on sm_120 (see
/// `bench_fdtd_temporal_blocking`). Unlike the `ABRAS_SABOTAGE_*` switches this
/// predicate is not test-gated, so a production build can select the tiled path
/// on hardware where the f64 roofline is not the limiter.
#[inline]
fn fdtd_tb4_enabled() -> bool {
    matches!(
        std::env::var("ABRAS_FDTD_TB4").as_deref(),
        Ok("1") | Ok("true")
    )
}

/// Runtime opt-in for the higher-occupancy Tb=2 FDTD variant (`ABRAS_FDTD_TB2=1`).
///
/// Performance selector like [`fdtd_tb4_enabled`], not an ablation: Tb=2 is
/// bit-identical to the per-step path (8x8x8 tile, 12x12x12 halo slab, 27 KiB
/// shared, three blocks per SM). It is the best tiled variant measured on
/// sm_120 (0.70x of the per-step path at 256^3 x 1000 steps) but still loses
/// because it does 1.48x the voxel updates at the same ~9.8 G updates/s; it
/// stays opt-in. See `bench_fdtd_temporal_blocking`.
#[inline]
fn fdtd_tb2_enabled() -> bool {
    matches!(
        std::env::var("ABRAS_FDTD_TB2").as_deref(),
        Ok("1") | Ok("true")
    )
}
sabotage_switch!(
    ntt_twiddle_layout_sabotage,
    "ABRAS_SABOTAGE_NTT_TWIDDLE_LAYOUT"
);
sabotage_switch!(bem_plan_sabotage, "ABRAS_SABOTAGE_BEM_PLAN");
sabotage_switch!(
    bem_plan_disjointness_sabotage,
    "ABRAS_SABOTAGE_BEM_PLAN_DISJOINT"
);
sabotage_switch!(ozaki_schedule_sabotage, "ABRAS_SABOTAGE_OZAKI_SCHEDULE");
sabotage_switch!(
    ozaki2_fused_pack_sabotage,
    "ABRAS_SABOTAGE_OZAKI2_FUSED_PACK"
);
sabotage_switch!(upola_stage_count_sabotage, "ABRAS_SABOTAGE_UPOLA_STAGES");
sabotage_switch!(raytrace_len_sabotage, "ABRAS_SABOTAGE_RAYTRACE_LEN");
sabotage_switch!(ozaki_dims_sabotage, "ABRAS_SABOTAGE_OZAKI_DIMS");
sabotage_switch!(audit_coverage_sabotage, "ABRAS_SABOTAGE_AUDIT_COVERAGE");
sabotage_switch!(audit_skip_sabotage, "ABRAS_SABOTAGE_AUDIT_SKIP");
sabotage_switch!(mastering_tp_sabotage, "ABRAS_SABOTAGE_MASTERING_TP");
sabotage_switch!(
    mastering_loudness_sabotage,
    "ABRAS_SABOTAGE_MASTERING_LOUDNESS"
);
sabotage_switch!(
    mastering_limiter_sabotage,
    "ABRAS_SABOTAGE_MASTERING_LIMITER"
);
sabotage_switch!(gmres_mgs_slot_sabotage, "ABRAS_SABOTAGE_GMRES_MGS_SLOT");
sabotage_switch!(
    gmres_per_row_offset_sabotage,
    "ABRAS_SABOTAGE_GMRES_PER_ROW_OFFSET"
);
sabotage_switch!(gmres_residual_sabotage, "ABRAS_SABOTAGE_GMRES_RESIDUAL");
sabotage_switch!(
    gmres_update_term_sabotage,
    "ABRAS_SABOTAGE_GMRES_UPDATE_TERM"
);

/// Embedded zero-FMA 3D SRL FDTD acoustic wave kernel (`fdtd_3d.cu`).
pub const KERNEL_FDTD_3D_CU: &str = include_str!("../kernels/fdtd_3d.cu");
/// Embedded zero-FMA FDTD boundary kernels (`fdtd_rlc.cu`): per-voxel
/// constant-admittance map and parallel-RLC material solve.
pub const KERNEL_FDTD_RLC_CU: &str = include_str!("../kernels/fdtd_rlc.cu");
/// Embedded zero-FMA stochastic ray-tracing HOA kernel (`raytrace_hoa.cu`).
pub const KERNEL_RAYTRACE_HOA_CU: &str = include_str!("../kernels/raytrace_hoa.cu");
/// Embedded zero-FMA FP64 Stockham FFT kernel (`stockham_fft_f64.cu`).
pub const KERNEL_STOCKHAM_FFT_CU: &str = include_str!("../kernels/stockham_fft_f64.cu");
/// Embedded zero-FMA FP64 radix-2 DIT FFT kernels (`fft_dit_f64.cu`), in the exact
/// bit-reversal + ascending-stage order of `abras_core::fft::FftPlan`.
pub const KERNEL_FFT_DIT_CU: &str = include_str!("../kernels/fft_dit_f64.cu");
/// Embedded exact 64-bit Goldilocks prime NTT kernel (`goldilocks_ntt.cu`).
pub const KERNEL_GOLDILOCKS_NTT_CU: &str = include_str!("../kernels/goldilocks_ntt.cu");
/// Embedded zero-FMA Helmholtz BEM complex matvec kernel (`bem_matvec.cu`).
pub const KERNEL_BEM_MATVEC_CU: &str = include_str!("../kernels/bem_matvec.cu");
/// Embedded dense BEM double-layer assembly kernel (`bem_assemble.cu`), W2-E: one thread
/// per `n x n` entry, ordered-op f64 arithmetic and a self-contained Cody-Waite +
/// fdlibm `sin`/`cos` (no libdevice `sin`/`cos`/`sincos`, no `MUFU.SIN`/`MUFU.COS`).
pub const KERNEL_BEM_ASSEMBLE_CU: &str = include_str!("../kernels/bem_assemble.cu");
/// Embedded zero-FMA ACA H-matrix BEM kernels (`bem_aca.cu`): per-block ACA factor
/// application and the forward/exact-adjoint accumulation, bit-identical to
/// `AcaHMatrix::apply`.
pub const KERNEL_BEM_ACA_CU: &str = include_str!("../kernels/bem_aca.cu");
/// Embedded zero-FMA Multi-Arch Ozaki-II CRT Tensor Core kernel (`ozaki2_blackwell_mma.cu`).
pub const KERNEL_OZAKI2_MMA_CU: &str = include_str!("../kernels/ozaki2_blackwell_mma.cu");
/// Embedded optimal-Q Ozaki-II INT8 pipeline (`ozaki2_optimal_q.cu`, arXiv:2609.37693).
pub const KERNEL_OZAKI2_OPTQ_CU: &str = include_str!("../kernels/ozaki2_optimal_q.cu");
/// Embedded FP64 room-FDN frequency-sampled response kernel (`fdn_bins.cu`), the GPU
/// copy of `room::fdn::{diff,gfdn}`.
pub const KERNEL_FDN_BINS_CU: &str = include_str!("../kernels/fdn_bins.cu");
/// Embedded term-ordered spectral MAC kernel (`nupola_mac.cu`): the `f64` and
/// Goldilocks accumulation stage of the Gardner non-uniform partitioned engine.
pub const KERNEL_NUPOLA_MAC_CU: &str = include_str!("../kernels/nupola_mac.cu");
/// Embedded World-Space NUPOLA late-bus kernels (`pose_bus.cu`): resident folded-filter
/// spectral MAC plus the pose-folded MagLS decode.
pub const KERNEL_POSE_BUS_CU: &str = include_str!("../kernels/pose_bus.cu");
/// Embedded paraunitary scattering-FDN late-tail recursion (`fdn_tail.cu`), the GPU
/// copy of `room::ScatteringFdn::synthesize_stereo_tail`.
pub const KERNEL_FDN_TAIL_CU: &str = include_str!("../kernels/fdn_tail.cu");
/// Embedded velvet-noise generator (`velvet_noise.cu`), the GPU copy of
/// `room::generate_velvet_noise` replaying the exact CPU PCG64 stream.
pub const KERNEL_VELVET_NOISE_CU: &str = include_str!("../kernels/velvet_noise.cu");
/// Embedded batched per-bin PAE decomposition (`upmix_pae.cu`), the GPU copy of
/// `upmix::pae_decompose_bin` / `pae_decompose_bin_exact` including the 5-bin
/// triangular covariance smoothing of `Upmixer::smoothed_cov`.
pub const KERNEL_UPMIX_PAE_CU: &str = include_str!("../kernels/upmix_pae.cu");
/// Embedded batched MagLS decoder diffuse-field power (`magls_diffuse.cu`), the
/// GPU copy of `magls::decoder_diffuse_power`.
pub const KERNEL_MAGLS_DIFFUSE_CU: &str = include_str!("../kernels/magls_diffuse.cu");
/// Embedded batched order-7 HOA rotation (`hoa_rotate.cu`), the GPU copy of
/// `hoa::HoARotation::apply_hop` / `apply`.
pub const KERNEL_HOA_ROTATE_CU: &str = include_str!("../kernels/hoa_rotate.cu");
/// Embedded order-7 HOA bed decode (`hoa_bed_decode.cu`), the GPU copy of
/// `hoa::HoaBedDecoder::decode_interleaved`: one thread per (feed, frame), the
/// CPU's ascending-ACN dot product with its exact-zero-weight skip.
pub const KERNEL_HOA_BED_DECODE_CU: &str = include_str!("../kernels/hoa_bed_decode.cu");
/// Embedded polyphase true-peak detector (`mastering_tp.cu`), the GPU copy of
/// `tp::Stage::push` + `tp::Detector::push`: interpolation grid and the refined,
/// sample-floored per-sample peak.
pub const KERNEL_MASTERING_TP_CU: &str = include_str!("../kernels/mastering_tp.cu");
/// Embedded BS.1770-5 K-weighting + 100 ms hop energy (`mastering_loudness.cu`),
/// the signal-processing half of `loudness::LoudnessMeter::push`.
pub const KERNEL_MASTERING_LOUDNESS_CU: &str = include_str!("../kernels/mastering_loudness.cu");
/// Embedded transparent-style look-ahead limiter (`mastering_limiter.cu`), the
/// GPU copy of `limiter::Limiter::step`; the side chain runs through
/// `mastering_tp.cu` first.
pub const KERNEL_MASTERING_LIMITER_CU: &str = include_str!("../kernels/mastering_limiter.cu");

/// Number of pairwise-coprime Ozaki-II CRT moduli (`<= 113`, `log2(∏ m_k) = 124.31 bits`).
pub const OZAKI2_NMOD: usize = 20;

/// User-selectable or architecture-resolved Tensor Core precision for Ozaki-II FP64 GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CudaTensorPrecision {
    /// Automatically pick the highest-throughput precision supported by the active GPU arch:
    /// every arch from `sm_75` through `sm_120a` → `INT8` (single-limb IMMA, faster than
    /// the 2-limb NVFP4/FP8 paths). NVFP4 is never selected automatically: the
    /// `mma.sync … kind::mxf4nvf4` path used here exists only on `sm_120a` (consumer Blackwell),
    /// while B200/B300 (`sm_100a`/`sm_103a`) would need a separate `tcgen05` FP4 kernel.
    #[default]
    Auto,
    /// Blackwell (`sm_120a`) NVFP4 E2M1 Base-13 2-limb (`OMMA.SF.16864` with UE4M3=2.0 → FP32 → `u128` CRT → FP64).
    Nvfp4E2m1,
    /// Ada/Hopper/Blackwell (`sm_89+`) FP8 E4M3 Base-16 2-limb (`m16n8k32` → FP32 → `u128` CRT → FP64).
    Fp8E4m3,
    /// Turing..Blackwell (`sm_75+` `IMMA`) INT8 single-limb (`1 MMA/mod` → exact `S32` →
    /// `u128` CRT → FP64; fastest on desktop GPUs).
    Int8,
    /// Turing/Ampere+ (`sm_75+`) IEEE FP16 single-limb (`m16n8k16`/`m16n8k8` → FP32 → `u128` CRT → FP64).
    Fp16,
}

impl CudaTensorPrecision {
    /// Resolve `Auto` (or gracefully downgrade an unsupported manual choice) to the highest-throughput
    /// bit-exact Ozaki-II hardware path for `(major, minor)` and compiled target `arch`.
    ///
    /// **Desktop TOPS analysis (`M = 20` moduli, residues in `[-56, +56]`)**:
    /// - Single-limb `INT8` (`1 MMA/mod`, exact `S32` accum):
    ///   - RTX 5090 (`sm_120a`): `838 TOPS / 1 = 838 eff TOPS` (~41.9 TFLOPS FP64 peak, **2× faster** than 2-limb NVFP4 `1676/4 = 419 eff TOPS`).
    ///   - RTX 4090 (`sm_89`): `661 TOPS / 1 = 661 eff TOPS` (~33.0 TFLOPS FP64 peak, **8× faster** than 2-limb FP8-FP32 `330/4 = 83 eff TOPS`).
    ///   - RTX 3090 (`sm_86`): `284 TOPS / 1 = 284 eff TOPS` (~14.2 TFLOPS FP64 peak, **4× faster** than FP16-FP32).
    ///   - RTX 2080 Ti (`sm_75`): `215 TOPS / 1 = 215 eff TOPS` (~10.8 TFLOPS FP64 peak, **4× faster** than FP16-FP32).
    /// - `Auto` always resolves to `Int8`; NVFP4 is an explicit opt-in on `sm_120a` only.
    /// - Explicit `Nvfp4E2m1` / `Fp8E4m3` / `Fp16` selections are honored where the deployed
    ///   kernel actually has a body: NVFP4 requires `cc == 120` **and** an arch-specific (`'a'`)
    ///   compile target; B200/B300 (`sm_100a`/`sm_103a`) lack that `mma.sync` form and downgrade
    ///   to FP8. This mirrors the `__CUDA_ARCH__ >= 1200` guards in
    ///   `ozaki2_blackwell_mma.cu`, so a selection can never resolve to an empty kernel.
    ///   The guards are evaluated against the *compiled* target as well as the live device:
    ///   `ABRAS_CUDA_ARCH=sm_75` on an sm_89 card is a legal baseline-PTX request, but it
    ///   compiles the FP8/FP16 bodies out (`__CUDA_ARCH__` is the target, not the device), so
    ///   resolving on the device CC alone would select a kernel that silently computes nothing.
    pub fn resolve_for_arch(self, major: i32, minor: i32, compiled_arch: &str) -> Self {
        let device_cc = major * 10 + minor;
        let compiled_cc = parse_sm_arch_cc(compiled_arch)
            .map(|(maj, min)| maj * 10 + min)
            .unwrap_or(device_cc);
        // A precision path is present only when both the device and the deployed target
        // reach its `__CUDA_ARCH__` guard. The ablation restores the old device-only
        // decision so the regression test can prove it discriminates.
        let effective_cc = if arch_resolution_sabotage() {
            device_cc
        } else {
            device_cc.min(compiled_cc)
        };
        let has_nvfp4 = device_cc == 120 && compiled_cc == 120 && compiled_arch.ends_with('a');
        let has_fp8 = effective_cc >= 89;
        let has_fp16_tc = effective_cc >= 75;
        match self {
            Self::Auto => Self::Int8,
            Self::Nvfp4E2m1 => {
                if has_nvfp4 {
                    Self::Nvfp4E2m1
                } else if has_fp8 {
                    Self::Fp8E4m3
                } else {
                    Self::Int8
                }
            }
            Self::Fp8E4m3 => {
                if has_fp8 {
                    Self::Fp8E4m3
                } else {
                    Self::Int8
                }
            }
            Self::Int8 => Self::Int8,
            Self::Fp16 => {
                if has_fp16_tc {
                    Self::Fp16
                } else {
                    Self::Int8
                }
            }
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Nvfp4E2m1 => "NVFP4→FP64",
            Self::Fp8E4m3 => "FP8→FP64",
            Self::Int8 => "INT8→FP64",
            Self::Fp16 => "FP16→FP64",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Peak Desktop TOPS Optimal)",
            Self::Nvfp4E2m1 => "NVFP4 E2M1 Base-13 → FP32 OMMA.SF → u128 CRT → FP64",
            Self::Fp8E4m3 => "FP8 E4M3 Base-16 → FP32 QMMA → u128 CRT → FP64",
            Self::Int8 => "INT8 S8 (1-limb IMMA) → S32 → u128 CRT → FP64",
            Self::Fp16 => "FP16 → FP32 HMMA → u128 CRT → FP64",
        }
    }
}

/// A production CUDA kernel source paired with the hardware-SASS audit policy it requires.
#[derive(Debug, Clone, Copy)]
pub struct CudaKernelSource {
    /// Logical kernel name (also the embedded `.cu` basename).
    pub name: &'static str,
    /// Full embedded CUDA C++ source.
    pub source: &'static str,
    /// True only for kernels whose source calls IEEE correctly-rounded `div.rn.f64` /
    /// `sqrt.rn.f64`. ptxas lowers those single IEEE operations to `MUFU.RCP64H` /
    /// `MUFU.RSQ64H` plus a DFMA Newton-Raphson refinement (and DFMA slow paths); those
    /// DFMA instructions are the hardware implementation of one correctly-rounded operation
    /// — bit-identical to CPU `f64` division/square root — not contractions of the kernel's
    /// own arithmetic.
    pub ieee_div_sqrt: bool,
}

/// All 23 production CUDA kernels paired with their logical names and audit policy.
pub const ALL_CUDA_KERNELS: [CudaKernelSource; 23] = [
    CudaKernelSource {
        name: "fdtd_3d",
        source: KERNEL_FDTD_3D_CU,
        // The boundary solve divides by `1 + g` per voxel; ptxas expands
        // `div.rn.f64` to MUFU.RCP64H + DFMA refinement, one correctly-rounded
        // IEEE operation (same policy as fdtd_rlc/fdn_bins/raytrace_hoa).
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "fdtd_rlc",
        source: KERNEL_FDTD_RLC_CU,
        // The boundary solve divides by `1 + a`; ptxas expands `div.rn.f64`
        // to MUFU.RCP64H + DFMA refinement, one correctly-rounded IEEE
        // operation (same policy as fdn_bins/raytrace_hoa).
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "raytrace_hoa",
        source: KERNEL_RAYTRACE_HOA_CU,
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "stockham_fft_f64",
        source: KERNEL_STOCKHAM_FFT_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "fft_dit_f64",
        source: KERNEL_FFT_DIT_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "goldilocks_ntt",
        source: KERNEL_GOLDILOCKS_NTT_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "bem_matvec",
        source: KERNEL_BEM_MATVEC_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "bem_aca",
        source: KERNEL_BEM_ACA_CU,
        // Only ordered __dmul_rn/__dadd_rn/__dsub_rn; no division or square root.
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "bem_assemble",
        source: KERNEL_BEM_ASSEMBLE_CU,
        // `__dsqrt_rn` for r and two `__ddiv_rn` (dn/r, dn/((4*pi*r)*r)); ptxas expands
        // each to MUFU.RCP64H/RSQ64H + DFMA refinement, one correctly-rounded IEEE
        // operation. The f64 sin/cos are the module's ordered-op Cody-Waite path:
        // zero fma.rn in PTX and no MUFU.SIN/MUFU.COS on any target (W2-E contract).
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "ozaki2_blackwell_mma",
        source: KERNEL_OZAKI2_MMA_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "ozaki2_optimal_q",
        source: KERNEL_OZAKI2_OPTQ_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "fdn_bins",
        source: KERNEL_FDN_BINS_CU,
        // `cinv` divides by |z|^2; ptxas expands div.rn.f64 to MUFU.RCP64H + DFMA
        // refinement, one correctly-rounded IEEE operation (same policy as raytrace_hoa).
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "nupola_mac",
        source: KERNEL_NUPOLA_MAC_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "fdn_tail",
        source: KERNEL_FDN_TAIL_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "velvet_noise",
        source: KERNEL_VELVET_NOISE_CU,
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "pose_bus",
        source: KERNEL_POSE_BUS_CU,
        // Only ordered __dmul_rn/__dadd_rn/__dsub_rn; no division or square root.
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "upmix_pae",
        source: KERNEL_UPMIX_PAE_CU,
        // Eigenvector normalisation and the ambient Parseval rescale use
        // sqrt.rn/div.rn; ptxas expands each to MUFU + DFMA refinement, one
        // correctly-rounded IEEE operation (same policy as fdn_bins).
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "magls_diffuse",
        source: KERNEL_MAGLS_DIFFUSE_CU,
        // The final `num / den.max(1e-30)` is one correctly-rounded div.rn.f64.
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "hoa_rotate",
        source: KERNEL_HOA_ROTATE_CU,
        // Only ordered __dmul_rn/__dadd_rn; no division or square root.
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "hoa_bed_decode",
        source: KERNEL_HOA_BED_DECODE_CU,
        // Only ordered __dmul_rn/__dadd_rn; no division or square root.
        ieee_div_sqrt: false,
    },
    CudaKernelSource {
        name: "mastering_tp",
        source: KERNEL_MASTERING_TP_CU,
        // `vertex` divides by `8*den`; ptxas expands div.rn.f64 to MUFU.RCP64H +
        // DFMA refinement, one correctly-rounded IEEE operation.
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "mastering_loudness",
        source: KERNEL_MASTERING_LOUDNESS_CU,
        // The hop mean divides by the hop length; one correctly-rounded div.rn.f64.
        ieee_div_sqrt: true,
    },
    CudaKernelSource {
        name: "mastering_limiter",
        source: KERNEL_MASTERING_LIMITER_CU,
        // `required` and pass 2 divide; the link blend uses sqrt.rn.f64, each a
        // single correctly-rounded IEEE operation (MUFU + DFMA refinement).
        ieee_div_sqrt: true,
    },
];

/// Per-bin primary/ambient decomposition returned by
/// [`AbrasCudaRuntime::run_upmix_pae_bins`], one `f64` per bin per component.
///
/// The CPU reference splits `Complex` values, so the device results come back
/// as flat re/im arrays in the same bin order.
#[derive(Debug, Clone, Default)]
pub struct PaeBins {
    pub p_l_re: Vec<f64>,
    pub p_l_im: Vec<f64>,
    pub p_r_re: Vec<f64>,
    pub p_r_im: Vec<f64>,
    pub a_l_re: Vec<f64>,
    pub a_l_im: Vec<f64>,
    pub a_r_re: Vec<f64>,
    pub a_r_im: Vec<f64>,
    pub centerness: Vec<f64>,
}

/// Detected NVIDIA CUDA device summary.
#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub index: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub is_blackwell: bool,
}

impl CudaDeviceInfo {
    /// Target `sm_XY` (or `sm_120a` for Blackwell NVFP4 MMA) architecture string for `nvcc`.
    pub fn sm_arch(&self) -> String {
        if self.compute_capability.0 == 12 && self.compute_capability.1 == 0 {
            "sm_120a".to_string()
        } else {
            format!(
                "sm_{}{}",
                self.compute_capability.0, self.compute_capability.1
            )
        }
    }
}

/// Probe CUDA device 0 dynamically via `libcuda.so.1` / `nvcuda.dll`.
/// Returns `None` cleanly on machines without an NVIDIA GPU or driver.
pub fn cuda_device_info() -> Option<CudaDeviceInfo> {
    let count = CudaContext::device_count().ok()?;
    if count <= 0 {
        return None;
    }
    let ctx = CudaContext::new(0).ok()?;
    let name = ctx.name().unwrap_or_else(|_| "NVIDIA CUDA GPU".to_string());
    let major = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .unwrap_or(8);
    let minor = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .unwrap_or(0);
    Some(CudaDeviceInfo {
        index: 0,
        name,
        compute_capability: (major, minor),
        is_blackwell: major >= 10,
    })
}

/// Per-stage Stockham twiddles, device-resident (`(tw_re, tw_im)` per radix-2 stage).
type FftTwiddleStages = Vec<(CudaSlice<f64>, CudaSlice<f64>)>;

/// Reusable complex FFT transform buffers for one length: two ping-pong pairs.
///
/// The streaming pump calls the transform once per channel per hop (~94 hops/s at
/// 48 kHz), so a per-call pool allocation + memset + free of four `n`-double buffers
/// is pure overhead: the first stage overwrites every element of the output pair, and
/// each later stage overwrites every element it reads on the next stage. Only the
/// real-input imaginary lane is kernel *input* and is zeroed per call.
struct FftWorkspace {
    a_re: CudaSlice<f64>,
    a_im: CudaSlice<f64>,
    b_re: CudaSlice<f64>,
    b_im: CudaSlice<f64>,
}
/// Test-only perturbation of the device DIT FFT plan.
///
/// Mirrors [`GpuGmresSabotage`]: `FlipStageTwiddleBit` flips the low bit of the
/// `k = 1` twiddle real part of every stage with `half >= 2` before it is uploaded,
/// which must turn the CPU/GPU `to_bits` parity test red. Only the test-side caller
/// reads the sabotage switch; the runtime itself never consults the environment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FftDitSabotage {
    /// Production arithmetic.
    #[default]
    None,
    /// Corrupt the uploaded twiddles so parity must fail.
    FlipStageTwiddleBit,
}

/// CPU-order bit-reversal permutation for a power-of-two `n`: `out[i] = in[bitrev[i]]`.
///
/// Uses the same recurrence as `abras_core::fft::FftPlan::new` (a reversed-index
/// counter advanced by XOR with descending bits), so the device permutation is the
/// CPU permutation, not merely another valid bit reversal.
pub fn fft_dit_bitrev(n: usize) -> Vec<i32> {
    assert!(n.is_power_of_two(), "FFT size must be a power of 2");
    let mut bitrev = vec![0i32; n];
    let mut j = 0usize;
    for slot in bitrev.iter_mut() {
        *slot = j as i32;
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
    }
    bitrev
}

/// One CPU-order DIT twiddle stage of length `len` (which must be a power of two),
/// returning `(re, im)` for `k in 0..len/2`.
///
/// The expression is the CPU plan's, verbatim: `step = 2π/len; ang = step·k;
/// cos/sin`, with the forward table storing `-sin` and the inverse table `+sin`.
/// `f64::cos`/`f64::sin` are the same libm calls on host and host-side generator, so
/// equal bits — not an approximation — is the contract.
fn fft_dit_twiddle_stage(
    len: usize,
    inverse: bool,
    sabotage: FftDitSabotage,
) -> (Vec<f64>, Vec<f64>) {
    debug_assert!(len.is_power_of_two() && len >= 2);
    let half = len >> 1;
    let step = 2.0 * PI / (len as f64);
    let mut tw_re = Vec::with_capacity(half);
    let mut tw_im = Vec::with_capacity(half);
    for k in 0..half {
        let ang = step * (k as f64);
        let c = ang.cos();
        let s = ang.sin();
        tw_re.push(c);
        tw_im.push(if inverse { s } else { -s });
    }
    if sabotage == FftDitSabotage::FlipStageTwiddleBit && half >= 2 {
        tw_re[1] = f64::from_bits(tw_re[1].to_bits() ^ 1);
    }
    (tw_re, tw_im)
}

/// Flattened CPU-order DIT twiddle table, interleaved `[re, im, ...]`.
///
/// The layout matches `abras_core::fft::FftPlan`'s table exactly: stage
/// `len = 2·half` occupies entries `[half - 1 .. 2·half - 1]`. The core crate's
/// table-parity test compares this bit for bit against the plan's private tables, so
/// a drift in either generator is caught without a GPU.
pub fn fft_dit_twiddles_f64(n: usize, inverse: bool) -> Vec<f64> {
    assert!(
        n.is_power_of_two() && n >= 2,
        "FFT size must be power of 2 >= 2"
    );
    let mut flat = Vec::with_capacity(2 * (n - 1));
    let mut len = 2usize;
    while len <= n {
        let (re, im) = fft_dit_twiddle_stage(len, inverse, FftDitSabotage::None);
        for (r, i) in re.into_iter().zip(im) {
            flat.push(r);
            flat.push(i);
        }
        len <<= 1;
    }
    flat
}

/// Per-stage Goldilocks NTT twiddles, device-resident (one `u64` table per radix-2 stage).
type NttTwiddleStages = Vec<CudaSlice<u64>>;

/// Per-thread GPU state: one dedicated non-blocking stream plus every device-resident cache
/// whose contents are stream-ordered.
///
/// The runtime (context + compiled modules) stays process-global, but a single CUDA stream
/// serializes all work issued on it: N render workers sharing one stream wait for each
/// other's H2D → kernel → D2H round trips, so batch throughput stays at 1x no matter how
/// many workers run (Wave 15 report). Each thread that touches the runtime therefore gets
/// its own `CU_STREAM_NON_BLOCKING` stream and its own twiddle/workspace caches, so workers'
/// hops overlap on the device and on the PCIe link. Buffers never cross streams: twiddle
/// uploads and Stockham scratch are created and consumed on the owning thread's stream.
struct ThreadGpuState {
    stream: Arc<CudaStream>,
    /// Device-resident Stockham twiddle stages keyed by `(n, inverse)`.
    fft_twiddle_cache: Mutex<HashMap<(usize, bool), FftTwiddleStages>>,
    /// Reusable Stockham input/output buffers keyed by transform length.
    stockham_workspace: Mutex<HashMap<usize, FftWorkspace>>,
    /// Device-resident CPU-order DIT twiddle stages keyed by `(n, inverse, sabotaged)`.
    /// The sabotage bit keeps a perturbed table from poisoning a clean cache entry in
    /// the same process.
    fft_dit_twiddle_cache: Mutex<HashMap<(usize, bool, bool), FftTwiddleStages>>,
    /// Device-resident bit-reversal permutation keyed by transform length.
    fft_dit_bitrev_cache: Mutex<HashMap<usize, CudaSlice<i32>>>,
    /// Reusable DIT input/output buffers keyed by transform length.
    fft_dit_workspace: Mutex<HashMap<usize, FftWorkspace>>,
    /// Device-resident Goldilocks NTT twiddle stages keyed by `(n, inverse, fingerprint)`.
    ntt_twiddle_cache: Mutex<HashMap<(usize, bool, u64), NttTwiddleStages>>,
    /// Concatenated per-stage twiddle tables for the fused single-launch transform,
    /// keyed like `ntt_twiddle_cache`. Stage `s` starts at element `(1 << s) - 1`.
    ntt_fused_twiddle_cache: Mutex<HashMap<(usize, bool, u64), CudaSlice<u64>>>,
    /// Reusable `u64` device buffers for the stateless Goldilocks NTT calls, keyed by
    /// length. The streaming convolve path uses four (`src`, `ir`, `buf`, `tmp`); reusing
    /// them removes a stream-ordered pool allocation/free from every hop, which otherwise
    /// serializes workers on the driver's allocator instead of the stream.
    ntt_workspace: Mutex<HashMap<usize, Vec<CudaSlice<u64>>>>,
    /// Kernel handles resolved for this thread, keyed by `(module, function name)`.
    /// `cuModuleGetFunction` is a driver call and workers issuing it per hop contend on
    /// driver module state; resolving once per thread leaves the hot path with a hash
    /// lookup and an `Arc` clone of an immutable handle.
    fn_cache: Mutex<HashMap<(usize, &'static str), CudaFunction>>,
}

thread_local! {
    /// Runtime-instance id → this thread's GPU state. Keyed by a per-runtime counter (not
    /// the address) so a dropped runtime and a later one can never alias stale streams.
    static THREAD_GPU_STATE: RefCell<HashMap<u64, &'static ThreadGpuState>> =
        RefCell::new(HashMap::new());
}

/// Live `cudarc` GPU runtime with ALL 23 dynamically compiled zero-FMA PTX modules loaded.
pub struct AbrasCudaRuntime {
    pub info: CudaDeviceInfo,
    pub compiled_arch: String,
    ctx: Arc<CudaContext>,
    /// Unique id for this runtime instance; the per-thread state registry is keyed by it.
    instance_id: u64,
    fdtd_mod: Arc<CudaModule>,
    fdtd_rlc_mod: Arc<CudaModule>,
    bem_mod: Arc<CudaModule>,
    bem_aca_mod: Arc<CudaModule>,
    bem_assemble_mod: Arc<CudaModule>,
    ozaki2_mod: Arc<CudaModule>,
    optq_mod: Arc<CudaModule>,
    raytrace_mod: Arc<CudaModule>,
    fft_mod: Arc<CudaModule>,
    fft_dit_mod: Arc<CudaModule>,
    ntt_mod: Arc<CudaModule>,
    fdn_mod: Arc<CudaModule>,
    nupola_mac_mod: Arc<CudaModule>,
    pose_bus_mod: Arc<CudaModule>,
    fdn_tail_mod: Arc<CudaModule>,
    velvet_mod: Arc<CudaModule>,
    upmix_pae_mod: Arc<CudaModule>,
    magls_diffuse_mod: Arc<CudaModule>,
    hoa_rotate_mod: Arc<CudaModule>,
    hoa_bed_decode_mod: Arc<CudaModule>,
    mastering_tp_mod: Arc<CudaModule>,
    mastering_loudness_mod: Arc<CudaModule>,
    mastering_limiter_mod: Arc<CudaModule>,
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` for this device. The fused
    /// NTT needs `n * 8` dynamic shared bytes, which exceeds the 48 KiB default on every
    /// target that can hold a 4096/8192-point transform.
    max_dynamic_shared: usize,
}

/// Threads per block for the fused single-block Goldilocks NTT. One block owns the whole
/// transform, so this only trades per-stage loop trips against `__syncthreads` overhead.
const NTT_FUSED_THREADS: u32 = 1024;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Validate an FDTD grid and return its voxel count.
///
/// The kernels index with `int id = i * (ny * nz) + j * nz + k`, so the total must be
/// positive and representable in `i32`. A zero dimension (which makes an empty field
/// look valid) or a wrapped product is a caller error, never a silent no-op.
fn fdtd_grid_voxels(nx: usize, ny: usize, nz: usize) -> Result<usize, String> {
    if fdtd_geometry_sabotage() {
        // Test-only ablation: restore the pre-fix unchecked product.
        return Ok(nx.wrapping_mul(ny).wrapping_mul(nz));
    }
    if nx == 0 || ny == 0 || nz == 0 {
        return Err("FDTD grid dimensions must all be non-zero".into());
    }
    let n = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "FDTD grid voxel count overflow".to_string())?;
    if n > i32::MAX as usize {
        return Err(format!(
            "FDTD grid has {n} voxels, exceeding i32 kernel indexing"
        ));
    }
    Ok(n)
}

/// Receiver-output element count `steps * n_rec` for the FDTD record kernels, bounded
/// by the kernels' `i32` step/receiver indexing.
fn fdtd_output_len(steps: usize, n_rec: usize) -> Result<usize, String> {
    if fdtd_geometry_sabotage() {
        // Test-only ablation: restore the pre-fix unchecked product.
        return Ok(steps.wrapping_mul(n_rec).max(1));
    }
    if n_rec > i32::MAX as usize || steps > i32::MAX as usize {
        return Err("FDTD step/receiver count exceeds i32 kernel indexing".into());
    }
    steps
        .checked_mul(n_rec)
        .map(|v| v.max(1))
        .ok_or_else(|| "FDTD receiver output length overflow".to_string())
}

/// Element count `n_rays * max_bounces` of the ray-trace output arrays.
///
/// The kernel computes `int out_idx = ray_id * max_bounces + b` and addresses
/// `ray_dirs[out_idx * 3 + axis]`, so the plain and the trebled counts must both be
/// representable in `i32`. An unchecked product could also wrap `usize` before the
/// device buffers are allocated.
fn raytrace_output_len(n_rays: usize, max_bounces: usize) -> Result<usize, String> {
    if raytrace_len_sabotage() {
        // Test-only ablation: restore the pre-fix unchecked product.
        return Ok(n_rays.wrapping_mul(max_bounces));
    }
    n_rays
        .checked_mul(max_bounces)
        .filter(|&total| total.saturating_mul(3) <= i32::MAX as usize)
        .ok_or_else(|| {
            format!(
                "ray trace of {n_rays} rays x {max_bounces} bounces exceeds i32 kernel indexing"
            )
        })
}

/// Validate an Ozaki-II GEMM operand pair and return `(m*k, k*n)`.
///
/// The warp kernels receive `m`, `k`, `n` as `int`, and the host sizes the residue
/// buffers from these products: a dimension above `i32` wraps the kernel indices, and
/// a product that wraps `usize` under-allocates the buffers the pack kernels write.
fn ozaki2_gemm_dims(
    m: usize,
    k: usize,
    n: usize,
    a_len: usize,
    b_len: usize,
) -> Result<(usize, usize), String> {
    if ozaki_dims_sabotage() {
        // Test-only ablation: restore the pre-fix unchecked product and missing
        // i32 bound.
        return Ok((m.wrapping_mul(k), k.wrapping_mul(n)));
    }
    let mk = m
        .checked_mul(k)
        .ok_or_else(|| "Ozaki-II GEMM A dimensions overflow".to_string())?;
    let kn = k
        .checked_mul(n)
        .ok_or_else(|| "Ozaki-II GEMM B dimensions overflow".to_string())?;
    if a_len != mk || b_len != kn {
        return Err("Ozaki-II GEMM dimension mismatch".into());
    }
    // Packing pads M/N up to 32 rows and K up to 64; keep every padded extent inside
    // the kernels' i32 indexing.
    let dim_max = i32::MAX as usize - 64;
    if m > dim_max || n > dim_max || k > dim_max {
        return Err("Ozaki-II GEMM dimensions exceed i32 kernel indexing".into());
    }
    Ok((mk, kn))
}

/// Padded operand buffer length `planes * rows_pad * k_words` for the pack kernels.
fn packed_word_count(
    planes: usize,
    rows_pad: usize,
    k_words: usize,
    what: &str,
) -> Result<usize, String> {
    if ozaki_dims_sabotage() {
        // Test-only ablation: restore the pre-fix unchecked product.
        return Ok(planes.wrapping_mul(rows_pad).wrapping_mul(k_words));
    }
    planes
        .checked_mul(rows_pad)
        .and_then(|v| v.checked_mul(k_words))
        .ok_or_else(|| format!("{what} packed buffer length overflow"))
}

/// `z_q^{delays[i]}` for every requested bin, with exactly the CPU expressions:
/// `z_q = from_polar(1.0, pi*q/(n_ir/2))` and binary exponentiation (`cpow`).
///
/// Computed on the host so the device kernel contains no libdevice `cos`/`sin`
/// (their implementations use explicit `fma.rn.f64`, which would break the
/// crate's zero-FMA PTX contract) and so the diagonal entries match the CPU
/// bit for bit.
fn fdn_zpow_tables(n_ir: usize, delays: &[usize], bins: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let half = (n_ir / 2) as f64;
    let n = delays.len();
    let mut re = Vec::with_capacity(bins.len() * n);
    let mut im = Vec::with_capacity(bins.len() * n);
    for &k in bins {
        let theta = std::f64::consts::PI * k as f64 / half;
        let zr = 1.0 * theta.cos();
        let zi = 1.0 * theta.sin();
        for &m in delays {
            let (mut ar, mut ai) = (1.0_f64, 0.0_f64);
            let (mut br, mut bi) = (zr, zi);
            let mut e = m;
            while e > 0 {
                if e & 1 == 1 {
                    let tr = ar * br - ai * bi;
                    let ti = ar * bi + ai * br;
                    ar = tr;
                    ai = ti;
                }
                let sr = br * br - bi * bi;
                let si = br * bi + bi * br;
                br = sr;
                bi = si;
                e >>= 1;
            }
            re.push(ar);
            im.push(ai);
        }
    }
    (re, im)
}

/// Exact orthogonal 8x8 paraunitary feedback matrix of `room::ScatteringFdn`.
///
/// Operand-for-operand copy of `room.rs::ScatteringFdn::paraunitary_matrix`: normalized
/// Walsh–Hadamard `H_8 / sqrt(8)`, the fixed Householder vector, `R = I - 2 v v^T`, and
/// `U = R * H` accumulated in ascending `k`. Run on the host so the device kernel needs
/// no `sqrt` and the coefficients are bit-identical to the CPU matrix.
fn scattering_fdn_matrix() -> [[f64; 8]; 8] {
    let s = 1.0 / (8.0_f64).sqrt();
    let mut h = [[0.0_f64; 8]; 8];
    for (i, row) in h.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let bits = (i & j).count_ones();
            *cell = if bits % 2 == 0 { s } else { -s };
        }
    }
    let v_raw = [0.42, -0.31, 0.53, 0.19, -0.44, 0.27, -0.35, 0.16];
    let v_norm = v_raw.iter().map(|x| x * x).sum::<f64>().sqrt();
    let v: [f64; 8] = v_raw.map(|x| x / v_norm);
    let mut r = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let delta = if i == j { 1.0 } else { 0.0 };
            r[i][j] = delta - 2.0 * v[i] * v[j];
        }
    }
    let mut u = [[0.0_f64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let mut acc = 0.0_f64;
            for k in 0..8 {
                acc += r[i][k] * h[k][j];
            }
            u[i][j] = acc;
        }
    }
    u
}

/// Delays, per-line decay gains, damping coefficients and matrix of
/// `room::ScatteringFdn::new`, with the same literals, `powf` and clamps.
///
/// `(delays, g_line, damp_p, matrix)`; `rt60_dc_s`/`rt60_nyq_s` both infinite selects
/// the exact lossless prototype (`g_line = 1`, `damp_p = 0`).
fn scattering_fdn_params(
    sample_rate: u32,
    rt60_dc_s: f64,
    rt60_nyq_s: f64,
) -> ([usize; 8], [f64; 8], [f64; 8], [[f64; 8]; 8]) {
    let fs = (sample_rate.max(8_000)) as f64;
    let base_primes: [usize; 8] = [443, 521, 613, 719, 829, 953, 1_091, 1_249];
    let sr_ratio = fs / 48_000.0;
    let mut delays = [0usize; 8];
    for i in 0..8 {
        delays[i] = ((base_primes[i] as f64) * sr_ratio).round().max(16.0) as usize;
    }

    let lossless = !rt60_dc_s.is_finite() && !rt60_nyq_s.is_finite();
    let mut g_line = [1.0_f64; 8];
    let mut damp_p = [0.0_f64; 8];
    if !lossless {
        let t_dc = rt60_dc_s.clamp(0.05, 5.0);
        let t_hi = rt60_nyq_s.clamp(0.03, t_dc);
        for i in 0..8 {
            let tau_s = (delays[i] as f64) / fs;
            let g_dc = 10.0_f64.powf(-3.0 * tau_s / t_dc);
            let g_hi = 10.0_f64.powf(-3.0 * tau_s / t_hi);
            g_line[i] = g_dc;
            let r = (g_hi / g_dc.max(1e-12)).clamp(0.05, 1.0);
            damp_p[i] = ((1.0 - r) / (1.0 + r)).clamp(0.0, 0.85);
        }
    }
    (delays, g_line, damp_p, scattering_fdn_matrix())
}

/// Fixed-point scaling exponent for the Ozaki-II Stage-1 limb decomposition.
///
/// Full 53-bit `f64` mantissa precision holds for `k_dim <= 131072` (2^17); above that the
/// exponent shrinks as `(123 - log2(k)) / 2` (52 bits at 2^18, 49 at 2^24, floored at 40) so
/// the 123-bit CRT product still cannot overflow. Within those bounds the result is exact for
/// the quantized limbs; the quantization itself, not the CRT, is what limits accuracy.
///
/// MUST stay identical to `abras_core::blackwell::ozaki2_shift_bits`: the CPU reference and
/// the live GPU stage-1 quantization must produce identical limbs for bit-exact parity.
#[inline]
pub fn ozaki2_shift_bits(k_dim: usize) -> i32 {
    if k_dim <= 131_072 {
        53
    } else {
        let log2_k = (k_dim as f64).log2().ceil() as i32;
        ((123 - log2_k) / 2).clamp(40, 53)
    }
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// `a^{-1} mod m` by the extended Euclidean algorithm (`a < m`, both < 2^64 here).
fn mod_inverse_u128(a: u128, m: u128) -> Option<u128> {
    let (mut old_r, mut r) = (a as i128, m as i128);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r / r;
        let t = old_r - q * r;
        old_r = r;
        r = t;
        let t = old_s - q * s;
        old_s = s;
        s = t;
    }
    if old_r != 1 {
        return None;
    }
    Some(old_s.rem_euclid(m as i128) as u128)
}

/// Runtime description of the optimal-Q Ozaki-II INT8 schedule
/// (arXiv:2609.37693, Section IV-B).
///
/// The schedule is a list of pairwise-coprime moduli `<= 239`; every channel is
/// one-limb (one GEMM, weight 1), the epilogue is reduce-then-combine, and the
/// reconstruction is the exact 128-bit CRT. The CRT tables are derived here
/// from the moduli, so callers only supply the modulus list produced by
/// `abras_core::blackwell::ozaki_pinned_schedule(OzakiAlphabet::Int8)`.
///
/// Exactness holds for `k <= K_max` of that schedule (151,647 for the pinned
/// sixteen-modulus set); the caller is responsible for the bound check.
#[derive(Debug, Clone)]
pub struct Ozaki2OptimalInt8Schedule {
    moduli: Vec<i32>,
    crt_inv: Vec<u32>,
    mdiv_lo: Vec<u64>,
    mdiv_hi: Vec<u64>,
    m_big_lo: u64,
    m_big_hi: u64,
    m_half_lo: u64,
    m_half_hi: u64,
}

impl Ozaki2OptimalInt8Schedule {
    /// Build the CRT tables for a pairwise-coprime INT8 modulus list.
    pub fn new(moduli: Vec<i32>) -> Result<Self, String> {
        if moduli.is_empty() {
            return Err("optimal-Q INT8 schedule needs at least one modulus".into());
        }
        let mut m_big: u128 = 1;
        for &m in &moduli {
            if !(2..=256).contains(&m) {
                return Err(format!(
                    "modulus {m} outside the INT8 alphabet range 2..=256"
                ));
            }
            m_big = m_big
                .checked_mul(m as u128)
                .filter(|&p| p < (1u128 << 127))
                .ok_or_else(|| format!("product of INT8 moduli exceeds 2^127 at m = {m}"))?;
        }
        for i in 0..moduli.len() {
            for j in (i + 1)..moduli.len() {
                if gcd_u64(moduli[i] as u64, moduli[j] as u64) != 1 {
                    return Err(format!(
                        "INT8 moduli {} and {} are not pairwise coprime",
                        moduli[i], moduli[j]
                    ));
                }
            }
        }
        let m_half = m_big / 2;
        let mut crt_inv = Vec::with_capacity(moduli.len());
        let mut mdiv_lo = Vec::with_capacity(moduli.len());
        let mut mdiv_hi = Vec::with_capacity(moduli.len());
        for &m in &moduli {
            let m_div = m_big / m as u128;
            let inv = mod_inverse_u128(m_div % m as u128, m as u128)
                .ok_or_else(|| format!("M_BIG / {m} is not invertible modulo {m}"))?;
            crt_inv.push(inv as u32);
            mdiv_lo.push(m_div as u64);
            mdiv_hi.push((m_div >> 64) as u64);
        }
        Ok(Self {
            moduli,
            crt_inv,
            mdiv_lo,
            mdiv_hi,
            m_big_lo: m_big as u64,
            m_big_hi: (m_big >> 64) as u64,
            m_half_lo: m_half as u64,
            m_half_hi: (m_half >> 64) as u64,
        })
    }

    /// The schedule's modulus list, in channel order.
    pub fn moduli(&self) -> &[i32] {
        &self.moduli
    }

    /// `log2(prod(moduli))`, the CRT window width in bits.
    pub fn log2_m_big(&self) -> f64 {
        let m_big = ((self.m_big_hi as u128) << 64) | self.m_big_lo as u128;
        (m_big as f64).log2()
    }
}

/// Alphabet of an optimal-Q two-limb device schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ozaki2MpAlphabet {
    /// FP8 E4M3: exact integers `[-32, 32]`, `mma.sync` QMMA on sm_89+.
    Fp8E4m3,
    /// FP4 E2M1: `{0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}` stored doubled
    /// (hardware E2M1 `e/2` with UE4M3 scale 2.0), OMMA on sm_120a.
    Fp4E2m1,
}

/// Runtime description of an optimal-Q FP8/FP4 schedule (arXiv:2609.37693).
///
/// Unlike [`Ozaki2OptimalInt8Schedule`], a channel here may have rank 2 or 3:
/// the plan carries, per channel, the class LUTs `(limb0, limb1)` produced by
/// the paper's encoder, the plane layout (plane 2 is the Toom sum limb0 +
/// limb1), and one `(plane_a, plane_b, weight)` descriptor per GEMM. The CRT
/// tables are derived from the moduli exactly as in the INT8 plan.
#[derive(Debug, Clone)]
pub struct Ozaki2OptimalMpSchedule {
    moduli: Vec<i32>,
    plane_off: Vec<i32>,
    plane_ch: Vec<i32>,
    plane_idx: Vec<i32>,
    lut_off: Vec<i32>,
    lut0: Vec<i8>,
    lut1: Vec<i8>,
    prod_start: Vec<i32>,
    prod_a: Vec<i32>,
    prod_b: Vec<i32>,
    prod_w: Vec<i32>,
    crt_inv: Vec<u32>,
    mdiv_lo: Vec<u64>,
    mdiv_hi: Vec<u64>,
    m_big_lo: u64,
    m_big_hi: u64,
    m_half_lo: u64,
    m_half_hi: u64,
}

impl Ozaki2OptimalMpSchedule {
    /// Assemble and validate a device plan.
    ///
    /// * `moduli[ch]` — pairwise-coprime channel moduli (`prod < 2^127`).
    /// * `planes` — `(channel, plane_index)` in buffer order; each channel owns
    ///   planes `0..nplanes(ch)` contiguously (`0` limb0, `1` limb1, `2` sum).
    /// * `luts[ch]` — `(limb0, limb1)` per residue class, each of length `m`.
    /// * `products` — `(channel, plane_a, plane_b, weight)` in GEMM order.
    pub fn new(
        moduli: Vec<i32>,
        planes: Vec<(i32, i32)>,
        luts: Vec<(Vec<i8>, Vec<i8>)>,
        products: Vec<(i32, i32, i32, i32)>,
    ) -> Result<Self, String> {
        let nch = moduli.len();
        if nch == 0 {
            return Err("optimal-Q multiprecision schedule needs at least one channel".into());
        }
        if luts.len() != nch {
            return Err(format!(
                "optimal-Q schedule has {nch} moduli but {} channel LUTs",
                luts.len()
            ));
        }
        let mut m_big: u128 = 1;
        for &m in &moduli {
            if !(2..=i32::MAX).contains(&m) {
                return Err(format!("invalid optimal-Q modulus {m}"));
            }
            m_big = m_big
                .checked_mul(m as u128)
                .filter(|&p| p < (1u128 << 127))
                .ok_or_else(|| format!("product of optimal-Q moduli exceeds 2^127 at m = {m}"))?;
        }
        for i in 0..nch {
            for j in (i + 1)..nch {
                if gcd_u64(moduli[i] as u64, moduli[j] as u64) != 1 {
                    return Err(format!(
                        "optimal-Q moduli {} and {} are not pairwise coprime",
                        moduli[i], moduli[j]
                    ));
                }
            }
        }

        // Plane layout: contiguous per channel, indices 0, 1, 2 in order.
        let mut counts = vec![0i32; nch];
        for &(ch, idx) in &planes {
            if ch < 0 || ch as usize >= nch {
                return Err(format!("plane references channel {ch} of {nch}"));
            }
            if !(0..=2).contains(&idx) {
                return Err(format!("invalid plane index {idx}"));
            }
            if idx != counts[ch as usize] {
                return Err(format!(
                    "channel {ch} plane {idx} out of order (expected {})",
                    counts[ch as usize]
                ));
            }
            counts[ch as usize] += 1;
        }
        let mut plane_off = Vec::with_capacity(nch + 1);
        plane_off.push(0);
        for &c in &counts {
            let next = plane_off.last().copied().unwrap_or(0) + c;
            plane_off.push(next);
        }
        let plane_ch: Vec<i32> = planes.iter().map(|&(ch, _)| ch).collect();
        let plane_idx: Vec<i32> = planes.iter().map(|&(_, idx)| idx).collect();

        // Per-class LUTs: exactly one entry per residue class per channel.
        let mut lut_off = Vec::with_capacity(nch + 1);
        lut_off.push(0);
        let mut lut0 = Vec::new();
        let mut lut1 = Vec::new();
        for (ch, &m) in moduli.iter().enumerate() {
            let (l0, l1) = &luts[ch];
            if l0.len() != m as usize || l1.len() != m as usize {
                return Err(format!(
                    "channel {ch} (m = {m}) LUT lengths ({}, {}) must both be {m}",
                    l0.len(),
                    l1.len()
                ));
            }
            // The pack kernels index `code_lut[digit + 128]` (and `lut0 + lut1` for the
            // Toom plane), so a digit outside `[-32, 32]` would read the 256-byte code
            // LUT out of bounds on the device. Bound every class here, where a malformed
            // plan is still a host error.
            if !ozaki_schedule_sabotage() {
                for (class, (&d0, &d1)) in l0.iter().zip(l1).enumerate() {
                    if !(-32..=32).contains(&(d0 as i32)) || !(-32..=32).contains(&(d1 as i32)) {
                        return Err(format!(
                            "channel {ch} class {class} limb digits ({d0}, {d1}) outside [-32, 32]"
                        ));
                    }
                }
            }
            lut0.extend_from_slice(l0);
            lut1.extend_from_slice(l1);
            lut_off.push(lut0.len() as i32);
        }

        // Product descriptors: contiguous per channel.
        let mut prod_counts = vec![0i32; nch];
        for &(ch, pa, pb, _) in &products {
            if ch < 0 || ch as usize >= nch {
                return Err(format!("product references channel {ch} of {nch}"));
            }
            let ch = ch as usize;
            if pa < 0 || pa >= counts[ch] || pb < 0 || pb >= counts[ch] {
                return Err(format!(
                    "channel {ch} product planes ({pa}, {pb}) outside 0..{}",
                    counts[ch]
                ));
            }
            prod_counts[ch] += 1;
        }
        // A channel with no GEMM descriptor contributes no residue terms; the CRT would
        // then reconstruct from an all-zero channel and silently return wrong values.
        if !ozaki_schedule_sabotage() {
            for (ch, &c) in prod_counts.iter().enumerate() {
                if c == 0 {
                    return Err(format!(
                        "channel {ch} has no optimal-Q product descriptors (every channel must issue >= 1 GEMM)"
                    ));
                }
            }
        }
        let mut prod_start = Vec::with_capacity(nch + 1);
        prod_start.push(0);
        for &c in &prod_counts {
            let next = prod_start.last().copied().unwrap_or(0) + c;
            prod_start.push(next);
        }
        let mut prod_a = Vec::with_capacity(products.len());
        let mut prod_b = Vec::with_capacity(products.len());
        let mut prod_w = Vec::with_capacity(products.len());
        for &(_, pa, pb, w) in &products {
            prod_a.push(pa);
            prod_b.push(pb);
            prod_w.push(w);
        }

        let m_half = m_big / 2;
        let mut crt_inv = Vec::with_capacity(nch);
        let mut mdiv_lo = Vec::with_capacity(nch);
        let mut mdiv_hi = Vec::with_capacity(nch);
        for &m in &moduli {
            let m_div = m_big / m as u128;
            let inv = mod_inverse_u128(m_div % m as u128, m as u128)
                .ok_or_else(|| format!("M_BIG / {m} is not invertible modulo {m}"))?;
            crt_inv.push(inv as u32);
            mdiv_lo.push(m_div as u64);
            mdiv_hi.push((m_div >> 64) as u64);
        }

        Ok(Self {
            moduli,
            plane_off,
            plane_ch,
            plane_idx,
            lut_off,
            lut0,
            lut1,
            prod_start,
            prod_a,
            prod_b,
            prod_w,
            crt_inv,
            mdiv_lo,
            mdiv_hi,
            m_big_lo: m_big as u64,
            m_big_hi: (m_big >> 64) as u64,
            m_half_lo: m_half as u64,
            m_half_hi: (m_half >> 64) as u64,
        })
    }

    /// The schedule's modulus list, in channel order.
    pub fn moduli(&self) -> &[i32] {
        &self.moduli
    }

    /// `log2(prod(moduli))`, the CRT window width in bits.
    pub fn log2_m_big(&self) -> f64 {
        let m_big = ((self.m_big_hi as u128) << 64) | self.m_big_lo as u128;
        (m_big as f64).log2()
    }

    /// Total number of packed planes across all channels.
    pub fn plane_count(&self) -> usize {
        self.plane_ch.len()
    }

    /// Total number of GEMMs (`Q`).
    pub fn gemm_count(&self) -> usize {
        self.prod_a.len()
    }
}

/// Exact E4M3 byte for an integer value in `[-32, 32]`, or `0` if the value is
/// not exactly representable (callers only use alphabet values).
fn e4m3_code(v: i32) -> u8 {
    if v == 0 {
        return 0;
    }
    let sign = if v < 0 { 0x80u8 } else { 0 };
    let a = v.unsigned_abs();
    if a == 0 || a > 32 {
        return 0;
    }
    let e = 31 - a.leading_zeros(); // floor(log2(a))

    // E4M3 has a 3-bit mantissa: values such as 17 or 19 are not representable and
    // must not silently encode the neighbouring value (`17` would otherwise encode 16).
    if (a << 3) & ((1u32 << e) - 1) != 0 {
        return 0;
    }
    let m = ((a << 3) >> e) - 8; // (a / 2^e - 1) * 8
    sign | (((e + 7) as u8) << 3) | (m as u8)
}

/// True when `v` is exactly representable by [`e4m3_code`] (an E4M3 integer).
fn e4m3_exact_int(v: i32) -> bool {
    v == 0 || (v.unsigned_abs() <= 32 && e4m3_code(v) != 0)
}

/// True when `v` is one of the exact E2M1 doubled digits
/// `{0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}`.
fn e2m1_exact_digit(v: i32) -> bool {
    matches!(
        v,
        0 | 1 | -1 | 2 | -2 | 3 | -3 | 4 | -4 | 6 | -6 | 8 | -8 | 12 | -12
    )
}

/// E2M1 nibble for an integer digit in `{0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}`.
///
/// The stored hardware value is `digit / 2` (the UE4M3 block scale is 2.0, as
/// in the legacy Base-13 kernel), so digit 1 maps to E2M1 0.5 = `0x1`, digit 12
/// to E2M1 6.0 = `0x7`.
fn e2m1_code(v: i32) -> u8 {
    if v == 0 {
        return 0;
    }
    let sign = if v < 0 { 0x8u8 } else { 0 };
    let code = match v.unsigned_abs() {
        1 => 0x1,
        2 => 0x2,
        3 => 0x3,
        4 => 0x4,
        6 => 0x5,
        8 => 0x6,
        12 => 0x7,
        _ => return 0,
    };
    sign | code
}

fn ozaki_code_lut(alphabet: Ozaki2MpAlphabet) -> Vec<u8> {
    let mut lut = vec![0u8; 256];
    for v in -128i32..=127 {
        let code = match alphabet {
            Ozaki2MpAlphabet::Fp8E4m3 => e4m3_code(v),
            Ozaki2MpAlphabet::Fp4E2m1 => e2m1_code(v),
        };
        lut[(v + 128) as usize] = code;
    }
    lut
}

/// Validate that every LUT value the pack kernels will encode is exactly representable
/// in `alphabet` (including the Toom plane `limb0 + limb1`). A digit outside the
/// alphabet is silently rounded to a neighbouring hardware value — or, beyond
/// `[-128, 127]`, reads `code_lut` out of bounds — so a schedule that does not match
/// the selected alphabet must be rejected before it reaches the device.
fn validate_mp_digits(
    sched: &Ozaki2OptimalMpSchedule,
    alphabet: Ozaki2MpAlphabet,
) -> Result<(), String> {
    if ozaki_schedule_sabotage() {
        return Ok(());
    }
    let exact: fn(i32) -> bool = match alphabet {
        Ozaki2MpAlphabet::Fp8E4m3 => e4m3_exact_int,
        Ozaki2MpAlphabet::Fp4E2m1 => e2m1_exact_digit,
    };
    for ch in 0..sched.moduli.len() {
        let planes = (sched.plane_off[ch + 1] - sched.plane_off[ch]) as usize;
        let lo = sched.lut_off[ch] as usize;
        let hi = sched.lut_off[ch + 1] as usize;
        for (class, idx) in (lo..hi).enumerate() {
            let d0 = sched.lut0[idx] as i32;
            let d1 = sched.lut1[idx] as i32;
            for plane in 0..planes {
                let v = match plane {
                    0 => d0,
                    1 => d1,
                    _ => d0 + d1,
                };
                if !exact(v) {
                    return Err(format!(
                        "optimal-Q {alphabet:?} schedule: channel {ch} class {class} \
                         plane {plane} digit {v} is not exactly representable in the alphabet"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Cheap content fingerprint for one direction's Goldilocks NTT twiddle tables.
///
/// `NttPlan` tables are deterministic functions of `(n, direction)`, so the fingerprint is a
/// defensive guard rather than a strict identity: it catches a caller passing a table of the
/// right length but different values.
fn ntt_twiddle_key(n: usize, inverse: bool, twiddles: &[Vec<u64>]) -> (usize, bool, u64) {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
    if inverse {
        h ^= 0xA5A5_A5A5_A5A5_A5A5;
    }
    for stage in twiddles {
        h = h.rotate_left(7) ^ (stage.len() as u64).wrapping_mul(0x0000_0100_0000_01B3);
        h = h.rotate_left(7) ^ stage.first().copied().unwrap_or(0);
        h = h.rotate_left(7) ^ stage.last().copied().unwrap_or(0);
    }
    (n, inverse, h)
}

/// The multi-launch Goldilocks stage kernel reads `twiddles[j]` for `j < 1 << stage`, so
/// every stage table must have exactly that length. Validate the layout (and refuse a
/// stage count a shift cannot express) before anything is uploaded to the device.
fn validate_ntt_twiddle_layout(twiddles: &[Vec<u64>]) -> Result<(), String> {
    if ntt_twiddle_layout_sabotage() {
        return Ok(());
    }
    for (stage, tw) in twiddles.iter().enumerate() {
        if stage >= usize::BITS as usize {
            return Err(format!(
                "Goldilocks NTT stage {stage} exceeds the twiddle table capacity"
            ));
        }
        if tw.len() != 1usize << stage {
            return Err(format!(
                "Goldilocks NTT stage {stage} twiddle length {} != {}",
                tw.len(),
                1usize << stage
            ));
        }
    }
    Ok(())
}

/// UPOLA twiddle tables must supply exactly `log_n` stages (stage `s` has `1 << s`
/// entries); validate the count before any stage shift is evaluated, so a caller cannot
/// turn a bad table into a shift-overflow panic.
fn validate_upola_stage_count(
    twiddles_fwd: &[Vec<u64>],
    twiddles_inv: &[Vec<u64>],
    log_n: usize,
) -> Result<(), String> {
    if upola_stage_count_sabotage() {
        return Ok(());
    }
    if twiddles_fwd.len() != log_n || twiddles_inv.len() != log_n {
        return Err(format!(
            "UPOLA twiddle stage count ({}, {}) != log2(n) = {log_n}",
            twiddles_fwd.len(),
            twiddles_inv.len()
        ));
    }
    Ok(())
}

/// `(ray_delays, ray_energies, ray_dirs)` from [`AbrasCudaRuntime::run_raytrace_hoa_pass`].
pub type RayTraceHoaOutput = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Host-built, x-independent FMM interaction plan for the zero-FMA BEM operator.
///
/// The caller (ABRAS core) builds this once per `(solver, k, adjoint)` from the same
/// octree, admissibility test and coefficient formulas used by the CPU FMM matvec.
/// [`AbrasCudaRuntime::bem_fmm_operator`] uploads it to the device exactly once; every
/// subsequent [`CudaBemOperator::apply`] only ships the `2n` vector components and runs
/// the kernels. All arrays are flat and C-order so they map directly to device buffers.
#[derive(Debug, Clone, Default)]
pub struct BemFmmPlan {
    /// Number of BEM elements.
    pub n: usize,
    /// Number of octree nodes (pre-order ids; every child id > its parent id).
    pub node_count: usize,
    /// Deepest octree level index (root level is 0).
    pub max_level: usize,
    /// Exact CPU solid-angle diagonal `A_ii`.
    pub diag: Vec<f64>,
    /// Per-source `-area` (the CPU `w = x[j] * -area` left factor).
    pub src_scale: Vec<f64>,
    /// Per-source outward normal, x components (`[n]`; `src_ny` / `src_nz` likewise).
    pub src_nx: Vec<f64>,
    pub src_ny: Vec<f64>,
    pub src_nz: Vec<f64>,
    /// Leaf node id containing each source element.
    pub src_leaf: Vec<i32>,
    /// Flattened octree child lists (`[node_count + 1]` offsets).
    pub child_start: Vec<i32>,
    pub children: Vec<i32>,
    /// Flattened leaf source lists (`[node_count + 1]` offsets), stored in CPU order.
    pub leaf_start: Vec<i32>,
    pub leaf_src: Vec<i32>,
    /// Node ids grouped by depth (`[max_level + 2]` offsets).
    pub level_offsets: Vec<i32>,
    pub level_nodes: Vec<i32>,
    /// Forward per-target interaction list in CPU DFS order (`[n + 1]` offsets).
    pub fwd_start: Vec<i32>,
    /// 0 = near element, 1 = far octree node.
    pub fwd_kind: Vec<i32>,
    pub fwd_index: Vec<i32>,
    /// Near: exact complex coefficient. Far: exact complex cluster scalar.
    pub fwd_a: Vec<f64>,
    pub fwd_b: Vec<f64>,
    /// Far only: `node.center - x_target` components.
    pub fwd_dx: Vec<f64>,
    pub fwd_dy: Vec<f64>,
    pub fwd_dz: Vec<f64>,
    /// Adjoint near list, bucketed per source in ascending target order (`[n + 1]`).
    pub adj_src_start: Vec<i32>,
    pub adj_src_i: Vec<i32>,
    pub adj_src_cr: Vec<f64>,
    pub adj_src_ci: Vec<f64>,
    /// Adjoint far list, bucketed per octree node in ascending target order.
    pub adj_node_start: Vec<i32>,
    pub adj_node_i: Vec<i32>,
    pub adj_node_sr: Vec<f64>,
    pub adj_node_si: Vec<f64>,
    pub adj_node_dx: Vec<f64>,
    pub adj_node_dy: Vec<f64>,
    pub adj_node_dz: Vec<f64>,
}

/// Cached zero-FMA BEM operator for one `(solver, k, adjoint)` solve.
///
/// Construction uploads the full dense matrix (explicit path) or the FMM interaction
/// plan once. [`Self::apply`] performs no `n^2` host work and re-uploads no coefficient
/// data: it ships `x` (`2n` doubles), launches the kernels, and reads back `y`.
pub struct CudaBemOperator {
    stream: Arc<CudaStream>,
    n: usize,
    d_xr: CudaSlice<f64>,
    d_xi: CudaSlice<f64>,
    d_yr: CudaSlice<f64>,
    d_yi: CudaSlice<f64>,
    kind: BemOperatorKind,
    /// Source module for the BEM kernels, used to resolve the device-resident
    /// GMRES recurrence kernels ([`Self::bem_gmres_solve`]) once per solve.
    bem_mod: Arc<CudaModule>,
}

enum BemOperatorKind {
    Dense {
        d_mat_re: CudaSlice<f64>,
        d_mat_im: CudaSlice<f64>,
        func: CudaFunction,
    },
    FmmForward(Box<BemFmmForwardDevice>),
    FmmAdjoint(Box<BemFmmAdjointDevice>),
    Aca(Box<BemAcaDevice>),
}

struct BemFmmForwardDevice {
    /// `(begin, count)` into `d_level_nodes` for each depth, root first.
    level_ranges: Vec<(i32, i32)>,
    d_src_scale: CudaSlice<f64>,
    d_src_nx: CudaSlice<f64>,
    d_src_ny: CudaSlice<f64>,
    d_src_nz: CudaSlice<f64>,
    d_child_start: CudaSlice<i32>,
    d_children: CudaSlice<i32>,
    d_leaf_start: CudaSlice<i32>,
    d_leaf_src: CudaSlice<i32>,
    d_level_nodes: CudaSlice<i32>,
    d_diag: CudaSlice<f64>,
    d_mom: CudaSlice<f64>,
    d_f_start: CudaSlice<i32>,
    d_f_kind: CudaSlice<i32>,
    d_f_index: CudaSlice<i32>,
    d_f_a: CudaSlice<f64>,
    d_f_b: CudaSlice<f64>,
    d_f_dx: CudaSlice<f64>,
    d_f_dy: CudaSlice<f64>,
    d_f_dz: CudaSlice<f64>,
    fn_upward: CudaFunction,
    fn_forward: CudaFunction,
}

struct BemFmmAdjointDevice {
    node_count: usize,
    level_ranges: Vec<(i32, i32)>,
    d_src_scale: CudaSlice<f64>,
    d_src_nx: CudaSlice<f64>,
    d_src_ny: CudaSlice<f64>,
    d_src_nz: CudaSlice<f64>,
    d_src_leaf: CudaSlice<i32>,
    d_child_start: CudaSlice<i32>,
    d_children: CudaSlice<i32>,
    d_level_nodes: CudaSlice<i32>,
    d_diag: CudaSlice<f64>,
    d_a_src_start: CudaSlice<i32>,
    d_a_src_i: CudaSlice<i32>,
    d_a_src_cr: CudaSlice<f64>,
    d_a_src_ci: CudaSlice<f64>,
    d_a_node_start: CudaSlice<i32>,
    d_a_node_i: CudaSlice<i32>,
    d_a_node_sr: CudaSlice<f64>,
    d_a_node_si: CudaSlice<f64>,
    d_a_node_dx: CudaSlice<f64>,
    d_a_node_dy: CudaSlice<f64>,
    d_a_node_dz: CudaSlice<f64>,
    d_grad: CudaSlice<f64>,
    fn_nodes: CudaFunction,
    fn_push: CudaFunction,
    fn_sources: CudaFunction,
}

/// Host-built, x-independent ACA H-matrix plan for the zero-FMA BEM operator.
///
/// The caller (ABRAS core) builds this once per `(solver, k, adjoint)` from the same
/// ACA block factors, octree index lists and exact near-field coefficients the CPU
/// `AcaHMatrix::apply` uses. Every array is flat and C-order. `adjoint` records the
/// orientation the plan was built for so the runtime can reject a mismatched use.
#[derive(Debug, Clone, Default)]
pub struct BemAcaPlan {
    /// Number of BEM elements.
    pub n: usize,
    /// True when this plan reproduces `AcaHMatrix::apply(.., adjoint = true)`.
    pub adjoint: bool,
    /// Exact CPU solid-angle diagonal.
    pub diag: Vec<f64>,
    /// Number of compressed ACA blocks.
    pub block_count: usize,
    /// Per-block ACA rank (`[block_count]`).
    pub w_rank: Vec<i32>,
    /// Per-block offset of factor column 0 (`[block_count]`).
    pub w_factor_off: Vec<i32>,
    /// Per-block index-list offsets (`[block_count + 1]`).
    pub w_index_start: Vec<i32>,
    /// Element ids summed by each block in CPU order.
    pub w_index: Vec<i32>,
    /// Concatenated `rank x len` column-major factors used by the per-block reduction
    /// (`V` forward, `U` adjoint).
    pub w_factor_re: Vec<f64>,
    pub w_factor_im: Vec<f64>,
    /// Per-block offset into the flat `w` buffer (`[block_count]`).
    pub w_value_off: Vec<i32>,
    /// Flat `w` length (sum of ranks).
    pub w_value_len: usize,
    /// Per-output-element block entries in CPU block visitation order (`[n + 1]`).
    pub entry_start: Vec<i32>,
    pub entry_rank: Vec<i32>,
    /// Factor offset plus the element's row/column at `l = 0`.
    pub entry_factor: Vec<i32>,
    /// Block rows/columns (the factor's leading stride).
    pub entry_stride: Vec<i32>,
    /// Offset into the flat `w` buffer.
    pub entry_w: Vec<i32>,
    /// Concatenated factors used by the output accumulation (`U` forward, `V` adjoint).
    pub apply_factor_re: Vec<f64>,
    pub apply_factor_im: Vec<f64>,
    /// Exact near-field entries per output element in CPU order (`[n + 1]`).
    pub near_start: Vec<i32>,
    pub near_index: Vec<i32>,
    pub near_cr: Vec<f64>,
    pub near_ci: Vec<f64>,
}

struct BemAcaDevice {
    block_count: usize,
    d_diag: CudaSlice<f64>,
    d_w_rank: CudaSlice<i32>,
    d_w_factor_off: CudaSlice<i32>,
    d_w_index_start: CudaSlice<i32>,
    d_w_index: CudaSlice<i32>,
    d_w_factor_re: CudaSlice<f64>,
    d_w_factor_im: CudaSlice<f64>,
    d_w_value_off: CudaSlice<i32>,
    d_entry_start: CudaSlice<i32>,
    d_entry_rank: CudaSlice<i32>,
    d_entry_factor: CudaSlice<i32>,
    d_entry_stride: CudaSlice<i32>,
    d_entry_w: CudaSlice<i32>,
    d_apply_factor_re: CudaSlice<f64>,
    d_apply_factor_im: CudaSlice<f64>,
    d_near_start: CudaSlice<i32>,
    d_near_index: CudaSlice<i32>,
    d_near_cr: CudaSlice<f64>,
    d_near_ci: CudaSlice<f64>,
    d_w_re: CudaSlice<f64>,
    d_w_im: CudaSlice<f64>,
    fn_w: CudaFunction,
    fn_apply: CudaFunction,
}

/// `(x_re, x_im, y_re, y_im)` device buffers reused across every [`CudaBemOperator::apply`].
type BemIoBuffers = (
    CudaSlice<f64>,
    CudaSlice<f64>,
    CudaSlice<f64>,
    CudaSlice<f64>,
);

#[inline]
fn bem_grid(count: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((count.max(1) as u32).div_ceil(128), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Check a CSR-style offset array: `[0] == 0`, non-decreasing, and the final entry
/// equals the length of the array it indexes.
fn expect_csr_offsets(offsets: &[i32], total: usize, what: &str) -> Result<(), String> {
    let mut prev = 0i32;
    for (i, &v) in offsets.iter().enumerate() {
        if v < prev {
            return Err(format!(
                "BEM plan: {what}[{i}] = {v} is below its predecessor {prev}"
            ));
        }
        prev = v;
    }
    if offsets.first() != Some(&0) {
        return Err(format!("BEM plan: {what} must start at 0"));
    }
    if prev as usize != total {
        return Err(format!(
            "BEM plan: {what} ends at {prev}, but the referenced array has {total} entries"
        ));
    }
    Ok(())
}

/// Every entry of `vals` must be a valid index into an array of `hi` elements.
fn expect_indices(vals: &[i32], hi: usize, what: &str) -> Result<(), String> {
    for (i, &v) in vals.iter().enumerate() {
        if v < 0 || v as usize >= hi {
            return Err(format!("BEM plan: {what}[{i}] = {v} outside 0..{hi}"));
        }
    }
    Ok(())
}

/// Validate a host-built [`BemFmmPlan`] before any array becomes a device index.
///
/// `BemFmmPlan` is public with public fields, so these are the only checks between a
/// caller mistake and an out-of-bounds device read: the kernels walk the CSR lists and
/// octree ids with no bounds checks of their own.
fn validate_bem_fmm_plan(plan: &BemFmmPlan, adjoint: bool) -> Result<(), String> {
    if bem_plan_sabotage() {
        return Ok(());
    }
    let n = plan.n;
    let nc = plan.node_count;
    if n == 0 || nc == 0 {
        return Err("FMM BEM plan: empty operator".into());
    }
    // Kernel ids are `int`, and `mom`/`grad` index with `6 * id` in int arithmetic.
    if n > i32::MAX as usize || nc > i32::MAX as usize / 6 {
        return Err("FMM BEM plan: dimensions exceed i32 kernel indexing".into());
    }
    for (len, want, what) in [
        (plan.diag.len(), n, "diag"),
        (plan.src_scale.len(), n, "src_scale"),
        (plan.src_nx.len(), n, "src_nx"),
        (plan.src_ny.len(), n, "src_ny"),
        (plan.src_nz.len(), n, "src_nz"),
        (plan.src_leaf.len(), n, "src_leaf"),
        (plan.child_start.len(), nc + 1, "child_start"),
        (plan.leaf_start.len(), nc + 1, "leaf_start"),
    ] {
        if len != want {
            return Err(format!("FMM BEM plan: {what} length {len} != {want}"));
        }
    }
    let level_slots = plan
        .max_level
        .checked_add(2)
        .ok_or_else(|| "FMM BEM plan: level offset table overflow".to_string())?;
    if plan.level_offsets.len() != level_slots {
        return Err(format!(
            "FMM BEM plan: level_offsets length {} != max_level + 2 = {level_slots}",
            plan.level_offsets.len()
        ));
    }
    // The octree pass relies on every node appearing on exactly one level; duplicates
    // would double-count moments and omissions would leave nodes at zero.
    if plan.level_nodes.len() != nc {
        return Err(format!(
            "FMM BEM plan: level_nodes has {} entries, expected one per node ({nc})",
            plan.level_nodes.len()
        ));
    }
    expect_csr_offsets(&plan.child_start, plan.children.len(), "child_start")?;
    expect_csr_offsets(&plan.leaf_start, plan.leaf_src.len(), "leaf_start")?;
    expect_csr_offsets(&plan.level_offsets, plan.level_nodes.len(), "level_offsets")?;
    expect_indices(&plan.children, nc, "children")?;
    expect_indices(&plan.leaf_src, n, "leaf_src")?;
    expect_indices(&plan.level_nodes, nc, "level_nodes")?;
    expect_indices(&plan.src_leaf, nc, "src_leaf")?;
    if adjoint {
        for (len, want, what) in [
            (plan.adj_src_start.len(), n + 1, "adj_src_start"),
            (plan.adj_node_start.len(), nc + 1, "adj_node_start"),
        ] {
            if len != want {
                return Err(format!("FMM BEM plan: {what} length {len} != {want}"));
            }
        }
        expect_csr_offsets(&plan.adj_src_start, plan.adj_src_i.len(), "adj_src_start")?;
        expect_csr_offsets(
            &plan.adj_node_start,
            plan.adj_node_i.len(),
            "adj_node_start",
        )?;
        expect_indices(&plan.adj_src_i, n, "adj_src_i")?;
        expect_indices(&plan.adj_node_i, n, "adj_node_i")?;
        for (len, want, what) in [
            (plan.adj_src_cr.len(), plan.adj_src_i.len(), "adj_src_cr"),
            (plan.adj_src_ci.len(), plan.adj_src_i.len(), "adj_src_ci"),
            (plan.adj_node_sr.len(), plan.adj_node_i.len(), "adj_node_sr"),
            (plan.adj_node_si.len(), plan.adj_node_i.len(), "adj_node_si"),
            (plan.adj_node_dx.len(), plan.adj_node_i.len(), "adj_node_dx"),
            (plan.adj_node_dy.len(), plan.adj_node_i.len(), "adj_node_dy"),
            (plan.adj_node_dz.len(), plan.adj_node_i.len(), "adj_node_dz"),
        ] {
            if len != want {
                return Err(format!("FMM BEM plan: {what} length {len} != {want}"));
            }
        }
    } else {
        if plan.fwd_start.len() != n + 1 {
            return Err(format!(
                "FMM BEM plan: fwd_start length {} != n + 1 = {}",
                plan.fwd_start.len(),
                n + 1
            ));
        }
        expect_csr_offsets(&plan.fwd_start, plan.fwd_kind.len(), "fwd_start")?;
        for (len, want, what) in [
            (plan.fwd_index.len(), plan.fwd_kind.len(), "fwd_index"),
            (plan.fwd_a.len(), plan.fwd_kind.len(), "fwd_a"),
            (plan.fwd_b.len(), plan.fwd_kind.len(), "fwd_b"),
            (plan.fwd_dx.len(), plan.fwd_kind.len(), "fwd_dx"),
            (plan.fwd_dy.len(), plan.fwd_kind.len(), "fwd_dy"),
            (plan.fwd_dz.len(), plan.fwd_kind.len(), "fwd_dz"),
        ] {
            if len != want {
                return Err(format!("FMM BEM plan: {what} length {len} != {want}"));
            }
        }
        for (e, (&kind, &idx)) in plan.fwd_kind.iter().zip(&plan.fwd_index).enumerate() {
            let (hi, what) = match kind {
                0 => (n, "source element"),
                1 => (nc, "octree node"),
                other => {
                    return Err(format!(
                        "FMM BEM plan: fwd_kind[{e}] = {other} is neither near (0) nor far (1)"
                    ));
                }
            };
            if idx < 0 || idx as usize >= hi {
                return Err(format!(
                    "FMM BEM plan: fwd_index[{e}] = {idx} outside the {what} range 0..{hi}"
                ));
            }
        }
    }
    Ok(())
}

/// Validate a host-built [`BemAcaPlan`] before any array becomes a device index.
///
/// The ACA kernels compute factor/`w` addresses with `int` arithmetic and walk the CSR
/// lists unchecked, so both the array bounds and the `i32` address range must be proven
/// here.
fn validate_bem_aca_plan(plan: &BemAcaPlan) -> Result<(), String> {
    if bem_plan_sabotage() {
        return Ok(());
    }
    let n = plan.n;
    let blocks = plan.block_count;
    if n == 0 {
        return Err("ACA BEM plan: empty operator".into());
    }
    if blocks == 0 {
        return Err("ACA BEM plan: no compressed blocks".into());
    }
    if n > i32::MAX as usize || blocks > i32::MAX as usize {
        return Err("ACA BEM plan: dimensions exceed i32 kernel indexing".into());
    }
    if plan.diag.len() != n {
        return Err(format!("ACA BEM plan: diag {} != n {n}", plan.diag.len()));
    }
    for (len, want, what) in [
        (plan.w_rank.len(), blocks, "w_rank"),
        (plan.w_factor_off.len(), blocks, "w_factor_off"),
        (plan.w_value_off.len(), blocks, "w_value_off"),
        (plan.w_index_start.len(), blocks + 1, "w_index_start"),
        (plan.entry_start.len(), n + 1, "entry_start"),
        (plan.near_start.len(), n + 1, "near_start"),
    ] {
        if len != want {
            return Err(format!("ACA BEM plan: {what} length {len} != {want}"));
        }
    }
    if plan.w_factor_re.len() != plan.w_factor_im.len()
        || plan.apply_factor_re.len() != plan.apply_factor_im.len()
    {
        return Err("ACA BEM plan: factor re/im length mismatch".into());
    }
    for (len, want, what) in [
        (
            plan.entry_rank.len(),
            plan.entry_factor.len(),
            "entry_factor",
        ),
        (
            plan.entry_rank.len(),
            plan.entry_stride.len(),
            "entry_stride",
        ),
        (plan.entry_rank.len(), plan.entry_w.len(), "entry_w"),
        (plan.near_cr.len(), plan.near_index.len(), "near_cr"),
        (plan.near_ci.len(), plan.near_index.len(), "near_ci"),
    ] {
        if len != want {
            return Err(format!("ACA BEM plan: {what} length {len} != {want}"));
        }
    }
    expect_csr_offsets(&plan.w_index_start, plan.w_index.len(), "w_index_start")?;
    expect_csr_offsets(&plan.entry_start, plan.entry_rank.len(), "entry_start")?;
    expect_csr_offsets(&plan.near_start, plan.near_index.len(), "near_start")?;
    expect_indices(&plan.w_index, n, "w_index")?;
    expect_indices(&plan.near_index, n, "near_index")?;

    // Per-block reduction: `int` addresses `fo + l * len` and `wo + l`.
    let mut rank_total = 0usize;
    let mut w_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let rank = plan.w_rank[b];
        if rank < 0 {
            return Err(format!("ACA BEM plan: block {b} rank {rank} is negative"));
        }
        let rank = rank as usize;
        let len = (plan.w_index_start[b + 1] - plan.w_index_start[b]) as usize;
        let fo = plan.w_factor_off[b];
        let wo = plan.w_value_off[b];
        if fo < 0 || wo < 0 {
            return Err(format!(
                "ACA BEM plan: block {b} factor/w offset ({fo}, {wo}) is negative"
            ));
        }
        let factor_end = (fo as usize)
            .checked_add(rank.saturating_mul(len))
            .ok_or_else(|| "ACA BEM plan: block factor extent overflow".to_string())?;
        if factor_end > plan.w_factor_re.len() || factor_end > i32::MAX as usize {
            return Err(format!(
                "ACA BEM plan: block {b} factor extent {factor_end} exceeds {} or i32 indexing",
                plan.w_factor_re.len()
            ));
        }
        let w_end = (wo as usize)
            .checked_add(rank)
            .ok_or_else(|| "ACA BEM plan: block w extent overflow".to_string())?;
        if w_end > plan.w_value_len || w_end > i32::MAX as usize {
            return Err(format!(
                "ACA BEM plan: block {b} w extent {w_end} exceeds w_value_len {} or i32 indexing",
                plan.w_value_len
            ));
        }
        w_ranges.push((wo as usize, w_end, b));
        rank_total = rank_total
            .checked_add(rank)
            .ok_or_else(|| "ACA BEM plan: rank sum overflow".to_string())?;
    }
    // The kernel accumulates each block's rank values into `w[wo .. wo + rank]`.
    // Bounds checks alone admit two blocks sharing the same slots: two rank-1
    // blocks both at `wo = 0` with `w_value_len = 2` pass every length, extent
    // and rank-sum check above, yet one block's contribution is silently
    // overwritten. Require pairwise-disjoint ranges; together with the rank-sum
    // check below this also proves the ranges cover the whole `w` buffer.
    // Sabotage (`ABRAS_SABOTAGE_BEM_PLAN_DISJOINT=1`) removes only this check so
    // the disjointness test reds at its own assertion, not at an earlier one.
    if !bem_plan_disjointness_sabotage() {
        w_ranges.sort_unstable();
        for pair in w_ranges.windows(2) {
            let (a_start, a_end, a_block) = pair[0];
            let (b_start, b_end, b_block) = pair[1];
            if a_end > b_start {
                return Err(format!(
                    "ACA BEM plan: blocks {a_block} [{a_start}, {a_end}) and {b_block} \
                     [{b_start}, {b_end}) have overlapping w ranges; the kernel would \
                     overwrite one block's partial sums"
                ));
            }
        }
    }
    if rank_total != plan.w_value_len {
        return Err(format!(
            "ACA BEM plan: w_value_len {} != sum of ranks {rank_total}",
            plan.w_value_len
        ));
    }
    if plan.w_value_len > i32::MAX as usize {
        return Err("ACA BEM plan: w buffer exceeds i32 kernel indexing".into());
    }

    // Per-element output accumulation: `int` addresses `fo + l * st` and `wo + l`.
    for e in 0..plan.entry_rank.len() {
        let rank = plan.entry_rank[e];
        let fo = plan.entry_factor[e];
        let st = plan.entry_stride[e];
        let wo = plan.entry_w[e];
        if rank < 0 || fo < 0 || st < 0 || wo < 0 {
            return Err(format!(
                "ACA BEM plan: entry {e} (rank, factor, stride, w) = ({rank}, {fo}, {st}, {wo}) is negative"
            ));
        }
        let rank = rank as usize;
        if rank > 0 {
            let last = (fo as usize)
                .checked_add((rank - 1).saturating_mul(st as usize))
                .ok_or_else(|| "ACA BEM plan: entry factor offset overflow".to_string())?;
            if last >= plan.apply_factor_re.len() || last > i32::MAX as usize {
                return Err(format!(
                    "ACA BEM plan: entry {e} factor index {last} exceeds {} or i32 indexing",
                    plan.apply_factor_re.len()
                ));
            }
        }
        let w_end = (wo as usize)
            .checked_add(rank)
            .ok_or_else(|| "ACA BEM plan: entry w offset overflow".to_string())?;
        if w_end > plan.w_value_len || w_end > i32::MAX as usize {
            return Err(format!(
                "ACA BEM plan: entry {e} w extent {w_end} exceeds w_value_len {} or i32 indexing",
                plan.w_value_len
            ));
        }
    }
    Ok(())
}

impl AbrasCudaRuntime {
    /// Initialize CUDA device 0 and compile + load all 23 zero-FMA PTX modules via
    /// `nvcc --fmad=false`. `ABRAS_CUDA_ARCH` is a test/verification-only override: it may
    /// force any target the live device can run (driver JIT) and refuses anything else
    /// loudly. It is never a production tuning knob; foreign-arch numbers may not set
    /// per-arch tuning constants.
    pub fn init() -> Result<Self, String> {
        let info = cuda_device_info().ok_or_else(|| "no CUDA GPU detected".to_string())?;
        let ctx = CudaContext::new(info.index)
            .map_err(|e| format!("failed to create CUDA context: {e}"))?;
        // Every device buffer this runtime allocates belongs to one thread's
        // `ThreadGpuState` and is only ever used on that thread's stream: streaming states
        // carry the stream they were created on, `abras-core` has no `cudarc` dependency,
        // and no public API hands out a `CudaSlice`. cudarc's cross-stream event tracking
        // therefore has no cross-stream use to synchronize here, while it does enqueue an
        // event wait for every previously written buffer, and CUDA stream capture rejects
        // those waits with CUDA_ERROR_STREAM_CAPTURE_ISOLATION (measured: the batched
        // UPOLA graph could not be captured with tracking on). cudarc's own graph test
        // disables tracking for the same reason.
        //
        // SAFETY: no `CudaSlice` allocated by this runtime is used on a stream other than
        // the one that allocated it, so no cross-stream synchronization is required.
        unsafe { ctx.disable_event_tracking() };
        // `pick_supported_nvcc_arch` falls back to whatever the toolkit accepts, which can be
        // newer than the live device (e.g. a toolkit that dropped older targets and selected a
        // newer one for an old card). PTX is forward-compatible only toward newer GPUs, and architecture-
        // specific `sm_XYa` targets are not forward-compatible at all, so reject a target the
        // device cannot execute instead of loading it and silently falling back to CPU.
        // `ABRAS_CUDA_ARCH` is a TEST/VERIFICATION-ONLY override (see `nvcc_toolchain_or_skip`
        // and the tests module): it exists to execute the guard-path/arch matrix on one device,
        // never to tune production. A non-runnable request is a loud error with no fallback.
        let arch = match std::env::var("ABRAS_CUDA_ARCH") {
            Ok(v) if !v.trim().is_empty() => {
                let requested = v.trim().to_string();
                validate_arch_for_device(&requested, info.compute_capability)
                    .map_err(|e| format!("ABRAS_CUDA_ARCH={requested} refused: {e}"))?;
                requested
            }
            _ => {
                let (maj, min) = info.compute_capability;
                let picked = pick_supported_nvcc_arch(Some(&info.sm_arch()))?;
                validate_arch_for_device(&picked, info.compute_capability).map_err(|_| {
                    format!(
                        "nvcc selected {picked} but the live device is CC {maj}.{min}; \
                         the installed toolkit cannot target this GPU"
                    )
                })?;
                picked
            }
        };

        let load = |name: &str, src: &str| -> Result<Arc<CudaModule>, String> {
            let ptx = compile_cu_to_ptx(name, src, &arch, false)?;
            ctx.load_module(Ptx::from_src(ptx))
                .map_err(|e| format!("failed to load {name} PTX module ({arch}): {e}"))
        };

        let fdtd_mod = load("fdtd_3d", KERNEL_FDTD_3D_CU)?;
        let fdtd_rlc_mod = load("fdtd_rlc", KERNEL_FDTD_RLC_CU)?;
        let bem_mod = load("bem_matvec", KERNEL_BEM_MATVEC_CU)?;
        let bem_aca_mod = load("bem_aca", KERNEL_BEM_ACA_CU)?;
        let bem_assemble_mod = load("bem_assemble", KERNEL_BEM_ASSEMBLE_CU)?;
        let ozaki2_mod = load("ozaki2_blackwell_mma", KERNEL_OZAKI2_MMA_CU)?;
        let optq_mod = load("ozaki2_optimal_q", KERNEL_OZAKI2_OPTQ_CU)?;
        let raytrace_mod = load("raytrace_hoa", KERNEL_RAYTRACE_HOA_CU)?;
        let fft_mod = load("stockham_fft_f64", KERNEL_STOCKHAM_FFT_CU)?;
        let fft_dit_mod = load("fft_dit_f64", KERNEL_FFT_DIT_CU)?;
        let ntt_mod = load("goldilocks_ntt", KERNEL_GOLDILOCKS_NTT_CU)?;
        let fdn_mod = load("fdn_bins", KERNEL_FDN_BINS_CU)?;
        let nupola_mac_mod = load("nupola_mac", KERNEL_NUPOLA_MAC_CU)?;
        let pose_bus_mod = load("pose_bus", KERNEL_POSE_BUS_CU)?;
        let fdn_tail_mod = load("fdn_tail", KERNEL_FDN_TAIL_CU)?;
        let velvet_mod = load("velvet_noise", KERNEL_VELVET_NOISE_CU)?;
        let upmix_pae_mod = load("upmix_pae", KERNEL_UPMIX_PAE_CU)?;
        let magls_diffuse_mod = load("magls_diffuse", KERNEL_MAGLS_DIFFUSE_CU)?;
        let hoa_rotate_mod = load("hoa_rotate", KERNEL_HOA_ROTATE_CU)?;
        let hoa_bed_decode_mod = load("hoa_bed_decode", KERNEL_HOA_BED_DECODE_CU)?;
        let mastering_tp_mod = load("mastering_tp", KERNEL_MASTERING_TP_CU)?;
        let mastering_loudness_mod = load("mastering_loudness", KERNEL_MASTERING_LOUDNESS_CU)?;
        let mastering_limiter_mod = load("mastering_limiter", KERNEL_MASTERING_LIMITER_CU)?;
        // Dynamic shared-memory opt-in is a per-device hard limit (99 KiB on cc 12.0,
        // 64 KiB on sm_75). Query it instead of assuming the 48 KiB default.
        let max_dynamic_shared = ctx
            .attribute(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            )
            .map(|v| v.max(0) as usize)
            .unwrap_or(48 * 1024);

        // Opt the fused NTT kernel into the device's full dynamic shared-memory budget once.
        // Each launch requests only `n * 8` bytes through `LaunchConfig`; the attribute is a
        // per-function ceiling, and re-setting it on every hop serialized workers on driver
        // function state (the streaming UPOLA inverse never re-set it, so it was cheap).
        ntt_mod
            .load_function("abras_goldilocks_ntt_fused_inplace")
            .map_err(|e| format!("load goldilocks_ntt_fused_inplace: {e}"))?
            .set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                max_dynamic_shared as i32,
            )
            .map_err(|e| {
                format!("set fused ntt max dynamic shared ({max_dynamic_shared} B): {e}")
            })?;

        Ok(Self {
            info,
            compiled_arch: arch,
            ctx,
            instance_id: INSTANCE_COUNTER.fetch_add(1, Ordering::Relaxed),
            fdtd_mod,
            fdtd_rlc_mod,
            bem_mod,
            bem_aca_mod,
            bem_assemble_mod,
            ozaki2_mod,
            optq_mod,
            raytrace_mod,
            fft_mod,
            fft_dit_mod,
            ntt_mod,
            fdn_mod,
            nupola_mac_mod,
            pose_bus_mod,
            fdn_tail_mod,
            velvet_mod,
            upmix_pae_mod,
            magls_diffuse_mod,
            hoa_rotate_mod,
            hoa_bed_decode_mod,
            mastering_tp_mod,
            mastering_loudness_mod,
            mastering_limiter_mod,
            max_dynamic_shared,
        })
    }

    /// This thread's dedicated GPU state (stream + stream-ordered workspaces), created on
    /// first use.
    ///
    /// The registry is a thread-local map looked up without any cross-thread lock, so the
    /// hot path never contends on the runtime. The state is leaked (`&'static`) because it
    /// owns device buffers and a stream that must outlive every `CudaUpolaState` /
    /// `CudaBemOperator` created from it; the process-global runtime lives for the whole
    /// process anyway. Every worker thread therefore issues on its own
    /// `CU_STREAM_NON_BLOCKING` stream instead of serializing on one global stream.
    fn ts(&self) -> Result<&'static ThreadGpuState, String> {
        THREAD_GPU_STATE.with(|cell| {
            let mut map = cell.borrow_mut();
            if let Some(st) = map.get(&self.instance_id) {
                return Ok(*st);
            }
            let stream = self
                .ctx
                .new_stream()
                .map_err(|e| format!("create per-thread CUDA stream: {e}"))?;
            let st: &'static ThreadGpuState = Box::leak(Box::new(ThreadGpuState {
                stream,
                fft_twiddle_cache: Mutex::new(HashMap::new()),
                stockham_workspace: Mutex::new(HashMap::new()),
                fft_dit_twiddle_cache: Mutex::new(HashMap::new()),
                fft_dit_bitrev_cache: Mutex::new(HashMap::new()),
                fft_dit_workspace: Mutex::new(HashMap::new()),
                ntt_twiddle_cache: Mutex::new(HashMap::new()),
                ntt_fused_twiddle_cache: Mutex::new(HashMap::new()),
                ntt_workspace: Mutex::new(HashMap::new()),
                fn_cache: Mutex::new(HashMap::new()),
            }));
            map.insert(self.instance_id, st);
            Ok(st)
        })
    }

    /// Resolve (once per thread) and clone a kernel handle from `module`.
    ///
    /// `CudaFunction` is an immutable `(CUfunction, Arc<CudaModule>)` pair, so cloning is an
    /// atomic increment. The first resolution per thread still pays the driver call; every
    /// hop after that is a thread-local hash lookup.
    fn kernel(&self, module: &Arc<CudaModule>, name: &'static str) -> Result<CudaFunction, String> {
        let st = self.ts()?;
        let key = (Arc::as_ptr(module) as usize, name);
        let mut cache = st
            .fn_cache
            .lock()
            .map_err(|_| "kernel handle cache poisoned".to_string())?;
        if let Some(f) = cache.get(&key) {
            return Ok(f.clone());
        }
        let f = module
            .load_function(name)
            .map_err(|e| format!("load {name}: {e}"))?;
        cache.insert(key, f.clone());
        Ok(f)
    }

    /// Upload the Stockham twiddle stages for `(n, inverse)` exactly once per thread.
    ///
    /// The host-side twiddle expressions are unchanged from the previous per-call path
    /// (`ang = sign * 2*pi*q / (2m)`, `cos`/`sin`), so caching cannot change numerics; it only
    /// removes `2 * log2(n)` redundant htod copies per block.
    fn ensure_fft_twiddles(&self, n: usize, inverse: bool) -> Result<(), String> {
        let key = (n, inverse);
        let mut guard = self
            .ts()?
            .fft_twiddle_cache
            .lock()
            .map_err(|_| "fft twiddle cache poisoned".to_string())?;
        if guard.contains_key(&key) {
            return Ok(());
        }
        let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
        let half_n = n / 2;
        let mut stages: FftTwiddleStages = Vec::with_capacity(n.trailing_zeros() as usize);
        let mut m = half_n;
        while m >= 1 {
            let mut tw_re = Vec::with_capacity(m);
            let mut tw_im = Vec::with_capacity(m);
            for q in 0..m {
                let ang = sign * 2.0 * PI * (q as f64) / ((2 * m) as f64);
                tw_re.push(ang.cos());
                tw_im.push(ang.sin());
            }
            let d_re = self
                .ts()?
                .stream
                .clone_htod(&tw_re)
                .map_err(|e| format!("htod fft tw_re: {e}"))?;
            let d_im = self
                .ts()?
                .stream
                .clone_htod(&tw_im)
                .map_err(|e| format!("htod fft tw_im: {e}"))?;
            stages.push((d_re, d_im));
            m >>= 1;
        }
        guard.insert(key, stages);
        Ok(())
    }

    /// Build the CPU-order DIT bit-reversal permutation: `out[i] = in[bitrev[i]]`.
    ///
    /// Generated by the same recurrence as `FftPlan::new` (`j` carries the reversed
    /// index, advanced by XOR with descending bits). Exact integer work, no float.
    fn ensure_fft_dit_bitrev(&self, n: usize) -> Result<(), String> {
        let mut guard = self
            .ts()?
            .fft_dit_bitrev_cache
            .lock()
            .map_err(|_| "fft DIT bitrev cache poisoned".to_string())?;
        if guard.contains_key(&n) {
            return Ok(());
        }
        let table = fft_dit_bitrev(n);
        let dev = self
            .ts()?
            .stream
            .clone_htod(&table)
            .map_err(|e| format!("htod fft DIT bitrev: {e}"))?;
        guard.insert(n, dev);
        Ok(())
    }

    /// Upload the CPU-order DIT twiddle stages exactly once per `(n, inverse)`.
    ///
    /// Stage `s` has `half = 1 << s` entries `e^{-2πik/(2·half)}` (conjugate for the
    /// inverse), computed with the identical `step = 2π/len; ang = step·k; cos/sin`
    /// expression as `FftPlan::new`, so the device table is bit-identical to the CPU
    /// table — the CPU plan's GPU twin (and the `fft::tests` table-parity check) rely
    /// on that, not on the looser Stockham generator above.
    fn ensure_fft_dit_twiddles(
        &self,
        n: usize,
        inverse: bool,
        sabotage: FftDitSabotage,
    ) -> Result<(), String> {
        let key = (n, inverse, sabotage != FftDitSabotage::None);
        let mut guard = self
            .ts()?
            .fft_dit_twiddle_cache
            .lock()
            .map_err(|_| "fft DIT twiddle cache poisoned".to_string())?;
        if guard.contains_key(&key) {
            return Ok(());
        }
        let mut stages: FftTwiddleStages = Vec::with_capacity(n.trailing_zeros() as usize);
        let mut len = 2usize;
        while len <= n {
            let (tw_re, tw_im) = fft_dit_twiddle_stage(len, inverse, sabotage);
            let d_re = self
                .ts()?
                .stream
                .clone_htod(&tw_re)
                .map_err(|e| format!("htod fft DIT tw_re: {e}"))?;
            let d_im = self
                .ts()?
                .stream
                .clone_htod(&tw_im)
                .map_err(|e| format!("htod fft DIT tw_im: {e}"))?;
            stages.push((d_re, d_im));
            len <<= 1;
        }
        guard.insert(key, stages);
        Ok(())
    }

    /// Upload the Goldilocks NTT twiddle stages exactly once per `(n, direction, table)`.
    ///
    /// The tables come from [`crate::AbrasCudaRuntime`]-external `NttPlan`s and are already
    /// precomputed on the host; the fingerprint guards against silently reusing a cache entry
    /// for a different table of the same length. Each stage must hold exactly `1 << stage`
    /// entries: the multi-launch stage kernel reads `twiddles[j]` for `j < 1 << stage`, so a
    /// short table would be an out-of-bounds device read.
    fn ensure_ntt_twiddles(
        &self,
        n: usize,
        inverse: bool,
        twiddles: &[Vec<u64>],
    ) -> Result<(usize, bool, u64), String> {
        validate_ntt_twiddle_layout(twiddles)?;
        let key = ntt_twiddle_key(n, inverse, twiddles);
        let mut guard = self
            .ts()?
            .ntt_twiddle_cache
            .lock()
            .map_err(|_| "ntt twiddle cache poisoned".to_string())?;
        if let std::collections::hash_map::Entry::Vacant(entry) = guard.entry(key) {
            let mut stages: NttTwiddleStages = Vec::with_capacity(twiddles.len());
            for tw in twiddles {
                let d_tw = self
                    .ts()?
                    .stream
                    .clone_htod(tw.as_slice())
                    .map_err(|e| format!("htod ntt tw: {e}"))?;
                stages.push(d_tw);
            }
            entry.insert(stages);
        }
        Ok(key)
    }

    /// Concatenate one direction's per-stage twiddle tables into the single device buffer the
    /// fused kernel indexes (`stage s` at offset `(1 << s) - 1`), uploaded once per key.
    ///
    /// The concatenation is a pure layout change: every `u64` is copied verbatim from the
    /// `NttPlan` tables the multi-launch path uses, so the fused kernel reads exactly the
    /// same twiddle values.
    fn ensure_fused_ntt_twiddles(
        &self,
        n: usize,
        inverse: bool,
        twiddles: &[Vec<u64>],
    ) -> Result<(usize, bool, u64), String> {
        let log_n = n.trailing_zeros() as usize;
        if twiddles.len() != log_n {
            return Err("Goldilocks NTT twiddle stage count mismatch".into());
        }
        let mut flat = Vec::with_capacity(n.saturating_sub(1));
        for (stage, tw) in twiddles.iter().enumerate() {
            if tw.len() != (1usize << stage) {
                return Err(format!(
                    "Goldilocks NTT stage {stage} twiddle length {} != {}",
                    tw.len(),
                    1usize << stage
                ));
            }
            flat.extend_from_slice(tw);
        }
        if flat.len() != n - 1 {
            return Err(format!(
                "Goldilocks NTT twiddle concatenation length {} != {}",
                flat.len(),
                n - 1
            ));
        }
        let key = ntt_twiddle_key(n, inverse, twiddles);
        let mut guard = self
            .ts()?
            .ntt_fused_twiddle_cache
            .lock()
            .map_err(|_| "ntt fused twiddle cache poisoned".to_string())?;
        if let std::collections::hash_map::Entry::Vacant(entry) = guard.entry(key) {
            let d_tw = self
                .ts()?
                .stream
                .clone_htod(&flat)
                .map_err(|e| format!("htod fused ntt tw: {e}"))?;
            entry.insert(d_tw);
        }
        Ok(key)
    }

    /// Resolve which Tensor Core precision will execute on this GPU for a user request.
    pub fn active_precision(&self, requested: CudaTensorPrecision) -> CudaTensorPrecision {
        requested.resolve_for_arch(
            self.info.compute_capability.0,
            self.info.compute_capability.1,
            &self.compiled_arch,
        )
    }

    /// Execute the whole 3D SRL FDTD simulation on the GPU.
    /// Returns `out[receiver][step]`.
    ///
    /// Bit-identical to `FdtdSolver3d::simulate`: the kernel divides by `1 + g`
    /// per boundary voxel (`__ddiv_rn`) instead of multiplying by a host
    /// reciprocal, and mirrors the CPU interior stencil operand order.
    ///
    /// The per-step launch loop is the default. Two bit-identical
    /// temporal-blocked variants are opt-in: `ABRAS_FDTD_TB4=1` selects Tb=4
    /// (8 x 8 x 16 tile, 96 KiB shared, one block per SM) and
    /// `ABRAS_FDTD_TB2=1` selects Tb=2 (8 x 8 x 8 tile, 27 KiB shared, three
    /// blocks per SM). Measured at 256^3 x 1000 steps on sm_120: legacy 1.74 s,
    /// Tb=2 2.48 s (0.70x), Tb=4 4.14 s (0.42x); all four paths execute at the
    /// same ~9.8 G voxel-updates/s because 12 f64 ops/update at that rate is
    /// 57% of the device's measured 207 GFLOP/s f64 pipe, and the redundant
    /// halo only adds updates (Tb=2 1.48x, Tb=4 2.44x). Neither tiled variant
    /// is a production win on this GPU; see `bench_fdtd_temporal_blocking`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fdtd_3d_simulation(
        &self,
        p_prev: &[f64],
        p_curr: &[f64],
        nx: usize,
        ny: usize,
        nz: usize,
        lam2: f64,
        half_lam_beta: f64,
        rec_ids: &[usize],
        steps: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let tb2 = fdtd_tb2_enabled();
        let tb4 = fdtd_tb4_enabled();
        self.run_fdtd_3d_tb(
            p_prev,
            p_curr,
            nx,
            ny,
            nz,
            lam2,
            half_lam_beta,
            rec_ids,
            steps,
            fdtd_force_legacy() || !(tb2 || tb4),
            fdtd_tb_halo_sabotage(),
            if tb2 { 2 } else { 4 },
        )
        .map(|(out, _tiled_blocks)| out)
    }

    /// Tb=4 wrapper kept for the existing tests and benchmark:
    /// see [`Self::run_fdtd_3d_tb`].
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_fdtd_3d_simulation_path(
        &self,
        p_prev: &[f64],
        p_curr: &[f64],
        nx: usize,
        ny: usize,
        nz: usize,
        lam2: f64,
        half_lam_beta: f64,
        rec_ids: &[usize],
        steps: usize,
        force_legacy: bool,
        sabotage_halo: bool,
    ) -> Result<(Vec<Vec<f64>>, usize), String> {
        self.run_fdtd_3d_tb(
            p_prev,
            p_curr,
            nx,
            ny,
            nz,
            lam2,
            half_lam_beta,
            rec_ids,
            steps,
            force_legacy,
            sabotage_halo,
            4,
        )
    }

    /// Shared body of [`Self::run_fdtd_3d_simulation`].
    ///
    /// `force_legacy` runs the per-step reference path; `sabotage_halo` runs the
    /// temporal-blocked kernel with a stale temporal halo (test ablation);
    /// `tb_steps` selects the temporal-blocked variant: 4 = Tb=4 tile 8x8x16
    /// (96 KiB shared, one block per SM), 2 = Tb=2 tile 8x8x8 (27 KiB shared,
    /// three blocks per SM), 1 = Tb=4 slab with one step per launch (occupancy
    /// control, same 96 KiB structure as Tb=4). Other values are an error.
    /// Returns the receiver series and the number of temporal-blocked launches
    /// that actually ran (0 = legacy path).
    ///
    /// A shape the tiled kernel cannot take (fewer remaining steps than the
    /// variant's Tb) falls back to the per-step launch loop, never to a
    /// different result; the dynamic shared-memory opt-in must cover the slab.
    #[allow(clippy::too_many_arguments)]
    fn run_fdtd_3d_tb(
        &self,
        p_prev: &[f64],
        p_curr: &[f64],
        nx: usize,
        ny: usize,
        nz: usize,
        lam2: f64,
        half_lam_beta: f64,
        rec_ids: &[usize],
        steps: usize,
        force_legacy: bool,
        sabotage_halo: bool,
        tb_steps: usize,
    ) -> Result<(Vec<Vec<f64>>, usize), String> {
        // Must match the template instantiations in `kernels/fdtd_3d.cu`.
        const TB4_BX: usize = 8;
        const TB4_BY: usize = 8;
        const TB4_BZ: usize = 16;
        const TB4_SHARED_BYTES: usize = 2 * 16 * 16 * 24 * std::mem::size_of::<f64>();
        const TB2_BX: usize = 8;
        const TB2_BY: usize = 8;
        const TB2_BZ: usize = 8;
        const TB2_SHARED_BYTES: usize = 2 * 12 * 12 * 12 * std::mem::size_of::<f64>();
        const TB_THREADS: u32 = 512;
        let (bx, by, bz, shared_bytes, kernel_name) = match tb_steps {
            1 | 4 => (
                TB4_BX,
                TB4_BY,
                TB4_BZ,
                TB4_SHARED_BYTES,
                "abras_fdtd_3d_srl_step_tb4",
            ),
            2 => (
                TB2_BX,
                TB2_BY,
                TB2_BZ,
                TB2_SHARED_BYTES,
                "abras_fdtd_3d_srl_step_tb2",
            ),
            other => {
                return Err(format!(
                    "unsupported FDTD temporal-block depth {other} (expected 1, 2 or 4)"
                ));
            }
        };
        let tb_i = tb_steps as i32;

        let n = fdtd_grid_voxels(nx, ny, nz)?;
        if p_prev.len() != n || p_curr.len() != n {
            return Err("FDTD buffer size mismatch".into());
        }
        for &rid in rec_ids {
            if rid >= n {
                return Err(format!("receiver id {rid} is outside the {n}-voxel grid"));
            }
        }
        let n_rec = rec_ids.len();
        let ids_i32: Vec<i32> = rec_ids.iter().map(|&r| r as i32).collect();

        let mut d_prev = self
            .ts()?
            .stream
            .clone_htod(p_prev)
            .map_err(|e| format!("htod p_prev: {e}"))?;
        let mut d_curr = self
            .ts()?
            .stream
            .clone_htod(p_curr)
            .map_err(|e| format!("htod p_curr: {e}"))?;
        let mut d_next = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc p_next: {e}"))?;
        let d_rec = if n_rec == 0 {
            self.ts()?
                .stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| format!("alloc rec_ids: {e}"))?
        } else {
            self.ts()?
                .stream
                .clone_htod(&ids_i32)
                .map_err(|e| format!("htod rec_ids: {e}"))?
        };
        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(fdtd_output_len(steps, n_rec)?)
            .map_err(|e| format!("alloc rec_out: {e}"))?;

        let fn_step: CudaFunction = self
            .fdtd_mod
            .load_function("abras_fdtd_3d_srl_step")
            .map_err(|e| format!("load abras_fdtd_3d_srl_step: {e}"))?;
        let fn_rec: CudaFunction = self
            .fdtd_mod
            .load_function("abras_fdtd_record_receivers")
            .map_err(|e| format!("load abras_fdtd_record_receivers: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (
                (nx as u32).div_ceil(8),
                (ny as u32).div_ceil(8),
                (nz as u32).div_ceil(4),
            ),
            block_dim: (8, 8, 4),
            shared_mem_bytes: 0,
        };
        let rec_cfg = LaunchConfig {
            grid_dim: ((n_rec.max(1) as u32).div_ceil(32), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nx_i, ny_i, nz_i) = (nx as i32, ny as i32, nz as i32);
        let n_rec_i = n_rec as i32;

        // Temporal-blocked path: `tb_steps` steps per launch while the shape and
        // the device shared-memory budget allow it. Any remainder runs the
        // per-step loop below, so `steps` need not be a multiple of the variant.
        let tb_available =
            !force_legacy && steps >= tb_steps && self.max_dynamic_shared >= shared_bytes;
        let mut step_base = 0usize;
        let mut tiled_blocks = 0usize;
        let mut d_out_prev_store: Option<CudaSlice<f64>> = None;
        if tb_available {
            let fn_tb: CudaFunction = self
                .fdtd_mod
                .load_function(kernel_name)
                .map_err(|e| format!("load {kernel_name}: {e}"))?;
            fn_tb
                .set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    shared_bytes as i32,
                )
                .map_err(|e| format!("set fdtd tb max dynamic shared ({shared_bytes} B): {e}"))?;
            let tb_cfg = LaunchConfig {
                grid_dim: (
                    (nx as u32).div_ceil(bx as u32),
                    (ny as u32).div_ceil(by as u32),
                    (nz as u32).div_ceil(bz as u32),
                ),
                block_dim: (TB_THREADS, 1, 1),
                shared_mem_bytes: shared_bytes as u32,
            };
            d_out_prev_store = Some(
                self.ts()?
                    .stream
                    .alloc_zeros::<f64>(n)
                    .map_err(|e| format!("alloc p_out_prev: {e}"))?,
            );
            let sabotage_i = i32::from(sabotage_halo);
            while steps - step_base >= tb_steps {
                let step_base_i = step_base as i32;
                {
                    let d_out_prev = d_out_prev_store
                        .as_mut()
                        .expect("temporal-blocked output buffer allocated");
                    let mut builder = self.ts()?.stream.launch_builder(&fn_tb);
                    builder
                        .arg(&d_prev)
                        .arg(&d_curr)
                        .arg(&mut d_next)
                        .arg(&mut *d_out_prev)
                        .arg(&d_rec)
                        .arg(&mut d_out)
                        .arg(&nx_i)
                        .arg(&ny_i)
                        .arg(&nz_i)
                        .arg(&lam2)
                        .arg(&half_lam_beta)
                        .arg(&n_rec_i)
                        .arg(&step_base_i)
                        .arg(&sabotage_i)
                        .arg(&tb_i);
                    unsafe { builder.launch(tb_cfg) }.map_err(|e| {
                        format!("launch fdtd_3d tb{tb_steps} step base {step_base}: {e}")
                    })?;
                }
                // Rotate: the two just-written buffers become (prev, curr); the
                // old state buffers become the next launch's write targets.
                std::mem::swap(&mut d_prev, &mut d_next);
                std::mem::swap(
                    &mut d_curr,
                    d_out_prev_store
                        .as_mut()
                        .expect("temporal-blocked output buffer allocated"),
                );
                step_base += tb_steps;
                tiled_blocks += 1;
            }
        }

        for step in step_base..steps {
            if n_rec > 0 {
                let step_i = step as i32;
                let mut rec_b = self.ts()?.stream.launch_builder(&fn_rec);
                rec_b
                    .arg(&d_curr)
                    .arg(&d_rec)
                    .arg(&mut d_out)
                    .arg(&n_rec_i)
                    .arg(&step_i);
                unsafe { rec_b.launch(rec_cfg) }
                    .map_err(|e| format!("launch fdtd_record step {step}: {e}"))?;
            }
            let mut builder = self.ts()?.stream.launch_builder(&fn_step);
            builder
                .arg(&d_prev)
                .arg(&d_curr)
                .arg(&mut d_next)
                .arg(&nx_i)
                .arg(&ny_i)
                .arg(&nz_i)
                .arg(&lam2)
                .arg(&half_lam_beta);
            unsafe { builder.launch(cfg) }
                .map_err(|e| format!("launch fdtd_3d step {step}: {e}"))?;
            std::mem::swap(&mut d_prev, &mut d_curr);
            std::mem::swap(&mut d_curr, &mut d_next);
        }
        drop(d_out_prev_store);

        if n_rec == 0 || steps == 0 {
            return Ok((vec![vec![0.0; steps]; n_rec], tiled_blocks));
        }
        let host = self
            .ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh rec_out: {e}"))?;
        let mut out = vec![vec![0.0_f64; steps]; n_rec];
        for step in 0..steps {
            for (r, row) in out.iter_mut().enumerate() {
                row[step] = host[step * n_rec + r];
            }
        }
        Ok((out, tiled_blocks))
    }

    /// Execute the per-voxel constant-admittance FDTD boundary on the GPU.
    ///
    /// Bit-identical to `FdtdSolver3d::simulate_with_beta_map`: `p_prev` and
    /// `p_curr` are the fields at step 0 (the caller has already injected the
    /// source into `p_curr`), `beta_map[id]` is read on shell voxels only, and
    /// the returned `out[receiver][step]` records `p_curr` before each update.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fdtd_beta_map_simulation(
        &self,
        p_prev: &[f64],
        p_curr: &[f64],
        beta_map: &[f64],
        nx: usize,
        ny: usize,
        nz: usize,
        lam2: f64,
        lambda: f64,
        rec_ids: &[usize],
        steps: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let n = fdtd_grid_voxels(nx, ny, nz)?;
        if p_prev.len() != n || p_curr.len() != n {
            return Err("FDTD field buffer size mismatch".into());
        }
        if beta_map.len() != n {
            return Err("FDTD beta map size mismatch".into());
        }
        for &rid in rec_ids {
            if rid >= n {
                return Err(format!("receiver id {rid} is outside the {n}-voxel grid"));
            }
        }
        let n_rec = rec_ids.len();
        let ids_i32: Vec<i32> = rec_ids.iter().map(|&r| r as i32).collect();

        let mut d_prev = self
            .ts()?
            .stream
            .clone_htod(p_prev)
            .map_err(|e| format!("htod p_prev: {e}"))?;
        let mut d_curr = self
            .ts()?
            .stream
            .clone_htod(p_curr)
            .map_err(|e| format!("htod p_curr: {e}"))?;
        let mut d_next = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc p_next: {e}"))?;
        let d_beta = self
            .ts()?
            .stream
            .clone_htod(beta_map)
            .map_err(|e| format!("htod beta_map: {e}"))?;
        let d_rec = if n_rec == 0 {
            self.ts()?
                .stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| format!("alloc rec_ids: {e}"))?
        } else {
            self.ts()?
                .stream
                .clone_htod(&ids_i32)
                .map_err(|e| format!("htod rec_ids: {e}"))?
        };
        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(fdtd_output_len(steps, n_rec)?)
            .map_err(|e| format!("alloc rec_out: {e}"))?;

        let fn_step: CudaFunction = self
            .fdtd_rlc_mod
            .load_function("abras_fdtd_beta_map_step_f64")
            .map_err(|e| format!("load abras_fdtd_beta_map_step_f64: {e}"))?;
        let fn_rec: CudaFunction = self
            .fdtd_mod
            .load_function("abras_fdtd_record_receivers")
            .map_err(|e| format!("load abras_fdtd_record_receivers: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (
                (nx as u32).div_ceil(8),
                (ny as u32).div_ceil(8),
                (nz as u32).div_ceil(4),
            ),
            block_dim: (8, 8, 4),
            shared_mem_bytes: 0,
        };
        let rec_cfg = LaunchConfig {
            grid_dim: ((n_rec.max(1) as u32).div_ceil(32), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nx_i, ny_i, nz_i) = (nx as i32, ny as i32, nz as i32);
        let n_rec_i = n_rec as i32;
        for step in 0..steps {
            if n_rec > 0 {
                let step_i = step as i32;
                let mut rec_b = self.ts()?.stream.launch_builder(&fn_rec);
                rec_b
                    .arg(&d_curr)
                    .arg(&d_rec)
                    .arg(&mut d_out)
                    .arg(&n_rec_i)
                    .arg(&step_i);
                unsafe { rec_b.launch(rec_cfg) }
                    .map_err(|e| format!("launch fdtd_record step {step}: {e}"))?;
            }
            let mut builder = self.ts()?.stream.launch_builder(&fn_step);
            builder
                .arg(&d_curr)
                .arg(&d_prev)
                .arg(&mut d_next)
                .arg(&d_beta)
                .arg(&nx_i)
                .arg(&ny_i)
                .arg(&nz_i)
                .arg(&lam2)
                .arg(&lambda);
            unsafe { builder.launch(cfg) }
                .map_err(|e| format!("launch fdtd_beta_map step {step}: {e}"))?;
            std::mem::swap(&mut d_prev, &mut d_curr);
            std::mem::swap(&mut d_curr, &mut d_next);
        }

        if n_rec == 0 || steps == 0 {
            return Ok(vec![vec![0.0; steps]; n_rec]);
        }
        let host = self
            .ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh rec_out: {e}"))?;
        let mut out = vec![vec![0.0_f64; steps]; n_rec];
        for step in 0..steps {
            for (r, row) in out.iter_mut().enumerate() {
                row[step] = host[step * n_rec + r];
            }
        }
        Ok(out)
    }

    /// Execute the parallel-RLC FDTD boundary on the GPU.
    ///
    /// Bit-identical to `FdtdSolver3d::run_rlc`: `alpha`, `dc`, `d_s` and
    /// `f_per_s` are the same host-built material-major coefficients with row
    /// stride `mb` (only the first `mat_n_branches[mat]` entries of a material
    /// are live), branch state starts at zero, and `out[receiver][step]`
    /// records `p_curr` before each update.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fdtd_rlc_simulation(
        &self,
        p_prev: &[f64],
        p_curr: &[f64],
        material_of_voxel: &[i32],
        mat_n_branches: &[i32],
        alpha: &[f64],
        dc: &[f64],
        d_s: &[f64],
        f_per_s: &[f64],
        mb: usize,
        nx: usize,
        ny: usize,
        nz: usize,
        lam2: f64,
        lambda: f64,
        c_sound: f64,
        kdt: f64,
        rec_ids: &[usize],
        steps: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        let n = fdtd_grid_voxels(nx, ny, nz)?;
        if p_prev.len() != n || p_curr.len() != n {
            return Err("FDTD field buffer size mismatch".into());
        }
        if material_of_voxel.len() != n {
            return Err("FDTD material map size mismatch".into());
        }
        let mat_count = mat_n_branches.len();
        for (id, &mat) in material_of_voxel.iter().enumerate() {
            if mat < 0 || mat as usize >= mat_count {
                return Err(format!(
                    "voxel {id} maps to material {mat}, but only {mat_count} materials exist"
                ));
            }
        }
        // The kernel iterates `m < mat_n_branches[mat]` over material-major rows of
        // stride `mb`; a branch count outside `[0, mb]` reads past the row (and, for the
        // last material, past the whole coefficient array).
        for (mat, &nb) in mat_n_branches.iter().enumerate() {
            if nb < 0 || nb as usize > mb {
                return Err(format!(
                    "material {mat} declares {nb} branches, but the row stride is mb = {mb}"
                ));
            }
        }
        let coeff_len = mat_count
            .checked_mul(mb)
            .ok_or_else(|| "RLC coefficient material/branch count overflow".to_string())?;
        if alpha.len() != coeff_len
            || dc.len() != coeff_len
            || d_s.len() != coeff_len
            || f_per_s.len() != coeff_len
        {
            return Err("RLC coefficient array size mismatch (expected materials * mb)".into());
        }
        for &rid in rec_ids {
            if rid >= n {
                return Err(format!("receiver id {rid} is outside the {n}-voxel grid"));
            }
        }
        let n_rec = rec_ids.len();
        let ids_i32: Vec<i32> = rec_ids.iter().map(|&r| r as i32).collect();

        let mut d_prev = self
            .ts()?
            .stream
            .clone_htod(p_prev)
            .map_err(|e| format!("htod p_prev: {e}"))?;
        let mut d_curr = self
            .ts()?
            .stream
            .clone_htod(p_curr)
            .map_err(|e| format!("htod p_curr: {e}"))?;
        let mut d_next = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc p_next: {e}"))?;
        let d_mat = self
            .ts()?
            .stream
            .clone_htod(material_of_voxel)
            .map_err(|e| format!("htod material_of_voxel: {e}"))?;
        let d_nb = self
            .ts()?
            .stream
            .clone_htod(mat_n_branches)
            .map_err(|e| format!("htod mat_n_branches: {e}"))?;
        let d_alpha = self
            .ts()?
            .stream
            .clone_htod(alpha)
            .map_err(|e| format!("htod alpha: {e}"))?;
        let d_dc = self
            .ts()?
            .stream
            .clone_htod(dc)
            .map_err(|e| format!("htod dc: {e}"))?;
        let d_ds = self
            .ts()?
            .stream
            .clone_htod(d_s)
            .map_err(|e| format!("htod d_s: {e}"))?;
        let d_f = self
            .ts()?
            .stream
            .clone_htod(f_per_s)
            .map_err(|e| format!("htod f_per_s: {e}"))?;
        // `int idx = id * mb + m` inside the kernel: the whole branch state must stay
        // inside i32 indexing, not merely inside the host allocation.
        let state_len = n
            .checked_mul(mb)
            .filter(|&v| v <= i32::MAX as usize)
            .ok_or_else(|| "RLC branch state exceeds i32 kernel indexing".to_string())?
            .max(1);
        let mut d_v = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(state_len)
            .map_err(|e| format!("alloc v: {e}"))?;
        let mut d_g = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(state_len)
            .map_err(|e| format!("alloc g: {e}"))?;
        let d_rec = if n_rec == 0 {
            self.ts()?
                .stream
                .alloc_zeros::<i32>(1)
                .map_err(|e| format!("alloc rec_ids: {e}"))?
        } else {
            self.ts()?
                .stream
                .clone_htod(&ids_i32)
                .map_err(|e| format!("htod rec_ids: {e}"))?
        };
        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(fdtd_output_len(steps, n_rec)?)
            .map_err(|e| format!("alloc rec_out: {e}"))?;

        let fn_step: CudaFunction = self
            .fdtd_rlc_mod
            .load_function("abras_fdtd_rlc_step_f64")
            .map_err(|e| format!("load abras_fdtd_rlc_step_f64: {e}"))?;
        let fn_rec: CudaFunction = self
            .fdtd_mod
            .load_function("abras_fdtd_record_receivers")
            .map_err(|e| format!("load abras_fdtd_record_receivers: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (
                (nx as u32).div_ceil(8),
                (ny as u32).div_ceil(8),
                (nz as u32).div_ceil(4),
            ),
            block_dim: (8, 8, 4),
            shared_mem_bytes: 0,
        };
        let rec_cfg = LaunchConfig {
            grid_dim: ((n_rec.max(1) as u32).div_ceil(32), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nx_i, ny_i, nz_i) = (nx as i32, ny as i32, nz as i32);
        let mb_i = mb as i32;
        let n_rec_i = n_rec as i32;
        for step in 0..steps {
            if n_rec > 0 {
                let step_i = step as i32;
                let mut rec_b = self.ts()?.stream.launch_builder(&fn_rec);
                rec_b
                    .arg(&d_curr)
                    .arg(&d_rec)
                    .arg(&mut d_out)
                    .arg(&n_rec_i)
                    .arg(&step_i);
                unsafe { rec_b.launch(rec_cfg) }
                    .map_err(|e| format!("launch fdtd_record step {step}: {e}"))?;
            }
            let mut builder = self.ts()?.stream.launch_builder(&fn_step);
            builder
                .arg(&d_curr)
                .arg(&d_prev)
                .arg(&mut d_next)
                .arg(&d_mat)
                .arg(&d_nb)
                .arg(&d_alpha)
                .arg(&d_dc)
                .arg(&d_ds)
                .arg(&d_f)
                .arg(&mut d_v)
                .arg(&mut d_g)
                .arg(&nx_i)
                .arg(&ny_i)
                .arg(&nz_i)
                .arg(&mb_i)
                .arg(&lam2)
                .arg(&lambda)
                .arg(&c_sound)
                .arg(&kdt);
            unsafe { builder.launch(cfg) }
                .map_err(|e| format!("launch fdtd_rlc step {step}: {e}"))?;
            std::mem::swap(&mut d_prev, &mut d_curr);
            std::mem::swap(&mut d_curr, &mut d_next);
        }

        if n_rec == 0 || steps == 0 {
            return Ok(vec![vec![0.0; steps]; n_rec]);
        }
        let host = self
            .ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh rec_out: {e}"))?;
        let mut out = vec![vec![0.0_f64; steps]; n_rec];
        for step in 0..steps {
            for (r, row) in out.iter_mut().enumerate() {
                row[step] = host[step * n_rec + r];
            }
        }
        Ok(out)
    }

    /// Execute a zero-FMA complex Helmholtz BEM matrix-vector product `y = A * x` on the GPU.
    ///
    /// One-shot convenience wrapper around [`Self::bem_dense_operator`]; the cached
    /// operator path used by GMRES uploads the matrix once for the whole solve.
    ///
    /// **Verification-only.** No production caller: the live path is
    /// `bem.rs::matvec_exact_on_cuda` → [`Self::bem_dense_operator`] +
    /// [`CudaBemOperator::apply`], and the cached GMRES/ACA assembly. Consumer:
    /// the `abras-verify` check "Live GPU BEM complex matvec zero-FMA parity"
    /// (`crates/abras-verify/src/checks.rs`, `checks::cuda()`).
    pub fn run_bem_matvec(
        &self,
        mat_re: &[f64],
        mat_im: &[f64],
        x_re: &[f64],
        x_im: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = x_re.len();
        let mut op = self.bem_dense_operator(mat_re, mat_im, n)?;
        op.apply(x_re, x_im)
    }

    /// Build a cached dense complex BEM operator: uploads the `n x n` row-major matrix
    /// exactly once, then [`CudaBemOperator::apply`] only ships/receives `2n` doubles.
    pub fn bem_dense_operator(
        &self,
        mat_re: &[f64],
        mat_im: &[f64],
        n: usize,
    ) -> Result<CudaBemOperator, String> {
        if n == 0 || mat_re.len() != n * n || mat_im.len() != n * n {
            return Err("BEM matvec dimension mismatch".into());
        }
        let func = self
            .bem_mod
            .load_function("abras_bem_complex_matvec")
            .map_err(|e| format!("load abras_bem_complex_matvec: {e}"))?;
        let d_mat_re = self
            .ts()?
            .stream
            .clone_htod(mat_re)
            .map_err(|e| format!("htod mat_re: {e}"))?;
        let d_mat_im = self
            .ts()?
            .stream
            .clone_htod(mat_im)
            .map_err(|e| format!("htod mat_im: {e}"))?;
        let (d_xr, d_xi, d_yr, d_yi) = self.bem_io_buffers(n)?;
        Ok(CudaBemOperator {
            stream: self.ts()?.stream.clone(),
            n,
            d_xr,
            d_xi,
            d_yr,
            d_yi,
            kind: BemOperatorKind::Dense {
                d_mat_re,
                d_mat_im,
                func,
            },
            bem_mod: self.bem_mod.clone(),
        })
    }

    /// Assemble the dense BEM double-layer matrix on the device (W2-E opt-in path).
    ///
    /// Ships `(cen, nrm, area, diag)` — 64 B/element — plus `k`; the `n x n` complex
    /// matrix never crosses PCIe. The diagonal is bit-copied from `plan.diag`; every
    /// other entry is the ordered-op device evaluation of
    /// `helmholtz_dgreen_dny(k, x_i, y_j, n_j).scale(-area_j)` in the CPU association.
    /// Callers gate this behind `ABRAS_BEM_DEVICE_ASSEMBLY=1`; the returned operator is
    /// the ordinary [`BemOperatorKind::Dense`] matvec operator.
    pub fn bem_dense_operator_assembled(
        &self,
        plan: &bem_assemble::BemDenseAssemblyPlan,
    ) -> Result<CudaBemOperator, String> {
        self.bem_dense_operator_assembled_with_sabotage(
            plan,
            bem_assemble::BemAssemblySabotage::None,
        )
    }

    /// Test-only: assemble through a freshly compiled perturbed module. See
    /// [`bem_assemble::BemAssemblySabotage`]; never used by production code.
    #[doc(hidden)]
    pub fn bem_dense_operator_assembled_with_sabotage(
        &self,
        plan: &bem_assemble::BemDenseAssemblyPlan,
        mode: bem_assemble::BemAssemblySabotage,
    ) -> Result<CudaBemOperator, String> {
        plan.validate()?;
        let n = plan.n;
        let func = self
            .bem_mod
            .load_function("abras_bem_complex_matvec")
            .map_err(|e| format!("load abras_bem_complex_matvec: {e}"))?;
        let stream = self.ts()?.stream.clone();
        let d_cen = stream
            .clone_htod(&plan.cen)
            .map_err(|e| format!("htod cen: {e}"))?;
        let d_nrm = stream
            .clone_htod(&plan.nrm)
            .map_err(|e| format!("htod nrm: {e}"))?;
        let d_area = stream
            .clone_htod(&plan.area)
            .map_err(|e| format!("htod area: {e}"))?;
        let d_diag = stream
            .clone_htod(&plan.diag)
            .map_err(|e| format!("htod diag: {e}"))?;
        let mut d_mat_re = stream
            .alloc_zeros::<f64>(n * n)
            .map_err(|e| format!("alloc mat_re: {e}"))?;
        let mut d_mat_im = stream
            .alloc_zeros::<f64>(n * n)
            .map_err(|e| format!("alloc mat_im: {e}"))?;
        let module = match mode.define() {
            None => self.bem_assemble_mod.clone(),
            Some(define) => {
                let source = format!("{define}{KERNEL_BEM_ASSEMBLE_CU}");
                let ptx = compile_cu_to_ptx(
                    "bem_assemble_sabotage",
                    &source,
                    &self.compiled_arch,
                    false,
                )?;
                self.ctx
                    .load_module(Ptx::from_src(ptx))
                    .map_err(|e| format!("load sabotaged bem_assemble module: {e}"))?
            }
        };
        let assemble = module
            .load_function("abras_bem_dense_assemble")
            .map_err(|e| format!("load abras_bem_dense_assemble: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(32), (n as u32).div_ceil(8), 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let k = plan.k;
        let adjoint = i32::from(plan.adjoint);
        let n_i = n as i32;
        let mut builder = stream.launch_builder(&assemble);
        builder
            .arg(&d_cen)
            .arg(&d_nrm)
            .arg(&d_area)
            .arg(&d_diag)
            .arg(&k)
            .arg(&mut d_mat_re)
            .arg(&mut d_mat_im)
            .arg(&n_i)
            .arg(&adjoint);
        unsafe { builder.launch(cfg) }
            .map_err(|e| format!("launch abras_bem_dense_assemble: {e}"))?;
        let (d_xr, d_xi, d_yr, d_yi) = self.bem_io_buffers(n)?;
        Ok(CudaBemOperator {
            stream,
            n,
            d_xr,
            d_xi,
            d_yr,
            d_yi,
            kind: BemOperatorKind::Dense {
                d_mat_re,
                d_mat_im,
                func,
            },
            bem_mod: self.bem_mod.clone(),
        })
    }

    /// Test/verification only: evaluate the module's ordered-op f64 `sin`/`cos` on the
    /// device for an accuracy grid (host glibc reference vs device).
    #[doc(hidden)]
    pub fn bem_trig_probe(&self, xs: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        if xs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if xs.len() > i32::MAX as usize {
            return Err("bem trig probe: input exceeds the kernel's int indexing".into());
        }
        let stream = self.ts()?.stream.clone();
        let d_in = stream
            .clone_htod(xs)
            .map_err(|e| format!("htod trig in: {e}"))?;
        let mut d_s = stream
            .alloc_zeros::<f64>(xs.len())
            .map_err(|e| format!("alloc trig s: {e}"))?;
        let mut d_c = stream
            .alloc_zeros::<f64>(xs.len())
            .map_err(|e| format!("alloc trig c: {e}"))?;
        let func = self
            .bem_assemble_mod
            .load_function("abras_bem_trig_probe")
            .map_err(|e| format!("load abras_bem_trig_probe: {e}"))?;
        let n_i = xs.len() as i32;
        let cfg = LaunchConfig {
            grid_dim: ((xs.len() as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder.arg(&d_in).arg(&mut d_s).arg(&mut d_c).arg(&n_i);
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch abras_bem_trig_probe: {e}"))?;
        let s = stream
            .clone_dtoh(&d_s)
            .map_err(|e| format!("dtoh trig s: {e}"))?;
        let c = stream
            .clone_dtoh(&d_c)
            .map_err(|e| format!("dtoh trig c: {e}"))?;
        Ok((s, c))
    }

    /// Build a cached zero-FMA FMM BEM operator for one `(solver, k, adjoint)` solve.
    /// All interaction coefficients are uploaded once; `apply` does no host `O(n^2)` work.
    pub fn bem_fmm_operator(
        &self,
        plan: &BemFmmPlan,
        adjoint: bool,
    ) -> Result<CudaBemOperator, String> {
        validate_bem_fmm_plan(plan, adjoint)?;
        let (d_xr, d_xi, d_yr, d_yi) = self.bem_io_buffers(plan.n)?;
        let up = |v: &[f64], what: &str| -> Result<CudaSlice<f64>, String> {
            self.ts()?
                .stream
                .clone_htod(v)
                .map_err(|e| format!("htod {what}: {e}"))
        };
        let upi = |v: &[i32], what: &str| -> Result<CudaSlice<i32>, String> {
            self.ts()?
                .stream
                .clone_htod(v)
                .map_err(|e| format!("htod {what}: {e}"))
        };
        let level_ranges: Vec<(i32, i32)> = (0..plan.max_level + 1)
            .map(|l| {
                (
                    plan.level_offsets[l],
                    plan.level_offsets[l + 1] - plan.level_offsets[l],
                )
            })
            .collect();

        let kind = if adjoint {
            let fn_nodes = self
                .bem_mod
                .load_function("abras_bem_fmm_adjoint_nodes")
                .map_err(|e| format!("load abras_bem_fmm_adjoint_nodes: {e}"))?;
            let fn_push = self
                .bem_mod
                .load_function("abras_bem_fmm_adjoint_push")
                .map_err(|e| format!("load abras_bem_fmm_adjoint_push: {e}"))?;
            let fn_sources = self
                .bem_mod
                .load_function("abras_bem_fmm_adjoint_sources")
                .map_err(|e| format!("load abras_bem_fmm_adjoint_sources: {e}"))?;
            BemOperatorKind::FmmAdjoint(Box::new(BemFmmAdjointDevice {
                node_count: plan.node_count,
                level_ranges,
                d_src_scale: up(&plan.src_scale, "src_scale")?,
                d_src_nx: up(&plan.src_nx, "src_nx")?,
                d_src_ny: up(&plan.src_ny, "src_ny")?,
                d_src_nz: up(&plan.src_nz, "src_nz")?,
                d_src_leaf: upi(&plan.src_leaf, "src_leaf")?,
                d_child_start: upi(&plan.child_start, "child_start")?,
                d_children: upi(&plan.children, "children")?,
                d_level_nodes: upi(&plan.level_nodes, "level_nodes")?,
                d_diag: up(&plan.diag, "diag")?,
                d_a_src_start: upi(&plan.adj_src_start, "adj_src_start")?,
                d_a_src_i: upi(&plan.adj_src_i, "adj_src_i")?,
                d_a_src_cr: up(&plan.adj_src_cr, "adj_src_cr")?,
                d_a_src_ci: up(&plan.adj_src_ci, "adj_src_ci")?,
                d_a_node_start: upi(&plan.adj_node_start, "adj_node_start")?,
                d_a_node_i: upi(&plan.adj_node_i, "adj_node_i")?,
                d_a_node_sr: up(&plan.adj_node_sr, "adj_node_sr")?,
                d_a_node_si: up(&plan.adj_node_si, "adj_node_si")?,
                d_a_node_dx: up(&plan.adj_node_dx, "adj_node_dx")?,
                d_a_node_dy: up(&plan.adj_node_dy, "adj_node_dy")?,
                d_a_node_dz: up(&plan.adj_node_dz, "adj_node_dz")?,
                d_grad: self
                    .ts()?
                    .stream
                    .alloc_zeros::<f64>(6 * plan.node_count)
                    .map_err(|e| format!("alloc adjoint grad: {e}"))?,
                fn_nodes,
                fn_push,
                fn_sources,
            }))
        } else {
            let fn_upward = self
                .bem_mod
                .load_function("abras_bem_fmm_upward")
                .map_err(|e| format!("load abras_bem_fmm_upward: {e}"))?;
            let fn_forward = self
                .bem_mod
                .load_function("abras_bem_fmm_forward")
                .map_err(|e| format!("load abras_bem_fmm_forward: {e}"))?;
            BemOperatorKind::FmmForward(Box::new(BemFmmForwardDevice {
                level_ranges,
                d_src_scale: up(&plan.src_scale, "src_scale")?,
                d_src_nx: up(&plan.src_nx, "src_nx")?,
                d_src_ny: up(&plan.src_ny, "src_ny")?,
                d_src_nz: up(&plan.src_nz, "src_nz")?,
                d_child_start: upi(&plan.child_start, "child_start")?,
                d_children: upi(&plan.children, "children")?,
                d_leaf_start: upi(&plan.leaf_start, "leaf_start")?,
                d_leaf_src: upi(&plan.leaf_src, "leaf_src")?,
                d_level_nodes: upi(&plan.level_nodes, "level_nodes")?,
                d_diag: up(&plan.diag, "diag")?,
                d_mom: self
                    .ts()?
                    .stream
                    .alloc_zeros::<f64>(6 * plan.node_count)
                    .map_err(|e| format!("alloc fmm moments: {e}"))?,
                d_f_start: upi(&plan.fwd_start, "fwd_start")?,
                d_f_kind: upi(&plan.fwd_kind, "fwd_kind")?,
                d_f_index: upi(&plan.fwd_index, "fwd_index")?,
                d_f_a: up(&plan.fwd_a, "fwd_a")?,
                d_f_b: up(&plan.fwd_b, "fwd_b")?,
                d_f_dx: up(&plan.fwd_dx, "fwd_dx")?,
                d_f_dy: up(&plan.fwd_dy, "fwd_dy")?,
                d_f_dz: up(&plan.fwd_dz, "fwd_dz")?,
                fn_upward,
                fn_forward,
            }))
        };

        Ok(CudaBemOperator {
            stream: self.ts()?.stream.clone(),
            n: plan.n,
            d_xr,
            d_xi,
            d_yr,
            d_yi,
            kind,
            bem_mod: self.bem_mod.clone(),
        })
    }

    /// Build a cached zero-FMA ACA H-matrix BEM operator for one `(solver, k, adjoint)`
    /// solve. The factors, interaction lists and exact near-field coefficients are
    /// uploaded once; [`CudaBemOperator::apply`] only ships the `2n` vector components.
    ///
    /// The device arithmetic reproduces `AcaHMatrix::apply` bit for bit: the per-block
    /// reduction runs in its own kernel with the CPU's ascending accumulation, and the
    /// per-output-element kernel walks that element's blocks, then its near entries, in
    /// the same storage order.
    pub fn bem_aca_operator(&self, plan: &BemAcaPlan) -> Result<CudaBemOperator, String> {
        validate_bem_aca_plan(plan)?;
        let n = plan.n;
        let (d_xr, d_xi, d_yr, d_yi) = self.bem_io_buffers(n)?;
        let up = |v: &[f64], what: &str| -> Result<CudaSlice<f64>, String> {
            self.ts()?
                .stream
                .clone_htod(v)
                .map_err(|e| format!("htod {what}: {e}"))
        };
        let upi = |v: &[i32], what: &str| -> Result<CudaSlice<i32>, String> {
            self.ts()?
                .stream
                .clone_htod(v)
                .map_err(|e| format!("htod {what}: {e}"))
        };
        let fn_w = self
            .bem_aca_mod
            .load_function("abras_bem_aca_w")
            .map_err(|e| format!("load abras_bem_aca_w: {e}"))?;
        let fn_apply = self
            .bem_aca_mod
            .load_function("abras_bem_aca_apply")
            .map_err(|e| format!("load abras_bem_aca_apply: {e}"))?;
        let w_len = plan.w_value_len.max(1);
        let kind = BemOperatorKind::Aca(Box::new(BemAcaDevice {
            block_count: plan.block_count,
            d_diag: up(&plan.diag, "aca diag")?,
            d_w_rank: upi(&plan.w_rank, "aca w_rank")?,
            d_w_factor_off: upi(&plan.w_factor_off, "aca w_factor_off")?,
            d_w_index_start: upi(&plan.w_index_start, "aca w_index_start")?,
            d_w_index: upi(&plan.w_index, "aca w_index")?,
            d_w_factor_re: up(&plan.w_factor_re, "aca w_factor_re")?,
            d_w_factor_im: up(&plan.w_factor_im, "aca w_factor_im")?,
            d_w_value_off: upi(&plan.w_value_off, "aca w_value_off")?,
            d_entry_start: upi(&plan.entry_start, "aca entry_start")?,
            d_entry_rank: upi(&plan.entry_rank, "aca entry_rank")?,
            d_entry_factor: upi(&plan.entry_factor, "aca entry_factor")?,
            d_entry_stride: upi(&plan.entry_stride, "aca entry_stride")?,
            d_entry_w: upi(&plan.entry_w, "aca entry_w")?,
            d_apply_factor_re: up(&plan.apply_factor_re, "aca apply_factor_re")?,
            d_apply_factor_im: up(&plan.apply_factor_im, "aca apply_factor_im")?,
            d_near_start: upi(&plan.near_start, "aca near_start")?,
            d_near_index: upi(&plan.near_index, "aca near_index")?,
            d_near_cr: up(&plan.near_cr, "aca near_cr")?,
            d_near_ci: up(&plan.near_ci, "aca near_ci")?,
            d_w_re: self
                .ts()?
                .stream
                .alloc_zeros::<f64>(w_len)
                .map_err(|e| format!("alloc aca w_re: {e}"))?,
            d_w_im: self
                .ts()?
                .stream
                .alloc_zeros::<f64>(w_len)
                .map_err(|e| format!("alloc aca w_im: {e}"))?,
            fn_w,
            fn_apply,
        }));
        Ok(CudaBemOperator {
            stream: self.ts()?.stream.clone(),
            n,
            d_xr,
            d_xi,
            d_yr,
            d_yi,
            kind,
            bem_mod: self.bem_mod.clone(),
        })
    }

    /// One-shot ACA H-matrix matvec: build the cached operator, apply once, drop it.
    /// `plan.adjoint` selects the forward or exact-adjoint arithmetic.
    pub fn run_aca_matvec(
        &self,
        plan: &BemAcaPlan,
        x_re: &[f64],
        x_im: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let mut op = self.bem_aca_operator(plan)?;
        op.apply(x_re, x_im)
    }

    /// Assemble the exact closed-surface solid-angle diagonal on the GPU with a
    /// zero-FMA kernel (host precomputes nothing that depends on target/source pairs).
    /// Returns `None`-style errors so callers can fall back bit-identically to the CPU
    /// `par_map_indexed` assembly.
    pub fn bem_solid_angle_diag(
        &self,
        centroids: &[f64],
        normals: &[f64],
        areas: &[f64],
    ) -> Result<Vec<f64>, String> {
        let n = areas.len();
        if n == 0 || centroids.len() != 3 * n || normals.len() != 3 * n {
            return Err("BEM solid-angle dimension mismatch".into());
        }
        let d_cen = self
            .ts()?
            .stream
            .clone_htod(centroids)
            .map_err(|e| format!("htod centroids: {e}"))?;
        let d_nrm = self
            .ts()?
            .stream
            .clone_htod(normals)
            .map_err(|e| format!("htod normals: {e}"))?;
        let d_area = self
            .ts()?
            .stream
            .clone_htod(areas)
            .map_err(|e| format!("htod areas: {e}"))?;
        let mut d_diag = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc solid-angle diag: {e}"))?;
        let func = self
            .bem_mod
            .load_function("abras_bem_solid_angle_diag")
            .map_err(|e| format!("load abras_bem_solid_angle_diag: {e}"))?;
        let n_i = n as i32;
        let mut builder = self.ts()?.stream.launch_builder(&func);
        builder
            .arg(&d_cen)
            .arg(&d_nrm)
            .arg(&d_area)
            .arg(&mut d_diag)
            .arg(&n_i);
        unsafe { builder.launch(bem_grid(n)) }
            .map_err(|e| format!("launch solid-angle diag: {e}"))?;
        self.ts()?
            .stream
            .clone_dtoh(&d_diag)
            .map_err(|e| format!("dtoh solid-angle diag: {e}"))
    }

    fn bem_io_buffers(&self, n: usize) -> Result<BemIoBuffers, String> {
        let alloc = |what: &str| {
            self.ts()?
                .stream
                .alloc_zeros::<f64>(n)
                .map_err(|e| format!("alloc {what}: {e}"))
        };
        Ok((
            alloc("bem x_re")?,
            alloc("bem x_im")?,
            alloc("bem y_re")?,
            alloc("bem y_im")?,
        ))
    }

    /// Execute the full 4-stage device-side Ozaki-II CRT FP64-on-Tensor-Core GEMM `C = A * B`
    /// on the GPU:
    /// 1. Device FP64 exponent extraction + 20-moduli symmetric residue reduction,
    /// 2. Device precision packing (`NVFP4 Base-13` / `FP8 Base-16` / `INT8` / `FP16`),
    /// 3. Hardware Tensor Core MMA residue GEMM across all 20 moduli in parallel (`blockIdx.z`),
    /// 4. Exact 128-bit integer CRT reconstruction → zero-FMA IEEE-754 `f64`.
    ///
    /// Returns `(c_row_major, actual_precision_used)`.
    pub fn run_ozaki2_crt_gemm(
        &self,
        a_row_major: &[f64],
        b_row_major: &[f64],
        m: usize,
        k: usize,
        n: usize,
        requested_precision: CudaTensorPrecision,
    ) -> Result<(Vec<f64>, CudaTensorPrecision), String> {
        self.run_ozaki2_crt_gemm_impl(
            a_row_major,
            b_row_major,
            m,
            k,
            n,
            requested_precision,
            ozaki2_fused_pack_sabotage(),
        )
    }

    /// Test-only ablation for the fused-prologue parity harness (that harness lives in
    /// `abras-core`, whose test build links this crate without `cfg(test)`, so it passes
    /// the predicate explicitly). `fused_pack_sabotage` perturbs one nibble/byte in the
    /// fused packing, which must make the fused-vs-legacy `to_bits()` comparison fail.
    /// Production always calls [`Self::run_ozaki2_crt_gemm`], whose predicate is compiled
    /// to `false` outside `cfg(test)`, so no shipped build can perturb through the
    /// environment.
    // The ablation adds one argument to the 7-argument production signature.
    #[allow(clippy::too_many_arguments)]
    pub fn run_ozaki2_crt_gemm_with_fused_pack_sabotage(
        &self,
        a_row_major: &[f64],
        b_row_major: &[f64],
        m: usize,
        k: usize,
        n: usize,
        requested_precision: CudaTensorPrecision,
        fused_pack_sabotage: bool,
    ) -> Result<(Vec<f64>, CudaTensorPrecision), String> {
        self.run_ozaki2_crt_gemm_impl(
            a_row_major,
            b_row_major,
            m,
            k,
            n,
            requested_precision,
            fused_pack_sabotage,
        )
    }

    // The ablation adds one argument to the 7-argument production signature.
    #[allow(clippy::too_many_arguments)]
    fn run_ozaki2_crt_gemm_impl(
        &self,
        a_row_major: &[f64],
        b_row_major: &[f64],
        m: usize,
        k: usize,
        n: usize,
        requested_precision: CudaTensorPrecision,
        fused_pack_sabotage: bool,
    ) -> Result<(Vec<f64>, CudaTensorPrecision), String> {
        let (mk, kn) = ozaki2_gemm_dims(m, k, n, a_row_major.len(), b_row_major.len())?;
        let prec = self.active_precision(requested_precision);
        if m == 0 || n == 0 || k == 0 {
            return Ok((vec![0.0; m * n], prec));
        }

        // Prologue selection: the fused kernels (one per operand) extract the exponent,
        // reduce across the 20 moduli, and pack the MMA operand layout directly from
        // FP64, eliminating the `a_sym`/`b_sym` global write+read. `ABRAS_OZAKI2_LEGACY_PROLOGUE`
        // keeps the old scale_reduce + pack chain for parity testing; FP16 always uses it.
        let legacy_prologue = matches!(
            std::env::var("ABRAS_OZAKI2_LEGACY_PROLOGUE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        );
        let fused_prologue = !legacy_prologue
            && matches!(
                prec,
                CudaTensorPrecision::Nvfp4E2m1
                    | CudaTensorPrecision::Fp8E4m3
                    | CudaTensorPrecision::Int8
                    | CudaTensorPrecision::Auto
            );
        // Test-only perturbation of the fused packing (one nibble/byte per word); the
        // production entry point compiles the predicate to `false` outside `cfg(test)`.
        let pack_sabotage: i32 = i32::from(fused_pack_sabotage);
        let trace_launches = matches!(
            std::env::var("ABRAS_OZAKI2_TRACE_LAUNCHES").ok().as_deref(),
            Some("1") | Some("true")
        );
        let mut launches: u32 = 0;

        let shift_bits = ozaki2_shift_bits(k);
        let m_i = m as i32;
        let k_i = k as i32;
        let n_i = n as i32;
        // Every residue plane holds `m*k` / `n*k` bytes; the plane count multiplies the
        // buffer, so size it with checked arithmetic rather than an unchecked product.
        let a_sym_len = packed_word_count(OZAKI2_NMOD, mk, 1, "Ozaki-II A residue")?;
        let b_sym_len = packed_word_count(OZAKI2_NMOD, kn, 1, "Ozaki-II B residue")?;

        // Upload A and B once; Stages 1–4 stay strictly device-resident.
        let d_a = self
            .ts()?
            .stream
            .clone_htod(a_row_major)
            .map_err(|e| format!("htod A: {e}"))?;
        let d_b = self
            .ts()?
            .stream
            .clone_htod(b_row_major)
            .map_err(|e| format!("htod B: {e}"))?;
        let mut d_exp_a = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(m)
            .map_err(|e| format!("alloc exp_a: {e}"))?;
        let mut d_exp_b = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(n)
            .map_err(|e| format!("alloc exp_b: {e}"))?;
        // The legacy residue planes exist only when the legacy prologue runs; the fused
        // path packs straight from FP64 and never allocates them.
        let mut d_a_sym_opt: Option<CudaSlice<i8>> = None;
        let mut d_b_sym_opt: Option<CudaSlice<i8>> = None;

        // --- Stage 1 (legacy): Device FP64 exponent extraction + 20-moduli reduction ---
        if !fused_prologue {
            let mut d_a_sym = self
                .ts()?
                .stream
                .alloc_zeros::<i8>(a_sym_len)
                .map_err(|e| format!("alloc a_sym: {e}"))?;
            let mut d_b_sym = self
                .ts()?
                .stream
                .alloc_zeros::<i8>(b_sym_len)
                .map_err(|e| format!("alloc b_sym: {e}"))?;
            let fn_red_a = self
                .ozaki2_mod
                .load_function("abras_ozaki2_scale_reduce_a_f64")
                .map_err(|e| format!("load scale_reduce_a: {e}"))?;
            let fn_red_b = self
                .ozaki2_mod
                .load_function("abras_ozaki2_scale_reduce_b_f64")
                .map_err(|e| format!("load scale_reduce_b: {e}"))?;
            {
                let cfg_a = LaunchConfig {
                    grid_dim: ((m as u32).div_ceil(128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = self.ts()?.stream.launch_builder(&fn_red_a);
                b.arg(&d_a)
                    .arg(&mut d_exp_a)
                    .arg(&mut d_a_sym)
                    .arg(&m_i)
                    .arg(&k_i)
                    .arg(&shift_bits);
                unsafe { b.launch(cfg_a) }.map_err(|e| format!("launch scale_reduce_a: {e}"))?;
                launches += 1;
            }
            {
                let cfg_b = LaunchConfig {
                    grid_dim: ((n as u32).div_ceil(128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = self.ts()?.stream.launch_builder(&fn_red_b);
                b.arg(&d_b)
                    .arg(&mut d_exp_b)
                    .arg(&mut d_b_sym)
                    .arg(&k_i)
                    .arg(&n_i)
                    .arg(&shift_bits);
                unsafe { b.launch(cfg_b) }.map_err(|e| format!("launch scale_reduce_b: {e}"))?;
                launches += 1;
            }
            d_a_sym_opt = Some(d_a_sym);
            d_b_sym_opt = Some(d_b_sym);
        }

        let c_mod_len = packed_word_count(OZAKI2_NMOD, m, n, "Ozaki-II residue")?;
        let mut d_c_mod = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(c_mod_len)
            .map_err(|e| format!("alloc c_mod: {e}"))?;

        let m_pad = align_up(m, 32);
        let n_pad = align_up(n, 32);
        let m_pad_i = m_pad as i32;
        let n_pad_i = n_pad as i32;
        // 4-warp / 128-thread 32x32 shared-memory CTA config for NVFP4 & INT8
        let mma_cfg_32x32 = LaunchConfig {
            grid_dim: ((n_pad / 32) as u32, (m_pad / 32) as u32, OZAKI2_NMOD as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // 1-warp 16x8 CTA config for optional FP8 / FP16 paths
        let mma_cfg = LaunchConfig {
            grid_dim: ((n_pad / 8) as u32, (m_pad / 16) as u32, OZAKI2_NMOD as u32),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };

        // --- Stage 2 & 3: Precision Pack + Hardware Tensor Core MMA ---
        match prec {
            CudaTensorPrecision::Nvfp4E2m1 => {
                let k_pad = align_up(k, 64);
                let k_pad_i = k_pad as i32;
                let k_words = k_pad / 8;
                let k_tiles = k_pad / 64;

                let mut d_a_lo = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_words)
                    .map_err(|e| format!("alloc a_lo fp4: {e}"))?;
                let mut d_a_hi = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_words)
                    .map_err(|e| format!("alloc a_hi fp4: {e}"))?;
                let mut d_sfa = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_tiles)
                    .map_err(|e| format!("alloc sfa: {e}"))?;

                let mut d_b_lo = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_words)
                    .map_err(|e| format!("alloc b_lo fp4: {e}"))?;
                let mut d_b_hi = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_words)
                    .map_err(|e| format!("alloc b_hi fp4: {e}"))?;
                let mut d_sfb = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_tiles)
                    .map_err(|e| format!("alloc sfb: {e}"))?;

                if fused_prologue {
                    // One fused launch per operand: exponent + reduction + pack, no
                    // `a_sym`/`b_sym` global round-trip.
                    let fn_fused = self
                        .ozaki2_mod
                        .load_function("abras_ozaki2_pack_nvfp4_fused_f64")
                        .map_err(|e| format!("load pack_nvfp4_fused: {e}"))?;
                    let transposed_a: i32 = 0; // A is row-major [m][k]
                    let transposed_b: i32 = 1; // B is [k][n], column-strided
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (m as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_fused);
                        b.arg(&d_a)
                            .arg(&transposed_a)
                            .arg(&mut d_exp_a)
                            .arg(&mut d_a_lo)
                            .arg(&mut d_a_hi)
                            .arg(&mut d_sfa)
                            .arg(&m_i)
                            .arg(&k_i)
                            .arg(&m_pad_i)
                            .arg(&k_pad_i)
                            .arg(&shift_bits)
                            .arg(&pack_sabotage);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_nvfp4_fused A: {e}"))?;
                        launches += 1;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (n as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_fused);
                        b.arg(&d_b)
                            .arg(&transposed_b)
                            .arg(&mut d_exp_b)
                            .arg(&mut d_b_lo)
                            .arg(&mut d_b_hi)
                            .arg(&mut d_sfb)
                            .arg(&n_i)
                            .arg(&k_i)
                            .arg(&n_pad_i)
                            .arg(&k_pad_i)
                            .arg(&shift_bits)
                            .arg(&pack_sabotage);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_nvfp4_fused B: {e}"))?;
                        launches += 1;
                    }
                } else {
                    let d_a_sym = d_a_sym_opt
                        .as_ref()
                        .ok_or_else(|| "Ozaki-II legacy A residues missing".to_string())?;
                    let d_b_sym = d_b_sym_opt
                        .as_ref()
                        .ok_or_else(|| "Ozaki-II legacy B residues missing".to_string())?;
                    let fn_pack = self
                        .ozaki2_mod
                        .load_function("abras_ozaki2_pack_nvfp4_base13")
                        .map_err(|e| format!("load pack_nvfp4: {e}"))?;
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (
                                (k_words as u32).div_ceil(16),
                                (m_pad as u32).div_ceil(16),
                                OZAKI2_NMOD as u32,
                            ),
                            block_dim: (16, 16, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                        b.arg(d_a_sym)
                            .arg(&mut d_a_lo)
                            .arg(&mut d_a_hi)
                            .arg(&mut d_sfa)
                            .arg(&m_i)
                            .arg(&k_i)
                            .arg(&m_pad_i)
                            .arg(&k_pad_i);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_nvfp4 A: {e}"))?;
                        launches += 1;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (
                                (k_words as u32).div_ceil(16),
                                (n_pad as u32).div_ceil(16),
                                OZAKI2_NMOD as u32,
                            ),
                            block_dim: (16, 16, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                        b.arg(d_b_sym)
                            .arg(&mut d_b_lo)
                            .arg(&mut d_b_hi)
                            .arg(&mut d_sfb)
                            .arg(&n_i)
                            .arg(&k_i)
                            .arg(&n_pad_i)
                            .arg(&k_pad_i);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_nvfp4 B: {e}"))?;
                        launches += 1;
                    }
                }

                let fn_mma = self
                    .ozaki2_mod
                    .load_function("abras_ozaki2_nvfp4_mma_residue_gemm")
                    .map_err(|e| format!("load nvfp4_mma: {e}"))?;
                let mut b = self.ts()?.stream.launch_builder(&fn_mma);
                b.arg(&d_a_lo)
                    .arg(&d_a_hi)
                    .arg(&d_b_lo)
                    .arg(&d_b_hi)
                    .arg(&d_sfa)
                    .arg(&d_sfb)
                    .arg(&mut d_c_mod)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&m_pad_i)
                    .arg(&n_pad_i)
                    .arg(&k_pad_i);
                unsafe { b.launch(mma_cfg_32x32) }.map_err(|e| format!("launch nvfp4_mma: {e}"))?;
                launches += 1;
            }
            CudaTensorPrecision::Fp8E4m3 => {
                let k_pad = align_up(k, 32);
                let k_pad_i = k_pad as i32;
                let k_words = k_pad / 4;

                let mut d_a_lo = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_words)
                    .map_err(|e| format!("alloc a_lo fp8: {e}"))?;
                let mut d_a_hi = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_words)
                    .map_err(|e| format!("alloc a_hi fp8: {e}"))?;
                let mut d_b_lo = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_words)
                    .map_err(|e| format!("alloc b_lo fp8: {e}"))?;
                let mut d_b_hi = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_words)
                    .map_err(|e| format!("alloc b_hi fp8: {e}"))?;

                if fused_prologue {
                    let fn_fused = self
                        .ozaki2_mod
                        .load_function("abras_ozaki2_pack_fp8_fused_f64")
                        .map_err(|e| format!("load pack_fp8_fused: {e}"))?;
                    let transposed_a: i32 = 0;
                    let transposed_b: i32 = 1;
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (m as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_fused);
                        b.arg(&d_a)
                            .arg(&transposed_a)
                            .arg(&mut d_exp_a)
                            .arg(&mut d_a_lo)
                            .arg(&mut d_a_hi)
                            .arg(&m_i)
                            .arg(&k_i)
                            .arg(&m_pad_i)
                            .arg(&k_pad_i)
                            .arg(&shift_bits)
                            .arg(&pack_sabotage);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_fp8_fused A: {e}"))?;
                        launches += 1;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (n as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_fused);
                        b.arg(&d_b)
                            .arg(&transposed_b)
                            .arg(&mut d_exp_b)
                            .arg(&mut d_b_lo)
                            .arg(&mut d_b_hi)
                            .arg(&n_i)
                            .arg(&k_i)
                            .arg(&n_pad_i)
                            .arg(&k_pad_i)
                            .arg(&shift_bits)
                            .arg(&pack_sabotage);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_fp8_fused B: {e}"))?;
                        launches += 1;
                    }
                } else {
                    let d_a_sym = d_a_sym_opt
                        .as_ref()
                        .ok_or_else(|| "Ozaki-II legacy A residues missing".to_string())?;
                    let d_b_sym = d_b_sym_opt
                        .as_ref()
                        .ok_or_else(|| "Ozaki-II legacy B residues missing".to_string())?;
                    let fn_pack = self
                        .ozaki2_mod
                        .load_function("abras_ozaki2_pack_fp8_base16")
                        .map_err(|e| format!("load pack_fp8: {e}"))?;
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (
                                (k_words as u32).div_ceil(16),
                                (m_pad as u32).div_ceil(16),
                                OZAKI2_NMOD as u32,
                            ),
                            block_dim: (16, 16, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                        b.arg(d_a_sym)
                            .arg(&mut d_a_lo)
                            .arg(&mut d_a_hi)
                            .arg(&m_i)
                            .arg(&k_i)
                            .arg(&m_pad_i)
                            .arg(&k_pad_i);
                        unsafe { b.launch(cfg) }.map_err(|e| format!("launch pack_fp8 A: {e}"))?;
                        launches += 1;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (
                                (k_words as u32).div_ceil(16),
                                (n_pad as u32).div_ceil(16),
                                OZAKI2_NMOD as u32,
                            ),
                            block_dim: (16, 16, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                        b.arg(d_b_sym)
                            .arg(&mut d_b_lo)
                            .arg(&mut d_b_hi)
                            .arg(&n_i)
                            .arg(&k_i)
                            .arg(&n_pad_i)
                            .arg(&k_pad_i);
                        unsafe { b.launch(cfg) }.map_err(|e| format!("launch pack_fp8 B: {e}"))?;
                        launches += 1;
                    }
                }

                let fn_mma = self
                    .ozaki2_mod
                    .load_function("abras_ozaki2_fp8_mma_residue_gemm")
                    .map_err(|e| format!("load fp8_mma: {e}"))?;
                let mut b = self.ts()?.stream.launch_builder(&fn_mma);
                b.arg(&d_a_lo)
                    .arg(&d_a_hi)
                    .arg(&d_b_lo)
                    .arg(&d_b_hi)
                    .arg(&mut d_c_mod)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&m_pad_i)
                    .arg(&n_pad_i)
                    .arg(&k_pad_i);
                unsafe { b.launch(mma_cfg) }.map_err(|e| format!("launch fp8_mma: {e}"))?;
                launches += 1;
            }
            CudaTensorPrecision::Int8 | CudaTensorPrecision::Auto => {
                let k_pad = align_up(k, 32);
                let k_pad_i = k_pad as i32;
                let k_words = k_pad / 4;

                let mut d_a_i8 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_words)
                    .map_err(|e| format!("alloc a_i8: {e}"))?;
                let mut d_b_i8 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_words)
                    .map_err(|e| format!("alloc b_i8: {e}"))?;

                if fused_prologue {
                    let fn_fused = self
                        .ozaki2_mod
                        .load_function("abras_ozaki2_pack_int8_fused_f64")
                        .map_err(|e| format!("load pack_int8_fused: {e}"))?;
                    let transposed_a: i32 = 0;
                    let transposed_b: i32 = 1;
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (m as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_fused);
                        b.arg(&d_a)
                            .arg(&transposed_a)
                            .arg(&mut d_exp_a)
                            .arg(&mut d_a_i8)
                            .arg(&m_i)
                            .arg(&k_i)
                            .arg(&m_pad_i)
                            .arg(&k_pad_i)
                            .arg(&shift_bits)
                            .arg(&pack_sabotage);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_int8_fused A: {e}"))?;
                        launches += 1;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (n as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_fused);
                        b.arg(&d_b)
                            .arg(&transposed_b)
                            .arg(&mut d_exp_b)
                            .arg(&mut d_b_i8)
                            .arg(&n_i)
                            .arg(&k_i)
                            .arg(&n_pad_i)
                            .arg(&k_pad_i)
                            .arg(&shift_bits)
                            .arg(&pack_sabotage);
                        unsafe { b.launch(cfg) }
                            .map_err(|e| format!("launch pack_int8_fused B: {e}"))?;
                        launches += 1;
                    }
                } else {
                    let d_a_sym = d_a_sym_opt
                        .as_ref()
                        .ok_or_else(|| "Ozaki-II legacy A residues missing".to_string())?;
                    let d_b_sym = d_b_sym_opt
                        .as_ref()
                        .ok_or_else(|| "Ozaki-II legacy B residues missing".to_string())?;
                    let fn_pack = self
                        .ozaki2_mod
                        .load_function("abras_ozaki2_pack_int8")
                        .map_err(|e| format!("load pack_int8: {e}"))?;
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (
                                (k_words as u32).div_ceil(16),
                                (m_pad as u32).div_ceil(16),
                                OZAKI2_NMOD as u32,
                            ),
                            block_dim: (16, 16, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                        b.arg(d_a_sym)
                            .arg(&mut d_a_i8)
                            .arg(&m_i)
                            .arg(&k_i)
                            .arg(&m_pad_i)
                            .arg(&k_pad_i);
                        unsafe { b.launch(cfg) }.map_err(|e| format!("launch pack_int8 A: {e}"))?;
                        launches += 1;
                    }
                    {
                        let cfg = LaunchConfig {
                            grid_dim: (
                                (k_words as u32).div_ceil(16),
                                (n_pad as u32).div_ceil(16),
                                OZAKI2_NMOD as u32,
                            ),
                            block_dim: (16, 16, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                        b.arg(d_b_sym)
                            .arg(&mut d_b_i8)
                            .arg(&n_i)
                            .arg(&k_i)
                            .arg(&n_pad_i)
                            .arg(&k_pad_i);
                        unsafe { b.launch(cfg) }.map_err(|e| format!("launch pack_int8 B: {e}"))?;
                        launches += 1;
                    }
                }

                let fn_mma = self
                    .ozaki2_mod
                    .load_function("abras_ozaki2_int8_mma_residue_gemm")
                    .map_err(|e| format!("load int8_mma: {e}"))?;
                let mut b = self.ts()?.stream.launch_builder(&fn_mma);
                b.arg(&d_a_i8)
                    .arg(&d_b_i8)
                    .arg(&mut d_c_mod)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&m_pad_i)
                    .arg(&n_pad_i)
                    .arg(&k_pad_i);
                unsafe { b.launch(mma_cfg_32x32) }.map_err(|e| format!("launch int8_mma: {e}"))?;
                launches += 1;
            }
            CudaTensorPrecision::Fp16 => {
                // FP16 keeps the legacy scale_reduce + pack prologue (fused_prologue is
                // false for this arm, so Stage 1 above always allocated the residues).
                let d_a_sym = d_a_sym_opt
                    .as_ref()
                    .ok_or_else(|| "Ozaki-II legacy A residues missing".to_string())?;
                let d_b_sym = d_b_sym_opt
                    .as_ref()
                    .ok_or_else(|| "Ozaki-II legacy B residues missing".to_string())?;
                let k_pad = align_up(k, 16);
                let k_pad_i = k_pad as i32;
                let k_words = k_pad / 2;

                let mut d_a_f16 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * m_pad * k_words)
                    .map_err(|e| format!("alloc a_f16: {e}"))?;
                let mut d_b_f16 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(OZAKI2_NMOD * n_pad * k_words)
                    .map_err(|e| format!("alloc b_f16: {e}"))?;

                let fn_pack = self
                    .ozaki2_mod
                    .load_function("abras_ozaki2_pack_fp16")
                    .map_err(|e| format!("load pack_fp16: {e}"))?;
                {
                    let cfg = LaunchConfig {
                        grid_dim: (
                            (k_words as u32).div_ceil(16),
                            (m_pad as u32).div_ceil(16),
                            OZAKI2_NMOD as u32,
                        ),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                    b.arg(d_a_sym)
                        .arg(&mut d_a_f16)
                        .arg(&m_i)
                        .arg(&k_i)
                        .arg(&m_pad_i)
                        .arg(&k_pad_i);
                    unsafe { b.launch(cfg) }.map_err(|e| format!("launch pack_fp16 A: {e}"))?;
                    launches += 1;
                }
                {
                    let cfg = LaunchConfig {
                        grid_dim: (
                            (k_words as u32).div_ceil(16),
                            (n_pad as u32).div_ceil(16),
                            OZAKI2_NMOD as u32,
                        ),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                    b.arg(d_b_sym)
                        .arg(&mut d_b_f16)
                        .arg(&n_i)
                        .arg(&k_i)
                        .arg(&n_pad_i)
                        .arg(&k_pad_i);
                    unsafe { b.launch(cfg) }.map_err(|e| format!("launch pack_fp16 B: {e}"))?;
                    launches += 1;
                }

                let fn_mma = self
                    .ozaki2_mod
                    .load_function("abras_ozaki2_fp16_mma_residue_gemm")
                    .map_err(|e| format!("load fp16_mma: {e}"))?;
                let mut b = self.ts()?.stream.launch_builder(&fn_mma);
                b.arg(&d_a_f16)
                    .arg(&d_b_f16)
                    .arg(&mut d_c_mod)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&m_pad_i)
                    .arg(&n_pad_i)
                    .arg(&k_pad_i);
                unsafe { b.launch(mma_cfg) }.map_err(|e| format!("launch fp16_mma: {e}"))?;
                launches += 1;
            }
        }

        // --- Stage 4: Exact 128-bit integer CRT reconstruction → zero-FMA IEEE-754 f64 ---
        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(m * n)
            .map_err(|e| format!("alloc out_f64: {e}"))?;
        let fn_crt = self
            .ozaki2_mod
            .load_function("abras_ozaki2_crt_reconstruct_u128_f64")
            .map_err(|e| format!("load crt_reconstruct_u128: {e}"))?;
        let crt_cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.ts()?.stream.launch_builder(&fn_crt);
        b.arg(&d_c_mod)
            .arg(&d_exp_a)
            .arg(&d_exp_b)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&shift_bits);
        unsafe { b.launch(crt_cfg) }.map_err(|e| format!("launch crt_reconstruct_u128: {e}"))?;
        launches += 1;

        if trace_launches {
            eprintln!(
                "OZAKI2_LAUNCHES total={launches} fused_prologue={fused_prologue} \
                 precision={prec:?} shape={m}x{k}x{n}"
            );
        }

        let out = self
            .ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh out_f64: {e}"))?;
        Ok((out, prec))
    }

    /// Execute the paper's optimal-Q Ozaki-II INT8 pipeline (arXiv:2609.37693).
    ///
    /// Runs `Q = sched.moduli().len()` one-limb INT8 GEMMs (one per channel),
    /// combines each channel's exact integer dot product with the reduce-then-
    /// combine epilogue (`residue = weight * dot mod m`), and reconstructs FP64
    /// with the exact 128-bit CRT. Every schedule-dependent constant is a
    /// runtime argument, unlike [`Self::run_ozaki2_crt_gemm`]'s fixed 20-modulus
    /// set. Exactness conditions are those of the paper: the CRT window
    /// `prod(moduli) > 2 k (2^53 - 1)^2` and the per-accumulator bound; the
    /// caller must ensure `k <= K_max` of the schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn run_ozaki2_optimal_int8_gemm(
        &self,
        a_row_major: &[f64],
        b_row_major: &[f64],
        m: usize,
        k: usize,
        n: usize,
        sched: &Ozaki2OptimalInt8Schedule,
    ) -> Result<Vec<f64>, String> {
        let (mk, kn) = ozaki2_gemm_dims(m, k, n, a_row_major.len(), b_row_major.len())?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(vec![0.0; m * n]);
        }
        if sched.moduli.is_empty() {
            return Err("optimal-Q Ozaki-II schedule has no channels".into());
        }
        let nch = sched.moduli.len();
        let nch_i = nch as i32;
        let nch_u32 = nch as u32;
        let shift_bits = ozaki2_shift_bits(k);
        let m_i = m as i32;
        let k_i = k as i32;
        let n_i = n as i32;

        let d_a = self
            .ts()?
            .stream
            .clone_htod(a_row_major)
            .map_err(|e| format!("htod A: {e}"))?;
        let d_b = self
            .ts()?
            .stream
            .clone_htod(b_row_major)
            .map_err(|e| format!("htod B: {e}"))?;
        let mut d_exp_a = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(m)
            .map_err(|e| format!("alloc exp_a: {e}"))?;
        let mut d_exp_b = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(n)
            .map_err(|e| format!("alloc exp_b: {e}"))?;
        let mut d_q_a = self
            .ts()?
            .stream
            .alloc_zeros::<i64>(mk)
            .map_err(|e| format!("alloc q_a: {e}"))?;
        let mut d_q_b = self
            .ts()?
            .stream
            .alloc_zeros::<i64>(kn)
            .map_err(|e| format!("alloc q_b: {e}"))?;

        // --- Stage 1: FP64 exponent extraction + exact 53-bit integer scaling ---
        let fn_red_a = self
            .optq_mod
            .load_function("abras_optq_scale_reduce_a_f64")
            .map_err(|e| format!("load optq scale_reduce_a: {e}"))?;
        let fn_red_b = self
            .optq_mod
            .load_function("abras_optq_scale_reduce_b_f64")
            .map_err(|e| format!("load optq scale_reduce_b: {e}"))?;
        {
            let cfg = LaunchConfig {
                grid_dim: ((m as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.ts()?.stream.launch_builder(&fn_red_a);
            b.arg(&d_a)
                .arg(&mut d_exp_a)
                .arg(&mut d_q_a)
                .arg(&m_i)
                .arg(&k_i)
                .arg(&shift_bits);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq scale_reduce_a: {e}"))?;
        }
        {
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.ts()?.stream.launch_builder(&fn_red_b);
            b.arg(&d_b)
                .arg(&mut d_exp_b)
                .arg(&mut d_q_b)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&shift_bits);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq scale_reduce_b: {e}"))?;
        }

        // Schedule tables: moduli, unit one-limb weights, plane offsets, CRT constants.
        let d_moduli = self
            .ts()?
            .stream
            .clone_htod(sched.moduli.as_slice())
            .map_err(|e| format!("htod optq moduli: {e}"))?;
        let weights = vec![1i32; nch];
        let d_weights = self
            .ts()?
            .stream
            .clone_htod(weights.as_slice())
            .map_err(|e| format!("htod optq weights: {e}"))?;
        let plane_off: Vec<i32> = (0..nch_i).collect();
        let d_plane_off = self
            .ts()?
            .stream
            .clone_htod(plane_off.as_slice())
            .map_err(|e| format!("htod optq plane_off: {e}"))?;
        let d_crt_inv = self
            .ts()?
            .stream
            .clone_htod(sched.crt_inv.as_slice())
            .map_err(|e| format!("htod optq crt_inv: {e}"))?;
        let d_mdiv_lo = self
            .ts()?
            .stream
            .clone_htod(sched.mdiv_lo.as_slice())
            .map_err(|e| format!("htod optq mdiv_lo: {e}"))?;
        let d_mdiv_hi = self
            .ts()?
            .stream
            .clone_htod(sched.mdiv_hi.as_slice())
            .map_err(|e| format!("htod optq mdiv_hi: {e}"))?;

        let m_pad = align_up(m, 32);
        let n_pad = align_up(n, 32);
        let k_pad = align_up(k, 32);
        let k_words = k_pad / 4;
        let m_pad_i = m_pad as i32;
        let n_pad_i = n_pad as i32;
        let k_pad_i = k_pad as i32;

        let a_pack_len = packed_word_count(nch, m_pad, k_words, "optimal-Q Ozaki-II A")?;
        let b_pack_len = packed_word_count(nch, n_pad, k_words, "optimal-Q Ozaki-II B")?;
        let mut d_a_i8 = self
            .ts()?
            .stream
            .alloc_zeros::<u32>(a_pack_len)
            .map_err(|e| format!("alloc optq a_i8: {e}"))?;
        let mut d_b_i8 = self
            .ts()?
            .stream
            .alloc_zeros::<u32>(b_pack_len)
            .map_err(|e| format!("alloc optq b_i8: {e}"))?;

        // --- Stage 2: one-limb balanced-residue packing, all channels at once ---
        let fn_pack = self
            .optq_mod
            .load_function("abras_optq_pack_int8")
            .map_err(|e| format!("load optq pack_int8: {e}"))?;
        {
            let cfg = LaunchConfig {
                grid_dim: (
                    (k_words as u32).div_ceil(16),
                    (m_pad as u32).div_ceil(16),
                    nch_u32,
                ),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.ts()?.stream.launch_builder(&fn_pack);
            b.arg(&d_q_a)
                .arg(&d_moduli)
                .arg(&d_plane_off)
                .arg(&mut d_a_i8)
                .arg(&m_i)
                .arg(&k_i)
                .arg(&m_pad_i)
                .arg(&k_pad_i)
                .arg(&nch_i);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq pack A: {e}"))?;
        }
        {
            let cfg = LaunchConfig {
                grid_dim: (
                    (k_words as u32).div_ceil(16),
                    (n_pad as u32).div_ceil(16),
                    nch_u32,
                ),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.ts()?.stream.launch_builder(&fn_pack);
            b.arg(&d_q_b)
                .arg(&d_moduli)
                .arg(&d_plane_off)
                .arg(&mut d_b_i8)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&n_pad_i)
                .arg(&k_pad_i)
                .arg(&nch_i);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq pack B: {e}"))?;
        }

        // --- Stage 3: one INT8 Tensor Core GEMM per channel (Q = nch) ---
        let c_mod_len = packed_word_count(nch, m, n, "optimal-Q Ozaki-II residue")?;
        let mut d_c_mod = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(c_mod_len)
            .map_err(|e| format!("alloc optq c_mod: {e}"))?;
        let fn_mma = self
            .optq_mod
            .load_function("abras_optq_int8_mma_residue_gemm")
            .map_err(|e| format!("load optq int8_mma: {e}"))?;
        let mma_cfg = LaunchConfig {
            grid_dim: ((n_pad / 32) as u32, (m_pad / 32) as u32, nch_u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.ts()?.stream.launch_builder(&fn_mma);
        b.arg(&d_a_i8)
            .arg(&d_b_i8)
            .arg(&d_moduli)
            .arg(&d_weights)
            .arg(&d_plane_off)
            .arg(&mut d_c_mod)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&m_pad_i)
            .arg(&n_pad_i)
            .arg(&k_pad_i)
            .arg(&nch_i);
        unsafe { b.launch(mma_cfg) }.map_err(|e| format!("launch optq int8_mma: {e}"))?;

        // --- Stage 4: exact 128-bit CRT reconstruction -> IEEE-754 f64 ---
        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(m * n)
            .map_err(|e| format!("alloc optq out_f64: {e}"))?;
        let fn_crt = self
            .optq_mod
            .load_function("abras_optq_crt_reconstruct_u128_f64")
            .map_err(|e| format!("load optq crt: {e}"))?;
        let crt_cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.ts()?.stream.launch_builder(&fn_crt);
        b.arg(&d_c_mod)
            .arg(&d_exp_a)
            .arg(&d_exp_b)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&shift_bits)
            .arg(&nch_i)
            .arg(&d_moduli)
            .arg(&d_crt_inv)
            .arg(&d_mdiv_lo)
            .arg(&d_mdiv_hi)
            .arg(&sched.m_big_lo)
            .arg(&sched.m_big_hi)
            .arg(&sched.m_half_lo)
            .arg(&sched.m_half_hi);
        unsafe { b.launch(crt_cfg) }.map_err(|e| format!("launch optq crt: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh optq out_f64: {e}"))
    }

    /// Execute an optimal-Q FP8 E4M3 or FP4 E2M1 Ozaki-II GEMM (arXiv:2609.37693).
    ///
    /// Every channel runs its full product list from `sched` (`rank` GEMMs:
    /// one-limb 1, schoolbook 4, Toom 3), each product with its own exact K
    /// accumulation, combined by the reduce-then-combine epilogue and the exact
    /// 128-bit CRT. FP8 uses `mma.sync.e4m3` (sm_89+); FP4 uses the block-scaled
    /// `e2m1` MMA (sm_120a) with UE4M3 scale 2.0 so the hardware multiplies the
    /// paper's doubled integer digits exactly.
    ///
    /// The caller must ensure `k <= K_max` of the schedule and must pass the
    /// same moduli/LUTs the CPU reference uses.
    #[allow(clippy::too_many_arguments)]
    pub fn run_ozaki2_optimal_mp_gemm(
        &self,
        a_row_major: &[f64],
        b_row_major: &[f64],
        m: usize,
        k: usize,
        n: usize,
        alphabet: Ozaki2MpAlphabet,
        sched: &Ozaki2OptimalMpSchedule,
    ) -> Result<Vec<f64>, String> {
        let mk = m
            .checked_mul(k)
            .ok_or_else(|| "optimal-Q multiprecision GEMM dimension overflow".to_string())?;
        let kn = k
            .checked_mul(n)
            .ok_or_else(|| "optimal-Q multiprecision GEMM dimension overflow".to_string())?;
        if a_row_major.len() != mk || b_row_major.len() != kn {
            return Err("optimal-Q multiprecision GEMM dimension mismatch".into());
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(Vec::new());
        }
        // Packing pads M/N up to 32 rows and K up to 64; keep every padded extent inside
        // the kernels' i32 indexing.
        let dim_max = i32::MAX as usize - 64;
        if m > dim_max || n > dim_max || k > dim_max {
            return Err(
                "optimal-Q multiprecision GEMM dimensions exceed i32 kernel indexing".into(),
            );
        }
        let nch = sched.moduli.len();
        let nplanes = sched.plane_ch.len();
        if nch == 0 || nplanes == 0 {
            return Err("optimal-Q multiprecision schedule is empty".into());
        }
        if nch > i32::MAX as usize || nplanes > i32::MAX as usize {
            return Err("optimal-Q multiprecision schedule exceeds i32 kernel indexing".into());
        }
        // Every LUT class the pack kernels encode must be exactly representable in the
        // selected alphabet; an out-of-alphabet digit is silently rounded to the wrong
        // value (or indexes the 256-byte code LUT out of bounds).
        validate_mp_digits(sched, alphabet)?;
        let nch_i = nch as i32;
        let nplanes_i = nplanes as i32;
        let nch_u32 = nch as u32;
        let nplanes_u32 = nplanes as u32;
        let shift_bits = ozaki2_shift_bits(k);
        let m_i = m as i32;
        let k_i = k as i32;
        let n_i = n as i32;

        let d_a = self
            .ts()?
            .stream
            .clone_htod(a_row_major)
            .map_err(|e| format!("htod A: {e}"))?;
        let d_b = self
            .ts()?
            .stream
            .clone_htod(b_row_major)
            .map_err(|e| format!("htod B: {e}"))?;
        let mut d_exp_a = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(m)
            .map_err(|e| format!("alloc exp_a: {e}"))?;
        let mut d_exp_b = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(n)
            .map_err(|e| format!("alloc exp_b: {e}"))?;
        let mut d_q_a = self
            .ts()?
            .stream
            .alloc_zeros::<i64>(mk)
            .map_err(|e| format!("alloc q_a: {e}"))?;
        let mut d_q_b = self
            .ts()?
            .stream
            .alloc_zeros::<i64>(kn)
            .map_err(|e| format!("alloc q_b: {e}"))?;

        // --- Stage 1: shared FP64 scaling (identical to the INT8 pipeline) ---
        let fn_red_a = self
            .optq_mod
            .load_function("abras_optq_scale_reduce_a_f64")
            .map_err(|e| format!("load optq scale_reduce_a: {e}"))?;
        let fn_red_b = self
            .optq_mod
            .load_function("abras_optq_scale_reduce_b_f64")
            .map_err(|e| format!("load optq scale_reduce_b: {e}"))?;
        {
            let cfg = LaunchConfig {
                grid_dim: ((m as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.ts()?.stream.launch_builder(&fn_red_a);
            b.arg(&d_a)
                .arg(&mut d_exp_a)
                .arg(&mut d_q_a)
                .arg(&m_i)
                .arg(&k_i)
                .arg(&shift_bits);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq scale_reduce_a: {e}"))?;
        }
        {
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = self.ts()?.stream.launch_builder(&fn_red_b);
            b.arg(&d_b)
                .arg(&mut d_exp_b)
                .arg(&mut d_q_b)
                .arg(&k_i)
                .arg(&n_i)
                .arg(&shift_bits);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq scale_reduce_b: {e}"))?;
        }

        // Schedule tables.
        let d_moduli = self
            .ts()?
            .stream
            .clone_htod(sched.moduli.as_slice())
            .map_err(|e| format!("htod mp moduli: {e}"))?;
        let d_plane_off = self
            .ts()?
            .stream
            .clone_htod(sched.plane_off.as_slice())
            .map_err(|e| format!("htod mp plane_off: {e}"))?;
        let d_plane_ch = self
            .ts()?
            .stream
            .clone_htod(sched.plane_ch.as_slice())
            .map_err(|e| format!("htod mp plane_ch: {e}"))?;
        let d_plane_idx = self
            .ts()?
            .stream
            .clone_htod(sched.plane_idx.as_slice())
            .map_err(|e| format!("htod mp plane_idx: {e}"))?;
        let d_lut_off = self
            .ts()?
            .stream
            .clone_htod(sched.lut_off.as_slice())
            .map_err(|e| format!("htod mp lut_off: {e}"))?;
        let d_lut0 = self
            .ts()?
            .stream
            .clone_htod(sched.lut0.as_slice())
            .map_err(|e| format!("htod mp lut0: {e}"))?;
        let d_lut1 = self
            .ts()?
            .stream
            .clone_htod(sched.lut1.as_slice())
            .map_err(|e| format!("htod mp lut1: {e}"))?;
        let d_prod_start = self
            .ts()?
            .stream
            .clone_htod(sched.prod_start.as_slice())
            .map_err(|e| format!("htod mp prod_start: {e}"))?;
        let d_prod_a = self
            .ts()?
            .stream
            .clone_htod(sched.prod_a.as_slice())
            .map_err(|e| format!("htod mp prod_a: {e}"))?;
        let d_prod_b = self
            .ts()?
            .stream
            .clone_htod(sched.prod_b.as_slice())
            .map_err(|e| format!("htod mp prod_b: {e}"))?;
        let d_prod_w = self
            .ts()?
            .stream
            .clone_htod(sched.prod_w.as_slice())
            .map_err(|e| format!("htod mp prod_w: {e}"))?;
        let d_crt_inv = self
            .ts()?
            .stream
            .clone_htod(sched.crt_inv.as_slice())
            .map_err(|e| format!("htod mp crt_inv: {e}"))?;
        let d_mdiv_lo = self
            .ts()?
            .stream
            .clone_htod(sched.mdiv_lo.as_slice())
            .map_err(|e| format!("htod mp mdiv_lo: {e}"))?;
        let d_mdiv_hi = self
            .ts()?
            .stream
            .clone_htod(sched.mdiv_hi.as_slice())
            .map_err(|e| format!("htod mp mdiv_hi: {e}"))?;
        let code_lut = ozaki_code_lut(alphabet);
        let d_code_lut = self
            .ts()?
            .stream
            .clone_htod(code_lut.as_slice())
            .map_err(|e| format!("htod mp code_lut: {e}"))?;

        let m_pad = align_up(m, 32);
        let n_pad = align_up(n, 32);
        let m_pad_i = m_pad as i32;
        let n_pad_i = n_pad as i32;

        // --- Stages 2-3: alphabet-specific pack + MMA ---
        let c_mod_len = nch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| "optimal-Q multiprecision output size overflow".to_string())?;
        let mut d_c_mod = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(c_mod_len)
            .map_err(|e| format!("alloc mp c_mod: {e}"))?;
        match alphabet {
            Ozaki2MpAlphabet::Fp8E4m3 => {
                let k_pad = align_up(k, 32);
                let k_pad_i = k_pad as i32;
                let k_words = k_pad / 4;
                let a_pack_len =
                    packed_word_count(nplanes, m_pad, k_words, "optimal-Q multiprecision A")?;
                let b_pack_len =
                    packed_word_count(nplanes, n_pad, k_words, "optimal-Q multiprecision B")?;
                let mut d_a_fp8 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(a_pack_len)
                    .map_err(|e| format!("alloc mp a_fp8: {e}"))?;
                let mut d_b_fp8 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(b_pack_len)
                    .map_err(|e| format!("alloc mp b_fp8: {e}"))?;

                let fn_pack = self
                    .optq_mod
                    .load_function("abras_optq_pack_fp8")
                    .map_err(|e| format!("load optq pack_fp8: {e}"))?;
                let pack_cfg = |rows_pad: usize| LaunchConfig {
                    grid_dim: (
                        (k_words as u32).div_ceil(16),
                        (rows_pad as u32).div_ceil(16),
                        nplanes_u32,
                    ),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                {
                    let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                    b.arg(&d_q_a)
                        .arg(&d_moduli)
                        .arg(&d_lut_off)
                        .arg(&d_lut0)
                        .arg(&d_lut1)
                        .arg(&d_plane_ch)
                        .arg(&d_plane_idx)
                        .arg(&d_code_lut)
                        .arg(&mut d_a_fp8)
                        .arg(&m_i)
                        .arg(&k_i)
                        .arg(&m_pad_i)
                        .arg(&k_pad_i)
                        .arg(&nplanes_i);
                    unsafe { b.launch(pack_cfg(m_pad)) }
                        .map_err(|e| format!("launch optq pack_fp8 A: {e}"))?;
                }
                {
                    let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                    b.arg(&d_q_b)
                        .arg(&d_moduli)
                        .arg(&d_lut_off)
                        .arg(&d_lut0)
                        .arg(&d_lut1)
                        .arg(&d_plane_ch)
                        .arg(&d_plane_idx)
                        .arg(&d_code_lut)
                        .arg(&mut d_b_fp8)
                        .arg(&n_i)
                        .arg(&k_i)
                        .arg(&n_pad_i)
                        .arg(&k_pad_i)
                        .arg(&nplanes_i);
                    unsafe { b.launch(pack_cfg(n_pad)) }
                        .map_err(|e| format!("launch optq pack_fp8 B: {e}"))?;
                }

                let fn_mma = self
                    .optq_mod
                    .load_function("abras_optq_fp8_mma_residue_gemm")
                    .map_err(|e| format!("load optq fp8_mma: {e}"))?;
                let mma_cfg = LaunchConfig {
                    grid_dim: ((n_pad / 8) as u32, (m_pad / 16) as u32, nch_u32),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = self.ts()?.stream.launch_builder(&fn_mma);
                b.arg(&d_a_fp8)
                    .arg(&d_b_fp8)
                    .arg(&d_moduli)
                    .arg(&d_plane_off)
                    .arg(&d_prod_start)
                    .arg(&d_prod_a)
                    .arg(&d_prod_b)
                    .arg(&d_prod_w)
                    .arg(&mut d_c_mod)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&m_pad_i)
                    .arg(&n_pad_i)
                    .arg(&k_pad_i)
                    .arg(&nch_i);
                unsafe { b.launch(mma_cfg) }.map_err(|e| format!("launch optq fp8_mma: {e}"))?;
            }
            Ozaki2MpAlphabet::Fp4E2m1 => {
                // E2M1 m16n8k64 tiles are 64 K-elements wide.
                let k_pad = align_up(k, 64);
                let k_pad_i = k_pad as i32;
                let k_words = k_pad / 8;
                let a_pack_len =
                    packed_word_count(nplanes, m_pad, k_words, "optimal-Q multiprecision A")?;
                let b_pack_len =
                    packed_word_count(nplanes, n_pad, k_words, "optimal-Q multiprecision B")?;
                let mut d_a_fp4 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(a_pack_len)
                    .map_err(|e| format!("alloc mp a_fp4: {e}"))?;
                let mut d_b_fp4 = self
                    .ts()?
                    .stream
                    .alloc_zeros::<u32>(b_pack_len)
                    .map_err(|e| format!("alloc mp b_fp4: {e}"))?;

                let fn_pack = self
                    .optq_mod
                    .load_function("abras_optq_pack_fp4")
                    .map_err(|e| format!("load optq pack_fp4: {e}"))?;
                let pack_cfg = |rows_pad: usize| LaunchConfig {
                    grid_dim: (
                        (k_words as u32).div_ceil(16),
                        (rows_pad as u32).div_ceil(16),
                        nplanes_u32,
                    ),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                {
                    let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                    b.arg(&d_q_a)
                        .arg(&d_moduli)
                        .arg(&d_lut_off)
                        .arg(&d_lut0)
                        .arg(&d_lut1)
                        .arg(&d_plane_ch)
                        .arg(&d_plane_idx)
                        .arg(&d_code_lut)
                        .arg(&mut d_a_fp4)
                        .arg(&m_i)
                        .arg(&k_i)
                        .arg(&m_pad_i)
                        .arg(&k_pad_i)
                        .arg(&nplanes_i);
                    unsafe { b.launch(pack_cfg(m_pad)) }
                        .map_err(|e| format!("launch optq pack_fp4 A: {e}"))?;
                }
                {
                    let mut b = self.ts()?.stream.launch_builder(&fn_pack);
                    b.arg(&d_q_b)
                        .arg(&d_moduli)
                        .arg(&d_lut_off)
                        .arg(&d_lut0)
                        .arg(&d_lut1)
                        .arg(&d_plane_ch)
                        .arg(&d_plane_idx)
                        .arg(&d_code_lut)
                        .arg(&mut d_b_fp4)
                        .arg(&n_i)
                        .arg(&k_i)
                        .arg(&n_pad_i)
                        .arg(&k_pad_i)
                        .arg(&nplanes_i);
                    unsafe { b.launch(pack_cfg(n_pad)) }
                        .map_err(|e| format!("launch optq pack_fp4 B: {e}"))?;
                }

                let fn_mma = self
                    .optq_mod
                    .load_function("abras_optq_fp4_mma_residue_gemm")
                    .map_err(|e| format!("load optq fp4_mma: {e}"))?;
                let mma_cfg = LaunchConfig {
                    grid_dim: ((n_pad / 8) as u32, (m_pad / 16) as u32, nch_u32),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut b = self.ts()?.stream.launch_builder(&fn_mma);
                b.arg(&d_a_fp4)
                    .arg(&d_b_fp4)
                    .arg(&d_moduli)
                    .arg(&d_plane_off)
                    .arg(&d_prod_start)
                    .arg(&d_prod_a)
                    .arg(&d_prod_b)
                    .arg(&d_prod_w)
                    .arg(&mut d_c_mod)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&m_pad_i)
                    .arg(&n_pad_i)
                    .arg(&k_pad_i)
                    .arg(&nch_i);
                unsafe { b.launch(mma_cfg) }.map_err(|e| format!("launch optq fp4_mma: {e}"))?;
            }
        }

        // --- Stage 4: exact 128-bit CRT reconstruction -> IEEE-754 f64 ---
        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(m * n)
            .map_err(|e| format!("alloc mp out_f64: {e}"))?;
        let fn_crt = self
            .optq_mod
            .load_function("abras_optq_crt_reconstruct_u128_f64")
            .map_err(|e| format!("load optq crt: {e}"))?;
        let crt_cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.ts()?.stream.launch_builder(&fn_crt);
        b.arg(&d_c_mod)
            .arg(&d_exp_a)
            .arg(&d_exp_b)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&shift_bits)
            .arg(&nch_i)
            .arg(&d_moduli)
            .arg(&d_crt_inv)
            .arg(&d_mdiv_lo)
            .arg(&d_mdiv_hi)
            .arg(&sched.m_big_lo)
            .arg(&sched.m_big_hi)
            .arg(&sched.m_half_lo)
            .arg(&sched.m_half_hi);
        unsafe { b.launch(crt_cfg) }.map_err(|e| format!("launch optq crt mp: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh optq mp out_f64: {e}"))
    }

    /// GPU copy of the room FDN frequency-sampled response
    /// (`crates/abras-core/src/room/fdn/{diff,gfdn}.rs`).
    ///
    /// Solves, for every requested half-spectrum bin `q`,
    ///
    /// ```text
    /// S_ij(q) = delta_ij * z_q^{delays[i]} * diag_scale[i] - a_eff[i][j]
    /// y = S^{-1} b ,   H_i = c_i y_i ,   z_q = exp(j pi q / (n_ir / 2))
    /// ```
    ///
    /// with the CPU `cmat_inverse` Gauss-Jordan algorithm operation for operation.
    /// `a_eff` is the real `n x n` feedback matrix that already includes per-line
    /// absorption (`U * Gamma` for DiffFDN, the block matrix `A` for GFDN);
    /// `diag_scale[i]` multiplies `z^{delays[i]}` (`1` for DiffFDN, `1/gamma` for a
    /// GFDN band).  `sum_channels` selects the summed transfer `sum_i H_i`
    /// (DiffFDN `full_transfer`, GFDN `band_transfer`) versus all `n` channel
    /// responses (DiffFDN `responses`).
    ///
    /// Returns `(re, im)` pairs, `bins.len() * n_out` long with `n_out = 1` when
    /// summed, in bin-major order.  A numerically singular system at any bin is
    /// reported as an error, matching the CPU `FdnError`/`GfdnError` contract.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fdn_bin_transfer(
        &self,
        n_ir: usize,
        delays: &[usize],
        diag_scale: &[f64],
        a_eff: &[f64],
        b: &[f64],
        c: &[f64],
        bins: &[usize],
        sum_channels: bool,
    ) -> Result<Vec<(f64, f64)>, String> {
        let n = delays.len();
        if n == 0 {
            return Err("FDN response needs at least one delay line".into());
        }
        if n > 32 {
            return Err(format!("FDN response supports at most 32 lines, got {n}"));
        }
        if diag_scale.len() != n || b.len() != n || c.len() != n {
            return Err("FDN response input length mismatch".into());
        }
        if a_eff.len() != n * n {
            return Err(format!(
                "FDN feedback matrix must be {n}x{n}, got {} entries",
                a_eff.len()
            ));
        }
        if n_ir < 2 || !n_ir.is_power_of_two() {
            return Err("FDN response needs a power-of-two n_ir >= 2".into());
        }
        if bins.is_empty() {
            return Ok(Vec::new());
        }
        let (dpow_re, dpow_im) = fdn_zpow_tables(n_ir, delays, bins);

        let n_out = if sum_channels { 1 } else { n };
        let d_a = self
            .ts()?
            .stream
            .clone_htod(a_eff)
            .map_err(|e| format!("htod fdn a_eff: {e}"))?;
        let d_b = self
            .ts()?
            .stream
            .clone_htod(b)
            .map_err(|e| format!("htod fdn b: {e}"))?;
        let d_c = self
            .ts()?
            .stream
            .clone_htod(c)
            .map_err(|e| format!("htod fdn c: {e}"))?;
        let d_pow_re = self
            .ts()?
            .stream
            .clone_htod(dpow_re.as_slice())
            .map_err(|e| format!("htod fdn dpow_re: {e}"))?;
        let d_pow_im = self
            .ts()?
            .stream
            .clone_htod(dpow_im.as_slice())
            .map_err(|e| format!("htod fdn dpow_im: {e}"))?;
        let d_scale = self
            .ts()?
            .stream
            .clone_htod(diag_scale)
            .map_err(|e| format!("htod fdn diag_scale: {e}"))?;
        let mut d_out_re = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(bins.len() * n_out)
            .map_err(|e| format!("alloc fdn out_re: {e}"))?;
        let mut d_out_im = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(bins.len() * n_out)
            .map_err(|e| format!("alloc fdn out_im: {e}"))?;
        let mut d_singular = self
            .ts()?
            .stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| format!("alloc fdn singular flag: {e}"))?;

        let f = self
            .fdn_mod
            .load_function("abras_fdn_bin_transfer")
            .map_err(|e| format!("load fdn_bin_transfer: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (bins.len() as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i = n as i32;
        let nbins_i = bins.len() as i32;
        let n_out_i = n_out as i32;
        let sum_i = i32::from(sum_channels);
        let mut builder = self.ts()?.stream.launch_builder(&f);
        builder
            .arg(&d_a)
            .arg(&d_b)
            .arg(&d_c)
            .arg(&d_pow_re)
            .arg(&d_pow_im)
            .arg(&d_scale)
            .arg(&mut d_out_re)
            .arg(&mut d_out_im)
            .arg(&mut d_singular)
            .arg(&n_i)
            .arg(&nbins_i)
            .arg(&n_out_i)
            .arg(&sum_i);
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch fdn_bin_transfer: {e}"))?;

        let flag = self
            .ts()?
            .stream
            .clone_dtoh(&d_singular)
            .map_err(|e| format!("dtoh fdn singular flag: {e}"))?;
        if flag.first().copied().unwrap_or(0) != 0 {
            return Err("singular FDN system at one or more requested bins".into());
        }
        let re = self
            .ts()?
            .stream
            .clone_dtoh(&d_out_re)
            .map_err(|e| format!("dtoh fdn out_re: {e}"))?;
        let im = self
            .ts()?
            .stream
            .clone_dtoh(&d_out_im)
            .map_err(|e| format!("dtoh fdn out_im: {e}"))?;
        Ok(re.into_iter().zip(im).collect())
    }

    /// Execute the zero-FMA stochastic PCG32 acoustic ray-tracing pass on the GPU,
    /// specular-only (`wall_scatter` = 0). Prefer [`Self::run_raytrace_hoa_pass_with_scattering`]
    /// when the room materials carry ISO-17497 scattering.
    ///
    /// Returns `(ray_delays, ray_energies, ray_dirs)` of lengths `n_rays * max_bounces`
    /// (and `* 3`). Wall ordering is `[+x, -x, +y, -y, -z, +z]`, matching `RoomGeometry`.
    ///
    /// **Verification-only.** No production caller: the live room path calls
    /// [`Self::run_raytrace_hoa_pass_with_scattering`] with per-band ISO-17497
    /// scattering (`room.rs::raytrace_hoa_histogram_on_runtime` and
    /// `raytrace_hoa_histogram_per_band_on_runtime`). Consumer: the
    /// `abras-verify` check "Live GPU RayTrace HOA zero-FMA kernel"
    /// (`crates/abras-verify/src/checks.rs`, `checks::cuda()`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_raytrace_hoa_pass(
        &self,
        room_dims: [f64; 3],
        src_pos: [f64; 3],
        lst_pos: [f64; 3],
        wall_refl: [f64; 6],
        n_rays: usize,
        max_bounces: usize,
        c_air: f64,
        det_radius: f64,
        base_seed: u64,
    ) -> Result<RayTraceHoaOutput, String> {
        self.run_raytrace_hoa_pass_with_scattering(
            room_dims,
            src_pos,
            lst_pos,
            wall_refl,
            [0.0; 6],
            n_rays,
            max_bounces,
            c_air,
            det_radius,
            base_seed,
        )
    }

    /// Execute the zero-FMA stochastic PCG32 acoustic ray-tracing pass with per-wall
    /// ISO-17497 scattering coefficients.
    ///
    /// `wall_refl` is the mid-band energy reflection coefficient `1 - alpha_1k` and
    /// `wall_scatter` the Lambertian scattering probability, both in `RoomGeometry` wall
    /// ordering `[+x, -x, +y, -y, -z, +z]`. Each scattered ray samples the cosine-weighted
    /// hemisphere with a Marsaglia unit-disk rejection (no device `sin`/`cos`), so the
    /// trajectory stream is bit-identical to the CPU tracer in `abras-core/src/room.rs`.
    ///
    /// Returns `(ray_delays, ray_energies, ray_dirs)` of lengths `n_rays * max_bounces`
    /// (and `* 3`); `ray_delays == -1.0` / `ray_energies == 0.0` marks a bounce with no
    /// receiver hit.
    #[allow(clippy::too_many_arguments)]
    pub fn run_raytrace_hoa_pass_with_scattering(
        &self,
        room_dims: [f64; 3],
        src_pos: [f64; 3],
        lst_pos: [f64; 3],
        wall_refl: [f64; 6],
        wall_scatter: [f64; 6],
        n_rays: usize,
        max_bounces: usize,
        c_air: f64,
        det_radius: f64,
        base_seed: u64,
    ) -> Result<RayTraceHoaOutput, String> {
        let total = raytrace_output_len(n_rays, max_bounces)?;
        if total == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let d_dims = self
            .ts()?
            .stream
            .clone_htod(&room_dims)
            .map_err(|e| format!("htod room_dims: {e}"))?;
        let d_src = self
            .ts()?
            .stream
            .clone_htod(&src_pos)
            .map_err(|e| format!("htod src_pos: {e}"))?;
        let d_lst = self
            .ts()?
            .stream
            .clone_htod(&lst_pos)
            .map_err(|e| format!("htod lst_pos: {e}"))?;
        let d_refl = self
            .ts()?
            .stream
            .clone_htod(&wall_refl)
            .map_err(|e| format!("htod wall_refl: {e}"))?;
        let d_scatter = self
            .ts()?
            .stream
            .clone_htod(&wall_scatter)
            .map_err(|e| format!("htod wall_scatter: {e}"))?;
        let mut d_delays = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| format!("alloc ray_delays: {e}"))?;
        let mut d_energies = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| format!("alloc ray_energies: {e}"))?;
        let mut d_dirs = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(total * 3)
            .map_err(|e| format!("alloc ray_dirs: {e}"))?;

        let func = self
            .raytrace_mod
            .load_function("abras_raytrace_hoa_pass")
            .map_err(|e| format!("load abras_raytrace_hoa_pass: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: ((n_rays as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_rays_i = n_rays as i32;
        let max_bounces_i = max_bounces as i32;
        let mut b = self.ts()?.stream.launch_builder(&func);
        b.arg(&d_dims)
            .arg(&d_src)
            .arg(&d_lst)
            .arg(&d_refl)
            .arg(&d_scatter)
            .arg(&mut d_delays)
            .arg(&mut d_energies)
            .arg(&mut d_dirs)
            .arg(&n_rays_i)
            .arg(&max_bounces_i)
            .arg(&c_air)
            .arg(&det_radius)
            .arg(&base_seed);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch raytrace_hoa_pass: {e}"))?;

        let delays = self
            .ts()?
            .stream
            .clone_dtoh(&d_delays)
            .map_err(|e| format!("dtoh ray_delays: {e}"))?;
        let energies = self
            .ts()?
            .stream
            .clone_dtoh(&d_energies)
            .map_err(|e| format!("dtoh ray_energies: {e}"))?;
        let dirs = self
            .ts()?
            .stream
            .clone_dtoh(&d_dirs)
            .map_err(|e| format!("dtoh ray_dirs: {e}"))?;
        Ok((delays, energies, dirs))
    }

    /// Execute a zero-FMA FP64 Stockham Radix-2 complex FFT (or inverse FFT with `1/N` scaling)
    /// completely on the GPU.
    ///
    /// Steady-state transfer pattern: `htod re` + `htod im` + `dtoh re` + `dtoh im`.
    /// Twiddles are uploaded once per `(n, inverse)` and reused from device memory for every
    /// subsequent block instead of being recomputed and copied on every call.
    pub fn run_stockham_fft_f64(
        &self,
        re: &[f64],
        im: &[f64],
        inverse: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = re.len();
        if im.len() != n || !n.is_power_of_two() || n == 0 {
            return Err("Stockham FFT requires equal power-of-two re/im lengths".into());
        }
        if n == 1 {
            return Ok((re.to_vec(), im.to_vec()));
        }
        self.run_stockham_host(re, Some(im), inverse, true)
    }

    /// Forward real-input FFT (`im` is implicitly zero): the imaginary input is produced by a
    /// device `memset`, so only the real block crosses the host->device bus.
    ///
    /// Returns the full complex transform (the caller keeps `n/2 + 1` bins).
    /// Transfer pattern: `htod re` + `dtoh re` + `dtoh im`.
    pub fn run_stockham_fft_f64_real_input(
        &self,
        re: &[f64],
        inverse: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = re.len();
        if !n.is_power_of_two() || n == 0 {
            return Err("Stockham FFT requires a power-of-two length".into());
        }
        if n == 1 {
            return Ok((re.to_vec(), vec![0.0]));
        }
        self.run_stockham_host(re, None, inverse, true)
    }

    /// Complex-input FFT returning only the real output. Used by the half-spectrum `irfft`
    /// reconstruction, which discards the imaginary part; skipping that `dtoh` halves the
    /// output traffic while leaving the kernel arithmetic identical to
    /// [`Self::run_stockham_fft_f64`].
    ///
    /// Transfer pattern: `htod re` + `htod im` + `dtoh re`.
    pub fn run_stockham_fft_f64_real_output(
        &self,
        re: &[f64],
        im: &[f64],
        inverse: bool,
    ) -> Result<Vec<f64>, String> {
        let n = re.len();
        if im.len() != n || !n.is_power_of_two() || n == 0 {
            return Err("Stockham FFT requires equal power-of-two re/im lengths".into());
        }
        if n == 1 {
            return Ok(re.to_vec());
        }
        self.run_stockham_host(re, Some(im), inverse, false)
            .map(|(out_re, _)| out_re)
    }

    /// Shared Stockham executor: upload the (optional) imaginary input into a reusable
    /// per-length workspace, run `log2(n)` radix-2 stages with device-cached twiddles,
    /// apply the `1/N` inverse scale, and return the host result.
    ///
    /// The workspace is reused across calls on this stream-ordered runtime (the streaming
    /// pump calls this per channel per hop), so steady-state per-call work is exactly the
    /// input H2D, the kernel launches and the requested D2H reads — no pool allocation.
    /// The first stage overwrites every element of both output buffers (`out_a = p +
    /// s·2q`, `out_b = out_a + s` covers `[0, n)` exactly once), so no scratch zeroing is
    /// needed; only the real-input imaginary lane, which is kernel *input*, gets zeroed.
    fn run_stockham_host(
        &self,
        re: &[f64],
        im: Option<&[f64]>,
        inverse: bool,
        keep_imag: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = re.len();
        debug_assert!(n >= 2 && n.is_power_of_two());
        let mut guard = self
            .ts()?
            .stockham_workspace
            .lock()
            .map_err(|_| "stockham workspace cache poisoned".to_string())?;
        if let std::collections::hash_map::Entry::Vacant(slot) = guard.entry(n) {
            let alloc = |what: &str| -> Result<CudaSlice<f64>, String> {
                self.ts()?
                    .stream
                    .alloc_zeros::<f64>(n)
                    .map_err(|e| format!("alloc stockham {what}: {e}"))
            };
            slot.insert(FftWorkspace {
                a_re: alloc("a_re")?,
                a_im: alloc("a_im")?,
                b_re: alloc("b_re")?,
                b_im: alloc("b_im")?,
            });
        }
        let ws = guard.get_mut(&n).expect("workspace inserted above");
        self.ts()?
            .stream
            .memcpy_htod(re, &mut ws.a_re)
            .map_err(|e| format!("htod fft re: {e}"))?;
        match im {
            Some(im) => self
                .ts()?
                .stream
                .memcpy_htod(im, &mut ws.a_im)
                .map_err(|e| format!("htod fft im: {e}"))?,
            // Real-input transform: zero the imaginary lane in place instead of uploading
            // an `n`-element zero vector.
            None => self
                .ts()?
                .stream
                .memset_zeros(&mut ws.a_im)
                .map_err(|e| format!("memset fft im: {e}"))?,
        }

        let fn_stage = self.kernel(&self.fft_mod, "abras_stockham_radix2_f64_stage")?;

        let half_n = n / 2;
        let half_n_i = half_n as i32;
        let cfg = LaunchConfig {
            grid_dim: ((half_n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        self.ensure_fft_twiddles(n, inverse)?;
        let tw = self
            .ts()?
            .fft_twiddle_cache
            .lock()
            .map_err(|_| "fft twiddle cache poisoned".to_string())?;
        let stages = tw
            .get(&(n, inverse))
            .ok_or_else(|| "fft twiddle cache entry missing".to_string())?;
        let mut src = (&mut ws.a_re, &mut ws.a_im);
        let mut dst = (&mut ws.b_re, &mut ws.b_im);
        for (stage_idx, (tw_re, tw_im)) in stages.iter().enumerate() {
            let s_i = (1usize << stage_idx) as i32;
            let m_i = (half_n >> stage_idx) as i32;
            let mut b = self.ts()?.stream.launch_builder(&fn_stage);
            b.arg(&*src.0)
                .arg(&*src.1)
                .arg(tw_re)
                .arg(tw_im)
                .arg(&mut *dst.0)
                .arg(&mut *dst.1)
                .arg(&half_n_i)
                .arg(&s_i)
                .arg(&m_i);
            unsafe { b.launch(cfg) }
                .map_err(|e| format!("launch stockham stage {stage_idx}: {e}"))?;
            std::mem::swap(&mut src, &mut dst);
        }
        drop(tw);

        if inverse {
            let fn_scale = self.kernel(&self.fft_mod, "abras_stockham_scale_f64")?;
            let scale_cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let inv_n = 1.0 / (n as f64);
            let n_i = n as i32;
            let mut b = self.ts()?.stream.launch_builder(&fn_scale);
            b.arg(&mut *src.0).arg(&mut *src.1).arg(&inv_n).arg(&n_i);
            unsafe { b.launch(scale_cfg) }.map_err(|e| format!("launch stockham scale: {e}"))?;
        }
        let out_re = self
            .ts()?
            .stream
            .clone_dtoh(&*src.0)
            .map_err(|e| format!("dtoh fft re: {e}"))?;
        let out_im = if keep_imag {
            self.ts()?
                .stream
                .clone_dtoh(&*src.1)
                .map_err(|e| format!("dtoh fft im: {e}"))?
        } else {
            Vec::new()
        };
        Ok((out_re, out_im))
    }

    /// Execute the CPU-order radix-2 DIT FP64 complex FFT (or inverse with `1/N`
    /// scaling) completely on the GPU, bit-identically to
    /// `abras_core::fft::FftPlan::execute`.
    ///
    /// Unlike [`Self::run_stockham_fft_f64`], which is a different (Stockham) algorithm
    /// and therefore only close to the CPU transform, this path reproduces the CPU
    /// plan's operation sequence: out-of-place bit reversal, then one launch per stage
    /// `len = 2, 4, ..., n` with twiddle index `k` inside each block, the CPU's exact
    /// twiddle tables, and the same single rounded IEEE ops. Parity is `to_bits`
    /// equality for every element, not a tolerance.
    ///
    /// Transfer pattern: `htod re` + `htod im` + `dtoh re` + `dtoh im`.
    pub fn run_fft_dit_f64(
        &self,
        re: &[f64],
        im: &[f64],
        inverse: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        self.run_fft_dit_f64_sabotaged(re, im, inverse, FftDitSabotage::None)
    }

    /// Test-only: [`Self::run_fft_dit_f64`] with an explicit twiddle perturbation, so
    /// the CPU/GPU `to_bits` parity test can be shown red before it counts. Production
    /// callers go through [`Self::run_fft_dit_f64`] (`FftDitSabotage::None`).
    #[doc(hidden)]
    pub fn run_fft_dit_f64_sabotaged(
        &self,
        re: &[f64],
        im: &[f64],
        inverse: bool,
        sabotage: FftDitSabotage,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = re.len();
        if im.len() != n || !n.is_power_of_two() || n == 0 {
            return Err("DIT FFT requires equal power-of-two re/im lengths".into());
        }
        if n == 1 {
            return Ok((re.to_vec(), im.to_vec()));
        }
        self.run_fft_dit_host(re, Some(im), inverse, true, sabotage)
    }

    /// Forward real-input DIT FFT (`im` implicitly zero): the imaginary lane is zeroed
    /// by a device memset. Returns the full complex transform; the caller keeps
    /// `n/2 + 1` bins. Transfer pattern: `htod re` + `dtoh re` + `dtoh im`.
    pub fn run_fft_dit_f64_real_input(
        &self,
        re: &[f64],
        inverse: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = re.len();
        if !n.is_power_of_two() || n == 0 {
            return Err("DIT FFT requires a power-of-two length".into());
        }
        if n == 1 {
            return Ok((re.to_vec(), vec![0.0]));
        }
        self.run_fft_dit_host(re, None, inverse, true, FftDitSabotage::None)
    }

    /// Complex-input DIT FFT returning only the real output, matching the half-spectrum
    /// `irfft` reconstruction. Transfer pattern: `htod re` + `htod im` + `dtoh re`.
    pub fn run_fft_dit_f64_real_output(
        &self,
        re: &[f64],
        im: &[f64],
        inverse: bool,
    ) -> Result<Vec<f64>, String> {
        let n = re.len();
        if im.len() != n || !n.is_power_of_two() || n == 0 {
            return Err("DIT FFT requires equal power-of-two re/im lengths".into());
        }
        if n == 1 {
            return Ok(re.to_vec());
        }
        self.run_fft_dit_host(re, Some(im), inverse, false, FftDitSabotage::None)
            .map(|(out_re, _)| out_re)
    }

    /// Shared DIT executor: upload the (optional) imaginary input, apply the device
    /// bit-reversal permutation, run `log2(n)` CPU-order stage launches, apply the
    /// `1/N` inverse scale, and return the host result.
    ///
    /// Workspace and tables are cached per `(n, inverse)` on this thread's stream, so
    /// steady-state per-call work is the input H2D, the kernel launches and the
    /// requested D2H reads — no pool allocation. Every stage overwrites each element
    /// it writes, and the bit-reversal launch covers `[0, n)` exactly once, so only
    /// the real-input imaginary lane needs zeroing.
    fn run_fft_dit_host(
        &self,
        re: &[f64],
        im: Option<&[f64]>,
        inverse: bool,
        keep_imag: bool,
        sabotage: FftDitSabotage,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = re.len();
        debug_assert!(n >= 2 && n.is_power_of_two());
        if n > i32::MAX as usize {
            return Err(format!(
                "DIT FFT length {n} exceeds the device int index range"
            ));
        }
        let mut guard = self
            .ts()?
            .fft_dit_workspace
            .lock()
            .map_err(|_| "fft DIT workspace cache poisoned".to_string())?;
        if let std::collections::hash_map::Entry::Vacant(slot) = guard.entry(n) {
            let alloc = |what: &str| -> Result<CudaSlice<f64>, String> {
                self.ts()?
                    .stream
                    .alloc_zeros::<f64>(n)
                    .map_err(|e| format!("alloc fft DIT {what}: {e}"))
            };
            slot.insert(FftWorkspace {
                a_re: alloc("a_re")?,
                a_im: alloc("a_im")?,
                b_re: alloc("b_re")?,
                b_im: alloc("b_im")?,
            });
        }
        let ws = guard.get_mut(&n).expect("workspace inserted above");
        self.ts()?
            .stream
            .memcpy_htod(re, &mut ws.a_re)
            .map_err(|e| format!("htod fft DIT re: {e}"))?;
        match im {
            Some(im) => self
                .ts()?
                .stream
                .memcpy_htod(im, &mut ws.a_im)
                .map_err(|e| format!("htod fft DIT im: {e}"))?,
            None => self
                .ts()?
                .stream
                .memset_zeros(&mut ws.a_im)
                .map_err(|e| format!("memset fft DIT im: {e}"))?,
        }

        // Bit-reversal permutation: a -> b.
        self.ensure_fft_dit_bitrev(n)?;
        {
            let bitrev = self
                .ts()?
                .fft_dit_bitrev_cache
                .lock()
                .map_err(|_| "fft DIT bitrev cache poisoned".to_string())?;
            let table = bitrev
                .get(&n)
                .ok_or_else(|| "fft DIT bitrev cache entry missing".to_string())?;
            let func = self.kernel(&self.fft_dit_mod, "abras_fft_dit_bitrev_f64")?;
            let cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let n_i = n as i32;
            let mut b = self.ts()?.stream.launch_builder(&func);
            b.arg(&ws.a_re)
                .arg(&ws.a_im)
                .arg(table)
                .arg(&mut ws.b_re)
                .arg(&mut ws.b_im)
                .arg(&n_i);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch fft DIT bitrev: {e}"))?;
        }

        self.ensure_fft_dit_twiddles(n, inverse, sabotage)?;
        let tw = self
            .ts()?
            .fft_dit_twiddle_cache
            .lock()
            .map_err(|_| "fft DIT twiddle cache poisoned".to_string())?;
        let stages = tw
            .get(&(n, inverse, sabotage != FftDitSabotage::None))
            .ok_or_else(|| "fft DIT twiddle cache entry missing".to_string())?;
        let fn_stage = self.kernel(&self.fft_dit_mod, "abras_fft_dit_stage_f64")?;
        let half_n = n / 2;
        let half_n_i = half_n as i32;
        let cfg = LaunchConfig {
            grid_dim: ((half_n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut src = (&mut ws.b_re, &mut ws.b_im);
        let mut dst = (&mut ws.a_re, &mut ws.a_im);
        for (stage_idx, (tw_re, tw_im)) in stages.iter().enumerate() {
            let half_i = (1usize << stage_idx) as i32;
            let mut b = self.ts()?.stream.launch_builder(&fn_stage);
            b.arg(&*src.0)
                .arg(&*src.1)
                .arg(tw_re)
                .arg(tw_im)
                .arg(&mut *dst.0)
                .arg(&mut *dst.1)
                .arg(&half_n_i)
                .arg(&half_i);
            unsafe { b.launch(cfg) }
                .map_err(|e| format!("launch fft DIT stage {stage_idx}: {e}"))?;
            std::mem::swap(&mut src, &mut dst);
        }
        drop(tw);

        if inverse {
            let fn_scale = self.kernel(&self.fft_dit_mod, "abras_fft_dit_scale_f64")?;
            let scale_cfg = LaunchConfig {
                grid_dim: ((n as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let inv_n = 1.0 / (n as f64);
            let n_i = n as i32;
            let mut b = self.ts()?.stream.launch_builder(&fn_scale);
            b.arg(&mut *src.0).arg(&mut *src.1).arg(&inv_n).arg(&n_i);
            unsafe { b.launch(scale_cfg) }.map_err(|e| format!("launch fft DIT scale: {e}"))?;
        }
        let out_re = self
            .ts()?
            .stream
            .clone_dtoh(&*src.0)
            .map_err(|e| format!("dtoh fft DIT re: {e}"))?;
        let out_im = if keep_imag {
            self.ts()?
                .stream
                .clone_dtoh(&*src.1)
                .map_err(|e| format!("dtoh fft DIT im: {e}"))?
        } else {
            Vec::new()
        };
        Ok((out_re, out_im))
    }

    /// NUPOLA `f64` spectral multiply-accumulate: the GPU copy of the term-ordered
    /// `acc = acc + x[t] * h[t]` loops in `plus.rs` (`NupolaFloatLevel::push_partial_chunk`
    /// and `push_completed_block`).
    ///
    /// `x_*` and `h_*` are term-major `[n_terms][nbins]`; term `t` is accumulated before
    /// term `t + 1`, exactly the CPU order, with explicit non-contracted IEEE operations.
    /// Returns the updated accumulator `(re, im)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_nupola_spectral_mac_f64(
        &self,
        x_re: &[f64],
        x_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        acc_re: &[f64],
        acc_im: &[f64],
        nbins: usize,
        n_terms: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let need = nbins
            .checked_mul(n_terms)
            .ok_or_else(|| "NUPOLA MAC term/bin count overflow".to_string())?;
        if nbins == 0 || n_terms == 0 {
            return Err("NUPOLA MAC requires nbins > 0 and n_terms > 0".into());
        }
        if x_re.len() != need
            || x_im.len() != need
            || h_re.len() != need
            || h_im.len() != need
            || acc_re.len() != nbins
            || acc_im.len() != nbins
        {
            return Err(format!(
                "NUPOLA MAC buffer length mismatch: need {need} term samples and {nbins} \
                 accumulator bins"
            ));
        }
        let d_xr = self
            .ts()?
            .stream
            .clone_htod(x_re)
            .map_err(|e| format!("htod nupola x_re: {e}"))?;
        let d_xi = self
            .ts()?
            .stream
            .clone_htod(x_im)
            .map_err(|e| format!("htod nupola x_im: {e}"))?;
        let d_hr = self
            .ts()?
            .stream
            .clone_htod(h_re)
            .map_err(|e| format!("htod nupola h_re: {e}"))?;
        let d_hi = self
            .ts()?
            .stream
            .clone_htod(h_im)
            .map_err(|e| format!("htod nupola h_im: {e}"))?;
        let mut d_ar = self
            .ts()?
            .stream
            .clone_htod(acc_re)
            .map_err(|e| format!("htod nupola acc_re: {e}"))?;
        let mut d_ai = self
            .ts()?
            .stream
            .clone_htod(acc_im)
            .map_err(|e| format!("htod nupola acc_im: {e}"))?;

        let func = self.kernel(&self.nupola_mac_mod, "abras_nupola_spectral_mac_f64")?;
        let cfg = LaunchConfig {
            grid_dim: ((nbins as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let nbins_i = nbins as i32;
        let n_terms_i = n_terms as i32;
        let mut b = self.ts()?.stream.launch_builder(&func);
        b.arg(&d_xr)
            .arg(&d_xi)
            .arg(&d_hr)
            .arg(&d_hi)
            .arg(&mut d_ar)
            .arg(&mut d_ai)
            .arg(&nbins_i)
            .arg(&n_terms_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch nupola_spectral_mac_f64: {e}"))?;

        let out_r = self
            .ts()?
            .stream
            .clone_dtoh(&d_ar)
            .map_err(|e| format!("dtoh nupola acc_re: {e}"))?;
        let out_i = self
            .ts()?
            .stream
            .clone_dtoh(&d_ai)
            .map_err(|e| format!("dtoh nupola acc_im: {e}"))?;
        Ok((out_r, out_i))
    }

    /// Batched per-bin PAE (primary/ambient extraction) decomposition: the GPU
    /// copy of `upmix::pae_decompose_bin` (`exact == false`, the abras quadrature
    /// ambient variant used by `Legacy` / `Immersive3d`) and
    /// `upmix::pae_decompose_bin_exact` (`exact == true`, the He residual split
    /// `a = x - p` used by `ExactItu` and the HOA upmixer).
    ///
    /// `r11`/`r22`/`r12_*` are the raw per-bin covariance entries; the kernel
    /// applies the same 5-bin triangular smoothing (`0.1/0.2/0.4/0.2/0.1` with
    /// clamped indices) as `Upmixer::smoothed_cov`, in the same accumulation
    /// order. Every arithmetic step is an explicit non-contracted IEEE operation,
    /// so the result matches the CPU bit for bit except for the eigenvector
    /// normalisation, where the CPU uses a scaled `f64::hypot` and the device a
    /// correctly-rounded `sqrt(a*a + b*b)` (bounded by the core parity test).
    #[allow(clippy::too_many_arguments)]
    pub fn run_upmix_pae_bins(
        &self,
        xl_re: &[f64],
        xl_im: &[f64],
        xr_re: &[f64],
        xr_im: &[f64],
        r11: &[f64],
        r22: &[f64],
        r12_re: &[f64],
        r12_im: &[f64],
        nbins: usize,
        exact: bool,
    ) -> Result<PaeBins, String> {
        if nbins == 0 {
            return Err("PAE decomposition requires nbins > 0".into());
        }
        if nbins > i32::MAX as usize {
            return Err("PAE bin count exceeds the kernel's i32 indexing".into());
        }
        for (label, slice) in [
            ("xl_re", xl_re),
            ("xl_im", xl_im),
            ("xr_re", xr_re),
            ("xr_im", xr_im),
            ("r11", r11),
            ("r22", r22),
            ("r12_re", r12_re),
            ("r12_im", r12_im),
        ] {
            if slice.len() != nbins {
                return Err(format!(
                    "PAE buffer `{label}` has {} entries, expected {nbins}",
                    slice.len()
                ));
            }
        }
        let st = self.ts()?;
        let d_xlr = st
            .stream
            .clone_htod(xl_re)
            .map_err(|e| format!("htod pae xl_re: {e}"))?;
        let d_xli = st
            .stream
            .clone_htod(xl_im)
            .map_err(|e| format!("htod pae xl_im: {e}"))?;
        let d_xrr = st
            .stream
            .clone_htod(xr_re)
            .map_err(|e| format!("htod pae xr_re: {e}"))?;
        let d_xri = st
            .stream
            .clone_htod(xr_im)
            .map_err(|e| format!("htod pae xr_im: {e}"))?;
        let d_r11 = st
            .stream
            .clone_htod(r11)
            .map_err(|e| format!("htod pae r11: {e}"))?;
        let d_r22 = st
            .stream
            .clone_htod(r22)
            .map_err(|e| format!("htod pae r22: {e}"))?;
        let d_r12r = st
            .stream
            .clone_htod(r12_re)
            .map_err(|e| format!("htod pae r12_re: {e}"))?;
        let d_r12i = st
            .stream
            .clone_htod(r12_im)
            .map_err(|e| format!("htod pae r12_im: {e}"))?;
        let mut d_plr = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae p_l_re: {e}"))?;
        let mut d_pli = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae p_l_im: {e}"))?;
        let mut d_prr = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae p_r_re: {e}"))?;
        let mut d_pri = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae p_r_im: {e}"))?;
        let mut d_alr = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae a_l_re: {e}"))?;
        let mut d_ali = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae a_l_im: {e}"))?;
        let mut d_arr = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae a_r_re: {e}"))?;
        let mut d_ari = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae a_r_im: {e}"))?;
        let mut d_cent = st
            .stream
            .alloc_zeros::<f64>(nbins)
            .map_err(|e| format!("alloc pae centerness: {e}"))?;

        let func = self.kernel(&self.upmix_pae_mod, "abras_upmix_pae_bins")?;
        let cfg = LaunchConfig {
            grid_dim: ((nbins as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let nbins_i = nbins as i32;
        let exact_i = i32::from(exact);
        let mut b = st.stream.launch_builder(&func);
        b.arg(&d_xlr)
            .arg(&d_xli)
            .arg(&d_xrr)
            .arg(&d_xri)
            .arg(&d_r11)
            .arg(&d_r22)
            .arg(&d_r12r)
            .arg(&d_r12i)
            .arg(&mut d_plr)
            .arg(&mut d_pli)
            .arg(&mut d_prr)
            .arg(&mut d_pri)
            .arg(&mut d_alr)
            .arg(&mut d_ali)
            .arg(&mut d_arr)
            .arg(&mut d_ari)
            .arg(&mut d_cent)
            .arg(&nbins_i)
            .arg(&exact_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch upmix_pae_bins: {e}"))?;

        let st = self.ts()?;
        Ok(PaeBins {
            p_l_re: st
                .stream
                .clone_dtoh(&d_plr)
                .map_err(|e| format!("dtoh pae p_l_re: {e}"))?,
            p_l_im: st
                .stream
                .clone_dtoh(&d_pli)
                .map_err(|e| format!("dtoh pae p_l_im: {e}"))?,
            p_r_re: st
                .stream
                .clone_dtoh(&d_prr)
                .map_err(|e| format!("dtoh pae p_r_re: {e}"))?,
            p_r_im: st
                .stream
                .clone_dtoh(&d_pri)
                .map_err(|e| format!("dtoh pae p_r_im: {e}"))?,
            a_l_re: st
                .stream
                .clone_dtoh(&d_alr)
                .map_err(|e| format!("dtoh pae a_l_re: {e}"))?,
            a_l_im: st
                .stream
                .clone_dtoh(&d_ali)
                .map_err(|e| format!("dtoh pae a_l_im: {e}"))?,
            a_r_re: st
                .stream
                .clone_dtoh(&d_arr)
                .map_err(|e| format!("dtoh pae a_r_re: {e}"))?,
            a_r_im: st
                .stream
                .clone_dtoh(&d_ari)
                .map_err(|e| format!("dtoh pae a_r_im: {e}"))?,
            centerness: st
                .stream
                .clone_dtoh(&d_cent)
                .map_err(|e| format!("dtoh pae centerness: {e}"))?,
        })
    }

    /// Batched solid-angle-weighted diffuse-field power of MagLS decoder rows:
    /// the GPU copy of `magls::decoder_diffuse_power`.
    ///
    /// `dec_re`/`dec_im` are `rows * n_ch` row-major decoder spectra (row = one
    /// anchor's left or right ear, ascending ACN channels); `sh_grid` is
    /// `q_len * n_ch` row-major quadrature-node SH values; `weights` holds the
    /// `q_len` node solid angles. Each thread walks its row's nodes and channels
    /// in the same ascending order as the CPU loop with explicit non-contracted
    /// IEEE operations, so every power is bit-identical.
    #[allow(clippy::too_many_arguments)]
    pub fn run_magls_diffuse_powers(
        &self,
        dec_re: &[f64],
        dec_im: &[f64],
        sh_grid: &[f64],
        weights: &[f64],
        rows: usize,
        q_len: usize,
        n_ch: usize,
    ) -> Result<Vec<f64>, String> {
        if rows == 0 || q_len == 0 || n_ch == 0 {
            return Err("MagLS diffuse power requires rows, q_len, n_ch > 0".into());
        }
        let dec_need = rows
            .checked_mul(n_ch)
            .ok_or_else(|| "MagLS diffuse decoder count overflow".to_string())?;
        let grid_need = q_len
            .checked_mul(n_ch)
            .ok_or_else(|| "MagLS diffuse grid count overflow".to_string())?;
        if rows > i32::MAX as usize || q_len > i32::MAX as usize || n_ch > i32::MAX as usize {
            return Err("MagLS diffuse dimensions exceed the kernel's i32 indexing".into());
        }
        if dec_re.len() != dec_need
            || dec_im.len() != dec_need
            || sh_grid.len() != grid_need
            || weights.len() != q_len
        {
            return Err(format!(
                "MagLS diffuse buffer length mismatch: need {dec_need} decoder entries, \
                 {grid_need} grid entries and {q_len} weights"
            ));
        }
        let st = self.ts()?;
        let d_dr = st
            .stream
            .clone_htod(dec_re)
            .map_err(|e| format!("htod magls dec_re: {e}"))?;
        let d_di = st
            .stream
            .clone_htod(dec_im)
            .map_err(|e| format!("htod magls dec_im: {e}"))?;
        let d_grid = st
            .stream
            .clone_htod(sh_grid)
            .map_err(|e| format!("htod magls sh_grid: {e}"))?;
        let d_w = st
            .stream
            .clone_htod(weights)
            .map_err(|e| format!("htod magls weights: {e}"))?;
        let mut d_out = st
            .stream
            .alloc_zeros::<f64>(rows)
            .map_err(|e| format!("alloc magls diffuse power: {e}"))?;

        let func = self.kernel(&self.magls_diffuse_mod, "abras_magls_diffuse_powers")?;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = rows as i32;
        let q_i = q_len as i32;
        let nch_i = n_ch as i32;
        let mut b = st.stream.launch_builder(&func);
        b.arg(&d_dr)
            .arg(&d_di)
            .arg(&d_grid)
            .arg(&d_w)
            .arg(&mut d_out)
            .arg(&rows_i)
            .arg(&q_i)
            .arg(&nch_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch magls_diffuse_powers: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh magls diffuse power: {e}"))
    }

    /// Batched order-7 HOA rotation of a hop: the GPU copy of
    /// `hoa::HoARotation::apply_hop` (one 64-channel ACN vector per frame).
    ///
    /// `matrix` is the row-major 64x64 rotation (4096 entries), `input` is
    /// `frames * 64` row-major coefficients, and the result is the same shape.
    /// Each thread owns one `(frame, output coefficient)` and accumulates the
    /// order block's terms in ascending `j` from `0.0`, exactly the CPU
    /// `row.iter().zip(src).map(|(a,b)| a*b).sum()` order, so the rotation is
    /// bit-identical. `max_order` is the highest SH order to apply (7 for the
    /// production rotation; the core sabotage test drops to 6).
    pub fn run_hoa_rotate_hop(
        &self,
        matrix: &[f64],
        input: &[f64],
        frames: usize,
        max_order: usize,
    ) -> Result<Vec<f64>, String> {
        const CH: usize = 64;
        if matrix.len() != CH * CH {
            return Err(format!(
                "HOA rotation matrix must be {} entries, got {}",
                CH * CH,
                matrix.len()
            ));
        }
        if frames == 0 {
            return Err("HOA rotation requires frames > 0".into());
        }
        if max_order > 7 {
            return Err(format!("HOA rotation max_order {max_order} exceeds 7"));
        }
        let need = frames
            .checked_mul(CH)
            .ok_or_else(|| "HOA rotation frame count overflow".to_string())?;
        if need > i32::MAX as usize {
            return Err("HOA rotation frame count exceeds the kernel's i32 indexing".into());
        }
        if input.len() != need {
            return Err(format!(
                "HOA rotation input has {} entries, expected {need} (frames * 64)",
                input.len()
            ));
        }
        let st = self.ts()?;
        let d_m = st
            .stream
            .clone_htod(matrix)
            .map_err(|e| format!("htod hoa rotation matrix: {e}"))?;
        let d_in = st
            .stream
            .clone_htod(input)
            .map_err(|e| format!("htod hoa rotation input: {e}"))?;
        let mut d_out = st
            .stream
            .alloc_zeros::<f64>(need)
            .map_err(|e| format!("alloc hoa rotation output: {e}"))?;

        let func = self.kernel(&self.hoa_rotate_mod, "abras_hoa_rotate_hop")?;
        let cfg = LaunchConfig {
            grid_dim: ((need as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let frames_i = frames as i32;
        let order_i = max_order as i32;
        let mut b = st.stream.launch_builder(&func);
        b.arg(&d_m)
            .arg(&d_in)
            .arg(&mut d_out)
            .arg(&frames_i)
            .arg(&order_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch hoa_rotate_hop: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh hoa rotation output: {e}"))
    }

    /// NUPOLA Goldilocks-domain spectral multiply-accumulate: the GPU copy of the
    /// `acc = mod_add(acc, mod_mul(x[t], h[t]))` loops in `NupolaNttLevel`.
    ///
    /// Exact integers, no floating point. `modulus` must be the Goldilocks prime: the
    /// reduction identity `2^96 ≡ -1` requires `2^64 mod p == 2^32 - 1`, which is
    /// checked here rather than hardcoding the constant in the kernel.
    pub fn run_nupola_spectral_mac_ntt(
        &self,
        x: &[u64],
        h: &[u64],
        acc: &[u64],
        nbins: usize,
        n_terms: usize,
        modulus: u64,
    ) -> Result<Vec<u64>, String> {
        let need = nbins
            .checked_mul(n_terms)
            .ok_or_else(|| "NUPOLA NTT MAC term/bin count overflow".to_string())?;
        if nbins == 0 || n_terms == 0 {
            return Err("NUPOLA NTT MAC requires nbins > 0 and n_terms > 0".into());
        }
        if modulus == 0 {
            // `2^64 mod 0` would panic; a zero modulus is a caller error, not a crash.
            return Err("NUPOLA NTT MAC requires a non-zero modulus".into());
        }
        if nbins > i32::MAX as usize || n_terms > i32::MAX as usize {
            return Err("NUPOLA NTT MAC bin/term count exceeds i32 kernel indexing".into());
        }
        let c64 = ((u64::MAX as u128 + 1) % modulus as u128) as u64;
        if c64 != 0xFFFF_FFFF {
            return Err(format!(
                "NUPOLA NTT MAC requires the Goldilocks prime (2^64 mod p == 2^32 - 1), \
                 got modulus {modulus:#x}"
            ));
        }
        if x.len() != need || h.len() != need || acc.len() != nbins {
            return Err(format!(
                "NUPOLA NTT MAC buffer length mismatch: need {need} term samples and \
                 {nbins} accumulator bins"
            ));
        }
        let d_x = self
            .ts()?
            .stream
            .clone_htod(x)
            .map_err(|e| format!("htod nupola ntt x: {e}"))?;
        let d_h = self
            .ts()?
            .stream
            .clone_htod(h)
            .map_err(|e| format!("htod nupola ntt h: {e}"))?;
        let mut d_a = self
            .ts()?
            .stream
            .clone_htod(acc)
            .map_err(|e| format!("htod nupola ntt acc: {e}"))?;

        let func = self.kernel(&self.nupola_mac_mod, "abras_nupola_spectral_mac_ntt")?;
        let cfg = LaunchConfig {
            grid_dim: ((nbins as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let nbins_i = nbins as i32;
        let n_terms_i = n_terms as i32;
        let mut b = self.ts()?.stream.launch_builder(&func);
        b.arg(&d_x)
            .arg(&d_h)
            .arg(&mut d_a)
            .arg(&nbins_i)
            .arg(&n_terms_i)
            .arg(&modulus)
            .arg(&c64);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch nupola_spectral_mac_ntt: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_a)
            .map_err(|e| format!("dtoh nupola ntt acc: {e}"))
    }

    /// Bit-exact GPU copy of `room::ScatteringFdn::synthesize_stereo_tail`.
    ///
    /// The 8x8 paraunitary matrix, the mutually coprime delays and the per-line
    /// absorption/damping coefficients are built here with the exact CPU expressions
    /// (`room.rs: `paraunitary_matrix` / `ScatteringFdn::new`), including the same host
    /// libm `sqrt`/`powf`, and the device replays the sample recursion op-for-op.
    /// Returns `(ir_l, ir_r)` of length `len`.
    pub fn run_fdn_tail_f64(
        &self,
        sample_rate: u32,
        rt60_dc_s: f64,
        rt60_nyq_s: f64,
        len: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if len == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let (delays, g_line, damp_p, matrix) =
            scattering_fdn_params(sample_rate, rt60_dc_s, rt60_nyq_s);
        let max_delay = *delays.iter().max().unwrap_or(&16);
        let delays_i: Vec<i32> = delays.iter().map(|&d| d as i32).collect();
        // Exact literals from `synthesize_stereo_tail`.
        let inj = [
            0.353_553_39,
            -0.353_553_39,
            0.353_553_39,
            -0.353_553_39,
            0.353_553_39,
            -0.353_553_39,
            0.353_553_39,
            -0.353_553_39,
        ];
        let out_l = [0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5, 0.0];
        let out_r = [0.0, 0.5, 0.0, -0.5, 0.0, 0.5, 0.0, -0.5];

        let d_matrix = self
            .ts()?
            .stream
            .clone_htod(&matrix)
            .map_err(|e| format!("htod fdn tail matrix: {e}"))?;
        let d_g = self
            .ts()?
            .stream
            .clone_htod(&g_line)
            .map_err(|e| format!("htod fdn tail g_line: {e}"))?;
        let d_p = self
            .ts()?
            .stream
            .clone_htod(&damp_p)
            .map_err(|e| format!("htod fdn tail damp_p: {e}"))?;
        let d_delays = self
            .ts()?
            .stream
            .clone_htod(&delays_i)
            .map_err(|e| format!("htod fdn tail delays: {e}"))?;
        let d_inj = self
            .ts()?
            .stream
            .clone_htod(&inj)
            .map_err(|e| format!("htod fdn tail inj: {e}"))?;
        let d_out_l = self
            .ts()?
            .stream
            .clone_htod(&out_l)
            .map_err(|e| format!("htod fdn tail out_l: {e}"))?;
        let d_out_r = self
            .ts()?
            .stream
            .clone_htod(&out_r)
            .map_err(|e| format!("htod fdn tail out_r: {e}"))?;
        let mut d_lines = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(8 * max_delay)
            .map_err(|e| format!("alloc fdn tail lines: {e}"))?;
        let mut d_ir_l = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(len)
            .map_err(|e| format!("alloc fdn tail ir_l: {e}"))?;
        let mut d_ir_r = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(len)
            .map_err(|e| format!("alloc fdn tail ir_r: {e}"))?;

        let func = self
            .fdn_tail_mod
            .load_function("abras_fdn_tail_f64")
            .map_err(|e| format!("load fdn_tail_f64: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let max_delay_i = max_delay as i32;
        let len_i = len as i32;
        let mut b = self.ts()?.stream.launch_builder(&func);
        b.arg(&d_matrix)
            .arg(&d_g)
            .arg(&d_p)
            .arg(&d_delays)
            .arg(&d_inj)
            .arg(&d_out_l)
            .arg(&d_out_r)
            .arg(&mut d_lines)
            .arg(&mut d_ir_l)
            .arg(&mut d_ir_r)
            .arg(&max_delay_i)
            .arg(&len_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch fdn_tail_f64: {e}"))?;

        let ir_l = self
            .ts()?
            .stream
            .clone_dtoh(&d_ir_l)
            .map_err(|e| format!("dtoh fdn tail ir_l: {e}"))?;
        let ir_r = self
            .ts()?
            .stream
            .clone_dtoh(&d_ir_r)
            .map_err(|e| format!("dtoh fdn tail ir_r: {e}"))?;
        Ok((ir_l, ir_r))
    }

    /// Bit-exact GPU copy of `room::generate_velvet_noise`.
    ///
    /// `td = (max(rate, 8000) / clamp(density, 200, 8000)).max(2.0)` is computed here
    /// with the CPU expression; the device replays the CPU PCG64 stream (`seed`,
    /// stream `0x56454C5645544E31`) and draw order exactly.
    pub fn run_velvet_noise_f64(
        &self,
        len: usize,
        sample_rate: u32,
        density_hz: f64,
        seed: u64,
    ) -> Result<Vec<f64>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let fs = (sample_rate.max(8_000)) as f64;
        let td = (fs / density_hz.clamp(200.0, 8_000.0)).max(2.0);
        let stream_id: u64 = 0x5645_4C56_4554_4E31;

        let mut d_out = self
            .ts()?
            .stream
            .alloc_zeros::<f64>(len)
            .map_err(|e| format!("alloc velvet out: {e}"))?;
        let func = self
            .velvet_mod
            .load_function("abras_velvet_noise_f64")
            .map_err(|e| format!("load velvet_noise_f64: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let len_i = len as i32;
        let mut b = self.ts()?.stream.launch_builder(&func);
        b.arg(&mut d_out)
            .arg(&len_i)
            .arg(&td)
            .arg(&seed)
            .arg(&stream_id);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch velvet_noise_f64: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh velvet out: {e}"))
    }

    /// Execute exact 64-bit Goldilocks prime NTT block convolution on the GPU:
    /// `INTT(NTT(a_field) .* ir_ntt_domain)` with strictly 0 floating-point operations (0 ULP).
    ///
    /// Caller: the NTT stage's GPU block-convolution path,
    /// `crates/abras-core/src/ntt.rs:433` (falls back to CPU on `Err`).
    pub fn run_goldilocks_ntt_convolve(
        &self,
        a_field: &[u64],
        ir_ntt_domain: &[u64],
        twiddles_fwd: &[Vec<u64>],
        twiddles_inv: &[Vec<u64>],
        inv_n: u64,
    ) -> Result<Vec<u64>, String> {
        let n = a_field.len();
        if ir_ntt_domain.len() != n || !n.is_power_of_two() || n == 0 {
            return Err("Goldilocks NTT requires equal power-of-two lengths".into());
        }
        let log_n = n.trailing_zeros() as i32;
        if twiddles_fwd.len() != log_n as usize || twiddles_inv.len() != log_n as usize {
            return Err("Goldilocks NTT twiddle stage count mismatch".into());
        }
        let n_i = n as i32;
        let st = self.ts()?;
        let mut ws = st
            .ntt_workspace
            .lock()
            .map_err(|_| "ntt workspace cache poisoned".to_string())?;
        let bufs = ws.entry(n).or_default();
        while bufs.len() < 4 {
            bufs.push(
                st.stream
                    .alloc_zeros::<u64>(n)
                    .map_err(|e| format!("alloc ntt workspace: {e}"))?,
            );
        }
        let (d_src, d_ir, d_buf, d_tmp) = {
            let (a, rest) = bufs.split_at_mut(1);
            let (b, rest) = rest.split_at_mut(1);
            let (c, rest) = rest.split_at_mut(1);
            (&mut a[0], &mut b[0], &mut c[0], &mut rest[0])
        };
        st.stream
            .memcpy_htod(a_field, d_src)
            .map_err(|e| format!("htod ntt a: {e}"))?;
        st.stream
            .memcpy_htod(ir_ntt_domain, d_ir)
            .map_err(|e| format!("htod ntt ir: {e}"))?;
        st.stream
            .memset_zeros(d_buf)
            .map_err(|e| format!("memset ntt buf: {e}"))?;
        st.stream
            .memset_zeros(d_tmp)
            .map_err(|e| format!("memset ntt tmp: {e}"))?;

        let fn_bitrev = self.kernel(&self.ntt_mod, "abras_goldilocks_bitrev")?;
        let fn_stage = self.kernel(&self.ntt_mod, "abras_goldilocks_ntt_stage")?;
        let fn_mul = self.kernel(&self.ntt_mod, "abras_goldilocks_pointwise_mul")?;
        let fn_scale = self.kernel(&self.ntt_mod, "abras_goldilocks_scale")?;

        let cfg_n = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_half = LaunchConfig {
            grid_dim: (((n / 2).max(1) as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        // Forward NTT: bitrev(d_src -> d_buf) + log2(N) butterfly stages
        {
            let mut b = st.stream.launch_builder(&fn_bitrev);
            b.arg(&*d_src).arg(&mut *d_buf).arg(&n_i).arg(&log_n);
            unsafe { b.launch(cfg_n) }.map_err(|e| format!("launch ntt bitrev fwd: {e}"))?;
        }
        // Device-cached forward twiddles: uploaded once per (n, table) instead of per block.
        self.ensure_ntt_twiddles(n, false, twiddles_fwd)?;
        {
            let guard = st
                .ntt_twiddle_cache
                .lock()
                .map_err(|_| "ntt twiddle cache poisoned".to_string())?;
            let stages = guard
                .get(&ntt_twiddle_key(n, false, twiddles_fwd))
                .ok_or_else(|| "ntt twiddle cache entry missing".to_string())?;
            for (stage_idx, d_tw) in stages.iter().enumerate() {
                let half_len = (1usize << stage_idx) as i32;
                let mut b = st.stream.launch_builder(&fn_stage);
                b.arg(&mut *d_buf).arg(d_tw).arg(&n_i).arg(&half_len);
                unsafe { b.launch(cfg_half) }
                    .map_err(|e| format!("launch ntt fwd stage {stage_idx}: {e}"))?;
            }
        }

        // Pointwise multiply in NTT domain
        {
            let mut b = st.stream.launch_builder(&fn_mul);
            b.arg(&mut *d_buf).arg(&*d_ir).arg(&n_i);
            unsafe { b.launch(cfg_n) }.map_err(|e| format!("launch ntt pointwise_mul: {e}"))?;
        }

        // Inverse NTT: bitrev(d_buf -> d_tmp) + log2(N) inverse stages + scale by inv_n
        {
            let mut b = st.stream.launch_builder(&fn_bitrev);
            b.arg(&*d_buf).arg(&mut *d_tmp).arg(&n_i).arg(&log_n);
            unsafe { b.launch(cfg_n) }.map_err(|e| format!("launch ntt bitrev inv: {e}"))?;
        }
        // Device-cached inverse twiddles: uploaded once per (n, table) instead of per block.
        self.ensure_ntt_twiddles(n, true, twiddles_inv)?;
        {
            let guard = st
                .ntt_twiddle_cache
                .lock()
                .map_err(|_| "ntt twiddle cache poisoned".to_string())?;
            let stages = guard
                .get(&ntt_twiddle_key(n, true, twiddles_inv))
                .ok_or_else(|| "ntt twiddle cache entry missing".to_string())?;
            for (stage_idx, d_tw) in stages.iter().enumerate() {
                let half_len = (1usize << stage_idx) as i32;
                let mut b = st.stream.launch_builder(&fn_stage);
                b.arg(&mut *d_tmp).arg(d_tw).arg(&n_i).arg(&half_len);
                unsafe { b.launch(cfg_half) }
                    .map_err(|e| format!("launch ntt inv stage {stage_idx}: {e}"))?;
            }
        }
        {
            let mut b = st.stream.launch_builder(&fn_scale);
            b.arg(&mut *d_tmp).arg(&inv_n).arg(&n_i);
            unsafe { b.launch(cfg_n) }.map_err(|e| format!("launch ntt scale: {e}"))?;
        }

        st.stream
            .clone_dtoh(&*d_tmp)
            .map_err(|e| format!("dtoh ntt out: {e}"))
    }

    /// Execute a single forward or inverse 64-bit Goldilocks prime NTT on the GPU
    /// (passing `scale = Some(inv_n)` for inverse NTT), strictly 0 FP operations (0 ULP).
    ///
    /// This is the fused single-launch path from `docs/CUDA_PERF_PLAN.md` section 1: when
    /// the whole transform fits one block's opt-in dynamic shared memory, the bit reversal,
    /// all `log2(n)` butterfly stages and the inverse scale run in one kernel launch with one
    /// H2D and one D2H. Above the shared-memory limit (or if the driver rejects the opt-in)
    /// it falls back to the same batched multi-launch sequence as before; both paths compute
    /// the identical canonical field elements.
    pub fn run_goldilocks_ntt_transform(
        &self,
        data: &[u64],
        twiddles: &[Vec<u64>],
        scale: Option<u64>,
    ) -> Result<Vec<u64>, String> {
        let n = data.len();
        if !n.is_power_of_two() || n == 0 {
            return Err("Goldilocks NTT requires power-of-two length".into());
        }
        if n == 1 {
            return Ok(data.to_vec());
        }
        if n.saturating_mul(std::mem::size_of::<u64>()) <= self.max_dynamic_shared {
            match self.run_goldilocks_ntt_transform_fused(data, twiddles, scale) {
                Ok(out) => return Ok(out),
                Err(fused_err) => {
                    // The plan's documented fallback: if the driver refuses the dynamic
                    // shared-memory opt-in or the launch, use the multi-launch sequence.
                    return self
                        .run_goldilocks_ntt_transform_legacy(data, twiddles, scale)
                        .map_err(|legacy_err| {
                            format!(
                                "fused NTT failed ({fused_err}); legacy NTT failed ({legacy_err})"
                            )
                        });
                }
            }
        }
        self.run_goldilocks_ntt_transform_legacy(data, twiddles, scale)
    }

    /// One-launch forward/inverse NTT: bit reversal, all stages and the optional inverse
    /// scale inside a single block's dynamic shared memory (`n * 8` bytes).
    fn run_goldilocks_ntt_transform_fused(
        &self,
        data: &[u64],
        twiddles: &[Vec<u64>],
        scale: Option<u64>,
    ) -> Result<Vec<u64>, String> {
        let n = data.len();
        let log_n = n.trailing_zeros() as i32;
        if twiddles.len() != log_n as usize {
            return Err("Goldilocks NTT twiddle stage count mismatch".into());
        }
        let shared_mem_bytes = std::mem::size_of_val(data) as u32;
        if shared_mem_bytes as usize > self.max_dynamic_shared {
            return Err(format!(
                "fused NTT needs {shared_mem_bytes} B dynamic shared memory, device allows {} B",
                self.max_dynamic_shared
            ));
        }
        let inverse = scale.is_some();
        let key = self.ensure_fused_ntt_twiddles(n, inverse, twiddles)?;
        let func = self.kernel(&self.ntt_mod, "abras_goldilocks_ntt_fused_inplace")?;
        let st = self.ts()?;
        // Reuse this thread's device buffer: a per-call stream-ordered pool allocation/free
        // serializes workers on the driver allocator instead of letting them issue on
        // their own streams.
        let mut ws = st
            .ntt_workspace
            .lock()
            .map_err(|_| "ntt workspace cache poisoned".to_string())?;
        let bufs = ws.entry(n).or_default();
        if bufs.is_empty() {
            bufs.push(
                st.stream
                    .alloc_zeros::<u64>(n)
                    .map_err(|e| format!("alloc fused ntt workspace: {e}"))?,
            );
        }
        let d_data = &mut bufs[0];
        st.stream
            .memcpy_htod(data, d_data)
            .map_err(|e| format!("htod fused ntt data: {e}"))?;
        let inv_n = scale.unwrap_or(0);
        let has_scale: i32 = i32::from(scale.is_some());
        let all_channels: u32 = u32::MAX;
        {
            let guard = st
                .ntt_fused_twiddle_cache
                .lock()
                .map_err(|_| "ntt fused twiddle cache poisoned".to_string())?;
            let d_tw = guard
                .get(&key)
                .ok_or_else(|| "fused ntt twiddle cache entry missing".to_string())?;
            let mut b = st.stream.launch_builder(&func);
            b.arg(&mut *d_data)
                .arg(d_tw)
                .arg(&log_n)
                .arg(&inv_n)
                .arg(&has_scale)
                .arg(&all_channels);
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (NTT_FUSED_THREADS, 1, 1),
                shared_mem_bytes,
            };
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch fused ntt: {e}"))?;
        }
        st.stream
            .clone_dtoh(&*d_data)
            .map_err(|e| format!("dtoh fused ntt out: {e}"))
    }

    /// Original multi-launch transform (bit-reversal kernel, one launch per butterfly stage,
    /// optional scale kernel). Kept as the above-limit fallback and as the before/after
    /// measurement reference for the fused path.
    fn run_goldilocks_ntt_transform_legacy(
        &self,
        data: &[u64],
        twiddles: &[Vec<u64>],
        scale: Option<u64>,
    ) -> Result<Vec<u64>, String> {
        let n = data.len();
        if !n.is_power_of_two() || n == 0 {
            return Err("Goldilocks NTT requires power-of-two length".into());
        }
        if n == 1 {
            return Ok(data.to_vec());
        }
        let log_n = n.trailing_zeros() as i32;
        if twiddles.len() != log_n as usize {
            return Err("Goldilocks NTT twiddle stage count mismatch".into());
        }
        let n_i = n as i32;
        let st = self.ts()?;
        let mut ws = st
            .ntt_workspace
            .lock()
            .map_err(|_| "ntt workspace cache poisoned".to_string())?;
        let bufs = ws.entry(n).or_default();
        while bufs.len() < 2 {
            bufs.push(
                st.stream
                    .alloc_zeros::<u64>(n)
                    .map_err(|e| format!("alloc ntt workspace: {e}"))?,
            );
        }
        let (d_src, d_buf) = {
            let (a, b) = bufs.split_at_mut(1);
            (&mut a[0], &mut b[0])
        };
        st.stream
            .memcpy_htod(data, d_src)
            .map_err(|e| format!("htod ntt data: {e}"))?;
        st.stream
            .memset_zeros(d_buf)
            .map_err(|e| format!("memset ntt buf: {e}"))?;

        let fn_bitrev = self.kernel(&self.ntt_mod, "abras_goldilocks_bitrev")?;
        let fn_stage = self.kernel(&self.ntt_mod, "abras_goldilocks_ntt_stage")?;

        let cfg_n = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_half = LaunchConfig {
            grid_dim: (((n / 2).max(1) as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        {
            let mut b = st.stream.launch_builder(&fn_bitrev);
            b.arg(&*d_src).arg(&mut *d_buf).arg(&n_i).arg(&log_n);
            unsafe { b.launch(cfg_n) }.map_err(|e| format!("launch ntt bitrev: {e}"))?;
        }
        // Device-cached twiddles (`scale.is_some()` == inverse direction). Steady-state transfer
        // pattern per call: `htod data` + `dtoh out` only.
        let inverse = scale.is_some();
        self.ensure_ntt_twiddles(n, inverse, twiddles)?;
        {
            let guard = st
                .ntt_twiddle_cache
                .lock()
                .map_err(|_| "ntt twiddle cache poisoned".to_string())?;
            let stages = guard
                .get(&ntt_twiddle_key(n, inverse, twiddles))
                .ok_or_else(|| "ntt twiddle cache entry missing".to_string())?;
            for (stage_idx, d_tw) in stages.iter().enumerate() {
                let half_len = (1usize << stage_idx) as i32;
                let mut b = st.stream.launch_builder(&fn_stage);
                b.arg(&mut *d_buf).arg(d_tw).arg(&n_i).arg(&half_len);
                unsafe { b.launch(cfg_half) }
                    .map_err(|e| format!("launch ntt stage {stage_idx}: {e}"))?;
            }
        }
        if let Some(inv_n) = scale {
            let fn_scale = self.kernel(&self.ntt_mod, "abras_goldilocks_scale")?;
            let mut b = st.stream.launch_builder(&fn_scale);
            b.arg(&mut *d_buf).arg(&inv_n).arg(&n_i);
            unsafe { b.launch(cfg_n) }.map_err(|e| format!("launch ntt scale: {e}"))?;
        }

        st.stream
            .clone_dtoh(&*d_buf)
            .map_err(|e| format!("dtoh ntt out: {e}"))
    }

    /// Build the device-resident FDL-UPOLA state of `docs/CUDA_PERF_PLAN.md` section 1.
    ///
    /// Everything that is a pure function of the preset is uploaded exactly once:
    /// * `kern_l` / `kern_r` — flat `[n_parts][slots][n]` NTT-domain kernels,
    /// * the concatenated forward/inverse twiddle stages,
    /// * the frequency-domain delay line `[n_parts - 1][slots][n]`,
    /// * both ear accumulators (`[2][n]`) and the per-channel hop scratch (`[slots][n]`).
    ///
    /// A streaming block then runs forward transforms, pointwise accumulation and both
    /// inverse transforms entirely on the device; only the inverse-NTT result is read back.
    #[allow(clippy::too_many_arguments)]
    pub fn create_upola_state(
        &self,
        n: usize,
        slots: usize,
        n_parts: usize,
        inv_n: u64,
        kern_l: &[u64],
        kern_r: &[u64],
        twiddles_fwd: &[Vec<u64>],
        twiddles_inv: &[Vec<u64>],
    ) -> Result<CudaUpolaState, String> {
        if !n.is_power_of_two() || n < 2 {
            return Err(format!("UPOLA NTT length {n} is not a power of two >= 2"));
        }
        if slots == 0 || n_parts == 0 {
            return Err("UPOLA state requires slots > 0 and n_parts > 0".into());
        }
        if n > i32::MAX as usize || slots > i32::MAX as usize || n_parts > i32::MAX as usize {
            return Err("UPOLA state dimensions exceed i32 kernel indexing".into());
        }
        let log_n = n.trailing_zeros() as usize;
        // Validate the stage count before touching `1 << stage`: a caller passing more
        // stages than a shift can express must get an error, not a shift-overflow panic.
        validate_upola_stage_count(twiddles_fwd, twiddles_inv, log_n)?;
        let shared_mem_bytes = n
            .checked_mul(std::mem::size_of::<u64>())
            .filter(|&b| b <= u32::MAX as usize)
            .ok_or_else(|| format!("UPOLA NTT N={n} overflows the shared-memory request"))?
            as u32;
        if shared_mem_bytes as usize > self.max_dynamic_shared {
            return Err(format!(
                "UPOLA NTT N={n} needs {shared_mem_bytes} B dynamic shared memory, device allows {} B",
                self.max_dynamic_shared
            ));
        }
        let elem = n_parts
            .checked_mul(slots)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| "UPOLA kernel table length overflow".to_string())?;
        if kern_l.len() != elem || kern_r.len() != elem {
            return Err(format!(
                "UPOLA kernel tables must be {elem} words ([{n_parts}][{slots}][{n}]), got {} and {}",
                kern_l.len(),
                kern_r.len()
            ));
        }
        let fdl_slots = n_parts - 1;
        let fdl_alloc = (fdl_slots * slots * n).max(1);
        let acc_alloc = 2 * n;

        // Concatenate and upload the twiddle stages (the same bytes the legacy path reads).
        let mut tw_fwd_host = Vec::with_capacity(n - 1);
        let mut tw_inv_host = Vec::with_capacity(n - 1);
        for (stage, (fwd, inv)) in twiddles_fwd.iter().zip(twiddles_inv).enumerate() {
            let want = 1usize << stage;
            if fwd.len() != want || inv.len() != want {
                return Err(format!(
                    "UPOLA twiddle stage {stage} length ({}, {}) != {want}",
                    fwd.len(),
                    inv.len()
                ));
            }
            tw_fwd_host.extend_from_slice(fwd);
            tw_inv_host.extend_from_slice(inv);
        }
        if tw_fwd_host.len() != n - 1 || tw_inv_host.len() != n - 1 {
            return Err("UPOLA twiddle stage count/length mismatch".into());
        }

        let d_fdl = self
            .ts()?
            .stream
            .alloc_zeros::<u64>(fdl_alloc)
            .map_err(|e| format!("alloc upola fdl: {e}"))?;
        let d_kern_l = self
            .ts()?
            .stream
            .clone_htod(kern_l)
            .map_err(|e| format!("htod upola kern_l: {e}"))?;
        let d_kern_r = self
            .ts()?
            .stream
            .clone_htod(kern_r)
            .map_err(|e| format!("htod upola kern_r: {e}"))?;
        let d_acc = self
            .ts()?
            .stream
            .alloc_zeros::<u64>(acc_alloc)
            .map_err(|e| format!("alloc upola acc: {e}"))?;
        let d_scratch = self
            .ts()?
            .stream
            .alloc_zeros::<u64>(slots * n)
            .map_err(|e| format!("alloc upola scratch: {e}"))?;
        let d_tw_fwd = self
            .ts()?
            .stream
            .clone_htod(&tw_fwd_host)
            .map_err(|e| format!("htod upola tw_fwd: {e}"))?;
        let d_tw_inv = self
            .ts()?
            .stream
            .clone_htod(&tw_inv_host)
            .map_err(|e| format!("htod upola tw_inv: {e}"))?;
        // Batch staging starts empty; `process_aligned_hops_batched` grows it to the largest
        // requested batch and drops every captured graph when the pointers change.
        let d_batch_in = self
            .ts()?
            .stream
            .null::<u64>()
            .map_err(|e| format!("alloc upola batch input: {e}"))?;
        let d_batch_out = self
            .ts()?
            .stream
            .null::<u64>()
            .map_err(|e| format!("alloc upola batch output: {e}"))?;

        // The fused kernel's dynamic shared-memory ceiling is set once in `init` (device max);
        // the per-state `n * 8` request is carried by `LaunchConfig::shared_mem_bytes`.
        let fn_fused = self
            .ntt_mod
            .load_function("abras_goldilocks_ntt_fused_inplace")
            .map_err(|e| format!("load goldilocks_ntt_fused_inplace: {e}"))?;
        let fn_accum = self
            .ntt_mod
            .load_function("abras_goldilocks_upola_accumulate")
            .map_err(|e| format!("load goldilocks_upola_accumulate: {e}"))?;
        let fn_mac_row = self
            .ntt_mod
            .load_function("abras_goldilocks_upola_mac_scratch")
            .map_err(|e| format!("load goldilocks_upola_mac_scratch: {e}"))?;

        Ok(CudaUpolaState {
            stream: self.ts()?.stream.clone(),
            n,
            log_n: log_n as i32,
            slots,
            n_parts,
            fdl_slots,
            inv_n,
            d_fdl,
            d_kern_l,
            d_kern_r,
            d_acc,
            d_scratch,
            d_tw_fwd,
            d_tw_inv,
            d_batch_in,
            d_batch_out,
            batch_graphs: HashMap::new(),
            fn_fused,
            fn_accum,
            fn_mac_row,
        })
    }
}

impl AbrasCudaRuntime {
    /// Create the device-resident World-Space NUPOLA late-bus state (`pose_bus.cu`).
    ///
    /// `h_*` are the folded filter spectra in `[group][part][channel][bin]` order with
    /// `group = ear * hoa + i`: head partitions `0..head_parts` at `head_bins` bins each,
    /// then tail partitions at `tail_bins` bins each, so one group is
    /// `channels * (head_parts * head_bins + tail_parts * tail_bins)` complex values and
    /// channel `ch` is the term-major stride inside a partition. `dec_*` are the
    /// pose-folded decoders `[ear][hoa][bin]` on each level's own bin grid.
    ///
    /// The filters and decoders stay resident; [`PoseBusState::run_level`] then copies only
    /// the current input-block spectra per hop and reads back the two decoded ear spectra.
    #[allow(clippy::too_many_arguments)]
    pub fn create_pose_bus_state(
        &self,
        head_parts: usize,
        tail_parts: usize,
        channels: usize,
        hoa: usize,
        ears: usize,
        head_bins: usize,
        tail_bins: usize,
        h_re: &[f64],
        h_im: &[f64],
        dec_head_re: &[f64],
        dec_head_im: &[f64],
        dec_tail_re: &[f64],
        dec_tail_im: &[f64],
    ) -> Result<PoseBusState, String> {
        if head_parts < 2 || tail_parts < 2 {
            return Err(format!(
                "pose bus requires >= 2 partitions per level for the input delay line, \
             got head {head_parts}, tail {tail_parts}"
            ));
        }
        if channels == 0 || hoa == 0 || ears == 0 || head_bins < 2 || tail_bins < 2 {
            return Err(
                "pose bus requires channels/hoa/ears > 0 and bins >= 2 on both levels".into(),
            );
        }
        let groups = ears
            .checked_mul(hoa)
            .ok_or_else(|| "pose bus group count overflow".to_string())?;
        let level_bins = head_parts
            .checked_mul(head_bins)
            .and_then(|v| {
                tail_parts
                    .checked_mul(tail_bins)
                    .and_then(|t| v.checked_add(t))
            })
            .ok_or_else(|| "pose bus partition/bin count overflow".to_string())?;
        let group_stride = channels
            .checked_mul(level_bins)
            .ok_or_else(|| "pose bus group stride overflow".to_string())?;
        let h_len = groups
            .checked_mul(group_stride)
            .ok_or_else(|| "pose bus filter table overflow".to_string())?;
        if h_re.len() != h_len || h_im.len() != h_len {
            return Err(format!(
                "pose bus folded filters must be {h_len} samples ([{groups}][{group_stride}] \
             complex), got {} and {}",
                h_re.len(),
                h_im.len()
            ));
        }
        // Every dimension below reaches the kernels as an `int`. A value above i32::MAX
        // would wrap negative and turn the filter/ring indexing into an out-of-bounds read.
        for (what, v) in [
            ("channels", channels),
            ("hoa", hoa),
            ("ears", ears),
            ("head_parts", head_parts),
            ("tail_parts", tail_parts),
            ("head_bins", head_bins),
            ("tail_bins", tail_bins),
            ("groups", groups),
            ("level_bins", level_bins),
            ("group_stride", group_stride),
        ] {
            if v > i32::MAX as usize {
                return Err(format!("pose bus {what} {v} exceeds i32 kernel indexing"));
            }
        }
        let dec_head_len = groups * head_bins;
        let dec_tail_len = groups * tail_bins;
        for (name, re, im, want) in [
            ("head decoder", dec_head_re, dec_head_im, dec_head_len),
            ("tail decoder", dec_tail_re, dec_tail_im, dec_tail_len),
        ] {
            if re.len() != want || im.len() != want {
                return Err(format!(
                    "pose bus {name} must be {want} samples ([{ears}][{hoa}][bin]), got {} and {}",
                    re.len(),
                    im.len()
                ));
            }
        }

        let head_ring = (head_parts - 1) * channels * head_bins;
        let tail_ring = (tail_parts - 1) * channels * tail_bins;
        let max_bins = head_bins.max(tail_bins);
        let stage = channels * max_bins;
        let y = groups * max_bins;
        let z = ears * max_bins;

        let alloc_zero = |n: usize, what: &str| -> Result<CudaSlice<f64>, String> {
            self.ts()?
                .stream
                .alloc_zeros::<f64>(n)
                .map_err(|e| format!("alloc pose bus {what}: {e}"))
        };
        let d_h_re = self
            .ts()?
            .stream
            .clone_htod(h_re)
            .map_err(|e| format!("htod pose bus filters re: {e}"))?;
        let d_h_im = self
            .ts()?
            .stream
            .clone_htod(h_im)
            .map_err(|e| format!("htod pose bus filters im: {e}"))?;
        let d_dec_head_re = self
            .ts()?
            .stream
            .clone_htod(dec_head_re)
            .map_err(|e| format!("htod pose bus head decoder re: {e}"))?;
        let d_dec_head_im = self
            .ts()?
            .stream
            .clone_htod(dec_head_im)
            .map_err(|e| format!("htod pose bus head decoder im: {e}"))?;
        let d_dec_tail_re = self
            .ts()?
            .stream
            .clone_htod(dec_tail_re)
            .map_err(|e| format!("htod pose bus tail decoder re: {e}"))?;
        let d_dec_tail_im = self
            .ts()?
            .stream
            .clone_htod(dec_tail_im)
            .map_err(|e| format!("htod pose bus tail decoder im: {e}"))?;

        let levels = [
            PoseBusLevel {
                parts: head_parts,
                nb: head_bins,
                pbase: 0,
                ring_re: alloc_zero(head_ring, "head delay line re")?,
                ring_im: alloc_zero(head_ring, "head delay line im")?,
                dec_re: d_dec_head_re,
                dec_im: d_dec_head_im,
                pos: 0,
            },
            PoseBusLevel {
                parts: tail_parts,
                nb: tail_bins,
                pbase: head_parts * channels * head_bins,
                ring_re: alloc_zero(tail_ring, "tail delay line re")?,
                ring_im: alloc_zero(tail_ring, "tail delay line im")?,
                dec_re: d_dec_tail_re,
                dec_im: d_dec_tail_im,
                pos: 0,
            },
        ];

        let fn_store = self
            .pose_bus_mod
            .load_function("abras_pose_bus_store")
            .map_err(|e| format!("load pose_bus_store: {e}"))?;
        let fn_mac = self
            .pose_bus_mod
            .load_function("abras_pose_bus_mac")
            .map_err(|e| format!("load pose_bus_mac: {e}"))?;
        let fn_decode = self
            .pose_bus_mod
            .load_function("abras_pose_bus_decode")
            .map_err(|e| format!("load pose_bus_decode: {e}"))?;

        Ok(PoseBusState {
            stream: self.ts()?.stream.clone(),
            channels,
            hoa,
            ears,
            group_stride,
            d_h_re,
            d_h_im,
            levels,
            d_stage_re: alloc_zero(stage, "input staging re")?,
            d_stage_im: alloc_zero(stage, "input staging im")?,
            d_y_re: alloc_zero(y, "bus accumulator re")?,
            d_y_im: alloc_zero(y, "bus accumulator im")?,
            d_z_re: alloc_zero(z, "decoded ear spectra re")?,
            d_z_im: alloc_zero(z, "decoded ear spectra im")?,
            fn_store,
            fn_mac,
            fn_decode,
            // Everything the creation call moves across PCIe: the folded filters once and
            // both pose-folded decoders once.
            h2d_bytes: 8
                * (h_re.len()
                    + h_im.len()
                    + dec_head_re.len()
                    + dec_head_im.len()
                    + dec_tail_re.len()
                    + dec_tail_im.len()) as u64,
            d2h_bytes: 0,
        })
    }
}

/// One resident level of the World-Space NUPOLA late bus: its delay line, its
/// pose-folded decoder and the ring write position.
pub struct PoseBusLevel {
    parts: usize,
    nb: usize,
    /// First partition of this level inside a group.
    pbase: usize,
    /// `[parts - 1][channels][nb]` input-spectra delay line.
    ring_re: CudaSlice<f64>,
    ring_im: CudaSlice<f64>,
    /// `[ears][hoa][nb]` pose-folded MagLS decoder D'(k) = D(k) * R.
    dec_re: CudaSlice<f64>,
    dec_im: CudaSlice<f64>,
    pos: usize,
}

impl std::fmt::Debug for PoseBusLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoseBusLevel")
            .field("parts", &self.parts)
            .field("nb", &self.nb)
            .field("pbase", &self.pbase)
            .field("pos", &self.pos)
            .finish_non_exhaustive()
    }
}

/// Device-resident World-Space NUPOLA late-bus state.
///
/// Folded filters, both pose-folded decoders and the per-level input delay lines live
/// in VRAM, so a hop uploads only the current input-block spectra and downloads only
/// the decoded ear spectra. Every multiply/add is an explicit non-contracted IEEE
/// operation in the CPU reference order, so the decoded spectra are bit-identical to
/// `plus.rs` `LateHoaBus`.
pub struct PoseBusState {
    stream: Arc<CudaStream>,
    channels: usize,
    hoa: usize,
    ears: usize,
    /// `channels * (head_parts * head_bins + tail_parts * tail_bins)`.
    group_stride: usize,
    /// `[groups][group_stride]` folded filter spectra.
    d_h_re: CudaSlice<f64>,
    d_h_im: CudaSlice<f64>,
    /// Head level 0, tail level 1.
    levels: [PoseBusLevel; 2],
    /// `[channels][max_bins]` current input-block spectra staged per hop.
    d_stage_re: CudaSlice<f64>,
    d_stage_im: CudaSlice<f64>,
    /// `[groups][max_bins]` bus accumulator scratch.
    d_y_re: CudaSlice<f64>,
    d_y_im: CudaSlice<f64>,
    /// `[ears][max_bins]` decoded ear spectra.
    d_z_re: CudaSlice<f64>,
    d_z_im: CudaSlice<f64>,
    fn_store: CudaFunction,
    fn_mac: CudaFunction,
    fn_decode: CudaFunction,
    /// Cumulative bytes moved over PCIe: `(host-to-device, device-to-host)`.
    /// Filters and decoders contribute once at creation (decoders again per pose
    /// change); each [`Self::run_level`] adds only the input spectra up and the two
    /// decoded ear spectra down.
    h2d_bytes: u64,
    d2h_bytes: u64,
}

impl std::fmt::Debug for PoseBusState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoseBusState")
            .field("channels", &self.channels)
            .field("hoa", &self.hoa)
            .field("ears", &self.ears)
            .field("group_stride", &self.group_stride)
            .field("levels", &self.levels)
            .finish_non_exhaustive()
    }
}

impl PoseBusState {
    /// `(channels, hoa, ears)`.
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.channels, self.hoa, self.ears)
    }

    /// FFT bin count of a level (head = 0, tail = 1).
    pub fn bins(&self, level: usize) -> usize {
        self.levels[level].nb
    }

    /// Partition count of a level.
    pub fn parts(&self, level: usize) -> usize {
        self.levels[level].parts
    }

    /// Replace one level's pose-folded decoder, `[ears][hoa][bin]` split re/im.
    pub fn upload_decoder(&mut self, level: usize, re: &[f64], im: &[f64]) -> Result<(), String> {
        if level > 1 {
            return Err(format!("pose bus level {level} out of range"));
        }
        let lvl = &mut self.levels[level];
        let want = self.ears * self.hoa * lvl.nb;
        if re.len() != want || im.len() != want {
            return Err(format!(
                "pose bus level {level} decoder must be {want} samples ([{}][{}][{}]), \
                 got {} and {}",
                self.ears,
                self.hoa,
                lvl.nb,
                re.len(),
                im.len()
            ));
        }
        self.stream
            .memcpy_htod(re, &mut lvl.dec_re)
            .map_err(|e| format!("htod pose bus level {level} decoder re: {e}"))?;
        self.stream
            .memcpy_htod(im, &mut lvl.dec_im)
            .map_err(|e| format!("htod pose bus level {level} decoder im: {e}"))?;
        self.h2d_bytes += 8 * (re.len() + im.len()) as u64;
        Ok(())
    }

    /// Cumulative `(host-to-device, device-to-host)` bytes this resident state has
    /// moved: filters and decoders at creation, decoders per pose change, then per
    /// [`Self::run_level`] only the `[channels][bins]` input spectra up and the
    /// `[ears][bins]` decoded ear spectra down.
    pub fn traffic_bytes(&self) -> (u64, u64) {
        (self.h2d_bytes, self.d2h_bytes)
    }

    /// Zero both delay lines, the staging buffer and the scratch banks (stream reset).
    pub fn reset(&mut self) -> Result<(), String> {
        for (level, lvl) in self.levels.iter_mut().enumerate() {
            self.stream
                .memset_zeros(&mut lvl.ring_re)
                .map_err(|e| format!("memset pose bus level {level} delay line re: {e}"))?;
            self.stream
                .memset_zeros(&mut lvl.ring_im)
                .map_err(|e| format!("memset pose bus level {level} delay line im: {e}"))?;
            lvl.pos = 0;
        }
        for (name, buf) in [
            ("staging re", &mut self.d_stage_re),
            ("staging im", &mut self.d_stage_im),
            ("accumulator re", &mut self.d_y_re),
            ("accumulator im", &mut self.d_y_im),
            ("decoded re", &mut self.d_z_re),
            ("decoded im", &mut self.d_z_im),
        ] {
            self.stream
                .memset_zeros(buf)
                .map_err(|e| format!("memset pose bus {name}: {e}"))?;
        }
        Ok(())
    }

    /// Launch the store/MAC/decode kernels for the staged input spectra of `level`,
    /// without any host round trip. The caller uploads `d_stage_*` first.
    fn launch_level(&mut self, level: usize) -> Result<(), String> {
        let lvl = &mut self.levels[level];
        let row = self.channels * lvl.nb;
        let nb_i = lvl.nb as i32;
        let channels_i = self.channels as i32;
        let parts_i = lvl.parts as i32;
        let fdl = lvl.parts - 1;
        let fdl_i = fdl as i32;
        let pos_i = lvl.pos as i32;
        let row_i = row as i32;
        let gstride_i = self.group_stride as i32;
        let pbase_i = lvl.pbase as i32;
        let groups = self.ears * self.hoa;
        let hoa_i = self.hoa as i32;
        let ears_i = self.ears as i32;

        let cfg_store = LaunchConfig {
            grid_dim: ((row as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        let cfg_mac = LaunchConfig {
            grid_dim: ((lvl.nb as u32).div_ceil(128), groups as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_mac);
        b.arg(&self.d_stage_re)
            .arg(&self.d_stage_im)
            .arg(&lvl.ring_re)
            .arg(&lvl.ring_im)
            .arg(&self.d_h_re)
            .arg(&self.d_h_im)
            .arg(&mut self.d_y_re)
            .arg(&mut self.d_y_im)
            .arg(&nb_i)
            .arg(&channels_i)
            .arg(&parts_i)
            .arg(&fdl_i)
            .arg(&pos_i)
            .arg(&gstride_i)
            .arg(&pbase_i);
        unsafe { b.launch(cfg_mac) }.map_err(|e| format!("launch pose_bus_mac: {e}"))?;

        let cfg_dec = LaunchConfig {
            grid_dim: ((lvl.nb as u32).div_ceil(128), self.ears as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = self.stream.launch_builder(&self.fn_decode);
        b.arg(&self.d_y_re)
            .arg(&self.d_y_im)
            .arg(&lvl.dec_re)
            .arg(&lvl.dec_im)
            .arg(&mut self.d_z_re)
            .arg(&mut self.d_z_im)
            .arg(&nb_i)
            .arg(&hoa_i)
            .arg(&ears_i);
        unsafe { b.launch(cfg_dec) }.map_err(|e| format!("launch pose_bus_decode: {e}"))?;

        // The delay-line write comes last: partition `p = parts - 1` reads the slot being
        // written here, exactly like the CPU reference (which stores the completed block
        // only after the whole partition sum).
        let mut b = self.stream.launch_builder(&self.fn_store);
        b.arg(&self.d_stage_re)
            .arg(&self.d_stage_im)
            .arg(&mut lvl.ring_re)
            .arg(&mut lvl.ring_im)
            .arg(&row_i)
            .arg(&pos_i);
        unsafe { b.launch(cfg_store) }.map_err(|e| format!("launch pose_bus_store: {e}"))?;
        Ok(())
    }

    /// Run one due level of the bus: upload the current input-block spectra
    /// (`[channels][bins]` split re/im), apply the resident folded filters and the
    /// pose-folded decoder, and return the two decoded ear spectra (`[ears][bins]`).
    pub fn run_level(
        &mut self,
        level: usize,
        x_re: &[f64],
        x_im: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if level > 1 {
            return Err(format!("pose bus level {level} out of range"));
        }
        let row = self.channels * self.levels[level].nb;
        if x_re.len() != row || x_im.len() != row {
            return Err(format!(
                "pose bus level {level} input must be {row} samples ([{}][{}]), got {} and {}",
                self.channels,
                self.levels[level].nb,
                x_re.len(),
                x_im.len()
            ));
        }
        self.stream
            .memcpy_htod(x_re, &mut self.d_stage_re)
            .map_err(|e| format!("htod pose bus level {level} spectra re: {e}"))?;
        self.stream
            .memcpy_htod(x_im, &mut self.d_stage_im)
            .map_err(|e| format!("htod pose bus level {level} spectra im: {e}"))?;
        self.h2d_bytes += 8 * (x_re.len() + x_im.len()) as u64;
        self.launch_level(level)?;

        // Download exactly this level's ear spectra. The accumulator/decoded banks are
        // sized for the wider grid (`max(head_bins, tail_bins)`), so a whole-buffer
        // readback would ship tail-sized padding on every head hop.
        let want = self.ears * self.levels[level].nb;
        let mut zr = vec![0.0_f64; want];
        let mut zi = vec![0.0_f64; want];
        self.stream
            .memcpy_dtoh(&self.d_z_re.slice(0..want), &mut zr)
            .map_err(|e| format!("dtoh pose bus level {level} decoded re: {e}"))?;
        self.stream
            .memcpy_dtoh(&self.d_z_im.slice(0..want), &mut zi)
            .map_err(|e| format!("dtoh pose bus level {level} decoded im: {e}"))?;
        self.d2h_bytes += 8 * (2 * want) as u64;

        let fdl = self.levels[level].parts - 1;
        self.levels[level].pos = (self.levels[level].pos + 1) % fdl;
        Ok((zr, zi))
    }

    /// Kernel-only timing of the interleaved production hop shape: one head-level
    /// store/MAC/decode launch on every hop plus one tail-level launch every
    /// `tail_ratio` hops, all queued back to back on the resident stream. The caller
    /// stages both levels first (`run_level` per level) so no host round trip is timed.
    pub fn bench_hop_shape(
        &mut self,
        hops: usize,
        tail_ratio: usize,
    ) -> Result<PoseBusHopTiming, String> {
        if hops == 0 || tail_ratio == 0 || !hops.is_multiple_of(tail_ratio) {
            return Err(format!(
                "pose bus hop bench needs a positive hop count that is a multiple of \
                 the tail ratio {tail_ratio}, got {hops}"
            ));
        }
        self.launch_level(0)?;
        self.launch_level(1)?;
        self.stream
            .synchronize()
            .map_err(|e| format!("sync pose bus hop bench warm-up: {e}"))?;

        let start = std::time::Instant::now();
        for _ in 0..hops {
            self.launch_level(0)?;
        }
        self.stream
            .synchronize()
            .map_err(|e| format!("sync pose bus hop bench head: {e}"))?;
        let head_secs_per_launch = start.elapsed().as_secs_f64() / hops as f64;

        let tail_launches = hops / tail_ratio;
        let start = std::time::Instant::now();
        for _ in 0..tail_launches {
            self.launch_level(1)?;
        }
        self.stream
            .synchronize()
            .map_err(|e| format!("sync pose bus hop bench tail: {e}"))?;
        let tail_secs_per_launch = start.elapsed().as_secs_f64() / tail_launches as f64;

        let start = std::time::Instant::now();
        for h in 0..hops {
            self.launch_level(0)?;
            if h % tail_ratio == tail_ratio - 1 {
                self.launch_level(1)?;
            }
        }
        self.stream
            .synchronize()
            .map_err(|e| format!("sync pose bus hop bench mixed: {e}"))?;
        Ok(PoseBusHopTiming {
            secs_per_hop: start.elapsed().as_secs_f64() / hops as f64,
            head_secs_per_launch,
            tail_secs_per_launch,
        })
    }
}

/// Kernel-only timing of the interleaved production hop shape, see
/// [`PoseBusState::bench_hop_shape`].
#[derive(Debug, Clone, Copy)]
pub struct PoseBusHopTiming {
    /// Mixed-shape stream time divided by the hop count.
    pub secs_per_hop: f64,
    /// One head-level store/MAC/decode launch measured alone (one per hop).
    pub head_secs_per_launch: f64,
    /// One tail-level store/MAC/decode launch measured alone (one per `tail_ratio` hops).
    pub tail_secs_per_launch: f64,
}

/// Device-resident FDL-UPOLA state for the exact Goldilocks NTT engine.
///
/// The delay line, NTT-domain kernels, both ear accumulators, the per-hop scratch row and
/// the twiddle stages all live in VRAM, so a streaming block costs only one H2D per active
/// channel and one D2H for the final inverse transform, instead of the per-transform host
/// round trip of [`AbrasCudaRuntime::run_goldilocks_ntt_transform`]. Every operation is exact
/// integer modular arithmetic in arrival order, so results are bit-identical to the CPU
/// `BinauralPlus` UPOLA loops.
pub struct CudaUpolaState {
    stream: Arc<CudaStream>,
    n: usize,
    log_n: i32,
    slots: usize,
    n_parts: usize,
    fdl_slots: usize,
    inv_n: u64,
    /// `[fdl_slots][slots][n]` frequency-domain delay line.
    d_fdl: CudaSlice<u64>,
    /// `[n_parts][slots][n]` NTT-domain left/right kernels.
    d_kern_l: CudaSlice<u64>,
    d_kern_r: CudaSlice<u64>,
    /// `[2][n]` — left ear at `0..n`, right ear at `n..2n`.
    d_acc: CudaSlice<u64>,
    /// `[slots][n]` transform scratch for sub-block / single-partition hops.
    d_scratch: CudaSlice<u64>,
    d_tw_fwd: CudaSlice<u64>,
    d_tw_inv: CudaSlice<u64>,
    /// Per-batch input staging `[batch][slots][n]`, filled by one H2D per batch.
    d_batch_in: CudaSlice<u64>,
    /// Per-batch output staging `[batch][2][n]`, drained by one D2H per batch.
    d_batch_out: CudaSlice<u64>,
    /// Lazily captured batched-hop graphs, keyed by `(hops per batch, start phase, mask)`.
    /// Cleared whenever the staging buffers are reallocated, since a graph bakes their
    /// device pointers into its memcpy nodes.
    batch_graphs: HashMap<(usize, usize, u32), SendGraph>,
    fn_fused: CudaFunction,
    fn_accum: CudaFunction,
    fn_mac_row: CudaFunction,
}

/// A captured CUDA graph owned by a [`CudaUpolaState`].
///
/// `CudaGraph` holds raw `CUgraph`/`CUgraphExec` handles and cudarc deliberately does not
/// mark it `Send` (graph objects must not be accessed concurrently). The state owns the
/// graph, only touches it through `&mut self`, and `abras-core` keeps the state behind a
/// `Mutex`, so moving the state to another thread cannot access the graph concurrently.
struct SendGraph(CudaGraph);
unsafe impl Send for SendGraph {}

impl std::fmt::Debug for CudaUpolaState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaUpolaState")
            .field("n", &self.n)
            .field("slots", &self.slots)
            .field("n_parts", &self.n_parts)
            .field("fdl_slots", &self.fdl_slots)
            .finish_non_exhaustive()
    }
}

/// `ABRAS_SABOTAGE_UPOLA_BATCH=1`: corrupt one output word in the batched hop path so the
/// batched-vs-per-hop parity test fails. Test-only and cached once per process; `0`, empty,
/// or any other value disables it, so a sabotage matrix exporting `0` cannot perturb the
/// shipped path.
#[cfg(test)]
#[inline]
fn upola_batch_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPOLA_BATCH").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn upola_batch_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_UPOLA_BATCH_HEAD=1`: key captured graph phases on call-relative offsets
/// instead of the absolute ring head, so a second call replays writes into the wrong ring
/// rows. Test-only and cached once per process; `0`, empty, or any other value disables it.
#[cfg(test)]
#[inline]
fn upola_batch_head_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_UPOLA_BATCH_HEAD").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn upola_batch_head_sabotage() -> bool {
    false
}

impl CudaUpolaState {
    /// Transform length (`N_FFT`).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of uniform partitions.
    pub fn n_parts(&self) -> usize {
        self.n_parts
    }

    /// Number of channel slots.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Zero the whole delay line and accumulator bank (stream reset / preset reload).
    pub fn reset(&mut self) -> Result<(), String> {
        self.stream
            .memset_zeros(&mut self.d_fdl)
            .map_err(|e| format!("memset upola fdl: {e}"))?;
        self.stream
            .memset_zeros(&mut self.d_acc)
            .map_err(|e| format!("memset upola acc: {e}"))
    }

    fn check_fdl_row(&self, head: usize) -> Result<(), String> {
        if self.fdl_slots == 0 || head >= self.fdl_slots {
            return Err(format!(
                "UPOLA head {head} out of range for {} delay-line slots",
                self.fdl_slots
            ));
        }
        Ok(())
    }

    /// Zero one delay-line row (`[slots][n]`), the exact analogue of the CPU
    /// `ntt_fdl[head][ch].fill(0)` for silent or absent channels.
    pub fn zero_fdl_row(&mut self, head: usize) -> Result<(), String> {
        self.check_fdl_row(head)?;
        let begin = head * self.slots * self.n;
        let end = begin + self.slots * self.n;
        let mut row = self.d_fdl.slice_mut(begin..end);
        self.stream
            .memset_zeros(&mut row)
            .map_err(|e| format!("memset upola fdl row: {e}"))
    }

    /// Upload one quantized time-domain block (exactly `n` words, zero padded) into the
    /// delay line row for channel `ch`.
    pub fn upload_fdl_row(&mut self, head: usize, ch: usize, data: &[u64]) -> Result<(), String> {
        self.check_fdl_row(head)?;
        if ch >= self.slots || data.len() != self.n {
            return Err(format!(
                "UPOLA fdl upload ch={ch} len={} (slots={}, n={})",
                data.len(),
                self.slots,
                self.n
            ));
        }
        let begin = (head * self.slots + ch) * self.n;
        let mut dst = self.d_fdl.slice_mut(begin..begin + self.n);
        self.stream
            .memcpy_htod(data, &mut dst)
            .map_err(|e| format!("htod upola fdl row: {e}"))
    }

    /// Upload one quantized hop into the per-channel scratch row (sub-block path).
    pub fn upload_scratch_row(&mut self, ch: usize, data: &[u64]) -> Result<(), String> {
        if ch >= self.slots || data.len() != self.n {
            return Err(format!(
                "UPOLA scratch upload ch={ch} len={} (slots={}, n={})",
                data.len(),
                self.slots,
                self.n
            ));
        }
        let begin = ch * self.n;
        let mut dst = self.d_scratch.slice_mut(begin..begin + self.n);
        self.stream
            .memcpy_htod(data, &mut dst)
            .map_err(|e| format!("htod upola scratch row: {e}"))
    }

    /// Forward-transform every channel row of the scratch bank whose mask bit is set.
    pub fn forward_scratch(&mut self, channel_mask: u32) -> Result<(), String> {
        let log_n = self.log_n;
        let shared_mem_bytes = (self.n * std::mem::size_of::<u64>()) as u32;
        let zero_scale = 0u64;
        let no_scale = 0i32;
        let batch = self.slots.max(1) as u32;
        let mut builder = self.stream.launch_builder(&self.fn_fused);
        builder
            .arg(&mut self.d_scratch)
            .arg(&self.d_tw_fwd)
            .arg(&log_n)
            .arg(&zero_scale)
            .arg(&no_scale)
            .arg(&channel_mask);
        let cfg = LaunchConfig {
            grid_dim: (batch, 1, 1),
            block_dim: (NTT_FUSED_THREADS, 1, 1),
            shared_mem_bytes,
        };
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch upola forward scratch: {e}"))?;
        Ok(())
    }

    /// Forward-transform every channel row of delay-line row `head` whose mask bit is set.
    pub fn forward_fdl_row(&mut self, head: usize, channel_mask: u32) -> Result<(), String> {
        self.check_fdl_row(head)?;
        let log_n = self.log_n;
        let shared_mem_bytes = (self.n * std::mem::size_of::<u64>()) as u32;
        let zero_scale = 0u64;
        let no_scale = 0i32;
        let begin = head * self.slots * self.n;
        let end = begin + self.slots * self.n;
        let batch = self.slots.max(1) as u32;
        let mut row = self.d_fdl.slice_mut(begin..end);
        let mut builder = self.stream.launch_builder(&self.fn_fused);
        builder
            .arg(&mut row)
            .arg(&self.d_tw_fwd)
            .arg(&log_n)
            .arg(&zero_scale)
            .arg(&no_scale)
            .arg(&channel_mask);
        let cfg = LaunchConfig {
            grid_dim: (batch, 1, 1),
            block_dim: (NTT_FUSED_THREADS, 1, 1),
            shared_mem_bytes,
        };
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch upola forward fdl: {e}"))?;
        Ok(())
    }

    /// Exact tail accumulation from the delay line into both ear accumulators.
    ///
    /// `p_start = 0, p_end = 1` reproduces the CPU partition-0 accumulate from the completed
    /// row at `head`; `p_start = 1, p_end = n_parts` reproduces the tail sum over the
    /// `n_parts - 1` stored rows, walking back in time exactly as the CPU loop does.
    pub fn accumulate_fdl(
        &mut self,
        head: usize,
        p_start: usize,
        p_end: usize,
        channel_mask: u32,
    ) -> Result<(), String> {
        self.accumulate_fdl_impl(head, p_start, p_end, channel_mask, 0, false)
    }

    /// Accumulate the deferred tail of the *next* output block from the pre-write delay line:
    /// `sum_{p=1}^{n_parts-1} x_{j-p} h_p`, where block `j-p` lives in row
    /// `(head + fdl_slots - p) % fdl_slots`. Overwrites both ear accumulators.
    ///
    /// Called by the partial-block path at the first hop of a block, before any hop of block
    /// `j` has been written into the delay line. An aligned block folds this same sum into
    /// its partition-0 inverse instead (see [`Self::accumulate_fdl_add_p0`]).
    pub fn accumulate_fdl_prev(&mut self, head: usize, channel_mask: u32) -> Result<(), String> {
        self.accumulate_fdl_impl(head, 1, self.n_parts, channel_mask, 1, false)
    }

    /// Add the partition-0 term of the completed row at `head` to the existing accumulator,
    /// completing the single-inverse UPOLA sum `U_j = x_j h_0 + sum_{p=1}^{P-1} x_{j-p} h_p`.
    pub fn accumulate_fdl_add_p0(&mut self, head: usize, channel_mask: u32) -> Result<(), String> {
        self.accumulate_fdl_impl(head, 0, 1, channel_mask, 0, true)
    }

    fn accumulate_fdl_impl(
        &mut self,
        head: usize,
        p_start: usize,
        p_end: usize,
        channel_mask: u32,
        slot_mode: i32,
        add_to_acc: bool,
    ) -> Result<(), String> {
        self.check_fdl_row(head)?;
        if p_start > p_end || p_end > self.n_parts {
            return Err(format!(
                "UPOLA accumulate range {p_start}..{p_end} outside 0..{}",
                self.n_parts
            ));
        }
        let n_i = self.n as i32;
        let slots_i = self.slots as i32;
        let fdl_i = self.fdl_slots as i32;
        let n_parts_i = self.n_parts as i32;
        let ps_i = p_start as i32;
        let pe_i = p_end as i32;
        let head_i = head as i32;
        let add_i = i32::from(add_to_acc);
        let cfg = LaunchConfig {
            grid_dim: ((self.n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.fn_accum);
        builder
            .arg(&self.d_fdl)
            .arg(&self.d_kern_l)
            .arg(&self.d_kern_r)
            .arg(&mut self.d_acc)
            .arg(&n_i)
            .arg(&slots_i)
            .arg(&fdl_i)
            .arg(&n_parts_i)
            .arg(&ps_i)
            .arg(&pe_i)
            .arg(&head_i)
            .arg(&slot_mode)
            .arg(&add_i)
            .arg(&channel_mask);
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch upola accumulate: {e}"))?;
        Ok(())
    }

    /// Partition-0 accumulation from the scratch bank (sub-block and single-partition hops).
    pub fn mac_scratch_partition0(&mut self, channel_mask: u32) -> Result<(), String> {
        let n_i = self.n as i32;
        let slots_i = self.slots as i32;
        let cfg = LaunchConfig {
            grid_dim: ((self.n as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.fn_mac_row);
        builder
            .arg(&self.d_scratch)
            .arg(&self.d_kern_l)
            .arg(&self.d_kern_r)
            .arg(&mut self.d_acc)
            .arg(&n_i)
            .arg(&slots_i)
            .arg(&channel_mask);
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch upola mac scratch: {e}"))?;
        Ok(())
    }

    /// Inverse-transform both ear accumulators in one launch (one block per ear). The
    /// result stays in `d_acc` as `[2][n]`: left ear at `0..n`, right ear at `n..2n`.
    fn launch_inverse_acc(&mut self) -> Result<(), String> {
        let log_n = self.log_n;
        let inv_n = self.inv_n;
        let has_scale = 1i32;
        let all_channels = u32::MAX;
        let shared_mem_bytes = (self.n * std::mem::size_of::<u64>()) as u32;
        let cfg = LaunchConfig {
            grid_dim: (2, 1, 1),
            block_dim: (NTT_FUSED_THREADS, 1, 1),
            shared_mem_bytes,
        };
        let mut builder = self.stream.launch_builder(&self.fn_fused);
        builder
            .arg(&mut self.d_acc)
            .arg(&self.d_tw_inv)
            .arg(&log_n)
            .arg(&inv_n)
            .arg(&has_scale)
            .arg(&all_channels);
        unsafe { builder.launch(cfg) }.map_err(|e| format!("launch upola inverse: {e}"))?;
        Ok(())
    }

    /// Inverse-transform both ear accumulators in one launch (one block per ear) and return
    /// `2 * n` host words: left ear at `0..n`, right ear at `n..2n`.
    pub fn inverse_acc_to_host(&mut self) -> Result<Vec<u64>, String> {
        self.launch_inverse_acc()?;
        self.stream
            .clone_dtoh(&self.d_acc)
            .map_err(|e| format!("dtoh upola inverse: {e}"))
    }

    /// Grow the per-batch staging buffers to `batch_hops` hops. A graph bakes the staging
    /// pointers into its memcpy nodes, so a reallocation drops every captured graph.
    fn ensure_batch_staging(&mut self, batch_hops: usize) -> Result<(), String> {
        let in_words = batch_hops * self.slots * self.n;
        let out_words = batch_hops * 2 * self.n;
        if self.d_batch_in.len() >= in_words && self.d_batch_out.len() >= out_words {
            return Ok(());
        }
        self.d_batch_in = self
            .stream
            .alloc_zeros::<u64>(in_words)
            .map_err(|e| format!("alloc upola batch input ({in_words}): {e}"))?;
        self.d_batch_out = self
            .stream
            .alloc_zeros::<u64>(out_words)
            .map_err(|e| format!("alloc upola batch output ({out_words}): {e}"))?;
        self.batch_graphs.clear();
        Ok(())
    }

    /// Record one aligned hop reading its quantized rows from the batch input staging and
    /// writing its inverse result to the batch output staging. The H2D/D2H stay outside;
    /// this helper is what a captured graph replays.
    fn launch_aligned_hop_batched(
        &mut self,
        head: usize,
        channel_mask: u32,
        in_offset: usize,
        out_offset: usize,
    ) -> Result<(), String> {
        self.accumulate_fdl_prev(head, channel_mask)?;
        self.zero_fdl_row(head)?;
        for ch in 0..self.slots {
            if (channel_mask >> ch) & 1 == 0 {
                continue;
            }
            let src_begin = in_offset + ch * self.n;
            let dst_begin = (head * self.slots + ch) * self.n;
            let src = self.d_batch_in.slice(src_begin..src_begin + self.n);
            let mut dst = self.d_fdl.slice_mut(dst_begin..dst_begin + self.n);
            self.stream
                .memcpy_dtod(&src, &mut dst)
                .map_err(|e| format!("dtod upola batch row: {e}"))?;
        }
        self.forward_fdl_row(head, channel_mask)?;
        self.accumulate_fdl_add_p0(head, channel_mask)?;
        self.launch_inverse_acc()?;
        let mut out = self
            .d_batch_out
            .slice_mut(out_offset..out_offset + 2 * self.n);
        self.stream
            .memcpy_dtod(&self.d_acc, &mut out)
            .map_err(|e| format!("dtod upola batch out: {e}"))?;
        Ok(())
    }

    /// Capture the fixed `batch_hops`-hop sequence for one `(start phase, mask)` into a
    /// replayable graph. Capture records device work without executing it.
    fn capture_batch_graph(
        &mut self,
        batch_hops: usize,
        phase: usize,
        channel_mask: u32,
    ) -> Result<(), String> {
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| format!("begin upola batch capture: {e}"))?;
        let recorded = (|| -> Result<(), String> {
            for j in 0..batch_hops {
                let head = (phase + j) % self.fdl_slots;
                self.launch_aligned_hop_batched(
                    head,
                    channel_mask,
                    j * self.slots * self.n,
                    j * 2 * self.n,
                )?;
            }
            Ok(())
        })();
        match recorded {
            Ok(()) => {
                let graph = self
                    .stream
                    .end_capture(sys::CUgraphInstantiate_flags(0))
                    .map_err(|e| format!("end upola batch capture: {e}"))?
                    .ok_or_else(|| "upola batch capture produced no graph".to_string())?;
                graph
                    .upload()
                    .map_err(|e| format!("upload upola batch graph: {e}"))?;
                self.batch_graphs
                    .insert((batch_hops, phase, channel_mask), SendGraph(graph));
                Ok(())
            }
            Err(e) => {
                // A failed recording leaves the stream in capture mode; terminate it so
                // later work is not swallowed by the capture, then report the failure.
                let _ = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
                Err(e)
            }
        }
    }

    /// Process `hops` consecutive aligned whole hops with one H2D upload and one D2H
    /// download per batch, replaying a captured CUDA graph for every batch that repeats a
    /// `(batch size, ring phase, channel mask)` key. `batch_hops` is clamped to 1..=128.
    ///
    /// `rows` is `[hops][slots][n]` quantized host words (only `channel_mask` channels are
    /// read). Returns `[hops][2][n]`: hop `h`'s left ear at `2*n*h .. 2*n*h + n`, right
    /// ear after it. The arithmetic is exactly the per-hop sequence
    /// (`accumulate_fdl_prev -> zero_fdl_row -> upload -> forward_fdl_row ->
    /// accumulate_fdl_add_p0 -> inverse`), so outputs are bit-identical to driving the
    /// same state one hop at a time.
    ///
    /// `start_head` is the streaming ring head the caller is at (`BinauralPlus::fdl_head`):
    /// this state does not track it, the caller owns it exactly as it does for the per-hop
    /// methods. The call consumes `hops` ring rotations, so the caller advances its head by
    /// `hops` afterwards, matching [`Self::upload_fdl_row`]'s per-hop contract.
    ///
    /// Measured guidance (`cuda_scaling` example, RTX 5070, n=4096, 48 kHz): throughput
    /// reaches its knee at batch 16 (1.23x the per-hop path at one worker, 1.98x at four);
    /// batches 16..64 are all within 5% of the best rate, and batch 128 regresses. Batching costs
    /// `batch * n / sample_rate` seconds of latency (1.37 s at batch 16), so it is for
    /// offline/batch rendering only. The host path is cheaper only below n ~ 256, below
    /// every hop this engine constructs (the NTT block is `2 * UPOLA_PART * scale` >=
    /// 4096 at `sr_scale` 1).
    pub fn process_aligned_hops_batched(
        &mut self,
        rows: &[u64],
        hops: usize,
        channel_mask: u32,
        batch_hops: usize,
        start_head: usize,
    ) -> Result<Vec<u64>, String> {
        if hops == 0 {
            return Ok(Vec::new());
        }
        let want = hops * self.slots * self.n;
        if rows.len() != want {
            return Err(format!(
                "UPOLA batch input must be {want} words ([{hops}][{}][{}]), got {}",
                self.slots,
                self.n,
                rows.len()
            ));
        }
        if self.slots < 32 && (channel_mask >> self.slots) != 0 {
            return Err(format!(
                "UPOLA batch channel mask {channel_mask:#x} outside {} slots",
                self.slots
            ));
        }
        let batch = batch_hops.clamp(1, 128);
        self.ensure_batch_staging(batch)?;
        let mut out = vec![0u64; hops * 2 * self.n];
        // Test-only discrimination switch: corrupts the result so the batched-vs-per-hop
        // parity test fails. Cached once per process; only `1`/`true` enable it.
        let sabotage = upola_batch_sabotage();
        let mut start = 0usize;
        while start < hops {
            let k = (hops - start).min(batch);
            let in_words = k * self.slots * self.n;
            let in_begin = start * self.slots * self.n;
            {
                let mut dst = self.d_batch_in.slice_mut(0..in_words);
                self.stream
                    .memcpy_htod(&rows[in_begin..in_begin + in_words], &mut dst)
                    .map_err(|e| format!("htod upola batch input: {e}"))?;
            }
            // The graph records ring heads, not call-relative offsets: the phase must be
            // the absolute head this batch starts at, or a second call on the same state
            // would replay writes into the wrong ring rows.
            let mut phase = (start_head + start) % self.fdl_slots;
            if upola_batch_head_sabotage() {
                phase = start % self.fdl_slots;
            }
            let key = (k, phase, channel_mask);
            if !self.batch_graphs.contains_key(&key) {
                self.capture_batch_graph(k, phase, channel_mask)?;
            }
            self.batch_graphs
                .get(&key)
                .expect("graph captured above")
                .0
                .launch()
                .map_err(|e| format!("launch upola batch graph: {e}"))?;
            let out_words = k * 2 * self.n;
            let out_begin = start * 2 * self.n;
            {
                let src = self.d_batch_out.slice(0..out_words);
                self.stream
                    .memcpy_dtoh(&src, &mut out[out_begin..out_begin + out_words])
                    .map_err(|e| format!("dtoh upola batch output: {e}"))?;
            }
            start += k;
        }
        if sabotage {
            out[0] ^= 1;
        }
        Ok(out)
    }
}

impl CudaBemOperator {
    /// Number of BEM elements this operator acts on.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Apply the cached zero-FMA BEM operator: `y = A x` (or `A^T x`), where the
    /// orientation was fixed at construction. Only `x` is uploaded per call; all
    /// coefficients and interaction lists stay resident on the device.
    pub fn apply(&mut self, x_re: &[f64], x_im: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        if x_re.len() != self.n || x_im.len() != self.n {
            return Err("BEM operator input dimension mismatch".into());
        }
        let stream = self.stream.clone();
        stream
            .memcpy_htod(x_re, &mut self.d_xr)
            .map_err(|e| format!("htod x_re: {e}"))?;
        stream
            .memcpy_htod(x_im, &mut self.d_xi)
            .map_err(|e| format!("htod x_im: {e}"))?;

        bem_operator_apply_into(
            &stream,
            self.n,
            &mut self.kind,
            &self.d_xr,
            &self.d_xi,
            &mut self.d_yr,
            &mut self.d_yi,
        )?;

        let yr = stream
            .clone_dtoh(&self.d_yr)
            .map_err(|e| format!("dtoh y_re: {e}"))?;
        let yi = stream
            .clone_dtoh(&self.d_yi)
            .map_err(|e| format!("dtoh y_im: {e}"))?;
        Ok((yr, yi))
    }

    /// Test/verification only: read the device-resident dense matrix back exactly
    /// (used by the W2-E assembly ULP contract to assert per-entry structure).
    #[doc(hidden)]
    pub fn dense_matrix_readback(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        match &self.kind {
            BemOperatorKind::Dense {
                d_mat_re, d_mat_im, ..
            } => {
                let re = self
                    .stream
                    .clone_dtoh(d_mat_re)
                    .map_err(|e| format!("dtoh mat_re: {e}"))?;
                let im = self
                    .stream
                    .clone_dtoh(d_mat_im)
                    .map_err(|e| format!("dtoh mat_im: {e}"))?;
                Ok((re, im))
            }
            _ => Err("dense_matrix_readback: operator is not the dense kind".into()),
        }
    }

    /// Test/verification only: block until this operator's stream has finished all
    /// queued work (the device-assembly benchmark's sync point; the production path
    /// never needs it because the next consumer is itself a stream operation).
    #[doc(hidden)]
    pub fn synchronize(&self) -> Result<(), String> {
        self.stream
            .synchronize()
            .map_err(|e| format!("synchronize bem operator stream: {e}"))
    }
}

/// Dispatch the cached operator's device apply with explicit device buffers.
///
/// [`CudaBemOperator::apply`] uploads `x` into the operator's own staging buffers and
/// calls this with them. The device-resident GMRES path calls it with its own Krylov
/// buffers, so no dense vector crosses PCIe between iterations.
fn bem_operator_apply_into(
    stream: &Arc<CudaStream>,
    n: usize,
    kind: &mut BemOperatorKind,
    xr: &CudaSlice<f64>,
    xi: &CudaSlice<f64>,
    yr: &mut CudaSlice<f64>,
    yi: &mut CudaSlice<f64>,
) -> Result<(), String> {
    match kind {
        BemOperatorKind::Dense {
            d_mat_re,
            d_mat_im,
            func,
        } => {
            let n_i = n as i32;
            let mut builder = stream.launch_builder(func);
            builder
                .arg(d_mat_re)
                .arg(d_mat_im)
                .arg(xr)
                .arg(xi)
                .arg(yr)
                .arg(yi)
                .arg(&n_i);
            unsafe { builder.launch(bem_grid(n)) }
                .map_err(|e| format!("launch bem_matvec: {e}"))?;
        }
        BemOperatorKind::FmmForward(dev) => dev.apply(stream, xr, xi, yr, yi, n)?,
        BemOperatorKind::FmmAdjoint(dev) => dev.apply(stream, xr, xi, yr, yi, n)?,
        BemOperatorKind::Aca(dev) => dev.apply(stream, xr, xi, yr, yi, n)?,
    }
    Ok(())
}

/// Test-only perturbation of the device GMRES recurrence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuGmresSabotage {
    /// Production arithmetic.
    #[default]
    None,
    /// Drop Arnoldi basis vector 0 from the solution update. The parity test must go
    /// red when this is selected through `ABRAS_SABOTAGE_BEM_DEVICE_GMRES`.
    DropFirstUpdateTerm,
}

/// Flattened CHIEF collocation matrix for [`CudaBemOperator::bem_gmres_solve`].
///
/// `re`/`im` are the row-major real and imaginary parts of the `rows x n` matrix
/// `C`; every row must have length `n`. `adjoint = true` selects the exact algebraic
/// transpose used by the reciprocal solve: `C^T conj(C)` instead of `C^H C`.
pub struct GpuChiefMatrix<'a> {
    pub re: &'a [Vec<f64>],
    pub im: &'a [Vec<f64>],
    pub adjoint: bool,
}

/// Result of a device-resident GMRES solve: the returned vector plus the same
/// diagnostics `abras-core`'s `GmresReport` records, so the caller can fill the
/// report without recomputing anything.
#[derive(Debug, Clone, Default)]
pub struct GpuGmresResult {
    pub x_re: Vec<f64>,
    pub x_im: Vec<f64>,
    pub iterations: usize,
    pub estimates: Vec<f64>,
    pub restart_residuals: Vec<f64>,
    pub final_true_residual: f64,
    pub final_unpreconditioned_residual: f64,
}

/// Minimal complex scalar for the host-side Givens rotations and back-substitution.
/// Every operation reproduces `abras_core::fft::Complex`'s sequence exactly, so the
/// scalar recurrence has the same rounding as the host GMRES implementation.
#[derive(Clone, Copy, Debug, Default)]
struct GpuComplex {
    re: f64,
    im: f64,
}

impl GpuComplex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

/// `a / b` with the same denominator guard as `abras-core::bem::c_div`.
#[inline]
fn gpu_c_div(a: GpuComplex, b: GpuComplex) -> GpuComplex {
    let d = b.norm_sq().max(1e-30);
    GpuComplex {
        re: (a.re * b.re + a.im * b.im) / d,
        im: (a.im * b.re - a.re * b.im) / d,
    }
}

/// Sequential `sqrt(sum |v|^2)` matching `abras-core::bem::cvec_norm`.
fn host_complex_norm(re: &[f64], im: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&r, &i) in re.iter().zip(im) {
        acc += r * r + i * i;
    }
    acc.sqrt()
}

/// Fused-MGS launch geometry. `bem_matvec.cu` instantiates the fused kernel for
/// slot counts 1, 2, 4, 8 and 16 at this thread count; thread `tid` owns
/// `tid + k * THREADS` for `k < SLOTS`, so the five instantiations cover
/// `n <= 512, 1024, 2048, 4096, 8192`. The caller dispatches the smallest
/// covering instantiation (a predicated-off slot still issues on the FP64 pipe);
/// larger systems use the per-row kernel pair.
const GMRES_MGS_THREADS: usize = 512;
const GMRES_MGS_SLOTS: usize = 16;

/// Resolved device-GMRES recurrence kernels (all from `bem_matvec.cu`).
struct GpuGmresKernels {
    scale: CudaFunction,
    residual: CudaFunction,
    norm2: CudaFunction,
    dot_conj: CudaFunction,
    mgs_sub: CudaFunction,
    mgs_step: [CudaFunction; 5],
    update_x: CudaFunction,
    chief_row: CudaFunction,
    chief_scatter: CudaFunction,
    diag_scale: CudaFunction,
}

/// Load the GMRES recurrence kernels from the embedded BEM module. Shared by
/// [`CudaBemOperator::bem_gmres_solve`] and the kernel-level tests, so a solve
/// and its test exercise the same function set.
fn load_gmres_kernels(bem_mod: &Arc<CudaModule>) -> Result<GpuGmresKernels, String> {
    let load = |name: &str| -> Result<CudaFunction, String> {
        bem_mod
            .load_function(name)
            .map_err(|e| format!("load {name}: {e}"))
    };
    Ok(GpuGmresKernels {
        scale: load("abras_bem_gmres_scale")?,
        residual: load("abras_bem_gmres_residual")?,
        norm2: load("abras_bem_gmres_norm2")?,
        dot_conj: load("abras_bem_gmres_dot_conj")?,
        mgs_sub: load("abras_bem_gmres_mgs_sub")?,
        mgs_step: [
            load("abras_bem_gmres_mgs_step_1")?,
            load("abras_bem_gmres_mgs_step_2")?,
            load("abras_bem_gmres_mgs_step_4")?,
            load("abras_bem_gmres_mgs_step_8")?,
            load("abras_bem_gmres_mgs_step_16")?,
        ],
        update_x: load("abras_bem_gmres_update_x")?,
        chief_row: load("abras_bem_gmres_chief_row")?,
        chief_scatter: load("abras_bem_gmres_chief_scatter")?,
        diag_scale: load("abras_bem_gmres_diag_scale")?,
    })
}

/// CHIEF state resident on the device for one solve.
struct GmresChiefDevice {
    rows: usize,
    adjoint: bool,
    alpha: f64,
    d_c_re: CudaSlice<f64>,
    d_c_im: CudaSlice<f64>,
    d_cv_re: CudaSlice<f64>,
    d_cv_im: CudaSlice<f64>,
}

#[allow(clippy::too_many_arguments)]
fn gmres_launch_scale(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    in_re: &CudaSlice<f64>,
    in_im: &CudaSlice<f64>,
    out_re: &mut CudaSlice<f64>,
    out_im: &mut CudaSlice<f64>,
    s: f64,
    out_off: usize,
    n: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let off_i = out_off as i32;
    let mut b = stream.launch_builder(func);
    b.arg(in_re)
        .arg(in_im)
        .arg(out_re)
        .arg(out_im)
        .arg(&s)
        .arg(&off_i)
        .arg(&n_i);
    unsafe { b.launch(bem_grid(n)) }.map_err(|e| format!("launch gmres scale: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gmres_launch_residual(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    b_re: &CudaSlice<f64>,
    b_im: &CudaSlice<f64>,
    a_re: &CudaSlice<f64>,
    a_im: &CudaSlice<f64>,
    out_re: &mut CudaSlice<f64>,
    out_im: &mut CudaSlice<f64>,
    n: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let mut b = stream.launch_builder(func);
    b.arg(b_re)
        .arg(b_im)
        .arg(a_re)
        .arg(a_im)
        .arg(out_re)
        .arg(out_im)
        .arg(&n_i);
    unsafe { b.launch(bem_grid(n)) }.map_err(|e| format!("launch gmres residual: {e}"))?;
    Ok(())
}

/// Launch the one-block squared-norm reduction and return `sqrt(out)` on the host
/// (device code never takes a square root).
fn gmres_norm2(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    v_re: &CudaSlice<f64>,
    v_im: &CudaSlice<f64>,
    d_out: &mut CudaSlice<f64>,
    n: usize,
) -> Result<f64, String> {
    let n_i = n as i32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(func);
    b.arg(v_re).arg(v_im).arg(&mut *d_out).arg(&n_i);
    unsafe { b.launch(cfg) }.map_err(|e| format!("launch gmres norm2: {e}"))?;
    let mut out = [0.0_f64; 1];
    stream
        .memcpy_dtoh(&*d_out, &mut out[..])
        .map_err(|e| format!("dtoh gmres norm2: {e}"))?;
    Ok(out[0].sqrt())
}

#[allow(clippy::too_many_arguments)]
fn gmres_dot_conj(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    a_re: &CudaSlice<f64>,
    a_im: &CudaSlice<f64>,
    b_re: &CudaSlice<f64>,
    b_im: &CudaSlice<f64>,
    h_re: &mut CudaSlice<f64>,
    h_im: &mut CudaSlice<f64>,
    a_off: usize,
    idx: usize,
    n: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let off_i = a_off as i32;
    let idx_i = idx as i32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(func);
    b.arg(a_re)
        .arg(a_im)
        .arg(b_re)
        .arg(b_im)
        .arg(h_re)
        .arg(h_im)
        .arg(&off_i)
        .arg(&idx_i)
        .arg(&n_i);
    unsafe { b.launch(cfg) }.map_err(|e| format!("launch gmres dot: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gmres_mgs_sub(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    w_re: &mut CudaSlice<f64>,
    w_im: &mut CudaSlice<f64>,
    v_re: &CudaSlice<f64>,
    v_im: &CudaSlice<f64>,
    h_re: &CudaSlice<f64>,
    h_im: &CudaSlice<f64>,
    idx: usize,
    n: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let idx_i = idx as i32;
    let mut b = stream.launch_builder(func);
    b.arg(w_re)
        .arg(w_im)
        .arg(v_re)
        .arg(v_im)
        .arg(h_re)
        .arg(h_im)
        .arg(&idx_i)
        .arg(&n_i);
    unsafe { b.launch(bem_grid(n)) }.map_err(|e| format!("launch gmres mgs: {e}"))?;
    Ok(())
}

/// One fused MGS launch: the whole `i = 0..steps` Arnoldi orthogonalization for
/// `w`, keeping `w` in the CTA's registers. `steps` basis rows start at `v`'s
/// row 0; `h_all` is `2 * stride + 1` doubles (see the kernel comment).
#[allow(clippy::too_many_arguments)]
fn gmres_mgs_step(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    w_re: &mut CudaSlice<f64>,
    w_im: &mut CudaSlice<f64>,
    v_re: &CudaSlice<f64>,
    v_im: &CudaSlice<f64>,
    h_all: &mut CudaSlice<f64>,
    steps: usize,
    n: usize,
    stride: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let steps_i = steps as i32;
    let stride_i = stride as i32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (GMRES_MGS_THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(func);
    b.arg(w_re)
        .arg(w_im)
        .arg(v_re)
        .arg(v_im)
        .arg(h_all)
        .arg(&steps_i)
        .arg(&n_i)
        .arg(&stride_i);
    unsafe { b.launch(cfg) }.map_err(|e| format!("launch gmres fused mgs: {e}"))?;
    Ok(())
}

/// Pick the fused-MGS instantiation whose slot count covers `n`: the smallest
/// power of two `>= ceil(n / GMRES_MGS_THREADS)`, capped at the widest
/// instantiation. Only called for `n <= GMRES_MGS_THREADS * GMRES_MGS_SLOTS`.
///
/// `ABRAS_SABOTAGE_GMRES_MGS_SLOT=1` forces the 1-slot instantiation: at
/// `n > 512` the kernel then silently drops every element past slot 0 from
/// the orthogonalization and the norm, so both
/// `gmres_mgs_dispatch_picks_the_smallest_covering_instantiation` and
/// `fused_mgs_slot_instantiations_match_the_host_reference` go red.
fn gmres_mgs_kernel(n: usize) -> usize {
    let covering = n
        .div_ceil(GMRES_MGS_THREADS)
        .clamp(1, GMRES_MGS_SLOTS)
        .next_power_of_two()
        .trailing_zeros() as usize;
    if gmres_mgs_slot_sabotage() {
        0
    } else {
        covering
    }
}

/// Per-row dot / subtract / norm orthogonalization used when `n` exceeds the
/// fused kernel's register capacity (`n > GMRES_MGS_THREADS * GMRES_MGS_SLOTS`):
/// for each basis row `i < steps`, `h_i = sum conj(v_i) * w` read from device
/// offset `i * n`, then `w -= h_i * v_i`; the single-block `norm2` reduction
/// returns `||w||`.
///
/// The `i * n` basis offset is the invariant: a row-index offset reads the
/// wrong basis vector, so the recurrence silently orthogonalizes against the
/// wrong rows and the solve diverges with no device error.
/// `ABRAS_SABOTAGE_GMRES_PER_ROW_OFFSET=1` restores that offset and turns
/// `per_row_mgs_offsets_match_the_host_reference_above_8192` red.
#[allow(clippy::too_many_arguments)]
fn gmres_per_row_mgs(
    stream: &Arc<CudaStream>,
    kernels: &GpuGmresKernels,
    w_re: &mut CudaSlice<f64>,
    w_im: &mut CudaSlice<f64>,
    v_re: &CudaSlice<f64>,
    v_im: &CudaSlice<f64>,
    h_re: &mut CudaSlice<f64>,
    h_im: &mut CudaSlice<f64>,
    norm: &mut CudaSlice<f64>,
    steps: usize,
    n: usize,
) -> Result<f64, String> {
    for i in 0..steps {
        let a_off = if gmres_per_row_offset_sabotage() {
            i
        } else {
            i * n
        };
        gmres_dot_conj(
            stream,
            &kernels.dot_conj,
            v_re,
            v_im,
            w_re,
            w_im,
            h_re,
            h_im,
            a_off,
            i,
            n,
        )?;
        gmres_mgs_sub(
            stream,
            &kernels.mgs_sub,
            w_re,
            w_im,
            v_re,
            v_im,
            h_re,
            h_im,
            i,
            n,
        )?;
    }
    gmres_norm2(stream, &kernels.norm2, w_re, w_im, norm, n)
}

#[allow(clippy::too_many_arguments)]
fn gmres_update_x(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    x_re: &mut CudaSlice<f64>,
    x_im: &mut CudaSlice<f64>,
    v_re: &CudaSlice<f64>,
    v_im: &CudaSlice<f64>,
    y_re: &CudaSlice<f64>,
    y_im: &CudaSlice<f64>,
    first: usize,
    n_terms: usize,
    n: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let first_i = first as i32;
    let terms_i = n_terms as i32;
    let mut b = stream.launch_builder(func);
    b.arg(x_re)
        .arg(x_im)
        .arg(v_re)
        .arg(v_im)
        .arg(y_re)
        .arg(y_im)
        .arg(&first_i)
        .arg(&terms_i)
        .arg(&n_i);
    unsafe { b.launch(bem_grid(n)) }.map_err(|e| format!("launch gmres update: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gmres_chief_row(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    v_re: &CudaSlice<f64>,
    v_im: &CudaSlice<f64>,
    c_re: &CudaSlice<f64>,
    c_im: &CudaSlice<f64>,
    cv_re: &mut CudaSlice<f64>,
    cv_im: &mut CudaSlice<f64>,
    rows: usize,
    n: usize,
    adjoint: bool,
) -> Result<(), String> {
    let n_i = n as i32;
    let adj_i = i32::from(adjoint);
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(func);
    b.arg(v_re)
        .arg(v_im)
        .arg(c_re)
        .arg(c_im)
        .arg(cv_re)
        .arg(cv_im)
        .arg(&n_i)
        .arg(&adj_i);
    unsafe { b.launch(cfg) }.map_err(|e| format!("launch gmres chief row: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gmres_chief_scatter(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    w_re: &mut CudaSlice<f64>,
    w_im: &mut CudaSlice<f64>,
    c_re: &CudaSlice<f64>,
    c_im: &CudaSlice<f64>,
    cv_re: &CudaSlice<f64>,
    cv_im: &CudaSlice<f64>,
    alpha: f64,
    rows: usize,
    n: usize,
    adjoint: bool,
) -> Result<(), String> {
    let n_i = n as i32;
    let rows_i = rows as i32;
    let adj_i = i32::from(adjoint);
    let mut b = stream.launch_builder(func);
    b.arg(w_re)
        .arg(w_im)
        .arg(c_re)
        .arg(c_im)
        .arg(cv_re)
        .arg(cv_im)
        .arg(&alpha)
        .arg(&rows_i)
        .arg(&n_i)
        .arg(&adj_i);
    unsafe { b.launch(bem_grid(n)) }.map_err(|e| format!("launch gmres chief scatter: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gmres_diag_scale(
    stream: &Arc<CudaStream>,
    func: &CudaFunction,
    in_re: &CudaSlice<f64>,
    in_im: &CudaSlice<f64>,
    inv_diag: &CudaSlice<f64>,
    out_re: &mut CudaSlice<f64>,
    out_im: &mut CudaSlice<f64>,
    n: usize,
) -> Result<(), String> {
    let n_i = n as i32;
    let mut b = stream.launch_builder(func);
    b.arg(in_re)
        .arg(in_im)
        .arg(inv_diag)
        .arg(out_re)
        .arg(out_im)
        .arg(&n_i);
    unsafe { b.launch(bem_grid(n)) }.map_err(|e| format!("launch gmres diag scale: {e}"))?;
    Ok(())
}

impl CudaBemOperator {
    /// Apply `precond(operator(x) + chief(x))` (or the raw operator plus CHIEF) from
    /// one device vector into another, keeping both endpoints resident.
    #[allow(clippy::too_many_arguments)]
    fn gmres_apply_into(
        &mut self,
        stream: &Arc<CudaStream>,
        kernels: &GpuGmresKernels,
        xr: &CudaSlice<f64>,
        xi: &CudaSlice<f64>,
        out_re: &mut CudaSlice<f64>,
        out_im: &mut CudaSlice<f64>,
        scratch_re: &mut CudaSlice<f64>,
        scratch_im: &mut CudaSlice<f64>,
        precond: bool,
        inv_diag: &CudaSlice<f64>,
        chief: &mut GmresChiefDevice,
    ) -> Result<(), String> {
        let n = self.n;
        bem_operator_apply_into(stream, n, &mut self.kind, xr, xi, scratch_re, scratch_im)?;
        if chief.rows > 0 {
            // CHIEF reads the INPUT vector x, then scatters into the operator output;
            // the row order is ascending, exactly like the host in-place accumulation.
            gmres_chief_row(
                stream,
                &kernels.chief_row,
                xr,
                xi,
                &chief.d_c_re,
                &chief.d_c_im,
                &mut chief.d_cv_re,
                &mut chief.d_cv_im,
                chief.rows,
                n,
                chief.adjoint,
            )?;
            gmres_chief_scatter(
                stream,
                &kernels.chief_scatter,
                scratch_re,
                scratch_im,
                &chief.d_c_re,
                &chief.d_c_im,
                &chief.d_cv_re,
                &chief.d_cv_im,
                chief.alpha,
                chief.rows,
                n,
                chief.adjoint,
            )?;
        }
        if precond {
            gmres_diag_scale(
                stream,
                &kernels.diag_scale,
                scratch_re,
                scratch_im,
                inv_diag,
                out_re,
                out_im,
                n,
            )
        } else {
            stream
                .memcpy_dtod(scratch_re, out_re)
                .map_err(|e| format!("dtod gmres raw residual: {e}"))?;
            stream
                .memcpy_dtod(scratch_im, out_im)
                .map_err(|e| format!("dtod gmres raw residual: {e}"))?;
            Ok(())
        }
    }

    /// Device-resident restarted GMRES for this cached operator.
    ///
    /// Mirrors `abras-core`'s host GMRES loop structure exactly: the preconditioned
    /// initial guess `x = diag(rhs)`, restarted modified Gram-Schmidt Arnoldi, the
    /// previous Givens rotations, the new Givens rotation, the upper-triangular
    /// back-substitution, one final preconditioned true residual, and one raw
    /// (unpreconditioned) residual for the loud gate. `x`, `r`, `w`, the operator
    /// output and the whole Arnoldi basis stay on the device; only dot products,
    /// squared norms and the small `h` column cross PCIe per iteration.
    ///
    /// CHIEF is applied on device, so the path is usable above `ka >= 2.5`.
    ///
    /// The Arnoldi orthogonalization is one fused single-CTA launch per step,
    /// dispatched to the smallest slot-count instantiation that covers `n` (see
    /// `bem_matvec.cu`); systems above 8192 elements fall back to the per-row
    /// dot/axpy kernel pair.
    ///
    /// `sabotage` is the test-only recurrence perturbation; production callers pass
    /// [`GpuGmresSabotage::None`].
    #[allow(clippy::too_many_arguments)]
    pub fn bem_gmres_solve(
        &mut self,
        rhs_re: &[f64],
        rhs_im: &[f64],
        inv_diag: &[f64],
        chief_alpha: f64,
        chief: Option<GpuChiefMatrix<'_>>,
        tol: f64,
        max_iters: usize,
        restart: usize,
        sabotage: GpuGmresSabotage,
    ) -> Result<GpuGmresResult, String> {
        let n = self.n;
        if n == 0 {
            return Err("BEM GMRES: operator dimension is zero".into());
        }
        if rhs_re.len() != n || rhs_im.len() != n {
            return Err(format!(
                "BEM GMRES: RHS length {}/{} does not match n={n}",
                rhs_re.len(),
                rhs_im.len()
            ));
        }
        if inv_diag.len() != n {
            return Err(format!(
                "BEM GMRES: preconditioner length {} does not match n={n}",
                inv_diag.len()
            ));
        }
        if max_iters == 0 || restart == 0 {
            return Err("BEM GMRES: max_iters and restart must be positive".into());
        }

        let stream = self.stream.clone();
        let kernels = load_gmres_kernels(&self.bem_mod)?;
        let alloc = |len: usize, what: &str| -> Result<CudaSlice<f64>, String> {
            stream
                .alloc_zeros::<f64>(len)
                .map_err(|e| format!("alloc {what}: {e}"))
        };

        // Host-side b = diag(rhs): the identical product the host `Precond::Diagonal`
        // applies, plus the same sequential norm `cvec_norm` computes.
        let b_re: Vec<f64> = rhs_re.iter().zip(inv_diag).map(|(&r, &d)| r * d).collect();
        let b_im: Vec<f64> = rhs_im.iter().zip(inv_diag).map(|(&r, &d)| r * d).collect();
        let b_norm = host_complex_norm(&b_re, &b_im).max(1e-30);

        let cap = restart.min(max_iters) + 1;
        let basis_len = cap
            .checked_mul(n)
            .ok_or_else(|| "BEM GMRES: basis length overflow".to_string())?;
        if basis_len > i32::MAX as usize {
            return Err(format!(
                "BEM GMRES: {cap} basis vectors x {n} elements exceed i32 kernel indexing"
            ));
        }

        let mut d_b_re = stream
            .clone_htod(&b_re)
            .map_err(|e| format!("htod gmres b_re: {e}"))?;
        let mut d_b_im = stream
            .clone_htod(&b_im)
            .map_err(|e| format!("htod gmres b_im: {e}"))?;
        let mut d_x_re = stream
            .clone_htod(&b_re)
            .map_err(|e| format!("htod gmres x_re: {e}"))?;
        let mut d_x_im = stream
            .clone_htod(&b_im)
            .map_err(|e| format!("htod gmres x_im: {e}"))?;
        let mut d_r_re = alloc(n, "gmres r_re")?;
        let mut d_r_im = alloc(n, "gmres r_im")?;
        // `d_ax` is the work vector w during an Arnoldi step and the operator output
        // during the residual passes; `d_tmp` is the raw operator scratch.
        let mut d_ax_re = alloc(n, "gmres ax_re")?;
        let mut d_ax_im = alloc(n, "gmres ax_im")?;
        let mut d_tmp_re = alloc(n, "gmres tmp_re")?;
        let mut d_tmp_im = alloc(n, "gmres tmp_im")?;
        // Staging buffers for one Arnoldi basis row (the operator apply entry points
        // take whole `CudaSlice`s; the row copy stays device-to-device).
        let mut d_row_re = alloc(n, "gmres row_re")?;
        let mut d_row_im = alloc(n, "gmres row_im")?;
        let mut d_v_re = alloc(basis_len, "gmres basis_re")?;
        let mut d_v_im = alloc(basis_len, "gmres basis_im")?;
        let mut d_h_re = alloc(cap, "gmres h_re")?;
        let mut d_h_im = alloc(cap, "gmres h_im")?;
        // Fused-MGS output: real parts [0, cap), imaginary parts [cap, 2*cap),
        // and ||w||^2 in [2*cap]. One D2H per Arnoldi step replaces the
        // per-row h column plus the separate squared-norm reduction.
        let mut d_h_all = alloc(2 * cap + 1, "gmres h_all")?;
        let mut d_y_re = alloc(cap, "gmres y_re")?;
        let mut d_y_im = alloc(cap, "gmres y_im")?;
        let mut d_norm = alloc(1, "gmres norm")?;
        let d_inv_diag = stream
            .clone_htod(inv_diag)
            .map_err(|e| format!("htod gmres inv_diag: {e}"))?;

        let mut chief_dev = GmresChiefDevice {
            rows: 0,
            adjoint: false,
            alpha: chief_alpha,
            d_c_re: alloc(1, "gmres chief_re")?,
            d_c_im: alloc(1, "gmres chief_im")?,
            d_cv_re: alloc(1, "gmres chief_cv_re")?,
            d_cv_im: alloc(1, "gmres chief_cv_im")?,
        };
        if let Some(c) = chief {
            let rows = c.re.len();
            if chief_alpha > 0.0 && rows > 0 {
                if c.im.len() != rows {
                    return Err(format!(
                        "BEM GMRES: CHIEF re has {rows} rows but im has {}",
                        c.im.len()
                    ));
                }
                for row in c.re {
                    if row.len() != n {
                        return Err(format!(
                            "BEM GMRES: CHIEF row length {} does not match n={n}",
                            row.len()
                        ));
                    }
                }
                for row in c.im {
                    if row.len() != n {
                        return Err(format!(
                            "BEM GMRES: CHIEF row length {} does not match n={n}",
                            row.len()
                        ));
                    }
                }
                if rows.checked_mul(n).is_none_or(|v| v > i32::MAX as usize) {
                    return Err("BEM GMRES: CHIEF matrix exceeds i32 kernel indexing".into());
                }
                let flat_re: Vec<f64> = c.re.iter().flat_map(|row| row.iter().copied()).collect();
                let flat_im: Vec<f64> = c.im.iter().flat_map(|row| row.iter().copied()).collect();
                chief_dev.rows = rows;
                chief_dev.adjoint = c.adjoint;
                chief_dev.d_c_re = stream
                    .clone_htod(&flat_re)
                    .map_err(|e| format!("htod gmres chief_re: {e}"))?;
                chief_dev.d_c_im = stream
                    .clone_htod(&flat_im)
                    .map_err(|e| format!("htod gmres chief_im: {e}"))?;
                chief_dev.d_cv_re = alloc(rows, "gmres chief_cv_re")?;
                chief_dev.d_cv_im = alloc(rows, "gmres chief_cv_im")?;
            }
        }

        let mut estimates: Vec<f64> = Vec::with_capacity(max_iters);
        let mut restart_residuals: Vec<f64> = Vec::new();
        let mut total_iters = 0usize;

        while total_iters < max_iters {
            // Cycle residual: r = b - precond(A + CHIEF) x, beta = ||r||.
            self.gmres_apply_into(
                &stream,
                &kernels,
                &d_x_re,
                &d_x_im,
                &mut d_ax_re,
                &mut d_ax_im,
                &mut d_tmp_re,
                &mut d_tmp_im,
                true,
                &d_inv_diag,
                &mut chief_dev,
            )?;
            gmres_launch_residual(
                &stream,
                &kernels.residual,
                &d_b_re,
                &d_b_im,
                &d_ax_re,
                &d_ax_im,
                &mut d_r_re,
                &mut d_r_im,
                n,
            )?;
            let beta = gmres_norm2(&stream, &kernels.norm2, &d_r_re, &d_r_im, &mut d_norm, n)?;
            restart_residuals.push(beta / b_norm);
            if beta / b_norm <= tol {
                break;
            }

            let m = restart.min(max_iters - total_iters);
            // v_0 = r / beta.
            gmres_launch_scale(
                &stream,
                &kernels.scale,
                &d_r_re,
                &d_r_im,
                &mut d_v_re,
                &mut d_v_im,
                1.0 / beta,
                0,
                n,
            )?;

            let mut h_mat = vec![vec![GpuComplex::ZERO; m]; m + 1];
            let mut cs = vec![GpuComplex::ZERO; m];
            let mut sn = vec![GpuComplex::ZERO; m];
            let mut g_vec = vec![GpuComplex::ZERO; m + 1];
            g_vec[0] = GpuComplex::new(beta, 0.0);
            let mut h_host_re = vec![0.0_f64; cap];
            let mut h_host_im = vec![0.0_f64; cap];
            let mut h_all_host = vec![0.0_f64; 2 * cap + 1];

            let mut k_done = 0usize;
            for j in 0..m {
                total_iters += 1;
                // w = precond(A + CHIEF) v_j, entirely device-resident. The operator
                // apply takes whole `CudaSlice`s, so the basis row is staged into a
                // device-to-device row buffer (no host round trip).
                {
                    let v_re = d_v_re.slice(j * n..(j + 1) * n);
                    let v_im = d_v_im.slice(j * n..(j + 1) * n);
                    stream
                        .memcpy_dtod(&v_re, &mut d_row_re)
                        .map_err(|e| format!("dtod gmres basis row re: {e}"))?;
                    stream
                        .memcpy_dtod(&v_im, &mut d_row_im)
                        .map_err(|e| format!("dtod gmres basis row im: {e}"))?;
                    self.gmres_apply_into(
                        &stream,
                        &kernels,
                        &d_row_re,
                        &d_row_im,
                        &mut d_ax_re,
                        &mut d_ax_im,
                        &mut d_tmp_re,
                        &mut d_tmp_im,
                        true,
                        &d_inv_diag,
                        &mut chief_dev,
                    )?;
                }
                // Sequential MGS (MGS order, not CGS): one fused single-CTA
                // launch orthogonalizes w against rows 0..=j with w resident in
                // registers, and one small D2H brings back the whole h column
                // plus ||w||^2 for the host Givens step. Above the kernel's
                // register capacity the per-row dot/axpy pair is used instead.
                let h_next;
                if n <= GMRES_MGS_THREADS * GMRES_MGS_SLOTS {
                    gmres_mgs_step(
                        &stream,
                        &kernels.mgs_step[gmres_mgs_kernel(n)],
                        &mut d_ax_re,
                        &mut d_ax_im,
                        &d_v_re,
                        &d_v_im,
                        &mut d_h_all,
                        j + 1,
                        n,
                        cap,
                    )?;
                    stream
                        .memcpy_dtoh(&d_h_all, &mut h_all_host)
                        .map_err(|e| format!("dtoh gmres h_all: {e}"))?;
                    for i in 0..=j {
                        h_mat[i][j] = GpuComplex::new(h_all_host[i], h_all_host[cap + i]);
                    }
                    h_next = h_all_host[2 * cap].sqrt();
                } else {
                    h_next = gmres_per_row_mgs(
                        &stream,
                        &kernels,
                        &mut d_ax_re,
                        &mut d_ax_im,
                        &d_v_re,
                        &d_v_im,
                        &mut d_h_re,
                        &mut d_h_im,
                        &mut d_norm,
                        j + 1,
                        n,
                    )?;
                    stream
                        .memcpy_dtoh(&d_h_re, &mut h_host_re)
                        .map_err(|e| format!("dtoh gmres h_re: {e}"))?;
                    stream
                        .memcpy_dtoh(&d_h_im, &mut h_host_im)
                        .map_err(|e| format!("dtoh gmres h_im: {e}"))?;
                    for i in 0..=j {
                        h_mat[i][j] = GpuComplex::new(h_host_re[i], h_host_im[i]);
                    }
                }
                if h_next > 1e-15 {
                    gmres_launch_scale(
                        &stream,
                        &kernels.scale,
                        &d_ax_re,
                        &d_ax_im,
                        &mut d_v_re,
                        &mut d_v_im,
                        1.0 / h_next,
                        (j + 1) * n,
                        n,
                    )?;
                } else {
                    // The host pushes an exact zero vector when the recurrence breaks.
                    gmres_launch_scale(
                        &stream,
                        &kernels.scale,
                        &d_ax_re,
                        &d_ax_im,
                        &mut d_v_re,
                        &mut d_v_im,
                        0.0,
                        (j + 1) * n,
                        n,
                    )?;
                }

                h_mat[j + 1][j] = GpuComplex::new(h_next, 0.0);

                // Previous Givens rotations, then the new rotation (host scalar work,
                // identical sequence to the host implementation).
                for i in 0..j {
                    let tmp = cs[i]
                        .conj()
                        .mul(h_mat[i][j])
                        .add(sn[i].conj().mul(h_mat[i + 1][j]));
                    h_mat[i + 1][j] = sn[i]
                        .scale(-1.0)
                        .mul(h_mat[i][j])
                        .add(cs[i].mul(h_mat[i + 1][j]));
                    h_mat[i][j] = tmp;
                }
                let a = h_mat[j][j];
                let b_val = h_mat[j + 1][j];
                let r_norm = (a.norm_sq() + b_val.norm_sq()).sqrt();
                if r_norm > 1e-30 {
                    cs[j] = a.scale(1.0 / r_norm);
                    sn[j] = b_val.scale(1.0 / r_norm);
                    h_mat[j][j] = GpuComplex::new(r_norm, 0.0);
                    h_mat[j + 1][j] = GpuComplex::ZERO;
                    let tmp_g = cs[j]
                        .conj()
                        .mul(g_vec[j])
                        .add(sn[j].conj().mul(g_vec[j + 1]));
                    g_vec[j + 1] = sn[j].scale(-1.0).mul(g_vec[j]).add(cs[j].mul(g_vec[j + 1]));
                    g_vec[j] = tmp_g;
                }

                k_done = j + 1;
                estimates.push(g_vec[j + 1].norm() / b_norm);
                if g_vec[j + 1].norm() / b_norm <= tol || h_next <= 1e-15 {
                    break;
                }
            }

            // Upper-triangular back-substitution R y = g (host, small m x m system).
            let mut y_sol = vec![GpuComplex::ZERO; k_done];
            for i in (0..k_done).rev() {
                let mut s = g_vec[i];
                for j in (i + 1)..k_done {
                    s = s.sub(h_mat[i][j].mul(y_sol[j]));
                }
                let diag = h_mat[i][i];
                if diag.norm_sq() > 1e-30 {
                    y_sol[i] = gpu_c_div(s, diag);
                }
            }

            let mut y_re: Vec<f64> = y_sol.iter().map(|c| c.re).collect();
            let mut y_im: Vec<f64> = y_sol.iter().map(|c| c.im).collect();
            y_re.resize(cap, 0.0);
            y_im.resize(cap, 0.0);
            stream
                .memcpy_htod(&y_re, &mut d_y_re)
                .map_err(|e| format!("htod gmres y_re: {e}"))?;
            stream
                .memcpy_htod(&y_im, &mut d_y_im)
                .map_err(|e| format!("htod gmres y_im: {e}"))?;
            // `first = 1` is the sabotage recurrence: basis vector 0 is dropped from
            // the update, so the parity test's HRTF comparison must go red.
            // `ABRAS_SABOTAGE_GMRES_UPDATE_TERM=1` selects the same recurrence
            // perturbation from an env switch, so the lib.rs residual test has
            // a red leg without passing the sabotage itself.
            let first = usize::from(
                sabotage == GpuGmresSabotage::DropFirstUpdateTerm || gmres_update_term_sabotage(),
            );
            gmres_update_x(
                &stream,
                &kernels.update_x,
                &mut d_x_re,
                &mut d_x_im,
                &d_v_re,
                &d_v_im,
                &d_y_re,
                &d_y_im,
                first,
                k_done,
                n,
            )?;
            if g_vec[k_done].norm() / b_norm <= tol {
                break;
            }
        }

        // Final preconditioned true residual: ||b - precond(A + CHIEF) x|| / ||b||.
        self.gmres_apply_into(
            &stream,
            &kernels,
            &d_x_re,
            &d_x_im,
            &mut d_ax_re,
            &mut d_ax_im,
            &mut d_tmp_re,
            &mut d_tmp_im,
            true,
            &d_inv_diag,
            &mut chief_dev,
        )?;
        gmres_launch_residual(
            &stream,
            &kernels.residual,
            &d_b_re,
            &d_b_im,
            &d_ax_re,
            &d_ax_im,
            &mut d_r_re,
            &mut d_r_im,
            n,
        )?;
        let final_true_residual =
            gmres_norm2(&stream, &kernels.norm2, &d_r_re, &d_r_im, &mut d_norm, n)? / b_norm;

        // Final raw residual for the loud gate: ||rhs - (A + CHIEF) x|| / ||rhs||.
        // `b` is dead after the preconditioned residual above, so its buffer is
        // reused for the unpreconditioned RHS.
        stream
            .memcpy_htod(rhs_re, &mut d_b_re)
            .map_err(|e| format!("htod gmres rhs_re: {e}"))?;
        stream
            .memcpy_htod(rhs_im, &mut d_b_im)
            .map_err(|e| format!("htod gmres rhs_im: {e}"))?;
        let rhs_norm = host_complex_norm(rhs_re, rhs_im).max(1e-30);
        self.gmres_apply_into(
            &stream,
            &kernels,
            &d_x_re,
            &d_x_im,
            &mut d_ax_re,
            &mut d_ax_im,
            &mut d_tmp_re,
            &mut d_tmp_im,
            false,
            &d_inv_diag,
            &mut chief_dev,
        )?;
        gmres_launch_residual(
            &stream,
            &kernels.residual,
            &d_b_re,
            &d_b_im,
            &d_ax_re,
            &d_ax_im,
            &mut d_r_re,
            &mut d_r_im,
            n,
        )?;
        // `ABRAS_SABOTAGE_GMRES_RESIDUAL=1` restores the plausible wrong
        // denominator (the preconditioned `||P(rhs)||` instead of `||rhs||`),
        // so `device_gmres_residual_matches_the_host_recomputation` goes red.
        let raw_residual_denominator = if gmres_residual_sabotage() {
            b_norm
        } else {
            rhs_norm
        };
        let final_unpreconditioned_residual =
            gmres_norm2(&stream, &kernels.norm2, &d_r_re, &d_r_im, &mut d_norm, n)?
                / raw_residual_denominator;

        let x_re = stream
            .clone_dtoh(&d_x_re)
            .map_err(|e| format!("dtoh gmres x_re: {e}"))?;
        let x_im = stream
            .clone_dtoh(&d_x_im)
            .map_err(|e| format!("dtoh gmres x_im: {e}"))?;
        Ok(GpuGmresResult {
            x_re,
            x_im,
            iterations: total_iters,
            estimates,
            restart_residuals,
            final_true_residual,
            final_unpreconditioned_residual,
        })
    }
}

impl BemFmmForwardDevice {
    fn apply(
        &mut self,
        stream: &Arc<CudaStream>,
        xr: &CudaSlice<f64>,
        xi: &CudaSlice<f64>,
        yr: &mut CudaSlice<f64>,
        yi: &mut CudaSlice<f64>,
        n: usize,
    ) -> Result<(), String> {
        // Upward pass: deepest level first, so every child moment is final before
        // its parent reads it. One launch per depth level, deterministic per node.
        for &(begin, count) in self.level_ranges.iter().rev() {
            let mut b = stream.launch_builder(&self.fn_upward);
            b.arg(xr)
                .arg(xi)
                .arg(&self.d_src_scale)
                .arg(&self.d_src_nx)
                .arg(&self.d_src_ny)
                .arg(&self.d_src_nz)
                .arg(&self.d_child_start)
                .arg(&self.d_children)
                .arg(&self.d_leaf_start)
                .arg(&self.d_leaf_src)
                .arg(&self.d_level_nodes)
                .arg(&begin)
                .arg(&count)
                .arg(&mut self.d_mom);
            unsafe { b.launch(bem_grid(count as usize)) }
                .map_err(|e| format!("launch fmm upward: {e}"))?;
        }
        let n_i = n as i32;
        let mut b = stream.launch_builder(&self.fn_forward);
        b.arg(xr)
            .arg(xi)
            .arg(&self.d_diag)
            .arg(&self.d_f_start)
            .arg(&self.d_f_kind)
            .arg(&self.d_f_index)
            .arg(&self.d_f_a)
            .arg(&self.d_f_b)
            .arg(&self.d_f_dx)
            .arg(&self.d_f_dy)
            .arg(&self.d_f_dz)
            .arg(&self.d_mom)
            .arg(yr)
            .arg(yi)
            .arg(&n_i);
        unsafe { b.launch(bem_grid(n)) }
            .map(|_| ())
            .map_err(|e| format!("launch fmm forward: {e}"))
    }
}

impl BemFmmAdjointDevice {
    fn apply(
        &mut self,
        stream: &Arc<CudaStream>,
        xr: &CudaSlice<f64>,
        xi: &CudaSlice<f64>,
        yr: &mut CudaSlice<f64>,
        yi: &mut CudaSlice<f64>,
        n: usize,
    ) -> Result<(), String> {
        // Direct far-field adjoint gradients per node (ascending target order).
        let nc_i = self.node_count as i32;
        let mut b = stream.launch_builder(&self.fn_nodes);
        b.arg(xr)
            .arg(xi)
            .arg(&self.d_a_node_start)
            .arg(&self.d_a_node_i)
            .arg(&self.d_a_node_sr)
            .arg(&self.d_a_node_si)
            .arg(&self.d_a_node_dx)
            .arg(&self.d_a_node_dy)
            .arg(&self.d_a_node_dz)
            .arg(&mut self.d_grad)
            .arg(&nc_i);
        unsafe { b.launch(bem_grid(self.node_count)) }
            .map_err(|e| format!("launch fmm adjoint nodes: {e}"))?;

        // Downward push: root level first, then each deeper level. Each child has a
        // unique parent, so the level-ordered launches are race-free and deterministic.
        let push_levels = self.level_ranges.len().saturating_sub(1);
        for &(begin, count) in self.level_ranges.iter().take(push_levels) {
            let mut b = stream.launch_builder(&self.fn_push);
            b.arg(&self.d_child_start)
                .arg(&self.d_children)
                .arg(&self.d_level_nodes)
                .arg(&begin)
                .arg(&count)
                .arg(&mut self.d_grad);
            unsafe { b.launch(bem_grid(count as usize)) }
                .map_err(|e| format!("launch fmm adjoint push: {e}"))?;
        }

        // Per-source diagonal + near + leaf L2P accumulation.
        let n_i = n as i32;
        let mut b = stream.launch_builder(&self.fn_sources);
        b.arg(xr)
            .arg(xi)
            .arg(&self.d_diag)
            .arg(&self.d_a_src_start)
            .arg(&self.d_a_src_i)
            .arg(&self.d_a_src_cr)
            .arg(&self.d_a_src_ci)
            .arg(&self.d_src_scale)
            .arg(&self.d_src_nx)
            .arg(&self.d_src_ny)
            .arg(&self.d_src_nz)
            .arg(&self.d_src_leaf)
            .arg(&self.d_grad)
            .arg(yr)
            .arg(yi)
            .arg(&n_i);
        unsafe { b.launch(bem_grid(n)) }
            .map(|_| ())
            .map_err(|e| format!("launch fmm adjoint sources: {e}"))
    }
}

impl BemAcaDevice {
    fn apply(
        &mut self,
        stream: &Arc<CudaStream>,
        xr: &CudaSlice<f64>,
        xi: &CudaSlice<f64>,
        yr: &mut CudaSlice<f64>,
        yi: &mut CudaSlice<f64>,
        n: usize,
    ) -> Result<(), String> {
        let blocks_i = self.block_count as i32;
        let mut b = stream.launch_builder(&self.fn_w);
        b.arg(xr)
            .arg(xi)
            .arg(&self.d_w_factor_re)
            .arg(&self.d_w_factor_im)
            .arg(&self.d_w_index_start)
            .arg(&self.d_w_index)
            .arg(&self.d_w_factor_off)
            .arg(&self.d_w_rank)
            .arg(&self.d_w_value_off)
            .arg(&mut self.d_w_re)
            .arg(&mut self.d_w_im)
            .arg(&blocks_i);
        unsafe { b.launch(bem_grid(self.block_count)) }
            .map_err(|e| format!("launch aca w: {e}"))?;

        let n_i = n as i32;
        let mut b = stream.launch_builder(&self.fn_apply);
        b.arg(xr)
            .arg(xi)
            .arg(&self.d_diag)
            .arg(&self.d_entry_start)
            .arg(&self.d_entry_rank)
            .arg(&self.d_entry_factor)
            .arg(&self.d_entry_stride)
            .arg(&self.d_entry_w)
            .arg(&self.d_apply_factor_re)
            .arg(&self.d_apply_factor_im)
            .arg(&self.d_w_re)
            .arg(&self.d_w_im)
            .arg(&self.d_near_start)
            .arg(&self.d_near_index)
            .arg(&self.d_near_cr)
            .arg(&self.d_near_ci)
            .arg(yr)
            .arg(yi)
            .arg(&n_i);
        unsafe { b.launch(bem_grid(n)) }
            .map(|_| ())
            .map_err(|e| format!("launch aca apply: {e}"))
    }
}

/// Result of compiling and auditing a single CUDA kernel's hardware SASS.
#[derive(Debug, Clone)]
pub struct KernelSassAudit {
    pub name: String,
    pub arch: String,
    pub sass_instructions: usize,
    /// Distinct hardware Tensor Core MMA opcodes detected in the SASS (e.g. `OMMA.SF...`,
    /// `QMMA...`, `IMMA...`, `HMMA...`). Empty for scalar FP64 / integer kernels.
    pub mma_opcodes: Vec<String>,
}

/// Every architecture the multi-arch SASS auditors attempt, newest first (Turing `sm_75`
/// and newer). The installed toolkit may reject some of them; [`MultiArchSassAudit`]
/// records those rejections by name so no caller can claim coverage it did not measure.
pub const MULTI_ARCH_TARGETS: [&str; 9] = [
    "sm_120a", "sm_120", "sm_100", "sm_103", "sm_90", "sm_89", "sm_86", "sm_80", "sm_75",
];

/// One architecture a multi-arch SASS auditor could not cover because the installed
/// `nvcc` rejected its `-arch` flag.
pub struct SkippedArch {
    pub arch: String,
    /// The compiler's own rejection message (first line), kept verbatim.
    pub reason: String,
}

/// Result of a multi-arch SASS audit: one report per accepted `(kernel, target)` and the
/// targets this toolkit rejected. A coverage claim must name both lists.
#[derive(Default)]
pub struct MultiArchSassAudit {
    pub reports: Vec<KernelSassAudit>,
    pub skipped: Vec<SkippedArch>,
}

impl MultiArchSassAudit {
    /// Distinct targets with at least one report, in target order (newest first).
    pub fn audited_arches(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for report in &self.reports {
            if !out.contains(&report.arch.as_str()) {
                out.push(&report.arch);
            }
        }
        out
    }

    /// Distinct rejected targets, in the order they were attempted.
    pub fn skipped_arches(&self) -> Vec<&SkippedArch> {
        let mut out: Vec<&SkippedArch> = Vec::new();
        for skipped in &self.skipped {
            if !out.iter().any(|seen| seen.arch == skipped.arch) {
                out.push(skipped);
            }
        }
        out
    }

    /// One line naming exactly what was and was not covered, e.g.
    /// `audited 8 target(s): sm_120a, ...; SKIPPED 1 target(s): sm_75 (nvcc: ...)`.
    pub fn coverage_summary(&self) -> String {
        let audited = self.audited_arches();
        let mut summary = format!(
            "audited {} target(s): {}",
            audited.len(),
            audited.join(", ")
        );
        let skipped = if audit_coverage_sabotage() {
            // Test-only ablation: drop the skip list and claim full coverage.
            Vec::new()
        } else {
            self.skipped_arches()
        };
        if skipped.is_empty() {
            summary.push_str("; every requested target was audited");
        } else {
            let named: Vec<String> = skipped
                .iter()
                .map(|s| {
                    let reason = s.reason.lines().next().unwrap_or(&s.reason).trim();
                    format!("{} ({reason})", s.arch)
                })
                .collect();
            summary.push_str(&format!(
                "; SKIPPED {} target(s): {}",
                skipped.len(),
                named.join(", ")
            ));
        }
        summary
    }
}

/// Record a target the installed `nvcc` rejected. Deduplicated by architecture because
/// the room-tail auditor attempts two kernels per target.
fn record_skipped(audit: &mut MultiArchSassAudit, arch: &str, reason: String) {
    if audit_skip_sabotage() {
        // Test-only ablation: restore the silent-skip behavior this fix removed.
        return;
    }
    if !audit.skipped.iter().any(|seen| seen.arch == arch) {
        audit.skipped.push(SkippedArch {
            arch: arch.to_string(),
            reason,
        });
    }
}

/// Extract distinct hardware Tensor Core MMA opcode mnemonics from `cuobjdump --dump-sass`.
pub fn extract_sass_mma_opcodes(sass_text: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for raw in sass_text.lines() {
        let line = raw.split("//").next().unwrap_or("").trim();
        for tok in line.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
            let up = tok.to_ascii_uppercase();
            let is_mma = up.starts_with("OMMA")
                || up.starts_with("QMMA")
                || up.starts_with("IMMA")
                || up.starts_with("HMMA")
                || up.starts_with("BMMA")
                || up.starts_with("DMMA")
                || up.starts_with("GMMA")
                || up.starts_with("UTCOMMA")
                || up.starts_with("UTCQMMA");
            if is_mma && !found.iter().any(|x| x == &up) {
                found.push(up);
            }
        }
    }
    found.sort();
    found
}

/// Audit nvcc-generated PTX for contracted multiply-add instructions.
pub fn audit_ptx_zero_fma(ptx: &str) -> Result<usize, Vec<String>> {
    let mut offenders = Vec::new();
    let mut instrs = 0usize;
    for (idx, raw) in ptx.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with('.')
            || line.starts_with('{')
            || line.starts_with('}')
            || line.ends_with(':')
        {
            continue;
        }
        instrs += 1;
        let mut toks = line.split_whitespace();
        let mut op = toks.next().unwrap_or("");
        if op.starts_with('@') {
            op = toks.next().unwrap_or("");
        }
        let op = op.to_ascii_lowercase();
        if op.starts_with("fma.rn.") || op.starts_with("mad.rn.") {
            offenders.push(format!("line {}: {}", idx + 1, line));
        }
    }
    if offenders.is_empty() {
        Ok(instrs)
    } else {
        Err(offenders)
    }
}

/// Audit `cuobjdump --dump-sass` text for forbidden floating-point FMA / MAD contractions.
/// Excludes ptxas zero-multiplicand constant materialisation (`HFMA2 Rd, -RZ, RZ, ...`).
pub fn audit_sass_zero_fma(asm_text: &str) -> Result<usize, Vec<String>> {
    audit_sass_zero_fma_policy(asm_text, false)
}

/// SASS audit with an explicit IEEE-division/square-root allowance.
pub fn audit_sass_zero_fma_policy(
    asm_text: &str,
    allow_ieee_dfma: bool,
) -> Result<usize, Vec<String>> {
    let mut offenders = Vec::new();
    let mut instrs = 0usize;
    for (idx, raw) in asm_text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with('.')
            || line.starts_with('{')
            || line.starts_with('}')
            || line.ends_with(':')
        {
            continue;
        }
        instrs += 1;
        let toks: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|t| !t.is_empty())
            .collect();
        let fma_at = toks.iter().position(|tok| {
            let up = tok.to_ascii_uppercase();
            up == "DFMA"
                || up == "FFMA"
                || up == "HFMA2"
                || up == "DMAD"
                || up == "FMAD"
                || up.starts_with("DFMA.")
                || up.starts_with("FFMA.")
                || up.starts_with("HFMA2.")
                || up.starts_with("DMAD.")
                || up.starts_with("FMAD.")
                || up.starts_with("FMA.")
                || up.starts_with("MAD.")
        });
        let has_fma = match fma_at {
            None => false,
            Some(mi) => {
                let up = toks[mi].to_ascii_uppercase();
                let sass = up == "DFMA"
                    || up == "FFMA"
                    || up == "HFMA2"
                    || up == "DMAD"
                    || up == "FMAD"
                    || up.starts_with("DFMA.")
                    || up.starts_with("FFMA.")
                    || up.starts_with("HFMA2.")
                    || up.starts_with("DMAD.")
                    || up.starts_with("FMAD.");
                let is_dfma = up == "DFMA" || up.starts_with("DFMA.");
                let zero_mul = sass
                    && [2usize, 3].iter().any(|&off| {
                        toks.get(mi + off)
                            .map(|t| t.trim_start_matches(['+', '-']).eq_ignore_ascii_case("RZ"))
                            .unwrap_or(false)
                    });
                let ieee_microcode = allow_ieee_dfma && is_dfma;
                !(zero_mul || ieee_microcode)
            }
        };
        if has_fma {
            offenders.push(format!("line {}: {}", idx + 1, line));
        }
    }
    if offenders.is_empty() {
        Ok(instrs)
    } else {
        Err(offenders)
    }
}

/// Check whether `nvcc` and `cuobjdump` are both installed in `PATH`.
pub fn nvcc_toolchain_available() -> bool {
    let ok = |bin: &str| {
        Command::new(bin)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };
    ok("nvcc") && ok("cuobjdump")
}

/// Parse the compute capability encoded in an `sm_XY`/`sm_XYZ[a]` target string.
/// `sm_75` → `(7, 5)`, `sm_90` → `(9, 0)`, `sm_120a` → `(12, 0)`, `sm_103a` → `(10, 3)`.
pub fn parse_sm_arch_cc(arch: &str) -> Option<(i32, i32)> {
    let tail = arch.strip_prefix("sm_")?;
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.len() < 2 {
        return None;
    }
    let split = digits.len() - 1;
    Some((digits[..split].parse().ok()?, digits[split..].parse().ok()?))
}

/// True when PTX built for `arch` can execute on a device of compute capability `cc`.
/// Architecture-specific `sm_XYa` images are exact-CC only; baseline images JIT forward
/// only toward newer GPUs.
fn validate_arch_for_device(arch: &str, cc: (i32, i32)) -> Result<(), String> {
    let (maj, min) = cc;
    let Some((amaj, amin)) = parse_sm_arch_cc(arch) else {
        return Err(format!("cannot parse sm architecture `{arch}`"));
    };
    let runnable = if arch.ends_with('a') {
        amaj == maj && amin == min
    } else {
        amaj < maj || (amaj == maj && amin <= min)
    };
    if runnable {
        Ok(())
    } else {
        Err(format!(
            "{arch} cannot run on the live device (CC {maj}.{min}): architecture-specific \
             targets are exact-CC only and baseline PTX is forward-compatible only toward \
             newer GPUs"
        ))
    }
}

/// Choose the highest `sm_XX` architecture supported by the installed `nvcc`,
/// preferring `preferred` (or `sm_120a` Blackwell on CUDA 12.8+, down to `sm_75`).
pub fn pick_supported_nvcc_arch(preferred: Option<&str>) -> Result<String, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let probe_src = "extern \"C\" __global__ void abras_probe(double* p) { p[0] = 1.0; }\n";
    let (cu_path, cubin_path) = temp_cuda_paths("arch_probe");
    std::fs::write(&cu_path, probe_src).map_err(|e| format!("write probe .cu: {e}"))?;

    let mut candidates: Vec<String> = Vec::new();
    if let Some(p) = preferred {
        candidates.push(p.to_string());
    }
    for arch in [
        "sm_120a", "sm_120", "sm_90", "sm_89", "sm_86", "sm_80", "sm_75",
    ] {
        if !candidates.iter().any(|c| c == arch) {
            candidates.push(arch.to_string());
        }
    }

    let mut chosen = None;
    for arch in &candidates {
        let ok = Command::new("nvcc")
            .args(["--fmad=false", "-O3", "-cubin"])
            .arg(format!("-arch={arch}"))
            .arg("-o")
            .arg(&cubin_path)
            .arg(&cu_path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            chosen = Some(arch.clone());
            break;
        }
    }
    let _ = std::fs::remove_file(&cu_path);
    let _ = std::fs::remove_file(&cubin_path);
    chosen.ok_or_else(|| "nvcc could not compile for any supported sm_75..sm_120 target".into())
}

fn temp_cuda_paths(tag: &str) -> (PathBuf, PathBuf) {
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    (
        tmp.join(format!("abras_cuda_{tag}_{pid}_{seq}.cu")),
        tmp.join(format!("abras_cuda_{tag}_{pid}_{seq}.out")),
    )
}

fn compile_cu_to_ptx(
    tag: &str,
    src: &str,
    arch: &str,
    fmad_enabled: bool,
) -> Result<String, String> {
    let (cu_path, ptx_path) = temp_cuda_paths(tag);
    std::fs::write(&cu_path, src).map_err(|e| format!("write {tag}.cu: {e}"))?;
    let fmad_flag = if fmad_enabled {
        "--fmad=true"
    } else {
        "--fmad=false"
    };
    let mut cmd = Command::new("nvcc");
    cmd.arg(fmad_flag);
    if !fmad_enabled {
        cmd.args(["-Xcompiler", "-ffp-contract=off"]);
    }
    let out = cmd
        .args(["-O3", "-ptx", "-Wno-deprecated-gpu-targets"])
        .arg(format!("-arch={arch}"))
        .arg("-o")
        .arg(&ptx_path)
        .arg(&cu_path)
        .output()
        .map_err(|e| format!("spawn nvcc for {tag}: {e}"))?;
    let _ = std::fs::remove_file(&cu_path);
    if !out.status.success() {
        let _ = std::fs::remove_file(&ptx_path);
        return Err(format!(
            "nvcc -ptx failed for {tag} ({arch}): {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let ptx = std::fs::read_to_string(&ptx_path).map_err(|e| format!("read {tag}.ptx: {e}"))?;
    let _ = std::fs::remove_file(&ptx_path);
    Ok(ptx)
}

fn compile_and_dump_sass(
    tag: &str,
    src: &str,
    arch: &str,
    fmad_enabled: bool,
) -> Result<String, String> {
    let (cu_path, cubin_path) = temp_cuda_paths(tag);
    std::fs::write(&cu_path, src).map_err(|e| format!("write {tag}.cu: {e}"))?;
    let fmad_flag = if fmad_enabled {
        "--fmad=true"
    } else {
        "--fmad=false"
    };
    let mut cmd = Command::new("nvcc");
    cmd.arg(fmad_flag);
    if !fmad_enabled {
        cmd.args(["-Xcompiler", "-ffp-contract=off"]);
    }
    cmd.args(["-O3", "-cubin", "-Wno-deprecated-gpu-targets"])
        .arg(format!("-arch={arch}"))
        .arg("-o")
        .arg(&cubin_path)
        .arg(&cu_path);
    let out = cmd
        .output()
        .map_err(|e| format!("spawn nvcc for {tag}: {e}"))?;
    let _ = std::fs::remove_file(&cu_path);
    if !out.status.success() {
        let _ = std::fs::remove_file(&cubin_path);
        return Err(format!(
            "nvcc -cubin ({fmad_flag}) failed for {tag} ({arch}): {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let dump = Command::new("cuobjdump")
        .arg("--dump-sass")
        .arg(&cubin_path)
        .output()
        .map_err(|e| format!("spawn cuobjdump for {tag}: {e}"))?;
    let _ = std::fs::remove_file(&cubin_path);
    if !dump.status.success() {
        return Err(format!(
            "cuobjdump --dump-sass failed for {tag}: {}",
            String::from_utf8_lossy(&dump.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&dump.stdout).into_owned())
}

/// Compile every embedded `.cu` kernel in [`ALL_CUDA_KERNELS`] with `nvcc --fmad=false`, then verify both
/// zero-FMA PTX and zero-FMA hardware SASS (plus live MMA opcodes on Blackwell).
pub fn audit_all_cuda_kernels_sass(
    preferred_arch: Option<&str>,
) -> Result<Vec<KernelSassAudit>, String> {
    let arch = pick_supported_nvcc_arch(preferred_arch)?;
    let mut results = Vec::with_capacity(ALL_CUDA_KERNELS.len());
    for kernel in ALL_CUDA_KERNELS {
        let name = kernel.name;
        let ptx = compile_cu_to_ptx(name, kernel.source, &arch, false)?;
        // Every kernel must emit zero `fma.rn` in its PTX, including the IEEE-div/sqrt
        // kernel: `--fmad=false` is nvcc's only contraction point, so a clean PTX proves
        // the source arithmetic is unfused. `ieee_div_sqrt` relaxes the SASS layer only,
        // for ptxas' MUFU+DFMA microcode expansion of one correctly-rounded operation.
        let ptx_instrs = audit_ptx_zero_fma(&ptx).map_err(|offenders| {
            format!(
                "CUDA kernel `{name}` ({arch}) PTX contains {} contracted fma.rn instruction(s) \
                 with --fmad=false: {}",
                offenders.len(),
                offenders
                    .iter()
                    .take(4)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" | ")
            )
        })?;
        if ptx_instrs == 0 {
            return Err(format!("CUDA kernel `{name}` produced 0 PTX instructions"));
        }

        let sass = compile_and_dump_sass(name, kernel.source, &arch, false)?;
        let count =
            audit_sass_zero_fma_policy(&sass, kernel.ieee_div_sqrt).map_err(|offenders| {
                format!(
                    "CUDA kernel `{name}` ({arch}) emitted {} forbidden FMA/MAD SASS \
                     instruction(s): {}",
                    offenders.len(),
                    offenders
                        .iter()
                        .take(4)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" | ")
                )
            })?;
        if count == 0 {
            return Err(format!("CUDA kernel `{name}` produced 0 SASS instructions"));
        }
        let mma_opcodes = extract_sass_mma_opcodes(&sass);
        let arch_num: u32 = arch
            .trim_start_matches("sm_")
            .trim_end_matches('a')
            .parse()
            .unwrap_or(0);
        if name == "ozaki2_blackwell_mma" && arch.ends_with('a') && arch_num >= 120 {
            let has_nvfp4_omma = mma_opcodes
                .iter()
                .any(|op| op.starts_with("OMMA") && op.contains("E2M1"));
            if !has_nvfp4_omma {
                return Err(format!(
                    "CUDA kernel `{name}` ({arch}) contains no NVFP4 OMMA.SF E2M1 instruction in \
                     SASS (found: {mma_opcodes:?}): the Blackwell NVFP4 path is dead code"
                ));
            }
        }
        results.push(KernelSassAudit {
            name: name.to_string(),
            arch: arch.clone(),
            sass_instructions: count,
            mma_opcodes,
        });
    }
    Ok(results)
}

/// Compile and audit `ozaki2_blackwell_mma.cu` across every GPU architecture the installed
/// `nvcc` accepts (`sm_120a`, `sm_120`, `sm_100`, `sm_103`, `sm_90`, `sm_89`, `sm_86`,
/// `sm_80`, `sm_75`; targets the toolkit rejects are reported by name in
/// [`MultiArchSassAudit::skipped`], never silently dropped),
/// verifying zero-FMA PTX/SASS and confirming each target emits its expected hardware
/// Tensor Core MMA instructions (NVFP4 `OMMA.SF` on Blackwell, FP8 `QMMA` on Ada,
/// `IMMA` + `HMMA` on Ampere/Turing).
pub fn audit_multi_arch_ozaki2_sass_detailed() -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let mut audit = MultiArchSassAudit::default();
    for arch in MULTI_ARCH_TARGETS {
        let ptx = match compile_cu_to_ptx("ozaki2_multi", KERNEL_OZAKI2_MMA_CU, arch, false) {
            Ok(p) => p,
            Err(e) => {
                // A target this nvcc rejects is recorded by name, never dropped: the
                // caller must be able to say exactly which architectures it measured.
                if e.contains("Unsupported gpu architecture") {
                    record_skipped(&mut audit, arch, e);
                    continue;
                }
                return Err(e);
            }
        };
        audit_ptx_zero_fma(&ptx).map_err(|offenders| {
            format!(
                "ozaki2_blackwell_mma ({arch}) PTX had {} fma.rn offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;

        let sass = compile_and_dump_sass("ozaki2_multi", KERNEL_OZAKI2_MMA_CU, arch, false)?;
        let count = audit_sass_zero_fma(&sass).map_err(|offenders| {
            format!(
                "ozaki2_blackwell_mma ({arch}) SASS had {} FMA offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        let mma_opcodes = extract_sass_mma_opcodes(&sass);

        match arch {
            "sm_120a" => {
                if !mma_opcodes
                    .iter()
                    .any(|op| op.starts_with("OMMA") && op.contains("E2M1"))
                {
                    return Err(format!(
                        "sm_120a missing NVFP4 OMMA.SF E2M1 opcode (got {mma_opcodes:?})"
                    ));
                }
                if !mma_opcodes.iter().any(|op| op.starts_with("QMMA")) {
                    return Err(format!(
                        "sm_120a missing FP8 QMMA opcode (got {mma_opcodes:?})"
                    ));
                }
                if !mma_opcodes.iter().any(|op| op.starts_with("IMMA")) {
                    return Err(format!(
                        "sm_120a missing INT8 IMMA opcode (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_89" => {
                if !mma_opcodes
                    .iter()
                    .any(|op| op.starts_with("QMMA") && op.contains("E4M3"))
                {
                    return Err(format!(
                        "sm_89 missing FP8 QMMA E4M3 opcode (got {mma_opcodes:?})"
                    ));
                }
                if !mma_opcodes.iter().any(|op| op.starts_with("IMMA")) {
                    return Err(format!(
                        "sm_89 missing INT8 IMMA opcode (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_90" | "sm_86" | "sm_80" | "sm_75" => {
                let has_imma = mma_opcodes.iter().any(|op| op.starts_with("IMMA"));
                let has_hmma = mma_opcodes.iter().any(|op| op.starts_with("HMMA"));
                if !(has_imma && has_hmma) {
                    return Err(format!(
                        "{arch} missing IMMA/HMMA opcodes (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_120" => {
                if !mma_opcodes.iter().any(|op| op.starts_with("IMMA")) {
                    return Err(format!(
                        "{arch} missing INT8 IMMA opcode (got {mma_opcodes:?})"
                    ));
                }
                // Measured on nvcc 13.5 (CUDA 13.5): the non-'a' Blackwell baseline
                // compiles the same FP8 body and emits QMMA.16832.F32.E4M3.E4M3; its
                // NVFP4 body is compiled out (`ARCH_FEAT_SM120_ALL/SPECIFIC` are
                // 'a'-target-only), so OMMA must be absent.
                if !mma_opcodes.iter().any(|op| op.starts_with("QMMA")) {
                    return Err(format!(
                        "{arch} missing FP8 QMMA opcode (got {mma_opcodes:?})"
                    ));
                }
                if mma_opcodes.iter().any(|op| op.starts_with("OMMA")) {
                    return Err(format!(
                        "{arch} emitted NVFP4 OMMA although E2M1 MMA is sm_120a-only \
                         (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_100" | "sm_103" => {
                if !mma_opcodes.iter().any(|op| op.starts_with("IMMA")) {
                    return Err(format!(
                        "{arch} missing INT8 IMMA opcode (got {mma_opcodes:?})"
                    ));
                }
                // Measured on nvcc 13.5 (CUDA 13.5): datacenter Blackwell lowers the
                // e4m3 body to HMMA.16816.F32 (no QMMA), the same conversion Hopper
                // sm_90 performs; OMMA is absent because E2M1 MMA is sm_120a-only.
                if !mma_opcodes.iter().any(|op| op.starts_with("HMMA")) {
                    return Err(format!(
                        "{arch} FP8 kernel did not lower to FP16 HMMA (got {mma_opcodes:?})"
                    ));
                }
                if mma_opcodes.iter().any(|op| op.starts_with("OMMA")) {
                    return Err(format!(
                        "{arch} emitted NVFP4 OMMA although E2M1 MMA is sm_120a-only \
                         (got {mma_opcodes:?})"
                    ));
                }
            }
            _ => {}
        }

        audit.reports.push(KernelSassAudit {
            name: "ozaki2_blackwell_mma".to_string(),
            arch: arch.to_string(),
            sass_instructions: count,
            mma_opcodes,
        });
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile ozaki2_blackwell_mma for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Compatibility alias for [`audit_multi_arch_ozaki2_sass_detailed`]: returns the full
/// audit — the per-target reports for module `ozaki2_blackwell_mma` *and* the skipped
/// targets with the compiler's own rejection message — so a compat caller cannot
/// silently drop a target the installed `nvcc` refused to compile. A caller that
/// renders only `reports` must render `skipped` too, or it is claiming coverage it did
/// not measure.
pub fn audit_multi_arch_ozaki2_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_ozaki2_sass_detailed()
}

/// The rejected targets joined for an error message.
fn rejected_arches(audit: &MultiArchSassAudit) -> String {
    if audit.skipped.is_empty() {
        return "none".to_string();
    }
    let mut names: Vec<&str> = Vec::new();
    for skipped in &audit.skipped {
        if !names.contains(&skipped.arch.as_str()) {
            names.push(&skipped.arch);
        }
    }
    names.join(", ")
}

/// Compile and audit `ozaki2_optimal_q.cu` (arXiv:2609.37693 INT8 schedule) across
/// every architecture the installed `nvcc` accepts, verifying zero-FMA PTX/SASS and the
/// expected integer dot-product opcode on each target: `IMMA` on Turing sm_75 through
/// Blackwell sm_120a.
pub fn audit_multi_arch_optimal_q_sass() -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let mut audit = MultiArchSassAudit::default();
    for arch in MULTI_ARCH_TARGETS {
        let ptx = match compile_cu_to_ptx("ozaki2_optq_multi", KERNEL_OZAKI2_OPTQ_CU, arch, false) {
            Ok(p) => p,
            Err(e) => {
                // A rejected target is recorded by name, never silently dropped.
                if e.contains("Unsupported gpu architecture") {
                    record_skipped(&mut audit, arch, e);
                    continue;
                }
                return Err(e);
            }
        };
        audit_ptx_zero_fma(&ptx).map_err(|offenders| {
            format!(
                "ozaki2_optimal_q ({arch}) PTX had {} fma.rn offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;

        let sass = compile_and_dump_sass("ozaki2_optq_multi", KERNEL_OZAKI2_OPTQ_CU, arch, false)?;
        let count = audit_sass_zero_fma(&sass).map_err(|offenders| {
            format!(
                "ozaki2_optimal_q ({arch}) SASS had {} FMA offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        let mma_opcodes = extract_sass_mma_opcodes(&sass);

        if !mma_opcodes.iter().any(|op| op.starts_with("IMMA")) {
            return Err(format!(
                "ozaki2_optimal_q {arch} missing INT8 IMMA opcode (got {mma_opcodes:?})"
            ));
        }

        // E4M3 mma.sync (m16n8k32) exists from sm_89 upward, but only Ada and client
        // Blackwell have a native FP8 mma.sync opcode (QMMA). Measured with this nvcc on
        // this file:
        //   sm_89 / sm_120a / sm_120 -> QMMA.16832.F32.E4M3.E4M3
        //   sm_90 / sm_100 / sm_103  -> HMMA.16816.F32 pairs (Hopper and datacenter
        //                      Blackwell FP8 is wgmma-only; ptxas converts e4m3 to f16,
        //                      which is exact for the alphabet's integers |v| <= 32, and
        //                      the kernel flushes every 512 terms so the f32 accumulator
        //                      stays below 2^24)
        // Below sm_89 the guarded body must vanish rather than emit anything FP8-like.
        let emits_qmma = mma_opcodes.iter().any(|op| op.starts_with("QMMA"));
        let emits_omma = mma_opcodes.iter().any(|op| op.starts_with("OMMA"));
        match arch {
            "sm_120a" => {
                if !emits_qmma {
                    return Err(format!(
                        "ozaki2_optimal_q sm_120a missing FP8 QMMA (e4m3 m16n8k32) opcode \
                         (got {mma_opcodes:?})"
                    ));
                }
                if !emits_omma {
                    return Err(format!(
                        "ozaki2_optimal_q sm_120a missing FP4 OMMA.SF (e2m1 m16n8k64 block \
                         scale) opcode (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_89" => {
                if !emits_qmma {
                    return Err(format!(
                        "ozaki2_optimal_q sm_89 missing FP8 QMMA (e4m3 m16n8k32) opcode \
                         (got {mma_opcodes:?})"
                    ));
                }
                if emits_omma {
                    return Err(format!(
                        "ozaki2_optimal_q sm_89 emitted FP4 OMMA although E2M1 MMA is \
                         sm_120a-only (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_90" => {
                if emits_qmma {
                    return Err(format!(
                        "ozaki2_optimal_q sm_90 emitted QMMA, which Hopper does not implement \
                         as mma.sync (got {mma_opcodes:?})"
                    ));
                }
                if !mma_opcodes.iter().any(|op| op.starts_with("HMMA")) {
                    return Err(format!(
                        "ozaki2_optimal_q sm_90 FP8 kernel did not lower to FP16 HMMA \
                         (got {mma_opcodes:?})"
                    ));
                }
                if emits_omma {
                    return Err(format!(
                        "ozaki2_optimal_q sm_90 emitted FP4 OMMA although E2M1 MMA is \
                         sm_120a-only (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_120" => {
                // IMMA presence is already enforced by the INT8 branch above.
                // Measured on nvcc 13.5: the non-'a' baseline emits QMMA for the FP8
                // body, exactly like sm_120a. The FP4 body is compiled out because
                // `ARCH_FEAT_SM120_ALL/SPECIFIC` are 'a'-target-only.
                if !emits_qmma {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} missing FP8 QMMA (e4m3 m16n8k32) opcode \
                         (got {mma_opcodes:?})"
                    ));
                }
                if emits_omma {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} emitted FP4 OMMA although E2M1 MMA is \
                         sm_120a-only (got {mma_opcodes:?})"
                    ));
                }
            }
            "sm_100" | "sm_103" => {
                // IMMA presence is already enforced by the INT8 branch above.
                // Measured on nvcc 13.5: datacenter Blackwell lowers the e4m3 body to
                // HMMA.16816.F32 (no QMMA), like Hopper sm_90; the FP4 body is compiled out.
                if emits_qmma {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} emitted QMMA, which datacenter Blackwell \
                         does not implement as mma.sync (got {mma_opcodes:?})"
                    ));
                }
                if !mma_opcodes.iter().any(|op| op.starts_with("HMMA")) {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} FP8 kernel did not lower to FP16 HMMA \
                         (got {mma_opcodes:?})"
                    ));
                }
                if emits_omma {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} emitted FP4 OMMA although E2M1 MMA is \
                         sm_120a-only (got {mma_opcodes:?})"
                    ));
                }
            }
            _ => {
                if emits_qmma {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} emitted FP8 QMMA although CC < 8.9 \
                         (got {mma_opcodes:?})"
                    ));
                }
                if emits_omma {
                    return Err(format!(
                        "ozaki2_optimal_q {arch} emitted FP4 OMMA although E2M1 MMA is \
                         sm_120a-only (got {mma_opcodes:?})"
                    ));
                }
            }
        }

        audit.reports.push(KernelSassAudit {
            name: "ozaki2_optimal_q".to_string(),
            arch: arch.to_string(),
            sass_instructions: count,
            mma_opcodes,
        });
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile ozaki2_optimal_q for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Compile and audit the room-FDN frequency-response kernel (`fdn_bins.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// The kernel is plain FP64 complex arithmetic (no Tensor Core opcodes), so the
/// contract is: zero `fma.rn` in PTX, zero contracted FMA in SASS under the
/// `ieee_div_sqrt` policy (the only DFMA is ptxas' correctly-rounded `div.rn.f64`
/// expansion, exactly as for `raytrace_hoa`), and the kernel body present — not
/// compiled away — on every target.
pub fn audit_multi_arch_fdn_bins_sass() -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let mut audit = MultiArchSassAudit::default();
    for arch in MULTI_ARCH_TARGETS {
        let ptx = match compile_cu_to_ptx("fdn_bins_multi", KERNEL_FDN_BINS_CU, arch, false) {
            Ok(p) => p,
            Err(e) => {
                // A rejected target is recorded by name, never silently dropped.
                if e.contains("Unsupported gpu architecture") {
                    record_skipped(&mut audit, arch, e);
                    continue;
                }
                return Err(e);
            }
        };
        if audit_ptx_zero_fma(&ptx).is_err() {
            return Err(format!(
                "fdn_bins ({arch}) PTX contains a contracted fma.rn with --fmad=false"
            ));
        }
        let sass = compile_and_dump_sass("fdn_bins_multi", KERNEL_FDN_BINS_CU, arch, false)?;
        if !sass.contains("abras_fdn_bin_transfer") {
            return Err(format!(
                "fdn_bins ({arch}) SASS dump does not contain abras_fdn_bin_transfer"
            ));
        }
        let count = audit_sass_zero_fma_policy(&sass, true).map_err(|offenders| {
            format!(
                "fdn_bins ({arch}) SASS had {} forbidden FMA/MAD offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        if count == 0 {
            return Err(format!("fdn_bins ({arch}) produced 0 SASS instructions"));
        }
        audit.reports.push(KernelSassAudit {
            name: "fdn_bins".to_string(),
            arch: arch.to_string(),
            sass_instructions: count,
            mma_opcodes: extract_sass_mma_opcodes(&sass),
        });
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile fdn_bins for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Compile and audit the NUPOLA spectral MAC kernels (`nupola_mac.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// Both kernels are scalar (`f64` complex MAC and exact 64-bit integer MAC): the
/// contract is zero `fma.rn` PTX, zero contracted FMA/MAD in SASS, and both kernel
/// bodies present on every target.
pub fn audit_multi_arch_nupola_mac_sass() -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let mut audit = MultiArchSassAudit::default();
    for arch in MULTI_ARCH_TARGETS {
        let ptx = match compile_cu_to_ptx("nupola_mac_multi", KERNEL_NUPOLA_MAC_CU, arch, false) {
            Ok(p) => p,
            Err(e) => {
                // A rejected target is recorded by name, never silently dropped.
                if e.contains("Unsupported gpu architecture") {
                    record_skipped(&mut audit, arch, e);
                    continue;
                }
                return Err(e);
            }
        };
        if audit_ptx_zero_fma(&ptx).is_err() {
            return Err(format!(
                "nupola_mac ({arch}) PTX contains a contracted fma.rn with --fmad=false"
            ));
        }
        let sass = compile_and_dump_sass("nupola_mac_multi", KERNEL_NUPOLA_MAC_CU, arch, false)?;
        for kernel in [
            "abras_nupola_spectral_mac_f64",
            "abras_nupola_spectral_mac_ntt",
        ] {
            if !sass.contains(kernel) {
                return Err(format!(
                    "nupola_mac ({arch}) SASS dump does not contain {kernel}"
                ));
            }
        }
        let count = audit_sass_zero_fma_policy(&sass, false).map_err(|offenders| {
            format!(
                "nupola_mac ({arch}) SASS had {} forbidden FMA/MAD offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        if count == 0 {
            return Err(format!("nupola_mac ({arch}) produced 0 SASS instructions"));
        }
        audit.reports.push(KernelSassAudit {
            name: "nupola_mac".to_string(),
            arch: arch.to_string(),
            sass_instructions: count,
            mma_opcodes: extract_sass_mma_opcodes(&sass),
        });
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile nupola_mac for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Compile and audit the room-tail kernels (`fdn_tail.cu`, `velvet_noise.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// Both are scalar: the scattering-FDN tail is pure `f64` (`__shfl_sync` only, no FMA),
/// the velvet generator is exact integer PCG64 plus one `floor`/`f64` index. Contract:
/// zero `fma.rn` PTX, zero contracted FMA/MAD in SASS, both bodies present.
pub fn audit_multi_arch_room_tail_sass() -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let kernels: [(&str, &str, &str); 2] = [
        ("fdn_tail", KERNEL_FDN_TAIL_CU, "abras_fdn_tail_f64"),
        (
            "velvet_noise",
            KERNEL_VELVET_NOISE_CU,
            "abras_velvet_noise_f64",
        ),
    ];
    let mut audit = MultiArchSassAudit::default();
    for (name, source, symbol) in kernels {
        for arch in MULTI_ARCH_TARGETS {
            let tag = format!("{name}_multi");
            let ptx = match compile_cu_to_ptx(&tag, source, arch, false) {
                Ok(p) => p,
                Err(e) => {
                    // Deduplicated inside `record_skipped`: two kernels per target.
                    if e.contains("Unsupported gpu architecture") {
                        record_skipped(&mut audit, arch, e);
                        continue;
                    }
                    return Err(e);
                }
            };
            if audit_ptx_zero_fma(&ptx).is_err() {
                return Err(format!(
                    "{name} ({arch}) PTX contains a contracted fma.rn with --fmad=false"
                ));
            }
            let sass = compile_and_dump_sass(&tag, source, arch, false)?;
            if !sass.contains(symbol) {
                return Err(format!(
                    "{name} ({arch}) SASS dump does not contain {symbol}"
                ));
            }
            let count = audit_sass_zero_fma_policy(&sass, false).map_err(|offenders| {
                format!(
                    "{name} ({arch}) SASS had {} forbidden FMA/MAD offenders: {}",
                    offenders.len(),
                    offenders.first().cloned().unwrap_or_default()
                )
            })?;
            if count == 0 {
                return Err(format!("{name} ({arch}) produced 0 SASS instructions"));
            }
            audit.reports.push(KernelSassAudit {
                name: name.to_string(),
                arch: arch.to_string(),
                sass_instructions: count,
                mma_opcodes: extract_sass_mma_opcodes(&sass),
            });
        }
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile the room-tail kernels for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Shared body for the scalar-module multi-arch auditors: for every target in
/// [`MULTI_ARCH_TARGETS`], compile `source` to PTX and SASS with `--fmad=false`, prove
/// zero `fma.rn` in the PTX, prove zero contracted FMA/MAD in the SASS under the
/// `ieee_div_sqrt` policy, prove every promised kernel symbol is present in the dump,
/// and record one report for the target.
///
/// Targets the installed `nvcc` rejects are recorded by name with the compiler's own
/// message; every other compile error is a hard error. These modules are scalar, so a
/// Tensor Core opcode on any target is a contract violation, not a report.
fn audit_multi_arch_scalar_module(
    label: &str,
    source: &str,
    symbols: &[&str],
    ieee_div_sqrt: bool,
) -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let mut audit = MultiArchSassAudit::default();
    for arch in MULTI_ARCH_TARGETS {
        let tag = format!("{label}_multi");
        let ptx = match compile_cu_to_ptx(&tag, source, arch, false) {
            Ok(p) => p,
            Err(e) => {
                // A rejected target is recorded by name, never silently dropped.
                if e.contains("Unsupported gpu architecture") {
                    record_skipped(&mut audit, arch, e);
                    continue;
                }
                return Err(e);
            }
        };
        audit_ptx_zero_fma(&ptx).map_err(|offenders| {
            format!(
                "{label} ({arch}) PTX had {} fma.rn offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        let sass = compile_and_dump_sass(&tag, source, arch, false)?;
        for symbol in symbols {
            if !sass.contains(symbol) {
                return Err(format!(
                    "{label} ({arch}) SASS dump does not contain {symbol}"
                ));
            }
        }
        let count = audit_sass_zero_fma_policy(&sass, ieee_div_sqrt).map_err(|offenders| {
            format!(
                "{label} ({arch}) SASS had {} forbidden FMA/MAD offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        if count == 0 {
            return Err(format!("{label} ({arch}) produced 0 SASS instructions"));
        }
        let mma_opcodes = extract_sass_mma_opcodes(&sass);
        if !mma_opcodes.is_empty() {
            return Err(format!(
                "{label} ({arch}) is scalar but emitted Tensor Core opcodes {mma_opcodes:?}"
            ));
        }
        audit.reports.push(KernelSassAudit {
            name: label.to_string(),
            arch: arch.to_string(),
            sass_instructions: count,
            mma_opcodes,
        });
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile {label} for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Extract distinct `MUFU.*` opcodes from `cuobjdump --dump-sass` text, sorted.
pub fn extract_sass_mufu_opcodes(sass_text: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for raw in sass_text.lines() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        for tok in line.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
            let up = tok.to_ascii_uppercase();
            if up.starts_with("MUFU") && !found.contains(&up) {
                found.push(up);
            }
        }
    }
    found.sort();
    found
}

/// Audit the W2-E dense BEM assembly module (`bem_assemble.cu`) against its
/// strengthened SASS contract.
///
/// The crate-wide zero-FMA policy applies unchanged with `ieee_div_sqrt = true`: the
/// only DFMA instructions are ptxas' correctly-rounded `div.rn.f64` / `sqrt.rn.f64`
/// expansion, and the only FFMA is the allowed `RZ` zero-mul materialisation. On top of
/// that, this module promises its f64 `sin`/`cos` are the self-contained ordered-op
/// Cody-Waite + fdlibm path:
///
/// * every `MUFU` opcode is `MUFU.RCP64H` or `MUFU.RSQ64H` (the IEEE div/sqrt microcode);
/// * `MUFU.SIN` / `MUFU.COS` are explicitly absent — there is no f64 MUFU trigonometric
///   unit on any target, and a libdevice `sin`/`cos` call would instead appear as
///   contracted FFMA in the SASS, which the policy above already rejects.
pub fn audit_bem_assemble_sass(asm_text: &str) -> Result<usize, Vec<String>> {
    let count = audit_sass_zero_fma_policy(asm_text, true)?;
    let mut offenders = Vec::new();
    for op in extract_sass_mufu_opcodes(asm_text) {
        if op != "MUFU.RCP64H" && op != "MUFU.RSQ64H" {
            offenders.push(format!(
                "unexpected {op}: bem_assemble must use ordered-op f64 trig, and the only \
                 permitted MUFU opcodes are RCP64H/RSQ64H from the IEEE div/sqrt expansion"
            ));
        }
    }
    if offenders.is_empty() {
        Ok(count)
    } else {
        Err(offenders)
    }
}

/// Compile and audit the W2-E dense BEM assembly kernel (`bem_assemble.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// `abras_bem_dense_assemble` and `abras_bem_trig_probe` are scalar `f64`: zero
/// `fma.rn` PTX, zero contracted FMA/MAD in SASS under the `ieee_div_sqrt` policy, every
/// MUFU confined to `RCP64H`/`RSQ64H`, `MUFU.SIN`/`MUFU.COS` explicitly absent, both
/// bodies present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_bem_assemble_sass() -> Result<MultiArchSassAudit, String> {
    if !nvcc_toolchain_available() {
        return Err("nvcc/cuobjdump toolchain not installed".into());
    }
    let symbols = ["abras_bem_dense_assemble", "abras_bem_trig_probe"];
    let mut audit = MultiArchSassAudit::default();
    for arch in MULTI_ARCH_TARGETS {
        let tag = "bem_assemble_multi";
        let ptx = match compile_cu_to_ptx(tag, KERNEL_BEM_ASSEMBLE_CU, arch, false) {
            Ok(p) => p,
            Err(e) => {
                if e.contains("Unsupported gpu architecture") {
                    record_skipped(&mut audit, arch, e);
                    continue;
                }
                return Err(e);
            }
        };
        audit_ptx_zero_fma(&ptx).map_err(|offenders| {
            format!(
                "bem_assemble ({arch}) PTX had {} fma.rn offenders: {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        let sass = compile_and_dump_sass(tag, KERNEL_BEM_ASSEMBLE_CU, arch, false)?;
        for symbol in symbols {
            if !sass.contains(symbol) {
                return Err(format!(
                    "bem_assemble ({arch}) SASS dump does not contain {symbol}"
                ));
            }
        }
        let count = audit_bem_assemble_sass(&sass).map_err(|offenders| {
            format!(
                "bem_assemble ({arch}) SASS violated the W2-E contract ({} offender(s)): {}",
                offenders.len(),
                offenders.first().cloned().unwrap_or_default()
            )
        })?;
        if count == 0 {
            return Err(format!(
                "bem_assemble ({arch}) produced 0 SASS instructions"
            ));
        }
        let mma_opcodes = extract_sass_mma_opcodes(&sass);
        if !mma_opcodes.is_empty() {
            return Err(format!(
                "bem_assemble ({arch}) is scalar but emitted Tensor Core opcodes {mma_opcodes:?}"
            ));
        }
        audit.reports.push(KernelSassAudit {
            name: "bem_assemble".to_string(),
            arch: arch.to_string(),
            sass_instructions: count,
            mma_opcodes,
        });
    }
    if audit.reports.is_empty() {
        return Err(format!(
            "nvcc could not compile bem_assemble for any requested target ({}); rejected: {}",
            MULTI_ARCH_TARGETS.join(", "),
            rejected_arches(&audit)
        ));
    }
    Ok(audit)
}

/// Compile and audit the 3-D FDTD kernels (`fdtd_3d.cu`) across every architecture the
/// installed `nvcc` accepts.
///
/// `abras_fdtd_3d_srl_step`, `abras_fdtd_3d_srl_step_tb4`,
/// `abras_fdtd_3d_srl_step_tb2` and `abras_fdtd_record_receivers` are scalar `f64`:
/// zero `fma.rn` PTX, zero contracted FMA/MAD in SASS under the `ieee_div_sqrt`
/// policy (the only DFMA is ptxas' correctly-rounded `div.rn.f64` expansion), all
/// bodies present, and no Tensor Core opcodes on any target. The `tb4`/`tb2`
/// kernels run skewed steps out of shared memory but use the same boundary
/// `__ddiv_rn`, so they carry the same policy.
pub fn audit_multi_arch_fdtd_3d_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "fdtd_3d",
        KERNEL_FDTD_3D_CU,
        &[
            "abras_fdtd_3d_srl_step",
            "abras_fdtd_3d_srl_step_tb4",
            "abras_fdtd_3d_srl_step_tb2",
            "abras_fdtd_record_receivers",
        ],
        true,
    )
}

/// Compile and audit the RLC-FDTD kernels (`fdtd_rlc.cu`) across every architecture the
/// installed `nvcc` accepts.
///
/// `abras_fdtd_beta_map_step_f64` and `abras_fdtd_rlc_step_f64` are scalar `f64`: zero
/// `fma.rn` PTX, zero contracted FMA/MAD in SASS under the `ieee_div_sqrt` policy (the
/// only DFMA is ptxas' correctly-rounded `div.rn.f64` expansion), both bodies present,
/// and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_fdtd_rlc_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "fdtd_rlc",
        KERNEL_FDTD_RLC_CU,
        &["abras_fdtd_beta_map_step_f64", "abras_fdtd_rlc_step_f64"],
        true,
    )
}

/// Compile and audit the HOA room raytracer (`raytrace_hoa.cu`) across every architecture
/// the installed `nvcc` accepts.
///
/// `abras_raytrace_hoa_pass` is scalar `f64`: zero `fma.rn` PTX, zero contracted FMA/MAD
/// in SASS under the `ieee_div_sqrt` policy (the only DFMA is ptxas' correctly-rounded
/// `div.rn.f64` expansion), the body present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_raytrace_hoa_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "raytrace_hoa",
        KERNEL_RAYTRACE_HOA_CU,
        &["abras_raytrace_hoa_pass"],
        true,
    )
}

/// Compile and audit the split-radix FFT kernels (`stockham_fft_f64.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// `abras_stockham_radix2_f64_stage` and `abras_stockham_scale_f64` are scalar `f64`
/// with no division or square root: zero `fma.rn` PTX, zero contracted FMA/MAD in SASS,
/// both bodies present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_stockham_fft_f64_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "stockham_fft_f64",
        KERNEL_STOCKHAM_FFT_CU,
        &[
            "abras_stockham_radix2_f64_stage",
            "abras_stockham_scale_f64",
        ],
        false,
    )
}

/// Compile and audit the CPU-order DIT FFT kernels (`fft_dit_f64.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// `abras_fft_dit_bitrev_f64`, `abras_fft_dit_stage_f64` and `abras_fft_dit_scale_f64`
/// are scalar `f64`/index kernels with no division or square root: zero `fma.rn` PTX,
/// zero contracted FMA/MAD in SASS, every promised body present, and no Tensor Core
/// opcodes on any target.
pub fn audit_multi_arch_fft_dit_f64_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "fft_dit_f64",
        KERNEL_FFT_DIT_CU,
        &[
            "abras_fft_dit_bitrev_f64",
            "abras_fft_dit_stage_f64",
            "abras_fft_dit_scale_f64",
        ],
        false,
    )
}

/// Compile and audit the Goldilocks NTT kernels (`goldilocks_ntt.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// Every kernel is exact integer arithmetic: zero `fma.rn` PTX, zero contracted FMA/MAD
/// in SASS, all seven kernel bodies present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_goldilocks_ntt_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "goldilocks_ntt",
        KERNEL_GOLDILOCKS_NTT_CU,
        &[
            "abras_goldilocks_ntt_stage",
            "abras_goldilocks_bitrev",
            "abras_goldilocks_pointwise_mul",
            "abras_goldilocks_scale",
            "abras_goldilocks_ntt_fused_inplace",
            "abras_goldilocks_upola_accumulate",
            "abras_goldilocks_upola_mac_scratch",
        ],
        false,
    )
}

/// Compile and audit the FMM-BEM matvec kernels (`bem_matvec.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// All twenty-one kernels are scalar `f64`: zero `fma.rn` PTX, zero contracted FMA/MAD in
/// SASS, every kernel body present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_bem_matvec_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "bem_matvec",
        KERNEL_BEM_MATVEC_CU,
        &[
            "abras_bem_complex_matvec",
            "abras_bem_solid_angle_diag",
            "abras_bem_fmm_upward",
            "abras_bem_fmm_forward",
            "abras_bem_fmm_adjoint_nodes",
            "abras_bem_fmm_adjoint_push",
            "abras_bem_fmm_adjoint_sources",
            "abras_bem_gmres_scale",
            "abras_bem_gmres_residual",
            "abras_bem_gmres_norm2",
            "abras_bem_gmres_dot_conj",
            "abras_bem_gmres_mgs_sub",
            "abras_bem_gmres_mgs_step_1",
            "abras_bem_gmres_mgs_step_2",
            "abras_bem_gmres_mgs_step_4",
            "abras_bem_gmres_mgs_step_8",
            "abras_bem_gmres_mgs_step_16",
            "abras_bem_gmres_update_x",
            "abras_bem_gmres_chief_row",
            "abras_bem_gmres_chief_scatter",
            "abras_bem_gmres_diag_scale",
        ],
        false,
    )
}

/// Compile and audit the ACA kernels (`bem_aca.cu`) across every architecture the
/// installed `nvcc` accepts.
///
/// `abras_bem_aca_w` and `abras_bem_aca_apply` use only ordered
/// `__dmul_rn`/`__dadd_rn`/`__dsub_rn` (no division or square root): zero `fma.rn` PTX,
/// zero contracted FMA/MAD in SASS, both bodies present, and no Tensor Core opcodes.
pub fn audit_multi_arch_bem_aca_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "bem_aca",
        KERNEL_BEM_ACA_CU,
        &["abras_bem_aca_w", "abras_bem_aca_apply"],
        false,
    )
}

/// Compile and audit the pose-bus kernels (`pose_bus.cu`) across every architecture the
/// installed `nvcc` accepts.
///
/// `abras_pose_bus_store`, `abras_pose_bus_mac`, and `abras_pose_bus_decode` use only
/// ordered `__dmul_rn`/`__dadd_rn`/`__dsub_rn` (no division or square root): zero
/// `fma.rn` PTX, zero contracted FMA/MAD in SASS, all three bodies present, and no
/// Tensor Core opcodes on any target.
pub fn audit_multi_arch_pose_bus_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "pose_bus",
        KERNEL_POSE_BUS_CU,
        &[
            "abras_pose_bus_store",
            "abras_pose_bus_mac",
            "abras_pose_bus_decode",
        ],
        false,
    )
}

/// Compile and audit the batched PAE decomposition kernel (`upmix_pae.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// `abras_upmix_pae_bins` is scalar `f64`: zero `fma.rn` PTX, zero contracted
/// FMA/MAD in SASS under the `ieee_div_sqrt` policy (the only DFMA is ptxas'
/// correctly-rounded `div.rn.f64` / `sqrt.rn.f64` expansion), the body present,
/// and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_upmix_pae_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "upmix_pae",
        KERNEL_UPMIX_PAE_CU,
        &["abras_upmix_pae_bins"],
        true,
    )
}

/// Compile and audit the MagLS diffuse-power kernel (`magls_diffuse.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// `abras_magls_diffuse_powers` is scalar `f64`: zero `fma.rn` PTX, zero
/// contracted FMA/MAD in SASS under the `ieee_div_sqrt` policy (the only DFMA is
/// the correctly-rounded `div.rn.f64` expansion), the body present, and no
/// Tensor Core opcodes on any target.
pub fn audit_multi_arch_magls_diffuse_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "magls_diffuse",
        KERNEL_MAGLS_DIFFUSE_CU,
        &["abras_magls_diffuse_powers"],
        true,
    )
}

/// Compile and audit the order-7 HOA rotation kernel (`hoa_rotate.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// `abras_hoa_rotate_hop` uses only ordered `__dmul_rn`/`__dadd_rn` (no division
/// or square root): zero `fma.rn` PTX, zero contracted FMA/MAD in SASS, the body
/// present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_hoa_rotate_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "hoa_rotate",
        KERNEL_HOA_ROTATE_CU,
        &["abras_hoa_rotate_hop"],
        false,
    )
}

/// Compile and audit the order-7 HOA bed-decode kernel (`hoa_bed_decode.cu`)
/// across every architecture the installed `nvcc` accepts.
///
/// `abras_hoa_bed_decode` uses only ordered `__dmul_rn`/`__dadd_rn` (no division
/// or square root): zero `fma.rn` PTX, zero contracted FMA/MAD in SASS, the body
/// present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_hoa_bed_decode_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "hoa_bed_decode",
        KERNEL_HOA_BED_DECODE_CU,
        &["abras_hoa_bed_decode"],
        false,
    )
}

/// Compile and audit the true-peak detector (`mastering_tp.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// Both kernels are scalar `f64`: zero `fma.rn` PTX, zero contracted FMA/MAD in
/// SASS under the `ieee_div_sqrt` policy (the only DFMA is the correctly-rounded
/// `div.rn.f64` expansion of the parabolic vertex), both bodies present, and no
/// Tensor Core opcodes on any target.
pub fn audit_multi_arch_mastering_tp_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "mastering_tp",
        KERNEL_MASTERING_TP_CU,
        &[
            "abras_mastering_tp_interp_f64",
            "abras_mastering_tp_peaks_f64",
        ],
        true,
    )
}

/// Compile and audit the loudness K-weighting kernels (`mastering_loudness.cu`)
/// across every architecture the installed `nvcc` accepts.
///
/// Both kernels are scalar `f64`: zero `fma.rn` PTX, zero contracted FMA/MAD in
/// SASS under the `ieee_div_sqrt` policy (the only DFMA is the correctly-rounded
/// `div.rn.f64` of the hop mean), both bodies present, no Tensor Core opcodes.
pub fn audit_multi_arch_mastering_loudness_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "mastering_loudness",
        KERNEL_MASTERING_LOUDNESS_CU,
        &[
            "abras_mastering_loudness_kweight_f64",
            "abras_mastering_loudness_hop_powers_f64",
        ],
        true,
    )
}

/// Compile and audit the transparent limiter (`mastering_limiter.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// `abras_mastering_limiter_process_f64` is scalar `f64`: zero `fma.rn` PTX,
/// zero contracted FMA/MAD in SASS under the `ieee_div_sqrt` policy (the only
/// DFMA is the correctly-rounded `div.rn.f64`/`sqrt.rn.f64` expansion), the body
/// present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_mastering_limiter_sass() -> Result<MultiArchSassAudit, String> {
    audit_multi_arch_scalar_module(
        "mastering_limiter",
        KERNEL_MASTERING_LIMITER_CU,
        &["abras_mastering_limiter_process_f64"],
        true,
    )
}

/// Sabotage negative control (AGENTS.md Sabotage Rule): compiles a contractible double-precision
/// multiply-add kernel with `nvcc --fmad=true` and verifies that BOTH auditors catch it.
pub fn verify_sass_auditor_catches_fmad_sabotage(
    preferred_arch: Option<&str>,
) -> Result<usize, String> {
    let arch = pick_supported_nvcc_arch(preferred_arch)?;
    let sabotage_src = r#"
extern "C" __global__ void abras_fma_sabotage_probe(
    const double* __restrict__ a,
    const double* __restrict__ b,
    const double* __restrict__ c,
    double* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * b[i] + c[i];
    }
}
"#;
    let ptx = compile_cu_to_ptx("sabotage_fma_ptx", sabotage_src, &arch, true)?;
    if audit_ptx_zero_fma(&ptx).is_ok() {
        return Err(format!(
            "SABOTAGE FAILED: nvcc --fmad=true ({arch}) produced PTX without `fma.rn`, \
             but the PTX auditor missed the contraction!"
        ));
    }
    let sass = compile_and_dump_sass("sabotage_fma", sabotage_src, &arch, true)?;
    match audit_sass_zero_fma(&sass) {
        Ok(n) => Err(format!(
            "SABOTAGE FAILED: nvcc --fmad=true ({arch}) produced {n} SASS instructions, but auditor missed DFMA!"
        )),
        Err(offenders) => Ok(offenders.len()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `true` only for an explicit affirmative: exactly `"1"` or `"true"`. Sabotage
    /// legs are diagnostic switches, so a gate or profiling matrix that exports every
    /// flag as `0`, `false`, or another value cannot perturb a green run. Pure over
    /// the value so the semantics are testable without mutating the shared process
    /// environment. `ABRAS_REQUIRE_CUDA_TESTS` keeps its historical lax semantics
    /// (any non-empty, non-`0` value demands the tests).
    fn sabotage_flag_value(value: Option<&str>) -> bool {
        matches!(value, Some("1") | Some("true"))
    }

    fn sabotage_flag(name: &str) -> bool {
        sabotage_flag_value(std::env::var(name).ok().as_deref())
    }

    /// Sabotage leg: restore the lax non-empty/non-`0` rule and the `false`/`stale`
    /// assertions go red, proving a gate matrix that exports `=0`/`=false` cannot
    /// force the unavailable path.
    #[test]
    fn sabotage_flag_semantics_require_an_explicit_affirmative() {
        assert!(!sabotage_flag_value(None));
        assert!(!sabotage_flag_value(Some("")));
        assert!(!sabotage_flag_value(Some("0")));
        assert!(!sabotage_flag_value(Some("false")));
        assert!(!sabotage_flag_value(Some("stale")));
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
    }

    /// `ABRAS_CUDA_ARCH` (test/verification only) selects the PTX target `init` compiles;
    /// it is accepted only when the live device can run that image (`validate_arch_for_device`).
    /// Do not use it to benchmark a foreign architecture for adoption decisions: JIT'd
    /// foreign PTX may verify correctness, but only native `sm_120a` timings may set tuning
    /// constants.
    ///
    /// Test-only require-all policy for the nvcc/cuobjdump toolchain gates. The toolchain
    /// is a build tool, not a device, but a gate run that sets `ABRAS_REQUIRE_CUDA_TESTS`
    /// demands these SASS audits too: an absent toolchain is then a hard failure instead of
    /// a skip. `ABRAS_SABOTAGE_NVCC_UNAVAILABLE=1` forces the unavailable path so the red
    /// leg is provable on a host that has the toolkit.
    fn nvcc_toolchain_or_skip(test_name: &str) -> bool {
        let flag = |name: &str| {
            std::env::var(name)
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false)
        };
        let forced = sabotage_flag("ABRAS_SABOTAGE_NVCC_UNAVAILABLE");
        if !forced && nvcc_toolchain_available() {
            return true;
        }
        let reason = if forced {
            "forced unavailable by ABRAS_SABOTAGE_NVCC_UNAVAILABLE".to_string()
        } else {
            "no nvcc/cuobjdump toolchain on PATH".to_string()
        };
        if flag("ABRAS_REQUIRE_CUDA_TESTS") {
            panic!(
                "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA toolchain test `{test_name}` cannot \
                 run: {reason}. Install the CUDA toolkit (nvcc and cuobjdump), or unset \
                 ABRAS_REQUIRE_CUDA_TESTS to allow an explicit skip"
            );
        }
        eprintln!(
            "warning: skipping CUDA toolchain test `{test_name}`: {reason}; set \
             ABRAS_REQUIRE_CUDA_TESTS=1 to make this a hard failure"
        );
        false
    }

    #[test]
    fn all_cuda_kernels_pass_real_nvcc_fmad_false_and_sabotage_catches_dfma() {
        if !nvcc_toolchain_or_skip(
            "all_cuda_kernels_pass_real_nvcc_fmad_false_and_sabotage_catches_dfma",
        ) {
            let clean = "/*0010*/ DMUL R4, R2, R6;\n/*0020*/ DADD R8, R4, R10;\n";
            assert_eq!(audit_sass_zero_fma(clean).expect("clean SASS"), 2);
            let dirty = "/*0010*/ DFMA R8, R2, R6, R10;\n";
            assert!(audit_sass_zero_fma(dirty).is_err());
            assert!(audit_sass_zero_fma_policy(dirty, true).is_ok());
            assert!(audit_sass_zero_fma_policy("/*0010*/ FFMA R8, R2, R6, R10;\n", true).is_err());
            let clean_ptx = "mul.rn.f64 %rd1, %rd2, %rd3;\nadd.rn.f64 %rd4, %rd1, %rd5;\n";
            assert_eq!(audit_ptx_zero_fma(clean_ptx).expect("clean PTX"), 2);
            let dirty_ptx = "fma.rn.f64 %rd1, %rd2, %rd3, %rd4;\n";
            assert!(audit_ptx_zero_fma(dirty_ptx).is_err());
            let predicated = "@%p1 fma.rn.f64 %rd1, %rd2, %rd3, %rd4;\n";
            assert!(audit_ptx_zero_fma(predicated).is_err());
            return;
        }
        let audits = audit_all_cuda_kernels_sass(None).expect(
            "every CUDA kernel must compile with --fmad=false, emit 0 fma.rn PTX and 0 \
             contracted SASS FMA",
        );
        assert_eq!(audits.len(), ALL_CUDA_KERNELS.len());
        for a in audits {
            assert!(
                a.sass_instructions > 5,
                "kernel {} produced suspiciously few SASS instructions: {}",
                a.name,
                a.sass_instructions
            );
        }
        let caught = verify_sass_auditor_catches_fmad_sabotage(None)
            .expect("Sabotage check: nvcc --fmad=true MUST trigger DFMA detection");
        assert!(caught >= 1);
    }

    /// Every requested target is either audited or named as skipped. The silent-skip
    /// regression leaves the sum short, which is exactly what this guards.
    fn assert_complete_coverage(audit: &MultiArchSassAudit, what: &str) {
        let audited = audit.audited_arches();
        let skipped = audit.skipped_arches();
        for skip in &skipped {
            assert!(
                !audited.contains(&skip.arch.as_str()),
                "{what}: {} appears both audited and skipped",
                skip.arch
            );
        }
        assert_eq!(
            audited.len() + skipped.len(),
            MULTI_ARCH_TARGETS.len(),
            "{what}: {} audited + {} skipped != {} requested targets; audited={audited:?}, \
             skipped={:?}",
            audited.len(),
            skipped.len(),
            MULTI_ARCH_TARGETS.len(),
            skipped.iter().map(|s| s.arch.as_str()).collect::<Vec<_>>()
        );
    }

    /// A rejected target must be recorded by name, not dropped.
    /// Sabotage leg: `ABRAS_SABOTAGE_AUDIT_SKIP=1` ablates `record_skipped`, the
    /// skipped target vanishes, and the coverage-partition assertion fails.
    #[test]
    fn skipped_targets_are_recorded_by_name() {
        let mut audit = MultiArchSassAudit::default();
        for arch in MULTI_ARCH_TARGETS {
            if arch == "sm_75" {
                record_skipped(
                    &mut audit,
                    arch,
                    "nvcc fatal: Unsupported gpu architecture 'compute_75'".to_string(),
                );
            } else {
                audit.reports.push(KernelSassAudit {
                    name: "fixture".to_string(),
                    arch: arch.to_string(),
                    sass_instructions: 1,
                    mma_opcodes: Vec::new(),
                });
            }
        }
        assert_eq!(audit.skipped_arches().len(), 1);
        assert_complete_coverage(&audit, "fixture");
    }

    /// The coverage line must name every rejected target and its reason.
    /// Sabotage leg: `ABRAS_SABOTAGE_AUDIT_COVERAGE=1` makes `coverage_summary` claim
    /// full coverage and the `SKIPPED` assertions fail.
    #[test]
    fn coverage_summary_names_skipped_targets() {
        let audit = MultiArchSassAudit {
            reports: vec![KernelSassAudit {
                name: "fixture".to_string(),
                arch: "sm_120a".to_string(),
                sass_instructions: 7,
                mma_opcodes: Vec::new(),
            }],
            skipped: vec![SkippedArch {
                arch: "sm_75".to_string(),
                reason: "nvcc fatal: Unsupported gpu architecture 'compute_75'".to_string(),
            }],
        };
        let summary = audit.coverage_summary();
        assert!(
            summary.contains("audited 1 target(s): sm_120a"),
            "{summary}"
        );
        assert!(summary.contains("SKIPPED 1 target(s): sm_75"), "{summary}");
        assert!(
            summary.contains("Unsupported gpu architecture"),
            "{summary}"
        );
    }

    #[test]
    fn multi_arch_ozaki2_sass_emits_expected_tensor_core_opcodes_and_zero_fma() {
        if !nvcc_toolchain_or_skip(
            "multi_arch_ozaki2_sass_emits_expected_tensor_core_opcodes_and_zero_fma",
        ) {
            return;
        }
        let audit = audit_multi_arch_ozaki2_sass_detailed()
            .expect("multi-arch Ozaki-II SASS audit across sm_120a..sm_75");
        assert_complete_coverage(&audit, "ozaki2_blackwell_mma");
        let audits = &audit.reports;
        assert!(
            audits.len() >= 4,
            "expected at least 4 compiled architectures, got {}",
            audits.len()
        );
        for a in audits {
            assert!(
                !a.mma_opcodes.is_empty(),
                "arch {} must emit live hardware Tensor Core MMA opcodes",
                a.arch
            );
        }
    }

    /// The compatibility wrapper must not go back to dropping the skip list: a target
    /// the installed `nvcc` rejects has to stay nameable, with the compiler's own
    /// reason, through the wrapper a legacy caller uses.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_AUDIT_SKIP=1` ablates `record_skipped`, the
    /// rejected target vanishes from the wrapper's result, and the completeness
    /// assertion goes red.
    #[test]
    fn compat_ozaki2_wrapper_preserves_skipped_targets_and_reasons() {
        if !nvcc_toolchain_or_skip("compat_ozaki2_wrapper_preserves_skipped_targets_and_reasons") {
            return;
        }
        let audit = audit_multi_arch_ozaki2_sass()
            .expect("compat multi-arch Ozaki-II SASS audit across sm_120a..sm_75");
        assert_complete_coverage(&audit, "ozaki2 compat wrapper");
        assert!(!audit.reports.is_empty());
        let summary = audit.coverage_summary();
        for skip in audit.skipped_arches() {
            assert!(
                skip.reason.contains("Unsupported gpu architecture"),
                "{}: skip reason must carry the compiler's own rejection, got {:?}",
                skip.arch,
                skip.reason
            );
            assert!(
                summary.contains(&skip.arch),
                "coverage summary must name the skipped target {}: {summary}",
                skip.arch
            );
        }
    }

    #[test]
    fn multi_arch_optimal_q_sass_emits_int8_opcodes_and_zero_fma() {
        if !nvcc_toolchain_or_skip("multi_arch_optimal_q_sass_emits_int8_opcodes_and_zero_fma") {
            return;
        }
        let audit = audit_multi_arch_optimal_q_sass()
            .expect("multi-arch optimal-Q INT8 SASS audit across sm_120a..sm_75");
        assert_complete_coverage(&audit, "ozaki2_optimal_q");
        let audits = &audit.reports;
        assert!(
            audits.len() >= 4,
            "expected at least 4 compiled architectures, got {}",
            audits.len()
        );
        for a in audits {
            assert!(
                !a.mma_opcodes.is_empty(),
                "arch {} must emit a live integer dot-product opcode",
                a.arch
            );
        }
        for arch in ["sm_120a", "sm_89"] {
            if let Some(a) = audits.iter().find(|a| a.arch == arch) {
                assert!(
                    a.mma_opcodes.iter().any(|op| op.starts_with("QMMA")),
                    "{arch} must emit the FP8 E4M3 QMMA path, got {:?}",
                    a.mma_opcodes
                );
            }
        }
        if let Some(a) = audits.iter().find(|a| a.arch == "sm_120a") {
            assert!(
                a.mma_opcodes.iter().any(|op| op.starts_with("OMMA")),
                "sm_120a must emit the FP4 E2M1 OMMA.SF path, got {:?}",
                a.mma_opcodes
            );
        }
        if let Some(a) = audits.iter().find(|a| a.arch == "sm_90") {
            assert!(
                a.mma_opcodes.iter().any(|op| op.starts_with("HMMA")),
                "sm_90 must lower the FP8 kernel to FP16 HMMA, got {:?}",
                a.mma_opcodes
            );
        }
    }

    #[test]
    fn multi_arch_nupola_mac_sass_is_zero_fma_and_present_on_every_target() {
        if !nvcc_toolchain_or_skip(
            "multi_arch_nupola_mac_sass_is_zero_fma_and_present_on_every_target",
        ) {
            return;
        }
        let audit = audit_multi_arch_nupola_mac_sass()
            .expect("multi-arch NUPOLA spectral MAC SASS audit across sm_120a..sm_75");
        assert_complete_coverage(&audit, "nupola_mac");
        let audits = &audit.reports;
        assert!(
            audits.len() >= 4,
            "expected at least 4 compiled architectures, got {}",
            audits.len()
        );
        for a in audits {
            assert!(
                a.sass_instructions > 5,
                "nupola_mac {} produced suspiciously few SASS instructions: {}",
                a.arch,
                a.sass_instructions
            );
            assert!(
                a.mma_opcodes.is_empty(),
                "nupola_mac {} must be scalar (no Tensor Core opcodes), got {:?}",
                a.arch,
                a.mma_opcodes
            );
        }
        let arches: Vec<&str> = audits.iter().map(|a| a.arch.as_str()).collect();
        // The oldest target this toolkit accepts is sm_75.
        for want in ["sm_120a", "sm_75"] {
            assert!(
                arches.contains(&want),
                "nupola_mac audit missing {want}: {arches:?}"
            );
        }
    }

    #[test]
    fn multi_arch_room_tail_sass_is_zero_fma_and_present_on_every_target() {
        if !nvcc_toolchain_or_skip(
            "multi_arch_room_tail_sass_is_zero_fma_and_present_on_every_target",
        ) {
            return;
        }
        let audit = audit_multi_arch_room_tail_sass()
            .expect("multi-arch room-tail SASS audit across sm_120a..sm_75");
        assert_complete_coverage(&audit, "room_tail");
        let audits = &audit.reports;
        for name in ["fdn_tail", "velvet_noise"] {
            let rows: Vec<&KernelSassAudit> = audits.iter().filter(|a| a.name == name).collect();
            assert!(
                rows.len() >= 4,
                "{name}: expected at least 4 compiled architectures, got {}",
                rows.len()
            );
            let arches: Vec<&str> = rows.iter().map(|a| a.arch.as_str()).collect();
            for want in ["sm_120a", "sm_75"] {
                assert!(
                    arches.contains(&want),
                    "{name} audit missing {want}: {arches:?}"
                );
            }
            for a in rows {
                assert!(
                    a.sass_instructions > 5,
                    "{name} {} produced suspiciously few SASS instructions: {}",
                    a.arch,
                    a.sass_instructions
                );
                assert!(
                    a.mma_opcodes.is_empty(),
                    "{name} {} must be scalar, got {:?}",
                    a.arch,
                    a.mma_opcodes
                );
            }
        }
    }

    #[test]
    fn multi_arch_fdn_bins_sass_is_zero_fma_and_present_on_every_target() {
        if !nvcc_toolchain_or_skip(
            "multi_arch_fdn_bins_sass_is_zero_fma_and_present_on_every_target",
        ) {
            return;
        }
        let audit = audit_multi_arch_fdn_bins_sass()
            .expect("multi-arch FDN response SASS audit across sm_120a..sm_75");
        assert_complete_coverage(&audit, "fdn_bins");
        let audits = &audit.reports;
        assert!(
            audits.len() >= 4,
            "expected at least 4 compiled architectures, got {}",
            audits.len()
        );
        for a in audits {
            assert_eq!(a.name, "fdn_bins");
            assert!(
                a.sass_instructions > 20,
                "arch {} FDN kernel produced suspiciously few SASS instructions: {}",
                a.arch,
                a.sass_instructions
            );
            assert!(
                a.mma_opcodes.is_empty(),
                "arch {} FDN kernel unexpectedly emitted MMA opcodes {:?}",
                a.arch,
                a.mma_opcodes
            );
        }
    }

    /// One multi-arch SASS audit entry point; the scalar-module matrix stores eleven of
    /// them side by side, so the signature is named once.
    type MultiArchAuditFn = fn() -> Result<MultiArchSassAudit, String>;

    /// Gap-2 matrix closure: the sixteen modules that previously had only single-arch
    /// evidence are audited on every target this toolkit accepts. The scalar contract is
    /// stronger than "no FMA": none of these modules may emit a Tensor Core opcode on
    /// any target.
    ///
    /// Sabotage legs: `ABRAS_SABOTAGE_AUDIT_SKIP=1` drops a rejected target and
    /// `assert_complete_coverage` fails; `ABRAS_SABOTAGE_AUDIT_COVERAGE=1` drops the
    /// `SKIPPED` clause from `coverage_summary` and the accounted-skip assertions fail.
    #[test]
    fn multi_arch_scalar_modules_are_zero_fma_and_present_on_every_target() {
        if !nvcc_toolchain_or_skip(
            "multi_arch_scalar_modules_are_zero_fma_and_present_on_every_target",
        ) {
            return;
        }
        let auditors: [(&str, MultiArchAuditFn); 16] = [
            ("fdtd_3d", audit_multi_arch_fdtd_3d_sass),
            ("fdtd_rlc", audit_multi_arch_fdtd_rlc_sass),
            ("raytrace_hoa", audit_multi_arch_raytrace_hoa_sass),
            ("stockham_fft_f64", audit_multi_arch_stockham_fft_f64_sass),
            ("fft_dit_f64", audit_multi_arch_fft_dit_f64_sass),
            ("goldilocks_ntt", audit_multi_arch_goldilocks_ntt_sass),
            ("bem_matvec", audit_multi_arch_bem_matvec_sass),
            ("bem_aca", audit_multi_arch_bem_aca_sass),
            ("pose_bus", audit_multi_arch_pose_bus_sass),
            ("upmix_pae", audit_multi_arch_upmix_pae_sass),
            ("magls_diffuse", audit_multi_arch_magls_diffuse_sass),
            ("hoa_rotate", audit_multi_arch_hoa_rotate_sass),
            ("hoa_bed_decode", audit_multi_arch_hoa_bed_decode_sass),
            ("mastering_tp", audit_multi_arch_mastering_tp_sass),
            (
                "mastering_loudness",
                audit_multi_arch_mastering_loudness_sass,
            ),
            ("mastering_limiter", audit_multi_arch_mastering_limiter_sass),
        ];
        for (name, audit_fn) in auditors {
            let audit = audit_fn().unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_complete_coverage(&audit, name);
            let audits = &audit.reports;
            assert!(
                audits.len() >= 4,
                "{name}: expected at least 4 compiled architectures, got {}",
                audits.len()
            );
            for a in audits {
                assert_eq!(a.name, name);
                assert!(
                    a.sass_instructions > 5,
                    "{name} {} produced suspiciously few SASS instructions: {}",
                    a.arch,
                    a.sass_instructions
                );
                assert!(
                    a.mma_opcodes.is_empty(),
                    "{name} {} is scalar but emitted {:?}",
                    a.arch,
                    a.mma_opcodes
                );
            }
            let arches: Vec<&str> = audits.iter().map(|a| a.arch.as_str()).collect();
            for want in ["sm_120a", "sm_75"] {
                assert!(
                    arches.contains(&want),
                    "{name} audit missing {want}: {arches:?}"
                );
            }
            // The coverage line must account for every rejected target by name; this is
            // the accounting `ABRAS_SABOTAGE_AUDIT_SKIP` / `_COVERAGE` ablate.
            let summary = audit.coverage_summary();
            let audited = audit.audited_arches();
            assert!(
                summary.starts_with(&format!("audited {} target(s): ", audited.len())),
                "{name}: {summary}"
            );
            let skipped = audit.skipped_arches();
            if skipped.is_empty() {
                assert!(
                    summary.contains("every requested target was audited"),
                    "{name}: {summary}"
                );
            } else {
                assert!(
                    summary.contains(&format!("SKIPPED {} target(s)", skipped.len())),
                    "{name}: summary must account for {} skipped target(s): {summary}",
                    skipped.len()
                );
                for skip in skipped {
                    assert!(
                        summary.contains(skip.arch.as_str()),
                        "{name}: summary must name skipped target {}: {summary}",
                        skip.arch
                    );
                }
            }
        }
    }

    /// Measured stage × kernel × arch SASS coverage matrix (spec Part B0; lane c2).
    /// Every production module is compiled with `nvcc --fmad=false` for each target in
    /// [`MULTI_ARCH_TARGETS`], SASS-audited, and rendered as one row per module × target.
    /// On a toolkit that accepts the whole list this is 22 × 9 = 198 rows and zero skips;
    /// a rejected target is named in the skip list and fails this gate.
    ///
    /// Long by design; run explicitly:
    /// `ABRAS_REQUIRE_CUDA_TESTS=1 cargo test --release -p abras-cuda --lib \
    ///  cuda_stage_kernel_arch_sass_matrix -- --ignored --nocapture`
    #[test]
    #[ignore = "stage x kernel x arch SASS matrix: recompiles every kernel per target (minutes)"]
    fn cuda_stage_kernel_arch_sass_matrix() {
        if !nvcc_toolchain_or_skip("cuda_stage_kernel_arch_sass_matrix") {
            return;
        }
        let scalar: [(&str, MultiArchAuditFn); 16] = [
            ("fdtd_3d", audit_multi_arch_fdtd_3d_sass),
            ("fdtd_rlc", audit_multi_arch_fdtd_rlc_sass),
            ("raytrace_hoa", audit_multi_arch_raytrace_hoa_sass),
            ("stockham_fft_f64", audit_multi_arch_stockham_fft_f64_sass),
            ("fft_dit_f64", audit_multi_arch_fft_dit_f64_sass),
            ("goldilocks_ntt", audit_multi_arch_goldilocks_ntt_sass),
            ("bem_matvec", audit_multi_arch_bem_matvec_sass),
            ("bem_aca", audit_multi_arch_bem_aca_sass),
            ("pose_bus", audit_multi_arch_pose_bus_sass),
            ("upmix_pae", audit_multi_arch_upmix_pae_sass),
            ("magls_diffuse", audit_multi_arch_magls_diffuse_sass),
            ("hoa_rotate", audit_multi_arch_hoa_rotate_sass),
            ("hoa_bed_decode", audit_multi_arch_hoa_bed_decode_sass),
            ("mastering_tp", audit_multi_arch_mastering_tp_sass),
            (
                "mastering_loudness",
                audit_multi_arch_mastering_loudness_sass,
            ),
            ("mastering_limiter", audit_multi_arch_mastering_limiter_sass),
        ];
        let mut audits: Vec<MultiArchSassAudit> = Vec::with_capacity(22);
        for (name, audit_fn) in scalar {
            audits.push(audit_fn().unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        for (name, result) in [
            (
                "ozaki2_blackwell_mma",
                audit_multi_arch_ozaki2_sass_detailed(),
            ),
            ("ozaki2_optimal_q", audit_multi_arch_optimal_q_sass()),
            ("fdn_bins", audit_multi_arch_fdn_bins_sass()),
            ("nupola_mac", audit_multi_arch_nupola_mac_sass()),
            ("room_tail", audit_multi_arch_room_tail_sass()),
        ] {
            audits.push(result.unwrap_or_else(|e| panic!("{name}: {e}")));
        }

        let mut rows: Vec<(String, String, usize, String)> = Vec::new();
        for audit in &audits {
            for report in &audit.reports {
                rows.push((
                    report.name.clone(),
                    report.arch.clone(),
                    report.sass_instructions,
                    report.mma_opcodes.join("/"),
                ));
            }
        }
        rows.sort();
        eprintln!("MATRIX module,arch,sass_instrs,mma_opcodes");
        for (module, arch, instrs, opcodes) in &rows {
            eprintln!("MATRIX {module},{arch},{instrs},{opcodes}");
        }

        let mut modules: Vec<&str> = Vec::new();
        for (module, ..) in &rows {
            if !modules.contains(&module.as_str()) {
                modules.push(module.as_str());
            }
        }
        for module in &modules {
            let arches: Vec<&str> = rows
                .iter()
                .filter(|row| row.0 == *module)
                .map(|row| row.1.as_str())
                .collect();
            assert_eq!(
                arches.len(),
                MULTI_ARCH_TARGETS.len(),
                "{module}: {} measured target(s) {arches:?}",
                arches.len()
            );
            for target in MULTI_ARCH_TARGETS {
                assert!(
                    arches.contains(&target),
                    "{module}: missing measured target {target} (got {arches:?})"
                );
            }
        }
        let skipped: Vec<String> = audits
            .iter()
            .flat_map(|audit| audit.skipped_arches().into_iter().map(|s| s.arch.clone()))
            .collect();
        assert!(
            skipped.is_empty(),
            "SKIPPED target(s) on this host: {skipped:?}"
        );
        assert_eq!(
            modules.len(),
            ALL_CUDA_KERNELS.len(),
            "matrix modules {modules:?} != {} production kernels",
            ALL_CUDA_KERNELS.len()
        );
        assert_eq!(rows.len(), modules.len() * MULTI_ARCH_TARGETS.len());
        eprintln!(
            "MATRIX summary: {} module(s) x {} target(s) = {} audited row(s), 0 skipped",
            modules.len(),
            MULTI_ARCH_TARGETS.len(),
            rows.len()
        );
    }

    #[test]
    fn arch_precision_resolution_matches_hardware_capabilities() {
        // Desktop Blackwell sm_120a: Auto -> INT8 IMMA (2x faster 1-limb vs 2-limb NVFP4), manual NVFP4 honored
        assert_eq!(
            CudaTensorPrecision::Auto.resolve_for_arch(12, 0, "sm_120a"),
            CudaTensorPrecision::Int8
        );
        assert_eq!(
            CudaTensorPrecision::Nvfp4E2m1.resolve_for_arch(12, 0, "sm_120a"),
            CudaTensorPrecision::Nvfp4E2m1
        );
        // Blackwell Ultra sm_103a (B300): no sm_120a-style OMMA FP4 body exists, so Auto is
        // INT8 and an explicit NVFP4 request downgrades to FP8 instead of an empty kernel.
        assert_eq!(
            CudaTensorPrecision::Auto.resolve_for_arch(10, 3, "sm_103a"),
            CudaTensorPrecision::Int8
        );
        assert_eq!(
            CudaTensorPrecision::Nvfp4E2m1.resolve_for_arch(10, 3, "sm_103a"),
            CudaTensorPrecision::Fp8E4m3
        );
        // Plain sm_120 (without 'a'): NVFP4 MMA requires sm_120a, gracefully falls back to FP8
        assert_eq!(
            CudaTensorPrecision::Nvfp4E2m1.resolve_for_arch(12, 0, "sm_120"),
            CudaTensorPrecision::Fp8E4m3
        );
        // Hopper & Ada: Auto -> INT8 IMMA (8x faster than 2-limb FP8-FP32 on Ada), manual FP8 honored
        assert_eq!(
            CudaTensorPrecision::Auto.resolve_for_arch(9, 0, "sm_90"),
            CudaTensorPrecision::Int8
        );
        assert_eq!(
            CudaTensorPrecision::Auto.resolve_for_arch(8, 9, "sm_89"),
            CudaTensorPrecision::Int8
        );
        assert_eq!(
            CudaTensorPrecision::Nvfp4E2m1.resolve_for_arch(8, 9, "sm_89"),
            CudaTensorPrecision::Fp8E4m3
        );
        // Ampere & Turing: Auto -> INT8, manual NVFP4/FP8 downgrade to INT8, FP16 preserved
        assert_eq!(
            CudaTensorPrecision::Auto.resolve_for_arch(8, 6, "sm_86"),
            CudaTensorPrecision::Int8
        );
        assert_eq!(
            CudaTensorPrecision::Fp8E4m3.resolve_for_arch(7, 5, "sm_75"),
            CudaTensorPrecision::Int8
        );
        assert_eq!(
            CudaTensorPrecision::Fp16.resolve_for_arch(7, 5, "sm_75"),
            CudaTensorPrecision::Fp16
        );
        // A legal lower baseline target (`ABRAS_CUDA_ARCH=sm_75` on an sm_89 card) compiles
        // the FP8/FP16 bodies out: `__CUDA_ARCH__` is the target, not the device. Resolving
        // on the device CC alone would select an empty kernel that silently computes zeros.
        // Sabotage leg: ABRAS_SABOTAGE_ARCH_RESOLUTION=1 restores the device-only decision
        // and these two assertions go red.
        assert_eq!(
            CudaTensorPrecision::Fp8E4m3.resolve_for_arch(8, 9, "sm_75"),
            CudaTensorPrecision::Int8,
            "an sm_75 image has no FP8 QMMA body even on an sm_89 device"
        );
        // A compiled target that does reach the guard keeps the path on a newer device.
        assert_eq!(
            CudaTensorPrecision::Fp8E4m3.resolve_for_arch(12, 0, "sm_89"),
            CudaTensorPrecision::Fp8E4m3,
            "an sm_89 image carries the FP8 body and JITs forward to sm_120"
        );
    }

    /// FDTD entry points derive the voxel count with `nx * ny * nz` and hand it to
    /// `int`-indexed kernels. A zero dimension made an empty field look valid, and a
    /// wrapped product could pass the buffer-length checks while the kernel indexes a
    /// different grid. Sabotage leg: `ABRAS_SABOTAGE_FDTD_GEOMETRY=1` restores the
    /// unchecked product and every `is_err()` below goes red.
    #[test]
    fn fdtd_geometry_rejects_zero_dims_and_i32_overflow() {
        assert_eq!(fdtd_grid_voxels(8, 8, 4).expect("valid grid"), 256);
        assert!(
            fdtd_grid_voxels(0, 8, 4).is_err(),
            "zero nx must be rejected"
        );
        assert!(
            fdtd_grid_voxels(8, 0, 4).is_err(),
            "zero ny must be rejected"
        );
        assert!(
            fdtd_grid_voxels(8, 8, 0).is_err(),
            "zero nz must be rejected"
        );
        assert!(
            fdtd_grid_voxels(1 << 20, 1 << 11, 1).is_err(),
            "2^31 voxels exceed the kernels' i32 ids"
        );
        assert!(
            fdtd_grid_voxels(usize::MAX / 2, 3, 1).is_err(),
            "a product that overflows usize must not wrap into a small valid grid"
        );
        assert_eq!(fdtd_output_len(4, 2).expect("valid output"), 8);
        assert_eq!(
            fdtd_output_len(4, 0).expect("empty receiver list"),
            1,
            "zero receivers still allocate one slot"
        );
        assert!(
            fdtd_output_len(usize::MAX, 2).is_err(),
            "step count above i32 must be rejected"
        );
        assert!(
            fdtd_output_len(4, usize::MAX).is_err(),
            "receiver count above i32 must be rejected"
        );
    }

    /// The ray-trace kernel writes `[n_rays * max_bounces]` delays/energies and a
    /// trebled direction array through `int` indices. Sabotage leg:
    /// `ABRAS_SABOTAGE_RAYTRACE_LEN=1` restores the unchecked product and every
    /// `is_err()` case below goes red.
    #[test]
    fn raytrace_output_length_stays_inside_i32_indexing() {
        assert_eq!(raytrace_output_len(64, 16).expect("valid trace"), 1024);
        assert_eq!(raytrace_output_len(0, 16).expect("no rays"), 0);
        assert!(
            raytrace_output_len(i32::MAX as usize, 2).is_err(),
            "a total above the i32 index must be rejected"
        );
        assert!(
            raytrace_output_len(800_000_000, 1).is_err(),
            "the trebled ray_dirs index must fit i32 even when the plain total does"
        );
        assert!(
            raytrace_output_len(usize::MAX / 2, 3).is_err(),
            "a product that overflows usize must not wrap"
        );
    }

    /// The Ozaki-II GEMM entry points size their residue buffers from `m*k` / `k*n`
    /// and hand `m`, `k`, `n` and the padded extents to `int`-indexed kernels.
    /// Sabotage leg: `ABRAS_SABOTAGE_OZAKI_DIMS=1` restores the unchecked products
    /// and every `is_err()` case below goes red.
    #[test]
    fn ozaki2_gemm_dims_reject_i32_overflow_and_wrapped_products() {
        assert_eq!(
            ozaki2_gemm_dims(4, 8, 16, 32, 128).expect("valid GEMM"),
            (32, 128)
        );
        assert!(
            ozaki2_gemm_dims(4, 8, 16, 31, 128).is_err(),
            "a short A operand must be rejected"
        );
        assert!(
            ozaki2_gemm_dims(i32::MAX as usize, 2, 1, (i32::MAX as usize) * 2, 2).is_err(),
            "a dimension above i32 kernel indexing must be rejected"
        );
        assert!(
            ozaki2_gemm_dims(usize::MAX / 2, 3, 1, 0, 3).is_err(),
            "a product that overflows usize must not wrap into a small length"
        );
        assert_eq!(
            packed_word_count(2, 4, 8, "test").expect("valid packed length"),
            64
        );
        assert!(
            packed_word_count(usize::MAX / 4, 4, 8, "test").is_err(),
            "a wrapped packed-buffer product must be rejected"
        );
    }

    /// The multi-launch NTT stage kernel reads `1 << stage` twiddles; a short table is a
    /// device out-of-bounds read. Sabotage leg: `ABRAS_SABOTAGE_NTT_TWIDDLE_LAYOUT=1`.
    #[test]
    fn ntt_twiddle_tables_must_match_each_stage_length() {
        let good: Vec<Vec<u64>> = (0..3).map(|s| vec![7u64; 1usize << s]).collect();
        assert!(validate_ntt_twiddle_layout(&good).is_ok());
        let mut short = good.clone();
        short[1].pop();
        assert!(
            validate_ntt_twiddle_layout(&short).is_err(),
            "a stage table shorter than 1 << stage must be rejected"
        );
        let mut long = good.clone();
        long[0].push(1);
        assert!(
            validate_ntt_twiddle_layout(&long).is_err(),
            "an oversized stage table must be rejected too"
        );
        let too_many_stages: Vec<Vec<u64>> = vec![Vec::new(); usize::BITS as usize + 1];
        assert!(
            validate_ntt_twiddle_layout(&too_many_stages).is_err(),
            "more stages than a shift can express must be an error, not a panic"
        );
        assert!(
            validate_upola_stage_count(&too_many_stages, &too_many_stages, 3).is_err(),
            "the UPOLA stage count must be validated before 1 << stage"
        );
        assert!(validate_upola_stage_count(&good, &good, 3).is_ok());
        // Sabotage leg for the UPOLA helper: ABRAS_SABOTAGE_UPOLA_STAGES=1.
        assert!(
            validate_upola_stage_count(&good, &good[..2], 3).is_err(),
            "an inverse table with fewer stages must be rejected"
        );
    }

    /// A minimal one-element FMM plan that the validator must accept, so the rejection
    /// cases below differ from a valid plan only in the field under test.
    fn minimal_fmm_plan() -> BemFmmPlan {
        BemFmmPlan {
            n: 1,
            node_count: 1,
            max_level: 0,
            diag: vec![1.0],
            src_scale: vec![-1.0],
            src_nx: vec![1.0],
            src_ny: vec![0.0],
            src_nz: vec![0.0],
            src_leaf: vec![0],
            child_start: vec![0, 0],
            children: Vec::new(),
            leaf_start: vec![0, 1],
            leaf_src: vec![0],
            level_offsets: vec![0, 1],
            level_nodes: vec![0],
            fwd_start: vec![0, 0],
            fwd_kind: Vec::new(),
            fwd_index: Vec::new(),
            fwd_a: Vec::new(),
            fwd_b: Vec::new(),
            fwd_dx: Vec::new(),
            fwd_dy: Vec::new(),
            fwd_dz: Vec::new(),
            ..Default::default()
        }
    }

    /// `BemFmmPlan`/`BemAcaPlan` are public with public fields; the kernels walk their
    /// CSR lists and octree ids unchecked. Every malformed plan below would be a device
    /// out-of-bounds read without the validator.
    /// Sabotage leg: `ABRAS_SABOTAGE_BEM_PLAN=1` turns both validators into `Ok(())`.
    #[test]
    fn bem_plan_validation_rejects_out_of_bounds_lists() {
        let plan = minimal_fmm_plan();
        assert!(
            validate_bem_fmm_plan(&plan, false).is_ok(),
            "baseline plan must pass"
        );

        let mut bad = plan.clone();
        bad.src_leaf = vec![-1];
        assert!(
            validate_bem_fmm_plan(&bad, false).is_err(),
            "negative leaf id"
        );

        let mut bad = plan.clone();
        bad.level_offsets = vec![0, 2];
        assert!(
            validate_bem_fmm_plan(&bad, false).is_err(),
            "CSR total mismatch"
        );

        let mut bad = plan.clone();
        bad.children = vec![1];
        bad.child_start = vec![0, 1];
        assert!(
            validate_bem_fmm_plan(&bad, false).is_err(),
            "child id out of range"
        );

        let mut bad = plan.clone();
        bad.fwd_start = vec![0, 1];
        bad.fwd_kind = vec![2];
        bad.fwd_index = vec![0];
        bad.fwd_a = vec![0.0];
        bad.fwd_b = vec![0.0];
        bad.fwd_dx = vec![0.0];
        bad.fwd_dy = vec![0.0];
        bad.fwd_dz = vec![0.0];
        assert!(
            validate_bem_fmm_plan(&bad, false).is_err(),
            "kind must be 0 or 1"
        );

        let mut bad = plan.clone();
        bad.fwd_start = vec![0, 1];
        bad.fwd_kind = vec![0];
        bad.fwd_index = vec![1];
        bad.fwd_a = vec![0.0];
        bad.fwd_b = vec![0.0];
        bad.fwd_dx = vec![0.0];
        bad.fwd_dy = vec![0.0];
        bad.fwd_dz = vec![0.0];
        assert!(
            validate_bem_fmm_plan(&bad, false).is_err(),
            "near-field source id must be < n"
        );

        // Adjoint plans use the same octree but per-source/per-node buckets.
        let mut adj = plan.clone();
        adj.adj_src_start = vec![0, 0];
        adj.adj_node_start = vec![0, 0];
        assert!(
            validate_bem_fmm_plan(&adj, true).is_ok(),
            "empty adjoint lists are valid"
        );
        let mut bad = adj.clone();
        bad.adj_src_start = vec![0, 1];
        assert!(
            validate_bem_fmm_plan(&bad, true).is_err(),
            "adjoint CSR total must match adj_src_i"
        );

        // ACA: one block of rank 1 plus one entry and no near entries.
        let aca = BemAcaPlan {
            n: 1,
            adjoint: false,
            diag: vec![1.0],
            block_count: 1,
            w_rank: vec![1],
            w_factor_off: vec![0],
            w_index_start: vec![0, 1],
            w_index: vec![0],
            w_factor_re: vec![1.0],
            w_factor_im: vec![0.0],
            w_value_off: vec![0],
            w_value_len: 1,
            entry_start: vec![0, 1],
            entry_rank: vec![1],
            entry_factor: vec![0],
            entry_stride: vec![1],
            entry_w: vec![0],
            apply_factor_re: vec![1.0],
            apply_factor_im: vec![0.0],
            near_start: vec![0, 0],
            near_index: Vec::new(),
            near_cr: Vec::new(),
            near_ci: Vec::new(),
        };
        assert!(
            validate_bem_aca_plan(&aca).is_ok(),
            "baseline ACA plan must pass"
        );

        let mut bad = aca.clone();
        bad.w_rank = vec![2];
        assert!(
            validate_bem_aca_plan(&bad).is_err(),
            "rank exceeds the factor array"
        );

        let mut bad = aca.clone();
        bad.w_value_off = vec![1];
        assert!(
            validate_bem_aca_plan(&bad).is_err(),
            "block w offset exceeds w_value_len"
        );

        let mut bad = aca.clone();
        bad.entry_factor = vec![1];
        assert!(
            validate_bem_aca_plan(&bad).is_err(),
            "entry factor offset past the array"
        );

        let mut bad = aca.clone();
        bad.entry_stride = vec![-1];
        assert!(validate_bem_aca_plan(&bad).is_err(), "negative stride");

        let mut bad = aca.clone();
        bad.w_index = vec![1];
        assert!(
            validate_bem_aca_plan(&bad).is_err(),
            "w_index source id out of range"
        );

        let mut bad = aca.clone();
        bad.near_start = vec![0, 1];
        bad.near_index = vec![1];
        bad.near_cr = vec![0.0];
        bad.near_ci = vec![0.0];
        assert!(
            validate_bem_aca_plan(&bad).is_err(),
            "near index out of range"
        );

        // Two rank-1 blocks that both displace their `w` values at offset 0: every
        // length, extent and rank-sum check passes (`w_value_len 2 == 1 + 1`), but
        // both blocks write `w[0]`, so one block's partial sums are silently lost.
        // The per-block ranges must be pairwise disjoint. Red leg:
        // `ABRAS_SABOTAGE_BEM_PLAN_DISJOINT=1` removes only this check, so the
        // failure lands on the assertion below, not on an earlier bounds assert.
        let mut two_block = BemAcaPlan {
            n: 1,
            adjoint: false,
            diag: vec![1.0],
            block_count: 2,
            w_rank: vec![1, 1],
            w_factor_off: vec![0, 1],
            w_index_start: vec![0, 1, 2],
            w_index: vec![0, 0],
            w_factor_re: vec![1.0, 1.0],
            w_factor_im: vec![0.0, 0.0],
            w_value_off: vec![0, 0],
            w_value_len: 2,
            entry_start: vec![0, 1],
            entry_rank: vec![2],
            entry_factor: vec![0],
            entry_stride: vec![1],
            entry_w: vec![0],
            apply_factor_re: vec![1.0, 1.0],
            apply_factor_im: vec![0.0, 0.0],
            near_start: vec![0, 0],
            near_index: Vec::new(),
            near_cr: Vec::new(),
            near_ci: Vec::new(),
        };
        assert!(
            validate_bem_aca_plan(&two_block).is_err(),
            "two blocks sharing w_value_off = 0 must be rejected: the kernel would \
             overwrite one block's partial sums"
        );
        two_block.w_value_off = vec![0, 1];
        assert!(
            validate_bem_aca_plan(&two_block).is_ok(),
            "disjoint block w ranges must pass"
        );
    }

    /// The optimal-Q LUTs are encoder tables; a class value outside the selected
    /// alphabet is silently rounded (or indexes `code_lut` out of bounds), and a channel
    /// with no product contributes an all-zero CRT residue.
    /// Sabotage leg: `ABRAS_SABOTAGE_OZAKI_SCHEDULE=1`.
    #[test]
    fn ozaki_optimal_schedule_rejects_out_of_alphabet_digits() {
        // E4M3 integers: 17 and 19 are not representable, 16/20/32 are.
        assert_eq!(e4m3_code(17), 0, "17 must not encode as 16");
        assert_eq!(e4m3_code(19), 0, "19 must not encode as 18");
        assert_ne!(e4m3_code(20), 0);
        assert_ne!(e4m3_code(32), 0);
        assert_eq!(e2m1_code(5), 0, "5 is not an E2M1 digit");
        assert_ne!(e2m1_code(6), 0);
        assert!(e4m3_exact_int(0) && e4m3_exact_int(-32) && !e4m3_exact_int(33));
        assert!(e2m1_exact_digit(-12) && !e2m1_exact_digit(16));

        // A channel with no GEMM descriptor is rejected at construction.
        let luts = vec![(vec![0i8, 1], vec![0i8, 0])];
        assert!(
            Ozaki2OptimalMpSchedule::new(vec![2], vec![(0, 0)], luts.clone(), Vec::new()).is_err(),
            "a channel with no product descriptors must be rejected"
        );
        // A digit outside [-32, 32] would index code_lut out of bounds.
        let wide = vec![(vec![33i8, 0], vec![0i8, 0])];
        assert!(
            Ozaki2OptimalMpSchedule::new(vec![2], vec![(0, 0)], wide, Vec::new()).is_err(),
            "digit 33 must be rejected at construction"
        );

        // A valid Toom (3-plane) schedule with E2M1-exact digits on every plane.
        let sched = Ozaki2OptimalMpSchedule::new(
            vec![2],
            vec![(0, 0), (0, 1), (0, 2)],
            vec![(vec![6i8, -6], vec![-6i8, 6])],
            vec![(0, 0, 1, 1), (0, 0, 2, 1), (0, 1, 1, 1)],
        )
        .expect("valid schedule");
        assert!(validate_mp_digits(&sched, Ozaki2MpAlphabet::Fp4E2m1).is_ok());
        assert!(validate_mp_digits(&sched, Ozaki2MpAlphabet::Fp8E4m3).is_ok());

        // 8 + 8 = 16 is E4M3-exact but not an E2M1 digit.
        let sched = Ozaki2OptimalMpSchedule::new(
            vec![2],
            vec![(0, 0), (0, 1), (0, 2)],
            vec![(vec![8i8, 0], vec![8i8, 0])],
            vec![(0, 0, 1, 1), (0, 0, 2, 1), (0, 1, 1, 1)],
        )
        .expect("valid schedule");
        assert!(
            validate_mp_digits(&sched, Ozaki2MpAlphabet::Fp4E2m1).is_err(),
            "the Toom sum 16 is outside the E2M1 digit set"
        );
        assert!(validate_mp_digits(&sched, Ozaki2MpAlphabet::Fp8E4m3).is_ok());

        // 17 fits the constructor bound but is not E4M3-exact.
        let sched = Ozaki2OptimalMpSchedule::new(
            vec![2],
            vec![(0, 0), (0, 1)],
            vec![(vec![17i8, 0], vec![0i8, 0])],
            vec![(0, 0, 1, 1)],
        )
        .expect("constructor accepts [-32, 32]");
        assert!(
            validate_mp_digits(&sched, Ozaki2MpAlphabet::Fp8E4m3).is_err(),
            "17 is not exactly representable in E4M3"
        );
    }

    /// A twiddle list longer than `log2(n)` used to panic in `1 << stage` *before* the
    /// stage-count check ran; it must be a clean `Err`.
    /// Sabotage leg: `ABRAS_SABOTAGE_UPOLA_STAGES=1` makes the pre-check return `Ok`, so
    /// construction runs into the shift (panic in debug, wrong-length error in release)
    /// and the `Err` assertion below fails.
    #[test]
    fn upola_state_rejects_excess_twiddle_stages_without_panicking() {
        let Some(rt) =
            cuda_device_or_skip("upola_state_rejects_excess_twiddle_stages_without_panicking")
        else {
            return;
        };
        let n = 8usize;
        let kern = vec![0u64; 2 * n]; // n_parts = 2, slots = 1
        let twiddles = vec![Vec::<u64>::new(); 100];
        let err = rt
            .create_upola_state(n, 1, 2, 1, &kern, &kern, &twiddles, &twiddles)
            .expect_err("100 twiddle stages must be rejected");
        assert!(err.contains("stage count"), "{err}");
    }

    /// Bit-exact CPU simulation of the exact `ozaki2_blackwell_mma.cu` device pipeline:
    /// Stage 1 (frexp + 20-moduli) -> Stage 2 (E2M1 Base-13 nibble packing + UE4M3=2.0 scale) ->
    /// Stage 3 (warp `m16n8k64` fragment addressing) -> Stage 4 (`u128` modular CRT -> `f64`),
    /// plus a Sabotage Rule check proving wrong UE4M3 scale factor fails immediately.
    #[test]
    fn device_nvfp4_base13_warp_fragment_and_u128_crt_bit_simulation_plus_sabotage() {
        const MODULI: [i32; 20] = [
            113, 109, 107, 103, 101, 97, 89, 83, 81, 79, 73, 71, 67, 64, 61, 59, 53, 49, 47, 43,
        ];
        const CRT_INV: [u32; 20] = [
            21, 87, 6, 59, 22, 87, 41, 69, 38, 9, 13, 34, 65, 3, 5, 16, 8, 33, 18, 7,
        ];
        const M_BIG: u128 = (0x13dab74a538b2a1f_u128 << 64) | 0x6377639e4e1aeac0_u128;
        const M_HALF: u128 = M_BIG >> 1;

        fn e2m1_decode(nib: u8) -> f32 {
            const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
            let v = MAG[(nib & 7) as usize];
            if (nib & 8) != 0 { -v } else { v }
        }
        fn e2m1_encode(d: i32) -> u8 {
            // d = 2 * e2m1 in {0, +-1, +-2, +-3, +-4, +-6, +-8}
            let sign = if d < 0 { 8u8 } else { 0u8 };
            let mag = match d.abs() {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                6 => 5,
                8 => 6,
                _ => panic!("not representable in Base-13 E2M1: {d}"),
            };
            sign | mag
        }
        fn base13_encode(r: i32) -> (u8, u8) {
            const REM_TO_D: [i32; 13] = [0, 1, 2, 3, 4, -8, 6, -6, 8, -4, -3, -2, -1];
            let rem = r.rem_euclid(13) as usize;
            let d0 = REM_TO_D[rem];
            let d1 = (r - d0) / 13;
            (e2m1_encode(d0), e2m1_encode(d1))
        }
        fn ue4m3_decode(byte: u8) -> f32 {
            let exp = ((byte >> 3) & 0xF) as i32;
            let man = (byte & 0x7) as f32;
            if exp == 0 {
                (man / 8.0) * 2.0_f32.powi(-6)
            } else {
                (1.0 + man / 8.0) * 2.0_f32.powi(exp - 7)
            }
        }
        fn frexp_exp(x: f64) -> i32 {
            let bits = x.abs().to_bits();
            if bits == 0 {
                return 0;
            }
            ((bits >> 52) as i32) - 1022
        }

        let run_sim = |sf_byte: u8| -> f64 {
            let (m, k, n) = (19usize, 73usize, 11usize);
            let mut a = vec![0.0_f64; m * k];
            let mut b = vec![0.0_f64; k * n];
            for i in 0..m {
                let row_scale = 10.0_f64.powi(((i % 5) as i32) - 2);
                for t in 0..k {
                    a[i * k + t] = row_scale * ((i * 7 + t * 3) as f64 * 0.37).sin();
                }
            }
            for t in 0..k {
                for j in 0..n {
                    let col_scale = 10.0_f64.powi(((j % 4) as i32) - 1);
                    b[t * n + j] = col_scale * ((t * 5 + j * 11) as f64 * 0.29).cos();
                }
            }

            // Stage 1: exponent extraction + 20-moduli symmetric reduction
            let shift = 53i32;
            let mut exp_a = vec![0i32; m];
            let mut exp_b = vec![0i32; n];
            let mut a_sym = vec![0i8; 20 * m * k];
            let mut b_sym = vec![0i8; 20 * n * k];
            for i in 0..m {
                let mx = (0..k).map(|t| a[i * k + t].abs()).fold(0.0, f64::max);
                let ea = frexp_exp(mx);
                exp_a[i] = ea;
                let fac = 2.0_f64.powi(shift - ea);
                for t in 0..k {
                    let q = (a[i * k + t] * fac).round() as i64;
                    for mi in 0..20 {
                        let md = MODULI[mi] as i64;
                        let mut r = q.rem_euclid(md);
                        if r > md / 2 {
                            r -= md;
                        }
                        a_sym[mi * m * k + i * k + t] = r as i8;
                    }
                }
            }
            for j in 0..n {
                let mx = (0..k).map(|t| b[t * n + j].abs()).fold(0.0, f64::max);
                let eb = frexp_exp(mx);
                exp_b[j] = eb;
                let fac = 2.0_f64.powi(shift - eb);
                for t in 0..k {
                    let q = (b[t * n + j] * fac).round() as i64;
                    for mi in 0..20 {
                        let md = MODULI[mi] as i64;
                        let mut r = q.rem_euclid(md);
                        if r > md / 2 {
                            r -= md;
                        }
                        b_sym[mi * n * k + j * k + t] = r as i8;
                    }
                }
            }

            // Stage 2: Base-13 nibble packing into padded uint32 words
            let m_pad = align_up(m, 16);
            let n_pad = align_up(n, 8);
            let k_pad = align_up(k, 64);
            let k_words = k_pad / 8;
            let k_tiles = k_pad / 64;
            let sf_val = ue4m3_decode(sf_byte);

            let pack = |sym: &[i8], rows: usize, rows_pad: usize| -> (Vec<u32>, Vec<u32>) {
                let mut lo = vec![0u32; 20 * rows_pad * k_words];
                let mut hi = vec![0u32; 20 * rows_pad * k_words];
                for mi in 0..20 {
                    for r in 0..rows {
                        for kw in 0..k_words {
                            let mut wl = 0u32;
                            let mut wh = 0u32;
                            for s in 0..8 {
                                let kk = kw * 8 + s;
                                if kk < k {
                                    let (n0, n1) =
                                        base13_encode(sym[mi * rows * k + r * k + kk] as i32);
                                    wl |= (n0 as u32) << (s * 4);
                                    wh |= (n1 as u32) << (s * 4);
                                }
                            }
                            let idx = (mi * rows_pad + r) * k_words + kw;
                            lo[idx] = wl;
                            hi[idx] = wh;
                        }
                    }
                }
                (lo, hi)
            };
            let (a_lo, a_hi) = pack(&a_sym, m, m_pad);
            let (b_lo, b_hi) = pack(&b_sym, n, n_pad);

            // Stage 3: Warp-exact m16n8k64 fragment addressing
            let mut c_mod = vec![0i32; 20 * m * n];
            for mi in 0..20 {
                let md = MODULI[mi] as i64;
                for bm in 0..(m_pad / 16) {
                    for bn in 0..(n_pad / 8) {
                        let tm = bm * 16;
                        let tn = bn * 8;
                        // Simulate all 32 warp lanes computing their 4 fragment outputs
                        for lane in 0..32usize {
                            let gid = lane >> 2;
                            let tidg = lane & 3;
                            for v in 0..4usize {
                                let out_r = tm + gid + 8 * (v >> 1);
                                let out_c = tn + 2 * tidg + (v & 1);
                                if out_r >= m || out_c >= n {
                                    continue;
                                }
                                let (mut p00, mut p01, mut p10, mut p11) =
                                    (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                                for kt in 0..k_tiles {
                                    for sub in 0..8usize {
                                        let kw = kt * 8 + sub;
                                        let a0w = a_lo[(mi * m_pad + out_r) * k_words + kw];
                                        let a1w = a_hi[(mi * m_pad + out_r) * k_words + kw];
                                        let b0w = b_lo[(mi * n_pad + out_c) * k_words + kw];
                                        let b1w = b_hi[(mi * n_pad + out_c) * k_words + kw];
                                        for s in 0..8 {
                                            let a0e = e2m1_decode(((a0w >> (s * 4)) & 0xF) as u8)
                                                * sf_val;
                                            let a1e = e2m1_decode(((a1w >> (s * 4)) & 0xF) as u8)
                                                * sf_val;
                                            let b0e = e2m1_decode(((b0w >> (s * 4)) & 0xF) as u8)
                                                * sf_val;
                                            let b1e = e2m1_decode(((b1w >> (s * 4)) & 0xF) as u8)
                                                * sf_val;
                                            p00 += a0e * b0e;
                                            p01 += a0e * b1e;
                                            p10 += a1e * b0e;
                                            p11 += a1e * b1e;
                                        }
                                    }
                                }
                                let total = (p00.round() as i64)
                                    + 13 * ((p01.round() as i64) + (p10.round() as i64))
                                    + 169 * (p11.round() as i64);
                                c_mod[mi * m * n + out_r * n + out_c] = total.rem_euclid(md) as i32;
                            }
                        }
                    }
                }
            }

            // Stage 4: Exact u128 CRT reconstruction -> f64
            let mut max_rel = 0.0_f64;
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0u128;
                    for mi in 0..20 {
                        let r = c_mod[mi * m * n + i * n + j] as u32;
                        let md = MODULI[mi] as u32;
                        let t = ((r as u64 * CRT_INV[mi] as u64) % md as u64) as u128;
                        let m_div = M_BIG / (md as u128);
                        acc += t * m_div;
                        if acc >= M_BIG {
                            acc -= M_BIG;
                        }
                    }
                    let neg = acc > M_HALF;
                    let mag = if neg { M_BIG - acc } else { acc };
                    let hi = (mag >> 64) as u64;
                    let lo = mag as u64;
                    let mut val = (hi as f64) * 18_446_744_073_709_551_616.0 + (lo as f64);
                    if neg {
                        val = -val;
                    }
                    let got = val * 2.0_f64.powi(exp_a[i] + exp_b[j] - 2 * shift);
                    let mut ref_v = 0.0_f64;
                    let mut ref_abs = 0.0_f64;
                    for t in 0..k {
                        let p = a[i * k + t] * b[t * n + j];
                        ref_v += p;
                        ref_abs += p.abs();
                    }
                    let rel = (got - ref_v).abs() / ref_abs.max(1e-12);
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
            }
            max_rel
        };

        // Correct UE4M3 scale = 2.0 (0x40): achieves full IEEE-754 f64 accuracy!
        let err_ok = run_sim(0x40);
        assert!(
            err_ok < 1e-14,
            "NVFP4 Base-13 + u128 CRT simulation must achieve < 1e-14 backward error, got {err_ok:e}"
        );

        // Sabotage Rule: wrong UE4M3 scale = 1.0 (0x38) breaks exact integer scaling!
        let err_sabotaged = run_sim(0x38);
        assert!(
            err_sabotaged > 0.05,
            "Sabotage check: wrong UE4M3 scale factor MUST fail parity (got {err_sabotaged:e})"
        );
    }

    // ---------------------------------------------------------------------------------
    // Fused single-launch NTT + device-resident UPOLA (docs/CUDA_PERF_PLAN.md section 1).
    // These are test-only CPU references: they exist to prove the live GPU integer path
    // is bit-exact, not to run in production.
    // ---------------------------------------------------------------------------------

    const GL_P: u64 = 0xFFFF_FFFF_0000_0001;

    fn gl_add_ref(a: u64, b: u64) -> u64 {
        ((a as u128 + b as u128) % GL_P as u128) as u64
    }

    fn gl_sub_ref(a: u64, b: u64) -> u64 {
        if a >= b { a - b } else { GL_P - (b - a) }
    }

    fn gl_mul_ref(a: u64, b: u64) -> u64 {
        ((a as u128 * b as u128) % GL_P as u128) as u64
    }

    fn gl_pow_ref(mut base: u64, mut exp: u64) -> u64 {
        let mut acc = 1u64;
        base %= GL_P;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = gl_mul_ref(acc, base);
            }
            base = gl_mul_ref(base, base);
            exp >>= 1;
        }
        acc
    }

    /// Test-only replica of `abras_core::ntt::NttPlan` tables (`W32 = 7^((p-1)/2^32)`).
    fn glm_plan(n: usize) -> (Vec<Vec<u64>>, Vec<Vec<u64>>, u64) {
        let log_n = n.trailing_zeros();
        let w32 = 1_753_635_133_440_165_772u64;
        let w_n = gl_pow_ref(w32, 1u64 << (32 - log_n));
        let w_n_inv = gl_pow_ref(w_n, GL_P - 2);
        let mut fwd = Vec::new();
        let mut inv = Vec::new();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step_f = gl_pow_ref(w_n, (n / len) as u64);
            let step_i = gl_pow_ref(w_n_inv, (n / len) as u64);
            let mut tf = Vec::with_capacity(half);
            let mut ti = Vec::with_capacity(half);
            let (mut wf, mut wi) = (1u64, 1u64);
            for _ in 0..half {
                tf.push(wf);
                ti.push(wi);
                wf = gl_mul_ref(wf, step_f);
                wi = gl_mul_ref(wi, step_i);
            }
            fwd.push(tf);
            inv.push(ti);
            len <<= 1;
        }
        (fwd, inv, gl_pow_ref(n as u64, GL_P - 2))
    }

    /// Test-only CPU reference transform with the same operation order as `NttPlan`.
    fn glm_ntt_ref(buf: &mut [u64], twiddles: &[Vec<u64>], scale: Option<u64>) {
        let n = buf.len();
        let log_n = n.trailing_zeros();
        if log_n > 0 {
            for i in 0..n {
                let j = i.reverse_bits() >> (usize::BITS - log_n);
                if i < j {
                    buf.swap(i, j);
                }
            }
        }
        for (stage, tw) in twiddles.iter().enumerate() {
            let half = 1usize << stage;
            let len = half << 1;
            let mut start = 0usize;
            while start < n {
                for (k, &w) in tw.iter().enumerate() {
                    let u = buf[start + k];
                    let v = gl_mul_ref(buf[start + k + half], w);
                    buf[start + k] = gl_add_ref(u, v);
                    buf[start + k + half] = gl_sub_ref(u, v);
                }
                start += len;
            }
        }
        if let Some(inv) = scale {
            for v in buf.iter_mut() {
                *v = gl_mul_ref(*v, inv);
            }
        }
    }

    fn test_field_vec(seed: u64, len: usize) -> Vec<u64> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                s % GL_P
            })
            .collect()
    }

    /// Live gate: the fused single-launch transform must equal both the multi-launch path
    /// and the CPU reference bit-for-bit (forward and inverse), and the device-resident
    /// UPOLA state must reproduce a scalar CPU simulation of the same FDL-UPOLA loop.
    /// Device counterpart of `nvcc_toolchain_or_skip`: a missing GPU skips loudly, but
    /// `ABRAS_REQUIRE_CUDA_TESTS=1` makes it a hard failure, so no test is silently green
    /// under the require-all gate.
    fn cuda_device_or_skip(test_name: &str) -> Option<AbrasCudaRuntime> {
        let flag = |name: &str| {
            std::env::var(name)
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false)
        };
        // The sabotage switch forces the unavailable path so the skip/fail policy is
        // provable on any host; the reason must name the switch, not missing hardware.
        let forced = sabotage_flag("ABRAS_SABOTAGE_CUDA_UNAVAILABLE");
        let result = if forced {
            Err("forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE".to_string())
        } else {
            AbrasCudaRuntime::init()
        };
        match result {
            Ok(rt) => Some(rt),
            Err(e) => {
                if flag("ABRAS_REQUIRE_CUDA_TESTS") {
                    panic!(
                        "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA device test `{test_name}` \
                         cannot run: {e}"
                    );
                }
                eprintln!(
                    "warning: skipping CUDA device test `{test_name}`: {e}; set \
                     ABRAS_REQUIRE_CUDA_TESTS=1 to make this a hard failure"
                );
                None
            }
        }
    }

    /// `ABRAS_SABOTAGE_U128_F64_LEGACY=1`: run the device probe with the pre-fix
    /// double-rounding epilogue so the single-rounding parity test turns red. Cached once
    /// per process; only `1`/`true` enable it.
    fn u128_f64_legacy_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_U128_F64_LEGACY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }

    /// Adversarial `(hi, lo)` magnitudes for the u128 -> f64 epilogue: zeros, exact
    /// powers, `2^128 - 1`, the F7 discriminator `(2^53 + 1) * 2^64 + 1`, values
    /// straddling the half-way points at exponents 117..126, and a deterministic LCG
    /// batch. Measured: 13 of these 102 pairs separate the spliced legacy form from a
    /// single round-to-nearest-even conversion.
    fn u128_f64_adversarial_pairs() -> Vec<(u64, u64)> {
        let mut pairs = Vec::new();
        let mut push = |mag: u128| pairs.push(((mag >> 64) as u64, mag as u64));
        for mag in [0u128, 1, 1 << 53, 1 << 64, 1 << 117, 1 << 127, u128::MAX] {
            push(mag);
        }
        // F7's reported case: (2^53 + 1) * 2^64 + 1 = 2^117 + 2^64 + 1, just above the
        // half-way point between 2^117 and 2^117 + 2^65.
        push((((1u128 << 53) + 1) << 64) | 1);
        for e in [117u32, 118, 120, 124, 125, 126] {
            let base = (1u128 << e) + (1u128 << (e - 53));
            for d in [-2i8, -1, 0, 1, 2] {
                let mag = base.wrapping_add_signed(d as i128);
                push(mag);
            }
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let hi = s;
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            pairs.push((hi, s));
        }
        pairs
    }

    /// Launch one of the u128 -> f64 probes (`abras_{ozaki2,optq}_u128_to_f64_probe`) on
    /// the shared context: one output per `(hi, lo)` pair, converted with the fixed or
    /// the legacy epilogue.
    fn run_u128_to_f64_probe(
        rt: &AbrasCudaRuntime,
        optimal_q: bool,
        pairs: &[(u64, u64)],
        legacy: bool,
    ) -> Result<Vec<f64>, String> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let (module, name) = if optimal_q {
            (&rt.optq_mod, "abras_optq_u128_to_f64_probe")
        } else {
            (&rt.ozaki2_mod, "abras_ozaki2_u128_to_f64_probe")
        };
        let f = module
            .load_function(name)
            .map_err(|e| format!("load {name}: {e}"))?;
        let hi: Vec<u64> = pairs.iter().map(|&(h, _)| h).collect();
        let lo: Vec<u64> = pairs.iter().map(|&(_, l)| l).collect();
        let s = rt.ts()?;
        let d_hi = s
            .stream
            .clone_htod(&hi)
            .map_err(|e| format!("htod probe hi: {e}"))?;
        let d_lo = s
            .stream
            .clone_htod(&lo)
            .map_err(|e| format!("htod probe lo: {e}"))?;
        let mut d_out = s
            .stream
            .alloc_zeros::<f64>(pairs.len())
            .map_err(|e| format!("alloc probe out: {e}"))?;
        let n_i = pairs.len() as i32;
        let legacy_i = i32::from(legacy);
        let cfg = LaunchConfig {
            grid_dim: ((pairs.len() as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.stream.launch_builder(&f);
        b.arg(&d_hi)
            .arg(&d_lo)
            .arg(&mut d_out)
            .arg(&n_i)
            .arg(&legacy_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch {name}: {e}"))?;
        s.stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh probe out: {e}"))
    }

    /// Exercise the production optimal-Q Stage-4 kernel's own u128 -> f64 conversion on
    /// an arbitrary magnitude: a synthetic one-channel CRT with modulus 0xFFFFFFFF,
    /// `t = r * inv % m = 1` and `M/m = mag` reconstructs exactly `mag` (M = 2^128 - 1;
    /// the fold only triggers for `mag == u128::MAX`, which is rejected).
    fn run_optq_crt_mag_convert(rt: &AbrasCudaRuntime, mag: u128) -> Result<f64, String> {
        if mag == u128::MAX {
            return Err("u128::MAX folds to 0 through the CRT window".into());
        }
        let c_mod = [1i32];
        let exp = [0i32];
        let moduli = [-1i32]; // (uint32_t)-1 == 0xFFFFFFFF
        let crt_inv = [1u32];
        let mdiv_lo = [mag as u64];
        let mdiv_hi = [(mag >> 64) as u64];
        let mbig_lo = u64::MAX;
        let mbig_hi = u64::MAX;
        let mhalf_lo = u64::MAX;
        let mhalf_hi = u64::MAX;
        let m_i = 1i32;
        let n_i = 1i32;
        let shift_i = 0i32;
        let nch_i = 1i32;
        let f = rt
            .optq_mod
            .load_function("abras_optq_crt_reconstruct_u128_f64")
            .map_err(|e| format!("load optq crt kernel: {e}"))?;
        let s = rt.ts()?;
        let d_c = s
            .stream
            .clone_htod(&c_mod)
            .map_err(|e| format!("htod c_mod: {e}"))?;
        let d_exp_a = s
            .stream
            .clone_htod(&exp)
            .map_err(|e| format!("htod exp_a: {e}"))?;
        let d_exp_b = s
            .stream
            .clone_htod(&exp)
            .map_err(|e| format!("htod exp_b: {e}"))?;
        let mut d_out = s
            .stream
            .alloc_zeros::<f64>(1)
            .map_err(|e| format!("alloc out: {e}"))?;
        let d_moduli = s
            .stream
            .clone_htod(&moduli)
            .map_err(|e| format!("htod moduli: {e}"))?;
        let d_inv = s
            .stream
            .clone_htod(&crt_inv)
            .map_err(|e| format!("htod crt_inv: {e}"))?;
        let d_mdiv_lo = s
            .stream
            .clone_htod(&mdiv_lo)
            .map_err(|e| format!("htod mdiv_lo: {e}"))?;
        let d_mdiv_hi = s
            .stream
            .clone_htod(&mdiv_hi)
            .map_err(|e| format!("htod mdiv_hi: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.stream.launch_builder(&f);
        b.arg(&d_c)
            .arg(&d_exp_a)
            .arg(&d_exp_b)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&shift_i)
            .arg(&nch_i)
            .arg(&d_moduli)
            .arg(&d_inv)
            .arg(&d_mdiv_lo)
            .arg(&d_mdiv_hi)
            .arg(&mbig_lo)
            .arg(&mbig_hi)
            .arg(&mhalf_lo)
            .arg(&mhalf_hi);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch optq crt kernel: {e}"))?;
        let out = s
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh out: {e}"))?;
        out.first()
            .copied()
            .ok_or_else(|| "empty optq CRT output".to_string())
    }

    /// F7: the u128 -> f64 CRT epilogue is one round-to-nearest-even conversion, not
    /// the spliced `__dadd_rn(__dmul_rn((double)hi, 2^64), (double)lo)` form that
    /// double-rounds. Asserts Rust's `u128 as f64` bit pattern (the CPU reference
    /// semantics) against the device probes in both Ozaki kernels and against the
    /// production optimal-Q Stage-4 kernel. `ABRAS_SABOTAGE_U128_F64_LEGACY=1` switches
    /// the probes to the pre-fix epilogue and must turn this test red.
    #[test]
    fn u128_to_f64_epilogue_matches_a_single_round_to_nearest_even() {
        let Some(rt) =
            cuda_device_or_skip("u128_to_f64_epilogue_matches_a_single_round_to_nearest_even")
        else {
            return;
        };
        let pairs = u128_f64_adversarial_pairs();
        let want: Vec<u64> = pairs
            .iter()
            .map(|&(hi, lo)| ((((hi as u128) << 64) | (lo as u128)) as f64).to_bits())
            .collect();
        let legacy_bits = |hi: u64, lo: u64| {
            let hi_f = hi as f64;
            let lo_f = lo as f64;
            ((hi_f * 18_446_744_073_709_551_616.0_f64) + lo_f).to_bits()
        };
        let discriminates = pairs
            .iter()
            .enumerate()
            .filter(|&(k, &(hi, lo))| legacy_bits(hi, lo) != want[k])
            .count();
        assert!(
            discriminates >= 8,
            "the adversarial set must expose the double rounding (measured {discriminates} of \
             {} pairs)",
            pairs.len()
        );
        let legacy = u128_f64_legacy_sabotage();
        for &optimal_q in &[false, true] {
            let got = run_u128_to_f64_probe(&rt, optimal_q, &pairs, legacy)
                .expect("u128 -> f64 probe launch");
            assert_eq!(got.len(), pairs.len());
            for (k, &(hi, lo)) in pairs.iter().enumerate() {
                assert_eq!(
                    got[k].to_bits(),
                    want[k],
                    "{} probe hi=0x{hi:016x} lo=0x{lo:016x}: device {:#018x} != correctly \
                     rounded {:#018x}",
                    if optimal_q { "optimal-Q" } else { "ozaki2" },
                    got[k].to_bits(),
                    want[k]
                );
            }
        }
        for &(hi, lo) in &pairs {
            let mag = ((hi as u128) << 64) | (lo as u128);
            if mag == u128::MAX {
                continue; // not representable through the CRT window; the probes cover it
            }
            let got = run_optq_crt_mag_convert(&rt, mag).expect("production CRT conversion");
            assert_eq!(
                got.to_bits(),
                (mag as f64).to_bits(),
                "production optimal-Q Stage-4 hi=0x{hi:016x} lo=0x{lo:016x}: device {:#018x} \
                 != {:#018x}",
                got.to_bits(),
                (mag as f64).to_bits()
            );
        }
    }

    /// Pins the `ABRAS_CUDA_ARCH` contract: a target the live device can run is accepted,
    /// compiled, and executed; a target it cannot run is refused loudly and names the knob.
    /// Child process because the variable is process-global and `init` is called by sibling
    /// tests in this binary.
    /// Per-arch measurement sweep (spec Part B0/B3.3/B3.4): device attributes once, then
    /// per-kernel registers/spills/shared/occupancy for the native compiled arch and every
    /// foreign target the installed toolkit accepts. Measurement only — foreign targets are
    /// driver-JIT'd PTX on this GPU and may never set per-arch constants (native sm_120a is
    /// the only tuning source). Long by design; run explicitly.
    #[test]
    #[ignore = "per-arch sweep: recompiles every kernel per accepted target (minutes)"]
    fn cuda_per_arch_device_and_kernel_resource_sweep_emits_jsonl() {
        let Some(rt) =
            cuda_device_or_skip("cuda_per_arch_device_and_kernel_resource_sweep_emits_jsonl")
        else {
            return;
        };
        let mut rows = crate::tuning::device_facts_json(&rt);
        let native = crate::tuning::native_kernel_rows_json(&rt);
        assert_eq!(
            native.len(),
            crate::tuning::KERNEL_SPECS.len(),
            "native rows must cover every kernel spec"
        );
        rows.extend(native);
        for arch in crate::tuning::TARGET_ARCHES {
            if arch == rt.compiled_arch {
                continue;
            }
            rows.extend(crate::tuning::foreign_kernel_rows_json(&rt, arch));
        }
        let path =
            crate::tuning::write_jsonl("cuda-tuning-resources", &rows).expect("write JSONL report");
        let native_errors = rows
            .iter()
            .filter(|r| r.contains("\"native\":true") && r.contains("\"error\":\""))
            .count();
        let total_errors = rows.iter().filter(|r| r.contains("\"error\":\"")).count();
        eprintln!(
            "tuning: wrote {} rows to {} ({total_errors} error rows, {native_errors} native)",
            rows.len(),
            path.display()
        );
        assert_eq!(
            native_errors,
            0,
            "the native measurement source must query cleanly; see {}",
            path.display()
        );
        assert!(
            rows.len() > crate::tuning::KERNEL_SPECS.len(),
            "the sweep must emit foreign-target rows, not only the native set"
        );
    }

    /// Per-arch best-tuning sweep (spec Part B0/B3/B5), one process per target.
    ///
    /// The runner sets `ABRAS_CUDA_ARCH=<target>` and runs this test once per accepted
    /// target. Each process emits, for that compiled target: the B0 device attributes,
    /// the per-kernel resource facts, the resolved Tensor Core precision path for every
    /// requestable precision, and a shipped-launcher timing sample for one representative
    /// entry point per module (the new `upmix_pae` / `magls_diffuse` / `hoa_rotate` and
    /// `mastering_*` kernels included). Rows append to
    /// `target/agent-logs/cuda-best-tuning-<UTC date>.jsonl`.
    ///
    /// Measurement boundary: a timed "launch" is one shipped launcher call, i.e. host
    /// allocation + H2D + kernel(s) + D2H; those calls are blocking, so the wall time is
    /// the delivered-stage cost, not a pure kernel-only number. The per-launch-site
    /// kernel-only sweep remains the gap `tuning.rs` records: launch shapes are hardcoded
    /// at the call sites, so separating them needs each stage parameterized first.
    ///
    /// Only the native `sm_120a` pass is a legal tuning source. Every foreign target is
    /// PTX-JIT'd onto this same CC 12.0 device, so its rows are guard-path evidence: they
    /// prove the target's codegen loads and executes here, not that it is the best
    /// configuration on that named GPU.
    #[test]
    #[ignore = "per-arch best-tuning sweep: run once per ABRAS_CUDA_ARCH target (minutes)"]
    fn cuda_per_arch_best_tuning_sweep_emits_jsonl() {
        let Some(rt) = cuda_device_or_skip("cuda_per_arch_best_tuning_sweep_emits_jsonl") else {
            return;
        };
        use crate::tuning::Stats;

        #[allow(clippy::too_many_arguments)]
        fn timing_row(
            arch: &str,
            native: bool,
            module: &str,
            function: &str,
            block: u32,
            smem: usize,
            shape: &str,
            stats: Result<Stats, String>,
        ) -> String {
            let (timed, median, p95, error) = match stats {
                Ok(s) => (
                    s.n.to_string(),
                    format!("{:.3}", s.median_us),
                    format!("{:.3}", s.p95_us),
                    "null".to_string(),
                ),
                Err(e) => (
                    "0".to_string(),
                    "null".to_string(),
                    "null".to_string(),
                    format!("\"{}\"", crate::tuning::json_escape(&e)),
                ),
            };
            format!(
                "{{\"kind\":\"timing\",\"arch\":\"{}\",\"native\":{},\"module\":\"{}\",\
                 \"function\":\"{}\",\"block\":{},\"dynamic_smem\":{},\"shape\":\"{}\",\
                 \"warmup\":2,\"timed\":{timed},\"median_us\":{median},\"p95_us\":{p95},\
                 \"error\":{error}}}",
                crate::tuning::json_escape(arch),
                native,
                module,
                function,
                block,
                smem,
                crate::tuning::json_escape(shape),
            )
        }

        macro_rules! time_kernel {
            ($rows:ident, $arch:expr, $native:expr, $module:literal, $function:literal,
             $block:expr, $smem:expr, $shape:expr, $body:expr) => {{
                let stats = crate::tuning::measure_launch(2, 7, || {
                    let out = $body?;
                    std::hint::black_box(out);
                    Ok(())
                });
                $rows.push(timing_row(
                    $arch, $native, $module, $function, $block, $smem, $shape, stats,
                ));
            }};
        }

        let (maj, min) = rt.info.compute_capability;
        let arch = rt.compiled_arch.clone();
        let native = arch == rt.info.sm_arch();
        let mut rows = crate::tuning::device_facts_json(&rt);
        rows.push(format!(
            "{{\"kind\":\"tuning_target\",\"arch\":\"{}\",\"native\":{native},\
             \"device_cc\":\"{maj}.{min}\",\"device\":\"{}\"}}",
            crate::tuning::json_escape(&arch),
            crate::tuning::json_escape(&rt.info.name),
        ));
        rows.extend(crate::tuning::native_kernel_rows_json(&rt));
        // The precision path each requestable selection resolves to on this compiled
        // target. The device is always CC 12.0 here; `resolve_for_arch` also weighs the
        // deployed `__CUDA_ARCH__` target, which is exactly the per-arch choice recorded.
        for requested in [
            CudaTensorPrecision::Auto,
            CudaTensorPrecision::Nvfp4E2m1,
            CudaTensorPrecision::Fp8E4m3,
            CudaTensorPrecision::Fp16,
        ] {
            let resolved = requested.resolve_for_arch(maj, min, &arch);
            rows.push(format!(
                "{{\"kind\":\"precision\",\"arch\":\"{}\",\"native\":{native},\
                 \"requested\":\"{}\",\"resolved\":\"{}\"}}",
                crate::tuning::json_escape(&arch),
                requested.short_tag(),
                resolved.short_tag(),
            ));
        }

        // --- FDTD: production 8x8x4 grid, 32 receivers, 4 time steps.
        let (fnx, fny, fnz) = (8usize, 8usize, 4usize);
        let fnvox = fnx * fny * fnz;
        let zeros = vec![0.0f64; fnvox];
        let rec_ids: Vec<usize> = (0..32).map(|i| i * (fnvox / 32)).collect();
        let lam2 = 0.1f64;
        let half_lam_beta = 0.0f64;
        time_kernel!(
            rows,
            &arch,
            native,
            "fdtd_3d",
            "abras_fdtd_3d_srl_step",
            256,
            0,
            "8x8x4 grid, 32 receivers, 4 steps",
            rt.run_fdtd_3d_simulation(
                &zeros,
                &zeros,
                fnx,
                fny,
                fnz,
                lam2,
                half_lam_beta,
                &rec_ids,
                4
            )
        );
        let material_of_voxel = vec![0i32; fnvox];
        let mat_n_branches = [1i32];
        let alpha = [0.1f64];
        let dc = [1.0f64];
        let d_s = [0.0f64];
        let f_per_s = [0.0f64];
        time_kernel!(
            rows,
            &arch,
            native,
            "fdtd_rlc",
            "abras_fdtd_rlc_step_f64",
            256,
            0,
            "8x8x4 grid, 1 material branch, 4 steps",
            rt.run_fdtd_rlc_simulation(
                &zeros,
                &zeros,
                &material_of_voxel,
                &mat_n_branches,
                &alpha,
                &dc,
                &d_s,
                &f_per_s,
                1,
                fnx,
                fny,
                fnz,
                lam2,
                0.0,
                343.0,
                0.1,
                &rec_ids,
                4
            )
        );

        // --- BEM: n = 64 dense complex matvec, and the same shape through one
        // rank-1 ACA block (plan shape, not accuracy, is what the launch sweep needs).
        let bn = 64usize;
        let mut bem_re = vec![0.0f64; bn * bn];
        for i in 0..bn {
            bem_re[i * bn + i] = 2.0;
        }
        let bem_im = vec![0.0f64; bn * bn];
        let x_re = vec![1.0f64; bn];
        let x_im = vec![0.0f64; bn];
        time_kernel!(
            rows,
            &arch,
            native,
            "bem_matvec",
            "abras_bem_complex_matvec",
            128,
            0,
            "n=64 dense complex matvec",
            rt.run_bem_matvec(&bem_re, &bem_im, &x_re, &x_im)
        );
        // The plan validator requires each CSR offset array to end at its entry count;
        // a rank-0 plan still needs the sentinel, so both trails close over zero entries.
        let mut aca_entry_start = vec![0i32; bn + 1];
        aca_entry_start[bn] = bn as i32;
        let mut aca_near_start = vec![0i32; bn + 1];
        aca_near_start[bn] = 0;
        let aca = BemAcaPlan {
            n: bn,
            block_count: 1,
            diag: vec![1.0f64; bn],
            w_rank: vec![1],
            w_factor_off: vec![0],
            w_index_start: vec![0, 1],
            w_index: vec![0],
            w_factor_re: vec![1.0],
            w_factor_im: vec![0.0],
            w_value_off: vec![0],
            w_value_len: 1,
            entry_start: aca_entry_start,
            entry_rank: vec![0; bn],
            entry_factor: vec![0; bn],
            entry_stride: vec![0; bn],
            entry_w: vec![0; bn],
            apply_factor_re: Vec::new(),
            apply_factor_im: Vec::new(),
            near_start: aca_near_start,
            near_index: Vec::new(),
            near_cr: Vec::new(),
            near_ci: Vec::new(),
            adjoint: false,
        };
        time_kernel!(
            rows,
            &arch,
            native,
            "bem_aca",
            "abras_bem_aca_apply",
            128,
            0,
            "n=64, 1 ACA block rank 1",
            rt.run_aca_matvec(&aca, &x_re, &x_im)
        );

        // --- Ozaki-II FP64-emulation path: 64x64x64 GEMM, 20-modulus CRT and the
        // 16-modulus optimal-Q INT8 schedule.
        let g = 64usize;
        let oz_a = vec![0.25f64; g * g];
        let oz_b = vec![0.25f64; g * g];
        time_kernel!(
            rows,
            &arch,
            native,
            "ozaki2",
            "abras_ozaki2_scale_reduce_a_f64",
            128,
            0,
            "64x64x64 GEMM, 20-modulus CRT, explicit Int8",
            rt.run_ozaki2_crt_gemm(&oz_a, &oz_b, g, g, g, CudaTensorPrecision::Int8)
        );
        let sched = Ozaki2OptimalInt8Schedule::new(vec![
            251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 167,
        ])
        .expect("the sixteen largest primes <= 256 are pairwise coprime");
        time_kernel!(
            rows,
            &arch,
            native,
            "optq",
            "abras_optq_scale_reduce_a_f64",
            128,
            0,
            "64x64x64 GEMM, 16-modulus optimal-Q INT8 schedule",
            rt.run_ozaki2_optimal_int8_gemm(&oz_a, &oz_b, g, g, g, &sched)
        );

        // --- Ray trace: 1024 rays x 4 bounces in an 8x6x3 room.
        time_kernel!(
            rows,
            &arch,
            native,
            "raytrace",
            "abras_raytrace_hoa_pass",
            128,
            0,
            "1024 rays, 4 bounces, 8x6x3 room",
            rt.run_raytrace_hoa_pass(
                [8.0, 6.0, 3.0],
                [4.0, 3.0, 1.5],
                [2.0, 2.0, 1.0],
                [0.6; 6],
                1024,
                4,
                343.0,
                0.01,
                42u64
            )
        );

        // --- Transforms: Stockham FFT, the multi-launch Goldilocks NTT stage path,
        // and the fused single-launch NTT (`ntt_fused`, with its dynamic smem).
        let fft_n = 1024usize;
        let fft_re = vec![1.0f64; fft_n];
        let fft_im = vec![0.0f64; fft_n];
        time_kernel!(
            rows,
            &arch,
            native,
            "fft",
            "abras_stockham_radix2_f64_stage",
            128,
            0,
            "N=1024 complex forward",
            rt.run_stockham_fft_f64(&fft_re, &fft_im, false)
        );
        let ntt_n = 1024usize;
        let (ntt_fwd, _ntt_inv, _ntt_inv_n) = glm_plan(ntt_n);
        let ntt_in = test_field_vec(0xB0B0_0001, ntt_n);
        time_kernel!(
            rows,
            &arch,
            native,
            "ntt",
            "abras_goldilocks_ntt_stage",
            128,
            0,
            "N=1024 forward, 10 stage launches",
            rt.run_goldilocks_ntt_transform_legacy(&ntt_in, &ntt_fwd, None)
        );
        let fused_n = 8192usize;
        let (fused_fwd, _fused_inv, _fused_inv_n) = glm_plan(fused_n);
        let fused_in = test_field_vec(0xB0B0_0002, fused_n);
        time_kernel!(
            rows,
            &arch,
            native,
            "ntt_fused",
            "abras_goldilocks_ntt_fused_inplace",
            1024,
            fused_n * 8,
            "N=8192 forward, one fused launch, 64 KiB dynamic smem",
            rt.run_goldilocks_ntt_transform(&fused_in, &fused_fwd, None)
        );

        // --- Room kernels: FDN bin transfer, NUPOLA MAC, tail, velvet noise.
        let delays = [1usize, 2, 3, 5, 8, 13, 21, 34];
        let n_lines = delays.len();
        let diag_scale = vec![0.8f64; n_lines];
        let mut a_eff = vec![0.0f64; n_lines * n_lines];
        for i in 0..n_lines {
            a_eff[i * n_lines + i] = 0.5;
        }
        let fdn_b = vec![1.0f64; n_lines];
        let fdn_c = vec![1.0f64; n_lines];
        let fdn_bins: Vec<usize> = (0..64).collect();
        time_kernel!(
            rows,
            &arch,
            native,
            "fdn",
            "abras_fdn_bin_transfer",
            128,
            0,
            "8 lines, 64 bins, summed output",
            rt.run_fdn_bin_transfer(
                512,
                &delays,
                &diag_scale,
                &a_eff,
                &fdn_b,
                &fdn_c,
                &fdn_bins,
                true
            )
        );
        let nup_bins = 128usize;
        let nup_terms = 2usize;
        let nup_need = nup_bins * nup_terms;
        let nup_xr = vec![0.5f64; nup_need];
        let nup_xi = vec![0.25f64; nup_need];
        let nup_hr = vec![0.1f64; nup_need];
        let nup_hi = vec![0.05f64; nup_need];
        let nup_accr = vec![0.0f64; nup_bins];
        let nup_acci = vec![0.0f64; nup_bins];
        time_kernel!(
            rows,
            &arch,
            native,
            "nupola",
            "abras_nupola_spectral_mac_f64",
            128,
            0,
            "128 bins x 2 terms",
            rt.run_nupola_spectral_mac_f64(
                &nup_xr, &nup_xi, &nup_hr, &nup_hi, &nup_accr, &nup_acci, nup_bins, nup_terms
            )
        );
        time_kernel!(
            rows,
            &arch,
            native,
            "fdn_tail",
            "abras_fdn_tail_f64",
            32,
            0,
            "len=4096, 48 kHz",
            rt.run_fdn_tail_f64(48_000, 1.2, 0.6, 4096)
        );
        time_kernel!(
            rows,
            &arch,
            native,
            "velvet",
            "abras_velvet_noise_f64",
            1,
            0,
            "len=4096, 48 kHz, 2000 Hz density",
            rt.run_velvet_noise_f64(4096, 48_000, 2000.0, 7)
        );

        // --- Spatial kernels: PAE upmix, MagLS diffuse powers, HOA rotation.
        let pae_bins = 128usize;
        let pae_xlr = vec![0.5f64; pae_bins];
        let pae_xli = vec![0.1f64; pae_bins];
        let pae_xrr = vec![0.4f64; pae_bins];
        let pae_xri = vec![0.2f64; pae_bins];
        let pae_r11 = vec![0.8f64; pae_bins];
        let pae_r22 = vec![0.7f64; pae_bins];
        let pae_r12r = vec![0.05f64; pae_bins];
        let pae_r12i = vec![0.02f64; pae_bins];
        time_kernel!(
            rows,
            &arch,
            native,
            "upmix_pae",
            "abras_upmix_pae_bins",
            128,
            0,
            "128 bins, exact decomposition",
            rt.run_upmix_pae_bins(
                &pae_xlr, &pae_xli, &pae_xrr, &pae_xri, &pae_r11, &pae_r22, &pae_r12r, &pae_r12i,
                pae_bins, true
            )
        );
        let mg_rows = 32usize;
        let mg_q = 8usize;
        let mg_ch = 4usize;
        let mg_dec_re = vec![0.1f64; mg_rows * mg_ch];
        let mg_dec_im = vec![0.0f64; mg_rows * mg_ch];
        let mg_grid = vec![0.05f64; mg_q * mg_ch];
        let mg_w = vec![0.125f64; mg_q];
        time_kernel!(
            rows,
            &arch,
            native,
            "magls_diffuse",
            "abras_magls_diffuse_powers",
            128,
            0,
            "rows=32, q_len=8, n_ch=4",
            rt.run_magls_diffuse_powers(
                &mg_dec_re, &mg_dec_im, &mg_grid, &mg_w, mg_rows, mg_q, mg_ch
            )
        );
        let mut hoa_matrix = vec![0.0f64; 64 * 64];
        for i in 0..64 {
            hoa_matrix[i * 64 + i] = 1.0;
        }
        let hoa_in = vec![0.1f64; 16 * 64];
        time_kernel!(
            rows,
            &arch,
            native,
            "hoa_rotate",
            "abras_hoa_rotate_hop",
            128,
            0,
            "16 frames x 64 channels, order 3",
            rt.run_hoa_rotate_hop(&hoa_matrix, &hoa_in, 16, 3)
        );

        // --- Pose bus: resident filters, one head-level hop.
        let (pb_ch, pb_hoa, pb_ears) = (2usize, 2usize, 2usize);
        let (pb_hp, pb_tp, pb_hb, pb_tb) = (2usize, 2usize, 8usize, 4usize);
        let pb_groups = pb_ears * pb_hoa;
        let pb_level_bins = pb_hp * pb_hb + pb_tp * pb_tb;
        let pb_group_stride = pb_ch * pb_level_bins;
        let pb_h_len = pb_groups * pb_group_stride;
        let pb_h_re = vec![0.01f64; pb_h_len];
        let pb_h_im = vec![0.0f64; pb_h_len];
        let pb_dec_head_re = vec![0.05f64; pb_groups * pb_hb];
        let pb_dec_head_im = vec![0.0f64; pb_groups * pb_hb];
        let pb_dec_tail_re = vec![0.05f64; pb_groups * pb_tb];
        let pb_dec_tail_im = vec![0.0f64; pb_groups * pb_tb];
        let mut pb = rt
            .create_pose_bus_state(
                pb_hp,
                pb_tp,
                pb_ch,
                pb_hoa,
                pb_ears,
                pb_hb,
                pb_tb,
                &pb_h_re,
                &pb_h_im,
                &pb_dec_head_re,
                &pb_dec_head_im,
                &pb_dec_tail_re,
                &pb_dec_tail_im,
            )
            .expect("pose bus state");
        let pb_x_re = vec![0.1f64; pb_ch * pb_hb];
        let pb_x_im = vec![0.0f64; pb_ch * pb_hb];
        time_kernel!(
            rows,
            &arch,
            native,
            "pose_bus",
            "abras_pose_bus_store",
            128,
            0,
            "channels=2, hoa=2, ears=2, head bins=8",
            pb.run_level(0, &pb_x_re, &pb_x_im)
        );

        // --- Mastering: true peak, K-weighting, limiter (plans built from primitives;
        // accuracy contracts live in abras-verify, this sweep records the launch shape).
        let master_tp_plan = || crate::mastering::TruePeakPlan {
            taps: 4,
            phases: 8,
            lag: 2,
            refine: true,
            floor_sample: false,
            taps_even: true,
            coeffs: vec![0.25f64; 32],
        };
        let mut tp =
            crate::mastering::CudaTruePeak::new(&rt, master_tp_plan(), 2).expect("true-peak plan");
        let tp_block = vec![0.1f64; 4096];
        time_kernel!(
            rows,
            &arch,
            native,
            "mastering_tp",
            "abras_mastering_tp_interp_f64",
            256,
            0,
            "4096-sample block, channel 0, x8 refine plan",
            tp.push(&rt, 0, &tp_block)
        );
        let loud_plan = crate::mastering::LoudnessPlan {
            hop: 4800,
            coeffs: [[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]],
        };
        let mut loud = crate::mastering::CudaLoudness::new(&rt, loud_plan).expect("loudness plan");
        let loud_l = vec![0.1f64; 4800];
        let loud_r = vec![0.1f64; 4800];
        time_kernel!(
            rows,
            &arch,
            native,
            "mastering_loudness",
            "abras_mastering_loudness_kweight_f64",
            2,
            0,
            "4800-sample stereo block",
            loud.push(&rt, &loud_l, &loud_r)
        );
        let limiter_plan = crate::mastering::LimiterPlan {
            channels: 2,
            ceiling_lin: 0.891,
            atk_coef: 0.5,
            slow_rel_coef: 0.001,
            release_coef: 0.01,
            slope: 1.0 / 16.0,
            delta: 2,
            delay_len: 64,
            latency: 64,
            ramp: 16,
            ring_len: 92,
            release_window: 8,
            link_transient_code: 0,
            link_release_code: 0,
            side: master_tp_plan(),
        };
        let mut lim = crate::mastering::CudaLimiter::new(&rt, limiter_plan).expect("limiter plan");
        let lim_block = vec![vec![0.1f64; 512], vec![0.1f64; 512]];
        time_kernel!(
            rows,
            &arch,
            native,
            "mastering_limiter",
            "abras_mastering_limiter_process_f64",
            1,
            0,
            "2 channels x 512-sample block",
            lim.process(&rt, &lim_block)
        );

        let path = crate::tuning::write_jsonl("cuda-best-tuning", &rows)
            .expect("write JSONL tuning report");
        let timing_errors = rows
            .iter()
            .filter(|r| r.starts_with("{\"kind\":\"timing\"") && r.contains("\"error\":\""))
            .count();
        eprintln!(
            "best-tuning: arch={arch} native={native}: wrote {} rows to {} \
             ({timing_errors} timing error rows)",
            rows.len(),
            path.display()
        );
        assert_eq!(
            timing_errors,
            0,
            "every representative kernel must execute on this target; see {}",
            path.display()
        );
    }

    #[test]
    fn cuda_arch_override_accepts_runnable_and_refuses_non_runnable_targets() {
        const CHILD: &str = "ABRAS_CUDA_ARCH_PROBE_CHILD";
        const THIS: &str =
            "tests::cuda_arch_override_accepts_runnable_and_refuses_non_runnable_targets";
        if sabotage_flag_value(std::env::var(CHILD).ok().as_deref()) {
            // The child is a fresh process: a device the parent could open may still be
            // unavailable here (e.g. another process holds the VRAM). Route through the
            // same policy as every other device test instead of panicking; a missing
            // device is a skip, and a hard failure under ABRAS_REQUIRE_CUDA_TESTS.
            if cuda_device_or_skip(THIS).is_none() {
                return;
            }
            let info = cuda_device_info().expect("child: live device after policy check");
            let (maj, min) = info.compute_capability;
            let baseline = format!("sm_{}{}", maj, min); // e.g. sm_120
            let foreign_a = format!("sm_{}a", maj * 10 + min + 10); // e.g. sm_130a
            // SAFETY: this branch runs only in the dedicated child process spawned below
            // with `ABRAS_CUDA_ARCH_PROBE_CHILD=1`; the child re-enters exactly this test
            // (`--exact`) and the harness main thread is parked in `join`, so no other
            // thread reads the environment concurrently. `init` then reads the variable on
            // this same thread before any CUDA worker thread exists.
            unsafe {
                std::env::set_var("ABRAS_CUDA_ARCH", &baseline);
            }
            let rt = AbrasCudaRuntime::init().expect("runnable baseline target must initialize");
            assert_eq!(rt.compiled_arch, baseline);
            // Execute, not just load: one small NUPOLA f64 MAC (nbins=8, n_terms=1).
            // x_*/h_* carry nbins * n_terms term samples; acc_* carries nbins bins.
            let nbins = 8usize;
            let n_terms = 1usize;
            let (re, im) = rt
                .run_nupola_spectral_mac_f64(
                    &vec![1.0; nbins * n_terms],
                    &vec![0.0; nbins * n_terms],
                    &vec![2.0; nbins * n_terms],
                    &vec![0.0; nbins * n_terms],
                    &vec![0.0; nbins],
                    &vec![0.0; nbins],
                    nbins,
                    n_terms,
                )
                .expect("kernel execution on the requested target");
            assert!(re.iter().chain(&im).all(|v| v.is_finite()));

            // SAFETY: same dedicated child process as the write above; the preceding
            // `init`/kernel launch has completed and no thread is concurrently reading the
            // environment, so replacing this variable cannot race a `getenv`.
            unsafe {
                std::env::set_var("ABRAS_CUDA_ARCH", &foreign_a);
            }
            let err = AbrasCudaRuntime::init()
                .err()
                .expect("non-runnable target must fail");
            assert!(
                err.contains("ABRAS_CUDA_ARCH") && err.contains("refused"),
                "refusal must name the knob and the target: {err}"
            );
            return;
        }
        // Policy-routed: a missing runtime is a hard failure under ABRAS_REQUIRE_CUDA_TESTS,
        // never a silent return (that would be a false green on the exact host the gate runs).
        if cuda_device_or_skip(
            "cuda_arch_override_accepts_runnable_and_refuses_non_runnable_targets",
        )
        .is_none()
        {
            return;
        }
        let exe = std::env::current_exe().expect("current test binary");
        let out = std::process::Command::new(&exe)
            .args(["--exact", THIS, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .expect("spawn arch-override child");
        assert!(
            out.status.success(),
            "arch-override child failed: {}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn fused_ntt_and_device_upola_are_bit_exact_against_cpu_reference() {
        let Some(rt) =
            cuda_device_or_skip("fused_ntt_and_device_upola_are_bit_exact_against_cpu_reference")
        else {
            return;
        };

        // ---- fused transform vs multi-launch vs CPU, both directions --------------
        for n in [256usize, 4096, 8192] {
            let (fwd, inv, inv_n) = glm_plan(n);
            let input = test_field_vec(0x1234_5678_9ABC_DEF0 ^ n as u64, n);

            let mut cpu_f = input.clone();
            glm_ntt_ref(&mut cpu_f, &fwd, None);
            let legacy_f = rt
                .run_goldilocks_ntt_transform_legacy(&input, &fwd, None)
                .expect("legacy forward NTT");
            let fused_f = rt
                .run_goldilocks_ntt_transform(&input, &fwd, None)
                .expect("fused forward NTT");
            assert_eq!(
                legacy_f, cpu_f,
                "legacy forward NTT differs from CPU at n={n}"
            );
            assert_eq!(
                fused_f, cpu_f,
                "fused forward NTT differs from CPU at n={n}"
            );

            let mut cpu_i = cpu_f.clone();
            glm_ntt_ref(&mut cpu_i, &inv, Some(inv_n));
            let fused_i = rt
                .run_goldilocks_ntt_transform(&cpu_f, &inv, Some(inv_n))
                .expect("fused inverse NTT");
            assert_eq!(
                fused_i, cpu_i,
                "fused inverse NTT differs from CPU at n={n}"
            );
            assert_eq!(
                fused_i, input,
                "inverse(forward(x)) must return x bit-for-bit at n={n}"
            );
        }

        // ---- device-resident UPOLA vs a scalar CPU simulation ---------------------
        let n = 512usize;
        let slots = 4usize;
        let n_parts = 3usize;
        let fdl_slots = n_parts - 1;
        let (fwd, inv, inv_n) = glm_plan(n);
        let kern_l = test_field_vec(0xDEAD_BEEF_CAFE_0001, n_parts * slots * n);
        let kern_r = test_field_vec(0xDEAD_BEEF_CAFE_0002, n_parts * slots * n);
        let mut state = rt
            .create_upola_state(n, slots, n_parts, inv_n, &kern_l, &kern_r, &fwd, &inv)
            .expect("create CudaUpolaState");
        assert_eq!(state.n(), n);
        assert_eq!(state.n_parts(), n_parts);

        // CPU simulation mirrors `BinauralPlus`: FDL row per head, partition-0 from the
        // just-completed row, partitions 1..n_parts walking back in time.
        let mut cpu_fdl = vec![0u64; fdl_slots * slots * n];
        let active_mask: u32 = (1 << 0) | (1 << 1) | (1 << 3); // ch 2 inactive
        let mut inputs: Vec<Vec<u64>> = Vec::new();
        for blk in 0..5u64 {
            inputs.push(test_field_vec(0xB10C_0000 + blk, n));
        }

        for (blk, input) in inputs.iter().enumerate() {
            let head = blk % fdl_slots;
            // CPU side: zero row, transform active channels into it.
            let row = &mut cpu_fdl[head * slots * n..(head + 1) * slots * n];
            row.fill(0);
            let mut transformed = vec![vec![0u64; n]; slots];
            for ch in 0..slots {
                if (active_mask >> ch) & 1 == 0 {
                    continue;
                }
                let mut x = input.clone();
                glm_ntt_ref(&mut x, &fwd, None);
                transformed[ch].copy_from_slice(&x);
                row[ch * n..(ch + 1) * n].copy_from_slice(&x);
            }

            // Device side: the same upload + one batched fused forward.
            state.zero_fdl_row(head).expect("zero fdl row");
            for ch in 0..slots {
                if (active_mask >> ch) & 1 == 0 {
                    continue;
                }
                state
                    .upload_fdl_row(head, ch, input)
                    .expect("upload fdl row");
            }
            state
                .forward_fdl_row(head, active_mask)
                .expect("fused fdl forward");

            // Partition 0 (completed row) → both ears.
            let mut cpu_acc = vec![0u64; 2 * n];
            for (ch, x) in transformed.iter().enumerate() {
                if (active_mask >> ch) & 1 == 0 {
                    continue;
                }
                for k in 0..n {
                    let off = ch * n + k;
                    cpu_acc[k] = gl_add_ref(cpu_acc[k], gl_mul_ref(x[k], kern_l[off]));
                    cpu_acc[n + k] = gl_add_ref(cpu_acc[n + k], gl_mul_ref(x[k], kern_r[off]));
                }
            }
            glm_ntt_ref(&mut cpu_acc[..n], &inv, Some(inv_n));
            glm_ntt_ref(&mut cpu_acc[n..], &inv, Some(inv_n));
            state
                .accumulate_fdl(head, 0, 1, active_mask)
                .expect("accum p0");
            let gpu_acc = state.inverse_acc_to_host().expect("inverse acc");
            assert_eq!(
                gpu_acc, cpu_acc,
                "UPOLA partition-0 accumulation differs at block {blk}"
            );

            // Tail partitions p = 1..n_parts from the stored rows.
            let mut cpu_tail = vec![0u64; 2 * n];
            for p in 1..n_parts {
                let slot = (head + fdl_slots - (p - 1)) % fdl_slots;
                for ch in 0..slots {
                    if (active_mask >> ch) & 1 == 0 {
                        continue;
                    }
                    for k in 0..n {
                        let xv = cpu_fdl[(slot * slots + ch) * n + k];
                        let off = (p * slots + ch) * n + k;
                        cpu_tail[k] = gl_add_ref(cpu_tail[k], gl_mul_ref(xv, kern_l[off]));
                        cpu_tail[n + k] = gl_add_ref(cpu_tail[n + k], gl_mul_ref(xv, kern_r[off]));
                    }
                }
            }
            glm_ntt_ref(&mut cpu_tail[..n], &inv, Some(inv_n));
            glm_ntt_ref(&mut cpu_tail[n..], &inv, Some(inv_n));
            state
                .accumulate_fdl(head, 1, n_parts, active_mask)
                .expect("accum tail");
            let gpu_tail = state.inverse_acc_to_host().expect("inverse tail");
            assert_eq!(
                gpu_tail, cpu_tail,
                "UPOLA tail accumulation differs at block {blk}"
            );

            // Single-inverse composition: the pre-write tail (block j-p at
            // `(head + fdl_slots - p) % fdl_slots`) plus partition 0 of the row just
            // written must equal the CPU `U_j = sum_{p=0}^{n_parts-1} x_{j-p} h_p`.
            let mut cpu_u = vec![0u64; 2 * n];
            for p in 1..n_parts {
                let slot = (head + fdl_slots - p) % fdl_slots;
                for ch in 0..slots {
                    if (active_mask >> ch) & 1 == 0 {
                        continue;
                    }
                    for k in 0..n {
                        let xv = cpu_fdl[(slot * slots + ch) * n + k];
                        let off = (p * slots + ch) * n + k;
                        cpu_u[k] = gl_add_ref(cpu_u[k], gl_mul_ref(xv, kern_l[off]));
                        cpu_u[n + k] = gl_add_ref(cpu_u[n + k], gl_mul_ref(xv, kern_r[off]));
                    }
                }
            }
            for (ch, x) in transformed.iter().enumerate() {
                if (active_mask >> ch) & 1 == 0 {
                    continue;
                }
                for k in 0..n {
                    let off = ch * n + k;
                    cpu_u[k] = gl_add_ref(cpu_u[k], gl_mul_ref(x[k], kern_l[off]));
                    cpu_u[n + k] = gl_add_ref(cpu_u[n + k], gl_mul_ref(x[k], kern_r[off]));
                }
            }
            glm_ntt_ref(&mut cpu_u[..n], &inv, Some(inv_n));
            glm_ntt_ref(&mut cpu_u[n..], &inv, Some(inv_n));
            state
                .accumulate_fdl_prev(head, active_mask)
                .expect("accum pre-write tail");
            state
                .accumulate_fdl_add_p0(head, active_mask)
                .expect("accum partition-0 add");
            let gpu_u = state.inverse_acc_to_host().expect("inverse U");
            assert_eq!(
                gpu_u, cpu_u,
                "UPOLA single-inverse U composition differs at block {blk}"
            );
        }

        // Scratch (sub-block / single-partition) path: partition-0 from [slots][n] scratch.
        let mut scratch_ref = vec![vec![0u64; n]; slots];
        for (ch, slot_ref) in scratch_ref.iter_mut().enumerate() {
            if (active_mask >> ch) & 1 == 0 {
                continue;
            }
            let mut x = inputs[0].clone();
            glm_ntt_ref(&mut x, &fwd, None);
            slot_ref.copy_from_slice(&x);
            state
                .upload_scratch_row(ch, &inputs[0])
                .expect("upload scratch row");
        }
        state
            .forward_scratch(active_mask)
            .expect("fused scratch forward");
        let mut cpu_scratch = vec![0u64; 2 * n];
        for (ch, x) in scratch_ref.iter().enumerate() {
            if (active_mask >> ch) & 1 == 0 {
                continue;
            }
            for k in 0..n {
                let off = ch * n + k;
                cpu_scratch[k] = gl_add_ref(cpu_scratch[k], gl_mul_ref(x[k], kern_l[off]));
                cpu_scratch[n + k] = gl_add_ref(cpu_scratch[n + k], gl_mul_ref(x[k], kern_r[off]));
            }
        }
        glm_ntt_ref(&mut cpu_scratch[..n], &inv, Some(inv_n));
        glm_ntt_ref(&mut cpu_scratch[n..], &inv, Some(inv_n));
        state
            .mac_scratch_partition0(active_mask)
            .expect("scratch partition-0 mac");
        let gpu_scratch = state.inverse_acc_to_host().expect("inverse scratch");
        assert_eq!(
            gpu_scratch, cpu_scratch,
            "UPOLA scratch partition-0 differs from CPU"
        );

        state.reset().expect("reset upola state");
    }

    /// Wave 15 task 2: the batched hop path (one H2D/D2H per batch, captured CUDA-graph
    /// replay for repeated batches) must be bit-identical to driving the same device state
    /// one hop at a time, both through graph replay and through the batch-size-1 control,
    /// across both a single call and two calls that continue the ring. Two env-gated
    /// switches must each turn the test red: `ABRAS_SABOTAGE_UPOLA_BATCH=1` corrupts one
    /// output word; `ABRAS_SABOTAGE_UPOLA_BATCH_HEAD=1` keys graph phases on call-relative
    /// offsets instead of the absolute ring head.
    #[test]
    fn batched_upola_hops_match_per_hop_path_bit_for_bit() {
        let Some(rt) = cuda_device_or_skip("batched_upola_hops_match_per_hop_path_bit_for_bit")
        else {
            return;
        };
        let n = 512usize;
        let slots = 2usize;
        let n_parts = 4usize;
        let hops = 20usize;
        let batch = 8usize;
        let mask = 0b11u32;
        let (fwd, inv, inv_n) = glm_plan(n);
        let elem = n_parts * slots * n;
        let kern_l = test_field_vec(0xB47C_0001, elem);
        let kern_r = test_field_vec(0xB47C_0002, elem);
        let mut rows = vec![0u64; hops * slots * n];
        for (h, hop) in rows.chunks_exact_mut(slots * n).enumerate() {
            for ch in 0..slots {
                let x = test_field_vec(0xB47C_1000 + (h * slots + ch) as u64, n);
                hop[ch * n..(ch + 1) * n].copy_from_slice(&x);
            }
        }
        let make_state = || {
            rt.create_upola_state(n, slots, n_parts, inv_n, &kern_l, &kern_r, &fwd, &inv)
                .expect("create upola state")
        };

        // Reference: the current per-hop path, one row H2D and one inverse D2H per hop.
        let mut reference = Vec::with_capacity(hops * 2 * n);
        {
            let mut st = make_state();
            for h in 0..hops {
                let head = h % (n_parts - 1);
                let hop = &rows[h * slots * n..(h + 1) * slots * n];
                st.accumulate_fdl_prev(head, mask).expect("prev");
                st.zero_fdl_row(head).expect("zero");
                for ch in 0..slots {
                    st.upload_fdl_row(head, ch, &hop[ch * n..(ch + 1) * n])
                        .expect("upload");
                }
                st.forward_fdl_row(head, mask).expect("forward");
                st.accumulate_fdl_add_p0(head, mask).expect("add p0");
                reference.extend_from_slice(&st.inverse_acc_to_host().expect("inverse"));
            }
        }

        // 8-hop batches cover three capture phases plus an uncaptured 4-hop tail; the
        // batch-size-1 control exercises the same API without cross-hop batching.
        for batch_hops in [batch, 1usize] {
            let mut st = make_state();
            let got = st
                .process_aligned_hops_batched(&rows, hops, mask, batch_hops, 0)
                .expect("batched hops");
            assert_eq!(
                got, reference,
                "batched UPOLA (batch={batch_hops}) differs from the per-hop path"
            );
        }

        // A second call on the same state continues the ring where the first left it
        // (`fdl_head = (start_head + hops) % (n_parts - 1)`), exactly like the core's
        // per-hop loop. A graph phase keyed on call-relative offsets instead of the absolute
        // head replays writes into the wrong ring rows: `split` is chosen not to be a
        // multiple of `n_parts - 1` so the second call starts off-phase.
        let split = 10usize;
        let mut st = make_state();
        let mut got = st
            .process_aligned_hops_batched(&rows[..split * slots * n], split, mask, batch, 0)
            .expect("batched hops (first call)");
        got.extend_from_slice(
            &st.process_aligned_hops_batched(
                &rows[split * slots * n..],
                hops - split,
                mask,
                batch,
                split % (n_parts - 1),
            )
            .expect("batched hops (second call)"),
        );
        assert_eq!(
            got, reference,
            "batched UPOLA across two calls differs from the per-hop path"
        );
    }

    /// Temporal blocking (scheme 2, redundant-halo z-slab time skewing) must be
    /// bit-identical to the per-step launch path: same `__dadd_rn`/`__dsub_rn`/
    /// `__dmul_rn` accumulation order and the same per-boundary-voxel
    /// `__ddiv_rn` by `1 + g`. 64^3 grid, 10 steps (two Tb=4 launches plus a
    /// two-step per-step remainder), production-style receiver distribution plus
    /// receivers adjacent to tile boundaries. The impulses (rest-seeded,
    /// `p_prev = p_curr`) sit at the centre and next to tile boundaries so a
    /// stale temporal halo changes the series. The Tb=2 variant (8x8x8 tile,
    /// 27 KiB shared) and the Tb=1 occupancy control (same 96 KiB Tb=4 slab,
    /// one step per launch) are held to the same reference. Sabotage leg: the
    /// helper's `sabotage_halo` flag freezes the temporal halo and the same
    /// `to_bits()` comparison must go red on both Tb=4 and Tb=2; the
    /// `ABRAS_SABOTAGE_FDTD_TB_HALO=1` env switch drives that flag through the
    /// public entry for a process-level red run.
    #[test]
    fn gpu_fdtd_temporal_blocked_matches_per_step_bit_exact() {
        const TEST_NAME: &str = "gpu_fdtd_temporal_blocked_matches_per_step_bit_exact";
        let Some(rt) = cuda_device_or_skip(TEST_NAME) else {
            return;
        };
        // The tiled path must actually be taken on this device: a silent fallback
        // would compare the per-step path against itself.
        const TILED_SHARED_BYTES: usize = 2 * 16 * 16 * 24 * 8;
        assert!(
            rt.max_dynamic_shared >= TILED_SHARED_BYTES,
            "device dynamic shared-memory opt-in {} B is below the {TILED_SHARED_BYTES} B \
             temporal-blocked slab; this test would silently exercise the legacy path",
            rt.max_dynamic_shared
        );

        const SIDE: usize = 64;
        const STEPS: usize = 10;
        let idx = |i: usize, j: usize, k: usize| (i * SIDE + j) * SIDE + k;
        let n = SIDE * SIDE * SIDE;
        let mut p_curr = vec![0.0_f64; n];
        let mut p_prev = vec![0.0_f64; n];
        for (i, j, k) in [
            (32, 32, 32),
            (1, 1, 1),
            (62, 62, 62),
            (7, 7, 15),
            (8, 8, 16),
            (4, 12, 20),
            (12, 4, 4),
            (48, 7, 40),
        ] {
            p_curr[idx(i, j, k)] += 1.0;
            p_prev[idx(i, j, k)] += 1.0;
        }
        // Production-style spread (the five `dispatch_parity_receivers` shapes)
        // plus voxels on both sides of an 8x8x16 tile seam.
        let rec_xyz = [
            (32, 32, 32),
            (1, 1, 1),
            (62, 1, 1),
            (1, 62, 1),
            (31, 31, 62),
            (50, 31, 15),
            (7, 7, 15),
            (8, 8, 16),
            (4, 12, 20),
            (12, 4, 4),
            (31, 31, 31),
            (48, 7, 40),
        ];
        let rec_ids: Vec<usize> = rec_xyz.iter().map(|&(i, j, k)| idx(i, j, k)).collect();
        let lam2 = 0.55_f64 * 0.55;
        let half_lam_beta = 0.5 * 0.55 * 0.30;

        let (reference, legacy_blocks) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                STEPS,
                true,
                false,
            )
            .expect("per-step FDTD reference");
        assert_eq!(legacy_blocks, 0, "legacy reference took the tiled path");
        let (tiled, tiled_blocks) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                STEPS,
                false,
                fdtd_tb_halo_sabotage(),
            )
            .expect("temporal-blocked FDTD run");
        assert_eq!(
            tiled_blocks,
            STEPS / 4,
            "10 steps must run two Tb=4 launches and a two-step per-step remainder"
        );
        for (r, (a, b)) in reference.iter().zip(&tiled).enumerate() {
            assert_eq!(a.len(), b.len(), "receiver {r}: step count");
            for (step, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "temporal-blocked FDTD differs from per-step at receiver {r} {:?} \
                     step {step}: {x:?} vs {y:?}",
                    rec_xyz[r]
                );
            }
        }

        // Higher-occupancy Tb=2 variant (8x8x8 tile, 27 KiB shared, three
        // blocks per SM) and the Tb=1 occupancy control (same 96 KiB Tb=4 slab,
        // one step per launch) must be bit-identical to the same reference.
        let (tb2, tb2_blocks) = rt
            .run_fdtd_3d_tb(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                STEPS,
                false,
                false,
                2,
            )
            .expect("Tb=2 temporal-blocked run");
        assert_eq!(
            tb2_blocks,
            STEPS / 2,
            "10 steps must run five Tb=2 launches"
        );
        let (tb1, tb1_blocks) = rt
            .run_fdtd_3d_tb(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                STEPS,
                false,
                false,
                1,
            )
            .expect("Tb=1 control run");
        assert_eq!(
            tb1_blocks, STEPS,
            "10 steps must run ten Tb=1 control launches"
        );
        for (name, got) in [("Tb=2", &tb2), ("Tb=1 control", &tb1)] {
            for (r, (a, b)) in reference.iter().zip(got).enumerate() {
                assert_eq!(a.len(), b.len(), "{name}: receiver {r} step count");
                for (step, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{name} FDTD differs from per-step at receiver {r} {:?} step {step}: \
                         {x:?} vs {y:?}",
                        rec_xyz[r]
                    );
                }
            }
        }

        // Below Tb and not a multiple of Tb: fall back per step, never differ.
        let (short_ref, _) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                3,
                true,
                false,
            )
            .expect("3-step reference");
        let (short, short_blocks) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                3,
                false,
                false,
            )
            .expect("3-step run");
        assert_eq!(short_blocks, 0, "3 steps must not launch a Tb=4 block");
        assert!(
            short_ref
                .iter()
                .zip(&short)
                .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())),
            "3-step per-step fallback is not bit-identical"
        );
        let (odd_ref, _) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                11,
                true,
                false,
            )
            .expect("11-step reference");
        let (odd, odd_blocks) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                11,
                false,
                false,
            )
            .expect("11-step run");
        assert_eq!(odd_blocks, 2, "11 steps = two Tb=4 launches + 3 per step");
        assert!(
            odd_ref
                .iter()
                .zip(&odd)
                .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())),
            "11-step run is not bit-identical across the tiled/per-step boundary"
        );
        // steps = 0: no launches, empty per-receiver series.
        let (none, none_blocks) = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                0,
                false,
                false,
            )
            .expect("0-step run");
        assert_eq!(none_blocks, 0);
        assert_eq!(none.len(), rec_ids.len());
        assert!(none.iter().all(|row| row.is_empty()));

        // Sabotage leg: apply the temporal-halo ablation through the helper's
        // per-call flag, never by mutating the process environment (a concurrent
        // test could observe it, and a panic before cleanup would leak it). The
        // same comparison against the per-step reference must go red. The
        // `ABRAS_SABOTAGE_FDTD_TB_HALO=1` switch drives the same flag through
        // `run_fdtd_3d_simulation` and is exercised by running this test with
        // that variable set in the environment.
        let sabotaged = rt
            .run_fdtd_3d_simulation_path(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                STEPS,
                false,
                true,
            )
            .expect("sabotaged temporal-blocked run");
        let first_diff = sabotaged
            .0
            .iter()
            .zip(&reference)
            .enumerate()
            .find_map(|(r, (a, b))| {
                a.iter()
                    .zip(b)
                    .position(|(x, y)| x.to_bits() != y.to_bits())
                    .map(|step| (r, step))
            });
        let (r, step) = first_diff
            .unwrap_or_else(|| panic!("ABRAS_SABOTAGE_FDTD_TB_HALO produced no field difference"));
        eprintln!(
            "SABOTAGE-RED: ABRAS_SABOTAGE_FDTD_TB_HALO first differs at receiver {r} \
             {:?} step {step}",
            rec_xyz[r]
        );

        // The same ablation on the Tb=2 template instantiation must also change
        // the field, so the invariant is not only proven for the Tb=4 body.
        let sabotaged_tb2 = rt
            .run_fdtd_3d_tb(
                &p_prev,
                &p_curr,
                SIDE,
                SIDE,
                SIDE,
                lam2,
                half_lam_beta,
                &rec_ids,
                STEPS,
                false,
                true,
                2,
            )
            .expect("sabotaged Tb=2 run");
        assert!(
            sabotaged_tb2
                .0
                .iter()
                .zip(&reference)
                .any(|(a, b)| a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())),
            "ABRAS_SABOTAGE_FDTD_TB_HALO produced no field difference on Tb=2"
        );
    }

    /// Before/after measurement of FDTD temporal blocking (plan B4) on the same
    /// host (run with `--ignored --nocapture`). Prints steps/s and achieved GB/s
    /// for the per-step launch path versus the Tb=4 path, the higher-occupancy
    /// Tb=2 path (27 KiB shared, three blocks per SM), and the Tb=1 occupancy
    /// control (same 96 KiB Tb=4 slab, one step per launch) at 64^3 and
    /// 256^3 x 1000 steps; "achieved" is the useful field traffic
    /// (`grid x 3 arrays x 8 B` per step). A missing GPU skips loudly;
    /// `ABRAS_REQUIRE_CUDA_TESTS=1` makes it a hard failure.
    #[test]
    #[ignore = "live GPU benchmark; run with --ignored --nocapture"]
    fn bench_fdtd_temporal_blocking() {
        const BENCH: &str = "bench_fdtd_temporal_blocking";
        let Some(rt) = cuda_device_or_skip(BENCH) else {
            return;
        };
        const STEPS: usize = 1000;
        const TILED_SHARED_BYTES: usize = 2 * 16 * 16 * 24 * 8;
        assert!(
            rt.max_dynamic_shared >= TILED_SHARED_BYTES,
            "device dynamic shared-memory opt-in {} B is below the {TILED_SHARED_BYTES} B \
             temporal-blocked slab",
            rt.max_dynamic_shared
        );
        use std::time::Instant;

        for &side in &[64usize, 256usize] {
            let n = side * side * side;
            let idx = |i: usize, j: usize, k: usize| (i * side + j) * side + k;
            let mut p_curr = vec![0.0_f64; n];
            p_curr[idx(side / 2, side / 2, side / 2)] = 1.0;
            let p_prev = p_curr.clone();
            let rec_ids: Vec<usize> = (0..32).map(|r| (r + 1) * n / 33).collect();
            let lam2 = 0.55_f64 * 0.55;
            let half_lam_beta = 0.5 * 0.55 * 0.30;
            let useful_gb = (n * 3 * 8 * STEPS) as f64 / 1e9;

            // `tb = 0` is the per-step reference; 1/2/4 select the temporal-blocked
            // variants (1 is the Tb=1 occupancy control on the 96 KiB Tb=4 slab).
            let run = |tb: usize| {
                rt.run_fdtd_3d_tb(
                    &p_prev,
                    &p_curr,
                    side,
                    side,
                    side,
                    lam2,
                    half_lam_beta,
                    &rec_ids,
                    STEPS,
                    tb == 0,
                    false,
                    if tb == 0 { 4 } else { tb },
                )
            };
            // Warm every measured path so module load, the shared-memory opt-in,
            // and first-touch page population are outside the timed regions.
            for tb in [0usize, 1, 2, 4] {
                run(tb).expect("warm-up");
            }

            let t0 = Instant::now();
            let (legacy, legacy_blocks) = run(0).expect("legacy FDTD");
            let legacy_s = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (tb4, tb4_blocks) = run(4).expect("tb4 FDTD");
            let tb4_s = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (tb2, tb2_blocks) = run(2).expect("tb2 FDTD");
            let tb2_s = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (tb1, tb1_blocks) = run(1).expect("tb1 control FDTD");
            let tb1_s = t0.elapsed().as_secs_f64();
            assert_eq!(legacy_blocks, 0);
            assert_eq!(tb4_blocks, STEPS / 4);
            assert_eq!(tb2_blocks, STEPS / 2);
            assert_eq!(tb1_blocks, STEPS);
            for (name, got) in [("tb4", &tb4), ("tb2", &tb2), ("tb1", &tb1)] {
                assert!(
                    legacy
                        .iter()
                        .zip(got)
                        .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())),
                    "{side}^3 {name} benchmark field is not bit-identical"
                );
            }
            eprintln!(
                "FDTD-BENCH {side}^3 x {STEPS} steps ({:.2} GByte useful): \
                 legacy {legacy_s:.4} s = {:.1} steps/s, {:.1} GB/s | \
                 tb4 {tb4_s:.4} s = {:.1} steps/s, {:.1} GB/s (x{:.2}) | \
                 tb2 {tb2_s:.4} s = {:.1} steps/s, {:.1} GB/s (x{:.2}) | \
                 tb1-control {tb1_s:.4} s = {:.1} steps/s (x{:.2})",
                useful_gb,
                STEPS as f64 / legacy_s,
                useful_gb / legacy_s,
                STEPS as f64 / tb4_s,
                useful_gb / tb4_s,
                legacy_s / tb4_s,
                STEPS as f64 / tb2_s,
                useful_gb / tb2_s,
                legacy_s / tb2_s,
                STEPS as f64 / tb1_s,
                legacy_s / tb1_s
            );
        }
    }

    /// Before/after measurement on the same host (run with `--ignored --nocapture`).
    /// Prints the per-transform wall time for the multi-launch path vs the fused path and
    /// the per-block time for the stateless UPOLA loop vs the VRAM-resident state.
    /// A missing GPU skips loudly; `ABRAS_REQUIRE_CUDA_TESTS=1` makes it a hard failure.
    #[test]
    #[ignore = "live GPU benchmark; run with --ignored --nocapture"]
    fn bench_fused_ntt_and_upola_residency() {
        let Some(rt) = cuda_device_or_skip("bench_fused_ntt_and_upola_residency") else {
            return;
        };
        use std::time::Instant;

        let n = 8192usize;
        let (fwd, inv, inv_n) = glm_plan(n);
        let input = test_field_vec(0x5EED_0000_0000_0001, n);
        let iters = 50usize;

        // Warm-up + correctness sanity.
        let expect = rt
            .run_goldilocks_ntt_transform(&input, &fwd, None)
            .expect("fused forward");
        assert_eq!(
            rt.run_goldilocks_ntt_transform_legacy(&input, &fwd, None)
                .expect("legacy forward"),
            expect
        );

        let t0 = Instant::now();
        for _ in 0..iters {
            let out = rt
                .run_goldilocks_ntt_transform_legacy(&input, &fwd, None)
                .expect("legacy forward");
            std::hint::black_box(out);
        }
        let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            let out = rt
                .run_goldilocks_ntt_transform(&input, &fwd, None)
                .expect("fused forward");
            std::hint::black_box(out);
        }
        let fused_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Device-resident UPOLA block vs the stateless per-buffer loop.
        let slots = 6usize;
        let n_parts = 8usize;
        let fdl_slots = n_parts - 1;
        let kern_l = test_field_vec(0xA5A5_0001, n_parts * slots * n);
        let kern_r = test_field_vec(0xA5A5_0002, n_parts * slots * n);
        let mut state = rt
            .create_upola_state(n, slots, n_parts, inv_n, &kern_l, &kern_r, &fwd, &inv)
            .expect("create CudaUpolaState");
        let mask: u32 = 0b11_1111; // six active channels
        let blocks = 20usize;

        // Legacy block: per-channel forward, host pointwise accumulation, two inverses.
        let host_in: Vec<Vec<u64>> = (0..slots)
            .map(|ch| test_field_vec(0xBEEF_0000 + ch as u64, n))
            .collect();
        let t0 = Instant::now();
        for _ in 0..blocks {
            let mut acc = vec![0u64; 2 * n];
            for (ch, input) in host_in.iter().enumerate() {
                let x = rt
                    .run_goldilocks_ntt_transform_legacy(input, &fwd, None)
                    .expect("legacy forward");
                for k in 0..n {
                    let off = ch * n + k;
                    acc[k] = gl_add_ref(acc[k], gl_mul_ref(x[k], kern_l[off]));
                    acc[n + k] = gl_add_ref(acc[n + k], gl_mul_ref(x[k], kern_r[off]));
                }
            }
            let l = rt
                .run_goldilocks_ntt_transform_legacy(&acc[..n], &inv, Some(inv_n))
                .expect("legacy inverse l");
            let r = rt
                .run_goldilocks_ntt_transform_legacy(&acc[n..], &inv, Some(inv_n))
                .expect("legacy inverse r");
            std::hint::black_box((l, r));
        }
        let legacy_block_us = t0.elapsed().as_secs_f64() * 1e6 / blocks as f64;

        // Device-resident block: uploads + fused forwards + accumulate + batched inverse.
        let t0 = Instant::now();
        for blk in 0..blocks {
            let head = blk % fdl_slots;
            state.zero_fdl_row(head).expect("zero row");
            for (ch, input) in host_in.iter().enumerate() {
                state.upload_fdl_row(head, ch, input).expect("upload row");
            }
            state.forward_fdl_row(head, mask).expect("forward row");
            state.accumulate_fdl(head, 0, 1, mask).expect("accum p0");
            let _ = state.inverse_acc_to_host().expect("inverse p0");
            state
                .accumulate_fdl(head, 1, n_parts, mask)
                .expect("accum tail");
            let _ = state.inverse_acc_to_host().expect("inverse tail");
        }
        let resident_block_us = t0.elapsed().as_secs_f64() * 1e6 / blocks as f64;

        eprintln!(
            "[bench] N={n} forward transform: multi-launch {legacy_us:.1} us, fused {fused_us:.1} us, \
             speedup {:.2}x",
            legacy_us / fused_us
        );
        eprintln!(
            "[bench] one {slots}-channel {n_parts}-partition UPOLA block: stateless {legacy_block_us:.1} us, \
             VRAM-resident {resident_block_us:.1} us, speedup {:.2}x",
            legacy_block_us / resident_block_us
        );
        eprintln!(
            "[bench] kernel launches per block: stateless ~{} ({} transforms x 14-15 stages), \
             resident 4 (+{} htod +1 memset)",
            (slots + 2) * 14 + 2,
            slots + 2,
            slots
        );

        // Small-N sweep: a single 8192-point transform is the fused kernel's worst case
        // (one block, 2^13 butterflies per stage); smaller transforms trade launch count
        // against block occupancy differently.
        for &sn in &[256usize, 1024, 2048, 4096] {
            let (sfwd, _, _) = glm_plan(sn);
            let sinput = test_field_vec(0x5EED_0000_0000_0001, sn);
            let s_expect = rt
                .run_goldilocks_ntt_transform_legacy(&sinput, &sfwd, None)
                .expect("legacy sweep");
            assert_eq!(
                rt.run_goldilocks_ntt_transform(&sinput, &sfwd, None)
                    .expect("fused sweep"),
                s_expect
            );
            let t0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(
                    rt.run_goldilocks_ntt_transform_legacy(&sinput, &sfwd, None)
                        .expect("legacy sweep"),
                );
            }
            let l_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(
                    rt.run_goldilocks_ntt_transform(&sinput, &sfwd, None)
                        .expect("fused sweep"),
                );
            }
            let f_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "[bench] N={sn} forward transform: multi-launch {l_us:.1} us, fused {f_us:.1} us, \
                 speedup {:.2}x",
                l_us / f_us
            );
        }
        assert!(fused_us.is_finite() && resident_block_us.is_finite());
    }

    /// Directly launch `abras_goldilocks_ntt_fused_inplace` over `slots`
    /// independent length-2 transforms and return `(input, output)` words.
    fn fused_ntt_mask_probe(
        rt: &AbrasCudaRuntime,
        slots: usize,
        mask: u32,
    ) -> Result<(Vec<u64>, Vec<u64>), String> {
        const N: usize = 2;
        let input: Vec<u64> = (0..slots * N).map(|i| (i as u64 % 997) + 1).collect();
        let twiddles = [1u64]; // stage 0: w^0 = 1
        let log_n = 1i32;
        let f = rt
            .ntt_mod
            .load_function("abras_goldilocks_ntt_fused_inplace")
            .map_err(|e| format!("load fused ntt: {e}"))?;
        let s = rt.ts()?;
        let d_tw = s
            .stream
            .clone_htod(&twiddles)
            .map_err(|e| format!("htod twiddles: {e}"))?;
        let mut d_data = s
            .stream
            .clone_htod(&input)
            .map_err(|e| format!("htod data: {e}"))?;
        let scale = 0u64;
        let has_scale = 0i32;
        let cfg = LaunchConfig {
            grid_dim: (slots as u32, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: (N * core::mem::size_of::<u64>()) as u32,
        };
        let mut b = s.stream.launch_builder(&f);
        b.arg(&mut d_data)
            .arg(&d_tw)
            .arg(&log_n)
            .arg(&scale)
            .arg(&has_scale)
            .arg(&mask);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch fused ntt: {e}"))?;
        let out = s
            .stream
            .clone_dtoh(&d_data)
            .map_err(|e| format!("dtoh data: {e}"))?;
        Ok((input, out))
    }

    /// Directly launch `abras_goldilocks_upola_accumulate` with `slots`
    /// channels, `p = 0..1`, `n = 1`. Only channel 32 carries a non-zero
    /// input/kernel, so `acc == {1, 1}` iff channel 32 was accumulated.
    fn upola_mac_mask_probe(
        rt: &AbrasCudaRuntime,
        slots: usize,
        mask: u32,
    ) -> Result<Vec<u64>, String> {
        let n = 1usize;
        let mut fdl = vec![0u64; slots * n];
        let mut kern_l = vec![0u64; slots * n];
        let mut kern_r = vec![0u64; slots * n];
        fdl[32] = 1;
        kern_l[32] = 1;
        kern_r[32] = 1;
        let f = rt
            .ntt_mod
            .load_function("abras_goldilocks_upola_accumulate")
            .map_err(|e| format!("load upola accumulate: {e}"))?;
        let s = rt.ts()?;
        let d_fdl = s
            .stream
            .clone_htod(&fdl)
            .map_err(|e| format!("htod fdl: {e}"))?;
        let d_kl = s
            .stream
            .clone_htod(&kern_l)
            .map_err(|e| format!("htod kern_l: {e}"))?;
        let d_kr = s
            .stream
            .clone_htod(&kern_r)
            .map_err(|e| format!("htod kern_r: {e}"))?;
        let mut d_acc = s
            .stream
            .alloc_zeros::<u64>(2 * n)
            .map_err(|e| format!("alloc acc: {e}"))?;
        let n_i = n as i32;
        let slots_i = slots as i32;
        let fdl_slots = 1i32;
        let n_parts = 1i32;
        let p_start = 0i32;
        let p_end = 1i32;
        let head = 0i32;
        let slot_mode = 0i32;
        let add = 0i32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.stream.launch_builder(&f);
        b.arg(&d_fdl)
            .arg(&d_kl)
            .arg(&d_kr)
            .arg(&mut d_acc)
            .arg(&n_i)
            .arg(&slots_i)
            .arg(&fdl_slots)
            .arg(&n_parts)
            .arg(&p_start)
            .arg(&p_end)
            .arg(&head)
            .arg(&slot_mode)
            .arg(&add)
            .arg(&mask);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch upola accumulate: {e}"))?;
        s.stream
            .clone_dtoh(&d_acc)
            .map_err(|e| format!("dtoh acc: {e}"))
    }

    /// `channel_mask` has exactly 32 bits: row 32 has no bit, so only the
    /// all-ones mask may keep it active. The kernel previously evaluated
    /// `channel_mask >> blockIdx.x`, which is undefined behavior for
    /// `blockIdx.x >= 32`; `gl_mask_active` gives that case defined semantics.
    #[test]
    fn fused_ntt_channel_mask_is_defined_past_bit_31() {
        let Some(rt) = cuda_device_or_skip("fused_ntt_channel_mask_is_defined_past_bit_31") else {
            return;
        };
        let slots = 33usize;

        // Low bit only: row 0 transforms, rows 1..=32 stay byte-identical.
        let (input, out) =
            fused_ntt_mask_probe(&rt, slots, 0x0000_0001).expect("masked fused NTT probe");
        assert_eq!(
            out[0],
            gl_add_ref(input[0], input[1]),
            "row 0 must transform"
        );
        assert_eq!(
            out[1],
            gl_sub_ref(input[0], input[1]),
            "row 0 must transform"
        );
        for row in 1..=32usize {
            assert_eq!(
                &out[2 * row..2 * row + 2],
                &input[2 * row..2 * row + 2],
                "row {row} has no set mask bit and must not be transformed"
            );
        }

        // All-ones means every row: row 32 (past the mask word) is active.
        let (input, out) =
            fused_ntt_mask_probe(&rt, slots, 0xFFFF_FFFF).expect("all-ones fused NTT probe");
        for row in 0..=32usize {
            assert_eq!(out[2 * row], gl_add_ref(input[2 * row], input[2 * row + 1]));
            assert_eq!(
                out[2 * row + 1],
                gl_sub_ref(input[2 * row], input[2 * row + 1])
            );
        }

        // The MAC loops carried the same shift, without the all-ones
        // short-circuit: here the old `(channel_mask >> 32)` clamped to 0 and
        // dropped channel 32, so `acc == {1, 1}` is a runtime discriminator.
        let acc = upola_mac_mask_probe(&rt, slots, 0xFFFF_FFFF).expect("upola mac mask probe");
        assert_eq!(
            acc,
            vec![1u64, 1u64],
            "all-ones mask must accumulate channel 32 (past the mask word)"
        );

        // Source invariant: no raw shift of the mask by a row index. The UB is
        // compiler-dependent at runtime, so the guard itself is pinned here and
        // restoring the old expression turns this red.
        assert!(
            KERNEL_GOLDILOCKS_NTT_CU.contains("gl_mask_active(channel_mask"),
            "fused NTT must route channel_mask through the defined helper"
        );
        assert!(
            !KERNEL_GOLDILOCKS_NTT_CU.contains("channel_mask >>"),
            "raw channel_mask shifts are undefined for indices >= 32"
        );
    }

    /// The Stage-4 CRT residue multiply must be widened to 64 bits: with
    /// `r, inv < mod` the u32 product overflows once `mod > 65536` (the MP plan
    /// constructor accepts any i32 modulus). At `mod = 65537` with
    /// `r = inv = 65536` the u32 product wraps to 0 while the exact residue is
    /// 1, and a two-channel plan built on that pair reconstructs 196,610
    /// exactly but 0 through the u32 form. This test pins the bound arithmetic
    /// and requires the production kernel to return the exact value; restoring
    /// the bare u32 multiply turns the launch red.
    #[test]
    fn optq_crt_residue_multiply_is_exact_past_2_to_16() {
        let max_product = 65535u64 * 65535u64;
        assert_eq!(max_product, 4_294_836_225);
        assert!(max_product < 1u64 << 32);

        // Below the bound the wrapping u32 form equals the exact form.
        for &m in &[2u32, 239, 1201, 65535, 65536] {
            let (r, inv) = (m - 1, m - 1);
            let exact = ((r as u64 * inv as u64) % m as u64) as u32;
            assert_eq!(
                exact,
                r.wrapping_mul(inv) % m,
                "u32 residue multiply is exact at mod={m}"
            );
        }

        // One past the bound the u32 product wraps; the 64-bit product does not.
        let (r, inv, m) = (65536u64, 65536u64, 65537u64);
        assert_eq!(r * inv, 1u64 << 32);
        assert_eq!((r * inv % m) as u32, 1);
        assert_eq!((r.wrapping_mul(inv) as u32) % m as u32, 0);

        assert!(
            KERNEL_OZAKI2_OPTQ_CU.contains("(uint64_t)r * (uint64_t)crt_inv[ch]"),
            "optq CRT must widen the residue multiply to 64 bits"
        );

        // Two-channel plan: m0 = 65537, m1 = 196610 = 3 * 65537 - 1 == -1 (mod m0),
        // so M/m0 = 196610 has inverse 65536 modulo m0 and r0 = 65536 forces the
        // wrap. Channel 1 contributes a zero residue.
        let moduli = [65537i32, 196610];
        let m_big = 65537u128 * 196610u128;
        assert_eq!(m_big, 12_885_229_570);
        let m_div: Vec<u128> = moduli.iter().map(|&mm| m_big / mm as u128).collect();
        let crt_inv: Vec<u32> = moduli
            .iter()
            .zip(&m_div)
            .map(|(&mm, &md)| {
                mod_inverse_u128(md % mm as u128, mm as u128)
                    .expect("M_BIG / m invertible modulo m") as u32
            })
            .collect();
        assert_eq!(crt_inv[0], 65536);
        // t0 = 1 * 196610, t1 = 0, acc = 196610 < M/2: the exact magnitude.
        let want = 196_610.0f64;

        let Some(rt) = cuda_device_or_skip("optq_crt_residue_multiply_is_exact_past_2_to_16")
        else {
            return;
        };
        let c_mod = [65536i32, 0i32]; // [ch * m * n + idx], m = n = 1
        let exp = [0i32];
        let mdiv_lo: Vec<u64> = m_div.iter().map(|&v| v as u64).collect();
        let mdiv_hi: Vec<u64> = m_div.iter().map(|&v| (v >> 64) as u64).collect();
        let m_half = m_big / 2;
        let (m_i, n_i, shift_i, nch_i) = (1i32, 1i32, 0i32, 2i32);
        let f = rt
            .optq_mod
            .load_function("abras_optq_crt_reconstruct_u128_f64")
            .expect("load optq crt kernel");
        let s = rt.ts().expect("runtime stream");
        let d_c = s.stream.clone_htod(&c_mod).expect("htod c_mod");
        let d_exp_a = s.stream.clone_htod(&exp).expect("htod exp_a");
        let d_exp_b = s.stream.clone_htod(&exp).expect("htod exp_b");
        let mut d_out = s.stream.alloc_zeros::<f64>(1).expect("alloc out");
        let d_moduli = s.stream.clone_htod(&moduli).expect("htod moduli");
        let d_inv = s.stream.clone_htod(&crt_inv).expect("htod crt_inv");
        let d_mdiv_lo = s.stream.clone_htod(&mdiv_lo).expect("htod mdiv_lo");
        let d_mdiv_hi = s.stream.clone_htod(&mdiv_hi).expect("htod mdiv_hi");
        let mbig_lo = m_big as u64;
        let mbig_hi = (m_big >> 64) as u64;
        let mhalf_lo = m_half as u64;
        let mhalf_hi = (m_half >> 64) as u64;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.stream.launch_builder(&f);
        b.arg(&d_c)
            .arg(&d_exp_a)
            .arg(&d_exp_b)
            .arg(&mut d_out)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&shift_i)
            .arg(&nch_i)
            .arg(&d_moduli)
            .arg(&d_inv)
            .arg(&d_mdiv_lo)
            .arg(&d_mdiv_hi)
            .arg(&mbig_lo)
            .arg(&mbig_hi)
            .arg(&mhalf_lo)
            .arg(&mhalf_hi);
        unsafe { b.launch(cfg) }.expect("launch optq crt kernel");
        let out = s.stream.clone_dtoh(&d_out).expect("dtoh out");
        assert_eq!(
            out.first().copied(),
            Some(want),
            "wide-modulus CRT residue multiply must be exact (u32 form returns 0)"
        );
    }

    /// Tokenize CUDA source (dropping `//` comments) and return the line
    /// numbers of `long` tokens that are not part of `long long` /
    /// `unsigned long long`. `long` is 32-bit under LLP64 (Windows) and must
    /// never index a device buffer; fixed-width `int64_t` is used instead.
    fn bare_long_lines(src: &str) -> Vec<usize> {
        let mut bad = Vec::new();
        for (n, line) in src.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let toks: Vec<&str> = code
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .filter(|t| !t.is_empty())
                .collect();
            for (i, tok) in toks.iter().enumerate() {
                if *tok != "long" {
                    continue;
                }
                let prev = i.checked_sub(1).map(|k| toks[k]);
                let next = toks.get(i + 1).copied();
                if prev == Some("long") || next == Some("long") {
                    continue; // long long / unsigned long long is 64-bit on LLP64
                }
                bad.push(n + 1);
            }
        }
        bad
    }

    /// Deterministic uniform `[-1, 1)` sample from a 64-bit LCG.
    fn lcg_f64(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / 9_007_199_254_740_992.0 * 2.0 - 1.0
    }

    /// Deterministic complex fixture for the MGS tests: `steps` orthonormal
    /// basis rows of length `n`, and `w = sum_i c_i v_i + 1e-3 * noise` with
    /// `c_i` uniform in `[0, 2)`. The coefficients are O(1) and the post-
    /// orthogonalization remainder is O(1e-3); both sit orders of magnitude
    /// above the reduction-order noise floor, so a wrong basis row cannot hide
    /// inside the comparison tolerance.
    fn mgs_fixture(
        n: usize,
        steps: usize,
        mut seed: u64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut v_re = vec![0.0; steps * n];
        let mut v_im = vec![0.0; steps * n];
        for row in 0..steps {
            for t in 0..n {
                v_re[row * n + t] = lcg_f64(&mut seed);
                v_im[row * n + t] = lcg_f64(&mut seed);
            }
        }
        // Orthonormalize the rows (two MGS passes): the Arnoldi basis the
        // kernel orthogonalizes against is orthonormal by construction, and
        // only against an orthonormal basis does subtracting every projection
        // leave a remainder orthogonal to all rows.
        for row in 0..steps {
            for _pass in 0..2 {
                for prev in 0..row {
                    let mut hr = 0.0;
                    let mut hi = 0.0;
                    for t in 0..n {
                        let ar = v_re[prev * n + t];
                        let ai = v_im[prev * n + t];
                        let br = v_re[row * n + t];
                        let bi = v_im[row * n + t];
                        hr += ar * br + ai * bi;
                        hi += ar * bi - ai * br;
                    }
                    for t in 0..n {
                        let pr = hr * v_re[prev * n + t] - hi * v_im[prev * n + t];
                        let pi = hr * v_im[prev * n + t] + hi * v_re[prev * n + t];
                        v_re[row * n + t] -= pr;
                        v_im[row * n + t] -= pi;
                    }
                }
            }
            let mut norm_sq = 0.0;
            for t in 0..n {
                norm_sq +=
                    v_re[row * n + t] * v_re[row * n + t] + v_im[row * n + t] * v_im[row * n + t];
            }
            let inv = 1.0 / norm_sq.sqrt();
            for t in 0..n {
                v_re[row * n + t] *= inv;
                v_im[row * n + t] *= inv;
            }
        }
        let coeffs: Vec<f64> = (0..steps).map(|_| 1.0 + lcg_f64(&mut seed)).collect();
        let mut w_re = vec![0.0; n];
        let mut w_im = vec![0.0; n];
        for (row, &c) in coeffs.iter().enumerate() {
            for t in 0..n {
                w_re[t] += c * v_re[row * n + t];
                w_im[t] += c * v_im[row * n + t];
            }
        }
        for t in 0..n {
            w_re[t] += 1e-3 * lcg_f64(&mut seed);
            w_im[t] += 1e-3 * lcg_f64(&mut seed);
        }
        (v_re, v_im, w_re, w_im)
    }

    /// Sequential host MGS with the device recurrence's exact operation order:
    /// `h_i = sum conj(v_i) * w`, then `w -= h_i * v_i`. Returns the `h`
    /// column, the orthogonalized `w`, and `||w||`.
    fn host_mgs(
        v_re: &[f64],
        v_im: &[f64],
        w_re: &[f64],
        w_im: &[f64],
        steps: usize,
        n: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let mut wr = w_re.to_vec();
        let mut wi = w_im.to_vec();
        let mut h_re = vec![0.0; steps];
        let mut h_im = vec![0.0; steps];
        for i in 0..steps {
            let mut hr = 0.0;
            let mut hi = 0.0;
            for t in 0..n {
                let ar = v_re[i * n + t];
                let ai = v_im[i * n + t];
                hr += ar * wr[t] + ai * wi[t];
                hi += ar * wi[t] - ai * wr[t];
            }
            h_re[i] = hr;
            h_im[i] = hi;
            for t in 0..n {
                let pr = hr * v_re[i * n + t] - hi * v_im[i * n + t];
                let pi = hr * v_im[i * n + t] + hi * v_re[i * n + t];
                wr[t] -= pr;
                wi[t] -= pi;
            }
        }
        let norm = host_complex_norm(&wr, &wi);
        (h_re, h_im, wr, wi, norm)
    }

    /// `|<v_i, w>|` for basis row `i`: the conjugated inner product the MGS
    /// recurrence drives to zero for every row it orthogonalizes against.
    fn basis_dot(
        v_re: &[f64],
        v_im: &[f64],
        w_re: &[f64],
        w_im: &[f64],
        row: usize,
        n: usize,
    ) -> f64 {
        let mut hr = 0.0;
        let mut hi = 0.0;
        for t in 0..n {
            let ar = v_re[row * n + t];
            let ai = v_im[row * n + t];
            hr += ar * w_re[t] + ai * w_im[t];
            hi += ar * w_im[t] - ai * w_re[t];
        }
        (hr * hr + hi * hi).sqrt()
    }

    /// The fused single-CTA MGS kernel must orthogonalize the whole vector at
    /// every slot instantiation production can select: each `n` below picks a
    /// different instantiation through `gmres_mgs_kernel` (2 slots at 1024,
    /// 4 at 2048, 8 at 4096, 16 at 8192 — the exact register-capacity edge).
    /// An under-provisioned instantiation silently drops every element past
    /// its last slot from the dots, the subtraction and the norm; the host
    /// reference and the post-MGS orthogonality check make that visible.
    ///
    /// Red leg: `ABRAS_SABOTAGE_GMRES_MGS_SLOT=1` forces the 1-slot kernel.
    #[test]
    fn fused_mgs_slot_instantiations_match_the_host_reference() {
        let Some(rt) =
            cuda_device_or_skip("fused_mgs_slot_instantiations_match_the_host_reference")
        else {
            return;
        };
        let kernels = load_gmres_kernels(&rt.bem_mod).expect("load gmres kernels");
        let s = rt.ts().expect("thread gpu state");
        let stream = &s.stream;
        let steps = 3usize;
        let cap = 8usize;
        for n in [1024usize, 2048, 4096, 8192] {
            let idx = gmres_mgs_kernel(n);
            let (v_re, v_im, w_re, w_im) = mgs_fixture(n, steps, 0xAB5_0000 + n as u64);
            let (h_re, h_im, host_w_re, host_w_im, host_norm) =
                host_mgs(&v_re, &v_im, &w_re, &w_im, steps, n);
            let d_v_re = stream.clone_htod(&v_re).expect("htod v_re");
            let d_v_im = stream.clone_htod(&v_im).expect("htod v_im");
            let mut d_w_re = stream.clone_htod(&w_re).expect("htod w_re");
            let mut d_w_im = stream.clone_htod(&w_im).expect("htod w_im");
            let mut d_h = stream.alloc_zeros::<f64>(2 * cap + 1).expect("alloc h");
            gmres_mgs_step(
                stream,
                &kernels.mgs_step[idx],
                &mut d_w_re,
                &mut d_w_im,
                &d_v_re,
                &d_v_im,
                &mut d_h,
                steps,
                n,
                cap,
            )
            .expect("launch fused mgs");
            let got_w_re = stream.clone_dtoh(&d_w_re).expect("dtoh w_re");
            let got_w_im = stream.clone_dtoh(&d_w_im).expect("dtoh w_im");
            let got_h = stream.clone_dtoh(&d_h).expect("dtoh h");
            let got_norm = got_h[2 * cap].sqrt();
            assert!(
                (got_norm - host_norm).abs() <= 1e-10 * host_norm.abs().max(1.0),
                "n={n} (slot instantiation {idx}): ||w|| device {got_norm:.17e} vs host {host_norm:.17e}"
            );
            for i in 0..steps {
                assert!(
                    (got_h[i] - h_re[i]).abs() <= 1e-10 * h_re[i].abs().max(1.0),
                    "n={n} (slot instantiation {idx}): h_re[{i}] device {:.17e} vs host {:.17e}",
                    got_h[i],
                    h_re[i]
                );
                assert!(
                    (got_h[cap + i] - h_im[i]).abs() <= 1e-10 * h_im[i].abs().max(1.0),
                    "n={n} (slot instantiation {idx}): h_im[{i}] device {:.17e} vs host {:.17e}",
                    got_h[cap + i],
                    h_im[i]
                );
            }
            for t in 0..n {
                assert!(
                    (got_w_re[t] - host_w_re[t]).abs() <= 1e-10 * host_w_re[t].abs().max(1.0),
                    "n={n}: w_re[{t}] device {:.17e} vs host {:.17e}",
                    got_w_re[t],
                    host_w_re[t]
                );
                assert!(
                    (got_w_im[t] - host_w_im[t]).abs() <= 1e-10 * host_w_im[t].abs().max(1.0),
                    "n={n}: w_im[{t}] device {:.17e} vs host {:.17e}",
                    got_w_im[t],
                    host_w_im[t]
                );
            }
            let wn = host_complex_norm(&got_w_re, &got_w_im);
            for i in 0..steps {
                let orth = basis_dot(&v_re, &v_im, &got_w_re, &got_w_im, i, n);
                assert!(
                    orth <= 1e-8 * wn.max(1e-30),
                    "n={n} (slot instantiation {idx}): basis row {i} is not orthogonal after the \
                     fused MGS: |<v_i, w>| {orth:.3e} vs ||w|| {wn:.3e}"
                );
            }
        }
    }

    /// Above the fused kernel's register capacity (`n > 8192`) the solve
    /// orthogonalizes with the per-row dot/subtract pair, whose dot reads
    /// basis row `i` from device offset `i * n`. The host reference runs the
    /// same recurrence at the same offsets; a row-index offset reads shifted
    /// garbage, so both the `h` comparison and the post-MGS orthogonality
    /// check go red instead of the solve silently diverging.
    ///
    /// Red leg: `ABRAS_SABOTAGE_GMRES_PER_ROW_OFFSET=1`.
    #[test]
    fn per_row_mgs_offsets_match_the_host_reference_above_8192() {
        let Some(rt) =
            cuda_device_or_skip("per_row_mgs_offsets_match_the_host_reference_above_8192")
        else {
            return;
        };
        let kernels = load_gmres_kernels(&rt.bem_mod).expect("load gmres kernels");
        let s = rt.ts().expect("thread gpu state");
        let stream = &s.stream;
        let steps = 3usize;
        for n in [8193usize, 12289] {
            let (v_re, v_im, w_re, w_im) = mgs_fixture(n, steps, 0xC0F_0000 + n as u64);
            let (h_re, h_im, host_w_re, host_w_im, host_norm) =
                host_mgs(&v_re, &v_im, &w_re, &w_im, steps, n);
            let d_v_re = stream.clone_htod(&v_re).expect("htod v_re");
            let d_v_im = stream.clone_htod(&v_im).expect("htod v_im");
            let mut d_w_re = stream.clone_htod(&w_re).expect("htod w_re");
            let mut d_w_im = stream.clone_htod(&w_im).expect("htod w_im");
            let mut d_h_re = stream.alloc_zeros::<f64>(steps).expect("alloc h_re");
            let mut d_h_im = stream.alloc_zeros::<f64>(steps).expect("alloc h_im");
            let mut d_norm = stream.alloc_zeros::<f64>(1).expect("alloc norm");
            let got_norm = gmres_per_row_mgs(
                stream,
                &kernels,
                &mut d_w_re,
                &mut d_w_im,
                &d_v_re,
                &d_v_im,
                &mut d_h_re,
                &mut d_h_im,
                &mut d_norm,
                steps,
                n,
            )
            .expect("per-row mgs");
            let got_w_re = stream.clone_dtoh(&d_w_re).expect("dtoh w_re");
            let got_w_im = stream.clone_dtoh(&d_w_im).expect("dtoh w_im");
            let got_h_re = stream.clone_dtoh(&d_h_re).expect("dtoh h_re");
            let got_h_im = stream.clone_dtoh(&d_h_im).expect("dtoh h_im");
            assert!(
                (got_norm - host_norm).abs() <= 1e-10 * host_norm.abs().max(1.0),
                "n={n}: ||w|| device {got_norm:.17e} vs host {host_norm:.17e}"
            );
            for i in 0..steps {
                assert!(
                    (got_h_re[i] - h_re[i]).abs() <= 1e-10 * h_re[i].abs().max(1.0),
                    "n={n}: h_re[{i}] device {:.17e} vs host {:.17e}",
                    got_h_re[i],
                    h_re[i]
                );
                assert!(
                    (got_h_im[i] - h_im[i]).abs() <= 1e-10 * h_im[i].abs().max(1.0),
                    "n={n}: h_im[{i}] device {:.17e} vs host {:.17e}",
                    got_h_im[i],
                    h_im[i]
                );
            }
            for t in 0..n {
                assert!(
                    (got_w_re[t] - host_w_re[t]).abs() <= 1e-10 * host_w_re[t].abs().max(1.0),
                    "n={n}: w_re[{t}] device {:.17e} vs host {:.17e}",
                    got_w_re[t],
                    host_w_re[t]
                );
                assert!(
                    (got_w_im[t] - host_w_im[t]).abs() <= 1e-10 * host_w_im[t].abs().max(1.0),
                    "n={n}: w_im[{t}] device {:.17e} vs host {:.17e}",
                    got_w_im[t],
                    host_w_im[t]
                );
            }
            let wn = host_complex_norm(&got_w_re, &got_w_im);
            for i in 0..steps {
                let orth = basis_dot(&v_re, &v_im, &got_w_re, &got_w_im, i, n);
                assert!(
                    orth <= 1e-8 * wn.max(1e-30),
                    "n={n}: basis row {i} is not orthogonal after the per-row MGS: \
                     |<v_i, w>| {orth:.3e} vs ||w|| {wn:.3e}"
                );
            }
        }
    }

    /// End-to-end residual self-consistency of the device solve on a dense,
    /// strictly diagonally dominant complex operator: both reported residuals
    /// must equal an independent host recomputation rather than merely be
    /// produced from the same device buffers, and the returned vector must
    /// satisfy the solve's own claim — convergence in the *preconditioned*
    /// norm (the raw residual is not driven to `tol` by a diagonally scaled
    /// preconditioner, which is exactly why both fields are reported).
    ///
    /// Red legs, one per assertion:
    /// - `ABRAS_SABOTAGE_GMRES_RESIDUAL=1` divides the reported raw residual
    ///   by the preconditioned RHS norm, so the raw reported-vs-host
    ///   comparison reds (the `b_norm`/`rhs_norm` ratio here is far from 1).
    /// - `ABRAS_SABOTAGE_GMRES_UPDATE_TERM=1` drops basis vector 0 from the
    ///   solution update: the report stays self-consistent but the host
    ///   preconditioned-residual check reds.
    #[test]
    fn device_gmres_residual_matches_the_host_recomputation() {
        let Some(rt) = cuda_device_or_skip("device_gmres_residual_matches_the_host_recomputation")
        else {
            return;
        };
        let n = 256usize;
        let mut state = 0x6D72_6573_0000_0001u64;
        // Row i's diagonal is real and spans 1e-3..1e3; the off-diagonals sum
        // to at most a quarter of it, so the real diagonal preconditioner is
        // the exact inverse and the operator is strictly diagonally dominant.
        let diag: Vec<f64> = (0..n).map(|i| 10f64.powi(((i % 7) as i32) - 3)).collect();
        let mut mat_re = vec![0.0; n * n];
        let mut mat_im = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    mat_re[i * n + j] = diag[i];
                } else {
                    mat_re[i * n + j] = 0.5 * diag[i] / n as f64 * lcg_f64(&mut state);
                    mat_im[i * n + j] = 0.5 * diag[i] / n as f64 * lcg_f64(&mut state);
                }
            }
        }
        let rhs_re: Vec<f64> = (0..n).map(|_| lcg_f64(&mut state)).collect();
        let rhs_im: Vec<f64> = (0..n).map(|_| lcg_f64(&mut state)).collect();
        let inv_diag: Vec<f64> = diag.iter().map(|d| 1.0 / d).collect();

        let mut op = rt
            .bem_dense_operator(&mat_re, &mat_im, n)
            .expect("dense operator");
        let result = op
            .bem_gmres_solve(
                &rhs_re,
                &rhs_im,
                &inv_diag,
                0.0,
                None,
                1e-6,
                200,
                64,
                GpuGmresSabotage::None,
            )
            .expect("device gmres");

        // Independent host recomputation of the raw and the preconditioned
        // residuals. `final_true_residual` is the preconditioned one; the raw
        // residual is deliberately not driven to `tol` by this diagonal
        // scaling, so it is checked for agreement, not for size.
        let mut ax_re = vec![0.0; n];
        let mut ax_im = vec![0.0; n];
        for i in 0..n {
            let mut ar = 0.0;
            let mut ai = 0.0;
            for j in 0..n {
                ar += mat_re[i * n + j] * result.x_re[j] - mat_im[i * n + j] * result.x_im[j];
                ai += mat_re[i * n + j] * result.x_im[j] + mat_im[i * n + j] * result.x_re[j];
            }
            ax_re[i] = ar;
            ax_im[i] = ai;
        }
        let r_re: Vec<f64> = rhs_re.iter().zip(&ax_re).map(|(b, a)| b - a).collect();
        let r_im: Vec<f64> = rhs_im.iter().zip(&ax_im).map(|(b, a)| b - a).collect();
        let host_raw = host_complex_norm(&r_re, &r_im) / host_complex_norm(&rhs_re, &rhs_im);
        let pre_re: Vec<f64> = inv_diag.iter().zip(&r_re).map(|(p, r)| p * r).collect();
        let pre_im: Vec<f64> = inv_diag.iter().zip(&r_im).map(|(p, r)| p * r).collect();
        let b_re: Vec<f64> = inv_diag.iter().zip(&rhs_re).map(|(p, r)| p * r).collect();
        let b_im: Vec<f64> = inv_diag.iter().zip(&rhs_im).map(|(p, r)| p * r).collect();
        let b_norm = host_complex_norm(&b_re, &b_im);
        let host_pre = host_complex_norm(&pre_re, &pre_im) / b_norm;
        eprintln!(
            "device gmres n={n}: iterations={}, reported raw {:.6e} vs host raw {host_raw:.6e}, \
             reported precond {:.6e} vs host precond {host_pre:.6e}, b/rhs norm ratio {:.3e}",
            result.iterations,
            result.final_unpreconditioned_residual,
            result.final_true_residual,
            b_norm / host_complex_norm(&rhs_re, &rhs_im)
        );

        assert!(
            result.iterations > 0 && result.estimates.len() == result.iterations,
            "iterations {} vs estimates {}",
            result.iterations,
            result.estimates.len()
        );
        assert!(
            host_pre <= 1e-5,
            "the returned x does not satisfy the preconditioned solve: host preconditioned \
             residual {host_pre:.6e} (tol 1e-6)"
        );
        assert!(
            (result.final_true_residual - host_pre).abs() <= 1e-3 * host_pre.max(1e-9),
            "reported true residual {:.6e} vs host preconditioned recomputation {host_pre:.6e}",
            result.final_true_residual
        );
        assert!(
            (result.final_unpreconditioned_residual - host_raw).abs() <= 1e-3 * host_raw.max(1e-9),
            "reported raw residual {:.6e} vs host recomputation {host_raw:.6e}",
            result.final_unpreconditioned_residual
        );
    }

    /// The fused-MGS dispatch must pick the smallest slot-count instantiation
    /// whose register file covers `n`: an over-provisioned instantiation still
    /// issues its predicated-off slots on the FP64 pipe (measured ~8x slower
    /// for n=512), and an under-provisioned one would silently drop elements
    /// past the last slot. `GM` is the instantiation index (slot count
    /// `2^GM`); `n` above the widest instantiation clamps to it, matching the
    /// caller's `n <= GMRES_MGS_THREADS * GMRES_MGS_SLOTS` guard.
    #[test]
    fn gmres_mgs_dispatch_picks_the_smallest_covering_instantiation() {
        for (n, want) in [
            (1usize, 0usize),
            (GMRES_MGS_THREADS, 0),
            (GMRES_MGS_THREADS + 1, 1),
            (2 * GMRES_MGS_THREADS, 1),
            (2 * GMRES_MGS_THREADS + 1, 2),
            (4 * GMRES_MGS_THREADS, 2),
            (4 * GMRES_MGS_THREADS + 1, 3),
            (8 * GMRES_MGS_THREADS, 3),
            (8 * GMRES_MGS_THREADS + 1, 4),
            (GMRES_MGS_THREADS * GMRES_MGS_SLOTS, 4),
            (GMRES_MGS_THREADS * GMRES_MGS_SLOTS + 1, 4),
        ] {
            assert_eq!(gmres_mgs_kernel(n), want, "instantiation index for n={n}");
        }
    }

    #[test]
    fn kernel_index_arithmetic_uses_fixed_width_types() {
        for k in ALL_CUDA_KERNELS {
            let bad = bare_long_lines(k.source);
            assert!(
                bad.is_empty(),
                "kernel `{}` uses LLP64-unsafe `long` at lines {bad:?}; use int64_t",
                k.name
            );
        }
    }
}
