//! GPU copy of the order-7 real spherical-harmonic basis (`hoa::eval_sh_order7`).
//!
//! `crates/abras-cuda/kernels/hoa_sh.cu` evaluates one thread per
//! `(direction, ACN channel)` and reproduces the CPU result bit for bit:
//!
//! - `sin(el).clamp(-1, 1)` and the seven `cos(m*az)` / `sin(m*az)` pairs are
//!   precomputed on the host with the reference expressions, because CUDA
//!   `sin`/`cos` are not correctly rounded and would break `to_bits` parity.
//! - The 64 N3D normalization factors ([`order7_norms`]) are precomputed on the
//!   host with the reference expression and staged through shared memory.
//! - The associated-Legendre recurrence and the final product use explicit
//!   ordered IEEE operations in the CPU's order; `__dsqrt_rn` and `__ddiv_rn`
//!   are correctly rounded, identical to Rust `f64::sqrt` and `/`.
//!
//! [`HoaShGpu`] owns its own NVRTC/nvcc-compiled module so this kernel does not
//! touch [`crate::AbrasCudaRuntime`]'s shared-file regions; [`HoaShGpu::shared`]
//! compiles it once per process. The multi-arch zero-FMA SASS audit is
//! [`audit_multi_arch_hoa_sh_sass`].
//!
//! Test-only ablations compile a perturbed source on demand
//! ([`HoaShSabotage`]); they are never part of the audited source.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::CudaDeviceInfo;

/// Embedded order-7 SH evaluation kernel (`hoa_sh.cu`).
pub const KERNEL_HOA_SH_CU: &str = include_str!("../kernels/hoa_sh.cu");

/// Order-7 ACN channel count `(7+1)^2`.
pub const HOA_SH_CH: usize = 64;
/// `(az, el)` direction order used by the CPU reference.
pub const HOA_SH_ORDER: usize = 7;
/// Per-direction host-precomputed table length: `x`, then `cos(1..7 az)`, then
/// `sin(1..7 az)`.
pub const HOA_SH_TRIG: usize = 15;

/// Threads per block for the order-7 SH kernel (two directions per block).
const HOA_SH_BLOCK: u32 = 128;

/// Test-only ablation of the SH kernel.
///
/// These variants are a diagnostic API for the parity test: they recompile the
/// kernel with a perturbation prepended to the source and return the perturbed
/// result, so the bit-exact test can be shown red. They are never selected by
/// production code.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoaShSabotage {
    /// Unperturbed kernel.
    None,
    /// Drop the highest order (n = 7) block.
    DropOrder7,
    /// Swap the subtraction operands of the Legendre recurrence.
    ReorderTerms,
}

impl HoaShSabotage {
    fn define(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::DropOrder7 => Some("#define ABRAS_HOA_SH_SABOTAGE_DROP_ORDER7 1\n"),
            Self::ReorderTerms => Some("#define ABRAS_HOA_SH_SABOTAGE_REORDER_TERMS 1\n"),
        }
    }
}

/// Precomputed factorials `0!..=14!`, identical to `hoa.rs`'s `FACT`.
const FACT: [f64; 15] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5_040.0,
    40_320.0,
    362_880.0,
    3_628_800.0,
    39_916_800.0,
    479_001_600.0,
    6_227_020_800.0,
    87_178_291_200.0,
];

/// The 64 ACN/N3D normalization factors, computed with the same expression as
/// `hoa::eval_sh_order7`: `sqrt((2n+1) * (n-|m|)! / (n+|m|)!)`, times
/// `sqrt(2)` for `|m| > 0`.
pub fn order7_norms() -> [f64; HOA_SH_CH] {
    let mut out = [0.0_f64; HOA_SH_CH];
    let mut idx = 0usize;
    for n in 0..=HOA_SH_ORDER {
        for m in -(n as isize)..=(n as isize) {
            let am = m.unsigned_abs();
            let mut norm = ((2 * n + 1) as f64 * FACT[n - am] / FACT[n + am]).sqrt();
            if am > 0 {
                norm *= std::f64::consts::SQRT_2;
            }
            out[idx] = norm;
            idx += 1;
        }
    }
    out
}

/// Per-direction device trig table: `[x, cos(az)..cos(7az), sin(az)..sin(7az)]`,
/// with `x = sin(el).clamp(-1, 1)` exactly as the CPU reference computes it.
pub fn order7_trig(az_rad: f64, el_rad: f64) -> [f64; HOA_SH_TRIG] {
    let mut t = [0.0_f64; HOA_SH_TRIG];
    t[0] = el_rad.sin().clamp(-1.0, 1.0);
    for m in 1..=7usize {
        let ang = m as f64 * az_rad;
        t[m] = ang.cos();
        t[7 + m] = ang.sin();
    }
    t
}

/// Lazily initialized process-wide GPU SH evaluator.
pub struct HoaShGpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Keeps the compiled module alive; `CudaFunction` also holds an `Arc` to it.
    func: CudaFunction,
    arch: String,
    info: CudaDeviceInfo,
}

impl HoaShGpu {
    /// Compile and load the production (unperturbed) kernel on device 0.
    pub fn new() -> Result<Self, String> {
        Self::with_module_source(KERNEL_HOA_SH_CU, "hoa_sh")
    }

    /// Process-wide instance, compiled once. A failed init is cached too, so a
    /// GPU-less host does not retry `nvcc` on every call.
    pub fn shared() -> Result<Arc<Self>, String> {
        static SHARED: OnceLock<Result<Arc<HoaShGpu>, String>> = OnceLock::new();
        match SHARED.get_or_init(|| Self::new().map(Arc::new)) {
            Ok(gpu) => Ok(Arc::clone(gpu)),
            Err(e) => Err(e.clone()),
        }
    }

    fn with_module_source(source: &str, tag: &str) -> Result<Self, String> {
        let info = crate::cuda_device_info().ok_or_else(|| "no CUDA GPU detected".to_string())?;
        let ctx = CudaContext::new(info.index)
            .map_err(|e| format!("failed to create CUDA context: {e}"))?;
        // SAFETY: every buffer this module allocates is used only on the single
        // default stream below and is never captured into a graph, so no
        // cross-stream synchronization is required (same reasoning as
        // `AbrasCudaRuntime::init`).
        unsafe { ctx.disable_event_tracking() };
        let arch = resolve_arch(&info)?;
        let ptx = crate::compile_cu_to_ptx(tag, source, &arch, false)?;
        let module = ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("failed to load {tag} PTX module ({arch}): {e}"))?;
        let func = module
            .load_function("abras_hoa_sh_order7")
            .map_err(|e| format!("load abras_hoa_sh_order7: {e}"))?;
        let stream = ctx.default_stream();
        Ok(Self {
            ctx,
            stream,
            func,
            arch,
            info,
        })
    }

    /// The `nvcc -arch` target this module was compiled for.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Device name and compute capability.
    pub fn device(&self) -> &CudaDeviceInfo {
        &self.info
    }

    /// Evaluate all 64 ACN/N3D order-7 harmonics at every `(az_rad, el_rad)`
    /// direction. Returns `dirs.len() * 64` row-major `f64` values,
    /// bit-identical to calling `hoa::eval_sh_order7` per direction.
    pub fn eval_order7(&self, dirs: &[(f64, f64)]) -> Result<Vec<f64>, String> {
        self.launch(&self.func, dirs)
    }

    /// Test-only: evaluate through a freshly compiled perturbed kernel. See
    /// [`HoaShSabotage`]; never used by production code.
    #[doc(hidden)]
    pub fn eval_order7_with_sabotage(
        &self,
        dirs: &[(f64, f64)],
        mode: HoaShSabotage,
    ) -> Result<Vec<f64>, String> {
        let Some(define) = mode.define() else {
            return self.eval_order7(dirs);
        };
        let source = format!("{define}{KERNEL_HOA_SH_CU}");
        let ptx = crate::compile_cu_to_ptx("hoa_sh_sabotage", &source, &self.arch, false)?;
        let module = self
            .ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("load sabotaged hoa_sh module: {e}"))?;
        let func = module
            .load_function("abras_hoa_sh_order7")
            .map_err(|e| format!("load sabotaged abras_hoa_sh_order7: {e}"))?;
        self.launch(&func, dirs)
    }

    fn launch(&self, func: &CudaFunction, dirs: &[(f64, f64)]) -> Result<Vec<f64>, String> {
        if dirs.is_empty() {
            return Ok(Vec::new());
        }
        let need = dirs
            .len()
            .checked_mul(HOA_SH_CH)
            .ok_or_else(|| "HOA SH direction count overflow".to_string())?;
        if need > i32::MAX as usize {
            return Err("HOA SH direction count exceeds the kernel's i32 indexing".into());
        }
        let mut trig = Vec::with_capacity(dirs.len() * HOA_SH_TRIG);
        for &(az, el) in dirs {
            trig.extend_from_slice(&order7_trig(az, el));
        }
        let norms = order7_norms();

        let d_trig = self
            .stream
            .clone_htod(&trig)
            .map_err(|e| format!("htod hoa_sh trig: {e}"))?;
        let d_norm = self
            .stream
            .clone_htod(&norms)
            .map_err(|e| format!("htod hoa_sh norms: {e}"))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f64>(need)
            .map_err(|e| format!("alloc hoa_sh output: {e}"))?;

        let cfg = LaunchConfig {
            grid_dim: ((need as u32).div_ceil(HOA_SH_BLOCK), 1, 1),
            block_dim: (HOA_SH_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let dirs_i = dirs.len() as i32;
        let mut b = self.stream.launch_builder(func);
        b.arg(&d_trig).arg(&d_norm).arg(&mut d_out).arg(&dirs_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_hoa_sh_order7: {e}"))?;

        self.stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh hoa_sh output: {e}"))
    }
}

/// `ABRAS_CUDA_ARCH` is a test/verification-only override, exactly as in
/// `AbrasCudaRuntime::init`: a target the live device cannot execute is refused
/// loudly instead of being loaded and silently falling back.
fn resolve_arch(info: &CudaDeviceInfo) -> Result<String, String> {
    match std::env::var("ABRAS_CUDA_ARCH") {
        Ok(v) if !v.trim().is_empty() => {
            let requested = v.trim().to_string();
            crate::validate_arch_for_device(&requested, info.compute_capability)
                .map_err(|e| format!("ABRAS_CUDA_ARCH={requested} refused: {e}"))?;
            Ok(requested)
        }
        _ => {
            let (maj, min) = info.compute_capability;
            let picked = crate::pick_supported_nvcc_arch(Some(&info.sm_arch()))?;
            crate::validate_arch_for_device(&picked, info.compute_capability).map_err(|_| {
                format!(
                    "nvcc selected {picked} but the live device is CC {maj}.{min}; \
                     the installed toolkit cannot target this GPU"
                )
            })?;
            Ok(picked)
        }
    }
}

/// Compile and audit the order-7 SH kernel (`hoa_sh.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// `abras_hoa_sh_order7` is scalar `f64`: zero `fma.rn` PTX, zero contracted
/// FMA/MAD in SASS under the `ieee_div_sqrt` policy (the only DFMA is ptxas'
/// correctly-rounded `div.rn.f64` / `sqrt.rn.f64` expansion of one IEEE
/// operation), the body present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_hoa_sh_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module(
        "hoa_sh",
        KERNEL_HOA_SH_CU,
        &["abras_hoa_sh_order7"],
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Toolchain gate: skip loudly unless `ABRAS_REQUIRE_CUDA_TESTS` demands a
    /// hard failure (historical lax semantics: any non-empty, non-`0` value).
    fn nvcc_or_skip(test_name: &str) -> bool {
        if crate::nvcc_toolchain_available() {
            return true;
        }
        let required = std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false);
        if required {
            panic!(
                "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA toolchain test `{test_name}` cannot \
                 run: no nvcc/cuobjdump toolchain on PATH"
            );
        }
        eprintln!(
            "warning: skipping CUDA toolchain test `{test_name}`: no nvcc/cuobjdump on PATH; \
             set ABRAS_REQUIRE_CUDA_TESTS=1 to make this a hard failure"
        );
        false
    }

    /// The new kernel must pass the same real `nvcc --fmad=false` + SASS audit
    /// as the kernels registered in `ALL_CUDA_KERNELS`, and the auditor itself
    /// must still catch a `--fmad=true` negative control.
    #[test]
    fn hoa_sh_kernel_passes_real_nvcc_fmad_false_and_zero_fma_sass() {
        if !nvcc_or_skip("hoa_sh_kernel_passes_real_nvcc_fmad_false_and_zero_fma_sass") {
            return;
        }
        let audit = audit_multi_arch_hoa_sh_sass()
            .expect("hoa_sh must compile with --fmad=false and emit 0 contracted FMA/MAD");
        assert!(!audit.reports.is_empty(), "no architecture audited");
        for report in &audit.reports {
            assert!(
                report.sass_instructions > 5,
                "hoa_sh on {} produced suspiciously few SASS instructions: {}",
                report.arch,
                report.sass_instructions
            );
            assert!(
                report.mma_opcodes.is_empty(),
                "hoa_sh on {} is scalar but emitted Tensor Core opcodes {:?}",
                report.arch,
                report.mma_opcodes
            );
        }
        let caught = crate::verify_sass_auditor_catches_fmad_sabotage(None)
            .expect("sabotage: nvcc --fmad=true MUST trigger DFMA detection");
        assert!(caught >= 1);
        eprintln!("hoa_sh SASS audit: {}", audit.coverage_summary());
    }

    /// Kernel-contract constants: `Y_0^0` is 1 in N3D, the normalization is
    /// symmetric in `m`, and the trig table follows the documented layout.
    #[test]
    fn order7_norm_and_trig_tables_match_the_kernel_contract() {
        let norms = order7_norms();
        assert_eq!(norms[0], 1.0, "N3D Y_0^0 normalization");
        let mut idx = 0usize;
        for n in 0..=7usize {
            for m in -(n as isize)..=(n as isize) {
                let am = m.unsigned_abs();
                let sym = n * n + n + am;
                assert_eq!(
                    norms[idx].to_bits(),
                    norms[sym].to_bits(),
                    "norm symmetry n={n} m={m}"
                );
                assert!(norms[idx] > 0.0);
                idx += 1;
            }
        }
        assert_eq!(idx, HOA_SH_CH);

        let t = order7_trig(0.0, 0.0);
        assert_eq!(t[0].to_bits(), 0.0_f64.to_bits());
        for m in 1..=7 {
            assert_eq!(t[m].to_bits(), 1.0_f64.to_bits(), "cos(0)");
            assert_eq!(t[7 + m].to_bits(), 0.0_f64.to_bits(), "sin(0)");
        }
        let half_pi = std::f64::consts::FRAC_PI_2;
        let t = order7_trig(0.3, half_pi);
        assert_eq!(t[0].to_bits(), 1.0_f64.to_bits(), "sin(pi/2) clamps to 1");
        assert_eq!(t[1].to_bits(), 0.3_f64.cos().to_bits());
        assert_eq!(t[8].to_bits(), 0.3_f64.sin().to_bits());
    }
}
