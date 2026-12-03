//! GPU copy of the order-7 HOA bed encode: the transpose of
//! `abras_core::hoa::HoaBedDecoder::decode_interleaved`.
//!
//! The CPU reference lives in `abras_core::gpu_hoa::hoa_bed_encode_cpu` (the
//! module that dispatches this kernel). With the same `[feed][acn]` weight
//! rows, the kernel computes
//!
//! ```text
//! out[frame][c] = sum over feeds s ascending of
//!                 (w[s][c] != 0.0 ? w[s][c] * in[s][frame] : skip)
//! ```
//!
//! one thread per `(frame, ACN channel)`, with ordered IEEE operations and the
//! zero-weight skip that keeps `0.0 * NaN` out of the accumulator. The
//! multi-arch zero-FMA SASS audit is [`audit_multi_arch_hoa_bed_encode_sass`].
//!
//! [`HoaBedEncodeGpu`] owns its own nvcc/NVRTC module (same standalone pattern
//! as [`crate::hoa_sh`]), so this kernel needs no [`crate::AbrasCudaRuntime`]
//! field or `ALL_CUDA_KERNELS` registration to be usable and audited.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::CudaDeviceInfo;

/// Embedded order-7 HOA bed encode kernel (`hoa_bed_encode.cu`).
pub const KERNEL_HOA_BED_ENCODE_CU: &str = include_str!("../kernels/hoa_bed_encode.cu");

/// ACN channels of an order-7 HOA bus.
pub const HOA_BED_ENCODE_CH: usize = 64;

/// Threads per block (one thread per output frame/channel sample).
const HOA_BED_ENCODE_THREADS: u32 = 128;

/// Lazily initialized process-wide GPU bed encoder.
pub struct HoaBedEncodeGpu {
    stream: Arc<CudaStream>,
    /// Keeps the compiled module alive; `CudaFunction` also holds an `Arc` to it.
    func: CudaFunction,
    arch: String,
    info: CudaDeviceInfo,
}

impl HoaBedEncodeGpu {
    /// Compile and load the kernel on device 0.
    pub fn new() -> Result<Self, String> {
        let info = crate::cuda_device_info().ok_or_else(|| "no CUDA GPU detected".to_string())?;
        let ctx = CudaContext::new(info.index)
            .map_err(|e| format!("failed to create CUDA context: {e}"))?;
        // SAFETY: every buffer this module allocates is used only on the single
        // default stream below and is never captured into a graph, so no
        // cross-stream synchronization is required (same reasoning as
        // `AbrasCudaRuntime::init`).
        unsafe { ctx.disable_event_tracking() };
        let arch = resolve_arch(&info)?;
        let ptx =
            crate::compile_cu_to_ptx("hoa_bed_encode", KERNEL_HOA_BED_ENCODE_CU, &arch, false)?;
        let module = ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("failed to load hoa_bed_encode PTX module ({arch}): {e}"))?;
        let func = module
            .load_function("abras_hoa_bed_encode")
            .map_err(|e| format!("load abras_hoa_bed_encode: {e}"))?;
        let stream = ctx.default_stream();
        Ok(Self {
            stream,
            func,
            arch,
            info,
        })
    }

    /// Process-wide instance, compiled once. A failed init is cached too.
    pub fn shared() -> Result<Arc<Self>, String> {
        static SHARED: OnceLock<Result<Arc<HoaBedEncodeGpu>, String>> = OnceLock::new();
        match SHARED.get_or_init(|| Self::new().map(Arc::new)) {
            Ok(gpu) => Ok(Arc::clone(gpu)),
            Err(e) => Err(e.clone()),
        }
    }

    /// The `nvcc -arch` target this module was compiled for.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Device name and compute capability.
    pub fn device(&self) -> &CudaDeviceInfo {
        &self.info
    }

    /// Encode `frames` feed blocks into interleaved ACN/N3D frames.
    ///
    /// `weights` is `[feed][acn]` row-major (`feeds * 64` doubles), `input` is
    /// `[feed][frame]` row-major (`feeds * frames` doubles), and the result is
    /// `[frame][acn]` row-major (`frames * 64` doubles). `terms` is the number
    /// of leading feeds accumulated (`feeds` in production; the sabotage leg
    /// passes `feeds - 1`). Bit-identical to
    /// `abras_core::gpu_hoa::hoa_bed_encode_cpu`.
    pub fn encode(
        &self,
        weights: &[f64],
        input: &[f64],
        frames: usize,
        feeds: usize,
        terms: usize,
    ) -> Result<Vec<f64>, String> {
        let out_need = validate_encode_shapes(
            weights.len(),
            input.len(),
            frames,
            feeds,
            terms,
            HOA_BED_ENCODE_CH,
        )?;

        let d_w = self
            .stream
            .clone_htod(weights)
            .map_err(|e| format!("htod hoa bed encode weights: {e}"))?;
        let d_in = self
            .stream
            .clone_htod(input)
            .map_err(|e| format!("htod hoa bed encode input: {e}"))?;
        let mut d_out = self
            .stream
            .alloc_zeros::<f64>(out_need)
            .map_err(|e| format!("alloc hoa bed encode output: {e}"))?;

        let cfg = LaunchConfig {
            grid_dim: ((out_need as u32).div_ceil(HOA_BED_ENCODE_THREADS), 1, 1),
            block_dim: (HOA_BED_ENCODE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let frames_i = frames as i32;
        let feeds_i = feeds as i32;
        let terms_i = terms as i32;
        let mut b = self.stream.launch_builder(&self.func);
        b.arg(&d_w)
            .arg(&d_in)
            .arg(&mut d_out)
            .arg(&frames_i)
            .arg(&feeds_i)
            .arg(&terms_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_hoa_bed_encode: {e}"))?;

        self.stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh hoa bed encode output: {e}"))
    }
}

/// Validate the encode shapes and return `frames * channels`, the output length.
///
/// Pure and device-free so the rejection paths are testable without a GPU.
fn validate_encode_shapes(
    weights_len: usize,
    input_len: usize,
    frames: usize,
    feeds: usize,
    terms: usize,
    channels: usize,
) -> Result<usize, String> {
    if feeds == 0 {
        return Err("HOA bed encode requires feeds > 0".into());
    }
    if frames == 0 {
        return Err("HOA bed encode requires frames > 0".into());
    }
    if terms == 0 || terms > feeds {
        return Err(format!(
            "HOA bed encode terms must be 1..={feeds}, got {terms}"
        ));
    }
    let weight_need = feeds
        .checked_mul(channels)
        .ok_or_else(|| "HOA bed encode feed count overflow".to_string())?;
    if weights_len != weight_need {
        return Err(format!(
            "HOA bed encode weights have {weights_len} entries, expected {weight_need} \
             (feeds * {channels})"
        ));
    }
    let input_need = feeds
        .checked_mul(frames)
        .ok_or_else(|| "HOA bed encode feed block size overflow".to_string())?;
    if input_len != input_need {
        return Err(format!(
            "HOA bed encode input has {input_len} entries, expected {input_need} (feeds * frames)"
        ));
    }
    let out_need = frames
        .checked_mul(channels)
        .ok_or_else(|| "HOA bed encode output size overflow".to_string())?;
    if out_need > i32::MAX as usize {
        return Err("HOA bed encode output exceeds the kernel's i32 indexing".into());
    }
    if frames > i32::MAX as usize {
        return Err("HOA bed encode frame count exceeds the kernel's i32 indexing".into());
    }
    Ok(out_need)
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

/// Compile and audit the order-7 HOA bed encode kernel (`hoa_bed_encode.cu`)
/// across every architecture the installed `nvcc` accepts.
///
/// `abras_hoa_bed_encode` is scalar `f64`: zero `fma.rn` PTX, zero contracted
/// FMA/MAD in SASS (ordered `__dmul_rn`/`__dadd_rn` only; no division or
/// square root), the body present, and no Tensor Core opcodes on any target.
pub fn audit_multi_arch_hoa_bed_encode_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module(
        "hoa_bed_encode",
        KERNEL_HOA_BED_ENCODE_CU,
        &["abras_hoa_bed_encode"],
        false,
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
    /// as the kernels registered in `ALL_CUDA_KERNELS`.
    #[test]
    fn hoa_bed_encode_kernel_passes_real_nvcc_fmad_false_and_zero_fma_sass() {
        if !nvcc_or_skip("hoa_bed_encode_kernel_passes_real_nvcc_fmad_false_and_zero_fma_sass") {
            return;
        }
        let audit = audit_multi_arch_hoa_bed_encode_sass()
            .expect("hoa_bed_encode must compile with --fmad=false and emit 0 contracted FMA/MAD");
        assert!(!audit.reports.is_empty(), "no architecture audited");
        for report in &audit.reports {
            assert!(
                report.sass_instructions > 5,
                "hoa_bed_encode on {} produced suspiciously few SASS instructions: {}",
                report.arch,
                report.sass_instructions
            );
            assert!(
                report.mma_opcodes.is_empty(),
                "hoa_bed_encode on {} is scalar but emitted Tensor Core opcodes {:?}",
                report.arch,
                report.mma_opcodes
            );
        }
        eprintln!("hoa_bed_encode SASS audit: {}", audit.coverage_summary());
    }

    /// Shape validation is pure and must reject every malformed call before a
    /// device buffer is touched.
    #[test]
    fn encode_shape_validation_rejects_malformed_calls() {
        let ch = HOA_BED_ENCODE_CH;
        assert_eq!(
            validate_encode_shapes(2 * ch, 2 * 7, 7, 2, 2, ch),
            Ok(7 * ch)
        );
        assert!(validate_encode_shapes(2 * ch, 2 * 7, 0, 2, 2, ch).is_err());
        assert!(validate_encode_shapes(2 * ch, 2 * 7, 7, 0, 1, ch).is_err());
        assert!(validate_encode_shapes(2 * ch, 2 * 7, 7, 2, 0, ch).is_err());
        assert!(validate_encode_shapes(2 * ch, 2 * 7, 7, 2, 3, ch).is_err());
        assert!(validate_encode_shapes(2 * ch - 1, 2 * 7, 7, 2, 2, ch).is_err());
        assert!(validate_encode_shapes(2 * ch, 2 * 7 - 1, 7, 2, 2, ch).is_err());
        assert!(validate_encode_shapes(usize::MAX, usize::MAX, 7, 2, 2, ch).is_err());
    }
}
