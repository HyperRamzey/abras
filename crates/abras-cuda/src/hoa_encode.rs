//! GPU copy of the order-7 HOA per-bin encoder
//! (`abras_core::upmix::hoa_encode_bin_with_seeds`).
//!
//! `crates/abras-cuda/kernels/hoa_encode.cu` runs one thread per STFT bin and
//! replays the CPU encoder's per-bin sequence (SH evaluation, ambient
//! orthogonalisation, energy normalisation, primary + ambient assembly) with
//! explicit ordered IEEE operations. Every transcendental is host-precomputed
//! and shipped as data ([`HoaEncodeHost`]); the thread-per-bin mapping keeps
//! the channel-ascending reductions in the CPU's exact order, so the output is
//! bit-identical (`to_bits`) to the CPU reference.
//!
//! [`HoaEncodeGpu`] owns its own nvcc/NVRTC module (the same standalone pattern
//! as [`crate::hoa_sh`] and [`crate::hoa_bed_encode`]); the multi-arch zero-FMA
//! SASS audit is [`audit_multi_arch_hoa_encode_sass`].
//!
//! Host packing lives here so the core crate only builds the numeric tables:
//! [`HoaEncodeHost::bins`] precomputes the trig/scalar arrays the kernel reads.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::CudaDeviceInfo;

/// Embedded order-7 HOA encode kernel (`hoa_encode.cu`).
pub const KERNEL_HOA_ENCODE_CU: &str = include_str!("../kernels/hoa_encode.cu");

/// ACN channels of an order-7 HOA bus.
pub const HOA_ENCODE_CH: usize = 64;
/// Per-bin host trig table length (`x`, 7 cosines, 7 sines).
pub const HOA_ENCODE_TRIG: usize = 15;
/// Per-bin complex input count (`p_l`, `p_r`, `a_l`, `a_r`), re/im interleaved.
pub const HOA_ENCODE_IN: usize = 8;
/// Per-bin host scalar count (`e_in`, `e_ambient`, `a_energy`, cos, sin).
pub const HOA_ENCODE_SCALARS: usize = 5;
/// Seed rows (`left`, `right`, `fallback`).
pub const HOA_ENCODE_SEED_ROWS: usize = 3;

/// Threads per block (one thread per bin; 128 bins/block).
const HOA_ENCODE_THREADS: u32 = 128;

/// Host-precomputed tables for a batch of bins.
///
/// The caller fills these with the same expressions as the CPU reference:
/// `trig[b][0] = sin(el).clamp(-1,1)` (0 for the 2.0 upmixer), the seven
/// `cos(m*az)`/`sin(m*az)` pairs, and the scalars
/// `(e_in, e_ambient, a_energy, cos(phase), sin(phase))`.
#[derive(Clone, Debug)]
pub struct HoaEncodeHost {
    /// `[bins][15]` trig table.
    pub trig: Vec<f64>,
    /// `[bins][8]` complex inputs `p_l, p_r, a_l, a_r` (re, im).
    pub in8: Vec<f64>,
    /// `[bins][5]` scalars.
    pub scalars: Vec<f64>,
    /// `[3][64]` seed rows (`left`, `right`, `fallback`).
    pub seeds: [f64; HOA_ENCODE_SEED_ROWS * HOA_ENCODE_CH],
}

impl HoaEncodeHost {
    /// Empty batch (all tables empty, zero seeds). `[f64; 192]` has no std
    /// `Default`, so the seed array is spelled out here.
    pub fn empty() -> Self {
        Self {
            trig: Vec::new(),
            in8: Vec::new(),
            scalars: Vec::new(),
            seeds: [0.0; HOA_ENCODE_SEED_ROWS * HOA_ENCODE_CH],
        }
    }

    /// Number of bins in this batch (derived from the trig table).
    pub fn bins(&self) -> usize {
        self.trig.len() / HOA_ENCODE_TRIG
    }
}

/// Device output of one encode batch.
#[derive(Clone, Debug)]
pub struct HoaEncodeOut {
    /// `[bins][64]` real part of the encoded SH frames.
    pub sh_re: Vec<f64>,
    /// `[bins][64]` imaginary part.
    pub sh_im: Vec<f64>,
    /// `[bins]` per-bin `sum |sh|^2` in channel-ascending order.
    pub e_sh: Vec<f64>,
    /// Full-field diagnostics, present only when `write_all` was requested.
    pub full: Option<HoaEncodeFull>,
}

/// Full per-bin fields, for parity tests only.
#[derive(Clone, Debug)]
pub struct HoaEncodeFull {
    pub amb_re: Vec<f64>,
    pub amb_im: Vec<f64>,
    pub prim_re: Vec<f64>,
    pub prim_im: Vec<f64>,
    pub dir_sh: Vec<f64>,
}

/// Test-only ablation of the HOA encode kernel.
///
/// Diagnostic API for the parity test, the same pattern as
/// [`crate::hoa_sh::HoaShSabotage`]: the selected variant recompiles the kernel
/// with a perturbation and returns the perturbed result, so the bit-exact
/// special-bin harness can be shown red. Never selected by production code.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoaEncodeSabotage {
    /// Unperturbed kernel.
    None,
    /// Replace the ambient-accumulator zero-init with a poison value (the
    /// deterministic stand-in for deleting it).
    SkipAmbientZeroInit,
}

impl HoaEncodeSabotage {
    fn define(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::SkipAmbientZeroInit => {
                Some("#define ABRAS_HOA_ENCODE_SABOTAGE_SKIP_ZERO_INIT 1\n")
            }
        }
    }
}

/// Lazily initialized process-wide GPU HOA encoder.
pub struct HoaEncodeGpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    func: CudaFunction,
    arch: String,
    info: CudaDeviceInfo,
}

impl HoaEncodeGpu {
    /// Compile and load the production (unperturbed) kernel on device 0.
    pub fn new() -> Result<Self, String> {
        Self::with_module_source(KERNEL_HOA_ENCODE_CU, "hoa_encode")
    }

    /// Compile and load `source` under `tag` on device 0.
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
            .load_function("abras_hoa_encode")
            .map_err(|e| format!("load abras_hoa_encode: {e}"))?;
        let stream = ctx.default_stream();
        Ok(Self {
            ctx,
            stream,
            func,
            arch,
            info,
        })
    }

    /// Process-wide instance, compiled once. A failed init is cached too.
    pub fn shared() -> Result<Arc<Self>, String> {
        static SHARED: OnceLock<Result<Arc<HoaEncodeGpu>, String>> = OnceLock::new();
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

    /// Encode a batch of bins.
    ///
    /// `host` carries the precomputed tables; `bins` must match the table
    /// lengths. `max_order` is 7 in production and 6 for the drop-order7
    /// sabotage leg. `write_all` additionally returns the ambient, primary and
    /// `dir_sh` fields (parity tests only); production reads
    /// [`HoaEncodeOut::sh_re`]/[`HoaEncodeOut::sh_im`]/[`HoaEncodeOut::e_sh`].
    ///
    /// # Panics
    /// Never for validated shapes; invalid shapes return `Err`.
    pub fn encode(
        &self,
        host: &HoaEncodeHost,
        bins: usize,
        max_order: usize,
        write_all: bool,
    ) -> Result<HoaEncodeOut, String> {
        self.encode_with(&self.func, host, bins, max_order, write_all)
    }

    /// Test-only: encode through a freshly compiled perturbed kernel. See
    /// [`HoaEncodeSabotage`]; never used by production code.
    #[doc(hidden)]
    pub fn encode_with_sabotage(
        &self,
        host: &HoaEncodeHost,
        bins: usize,
        max_order: usize,
        write_all: bool,
        mode: HoaEncodeSabotage,
    ) -> Result<HoaEncodeOut, String> {
        let Some(define) = mode.define() else {
            return self.encode(host, bins, max_order, write_all);
        };
        let source = format!("{define}{KERNEL_HOA_ENCODE_CU}");
        let ptx = crate::compile_cu_to_ptx("hoa_encode_sabotage", &source, &self.arch, false)?;
        let module = self
            .ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("load sabotaged hoa_encode module: {e}"))?;
        let func = module
            .load_function("abras_hoa_encode")
            .map_err(|e| format!("load sabotaged abras_hoa_encode: {e}"))?;
        self.encode_with(&func, host, bins, max_order, write_all)
    }

    /// Launch `func` for a validated batch.
    fn encode_with(
        &self,
        func: &CudaFunction,
        host: &HoaEncodeHost,
        bins: usize,
        max_order: usize,
        write_all: bool,
    ) -> Result<HoaEncodeOut, String> {
        validate_encode_shapes(host, bins, max_order)?;
        let elems = bins
            .checked_mul(HOA_ENCODE_CH)
            .ok_or_else(|| "HOA encode output size overflow".to_string())?;

        let d_trig = self
            .stream
            .clone_htod(&host.trig)
            .map_err(|e| format!("htod hoa encode trig: {e}"))?;
        let d_in8 = self
            .stream
            .clone_htod(&host.in8)
            .map_err(|e| format!("htod hoa encode inputs: {e}"))?;
        let d_scalars = self
            .stream
            .clone_htod(&host.scalars)
            .map_err(|e| format!("htod hoa encode scalars: {e}"))?;
        let d_seeds = self
            .stream
            .clone_htod(&host.seeds)
            .map_err(|e| format!("htod hoa encode seeds: {e}"))?;
        let d_norms = self
            .stream
            .clone_htod(&crate::hoa_sh::order7_norms())
            .map_err(|e| format!("htod hoa encode norms: {e}"))?;
        let mut d_sh_re = self
            .stream
            .alloc_zeros::<f64>(elems)
            .map_err(|e| format!("alloc hoa encode sh_re: {e}"))?;
        let mut d_sh_im = self
            .stream
            .alloc_zeros::<f64>(elems)
            .map_err(|e| format!("alloc hoa encode sh_im: {e}"))?;
        let mut d_e_sh = self
            .stream
            .alloc_zeros::<f64>(bins)
            .map_err(|e| format!("alloc hoa encode e_sh: {e}"))?;
        // The full-field arrays are always passed; `write_all` keeps the device
        // stores out of the production path. One dummy element each when off.
        let aux_len = if write_all { elems } else { 1 };
        let mut d_amb_re = self
            .stream
            .alloc_zeros::<f64>(aux_len)
            .map_err(|e| format!("alloc hoa encode amb_re: {e}"))?;
        let mut d_amb_im = self
            .stream
            .alloc_zeros::<f64>(aux_len)
            .map_err(|e| format!("alloc hoa encode amb_im: {e}"))?;
        let mut d_prim_re = self
            .stream
            .alloc_zeros::<f64>(aux_len)
            .map_err(|e| format!("alloc hoa encode prim_re: {e}"))?;
        let mut d_prim_im = self
            .stream
            .alloc_zeros::<f64>(aux_len)
            .map_err(|e| format!("alloc hoa encode prim_im: {e}"))?;
        let mut d_dir = self
            .stream
            .alloc_zeros::<f64>(aux_len)
            .map_err(|e| format!("alloc hoa encode dir_sh: {e}"))?;

        let cfg = LaunchConfig {
            grid_dim: ((bins as u32).div_ceil(HOA_ENCODE_THREADS), 1, 1),
            block_dim: (HOA_ENCODE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let bins_i = bins as i32;
        let order_i = max_order as i32;
        let write_all_i = i32::from(write_all);
        let mut b = self.stream.launch_builder(func);
        b.arg(&d_trig)
            .arg(&d_norms)
            .arg(&d_in8)
            .arg(&d_scalars)
            .arg(&d_seeds)
            .arg(&mut d_sh_re)
            .arg(&mut d_sh_im)
            .arg(&mut d_e_sh)
            .arg(&mut d_amb_re)
            .arg(&mut d_amb_im)
            .arg(&mut d_prim_re)
            .arg(&mut d_prim_im)
            .arg(&mut d_dir)
            .arg(&bins_i)
            .arg(&order_i)
            .arg(&write_all_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_hoa_encode: {e}"))?;

        let sh_re = self
            .stream
            .clone_dtoh(&d_sh_re)
            .map_err(|e| format!("dtoh hoa encode sh_re: {e}"))?;
        let sh_im = self
            .stream
            .clone_dtoh(&d_sh_im)
            .map_err(|e| format!("dtoh hoa encode sh_im: {e}"))?;
        let e_sh = self
            .stream
            .clone_dtoh(&d_e_sh)
            .map_err(|e| format!("dtoh hoa encode e_sh: {e}"))?;
        let full = if write_all {
            Some(HoaEncodeFull {
                amb_re: self
                    .stream
                    .clone_dtoh(&d_amb_re)
                    .map_err(|e| format!("dtoh hoa encode amb_re: {e}"))?,
                amb_im: self
                    .stream
                    .clone_dtoh(&d_amb_im)
                    .map_err(|e| format!("dtoh hoa encode amb_im: {e}"))?,
                prim_re: self
                    .stream
                    .clone_dtoh(&d_prim_re)
                    .map_err(|e| format!("dtoh hoa encode prim_re: {e}"))?,
                prim_im: self
                    .stream
                    .clone_dtoh(&d_prim_im)
                    .map_err(|e| format!("dtoh hoa encode prim_im: {e}"))?,
                dir_sh: self
                    .stream
                    .clone_dtoh(&d_dir)
                    .map_err(|e| format!("dtoh hoa encode dir_sh: {e}"))?,
            })
        } else {
            None
        };
        Ok(HoaEncodeOut {
            sh_re,
            sh_im,
            e_sh,
            full,
        })
    }
}

/// Validate a batch against the kernel's shape and indexing contract.
fn validate_encode_shapes(
    host: &HoaEncodeHost,
    bins: usize,
    max_order: usize,
) -> Result<(), String> {
    if bins == 0 {
        return Err("HOA encode requires bins > 0".into());
    }
    if max_order > 7 {
        return Err(format!("HOA encode max_order {max_order} exceeds 7"));
    }
    let trig_need = bins
        .checked_mul(HOA_ENCODE_TRIG)
        .ok_or_else(|| "HOA encode trig table size overflow".to_string())?;
    if host.trig.len() != trig_need {
        return Err(format!(
            "HOA encode trig has {} entries, expected {trig_need} (bins * {HOA_ENCODE_TRIG})",
            host.trig.len()
        ));
    }
    let in_need = bins
        .checked_mul(HOA_ENCODE_IN)
        .ok_or_else(|| "HOA encode input size overflow".to_string())?;
    if host.in8.len() != in_need {
        return Err(format!(
            "HOA encode inputs have {} entries, expected {in_need} (bins * {HOA_ENCODE_IN})",
            host.in8.len()
        ));
    }
    let scalar_need = bins
        .checked_mul(HOA_ENCODE_SCALARS)
        .ok_or_else(|| "HOA encode scalar table size overflow".to_string())?;
    if host.scalars.len() != scalar_need {
        return Err(format!(
            "HOA encode scalars have {} entries, expected {scalar_need} (bins * \
             {HOA_ENCODE_SCALARS})",
            host.scalars.len()
        ));
    }
    let out_need = bins
        .checked_mul(HOA_ENCODE_CH)
        .ok_or_else(|| "HOA encode output size overflow".to_string())?;
    if out_need > i32::MAX as usize || bins > i32::MAX as usize {
        return Err("HOA encode batch exceeds the kernel's i32 indexing".into());
    }
    Ok(())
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

/// Compile and audit the order-7 HOA encode kernel across every architecture
/// the installed `nvcc` accepts.
///
/// `abras_hoa_encode` is scalar `f64`: zero `fma.rn` PTX, zero contracted
/// FMA/MAD in SASS under the `ieee_div_sqrt` policy (the only DFMAs are ptxas'
/// correctly-rounded `div.rn.f64` / `sqrt.rn.f64` expansion of the kernel's
/// `__ddiv_rn` / `__dsqrt_rn` operations; removing them from a scratch copy
/// drops the SASS DFMA count 99 -> 0), the body present, and no Tensor Core
/// opcodes on any target.
pub fn audit_multi_arch_hoa_encode_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module(
        "hoa_encode",
        KERNEL_HOA_ENCODE_CU,
        &["abras_hoa_encode"],
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shape validation is device-free and must reject every mismatch.
    #[test]
    fn encode_shape_validation_rejects_bad_batches() {
        let mut host = HoaEncodeHost::empty();
        assert!(validate_encode_shapes(&host, 0, 7).is_err());
        assert!(validate_encode_shapes(&host, 1, 7).is_err());
        host.trig = vec![0.0; HOA_ENCODE_TRIG];
        host.in8 = vec![0.0; HOA_ENCODE_IN];
        host.scalars = vec![0.0; HOA_ENCODE_SCALARS];
        assert!(validate_encode_shapes(&host, 1, 7).is_ok());
        assert!(validate_encode_shapes(&host, 1, 8).is_err());
        assert!(validate_encode_shapes(&host, 2, 7).is_err());
        let mut bad = host.clone();
        bad.seeds[0] = f64::NAN;
        assert!(
            validate_encode_shapes(&bad, 1, 7).is_ok(),
            "seed values are data, not shapes"
        );
    }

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
            panic!("{test_name}: nvcc toolchain unavailable and ABRAS_REQUIRE_CUDA_TESTS is set");
        }
        eprintln!("{test_name}: nvcc toolchain unavailable, skipping (loud)");
        false
    }

    /// The multi-arch audit compiles the real kernel and proves zero contracted
    /// FMA across every target the toolkit accepts.
    #[test]
    fn hoa_encode_sass_audit_is_zero_fma() {
        if !nvcc_or_skip("hoa_encode_sass_audit_is_zero_fma") {
            return;
        }
        let audit = audit_multi_arch_hoa_encode_sass().expect("multi-arch hoa_encode SASS audit");
        assert!(!audit.reports.is_empty(), "no architecture audited");
        for report in &audit.reports {
            assert!(
                report.sass_instructions > 5,
                "hoa_encode on {} produced suspiciously few SASS instructions: {}",
                report.arch,
                report.sass_instructions
            );
            assert!(
                report.mma_opcodes.is_empty(),
                "hoa_encode on {} is scalar but emitted Tensor Core opcodes {:?}",
                report.arch,
                report.mma_opcodes
            );
        }
        eprintln!("hoa_encode SASS audit: {}", audit.coverage_summary());
    }
}
