//! W2-E-2: device green-function projection and RHS for the BEM reciprocal solve.
//!
//! `crates/abras-cuda/kernels/bem_rhs.cu` carries five scalar `f64` kernels:
//!
//! - `abras_bem_green_project` — one block per source; the production kernel for
//!   [`solve_reciprocal_hrtfs_impl`](abras_core) behind `ABRAS_BEM_DEVICE_RHS=1`.
//!   Fixed two-level tree reduction over `j`, then the CHIEF terms ascending and
//!   `c_div` in thread 0. The tree reassociates the CPU's ascending sum, so the
//!   contract is relative with an absolute floor, never `to_bits`.
//! - `abras_bem_chief_weights` — `w_m = alpha * sum_j conj(C_{m,j}) * q_j`, one
//!   block per CHIEF row; same reduction contract.
//! - `abras_bem_green_rhs` / `abras_bem_chief_rhs` — the `solve_direct_hrtf` RHS
//!   fill and CHIEF accumulation, one thread per element. These are **not wired
//!   into `solve_direct_hrtf`** (verify-only caller); the core parity test drives
//!   them directly. Bit-exact modulo the device trig, gate `max_ulp <= 4`.
//! - `abras_bem_green_probe` — one green value per thread, for the accuracy grid.
//!
//! Every non-trigonometric operation is an ordered IEEE intrinsic; the trig is the
//! same Cody-Waite + fdlibm path as `bem_assemble.cu` (no libdevice
//! sin/cos/sincos, no `MUFU.SIN`/`MUFU.COS` on any target — [`audit_multi_arch_bem_rhs_sass`]
//! and the MUFU census test enforce it).

use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::CudaDeviceInfo;

/// Embedded W2-E-2 BEM RHS / projection kernel (`bem_rhs.cu`).
pub const KERNEL_BEM_RHS_CU: &str = include_str!("../kernels/bem_rhs.cu");

/// Threads per block. The kernel's reduction tree is hard-wired to 256 threads
/// (8 warps) so the accumulation order is identical on every launch.
pub const BEM_RHS_THREADS: u32 = 256;

/// Largest `|kr|` the Cody-Waite reduction is exact for; the host validates
/// `k * (max|c| + max|r_src|)` against it and refuses the device path otherwise.
pub const BEM_RHS_MAX_KR: f64 = 1_048_576.0; // 2^20

/// CHIEF row inputs for one projection: points (`3*nc`) plus the `nc x n`
/// adjoint matrix rows (`mat_re`/`mat_im`) and the CPU's `chief_alpha`.
#[derive(Clone, Copy)]
pub struct BemChiefArgs<'a> {
    pub points: &'a [f64],
    pub mat_re: &'a [f64],
    pub mat_im: &'a [f64],
    pub alpha: f64,
}

/// `solve_direct_hrtf` CHIEF inputs: the `nc x n` adjoint rows and the
/// host-precomputed `g_int = alpha * G(x_m, r_src)` values (<= 12).
#[derive(Clone, Copy)]
pub struct BemChiefRhs<'a> {
    pub mat_re: &'a [f64],
    pub mat_im: &'a [f64],
    pub g_re: &'a [f64],
    pub g_im: &'a [f64],
}

/// One reciprocal projection: `H(r_s) = c_div(sum_j q_j G(y_j, r_s) +
/// sum_m w_m G(x_m, r_s), G(0, r_s))` for every source.
#[derive(Clone, Copy)]
pub struct BemRhsArgs<'a> {
    pub n: usize,
    /// `3n` centroid coordinates.
    pub centroids: &'a [f64],
    pub k: f64,
    pub q_re: &'a [f64],
    pub q_im: &'a [f64],
    pub chief: Option<BemChiefArgs<'a>>,
    /// `3*ns` source coordinates.
    pub sources: &'a [f64],
}

struct BemRhsFuncs {
    project: CudaFunction,
    chief_weights: CudaFunction,
    green_rhs: CudaFunction,
    chief_rhs: CudaFunction,
    green_probe: CudaFunction,
}

/// Lazily initialized process-wide W2-E-2 GPU module.
pub struct BemRhsGpu {
    stream: Arc<CudaStream>,
    funcs: BemRhsFuncs,
    arch: String,
    info: CudaDeviceInfo,
}

impl BemRhsGpu {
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
        let ptx = crate::compile_cu_to_ptx("bem_rhs", KERNEL_BEM_RHS_CU, &arch, false)?;
        let module = ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("failed to load bem_rhs PTX module ({arch}): {e}"))?;
        let load = |name: &str| -> Result<CudaFunction, String> {
            module
                .load_function(name)
                .map_err(|e| format!("load {name}: {e}"))
        };
        let funcs = BemRhsFuncs {
            project: load("abras_bem_green_project")?,
            chief_weights: load("abras_bem_chief_weights")?,
            green_rhs: load("abras_bem_green_rhs")?,
            chief_rhs: load("abras_bem_chief_rhs")?,
            green_probe: load("abras_bem_green_probe")?,
        };
        let stream = ctx.default_stream();
        Ok(Self {
            stream,
            funcs,
            arch,
            info,
        })
    }

    /// Process-wide instance, compiled once. A failed init is cached too, so a
    /// GPU-less host does not retry `nvcc` on every call.
    pub fn shared() -> Result<Arc<Self>, String> {
        static SHARED: OnceLock<Result<Arc<BemRhsGpu>, String>> = OnceLock::new();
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

    /// Reciprocal projection for every source in `args`.
    ///
    /// Returns `(re, im)` of `sources.len() / 3` HRTFs. On success the core
    /// records a `bem-rhs` GPU stage; a shape/envelope rejection is an `Err` the
    /// caller turns into a recorded CPU fallback.
    pub fn project(&self, args: &BemRhsArgs<'_>) -> Result<(Vec<f64>, Vec<f64>), String> {
        validate_project(args)?;
        let n = args.n;
        let ns = args.sources.len() / 3;
        let nc = args.chief.as_ref().map_or(0, |c| c.points.len() / 3);
        let d_cen = self
            .stream
            .clone_htod(args.centroids)
            .map_err(|e| format!("htod bem_rhs centroids: {e}"))?;
        let d_qr = self
            .stream
            .clone_htod(args.q_re)
            .map_err(|e| format!("htod bem_rhs q_re: {e}"))?;
        let d_qi = self
            .stream
            .clone_htod(args.q_im)
            .map_err(|e| format!("htod bem_rhs q_im: {e}"))?;
        let d_src = self
            .stream
            .clone_htod(args.sources)
            .map_err(|e| format!("htod bem_rhs sources: {e}"))?;

        // CHIEF path: upload the dense rows, run the weights kernel, reuse the
        // resulting `w_m`. Dummy allocations keep the argument list fixed.
        let (d_cw_re, d_cw_im, d_cpt) = match args.chief.as_ref() {
            Some(chief) => {
                let d_cm_re = self
                    .stream
                    .clone_htod(chief.mat_re)
                    .map_err(|e| format!("htod bem_rhs chief_re: {e}"))?;
                let d_cm_im = self
                    .stream
                    .clone_htod(chief.mat_im)
                    .map_err(|e| format!("htod bem_rhs chief_im: {e}"))?;
                let mut d_w_re = self
                    .stream
                    .alloc_zeros::<f64>(nc)
                    .map_err(|e| format!("alloc bem_rhs chief_w_re: {e}"))?;
                let mut d_w_im = self
                    .stream
                    .alloc_zeros::<f64>(nc)
                    .map_err(|e| format!("alloc bem_rhs chief_w_im: {e}"))?;
                let cfg = LaunchConfig {
                    grid_dim: (nc as u32, 1, 1),
                    block_dim: (BEM_RHS_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n_i, nc_i) = (n as i32, nc as i32);
                let alpha = chief.alpha;
                let mut b = self.stream.launch_builder(&self.funcs.chief_weights);
                b.arg(&d_cm_re)
                    .arg(&d_cm_im)
                    .arg(&d_qr)
                    .arg(&d_qi)
                    .arg(&alpha)
                    .arg(&n_i)
                    .arg(&nc_i)
                    .arg(&mut d_w_re)
                    .arg(&mut d_w_im);
                unsafe { b.launch(cfg) }
                    .map_err(|e| format!("launch abras_bem_chief_weights: {e}"))?;
                let d_cpt = self
                    .stream
                    .clone_htod(chief.points)
                    .map_err(|e| format!("htod bem_rhs chief points: {e}"))?;
                (d_w_re, d_w_im, d_cpt)
            }
            None => {
                let d_w_re = self
                    .stream
                    .alloc_zeros::<f64>(1)
                    .map_err(|e| format!("alloc bem_rhs dummy w_re: {e}"))?;
                let d_w_im = self
                    .stream
                    .alloc_zeros::<f64>(1)
                    .map_err(|e| format!("alloc bem_rhs dummy w_im: {e}"))?;
                let d_cpt = self
                    .stream
                    .alloc_zeros::<f64>(1)
                    .map_err(|e| format!("alloc bem_rhs dummy cpt: {e}"))?;
                (d_w_re, d_w_im, d_cpt)
            }
        };

        let mut d_out_re = self
            .stream
            .alloc_zeros::<f64>(ns)
            .map_err(|e| format!("alloc bem_rhs out_re: {e}"))?;
        let mut d_out_im = self
            .stream
            .alloc_zeros::<f64>(ns)
            .map_err(|e| format!("alloc bem_rhs out_im: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: (ns as u32, 1, 1),
            block_dim: (BEM_RHS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n_i, nc_i) = (n as i32, nc as i32);
        let k = args.k;
        let mut b = self.stream.launch_builder(&self.funcs.project);
        b.arg(&d_cen)
            .arg(&d_qr)
            .arg(&d_qi)
            .arg(&d_cw_re)
            .arg(&d_cw_im)
            .arg(&d_cpt)
            .arg(&d_src)
            .arg(&k)
            .arg(&n_i)
            .arg(&nc_i)
            .arg(&mut d_out_re)
            .arg(&mut d_out_im);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_bem_green_project: {e}"))?;

        let out_re = self
            .stream
            .clone_dtoh(&d_out_re)
            .map_err(|e| format!("dtoh bem_rhs out_re: {e}"))?;
        let out_im = self
            .stream
            .clone_dtoh(&d_out_im)
            .map_err(|e| format!("dtoh bem_rhs out_im: {e}"))?;
        Ok((out_re, out_im))
    }

    /// `solve_direct_hrtf`'s RHS: green fill plus the CHIEF accumulation.
    ///
    /// `g_re`/`g_im` are the host-precomputed `g_int = alpha * G(x_m, r_src)`
    /// values (<= 12), exactly as the CPU builds them. Verification-path only.
    pub fn green_rhs_with_chief(
        &self,
        centroids: &[f64],
        k: f64,
        r_src: [f64; 3],
        chief: Option<BemChiefRhs<'_>>,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = centroids.len() / 3;
        if n == 0 || centroids.len() != 3 * n {
            return Err("bem_rhs green_rhs: centroid length must be 3*n".into());
        }
        validate_envelope(k, centroids, &r_src, n, 1)?;
        let d_cen = self
            .stream
            .clone_htod(centroids)
            .map_err(|e| format!("htod bem_rhs rhs centroids: {e}"))?;
        let mut d_rhs_re = self
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc bem_rhs rhs_re: {e}"))?;
        let mut d_rhs_im = self
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc bem_rhs rhs_im: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(BEM_RHS_THREADS), 1, 1),
            block_dim: (BEM_RHS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let (y0, y1, y2) = (r_src[0], r_src[1], r_src[2]);
        let n_i = n as i32;
        let mut b = self.stream.launch_builder(&self.funcs.green_rhs);
        b.arg(&d_cen)
            .arg(&k)
            .arg(&y0)
            .arg(&y1)
            .arg(&y2)
            .arg(&n_i)
            .arg(&mut d_rhs_re)
            .arg(&mut d_rhs_im);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_bem_green_rhs: {e}"))?;

        if let Some(chief) = chief {
            let (mat_re, mat_im) = (chief.mat_re, chief.mat_im);
            let (g_re, g_im) = (chief.g_re, chief.g_im);
            let nc = g_re.len();
            if nc == 0 || mat_re.len() != nc * n || mat_im.len() != nc * n || g_im.len() != nc {
                return Err("bem_rhs chief_rhs: shape mismatch".into());
            }
            let d_cm_re = self
                .stream
                .clone_htod(mat_re)
                .map_err(|e| format!("htod bem_rhs rhs chief_re: {e}"))?;
            let d_cm_im = self
                .stream
                .clone_htod(mat_im)
                .map_err(|e| format!("htod bem_rhs rhs chief_im: {e}"))?;
            let d_g_re = self
                .stream
                .clone_htod(g_re)
                .map_err(|e| format!("htod bem_rhs rhs g_re: {e}"))?;
            let d_g_im = self
                .stream
                .clone_htod(g_im)
                .map_err(|e| format!("htod bem_rhs rhs g_im: {e}"))?;
            let nc_i = nc as i32;
            let mut b = self.stream.launch_builder(&self.funcs.chief_rhs);
            b.arg(&d_cm_re)
                .arg(&d_cm_im)
                .arg(&d_g_re)
                .arg(&d_g_im)
                .arg(&n_i)
                .arg(&nc_i)
                .arg(&mut d_rhs_re)
                .arg(&mut d_rhs_im);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_bem_chief_rhs: {e}"))?;
        }

        let rhs_re = self
            .stream
            .clone_dtoh(&d_rhs_re)
            .map_err(|e| format!("dtoh bem_rhs rhs_re: {e}"))?;
        let rhs_im = self
            .stream
            .clone_dtoh(&d_rhs_im)
            .map_err(|e| format!("dtoh bem_rhs rhs_im: {e}"))?;
        Ok((rhs_re, rhs_im))
    }

    /// Device green for `m` (x, y) pairs, for the accuracy grid test.
    pub fn green_probe(
        &self,
        xs: &[f64],
        ys: &[f64],
        k: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let m = xs.len() / 3;
        if m == 0 || xs.len() != 3 * m || ys.len() != 3 * m {
            return Err("bem_rhs green_probe: xs/ys length must be 3*m".into());
        }
        let d_xs = self
            .stream
            .clone_htod(xs)
            .map_err(|e| format!("htod bem_rhs probe xs: {e}"))?;
        let d_ys = self
            .stream
            .clone_htod(ys)
            .map_err(|e| format!("htod bem_rhs probe ys: {e}"))?;
        let mut d_re = self
            .stream
            .alloc_zeros::<f64>(m)
            .map_err(|e| format!("alloc bem_rhs probe re: {e}"))?;
        let mut d_im = self
            .stream
            .alloc_zeros::<f64>(m)
            .map_err(|e| format!("alloc bem_rhs probe im: {e}"))?;
        let cfg = LaunchConfig {
            grid_dim: ((m as u32).div_ceil(BEM_RHS_THREADS), 1, 1),
            block_dim: (BEM_RHS_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let m_i = m as i32;
        let mut b = self.stream.launch_builder(&self.funcs.green_probe);
        b.arg(&d_xs)
            .arg(&d_ys)
            .arg(&k)
            .arg(&m_i)
            .arg(&mut d_re)
            .arg(&mut d_im);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_bem_green_probe: {e}"))?;
        let re = self
            .stream
            .clone_dtoh(&d_re)
            .map_err(|e| format!("dtoh bem_rhs probe re: {e}"))?;
        let im = self
            .stream
            .clone_dtoh(&d_im)
            .map_err(|e| format!("dtoh bem_rhs probe im: {e}"))?;
        Ok((re, im))
    }
}

/// Shape and envelope validation shared by [`BemRhsGpu::project`].
fn validate_project(args: &BemRhsArgs<'_>) -> Result<(), String> {
    let n = args.n;
    if n == 0 || args.centroids.len() != 3 * n {
        return Err(format!(
            "bem_rhs project: centroids has {} entries, expected 3*n = {}",
            args.centroids.len(),
            3 * n
        ));
    }
    if args.q_re.len() != n || args.q_im.len() != n {
        return Err("bem_rhs project: q_re/q_im must both have n entries".into());
    }
    if args.sources.is_empty() || args.sources.len() % 3 != 0 {
        return Err("bem_rhs project: sources must be 3*ns with ns >= 1".into());
    }
    if n > i32::MAX as usize || args.sources.len() / 3 > i32::MAX as usize {
        return Err("bem_rhs project: batch exceeds the kernel's i32 indexing".into());
    }
    if let Some(chief) = args.chief.as_ref() {
        let nc = chief.points.len() / 3;
        if nc == 0 || chief.points.len() != 3 * nc {
            return Err("bem_rhs project: chief points must be 3*nc with nc >= 1".into());
        }
        if chief.mat_re.len() != nc * n || chief.mat_im.len() != nc * n {
            return Err(format!(
                "bem_rhs project: chief rows must be nc*n = {} entries each, got {}/{}",
                nc * n,
                chief.mat_re.len(),
                chief.mat_im.len()
            ));
        }
    }
    validate_envelope(
        args.k,
        args.centroids,
        args.sources,
        n,
        args.sources.len() / 3,
    )
}

/// The Cody-Waite reduction is exact only for `|kr| <= 2^20`. The kernel sees
/// every `(centroid, source)` pair, so the host bounds `k * (max|c| + max|y|)`
/// (triangle inequality on `|x - y|`), not just the sampled pair.
fn validate_envelope(
    k: f64,
    centroids: &[f64],
    points: &[f64],
    n: usize,
    np: usize,
) -> Result<(), String> {
    if !k.is_finite() || k < 0.0 {
        return Err(format!(
            "bem_rhs: k must be finite and non-negative, got {k}"
        ));
    }
    let max_norm = |flat: &[f64], count: usize| -> f64 {
        (0..count)
            .map(|i| {
                let (x, y, z) = (flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]);
                (x * x + y * y + z * z).sqrt()
            })
            .fold(0.0_f64, f64::max)
    };
    let bound = k * (max_norm(centroids, n) + max_norm(points, np));
    if bound > BEM_RHS_MAX_KR {
        return Err(format!(
            "bem_rhs: k*(max|c|+max|y|) = {bound:.3e} exceeds the exact Cody-Waite \
             envelope {BEM_RHS_MAX_KR:.3e}"
        ));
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

/// Compile and audit the W2-E-2 kernels across every architecture the installed
/// `nvcc` accepts.
///
/// All five kernels are scalar `f64`: zero `fma.rn` in PTX, zero contracted
/// FMA/MAD in SASS apart from ptxas' correctly-rounded `div.rn.f64` /
/// `sqrt.rn.f64` expansion (`__ddiv_rn`/`__dsqrt_rn`, the `ieee_div_sqrt`
/// policy), every body present, no Tensor Core opcodes. The trig contract
/// (no `MUFU.SIN`/`MUFU.COS`) is enforced separately by
/// [`tests::bem_rhs_sass_has_no_trig_mufu`].
pub fn audit_multi_arch_bem_rhs_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module(
        "bem_rhs",
        KERNEL_BEM_RHS_CU,
        &[
            "abras_bem_green_project",
            "abras_bem_chief_weights",
            "abras_bem_green_rhs",
            "abras_bem_chief_rhs",
            "abras_bem_green_probe",
        ],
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
            panic!("{test_name}: nvcc/cuobjdump unavailable and ABRAS_REQUIRE_CUDA_TESTS is set");
        }
        eprintln!(
            "{test_name}: skipped (nvcc/cuobjdump not installed; set ABRAS_REQUIRE_CUDA_TESTS=1 to require)"
        );
        false
    }

    /// Device-free shape validation must reject every mismatch.
    #[test]
    fn project_shape_validation_rejects_bad_batches() {
        let centroids = vec![0.0; 6];
        let q = vec![0.0; 2];
        let src = vec![0.0; 3];
        let ok = BemRhsArgs {
            n: 2,
            centroids: &centroids,
            k: 1.0,
            q_re: &q,
            q_im: &q,
            chief: None,
            sources: &src,
        };
        assert!(validate_project(&ok).is_ok());
        let bad_centroids = vec![0.0; 5];
        assert!(
            validate_project(&BemRhsArgs {
                centroids: &bad_centroids,
                ..ok
            })
            .is_err()
        );
        let short_q = vec![0.0; 1];
        assert!(
            validate_project(&BemRhsArgs {
                q_re: &short_q,
                ..ok
            })
            .is_err()
        );
        assert!(validate_project(&BemRhsArgs { sources: &[], ..ok }).is_err());
        // Envelope: k * max|c| must not exceed 2^20.
        let far = vec![1.0e6, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(
            validate_project(&BemRhsArgs {
                centroids: &far,
                k: 2.0,
                ..ok
            })
            .is_err()
        );
        // CHIEF shape mismatches.
        let pts = vec![0.0; 3];
        let rows = vec![0.0; 2];
        assert!(
            validate_project(&BemRhsArgs {
                chief: Some(BemChiefArgs {
                    points: &pts,
                    mat_re: &rows,
                    mat_im: &rows,
                    alpha: 0.5,
                }),
                ..ok
            })
            .is_ok()
        );
        let short_rows = vec![0.0; 1];
        assert!(
            validate_project(&BemRhsArgs {
                chief: Some(BemChiefArgs {
                    points: &pts,
                    mat_re: &short_rows,
                    mat_im: &short_rows,
                    alpha: 0.5,
                }),
                ..ok
            })
            .is_err()
        );
    }

    /// The multi-arch audit compiles the real kernel and proves zero contracted
    /// FMA across every target the toolkit accepts.
    #[test]
    fn bem_rhs_sass_audit_is_zero_fma() {
        if !nvcc_or_skip("bem_rhs_sass_audit_is_zero_fma") {
            return;
        }
        let audit = audit_multi_arch_bem_rhs_sass().expect("multi-arch bem_rhs SASS audit");
        assert!(!audit.reports.is_empty(), "no architecture audited");
        for report in &audit.reports {
            assert!(
                report.sass_instructions > 5,
                "bem_rhs on {} produced suspiciously few SASS instructions: {}",
                report.arch,
                report.sass_instructions
            );
            assert!(
                report.mma_opcodes.is_empty(),
                "bem_rhs on {} is scalar but emitted Tensor Core opcodes {:?}",
                report.arch,
                report.mma_opcodes
            );
        }
        eprintln!("bem_rhs SASS audit: {}", audit.coverage_summary());
    }

    /// Count `MUFU.*` opcodes in a SASS dump, by mnemonic without operands.
    fn mufu_census(sass: &str) -> Vec<String> {
        let mut out = Vec::new();
        for raw in sass.lines() {
            let line = raw.split("//").next().unwrap_or("").trim();
            for tok in line.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
                let up = tok.to_ascii_uppercase();
                if up.starts_with("MUFU") && !out.contains(&up) {
                    out.push(up);
                }
            }
        }
        out.sort();
        out
    }

    /// The W2-E trig contract: the module must contain no `MUFU.SIN`/`MUFU.COS`
    /// (the fdlibm path replaces libdevice sin/cos). The only MUFU opcodes may be
    /// the `RCP64H`/`RSQ64H` heads ptxas emits for correctly-rounded
    /// `div.rn.f64` / `sqrt.rn.f64`.
    #[test]
    fn bem_rhs_sass_has_no_trig_mufu() {
        if !nvcc_or_skip("bem_rhs_sass_has_no_trig_mufu") {
            return;
        }
        let mut checked = 0usize;
        for arch in crate::MULTI_ARCH_TARGETS {
            let sass = match crate::compile_and_dump_sass(
                "bem_rhs_mufu",
                KERNEL_BEM_RHS_CU,
                arch,
                false,
            ) {
                Ok(s) => s,
                Err(e) if e.contains("Unsupported gpu architecture") => continue,
                Err(e) => panic!("bem_rhs SASS dump failed for {arch}: {e}"),
            };
            let mufu = mufu_census(&sass);
            for forbidden in ["MUFU.SIN", "MUFU.COS"] {
                assert!(
                    !mufu.iter().any(|m| m == forbidden),
                    "bem_rhs ({arch}) emits {forbidden}: the fdlibm trig path must replace \
                     libdevice sin/cos (census {mufu:?})"
                );
            }
            for opcode in &mufu {
                assert!(
                    opcode == "MUFU.RCP64H" || opcode == "MUFU.RSQ64H",
                    "bem_rhs ({arch}) emitted an unexpected MUFU opcode {opcode} \
                     (census {mufu:?})"
                );
            }
            checked += 1;
        }
        assert!(checked > 0, "no architecture compiled for the MUFU census");
        eprintln!("bem_rhs MUFU census: {checked} target(s), no MUFU.SIN/MUFU.COS");
    }
}
