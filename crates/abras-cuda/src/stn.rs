//! GPU whole-block STN decomposition (Fierro & Valimaki enhanced fuzzy STN).
//!
//! `crates/abras-cuda/kernels/stn.cu` implements the two-stage STFT-median
//! cascade of `abras_core::stn::StnDecomposer` as a batch pipeline over one
//! whole input block: windowed frames, the CPU-order DIT FFT (the same twiddle
//! tables and butterfly order as `abras_core::fft::FftPlan`), magnitudes, exact
//! medians, fuzzy masking, inverse FFT, overlap-add, and the two-stage
//! residual cascade.
//!
//! Everything except the fuzzy membership is bit-identical to a fresh CPU
//! [`StnDecomposer`] run on the same block: frames, FFT, `sqrt(re^2+im^2)`,
//! medians (order statistics of the same multiset), masking multiply, OLA
//! addition order, and the residual/alignment arithmetic all use the CPU's
//! operation order with explicit ordered IEEE ops. The fuzzy `sin^2` cannot be
//! bit-identical on device (libdevice `sin` expands to contracted DFMA and can
//! never pass the zero-FMA audit), so it is a host-fitted degree-10 polynomial
//! in `z = x^2` evaluated with ordered mul/add; its measured max error on
//! `[0, pi/2]` is 1.1e-15, and the parity test asserts the resulting stream
//! tolerance explicitly.
//!
//! [`StnGpu::decompose`] has fresh-state semantics: it matches
//! `StnDecomposer::new(sample_rate).process(input)` for one whole block and
//! cannot be used mid-stream (a streaming wiring would need device-resident
//! ring state; the measured dispatch pair in `abras-core` records that
//! limitation). [`StnGpu::shared`] compiles the module once per process;
//! [`audit_multi_arch_stn_sass`] is the nine-target zero-FMA SASS audit.
//!
//! Test-only ablations ([`StnSabotage`]) recompile a perturbed source on demand
//! and are never part of the audited production source.

use std::sync::{Arc, OnceLock};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::CudaDeviceInfo;

/// Embedded STN batch kernels (`stn.cu`).
pub const KERNEL_STN_CU: &str = include_str!("../kernels/stn.cu");

/// Degree of the host-fitted `sin^2` polynomial (`sin^2(x) = z * P(z)`, `z = x^2`).
pub const STN_FUZZY_DEG: usize = 10;

/// Threads per block for the elementwise kernels.
const STN_BLOCK: u32 = 256;

/// Stage-1 default fuzzy transition bounds, matching `stn::DEFAULT_BETA_L/U`.
pub const STN_BETA_L1: f64 = 0.7;
/// Stage-1 upper fuzzy transition bound.
pub const STN_BETA_U1: f64 = 0.8;
/// Stage-2 lower fuzzy transition bound, matching `stn::STAGE2_BETA_L`.
pub const STN_BETA_L2: f64 = 0.75;
/// Stage-2 upper fuzzy transition bound.
pub const STN_BETA_U2: f64 = 0.85;

/// Test-only ablation of the STN kernels. See [`StnGpu::decompose_with_sabotage`].
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StnSabotage {
    /// Unperturbed kernels.
    None,
    /// Drop the analysis window (frames are raw input samples).
    SkipWindow,
    /// Horizontal median uses only the newest frame.
    HmedianNewest,
    /// Even-length median averages the upper middle pair `(mid, mid+1)`.
    VmedianUpperPair,
    /// Fuzzy mask forced to zero.
    MaskZero,
    /// Fuzzy mask uses the raw ratio `t` instead of `sin^2`.
    MaskRawT,
    /// Overlap-add drops the oldest of its four terms.
    DropOlaTerm,
}

impl StnSabotage {
    fn define(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::SkipWindow => Some("#define ABRAS_STN_SABOTAGE_SKIP_WINDOW 1\n"),
            Self::HmedianNewest => Some("#define ABRAS_STN_SABOTAGE_HMEDIAN_NEWEST 1\n"),
            Self::VmedianUpperPair => Some("#define ABRAS_STN_SABOTAGE_VMEDIAN_UPPER_PAIR 1\n"),
            Self::MaskZero => Some("#define ABRAS_STN_SABOTAGE_MASK_ZERO 1\n"),
            Self::MaskRawT => Some("#define ABRAS_STN_SABOTAGE_MASK_RAW_T 1\n"),
            Self::DropOlaTerm => Some("#define ABRAS_STN_SABOTAGE_DROP_OLA_TERM 1\n"),
        }
    }
}

/// One STFT-median stage's structural parameters, mirroring
/// `StnDecomposer::with_stage_thresholds` for `StnDecomposer::new`'s defaults.
#[derive(Debug, Clone, Copy)]
pub struct StnStageParams {
    /// FFT length (power of two).
    pub n: usize,
    /// Hop length (`n / 4`).
    pub hop: usize,
    /// Half-spectrum bins (`n / 2 + 1`).
    pub nb: usize,
    /// Horizontal median half-width in frames.
    pub h_half: usize,
    /// Vertical median half-width in bins.
    pub v_half: usize,
    /// Lower fuzzy transition bound.
    pub beta_l: f64,
    /// Upper fuzzy transition bound.
    pub beta_u: f64,
    /// `true` extracts sines (stage 1), `false` extracts transients (stage 2).
    pub extract_sines: bool,
    /// Causal latency `(n - hop) + h_half * hop + (hop - 1)`.
    pub latency: usize,
}

impl StnStageParams {
    /// First emission index that carries a real (masked) frame: `h_half`
    /// (the CPU ring is pre-seeded with `h_half` zero frames, so the first
    /// completed lookahead happens at emission `h_half`).
    pub fn first_real(&self) -> usize {
        self.h_half
    }

    /// Horizontal median window length in frames (`2 * h_half + 1`).
    pub fn win(&self) -> usize {
        2 * self.h_half + 1
    }

    /// Shared-memory padding for the vertical median (`next_pow2(2 * v_half + 1)`).
    pub fn v_pad(&self) -> usize {
        (2 * self.v_half + 1).next_power_of_two()
    }
}

/// Power-of-two sample-rate scale, identical to `stn::sr_scale`.
pub fn stn_sr_scale(sample_rate: u32) -> usize {
    let mult = (sample_rate.max(8_000) as f64 / 48_000.0).ceil() as usize;
    mult.max(1).next_power_of_two().min(8)
}

/// Stage parameters for `stage` (0 = sines, 1 = transients), mirroring
/// `StnDecomposer::with_stage_thresholds`'s arithmetic exactly.
pub fn stn_stage_params(sample_rate: u32, stage: usize) -> StnStageParams {
    let fs = sample_rate.max(8_000) as f64;
    let scale = stn_sr_scale(sample_rate);
    let (n, h_half, v_half, beta_l, beta_u, extract_sines) = if stage == 0 {
        let n = 8192 * scale;
        let h = n / 4;
        let h_half = ((0.200 * fs / (h as f64) - 1.0) * 0.5)
            .round()
            .clamp(2.0, 8.0) as usize;
        let df = fs / (n as f64);
        let v_half = ((500.0 / df - 1.0) * 0.5).round().clamp(4.0, 64.0) as usize;
        (n, h_half, v_half, STN_BETA_L1, STN_BETA_U1, true)
    } else {
        let n = 512 * scale;
        let h = n / 4;
        let h_half = ((0.025 * fs / (h as f64) - 1.0) * 0.5)
            .round()
            .clamp(2.0, 8.0) as usize;
        let df = fs / (n as f64);
        let v_half = ((1000.0 / df - 1.0) * 0.5).round().clamp(3.0, 16.0) as usize;
        (n, h_half, v_half, STN_BETA_L2, STN_BETA_U2, false)
    };
    let hop = n / 4;
    let latency = (n - hop) + h_half * hop + (hop - 1);
    StnStageParams {
        n,
        hop,
        nb: n / 2 + 1,
        h_half,
        v_half,
        beta_l,
        beta_u,
        extract_sines,
        latency,
    }
}

/// Host-fitted power-basis coefficients of `P(z)` with `sin^2(x) = z * P(z)`
/// and `z = x^2`, valid on `z in [0, (pi/2)^2]`.
///
/// Chebyshev interpolation of `f(z) = (sin(sqrt(z))/sqrt(z))^2` at 256
/// Chebyshev-Gauss nodes, truncated to [`STN_FUZZY_DEG`] and converted to the
/// power basis for Horner evaluation in the kernel. Deterministic host math
/// only (`f64::sin`/`f64::sqrt`), computed once per process.
pub fn stn_fuzzy_poly_coeffs() -> Vec<f64> {
    let zmax = std::f64::consts::FRAC_PI_2 * std::f64::consts::FRAC_PI_2;
    let nodes = 256usize;
    let mut cheb = [0.0_f64; STN_FUZZY_DEG + 1];
    for (k, ck) in cheb.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for j in 0..nodes {
            let u = (std::f64::consts::PI * (j as f64 + 0.5) / nodes as f64).cos();
            let z = 0.5 * zmax * (u + 1.0);
            let f = if z <= 0.0 {
                1.0
            } else {
                let x = z.sqrt();
                let s = x.sin() / x;
                s * s
            };
            acc += f * (std::f64::consts::PI * k as f64 * (j as f64 + 0.5) / nodes as f64).cos();
        }
        *ck = 2.0 / nodes as f64 * acc;
    }
    cheb[0] *= 0.5;
    // T_0 = 1, T_1 = u, T_{k+1} = 2u T_k - T_{k-1}, with u = (2/zmax) z - 1.
    let a = 2.0 / zmax;
    let b = -1.0;
    let mut t_prev = [0.0_f64; STN_FUZZY_DEG + 1];
    let mut t_curr = [0.0_f64; STN_FUZZY_DEG + 1];
    t_prev[0] = 1.0;
    t_curr[0] = b;
    t_curr[1] = a;
    let mut poly = vec![0.0_f64; STN_FUZZY_DEG + 1];
    let add_scaled = |dst: &mut [f64], src: &[f64], s: f64| {
        for (d, v) in dst.iter_mut().zip(src.iter()) {
            *d += v * s;
        }
    };
    add_scaled(&mut poly, &t_prev, cheb[0]);
    if STN_FUZZY_DEG >= 1 {
        add_scaled(&mut poly, &t_curr, cheb[1]);
    }
    for &ck in cheb.iter().skip(2) {
        // T_k = (2a z + 2b) T_{k-1} - T_{k-2}
        let mut next = [0.0_f64; STN_FUZZY_DEG + 1];
        for (i, v) in t_curr.iter().enumerate() {
            if *v == 0.0 {
                continue;
            }
            if i < STN_FUZZY_DEG {
                next[i + 1] += 2.0 * a * *v;
            }
            next[i] += 2.0 * b * *v;
        }
        for (i, v) in t_prev.iter().enumerate() {
            next[i] -= *v;
        }
        std::mem::swap(&mut t_prev, &mut t_curr);
        std::mem::swap(&mut t_curr, &mut next);
        add_scaled(&mut poly, &t_curr, ck);
    }
    poly
}

/// Host evaluation of the fuzzy polynomial, `z * P(z)`; the test reference for
/// the kernel's Horner loop.
pub fn stn_fuzzy_sin2_eval(coeffs: &[f64], x: f64) -> f64 {
    let z = x * x;
    let mut p = *coeffs.last().unwrap_or(&0.0);
    for c in coeffs.iter().rev().skip(1) {
        p = p * z + *c;
    }
    z * p
}

/// One block's GPU decomposition, aligned exactly like `StnBlock`.
#[derive(Debug, Clone, Default)]
pub struct StnGpuBlock {
    /// Tonal component.
    pub sines: Vec<f64>,
    /// Transient component.
    pub transients: Vec<f64>,
    /// Residual noise component.
    pub noise: Vec<f64>,
}

/// Intermediate stage-1 buffers, for the bit-exactness half of the parity test.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct StnStageWitness {
    /// Windowed frames, `n_frames * n` row-major.
    pub frames: Vec<f64>,
    /// Magnitudes, `n_frames * nb`.
    pub mag: Vec<f64>,
    /// Horizontal medians per emission, `n_frames * nb`.
    pub mh: Vec<f64>,
    /// Vertical medians per emission, `n_frames * nb`.
    pub mv: Vec<f64>,
    /// OLA emission stream, `n_frames * hop`.
    pub emit: Vec<f64>,
    /// Frame count.
    pub n_frames: usize,
}

struct StnFuncs {
    frames: CudaFunction,
    bitrev: CudaFunction,
    stage: CudaFunction,
    scale: CudaFunction,
    pack: CudaFunction,
    mag: CudaFunction,
    hmedian: CudaFunction,
    vmedian: CudaFunction,
    mask: CudaFunction,
    ola: CudaFunction,
    residual: CudaFunction,
    align3: CudaFunction,
}

impl StnFuncs {
    fn load(module: &Arc<cudarc::driver::CudaModule>) -> Result<Self, String> {
        let get = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| format!("load {name}: {e}"))
        };
        Ok(Self {
            frames: get("abras_stn_frames_f64")?,
            bitrev: get("abras_stn_bitrev_f64")?,
            stage: get("abras_stn_stage_f64")?,
            scale: get("abras_stn_scale_f64")?,
            pack: get("abras_stn_pack_herm_f64")?,
            mag: get("abras_stn_mag_f64")?,
            hmedian: get("abras_stn_hmedian_f64")?,
            vmedian: get("abras_stn_vmedian_f64")?,
            mask: get("abras_stn_mask_f64")?,
            ola: get("abras_stn_ola_f64")?,
            residual: get("abras_stn_residual_f64")?,
            align3: get("abras_stn_align3_f64")?,
        })
    }
}

struct StageBuffers {
    emit: CudaSlice<f64>,
    mag: CudaSlice<f64>,
    mh: CudaSlice<f64>,
    mv: CudaSlice<f64>,
    frames: Option<Vec<f64>>,
}

/// Lazily initialized process-wide GPU STN decomposer.
pub struct StnGpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    funcs: StnFuncs,
    coeff: CudaSlice<f64>,
    arch: String,
    info: CudaDeviceInfo,
}

impl StnGpu {
    /// Compile and load the production kernels on device 0.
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
        let ptx = crate::compile_cu_to_ptx("stn", KERNEL_STN_CU, &arch, false)?;
        let module = ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("failed to load stn PTX module ({arch}): {e}"))?;
        let funcs = StnFuncs::load(&module)?;
        let stream = ctx.default_stream();
        let coeffs = stn_fuzzy_poly_coeffs();
        let coeff = stream
            .clone_htod(&coeffs)
            .map_err(|e| format!("htod stn fuzzy coefficients: {e}"))?;
        Ok(Self {
            ctx,
            stream,
            funcs,
            coeff,
            arch,
            info,
        })
    }

    /// Process-wide instance, compiled once. A failed init is cached too, so a
    /// GPU-less host does not retry `nvcc` on every call.
    pub fn shared() -> Result<Arc<Self>, String> {
        static SHARED: OnceLock<Result<Arc<StnGpu>, String>> = OnceLock::new();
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

    /// Decompose one whole block exactly as `StnDecomposer::new(sample_rate)`
    /// would process it from a fresh state.
    pub fn decompose(&self, sample_rate: u32, input: &[f64]) -> Result<StnGpuBlock, String> {
        self.decompose_with_funcs(&self.funcs, sample_rate, input)
    }

    /// Test-only: decompose through a freshly compiled perturbed module. See
    /// [`StnSabotage`]; never used by production code.
    #[doc(hidden)]
    pub fn decompose_with_sabotage(
        &self,
        sample_rate: u32,
        input: &[f64],
        mode: StnSabotage,
    ) -> Result<StnGpuBlock, String> {
        let Some(define) = mode.define() else {
            return self.decompose(sample_rate, input);
        };
        let source = format!("{define}{KERNEL_STN_CU}");
        let ptx = crate::compile_cu_to_ptx("stn_sabotage", &source, &self.arch, false)?;
        let module = self
            .ctx
            .load_module(Ptx::from_src(ptx))
            .map_err(|e| format!("load sabotaged stn module: {e}"))?;
        let funcs = StnFuncs::load(&module)?;
        self.decompose_with_funcs(&funcs, sample_rate, input)
    }

    /// Stage-1 intermediate buffers for the bit-exactness assertions of the
    /// parity test. Uses the production kernels.
    #[doc(hidden)]
    pub fn stage1_witness(
        &self,
        sample_rate: u32,
        input: &[f64],
    ) -> Result<StnStageWitness, String> {
        let p = stn_stage_params(sample_rate, 0);
        let n_samples = input.len();
        validate_block(&p, n_samples)?;
        if input.iter().any(|v| !v.is_finite()) {
            return Err("stn: input contains a non-finite sample".into());
        }
        let d_in = self
            .stream
            .clone_htod(input)
            .map_err(|e| format!("htod stn input: {e}"))?;
        let bufs = self.run_stage(&self.funcs, &p, &d_in, n_samples, true)?;
        let mag = self
            .stream
            .clone_dtoh(&bufs.mag)
            .map_err(|e| format!("dtoh stn mag: {e}"))?;
        let mh = self
            .stream
            .clone_dtoh(&bufs.mh)
            .map_err(|e| format!("dtoh stn mh: {e}"))?;
        let mv = self
            .stream
            .clone_dtoh(&bufs.mv)
            .map_err(|e| format!("dtoh stn mv: {e}"))?;
        let emit = self
            .stream
            .clone_dtoh(&bufs.emit)
            .map_err(|e| format!("dtoh stn emit: {e}"))?;
        Ok(StnStageWitness {
            frames: bufs.frames.unwrap_or_default(),
            mag,
            mh,
            mv,
            emit,
            n_frames: n_samples / p.hop,
        })
    }

    fn decompose_with_funcs(
        &self,
        funcs: &StnFuncs,
        sample_rate: u32,
        input: &[f64],
    ) -> Result<StnGpuBlock, String> {
        let p1 = stn_stage_params(sample_rate, 0);
        let p2 = stn_stage_params(sample_rate, 1);
        let n_samples = input.len();
        validate_block(&p1, n_samples)?;
        validate_block(&p2, n_samples)?;
        if input.iter().any(|v| !v.is_finite()) {
            return Err("stn: input contains a non-finite sample".into());
        }
        if n_samples == 0 {
            return Ok(StnGpuBlock::default());
        }
        let d_in = self
            .stream
            .clone_htod(input)
            .map_err(|e| format!("htod stn input: {e}"))?;

        // Stage 1: sines.
        let s1 = self.run_stage(funcs, &p1, &d_in, n_samples, false)?;
        let n_emit1 = n_samples / p1.hop;

        // Residual: x_res = input delayed by stage 1's latency - sines emission.
        let d_res = self
            .stream
            .alloc_zeros::<f64>(n_samples)
            .map_err(|e| format!("alloc stn residual: {e}"))?;
        {
            let mut d_res = d_res;
            let cfg = grid(n_samples);
            let (ns, hop, lat, nem) = (
                n_samples as i32,
                p1.hop as i32,
                p1.latency as i32,
                n_emit1 as i32,
            );
            let mut b = self.stream.launch_builder(&funcs.residual);
            b.arg(&d_in)
                .arg(&s1.emit)
                .arg(&mut d_res)
                .arg(&ns)
                .arg(&hop)
                .arg(&lat)
                .arg(&nem);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_residual_f64: {e}"))?;
            // Stage 2: transients from the residual.
            let s2 = self.run_stage(funcs, &p2, &d_res, n_samples, false)?;
            let n_emit2 = n_samples / p2.hop;

            let mut out_sines = self
                .stream
                .alloc_zeros::<f64>(n_samples)
                .map_err(|e| format!("alloc stn sines: {e}"))?;
            let mut out_trans = self
                .stream
                .alloc_zeros::<f64>(n_samples)
                .map_err(|e| format!("alloc stn transients: {e}"))?;
            let mut out_noise = self
                .stream
                .alloc_zeros::<f64>(n_samples)
                .map_err(|e| format!("alloc stn noise: {e}"))?;
            let (ns, hop1, nem1, hop2, nem2, lat) = (
                n_samples as i32,
                p1.hop as i32,
                n_emit1 as i32,
                p2.hop as i32,
                n_emit2 as i32,
                p2.latency as i32,
            );
            let mut b = self.stream.launch_builder(&funcs.align3);
            b.arg(&s1.emit)
                .arg(&d_res)
                .arg(&s2.emit)
                .arg(&mut out_sines)
                .arg(&mut out_trans)
                .arg(&mut out_noise)
                .arg(&ns)
                .arg(&hop1)
                .arg(&nem1)
                .arg(&hop2)
                .arg(&nem2)
                .arg(&lat);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_align3_f64: {e}"))?;

            Ok(StnGpuBlock {
                sines: self
                    .stream
                    .clone_dtoh(&out_sines)
                    .map_err(|e| format!("dtoh stn sines: {e}"))?,
                transients: self
                    .stream
                    .clone_dtoh(&out_trans)
                    .map_err(|e| format!("dtoh stn transients: {e}"))?,
                noise: self
                    .stream
                    .clone_dtoh(&out_noise)
                    .map_err(|e| format!("dtoh stn noise: {e}"))?,
            })
        }
    }

    /// Run one STFT-median stage over a whole block, returning the emission
    /// stream (and, when `witness`, the stage's intermediate buffers).
    fn run_stage(
        &self,
        funcs: &StnFuncs,
        p: &StnStageParams,
        d_in: &CudaSlice<f64>,
        n_samples: usize,
        witness: bool,
    ) -> Result<StageBuffers, String> {
        let n_frames = n_samples / p.hop;
        let n = p.n;
        let nb = p.nb;
        let total_frames = n_frames
            .checked_mul(n)
            .ok_or_else(|| "stn: frame buffer size overflow".to_string())?;
        let total_bins = n_frames
            .checked_mul(nb)
            .ok_or_else(|| "stn: bin buffer size overflow".to_string())?;
        if total_frames > i32::MAX as usize || total_bins > i32::MAX as usize {
            return Err("stn: block exceeds the kernels' i32 indexing".into());
        }
        let alloc = |len: usize, tag: &str| {
            self.stream
                .alloc_zeros::<f64>(len)
                .map_err(|e| format!("alloc stn {tag}: {e}"))
        };
        if n_frames == 0 {
            // No completed hop: the stage emits nothing. One-element buffers
            // keep the downstream launches on a valid device pointer; every
            // consumer is guarded by `n_emissions == 0`.
            return Ok(StageBuffers {
                emit: alloc(1, "emit")?,
                mag: alloc(1, "mag")?,
                mh: alloc(1, "mh")?,
                mv: alloc(1, "mv")?,
                frames: None,
            });
        }

        let win: Vec<f64> = (0..n)
            .map(|i| {
                let inv_n = 1.0 / (n as f64);
                let hann = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * (i as f64) * inv_n).cos());
                (0.5 * hann).sqrt()
            })
            .collect();
        let d_win = self
            .stream
            .clone_htod(&win)
            .map_err(|e| format!("htod stn window: {e}"))?;

        let mut d_frames = alloc(total_frames, "frames")?;
        {
            let cfg = grid(total_frames);
            let (nn, hop, total) = (n as i32, p.hop as i32, total_frames as i32);
            let mut b = self.stream.launch_builder(&funcs.frames);
            b.arg(d_in)
                .arg(&d_win)
                .arg(&mut d_frames)
                .arg(&nn)
                .arg(&hop)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_frames_f64: {e}"))?;
        }
        let frames_witness = if witness {
            Some(
                self.stream
                    .clone_dtoh(&d_frames)
                    .map_err(|e| format!("dtoh stn frames: {e}"))?,
            )
        } else {
            None
        };

        let mut cur_re = alloc(total_frames, "fft re")?;
        let mut cur_im = alloc(total_frames, "fft im")?;
        let mut nxt_re = alloc(total_frames, "fft re 2")?;
        let mut nxt_im = alloc(total_frames, "fft im 2")?;
        let d_zero_im = alloc(total_frames, "zero im")?;

        let bitrev = crate::fft_dit_bitrev(n);
        let d_bitrev = self
            .stream
            .clone_htod(&bitrev)
            .map_err(|e| format!("htod stn bitrev: {e}"))?;
        {
            let cfg = grid(total_frames);
            let (nn, total) = (n as i32, total_frames as i32);
            let mut b = self.stream.launch_builder(&funcs.bitrev);
            b.arg(&d_frames)
                .arg(&d_zero_im)
                .arg(&d_bitrev)
                .arg(&mut cur_re)
                .arg(&mut cur_im)
                .arg(&nn)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_bitrev_f64: {e}"))?;
        }

        let fwd = fft_twiddles_split(n, false);
        let d_fwd_re = self
            .stream
            .clone_htod(&fwd.0)
            .map_err(|e| format!("htod stn fwd tw re: {e}"))?;
        let d_fwd_im = self
            .stream
            .clone_htod(&fwd.1)
            .map_err(|e| format!("htod stn fwd tw im: {e}"))?;
        self.run_stages(
            funcs,
            n,
            n_frames,
            &d_fwd_re,
            &d_fwd_im,
            &mut cur_re,
            &mut cur_im,
            &mut nxt_re,
            &mut nxt_im,
        )?;

        let mut d_mag = alloc(total_bins, "mag")?;
        {
            let cfg = grid(total_bins);
            let (nb_i, n_i, total) = (nb as i32, n as i32, total_bins as i32);
            let mut b = self.stream.launch_builder(&funcs.mag);
            b.arg(&cur_re)
                .arg(&cur_im)
                .arg(&mut d_mag)
                .arg(&nb_i)
                .arg(&n_i)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_mag_f64: {e}"))?;
        }

        let mut d_mh = alloc(total_bins, "mh")?;
        {
            let cfg = grid(total_bins);
            let (nb_i, win_i, total) = (nb as i32, p.win() as i32, total_bins as i32);
            let mut b = self.stream.launch_builder(&funcs.hmedian);
            b.arg(&d_mag)
                .arg(&mut d_mh)
                .arg(&nb_i)
                .arg(&win_i)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_hmedian_f64: {e}"))?;
        }

        let mut d_mv = alloc(total_bins, "mv")?;
        {
            let pad = p.v_pad();
            let cfg = LaunchConfig {
                grid_dim: (total_bins as u32, 1, 1),
                block_dim: (pad as u32, 1, 1),
                shared_mem_bytes: (pad * std::mem::size_of::<f64>()) as u32,
            };
            let (nb_i, v_i, h_i, pad_i) = (nb as i32, p.v_half as i32, p.h_half as i32, pad as i32);
            let mut b = self.stream.launch_builder(&funcs.vmedian);
            b.arg(&d_mag)
                .arg(&mut d_mv)
                .arg(&nb_i)
                .arg(&v_i)
                .arg(&h_i)
                .arg(&pad_i);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_vmedian_f64: {e}"))?;
        }

        // Mask the centre frames' forward spectra.
        let mut d_masked_re = alloc(total_bins, "masked re")?;
        let mut d_masked_im = alloc(total_bins, "masked im")?;
        {
            let cfg = grid(total_bins);
            let (nc, bl, bu, es, hh, nb_i, stride, total) = (
                self.coeff.len() as i32,
                p.beta_l,
                p.beta_u,
                i32::from(p.extract_sines),
                p.h_half as i32,
                nb as i32,
                n as i32,
                total_bins as i32,
            );
            let mut b = self.stream.launch_builder(&funcs.mask);
            b.arg(&cur_re)
                .arg(&cur_im)
                .arg(&d_mh)
                .arg(&d_mv)
                .arg(&self.coeff)
                .arg(&nc)
                .arg(&bl)
                .arg(&bu)
                .arg(&es)
                .arg(&hh)
                .arg(&mut d_masked_re)
                .arg(&mut d_masked_im)
                .arg(&nb_i)
                .arg(&stride)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_mask_f64: {e}"))?;
        }

        // Inverse transform: pack the Hermitian half-spectrum, DIT, 1/n scale.
        let d_pack_re = alloc(total_frames, "pack re")?;
        let d_pack_im = alloc(total_frames, "pack im")?;
        {
            let cfg = grid(total_frames);
            let (nn, total) = (n as i32, total_frames as i32);
            let mut b = self.stream.launch_builder(&funcs.pack);
            b.arg(&d_masked_re)
                .arg(&d_masked_im)
                .arg(&d_pack_re)
                .arg(&d_pack_im)
                .arg(&nn)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_pack_herm_f64: {e}"))?;
        }
        {
            let cfg = grid(total_frames);
            let (nn, total) = (n as i32, total_frames as i32);
            let mut b = self.stream.launch_builder(&funcs.bitrev);
            b.arg(&d_pack_re)
                .arg(&d_pack_im)
                .arg(&d_bitrev)
                .arg(&mut cur_re)
                .arg(&mut cur_im)
                .arg(&nn)
                .arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_bitrev_f64: {e}"))?;
        }
        let inv = fft_twiddles_split(n, true);
        let d_inv_re = self
            .stream
            .clone_htod(&inv.0)
            .map_err(|e| format!("htod stn inv tw re: {e}"))?;
        let d_inv_im = self
            .stream
            .clone_htod(&inv.1)
            .map_err(|e| format!("htod stn inv tw im: {e}"))?;
        self.run_stages(
            funcs,
            n,
            n_frames,
            &d_inv_re,
            &d_inv_im,
            &mut cur_re,
            &mut cur_im,
            &mut nxt_re,
            &mut nxt_im,
        )?;
        {
            let cfg = grid(total_frames);
            let scale = 1.0 / (n as f64);
            let total = total_frames as i32;
            let mut b = self.stream.launch_builder(&funcs.scale);
            b.arg(&mut cur_re).arg(&mut cur_im).arg(&scale).arg(&total);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_scale_f64: {e}"))?;
        }

        // Overlap-add.
        let total_emit = n_frames * p.hop;
        let mut d_emit = alloc(total_emit, "emit")?;
        {
            let cfg = grid(total_emit);
            let (nn, hop, first_real, nem) = (
                n as i32,
                p.hop as i32,
                p.first_real() as i32,
                n_frames as i32,
            );
            let mut b = self.stream.launch_builder(&funcs.ola);
            b.arg(&cur_re)
                .arg(&d_win)
                .arg(&mut d_emit)
                .arg(&nn)
                .arg(&hop)
                .arg(&first_real)
                .arg(&nem);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_ola_f64: {e}"))?;
        }

        Ok(StageBuffers {
            emit: d_emit,
            mag: d_mag,
            mh: d_mh,
            mv: d_mv,
            frames: frames_witness,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stages(
        &self,
        funcs: &StnFuncs,
        n: usize,
        n_frames: usize,
        tw_re: &CudaSlice<f64>,
        tw_im: &CudaSlice<f64>,
        cur_re: &mut CudaSlice<f64>,
        cur_im: &mut CudaSlice<f64>,
        nxt_re: &mut CudaSlice<f64>,
        nxt_im: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let per_frame = n / 2;
        let total = n_frames * per_frame;
        let cfg = grid(total);
        let mut half = 1usize;
        while half < n {
            let (nn, hh, pf, tot) = (n as i32, half as i32, per_frame as i32, total as i32);
            let mut b = self.stream.launch_builder(&funcs.stage);
            b.arg(&*cur_re)
                .arg(&*cur_im)
                .arg(tw_re)
                .arg(tw_im)
                .arg(&mut *nxt_re)
                .arg(&mut *nxt_im)
                .arg(&nn)
                .arg(&hh)
                .arg(&pf)
                .arg(&tot);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch abras_stn_stage_f64: {e}"))?;
            std::mem::swap(cur_re, nxt_re);
            std::mem::swap(cur_im, nxt_im);
            half <<= 1;
        }
        Ok(())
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

/// Split [`crate::fft_dit_twiddles_f64`]'s interleaved table into the separate
/// real/imaginary arrays the batched stage kernel indexes by `half - 1 + k`.
fn fft_twiddles_split(n: usize, inverse: bool) -> (Vec<f64>, Vec<f64>) {
    let flat = crate::fft_dit_twiddles_f64(n, inverse);
    let mut re = Vec::with_capacity(n - 1);
    let mut im = Vec::with_capacity(n - 1);
    for pair in flat.as_chunks::<2>().0 {
        re.push(pair[0]);
        im.push(pair[1]);
    }
    (re, im)
}

fn grid(total: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((total as u64).div_ceil(STN_BLOCK as u64) as u32, 1, 1),
        block_dim: (STN_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn validate_block(p: &StnStageParams, n_samples: usize) -> Result<(), String> {
    if n_samples > i32::MAX as usize {
        return Err("stn: block length exceeds the kernels' i32 indexing".into());
    }
    let total_frames = (n_samples / p.hop).saturating_mul(p.n);
    let total_bins = (n_samples / p.hop).saturating_mul(p.nb);
    if total_frames > i32::MAX as usize || total_bins > i32::MAX as usize {
        return Err("stn: block exceeds the kernels' i32 indexing".into());
    }
    Ok(())
}

/// Compile and audit the STN batch kernels (`stn.cu`) across every architecture
/// the installed `nvcc` accepts.
///
/// All twelve kernels are scalar `f64` with zero `fma.rn` in PTX. The SASS
/// policy allows DFMA only as ptxas' correctly-rounded `div.rn.f64` /
/// `sqrt.rn.f64` expansion (`__ddiv_rn` in the fuzzy clamp and `__dsqrt_rn` in
/// the magnitude), exactly as `hoa_sh`'s `ieee_div_sqrt` policy.
pub fn audit_multi_arch_stn_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module(
        "stn",
        KERNEL_STN_CU,
        &[
            "abras_stn_frames_f64",
            "abras_stn_bitrev_f64",
            "abras_stn_stage_f64",
            "abras_stn_scale_f64",
            "abras_stn_pack_herm_f64",
            "abras_stn_mag_f64",
            "abras_stn_hmedian_f64",
            "abras_stn_vmedian_f64",
            "abras_stn_mask_f64",
            "abras_stn_ola_f64",
            "abras_stn_residual_f64",
            "abras_stn_align3_f64",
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
            panic!("{test_name}: ABRAS_REQUIRE_CUDA_TESTS is set but nvcc/cuobjdump is missing");
        }
        eprintln!(
            "{test_name}: skipped (nvcc/cuobjdump not installed; set ABRAS_REQUIRE_CUDA_TESTS=1 to require)"
        );
        false
    }

    #[test]
    fn fuzzy_polynomial_matches_libm_sin_squared() {
        let coeffs = stn_fuzzy_poly_coeffs();
        assert_eq!(coeffs.len(), STN_FUZZY_DEG + 1);
        let mut max_err = 0.0_f64;
        let mut arg = 0.0_f64;
        for i in 0..=20_000 {
            let x = std::f64::consts::FRAC_PI_2 * i as f64 / 20_000.0;
            let want = x.sin() * x.sin();
            let got = stn_fuzzy_sin2_eval(&coeffs, x);
            let err = (got - want).abs();
            if err > max_err {
                max_err = err;
                arg = x;
            }
        }
        println!(
            "fuzzy poly degree {STN_FUZZY_DEG}: max |poly - sin^2| = {max_err:.3e} at x = {arg:.4}"
        );
        assert!(
            max_err < 5e-15,
            "degree-{STN_FUZZY_DEG} fuzzy polynomial error {max_err:.3e} exceeds 5e-15"
        );
    }

    #[test]
    fn multi_arch_sass_audit_is_zero_fma() {
        if !nvcc_or_skip("multi_arch_sass_audit_is_zero_fma") {
            return;
        }
        let audit = audit_multi_arch_stn_sass().expect("stn multi-arch SASS audit");
        assert!(
            !audit.reports.is_empty(),
            "the audit must record at least one target"
        );
        for report in &audit.reports {
            assert!(report.sass_instructions > 0);
            assert!(
                report.mma_opcodes.is_empty(),
                "scalar STN kernel emitted Tensor Core opcodes on {}: {:?}",
                report.arch,
                report.mma_opcodes
            );
        }
        println!(
            "stn zero-FMA SASS audit: {} target(s) [{}]",
            audit.reports.len(),
            audit
                .reports
                .iter()
                .map(|r| r.arch.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    #[test]
    fn zero_fma_audit_rejects_an_fma_in_this_module() {
        let ok = crate::nvcc_toolchain_available();
        let required = std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false);
        if !ok {
            if required {
                panic!("zero_fma_audit_rejects_an_fma_in_this_module: nvcc missing");
            }
            eprintln!("zero_fma_audit_rejects_an_fma_in_this_module: skipped (no nvcc)");
            return;
        }
        let sabotaged = KERNEL_STN_CU.replace(
            "sum = __dadd_rn(sum, __dmul_rn(time_frames[f * n + pos], win[pos]));",
            "sum = __fma_rn(time_frames[f * n + pos], win[pos], sum);",
        );
        assert_ne!(
            sabotaged, KERNEL_STN_CU,
            "the OLA sabotage pattern is no longer present in stn.cu"
        );
        let arch = crate::pick_supported_nvcc_arch(None).expect("a runnable nvcc arch");
        let ptx = crate::compile_cu_to_ptx("stn_sabotage_fma", &sabotaged, &arch, false)
            .expect("the sabotaged stn source compiles");
        let offenders = crate::audit_ptx_zero_fma(&ptx)
            .expect_err("an explicit __fma_rn must be rejected by the zero-FMA audit");
        assert!(!offenders.is_empty(), "the audit named no offender");
        assert!(
            offenders.iter().any(|line| line.contains("fma.rn")),
            "the audit rejected the module but named no fma.rn line: {offenders:?}"
        );
        println!(
            "sabotage leg: explicit __fma_rn rejected with {} offender(s), first: {}",
            offenders.len(),
            offenders.first().map(String::as_str).unwrap_or_default()
        );
    }
}
