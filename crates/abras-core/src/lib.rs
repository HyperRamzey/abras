//! # abras-core
//!
//! The engine behind **ABRAS**: a surround-to-binaural
//! renderer plus the file and live-monitoring machinery around it.
//!
//! ## The numerical contract
//!
//! The renderer runs its state and accumulation in IEEE-754 `f64`, with no
//! fused multiply-add and no fast-math reassociation, so a render is
//! deterministic across builds and runs. [`dsp::Real`] names the working sample
//! type used by the layout and metering helpers, and the masks and slots in
//! [`dsp`] are the shared channel vocabulary.
//!
//! ## I/O
//!
//! Real containers are handled by ffmpeg in a subprocess ([`probe`],
//! [`stages`], [`pipeline`]) — that keeps object-audio decoding possible without
//! linking a GPL libav into this binary, and makes every optional stage visible
//! as a command line you can check with `--dry-run`. [`wav`] covers the few
//! places where spawning a process for a header is silly.
//!
//! Nothing is applied that the user did not ask for: by default the chain is
//! `decode → f64 → downmix → encode`, with resampling, bit-depth reduction,
//! dither and IR convolution each behind their own opt-in control
//! ([`stages::RenderCfg`], [`stages::loss_chain`]).
//!
//! ## Batch and monitoring
//!
//! [`batch`] runs a queue of files and folders with DSP single-threaded per file
//! and parallelism *across* files, which is what the recursive state requires.
//! [`monitor`] (feature `monitor`) plays a live output device with the same
//! meters and meter semantics as the VST insert ([`meter`]).

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

pub mod abx;
pub mod anthropometry;
pub mod apo;
pub mod apriltag36h11;
pub mod atmosphere;
pub mod batch;
pub mod bem;
pub mod blackwell;
pub mod burst3d;
pub mod child;
pub mod cochlea;
pub mod coloration;
pub mod cuda_report;
pub mod dng;
pub mod dsp;
pub mod ear_graft;
pub mod easy_mode;
pub mod easy_tuning;
pub mod enhance;
pub mod eq_ir;
pub mod equal_loudness;
pub mod error;
pub mod externalization;
pub mod fft;
#[cfg(feature = "cuda")]
pub mod gpu_hoa;
#[cfg(feature = "cuda")]
pub mod gpu_hoa_encode;
pub mod hesuvi;
pub mod hoa;
pub mod hptf;
pub mod hptf_target;
pub mod hrtf_dataset;
pub mod limiter;
pub mod localization;
pub mod loudness;
pub mod magls;
pub mod mask;
pub mod mesh_io;
pub mod meter;
pub mod ntt;
pub mod pchip;
pub mod pcm;
pub mod perceptual_pref;
pub mod pipeline;
pub mod plus;
pub mod probe;
pub mod profile_bundle;
pub mod retinex;
pub mod room;
pub mod scan;
pub mod scattering;
pub mod sofa;
pub mod stage;
pub mod stages;
pub mod stand_to_ear;
pub mod stn;
pub mod tp;
pub mod tracking;
pub mod transducer;
pub mod unmask;
pub mod upmix;
pub mod util;
pub mod vbe;
pub mod wav;
pub mod xtc;
pub mod zbc;

#[cfg(feature = "monitor")]
pub mod monitor;

#[cfg(feature = "cuda")]
pub mod gpu_pan;

pub use error::{Error, Result};

/// Crate version, for the GUI/CLI about box.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// GPU copy of the room FDN frequency-sampled response (see
/// [`abras_cuda::AbrasCudaRuntime::run_fdn_bin_transfer`] and
/// `crates/abras-cuda/kernels/fdn_bins.cu`).
///
/// This is the single entry point the room FDN modules
/// (`room::fdn::diff::DiffFdn`, `room::fdn::gfdn::Gfdn`) should call from their
/// `full_transfer` / `responses` / `band_transfer` paths:
///
/// * `n_ir`, `delays` define `z_q = exp(j pi q / (n_ir/2))` and `z_q^{delays[i]}`
///   (computed here with the same `cos`/`sin` and binary exponentiation as the
///   CPU model);
/// * `a_eff` is the real `n x n` feedback matrix including absorption
///   (`U * Gamma` for DiffFDN, `A` for GFDN);
/// * `diag_scale[i]` multiplies `z_q^{delays[i]}` (`1` for DiffFDN,
///   `1/gamma[band][i]` for a GFDN band);
/// * `b`, `c` are the per-line input/output gains (already multiplied by the
///   position-dependent group gains `g_in`/`g_out` when those are used);
/// * `sum_channels` selects `sum_i H_i` (true) or all `n` channel responses.
///
/// Returns `None` when no CUDA runtime is available or the device call fails;
/// in both cases the caller keeps its CPU result. GPU successes are recorded in
/// [`cuda_report`] under stage `"fdn"`, and device failures as a CPU fallback.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn try_run_fdn_bin_transfer_gpu(
    n_ir: usize,
    delays: &[usize],
    diag_scale: &[f64],
    a_eff: &[f64],
    b: &[f64],
    c: &[f64],
    bins: &[usize],
    sum_channels: bool,
) -> Option<Vec<(f64, f64)>> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_fdn_bin_transfer(n_ir, delays, diag_scale, a_eff, b, c, bins, sum_channels) {
        Ok(out) => {
            cuda_report::record_gpu("fdn", "frequency response (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("fdn", e);
            None
        }
    }
}

/// GPU zero-FMA ACA H-matrix BEM matvec (see
/// [`abras_cuda::AbrasCudaRuntime::run_aca_matvec`] and `crates/abras-cuda/kernels/bem_aca.cu`).
///
/// `plan` must come from `AcaHMatrix::build_cuda_plan(adjoint)` for the same operator
/// the CPU reference applies; `plan.adjoint` selects the forward or exact-adjoint
/// arithmetic. The device arithmetic reproduces `AcaHMatrix::apply` bit for bit.
/// Returns `None` when no CUDA runtime is available or the device call fails; successes
/// are recorded in [`cuda_report`] under stage `"bem-aca"` and device failures as a CPU
/// fallback.
///
/// **Verification-only.** This wrapper has no production caller: the live BEM
/// path builds a cached device operator once per solve (`bem.rs`:
/// `rt.bem_aca_operator` / `bem_fmm_operator` / `bem_dense_operator`, then
/// `CudaBemOperator::apply` per GMRES iteration). Its consumer is the in-crate
/// test `bem.rs::tests::cuda_aca_hmatrix_matches_cpu_bit_exactly_on_sphere_and_head`
/// (through the `aca_bitexact_case` helper), not the `abras-verify` harness.
#[cfg(feature = "cuda")]
pub fn try_run_aca_matvec_gpu(
    plan: &abras_cuda::BemAcaPlan,
    x_re: &[f64],
    x_im: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_aca_matvec(plan, x_re, x_im) {
        Ok(out) => {
            cuda_report::record_gpu(
                "bem-aca",
                format!(
                    "kernel=abras_bem_aca_apply ({}), n={}, blocks={}",
                    if plan.adjoint { "adjoint" } else { "forward" },
                    plan.n,
                    plan.block_count
                ),
            );
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("bem-aca", e);
            None
        }
    }
}

/// GPU per-voxel constant-admittance FDTD boundary (see
/// [`abras_cuda::AbrasCudaRuntime::run_fdtd_beta_map_simulation`] and
/// `crates/abras-cuda/kernels/fdtd_rlc.cu`).
///
/// Bit-identical to [`crate::room::FdtdSolver3d::simulate_with_beta_map`]:
/// `p_prev`/`p_curr` are the step-0 fields, `beta_map[id]` is read on shell
/// voxels, and `out[receiver][step]` records `p_curr` before each update.
/// Returns `None` when no CUDA runtime is available or the device call fails;
/// successes are recorded in [`cuda_report`] under stage `"fdtd-beta"` and
/// device failures as a CPU fallback.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn try_run_fdtd_beta_map_gpu(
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
) -> Option<Vec<Vec<f64>>> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_fdtd_beta_map_simulation(
        p_prev, p_curr, beta_map, nx, ny, nz, lam2, lambda, rec_ids, steps,
    ) {
        Ok(out) => {
            cuda_report::record_gpu("fdtd-beta", "per-voxel beta map (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("fdtd-beta", e);
            None
        }
    }
}

/// GPU parallel-RLC FDTD boundary (see
/// [`abras_cuda::AbrasCudaRuntime::run_fdtd_rlc_simulation`] and
/// `crates/abras-cuda/kernels/fdtd_rlc.cu`).
///
/// Bit-identical to [`crate::room::FdtdSolver3d::run_rlc`]: the coefficient
/// arrays are the host-built material-major values with row stride `mb`.
/// Returns `None` when no CUDA runtime is available or the device call fails;
/// successes are recorded in [`cuda_report`] under stage `"fdtd-rlc"` and
/// device failures as a CPU fallback.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn try_run_fdtd_rlc_gpu(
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
) -> Option<Vec<Vec<f64>>> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_fdtd_rlc_simulation(
        p_prev,
        p_curr,
        material_of_voxel,
        mat_n_branches,
        alpha,
        dc,
        d_s,
        f_per_s,
        mb,
        nx,
        ny,
        nz,
        lam2,
        lambda,
        c_sound,
        kdt,
        rec_ids,
        steps,
    ) {
        Ok(out) => {
            cuda_report::record_gpu("fdtd-rlc", "parallel RLC boundary (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("fdtd-rlc", e);
            None
        }
    }
}

/// Test-only policy for CUDA parity tests: a missing GPU must never silently turn
/// a gate run green. By default an unavailable runtime skips the test body with a
/// loud warning; `ABRAS_REQUIRE_CUDA_TESTS=1` turns that skip into a hard failure
/// naming the test and the reason. `ABRAS_SABOTAGE_CUDA_UNAVAILABLE=1` forces the
/// unavailable path (env-gated sabotage) so the failure leg is provable on a
/// machine that does have a GPU.
#[cfg(test)]
pub(crate) mod cuda_test_policy {
    /// Set to any non-empty, non-`0` value (the gate uses `1`) to demand that
    /// CUDA parity tests run instead of skipping when no device is available.
    pub(crate) const REQUIRE_CUDA_TESTS: &str = "ABRAS_REQUIRE_CUDA_TESTS";
    /// Test-only sabotage: forces every parity site onto the unavailable path.
    #[cfg(feature = "cuda")]
    pub(crate) const SABOTAGE_CUDA_UNAVAILABLE: &str = "ABRAS_SABOTAGE_CUDA_UNAVAILABLE";
    /// Test-only sabotage: forces capability-gated parity sites onto the
    /// unsupported-device path even when the device reports the capability.
    #[cfg(feature = "cuda")]
    pub(crate) const SABOTAGE_CUDA_CAPABILITY: &str = "ABRAS_SABOTAGE_CUDA_CAPABILITY";

    /// Serializes tests that can record the process-global `stage fdn: GPU`
    /// counter through [`try_run_fdn_bin_transfer_gpu`]: the counter lives in
    /// [`crate::cuda_report`], so one test must not sample it across an
    /// interval in which another test may dispatch the kernel. Poison-tolerant:
    /// a failed test must not cascade a lock panic into its siblings.
    pub(crate) fn fdn_stage_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `true` when the raw value counts as an enabled flag: present, non-empty,
    /// and not `"0"`. Pure over the value so the flag semantics are testable
    /// without mutating the process environment shared by concurrent tests.
    pub(crate) fn env_flag_value(value: Option<&str>) -> bool {
        match value {
            Some(v) => !v.is_empty() && v != "0",
            None => false,
        }
    }

    /// Read one flag from the process environment (any non-empty, non-`0` value).
    #[cfg(feature = "cuda")]
    fn env_flag(name: &str) -> bool {
        env_flag_value(std::env::var(name).ok().as_deref())
    }

    /// `true` only for an explicit affirmative: exactly `"1"` or `"true"`.
    /// Sabotage legs are diagnostic switches, so a gate or profiling matrix that
    /// exports every flag as `0`, `false`, or any other value must not perturb a
    /// green run. Pure over the value so the semantics are testable without
    /// mutating the process environment shared by concurrent tests.
    pub(crate) fn sabotage_flag_value(value: Option<&str>) -> bool {
        matches!(value, Some("1") | Some("true"))
    }

    /// Read one sabotage leg from the process environment (explicit `1`/`true` only).
    #[cfg(feature = "cuda")]
    fn sabotage_flag(name: &str) -> bool {
        sabotage_flag_value(std::env::var(name).ok().as_deref())
    }

    /// True when the environment demands CUDA parity tests: any non-empty,
    /// non-`0` value of `ABRAS_REQUIRE_CUDA_TESTS` (the gate uses `1`).
    #[cfg(feature = "cuda")]
    pub(crate) fn require_cuda_tests() -> bool {
        env_flag(REQUIRE_CUDA_TESTS)
    }

    /// True when `ABRAS_SABOTAGE_CUDA_UNAVAILABLE` forces the no-GPU path.
    /// Only an explicit `1`/`true` enables the leg; `0` or any other value does not.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_unavailable_forced() -> bool {
        sabotage_flag(SABOTAGE_CUDA_UNAVAILABLE)
    }

    /// Decide whether a CUDA parity test may run: `true` to proceed, `false` to
    /// skip with a loud warning. When `require` is set, an unavailable GPU is a
    /// hard failure naming the parity test and the reason. Pure over its
    /// arguments so the policy is unit-testable without a GPU and without
    /// mutating the process environment.
    pub(crate) fn require_cuda(
        available: bool,
        require: bool,
        test_name: &str,
        reason: &str,
    ) -> bool {
        if available {
            return true;
        }
        // Only a genuinely missing runtime deserves the hardware-remedy sentence; a
        // sabotage-forced unavailability must not assert a device/driver problem.
        let remedy = if reason.starts_with("forced unavailable by") {
            String::from("unset the sabotage flag to run this test")
        } else {
            format!(
                "Provide a working CUDA device/driver, or unset {REQUIRE_CUDA_TESTS} to allow an explicit skip"
            )
        };
        if require {
            panic!(
                "{REQUIRE_CUDA_TESTS} is set but CUDA parity test `{test_name}` cannot run: \
                 {reason}. {remedy}"
            );
        }
        eprintln!(
            "warning: skipping CUDA parity test `{test_name}`: {reason}; \
             set {REQUIRE_CUDA_TESTS}=1 to make this a hard failure"
        );
        false
    }

    /// True when a device-capability gate forbids the test, honoring the
    /// capability sabotage switch. Pure over its arguments.
    pub(crate) fn capability_gate_supported(device_supported: bool, forced_off: bool) -> bool {
        device_supported && !forced_off
    }

    /// True when `ABRAS_SABOTAGE_CUDA_CAPABILITY` forces the unsupported path.
    /// Only an explicit `1`/`true` enables the leg; `0` or any other value does not.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_capability_forced_off() -> bool {
        sabotage_flag(SABOTAGE_CUDA_CAPABILITY)
    }

    /// The skip/fail explanation for a capability gate. Pure over its inputs so every
    /// branch is testable without mutating the process environment. The sabotage switch,
    /// not the device, is why the test cannot run; on a capable device the message must
    /// never assert a false hardware limitation.
    #[cfg(feature = "cuda")]
    pub(crate) fn capability_skip_reason(
        device_supported: bool,
        forced_off: bool,
        reason: &str,
    ) -> String {
        if forced_off {
            if device_supported {
                format!(
                    "forced unsupported by {SABOTAGE_CUDA_CAPABILITY}; the device satisfies \
                     this capability gate, so the failure is the sabotage flag"
                )
            } else {
                format!(
                    "forced unsupported by {SABOTAGE_CUDA_CAPABILITY}; the device also fails \
                     the genuine gate: {reason}"
                )
            }
        } else {
            reason.to_string()
        }
    }

    /// Apply the skip/fail policy to a device-capability gate (e.g. FP8 needs
    /// CC >= 8.9, FP4 needs CC >= 12.0). Same contract as
    /// [`shared_cuda_runtime_or_skip`]: a test that cannot run must fail hard
    /// under `ABRAS_REQUIRE_CUDA_TESTS`, never skip silently.
    #[cfg(feature = "cuda")]
    pub(crate) fn require_capability_or_skip(
        device_supported: bool,
        test_name: &str,
        reason: &str,
    ) -> bool {
        let forced = cuda_capability_forced_off();
        let why = capability_skip_reason(device_supported, forced, reason);
        require_cuda(
            capability_gate_supported(device_supported, forced),
            require_cuda_tests(),
            test_name,
            &why,
        )
    }

    /// Acquire the process-wide CUDA runtime for a parity test, applying the
    /// skip/fail policy when it is unavailable (or sabotage-forced off). Every
    /// `ABRAS_REQUIRE_CUDA_TESTS`-governed skip site goes through this function.
    #[cfg(feature = "cuda")]
    pub(crate) fn shared_cuda_runtime_or_skip(
        test_name: &str,
    ) -> Option<std::sync::Arc<abras_cuda::AbrasCudaRuntime>> {
        let forced = cuda_unavailable_forced();
        let rt = if forced {
            None
        } else {
            crate::blackwell::shared_cuda_runtime()
        };
        let reason = if forced {
            format!("forced unavailable by {SABOTAGE_CUDA_UNAVAILABLE}")
        } else {
            "no CUDA device/runtime".to_string()
        };
        if require_cuda(rt.is_some(), require_cuda_tests(), test_name, &reason) {
            rt
        } else {
            None
        }
    }

    mod tests {
        use super::*;

        #[test]
        fn cuda_policy_proceeds_when_a_device_is_available() {
            assert!(require_cuda(
                true,
                false,
                "policy_probe",
                "no CUDA device/runtime"
            ));
            assert!(require_cuda(
                true,
                true,
                "policy_probe",
                "no CUDA device/runtime"
            ));
        }

        #[test]
        fn cuda_policy_skips_when_unavailable_and_not_required() {
            assert!(!require_cuda(
                false,
                false,
                "policy_probe",
                "no CUDA device/runtime"
            ));
        }

        #[test]
        #[should_panic(
            expected = "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA parity test `policy_probe` cannot run: no CUDA device/runtime"
        )]
        fn cuda_policy_fails_hard_when_required_and_unavailable() {
            require_cuda(false, true, "policy_probe", "no CUDA device/runtime");
        }

        /// A sabotage-forced skip must not tell the reader to install a GPU/driver: the
        /// remedy names the flag that actually caused it. Sabotage leg: make the branch
        /// emit the hardware sentence and this test goes red.
        #[test]
        #[should_panic(expected = "unset the sabotage flag to run this test")]
        fn cuda_policy_forced_unavailable_names_the_sabotage_flag_not_hardware() {
            require_cuda(
                false,
                true,
                "policy_probe",
                "forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE",
            );
        }

        #[test]
        fn cuda_flag_semantics_require_a_nonempty_nonzero_value() {
            assert!(!env_flag_value(None));
            assert!(!env_flag_value(Some("")));
            assert!(!env_flag_value(Some("0")));
            assert!(env_flag_value(Some("1")));
            assert!(env_flag_value(Some("true")));
        }

        /// Sabotage legs accept only an explicit affirmative (`1` or `true`). Sabotage
        /// leg: restore the lax non-empty/non-`0` rule and the `false`/`stale`
        /// assertions below go red, proving a gate matrix that exports `=0`/`=false`
        /// cannot perturb a green run.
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

        /// All three capability-message branches: the unsupported reason alone, the
        /// sabotage switch on a capable device (must not claim a hardware limit), and the
        /// switch on an incapable device (must still carry the genuine reason).
        /// Sabotage leg: make the helper ignore `device_supported` and the capable-device
        /// assertion goes red by claiming the device fails the gate.
        #[test]
        #[cfg(feature = "cuda")]
        fn capability_skip_reason_branches_name_the_real_cause() {
            let genuine = "device CC 8.6 is below the FP8 gate (CC >= 8.9)";

            let unsupported = capability_skip_reason(false, false, genuine);
            assert_eq!(unsupported, genuine);
            assert!(!unsupported.contains(SABOTAGE_CUDA_CAPABILITY));
            assert!(!unsupported.contains("device satisfies"));

            let capable_forced = capability_skip_reason(true, true, genuine);
            assert!(capable_forced.contains(SABOTAGE_CUDA_CAPABILITY));
            assert!(
                capable_forced.contains("device satisfies this capability gate"),
                "{capable_forced}"
            );
            assert!(
                !capable_forced.contains("also fails") && !capable_forced.contains(genuine),
                "a capable device must not be blamed: {capable_forced}"
            );

            let incapable_forced = capability_skip_reason(false, true, genuine);
            assert!(incapable_forced.contains(SABOTAGE_CUDA_CAPABILITY));
            assert!(
                incapable_forced.contains("also fails the genuine gate")
                    && incapable_forced.contains(genuine),
                "{incapable_forced}"
            );
            assert!(!incapable_forced.contains("device satisfies"));
        }

        #[test]
        fn capability_gate_honors_device_and_sabotage_flags() {
            assert!(capability_gate_supported(true, false));
            assert!(!capability_gate_supported(false, false));
            assert!(!capability_gate_supported(true, true));
            assert!(!capability_gate_supported(false, true));
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod fdn_gpu_parity {
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;
    use crate::room::Pcg64;
    use crate::room::fdn::diff::{DiffFdn, DiffFdnConfig, DiffFdnLoss};
    use crate::room::fdn::gfdn::{Gfdn, GfdnConfig};

    fn diff_config() -> DiffFdnConfig {
        DiffFdnConfig {
            delays: vec![29, 37, 43, 53],
            gamma: 0.97,
            sample_rate: 48_000.0,
            n_ir: 1024,
            batch_bins: 64,
            learning_rate: 1e-2,
            alpha: 1.0,
            loss: DiffFdnLoss::Eurasip2025,
            max_epochs: 1,
            temporal_every: 1,
            seed: 7,
        }
    }

    /// GPU full transfer and per-channel responses against the CPU model, at the
    /// CPU test's 1e-8 bin tolerance (`frequency_response_matches_the_time_domain_recursion`).
    #[test]
    fn diff_fdn_gpu_matches_cpu_transfer_and_responses() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("diff_fdn_gpu_matches_cpu_transfer_and_responses")
        else {
            return;
        };
        let _fdn_lock = crate::cuda_test_policy::fdn_stage_test_lock();
        let cfg = diff_config();
        let net = DiffFdn::new(cfg.clone()).expect("valid DiffFDN config");
        let n = cfg.delays.len();
        let u = net.feedback_matrix();
        let gamma_m: Vec<f64> = cfg
            .delays
            .iter()
            .map(|&m| cfg.gamma.powi(m as i32))
            .collect();
        let mut a_eff = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a_eff[i * n + j] = u[i * n + j] * gamma_m[j];
            }
        }
        let b = net.params().b.clone();
        let c = net.params().c.clone();
        let ones = vec![1.0_f64; n];
        let bins: Vec<usize> = (0..cfg.n_ir / 2 + 1).collect();

        let cpu = net.full_transfer().expect("CPU transfer");
        let gpu = rt
            .run_fdn_bin_transfer(cfg.n_ir, &cfg.delays, &ones, &a_eff, &b, &c, &bins, true)
            .expect("GPU transfer");
        assert_eq!(gpu.len(), cpu.len());
        let mut max_err = 0.0_f64;
        for (k, (h, g)) in cpu.iter().zip(&gpu).enumerate() {
            max_err = max_err.max((g.0 - h.re).abs()).max((g.1 - h.im).abs());
            assert!(
                (g.0 - h.re).abs() < 1e-8 && (g.1 - h.im).abs() < 1e-8,
                "DiffFDN bin {k}: GPU {:?} vs CPU {:?}",
                g,
                (h.re, h.im)
            );
        }
        eprintln!(
            "DiffFDN full_transfer: {} bins, max |GPU-CPU| = {max_err:e}",
            cpu.len()
        );

        // Per-channel responses on a strided bin subset.
        let subset: Vec<usize> = (0..cfg.n_ir / 2 + 1).step_by(7).collect();
        let cpu_ch = net.responses(&subset).expect("CPU responses");
        let gpu_ch = rt
            .run_fdn_bin_transfer(cfg.n_ir, &cfg.delays, &ones, &a_eff, &b, &c, &subset, false)
            .expect("GPU responses");
        assert_eq!(gpu_ch.len(), subset.len() * n);
        let mut max_ch = 0.0_f64;
        for (bi, h) in cpu_ch.iter().enumerate() {
            for ch in 0..n {
                let g = gpu_ch[bi * n + ch];
                max_ch = max_ch
                    .max((g.0 - h[ch].re).abs())
                    .max((g.1 - h[ch].im).abs());
                assert!(
                    (g.0 - h[ch].re).abs() < 1e-8 && (g.1 - h[ch].im).abs() < 1e-8,
                    "DiffFDN bin {} channel {ch}: GPU {:?} vs CPU {:?}",
                    subset[bi],
                    g,
                    (h[ch].re, h[ch].im)
                );
            }
        }
        eprintln!(
            "DiffFDN responses: {} bins x {n} channels, max |GPU-CPU| = {max_ch:e}",
            subset.len()
        );
    }

    /// Reconstruct the GFDN initialization draws (equivalent to the private
    /// `b`/`c` fields): `Pcg64::new(seed, 0x6FD)`, upper-triangle `W` first,
    /// then `b[k][i]`, `c[k][i]` per line, all scaled by `1/N`.
    fn gfdn_gains(cfg: &GfdnConfig, g: usize, np: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let n = g * np;
        let mut rng = Pcg64::new(cfg.seed, 0x6FD);
        let w_lim = 1.0 / (n as f64).sqrt();
        let bc_lim = 1.0 / n as f64;
        let mut b = vec![vec![0.0_f64; np]; g];
        let mut c = vec![vec![0.0_f64; np]; g];
        for k in 0..g {
            for i in 0..np {
                for _ in (i + 1)..np {
                    let _ = (2.0 * rng.next_f64() - 1.0) * w_lim;
                }
                b[k][i] = (2.0 * rng.next_f64() - 1.0) * bc_lim;
                c[k][i] = (2.0 * rng.next_f64() - 1.0) * bc_lim;
            }
        }
        (b, c)
    }

    fn check_gfdn(cfg: GfdnConfig, label: &str) {
        let Some(rt) = shared_cuda_runtime_or_skip("gfdn_gpu_matches_cpu_band_transfer") else {
            return;
        };
        let net = Gfdn::new(cfg.clone()).expect("valid GFDN config");
        let g = net.groups();
        let np = net.lines_per_group();
        let (b, c) = gfdn_gains(&cfg, g, np);
        let b_flat: Vec<f64> = b.concat();
        let c_flat: Vec<f64> = c.concat();
        let a_eff = net.feedback_matrix();
        let delays: Vec<usize> = cfg.delays.concat();
        let bins: Vec<usize> = (0..net.n_bins()).collect();

        for band in 0..net.n_bands() {
            let gamma = net.gamma(band);
            let diag: Vec<f64> = gamma.concat().iter().map(|v| 1.0 / v).collect();
            let cpu = net.band_transfer(band).expect("CPU band transfer");
            let gpu = rt
                .run_fdn_bin_transfer(
                    cfg.n_ir, &delays, &diag, &a_eff, &b_flat, &c_flat, &bins, true,
                )
                .expect("GPU band transfer");
            assert_eq!(gpu.len(), cpu.len());
            let scale = cpu.iter().fold(1.0_f64, |m, h| m.max(h.norm()));
            let mut max_err = 0.0_f64;
            for (q, (h, gg)) in cpu.iter().zip(&gpu).enumerate() {
                max_err = max_err.max((gg.0 - h.re).abs()).max((gg.1 - h.im).abs());
                assert!(
                    (gg.0 - h.re).abs() < 1e-9 * scale && (gg.1 - h.im).abs() < 1e-9 * scale,
                    "GFDN {label} band {band} bin {q}: GPU {gg:?} vs CPU {:?}",
                    (h.re, h.im)
                );
            }
            eprintln!(
                "GFDN {label} band {band}: {} bins, max |GPU-CPU| = {max_err:e} (scale {scale:e})",
                cpu.len()
            );
        }
    }

    /// GPU band transfer against the CPU model for a single decoupled group and a
    /// coupled two-group network, at the CPU test's `1e-9 * scale` tolerance.
    #[test]
    fn gfdn_gpu_matches_cpu_band_transfer() {
        let _fdn_lock = crate::cuda_test_policy::fdn_stage_test_lock();
        let single = GfdnConfig {
            delays: vec![vec![29, 37, 43, 53]],
            t60: vec![vec![0.005]],
            sample_rate: 48_000.0,
            n_ir: 1024,
            phi: Vec::new(),
            direct_path: Vec::new(),
            seed: 7,
        };
        check_gfdn(single, "single-group");

        let theta = 0.4_f64;
        let (s, co) = theta.sin_cos();
        let coupled = GfdnConfig {
            delays: vec![vec![13, 19], vec![23, 29]],
            t60: vec![vec![0.004], vec![0.004]],
            sample_rate: 48_000.0,
            n_ir: 1024,
            phi: vec![co, -s, s, co],
            direct_path: Vec::new(),
            seed: 7,
        };
        check_gfdn(coupled, "coupled-two-group");
    }

    /// A numerically singular system must be reported by the device exactly as the
    /// CPU `cmat_inverse` rejects it (pivot `<= 1e-300`).
    #[test]
    fn fdn_gpu_reports_singular_system() {
        let Some(rt) = shared_cuda_runtime_or_skip("fdn_gpu_reports_singular_system") else {
            return;
        };
        // n = 1, delay 1, a_eff = 1 -> S(0) = z^1 - 1 = 0.
        let err = rt
            .run_fdn_bin_transfer(64, &[1], &[1.0], &[1.0], &[1.0], &[1.0], &[0], true)
            .expect_err("singular bin 0 must be rejected");
        assert!(
            err.contains("singular"),
            "unexpected singular-path error: {err}"
        );
    }

    /// The core-level shim must record the `fdn` stage in `cuda_report` and return
    /// the same values as the raw device call.
    #[test]
    fn fdn_gpu_shim_records_cuda_report_stage() {
        let Some(rt) = shared_cuda_runtime_or_skip("fdn_gpu_shim_records_cuda_report_stage") else {
            return;
        };
        let _fdn_lock = crate::cuda_test_policy::fdn_stage_test_lock();
        let cfg = diff_config();
        let net = DiffFdn::new(cfg.clone()).expect("valid DiffFDN config");
        let n = cfg.delays.len();
        let u = net.feedback_matrix();
        let gamma_m: Vec<f64> = cfg
            .delays
            .iter()
            .map(|&m| cfg.gamma.powi(m as i32))
            .collect();
        let mut a_eff = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a_eff[i * n + j] = u[i * n + j] * gamma_m[j];
            }
        }
        let bins = [0usize, 1, 7, 511];
        let raw = rt
            .run_fdn_bin_transfer(
                cfg.n_ir,
                &cfg.delays,
                &vec![1.0; n],
                &a_eff,
                &net.params().b,
                &net.params().c,
                &bins,
                true,
            )
            .expect("GPU transfer");
        let via_shim = crate::try_run_fdn_bin_transfer_gpu(
            cfg.n_ir,
            &cfg.delays,
            &vec![1.0; n],
            &a_eff,
            &net.params().b,
            &net.params().c,
            &bins,
            true,
        )
        .expect("shim must reach the device");
        assert_eq!(raw, via_shim);
        let summary = crate::cuda_report::summary();
        assert!(
            summary
                .lines
                .iter()
                .any(|l| l.starts_with("stage fdn: GPU")),
            "cuda_report must record the fdn GPU stage, got {:?}",
            summary.lines
        );
    }
}

/// GPU copy of the NUPOLA `f64` spectral multiply-accumulate
/// (`plus.rs`: `NupolaFloatLevel::push_partial_chunk` / `push_completed_block`).
///
/// Terms are `[n_terms][nbins]`, term 0 first, in exactly the order the CPU loops
/// accumulate them; the device kernel applies the same `Complex::mul` / `Complex::add`
/// operations with explicit non-contracted IEEE `f64` arithmetic, so the result is
/// bit-identical. Returns `None` when no CUDA runtime is available or the device call
/// fails; GPU successes are recorded under stage `"nupola-mac"`, failures as CPU
/// fallbacks.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn try_run_nupola_spectral_mac_f64(
    x_re: &[f64],
    x_im: &[f64],
    h_re: &[f64],
    h_im: &[f64],
    acc_re: &[f64],
    acc_im: &[f64],
    nbins: usize,
    n_terms: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_nupola_spectral_mac_f64(x_re, x_im, h_re, h_im, acc_re, acc_im, nbins, n_terms) {
        Ok(out) => {
            cuda_report::record_gpu("nupola-mac", "f64 spectral MAC (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("nupola-mac", e);
            None
        }
    }
}

/// GPU copy of the order-7 MagLS binaural decode (`upmix.rs`:
/// `HoaBinauralWeights::decode_bin`): one 64-term spectral MAC per ear per bin.
///
/// Terms are packed by ACN channel in ascending order, exactly the order the CPU
/// loop `l = l.add(dec_l[k][c].mul(sh[c][k]))` accumulates; the device kernel
/// applies the same explicit non-contracted IEEE `f64` operations, so the decoded
/// bins are bit-identical to the CPU reference. Returns `None` when no CUDA
/// runtime is available or the device call fails; GPU successes are recorded
/// under stage `"upmix-hoa-decode"`, failures as CPU fallbacks.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn try_run_upmix_hoa_decode_mac_f64(
    x_re: &[f64],
    x_im: &[f64],
    h_re: &[f64],
    h_im: &[f64],
    acc_re: &[f64],
    acc_im: &[f64],
    nbins: usize,
    n_terms: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_nupola_spectral_mac_f64(x_re, x_im, h_re, h_im, acc_re, acc_im, nbins, n_terms) {
        Ok(out) => {
            cuda_report::record_gpu("upmix-hoa-decode", "order-7 MagLS decode MAC (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("upmix-hoa-decode", e);
            None
        }
    }
}

/// GPU copy of the NUPOLA Goldilocks-domain spectral multiply-accumulate
/// (`plus.rs`: `NupolaNttLevel::push_partial_chunk` / `push_completed_block`).
///
/// Exact integer arithmetic (`mod_add(acc, mod_mul(x, h))` per term), so the device
/// result is bit-identical to the CPU field arithmetic. `modulus` is the Goldilocks
/// prime, passed at runtime and validated by the runtime.
#[cfg(feature = "cuda")]
pub fn try_run_nupola_spectral_mac_ntt(
    x: &[u64],
    h: &[u64],
    acc: &[u64],
    nbins: usize,
    n_terms: usize,
    modulus: u64,
) -> Option<Vec<u64>> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_nupola_spectral_mac_ntt(x, h, acc, nbins, n_terms, modulus) {
        Ok(out) => {
            cuda_report::record_gpu("nupola-mac-ntt", "Goldilocks spectral MAC (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("nupola-mac-ntt", e);
            None
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod nupola_mac_gpu_parity {
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;
    use crate::fft::Complex;
    use crate::ntt::{GOLDILOCKS_P, mod_add, mod_mul};

    /// Deterministic xorshift64 stream (no dependency on any engine RNG).
    fn next_bits(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Mantissas with 52 significant bits and exponents spanning `2^-40 .. 2^40`, so a
    /// single contracted FMA anywhere in the reduction changes at least one output bit.
    fn next_f64(state: &mut u64) -> f64 {
        let bits = next_bits(state);
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        let exp = ((bits >> 1) % 81) as i32 - 40;
        let mant = 1.0 + ((bits >> 12) & ((1u64 << 52) - 1)) as f64 / (1u64 << 52) as f64;
        sign * mant * 2.0_f64.powi(exp)
    }

    // Mirrors the GPU kernel's two input and two output buffers plus sizes;
    // splitting it would obscure the bit-parity comparison it exists to make.
    #[allow(clippy::too_many_arguments)]
    fn cpu_mac_f64(
        x_re: &[f64],
        x_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        acc_re: &[f64],
        acc_im: &[f64],
        nbins: usize,
        n_terms: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        // Exactly `plus.rs`:
        //   acc[k] = acc[k].add(x[t][k].mul(h[t][k]))   for t ascending.
        let mut re = acc_re.to_vec();
        let mut im = acc_im.to_vec();
        for k in 0..nbins {
            let mut a = Complex::new(re[k], im[k]);
            for t in 0..n_terms {
                let idx = t * nbins + k;
                a = a.add(
                    Complex::new(x_re[idx], x_im[idx]).mul(Complex::new(h_re[idx], h_im[idx])),
                );
            }
            re[k] = a.re;
            im[k] = a.im;
        }
        (re, im)
    }

    /// Bit-exact parity of the `f64` NUPOLA MAC against the CPU accumulation order,
    /// across shapes from 1x1 to the real engine shape (4097 bins x 9 slots x 6 parts).
    #[test]
    fn nupola_mac_f64_is_bit_identical_to_cpu_on_live_gpu() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("nupola_mac_f64_is_bit_identical_to_cpu_on_live_gpu")
        else {
            return;
        };
        let shapes = [
            (1usize, 1usize),
            (17, 1),
            (64, 9),
            (257, 32),
            (1024, 5),
            (4097, 54),
        ];
        for (nbins, n_terms) in shapes {
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ ((nbins as u64) << 32) ^ n_terms as u64;
            let need = nbins * n_terms;
            let mut x_re = vec![0.0_f64; need];
            let mut x_im = vec![0.0_f64; need];
            let mut h_re = vec![0.0_f64; need];
            let mut h_im = vec![0.0_f64; need];
            for i in 0..need {
                x_re[i] = next_f64(&mut state);
                x_im[i] = next_f64(&mut state);
                h_re[i] = next_f64(&mut state);
                h_im[i] = next_f64(&mut state);
            }
            // Nonzero starting accumulator, as the partition-0 MAC sees after the tail.
            let mut acc_re = vec![0.0_f64; nbins];
            let mut acc_im = vec![0.0_f64; nbins];
            for k in 0..nbins {
                acc_re[k] = next_f64(&mut state);
                acc_im[k] = next_f64(&mut state);
            }

            let (cpu_re, cpu_im) =
                cpu_mac_f64(&x_re, &x_im, &h_re, &h_im, &acc_re, &acc_im, nbins, n_terms);
            let (gpu_re, gpu_im) = rt
                .run_nupola_spectral_mac_f64(
                    &x_re, &x_im, &h_re, &h_im, &acc_re, &acc_im, nbins, n_terms,
                )
                .unwrap_or_else(|e| panic!("NUPOLA f64 MAC {nbins}x{n_terms}: {e}"));
            let mut mismatches = 0usize;
            let mut first = None;
            for k in 0..nbins {
                for (c, g) in [(cpu_re[k], gpu_re[k]), (cpu_im[k], gpu_im[k])] {
                    if c.to_bits() != g.to_bits() {
                        mismatches += 1;
                        first.get_or_insert((k, c, g));
                    }
                }
            }
            assert_eq!(
                mismatches, 0,
                "NUPOLA f64 MAC {nbins} bins x {n_terms} terms: {mismatches} component(s) \
                 differ from the CPU order, first {:?}",
                first
            );
            eprintln!(
                "NUPOLA f64 MAC: nbins={nbins} n_terms={n_terms} \
                 components={} all bit-identical",
                nbins * 2
            );
        }
    }

    /// Exact parity of the Goldilocks NUPOLA MAC across shapes and edge values.
    #[test]
    fn nupola_mac_ntt_is_exact_on_live_gpu() {
        let Some(rt) = shared_cuda_runtime_or_skip("nupola_mac_ntt_is_exact_on_live_gpu") else {
            return;
        };
        let shapes = [(1usize, 1usize), (31, 7), (128, 16), (255, 3), (1024, 54)];
        let edges = [0u64, 1, 2, GOLDILOCKS_P - 1, GOLDILOCKS_P - 2, 1 << 63];
        for (nbins, n_terms) in shapes {
            let mut state = 0x0D15_EA5E_5EED_1234u64 ^ ((nbins as u64) << 17) ^ n_terms as u64;
            let need = nbins * n_terms;
            let mut x = vec![0u64; need];
            let mut h = vec![0u64; need];
            for i in 0..need {
                x[i] = if i < edges.len() {
                    edges[i]
                } else {
                    next_bits(&mut state) % GOLDILOCKS_P
                };
                h[i] = if i < edges.len() {
                    edges[edges.len() - 1 - i]
                } else {
                    next_bits(&mut state) % GOLDILOCKS_P
                };
            }
            let mut acc = vec![0u64; nbins];
            for (k, a) in acc.iter_mut().enumerate() {
                *a = if k < edges.len() {
                    edges[k]
                } else {
                    next_bits(&mut state) % GOLDILOCKS_P
                };
            }
            let mut cpu = acc.clone();
            for (k, slot) in cpu.iter_mut().enumerate() {
                for t in 0..n_terms {
                    let idx = t * nbins + k;
                    *slot = mod_add(*slot, mod_mul(x[idx], h[idx]));
                }
            }
            let gpu = rt
                .run_nupola_spectral_mac_ntt(&x, &h, &acc, nbins, n_terms, GOLDILOCKS_P)
                .unwrap_or_else(|e| panic!("NUPOLA NTT MAC {nbins}x{n_terms}: {e}"));
            assert_eq!(
                gpu, cpu,
                "NUPOLA NTT MAC {nbins} bins x {n_terms} terms must be exact"
            );
            eprintln!(
                "NUPOLA NTT MAC: nbins={nbins} n_terms={n_terms} bins={} all exact",
                gpu.len()
            );
        }
        // A non-Goldilocks modulus must be rejected rather than silently mis-reduced.
        let err = rt
            .run_nupola_spectral_mac_ntt(&[1], &[1], &[0], 1, 1, 0xFFFF_FFFF_FFFF_FFC5)
            .expect_err("non-Goldilocks modulus must be rejected");
        assert!(err.contains("Goldilocks"), "unexpected error: {err}");
    }

    /// The core-level shims must record both `cuda_report` stages and return values
    /// identical to the raw device calls.
    #[test]
    fn nupola_mac_shims_record_cuda_report_stages() {
        let Some(rt) = shared_cuda_runtime_or_skip("nupola_mac_shims_record_cuda_report_stages")
        else {
            return;
        };
        let mut state = 0x6736_4D45_0000_0002u64;
        let (nbins, n_terms) = (129usize, 4usize);
        let need = nbins * n_terms;
        let mut x_re = vec![0.0_f64; need];
        let mut x_im = vec![0.0_f64; need];
        let mut h_re = vec![0.0_f64; need];
        let mut h_im = vec![0.0_f64; need];
        for i in 0..need {
            x_re[i] = next_f64(&mut state);
            x_im[i] = next_f64(&mut state);
            h_re[i] = next_f64(&mut state);
            h_im[i] = next_f64(&mut state);
        }
        let acc_re = vec![0.0_f64; nbins];
        let acc_im = vec![0.0_f64; nbins];
        let raw_f = rt
            .run_nupola_spectral_mac_f64(
                &x_re, &x_im, &h_re, &h_im, &acc_re, &acc_im, nbins, n_terms,
            )
            .expect("raw f64 MAC");
        let shim_f = crate::try_run_nupola_spectral_mac_f64(
            &x_re, &x_im, &h_re, &h_im, &acc_re, &acc_im, nbins, n_terms,
        )
        .expect("f64 shim must reach the device");
        assert_eq!(raw_f, shim_f);

        let x = vec![123_456_789u64; need];
        let h = vec![987_654_321u64; need];
        let acc = vec![0u64; nbins];
        let raw_n = rt
            .run_nupola_spectral_mac_ntt(&x, &h, &acc, nbins, n_terms, GOLDILOCKS_P)
            .expect("raw NTT MAC");
        let shim_n =
            crate::try_run_nupola_spectral_mac_ntt(&x, &h, &acc, nbins, n_terms, GOLDILOCKS_P)
                .expect("NTT shim must reach the device");
        assert_eq!(raw_n, shim_n);

        let summary = crate::cuda_report::summary();
        for stage in ["nupola-mac", "nupola-mac-ntt"] {
            let prefix = format!("stage {stage}: GPU");
            assert!(
                summary.lines.iter().any(|l| l.starts_with(&prefix)),
                "cuda_report must record the {stage} GPU stage, got {:?}",
                summary.lines
            );
        }
    }
}

/// GPU copy of `room::ScatteringFdn::synthesize_stereo_tail`.
///
/// The paraunitary matrix, delays and absorption coefficients are built on the host with
/// the CPU expressions; the device replays the per-sample recursion op-for-op, so
/// `(ir_l, ir_r)` is bit-identical to the CPU tail. Returns `None` when no CUDA runtime
/// is available or the device call fails; successes are recorded under stage
/// `"room-tail"`, failures as CPU fallbacks.
#[cfg(feature = "cuda")]
pub fn try_run_fdn_tail_gpu(
    sample_rate: u32,
    rt60_dc_s: f64,
    rt60_nyq_s: f64,
    len: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_fdn_tail_f64(sample_rate, rt60_dc_s, rt60_nyq_s, len) {
        Ok(out) => {
            cuda_report::record_gpu("room-tail", "scattering FDN tail (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("room-tail", e);
            None
        }
    }
}

/// GPU copy of `room::generate_velvet_noise`.
///
/// The device replays the exact CPU PCG64 stream (same generator, seeding, draw order
/// and `f64` scaling), so the ternary sequence is bit-identical. Returns `None` when no
/// CUDA runtime is available or the device call fails; successes are recorded under
/// stage `"velvet"`, failures as CPU fallbacks.
#[cfg(feature = "cuda")]
pub fn try_run_velvet_noise_gpu(
    len: usize,
    sample_rate: u32,
    density_hz: f64,
    seed: u64,
) -> Option<Vec<f64>> {
    let rt = blackwell::shared_cuda_runtime()?;
    match rt.run_velvet_noise_f64(len, sample_rate, density_hz, seed) {
        Ok(out) => {
            cuda_report::record_gpu("velvet", "ternary velvet noise (gpu)");
            Some(out)
        }
        Err(e) => {
            cuda_report::record_cpu_fallback("velvet", e);
            None
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod room_tail_gpu_parity {
    use crate::cuda_test_policy::shared_cuda_runtime_or_skip;

    /// Scattering-FDN tail parity across rates, lossless/damped configurations and
    /// lengths: every sample of both ears must be bit-identical to the CPU recursion.
    #[test]
    fn fdn_tail_is_bit_identical_to_cpu_on_live_gpu() {
        let Some(rt) = shared_cuda_runtime_or_skip("fdn_tail_is_bit_identical_to_cpu_on_live_gpu")
        else {
            return;
        };
        let cases: [(u32, f64, f64, usize); 8] = [
            (48_000, f64::INFINITY, f64::INFINITY, 1),
            (48_000, f64::INFINITY, f64::INFINITY, 7),
            (48_000, f64::INFINITY, f64::INFINITY, 64),
            (44_100, f64::INFINITY, f64::INFINITY, 512),
            (48_000, 0.22, 0.12, 2_880),
            (48_000, 2.0, 1.1, 4_801),
            (96_000, 1.5, 0.8, 1_000),
            (8_000, 0.3, 0.2, 333),
        ];
        for (rate, dc, nyq, len) in cases {
            let mut cpu = crate::room::ScatteringFdn::new(rate, dc, nyq);
            let (cpu_l, cpu_r) = cpu.synthesize_stereo_tail(len);
            let (gpu_l, gpu_r) = rt
                .run_fdn_tail_f64(rate, dc, nyq, len)
                .unwrap_or_else(|e| panic!("FDN tail {rate} Hz len={len}: {e}"));
            assert_eq!(gpu_l.len(), len);
            assert_eq!(gpu_r.len(), len);
            let mut mismatches = 0usize;
            let mut first = None;
            for (n, ((cl, gl), (cr, gr))) in cpu_l
                .iter()
                .zip(&gpu_l)
                .zip(cpu_r.iter().zip(&gpu_r))
                .enumerate()
            {
                if cl.to_bits() != gl.to_bits() {
                    mismatches += 1;
                    first.get_or_insert((n, "L", *cl, *gl));
                }
                if cr.to_bits() != gr.to_bits() {
                    mismatches += 1;
                    first.get_or_insert((n, "R", *cr, *gr));
                }
            }
            assert_eq!(
                mismatches, 0,
                "FDN tail {rate} Hz rt60=({dc}, {nyq}) len={len}: {mismatches} sample(s) \
                 differ from the CPU recursion, first {first:?}"
            );
            eprintln!(
                "FDN tail: rate={rate} rt60=({dc}, {nyq}) len={len} samples={} all \
                 bit-identical",
                len * 2
            );
        }
    }

    /// Velvet-noise parity across lengths, rates, densities and seeds. The device
    /// replays the CPU PCG64 stream, so the arrays must match bit for bit; the same
    /// seed must reproduce and a different seed must differ.
    #[test]
    fn velvet_noise_is_bit_identical_to_cpu_on_live_gpu() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("velvet_noise_is_bit_identical_to_cpu_on_live_gpu")
        else {
            return;
        };
        let cases: [(usize, u32, f64, u64); 6] = [
            (1, 48_000, 2_200.0, 0xF00D),
            (64, 48_000, 2_200.0, 0xF00D),
            (960, 48_000, 2_200.0, 0xF00D),
            (4_800, 44_100, 2_000.0, 0x1234_5678),
            (48_000, 96_000, 2_000.0, 0xCAFE),
            (1_000, 8_000, 5_000.0, 7),
        ];
        for (len, rate, density, seed) in cases {
            let cpu = crate::room::generate_velvet_noise(len, rate, density, seed);
            let gpu = rt
                .run_velvet_noise_f64(len, rate, density, seed)
                .unwrap_or_else(|e| panic!("velvet len={len} rate={rate}: {e}"));
            assert_eq!(gpu.len(), len);
            let mismatches = cpu
                .iter()
                .zip(&gpu)
                .filter(|(c, g)| c.to_bits() != g.to_bits())
                .count();
            let nonzero = gpu.iter().filter(|v| **v != 0.0).count();
            let cpu_nonzero = cpu.iter().filter(|v| **v != 0.0).count();
            assert_eq!(
                mismatches, 0,
                "velvet len={len} rate={rate} density={density} seed={seed:#x}: \
                 {mismatches} sample(s) differ from the CPU PCG64 sequence"
            );
            assert_eq!(nonzero, cpu_nonzero);
            if len >= 960 {
                assert!(
                    nonzero > 0,
                    "velvet len={len} rate={rate}: sequence is all zeros"
                );
            }
            // Same seed reproduces exactly.
            let again = rt
                .run_velvet_noise_f64(len, rate, density, seed)
                .expect("velvet rerun");
            assert_eq!(again, gpu, "velvet seed {seed:#x} must reproduce");
            eprintln!(
                "velvet: len={len} rate={rate} density={density} seed={seed:#x} \
                 pulses={nonzero} all bit-identical"
            );
        }
        // A different seed must produce a different sequence.
        let a = rt
            .run_velvet_noise_f64(4_800, 48_000, 2_200.0, 1)
            .expect("seed 1");
        let b = rt
            .run_velvet_noise_f64(4_800, 48_000, 2_200.0, 2)
            .expect("seed 2");
        assert_ne!(a, b, "different seeds must give different velvet sequences");
    }

    /// Both shims must record their `cuda_report` stage and return exactly the raw
    /// device values.
    #[test]
    fn room_tail_shims_record_cuda_report_stages() {
        let Some(rt) = shared_cuda_runtime_or_skip("room_tail_shims_record_cuda_report_stages")
        else {
            return;
        };
        let raw_tail = rt
            .run_fdn_tail_f64(48_000, 0.22, 0.12, 256)
            .expect("raw FDN tail");
        let shim_tail = crate::try_run_fdn_tail_gpu(48_000, 0.22, 0.12, 256)
            .expect("room-tail shim must reach the device");
        assert_eq!(raw_tail, shim_tail);

        let raw_velvet = rt
            .run_velvet_noise_f64(512, 48_000, 2_200.0, 0xF00D)
            .expect("raw velvet");
        let shim_velvet = crate::try_run_velvet_noise_gpu(512, 48_000, 2_200.0, 0xF00D)
            .expect("velvet shim must reach the device");
        assert_eq!(raw_velvet, shim_velvet);

        let summary = crate::cuda_report::summary();
        for stage in ["room-tail", "velvet"] {
            let prefix = format!("stage {stage}: GPU");
            assert!(
                summary.lines.iter().any(|l| l.starts_with(&prefix)),
                "cuda_report must record the {stage} GPU stage, got {:?}",
                summary.lines
            );
        }
    }
}
