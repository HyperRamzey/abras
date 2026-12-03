//! Batched per-bin PAE routing matrix (`pae_upmix.cu`), the GPU copy of the
//! 7.1.4 / 9.1.6 panning stage in `abras-core/src/upmix.rs`:
//!
//! * [`PaeUpmixLayout::Surround714`] — `route_bin_exact`, out[0..11] =
//!   `FL FR FC BL BR SL SR TFL TFR TBL TBR`;
//! * [`PaeUpmixLayout::Surround916`] — `route_bin_exact_916`, out[0..15] =
//!   `FL FR FC BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC`.
//!
//! The kernel consumes the primary/ambient split produced by
//! [`AbrasCudaRuntime::run_upmix_pae_bins`] (`upmix_pae.cu`), the per-bin
//! center-extraction weight `kappa`, and the per-bin ambient partition weights
//! `[SL BL TFL TBL]` (left) / `[SR BR TFR TBR]` (right). Every output is one
//! thread (`blockIdx.y` bed, linear x bin), so warp loads and stores are
//! coalesced 16-byte `double2` accesses over interleaved `[re, im]` data.
//!
//! Bit-exactness: the kernel replays the CPU expression tree with ordered
//! `__dadd_rn` / `__dsub_rn` / `__dmul_rn` only. The values the CPU computes
//! from loop-invariant scalars (`FRAC_1_SQRT_2`, `1.0 / FRAC_1_SQRT_2`, and
//! `wide / FRAC_1_SQRT_2`) are precomputed here with the identical IEEE
//! division, so the kernel has no `div.rn`/`sqrt.rn` and its SASS audit runs
//! with the strict `ieee_div_sqrt = false` policy.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaModule, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::AbrasCudaRuntime;

/// Embedded batched PAE routing-matrix kernel (`pae_upmix.cu`).
pub const KERNEL_PAE_UPMIX_CU: &str = include_str!("../kernels/pae_upmix.cu");

/// Exported kernel symbol in [`KERNEL_PAE_UPMIX_CU`].
pub const PAE_UPMIX_ENTRY: &str = "abras_pae_upmix_bins";

/// Target speaker layout of the routing matrix.
///
/// Bed counts mirror `abras_core::upmix::{BEDS_714, BEDS_916}`; this crate does
/// not depend on `abras-core`, so the core parity test asserts them side by
/// side rather than sharing a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaeUpmixLayout {
    /// 7.1.4 non-LFE beds, `FL FR FC BL BR SL SR TFL TFR TBL TBR`.
    Surround714,
    /// 9.1.6 non-LFE beds, `FL FR FC BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC`.
    Surround916,
}

impl PaeUpmixLayout {
    /// Number of routed non-LFE beds.
    #[inline]
    pub fn beds(self) -> usize {
        match self {
            Self::Surround714 => 11,
            Self::Surround916 => 15,
        }
    }

    /// Stable layout label used in reports.
    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Surround714 => "7.1.4",
            Self::Surround916 => "9.1.6",
        }
    }

    /// Kernel `layout` argument.
    #[inline]
    fn device_tag(self) -> i32 {
        match self {
            Self::Surround714 => 0,
            Self::Surround916 => 1,
        }
    }
}

/// Process-global lazy module cache, keyed by the runtime's unique instance id.
///
/// The runtime's `init()` compiles the twenty resident modules; this kernel is
/// loaded on first dispatch instead of widening that constructor. A CUDA module
/// belongs to the context that loaded it, and a context address can be reused
/// after a runtime is dropped, so the key is [`AbrasCudaRuntime`]'s monotonic
/// `instance_id` rather than the context pointer: a later runtime never reuses
/// a module loaded into an earlier, destroyed context.
fn pae_upmix_module(rt: &AbrasCudaRuntime) -> Result<Arc<CudaModule>, String> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<CudaModule>>>> = OnceLock::new();
    let key = rt.instance_id;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| "pae_upmix module cache poisoned".to_string())?;
    if let Some(module) = guard.get(&key) {
        return Ok(module.clone());
    }
    let ptx = crate::compile_cu_to_ptx("pae_upmix", KERNEL_PAE_UPMIX_CU, &rt.compiled_arch, false)?;
    let module = rt
        .ctx
        .load_module(Ptx::from_src(ptx))
        .map_err(|e| format!("load pae_upmix PTX module ({}): {e}", rt.compiled_arch))?;
    guard.insert(key, module.clone());
    Ok(module)
}

/// First shape error in a [`AbrasCudaRuntime::run_pae_upmix_bins`] request.
///
/// Pure over its arguments so the rejection paths are testable without a device.
#[allow(clippy::too_many_arguments)]
fn shape_error(
    p_l: &[f64],
    p_r: &[f64],
    a_l: &[f64],
    a_r: &[f64],
    kappa: &[f64],
    w_left: &[f64],
    w_right: &[f64],
    nbins: usize,
) -> Option<String> {
    if nbins == 0 {
        return Some("PAE routing requires nbins > 0".to_string());
    }
    if nbins > i32::MAX as usize {
        return Some("PAE bin count exceeds the kernel's i32 indexing".to_string());
    }
    let complex_len = nbins * 2;
    let weight_len = nbins * 4;
    for (label, slice, want) in [
        ("p_l", p_l, complex_len),
        ("p_r", p_r, complex_len),
        ("a_l", a_l, complex_len),
        ("a_r", a_r, complex_len),
        ("kappa", kappa, nbins),
        ("w_left", w_left, weight_len),
        ("w_right", w_right, weight_len),
    ] {
        if slice.len() != want {
            return Some(format!(
                "PAE routing buffer `{label}` has {} entries, expected {want} for {nbins} bins",
                slice.len()
            ));
        }
    }
    None
}

impl AbrasCudaRuntime {
    /// Batched per-bin PAE routing matrix: the GPU copy of
    /// `upmix::route_bin_exact` (`layout = Surround714`) and
    /// `upmix::route_bin_exact_916` (`layout = Surround916`).
    ///
    /// `p_l`/`p_r`/`a_l`/`a_r` are the primary and ambient spectra as
    /// interleaved `[re, im]` pairs (`2 * nbins` values each, exactly the
    /// component order of [`PaeBins`](crate::PaeBins)). `kappa[k]` is the
    /// clamped center-extraction weight of bin `k`; `w_left`/`w_right` hold the
    /// ambient partition weights `[SL BL TFL TBL]` / `[SR BR TFR TBR]` per bin
    /// (`4 * nbins` values each). `wide` is the clamped wide-pan send.
    ///
    /// Returns the routed beds as bed-major interleaved complex values:
    /// `out[(bed * nbins + k) * 2 + {0, 1}] = {re, im}`. Every arithmetic step
    /// is an explicit non-contracted IEEE operation in the CPU accumulation
    /// order, so the result matches the CPU reference bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn run_pae_upmix_bins(
        &self,
        p_l: &[f64],
        p_r: &[f64],
        a_l: &[f64],
        a_r: &[f64],
        kappa: &[f64],
        w_left: &[f64],
        w_right: &[f64],
        nbins: usize,
        wide: f64,
        layout: PaeUpmixLayout,
    ) -> Result<Vec<f64>, String> {
        if let Some(e) = shape_error(p_l, p_r, a_l, a_r, kappa, w_left, w_right, nbins) {
            return Err(e);
        }
        let beds = layout.beds();
        let module = pae_upmix_module(self)?;
        let func = self.kernel(&module, PAE_UPMIX_ENTRY)?;
        let st = self.ts()?;

        let d_pl = st
            .stream
            .clone_htod(p_l)
            .map_err(|e| format!("htod pae_upmix p_l: {e}"))?;
        let d_pr = st
            .stream
            .clone_htod(p_r)
            .map_err(|e| format!("htod pae_upmix p_r: {e}"))?;
        let d_al = st
            .stream
            .clone_htod(a_l)
            .map_err(|e| format!("htod pae_upmix a_l: {e}"))?;
        let d_ar = st
            .stream
            .clone_htod(a_r)
            .map_err(|e| format!("htod pae_upmix a_r: {e}"))?;
        let d_kappa = st
            .stream
            .clone_htod(kappa)
            .map_err(|e| format!("htod pae_upmix kappa: {e}"))?;
        let d_wl = st
            .stream
            .clone_htod(w_left)
            .map_err(|e| format!("htod pae_upmix w_left: {e}"))?;
        let d_wr = st
            .stream
            .clone_htod(w_right)
            .map_err(|e| format!("htod pae_upmix w_right: {e}"))?;
        let out_len = beds * nbins * 2;
        let mut d_out = st
            .stream
            .alloc_zeros::<f64>(out_len)
            .map_err(|e| format!("alloc pae_upmix out: {e}"))?;

        // CPU loop invariants, computed with the same IEEE divisions:
        // `route_bin_exact` uses `FRAC_1_SQRT_2`, `1.0 / FRAC_1_SQRT_2` and
        // `wide / FRAC_1_SQRT_2` (the latter two are not `SQRT_2`).
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        let ambient_g = 1.0 / inv_sqrt2;
        let wide_scale = wide / inv_sqrt2;

        let cfg = LaunchConfig {
            grid_dim: ((nbins as u32).div_ceil(128), beds as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let nbins_i = nbins as i32;
        let beds_i = beds as i32;
        let layout_i = layout.device_tag();
        let mut b = st.stream.launch_builder(&func);
        b.arg(&d_pl)
            .arg(&d_pr)
            .arg(&d_al)
            .arg(&d_ar)
            .arg(&d_kappa)
            .arg(&d_wl)
            .arg(&d_wr)
            .arg(&mut d_out)
            .arg(&nbins_i)
            .arg(&beds_i)
            .arg(&layout_i)
            .arg(&inv_sqrt2)
            .arg(&ambient_g)
            .arg(&wide_scale);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch pae_upmix_bins: {e}"))?;

        let st = self.ts()?;
        st.stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh pae_upmix out: {e}"))
    }
}

/// Compile and audit the PAE routing-matrix kernel (`pae_upmix.cu`) across
/// every architecture the installed `nvcc` accepts.
///
/// `abras_pae_upmix_bins` is scalar `f64` built from ordered
/// `__dadd_rn`/`__dsub_rn`/`__dmul_rn` only (no division and no square root, so
/// the audit runs with `ieee_div_sqrt = false`): zero `fma.rn` PTX, zero
/// contracted FMA/MAD in SASS, the body present, and no Tensor Core opcodes on
/// any target.
pub fn audit_multi_arch_pae_upmix_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module(
        "pae_upmix",
        KERNEL_PAE_UPMIX_CU,
        &[PAE_UPMIX_ENTRY],
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_flag(name: &str) -> bool {
        std::env::var(name)
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    }

    fn sabotage_flag(name: &str) -> bool {
        matches!(
            std::env::var(name).ok().as_deref(),
            Some("1") | Some("true")
        )
    }

    /// Same skip/fail contract as the crate's other CUDA device tests: a missing
    /// runtime skips loudly, and `ABRAS_REQUIRE_CUDA_TESTS=1` turns that into a
    /// hard failure. `ABRAS_SABOTAGE_CUDA_UNAVAILABLE` forces the failure leg.
    fn runtime_or_skip(test_name: &str) -> Option<AbrasCudaRuntime> {
        let forced = sabotage_flag("ABRAS_SABOTAGE_CUDA_UNAVAILABLE");
        let result = if forced {
            Err("forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE".to_string())
        } else {
            AbrasCudaRuntime::init()
        };
        match result {
            Ok(rt) => Some(rt),
            Err(e) => {
                if env_flag("ABRAS_REQUIRE_CUDA_TESTS") {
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

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (*seed >> 11) as f64 / (1u64 << 53) as f64;
        unit * 2.0 - 1.0
    }

    struct Fixture {
        p_l: Vec<f64>,
        p_r: Vec<f64>,
        a_l: Vec<f64>,
        a_r: Vec<f64>,
        kappa: Vec<f64>,
        w_left: Vec<f64>,
        w_right: Vec<f64>,
    }

    fn fixture(nbins: usize) -> Fixture {
        let mut seed = 0x5EED_1234_ABCD_9876u64;
        let mut f = Fixture {
            p_l: Vec::with_capacity(2 * nbins),
            p_r: Vec::with_capacity(2 * nbins),
            a_l: Vec::with_capacity(2 * nbins),
            a_r: Vec::with_capacity(2 * nbins),
            kappa: Vec::with_capacity(nbins),
            w_left: Vec::with_capacity(4 * nbins),
            w_right: Vec::with_capacity(4 * nbins),
        };
        for _ in 0..2 * nbins {
            f.p_l.push(lcg(&mut seed));
            f.p_r.push(lcg(&mut seed));
            f.a_l.push(lcg(&mut seed));
            f.a_r.push(lcg(&mut seed));
        }
        for _ in 0..nbins {
            f.kappa.push(0.5 * (lcg(&mut seed) + 1.0));
        }
        for _ in 0..4 * nbins {
            f.w_left.push(0.5 * (lcg(&mut seed) + 1.0));
            f.w_right.push(0.5 * (lcg(&mut seed) + 1.0));
        }
        // Bin 0 is silence, bin 1 carries signed zeros: both must survive the
        // round trip with their IEEE bit patterns intact.
        if nbins >= 1 {
            for v in [
                &mut f.p_l[0..2],
                &mut f.p_r[0..2],
                &mut f.a_l[0..2],
                &mut f.a_r[0..2],
            ] {
                v.fill(0.0);
            }
            f.kappa[0] = 0.0;
            f.w_left[0..4].fill(0.0);
            f.w_right[0..4].fill(0.0);
        }
        if nbins >= 2 {
            f.p_l[2] = -0.0;
            f.p_r[3] = -0.0;
            f.a_l[2] = -0.0;
            f.a_r[3] = -0.0;
        }
        f
    }

    #[test]
    fn layout_bed_counts_match_the_cpu_layouts() {
        assert_eq!(PaeUpmixLayout::Surround714.beds(), 11);
        assert_eq!(PaeUpmixLayout::Surround916.beds(), 15);
        assert_eq!(PaeUpmixLayout::Surround714.label(), "7.1.4");
        assert_eq!(PaeUpmixLayout::Surround916.label(), "9.1.6");
    }

    #[test]
    fn shape_validation_names_the_mismatched_buffer() {
        let ok = shape_error(
            &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0; 2], &[0.0; 8], &[0.0; 8], 2,
        );
        assert!(ok.is_none(), "valid request rejected: {ok:?}");
        let err = shape_error(
            &[0.0; 4], &[0.0; 3], &[0.0; 4], &[0.0; 4], &[0.0; 2], &[0.0; 8], &[0.0; 8], 2,
        )
        .expect("mismatched p_r must be rejected");
        assert!(err.contains("p_r"), "{err}");
        assert!(err.contains("expected 4"), "{err}");
        assert!(
            shape_error(&[], &[], &[], &[], &[], &[], &[], 0)
                .expect("zero bins must be rejected")
                .contains("nbins > 0")
        );
    }

    #[test]
    fn golden_714_routes_primary_and_center_in_cpu_order() {
        let Some(rt) = runtime_or_skip("golden_714_routes_primary_and_center_in_cpu_order") else {
            return;
        };
        // p_l = 4, p_r = 2, kappa = 0.5, wide = 0 (ambient zero).
        // Python f64 reference:
        //   k_scale = 0.5*FRAC_1_SQRT_2; fc = 6*k_scale; fc_s = fc*FRAC_1_SQRT_2
        //   fl = 4 - fc_s = 2.5            (0x4004000000000000)
        //   fr = 2 - fc_s = 0.4999999999999998 (0x3fdffffffffffffc)
        //   fc             = 2.121320343559643 (0x4000f876ccdf6cda)
        let out = rt
            .run_pae_upmix_bins(
                &[4.0, 0.0],
                &[2.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.5],
                &[1.0, 1.0, 1.0, 1.0],
                &[1.0, 1.0, 1.0, 1.0],
                1,
                0.0,
                PaeUpmixLayout::Surround714,
            )
            .expect("pae upmix 714 golden");
        assert_eq!(out.len(), 11 * 2);
        let re = |bed: usize| out[bed * 2];
        let im = |bed: usize| out[bed * 2 + 1];
        assert_eq!(re(0).to_bits(), 0x4004_0000_0000_0000, "FL");
        assert_eq!(re(1).to_bits(), 0x3fdf_ffff_ffff_fffc, "FR");
        assert_eq!(re(2).to_bits(), 0x4000_f876_ccdf_6cda, "FC");
        for bed in 3..11 {
            assert_eq!(re(bed).to_bits(), 0, "bed {bed} re must be +0.0");
            assert_eq!(im(bed).to_bits(), 0, "bed {bed} im must be +0.0");
        }
        assert_eq!(im(0).to_bits(), 0);
        assert_eq!(im(1).to_bits(), 0);
        assert_eq!(im(2).to_bits(), 0);
    }

    #[test]
    fn golden_916_places_the_wide_send_in_flc_frc_and_silences_tfc_tbc() {
        let Some(rt) =
            runtime_or_skip("golden_916_places_the_wide_send_in_flc_frc_and_silences_tfc_tbc")
        else {
            return;
        };
        // Same split, wide = 1: FLC/FRC carry the primary wide send and the
        // shared top-centre beds stay silent.
        let out = rt
            .run_pae_upmix_bins(
                &[4.0, 0.0],
                &[2.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.0],
                &[0.0, 0.0, 0.0, 0.0],
                &[0.0, 0.0, 0.0, 0.0],
                1,
                1.0,
                PaeUpmixLayout::Surround916,
            )
            .expect("pae upmix 916 golden");
        assert_eq!(out.len(), 15 * 2);
        let re = |bed: usize| out[bed * 2];
        let wide_scale = 1.0 / std::f64::consts::FRAC_1_SQRT_2;
        // FLC = p_l * (wide / inv_sqrt2), FRC = p_r * (wide / inv_sqrt2).
        assert_eq!(re(5).to_bits(), (4.0 * wide_scale).to_bits(), "FLC");
        assert_eq!(re(6).to_bits(), (2.0 * wide_scale).to_bits(), "FRC");
        // FL = 4 - 0 - FLC * inv_sqrt2, FR = 2 - 0 - FRC * inv_sqrt2.
        let flc_s = 4.0 * wide_scale * std::f64::consts::FRAC_1_SQRT_2;
        let frc_s = 2.0 * wide_scale * std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(re(0).to_bits(), (4.0 - flc_s).to_bits(), "FL");
        assert_eq!(re(1).to_bits(), (2.0 - frc_s).to_bits(), "FR");
        assert_eq!(re(13).to_bits(), 0, "TFC must be silent");
        assert_eq!(re(14).to_bits(), 0, "TBC must be silent");
        // All ambient beds are zero (a_l = a_r = 0 and every weight is zero).
        for bed in [3usize, 4, 7, 8, 9, 10, 11, 12] {
            assert_eq!(re(bed).to_bits(), 0, "bed {bed} re must be +0.0");
        }
    }

    #[test]
    fn repeated_launches_are_bit_identical() {
        let Some(rt) = runtime_or_skip("repeated_launches_are_bit_identical") else {
            return;
        };
        let f = fixture(37);
        for layout in [PaeUpmixLayout::Surround714, PaeUpmixLayout::Surround916] {
            let first = rt
                .run_pae_upmix_bins(
                    &f.p_l, &f.p_r, &f.a_l, &f.a_r, &f.kappa, &f.w_left, &f.w_right, 37, 0.37,
                    layout,
                )
                .expect("first pae upmix launch");
            let second = rt
                .run_pae_upmix_bins(
                    &f.p_l, &f.p_r, &f.a_l, &f.a_r, &f.kappa, &f.w_left, &f.w_right, 37, 0.37,
                    layout,
                )
                .expect("second pae upmix launch");
            assert_eq!(first.len(), layout.beds() * 37 * 2);
            for (i, (a, b)) in first.iter().zip(second.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} value {i} differs between launches",
                    layout.label()
                );
            }
            assert!(first.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn multi_arch_sass_audit_is_zero_fma() {
        let test_name = "multi_arch_sass_audit_is_zero_fma";
        if !crate::nvcc_toolchain_available() {
            if env_flag("ABRAS_REQUIRE_CUDA_TESTS") {
                panic!(
                    "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA toolchain test `{test_name}` \
                     cannot run: no nvcc/cuobjdump toolchain on PATH"
                );
            }
            eprintln!(
                "warning: skipping CUDA toolchain test `{test_name}`: no nvcc/cuobjdump \
                 toolchain on PATH; set ABRAS_REQUIRE_CUDA_TESTS=1 to make this a hard failure"
            );
            return;
        }
        let audit = audit_multi_arch_pae_upmix_sass().expect("pae_upmix mult-arch SASS audit");
        assert!(!audit.reports.is_empty(), "{}", audit.coverage_summary());
        let arches = audit.audited_arches();
        assert!(
            arches.contains(&"sm_120a"),
            "audit missing sm_120a: {}",
            audit.coverage_summary()
        );
        for report in &audit.reports {
            assert_eq!(report.name, "pae_upmix");
            assert!(
                report.sass_instructions > 5,
                "{} produced suspiciously few SASS instructions: {}",
                report.arch,
                report.sass_instructions
            );
            assert!(
                report.mma_opcodes.is_empty(),
                "{} emitted Tensor Core opcodes {:?}",
                report.arch,
                report.mma_opcodes
            );
        }
    }
}
