//! Per-architecture tuning measurement harness (spec Part B0/B3/B5).
//!
//! Measurement only, never tuning input: nothing here writes launch constants. On this
//! host `sm_120a` is the only native target; every other accepted target is driver-JIT'd
//! PTX executed on a CC-12.0 device, which the spec admits for guard-path evidence but
//! explicitly forbids as the source of per-arch tuning constants.
//!
//! Reports are JSONL rows appended to `target/agent-logs/cuda-tuning-*.jsonl`; the row
//! schema follows spec B5. The per-stage timing sweeps are not part of this module: the
//! launch shapes they vary are hardcoded at the launch sites, so a sweep needs each stage
//! parameterized first (recorded as the remaining gap).

use std::sync::Arc;

use cudarc::driver::{CudaModule, sys};
use cudarc::nvrtc::Ptx;

use crate::AbrasCudaRuntime;

/// Every target the arch audits cover (Turing `sm_75` and newer); the sweep skips any the
/// installed `nvcc` rejects.
pub const TARGET_ARCHES: [&str; 9] = [
    "sm_120a", "sm_120", "sm_100", "sm_103", "sm_90", "sm_89", "sm_86", "sm_80", "sm_75",
];

/// One kernel entry point with the block shape the runtime launches it with today.
pub struct KernelSpec {
    /// Module key used by `AbrasCudaRuntime` (field name minus `_mod`).
    pub module: &'static str,
    /// Kernel entry point in that module.
    pub function: &'static str,
    /// Threads per block at the current launch site.
    pub block: u32,
    /// Dynamic shared memory requested at the current launch site.
    pub dynamic_smem: usize,
    /// Embedded source, recompiled per foreign target.
    pub source: &'static str,
}

/// One representative entry point per module, at the current launch shape (spec B2 cites).
/// The last two are the F8 rows: they are measured only to prove their exclusion holds.
pub const KERNEL_SPECS: [KernelSpec; 21] = [
    KernelSpec {
        module: "fdtd_3d",
        function: "abras_fdtd_3d_srl_step",
        block: 256,
        dynamic_smem: 0,
        source: crate::KERNEL_FDTD_3D_CU,
    },
    KernelSpec {
        module: "fdtd_rlc",
        function: "abras_fdtd_rlc_step_f64",
        block: 256,
        dynamic_smem: 0,
        source: crate::KERNEL_FDTD_RLC_CU,
    },
    KernelSpec {
        module: "bem_matvec",
        function: "abras_bem_complex_matvec",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_BEM_MATVEC_CU,
    },
    KernelSpec {
        module: "bem_aca",
        function: "abras_bem_aca_apply",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_BEM_ACA_CU,
    },
    KernelSpec {
        module: "ozaki2",
        function: "abras_ozaki2_scale_reduce_a_f64",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_OZAKI2_MMA_CU,
    },
    KernelSpec {
        module: "optq",
        function: "abras_optq_scale_reduce_a_f64",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_OZAKI2_OPTQ_CU,
    },
    KernelSpec {
        module: "raytrace",
        function: "abras_raytrace_hoa_pass",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_RAYTRACE_HOA_CU,
    },
    KernelSpec {
        module: "fft",
        function: "abras_stockham_radix2_f64_stage",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_STOCKHAM_FFT_CU,
    },
    KernelSpec {
        module: "ntt",
        function: "abras_goldilocks_ntt_stage",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_GOLDILOCKS_NTT_CU,
    },
    // Fused transform: one block of 1024 threads, whole transform in dynamic shared
    // memory (`2^13 * 8` B at N = 8192, the largest tested size).
    KernelSpec {
        module: "ntt_fused",
        function: "abras_goldilocks_ntt_fused_inplace",
        block: 1024,
        dynamic_smem: 8192 * 8,
        source: crate::KERNEL_GOLDILOCKS_NTT_CU,
    },
    KernelSpec {
        module: "fdn",
        function: "abras_fdn_bin_transfer",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_FDN_BINS_CU,
    },
    KernelSpec {
        module: "nupola",
        function: "abras_nupola_spectral_mac_f64",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_NUPOLA_MAC_CU,
    },
    KernelSpec {
        module: "pose_bus",
        function: "abras_pose_bus_store",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_POSE_BUS_CU,
    },
    KernelSpec {
        module: "upmix_pae",
        function: "abras_upmix_pae_bins",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_UPMIX_PAE_CU,
    },
    KernelSpec {
        module: "magls_diffuse",
        function: "abras_magls_diffuse_powers",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_MAGLS_DIFFUSE_CU,
    },
    KernelSpec {
        module: "hoa_rotate",
        function: "abras_hoa_rotate_hop",
        block: 128,
        dynamic_smem: 0,
        source: crate::KERNEL_HOA_ROTATE_CU,
    },
    // Mastering stages: the true-peak interpolation grid is the widest launch
    // (256 threads); the K-weighting stage is one thread per channel (2), and
    // the limiter state machine is serial by contract (1).
    KernelSpec {
        module: "mastering_tp",
        function: "abras_mastering_tp_interp_f64",
        block: 256,
        dynamic_smem: 0,
        source: crate::KERNEL_MASTERING_TP_CU,
    },
    KernelSpec {
        module: "mastering_loudness",
        function: "abras_mastering_loudness_kweight_f64",
        block: 2,
        dynamic_smem: 0,
        source: crate::KERNEL_MASTERING_LOUDNESS_CU,
    },
    KernelSpec {
        module: "mastering_limiter",
        function: "abras_mastering_limiter_process_f64",
        block: 1,
        dynamic_smem: 0,
        source: crate::KERNEL_MASTERING_LIMITER_CU,
    },
    // F8 exclusion rows (serial CPU recurrence replay: 1x32 and 1x1).
    KernelSpec {
        module: "fdn_tail",
        function: "abras_fdn_tail_f64",
        block: 32,
        dynamic_smem: 0,
        source: crate::KERNEL_FDN_TAIL_CU,
    },
    KernelSpec {
        module: "velvet",
        function: "abras_velvet_noise_f64",
        block: 1,
        dynamic_smem: 0,
        source: crate::KERNEL_VELVET_NOISE_CU,
    },
];

/// The B0 device attributes the tuning report header must carry.
const DEVICE_ATTRIBUTES: [(&str, sys::CUdevice_attribute); 13] = [
    (
        "MULTIPROCESSOR_COUNT",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    ),
    (
        "MAX_THREADS_PER_MULTIPROCESSOR",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
    ),
    (
        "MAX_THREADS_PER_BLOCK",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    ),
    (
        "MAX_BLOCK_DIM_X",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
    ),
    (
        "MAX_BLOCK_DIM_Y",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
    ),
    (
        "MAX_BLOCK_DIM_Z",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
    ),
    (
        "MAX_SHARED_MEMORY_PER_MULTIPROCESSOR",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    ),
    (
        "MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    ),
    (
        "MAX_REGISTERS_PER_MULTIPROCESSOR",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    ),
    (
        "L2_CACHE_SIZE",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    ),
    (
        "MEMORY_CLOCK_RATE",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
    ),
    (
        "GLOBAL_MEMORY_BUS_WIDTH",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
    ),
    (
        "ASYNC_ENGINE_COUNT",
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,
    ),
];

/// JSON string escaping for the free-text fields (nvcc diagnostics contain quotes and
/// backslashes; an unescaped row must never corrupt the report).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn opt_json<T: std::fmt::Display>(v: Option<T>) -> String {
    match v {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn err_json(e: &Option<String>) -> String {
    match e {
        Some(e) => format!("\"{}\"", json_escape(e)),
        None => "null".to_string(),
    }
}

/// Device facts row (one per B0 attribute) plus a summary row, as JSONL lines.
pub fn device_facts_json(rt: &AbrasCudaRuntime) -> Vec<String> {
    let mut rows = Vec::new();
    let (maj, min) = rt.info.compute_capability;
    rows.push(format!(
        "{{\"kind\":\"device\",\"name\":\"{}\",\"cc\":\"{maj}.{min}\",\"compiled_arch\":\"{}\",\
         \"native\":{}}}",
        json_escape(&rt.info.name),
        rt.compiled_arch,
        rt.compiled_arch == rt.info.sm_arch(),
    ));
    for (name, attr) in DEVICE_ATTRIBUTES {
        match rt.ctx.attribute(attr) {
            Ok(v) => rows.push(format!(
                "{{\"kind\":\"device_attr\",\"attr\":\"{name}\",\"value\":{v}}}"
            )),
            Err(e) => rows.push(format!(
                "{{\"kind\":\"device_attr\",\"attr\":\"{name}\",\"value\":null,\"error\":\"{}\"}}",
                json_escape(&e.to_string())
            )),
        }
    }
    rows
}

/// Query one function's compile-time resource facts and achieved occupancy.
fn kernel_row(module: &Arc<CudaModule>, arch: &str, native: bool, spec: &KernelSpec) -> String {
    let mut regs = None;
    let mut local = None;
    let mut shared = None;
    let mut max_threads = None;
    let mut occ = None;
    let mut error: Option<String> = None;
    match module.load_function(spec.function) {
        Ok(func) => {
            regs = func.num_regs().ok();
            local = func.local_size_bytes().ok();
            shared = func.shared_size_bytes().ok();
            max_threads = func.max_threads_per_block().ok();
            // Dynamic shared memory must be opted in before occupancy can see it (the
            // fused-NTT launch does the same at runtime); failure is recorded, not hidden.
            if spec.dynamic_smem > 0
                && let Err(e) = func.set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    spec.dynamic_smem as i32,
                )
            {
                error = Some(format!("set max dynamic shared: {e}"));
            }
            match func.occupancy_max_active_blocks_per_multiprocessor(
                spec.block,
                spec.dynamic_smem,
                None,
            ) {
                Ok(v) => occ = Some(v),
                Err(e) => {
                    if error.is_none() {
                        error = Some(format!("occupancy query: {e}"));
                    }
                }
            }
        }
        Err(e) => error = Some(format!("load_function: {e}")),
    }
    format!(
        "{{\"kind\":\"kernel\",\"arch\":\"{arch}\",\"native\":{native},\"module\":\"{}\",\
         \"function\":\"{}\",\"block\":{},\"dynamic_smem\":{},\"regs\":{},\"spills_bytes\":{},\
         \"static_shared_bytes\":{},\"max_threads\":{},\"occ_blocks\":{},\"error\":{}}}",
        spec.module,
        spec.function,
        spec.block,
        spec.dynamic_smem,
        opt_json(regs),
        opt_json(local),
        opt_json(shared),
        opt_json(max_threads),
        opt_json(occ),
        err_json(&error),
    )
}

/// Borrow the module that `spec` names from the already-initialized runtime (native arch,
/// no recompilation: these are the modules the processes actually execute).
fn module_for<'a>(rt: &'a AbrasCudaRuntime, module: &str) -> Option<&'a Arc<CudaModule>> {
    Some(match module {
        "fdtd_3d" => &rt.fdtd_mod,
        "fdtd_rlc" => &rt.fdtd_rlc_mod,
        "bem_matvec" => &rt.bem_mod,
        "bem_aca" => &rt.bem_aca_mod,
        "ozaki2" => &rt.ozaki2_mod,
        "optq" => &rt.optq_mod,
        "raytrace" => &rt.raytrace_mod,
        "fft" => &rt.fft_mod,
        "ntt" | "ntt_fused" => &rt.ntt_mod,
        "fdn" => &rt.fdn_mod,
        "nupola" => &rt.nupola_mac_mod,
        "pose_bus" => &rt.pose_bus_mod,
        "upmix_pae" => &rt.upmix_pae_mod,
        "magls_diffuse" => &rt.magls_diffuse_mod,
        "hoa_rotate" => &rt.hoa_rotate_mod,
        "mastering_tp" => &rt.mastering_tp_mod,
        "mastering_loudness" => &rt.mastering_loudness_mod,
        "mastering_limiter" => &rt.mastering_limiter_mod,
        "fdn_tail" => &rt.fdn_tail_mod,
        "velvet" => &rt.velvet_mod,
        _ => return None,
    })
}

/// Resource rows for the runtime's own compiled arch (the native measurement source).
pub fn native_kernel_rows_json(rt: &AbrasCudaRuntime) -> Vec<String> {
    let native = rt.compiled_arch == rt.info.sm_arch();
    KERNEL_SPECS
        .iter()
        .map(|spec| match module_for(rt, spec.module) {
            Some(module) => kernel_row(module, &rt.compiled_arch, native, spec),
            None => format!(
                "{{\"kind\":\"kernel\",\"arch\":\"{}\",\"native\":{native},\"module\":\"{}\",\
                 \"function\":\"{}\",\"error\":\"unknown module\"}}",
                rt.compiled_arch, spec.module, spec.function
            ),
        })
        .collect()
}

/// Resource rows for one foreign target: every kernel is recompiled to that target's PTX,
/// JIT-loaded into the live context, and queried. Targets the toolkit rejects are skipped
/// (the arch audits already assert the accepted set); compile errors are recorded on the
/// row, never silently dropped.
pub fn foreign_kernel_rows_json(rt: &AbrasCudaRuntime, arch: &str) -> Vec<String> {
    let mut rows = Vec::new();
    for spec in &KERNEL_SPECS {
        let ptx = match crate::compile_cu_to_ptx(spec.module, spec.source, arch, false) {
            Ok(p) => p,
            Err(e) if e.contains("Unsupported gpu architecture") => continue,
            Err(e) => {
                rows.push(format!(
                    "{{\"kind\":\"kernel\",\"arch\":\"{arch}\",\"native\":false,\
                     \"module\":\"{}\",\"function\":\"{}\",\"error\":\"{}\"}}",
                    spec.module,
                    spec.function,
                    json_escape(&e)
                ));
                continue;
            }
        };
        match rt.ctx.load_module(Ptx::from_src(ptx)) {
            Ok(module) => rows.push(kernel_row(&module, arch, false, spec)),
            Err(e) => rows.push(format!(
                "{{\"kind\":\"kernel\",\"arch\":\"{arch}\",\"native\":false,\"module\":\"{}\",\
                 \"function\":\"{}\",\"error\":\"{}\"}}",
                spec.module,
                spec.function,
                json_escape(&e.to_string())
            )),
        }
    }
    rows
}

/// Append rows to `target/agent-logs/<stem>-<UTC date>.jsonl`, creating the file when it
/// does not exist; returns the path written. A second run on the same UTC day appends to
/// the same report instead of replacing the earlier measurements.
pub fn write_jsonl(stem: &str, rows: &[String]) -> Result<std::path::PathBuf, String> {
    use std::io::Write as _;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/agent-logs");
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    // Date from the system clock (UTC, days since epoch -> Y-M-D via civil-from-days).
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| format!("system clock before epoch: {e}"))?
        .as_secs();
    let days = (secs / 86_400) as i64;
    let (y, m, d) = civil_from_days(days);
    let path = dir.join(format!("{stem}-{y:04}-{m:02}-{d:02}.jsonl"));
    let mut body = rows.join("\n");
    body.push('\n');
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    file.write_all(body.as_bytes())
        .map_err(|e| format!("append {}: {e}", path.display()))?;
    Ok(path)
}

/// Howard Hinnant's civil-from-days (days since 1970-01-01 -> y/m/d), no dependencies.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Timing samples in microseconds: median and nearest-rank p95.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stats {
    pub n: usize,
    pub median_us: f64,
    pub p95_us: f64,
}

/// Nearest-rank percentile on a sorted slice (`p` in `(0, 1]`).
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = (p * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Spec B3 protocol: `warmup` untimed launches, then `timed` timed launches.
pub fn measure_launch<F: FnMut() -> Result<(), String>>(
    warmup: usize,
    timed: usize,
    mut launch: F,
) -> Result<Stats, String> {
    if timed == 0 {
        return Err("measure_launch requires at least one timed launch".to_string());
    }
    for _ in 0..warmup {
        launch()?;
    }
    let mut samples = Vec::with_capacity(timed);
    for _ in 0..timed {
        let t0 = std::time::Instant::now();
        launch()?;
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).expect("timings are finite"));
    Ok(Stats {
        n: samples.len(),
        median_us: percentile(&samples, 0.5),
        p95_us: percentile(&samples, 0.95),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escape_escapes_quotes_backslashes_and_controls() {
        assert_eq!(json_escape(r#"a"b\c"#), "a\\\"b\\\\c");
        assert_eq!(json_escape("x\ny\tz"), "x\\ny\\tz");
        assert_eq!(json_escape("plain"), "plain");
    }

    #[test]
    fn percentile_is_nearest_rank_not_mean() {
        // Sorted [1, 2, 100]: median must be 2 (mean would be 34.3), p95 must be 100.
        let s = [1.0, 2.0, 100.0];
        assert_eq!(percentile(&s, 0.5), 2.0);
        assert_eq!(percentile(&s, 0.95), 100.0);
    }

    #[test]
    fn measure_launch_runs_exact_warmup_and_timed_counts() {
        let mut calls = 0usize;
        let stats = measure_launch(3, 20, || {
            calls += 1;
            Ok(())
        })
        .expect("no-op launches cannot fail");
        assert_eq!(calls, 23, "warmup 3 + timed 20");
        assert_eq!(stats.n, 20);
        assert!(stats.median_us >= 0.0 && stats.p95_us >= stats.median_us);
    }

    #[test]
    fn civil_from_days_matches_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_000), (2024, 10, 4));
    }

    #[test]
    fn measure_launch_rejects_a_zero_length_timed_window() {
        // A zero-sample window cannot produce a median/p95; it must be a clean Err,
        // not a clamp panic inside `percentile`.
        let stats = measure_launch(3, 0, || Ok(()));
        assert!(stats.is_err(), "timed=0 must be rejected, got {stats:?}");
    }
}
