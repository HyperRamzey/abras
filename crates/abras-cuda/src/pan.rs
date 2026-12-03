//! Object-bound mix onto a speaker bed (`pan_mix.cu`), the GPU copy of
//! the bed mix loop in `abras-spatial/src/lib.rs`:
//!
//! * [`AbrasCudaRuntime::run_pan_bed_mix`] — `ObjectPanner::pan`:
//!   `row[speaker] += gain * (pcm / 2^23)`.
//!
//! The host keeps the gain law (`abras_pan::pan_object`) and the PCM
//! scaling, and uploads `[n_objects][speakers]` gains and
//! `[n_objects][samples]` values. The kernel is one thread per output value
//! (`sample * speakers + i`, `i` fastest) and one ordered
//! `__dadd_rn(acc, __dmul_rn(gain, value))` per object in ascending index
//! order: no FMA, no division, no square root, no transcendental, so the SASS
//! audit runs with `ieee_div_sqrt = false`.
//!
//! Zero terms are multiplied, not skipped. The CPU mix loop has no
//! `w[c] != 0.0` skip (that skip belongs to the HOA bed decoder/encoder in
//! `abras-core`); replaying the multiply is what keeps a zero gain
//! bit-identical, signed zeros included.
//!
//! `skip_object` is a test hook: production callers pass `-1`. The sabotage
//! leg passes an object index and removes exactly that object's term, which
//! makes the bit-exact parity test in `abras-spatial` go red.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaModule, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::AbrasCudaRuntime;

/// Embedded object-mix kernel (`pan_mix.cu`).
pub const KERNEL_PAN_MIX_CU: &str = include_str!("../kernels/pan_mix.cu");

/// Speaker-bed mix kernel symbol in [`KERNEL_PAN_MIX_CU`].
pub const PAN_BED_MIX_ENTRY: &str = "abras_pan_bed_mix";

/// Threads per block: 256 doubles per block is four contiguous 512-byte
/// transactions per warp-quad and keeps the launch inside the 1024-thread cap.
const PAN_BLOCK: u32 = 256;

/// Process-global lazy module cache, keyed by the runtime's unique instance id.
///
/// A CUDA module belongs to the context that loaded it, and a context address
/// can be reused after a runtime is dropped, so the key is
/// [`AbrasCudaRuntime`]'s monotonic `instance_id` rather than the context
/// pointer: a later runtime never reuses a module loaded into an earlier,
/// destroyed context.
fn pan_mix_module(rt: &AbrasCudaRuntime) -> Result<Arc<CudaModule>, String> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<CudaModule>>>> = OnceLock::new();
    let key = rt.instance_id;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .map_err(|_| "pan_mix module cache poisoned".to_string())?;
    if let Some(module) = guard.get(&key) {
        return Ok(module.clone());
    }
    let ptx = crate::compile_cu_to_ptx("pan_mix", KERNEL_PAN_MIX_CU, &rt.compiled_arch, false)?;
    let module = rt
        .ctx
        .load_module(Ptx::from_src(ptx))
        .map_err(|e| format!("load pan_mix PTX module ({}): {e}", rt.compiled_arch))?;
    guard.insert(key, module.clone());
    Ok(module)
}

/// First shape error in a [`AbrasCudaRuntime::run_pan_bed_mix`] request.
///
/// Pure over its arguments so the rejection paths are testable without a
/// device.
fn bed_shape_error(
    gains: &[f64],
    values: &[f64],
    n_objects: usize,
    samples: usize,
    speakers: usize,
    skip_object: i32,
) -> Option<String> {
    if speakers == 0 {
        return Some("object pan requires speakers > 0".to_string());
    }
    if n_objects > i32::MAX as usize || samples > i32::MAX as usize || speakers > i32::MAX as usize
    {
        return Some(format!(
            "object pan shape ({n_objects} objects x {samples} samples x {speakers} speakers) \
             exceeds the kernel's i32 indexing"
        ));
    }
    let total = samples.checked_mul(speakers)?;
    if total > i32::MAX as usize {
        return Some(format!(
            "object pan output ({samples} samples x {speakers} speakers = {total}) exceeds the \
             kernel's i32 indexing"
        ));
    }
    let want_gains = n_objects.checked_mul(speakers)?;
    if gains.len() != want_gains {
        return Some(format!(
            "object pan gain buffer has {} entries, expected {want_gains} for {n_objects} objects \
             x {speakers} speakers",
            gains.len()
        ));
    }
    let want_values = n_objects.checked_mul(samples)?;
    if values.len() != want_values {
        return Some(format!(
            "object pan value buffer has {} entries, expected {want_values} for {n_objects} \
             objects x {samples} samples",
            values.len()
        ));
    }
    if skip_object < -1 || (skip_object >= 0 && skip_object as usize >= n_objects) {
        return Some(format!(
            "object pan skip_object {skip_object} is not -1 and not a valid index into \
             {n_objects} objects"
        ));
    }
    None
}

/// The CPU zeroed-bed result for a request that needs no launch: an empty
/// output (`samples == 0` or `speakers == 0`) or a mix with no objects.
/// `None` means the bed is non-empty and a launch is required.
fn empty_bed(out_len: usize, n_objects: usize) -> Option<Vec<f64>> {
    if out_len == 0 || n_objects == 0 {
        Some(vec![0.0; out_len])
    } else {
        None
    }
}

impl AbrasCudaRuntime {
    /// Mix object channels onto a speaker bed: the GPU copy of
    /// `abras_spatial::ObjectPanner::pan`.
    ///
    /// `gains[o * speakers + speaker]` is object `o`'s `pan_object` gain row
    /// (ascending object index is the CPU's ascending id order) and
    /// `values[o * samples + sample]` its scaled PCM
    /// (`pcm / PCM24_FULL_SCALE`). Returns the interleaved bed
    /// `out[sample * speakers + speaker]`, every value the ordered
    /// accumulation `+0.0 + sum_o gain * value` the CPU performs.
    ///
    /// `skip_object` is `-1` in production; a non-negative index drops that
    /// object's term for the sabotage leg.
    pub fn run_pan_bed_mix(
        &self,
        gains: &[f64],
        values: &[f64],
        n_objects: usize,
        samples: usize,
        speakers: usize,
        skip_object: i32,
    ) -> Result<Vec<f64>, String> {
        if let Some(e) = bed_shape_error(gains, values, n_objects, samples, speakers, skip_object) {
            return Err(e);
        }
        let out_len = samples * speakers;
        // An empty mix is the CPU's zeroed bed, bit for bit; no launch needed.
        if let Some(out) = empty_bed(out_len, n_objects) {
            return Ok(out);
        }
        let module = pan_mix_module(self)?;
        let func = self.kernel(&module, PAN_BED_MIX_ENTRY)?;
        let st = self.ts()?;

        let d_gains = st
            .stream
            .clone_htod(gains)
            .map_err(|e| format!("htod pan_mix gains: {e}"))?;
        let d_values = st
            .stream
            .clone_htod(values)
            .map_err(|e| format!("htod pan_mix values: {e}"))?;
        let mut d_out = st
            .stream
            .alloc_zeros::<f64>(out_len)
            .map_err(|e| format!("alloc pan_mix bed out: {e}"))?;

        let cfg = LaunchConfig {
            grid_dim: ((out_len as u32).div_ceil(PAN_BLOCK), 1, 1),
            block_dim: (PAN_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_objects_i = n_objects as i32;
        let samples_i = samples as i32;
        let speakers_i = speakers as i32;
        let mut b = st.stream.launch_builder(&func);
        b.arg(&d_gains)
            .arg(&d_values)
            .arg(&mut d_out)
            .arg(&n_objects_i)
            .arg(&samples_i)
            .arg(&speakers_i)
            .arg(&skip_object);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch pan_bed_mix: {e}"))?;

        let st = self.ts()?;
        st.stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh pan_mix bed out: {e}"))
    }
}

/// Compile and audit the live object-mix kernel (`pan_mix.cu`) across every
/// architecture the installed `nvcc` accepts.
///
/// `abras_pan_bed_mix` is scalar `f64` built from ordered
/// `__dadd_rn`/`__dmul_rn` only (the gain law and the PCM scaling are
/// computed on the host), and `pan_mix.cu` contains no division and no
/// square root, so the audit runs with `ieee_div_sqrt = false`: zero
/// `fma.rn` PTX, zero contracted FMA/MAD in SASS, the body present, and no
/// Tensor Core opcodes on any target.
pub fn audit_multi_arch_pan_mix_sass() -> Result<crate::MultiArchSassAudit, String> {
    crate::audit_multi_arch_scalar_module("pan_mix", KERNEL_PAN_MIX_CU, &[PAN_BED_MIX_ENTRY], false)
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

    /// Same skip/fail contract as the crate's other CUDA device tests: a
    /// missing runtime skips loudly, and `ABRAS_REQUIRE_CUDA_TESTS=1` turns
    /// that into a hard failure. `ABRAS_SABOTAGE_CUDA_UNAVAILABLE` forces the
    /// failure leg.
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

    /// The CPU statement this kernel replays, one output at a time.
    fn cpu_bed(
        gains: &[f64],
        values: &[f64],
        n_objects: usize,
        samples: usize,
        speakers: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0; samples * speakers];
        for sample in 0..samples {
            for speaker in 0..speakers {
                let mut acc = 0.0;
                for o in 0..n_objects {
                    acc += gains[o * speakers + speaker] * values[o * samples + sample];
                }
                out[sample * speakers + speaker] = acc;
            }
        }
        out
    }

    fn assert_bits(what: &str, gpu: &[f64], cpu: &[f64]) {
        assert_eq!(gpu.len(), cpu.len(), "{what}: length");
        for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                c.to_bits(),
                "{what}: value {i} gpu {g:e} vs cpu {c:e}"
            );
        }
    }

    /// Rejection paths are pure: no device is touched.
    #[test]
    fn shape_errors_name_the_buffer_and_the_expected_length() {
        let e = bed_shape_error(&[], &[], 2, 4, 3, -1).expect("short gain buffer");
        assert!(e.contains("gain buffer has 0 entries, expected 6"), "{e}");
        let e = bed_shape_error(&[0.0; 6], &[], 2, 4, 3, -1).expect("short value buffer");
        assert!(e.contains("value buffer has 0 entries, expected 8"), "{e}");
        let e = bed_shape_error(&[0.0; 6], &[0.0; 8], 2, 4, 3, 2).expect("bad skip index");
        assert!(e.contains("skip_object 2"), "{e}");
        let e = bed_shape_error(&[], &[], 0, 4, 0, -1).expect("zero speakers");
        assert!(e.contains("speakers > 0"), "{e}");
        let e = bed_shape_error(&[0.0], &[0.0], 1, 1, 1, -2).expect("skip index below -1");
        assert!(e.contains("skip_object -2"), "{e}");
    }

    /// Every component is capped at `i32::MAX` because the kernel indexes with
    /// `int`, and the output product `samples * speakers` is capped by value,
    /// not only per factor. The buffers stay empty: the shape guards run before
    /// the length checks, so only a shape message can come back.
    #[test]
    fn shape_errors_reject_shapes_beyond_i32_indexing() {
        let cap = i32::MAX as usize;
        let e = bed_shape_error(&[], &[], cap + 1, 1, 1, -1).expect("n_objects cap");
        assert!(e.contains("exceeds the kernel's i32 indexing"), "{e}");
        let e = bed_shape_error(&[], &[], 0, cap + 1, 1, -1).expect("samples cap");
        assert!(e.contains("exceeds the kernel's i32 indexing"), "{e}");
        let e = bed_shape_error(&[], &[], 0, 1, cap + 1, -1).expect("speakers cap");
        assert!(e.contains("exceeds the kernel's i32 indexing"), "{e}");
        // Individually in range, but the product is not: 50_000^2 = 2.5e9.
        let e = bed_shape_error(&[], &[], 0, 50_000, 50_000, -1).expect("output product cap");
        assert!(
            e.contains("output (50000 samples x 50000 speakers = 2500000000)"),
            "{e}"
        );
        assert!(e.contains("exceeds the kernel's i32 indexing"), "{e}");
    }

    /// `out_len == 0 || n_objects == 0` is the launch-free path: it returns
    /// exactly `out_len` +0.0 values, and anything else falls through to the
    /// device launch.
    #[test]
    fn empty_requests_return_the_zeroed_bed_without_a_launch() {
        let out = empty_bed(12, 0).expect("zero objects needs no launch");
        assert_eq!(out.len(), 12);
        assert!(
            out.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()),
            "{out:?}"
        );
        let out = empty_bed(0, 5).expect("zero samples needs no launch");
        assert!(out.is_empty());
        assert!(empty_bed(12, 5).is_none(), "a real mix must launch");
    }

    #[test]
    fn bed_mix_replays_the_cpu_accumulation_bit_for_bit() {
        let Some(rt) = runtime_or_skip("bed_mix_replays_the_cpu_accumulation_bit_for_bit") else {
            return;
        };
        const OBJECTS: usize = 5;
        const SAMPLES: usize = 37;
        const SPEAKERS: usize = 12;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut gains = Vec::with_capacity(OBJECTS * SPEAKERS);
        let mut values = Vec::with_capacity(OBJECTS * SAMPLES);
        for _ in 0..OBJECTS * SPEAKERS {
            gains.push(lcg(&mut seed));
        }
        for _ in 0..OBJECTS * SAMPLES {
            values.push(lcg(&mut seed));
        }
        // A silent speaker and a silent object exercise exact-zero terms.
        for o in 0..OBJECTS {
            gains[o * SPEAKERS + 3] = 0.0;
        }
        for sample in 0..SAMPLES {
            values[2 * SAMPLES + sample] = 0.0;
        }
        let cpu = cpu_bed(&gains, &values, OBJECTS, SAMPLES, SPEAKERS);
        let gpu = rt
            .run_pan_bed_mix(&gains, &values, OBJECTS, SAMPLES, SPEAKERS, -1)
            .expect("bed mix launch");
        assert_bits("bed mix", &gpu, &cpu);
    }

    #[test]
    fn skip_object_drops_exactly_that_objects_term() {
        let Some(rt) = runtime_or_skip("skip_object_drops_exactly_that_objects_term") else {
            return;
        };
        const OBJECTS: usize = 3;
        const SAMPLES: usize = 17;
        const SPEAKERS: usize = 16;
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        let mut gains = Vec::with_capacity(OBJECTS * SPEAKERS);
        let mut values = Vec::with_capacity(OBJECTS * SAMPLES);
        for _ in 0..OBJECTS * SPEAKERS {
            gains.push(lcg(&mut seed));
        }
        for _ in 0..OBJECTS * SAMPLES {
            values.push(lcg(&mut seed).abs() + 0.5);
        }
        let full = rt
            .run_pan_bed_mix(&gains, &values, OBJECTS, SAMPLES, SPEAKERS, -1)
            .expect("full bed mix");
        let sabotaged = rt
            .run_pan_bed_mix(&gains, &values, OBJECTS, SAMPLES, SPEAKERS, 1)
            .expect("sabotaged bed mix");
        let mut trimmed_gains = Vec::with_capacity((OBJECTS - 1) * SPEAKERS);
        let mut trimmed_values = Vec::with_capacity((OBJECTS - 1) * SAMPLES);
        for o in [0usize, 2] {
            trimmed_gains.extend_from_slice(&gains[o * SPEAKERS..(o + 1) * SPEAKERS]);
            trimmed_values.extend_from_slice(&values[o * SAMPLES..(o + 1) * SAMPLES]);
        }
        let cpu_trimmed = cpu_bed(
            &trimmed_gains,
            &trimmed_values,
            OBJECTS - 1,
            SAMPLES,
            SPEAKERS,
        );
        assert_bits("skip object 1", &sabotaged, &cpu_trimmed);
        assert_ne!(
            full, sabotaged,
            "dropping an object term left the bed unchanged, so the sabotage leg cannot red"
        );
    }

    #[test]
    fn repeated_launches_are_bit_identical() {
        let Some(rt) = runtime_or_skip("repeated_launches_are_bit_identical") else {
            return;
        };
        let mut seed = 0xFEED_FACE_CAFE_BEEFu64;
        let objects = 3;
        let samples = 41;
        let speakers = 12;
        let values: Vec<f64> = (0..objects * samples).map(|_| lcg(&mut seed)).collect();
        let gains: Vec<f64> = (0..objects * speakers).map(|_| lcg(&mut seed)).collect();
        let first = rt
            .run_pan_bed_mix(&gains, &values, objects, samples, speakers, -1)
            .expect("first bed mix");
        let second = rt
            .run_pan_bed_mix(&gains, &values, objects, samples, speakers, -1)
            .expect("second bed mix");
        assert_bits("repeat bed mix", &second, &first);
        assert!(first.iter().all(|v| v.is_finite()));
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
        let audit = audit_multi_arch_pan_mix_sass().expect("pan_mix multi-arch SASS audit");
        println!("pan_mix SASS: {}", audit.coverage_summary());
        assert!(!audit.reports.is_empty(), "{}", audit.coverage_summary());
        let arches = audit.audited_arches();
        assert!(
            arches.contains(&"sm_120a"),
            "audit missing sm_120a: {}",
            audit.coverage_summary()
        );
        for report in &audit.reports {
            assert_eq!(report.name, "pan_mix");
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

    /// The zero-FMA audit must be able to fail on this exact source, otherwise
    /// a green audit could just mean the scanner never looks. Compile a copy
    /// whose bed accumulation is an explicit `__fma_rn` (`--fmad=false` does
    /// not rewrite fused intrinsics) and require the PTX audit to name it.
    #[test]
    fn zero_fma_audit_rejects_an_fma_in_this_kernel() {
        let Some(rt) = runtime_or_skip("zero_fma_audit_rejects_an_fma_in_this_kernel") else {
            return;
        };
        let sabotaged = KERNEL_PAN_MIX_CU.replace(
            "acc = __dadd_rn(acc, __dmul_rn(gain, value));",
            "acc = __fma_rn(gain, value, acc);",
        );
        assert_ne!(
            sabotaged, KERNEL_PAN_MIX_CU,
            "the sabotage pattern is no longer present in pan_mix.cu"
        );
        let ptx =
            crate::compile_cu_to_ptx("pan_mix_sabotage_fma", &sabotaged, &rt.compiled_arch, false)
                .expect("the sabotaged kernel compiles");
        let offenders = crate::audit_ptx_zero_fma(&ptx)
            .expect_err("an explicit __fma_rn must be rejected by the zero-FMA audit");
        assert!(!offenders.is_empty(), "the audit named no offender");
        assert!(
            offenders.iter().any(|line| line.contains("fma.rn")),
            "the audit rejected the kernel but named no fma.rn line: {offenders:?}"
        );
        println!(
            "sabotage leg: explicit __fma_rn rejected with {} offender(s), first: {}",
            offenders.len(),
            offenders.first().map(String::as_str).unwrap_or_default()
        );
    }
}
