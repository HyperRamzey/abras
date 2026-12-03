//! Process-wide CUDA stage accounting for one render.
//!
//! Every offload point records whether its stage ran on the GPU or on the CPU
//! fallback, and why. The CLI prints the summary once at the end of a render, so a
//! CUDA banner can never stand in front of a run that silently did all its work on
//! the CPU. Recording is always compiled; without the `cuda` feature nothing is
//! ever recorded and the summary reports zero stages.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Default, Clone)]
struct StageCount {
    gpu_calls: usize,
    cpu_calls: usize,
    /// First non-empty detail: a GPU precision/geometry tag, or the first fallback
    /// reason (kept so a repeated failure does not produce a wall of identical text).
    detail: String,
}

static STAGES: OnceLock<Mutex<BTreeMap<&'static str, StageCount>>> = OnceLock::new();
static INIT_ERROR: OnceLock<String> = OnceLock::new();

// ---------------------------------------------------------------------------
// Sabotage switch (release-review verification only)
// ---------------------------------------------------------------------------

/// `ABRAS_SABOTAGE_*` values are affirmative only: exactly `"1"` or `"true"`.
/// Anything else — unset, empty, `"0"`, `"false"`, `"no"`, whitespace — leaves
/// the invariant on. Test builds only: the production stubs below are
/// constants, so no sabotage environment variable can perturb a shipped
/// report.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_CUDA_ZERO_STAGE=1` makes the zero-stage line claim a
/// GPU-free configuration even when the runtime failed to initialise, so
/// [`tests::zero_stage_line_names_a_failed_runtime_not_a_gpu_free_configuration`]
/// is shown red before it counts. Test builds only, matching the crate's
/// `sabotage_leg!` convention: a shipped binary must not let an environment
/// variable change what its report says.
#[cfg(test)]
fn sabotage_cuda_zero_stage() -> bool {
    sabotage_flag_enabled(
        std::env::var("ABRAS_SABOTAGE_CUDA_ZERO_STAGE")
            .ok()
            .as_deref(),
    )
}

#[cfg(not(test))]
fn sabotage_cuda_zero_stage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_CUDA_DETAIL_OVERWRITE=1` lets every record replace the
/// stage detail instead of keeping the first, so a repeated call changes the
/// printed text and [`tests::repeated_calls_keep_the_first_detail`] reds.
/// Test builds only, for the same reason as the zero-stage leg.
#[cfg(test)]
fn sabotage_cuda_detail_overwrite() -> bool {
    sabotage_flag_enabled(
        std::env::var("ABRAS_SABOTAGE_CUDA_DETAIL_OVERWRITE")
            .ok()
            .as_deref(),
    )
}

#[cfg(not(test))]
fn sabotage_cuda_detail_overwrite() -> bool {
    false
}

fn stages() -> &'static Mutex<BTreeMap<&'static str, StageCount>> {
    STAGES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn lock() -> std::sync::MutexGuard<'static, BTreeMap<&'static str, StageCount>> {
    stages()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Record one successful GPU dispatch of `stage`.
pub fn record_gpu(stage: &'static str, detail: impl Into<String>) {
    let mut map = lock();
    let entry = map.entry(stage).or_default();
    entry.gpu_calls += 1;
    let detail = detail.into();
    if !detail.is_empty() && (entry.detail.is_empty() || sabotage_cuda_detail_overwrite()) {
        entry.detail = detail;
    }
}

/// Record one CPU fallback of `stage`, with the reason it could not run on the GPU.
pub fn record_cpu_fallback(stage: &'static str, reason: impl Into<String>) {
    let mut map = lock();
    let entry = map.entry(stage).or_default();
    entry.cpu_calls += 1;
    let reason = reason.into();
    if !reason.is_empty() && (entry.detail.is_empty() || sabotage_cuda_detail_overwrite()) {
        entry.detail = reason;
    }
}

/// Record the first runtime-initialization failure. The cached `None` is returned to
/// every later stage, so the error is reported once instead of being swallowed by
/// each of them.
pub fn record_init_failure(reason: &str) {
    let _ = INIT_ERROR.set(reason.to_string());
}

/// Snapshot of the process-wide report.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Summary {
    pub gpu_stages: usize,
    pub cpu_fallback_stages: usize,
    pub lines: Vec<String>,
    pub init_error: Option<String>,
}

fn line(stage: &str, count: &StageCount) -> String {
    let calls = if count.detail.is_empty() {
        String::new()
    } else {
        format!("; {}", count.detail)
    };
    match (count.gpu_calls, count.cpu_calls) {
        (gpu, 0) => format!("stage {stage}: GPU ({gpu} call(s){calls})"),
        (0, cpu) => format!("stage {stage}: CPU fallback ({cpu} call(s){calls})"),
        (gpu, cpu) => {
            format!("stage {stage}: GPU ({gpu} call(s)) + CPU fallback ({cpu} call(s){calls})")
        }
    }
}

/// Read the accumulated report without printing it.
pub fn summary() -> Summary {
    let map = lock();
    let mut out = Summary {
        init_error: INIT_ERROR.get().cloned(),
        ..Summary::default()
    };
    for (stage, count) in map.iter() {
        if count.gpu_calls > 0 {
            out.gpu_stages += 1;
        }
        if count.cpu_calls > 0 {
            out.cpu_fallback_stages += 1;
        }
        out.lines.push(line(stage, count));
    }
    out
}

/// `(gpu_calls, cpu_calls)` recorded for `stage`.
///
/// Report introspection and test support: a parity test can assert that its
/// stage actually ran on the device — or that a dispatch gate kept a losing
/// shape on the CPU — without parsing the summary text.
pub fn stage_counts(stage: &str) -> (usize, usize) {
    let map = lock();
    map.get(stage)
        .map(|count| (count.gpu_calls, count.cpu_calls))
        .unwrap_or((0, 0))
}

/// The final stage-count sentence.
///
/// A zero count means one of two different things: a configuration with no
/// offload points at all, or a runtime that failed to initialise. Telling the
/// reader "this configuration has no GPU work" while the init-error line above
/// says the runtime is missing would blame the render for the build.
fn stage_count_line(report: &Summary) -> String {
    if report.gpu_stages == 0 && report.cpu_fallback_stages == 0 {
        if report.init_error.is_some() && !sabotage_cuda_zero_stage() {
            return "GPU stages run: 0 (CUDA runtime unavailable; every stage used its CPU counterpart)"
                .to_string();
        }
        return "GPU stages run: 0 (this configuration has no GPU work)".to_string();
    }
    format!(
        "GPU stages: {}; CPU-fallback stages: {}",
        report.gpu_stages, report.cpu_fallback_stages
    )
}

/// Print the report once, at the end of a render. Silent unless `--cuda` was asked
/// for. Lines are prefixed with `[cuda]` so a caller (and the verifier's end-to-end
/// check) can separate them from ordinary progress output.
pub fn print_summary(requested: bool) {
    if !requested {
        return;
    }
    // State the build feature explicitly: without it, `--cuda` on a CPU-only
    // build reads as "no GPU work happened" instead of "this binary cannot
    // offload". `validate_hrtf` also prints a loud warning in that case.
    let build = if cfg!(feature = "cuda") {
        "cuda feature: on"
    } else {
        "cuda feature: OFF (CPU-only build; --cuda cannot offload)"
    };
    eprintln!("[cuda] build {build}");
    let report = summary();
    if let Some(err) = &report.init_error {
        eprintln!("[cuda] runtime init failed: {err}");
    }
    for line in &report.lines {
        eprintln!("[cuda] {line}");
    }
    eprintln!("[cuda] {}", stage_count_line(&report));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_gpu_and_fallback_with_reasons() {
        record_gpu("unit-test-stage", "precision int8");
        record_cpu_fallback("unit-test-fallback", "runtime unavailable");
        let report = summary();
        assert!(
            report
                .lines
                .iter()
                .any(|l| l == "stage unit-test-stage: GPU (1 call(s); precision int8)")
        );
        assert!(report.lines.iter().any(
            |l| l == "stage unit-test-fallback: CPU fallback (1 call(s); runtime unavailable)"
        ));
        assert!(report.gpu_stages >= 1 && report.cpu_fallback_stages >= 1);
    }

    /// The printed detail is the first non-empty tag or reason; later calls
    /// only move the counters, so a stage that keeps failing does not produce
    /// changing text. A stage that ran on both paths renders both counts on
    /// one line. `ABRAS_SABOTAGE_CUDA_DETAIL_OVERWRITE=1` restores last-wins
    /// and reds this test.
    #[test]
    fn repeated_calls_keep_the_first_detail() {
        record_gpu("unit-test-first-detail", "precision int8");
        record_gpu("unit-test-first-detail", "precision fp32");
        record_cpu_fallback("unit-test-first-detail", "runtime unavailable");
        let report = summary();
        let line = report
            .lines
            .iter()
            .find(|l| l.starts_with("stage unit-test-first-detail:"))
            .unwrap_or_else(|| {
                panic!(
                    "no stage line for unit-test-first-detail: {:?}",
                    report.lines
                )
            });
        assert_eq!(
            line,
            "stage unit-test-first-detail: GPU (2 call(s)) + CPU fallback (1 call(s); precision int8)"
        );
    }

    /// A zero count with a recorded init failure must not claim the configuration
    /// has no GPU work: the init-error line printed above says the runtime is
    /// missing, and the render did have offload points.
    /// `ABRAS_SABOTAGE_CUDA_ZERO_STAGE=1` forces the wrong branch and reds this.
    #[test]
    fn zero_stage_line_names_a_failed_runtime_not_a_gpu_free_configuration() {
        let mut report = Summary::default();
        assert!(
            stage_count_line(&report).contains("this configuration has no GPU work"),
            "a GPU-free configuration keeps the historical line"
        );
        report.init_error = Some("CUDA driver not found".to_string());
        let line = stage_count_line(&report);
        assert!(line.contains("runtime unavailable"), "{line}");
        assert!(!line.contains("no GPU work"), "{line}");
        // A non-zero count keeps the ordinary summary even when init also failed.
        report.gpu_stages = 2;
        report.cpu_fallback_stages = 1;
        assert_eq!(
            stage_count_line(&report),
            "GPU stages: 2; CPU-fallback stages: 1"
        );
    }

    /// `ABRAS_SABOTAGE_*` switches are affirmative only.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
            Some("TRUE"),
        ] {
            assert!(
                !sabotage_flag_enabled(value),
                "{value:?} must not enable a sabotage switch"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(value),
                "{value:?} must enable a sabotage switch"
            );
        }
    }
}
