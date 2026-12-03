//! CLI contract for the batch summary's per-stage render timings.
//!
//! The summary used to carry one total `seconds` field. It now also carries the six
//! disjoint stage buckets `decode_seconds`, `room_seconds`, `bem_seconds`,
//! `render_seconds`, `master_seconds`, `write_seconds`, accumulated over the files that
//! finished. These tests drive the shipped `abras` binary (not a hand-built
//! `build::Outcome`) so the contract covers argument parsing, the batch workers and the
//! JSON printing that a user actually gets.
//!
//! The values are critical-path wall seconds: a batch with `-j 1` must have
//! `sum(stages) <= seconds`, and a real render must put nonzero time in the decode, BEM,
//! render, master and write buckets. `ABRAS_SABOTAGE_STAGE_TIMER_ZERO=render` (inherited
//! from the test runner's environment) zeroes the render bucket, so the nonzero
//! assertion below is red under it — exactly the discrimination the switch exists for.
//! `stage_timer_sabotage_zeroes_only_the_named_bucket` proves the switch's mechanism and
//! stays green whether or not the operator exports it.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// The exact summary key set. Additive changes to the summary must update this list;
/// dropping or renaming a field is what this golden exists to catch.
const SUMMARY_KEYS: &[&str] = &[
    "bem_seconds",
    "cancelled",
    "chain",
    "decode_seconds",
    "done",
    "failed",
    "master_seconds",
    "render_seconds",
    "room_seconds",
    "seconds",
    "skipped",
    "workers",
    "write_seconds",
];

const STAGE_KEYS: &[&str] = &[
    "decode_seconds",
    "room_seconds",
    "bem_seconds",
    "render_seconds",
    "master_seconds",
    "write_seconds",
];

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// ffmpeg is a hard requirement of this contract: a missing tool fails the test, never
/// skips it (a skipped test is a false green).
fn require_ffmpeg() {
    assert!(
        ffmpeg_available(),
        "ffmpeg is required by the batch stage-timing tests but was not found on PATH"
    );
}

fn work_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "abras_stage_timings_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

/// A 0.25 s stereo 16-bit PCM WAV: two tones, hand-written so the test does not depend
/// on ffmpeg's filters to *make* its input.
fn write_tone_wav(path: &Path) {
    let rate = 48_000u32;
    let frames = rate as usize / 4;
    let mut data = Vec::with_capacity(frames * 4);
    for i in 0..frames {
        let t = i as f64 / rate as f64;
        let l = 0.2 * (std::f64::consts::TAU * 440.0 * t).sin();
        let r = 0.2 * (std::f64::consts::TAU * 660.0 * t).sin();
        let (l, r) = ((l * i16::MAX as f64) as i16, (r * i16::MAX as f64) as i16);
        data.extend_from_slice(&l.to_le_bytes());
        data.extend_from_slice(&r.to_le_bytes());
    }
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2 * 2).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    let mut f = std::fs::File::create(path).expect("create input WAV");
    f.write_all(&wav).expect("write input WAV");
}

/// Run the binary over `inputs`, writing under `out_dir`. The child inherits the
/// environment, so an `ABRAS_SABOTAGE_*` exported by the runner reaches the render.
fn run_batch(
    inputs: &[PathBuf],
    out_dir: &Path,
    format: &str,
    extra_env: &[(&str, &str)],
) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_abras"));
    for input in inputs {
        command.arg(input);
    }
    // FLAC cannot carry float samples: use the deepest integer width it accepts.
    let depth = if format == "flac" { "s24" } else { "f32" };
    command
        .arg("-o")
        .arg(out_dir)
        .arg("-f")
        .arg(format)
        .arg("--depth")
        .arg(depth)
        .arg("-j")
        .arg("1")
        .arg("--json");
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command.output().expect("run the abras binary")
}

fn stdout_and_stderr(out: &Output) -> String {
    format!(
        "status: {}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The last JSON object on stdout that carries the batch counters.
fn summary(out: &Output) -> serde_json::Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let found = stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .rfind(|v| v.get("done").is_some());
    found.unwrap_or_else(|| panic!("no batch summary in stdout: {}", stdout_and_stderr(out)))
}

fn keys(v: &serde_json::Value) -> Vec<String> {
    v.as_object()
        .unwrap_or_else(|| panic!("summary is not a JSON object: {v}"))
        .keys()
        .cloned()
        .collect()
}

fn stage_seconds(summary: &serde_json::Value, key: &str) -> f64 {
    summary
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .unwrap_or_else(|| panic!("{key} is missing or not a number: {summary}"))
}

/// Every stage must be indistinguishable from a wall-clock duration and the six buckets
/// must not overlap: with one worker their sum cannot exceed the batch's `seconds`.
fn assert_stage_invariants(summary: &serde_json::Value) {
    let mut total = 0.0;
    for key in STAGE_KEYS {
        let v = stage_seconds(summary, key);
        assert!(
            v.is_finite() && v >= 0.0,
            "{key} is not a duration: {v} (summary {summary})"
        );
        total += v;
    }
    let seconds = stage_seconds(summary, "seconds");
    assert!(
        total <= seconds + 1e-9,
        "stage sum {total} exceeds batch seconds {seconds}: {summary}"
    );
}

#[test]
fn batch_summary_reports_stage_seconds_and_locks_the_key_set() {
    require_ffmpeg();
    let dir = work_dir("keys");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create source dir");
    let inputs: Vec<PathBuf> = ["one.wav", "two.wav"]
        .iter()
        .map(|name| {
            let path = src.join(name);
            write_tone_wav(&path);
            path
        })
        .collect();
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).expect("create output dir");

    let out = run_batch(&inputs, &out_dir, "wav", &[]);
    assert!(
        out.status.success(),
        "batch failed: {}",
        stdout_and_stderr(&out)
    );
    let summary = summary(&out);

    // Golden: exact key set. Additive changes update SUMMARY_KEYS; anything else is the
    // regression this locks.
    let mut expected: Vec<&str> = SUMMARY_KEYS.to_vec();
    expected.sort_unstable();
    let mut actual = keys(&summary);
    actual.sort();
    assert_eq!(actual, expected, "batch summary key set changed: {summary}");
    assert_eq!(
        summary["done"].as_u64(),
        Some(2),
        "both fixtures must render: {summary}"
    );

    assert_stage_invariants(&summary);
    // Real work reached every stage that ran. No room was selected, so room_seconds is
    // allowed to stay zero; BEM/HRTF kernel synthesis still runs for the default head.
    for key in [
        "decode_seconds",
        "bem_seconds",
        "render_seconds",
        "master_seconds",
        "write_seconds",
    ] {
        assert!(
            stage_seconds(&summary, key) > 0.0,
            "{key} never advanced on a real render: {summary}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn stage_timer_sabotage_zeroes_only_the_named_bucket() {
    require_ffmpeg();
    let dir = work_dir("sabotage");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create source dir");
    let input = src.join("one.wav");
    write_tone_wav(&input);
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).expect("create output dir");

    let out = run_batch(
        std::slice::from_ref(&input),
        &out_dir,
        "wav",
        &[("ABRAS_SABOTAGE_STAGE_TIMER_ZERO", "render")],
    );
    assert!(
        out.status.success(),
        "sabotaged batch failed: {}",
        stdout_and_stderr(&out)
    );
    let summary = summary(&out);
    assert_eq!(
        stage_seconds(&summary, "render_seconds"),
        0.0,
        "the sabotage switch did not zero the render bucket: {summary}"
    );
    // The switch names one bucket; the others must still carry their real measurements,
    // or a gate could zero everything and still look meaningful.
    for key in [
        "decode_seconds",
        "bem_seconds",
        "master_seconds",
        "write_seconds",
    ] {
        assert!(
            stage_seconds(&summary, key) > 0.0,
            "zeroing render also silenced {key}: {summary}"
        );
    }
    assert_stage_invariants(&summary);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn stage_fields_are_identical_for_wav_and_flac_single_file_runs() {
    require_ffmpeg();
    let dir = work_dir("formats");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create source dir");
    let input = src.join("one.wav");
    write_tone_wav(&input);

    let mut key_sets = Vec::new();
    for format in ["wav", "flac"] {
        let out_dir = dir.join(format);
        std::fs::create_dir_all(&out_dir).expect("create output dir");
        let out = run_batch(std::slice::from_ref(&input), &out_dir, format, &[]);
        assert!(
            out.status.success(),
            "{format} run failed: {}",
            stdout_and_stderr(&out)
        );
        let summary = summary(&out);
        assert_stage_invariants(&summary);
        let mut stage_keys: Vec<&str> = STAGE_KEYS.to_vec();
        stage_keys.sort_unstable();
        let mut reported: Vec<&str> = STAGE_KEYS
            .iter()
            .copied()
            .filter(|key| summary.get(*key).is_some())
            .collect();
        reported.sort_unstable();
        assert_eq!(
            reported, stage_keys,
            "{format} run dropped a stage field: {summary}"
        );
        let mut all = keys(&summary);
        all.sort();
        key_sets.push(all);
    }
    assert_eq!(
        key_sets[0], key_sets[1],
        "the summary field names depend on the output format"
    );

    std::fs::remove_dir_all(&dir).ok();
}
