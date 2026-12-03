//! End-to-end contract for the `engine.*` extensions of `abras-profile/2`
//! on the file renderer (`abras --profile-load`).
//!
//! The shared loader (`abras_core::profile_bundle`) parses every block; the
//! file render applies `engine.xtc` and `engine.vbe` exactly as the `--xtc*` /
//! `--vbe*` flags, consumes the bit-exact/inactive Retinex and `auto` routing
//! states, and refuses an active Retinex block or a non-`auto` route by name.
//! These tests spawn the real binary, so the evidence is the rendered sample
//! stream and the process's typed refusal, not a library call.
//!
//! Sabotage (one switch per cargo invocation; the child inherits it):
//! `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` restores the pre-fix silent
//! drop of `engine.xtc` / `engine.vbe`, so
//! `a_profile_engine_xtc_changes_the_rendered_output` and
//! `an_active_engine_vbe_profile_is_applied_like_the_flags` red.
//!
//! Every render writes files; no audio device is opened, so the suite is
//! silent and needs no mute.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const RATE: u32 = 48_000;
const FRAMES: usize = 12_000;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_abras"))
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// The project's convention: a missing external tool skips with a printed
/// reason and passes, unless `ABRAS_REQUIRE_FFMPEG_TESTS` demands it.
fn require_ffmpeg() -> bool {
    if ffmpeg_available() {
        return true;
    }
    let required = matches!(
        std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
        Ok("1") | Ok("true")
    );
    assert!(
        !required,
        "ffmpeg is required by ABRAS_REQUIRE_FFMPEG_TESTS but was not found"
    );
    eprintln!("skip: ffmpeg not found");
    false
}

fn work_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "abras_profile_engine_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

/// A 16-bit stereo WAV: two tones, 0.25 s, so the canceller's difference is
/// well above the quantizer floor.
fn write_stereo_wav(path: &Path) {
    let mut data = Vec::with_capacity(FRAMES * 4);
    for i in 0..FRAMES {
        let t = i as f64 / RATE as f64;
        let l = 0.25 * (std::f64::consts::TAU * 440.0 * t).sin();
        let r = 0.25 * (std::f64::consts::TAU * 660.0 * t).sin();
        let q = |v: f64| (v.clamp(-1.0, 1.0) * i16::MAX as f64) as i16;
        data.extend_from_slice(&q(l).to_le_bytes());
        data.extend_from_slice(&q(r).to_le_bytes());
    }
    let block_align = 2u16 * 2;
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&2u16.to_le_bytes()); // channels
    wav.extend_from_slice(&RATE.to_le_bytes());
    wav.extend_from_slice(&(RATE * block_align as u32).to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).expect("write wav");
}

/// A minimal profile: the required `engine.mode` / `engine.plus_cfg` plus the
/// `extra` engine keys under test.
fn profile_with(extra: serde_json::Value) -> serde_json::Value {
    let mut engine = serde_json::Map::new();
    engine.insert("mode".into(), serde_json::json!("plus"));
    engine.insert("plus_cfg".into(), serde_json::json!({}));
    let serde_json::Value::Object(extra) = extra else {
        panic!("engine extras must be a JSON object");
    };
    engine.extend(extra);
    serde_json::json!({
        "schema": "abras-profile/2",
        "engine": serde_json::Value::Object(engine),
    })
}

fn write_profile(dir: &Path, name: &str, engine: serde_json::Value) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&profile_with(engine)).expect("serialize profile"),
    )
    .expect("write profile");
    path
}

/// Run one file render through `--profile-load`; returns the process output
/// and the written WAV (named after the input, as `-o <dir>` does).
fn render(src: &Path, out_dir: &Path, profile: &Path) -> (Output, PathBuf) {
    std::fs::create_dir_all(out_dir).expect("create output dir");
    let out = binary()
        .arg(src)
        .arg("-o")
        .arg(out_dir)
        .arg("-f")
        .arg("wav")
        .arg("--json")
        .arg("--profile-load")
        .arg(profile)
        .output()
        .expect("run the abras binary");
    let dst = out_dir.join(src.file_name().expect("input file name"));
    (out, dst)
}

/// Run one file render with extra arguments and no profile; same output
/// naming as [`render`].
fn render_with(src: &Path, out_dir: &Path, extra: &[&str]) -> (Output, PathBuf) {
    std::fs::create_dir_all(out_dir).expect("create output dir");
    let out = binary()
        .arg(src)
        .arg("-o")
        .arg(out_dir)
        .arg("-f")
        .arg("wav")
        .arg("--json")
        .args(extra)
        .output()
        .expect("run the abras binary");
    let dst = out_dir.join(src.file_name().expect("input file name"));
    (out, dst)
}

fn stdout_stderr(out: &Output) -> String {
    format!(
        "status: {}\nstdout:\n{}\nstderr:\n{}\n",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The last JSON object the binary printed (the XTC line).
fn last_json(out: &Output) -> serde_json::Value {
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .rev()
        .find(|line| line.trim_start().starts_with('{'))
        .unwrap_or_else(|| panic!("no JSON line in stdout: {}", stdout_stderr(out)));
    serde_json::from_str(line).unwrap_or_else(|e| panic!("bad JSON line `{line}`: {e}"))
}

/// Decode the written WAV to interleaved f64 at the file's own rate.
fn decode(path: &Path) -> Vec<f64> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args([
            "-map",
            "0:a:0",
            "-f",
            "f64le",
            "-c:a",
            "pcm_f64le",
            "-ac",
            "2",
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg decode failed: {:?}",
        out.status
    );
    out.stdout
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect()
}

#[test]
fn a_profile_engine_xtc_changes_the_rendered_output() {
    if !require_ffmpeg() {
        return;
    }
    let dir = work_dir("xtc_output");
    let src = dir.join("input.wav");
    write_stereo_wav(&src);

    // The two profiles differ only in `engine.xtc.mode`: `off` renders the
    // ordinary Plus path, `binaural` arms the canceller through the same
    // projection the `--xtc*` flags use.
    let off = write_profile(
        &dir,
        "off.json",
        serde_json::json!({"xtc": {"mode": "off"}}),
    );
    let on = write_profile(
        &dir,
        "on.json",
        serde_json::json!({"xtc": {
            "mode": "binaural",
            "span_deg": 30.0,
            "dist_m": 1.0,
            "reg_beta": 0.05,
            "bass_bypass": true,
            "bass_hz": 100.0,
            "osd": true,
            "hrir": "sphere",
        }}),
    );

    let (off_out, off_dst) = render(&src, &dir.join("off"), &off);
    let (on_out, on_dst) = render(&src, &dir.join("on"), &on);
    assert!(off_out.status.success(), "{}", stdout_stderr(&off_out));
    assert!(on_out.status.success(), "{}", stdout_stderr(&on_out));
    let xtc = last_json(&on_out);
    assert_eq!(
        xtc["span_deg"],
        30.0,
        "the profile's span must reach the canceller: {}",
        stdout_stderr(&on_out)
    );
    assert_eq!(xtc["dist_m"], 1.0, "{}", stdout_stderr(&on_out));
    assert_eq!(xtc["bass_hz"], 100.0, "{}", stdout_stderr(&on_out));

    let off_samples = decode(&off_dst);
    let on_samples = decode(&on_dst);
    assert!(!off_samples.is_empty() && !on_samples.is_empty());
    let common = off_samples.len().min(on_samples.len());
    let max_diff = (0..common)
        .map(|i| (on_samples[i] - off_samples[i]).abs())
        .fold(0.0_f64, f64::max)
        .max(if off_samples.len() == on_samples.len() {
            0.0
        } else {
            f64::INFINITY
        });
    assert!(
        max_diff > 1e-6,
        "`engine.xtc` must change the rendered samples (max |on-off| = {max_diff:e})"
    );
    println!(
        "profile engine.xtc: {} vs {} samples, max |on-off| = {max_diff:e}",
        off_samples.len(),
        on_samples.len()
    );

    let _ = std::fs::remove_dir_all(dir);
}

/// Ruling B: an active `engine.vbe` is applied exactly like the `--vbe*`
/// flags, because the file render has the VBE tail stage and a saved profile
/// must reproduce the render that wrote it. The profile render and the flag
/// render are sample-identical, and both differ from VBE off, so the equality
/// is not two no-ops.
#[test]
fn an_active_engine_vbe_profile_is_applied_like_the_flags() {
    if !require_ffmpeg() {
        return;
    }
    let dir = work_dir("vbe_active");
    let src = dir.join("input.wav");
    write_stereo_wav(&src);
    let profile = write_profile(
        &dir,
        "active.json",
        serde_json::json!({"vbe": {
            "enable": true,
            "cutoff_hz": 90.0,
            "amount": 0.8,
            "original_bass": 0.6,
            "drive_db": 3.0,
            "decay_db_oct": 4.0,
            "harmonics": 7,
            "band_lo_oct": 0.8,
            "band_hi_oct": 3.0,
            "env_ms": 40.0,
            "comp_threshold_db": -6.0,
            "comp_ratio": 4.0,
            "comp_knee_db": 8.0,
            "comp_attack_ms": 3.0,
            "comp_release_ms": 80.0,
            "limit_db": -1.0,
            "output_db": 2.0,
        }}),
    );
    let (profile_out, profile_dst) = render(&src, &dir.join("profile"), &profile);
    assert!(
        profile_out.status.success(),
        "an active engine.vbe is applied, not refused: {}",
        stdout_stderr(&profile_out)
    );
    let stderr = String::from_utf8_lossy(&profile_out.stderr);
    assert!(
        !stderr.contains("engine.vbe"),
        "the active block is applied, not reported ignored: {stderr}"
    );

    let (flags_out, flags_dst) = render_with(
        &src,
        &dir.join("flags"),
        &[
            "--vbe",
            "--vbe-freq",
            "90",
            "--vbe-amount",
            "0.8",
            "--vbe-original-bass",
            "0.6",
            "--vbe-drive-db",
            "3",
            "--vbe-decay",
            "4",
            "--vbe-harmonics",
            "7",
            "--vbe-band-lo-oct",
            "0.8",
            "--vbe-band-hi-oct",
            "3",
            "--vbe-env-ms",
            "40",
            "--vbe-comp-threshold-db",
            "-6",
            "--vbe-comp-ratio",
            "4",
            "--vbe-comp-knee-db",
            "8",
            "--vbe-comp-attack-ms",
            "3",
            "--vbe-comp-release-ms",
            "80",
            "--vbe-limit-db",
            "-1",
            "--vbe-output-db",
            "2",
        ],
    );
    assert!(flags_out.status.success(), "{}", stdout_stderr(&flags_out));

    let profile_samples = decode(&profile_dst);
    let flags_samples = decode(&flags_dst);
    assert!(
        !profile_samples.is_empty(),
        "the profile render must write audio"
    );
    assert_eq!(
        profile_samples, flags_samples,
        "engine.vbe must project the same mastering tail as --vbe* flags"
    );

    // A dropped block would render like VBE off; the active render differs,
    // so the parity above is not the parity of two bypasses.
    let off = write_profile(
        &dir,
        "off.json",
        serde_json::json!({"vbe": {"enable": false}}),
    );
    let (off_out, off_dst) = render(&src, &dir.join("off"), &off);
    assert!(off_out.status.success(), "{}", stdout_stderr(&off_out));
    let off_samples = decode(&off_dst);
    assert_eq!(off_samples.len(), profile_samples.len());
    let max_diff = profile_samples
        .iter()
        .zip(&off_samples)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 1e-6,
        "an active engine.vbe must change the rendered samples (max |on-off| = {max_diff:e})"
    );
    println!(
        "profile engine.vbe: {} samples, max |on-off| = {max_diff:e}",
        profile_samples.len()
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_inactive_engine_vbe_profile_is_consumed() {
    if !require_ffmpeg() {
        return;
    }
    let dir = work_dir("vbe_off");
    let src = dir.join("input.wav");
    write_stereo_wav(&src);
    let profile = write_profile(
        &dir,
        "off.json",
        serde_json::json!({"vbe": {"enable": false, "cutoff_hz": 90.0}}),
    );
    let (out, dst) = render(&src, &dir.join("out"), &profile);
    assert!(out.status.success(), "{}", stdout_stderr(&out));
    assert!(dst.is_file(), "the render must write its output");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("engine.vbe"),
        "the bit-exact off state is consumed, not reported ignored: {stderr}"
    );

    let _ = std::fs::remove_dir_all(dir);
}
