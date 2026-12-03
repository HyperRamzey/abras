//! Contract tests for the XTC CLI modes (`--xtc` / `--xtc-stereo`) — R2-11.
//!
//! The old XTC branch returned before the ordinary render's pre-flight
//! validation, rendered the binaural chain *with* the limiter into an f32
//! intermediate, applied XTC after that limiter, and wrote raw f64 through the
//! encoder without the quantizer, dither or metering. These tests pin the fix:
//! validation parity, XTC before the mastering tail (limit -> quantize ->
//! meter), and each formerly-dropped flag observably applied.
//!
//! Sabotage (one switch per cargo invocation; the binary child inherits it,
//! so the binary under test must be built with `--features test-support`):
//! * `ABRAS_SABOTAGE_XTC_SKIP_VALIDATION=1` reds
//!   `validation_refusal_parity_across_modes`.
//! * `ABRAS_SABOTAGE_XTC_SKIP_GAIN=1` reds `gain_is_applied_before_the_limiter`.
//! * `ABRAS_SABOTAGE_XTC_SKIP_RATE=1` reds `rate_is_applied_in_the_stereo_mode`.
//! * `ABRAS_SABOTAGE_XTC_SKIP_IR=1` reds
//!   `ir_enhance_unmask_and_dc_block_are_applied`.
//! * `ABRAS_SABOTAGE_XTC_SKIP_DITHER=1` reds `dither_and_metering_are_active`.
//! * `ABRAS_SABOTAGE_XTC_SKIP_FINAL_LIMITER=1` reds
//!   `limiter_ceiling_holds_after_xtc`.
//! * `ABRAS_SABOTAGE_XTC_ALLOW_INERT_MASKED_MAGLS=1` reds
//!   `sofa_radii_are_applied_and_inert_masked_magls_is_rejected`.
//!
//! `ABRAS_SABOTAGE_XTC_SKIP_ENHANCE`, `..._SKIP_UNMASK` and `..._SKIP_METER`
//! are unit-test-only (`cfg(test)`) levers: a spawned child, including the
//! `test-support` build, compiles the false stub, so setting them on this
//! contract changes nothing. The two tests above pass on their non-sabotaged
//! legs; these three stay out of the `test-support` allowlist on purpose.

use abras_core::sofa::{
    Normalization, PositionMetadata, SimpleFreeFieldHrir, SofaMetadata, write_sofa_file,
};
use abras_core::tp::{Ratio, TruePeak};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const RATE: u32 = 48_000;
const FRAMES: usize = 24_000;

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

fn work_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("abras_xtc_{}_{tag}_{unique}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

/// A 16-bit stereo WAV: two tones at `amplitude`, 0.5 s, with optional DC.
fn write_stereo_wav(path: &Path, amplitude: f64, dc: f64) {
    let mut data = Vec::with_capacity(FRAMES * 4);
    for i in 0..FRAMES {
        let t = i as f64 / RATE as f64;
        let l = dc + amplitude * (std::f64::consts::TAU * 1_000.0 * t).sin();
        let r = dc + amplitude * (std::f64::consts::TAU * 1_500.0 * t).sin();
        let q = |v: f64| (v.clamp(-1.0, 1.0) * i16::MAX as f64) as i16;
        data.extend_from_slice(&q(l).to_le_bytes());
        data.extend_from_slice(&q(r).to_le_bytes());
    }
    write_wav(path, 2, &data);
}

/// A mono 16-bit impulse: one non-zero sample, then silence. afir reads it as
/// an IR (`irfmt=mono`).
fn write_ir_wav(path: &Path) {
    let mut data = Vec::with_capacity(128 * 2);
    data.extend_from_slice(&(i16::MAX / 2).to_le_bytes());
    data.extend_from_slice(&[0u8; 127 * 2]);
    write_wav(path, 1, &data);
}

fn write_wav(path: &Path, channels: u16, data: &[u8]) {
    let block_align = channels * 2;
    let mut wav = Vec::with_capacity(44 + data.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&RATE.to_le_bytes());
    wav.extend_from_slice(&(RATE * block_align as u32).to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(data);
    std::fs::write(path, wav).expect("write wav");
}

/// Add a Hann-windowed sinc impulse at a fractional `delay`, scaled by `gain`.
fn add_impulse(dst: &mut [f64], delay: f64, gain: f64) {
    let first = delay.floor() as isize - 8;
    for step in 0..=16 {
        let index = first + step;
        if index < 0 || index as usize >= dst.len() {
            continue;
        }
        let x = index as f64 - delay;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        };
        let window = 0.5 + 0.5 * (std::f64::consts::PI * x / 8.0).cos();
        dst[index as usize] += gain * sinc * window;
    }
}

/// Write a valid `SimpleFreeFieldHRIR` SOFA set to `path`: 16 horizontal
/// measurements, each with a Woodworth-like ITD and a head-shadow gain, so the
/// loader's ITD customization has real interaural data to scale. A missing or
/// non-HDF5 file fails the consuming test instead of skipping it.
fn write_sofa_set(path: &Path) {
    const N: usize = 256;
    const M: usize = 16;
    const MAX_ITD_SAMPLES: f64 = 30.0;
    let mut ir = Vec::with_capacity(M * 2 * N);
    let mut source_position = Vec::with_capacity(M);
    for measurement in 0..M {
        let az_deg = measurement as f64 * 360.0 / M as f64;
        source_position.push([az_deg, 0.0, 1.0]);
        let lateral = az_deg.to_radians().sin();
        let itd = MAX_ITD_SAMPLES * lateral;
        // A source on the right leads the right ear; the far ear is shadowed.
        let right_gain = if lateral >= 0.0 { 1.0 } else { 0.45 };
        let left_gain = if lateral >= 0.0 { 0.45 } else { 1.0 };
        for (gain, delay) in [
            (left_gain, 96.0 + itd / 2.0),
            (right_gain, 96.0 - itd / 2.0),
        ] {
            let mut response = vec![0.0_f64; N];
            add_impulse(&mut response, delay, gain);
            ir.extend_from_slice(&response);
        }
    }
    let metadata = SofaMetadata {
        title: "ABRAS XTC synthetic HRIR".to_string(),
        database_name: "abras-cli tests".to_string(),
        organization: "ABRAS".to_string(),
        ..SofaMetadata::default()
    };
    let sofa = SimpleFreeFieldHrir {
        metadata,
        m: M,
        r: 2,
        n: N,
        sampling_rate_hz: RATE as f64,
        ir,
        delay_samples: vec![0.0; M * 2],
        source_position,
        receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
        listener_position: vec![[0.0, 0.0, 0.0]],
        listener_view: vec![[1.0, 0.0, 0.0]],
        listener_up: vec![[0.0, 0.0, 1.0]],
        source_view: Some(vec![[1.0, 0.0, 0.0]]),
        source_up: Some(vec![[0.0, 0.0, 1.0]]),
        emitter_position: Some(vec![[0.0, 0.0, 0.0]]),
        position_metadata: PositionMetadata::default(),
        normalization: Some(Normalization {
            method: 1.0,
            description: Some("diffuse-field equalised".to_string()),
            references: Some("Theile 1986".to_string()),
            uri: None,
        }),
    };
    write_sofa_file(path, &sofa).expect("write the synthetic SOFA set");
}

/// Run one render with `-f wav --json`; `extra` appends the mode and flags.
fn render(src: &Path, out_dir: &Path, extra: &[&str]) -> (Output, PathBuf) {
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

fn wav_rate(path: &Path) -> u32 {
    let bytes = std::fs::read(path).expect("read wav");
    let pos = bytes
        .windows(4)
        .position(|w| w == b"fmt ")
        .expect("fmt chunk");
    u32::from_le_bytes(bytes[pos + 12..pos + 16].try_into().unwrap())
}

/// Decode the written file to interleaved f64 at the file's own rate.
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

fn sample_peak(samples: &[f64]) -> f64 {
    samples.iter().fold(0.0_f64, |p, s| p.max(s.abs()))
}

fn true_peak_dbtp(samples: &[f64]) -> f64 {
    let left: Vec<f64> = samples.iter().step_by(2).copied().collect();
    let right: Vec<f64> = samples.iter().skip(1).step_by(2).copied().collect();
    let mut tp = TruePeak::new(Ratio::X4, 2);
    tp.push_ch(0, &left);
    tp.push_ch(1, &right);
    tp.drain();
    tp.dbtp()
}

#[test]
fn validation_refusal_parity_across_modes() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("validation");
    let src = dir.join("src");
    let out = dir.join("out");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.5, 0.0);
    let ir = dir.join("ir.wav");
    write_ir_wav(&ir);

    // `--ir-minp > --ir-maxp` is refused by the shared pre-flight. The old XTC
    // branch returned before that block, so both XTC modes rendered instead.
    let common = [
        "--ir",
        ir.to_str().unwrap(),
        "--ir-minp",
        "4096",
        "--ir-maxp",
        "2048",
    ];
    let mut messages = Vec::new();
    for mode in [&[][..], &["--xtc"][..], &["--xtc-stereo"][..]] {
        let mut args: Vec<&str> = mode.to_vec();
        args.extend_from_slice(&common);
        let (result, _) = render(&input, &out, &args);
        let text = stdout_stderr(&result);
        assert!(
            !result.status.success(),
            "the invalid IR bounds must be refused in mode {mode:?}: {text}"
        );
        assert!(
            text.contains("--ir-minp") && text.contains("--ir-maxp"),
            "mode {mode:?} must be refused by the shared pre-flight: {text}"
        );
        messages.push(text);
    }
    // The normal render and both XTC modes carry the same refusal, not just the
    // same exit code.
    let body = |text: &str| {
        text.lines()
            .find(|line| line.contains("--ir-minp"))
            .unwrap_or_default()
            .to_string()
    };
    assert_eq!(body(&messages[0]), body(&messages[1]));
    assert_eq!(body(&messages[0]), body(&messages[2]));
}

#[test]
fn xtc_stereo_rejects_binaural_only_flags() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("reject");
    let src = dir.join("src");
    let out = dir.join("out");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.5, 0.0);

    for (flag, expect) in [
        (&["--upmix"][..], "--upmix"),
        (&["--room", "wigmore"][..], "--room"),
        (&["--head-mesh", "head.obj"][..], "--head-mesh"),
        (&["--input-ambisonic"][..], "--input-ambisonic"),
    ] {
        let mut args = vec!["--xtc-stereo"];
        args.extend_from_slice(flag);
        let (result, _) = render(&input, &out, &args);
        let text = stdout_stderr(&result);
        assert!(
            !result.status.success(),
            "a binaural-only flag must be refused by --xtc-stereo: {text}"
        );
        assert!(
            text.contains(expect),
            "the refusal must name `{expect}`: {text}"
        );
    }
}

#[test]
fn gain_is_applied_before_the_limiter() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("gain");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.5, 0.0);
    let (out_a, dst_a) = render(&input, &dir.join("plain"), &["--xtc-stereo", "--no-limit"]);
    let (out_b, dst_b) = render(
        &input,
        &dir.join("trim"),
        &["--xtc-stereo", "--no-limit", "--gain", "-6"],
    );
    assert!(out_a.status.success(), "{}", stdout_stderr(&out_a));
    assert!(out_b.status.success(), "{}", stdout_stderr(&out_b));
    let peak_a = sample_peak(&decode(&dst_a));
    let peak_b = sample_peak(&decode(&dst_b));
    assert!(peak_a > 0.0 && peak_b > 0.0);
    let delta_db = 20.0 * (peak_b / peak_a).log10();
    assert!(
        (delta_db + 6.0).abs() < 0.1,
        "--gain -6 must lower the delivered peak by 6 dB, measured {delta_db:+.3} dB \
         (a {peak_a:.6} -> b {peak_b:.6})"
    );
}

#[test]
fn rate_is_applied_in_the_stereo_mode() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("rate");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.5, 0.0);
    let (result, dst) = render(
        &input,
        &dir.join("out"),
        &["--xtc-stereo", "--rate", "44100"],
    );
    assert!(result.status.success(), "{}", stdout_stderr(&result));
    assert_eq!(
        wav_rate(&dst),
        44_100,
        "--rate 44100 must be applied before XTC, not dropped"
    );
}

#[test]
fn dither_and_metering_are_active() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("dither");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.25, 0.0);

    let (plain, dst_plain) = render(
        &input,
        &dir.join("none"),
        &["--xtc-stereo", "--depth", "24", "--dither", "none"],
    );
    let (dither, dst_dither) = render(
        &input,
        &dir.join("wannamaker"),
        &["--xtc-stereo", "--depth", "24", "--dither", "wannamaker"],
    );
    assert!(plain.status.success(), "{}", stdout_stderr(&plain));
    assert!(dither.status.success(), "{}", stdout_stderr(&dither));

    // The metered stream is reported, not skipped: a number, not null.
    let report = last_json(&dither);
    let tp = report["true_peak_dbtp"]
        .as_f64()
        .unwrap_or_else(|| panic!("no true_peak_dbtp: {}", stdout_stderr(&dither)));
    assert!(tp.is_finite(), "metered true peak must be finite: {tp}");
    assert!(
        report["integrated_lufs"].as_f64().is_some(),
        "loudness metering must be reported: {}",
        stdout_stderr(&dither)
    );

    // Wannamaker moves the low bits; an undithered 24-bit file is the same
    // bytes twice. If quantization/dither were bypassed (raw f64 to ffmpeg),
    // the two files would be byte-identical.
    let bytes_none = std::fs::read(&dst_plain).unwrap();
    let bytes_dither = std::fs::read(&dst_dither).unwrap();
    assert_ne!(
        bytes_none, bytes_dither,
        "the in-app quantizer/dither must run after XTC: --dither wannamaker changed no byte"
    );
    assert_eq!(bytes_none.len(), bytes_dither.len());
}

#[test]
fn limiter_ceiling_holds_after_xtc() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("ceiling");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.9, 0.0);

    for mode in [&["--xtc-stereo"][..], &["--xtc"][..]] {
        let out_dir = dir.join(mode[0].trim_start_matches('-'));
        let (result, dst) = render(&input, &out_dir, &[mode[0], "--ceiling", "-12"]);
        let text = stdout_stderr(&result);
        assert!(result.status.success(), "mode {mode:?} failed: {text}");
        let measured = true_peak_dbtp(&decode(&dst));
        assert!(
            measured <= -12.0 + 0.3,
            "mode {mode:?}: the delivered file must hold the -12 dBTP ceiling after XTC, \
             measured {measured:+.2} dBTP: {text}"
        );
        // The report agrees that the limiter ran on the post-XTC signal.
        let report = last_json(&result);
        let post = report["limiter_post_dbtp"]
            .as_f64()
            .unwrap_or_else(|| panic!("no limiter_post_dbtp: {text}"));
        assert!(
            post <= -12.0 + 0.3,
            "mode {mode:?}: reported limiter post {post:+.2} dBTP"
        );
    }
}

#[test]
fn ir_enhance_unmask_and_dc_block_are_applied() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("stage_flags");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.5, 0.0);
    let ir = dir.join("ir.wav");
    write_ir_wav(&ir);

    let (base, dst_base) = render(&input, &dir.join("base"), &["--xtc-stereo", "--no-limit"]);
    assert!(base.status.success(), "{}", stdout_stderr(&base));
    let bytes_base = std::fs::read(&dst_base).unwrap();

    // Each formerly-dropped filter flag must change the delivered samples; a
    // flag that is parsed but dropped leaves them byte-identical.
    for (tag, flag) in [
        ("ir", &["--ir", ir.to_str().unwrap()][..]),
        ("enhance", &["--vbass"][..]),
        ("unmask", &["--unmask"][..]),
        ("dc-block", &["--dc-block"][..]),
    ] {
        let mut args = vec!["--xtc-stereo", "--no-limit"];
        args.extend_from_slice(flag);
        let (result, dst) = render(&input, &dir.join(tag), &args);
        assert!(result.status.success(), "{tag}: {}", stdout_stderr(&result));
        let bytes = std::fs::read(&dst).unwrap();
        assert_ne!(
            bytes, bytes_base,
            "{flag:?} must change the delivered samples; it changed no byte"
        );
    }
}

#[test]
fn sofa_radii_are_applied_and_inert_masked_magls_is_rejected() {
    if !ffmpeg_available() {
        panic!("ffmpeg is required for the XTC contract tests");
    }
    let dir = work_dir("sofa");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    let input = src.join("burst.wav");
    write_stereo_wav(&input, 0.5, 0.0);
    let sofa = dir.join("head.sofa");
    write_sofa_set(&sofa);
    let sofa_arg = sofa.to_str().unwrap();

    // 60 mm and 120 mm target radii with a pinned 90 mm source radius: the
    // loader scales the measured ITD by 0.667 and 1.333, so the two
    // cancellers cannot be identical. The old stereo branch read the SOFA
    // directly and ignored both radius flags.
    let mut rendered = Vec::new();
    for (tag, radius) in [("r60", "60"), ("r120", "120")] {
        let (result, dst) = render(
            &input,
            &dir.join(tag),
            &[
                "--xtc-stereo",
                "--no-limit",
                "--sofa",
                sofa_arg,
                "--sofa-itd-radius-mm",
                radius,
                "--sofa-source-radius-mm",
                "90",
            ],
        );
        assert!(result.status.success(), "{tag}: {}", stdout_stderr(&result));
        rendered.push(std::fs::read(&dst).unwrap());
    }
    assert_ne!(
        rendered[0], rendered[1],
        "--sofa-itd-radius-mm/--sofa-source-radius-mm must reach the XTC SOFA loader"
    );

    // `--masked-magls` selects the MagLS room-decoder mask. `--xtc-stereo`
    // never builds that decoder (its canceller uses the nearest measured
    // HRIRs), so the flag is refused explicitly instead of silently ignored.
    let (masked, _) = render(
        &input,
        &dir.join("masked"),
        &[
            "--xtc-stereo",
            "--no-limit",
            "--sofa",
            sofa_arg,
            "--masked-magls",
        ],
    );
    let text = stdout_stderr(&masked);
    assert!(
        !masked.status.success(),
        "--masked-magls is inert on --xtc-stereo and must be refused: {text}"
    );
    assert!(
        text.contains("--masked-magls"),
        "the refusal must name `--masked-magls`: {text}"
    );
}
