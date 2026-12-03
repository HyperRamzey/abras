//! CLI contract for the anechoic order-7 HOA binaural path (`--upmix-layout hoa7`).
//!
//! `hoa7` is its own binaural engine: the order-7 HOA encoder decodes L/R inside
//! the hop and the speaker renderer is never built. That is observable from the
//! command line:
//!
//! * the render is stereo at the input rate and its length is the input plus the
//!   renderer's documented `latency_samples()` (1,536 STFT OLA + 128 decoder
//!   bulk delay + 13,310 STN = 14,974 at 48 kHz with the default
//!   `HoaUpmixCfg`) plus the limiter's own
//!   published `latency_samples` (122 with the default 2.00 ms lookahead), i.e.
//!   every causal tail is carried, not trimmed — the same contract
//!   `pipeline::tests::hoa7_anechoic_render_matches_the_binaural_hoa_renderer`
//!   holds the core to (that test disables the limiter, hence no +122 there);
//! * the head of the file is that latency lead-in, so the input's first burst
//!   does not appear at sample 0;
//! * a `--room` render is refused for hoa7, because the room path is the bed
//!   upmix + LateHoaBus and the two renderers never run together.

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// Length of the input in the length-contract tests: 0.5 s at 48 kHz.
const IN_FRAMES: usize = 24_000;
/// 50 ms two-tone burst at the head of the input, then silence.
const BURST_FRAMES: usize = 2_400;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a run.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate.
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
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

/// ffmpeg is a hard requirement of the HOA render path: a missing tool fails
/// the test, never skips it (a skipped integration test is a false green).
fn require_ffmpeg() {
    assert!(
        ffmpeg_available(),
        "ffmpeg is required by the HOA binaural CLI tests but was not found on \
         PATH; install ffmpeg and re-run"
    );
}

fn work_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "abras_hoa_binaural_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

/// A short stereo 16-bit PCM WAV: a two-tone burst at the head, then silence.
/// Hand-written so the test does not depend on ffmpeg's filters to *make* its
/// input, only to decode it.
fn write_burst_wav(path: &Path) {
    let rate = 48_000u32;
    let mut data = Vec::with_capacity(IN_FRAMES * 4);
    for i in 0..IN_FRAMES {
        let (l, r) = if i < BURST_FRAMES {
            let t = i as f64 / rate as f64;
            let l = 0.25 * (std::f64::consts::TAU * 1_000.0 * t).sin();
            let r = 0.25 * (std::f64::consts::TAU * 1_500.0 * t).sin();
            ((l * i16::MAX as f64) as i16, (r * i16::MAX as f64) as i16)
        } else {
            (0, 0)
        };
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
    std::fs::write(path, wav).expect("write input WAV");
}

/// The renderer's total algorithmic latency at `rate` for `cfg`, built exactly
/// the way the pipeline builds it.
fn hoa_latency_with(rate: u32, cfg: abras_core::upmix::HoaUpmixCfg) -> usize {
    let decoder = abras_core::hoa::MagLsDecoder::build(
        &abras_core::upmix::HoaBinauralRenderer::bin_frequencies(rate),
        abras_core::scattering::SnowmanGeom::default(),
        2.0,
        343.0,
        true,
        0.35,
    );
    abras_core::upmix::HoaBinauralRenderer::new(cfg, rate, decoder).latency_samples()
}

/// The default `HoaUpmixCfg`: center 0.80, STN assist on.
fn hoa_latency(rate: u32) -> usize {
    hoa_latency_with(rate, abras_core::upmix::HoaUpmixCfg::default())
}

fn run_render(src: &Path, out_dir: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_abras"))
        .arg(src)
        .arg("-o")
        .arg(out_dir)
        .arg("-f")
        .arg("wav")
        .arg("--depth")
        .arg("f32")
        .arg("--json")
        .args(extra)
        .output()
        .expect("run the abras binary")
}

fn stdout_and_stderr(out: &Output) -> String {
    format!(
        "status: {}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The per-item report the batch prints under `--json`.
fn item_report(out: &Output) -> serde_json::Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find_map(|v| v.get("report").filter(|r| r.is_object()).cloned())
        .unwrap_or_else(|| panic!("no item report in stdout: {}", stdout_and_stderr(out)))
}

fn wav_files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries {
            let path = entry.expect("read dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("wav") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn read_f32_wav(path: &Path) -> (abras_core::wav::WavInfo, Vec<f32>) {
    let (info, offset) = abras_core::wav::read_info(path).expect("parse WAV header");
    assert!(info.float && info.bits == 32, "expected a 32-bit float WAV");
    let bytes_per_sample = info.bits as u64 / 8;
    let mut f = std::fs::File::open(path).expect("open WAV");
    f.seek(SeekFrom::Start(offset)).expect("seek to data");
    let mut bytes = vec![0u8; (info.frames() * info.channels as u64 * bytes_per_sample) as usize];
    f.read_exact(&mut bytes).expect("read WAV data");
    let samples = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    (info, samples)
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |peak, s| {
        assert!(s.is_finite(), "non-finite sample in the render");
        peak.max(s.abs())
    })
}

#[test]
fn hoa7_render_is_stereo_with_the_documented_renderer_latency() {
    require_ffmpeg();
    let latency = hoa_latency(48_000);
    assert_eq!(
        latency, 14_974,
        "default-cfg HOA latency changed: 1,536 STFT + 128 decoder + 13,310 STN = 14,974 at 48 kHz"
    );

    let dir = work_dir("latency");
    let src = dir.join("src");
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&src).expect("create source dir");
    std::fs::create_dir_all(&out_dir).expect("create output dir");
    let input = src.join("burst.wav");
    write_burst_wav(&input);

    let out = run_render(
        &input,
        &out_dir,
        &[
            "--mode",
            "plus",
            "--upmix",
            "--upmix-mode",
            "exact-itu",
            "--upmix-layout",
            "hoa7",
        ],
    );
    assert!(
        out.status.success(),
        "hoa7 render failed: {}",
        stdout_and_stderr(&out)
    );

    let report = item_report(&out);
    // The limiter holds its own lookahead back until `finish_input`, and the
    // report publishes that delay: the file is input + HOA tail + limiter tail.
    let limiter_latency = report["limiter"]["latency_samples"]
        .as_u64()
        .unwrap_or_else(|| panic!("report has no limiter latency: {}", stdout_and_stderr(&out)));
    assert!(
        limiter_latency > 0,
        "the default limiter lookahead must carry a delay"
    );
    // Sabotage hook: `ABRAS_SABOTAGE_HOA_TRIM=1` makes the expectation model a
    // render that drops the HOA latency tail. The same assertions must then go
    // red against the real file, which is what proves this check discriminates
    // the carried tail from a trimmed stream.
    let hoa_tail = if sabotage_flag("ABRAS_SABOTAGE_HOA_TRIM") {
        0
    } else {
        latency as u64
    };
    let want_frames = IN_FRAMES as u64 + hoa_tail + limiter_latency;
    assert_eq!(
        report["frames"].as_u64(),
        Some(want_frames),
        "the report must count input + renderer + limiter latency: {}",
        stdout_and_stderr(&out)
    );

    let wavs = wav_files(&out_dir);
    assert_eq!(wavs.len(), 1, "expected exactly one WAV: {wavs:?}");
    let (info, samples) = read_f32_wav(&wavs[0]);
    assert_eq!(info.channels, 2, "the HOA render must be stereo");
    assert_eq!(info.rate, 48_000, "the input rate must survive the render");
    assert_eq!(
        info.frames(),
        want_frames,
        "file length is not n + HOA latency + limiter latency"
    );

    // The latency lead-in is carried, so the head is silence and the input's
    // burst appears after it: a trimmed render would start with the burst.
    let head = &samples[..2 * 1_024];
    assert!(
        peak(head) < 1e-4,
        "the head must be the latency lead-in, peak {:.3e}",
        peak(head)
    );
    let burst = &samples[2 * latency..2 * (latency + BURST_FRAMES)];
    assert!(
        peak(burst) > 0.01,
        "the input burst must land after the latency lead-in, peak {:.3e}",
        peak(burst)
    );
    eprintln!(
        "hoa7 cli: {} frames = {IN_FRAMES} in + {latency} HOA + {limiter_latency} limiter; \
         head peak {:.1e}, burst peak {:.3}",
        info.frames(),
        peak(head),
        peak(burst)
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hoa7_latency_follows_the_configured_renderer() {
    require_ffmpeg();
    // `--upmix-no-stn-assist` removes the 13,310-sample STN decomposer delay, so
    // the renderer's latency is the STFT OLA plus the decoder's baked bulk
    // delay. A pipeline that hardcoded the default 14,974 (or 1,536) or trimmed
    // a fixed lead-in cannot pass both this test and the default-cfg one.
    let no_stn = abras_core::upmix::HoaUpmixCfg {
        center_extract: 0.80,
        stn_assist: false,
    };
    let latency = hoa_latency_with(48_000, no_stn) as u64;
    assert_eq!(
        latency, 1_664,
        "STN off must leave the STFT OLA (n_fft - hop) plus the 128-sample decoder bulk delay"
    );

    let dir = work_dir("stn-off");
    let src = dir.join("src");
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&src).expect("create source dir");
    std::fs::create_dir_all(&out_dir).expect("create output dir");
    let input = src.join("burst.wav");
    write_burst_wav(&input);

    let out = run_render(
        &input,
        &out_dir,
        &[
            "--mode",
            "plus",
            "--upmix",
            "--upmix-mode",
            "exact-itu",
            "--upmix-layout",
            "hoa7",
            "--upmix-no-stn-assist",
        ],
    );
    assert!(
        out.status.success(),
        "hoa7 render without STN assist failed: {}",
        stdout_and_stderr(&out)
    );
    let report = item_report(&out);
    let limiter_latency = report["limiter"]["latency_samples"]
        .as_u64()
        .unwrap_or_else(|| panic!("report has no limiter latency: {}", stdout_and_stderr(&out)));
    let want_frames = IN_FRAMES as u64 + latency + limiter_latency;
    assert_eq!(
        report["frames"].as_u64(),
        Some(want_frames),
        "the render must use the renderer's STN-off latency: {}",
        stdout_and_stderr(&out)
    );
    let wavs = wav_files(&out_dir);
    assert_eq!(wavs.len(), 1, "expected exactly one WAV: {wavs:?}");
    let (info, _) = read_f32_wav(&wavs[0]);
    assert_eq!(info.channels, 2);
    assert_eq!(info.frames(), want_frames);
    eprintln!(
        "hoa7 cli (no STN): {} frames = {IN_FRAMES} in + {latency} HOA + {limiter_latency} limiter",
        info.frames()
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hoa7_refuses_a_room_render_because_room_keeps_the_bed_path() {
    require_ffmpeg();
    let dir = work_dir("room");
    let src = dir.join("src");
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&src).expect("create source dir");
    std::fs::create_dir_all(&out_dir).expect("create output dir");
    let input = src.join("burst.wav");
    write_burst_wav(&input);

    // `--room` is the bed upmix + LateHoaBus path; hoa7 is anechoic only, and
    // the two renderers never run together.
    let out = run_render(
        &input,
        &out_dir,
        &[
            "--mode",
            "plus",
            "--upmix",
            "--upmix-mode",
            "exact-itu",
            "--upmix-layout",
            "hoa7",
            "--room",
            "control-room",
        ],
    );
    assert!(
        !out.status.success(),
        "hoa7 must refuse a room render: {}",
        stdout_and_stderr(&out)
    );
    assert!(
        stdout_and_stderr(&out).contains("does not run the Plus room renderer"),
        "wrong refusal for hoa7 + --room: {}",
        stdout_and_stderr(&out)
    );
    assert!(
        wav_files(&out_dir).is_empty(),
        "a refused room render must leave no output: {:?}",
        wav_files(&out_dir)
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the contract.
#[test]
fn sabotage_switches_require_an_explicit_affirmative() {
    for on in [Some("1"), Some("true")] {
        assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some(" 1"),
    ] {
        assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
    }
    // Exercise the environment path under a name no production switch uses.
    let name = "ABRAS_SABOTAGE_TEST_HOA_TRIM_SEMANTICS";
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::remove_var(name);
    }
    assert!(!sabotage_flag(name), "unset must be disabled");
    for off in ["0", "false", ""] {
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe {
            std::env::set_var(name, off);
        }
        assert!(!sabotage_flag(name), "{off:?} must be disabled");
    }
    for on in ["1", "true"] {
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe {
            std::env::set_var(name, on);
        }
        assert!(sabotage_flag(name), "{on:?} must be enabled");
    }
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::remove_var(name);
    }
    assert!(!sabotage_flag(name), "removed must be disabled");
}
