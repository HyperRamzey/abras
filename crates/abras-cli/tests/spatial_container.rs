//! End-to-end Matroska ingest for the bridge path.
//!
//! The installed plugins parse TrueHD elementary streams, not Matroska: handed
//! a raw `.mka` the bridge plugin reads the EBML header as a frame, decodes
//! ~0.755 s, then fails (`restart_sync_word must be 0x31EA…`). These tests
//! prove the ffmpeg demux seam: the container decodes byte-identically to the
//! raw elementary stream ffmpeg produces from the same file.
//!
//! The media and the plugin are host fixtures, not repo fixtures. The default
//! media path is repo-relative (`tests/fixtures/media/`); a missing media file,
//! plugin, or ffmpeg is a hard failure, never a silent skip. Because the host
//! fixtures are not part of the repository, every test here is `#[ignore]`d:
//! run them with `--ignored`, setting `ABRAS_SPATIAL_MKA` /
//! `ABRAS_SPATIAL_MKV` / `ABRAS_SPATIAL_BRIDGE_DIR` when the files live
//! outside the tree.
//!
//! Sabotage: `ABRAS_SABOTAGE_SPATIAL_TRUNCATE=1` makes the CLI extract only the
//! first second; the parity assertions must go red.
//! `ABRAS_SABOTAGE_SPATIAL_BUS_IGNORE_CANCEL=1` makes the bus run ignore its
//! sink's cancel flag; the SIGINT cleanup test must go red.
//!
//! The 2.8 GB movie proof is also `#[ignore]`d because it takes minutes; run it
//! with `cargo test -p abras-cli --test spatial_container -- --ignored`.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_MKA: &str = "Hatchet.mka";
const DEFAULT_MKV: &str = "Charles_DV7.mkv";
const DEFAULT_BRIDGE_DIR: &str = "/usr/lib/orender";

/// Resolve a host media fixture. The default is repo-relative under this
/// crate's `tests/fixtures/media/`; the env override exists for media that
/// lives outside the tree. A missing fixture is a hard failure.
fn fixture(name: &str, env: &str, default_name: &str) -> PathBuf {
    let path = std::env::var_os(env).map(PathBuf::from).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/media")
            .join(default_name)
    });
    if !path.is_file() {
        panic!(
            "{name} fixture missing at {}; place it there or set {env} to its path",
            path.display()
        );
    }
    path
}

/// The bridge plugin is a host installation; a missing plugin is a hard failure.
fn bridge_dir() -> PathBuf {
    let dir = std::env::var_os("ABRAS_SPATIAL_BRIDGE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_BRIDGE_DIR));
    if !dir.join("libharletty_dolby_bridge.so").is_file() {
        panic!(
            "the bridge plugin is not installed under {}; set \
             ABRAS_SPATIAL_BRIDGE_DIR to its directory",
            dir.display()
        );
    }
    dir
}

/// ffmpeg and ffprobe are both hard requirements of the seam.
fn have_tools() -> abras_core::probe::Tools {
    let tools = abras_core::probe::Tools::discover();
    if !(tools.ffmpeg.is_file() && tools.ffprobe.is_file()) {
        panic!(
            "ffmpeg/ffprobe are required but were not found ({}); install ffmpeg \
             or set ABRAS_FFMPEG / ABRAS_FFPROBE",
            tools.describe()
        );
    }
    tools
}

fn work_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "abras_spatial_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

fn run_abras(plugin: &Path, input: &Path, out: &Path) -> serde_json::Value {
    let output = Command::new(env!("CARGO_BIN_EXE_abras"))
        .arg("--bridge-decode")
        .arg("--json")
        .arg("--bridge-path")
        .arg(plugin)
        .arg("-o")
        .arg(out)
        .arg(input)
        .output()
        .expect("run the abras binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "abras failed on {}\nstdout: {stdout}\nstderr: {stderr}",
        input.display()
    );
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str(line.trim()).ok())
        .next_back()
        .unwrap_or_else(|| panic!("no JSON report in stdout: {stdout}"))
}

fn extract_raw(input: &Path, dst: &Path) {
    // Same selection as the CLI: the first audio stream (this fixture's only
    // TrueHD stream). The CLI's own selection is covered by the unit tests.
    let tools = abras_core::probe::Tools::discover();
    let status = Command::new(&tools.ffmpeg)
        .arg("-nostdin")
        .arg("-hide_banner")
        .arg("-v")
        .arg("error")
        .arg("-y")
        .arg("-i")
        .arg(input)
        .arg("-map")
        .arg("0:a:0")
        .arg("-vn")
        .arg("-sn")
        .arg("-dn")
        .arg("-c")
        .arg("copy")
        .arg("-f")
        .arg("truehd")
        .arg(dst)
        .status()
        .expect("run ffmpeg for the raw baseline");
    assert!(
        status.success(),
        "ffmpeg could not extract the raw baseline"
    );
}

/// Fill `buf` from `file`, returning the bytes read (short only at EOF).
fn read_full(file: &mut std::fs::File, buf: &mut [u8]) -> usize {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => panic!("read failed: {e}"),
        }
    }
    filled
}

/// Byte-identical without holding either file in memory.
fn files_identical(a: &Path, b: &Path) -> bool {
    let len = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    if len(a) != len(b) {
        return false;
    }
    let mut fa = std::fs::File::open(a).expect("open first file");
    let mut fb = std::fs::File::open(b).expect("open second file");
    let mut ba = vec![0u8; 4 * 1024 * 1024];
    let mut bb = vec![0u8; ba.len()];
    loop {
        let na = read_full(&mut fa, &mut ba);
        let nb = read_full(&mut fb, &mut bb);
        if na != nb {
            return false;
        }
        if na == 0 {
            return true;
        }
        if ba[..na] != bb[..nb] {
            return false;
        }
    }
}

/// No extraction survives the call, on success or refusal.
fn assert_no_temp_files(dir: &Path) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".abras-spatial-"),
                "a demux temp file survived the decode: {}",
                entry.path().display()
            );
        }
    }
}

#[test]
#[ignore = "host fixtures: bridge plugin + TrueHD media; run with --ignored"]
fn matroska_truehd_decode_matches_the_raw_elementary_stream() {
    let plugin = bridge_dir();
    have_tools();
    let mka = fixture("Matroska TrueHD", "ABRAS_SPATIAL_MKA", DEFAULT_MKA);
    let dir = work_dir("parity");

    let container_out = dir.join("container");
    let container = run_abras(&plugin, &mka, &container_out);

    // The demux is reported, not implicit: the plugin decoded a TrueHD
    // elementary stream extracted from `0:a:0`.
    assert_eq!(container["demux"]["container"], "matroska");
    assert_eq!(container["demux"]["stream"], "0:a:0");
    assert_eq!(container["demux"]["codec"], "truehd");
    // The top-level report names the stream it actually decoded (this used to
    // be the extension-derived "auto" for containers); pin it.
    assert_eq!(container["codec"], "truehd");
    assert!(
        container["demux"]["elementary_bytes"].as_u64().unwrap() > 1_000_000,
        "the extracted stream must be the whole program: {container}"
    );

    let baseline = dir.join("baseline.thd");
    extract_raw(&mka, &baseline);
    let raw_out = dir.join("raw");
    let raw = run_abras(&plugin, &baseline, &raw_out);

    // Parity with the raw stream is the proof the seam is lossless. The
    // 0.755 s mis-parse fails this on `frames` alone.
    for key in ["frames", "samples", "oamd_frames", "wav_bytes"] {
        assert_eq!(
            container[key], raw[key],
            "container decode diverged from the raw TrueHD decode at `{key}`:\n\
             container: {container}\nraw: {raw}"
        );
    }
    assert!(
        container["frames"].as_u64().unwrap() > 100_000,
        "the container decode stopped early: {container}"
    );

    // The full program, not the plugin's truncated mis-parse: a 96.575 s
    // 16-channel stream at 48 kHz.
    let wav = PathBuf::from(container["wav"].as_str().expect("container WAV path"));
    let (info, _) = abras_core::wav::read_info(&wav).expect("parse the decoded WAV");
    assert_eq!(info.rate, 48_000);
    assert_eq!(info.channels, 16);
    let seconds = info.frames() as f64 / info.rate as f64;
    assert!(
        (seconds - 96.575).abs() < 0.02,
        "expected the full 96.575 s program, got {seconds:.3} s"
    );

    assert!(
        files_identical(&wav, Path::new(raw["wav"].as_str().unwrap())),
        "the container and raw decodes must write byte-identical WAVs"
    );
    assert_no_temp_files(&container_out);
    assert_no_temp_files(&raw_out);

    let _ = std::fs::remove_dir_all(&dir);
}

/// `--bridge-mode hoa7-bus` writes the GUI's pre-HRTF contract: a 64-channel
/// 32-bit float WAV of the order-7 ACN/N3D bus, plus the OAMD sidecar, with no
/// binaural decode. Runs on a 3 s container excerpt so the default suite stays
/// quick; the bus stays out of the output directory's temp namespace.
#[test]
#[ignore = "host fixtures: bridge plugin + TrueHD media; run with --ignored"]
fn hoa7_bus_writes_the_pre_hrtf_64_channel_float_wav() {
    let plugin = bridge_dir();
    have_tools();
    let mka = fixture("Matroska TrueHD", "ABRAS_SPATIAL_MKA", DEFAULT_MKA);
    let dir = work_dir("bus");
    let tools = abras_core::probe::Tools::discover();

    let excerpt = dir.join("excerpt.mka");
    let cut = Command::new(&tools.ffmpeg)
        .args(["-nostdin", "-hide_banner", "-v", "error", "-y", "-i"])
        .arg(&mka)
        .args([
            "-t", "3", "-map", "0:a:0", "-vn", "-sn", "-dn", "-c", "copy",
        ])
        .arg(&excerpt)
        .status()
        .expect("run ffmpeg to cut the excerpt");
    assert!(cut.success(), "ffmpeg could not cut the 3 s excerpt");

    fn run_bus(
        plugin: &Path,
        input: &Path,
        out: &Path,
        format: &str,
        extra: &[&str],
    ) -> std::process::Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_abras"));
        command
            .args([
                "-f",
                format,
                "--bridge-render",
                "--bridge-mode",
                "hoa7-bus",
                "--json",
                "--bridge-path",
            ])
            .arg(plugin)
            .arg("-o")
            .arg(out);
        for arg in extra {
            command.arg(arg);
        }
        command.arg(input).output().expect("run the abras binary")
    }

    let out = dir.join("out");
    let output = run_bus(&plugin, &excerpt, &out, "wav", &[]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "abras --bridge-mode hoa7-bus failed\nstdout: {stdout}\nstderr: {stderr}"
    );
    let report: serde_json::Value = stdout
        .lines()
        .filter_map(|line| serde_json::from_str(line.trim()).ok())
        .next_back()
        .unwrap_or_else(|| panic!("no JSON report in stdout: {stdout}"));

    assert_eq!(report["mode"], "hoa7-bus");
    assert_eq!(report["hoa_order"], 7);
    assert_eq!(report["hoa_channels"], 64);
    assert_eq!(report["sample_rate"], 48_000);
    assert!(
        report["object_events"].as_u64().unwrap() > 0,
        "the bus report lost its OAMD event count: {report}"
    );

    let wav = PathBuf::from(report["wav"].as_str().expect("bus WAV path"));
    assert_eq!(
        wav.file_name().map(|n| n.to_string_lossy().into_owned()),
        Some("excerpt.bridge.hoa7-bus.wav".to_string()),
        "the GUI's child contract names the bus exactly"
    );
    let (info, data_off) = abras_core::wav::read_info(&wav).expect("parse the bus WAV");
    assert!(info.float, "the bus must be float, not integer PCM");
    assert_eq!(info.bits, 32);
    assert_eq!(info.channels, 64, "order-7 is 64 channels, not a bed");
    assert_eq!(info.rate, 48_000);
    let samples = report["samples"].as_u64().expect("frame count");
    assert_eq!(info.frames(), samples, "the bus lost frames");
    assert_eq!(
        report["wav_bytes"].as_u64().unwrap(),
        samples * 64 * 4,
        "64 channels of f32 per frame: {report}"
    );

    // The samples are finite, untouched f32; a fragment of a real program is
    // not silent. (Direction/gain exactness is the crate's unit test; this leg
    // proves the file the GUI reads back.)
    let mut file = std::fs::File::open(&wav).unwrap();
    use std::io::Seek as _;
    file.seek(std::io::SeekFrom::Start(data_off)).unwrap();
    let mut raw = vec![0u8; info.data_len as usize];
    read_full(&mut file, &mut raw);
    let (words, _) = raw.as_chunks::<4>();
    let values: Vec<f32> = words.iter().map(|c| f32::from_le_bytes(*c)).collect();
    assert!(
        values.iter().all(|v| v.is_finite()),
        "the bus must contain finite f32 samples"
    );
    assert!(
        values.iter().any(|v| v.abs() > 1e-6),
        "a non-silent program produced an all-zero bus"
    );

    let sidecar_path = PathBuf::from(report["oamd"].as_str().expect("sidecar path"));
    assert_eq!(
        sidecar_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned()),
        Some("excerpt.bridge.hoa7-bus.oamd.json".to_string())
    );
    let sidecar: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&sidecar_path).unwrap()).unwrap();
    assert_eq!(sidecar["mode"], "hoa7-bus");
    assert_eq!(sidecar["hoa_channels"], 64);
    assert_eq!(sidecar["hoa_order"], 7);
    assert_eq!(
        sidecar["object_events"], report["object_events"],
        "the sidecar and the report must count the same OAMD events"
    );

    // Refusals are typed and name the flag: no silent fallback, no output.
    let flac = run_bus(&plugin, &excerpt, &dir.join("flac-out"), "flac", &[]);
    let flac_err = String::from_utf8_lossy(&flac.stderr);
    assert!(!flac.status.success(), "a non-WAV bus run must fail");
    assert!(
        flac_err.contains("32-bit float WAV") && flac_err.contains("-f wav"),
        "the non-WAV refusal lost its reason: {flac_err}"
    );
    // The hoa7-bus guard itself refuses a head model: the run is refused with
    // its own typed line, never silently ignored.
    let sofa = run_bus(
        &plugin,
        &excerpt,
        &dir.join("sofa-out"),
        "wav",
        &["--mode", "plus", "--sofa", "/nonexistent/head.sofa"],
    );
    let sofa_err = String::from_utf8_lossy(&sofa.stderr);
    assert!(!sofa.status.success(), "a head model must be refused");
    assert!(
        sofa_err.contains("pre-HRTF") && sofa_err.contains("head.sofa"),
        "the head-model refusal lost its reason: {sofa_err}"
    );

    assert_no_temp_files(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The 2.8 GB movie: a TrueHD 7.1 stream behind a FLAC sibling (0:a:0 is
/// truehd, 0:a:1 is flac). Slow; `--ignored` for the default suite.
#[test]
#[ignore = "decodes a 2.8 GB container; run with --ignored"]
fn matroska_mkv_demuxes_the_truehd_stream() {
    let plugin = bridge_dir();
    have_tools();
    let mkv = fixture("Matroska movie", "ABRAS_SPATIAL_MKV", DEFAULT_MKV);
    let dir = work_dir("mkv");
    let out = dir.join("out");
    let report = run_abras(&plugin, &mkv, &out);

    assert_eq!(report["demux"]["container"], "matroska");
    assert_eq!(report["demux"]["codec"], "truehd");
    assert!(
        report["frames"].as_u64().unwrap() > 10_000,
        "the movie's TrueHD stream must decode past the 0.755 s mis-parse: {report}"
    );
    // 24-bit interleaved PCM: three bytes per sample, exactly.
    assert_eq!(
        report["wav_bytes"].as_u64().unwrap(),
        report["samples"].as_u64().unwrap() * 3,
        "the WAV must carry every decoded sample: {report}"
    );
    let wav = PathBuf::from(report["wav"].as_str().expect("WAV path"));
    let (info, _) = abras_core::wav::read_info(&wav).expect("parse the decoded WAV");
    let seconds = info.frames() as f64 / info.rate as f64;
    assert!(
        seconds > 60.0,
        "expected a multi-minute program, got {seconds:.3} s"
    );
    assert_no_temp_files(&out);

    let _ = std::fs::remove_dir_all(&dir);
}

/// SIGINT mid-run: the bus sink's cooperative cancel stops the decode at the
/// next frame, the CLI exits as a cancelled batch (130), and neither the bus
/// WAV nor the sidecar survives — the ffmpeg extraction temp is removed too.
/// `ABRAS_SABOTAGE_SPATIAL_BUS_IGNORE_CANCEL=1` makes the crate ignore the sink's
/// cancel flag; the run then keeps going and leaves a partial WAV, so this
/// test must go red under it.
#[test]
#[ignore = "host fixtures: bridge plugin + TrueHD media; run with --ignored"]
fn hoa7_bus_cancel_mid_run_leaves_no_wav_or_sidecar() {
    let plugin = bridge_dir();
    have_tools();
    let mka = fixture("Matroska TrueHD", "ABRAS_SPATIAL_MKA", DEFAULT_MKA);
    let dir = work_dir("bus-cancel");
    let out_dir = dir.join("out");
    let mut child = Command::new(env!("CARGO_BIN_EXE_abras"))
        .args([
            "-f",
            "wav",
            "--bridge-render",
            "--bridge-mode",
            "hoa7-bus",
            "--bridge-path",
        ])
        .arg(&plugin)
        .arg("-o")
        .arg(&out_dir)
        .arg(&mka)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn the abras binary");

    let wav = out_dir.join("Hatchet.bridge.hoa7-bus.wav");
    let sidecar = out_dir.join("Hatchet.bridge.hoa7-bus.oamd.json");
    // The WAV exists (with its 56-byte header) once the first bus block is
    // written, after the ffmpeg extraction and the plugin handshake. Cancel
    // from there: the run is mid-render, nowhere near its end.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(180);
    let mut started = false;
    while std::time::Instant::now() < deadline {
        if wav.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            started = true;
            break;
        }
        if child.try_wait().expect("poll the child").is_some() {
            let output = child.wait_with_output().expect("reap the child");
            let _ = std::fs::remove_dir_all(&dir);
            panic!(
                "the bus run exited before a block was written, so it could not be \
                 cancelled\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    if !started {
        let _ = child.kill();
        let _ = child.wait();
        let _ = std::fs::remove_dir_all(&dir);
        panic!("the bus run wrote no block within 180 s; nothing to cancel");
    }

    let signal = Command::new("kill")
        .arg("-INT")
        .arg(child.id().to_string())
        .status()
        .expect("send SIGINT");
    assert!(signal.success(), "kill -INT failed");

    // Cooperative cancel: the next frame boundary ends the decode and the
    // cleanup runs. Bound the wait; on timeout the process is killed so the
    // file assertions below still describe what it left behind.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let mut timed_out = true;
    while std::time::Instant::now() < deadline {
        if child.try_wait().expect("poll the child").is_some() {
            timed_out = false;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if timed_out {
        let _ = child.kill();
    }
    let output = child.wait_with_output().expect("reap the child");
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let fail = |msg: String| -> ! {
        let _ = std::fs::remove_dir_all(&dir);
        panic!("{msg}");
    };

    // The cleanup contract first: a cancelled run owns no output. (Under the
    // sabotage the killed run leaves its partial WAV, which is the red leg.)
    if wav.exists() {
        fail(format!(
            "a cancelled bus run left its WAV behind: {}",
            wav.display()
        ));
    }
    if sidecar.exists() {
        fail(format!(
            "a cancelled bus run left its sidecar behind: {}",
            sidecar.display()
        ));
    }
    assert_no_temp_files(&out_dir);
    if timed_out {
        fail(format!(
            "the cancelled run did not exit within 30 s (killed)\nstdout: {stdout}\nstderr: {stderr}"
        ));
    }
    if output.status.code() != Some(130) {
        fail(format!(
            "a cancelled run must exit 130, got {:?}\nstdout: {stdout}\nstderr: {stderr}",
            output.status
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
