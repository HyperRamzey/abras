//! End-to-end `--bridge-render`: a real cdylib bridge (the mock fixture, which
//! declares Cartesian OAMD like the three installed plugins) decodes object
//! audio, the object panner writes the virtual studio bed and its OAMD
//! sidecar, and that bed is rendered through the ordinary `--mode plus` path
//! into a binaural WAV.
//!
//! The fixture is shared with the abras-bridge loader tests and built into the
//! same `target/bridge-fixtures` directory, so the two test targets reuse one
//! compile of abi_stable.
//!
//! Unix-only: the mock is a Linux `cdylib` (`libmock_bridge.so`) installed
//! under the `libharletty_*_bridge.so` name the loader discovers, and the
//! cancellation tests deliver SIGINT with `kill -INT`. Neither exists on
//! Windows, where the bridge plugin format has no install layout (see
//! `abras-bridge/tests/loader.rs`); gating the file keeps the Windows CI test
//! job green instead of failing on an absent Linux fixture.
#![cfg(unix)]

use std::ffi::OsString;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture_target() -> PathBuf {
    manifest_dir().join("../../target/bridge-fixtures")
}

/// Build the mock bridge cdylib and return its path.
fn mock_library() -> PathBuf {
    let manifest = manifest_dir().join("../abras-bridge/tests/fixtures/mock_bridge/Cargo.toml");
    let cargo = std::env::var_os("CARGO")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("cargo"));
    let status = Command::new(cargo)
        .arg("build")
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(fixture_target())
        .status()
        .expect("run cargo build for the mock bridge fixture");
    assert!(status.success(), "mock bridge fixture failed to build");
    let so = fixture_target().join("debug/libmock_bridge.so");
    assert!(so.is_file(), "mock cdylib missing at {}", so.display());
    so
}

/// ffmpeg (and its ffprobe sibling) is a hard requirement of every test in this
/// file: the bridge-render path decodes the input and encodes the bed through
/// it. Missing tools must fail the test, never skip it — a skipped integration
/// test is a false green.
fn require_tools() {
    let tools = abras_core::probe::Tools::discover();
    assert!(
        tools.is_usable(),
        "ffmpeg/ffprobe are required by the bridge-render integration tests but were \
         not found ({}); install ffmpeg and re-run",
        tools.describe()
    );
}

fn work_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "abras_bridge_render_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

fn plugin_dir(dir: &Path, so: &Path) -> PathBuf {
    let plugins = dir.join("plugins");
    std::fs::create_dir_all(&plugins).expect("create plugin dir");
    std::fs::copy(so, plugins.join("libharletty_dolby_bridge.so")).expect("install mock plugin");
    plugins
}

/// A tiny input file. The mock bridge claims every stream and returns canned
/// object audio, so the bytes only need to exist and look like audio to the
/// batch's extension scan.
fn input_file(dir: &Path) -> PathBuf {
    let src = dir.join("tone.eac3");
    std::fs::write(&src, vec![0u8; 4096]).expect("write input");
    src
}

fn run_abras(args: Vec<OsString>) -> Output {
    Command::new(env!("CARGO_BIN_EXE_abras"))
        .args(args)
        .output()
        .expect("run the abras binary")
}

fn parse_report(stdout: &str) -> serde_json::Value {
    stdout
        .lines()
        .find_map(|line| serde_json::from_str(line).ok())
        .unwrap_or_else(|| panic!("no JSON report in stdout: {stdout}"))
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

fn assert_non_silent_finite(path: &Path) -> abras_core::wav::WavInfo {
    let (info, samples) = read_f32_wav(path);
    assert_eq!(info.channels, 2, "the binaural render must be stereo");
    assert_eq!(info.rate, 48_000, "the bed's rate must survive the render");
    assert!(info.frames() > 0, "the binaural render has no frames");
    let peak = samples.iter().fold(0.0f32, |peak, sample| {
        assert!(
            sample.is_finite(),
            "non-finite sample in {}",
            path.display()
        );
        peak.max(sample.abs())
    });
    assert!(
        peak > 0.0,
        "the binaural render is silent: {}",
        path.display()
    );
    info
}

fn assert_no_staging_files(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let name = entry
            .expect("read dir entry")
            .file_name()
            .to_string_lossy()
            .into_owned();
        assert!(
            !name.starts_with(abras_core::pipeline::STAGING_PREFIX),
            "orphaned staging file {name} in {}",
            dir.display()
        );
    }
}

/// The render's staging sibling in `dir`, with its current size.
fn find_staging_file(dir: &Path) -> Option<(PathBuf, u64)> {
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(abras_core::pipeline::STAGING_PREFIX) {
            let len = entry.metadata().ok()?.len();
            return Some((entry.path(), len));
        }
    }
    None
}

/// Wait until `path` exists. The child is returned so the caller can signal
/// it; a child that exits or a deadline that passes panics with its output.
fn wait_until_exists(
    mut child: std::process::Child,
    path: &Path,
    what: &str,
    timeout: Duration,
) -> std::process::Child {
    let deadline = Instant::now() + timeout;
    while !path.is_file() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().expect("collect abras output");
            panic!(
                "{what} never appeared at {}\nstdout: {}\nstderr: {}",
                path.display(),
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        if let Some(status) = child.try_wait().expect("poll abras") {
            let output = child.wait_with_output().expect("collect abras output");
            panic!(
                "abras exited ({status}) before {what} appeared\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    child
}

/// Wait until the render's staging sibling grows. The encoder creates that file
/// when it spawns; only the DSP loop's per-block sends can grow it, so an
/// observed increase proves the loop is running and the destination has not
/// been published yet.
fn wait_for_staging_growth(
    mut child: std::process::Child,
    dir: &Path,
    timeout: Duration,
) -> std::process::Child {
    let deadline = Instant::now() + timeout;
    let mut previous: Option<u64> = None;
    loop {
        if let Some((_path, len)) = find_staging_file(dir) {
            if previous.is_some_and(|prev| len > prev) {
                return child;
            }
            previous = Some(len);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().expect("collect abras output");
            panic!(
                "the render's staging file never grew; the DSP loop did not start\nstdout: {}\n\
                 stderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        if let Some(status) = child.try_wait().expect("poll abras") {
            let output = child.wait_with_output().expect("collect abras output");
            panic!(
                "abras exited ({status}) before the DSP loop started\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Bounded wait for the child after a signal; a cancellation that deadlocks is
/// a bug, not a slow test.
fn wait_for_exit(
    mut child: std::process::Child,
    timeout: Duration,
) -> (std::process::ExitStatus, Output) {
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll abras") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().expect("collect abras output");
            panic!(
                "abras did not stop after SIGINT\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let output = child.wait_with_output().expect("collect abras output");
    (status, output)
}

/// The batch's cancellation contract: `Outcome::exit_code`'s 130, the
/// handler's notice, the summary line and the `cancelled.` note.
fn assert_batch_cancellation(status: std::process::ExitStatus, stdout: &str, stderr: &str) {
    assert_eq!(
        status.code(),
        Some(130),
        "a cancelled run must exit 130, got {status:?}\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stderr.contains("cancelling — finishing the current block, then cleaning up"),
        "the batch's cancellation notice is missing from stderr: {stderr}"
    );
    // One item, cancelled in flight: the batch counts that item as failed and
    // nothing as done (`batch.rs` maps `Error::Cancelled` to the failed
    // counter). A run that reported `1 ok` here finished the render instead of
    // cancelling it.
    assert!(
        stderr
            .lines()
            .any(|line| line.starts_with("0 ok, 1 failed, 0 skipped in ")),
        "the batch summary must count the cancelled render as one failed item: {stderr}"
    );
    assert!(
        stderr.contains("cancelled."),
        "the batch's `cancelled.` note is missing from stderr: {stderr}"
    );
}

#[test]
fn bridge_render_plus_writes_bed_sidecar_and_non_silent_binaural() {
    require_tools();
    let dir = work_dir("plus");
    let plugins = plugin_dir(&dir, &mock_library());
    let src = input_file(&dir);
    let out = dir.join("out");
    let output = run_abras(vec![
        "--bridge-render".into(),
        "--bridge-path".into(),
        plugins.into_os_string(),
        "--mode".into(),
        "plus".into(),
        "--format".into(),
        "wav".into(),
        "--depth".into(),
        "f32".into(),
        "--json".into(),
        src.clone().into_os_string(),
        "-o".into(),
        out.clone().into_os_string(),
    ]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "abras failed\nstdout: {stdout}\nstderr: {stderr}"
    );
    let report = parse_report(&stdout);

    // The bed and its sidecar are still written, with the exact 7.1.4 mask.
    let bed = PathBuf::from(report["wav"].as_str().expect("bed path"));
    let oamd = PathBuf::from(report["oamd"].as_str().expect("sidecar path"));
    assert!(bed.is_file(), "bed WAV missing: {}", bed.display());
    assert!(oamd.is_file(), "sidecar missing: {}", oamd.display());
    let (bed_info, _) = abras_core::wav::read_info(&bed).expect("parse bed WAV");
    assert_eq!(bed_info.channels, 12);
    assert_eq!(bed_info.mask, Some(0x2D63F), "the bed must declare 7.1.4");
    assert_eq!(
        bed_info.frames(),
        report["samples"].as_u64().unwrap(),
        "the bed must carry every decoded sample"
    );
    let sidecar: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&oamd).unwrap()).unwrap();
    assert_eq!(sidecar["layout"], "7.1.4");
    assert_eq!(sidecar["objects"], 1);

    // The binaural output came from the ordinary render path, at the bed's
    // rate and the renderer's own frame count.
    let binaural = PathBuf::from(report["binaural"].as_str().expect("binaural path"));
    assert!(
        binaural.is_file(),
        "binaural WAV missing: {}",
        binaural.display()
    );
    assert_eq!(binaural, out.join("tone.wav"));
    let info = assert_non_silent_finite(&binaural);
    assert_eq!(
        info.frames(),
        report["render"]["frames"].as_u64().unwrap(),
        "the file must hold exactly the frames the renderer counted"
    );
    assert_no_staging_files(&out);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bridge_render_916_bed_renders_through_the_versioned_order() {
    require_tools();
    let dir = work_dir("916");
    let plugins = plugin_dir(&dir, &mock_library());
    let src = input_file(&dir);
    let out = dir.join("out");
    let output = run_abras(vec![
        "--bridge-render".into(),
        "--bridge-path".into(),
        plugins.into_os_string(),
        "--bridge-layout".into(),
        "9.1.6".into(),
        "--mode".into(),
        "plus".into(),
        "--format".into(),
        "wav".into(),
        "--depth".into(),
        "f32".into(),
        "--json".into(),
        src.into_os_string(),
        "-o".into(),
        out.clone().into_os_string(),
    ]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "abras failed\nstdout: {stdout}\nstderr: {stderr}"
    );
    let report = parse_report(&stdout);
    let bed = PathBuf::from(report["wav"].as_str().expect("bed path"));
    let (bed_info, _) = abras_core::wav::read_info(&bed).expect("parse bed WAV");
    assert_eq!(bed_info.channels, 16);
    // A WAV `dwChannelMask` names a set *and an order*: readers emit planes in
    // ascending bit order. The exact bed is written in the orender yaml order,
    // so a mask of 0x3ed63f would relabel FWL/FWR as BL/BR, SL/SR as TFL/TFR,
    // … The header must therefore carry 0 ("unspecified"); the order travels
    // on the versioned OrderV2 and the report's speaker list. `read_info`
    // reports that zero field as `Some(0)` for a 16-channel file: the field is
    // present, and the reader never substitutes a count-based guess.
    assert_eq!(
        bed_info.mask,
        Some(0),
        "the exact BS.2051 bed must not declare a dwChannelMask its stream order contradicts"
    );
    // The set itself is unchanged, and it is still reported.
    assert_eq!(
        report["mask"].as_str(),
        Some("0x3ed63f"),
        "the report must keep the exact BS.2051 set (4118079), not the WFX mask"
    );
    assert_eq!(report["layout"].as_str(), Some("9.1.6"));

    // The exact orender set is not the WFX set: its front-wide pair is
    // FWL/FWR (ffmpeg names those WL/WR) and its top sides are TSL/TSR. The
    // full yaml order appearing in the report is what proves the versioned
    // OrderV2 reached the renderer rather than the bed's WAV mask.
    let order = report["render"]["order_speakers"]
        .as_array()
        .expect("render order");
    let names: Vec<&str> = order.iter().filter_map(|v| v.as_str()).collect();
    let exact = [
        "Fl", "Fr", "Fc", "Lfe", "Fwl", "Fwr", "Sl", "Sr", "Bl", "Br", "Tfl", "Tfr", "Tsl", "Tsr",
        "Tbl", "Tbr",
    ];
    assert_eq!(
        names, exact,
        "the exact 9.1.6 order did not reach the renderer"
    );

    let binaural = PathBuf::from(report["binaural"].as_str().expect("binaural path"));
    assert_non_silent_finite(&binaural);
    assert_no_staging_files(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bridge_render_refuses_to_overwrite_its_own_input() {
    require_tools();
    let dir = work_dir("overwrite");
    let plugins = plugin_dir(&dir, &mock_library());
    // Without -o a .wav input with --format wav asks for the render to land on
    // the source itself. The bed would be written first and the render would
    // then destroy the stream it was decoded from.
    let src = dir.join("tone.wav");
    let original = vec![0u8; 4096];
    std::fs::write(&src, &original).expect("write input");
    let output = run_abras(vec![
        "--bridge-render".into(),
        "--bridge-path".into(),
        plugins.into_os_string(),
        "--mode".into(),
        "plus".into(),
        "--format".into(),
        "wav".into(),
        // --force removes the renderer's own "output already exists" shield,
        // so only the CLI's collision guard can still protect the source.
        "--force".into(),
        src.clone().into_os_string(),
    ]);
    assert!(!output.status.success(), "the overwrite was allowed");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("overwrite the input"),
        "the refusal must name the collision, got: {stderr}"
    );
    assert_eq!(
        std::fs::read(&src).expect("read input back"),
        original,
        "the source file was modified"
    );
    assert!(
        !dir.join("tone.bridge.714.wav").exists(),
        "bed written before the collision was refused"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Ctrl-C during `--bridge-render` must stop the render cooperatively, remove
/// the bed and sidecar, and end exactly the way a cancelled batch ends: the
/// batch summary line, `cancelled.`, and exit code 130.
///
/// The mock holds every `push_packet` open for `ABRAS_TEST_MOCK_RENDER_MS`, so
/// after the first frame reaches the bed on disk the decode still has a
/// second and a half to run; the signal is delivered inside that window, the
/// token is already set when the render path starts, and `render_file` stops
/// at its first block exactly as it would mid-render.
#[test]
fn bridge_render_sigint_cancels_like_the_batch_and_leaves_nothing() {
    require_tools();
    let dir = work_dir("cancel");
    let plugins = plugin_dir(&dir, &mock_library());
    let src = input_file(&dir);
    let out = dir.join("out");
    let bed = out.join("tone.bridge.714.wav");
    let sidecar = out.join("tone.bridge.714.oamd.json");
    let binaural = out.join("tone.wav");

    let args: Vec<OsString> = vec![
        "--bridge-render".into(),
        "--bridge-path".into(),
        plugins.into_os_string(),
        "--mode".into(),
        "plus".into(),
        "--format".into(),
        "wav".into(),
        "--depth".into(),
        "f32".into(),
        src.into_os_string(),
        "-o".into(),
        out.clone().into_os_string(),
    ];
    let child = Command::new(env!("CARGO_BIN_EXE_abras"))
        .args(args)
        .env("ABRAS_TEST_MOCK_RENDER_MS", "1500")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn abras");

    // Wait until the first decoded frame has reached the bed on disk. The
    // flush push that follows is still holding the mock open, which is the
    // window the SIGINT is delivered in.
    let child = wait_until_exists(child, &bed, "the bed", Duration::from_secs(30));

    let signal = Command::new("kill")
        .arg("-INT")
        .arg(child.id().to_string())
        .status()
        .expect("run kill -INT");
    assert!(signal.success(), "kill -INT {} failed", child.id());

    let (status, output) = wait_for_exit(child, Duration::from_secs(60));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_batch_cancellation(status, &stdout, &stderr);

    // A cancelled render leaves nothing behind: no binaural destination, no
    // bed, no sidecar, no staging sibling in either directory.
    assert!(!binaural.exists(), "binaural output survived cancellation");
    assert!(!bed.exists(), "bed survived cancellation");
    assert!(!sidecar.exists(), "sidecar survived cancellation");
    assert_no_staging_files(&out);
    assert_no_staging_files(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Ctrl-C while the DSP loop itself is running, not during a decode pause.
///
/// The mock is asked for 120000 samples per push — two pushes make a 5-second
/// bed — so the ordinary `--mode plus` render has seconds of real work. The
/// sidecar appears immediately before `render_file` is called; the render's
/// staging sibling then grows, and only a block the DSP loop shipped through
/// `enc_tx` can grow it. The signal is sent after that growth and before the
/// destination exists, so the token is consumed by a block sequence that is
/// already running.
#[test]
fn bridge_render_sigint_stops_the_dsp_loop_mid_render() {
    require_tools();
    let dir = work_dir("mid-dsp");
    let plugins = plugin_dir(&dir, &mock_library());
    let src = input_file(&dir);
    let out = dir.join("out");
    let bed = out.join("tone.bridge.714.wav");
    let sidecar = out.join("tone.bridge.714.oamd.json");
    let binaural = out.join("tone.wav");

    let args: Vec<OsString> = vec![
        "--bridge-render".into(),
        "--bridge-path".into(),
        plugins.into_os_string(),
        "--mode".into(),
        "plus".into(),
        "--format".into(),
        "wav".into(),
        "--depth".into(),
        "f32".into(),
        src.into_os_string(),
        "-o".into(),
        out.clone().into_os_string(),
    ];
    let child = Command::new(env!("CARGO_BIN_EXE_abras"))
        .args(args)
        // No ABRAS_TEST_MOCK_RENDER_MS: the window comes from the render's own
        // length, so the signal cannot land in a mock sleep.
        .env("ABRAS_TEST_MOCK_FRAME_SAMPLES", "120000")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn abras");

    // Decode is done and the render path is entered: the sidecar is written
    // immediately before `render_bed` calls `pipeline::render_file`.
    let child = wait_until_exists(child, &sidecar, "the sidecar", Duration::from_secs(120));
    // The staging sibling growing is the in-loop marker: the encoder writes
    // its header at spawn, so only the DSP loop's block sends can move the
    // size, and the destination is still absent.
    let child = wait_for_staging_growth(child, &out, Duration::from_secs(120));
    assert!(
        !binaural.exists(),
        "the binaural destination existed before the signal; the render had already finished"
    );

    let signal = Command::new("kill")
        .arg("-INT")
        .arg(child.id().to_string())
        .status()
        .expect("run kill -INT");
    assert!(signal.success(), "kill -INT {} failed", child.id());

    let (status, output) = wait_for_exit(child, Duration::from_secs(120));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_batch_cancellation(status, &stdout, &stderr);

    // Stopped mid-render: the staged output never took the binaural name, and
    // the bed and sidecar the render was consuming are gone with it.
    assert!(!binaural.exists(), "binaural output survived cancellation");
    assert!(!bed.exists(), "bed survived cancellation");
    assert!(!sidecar.exists(), "sidecar survived cancellation");
    assert_no_staging_files(&out);
    assert_no_staging_files(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// O2 end-to-end byte equality: the default fused f64 → i24 packer and the
/// env-restored pre-fix `bed_pcm24` → `pcm24` two-stage path must write
/// byte-identical beds for the same mock stream. `ABRAS_SABOTAGE_PCM_INTERMEDIATE`
/// is consumed by the child process, so the two renders cannot contaminate
/// each other.
#[test]
fn bridge_render_bed_bytes_match_the_pre_fix_two_stage_packing() {
    require_tools();
    let render = |tag: &str, sabotage: bool| -> (PathBuf, PathBuf) {
        let dir = work_dir(tag);
        let plugins = plugin_dir(&dir, &mock_library());
        let src = input_file(&dir);
        let out = dir.join("out");
        let mut command = Command::new(env!("CARGO_BIN_EXE_abras"));
        command
            .arg("--bridge-render")
            .arg("--bridge-path")
            .arg(&plugins)
            .arg("--mode")
            .arg("plus")
            .arg("--format")
            .arg("wav")
            .arg("--depth")
            .arg("f32")
            .arg("--json")
            .arg(&src)
            .arg("-o")
            .arg(&out);
        if sabotage {
            command.env("ABRAS_SABOTAGE_PCM_INTERMEDIATE", "1");
        }
        let output = command.output().expect("run abras");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "abras failed\nstdout: {stdout}\nstderr: {stderr}"
        );
        let report = parse_report(&stdout);
        let bed = PathBuf::from(report["wav"].as_str().expect("bed path"));
        assert!(bed.is_file(), "bed WAV missing: {}", bed.display());
        (dir, bed)
    };

    let (fused_dir, fused_bed) = render("bytes-fused", false);
    let (two_stage_dir, two_stage_bed) = render("bytes-two-stage", true);
    let fused = std::fs::read(&fused_bed).expect("read fused bed");
    let two_stage = std::fs::read(&two_stage_bed).expect("read two-stage bed");
    println!(
        "bridge bed byte equality: {} bytes fused vs {} bytes two-stage",
        fused.len(),
        two_stage.len()
    );
    assert_eq!(
        fused.len(),
        two_stage.len(),
        "the fused and two-stage beds differ in length"
    );
    assert_eq!(
        fused, two_stage,
        "the fused packer changed bed WAV bytes end to end"
    );
    let _ = std::fs::remove_dir_all(&fused_dir);
    let _ = std::fs::remove_dir_all(&two_stage_dir);
}

/// The bridge front-end receives a container it cannot parse itself. `abras
/// --bridge-decode <mp4> --stream 1` must demux audio-relative stream 1 with
/// ffmpeg before the bridge sees it; the shared `decode_file` seam is also
/// what `--bridge-mode hoa7-bus` uses. The mock claims every stream, so
/// success alone would not prove the seam: the `demux` report must name
/// `0:a:1`, its E-AC-3 codec, and the extracted bytes, and no temp elementary
/// stream may survive the call.
///
/// The order-7 bus itself cannot be driven by the mock here: the mock's
/// canned object 7 carries an OAMD size, which the bus refuses by design. The
/// bus path is proven against the real media and the installed Dolby plugin.
///
/// Sabotage: `ABRAS_SABOTAGE_SPATIAL_NO_CONTAINER_EXTRACT=1` restores the
/// pre-fix pass-through; `demux` becomes null and this test must go red.
#[test]
fn bridge_decode_extracts_the_selected_stream_from_an_mp4_container() {
    require_tools();
    let dir = work_dir("mp4-demux");
    let plugins = plugin_dir(&dir, &mock_library());
    let tools = abras_core::probe::Tools::discover();

    // Two audio streams in one MP4: 0 = AAC, 1 = E-AC-3. Selecting 1 proves
    // both the container demux and the `--stream` plumbing; a run that fell
    // back to stream 0 would report `aac`.
    let mp4 = dir.join("two-streams.mp4");
    let status = Command::new(&tools.ffmpeg)
        .args([
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=0.5",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a:0",
            "aac",
            "-c:a:1",
            "eac3",
            "-f",
            "mp4",
        ])
        .arg(&mp4)
        .status()
        .expect("run ffmpeg to build the MP4 fixture");
    assert!(
        status.success(),
        "ffmpeg could not build the two-stream E-AC-3 MP4 fixture"
    );

    let out = dir.join("out");
    let output = run_abras(vec![
        "--bridge-decode".into(),
        "--json".into(),
        "--bridge-path".into(),
        plugins.clone().into_os_string(),
        "-o".into(),
        out.clone().into_os_string(),
        mp4.clone().into_os_string(),
        "--stream".into(),
        "1".into(),
    ]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "abras --bridge-decode failed on an MP4 container\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        !stderr.contains("decoded no frames"),
        "the MP4 bytes reached the plugin instead of an extracted stream: {stderr}"
    );
    let report = parse_report(&stdout);

    assert_eq!(
        report["demux"]["container"], "mp4",
        "the demux report lost the container: {report}"
    );
    assert_eq!(
        report["demux"]["stream"], "0:a:1",
        "--stream 1 must extract audio-relative stream 1: {report}"
    );
    assert_eq!(
        report["demux"]["codec"], "eac3",
        "the extracted stream must keep its E-AC-3 codec, not fall back to stream 0: {report}"
    );
    assert!(
        report["demux"]["elementary_bytes"].as_u64().unwrap() > 0,
        "the extraction wrote no bytes: {report}"
    );
    assert!(
        report["frames"].as_u64().unwrap() > 0,
        "the bridge decoded no frames from the extracted stream: {report}"
    );
    let wav = PathBuf::from(report["wav"].as_str().expect("decoded WAV path"));
    assert!(wav.is_file(), "decoded WAV missing: {}", wav.display());

    // The temp elementary stream is deleted on the success path too.
    if let Ok(entries) = std::fs::read_dir(&out) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".abras-spatial-"),
                "a demux temp file survived the run: {}",
                entry.path().display()
            );
        }
    }

    // An out-of-range selection is a typed refusal naming the stream, never a
    // silent fallback to stream 0.
    let bad = run_abras(vec![
        "--bridge-decode".into(),
        "--json".into(),
        "--bridge-path".into(),
        plugins.into_os_string(),
        "-o".into(),
        out.into_os_string(),
        mp4.into_os_string(),
        "--stream".into(),
        "5".into(),
    ]);
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(!bad.status.success(), "an absent stream must fail");
    assert!(
        bad_err.contains("has no audio stream 0:a:5")
            && bad_err.contains("audio streams: aac, eac3"),
        "the out-of-range refusal lost its reason: {bad_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
