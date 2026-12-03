//! Order-7 ambisonic-input parity: the pipeline's bus decode against the
//! bridge plugin's own direct binaural render.
//!
//! Path A is `abras --bridge-render --bridge-mode hoa7`, which calls
//! `abras_spatial::render_hoa7_binaural`: the OAMD objects are encoded to order-7 and
//! decoded straight to L/R with the Snowman MagLS decoder. Path B is
//! `abras --bridge-render --bridge-mode hoa7-bus` (the same player writes the
//! 64-channel ACN/N3D f32 bus) followed by `abras --input-ambisonic`, which decodes
//! that bus with the same decoder. The two must sound the same.
//!
//! The only permitted differences are Path A's 24-bit output quantizer and float
//! accumulation order (Path A sums per-object spectra, Path B sums the channel
//! spectra). Measured on the 3 s Hatchet excerpt: max |B−A| = 1.074e-7 and a
//! least-squares gain of 1.000000000 over the 98.8% of samples Path A did not
//! clamp. Where Path A reaches full scale it saturates its 24-bit WAV at ±1.0
//! while Path B (f64, limiter off) keeps the true peak (1.709 on this excerpt);
//! those samples carry the clamp, not the decode, so they are counted and
//! excluded explicitly — the test also requires the unclipped majority to be at
//! least 95% so an all-clamping file cannot pass vacuously.
//!
//! Host fixtures follow `spatial_container.rs`: the media and the bridge plugin
//! are not repo files. The default media path is repo-relative; a missing
//! fixture or plugin is a hard failure, never a skip. The test is `#[ignore]`d:
//! run it with `--ignored`, setting `ABRAS_SPATIAL_MKA` /
//! `ABRAS_SPATIAL_BRIDGE_DIR` when the files live outside the tree.
//!
//! Sabotage: `ABRAS_SABOTAGE_AMBISONIC_PARITY=1` (or `true`) adds 1e-6 to every
//! decoded sample, which must turn the max-diff assertion red.

use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_MKA: &str = "Hatchet.mka";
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
        "abras_ambisonic_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables the leg. `0`, `false`, empty, or any other value is disabled.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

fn sabotage() -> bool {
    sabotage_flag_enabled(
        std::env::var("ABRAS_SABOTAGE_AMBISONIC_PARITY")
            .ok()
            .as_deref(),
    )
}

/// Run a `abras` invocation and return the last JSON line it printed.
fn run_json(command: &mut Command, what: &str) -> serde_json::Value {
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("run {what}: {e}"));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{what} failed\nstdout: {stdout}\nstderr: {stderr}"
    );
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str(line.trim()).ok())
        .next_back()
        .unwrap_or_else(|| panic!("no JSON report from {what}: {stdout}"))
}

/// Decode a WAV to interleaved little-endian f64 through ffmpeg. Path A's file is
/// 24-bit integer, so this is also where its quantizer enters the comparison.
fn decode_to_f64(tools: &abras_core::probe::Tools, wav: &Path, raw: &Path) {
    let status = Command::new(&tools.ffmpeg)
        .args(["-nostdin", "-hide_banner", "-v", "error", "-y", "-i"])
        .arg(wav)
        .args(["-f", "f64le"])
        .arg(raw)
        .status()
        .expect("run ffmpeg to widen the WAV");
    assert!(
        status.success(),
        "ffmpeg could not decode {}",
        wav.display()
    );
}

fn read_f64(raw: &Path) -> Vec<f64> {
    let bytes = std::fs::read(raw).unwrap_or_else(|e| panic!("read {}: {e}", raw.display()));
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

/// Path A and Path B must agree to Path A's 24-bit output, not merely "closely":
/// equal length, unity gain, and max |B−A| within 2e-7 on every sample Path A did
/// not clamp at full scale.
#[test]
#[ignore = "host fixtures: bridge plugin + TrueHD media; run with --ignored"]
fn bus_decode_matches_the_spatial_binaural_render() {
    let plugin = bridge_dir();
    let tools = have_tools();
    let mka = fixture("Matroska TrueHD", "ABRAS_SPATIAL_MKA", DEFAULT_MKA);
    let dir = work_dir("parity");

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

    // Path A: the player's direct object -> binaural render.
    let ref_out = dir.join("ref");
    let ref_report = run_json(
        Command::new(env!("CARGO_BIN_EXE_abras"))
            .args([
                "-f",
                "wav",
                "--bridge-render",
                "--bridge-mode",
                "hoa7",
                "--json",
                "--bridge-path",
            ])
            .arg(&plugin)
            .arg("-o")
            .arg(&ref_out)
            .arg(&excerpt),
        "hoa7 reference render",
    );
    let ref_wav = PathBuf::from(
        ref_report["wav"]
            .as_str()
            .expect("the hoa7 report names its WAV"),
    );

    // The same player's pre-HRTF bus, which Path B decodes.
    let bus_out = dir.join("bus");
    let bus_report = run_json(
        Command::new(env!("CARGO_BIN_EXE_abras"))
            .args([
                "-f",
                "wav",
                "--bridge-render",
                "--bridge-mode",
                "hoa7-bus",
                "--json",
                "--bridge-path",
            ])
            .arg(&plugin)
            .arg("-o")
            .arg(&bus_out)
            .arg(&excerpt),
        "hoa7-bus render",
    );
    let bus_wav = PathBuf::from(
        bus_report["wav"]
            .as_str()
            .expect("the hoa7-bus report names its WAV"),
    );
    let rate = bus_report["sample_rate"]
        .as_u64()
        .expect("the bus report names its rate") as u32;
    let source_frames = bus_report["samples"]
        .as_u64()
        .expect("the bus report counts its frames");

    // Path B: the pipeline decodes the bus with the selected (default Snowman)
    // head and no limiter, so the comparison sees the decoder itself.
    let dec_out = dir.join("dec");
    let decode = Command::new(env!("CARGO_BIN_EXE_abras"))
        .args([
            "-f",
            "wav",
            "--depth",
            "f64",
            "--no-limit",
            "--input-ambisonic",
            "-o",
        ])
        .arg(&dec_out)
        .arg(&bus_wav)
        .output()
        .expect("run the ambisonic bus decode");
    let stdout = String::from_utf8_lossy(&decode.stdout);
    let stderr = String::from_utf8_lossy(&decode.stderr);
    assert!(
        decode.status.success(),
        "the ambisonic bus decode failed\nstdout: {stdout}\nstderr: {stderr}"
    );
    let dec_wav = dec_out.join(bus_wav.file_name().expect("the bus WAV has a file name"));
    assert!(
        dec_wav.is_file(),
        "the decode did not write {}; output dir: {:?}",
        dec_wav.display(),
        std::fs::read_dir(&dec_out).map(|d| d
            .filter_map(Result::ok)
            .map(|e| e.file_name())
            .collect::<Vec<_>>())
    );

    let ref_raw = dir.join("ref.f64le");
    let dec_raw = dir.join("dec.f64le");
    decode_to_f64(&tools, &ref_wav, &ref_raw);
    decode_to_f64(&tools, &dec_wav, &dec_raw);
    let reference = read_f64(&ref_raw);
    let mut decoded = read_f64(&dec_raw);

    // Both paths carry the same decoder latency: the STFT OLA plus the bulk
    // delay the production MagLS decoder bakes into the hoa7 table.
    let bins = abras_core::upmix::HoaBinauralRenderer::bin_frequencies(rate).len();
    let decoder_latency = abras_core::magls::applied_time_shift(
        bins,
        &abras_core::magls::MagLsConfig::production(0.35),
    );
    let latency = (abras_core::upmix::HoaBinauralRenderer::n_fft(rate)
        - abras_core::upmix::HoaBinauralRenderer::hop(rate)
        + decoder_latency) as u64;
    assert_eq!(
        reference.len() as u64 / 2,
        source_frames + latency,
        "the reference length is not source + latency"
    );
    assert_eq!(
        decoded.len() as u64 / 2,
        source_frames + latency,
        "the bus decode length is not source + latency"
    );
    assert_eq!(
        reference.len(),
        decoded.len(),
        "reference and decode lengths differ"
    );

    if sabotage() {
        // Every differencing path below must see this: 1e-6 is five times the
        // 2e-7 tolerance, and much larger than the 24-bit quantizer floor.
        for v in &mut decoded {
            *v += 1e-6;
        }
    }

    // Path A writes 24-bit PCM, which saturates at ±1.0; Path B is unclipped f64.
    // Samples Path A clamped carry the clamp in the difference, so they are
    // counted and excluded rather than averaged into the decode comparison.
    let mut clamped = 0usize;
    let mut max_diff = 0.0_f64;
    let mut decode_peak = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut energy = 0.0_f64;
    for (&a, &b) in reference.iter().zip(decoded.iter()) {
        decode_peak = decode_peak.max(b.abs());
        if a.abs() >= 0.9999 {
            clamped += 1;
            continue;
        }
        max_diff = max_diff.max((b - a).abs());
        dot += a * b;
        energy += b * b;
    }
    let unclipped = reference.len() - clamped;
    assert!(
        unclipped * 100 >= reference.len() * 95,
        "only {unclipped} of {} samples are unclipped; the clamp exclusion would \
         make the comparison vacuous",
        reference.len()
    );
    // Unity gain: the least-squares scale taking the decode onto the reference.
    let gain = dot / energy;
    assert!(
        (gain - 1.0).abs() <= 1e-6,
        "the bus decode is not unity-gain against the reference: {gain:.9}"
    );
    assert!(
        max_diff <= 2e-7,
        "the bus decode differs from render_hoa7_binaural by {max_diff:.3e} \
         (unclipped {unclipped} samples, {clamped} reference-clamped, decode \
         peak {decode_peak:.3}); the 24-bit reference tolerates 2e-7"
    );
    eprintln!(
        "ambisonic parity: {} samples, {unclipped} unclipped, {clamped} ref-clamped, \
         max |B-A| {max_diff:.3e}, gain {gain:.9}, decode peak {decode_peak:.3}",
        reference.len()
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the parity check. Pure
/// predicate, so this never mutates the shared process environment.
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
}
