//! In-tree evidence for the `--downstream-eq <TARGET>` CLI action: a measured
//! SOFA set in, `<stem>.downstream-<target>.sofa` plus its
//! `<stem>.downstream-<target>.json` sidecar out, with the ±3.5 dB KB5000
//! bridge clamp measured in the sidecar and enforced by the action.
//!
//! The action is a `src/main.rs` bin path, so the public seam is the built
//! `abras` binary itself (`CARGO_BIN_EXE_abras`); the fixtures are synthetic
//! SOFA sets built here, never files from the tree.
//!
//! Sabotage leg (must turn this file red):
//!   `ABRAS_SABOTAGE_DTF_NO_CLAMP=1` removes the regularizer clamp in core, so
//!   the action's own ±3.5 dB guard refuses the run and writes no files.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use abras_core::pcm::Sha256;
use abras_core::sofa::{
    PositionMetadata, SimpleFreeFieldHrir, SofaMetadata, diffuse_field_umin_db, read_sofa_file,
    write_sofa_file,
};
use serde_json::Value;

const RATE_HZ: f64 = 48_000.0;
/// Bins for a 64-tap HRIR: `dtf_fft_len(64) / 2 + 1`.
const BINS: u64 = 33;

/// A single-direction impulse of this gain has a flat diffuse field of +10 dB.
fn gain_10db() -> f64 {
    10.0_f64.powf(10.0 / 20.0)
}

/// A one-direction, one-receiver `SimpleFreeFieldHRIR` whose diffuse field is a
/// constant `20 log10(gain)` dB at every bin.
fn impulse_sofa(gain: f64) -> SimpleFreeFieldHrir {
    let n = 64usize;
    let mut ir = vec![0.0_f64; n];
    ir[0] = gain;
    SimpleFreeFieldHrir {
        metadata: SofaMetadata::default(),
        m: 1,
        r: 1,
        n,
        sampling_rate_hz: RATE_HZ,
        ir,
        delay_samples: vec![0.0; 1],
        source_position: vec![[0.0, 0.0, 1.0]],
        receiver_position: vec![[0.0, 0.0, 0.0]],
        listener_position: vec![[0.0, 0.0, 0.0]],
        listener_view: vec![[1.0, 0.0, 0.0]],
        listener_up: vec![[0.0, 0.0, 1.0]],
        source_view: None,
        source_up: None,
        emitter_position: None,
        position_metadata: PositionMetadata::default(),
        normalization: None,
    }
}

/// A scratch directory removed on drop; each test gets its own.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("abras-downstream-eq-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create the scratch directory");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Run the built `abras` binary, optionally with extra environment switches.
fn run(args: &[OsString], env: &[(&str, &str)]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_abras"));
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    command.output().expect("spawn the abras binary")
}

fn os(value: &str) -> OsString {
    OsString::from(value)
}

fn str_arg(value: &Path) -> OsString {
    value.as_os_str().to_os_string()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn json_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).expect("a JSON document")
}

fn sha256_hex(path: &Path) -> String {
    let bytes = std::fs::read(path).expect("read the hashed file");
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    hasher.finish_hex()
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path)
        .unwrap_or_else(|e| panic!("{} is missing: {e}", path.display()))
        .len()
}

fn assert_close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() < 1e-6,
        "{what}: got {got:.9}, want {want:.9}"
    );
}

/// One fixture, two targets: `flat` asks the bridge for +10 dB and must clamp
/// every bin to +3.5 dB, while `kb5000-7` with an operator baseline at the
/// fixture's own diffuse-field level asks for 0 dB and must clamp nothing. The
/// sidecar records both measurements, and the written set carries the applied
/// (clamped) diffuse field, not the requested one.
#[test]
fn downstream_eq_target_that_clamps_vs_one_that_does_not() {
    let dir = TempDir::new("clamp");
    let head = dir.path.join("head.sofa");
    write_sofa_file(&head, &impulse_sofa(gain_10db())).expect("write the synthetic head");

    // Target 1: `flat` = 0 dB, so the +10 dB fixture requests +10 dB -> clamp.
    let flat = run(
        &[
            os("--downstream-eq"),
            os("flat"),
            os("--sofa"),
            str_arg(&head),
            os("--json"),
        ],
        &[],
    );
    assert!(
        flat.status.success(),
        "the flat bridge run failed: {}",
        stderr_of(&flat)
    );
    let flat_print = json_of(&flat.stdout);
    assert_eq!(flat_print["target"], "flat");
    assert_close(
        flat_print["clamp_db"].as_f64().expect("clamp_db"),
        3.5,
        "flat clamp_db",
    );
    assert_close(
        flat_print["max_abs_requested_db"]
            .as_f64()
            .expect("requested"),
        10.0,
        "flat requested",
    );
    assert_close(
        flat_print["max_abs_applied_db"].as_f64().expect("applied"),
        3.5,
        "flat applied",
    );
    assert_eq!(flat_print["bins"].as_u64(), Some(BINS));
    assert_eq!(flat_print["receivers"].as_u64(), Some(1));
    assert_eq!(flat_print["directions"].as_u64(), Some(1));
    assert!(
        flat_print["clamped_entries"].as_u64().expect("clamped") > 0,
        "the +10 dB request must clamp on the flat target: {flat_print}"
    );

    let flat_sofa = dir.path.join("head.downstream-flat.sofa");
    let flat_sidecar = dir.path.join("head.downstream-flat.json");
    assert_eq!(
        flat_print["downstream_sofa"].as_str(),
        Some(flat_sofa.to_str().expect("utf-8 path"))
    );
    assert_eq!(
        flat_print["downstream_sidecar"].as_str(),
        Some(flat_sidecar.to_str().expect("utf-8 path"))
    );

    let sidecar = json_of(&std::fs::read(&flat_sidecar).expect("read the flat sidecar"));
    assert_eq!(sidecar["schema"], "abras-downstream-eq/1");
    assert_eq!(
        sidecar["input"]["sha256"].as_str(),
        Some(sha256_hex(&head).as_str()),
        "the sidecar must hash the input set it read"
    );
    assert_eq!(
        sidecar["output"]["sha256"].as_str(),
        Some(sha256_hex(&flat_sofa).as_str()),
        "the sidecar must hash the SOFA it wrote"
    );
    assert_eq!(sidecar["target"]["preset"], "flat");
    assert_eq!(sidecar["target"]["baseline"]["source"], "embedded");
    assert_close(
        sidecar["bridge"]["max_abs_applied_db"]
            .as_f64()
            .expect("applied"),
        3.5,
        "flat sidecar applied",
    );
    assert!(
        sidecar["bridge"]["clamped_entries"]
            .as_u64()
            .expect("clamped")
            > 0,
        "the flat sidecar lost the clamp count: {sidecar}"
    );
    let knots = sidecar["target"]["knots"].as_array().expect("knots");
    assert!(!knots.is_empty(), "the sidecar must record the knots");
    for knot in knots {
        assert_close(
            knot[1].as_f64().expect("knot level"),
            0.0,
            "flat knot level",
        );
    }

    // The written set carries the applied diffuse field: +3.5 dB, not +10 dB.
    let bridged = read_sofa_file(&flat_sofa).expect("read the bridged set");
    let df = diffuse_field_umin_db(&bridged).expect("diffuse field of the bridged set");
    for (receiver, row) in df.df_db.iter().enumerate() {
        for (bin, &db) in row.iter().enumerate() {
            assert_close(db, 3.5, &format!("bridged receiver {receiver} bin {bin}"));
        }
    }
    assert_close(
        bridged.ir[0],
        10.0_f64.powf(3.5 / 20.0),
        "bridged impulse gain",
    );
    let flat_sofa_bytes = file_len(&flat_sofa);
    let flat_sidecar_bytes = file_len(&flat_sidecar);
    let clamped = sidecar["bridge"]["clamped_entries"]
        .as_u64()
        .expect("clamped entries");
    eprintln!(
        "downstream-eq flat: clamped {clamped} entries, sofa {flat_sofa_bytes} B, sidecar \
         {flat_sidecar_bytes} B"
    );

    // Target 2: `kb5000-7` with an operator baseline at +10 dB matches the
    // fixture, so the requested correction is 0 dB and nothing clamps.
    let baseline = dir.path.join("df10.csv");
    std::fs::write(&baseline, "20,10\n20000,10\n").expect("write the operator baseline");
    let quiet = run(
        &[
            os("--downstream-eq"),
            os("kb5000-7"),
            os("--target-base"),
            str_arg(&baseline),
            os("--sofa"),
            str_arg(&head),
            os("--json"),
        ],
        &[],
    );
    assert!(
        quiet.status.success(),
        "the kb5000-7 bridge run failed: {}",
        stderr_of(&quiet)
    );
    let quiet_print = json_of(&quiet.stdout);
    assert_eq!(quiet_print["target"], "kb5000-7");
    assert_eq!(quiet_print["clamped_entries"].as_u64(), Some(0));
    assert_close(
        quiet_print["max_abs_requested_db"]
            .as_f64()
            .expect("requested"),
        0.0,
        "kb5000-7 requested",
    );
    assert_close(
        quiet_print["max_abs_applied_db"].as_f64().expect("applied"),
        0.0,
        "kb5000-7 applied",
    );

    let quiet_sofa = dir.path.join("head.downstream-kb5000-7.sofa");
    let quiet_sidecar = dir.path.join("head.downstream-kb5000-7.json");
    let sidecar = json_of(&std::fs::read(&quiet_sidecar).expect("read the kb5000-7 sidecar"));
    assert_eq!(sidecar["schema"], "abras-downstream-eq/1");
    assert_eq!(sidecar["target"]["preset"], "kb5000-7");
    assert_eq!(sidecar["target"]["baseline"]["source"], "operator");
    assert_eq!(
        sidecar["target"]["baseline"]["sha256"].as_str(),
        Some(sha256_hex(&baseline).as_str()),
        "the sidecar must hash the operator baseline it read"
    );
    assert_eq!(sidecar["bridge"]["clamped_entries"].as_u64(), Some(0));
    let knots = sidecar["target"]["knots"].as_array().expect("knots");
    for knot in knots {
        assert_close(
            knot[1].as_f64().expect("knot level"),
            10.0,
            "kb5000-7 knot level",
        );
    }
    let quiet_sofa_bytes = file_len(&quiet_sofa);
    let quiet_sidecar_bytes = file_len(&quiet_sidecar);
    eprintln!(
        "downstream-eq kb5000-7: clamped 0 entries, sofa {quiet_sofa_bytes} B, sidecar \
         {quiet_sidecar_bytes} B"
    );
}

/// The clamp is load-bearing: with the core regularizer's clamp sabotaged away
/// the bridge applies +10 dB, and the action must refuse the run and leave no
/// SOFA or sidecar behind, rather than writing a set outside the promise.
#[test]
fn downstream_eq_refuses_an_unclamped_bridge_under_sabotage() {
    let dir = TempDir::new("sabotage");
    let head = dir.path.join("head.sofa");
    write_sofa_file(&head, &impulse_sofa(gain_10db())).expect("write the synthetic head");

    let out = run(
        &[
            os("--downstream-eq"),
            os("flat"),
            os("--sofa"),
            str_arg(&head),
            os("--json"),
        ],
        &[("ABRAS_SABOTAGE_DTF_NO_CLAMP", "1")],
    );
    assert!(
        !out.status.success(),
        "the unclamped bridge was accepted: stdout {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "a refused action exits 2: {}",
        stderr_of(&out)
    );
    let stderr = stderr_of(&out);
    assert!(
        stderr.contains("above the ±3.5 dB clamp"),
        "the refusal must name the clamp: {stderr}"
    );
    assert!(
        stderr.contains("10.000 dB"),
        "the refusal must state the applied level: {stderr}"
    );
    assert!(
        !dir.path.join("head.downstream-flat.sofa").exists()
            && !dir.path.join("head.downstream-flat.json").exists(),
        "a refused run must not leave the SOFA/sidecar pair behind"
    );
}

/// The action refuses the settings it cannot honour instead of running a
/// meaningless bridge: no `--sofa`, an unknown target, and an external-baseline
/// recipe without `--target-base`.
#[test]
fn downstream_eq_refuses_a_missing_sofa_unknown_target_and_missing_baseline() {
    let dir = TempDir::new("refuse");
    let head = dir.path.join("head.sofa");
    write_sofa_file(&head, &impulse_sofa(1.0)).expect("write the synthetic head");

    let no_sofa = run(&[os("--downstream-eq"), os("flat")], &[]);
    assert_eq!(no_sofa.status.code(), Some(2));
    assert!(
        stderr_of(&no_sofa).contains("--downstream-eq needs --sofa"),
        "missing-sofa refusal: {}",
        stderr_of(&no_sofa)
    );

    let unknown = run(
        &[
            os("--downstream-eq"),
            os("bogus"),
            os("--sofa"),
            str_arg(&head),
        ],
        &[],
    );
    assert_eq!(unknown.status.code(), Some(2));
    assert!(
        stderr_of(&unknown).contains("unknown target preset 'bogus'"),
        "unknown-target refusal: {}",
        stderr_of(&unknown)
    );

    let no_baseline = run(
        &[
            os("--downstream-eq"),
            os("kb5000-7"),
            os("--sofa"),
            str_arg(&head),
        ],
        &[],
    );
    assert_eq!(no_baseline.status.code(), Some(2));
    assert!(
        stderr_of(&no_baseline).contains("kb5000_7.csv"),
        "the missing-baseline refusal must name the expected curve: {}",
        stderr_of(&no_baseline)
    );
}
