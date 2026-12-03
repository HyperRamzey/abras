//! In-tree evidence for the `--headphone <MODEL>` CLI action: a public
//! headphone measurement (AutoEq/Oratory1990 CSV or Squiglink TSV) and a
//! measured SOFA set in, `<stem>.headphone.sofa` plus its
//! `<stem>.headphone.json` sidecar out. The written set carries the model's
//! HyprEQ correction convolved into every direction, so the result is
//! self-contained and needs no downstream `ir.wav`.
//!
//! The action is a `src/main.rs` bin path, so the public seam is the built
//! `abras` binary itself (`CARGO_BIN_EXE_abras`). The measurement export is
//! the tracked fixture `tests/fixtures/headphone/example-over-ear.csv`; the
//! HRIR set is synthetic and built here, never a tree file.
//!
//! Fixture rule: [`model_fixture`] panics when the tracked export is missing,
//! so a deleted fixture fails the test loudly instead of skipping it.
//!
//! Sabotage legs (each must turn the named assertion in
//! `headphone_mode_bakes_the_model_correction_into_every_direction` red):
//!   `ABRAS_SABOTAGE_HEADPHONE_IGNORE_MODEL=1` drops the ensemble `sigma_r(f)`
//!   from the fit, so `sidecar["sigma_r"]["source"]` becomes
//!   `"default-0.6-db"` and the `"model"` assertion fails.
//!   `ABRAS_SABOTAGE_HEADPHONE_FLAT_MODEL=1` flattens the model curve, so the
//!   ~+5.6 dB bass shelf produces no cut and the `bass < -2.0 dB` assertion
//!   fails.
//!
//! Run them as:
//!   `ABRAS_SABOTAGE_HEADPHONE_IGNORE_MODEL=1 cargo test -p abras-cli \
//!    --test headphone_mode_cli headphone_mode_bakes_the_model_correction_into_every_direction`
//!   (and the same with `ABRAS_SABOTAGE_HEADPHONE_FLAT_MODEL=1`).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use abras_core::hptf::ensemble::{self, EnsembleMode, EnsembleStats, MeasurementEnsemble};
use abras_core::pcm::Sha256;
use abras_core::sofa::{
    PositionMetadata, Regime2Config, SimpleFreeFieldHrir, SofaMetadata, diffuse_field_umin_db,
    read_sofa_file, write_sofa_file,
};
use serde_json::Value;

const RATE_HZ: f64 = 48_000.0;
/// HRIR length of the synthetic measured head.
const HEAD_TAPS: usize = 64;
/// `sofa::Regime2IrConfig::default().n_taps`: the model-derived correction FIR
/// length, so the baked set is `HEAD_TAPS + CORRECTION_TAPS - 1` samples.
const CORRECTION_TAPS: usize = 8_192;
/// Delay difference between the two synthetic directions (ITD).
const DIRECTION_SHIFT: usize = 5;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The tracked measurement export. A missing fixture is a hard failure, never
/// a skip.
fn model_fixture() -> PathBuf {
    let path = manifest_dir().join("tests/fixtures/headphone/example-over-ear.csv");
    assert!(
        path.is_file(),
        "missing fixture {}: a missing fixture is a test failure, never a skip",
        path.display()
    );
    path
}

/// Two directions, two receivers, all impulses: direction 0 at sample 2,
/// direction 1 at sample 7. The diffuse field of this set is exactly 0 dB at
/// every bin, so the baked set's diffuse field is the correction itself.
fn shifted_impulse_sofa() -> SimpleFreeFieldHrir {
    let n = HEAD_TAPS;
    let delays = [2usize, 2 + DIRECTION_SHIFT];
    let mut ir = vec![0.0_f64; 2 * 2 * n];
    for (m, &delay) in delays.iter().enumerate() {
        for r in 0..2 {
            ir[(m * 2 + r) * n + delay] = 1.0;
        }
    }
    SimpleFreeFieldHrir {
        metadata: SofaMetadata::default(),
        m: 2,
        r: 2,
        n,
        sampling_rate_hz: RATE_HZ,
        ir,
        delay_samples: vec![0.0; 4],
        source_position: vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        receiver_position: vec![[-0.09, 0.0, 0.0], [0.09, 0.0, 0.0]],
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
            std::env::temp_dir().join(format!("abras-headphone-{}-{tag}", std::process::id()));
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

fn assert_close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() < 1e-9,
        "{what}: got {got:.9}, want {want:.9}"
    );
}

/// The fixture parsed exactly as the action parses it, and the ensemble
/// statistics the action must reproduce (PCHIP resample, 1/6-octave
/// smoothing, RMS collapse on the Regime-2 grid).
fn expected_stats() -> (MeasurementEnsemble, EnsembleStats) {
    let path = model_fixture();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
    let parsed = ensemble::parse_measurement_ensemble_csv(&text)
        .expect("the tracked fixture is an AutoEq-shaped CSV");
    let curves: Vec<Vec<(f64, f64)>> = (0..parsed.count())
        .filter_map(|index| parsed.curve_points(index))
        .collect();
    let probe = Regime2Config::new(Vec::new());
    let grid =
        abras_core::hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
    let stats = ensemble::analyze_ensemble_with(&curves, &grid, Some(1.0 / 6.0), EnsembleMode::Rms)
        .expect("the fixture curves share the bake grid");
    (parsed, stats)
}

#[test]
fn headphone_mode_bakes_the_model_correction_into_every_direction() {
    let dir = TempDir::new("bake");
    let head = dir.path.join("head.sofa");
    write_sofa_file(&head, &shifted_impulse_sofa()).expect("write the synthetic head");
    let (parsed, stats) = expected_stats();
    let fixture = model_fixture();

    let out = run(
        &[
            os("--headphone"),
            str_arg(&fixture),
            os("--sofa"),
            str_arg(&head),
            os("--target-preset"),
            os("flat"),
            os("--json"),
        ],
        &[],
    );
    assert!(
        out.status.success(),
        "the headphone bake failed: {}",
        stderr_of(&out)
    );
    let printed = json_of(&out.stdout);
    let sofa_path = dir.path.join("head.headphone.sofa");
    let sidecar_path = dir.path.join("head.headphone.json");
    assert_eq!(
        printed["headphone_sofa"].as_str(),
        Some(sofa_path.to_str().expect("utf-8 path"))
    );
    assert_eq!(
        printed["headphone_sidecar"].as_str(),
        Some(sidecar_path.to_str().expect("utf-8 path"))
    );
    assert_eq!(
        printed["ensemble_curves"].as_u64(),
        Some(parsed.count() as u64)
    );
    assert_eq!(
        printed["sigma_r_knots"].as_u64(),
        Some(stats.sigma_r_knots().len() as u64),
        "the model spread must reach the fit"
    );
    assert_eq!(
        printed["correction_taps"].as_u64(),
        Some(CORRECTION_TAPS as u64)
    );

    // The written set: same directions/receivers, one common filter.
    let baked = read_sofa_file(&sofa_path).expect("read the baked set");
    assert_eq!((baked.m, baked.r), (2, 2), "the head shape must survive");
    assert_eq!(
        baked.n,
        HEAD_TAPS + CORRECTION_TAPS - 1,
        "the correction FIR must be convolved into the set"
    );
    for m in 0..baked.m {
        let left = baked.response(m, 0).expect("left response");
        let right = baked.response(m, 1).expect("right response");
        assert!(
            left.iter()
                .zip(right)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "direction {m}: the two ears got different filters"
        );
    }
    // Direction 1 is direction 0 delayed by DIRECTION_SHIFT; convolving one
    // common FIR must preserve that exactly (the ITD is untouched).
    let first = baked.response(0, 0).expect("first direction");
    let second = baked.response(1, 0).expect("second direction");
    let mut max_shift_error = 0.0_f64;
    for (k, &value) in second.iter().enumerate().skip(DIRECTION_SHIFT) {
        max_shift_error = max_shift_error.max((value - first[k - DIRECTION_SHIFT]).abs());
    }
    assert!(
        max_shift_error < 1e-9,
        "the correction moved the interaural delay: max |out1[k] - out0[k-{DIRECTION_SHIFT}]| \
         = {max_shift_error:e}"
    );
    let peak = first
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(index, _)| index)
        .expect("a non-empty response");
    assert!(
        peak < HEAD_TAPS + 16,
        "the minimum-phase correction must stay causal; peak tap {peak}"
    );

    // The sidecar: model identity, ensemble statistics, and the fit provenance.
    let sidecar = json_of(&std::fs::read(&sidecar_path).expect("read the sidecar"));
    assert_eq!(sidecar["schema"], "abras-headphone-bake/1");
    assert_eq!(
        sidecar["model"]["curves"].as_u64(),
        Some(parsed.count() as u64)
    );
    assert_eq!(
        sidecar["model"]["sha256"].as_str(),
        Some(sha256_hex(&fixture).as_str()),
        "the sidecar must hash the measurement file it read"
    );
    assert_eq!(sidecar["model"]["ensemble"]["mode"], "rms");
    assert_eq!(
        sidecar["input"]["sha256"].as_str(),
        Some(sha256_hex(&head).as_str()),
        "the sidecar must hash the SOFA set it read"
    );
    assert_eq!(
        sidecar["output"]["sha256"].as_str(),
        Some(sha256_hex(&sofa_path).as_str()),
        "the sidecar must hash the SOFA it wrote"
    );

    // The ensemble spread is the fit's sigma_r, and it is the model's own.
    assert_eq!(
        sidecar["sigma_r"]["source"], "model",
        "the fit must consume the ensemble sigma_r(f)"
    );
    let expected_knots = stats.sigma_r_knots();
    assert!(
        !expected_knots.is_empty(),
        "the fixture must carry a spread"
    );
    for key in ["model/ensemble/sigma_r_knots", "sigma_r/knots"] {
        let knots = if key.starts_with("model") {
            sidecar["model"]["ensemble"]["sigma_r_knots"]
                .as_array()
                .expect("model sigma_r knots")
        } else {
            sidecar["sigma_r"]["knots"]
                .as_array()
                .expect("fit sigma_r knots")
        };
        assert_eq!(knots.len(), expected_knots.len(), "{key} count");
        for (knot, &(f_hz, sigma_db)) in knots.iter().zip(&expected_knots) {
            assert_close(knot[0].as_f64().expect("knot f"), f_hz, key);
            assert_close(knot[1].as_f64().expect("knot sigma"), sigma_db, key);
        }
    }

    // The written set carries exactly the reported correction: the input's
    // diffuse field is 0 dB, so the baked diffuse field is the correction.
    let correction_f: Vec<f64> = sidecar["report"]["f_hz"]
        .as_array()
        .expect("report f_hz")
        .iter()
        .map(|v| v.as_f64().expect("report frequency"))
        .collect();
    let correction_db: Vec<f64> = sidecar["report"]["correction_db"]
        .as_array()
        .expect("report correction_db")
        .iter()
        .map(|v| v.as_f64().expect("report correction"))
        .collect();
    assert!(!correction_db.is_empty(), "the report must carry the fit");
    let correction = abras_core::pchip::Pchip::new(&correction_f, &correction_db);
    // The written set carries the preamp scalar folded in exactly once (the
    // report's `correction_db` does not), so the diffuse field is
    // `correction_db + preamp_db`.
    let preamp_db = sidecar["report"]["preamp_db"]
        .as_f64()
        .expect("report preamp_db");
    let df = diffuse_field_umin_db(&baked).expect("diffuse field of the baked set");
    for f_hz in [80.0, 200.0, 1_000.0, 3_000.0, 8_000.0] {
        let want = correction.eval(f_hz) + preamp_db;
        let bin = df
            .f_hz
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - f_hz).abs().total_cmp(&(b.1 - f_hz).abs()))
            .map(|(index, _)| index)
            .expect("a non-empty diffuse field");
        assert!(
            (df.df_db[0][bin] - want).abs() < 0.5,
            "the baked set does not carry the reported correction at {f_hz} Hz: \
             DF {:.3} dB vs report+preamp {want:.3} dB",
            df.df_db[0][bin]
        );
        assert!(
            (df.df_db[1][bin] - want).abs() < 0.5,
            "receiver 1 at {f_hz} Hz: DF {:.3} dB vs report+preamp {want:.3} dB",
            df.df_db[1][bin]
        );
    }
    // The model's +5.6 dB bass shelf against a flat target must cut, never
    // boost. `ABRAS_SABOTAGE_HEADPHONE_FLAT_MODEL=1` flattens the curve and
    // turns this assertion red.
    let bass = correction.eval(100.0);
    assert!(
        bass < -2.0,
        "the model's bass shelf must be corrected down on a flat target, got {bass:.3} dB"
    );
    // The default closed-back FEC prior still lifts 7 kHz on a flat target.
    let fec = correction.eval(7_000.0);
    assert!(
        fec > 0.5,
        "the closed-back FEC prior must lift 7 kHz, got {fec:.3} dB"
    );

    eprintln!(
        "headphone bake: {} curves, {} sigma knots, correction {} taps, knee {:.2} dB, \
         preamp {:+.2} dB, bass(100 Hz) {:+.2} dB, 7 kHz {:+.2} dB",
        parsed.count(),
        expected_knots.len(),
        CORRECTION_TAPS,
        sidecar["report"]["knee_db"].as_f64().expect("knee"),
        sidecar["report"]["preamp_db"].as_f64().expect("preamp"),
        bass,
        fec
    );
}

/// A bare model name (no path, no extension) resolves under
/// `ABRAS_HEADPHONE_MEASUREMENTS`, and the written files sit beside the input
/// set under the `.headphone` stem.
#[test]
fn headphone_model_names_resolve_under_the_measurement_root() {
    let dir = TempDir::new("roots");
    let models = dir.path.join("models");
    std::fs::create_dir_all(&models).expect("create the model root");
    let fixture = model_fixture();
    let copied = models.join("example-over-ear.csv");
    std::fs::copy(&fixture, &copied).expect("copy the tracked fixture");
    let head = dir.path.join("head.sofa");
    write_sofa_file(&head, &shifted_impulse_sofa()).expect("write the synthetic head");

    let out = run(
        &[
            os("--headphone"),
            os("example-over-ear"),
            os("--sofa"),
            str_arg(&head),
            os("--target-preset"),
            os("flat"),
            os("--json"),
        ],
        &[(
            "ABRAS_HEADPHONE_MEASUREMENTS",
            models.to_str().expect("utf-8 model root"),
        )],
    );
    assert!(
        out.status.success(),
        "the name lookup failed: {}",
        stderr_of(&out)
    );
    let printed = json_of(&out.stdout);
    assert_eq!(
        printed["model"].as_str(),
        Some(copied.to_str().expect("utf-8 path")),
        "the resolved model path must name the file the root supplied"
    );
    let sidecar_path = dir.path.join("head.headphone.json");
    let sidecar = json_of(&std::fs::read(&sidecar_path).expect("read the sidecar"));
    assert_eq!(
        sidecar["model"]["path"].as_str(),
        Some("models/example-over-ear.csv"),
        "the sidecar records the model relative to its own directory"
    );
}

/// Every refusal is typed and exits 2, and a refused run leaves no SOFA /
/// sidecar pair behind.
#[test]
fn headphone_refuses_missing_model_sofa_target_and_a_malformed_export() {
    let dir = TempDir::new("refuse");
    let head = dir.path.join("head.sofa");
    write_sofa_file(&head, &shifted_impulse_sofa()).expect("write the synthetic head");
    let flat = dir.path.join("flat.csv");
    std::fs::write(&flat, "20,0\n20000,0\n").expect("write the flat target");
    let fixture = model_fixture();

    let missing_model = run(
        &[
            os("--headphone"),
            os("/nonexistent/abras-model.csv"),
            os("--sofa"),
            str_arg(&head),
            os("--df-target"),
            str_arg(&flat),
        ],
        &[],
    );
    assert_eq!(missing_model.status.code(), Some(2));
    let stderr = stderr_of(&missing_model);
    assert!(
        stderr.contains("no measurement file for model")
            && stderr.contains("ABRAS_HEADPHONE_MEASUREMENTS"),
        "the missing-model refusal must name the search root: {stderr}"
    );

    let missing_sofa = run(
        &[
            os("--headphone"),
            str_arg(&fixture),
            os("--df-target"),
            str_arg(&flat),
        ],
        &[],
    );
    assert_eq!(missing_sofa.status.code(), Some(2));
    assert!(
        stderr_of(&missing_sofa).contains("--headphone needs --sofa"),
        "missing-sofa refusal: {}",
        stderr_of(&missing_sofa)
    );

    let missing_target = run(
        &[
            os("--headphone"),
            str_arg(&fixture),
            os("--sofa"),
            str_arg(&head),
        ],
        &[],
    );
    assert_eq!(missing_target.status.code(), Some(2));
    assert!(
        stderr_of(&missing_target).contains("--headphone needs a target curve"),
        "missing-target refusal: {}",
        stderr_of(&missing_target)
    );

    let unknown_preset = run(
        &[
            os("--headphone"),
            str_arg(&fixture),
            os("--sofa"),
            str_arg(&head),
            os("--target-preset"),
            os("bogus"),
        ],
        &[],
    );
    assert_eq!(unknown_preset.status.code(), Some(2));
    assert!(
        stderr_of(&unknown_preset).contains("unknown target preset 'bogus'"),
        "unknown-target refusal: {}",
        stderr_of(&unknown_preset)
    );

    let malformed = dir.path.join("malformed.csv");
    std::fs::write(&malformed, "frequency,raw\n20\n").expect("write the malformed export");
    let bad_model = run(
        &[
            os("--headphone"),
            str_arg(&malformed),
            os("--sofa"),
            str_arg(&head),
            os("--df-target"),
            str_arg(&flat),
        ],
        &[],
    );
    assert_eq!(bad_model.status.code(), Some(2));
    assert!(
        stderr_of(&bad_model).contains("neither an AutoEq/Oratory1990 CSV"),
        "malformed-export refusal: {}",
        stderr_of(&bad_model)
    );

    // A `--hptf-bake`-only input is refused, never silently ignored. clap
    // cannot refuse it (the two actions conflict in the `mode_verb` group, and
    // clap reads a conflicting requirement as satisfied), so the action's own
    // validation does.
    let ignored_sigma = run(
        &[
            os("--headphone"),
            str_arg(&fixture),
            os("--sofa"),
            str_arg(&head),
            os("--df-target"),
            str_arg(&flat),
            os("--sigma-r"),
            os("s.csv"),
        ],
        &[],
    );
    assert_eq!(ignored_sigma.status.code(), Some(2));
    assert!(
        stderr_of(&ignored_sigma).contains("--sigma-r"),
        "the ignored sigma_r file must be refused by name: {}",
        stderr_of(&ignored_sigma)
    );

    // One action per run: `--headphone` and `--hptf-bake` never combine.
    let two_actions = run(
        &[
            os("--headphone"),
            str_arg(&fixture),
            os("--hptf-bake"),
            os("--sofa"),
            str_arg(&head),
            os("--df-target"),
            str_arg(&flat),
        ],
        &[],
    );
    assert_eq!(two_actions.status.code(), Some(2));
    assert!(
        stderr_of(&two_actions).contains("cannot be used with"),
        "a second action verb must be refused by clap: {}",
        stderr_of(&two_actions)
    );

    assert!(
        !dir.path.join("head.headphone.sofa").exists()
            && !dir.path.join("head.headphone.json").exists(),
        "a refused run must not leave the SOFA/sidecar pair behind"
    );
}
