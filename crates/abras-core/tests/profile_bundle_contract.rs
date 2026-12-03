//! Contract tests for the frozen `abras-profile/2` loader.
//!
//! Single source of truth: `target/agent-logs/profile-v2-schema-freeze.md`.
//! Every fixture is hand-written under `tests/fixtures/profile_bundle/`; the
//! three asset files are sha-pinned in the documents that reference them, so a
//! fixture edit without a matching digest fails here (never skips).
//!
//! Sabotage (separate cargo invocations, one per leg):
//! * `ABRAS_SABOTAGE_PROFILE_HASH_SKIP=1` reds `asset_digests_are_required_and_checked`.
//! * `ABRAS_SABOTAGE_BUNDLE_BRIR_UNVERIFIED=1` reds
//!   `bake_assets_brir_is_verified_and_no_longer_ignored`.
//! * `ABRAS_SABOTAGE_PROFILE_ENGINE_IGNORE=1` reds `plus_bundle_applies_room_preset_and_snapshot`.
//! * `ABRAS_SABOTAGE_PROFILE_CONFLICT_ALLOW=1` reds `explicit_flag_conflicts_are_refused`.
//! * `ABRAS_SABOTAGE_PROFILE_CUSTOM_SNAPSHOT_ALLOW=1` reds
//!   `custom_profile_requires_the_full_snapshot_and_names_what_is_missing`.
//! * `ABRAS_SABOTAGE_PROFILE_PRESENCE_SKIP=1` reds `missing_engine_mode_is_refused` and
//!   `missing_engine_plus_cfg_is_refused`.
//! * `ABRAS_SABOTAGE_PROFILE_RADIUS_SKIP=1` reds
//!   `sidecar_itd_radius_outside_30_to_150_is_refused`.
//! * `ABRAS_SABOTAGE_PROFILE_VERSION_SILENT=1` reds
//!   `version_mismatch_is_a_warning_not_a_refusal`.
//! * `ABRAS_SABOTAGE_PROFILE_3D_ROOM_REFUSE=1` reds `three_d_room_bundle_loads`.
//! * `ABRAS_SABOTAGE_PROFILE_HEAD_SOURCE_ALLOW=1` reds
//!   `head_sources_must_name_a_loadable_path`.
//! * `ABRAS_SABOTAGE_PROFILE_BAKE_SPEC_RAW=1` reds
//!   `saved_bundle_with_a_sidecar_relative_room_json_reloads`.
//! * `ABRAS_SABOTAGE_PROFILE_NULL_OPTIONAL_STRICT=1` reds
//!   `null_optional_head_fields_are_not_stated`.
//! * `ABRAS_SABOTAGE_PROFILE_PLUS_RANGE_SKIP=1` reds
//!   `plus_cfg_values_outside_their_ranges_are_refused`.
//! * `ABRAS_SABOTAGE_PROFILE_NESTED_UNKNOWN_SKIP=1` reds
//!   `unknown_keys_are_counted_once_and_ignored`.
//! * `ABRAS_SABOTAGE_PROFILE_VERSION_LENIENT=1` reds
//!   `a_wrong_typed_build_version_is_refused_not_ignored`.
//! * `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` reds
//!   `engine_xtc_and_vbe_are_parsed_as_typed_sections` (the pre-fix loader
//!   dropped both keys as unknown).
//! * `ABRAS_SABOTAGE_CONTRACT_DUP_ORDER=1` is read by this test crate itself
//!   (form A: the file only compiles as a test): it swaps the duplicate-key
//!   order in `duplicate_json_keys_resolve_last_wins`, reproducing the
//!   first-wins expectation so the last-wins assertions go red.

use abras_core::plus::PlusProfile;
use abras_core::profile_bundle::{
    BundleErrorClass, BundleXtcHrir, BundleXtcMode, EngineMode, ExplicitSources, HeadSource,
    RoomOrigin, load, load_with,
};
use abras_core::room::{RoomGeometry, RoomPreset, RoomQuality, ShoeboxPreset};
use abras_core::vbe::VbeCfg;
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/profile_bundle")
        .join(name)
}

fn expect_refusal(name: &str, class: BundleErrorClass, fragments: &[&str]) -> String {
    let error = load(&fixture(name)).expect_err("the document must be refused");
    assert_eq!(error.class, class, "{}: {error}", fixture(name).display());
    for fragment in fragments {
        assert!(
            error.message.contains(fragment),
            "{}: message `{}` does not name `{fragment}`",
            fixture(name).display(),
            error.message
        );
    }
    error.message
}

#[test]
fn plus_bundle_applies_room_preset_and_snapshot() {
    let bundle = load(&fixture("plus_room_preset.json")).expect("plus fixture loads");
    assert_eq!(bundle.mode, EngineMode::Plus, "mode is read from the file");
    assert_eq!(bundle.sample_rate_hz, Some(96_000));
    assert_eq!(bundle.plus.width, 1.1);
    assert_eq!(bundle.plus.externalize, 0.5);
    assert_eq!(bundle.plus.profile, PlusProfile::Studio);
    assert!(bundle.plus_keys.contains("width"));
    assert!(bundle.plus_keys.contains("externalize"));

    let room = bundle.room.as_ref().expect("the room section is stated");
    assert_eq!(room.preset, Some(ShoeboxPreset::Musikverein));
    assert_eq!(room.quality, Some(RoomQuality::Production));
    assert_eq!(room.source, Some(RoomOrigin::Preset));
    assert!(room.json.is_none());
    assert!(room.selects_room());
    assert_eq!(bundle.quality(), RoomQuality::Production);
    // Neutral personalization inside the snapshot stays neutral: room.* is the
    // source of truth.
    assert_eq!(bundle.plus.room_quality, RoomQuality::Preview);
    assert_eq!(bundle.plus.room_preset, RoomPreset::Anechoic);
}

#[test]
fn plus_bundle_carries_room_json_and_verifies_its_digest() {
    let bundle = load(&fixture("plus_room_json.json")).expect("room-json fixture loads");
    let room = bundle.room.as_ref().expect("the room section is stated");
    let asset = room.json.as_ref().expect("room.json is stated");
    assert_eq!(asset.path, fixture("room.json"));
    assert_eq!(
        asset.sha256,
        "82a9dae0b2ec865b3902c7060b27de29061dddee8e67626f690953002b8f966e"
    );
    assert_eq!(room.source, Some(RoomOrigin::Json));
    assert_eq!(room.quality, Some(RoomQuality::Preview));
    assert!(room.preset.is_none());
}

/// A bundle's room asset must be loadable by the same
/// [`RoomGeometry::from_json_file`] the renderer uses (`--room-json`), and a
/// re-serialized geometry (the canonical ten-band form a save writes) must
/// load back. Regression: the fixture carried scalar `absorption`/`scattering`,
/// which `BandArrayDe` never accepted and `RoomGeometry::serialize` never
/// emitted, so the digest check passed while
/// `abras-pipewire --print-config --room-json` exited 2 on the same file.
#[test]
fn saved_bundle_room_json_loads_through_the_room_loader() {
    let bundle = load(&fixture("plus_room_json.json")).expect("room-json fixture loads");
    let asset = bundle
        .room
        .as_ref()
        .and_then(|room| room.json.as_ref())
        .expect("room.json is stated");
    let geometry = RoomGeometry::from_json_file(&asset.path)
        .expect("the bundle's room.json must load through RoomGeometry::from_json_file");
    assert_eq!(geometry.dims_m, [6.0, 5.0, 3.2]);
    assert_eq!(geometry.listener_m, [3.0, 2.5, 1.6]);
    assert_eq!(geometry.target_rt60_s, 0.40);
    let absorption: Vec<f64> = geometry
        .walls
        .iter()
        .map(|wall| wall.absorption[0])
        .collect();
    let scattering: Vec<f64> = geometry
        .walls
        .iter()
        .map(|wall| wall.scattering[0])
        .collect();
    assert_eq!(absorption, [0.30, 0.30, 0.35, 0.35, 0.40, 0.20]);
    assert_eq!(scattering, [0.20, 0.20, 0.25, 0.25, 0.15, 0.30]);
    for (wall, material) in geometry.walls.iter().enumerate() {
        assert_eq!(material.absorption, [absorption[wall]; 10]);
        assert_eq!(material.scattering, [scattering[wall]; 10]);
    }

    // The saved form is the serializer's: round-trip it and load it again.
    let path = std::env::temp_dir().join(format!(
        "abras-profile-room-roundtrip-{}.json",
        std::process::id()
    ));
    std::fs::write(
        &path,
        serde_json::to_vec(&geometry).expect("geometry serializes"),
    )
    .expect("write round-trip room json");
    let reloaded = RoomGeometry::from_json_file(&path);
    let _ = std::fs::remove_file(&path);
    let reloaded = reloaded.expect("a serialized RoomGeometry must load back");
    assert_eq!(reloaded.dims_m, geometry.dims_m);
    assert_eq!(reloaded.listener_m, geometry.listener_m);
    for (saved, loaded) in reloaded.walls.iter().zip(&geometry.walls) {
        assert_eq!(saved.absorption, loaded.absorption);
        assert_eq!(saved.scattering, loaded.scattering);
    }
}

#[test]
fn three_d_sofa_bundle_loads_and_agrees_with_the_snapshot() {
    let bundle = load(&fixture("three_d_sofa.json")).expect("3d sofa fixture loads");
    assert_eq!(bundle.mode, EngineMode::ThreeD);
    let head = bundle.head.as_ref().expect("the head section is stated");
    assert_eq!(head.source, Some(HeadSource::MeasuredSofa));
    let sofa = head.sofa.as_ref().expect("head.sofa is stated");
    assert_eq!(sofa.asset.path, fixture("head.sofa"));
    assert_eq!(
        sofa.asset.sha256,
        "ba855ca2b241578c3987fc11bcf4c8c35e604c751c8a115b10dc40a2048e5ce5"
    );
    assert_eq!(sofa.itd_radius_mm, Some(87.5));
    assert_eq!(sofa.source_radius_mm, Some(92.0));
    assert_eq!(sofa.masked_magls, Some(true));
    // The snapshot states the same head in metres and agrees exactly after
    // unit normalization; the loader accepted it. The snapshot keeps the
    // stated path text; `head.sofa.asset.path` is the resolved one.
    assert_eq!(bundle.plus.sofa.as_deref(), Some(Path::new("head.sofa")));
    assert_eq!(bundle.plus.sofa_itd_radius_m, Some(0.0875));
    assert_eq!(bundle.plus.sofa_source_radius_m, Some(0.092));
    assert!(bundle.plus.masked_magls);
}

#[test]
fn three_d_mesh_bundle_loads() {
    let bundle = load(&fixture("three_d_mesh.json")).expect("3d mesh fixture loads");
    assert_eq!(bundle.mode, EngineMode::ThreeD);
    let head = bundle.head.as_ref().expect("the head section is stated");
    assert_eq!(head.source, Some(HeadSource::ScanBem));
    assert!(head.sofa.is_none());
    let mesh = head.mesh.as_ref().expect("head.head_mesh is stated");
    assert_eq!(mesh.path, fixture("head.obj"));
}

#[test]
fn neutral_personalization_in_plus_cfg_is_accepted() {
    let bundle = load(&fixture("three_d_sofa_neutral.json")).expect("neutral fixture loads");
    assert_eq!(bundle.mode, EngineMode::ThreeD);
    assert_eq!(bundle.plus.sofa, None);
    assert_eq!(bundle.plus.sofa_itd_radius_m, None);
    assert_eq!(bundle.plus.sofa_source_radius_m, None);
    assert!(!bundle.plus.masked_magls);
    let head = bundle.head.as_ref().expect("the head section is stated");
    assert!(head.sofa.is_some());
}

#[test]
fn unknown_keys_are_counted_once_and_ignored() {
    let bundle = load(&fixture("unknown_keys_ignored.json")).expect("forward-compat fixture loads");
    let expected: std::collections::BTreeSet<String> = [
        // `bake.assets.brir` is now a parsed asset; an unknown sibling under
        // `bake.assets` is counted individually instead of the whole section.
        "bake.assets.ir",
        "bake.future_bake",
        "engine.future_engine",
        // A key nested inside the typed `atmosphere` object is dropped by serde
        // exactly like a top-level one, so it must be counted too.
        "engine.plus_cfg.atmosphere.future_atmos",
        "engine.plus_cfg.future_tunable",
        "engine.plus_cfg.use_cuda",
        "future_top",
        "head.measurements",
        "name",
        "room.metadata",
        "scan",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(bundle.ignored, expected);
    // The machine knob is never a key the render applies.
    assert!(!bundle.plus_keys.contains("use_cuda"));
    assert!(!bundle.plus.use_cuda, "use_cuda is never applied on load");
    let note = bundle.ignored_note().expect("a note is produced");
    assert!(
        note.contains("ignored 11 field(s) with no effect on the render"),
        "{note}"
    );
    assert!(note.contains("engine.plus_cfg.use_cuda"), "{note}");
    // Unknown keys survive for a later save even though they are ignored.
    assert_eq!(bundle.doc["future_top"]["a"].as_i64(), Some(1));
    assert_eq!(
        bundle.room.as_ref().unwrap().preset,
        Some(ShoeboxPreset::StudioLiveRoom)
    );
}

#[test]
fn engine_xtc_and_vbe_are_parsed_as_typed_sections() {
    let dir = unique_dir("engine_keys");
    let file = dir.join("profile.json");
    let vbe = serde_json::json!({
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
    });
    let doc = serde_json::json!({
        "schema": "abras-profile/2",
        "engine": {
            "mode": "plus",
            "plus_cfg": {},
            "xtc": {
                "mode": "stereo",
                "span_deg": 17.5,
                "dist_m": 1.25,
                "reg_beta": 0.035,
                "bass_bypass": true,
                "bass_hz": 90.0,
                "osd": false,
                "hrir": "measured",
            },
            "vbe": vbe.clone(),
        },
    });
    std::fs::write(&file, serde_json::to_string(&doc).unwrap()).unwrap();
    let bundle = load(&file).expect("engine.xtc and engine.vbe load as typed sections");
    assert!(
        !bundle.ignored.contains("engine.xtc") && !bundle.ignored.contains("engine.vbe"),
        "the parsed keys must not be counted ignored: {:?}",
        bundle.ignored
    );
    let xtc = bundle.xtc.expect("engine.xtc is parsed");
    assert_eq!(xtc.mode, BundleXtcMode::Stereo);
    assert_eq!(xtc.hrir, BundleXtcHrir::Measured);
    assert!((xtc.span_deg - 17.5).abs() < 1e-12);
    assert!((xtc.dist_m - 1.25).abs() < 1e-12);
    assert!((xtc.reg_beta - 0.035).abs() < 1e-12);
    assert!((xtc.bass_hz - 90.0).abs() < 1e-12);
    assert!(xtc.bass_bypass);
    assert!(!xtc.osd);
    let expected: VbeCfg = serde_json::from_value(vbe).unwrap();
    assert_eq!(bundle.vbe, Some(expected), "engine.vbe is the typed VbeCfg");
    // Provenance: both sections stay in the document for `--profile-save`.
    assert_eq!(bundle.doc["engine"]["xtc"]["span_deg"].as_f64(), Some(17.5));
    assert_eq!(bundle.doc["engine"]["vbe"]["harmonics"].as_u64(), Some(7));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn engine_xtc_and_vbe_unknown_subkeys_are_counted_and_bad_values_refused() {
    let dir = unique_dir("engine_keys_bad");
    let file = dir.join("profile.json");
    let write = |extra: serde_json::Value| {
        let mut engine = serde_json::json!({ "mode": "plus", "plus_cfg": {} });
        for (key, value) in extra.as_object().expect("test fragments are objects") {
            engine[key.as_str()] = value.clone();
        }
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": engine,
        });
        std::fs::write(&file, serde_json::to_string(&doc).unwrap()).unwrap();
    };
    let refuse = |engine: serde_json::Value, class: BundleErrorClass, fragments: &[&str]| {
        write(engine);
        let error = load(&file).expect_err("the engine section must be refused");
        assert_eq!(error.class, class, "{error}");
        for fragment in fragments {
            assert!(
                error.message.contains(fragment),
                "message `{}` does not name `{fragment}`",
                error.message
            );
        }
    };

    // An unknown sibling is counted individually; the known keys still apply.
    write(serde_json::json!({
        "xtc": { "mode": "binaural", "future_knob": 1 },
        "vbe": { "enable": true, "future_knob": 2 },
    }));
    let bundle = load(&file).expect("unknown sub-keys are forward-compatible");
    assert!(
        bundle.ignored.contains("engine.xtc.future_knob"),
        "{:?}",
        bundle.ignored
    );
    assert!(
        bundle.ignored.contains("engine.vbe.future_knob"),
        "{:?}",
        bundle.ignored
    );
    assert_eq!(bundle.xtc.unwrap().mode, BundleXtcMode::Binaural);

    refuse(
        serde_json::json!({ "xtc": { "mode": "quadraphonic" } }),
        BundleErrorClass::UnknownValue,
        &["engine.xtc.mode", "unknown mode"],
    );
    refuse(
        serde_json::json!({ "xtc": { "span_deg": 0.5 } }),
        BundleErrorClass::UnknownValue,
        &["engine.xtc.span_deg", "outside 1..=60"],
    );
    refuse(
        serde_json::json!({ "xtc": { "bass_hz": "88" } }),
        BundleErrorClass::WrongType,
        &["engine.xtc.bass_hz", "must be a number"],
    );
    // Rate-dependent: 600 Hz is a legal VBE cutoff only far below 48 kHz.
    refuse(
        serde_json::json!({ "vbe": { "cutoff_hz": 600.0 } }),
        BundleErrorClass::UnknownValue,
        &["engine.vbe", "cutoff_hz must be in 20..=300"],
    );
    refuse(
        serde_json::json!({ "vbe": { "harmonics": 12 } }),
        BundleErrorClass::UnknownValue,
        &["engine.vbe", "harmonics must be in 4..=8"],
    );
    refuse(
        serde_json::json!({ "vbe": { "amount": "0.8" } }),
        BundleErrorClass::UnknownValue,
        &["engine.vbe", "not a valid VbeCfg"],
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn schema_is_required_exact_and_v1_is_migrated() {
    expect_refusal(
        "refuse_schema_v1.json",
        BundleErrorClass::Schema,
        &["abras-profile/1", "engine.mode", "head.sofa"],
    );
}

#[test]
fn mode_matrix_is_enforced() {
    for (name, fragment) in [
        (
            "refuse_three_d_without_head.json",
            "needs exactly one loadable head",
        ),
        (
            "refuse_three_d_two_heads.json",
            "must name exactly one head model",
        ),
        (
            "refuse_plus_with_sofa.json",
            "plus bundle cannot carry a measured head",
        ),
    ] {
        expect_refusal(name, BundleErrorClass::ModeMatrix, &[fragment]);
    }
}

#[test]
fn custom_profile_requires_the_full_snapshot_and_names_what_is_missing() {
    let message = expect_refusal(
        "refuse_custom_partial.json",
        BundleErrorClass::MissingKey,
        &[
            "profile `custom` needs the full `engine.plus_cfg` snapshot",
            "width",
            "atmosphere",
            "room_preset",
        ],
    );
    // The machine knobs are host facts, never applied, and therefore not part
    // of the required snapshot.
    assert!(!message.contains("use_cuda"), "{message}");
    assert!(!message.contains("cuda_tensor_precision"), "{message}");
}

#[test]
fn custom_profile_with_the_full_snapshot_loads() {
    // The positive half of the `custom` rule: the same tag as
    // `refuse_custom_partial.json`, with every renderable `PlusCfg` key stated.
    // A field added to `PlusCfg` without updating this fixture reds here (the
    // guard names it as missing) instead of silently weakening the rule.
    let bundle = load(&fixture("custom_full.json")).expect("a full custom snapshot loads");
    assert_eq!(bundle.mode, EngineMode::Plus);
    assert_eq!(bundle.plus.profile, PlusProfile::Custom);
    assert_eq!(bundle.plus.width, 1.33);
    assert!(bundle.plus.exact_ntt);
    // 28 renderable keys stated; the two machine knobs are host facts, counted
    // as ignored and never applied (`profile_bundle::load_with`).
    assert_eq!(bundle.plus_keys.len(), 28, "{:?}", bundle.plus_keys);
    assert!(bundle.plus_keys.contains("atmosphere"));
    assert!(bundle.plus_keys.contains("room_preset"));
    let ignored: std::collections::BTreeSet<String> = [
        "engine.plus_cfg.use_cuda",
        "engine.plus_cfg.cuda_tensor_precision",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(bundle.ignored, ignored);
}

#[test]
fn a_stated_nupola_is_counted_ignored_and_the_engine_default_applies() {
    // `nupola` is `#[serde(skip, default = "nupola_enabled_default")]`: the
    // `abras-profile/2` snapshot has no slot for it, so it can be neither stated
    // nor required. A bundle that carries it anyway is treated like any other
    // key outside the serde shape — counted in `ignored`, never applied (the
    // freeze's unknown-key rule) — and the engine default (NUPOLA on) stands.
    let bundle = load(&fixture("custom_nupola_ignored.json"))
        .expect("a full custom snapshot with an unstatable `nupola` still loads");
    assert!(bundle.plus.nupola, "the serde default must stand");
    assert_eq!(bundle.plus_keys.len(), 28, "{:?}", bundle.plus_keys);
    let ignored: std::collections::BTreeSet<String> = [
        "engine.plus_cfg.use_cuda",
        "engine.plus_cfg.cuda_tensor_precision",
        "engine.plus_cfg.nupola",
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(bundle.ignored, ignored);
}

#[test]
fn unknown_values_in_known_keys_are_refused() {
    expect_refusal(
        "refuse_unknown_mode.json",
        BundleErrorClass::UnknownValue,
        &["unknown engine mode `studio`"],
    );
    expect_refusal(
        "refuse_layout.json",
        BundleErrorClass::UnknownValue,
        &["`5.1` is not supported"],
    );
    expect_refusal(
        "refuse_rate.json",
        BundleErrorClass::UnknownValue,
        &["must be 8000..=384000, got 7999"],
    );
    expect_refusal(
        "refuse_unknown_plus_value.json",
        BundleErrorClass::UnknownValue,
        &["engine.plus_cfg"],
    );
    expect_refusal(
        "refuse_unknown_head_source.json",
        BundleErrorClass::UnknownValue,
        &["unknown head source `laser-scan`"],
    );
}

#[test]
fn head_sources_must_name_a_loadable_path() {
    for (name, source) in [
        ("refuse_head_source.json", "papers"),
        ("refuse_head_source_measurements.json", "measurements"),
        ("refuse_head_source_synthetic.json", "synthetic"),
    ] {
        let fragment = format!("cannot synthesize a head from `{source}`");
        expect_refusal(
            name,
            BundleErrorClass::HeadSource,
            &[fragment.as_str(), "--sofa-out"],
        );
    }
}

#[test]
fn asset_digests_are_required_and_checked() {
    let message = expect_refusal(
        "refuse_hash_mismatch.json",
        BundleErrorClass::Asset,
        &[
            "changed since the bundle was written",
            "expected sha256 0000000000000000000000000000000000000000000000000000000000000000",
            "actual ba855ca2b241578c3987fc11bcf4c8c35e604c751c8a115b10dc40a2048e5ce5",
        ],
    );
    assert!(message.contains("head.sofa"), "{message}");
    expect_refusal(
        "refuse_uppercase_sha.json",
        BundleErrorClass::Asset,
        &["not a 64-digit lowercase hex SHA-256"],
    );
    expect_refusal(
        "refuse_missing_sha.json",
        BundleErrorClass::MissingKey,
        &["missing required `sha256`"],
    );
    expect_refusal(
        "refuse_asset_missing.json",
        BundleErrorClass::Asset,
        &["missing.sofa"],
    );
}

#[test]
fn personalization_must_agree_with_head_and_room() {
    let message = expect_refusal(
        "refuse_personalization.json",
        BundleErrorClass::Personalization,
        &["engine.plus_cfg.sofa", "head.sofa.path", "disagree"],
    );
    assert!(message.contains("head.sofa"), "{message}");
    assert!(message.contains("other.sofa"), "{message}");
}

#[test]
fn room_selection_contradictions_are_refused() {
    expect_refusal(
        "refuse_room_source.json",
        BundleErrorClass::RoomSelection,
        &["`json` contradicts the room fields present"],
    );
    expect_refusal(
        "refuse_preset_and_json.json",
        BundleErrorClass::RoomSelection,
        &["mutually exclusive"],
    );
    expect_refusal(
        "refuse_bake_spec.json",
        BundleErrorClass::RoomSelection,
        &["contradicts the room selection"],
    );
}

#[test]
fn quality_without_a_room_is_refused() {
    expect_refusal(
        "refuse_quality_without_room.json",
        BundleErrorClass::QualityNeedsRoom,
        &["needs a room", "RoomQualityNeedsRoom"],
    );
}

#[test]
fn explicit_flag_conflicts_are_refused_naming_both_sources() {
    let error = load_with(
        &fixture("plus_room_preset.json"),
        &ExplicitSources::new().with("rate", "--rate"),
    )
    .expect_err("--rate and engine.sample_rate_hz must not silently disagree");
    assert_eq!(error.class, BundleErrorClass::Conflict);
    assert!(
        error
            .message
            .starts_with("--rate and the bundle's `engine.sample_rate_hz`"),
        "{}",
        error.message
    );

    let error = load_with(
        &fixture("plus_room_preset.json"),
        &ExplicitSources::new().with("mode", "--renderer"),
    )
    .expect_err("--renderer and engine.mode must not silently disagree");
    assert_eq!(error.class, BundleErrorClass::Conflict);
    assert!(error.message.contains("engine.mode"), "{}", error.message);

    let error = load_with(
        &fixture("plus_room_preset.json"),
        &ExplicitSources::new().with("room", "--room"),
    )
    .expect_err("--room and room.preset must not silently disagree");
    assert_eq!(error.class, BundleErrorClass::Conflict);
    assert!(error.message.contains("room.preset"), "{}", error.message);

    // A typed flag the bundle does not state is not a conflict.
    load_with(
        &fixture("plus_room_preset.json"),
        &ExplicitSources::new().with("sofa", "--sofa"),
    )
    .expect("an unrelated typed flag is not a conflict");
}

#[test]
fn relative_asset_paths_resolve_against_the_sidecar_directory() {
    let bundle = load(&fixture("three_d_sofa.json")).expect("fixture loads");
    let asset = &bundle.head.as_ref().unwrap().sofa.as_ref().unwrap().asset;
    assert!(asset.path.is_absolute());
    assert_eq!(asset.path, fixture("head.sofa"));
    assert_eq!(
        asset.path.parent(),
        Some(fixture("room.json").parent().unwrap())
    );
}

#[test]
fn null_optional_head_fields_are_not_stated() {
    // `Settings::head_section` (the GUI writer) emits JSON `null` for
    // `itd_radius_mm` and `source_radius_mm` whenever the radius toggle is off,
    // and Easy mode hands that `profile.json` to `abras-pipewire --bundle`. A
    // `null` is the schema's encoding of an unstated `Option`, not a wrong
    // type: the shared loader must accept it or the daemon refuses a bundle the
    // GUI just wrote.
    let dir = unique_dir("null_optional_head");
    let sofa = dir.join("head.sofa");
    std::fs::copy(fixture("head.sofa"), &sofa).unwrap();
    let sha = abras_core::pipeline::file_sha256(&sofa)
        .unwrap()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let doc = serde_json::json!({
        "schema": "abras-profile/2",
        "engine": { "mode": "three-d", "plus_cfg": {} },
        "head": {
            "source": "measured-sofa",
            "sofa": {
                "path": "head.sofa",
                "sha256": sha,
                "itd_radius_mm": null,
                "source_radius_mm": null,
                "masked_magls": null,
            },
        },
    });
    let bundle = dir.join("profile.json");
    std::fs::write(&bundle, serde_json::to_string_pretty(&doc).unwrap()).unwrap();

    let loaded = load(&bundle).expect("a GUI-style null optional must load");
    let sofa = loaded
        .head
        .as_ref()
        .and_then(|head| head.sofa.as_ref())
        .expect("head.sofa is stated");
    assert_eq!(sofa.itd_radius_mm, None);
    assert_eq!(sofa.source_radius_mm, None);
    assert_eq!(sofa.masked_magls, None);

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn saved_bundle_with_a_sidecar_relative_room_json_reloads() {
    // R2-12: `--profile-save` writes `room.json.path` and `bake.room_spec` in
    // the sidecar-relative form whenever the asset lives under the sidecar's
    // directory ("room.json", not the absolute path). `room.json.path` is
    // resolved against that directory by `read_asset`, so `bake.room_spec`
    // must be resolved the same way before the two are compared; comparing the
    // raw spelling against the resolved path rejected every bundle saved with a
    // sidecar directory other than ".".
    let dir = unique_dir("relative_bake_spec");
    let room = dir.join("room.json");
    std::fs::copy(fixture("room.json"), &room).unwrap();
    let sha = {
        let digest = abras_core::pipeline::file_sha256(&room).unwrap();
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };

    let bundle = dir.join("profile.json");
    let write_bundle = |room_spec: &str| {
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": { "mode": "plus", "plus_cfg": {} },
            "room": {
                "json": { "path": "room.json", "sha256": sha },
                "quality": "preview",
                "source": "json",
            },
            "bake": { "room_spec": room_spec },
        });
        std::fs::write(&bundle, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    };

    // The writer's canonical form: sidecar-relative, for both fields.
    write_bundle("room.json");
    let loaded = load(&bundle).expect("a sidecar-relative bake.room_spec must match room.json");
    let asset = loaded
        .room
        .as_ref()
        .and_then(|r| r.json.as_ref())
        .expect("room.json is stated");
    assert_eq!(
        asset.path, room,
        "the asset resolves against the sidecar dir"
    );

    // Older bundles stored the already-resolved path; that form keeps loading
    // because `resolve` returns an absolute spec unchanged.
    write_bundle(&room.to_string_lossy());
    load(&bundle).expect("an absolute bake.room_spec must still match room.json");

    // A genuinely different room is still refused, in the same class.
    write_bundle("other.json");
    let error = load(&bundle).expect_err("a contradicting bake.room_spec must be refused");
    assert_eq!(error.class, BundleErrorClass::RoomSelection);
    assert!(
        error.message.contains("bake.room_spec") && error.message.contains("room.json"),
        "{}",
        error.message
    );

    let _ = std::fs::remove_dir_all(dir);
}

/// A JSON object with a repeated key: `serde_json` keeps the **last**
/// occurrence, and `load` reads the document through a `Value` before any
/// schema check, so a duplicate is resolved last-wins before validation.
///
/// The pair below states the same two `engine.mode` spellings in both orders:
/// the valid-last document must load and the valid-first document must be
/// refused naming `engine.mode`. A first-wins loader fails the first
/// assertion; a last-wins loader fails the second — the pair discriminates
/// without touching production code.
///
/// Red leg (form A, read by this test crate only):
/// `ABRAS_SABOTAGE_CONTRACT_DUP_ORDER=1` swaps the two documents, so the
/// must-load input carries the invalid spelling last and the loader refuses it.
#[test]
fn duplicate_json_keys_resolve_last_wins() {
    let dir = unique_dir("dup_keys");
    let file = dir.join("profile.json");
    let reverse = matches!(
        std::env::var("ABRAS_SABOTAGE_CONTRACT_DUP_ORDER").as_deref(),
        Ok("1" | "true")
    );
    let doc = |first: &str, last: &str| {
        format!(
            r#"{{
                "schema": "abras-profile/2",
                "engine": {{ "mode": "{first}", "mode": "{last}", "plus_cfg": {{}} }}
            }}"#
        )
    };
    // Behavioral names: which document the loader must accept, and which it
    // must refuse. The lever swaps them to the opposite order.
    let (must_load, must_refuse) = if reverse {
        (doc("plus", "not-a-mode"), doc("not-a-mode", "plus"))
    } else {
        (doc("not-a-mode", "plus"), doc("plus", "not-a-mode"))
    };

    std::fs::write(&file, &must_load).unwrap();
    let bundle = load(&file).expect("the last duplicate wins, so the valid spelling loads");
    assert_eq!(bundle.mode, EngineMode::Plus);
    assert!(bundle.ignored.is_empty(), "{:?}", bundle.ignored);

    std::fs::write(&file, &must_refuse).unwrap();
    let error = load(&file).expect_err("the last duplicate wins, so the invalid spelling refuses");
    assert_eq!(error.class, BundleErrorClass::UnknownValue);
    assert!(error.message.contains("engine.mode"), "{}", error.message);

    // The same rule at the top level: a repeated `engine` object overwrites
    // the earlier one whole, it does not merge.
    std::fs::write(
        &file,
        r#"{
            "schema": "abras-profile/2",
            "engine": { "mode": "not-a-mode", "plus_cfg": {} },
            "engine": { "mode": "three-d", "plus_cfg": {} }
        }"#,
    )
    .unwrap();
    let error = load(&file).expect_err("the last whole engine object wins: three-d needs a head");
    assert_eq!(error.class, BundleErrorClass::ModeMatrix);
    assert!(
        error.message.contains("needs exactly one loadable head"),
        "{}",
        error.message
    );

    let _ = std::fs::remove_dir_all(dir);
}

fn unique_dir(tag: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "abras_profile_bundle_{}_{tag}_{unique}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create work dir");
    dir
}

#[test]
fn version_mismatch_is_a_warning_not_a_refusal() {
    // Identity :14 — a differing `build.abras_version` warns; it never refuses.
    let bundle = load(&fixture("version_mismatch.json")).expect("a version mismatch still loads");
    assert_eq!(bundle.mode, EngineMode::Plus);
    assert_eq!(bundle.warnings.len(), 1, "{:?}", bundle.warnings);
    let warning = &bundle.warnings[0];
    assert!(warning.contains("`build.abras_version`"), "{warning}");
    assert!(warning.contains("9.9.9"), "{warning}");
    assert!(warning.contains("differs from this binary"), "{warning}");
    assert!(warning.contains("still loaded"), "{warning}");
    // Provenance is carried for a later save, mismatch and all.
    assert_eq!(bundle.doc["build"]["abras_version"], "9.9.9");
}

#[test]
fn a_wrong_typed_build_version_is_refused_not_ignored() {
    // `build.abras_version` is the one `build` key the loader reads (for the
    // warning above), so a non-string must be refused like any other known key
    // — silently reading it as "not stated" would skip the warning with no
    // trace. `ABRAS_SABOTAGE_PROFILE_VERSION_LENIENT=1` restores the lenient
    // pre-fix read and reds this test.
    expect_refusal(
        "refuse_build_version_type.json",
        BundleErrorClass::WrongType,
        &["`build.abras_version`", "must be a string"],
    );
}

#[test]
fn plus_cfg_values_outside_their_ranges_are_refused() {
    // `engine.plus_cfg` is range-checked by the loader (`PlusCfg::validate`):
    // the daemon applies `Bundle::plus` without a second validation pass, so a
    // hand-edited snapshot must not reach the DSP.
    // `ABRAS_SABOTAGE_PROFILE_PLUS_RANGE_SKIP=1` skips the pass and reds this.
    expect_refusal(
        "refuse_plus_range.json",
        BundleErrorClass::UnknownValue,
        &[
            "`engine.plus_cfg`",
            "plus.width must be in 0.50..=1.50",
            "got 9.9",
        ],
    );
}

#[test]
fn missing_engine_mode_is_refused() {
    // Required :18 — `engine.mode` is required (profile_bundle.rs:545-550).
    expect_refusal(
        "missing_mode.json",
        BundleErrorClass::MissingKey,
        &["`engine.mode`", "missing required engine mode"],
    );
}

#[test]
fn missing_engine_plus_cfg_is_refused() {
    // Required :18 — `engine.plus_cfg` is required but may be `{}` (:571-576).
    expect_refusal(
        "missing_plus_cfg.json",
        BundleErrorClass::MissingKey,
        &[
            "`engine.plus_cfg`",
            "missing required `engine.plus_cfg` (may be `{}`)",
        ],
    );
}

#[test]
fn sidecar_itd_radius_outside_30_to_150_is_refused() {
    // Sections :32 — the sidecar range check (:743, check_radius_mm :1333-1341),
    // distinct from the CLI flag parser boundary test.
    let message = expect_refusal(
        "itd_radius_29.json",
        BundleErrorClass::UnknownValue,
        &[
            "`head.sofa.itd_radius_mm`",
            "SOFA head radius must be in 30..=150 mm",
            "got 29 mm",
        ],
    );
    assert!(message.contains("head.sofa"), "{message}");
    expect_refusal(
        "itd_radius_151.json",
        BundleErrorClass::UnknownValue,
        &[
            "`head.sofa.itd_radius_mm`",
            "SOFA head radius must be in 30..=150 mm",
            "got 151 mm",
        ],
    );
}

#[test]
fn three_d_room_bundle_loads() {
    // M3 (freeze :45-55): a 3d bundle allows rooms, and the allowance is
    // load-bearing — the room section is parsed mode-independently and the
    // quality-needs-room guard is global. The measured load+save is recorded in
    // `proposed-profile-fixtures/measured.log`; this test pins the loaded values.
    let bundle = load(&fixture("three_d_room.json")).expect("3d + room fixture loads");
    assert_eq!(bundle.mode, EngineMode::ThreeD);
    let head = bundle.head.as_ref().expect("the head section is stated");
    assert_eq!(head.source, Some(HeadSource::MeasuredSofa));
    let sofa = head.sofa.as_ref().expect("head.sofa is stated");
    assert_eq!(sofa.asset.path, fixture("head.sofa"));
    let room = bundle.room.as_ref().expect("the room section is stated");
    assert_eq!(room.preset, Some(ShoeboxPreset::Musikverein));
    assert_eq!(room.quality, Some(RoomQuality::Production));
    assert!(room.json.is_none());
    assert!(
        room.source.is_none(),
        "the save writer derives `preset` (S15)"
    );
    assert!(room.selects_room(), "a 3d bundle may select a room");
    assert_eq!(bundle.quality(), RoomQuality::Production);
    // `plus_cfg` is `{}`: the snapshot stays neutral and is never the room
    // source of truth.
    assert_eq!(bundle.plus.room_quality, RoomQuality::Preview);
    assert_eq!(bundle.plus.room_preset, RoomPreset::Anechoic);
    assert!(bundle.ignored.is_empty(), "{:?}", bundle.ignored);
    assert!(bundle.warnings.is_empty(), "{:?}", bundle.warnings);
}

#[test]
fn bake_assets_brir_is_verified_and_no_longer_ignored() {
    // Easy mode's install step writes the synthesized room BRIR beside the
    // sidecar and records it as `bake.assets.brir`; the daemon loads it instead
    // of re-synthesizing the room. That makes it a real bundle asset, not a
    // reserved key: it resolves against the sidecar dir, its sha256 is verified,
    // a changed file is refused, and a missing file is a loud error rather than
    // a silent fallback to synthesis.
    let dir = unique_dir("bake_brir");
    let brir = dir.join("brir.wav");
    // The loader hashes the bytes; it never decodes the audio.
    std::fs::write(&brir, b"RIFF\x00\x00\x00\x00WAVEfmt room-brir").unwrap();
    let sha = abras_core::pipeline::file_sha256(&brir)
        .unwrap()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let bundle = dir.join("profile.json");
    let write_bundle = |brir_sha: &str| {
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": { "mode": "plus", "plus_cfg": {} },
            "bake": {
                "assets": {
                    "brir": { "path": "brir.wav", "sha256": brir_sha },
                },
            },
        });
        std::fs::write(&bundle, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    };

    // Valid digest: carried on the bundle, resolved, and no longer ignored.
    write_bundle(&sha);
    let loaded = load(&bundle).expect("a verified bake.assets.brir must load");
    let asset = loaded.brir.as_ref().expect("bake.assets.brir is carried");
    assert_eq!(
        asset.path, brir,
        "the asset resolves against the sidecar dir"
    );
    assert_eq!(asset.sha256, sha);
    assert!(
        loaded.ignored.is_empty(),
        "bake.assets.brir is parsed, not ignored: {:?}",
        loaded.ignored
    );

    // A changed file is refused under the named asset class. With
    // ABRAS_SABOTAGE_BUNDLE_BRIR_UNVERIFIED=1 the comparison is skipped, this
    // leg loads, and the digest check stops being load-bearing.
    std::fs::write(&brir, b"RIFF\x00\x00\x00\x00WAVEfmt tampered").unwrap();
    let error = load(&bundle).expect_err("a changed BRIR must be refused");
    assert_eq!(error.class, BundleErrorClass::Asset);
    assert!(
        error.message.contains("bake.assets.brir")
            && error
                .message
                .contains("changed since the bundle was written")
            && error.message.contains(&sha),
        "{}",
        error.message
    );

    // Missing file: loud, named, never a silent re-synthesis.
    std::fs::remove_file(&brir).unwrap();
    let error = load(&bundle).expect_err("a missing BRIR must be refused");
    assert_eq!(error.class, BundleErrorClass::Asset);
    assert!(
        error.message.contains("bake.assets.brir")
            && error.message.contains("cannot hash")
            && error.message.contains("brir.wav"),
        "{}",
        error.message
    );

    let _ = std::fs::remove_dir_all(dir);
}
