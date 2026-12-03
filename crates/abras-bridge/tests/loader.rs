//! End-to-end loader tests using a real cdylib built from the mock fixture.
//!
//! The mock is a genuine `abi_stable` root module, so these tests exercise the
//! same open/version-check/root-module path the system plugins use. The
//! wrong-version case is built from the same declarations compiled as
//! `bridge_api` 0.5.0, which is what a stale plugin would carry.
//!
//! Unix-only: every fixture here is a Linux `cdylib` (`.so`) installed under
//! the `libharletty_*_bridge.so` names the loader discovers, and the installed
//! package lives in `/usr/lib/orender`. Windows builds still compile the
//! loader itself (`cargo clippy --all-targets` covers the library), but there
//! is no plugin format or install layout to exercise there.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use abras_bridge::{
    BridgeError, BridgeHost, BridgeSet, ChannelLabel, CoordinateFormat, DEFAULT_BRIDGE_DIR,
    InputTransport, LoadedBridge, channel_label_name,
};
use bridge_api::RProbeVerdict;

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture_dir() -> PathBuf {
    crate_dir().join("tests/fixtures/mock_bridge")
}

/// One fixture target dir for both builds, so abi_stable is compiled once.
fn fixture_target() -> PathBuf {
    crate_dir().join("../../target/bridge-fixtures")
}

fn cargo() -> PathBuf {
    std::env::var_os("CARGO")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("cargo"))
}

fn build(manifest: &Path) -> PathBuf {
    let status = Command::new(cargo())
        .arg("build")
        .arg("--manifest-path")
        .arg(manifest)
        .arg("--target-dir")
        .arg(fixture_target())
        .status()
        .expect("run cargo build for the bridge fixture");
    assert!(
        status.success(),
        "fixture build failed: {}",
        manifest.display()
    );
    fixture_target().join("debug")
}

fn mock_library() -> &'static Path {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        let debug = build(&fixture_dir().join("Cargo.toml"));
        let so = debug.join("libmock_bridge.so");
        assert!(so.is_file(), "mock cdylib missing at {}", so.display());
        so
    })
}

fn temp_dir(tag: &str) -> PathBuf {
    // Tests run in parallel in one process, and `mock_plugin_loads_...` and
    // `decoded_oamd_...` ask for the same tag (`plugin_libmock_bridge`): a
    // name built from the pid and tag alone hands both of them one directory,
    // so one test's `remove_dir_all` race emptied it under the other and
    // `set.loaded()[0]` panicked on CI (linux run 46555815082, loader.rs:547).
    // A per-process counter makes every request its own directory.
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("abras_bridge_{}_{tag}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test bridge dir");
    dir
}

fn plugin_dir_with(so: &Path) -> PathBuf {
    let dir = temp_dir(&format!(
        "plugin_{}",
        so.file_stem().unwrap_or_default().to_string_lossy()
    ));
    std::fs::copy(so, dir.join("libharletty_dolby_bridge.so")).expect("copy plugin");
    dir
}

/// Build a plain `cdylib` that exports no `abi_stable` root module loader, the
/// way an unrelated library copied under a bridge file name would look.
fn build_plain_cdylib(work: &Path) -> PathBuf {
    std::fs::create_dir_all(work.join("src")).expect("plain cdylib dir");
    std::fs::write(
        work.join("Cargo.toml"),
        r#"[package]
name = "plain-cdylib"
version = "0.0.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib"]

[workspace]
"#,
    )
    .expect("write plain cdylib manifest");
    std::fs::write(
        work.join("src/lib.rs"),
        "#[no_mangle]\npub extern \"C\" fn unrelated_symbol() -> u32 {\n    7\n}\n",
    )
    .expect("write plain cdylib source");
    let debug = build(&work.join("Cargo.toml"));
    let so = debug.join("libplain_cdylib.so");
    assert!(so.is_file(), "plain cdylib missing at {}", so.display());
    so
}

/// The temporary-directory scheme is only sound if two callers never share a
/// path. Sabotage check: drop the counter from [`temp_dir`] and this test fails.
#[test]
fn temp_dirs_are_unique_per_request() {
    let a = temp_dir("unique");
    let b = temp_dir("unique");
    assert_ne!(
        a, b,
        "two callers asking for the same tag must not share a directory"
    );
    assert!(a.is_dir() && b.is_dir());
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn mock_plugin_loads_enumerates_and_streams_objects() {
    let dir = plugin_dir_with(mock_library());
    let set = BridgeSet::discover(&dir);

    assert_eq!(set.loaded().len(), 1, "{}", set.report_line());
    assert_eq!(
        set.failed().len(),
        2,
        "the other two plugin names are absent"
    );
    let lib = &set.loaded()[0];
    assert!(lib.path().ends_with("libharletty_dolby_bridge.so"));
    assert_eq!(lib.codecs(), ["mock".to_string()]);
    assert_eq!(lib.families().len(), 1);
    assert_eq!(lib.families()[0].name, "mock");
    assert_eq!(lib.families()[0].label, "Mock");
    assert_eq!(lib.families()[0].default_mode, "room");

    let line = set.report_line();
    assert!(line.contains("1 plugin(s) loaded"), "{line}");
    assert!(line.contains("bridge_api 0.6.0"), "{line}");
    assert!(line.contains("libharletty_dolby_bridge.so"), "{line}");
    // The other two names are absent files, not unusable plugins; counting
    // them as unusable made a normal single-plugin install look broken.
    assert!(!line.contains("unusable"), "{line}");

    let mut decoder = lib.decoder();
    assert!(decoder.is_ready());
    assert!(decoder.has_objects());
    assert_eq!(decoder.coordinate_format(), CoordinateFormat::Cartesian);

    let batch = decoder.push_packet(&[], InputTransport::Raw, 0);
    assert!(batch.error_message.is_none(), "{batch:?}");
    assert!(!batch.did_reset);
    assert_eq!(batch.frames.len(), 1);
    let frame = &batch.frames[0];
    assert_eq!(frame.sample_rate, 48_000);
    assert_eq!(frame.sample_count, 4);
    assert_eq!(frame.channel_count, 2);
    assert_eq!(frame.pcm, [1, -2, 3, -4, 5, -6, 7, -8]);
    assert_eq!(frame.channel_labels, [ChannelLabel::L, ChannelLabel::R]);
    assert_eq!(frame.dialogue_level, Some(-27));

    assert_eq!(frame.metadata.len(), 1);
    let meta = &frame.metadata[0];
    assert_eq!(meta.sample_pos, 0);
    assert_eq!(meta.ramp_duration, 32);
    assert_eq!(meta.object_channels.len(), 1);
    assert_eq!(meta.object_channels[0].id, 7);
    assert_eq!(meta.object_channels[0].channel, 1);
    // The ABI declares `name_updates`; the safe mirror must carry them, not
    // drop them silently. Sabotage: `ABRAS_TEST_MOCK_OMIT_NAME_UPDATES=1` keeps
    // the plugin's list empty, and these assertions go red.
    assert_eq!(meta.name_updates.len(), 1, "{meta:?}");
    assert_eq!(meta.name_updates[0].id, 7);
    assert_eq!(meta.name_updates[0].name, "dialog");
    assert_eq!(meta.events.len(), 1);
    let event = &meta.events[0];
    assert_eq!(event.id, 7);
    assert!(event.has_pos);
    assert_eq!(event.pos, [0.5, -0.25, 0.75]);
    assert_eq!(event.gain_db, -6);
    assert_eq!(event.size, [0.1, 0.2, 0.3]);
    assert_eq!(event.ramp_duration, 32);

    let _ = std::fs::remove_dir_all(&dir);
}

/// `detect` routes on `Claim` alone, and `open_for_stream` reports anything
/// else as an unclaimed stream. A plugin answering `Pending` is saying "feed
/// me more bytes"; `detect` receives its whole prefix in one call and returns
/// only a plugin or nothing, so it must not treat that as a soft claim — a
/// caller that wants the pending signal has to ask `LoadedBridge::probe`
/// itself. The mock picks its verdict from the prefix, so all three answers
/// are reachable in one parallel test process.
///
/// Sabotage check: widen `detect` to `verdict != RProbeVerdict::None` and the
/// `Pending` assertions here go red against the same mock.
#[test]
fn detect_routes_on_claim_alone() {
    let dir = plugin_dir_with(mock_library());
    let set = BridgeSet::discover(&dir);
    assert_eq!(set.loaded().len(), 1, "{}", set.report_line());
    let lib = &set.loaded()[0];

    assert_eq!(
        lib.probe(&[], InputTransport::Raw, 0).verdict,
        RProbeVerdict::Claim
    );
    let pending = lib.probe(b"pending:", InputTransport::Raw, 0);
    assert_eq!(pending.verdict, RProbeVerdict::Pending);
    assert_eq!(pending.needed, 4096, "{pending:?}");
    let declined = lib.probe(b"decline:", InputTransport::Raw, 0);
    assert_eq!(declined.verdict, RProbeVerdict::None);

    let host = BridgeHost::probe(&dir);
    assert!(host.detect(&[]).is_some());
    assert!(
        host.detect(b"pending:").is_none(),
        "a pending plugin is not a claim"
    );
    assert!(host.detect(b"decline:").is_none());
    assert!(matches!(
        host.open_for_stream(b"pending:"),
        Err(BridgeError::UnclaimedStream { .. })
    ));
    assert!(matches!(
        host.open_for_stream(b"decline:"),
        Err(BridgeError::UnclaimedStream { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrong_version_plugin_is_refused_and_falls_back() {
    let work = temp_dir("wrong_version");
    let fake_api = work.join("bridge_api");
    std::fs::create_dir_all(fake_api.join("src")).expect("fake api dir");
    std::fs::write(
        fake_api.join("Cargo.toml"),
        r#"[package]
name = "bridge_api"
version = "0.5.0"
edition = "2021"
publish = false

[dependencies]
abi_stable = "0.11"

[workspace]
"#,
    )
    .expect("write fake bridge_api manifest");
    std::fs::copy(
        crate_dir().join("../bridge_api/src/lib.rs"),
        fake_api.join("src/lib.rs"),
    )
    .expect("copy declarations as bridge_api 0.5.0");

    let wrong = work.join("wrong_mock");
    std::fs::create_dir_all(wrong.join("src")).expect("wrong mock dir");
    std::fs::write(
        wrong.join("Cargo.toml"),
        r#"[package]
name = "wrong-version-mock"
version = "0.0.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib"]

[dependencies]
abi_stable = "0.11"
bridge_api = { path = "../bridge_api" }

[workspace]
"#,
    )
    .expect("write wrong mock manifest");
    std::fs::copy(fixture_dir().join("src/lib.rs"), wrong.join("src/lib.rs"))
        .expect("copy mock source");
    let debug = build(&wrong.join("Cargo.toml"));
    let so = debug.join("libwrong_version_mock.so");
    assert!(so.is_file(), "wrong-version cdylib missing");

    let err = LoadedBridge::open(&so).expect_err("0.5.0 must be refused");
    match &err {
        BridgeError::Version { bridge, host, .. } => {
            assert_eq!(bridge, "0.5.0");
            assert_eq!(host, "0.6.x");
        }
        other => panic!("expected a version refusal, got {other:?}"),
    }

    let dir = temp_dir("wrong_version_plugin");
    std::fs::copy(&so, dir.join("libharletty_dolby_bridge.so")).expect("copy wrong plugin");
    let set = BridgeSet::discover(&dir);
    assert!(set.is_empty());
    let fallback = set.fallback_line();
    assert!(fallback.contains("ffmpeg decode path"), "{fallback}");
    assert!(fallback.contains("0.5.0"), "{fallback}");

    let _ = std::fs::remove_dir_all(&work);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `cdylib` copied under a bridge file name but exporting no
/// `abi_stable` root module loader must be refused as a typed load error, not
/// opened, not panicked on. The positive control (the real mock opens) is what
/// makes this discriminating: a loader that refused everything would fail the
/// control, and one that accepted everything would fail the refusal.
#[test]
fn cdylib_without_the_root_module_symbol_is_refused() {
    let work = temp_dir("plain_cdylib_build");
    let so = build_plain_cdylib(&work);

    let err =
        LoadedBridge::open(&so).expect_err("a cdylib without the root module must be refused");
    match &err {
        BridgeError::Load { path, detail } => {
            assert_eq!(path, &so);
            assert!(!detail.is_empty(), "a load refusal must carry its cause");
        }
        other => panic!("expected a load refusal, got {other:?}"),
    }

    // The same file through the production discovery path: absent, not fatal.
    let dir = temp_dir("plain_cdylib_plugin");
    std::fs::copy(&so, dir.join("libharletty_dolby_bridge.so")).expect("copy plain cdylib");
    let set = BridgeSet::discover(&dir);
    assert!(set.is_empty(), "{}", set.report_line());
    let fallback = set.fallback_line();
    assert!(fallback.contains("cannot load"), "{fallback}");
    assert!(fallback.contains("ffmpeg decode path"), "{fallback}");

    // Positive control: the genuine fixture still opens through the same code.
    let control = plugin_dir_with(mock_library());
    assert_eq!(
        BridgeSet::discover(&control).loaded().len(),
        1,
        "positive control: the mock plugin must still load"
    );

    let _ = std::fs::remove_dir_all(&work);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&control);
}

/// A truncated or non-ELF file under a bridge name must be refused with
/// [`BridgeError::Load`], never panic inside `dlopen`/header parsing. The
/// untruncated copy is the positive control.
#[test]
fn truncated_and_non_elf_plugins_are_refused() {
    let dir = temp_dir("truncated");
    let truncated = dir.join("libharletty_dolby_bridge.so");
    std::fs::copy(mock_library(), &truncated).expect("copy mock for truncation");
    let full_len = std::fs::metadata(&truncated).expect("stat mock copy").len();
    assert!(full_len > 8192, "mock plugin is only {full_len} bytes");
    // Cut to the bare ELF header, dropping the program header table. A
    // half-file is not enough: every PT_LOAD segment of this debug build ends
    // at ~0xbba18 while the file carries 14.6 MB of debug data, so a half-file
    // still maps and `dlopen` succeeds (measured: it did). Mapping a segment
    // past EOF risks SIGBUS, so truncate before any segment can be mapped.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&truncated)
        .expect("open mock copy for truncation")
        .set_len(64)
        .expect("truncate mock copy");
    let err = LoadedBridge::open(&truncated).expect_err("a truncated .so must be refused");
    assert!(
        matches!(err, BridgeError::Load { .. }),
        "expected a load refusal, got {err:?}"
    );

    let garbage = dir.join("libharletty_dts_bridge.so");
    std::fs::write(&garbage, b"this is not an ELF shared object\n").expect("write non-ELF file");
    let err = LoadedBridge::open(&garbage).expect_err("a non-ELF file must be refused");
    assert!(
        matches!(err, BridgeError::Load { .. }),
        "expected a load refusal, got {err:?}"
    );

    let set = BridgeSet::discover(&dir);
    assert!(set.is_empty(), "{}", set.report_line());
    let fallback = set.fallback_line();
    assert!(fallback.contains("cannot load"), "{fallback}");
    assert!(fallback.contains("ffmpeg decode path"), "{fallback}");

    // Positive control: the same library, untruncated, is accepted.
    let control = plugin_dir_with(mock_library());
    assert_eq!(
        BridgeSet::discover(&control).loaded().len(),
        1,
        "positive control: the mock plugin must still load"
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&control);
}

/// The declaration package name is part of the ABI key, exactly as the
/// `bridge_api` README says: a plugin compiled against a differently named
/// declaration crate has the same 0.6.0 version number and the same root
/// module prefix shape, so only `abi_stable`'s layout check (which records the
/// package per type) can refuse it. Refusal must surface as
/// [`BridgeError::Load`], not a version error and not a successful load.
#[test]
fn plugin_built_against_a_differently_named_api_package_is_refused() {
    let work = temp_dir("package_mismatch");
    let fake_api = work.join("bridge_api");
    std::fs::create_dir_all(fake_api.join("src")).expect("fake api dir");
    std::fs::write(
        fake_api.join("Cargo.toml"),
        r#"[package]
name = "bridge_api_alias"
version = "0.6.0"
edition = "2021"
publish = false

[lib]
name = "bridge_api"

[dependencies]
abi_stable = "0.11"

[workspace]
"#,
    )
    .expect("write aliased bridge_api manifest");
    std::fs::copy(
        crate_dir().join("../bridge_api/src/lib.rs"),
        fake_api.join("src/lib.rs"),
    )
    .expect("copy declarations under another package name");

    let mock = work.join("mismatch_mock");
    std::fs::create_dir_all(mock.join("src")).expect("mismatch mock dir");
    std::fs::write(
        mock.join("Cargo.toml"),
        r#"[package]
name = "package-mismatch-mock"
version = "0.0.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib"]

[dependencies]
abi_stable = "0.11"
bridge_api = { path = "../bridge_api", package = "bridge_api_alias" }

[workspace]
"#,
    )
    .expect("write mismatch mock manifest");
    std::fs::copy(fixture_dir().join("src/lib.rs"), mock.join("src/lib.rs"))
        .expect("copy mock source");
    let debug = build(&mock.join("Cargo.toml"));
    let so = debug.join("libpackage_mismatch_mock.so");
    assert!(so.is_file(), "mismatch cdylib missing at {}", so.display());

    let err = LoadedBridge::open(&so).expect_err("a foreign declaration package must be refused");
    match &err {
        BridgeError::Load { path, detail } => {
            assert_eq!(path, &so);
            let lower = detail.to_ascii_lowercase();
            assert!(
                lower.contains("mismatched package"),
                "expected abi_stable's package refusal, got: {detail}"
            );
        }
        other => panic!("expected a load refusal, got {other:?}"),
    }

    // Positive control: the same source built against the real package opens.
    let control = plugin_dir_with(mock_library());
    assert_eq!(
        BridgeSet::discover(&control).loaded().len(),
        1,
        "positive control: the mock plugin must still load"
    );

    let _ = std::fs::remove_dir_all(&work);
    let _ = std::fs::remove_dir_all(&control);
}

#[test]
fn absent_bridge_directory_reports_the_fallback() {
    let dir = temp_dir("absent");
    let set = BridgeSet::discover(&dir);
    assert!(set.is_empty());
    assert_eq!(set.loaded().len(), 0);
    assert!(set.report_line().contains("ffmpeg decode path"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The repo-wide `ABRAS_REQUIRE_*` rule: a host-dependent test skips loudly by
/// default and fails hard when its switch is set to an explicit `1`/`true`.
fn explicit_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// `ABRAS_SABOTAGE_BRIDGE_REQUIRE=1`: ignore the require switch, so
/// `require_policy_fails_when_required` goes red.
fn require_sabotage() -> bool {
    explicit_flag("ABRAS_SABOTAGE_BRIDGE_REQUIRE")
}

/// Decide whether a host-dependent test may run. `false` means the caller
/// returns after a loud warning; `true` means the fixture is present, or the
/// test must fail by name because its `ABRAS_REQUIRE_*` switch is set.
fn require_available(available: bool, required: bool, what: &str, switch: &str) -> bool {
    if available {
        return true;
    }
    if required && !require_sabotage() {
        panic!(
            "{switch}=1 is set but {what} is unavailable; install it, or unset {switch} to allow an explicit skip"
        );
    }
    eprintln!(
        "warning: skipping: {what} is unavailable; set {switch}=1 to make this a hard failure"
    );
    false
}

#[test]
fn require_policy_runs_when_available_and_skips_only_when_not_required() {
    assert!(require_available(
        true,
        false,
        "fixture",
        "ABRAS_REQUIRE_TEST"
    ));
    assert!(require_available(
        true,
        true,
        "fixture",
        "ABRAS_REQUIRE_TEST"
    ));
    assert!(!require_available(
        false,
        false,
        "fixture",
        "ABRAS_REQUIRE_TEST"
    ));
}

/// The require switch itself is the perturbation: flipping `required` to
/// `false` (or setting `ABRAS_SABOTAGE_BRIDGE_REQUIRE=1`) makes the call
/// return instead of panicking, and this test fails.
#[test]
#[should_panic(expected = "ABRAS_REQUIRE_BRIDGE_TESTS=1 is set")]
fn require_policy_fails_when_required() {
    let _ = require_available(
        false,
        true,
        "the installed bridge",
        "ABRAS_REQUIRE_BRIDGE_TESTS",
    );
}

/// The installed `harletty-bridge` package is the real ABI peer: all three
/// plugins must load through the mirrored declarations and advertise the
/// source families and codecs the Wave 7 plan routes on. Skipped when the
/// package is absent (unless `ABRAS_REQUIRE_BRIDGE_TESTS=1`), skipped on a
/// non-Linux host.
#[test]
fn real_system_plugins_declare_the_expected_families() {
    let dir = Path::new(abras_bridge::DEFAULT_BRIDGE_DIR);
    if !require_available(
        dir.is_dir(),
        explicit_flag("ABRAS_REQUIRE_BRIDGE_TESTS"),
        &format!("the harletty-bridge package in {}", dir.display()),
        "ABRAS_REQUIRE_BRIDGE_TESTS",
    ) {
        return;
    }
    let set = BridgeSet::discover(dir);
    assert_eq!(
        set.failed().len(),
        0,
        "installed bridge rejected: {}",
        set.report_line()
    );
    assert_eq!(
        set.loaded().len(),
        3,
        "all three plugins must load: {}",
        set.report_line()
    );

    let by_name = |suffix: &str| -> &LoadedBridge {
        set.loaded()
            .iter()
            .find(|l| {
                l.path().file_name().is_some_and(|n| {
                    n.to_string_lossy() == format!("libharletty_{suffix}_bridge.so")
                })
            })
            .unwrap_or_else(|| {
                panic!(
                    "libharletty_{suffix}_bridge.so did not load: {}",
                    set.report_line()
                )
            })
    };
    fn family_names(lib: &LoadedBridge) -> Vec<&str> {
        lib.families().iter().map(|f| f.name.as_str()).collect()
    }

    let dolby = by_name("dolby");
    assert_eq!(family_names(dolby), ["dolby"]);
    assert_eq!(dolby.families()[0].default_mode, "room");
    assert_eq!(
        dolby.codecs().len(),
        6,
        "TrueHD/MLP/E-AC-3 family declares six codec names: {:?}",
        dolby.codecs()
    );

    let dts = by_name("dts");
    assert_eq!(family_names(dts), ["dts", "auro"]);
    assert_eq!(dts.families()[0].default_mode, "room");
    assert_eq!(dts.families()[1].default_mode, "sphere");

    let iamf = by_name("iamf");
    assert_eq!(family_names(iamf), ["iamf"]);
    assert_eq!(iamf.families()[0].default_mode, "sphere");
    assert_eq!(iamf.codecs(), ["iamf"]);

    // Every plugin must be able to hand the host a decoder instance through
    // the mirrored vtable, not merely enumerate itself. `is_ready` is false
    // until the decoder sees a header, so it is not asserted here.
    for lib in set.loaded() {
        let mut decoder = lib.decoder();
        decoder.reset();
        let _ = decoder.coordinate_format();
        let _ = decoder.supported_drc_modes();
    }
}

/// The installed package through the production [`BridgeHost`] entry point:
/// probe table, codec routes, family aliases, and decoder creation. The
/// sabotage run (renaming one plugin entry) must fail this test.
#[test]
fn real_bridge_probe_lists_the_installed_table() {
    let host = BridgeHost::probe(DEFAULT_BRIDGE_DIR);
    if !require_available(
        !host.is_empty(),
        explicit_flag("ABRAS_REQUIRE_BRIDGE_TESTS"),
        &format!("an installed decoder bridge in {DEFAULT_BRIDGE_DIR}"),
        "ABRAS_REQUIRE_BRIDGE_TESTS",
    ) {
        return;
    }
    let table = host.report_lines().join("\n");
    eprintln!("{table}");
    for plugin in abras_bridge::BRIDGE_LIBRARY_NAMES {
        assert!(
            table.contains(plugin),
            "{plugin} missing from the probe table:\n{table}"
        );
    }
    assert!(table.contains("api 0.6.0"), "{table}");
    let names = host.codec_names();
    for codec in ["truehd", "eac3", "dts", "iamf"] {
        assert!(
            names.iter().any(|n| n.eq_ignore_ascii_case(codec)),
            "{codec} not declared: {names:?}"
        );
    }
    let routes = host.codecs();
    assert_eq!(routes.len(), 13, "6 dolby + 6 dts + 1 iamf codec names");
    let dolby = routes
        .iter()
        .find(|r| r.codec == "eac3")
        .expect("eac3 route");
    assert!(dolby.plugin.ends_with("libharletty_dolby_bridge.so"));
    assert_eq!(dolby.family, "dolby");
    assert_eq!(dolby.default_mode, "room");
    for family in ["dolby", "dts", "auro", "iamf"] {
        assert!(host.find_codec(family).is_some(), "family alias {family}");
    }
    host.open_decoder("truehd").expect("truehd decoder").reset();

    match host
        .open_decoder("nonesuch")
        .err()
        .expect("unknown codec must fail")
    {
        BridgeError::UnsupportedCodec { codec, available } => {
            assert_eq!(codec, "nonesuch");
            assert_eq!(available.len(), 13, "{available:?}");
        }
        other => panic!("expected UnsupportedCodec, got {other:?}"),
    }
}

fn ffmpeg() -> Option<PathBuf> {
    let ff = std::env::var_os("ABRAS_FFMPEG")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("ffmpeg"));
    Command::new(&ff)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()
        .filter(|s| s.success())
        .map(|_| ff)
}

/// A real decode through the installed dolby plugin, from an E-AC-3 stream
/// generated by ffmpeg at test time (no encoded fixture in the tree): the
/// plugin's own probe routes the prefix, `open_decoder` opens it, and the PCM
/// plus OAMD metadata cross the ABI frame by frame.
#[test]
fn real_dolby_bridge_decodes_generated_eac3() {
    let ffmpeg = ffmpeg();
    if !require_available(
        ffmpeg.is_some(),
        explicit_flag("ABRAS_REQUIRE_FFMPEG_TESTS"),
        "ffmpeg (set ABRAS_FFMPEG or put it on PATH)",
        "ABRAS_REQUIRE_FFMPEG_TESTS",
    ) {
        return;
    }
    let Some(ffmpeg) = ffmpeg else {
        unreachable!("require_available observed ffmpeg")
    };
    let host = BridgeHost::probe(DEFAULT_BRIDGE_DIR);
    if !require_available(
        !host.is_empty(),
        explicit_flag("ABRAS_REQUIRE_BRIDGE_TESTS"),
        &format!("an installed decoder bridge in {DEFAULT_BRIDGE_DIR}"),
        "ABRAS_REQUIRE_BRIDGE_TESTS",
    ) {
        return;
    }
    if !require_available(
        host.find_codec("eac3").is_some(),
        explicit_flag("ABRAS_REQUIRE_BRIDGE_TESTS"),
        "an installed bridge that declares eac3",
        "ABRAS_REQUIRE_BRIDGE_TESTS",
    ) {
        return;
    }
    let dir = temp_dir("decode_eac3");
    let src = dir.join("tone.eac3");
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.25:sample_rate=48000",
            "-ac",
            "2",
            "-c:a",
            "eac3",
            "-f",
            "eac3",
        ])
        .arg(&src)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg could not generate E-AC-3");
    let data = std::fs::read(&src).expect("read generated E-AC-3");
    assert!(data.len() > 1024, "{} bytes is too small", data.len());

    let claimed = host
        .detect(&data)
        .expect("an installed plugin claims the E-AC-3 sync word");
    assert!(
        claimed.path().ends_with("libharletty_dolby_bridge.so"),
        "claimed by {}",
        claimed.path().display()
    );
    host.open_for_stream(&data)
        .expect("stream-routed decoder")
        .reset();

    let mut decoder = host.open_decoder("eac3").expect("open decoder by codec");
    let mut frames = 0usize;
    let mut samples = 0usize;
    let mut peak = 0u32;
    for chunk in data.chunks(4096) {
        let batch = decoder.decode(chunk);
        assert!(batch.error_message.is_none(), "{:?}", batch.error_message);
        for frame in batch.frames {
            assert_eq!(frame.sample_rate, 48_000);
            assert_eq!(frame.channel_count, 2);
            assert_eq!(
                frame.pcm.len(),
                (frame.sample_count * frame.channel_count) as usize
            );
            assert_eq!(frame.channel_labels, [ChannelLabel::L, ChannelLabel::R]);
            assert_eq!(
                channel_label_name(frame.channel_labels[0]),
                "L",
                "label vocabulary is stable"
            );
            for &s in &frame.pcm {
                peak = peak.max(s.unsigned_abs());
            }
            frames += 1;
            samples += frame.pcm.len();
        }
    }
    let drained = decoder.flush();
    assert!(
        drained.error_message.is_none(),
        "{:?}",
        drained.error_message
    );
    for frame in drained.frames {
        frames += 1;
        samples += frame.pcm.len();
    }
    eprintln!("decoded {frames} frames, {samples} samples, peak {peak}");
    assert!(frames >= 6, "0.25 s of E-AC-3 yielded only {frames} frames");
    assert_eq!(
        samples,
        frames * 1536 * 2,
        "E-AC-3 frames are 1536×2 samples"
    );
    assert!(peak > 0, "decoded PCM is silent");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Dependency direction: only the CLI and the spatial ingest seam may link the
/// loader, and only the loader may link the declaration mirror. Any other
/// crate that grows a dependency on either one fails here, before a GPL
/// runtime plugin becomes a build edge. `abras-spatial` is that seam: it owns the
/// container demux and the decode loop so the CLI and the GUI share one copy.
#[test]
fn only_the_cli_may_depend_on_the_bridge() {
    let root = crate_dir().join("../..");
    let allowed = ["bridge_api", "abras-bridge", "abras-cli", "abras-spatial"];
    let mut offenders: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(root.join("crates")).expect("crates directory") {
        let entry = entry.expect("crate entry");
        if !entry.file_type().expect("file type").is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let manifest = entry.path().join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&manifest).expect("read manifest");
        let mut in_deps = false;
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("[dependencies.") {
                let dep = rest.trim_end_matches(']').trim();
                if (dep == "abras-bridge" || dep == "bridge_api")
                    && !allowed.contains(&name.as_str())
                {
                    offenders.push(format!("{name}: [{dep}]"));
                }
                in_deps = false;
                continue;
            }
            if t.starts_with('[') {
                in_deps = t.starts_with("[dependencies")
                    || t.starts_with("[dev-dependencies")
                    || t.starts_with("[build-dependencies");
                continue;
            }
            if !in_deps || t.is_empty() || t.starts_with('#') {
                continue;
            }
            let key = t.split('=').next().unwrap_or("").trim();
            if (key == "abras-bridge" || key == "bridge_api") && !allowed.contains(&name.as_str()) {
                offenders.push(format!("{name}: {t}"));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "bridge dependency leaked outside abras-cli/abras-bridge: {offenders:?}"
    );
    // The allowed direction must actually exist, or this test would keep
    // passing on a tree where the CLI silently lost the loader.
    let cli =
        std::fs::read_to_string(root.join("crates/abras-cli/Cargo.toml")).expect("CLI manifest");
    assert!(
        cli.lines()
            .any(|l| l.trim_start().starts_with("abras-bridge")),
        "abras-cli does not depend on abras-bridge"
    );
    // The same for the seam: a `abras-spatial` that lost the loader would push
    // the decode loop back into every caller.
    let atmos = std::fs::read_to_string(root.join("crates/abras-spatial/Cargo.toml"))
        .expect("abras-spatial manifest");
    assert!(
        atmos
            .lines()
            .any(|l| l.trim_start().starts_with("abras-bridge")),
        "abras-spatial does not depend on abras-bridge"
    );
}

/// The OAMD seam: the metadata a decoder hands back is enough to pan an
/// object. The mock declares Cartesian, exactly like the three real plugins,
/// so its event goes through the ADM conversion the production path will use.
#[test]
fn decoded_oamd_events_pan_onto_the_virtual_arrays() {
    let dir = plugin_dir_with(mock_library());
    let set = BridgeSet::discover(&dir);
    let lib = &set.loaded()[0];
    assert_eq!(
        lib.coordinate_format(),
        CoordinateFormat::Cartesian,
        "mock declares the same convention as the real plugins"
    );

    let mut decoder = lib.decoder();
    let batch = decoder.push_packet(&[], InputTransport::Raw, 0);
    assert!(batch.error_message.is_none(), "{:?}", batch.error_message);
    let frame = &batch.frames[0];
    let meta = &frame.metadata[0];
    let event = meta.events[0];
    assert!(event.has_pos);

    let (azimuth, elevation) = abras_pan::adm_cartesian_to_direction(event.pos);
    let gains = abras_pan::pan_object(
        &abras_pan::LAYOUT_916,
        azimuth,
        elevation,
        event.size,
        f64::from(event.gain_db),
    );
    let energy: f64 = gains.iter().map(|g| g * g).sum();
    let expected = 10f64.powf(f64::from(event.gain_db) / 10.0);
    assert!(
        (energy - expected).abs() < 1e-12,
        "panned energy {energy} must equal the OAMD gain ({expected})"
    );
    assert!(
        gains.iter().any(|g| *g > 0.0),
        "the event panned to no speaker"
    );
    // Size 0.3 must spread beyond a single speaker.
    let active = gains.iter().filter(|g| g.abs() > 1e-6).count();
    assert!(active > 1, "size spread collapsed to {active} speaker(s)");

    let _ = std::fs::remove_dir_all(&dir);
}
