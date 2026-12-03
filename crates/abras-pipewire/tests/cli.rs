//! CLI behaviour that must work with no server at all, plus the exact error a
//! missing server produces. Every run points the runtime dir at a private,
//! empty temp directory, so a bug that tried to contact the live session would
//! fail (and leave a socket behind) rather than attach to the operator's graph.

mod common;

use common::{
    ChildGuard, TempDir, isolate, run_bounded, wait_for_log, wait_for_path, wait_with_deadline,
};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_abras-pipewire");
const LIMIT: Duration = Duration::from_secs(20);

/// The smallest daemon that accepts client nodes: protocol-native carries the
/// connection, client-node exports `pw_stream` nodes, and access grants the
/// same-uid client permission to export them. No ALSA, no session manager, no
/// audio hardware is opened. Verified by bisection against PipeWire 1.6.12.
const MINIMAL_CONF: &str = r#"context.properties = {
    core.name = pipewire-0
    core.daemon = true
}
context.modules = [
    { name = libpipewire-module-protocol-native }
    { name = libpipewire-module-client-node }
    { name = libpipewire-module-access }
]
"#;

/// The `pipewire` daemon these tests start. `ABRAS_PIPEWIRE_BIN` overrides the
/// lookup; the daemon-backed test is `#[ignore]`d, and running it explicitly
/// (`--ignored`) makes a missing daemon a hard failure instead of a skip.
fn pipewire_bin() -> std::ffi::OsString {
    std::env::var_os("ABRAS_PIPEWIRE_BIN").unwrap_or_else(|| "pipewire".into())
}

/// True when the daemon resolves and answers `--version`.
fn pipewire_available() -> bool {
    Command::new(pipewire_bin())
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Guard for the `#[ignore]`d daemon test: running it explicitly with
/// `--ignored` states that the daemon is required, so a missing binary is a
/// hard failure naming the lookup and how to satisfy it — never a skip. Pure
/// over its argument so the policy is unit-testable without a daemon.
fn require_pipewire(available: bool) {
    if !available {
        panic!(
            "this test was run explicitly (--ignored) but the `pipewire` daemon is \
             unavailable: lookup via ABRAS_PIPEWIRE_BIN (else PATH) found no working \
             binary. Install PipeWire or put its directory on PATH."
        );
    }
}

#[test]
fn pipewire_policy_runs_when_the_daemon_is_available() {
    require_pipewire(true);
}

#[test]
#[should_panic(expected = "run explicitly (--ignored)")]
fn pipewire_policy_fails_hard_when_the_daemon_is_missing() {
    require_pipewire(false);
}

/// Ask the daemon's own control socket for its state, proving the live path
/// (not just a dry run) answers with real counters.
fn ipc_request(stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, line: &str) -> String {
    stream.write_all(line.as_bytes()).unwrap();
    stream.write_all(b"\n").unwrap();
    let mut reply = String::new();
    reader.read_line(&mut reply).unwrap();
    reply
}

/// Starts a private daemon, exports both nodes and drives the control socket.
///
/// Needs the `pipewire` binary (resolved via `ABRAS_PIPEWIRE_BIN`, else
/// `PATH`). The test is `#[ignore]`d so a plain `cargo test` never silently
/// skips it; run it with `cargo test -p abras-pipewire --test cli -- --ignored`
/// (or the release/CI step that does). Run that way a missing daemon is a hard
/// failure, never a skip.
#[test]
#[ignore = "starts a private PipeWire daemon; run with: cargo test -p abras-pipewire --test cli -- --ignored"]
fn a_private_server_gets_both_nodes_and_serves_the_control_socket() {
    require_pipewire(pipewire_available());
    let dir = TempDir::new("private-server");
    let conf = dir.path().join("abras-test.conf");
    std::fs::write(&conf, MINIMAL_CONF).expect("write minimal daemon config");
    let log_path = dir.path().join("daemon.log");
    let log = std::fs::File::create(&log_path).expect("daemon log");

    let mut daemon_command = Command::new(pipewire_bin());
    daemon_command.arg("-c").arg(&conf);
    daemon_command.env("PIPEWIRE_CONFIG_DIR", dir.path());
    // Level 3 is info: it prints the "Listening on" line used as the
    // readiness check below. Errors and warnings still go to the same log.
    daemon_command.env("PIPEWIRE_DEBUG", "3");
    daemon_command
        .stdout(Stdio::null())
        .stderr(Stdio::from(log));
    isolate(&mut daemon_command, dir.path());
    let daemon = daemon_command.spawn().expect("start private pipewire");
    let _daemon = ChildGuard(daemon);

    let socket = dir.path().join("pipewire-0");
    let started = wait_for_path(&socket, Duration::from_secs(10))
        && wait_for_log(&log_path, "Listening on", Duration::from_secs(10));
    if !started {
        let text = std::fs::read_to_string(&log_path).unwrap_or_default();
        panic!("private pipewire did not start; log:\n{text}");
    }

    let mut client_command = Command::new(BIN);
    client_command.args([
        "--connect",
        "--quit-after-ms",
        "1500",
        "--layout",
        "5.1",
        "--node-name",
        "abras-test-sink",
    ]);
    client_command.stdout(Stdio::piped()).stderr(Stdio::piped());
    isolate(&mut client_command, dir.path());
    let mut client = ChildGuard(client_command.spawn().expect("start client"));

    let control = dir.path().join(abras_pipewire::ipc::DEFAULT_SOCKET_FILE);
    assert!(
        wait_for_path(&control, Duration::from_secs(10)),
        "the live daemon did not bind its control socket"
    );
    let mut stream = UnixStream::connect(&control).expect("connect to control socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let reply = ipc_request(&mut stream, &mut reader, r#"{"v":1,"id":1,"cmd":"state"}"#);
    let value: serde_json::Value = serde_json::from_str(reply.trim_end()).unwrap();
    assert_eq!(value["ok"], true, "{reply}");
    assert_eq!(value["state"]["sample_rate"], 48_000, "{reply}");
    assert_eq!(value["state"]["renderer"], "plus", "{reply}");
    assert_eq!(value["state"]["quantum"], 1024, "{reply}");
    assert!(
        value["state"]["bypass_delay_samples"].as_u64().unwrap() > 0,
        "the 5.1 bypass path must report its alignment delay: {reply}"
    );
    assert!(
        value["state"]["crossfade_samples"].as_u64().unwrap() > 0,
        "the daemon must report the wet/dry ramp length before the first block: {reply}"
    );
    assert_eq!(value["state"]["rendered_blocks"], 0, "{reply}");
    assert!(
        value["state"]["level_match_db"].is_null(),
        "no audio means no fabricated level match: {reply}"
    );

    let reply = ipc_request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":2,"cmd":"set_ab_side","side":"b"}"#,
    );
    let value: serde_json::Value = serde_json::from_str(reply.trim_end()).unwrap();
    assert_eq!(value["state"]["ab_side"], "b", "{reply}");
    let reply = ipc_request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":3,"cmd":"set_match_gain_db","db":-6.0}"#,
    );
    let value: serde_json::Value = serde_json::from_str(reply.trim_end()).unwrap();
    assert_eq!(value["state"]["match_gain_db"], -6.0, "{reply}");
    drop(stream);

    let status = wait_with_deadline(&mut client.0, LIMIT);
    let stdout = client
        .0
        .stdout
        .take()
        .map(|mut pipe| {
            let mut text = String::new();
            use std::io::Read as _;
            let _ = pipe.read_to_string(&mut text);
            text
        })
        .unwrap_or_default();
    let stderr = client
        .0
        .stderr
        .take()
        .map(|mut pipe| {
            let mut text = String::new();
            use std::io::Read as _;
            let _ = pipe.read_to_string(&mut text);
            text
        })
        .unwrap_or_default();
    assert!(
        status.success(),
        "client exit {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status.code()
    );
    assert!(stdout.contains("pipewire: connected"), "{stdout}");
    assert!(stdout.contains("control:"), "{stdout}");
    assert!(
        !stdout.contains("4294967295"),
        "both streams must be created by the server:\n{stdout}"
    );
    assert!(stderr.is_empty(), "{stderr}");
}

#[test]
fn dry_run_prints_the_config_and_contacts_nothing() {
    let dir = TempDir::new("dry-run");
    // A runtime dir that does not exist: a dry run must not need one.
    let runtime = dir.path().join("no-such-runtime");
    let mut command = Command::new(BIN);
    command.args(["--layout", "5.1", "--quantum", "256"]);
    isolate(&mut command, &runtime);

    let output = run_bounded(command, LIMIT);
    assert!(
        output.status.success(),
        "exit {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        output.stdout,
        output.stderr
    );
    assert_eq!(output.stderr, "");
    for needle in [
        "dry run: no server contacted",
        "capture class:  Audio/Sink",
        "layout:         5.1 [FL FR FC LFE BL BR] mask=0x3f",
        "format:         F32P 48000 Hz, 6 ch, SPA positions [FL FR FC LFE RL RR]",
        "renderer:       plus (studio)",
        "node.latency:   256/48000 (5.333 ms)",
        "ring:           1024 frames (21.333 ms)",
    ] {
        assert!(
            output.stdout.contains(needle),
            "missing {needle:?} in\n{}",
            output.stdout
        );
    }
    assert!(!runtime.exists(), "dry run created its runtime dir");
}

#[test]
fn print_config_wins_over_connect_and_still_contacts_nothing() {
    let dir = TempDir::new("print-wins");
    let mut command = Command::new(BIN);
    command.args([
        "--connect",
        "--print-config",
        "--target",
        "alsa_output.test",
    ]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert!(output.status.success(), "stderr:\n{}", output.stderr);
    assert!(output.stdout.contains("dry run: no server contacted"));
    assert!(
        output
            .stdout
            .contains("target:         object `alsa_output.test`")
    );
    let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
    assert!(entries.is_empty(), "nodes were created in a dry run");
}

#[test]
fn connect_without_a_server_names_the_runtime_dir_and_exits_2() {
    let dir = TempDir::new("no-server");
    let mut command = Command::new(BIN);
    command.args(["--connect", "--quit-after-ms", "500"]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stderr.contains("no PipeWire server"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        output.stderr.contains(&dir.path().display().to_string()),
        "the error must name the runtime dir it tried; stderr:\n{}",
        output.stderr
    );
    assert!(!dir.path().join("pipewire-0").exists());
}

#[test]
fn a_bad_layout_fails_before_anything_else_and_lists_the_known_names() {
    let dir = TempDir::new("bad-layout");
    let mut command = Command::new(BIN);
    command.args(["--layout", "quadraphonic"]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stderr.contains("unknown layout `quadraphonic`"));
    assert!(output.stderr.contains("stereo"));
    assert!(output.stderr.contains("7.1.4"));
}

#[test]
fn dry_run_reports_the_selected_room_without_a_server() {
    let dir = TempDir::new("room-dry-run");
    let mut command = Command::new(BIN);
    command.args(["--room", "musikverein", "--print-config"]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    for needle in [
        "room:           musikverein (Vienna Musikverein, Grosser Saal), preset",
        "room quality:   preview",
        "room geometry:  48.80 x 19.10 x 17.75 m, V 15000 m3, T target 2.00 s",
    ] {
        assert!(
            output.stdout.contains(needle),
            "missing {needle:?} in\n{}",
            output.stdout
        );
    }
    assert!(
        !dir.path().join("pipewire-0").exists(),
        "the dry run contacted a server"
    );
}

#[test]
fn an_unknown_renderer_is_refused_and_exits_2() {
    let dir = TempDir::new("renderer-unknown");
    let mut command = Command::new(BIN);
    command.args(["--renderer", "reference", "--room", "musikverein"]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stderr.contains("unknown renderer `reference`"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        output.stderr.contains("expected: plus"),
        "the error must name the accepted renderer; stderr:\n{}",
        output.stderr
    );
}

#[test]
fn a_missing_room_json_is_exit_2_and_never_falls_back_to_the_preset() {
    let dir = TempDir::new("room-json-missing");
    let mut command = Command::new(BIN);
    command.args([
        "--room",
        "musikverein",
        "--room-json",
        "/nonexistent/abras-room.json",
    ]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output
            .stderr
            .contains("--room-json `/nonexistent/abras-room.json`"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        !output.stdout.contains("musikverein ("),
        "a failed --room-json must not report the preset as active:\n{}",
        output.stdout
    );
}

const TETRA_OBJ: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n";

#[test]
fn dry_run_reports_the_head_mesh_without_a_server() {
    let dir = TempDir::new("head-mesh-dry-run");
    let mesh = dir.path().join("head.obj");
    std::fs::write(&mesh, TETRA_OBJ).unwrap();
    let mut command = Command::new(BIN);
    command.args(["--head-mesh", mesh.to_str().unwrap(), "--print-config"]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert!(
        output.status.success(),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    let needle = format!("head mesh:      {}", mesh.display());
    assert!(
        output.stdout.contains(&needle),
        "missing {needle:?} in\n{}",
        output.stdout
    );
    assert!(
        !output.stdout.contains("measured head:  none"),
        "a scanned head is not the synthesized head:\n{}",
        output.stdout
    );
    assert!(
        !dir.path().join("pipewire-0").exists(),
        "the dry run contacted a server"
    );
}

#[test]
fn sofa_and_head_mesh_are_refused_together_and_exit_2() {
    let dir = TempDir::new("head-mesh-both");
    let mesh = dir.path().join("head.obj");
    std::fs::write(&mesh, TETRA_OBJ).unwrap();
    let mut command = Command::new(BIN);
    command.args([
        "--sofa",
        "/nonexistent/abras-subject.sofa",
        "--head-mesh",
        mesh.to_str().unwrap(),
    ]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output
            .stderr
            .contains("mutually exclusive head models; drop one"),
        "stderr:\n{}",
        output.stderr
    );
}

#[test]
fn an_unknown_renderer_with_a_head_mesh_is_refused_and_exits_2() {
    let dir = TempDir::new("head-mesh-unknown-renderer");
    let mesh = dir.path().join("head.obj");
    std::fs::write(&mesh, TETRA_OBJ).unwrap();
    let mut command = Command::new(BIN);
    command.args([
        "--renderer",
        "reference",
        "--head-mesh",
        mesh.to_str().unwrap(),
    ]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stderr.contains("unknown renderer `reference`"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        output.stderr.contains("expected: plus"),
        "the error must name the accepted renderer; stderr:\n{}",
        output.stderr
    );
}

/// The delivered PLY contract: a `.ply` head mesh is staged through the same
/// core mesh IO as the `abras` CLI to a temporary `.obj` before validation, so
/// `--print-config` exits 0 and names the staged path. A missing PLY file and
/// any other extension are refused.
#[test]
fn head_mesh_stages_ply_and_refuses_missing_and_other_formats() {
    // (a) A valid PLY is staged end-to-end through the real binary.
    let dir = TempDir::new("head-mesh-ply");
    let ply_path = dir.path().join("head.ply");
    let ply = "ply\n\
format ascii 1.0\n\
element vertex 4\n\
property float x\n\
property float y\n\
property float z\n\
element face 4\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n1 0 0\n0 1 0\n0 0 1\n\
3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n";
    std::fs::write(&ply_path, ply).expect("write PLY");
    let mut command = Command::new(BIN);
    command.args(["--head-mesh", ply_path.to_str().unwrap(), "--print-config"]);
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a PLY head mesh must stage and print; stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stdout.contains("abras-pipewire-head-mesh-") && output.stdout.contains(".obj"),
        "the dry run must name the staged OBJ; stdout:\n{}",
        output.stdout
    );

    // (b) A PLY path that does not exist is a read error naming the path.
    let dir = TempDir::new("head-mesh-missing-ply");
    let mut command = Command::new(BIN);
    command.args([
        "--head-mesh",
        "/nonexistent/abras-head.ply",
        "--print-config",
    ]);
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stderr.contains("cannot read head mesh"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        output.stderr.contains("/nonexistent/abras-head.ply"),
        "the error must name the path; stderr:\n{}",
        output.stderr
    );

    // (c) Any other extension is refused with the supported-format message.
    let dir = TempDir::new("head-mesh-stl");
    let stl_path = dir.path().join("head.stl");
    std::fs::write(&stl_path, b"solid head\nendsolid head\n").expect("write STL");
    let mut command = Command::new(BIN);
    command.args(["--head-mesh", stl_path.to_str().unwrap(), "--print-config"]);
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stderr.contains(".obj and .ply"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        output.stderr.contains("stl"),
        "the error must name the refused extension; stderr:\n{}",
        output.stderr
    );
}

/// The bundle-side half of the PLY contract: `head.head_mesh` is resolved and
/// hash-verified by the loader, applied as `SinkConfig::head_mesh`, staged to a
/// temporary `.obj` before validation, named by the dry run and removed on exit.
#[test]
fn a_bundle_supplied_ply_head_is_staged_printed_and_cleaned_up() {
    let dir = TempDir::new("bundle-head-ply");
    let ply = "ply\n\
format ascii 1.0\n\
element vertex 4\n\
property float x\n\
property float y\n\
property float z\n\
element face 4\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n1 0 0\n0 1 0\n0 0 1\n\
3 0 1 2\n3 0 1 3\n3 0 2 3\n3 1 2 3\n";
    std::fs::write(dir.path().join("head.ply"), ply).expect("write PLY");
    // SHA-256 of the exact fixture bytes above; the loader refuses a changed
    // asset, so this pins the pair.
    let sidecar = dir.path().join("bundle.json");
    std::fs::write(
        &sidecar,
        r#"{
  "schema": "abras-profile/2",
  "engine": {"mode": "three-d", "plus_cfg": {}},
  "head": {
    "source": "scan-bem",
    "head_mesh": {"path": "head.ply", "sha256": "c49170f5458adaf9e9bf59414c87c8a69eede454e2175ccb613a8dbe5c89e7da"}
  }
}"#,
    )
    .expect("write sidecar");

    let mut command = Command::new(BIN);
    command.args(["--bundle", sidecar.to_str().unwrap(), "--print-config"]);
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a bundle-supplied PLY head must stage and print; stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stdout.contains("engine.mode three-d"),
        "{}",
        output.stdout
    );
    let line = output
        .stdout
        .lines()
        .find_map(|line| line.strip_prefix("  head mesh:      "))
        .expect("the dry run names the applied head mesh")
        .trim();
    // The line names the file the bundle asked for and the temporary OBJ it was
    // staged into: the display path stays the user's PLY.
    let (display, staged) = line
        .split_once(" (staged as ")
        .expect("the dry run names the staged copy after the display path");
    let staged = staged
        .strip_suffix(')')
        .expect("the staged path is parenthesised")
        .trim();
    assert_eq!(
        display,
        dir.path().join("head.ply").display().to_string(),
        "the display path must stay the bundle-supplied PLY"
    );
    assert!(
        staged.contains("abras-pipewire-head-mesh-") && staged.ends_with(".obj"),
        "the dry run must name the staged OBJ, got `{staged}`"
    );
    assert!(
        !std::path::Path::new(staged).exists(),
        "the temporary OBJ `{staged}` must be removed when the daemon exits"
    );
}

/// The `--layout` freeze end to end: `engine.layout` is not a bundle parameter,
/// so a typed `--layout` survives a sidecar that states it. The env-gated
/// sabotage restores the pre-freeze conflict, proving the loader switch
/// discriminates.
#[test]
fn the_layout_freeze_survives_a_bundle_and_its_sabotage_restores_the_conflict() {
    let bundle = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bundle_plus_room.json");
    let dir = TempDir::new("bundle-layout-freeze");

    // Shipped behavior: the host layout wins; the bundle only reports stereo.
    let mut command = Command::new(BIN);
    command.args([
        "--bundle",
        bundle.to_str().unwrap(),
        "--layout",
        "7.1.4",
        "--print-config",
    ]);
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stdout.contains("layout:         7.1.4"),
        "the host --layout must win; stdout:\n{}",
        output.stdout
    );

    // Pre-freeze behavior: the same flags are a hard conflict.
    let mut command = Command::new(BIN);
    command.args([
        "--bundle",
        bundle.to_str().unwrap(),
        "--layout",
        "7.1.4",
        "--print-config",
    ]);
    command.env("ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_LAYOUT", "1");
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output
            .stderr
            .contains("--layout and the bundle's `engine.layout` both set this parameter"),
        "stderr:\n{}",
        output.stderr
    );
}

#[test]
fn custom_profile_is_refused_and_exits_2() {
    let dir = TempDir::new("custom-profile");
    let mut command = Command::new(BIN);
    command.args(["--profile", "custom", "--print-config"]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stderr.contains("--profile custom"),
        "stderr:\n{}",
        output.stderr
    );
    assert!(
        output.stderr.contains("not implemented"),
        "stderr:\n{}",
        output.stderr
    );
}

#[test]
fn tracking_flags_reach_the_dry_run() {
    let dir = TempDir::new("tracking-dry-run");
    let mut command = Command::new(BIN);
    command.args([
        "--tracking",
        "--tracking-addr",
        "127.0.0.1:0",
        "--tracking-stale-ms",
        "120",
        "--room",
        "musikverein",
        "--print-config",
    ]);
    isolate(&mut command, dir.path());

    let output = run_bounded(command, LIMIT);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output
            .stdout
            .contains("tracking:       opentrack 127.0.0.1:0 (stale 120 ms)"),
        "stdout:\n{}",
        output.stdout
    );

    let mut command = Command::new(BIN);
    command.args(["--print-config"]);
    isolate(&mut command, dir.path());
    let output = run_bounded(command, LIMIT);
    assert!(output.status.success());
    assert!(
        output.stdout.contains("tracking:       off"),
        "stdout:\n{}",
        output.stdout
    );
}

#[test]
fn tracking_with_bad_values_exits_2() {
    let cases: &[(&[&str], &str)] = &[
        (
            &["--tracking-addr", "not-an-addr"],
            "is not a socket address",
        ),
        (&["--tracking-stale-ms", "0"], "outside 10..=5000"),
        (&["--tracking-stale-ms", "5001"], "outside 10..=5000"),
        (&["--tracking"], "--tracking needs a room"),
    ];
    for &(args, needle) in cases {
        let dir = TempDir::new("tracking-refused");
        let mut command = Command::new(BIN);
        command.args(args).arg("--print-config");
        isolate(&mut command, dir.path());
        let output = run_bounded(command, LIMIT);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?} stdout:\n{}\nstderr:\n{}",
            output.stdout,
            output.stderr
        );
        assert!(
            output.stderr.contains(needle),
            "{args:?} stderr must name {needle:?}:\n{}",
            output.stderr
        );
    }
}

/// Write a minimal `abras-profile/2` sidecar whose `engine` block is `engine`.
fn engine_profile(dir: &TempDir, engine: serde_json::Value) -> std::path::PathBuf {
    let sidecar = dir.path().join("profile.json");
    let doc = serde_json::json!({
        "schema": "abras-profile/2",
        "engine": engine,
    });
    std::fs::write(&sidecar, serde_json::to_string_pretty(&doc).unwrap()).expect("write profile");
    sidecar
}

fn print_config(dir: &TempDir, args: &[&str]) -> common::Output {
    let mut command = Command::new(BIN);
    command.args(args).arg("--print-config");
    isolate(&mut command, dir.path());
    run_bounded(command, LIMIT)
}

/// `engine.xtc` is a render parameter, not a note: a bundle stating it must
/// print the same live-processor line as the equivalent `--xtc*` flags, and the
/// startup note must not call the block ignored.
#[test]
fn a_bundle_engine_xtc_projects_the_same_processor_line_as_the_flags() {
    let dir = TempDir::new("bundle-engine-xtc");
    let sidecar = engine_profile(
        &dir,
        serde_json::json!({
            "mode": "plus",
            "plus_cfg": {},
            "xtc": {
                "mode": "binaural",
                "span_deg": 17.5,
                "dist_m": 1.25,
                "reg_beta": 0.035,
                "bass_bypass": true,
                "bass_hz": 90.0,
                "osd": true,
                "hrir": "sphere",
            },
        }),
    );
    let profile = print_config(&dir, &["--bundle", sidecar.to_str().unwrap()]);
    assert_eq!(
        profile.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        profile.stdout,
        profile.stderr
    );
    let flags = print_config(
        &dir,
        &[
            "--xtc",
            "--xtc-span-deg",
            "17.5",
            "--xtc-dist-m",
            "1.25",
            "--xtc-reg-beta",
            "0.035",
            "--xtc-bass-hz",
            "90",
        ],
    );
    assert_eq!(
        flags.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        flags.stdout,
        flags.stderr
    );
    let processor_line = |text: &str| -> String {
        text.lines()
            .find(|line| line.trim_start().starts_with("processors:"))
            .unwrap_or_else(|| panic!("no processors line in:\n{text}"))
            .trim()
            .to_string()
    };
    assert_eq!(
        processor_line(&profile.stdout),
        processor_line(&flags.stdout),
        "profile:\n{}\nflags:\n{}",
        profile.stdout,
        flags.stdout
    );
    assert!(
        !profile.stderr.contains("engine.xtc"),
        "the applied block must not be called ignored; stderr:\n{}",
        profile.stderr
    );
}

/// A mode the live daemon has no path for is a typed refusal naming the key,
/// not a silently dropped canceller.
#[test]
fn a_bundle_engine_xtc_mode_the_daemon_cannot_run_is_refused_by_name() {
    let dir = TempDir::new("bundle-engine-xtc-refused");
    let sidecar = engine_profile(
        &dir,
        serde_json::json!({
            "mode": "plus",
            "plus_cfg": {},
            "xtc": {"mode": "stereo"},
        }),
    );
    let output = print_config(&dir, &["--bundle", sidecar.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(2), "stdout:\n{}", output.stdout);
    assert!(
        output.stderr.contains("engine.xtc.mode") && output.stderr.contains("stereo"),
        "stderr:\n{}",
        output.stderr
    );
}

/// The bundle loader has no `engine.xtc` conflict rule (abras-core has no
/// render contract for the block), so the daemon's own all-or-nothing refusal
/// must catch a typed `--xtc*` flag that states a different value than the
/// block, rather than letting the bundle silently overwrite the flag.
#[test]
fn a_typed_xtc_flag_that_disagrees_with_a_bundle_engine_xtc_is_refused() {
    let dir = TempDir::new("bundle-engine-xtc-conflict");
    let sidecar = engine_profile(
        &dir,
        serde_json::json!({
            "mode": "plus",
            "plus_cfg": {},
            "xtc": {"mode": "binaural", "span_deg": 17.5},
        }),
    );
    let output = print_config(
        &dir,
        &[
            "--bundle",
            sidecar.to_str().unwrap(),
            "--xtc",
            "--xtc-span-deg",
            "30",
        ],
    );
    assert_eq!(output.status.code(), Some(2), "stdout:\n{}", output.stdout);
    assert!(
        output.stderr.contains("--xtc-span-deg")
            && output.stderr.contains("engine.xtc")
            && output.stderr.contains("different values"),
        "stderr:\n{}",
        output.stderr
    );
}

/// Easy Mode writes the canceller into the profile and passes the same knobs
/// as flags (its start predates the daemon applying `engine.xtc`). The
/// duplicate statement is identical, so the bundle applies and the host starts.
#[test]
fn identical_xtc_flags_and_a_bundle_engine_xtc_are_accepted() {
    let dir = TempDir::new("bundle-engine-xtc-duplicate");
    let sidecar = engine_profile(
        &dir,
        serde_json::json!({
            "mode": "plus",
            "plus_cfg": {},
            "xtc": {
                "mode": "binaural",
                "span_deg": 17.5,
                "dist_m": 1.25,
                "reg_beta": 0.035,
                "bass_bypass": true,
                "bass_hz": 90.0,
            },
        }),
    );
    let output = print_config(
        &dir,
        &[
            "--bundle",
            sidecar.to_str().unwrap(),
            "--xtc",
            "--xtc-span-deg",
            "17.5",
            "--xtc-dist-m",
            "1.25",
            "--xtc-reg-beta",
            "0.035",
            "--xtc-bass-hz",
            "90",
        ],
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stdout.contains("xtc") && !output.stderr.contains("engine.xtc"),
        "stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
}
