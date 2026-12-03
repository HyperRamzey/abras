//! End-to-end tests for the control socket.
//!
//! Every socket lives in a fresh 0700 temp directory and is removed on drop;
//! no test resolves or touches the operator's runtime directory, and none
//! contacts PipeWire.

use abras_pipewire::ipc::{
    self, AbSide, ControlState, DaemonState, IpcServer, PoseState, TrackingSettings, XtcBuilder,
    XtcSpec,
};
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

static COUNTER: AtomicU32 = AtomicU32::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "abras-pw-ipc-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))
                .expect("chmod temp dir");
        }
        Self(path)
    }

    fn socket(&self) -> PathBuf {
        self.0.join("abras-pipewire.sock")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn state() -> DaemonState {
    DaemonState {
        sample_rate: 48_000,
        quantum: 1024,
        latency_samples: 48,
        renderer: "plus".to_string(),
        profile: "studio".to_string(),
        nupola_active: true,
        crossfade_samples: 240,
        ..DaemonState::default()
    }
}

fn connect(path: &Path) -> (UnixStream, BufReader<UnixStream>) {
    let stream = UnixStream::connect(path).expect("connect to the test socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    let reader = BufReader::new(stream.try_clone().expect("clone stream"));
    (stream, reader)
}

fn send(stream: &mut UnixStream, line: &str) {
    stream.write_all(line.as_bytes()).expect("write request");
    stream.write_all(b"\n").expect("write newline");
}

fn read_value(reader: &mut BufReader<UnixStream>) -> Value {
    let mut line = String::new();
    reader.read_line(&mut line).expect("read reply");
    assert!(!line.is_empty(), "server closed the socket");
    serde_json::from_str(line.trim_end()).expect("reply is JSON")
}

fn request(stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, line: &str) -> Value {
    send(stream, line);
    read_value(reader)
}

/// Read until a telemetry event satisfies `predicate`, or the deadline expires.
fn read_telemetry(
    reader: &mut BufReader<UnixStream>,
    limit: Duration,
    predicate: impl Fn(&Value) -> bool,
) -> Option<Value> {
    let start = Instant::now();
    while start.elapsed() < limit {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.is_empty() {
            return None;
        }
        let Ok(value) = serde_json::from_str::<Value>(line.trim_end()) else {
            continue;
        };
        if value.get("event").and_then(Value::as_str) == Some("telemetry") && predicate(&value) {
            return Some(value);
        }
    }
    None
}

#[test]
fn state_side_gain_pose_and_telemetry_round_trip_over_a_temp_socket() {
    let dir = TempDir::new("round-trip");
    let socket = dir.socket();
    let control = Arc::new(ControlState::new(state()));
    let server = IpcServer::start(&socket, control.clone()).expect("bind temp socket");
    assert!(socket.exists(), "server must bind its socket");

    let (mut stream, mut reader) = connect(&socket);

    let reply = request(&mut stream, &mut reader, r#"{"v":1,"id":1,"cmd":"state"}"#);
    assert_eq!(reply["ok"], true);
    assert_eq!(reply["id"], 1);
    assert_eq!(reply["state"]["sample_rate"], 48_000);
    assert_eq!(reply["state"]["renderer"], "plus");
    assert!(
        reply["state"]["level_match_db"].is_null(),
        "an unmeasured match is null, never 0 dB: {reply}"
    );
    assert_eq!(reply["state"]["bypass_delay_samples"], 0);
    assert_eq!(reply["state"]["rendered_blocks"], 0);
    assert_eq!(reply["state"]["crossfade_samples"], 240);

    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":2,"cmd":"set_ab_side","side":"b"}"#,
    );
    assert_eq!(reply["state"]["ab_side"], "b");
    assert_eq!(control.snapshot().ab_side, AbSide::B);

    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":3,"cmd":"set_match_gain_db","db":-6.0206}"#,
    );
    assert_eq!(reply["ok"], true);
    let gain = control.applied_gain();
    assert!(
        (gain - 0.5).abs() < 1e-4,
        "B at -6.0206 dB must halve the output, got {gain}"
    );

    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":4,"cmd":"set_match_gain_db","db":99}"#,
    );
    assert_eq!(reply["ok"], false);
    assert!(reply["error"].as_str().unwrap().contains("60"), "{reply}");
    assert!(
        (control.applied_gain() - 0.5).abs() < 1e-4,
        "a refused gain must not change the applied gain"
    );

    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":5,"cmd":"set_pose","x_cm":0.0,"y_cm":0.0,"z_cm":0.0,"yaw_deg":45.0,"pitch_deg":0.0,"roll_deg":0.0}"#,
    );
    assert_eq!(reply["ok"], true);
    // `state.pose` is the pose actually rendering, written from the renderer
    // each block; the request only stages into the one-slot mailbox.
    assert_eq!(reply["state"]["pose"]["yaw_deg"], 0.0, "{reply}");
    assert_eq!(reply["state"]["tracking"]["source"], "ipc");
    assert_eq!(
        control.take_pose().expect("the pose is staged"),
        PoseState {
            yaw_deg: 45.0,
            ..PoseState::default()
        }
        .to_pose()
    );
    assert_eq!(
        control.snapshot().pose,
        PoseState::default(),
        "an undrained mailbox must not claim to be rendering"
    );

    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":6,"cmd":"subscribe","hz":50}"#,
    );
    assert_eq!(reply["ok"], true);
    control.update(|state| state.blocks = 42);
    let event = read_telemetry(&mut reader, Duration::from_secs(2), |value| {
        value["state"]["blocks"] == 42
    })
    .expect("a subscribed client must receive a real counter");
    assert_eq!(event["v"], 1);
    assert_eq!(event["state"]["sample_rate"], 48_000);
    assert!(
        event["state"].get("id").is_none(),
        "events carry no reply id"
    );

    server.stop();
    assert!(!socket.exists(), "stop must unlink the socket");
}

#[test]
fn set_tracking_echoes_the_startup_endpoint_and_refuses_a_repoint() {
    let dir = TempDir::new("tracking-echo");
    let socket = dir.socket();
    let settings = TrackingSettings::bound("127.0.0.1:0", 250);
    let control = Arc::new(ControlState::new_with_tracking(
        DaemonState::default(),
        settings,
    ));
    let server = IpcServer::start(&socket, control).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    // The bound tracker starts enabled; disabling with the echoed endpoint
    // succeeds and the reply carries the new tracking block.
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":1,"cmd":"set_tracking","enabled":false,"addr":"127.0.0.1:0","stale_ms":250}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["state"]["tracking"]["enabled"], false);
    assert_eq!(reply["state"]["tracking"]["source"], "none");
    assert_eq!(reply["state"]["tracking"]["addr"], "127.0.0.1:0");
    assert_eq!(reply["state"]["tracking"]["stale_ms"], 250);

    // A different endpoint is refused by name and changes nothing...
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":2,"cmd":"set_tracking","enabled":true,"addr":"127.0.0.1:9","stale_ms":250}"#,
    );
    assert_eq!(reply["ok"], false, "{reply}");
    assert!(
        reply["error"]
            .as_str()
            .unwrap()
            .contains("fixed at startup"),
        "{reply}"
    );

    // ...so re-enabling with the startup endpoint is still accepted.
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":3,"cmd":"set_tracking","enabled":true,"addr":"127.0.0.1:0","stale_ms":250}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["state"]["tracking"]["enabled"], true);
    assert_eq!(reply["state"]["tracking"]["source"], "opentrack");
    server.stop();
}

#[test]
fn an_ipc_recenter_is_accepted_and_round_trips_over_the_socket() {
    let dir = TempDir::new("recenter");
    let socket = dir.socket();
    let settings = TrackingSettings::bound("127.0.0.1:0", 250);
    let control = Arc::new(ControlState::new_with_tracking(
        DaemonState::default(),
        settings,
    ));
    let server = IpcServer::start(&socket, control.clone()).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    // The reply is the standard snapshot and means "accepted for the next
    // render block", never "rendered"; the mailbox is one-shot.
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":7,"cmd":"recenter"}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["id"], 7);
    assert_eq!(reply["state"]["tracking"]["enabled"], true);
    assert!(control.take_recenter(), "the daemon staged the recenter");
    assert!(!control.take_recenter(), "the recenter is one-shot");

    // A bound but disabled pump is refused with the contract text and stages
    // nothing.
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":8,"cmd":"set_tracking","enabled":false,"addr":"127.0.0.1:0","stale_ms":250}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":9,"cmd":"recenter"}"#,
    );
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(
        reply["error"],
        "tracking is disabled; enable it before recentering"
    );
    assert!(
        !control.take_recenter(),
        "a refused recenter stages nothing"
    );

    // A daemon that never bound the pump names the startup flag.
    let unbound_dir = TempDir::new("recenter-unbound");
    let unbound_socket = unbound_dir.socket();
    let unbound = Arc::new(ControlState::new(DaemonState::default()));
    let unbound_server = IpcServer::start(&unbound_socket, unbound).expect("bind temp socket");
    let (mut unbound_stream, mut unbound_reader) = connect(&unbound_socket);
    let reply = request(
        &mut unbound_stream,
        &mut unbound_reader,
        r#"{"v":1,"id":10,"cmd":"recenter"}"#,
    );
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(
        reply["error"],
        "tracking was not enabled at startup; restart with --tracking"
    );
    server.stop();
    unbound_server.stop();
}

#[test]
fn a_foreign_version_is_refused_without_killing_the_connection() {
    let dir = TempDir::new("version");
    let socket = dir.socket();
    let control = Arc::new(ControlState::new(state()));
    let server = IpcServer::start(&socket, control).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    let reply = request(&mut stream, &mut reader, r#"{"v":2,"id":1,"cmd":"state"}"#);
    assert_eq!(reply["ok"], false);
    let error = reply["error"].as_str().unwrap();
    assert!(error.contains("version 2"), "{error}");
    assert!(error.contains("version 1"), "{error}");

    // The same connection still speaks version 1.
    let reply = request(&mut stream, &mut reader, r#"{"v":1,"id":2,"cmd":"state"}"#);
    assert_eq!(reply["ok"], true);
    assert_eq!(reply["id"], 2);

    server.stop();
}

#[test]
fn a_live_socket_is_never_replaced_and_a_stale_one_is() {
    let dir = TempDir::new("ownership");
    let socket = dir.socket();
    let control = Arc::new(ControlState::new(state()));
    let first = IpcServer::start(&socket, control.clone()).expect("first server");

    let second = IpcServer::start(&socket, control.clone());
    assert!(
        matches!(second, Err(ipc::IpcError::AlreadyRunning(_))),
        "a second daemon must not steal the socket"
    );
    assert!(socket.exists());
    // The first server is still the one answering.
    let (mut stream, mut reader) = connect(&socket);
    assert_eq!(
        request(&mut stream, &mut reader, r#"{"v":1,"cmd":"state"}"#)["ok"],
        true
    );
    drop(stream);
    first.stop();

    // A socket file with no listener is stale and may be replaced.
    let _listener = UnixListener::bind(&socket).expect("recreate a socket file");
    drop(_listener);
    assert!(
        socket.exists(),
        "dropping a listener leaves the file behind"
    );
    let replacement = IpcServer::start(&socket, control).expect("replace a stale socket");
    replacement.stop();
}

#[test]
fn an_overlong_line_is_refused_and_the_connection_survives() {
    let dir = TempDir::new("overlong");
    let socket = dir.socket();
    let control = Arc::new(ControlState::new(state()));
    let server = IpcServer::start(&socket, control).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    let mut line = vec![b'x'; ipc::MAX_LINE_BYTES + 64];
    line.push(b'\n');
    stream.write_all(&line).expect("write overlong line");
    let reply = read_value(&mut reader);
    assert_eq!(reply["ok"], false);
    assert!(
        reply["error"].as_str().unwrap().contains("exceeds"),
        "{reply}"
    );

    let reply = request(&mut stream, &mut reader, r#"{"v":1,"cmd":"state"}"#);
    assert_eq!(
        reply["ok"], true,
        "the connection must survive one bad line"
    );
    server.stop();
}

/// The live `set_xtc` design path a real daemon attaches: the sphere model with
/// the four wire knobs.
struct SphereXtcBuilder;

impl XtcBuilder for SphereXtcBuilder {
    fn build(&self, spec: &XtcSpec) -> Result<abras_core::xtc::XtcProcessor, String> {
        let mut cfg = abras_core::xtc::XtcConfig {
            sample_rate: 48_000.0,
            span_deg: spec.span_deg,
            dist_m: spec.dist_m,
            reg_beta: spec.reg_beta,
            bass_hz: spec.bass_hz,
            ..abras_core::xtc::XtcConfig::default()
        };
        if cfg.bass_hz == 0.0 {
            // X8 latency carrier: at 48 kHz the whole legal 0.2..=4.0 m range
            // is covered by `taps / 2 = 1024`, so the real sphere design never
            // moves its modeling delay. `bass_hz: 0` asks the stand-in builder
            // to add one hop, so the wire refusal (code included) is exercised.
            let base = abras_core::xtc::XtcProcessor::from_sphere(&cfg)
                .map_err(|error| error.to_string())?
                .latency_samples();
            cfg.modeling_delay_samples = Some(base + 98);
        }
        abras_core::xtc::XtcProcessor::from_sphere(&cfg).map_err(|error| error.to_string())
    }
}

/// X8: a `set_xtc` document round-trips over a real socket. The reply reports
/// the canceller still rendering (the staged one installs on the next block),
/// the render drain's publish moves `state.xtc` to the new design, and a
/// latency-moving document is refused with its relay code and stages nothing.
/// Red under `ABRAS_SABOTAGE_PIPEWIRE_XTC_PUBLISH_EARLY=1`.
#[test]
fn set_xtc_round_trips_over_a_temp_socket() {
    let dir = TempDir::new("set-xtc");
    let socket = dir.socket();
    let startup = XtcSpec {
        span_deg: 20.0,
        dist_m: 0.9,
        reg_beta: 0.02,
        bass_hz: 120.0,
    };
    let latency = abras_core::xtc::XtcProcessor::from_sphere(&abras_core::xtc::XtcConfig {
        sample_rate: 48_000.0,
        span_deg: startup.span_deg,
        dist_m: startup.dist_m,
        reg_beta: startup.reg_beta,
        bass_hz: startup.bass_hz,
        ..abras_core::xtc::XtcConfig::default()
    })
    .expect("the startup design")
    .latency_samples();
    let control = Arc::new(ControlState::new(state()));
    control.attach_xtc(
        Arc::new(SphereXtcBuilder),
        abras_core::profile_bundle::ExplicitSources::new(),
        Some(startup),
        latency,
    );
    let server = IpcServer::start(&socket, control.clone()).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    // Attach published the startup design, so the wire reports what renders.
    let reply = request(&mut stream, &mut reader, r#"{"v":1,"id":1,"cmd":"state"}"#);
    assert_eq!(reply["state"]["xtc"]["span_deg"], 20.0, "{reply}");
    assert_eq!(reply["state"]["xtc"]["generation"], 0, "{reply}");

    // A live document stages; the reply still reports the rendering design.
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":2,"cmd":"set_xtc","span_deg":30.0,"dist_m":0.9,"reg_beta":0.02,"bass_hz":120.0}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(
        reply["state"]["xtc"]["span_deg"], 20.0,
        "an accepted set_xtc only stages; the wire must not claim it is rendering: {reply}"
    );
    assert_eq!(reply["state"]["xtc"]["generation"], 0, "{reply}");

    // The render drain installs the candidate and publishes the new design.
    let staged = control.take_xtc().expect("the candidate is staged");
    assert_eq!(staged.report().span_deg, 30.0);
    control.publish_xtc(&staged);
    let reply = request(&mut stream, &mut reader, r#"{"v":1,"id":3,"cmd":"state"}"#);
    assert_eq!(reply["state"]["xtc"]["span_deg"], 30.0, "{reply}");
    assert_eq!(reply["state"]["xtc"]["generation"], 1, "{reply}");
    assert_eq!(
        reply["state"]["xtc"]["latency_samples"].as_u64(),
        Some(latency as u64),
        "{reply}"
    );

    // A document that moves the modeling delay is refused with its code and
    // stages nothing: the relay contract forbids a PDC change without
    // reactivation. (`bass_hz: 0` is this stand-in builder's latency carrier,
    // see `SphereXtcBuilder`.)
    let reply = request(
        &mut stream,
        &mut reader,
        r#"{"v":1,"id":4,"cmd":"set_xtc","span_deg":30.0,"dist_m":0.9,"reg_beta":0.02,"bass_hz":0.0}"#,
    );
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(
        reply["code"], "latency_change_requires_reactivate",
        "{reply}"
    );
    assert!(
        control.take_xtc().is_none(),
        "a refused change must stage nothing"
    );

    // A malformed document is refused at parse time, before any design runs:
    // the typed `malformed request: ...` message names the offending field and
    // carries no error code (a builder refusal would be a plain/coded error
    // instead, so the prefix is what pins the refusal to the parser). The
    // parse-layer red leg is daemon-core's
    // `set_xtc_parses_a_full_document_and_rejects_bad_knobs` under
    // `ABRAS_SABOTAGE_PIPEWIRE_XTC_RANGE=1`; that switch is `cfg(test)`-only,
    // so it cannot perturb this integration test (which links a non-`cfg(test)`
    // daemon-core). The socket-level red leg in this test is
    // `ABRAS_SABOTAGE_PIPEWIRE_XTC_PUBLISH_EARLY=1` above.
    for (id, line, field) in [
        (
            5,
            r#"{"v":1,"id":5,"cmd":"set_xtc","span_deg":20.0,"reg_beta":0.02,"bass_hz":120.0}"#,
            "dist_m",
        ),
        (
            6,
            r#"{"v":1,"id":6,"cmd":"set_xtc","span_deg":"wide","dist_m":0.9,"reg_beta":0.02,"bass_hz":120.0}"#,
            "span_deg",
        ),
        (
            7,
            r#"{"v":1,"id":7,"cmd":"set_xtc","span_deg":0.5,"dist_m":0.9,"reg_beta":0.02,"bass_hz":120.0}"#,
            "span_deg",
        ),
    ] {
        let reply = request(&mut stream, &mut reader, line);
        assert_eq!(reply["ok"], false, "id {id}: {reply}");
        assert!(
            reply.get("code").is_none(),
            "id {id}: a parse refusal is the plain typed error, not a coded one: {reply}"
        );
        let error = reply["error"].as_str().unwrap_or_default();
        assert!(
            error.starts_with("malformed request: "),
            "id {id}: the refusal must be the typed parse error: {reply}"
        );
        assert!(
            error.contains(field),
            "id {id}: the malformed error must name `{field}`: {reply}"
        );
    }
    assert!(
        control.take_xtc().is_none(),
        "a malformed document must stage nothing"
    );
    // The published design did not move because of the refusals.
    assert_eq!(control.snapshot().xtc.unwrap().span_deg, 30.0);

    // Two edits staged before a drain: the one-slot mailbox keeps the latest,
    // so the stale generation is refused rather than attached behind it.
    for (id, span) in [(8, 35.0), (9, 45.0)] {
        let line = format!(
            r#"{{"v":1,"id":{id},"cmd":"set_xtc","span_deg":{span},"dist_m":0.9,"reg_beta":0.02,"bass_hz":120.0}}"#
        );
        let reply = request(&mut stream, &mut reader, &line);
        assert_eq!(reply["ok"], true, "id {id}: {reply}");
    }
    let latest = control.take_xtc().expect("the latest candidate is staged");
    assert_eq!(
        latest.report().span_deg,
        45.0,
        "the stale generation-2 candidate must be dropped, never attached"
    );
    assert!(
        control.take_xtc().is_none(),
        "nothing stale may remain behind the latest candidate"
    );
    control.publish_xtc(&latest);
    let reply = request(&mut stream, &mut reader, r#"{"v":1,"id":10,"cmd":"state"}"#);
    assert_eq!(reply["state"]["xtc"]["span_deg"], 45.0, "{reply}");
    assert_eq!(reply["state"]["xtc"]["generation"], 3, "{reply}");

    server.stop();
}

#[test]
fn malformed_lines_get_an_error_and_do_not_change_state() {
    let dir = TempDir::new("malformed");
    let socket = dir.socket();
    let control = Arc::new(ControlState::new(state()));
    let server = IpcServer::start(&socket, control.clone()).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    for bad in ["not json", "[]", r#"{"v":1,"cmd":"nope"}"#] {
        let reply = request(&mut stream, &mut reader, bad);
        assert_eq!(reply["ok"], false, "{bad}");
    }
    assert_eq!(control.snapshot().ab_side, AbSide::A);
    assert_eq!(control.snapshot().match_gain_db, 0.0);
    server.stop();
}
