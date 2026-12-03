//! End-to-end tests for the version-2 relay plane over real Unix sockets.
//!
//! These exercise the daemon side the plugin shell will talk to: the
//! `relay_hello` handshake, negotiation gating, the runtime selector, the
//! `relay_stats`/`meter` events of an open relay session, keepalive, and the
//! named refusals. Every socket lives in a fresh 0700 temp directory and is
//! removed on drop; no test resolves the operator's runtime directory and none
//! contacts PipeWire. The chain is the offline Plus renderer.

use abras_core::dsp::MASK_STEREO;
use abras_core::plus::{Renderer, RendererMode};
use abras_pipewire::config::SinkConfig;
use abras_pipewire::ipc::{
    self, ControlState, DaemonState, IpcServer, PCM_FEED_FRAMES, PcmFeed, PcmServer,
};
use abras_pipewire::relay::{RelayState, Selector, renderer_latency};
use abras_relay_protocol::frame::{FrameHeader, FrameKind};
use abras_relay_protocol::ppm::PPM_TYPE_II_DB_PER_S;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

static COUNTER: AtomicU32 = AtomicU32::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "abras-pw-relay-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))
                .expect("chmod temp dir");
        }
        Self(path)
    }

    fn control(&self) -> PathBuf {
        self.0.join("abras-pipewire.sock")
    }

    fn pcm(&self) -> PathBuf {
        ipc::pcm_socket_path(&self.control())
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
        latency_samples: 0,
        renderer: "plus".to_string(),
        profile: "studio".to_string(),
        ..DaemonState::default()
    }
}

fn control() -> Arc<ControlState> {
    Arc::new(ControlState::new(state()))
}

/// A relay plane with no selectable chain, for the pure wire tests.
fn bare_relay() -> Arc<RelayState> {
    RelayState::from_snapshot(48_000, 1024, 721)
}

/// The offline Plus chain and the selector that owns it. The reported latency
/// is the engine latency of the binaural renderer.
fn plus_selector(rate: u32) -> Arc<Selector> {
    let cfg = SinkConfig {
        renderer: RendererMode::Plus,
        sample_rate: rate,
        ..SinkConfig::default()
    };
    let renderer = Arc::new(Mutex::new(Renderer::new(
        RendererMode::Plus,
        cfg.plus_cfg(),
        MASK_STEREO,
        rate,
    )));
    Arc::new(Selector::new(cfg, None, None, MASK_STEREO, renderer, 0))
}

/// A relay plane whose selector can actually rebuild the chain at runtime.
fn chain_relay(rate: u32, quantum: u32, latency_samples: u32) -> Arc<RelayState> {
    RelayState::new(rate, quantum, latency_samples, Some(plus_selector(rate)))
}

fn connect(path: &Path) -> (UnixStream, BufReader<UnixStream>) {
    let stream = UnixStream::connect(path).expect("connect to the test socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .expect("read timeout");
    let reader = BufReader::new(stream.try_clone().expect("clone stream"));
    (stream, reader)
}

fn send_line(stream: &mut UnixStream, line: &str) {
    stream.write_all(line.as_bytes()).expect("write request");
    stream.write_all(b"\n").expect("write newline");
}

/// Read one newline-terminated line from the PCM socket without buffering, so
/// the handshake read cannot hold a clone of the connection open (a lingering
/// clone would keep the daemon-side session alive after the test drops it).
fn read_line_raw(stream: &mut UnixStream) -> String {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) if byte[0] == b'\n' => break,
            Ok(_) => line.push(byte[0]),
            Err(error) => panic!("read handshake reply: {error}"),
        }
    }
    String::from_utf8(line).expect("handshake reply is UTF-8")
}

/// Read lines until `predicate` matches, or the deadline expires. Event
/// streams and replies share the socket, so callers match on `id` or `event`.
fn read_until(
    reader: &mut BufReader<UnixStream>,
    limit: Duration,
    mut predicate: impl FnMut(&Value) -> bool,
) -> Option<Value> {
    let start = Instant::now();
    while start.elapsed() < limit {
        // `read_line` blocks for at most the socket's SO_RCVTIMEO, which
        // `connect` sets to the fixed 180 s handshake timeout. Bound each read
        // by what is left of this call's budget, so a reply that never comes
        // fails this helper at `limit` instead of `limit + 180 s`.
        let remaining = limit.saturating_sub(start.elapsed());
        reader
            .get_ref()
            .set_read_timeout(Some(remaining.max(Duration::from_millis(1))))
            .expect("set per-read timeout");
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.is_empty() {
            return None;
        }
        let Ok(value) = serde_json::from_str::<Value>(line.trim_end()) else {
            continue;
        };
        if predicate(&value) {
            return Some(value);
        }
    }
    None
}

/// Send one request and read its reply by `id`, skipping any event lines.
fn request(
    stream: &mut UnixStream,
    reader: &mut BufReader<UnixStream>,
    id: u64,
    line: &str,
) -> Value {
    send_line(stream, line);
    read_until(reader, Duration::from_secs(2), |value| {
        value.get("id").and_then(Value::as_u64) == Some(id)
    })
    .unwrap_or_else(|| panic!("no reply with id {id}"))
}

fn hello(stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, id: u64) -> Value {
    request(
        stream,
        reader,
        id,
        &format!(r#"{{"v":2,"id":{id},"cmd":"relay_hello","protocol":2}}"#),
    )
}

/// Send a `set_room`/`set_head` command and read its reply. The target has its
/// own `target` key; `id` stays the integer request-correlation key.
fn select(stream: &mut UnixStream, reader: &mut BufReader<UnixStream>, line: &str) -> Value {
    send_line(stream, line);
    // A Plus room switch rebuilds the renderer, including the room's late
    // field; in the debug test build that is tens of seconds, so the wire
    // deadline must not be the 2 s used for pure control replies.
    read_until(reader, Duration::from_secs(180), |value| {
        value.get("active").is_some() || value.get("code").is_some()
    })
    .unwrap_or_else(|| panic!("no selector reply for {line}"))
}

/// Open a version-2 relay PCM session and return the stream plus its reply.
fn open_relay(
    dir: &TempDir,
    rate: u32,
    pre_roll_frames: u32,
    block_frames: u32,
) -> (UnixStream, Value) {
    let mut stream = UnixStream::connect(dir.pcm()).expect("connect to the test pcm socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .expect("read timeout");
    send_line(
        &mut stream,
        &format!(
            r#"{{"v":2,"cmd":"pcm_open","mode":"relay","rate":{rate},"channels":2,"format":"f32le","pre_roll_frames":{pre_roll_frames},"block_frames":{block_frames}}}"#
        ),
    );
    let reply = serde_json::from_str(&read_line_raw(&mut stream)).expect("handshake reply is JSON");
    (stream, reply)
}

fn assert_named_error(reply: &Value, code: &str) {
    assert_eq!(reply["ok"], false, "{reply}");
    assert_eq!(reply["code"], code, "{reply}");
    assert!(
        reply["error"].as_str().is_some_and(|text| !text.is_empty()),
        "a named error also carries a human message: {reply}"
    );
}

#[test]
fn hello_negotiates_version_two_and_reports_the_chain() {
    let dir = TempDir::new("hello");
    let socket = dir.control();
    let server =
        IpcServer::start_with_relay(&socket, control(), bare_relay()).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    let reply = hello(&mut stream, &mut reader, 1);
    assert_eq!(reply["v"], 2);
    assert_eq!(reply["ok"], true);
    assert_eq!(reply["relay"]["protocol"], 2);
    assert_eq!(
        reply["relay"]["rates"],
        json!([48_000]),
        "the advertised set is what the configured chain can build"
    );
    assert_eq!(reply["relay"]["max_payload_bytes"], 65_536);
    assert_eq!(reply["relay"]["latency_samples"], 721);
    assert_eq!(reply["relay"]["session"], "free");
    for feature in ["meters", "selector", "relay"] {
        assert!(
            reply["relay"]["features"]
                .as_array()
                .is_some_and(|list| list.iter().any(|value| value == feature)),
            "feature {feature} missing: {reply}"
        );
    }

    // Version 1 cannot express the relay plane; it is refused by name while
    // the connection stays usable.
    let reply = request(
        &mut stream,
        &mut reader,
        2,
        r#"{"v":1,"id":2,"cmd":"relay_hello","protocol":2}"#,
    );
    assert_named_error(&reply, "protocol_error");
    let reply = hello(&mut stream, &mut reader, 3);
    assert_eq!(reply["ok"], true, "the connection survives one refusal");
    server.stop();
}

#[test]
fn relay_commands_require_negotiation() {
    let dir = TempDir::new("negotiation");
    let socket = dir.control();
    let server =
        IpcServer::start_with_relay(&socket, control(), bare_relay()).expect("bind temp socket");
    let (mut stream, mut reader) = connect(&socket);

    // `ABRAS_SABOTAGE_PIPEWIRE_RELAY_NOT_NEGOTIATED=1` lets this through and
    // makes this assertion the red leg.
    let reply = request(
        &mut stream,
        &mut reader,
        1,
        r#"{"v":2,"id":1,"cmd":"relay_stats","hz":5}"#,
    );
    assert_named_error(&reply, "not_negotiated");

    let reply = hello(&mut stream, &mut reader, 2);
    assert_eq!(reply["ok"], true);
    let reply = request(
        &mut stream,
        &mut reader,
        3,
        r#"{"v":2,"id":3,"cmd":"relay_stats","hz":5}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    server.stop();
}

#[test]
fn list_sources_reports_and_set_room_applies_the_selection() {
    let dir = TempDir::new("selector");
    let socket = dir.control();
    let relay = chain_relay(48_000, 1024, 0);
    let ipc =
        IpcServer::start_with_relay(&socket, control(), relay.clone()).expect("bind temp socket");
    let pcm_feed = PcmFeed::new(PCM_FEED_FRAMES);
    let pcm = PcmServer::start_with_relay(&dir.pcm(), pcm_feed, 48_000, relay.clone())
        .expect("bind temp pcm socket");

    let (mut stream, mut reader) = connect(&socket);
    assert_eq!(hello(&mut stream, &mut reader, 1)["ok"], true);

    let reply = request(
        &mut stream,
        &mut reader,
        2,
        r#"{"v":2,"id":2,"cmd":"list_sources"}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["sources"]["rooms"][0]["id"], "anechoic");
    assert_eq!(reply["sources"]["rooms"][0]["label"], "Anechoic");
    assert!(
        reply["sources"]["rooms"]
            .as_array()
            .is_some_and(|rooms| rooms.iter().any(|room| room["id"] == "control-room")),
        "the shoebox presets are selectable: {reply}"
    );
    assert_eq!(reply["sources"]["heads"][0]["id"], "synthesized");
    assert_eq!(reply["sources"]["heads"][0]["kind"], "synth");

    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":10,"cmd":"set_room","target":"no-such-room"}"#,
    );
    assert_named_error(&reply, "unknown_room");
    assert_eq!(reply["id"], 10, "correlation survives a selector refusal");
    assert_eq!(relay.generation(), 0, "a refused switch changes nothing");

    // The legacy shape put the target in `id`. It is ambiguous with request
    // correlation and must be refused by name, not silently accepted.
    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":"control-room","cmd":"set_room"}"#,
    );
    assert_named_error(&reply, "protocol_error");
    assert!(
        reply["error"]
            .as_str()
            .is_some_and(|text| text.contains("integer request id") && text.contains("target")),
        "the legacy shape is refused with a precise message: {reply}"
    );
    assert_eq!(relay.generation(), 0);

    // An alias is not an id: `control` parses to the canonical `control-room`,
    // which is not the string the reply may echo back, so it is refused. (A
    // distinct room such as `studio` is of course accepted.)
    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":12,"cmd":"set_room","target":"control"}"#,
    );
    assert_named_error(&reply, "unknown_room");
    assert_eq!(reply["id"], 12);

    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":13,"cmd":"set_room","target":"control-room"}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["id"], 13, "the reply echoes the request id");
    assert_eq!(reply["active"]["room"], "control-room");
    assert_eq!(reply["active"]["generation"], 1);
    let expected_latency = {
        let cfg = SinkConfig::default();
        renderer_latency(&Renderer::new(
            RendererMode::Plus,
            cfg.plus_cfg(),
            MASK_STEREO,
            48_000,
        ))
    };
    assert_eq!(
        reply["active"]["latency_samples"],
        u64::from(expected_latency),
        "the Plus chain reports its engine latency"
    );
    assert_eq!(relay.generation(), 1);

    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":14,"cmd":"set_head","target":"sofa:missing.sofa"}"#,
    );
    assert_named_error(&reply, "unknown_head");
    assert_eq!(reply["id"], 14);

    // A switch under an open session cannot change PDC: refused by name, and
    // the open session is untouched.
    let (pcm_stream, open) = open_relay(&dir, 48_000, 960, 512);
    assert_eq!(open["ok"], true, "{open}");
    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":15,"cmd":"set_room","target":"theater"}"#,
    );
    assert_named_error(&reply, "latency_change_requires_reactivate");
    assert_eq!(reply["id"], 15);
    assert_eq!(relay.generation(), 1);
    assert_eq!(relay.current().expect("session still open").id, 1);

    drop(pcm_stream);
    let start = Instant::now();
    while relay.session_busy() && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !relay.session_busy(),
        "closing the stream releases the session"
    );

    // The post-session switch has to prove that `set_room` applies and bumps
    // the generation again; it does not need a second full shoebox synthesis.
    // Selecting anechoic rebuilds the cheap no-room chain (the preset bake was
    // already exercised by the control-room switch above), which keeps this
    // wire test well inside a two-minute budget in the debug test build.
    let reply = select(
        &mut stream,
        &mut reader,
        r#"{"v":2,"id":16,"cmd":"set_room","target":"anechoic"}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");
    assert_eq!(reply["id"], 16);
    assert_eq!(reply["active"]["room"], "anechoic");
    assert_eq!(reply["active"]["generation"], 2);
    ipc.stop();
    pcm.stop();
}

#[test]
fn relay_stats_and_meter_events_follow_the_open_session() {
    let dir = TempDir::new("events");
    let socket = dir.control();
    let relay = chain_relay(48_000, 1024, 721);
    let ipc =
        IpcServer::start_with_relay(&socket, control(), relay.clone()).expect("bind temp socket");
    let pcm = PcmServer::start_with_relay(
        &dir.pcm(),
        PcmFeed::new(PCM_FEED_FRAMES),
        48_000,
        relay.clone(),
    )
    .expect("bind temp pcm socket");

    let (mut stream, mut reader) = connect(&socket);
    assert_eq!(hello(&mut stream, &mut reader, 1)["ok"], true);

    let (mut pcm_stream, open) = open_relay(&dir, 48_000, 960, 512);
    assert_eq!(open["v"], 2);
    assert_eq!(open["pcm"]["rate"], 48_000);
    assert_eq!(open["pcm"]["channels"], 2);
    assert_eq!(open["pcm"]["format"], "f32le");
    assert_eq!(open["pcm"]["max_payload_bytes"], 65_536);
    assert_eq!(
        open["pcm"]["pre_roll_frames"], 2_304,
        "a 960-frame request is clamped up to the 64-frame-grid lower bound"
    );
    assert_eq!(open["pcm"]["latency_samples"], 721);
    assert_eq!(
        open["pcm"]["pdc_frames"], 3_025,
        "PDC is the honored pre-roll plus the algorithmic latency"
    );
    assert_eq!(open["pcm"]["quantum"], 1024);
    assert_eq!(open["pcm"]["queue_frames"], 4_800);
    assert_eq!(open["pcm"]["session_id"], 1);

    // A second hello now reports the session as busy.
    let reply = hello(&mut stream, &mut reader, 2);
    assert_eq!(reply["relay"]["session"], "busy", "{reply}");

    let reply = request(
        &mut stream,
        &mut reader,
        3,
        r#"{"v":2,"id":3,"cmd":"relay_stats","hz":10}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");

    let event = read_until(&mut reader, Duration::from_secs(2), |value| {
        value["event"] == "relay_stats"
    })
    .expect("a subscribed control client receives relay_stats");
    assert_eq!(event["v"], 2);
    assert_eq!(event["session_id"], 1);
    assert_eq!(event["stats"]["target_frames"], 2_304);
    assert_eq!(event["stats"]["pdc_frames"], 3_025);
    assert_eq!(event["stats"]["drift_ppm"], 0.0);
    assert_eq!(event["stats"]["generation"], 0);
    assert!(event["stats"]["underrun_frames"].is_u64());
    assert!(event["stats"]["overrun_frames"].is_u64());

    // Push one block: the ring queues it until the (absent) render pull
    // consumes it, and the stats event must show the real depth.
    let block = FrameHeader::audio(48_000, 512, 0);
    pcm_stream
        .write_all(&block.to_bytes().unwrap())
        .expect("write header");
    let samples: Vec<f32> = (0..512).flat_map(|i| [i as f32 * 0.001, 0.0]).collect();
    let mut payload = Vec::with_capacity(samples.len() * 4);
    for sample in &samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    pcm_stream.write_all(&payload).expect("write payload");
    pcm_stream.flush().expect("flush pcm stream");

    let event = read_until(&mut reader, Duration::from_secs(2), |value| {
        value["event"] == "relay_stats" && value["stats"]["queued_frames"] == 512
    })
    .expect("the stats event reports the queued block");
    assert_eq!(event["session_id"], 1);

    let reply = request(
        &mut stream,
        &mut reader,
        4,
        r#"{"v":2,"id":4,"cmd":"meter_subscribe","hz":20}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");

    let event = read_until(&mut reader, Duration::from_secs(2), |value| {
        value["event"] == "meter"
    })
    .expect("a subscribed control client receives meter events");
    assert_eq!(event["v"], 2);
    assert_eq!(event["session_id"], 1);
    for bank in ["pre_tp_lin", "gr_db", "post_tp_lin"] {
        assert_eq!(
            event["meter"][bank].as_array().map(Vec::len),
            Some(2),
            "meter.{bank}: {event}"
        );
    }
    for bank in ["input_db", "reduction_db", "output_db"] {
        assert_eq!(
            event["meter"]["ppm"][bank].as_array().map(Vec::len),
            Some(2),
            "meter.ppm.{bank}: {event}"
        );
    }
    assert_eq!(
        event["meter"]["blocks"], 0,
        "no render block has run, so no meter block is claimed"
    );
    assert_eq!(event["meter"]["max_gr_db"], 0.0);

    // The PPM banks must carry real Type II values, not just two slots per
    // bank. The render thread's bank is fed through the same
    // `RelayMeters::observe` the Bridge calls; the socket-side display law is
    // what this pins.
    relay
        .meters()
        .observe(&[0.5, 0.25], &[0.0, 3.0], &[0.5, 0.125]);
    let event = read_until(&mut reader, Duration::from_secs(2), |value| {
        value["event"] == "meter" && value["meter"]["blocks"].as_u64().is_some_and(|b| b >= 1)
    })
    .expect("the meter event carries the published block");
    let db = |value: &Value| value.as_f64().expect("a dB value");
    let lin_db = |lin: f64| 20.0 * lin.log10();
    let ppm = &event["meter"]["ppm"];
    assert_eq!(event["meter"]["pre_tp_lin"][0], 0.5, "{event}");
    assert_eq!(event["meter"]["pre_tp_lin"][1], 0.25, "{event}");
    assert_eq!(event["meter"]["post_tp_lin"][1], 0.125, "{event}");
    for (bank, expected) in [
        ("input_db", [lin_db(0.5), lin_db(0.25)]),
        ("output_db", [lin_db(0.5), lin_db(0.125)]),
    ] {
        for channel in 0..2 {
            assert!(
                (db(&ppm[bank][channel]) - expected[channel]).abs() < 1e-6,
                "ppm.{bank}[{channel}] must be the instant-attack dB: {event}"
            );
        }
    }
    assert!(
        (db(&ppm["reduction_db"][1]) - 3.0).abs() < 1e-6,
        "the reduction bank attacks to the block's GR: {event}"
    );
    assert_eq!(event["meter"]["max_gr_db"], 3.0, "{event}");

    // With no new block the Type II return law is the only thing moving: the
    // needle must fall, and never faster than 24 dB / 2.8 s over the
    // display's 1 s dt clamp.
    let before = db(&ppm["input_db"][0]);
    let event = read_until(&mut reader, Duration::from_secs(2), |value| {
        value["event"] == "meter" && value["meter"]["blocks"].as_u64() == Some(0)
    })
    .expect("a meter frame with no new block");
    let after = db(&event["meter"]["ppm"]["input_db"][0]);
    assert!(
        after < before,
        "no input must fall: {before} dB -> {after} dB"
    );
    assert!(
        before - after <= PPM_TYPE_II_DB_PER_S * 1.0 + 1e-6,
        "the fall {} dB exceeds the Type II rate over the 1 s clamp",
        before - after
    );

    // A relay Flush frame must reach the ring: queued audio is dropped, the
    // pre-roll gate re-arms, and the timeline re-bases at the flushed
    // position. A dropped flush leaves the 2,560 queued frames and the old
    // expectation, so the stats wait below times out.
    let zeros = vec![0u8; 512 * 2 * 4];
    for position in [512u64, 1_024, 1_536, 2_048] {
        pcm_stream
            .write_all(
                &FrameHeader::audio(48_000, 512, position)
                    .to_bytes()
                    .unwrap(),
            )
            .expect("write header");
        pcm_stream.write_all(&zeros).expect("write payload");
    }
    pcm_stream.flush().expect("flush pcm stream");
    let session = relay.current().expect("the session stays open");
    let deadline = Instant::now() + Duration::from_secs(2);
    while !session.ring.stats().started && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        session.ring.stats().started,
        "2,560 queued frames must cross the 2,304-frame pre-roll: {:?}",
        session.ring.stats()
    );
    pcm_stream
        .write_all(&FrameHeader::flush(48_000, 48_000).to_bytes().unwrap())
        .expect("write flush header");
    pcm_stream.flush().expect("flush pcm stream");
    let event = read_until(&mut reader, Duration::from_secs(2), |value| {
        value["event"] == "relay_stats" && value["stats"]["queued_frames"] == 0
    })
    .expect("the daemon applies the relay Flush frame");
    assert_eq!(event["session_id"], 1);
    let stats = session.ring.stats();
    assert_eq!(stats.flush_count, 1, "the Flush frame reached the ring");
    assert_eq!(stats.queued_frames, 0, "the flush dropped the queued audio");
    assert!(!stats.started, "the next run must re-earn its pre-roll");

    // The re-based timeline: a chunk at the flushed position is contiguous,
    // while a dropped flush would count its 48,000-frame jump as a gap and
    // leave the old tail queued.
    pcm_stream
        .write_all(&FrameHeader::audio(48_000, 512, 48_000).to_bytes().unwrap())
        .expect("write post-flush header");
    pcm_stream
        .write_all(&zeros)
        .expect("write post-flush payload");
    pcm_stream.flush().expect("flush pcm stream");
    let deadline = Instant::now() + Duration::from_secs(2);
    while session.ring.stats().queued_frames < 512 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let stats = session.ring.stats();
    assert_eq!(stats.queued_frames, 512, "the post-flush chunk queues");
    assert_eq!(
        stats.discontinuities, 0,
        "the flush re-based the timeline at its position"
    );

    let reply = request(
        &mut stream,
        &mut reader,
        5,
        r#"{"v":2,"id":5,"cmd":"reset_meters"}"#,
    );
    assert_eq!(reply["ok"], true, "{reply}");

    drop(pcm_stream);
    let start = Instant::now();
    while relay.session_busy() && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!relay.session_busy(), "the session is released on close");
    ipc.stop();
    pcm.stop();
}

#[test]
fn a_second_session_is_refused_and_keepalives_keep_the_first_alive() {
    let dir = TempDir::new("keepalive");
    let socket = dir.control();
    let relay = chain_relay(48_000, 1024, 721);
    let ipc =
        IpcServer::start_with_relay(&socket, control(), relay.clone()).expect("bind temp socket");
    let pcm = PcmServer::start_with_relay(
        &dir.pcm(),
        PcmFeed::new(PCM_FEED_FRAMES),
        48_000,
        relay.clone(),
    )
    .expect("bind temp pcm socket");

    let (mut pcm_stream, open) = open_relay(&dir, 48_000, 0, 0);
    assert_eq!(open["ok"], true, "{open}");
    let session_id = open["pcm"]["session_id"].as_u64().unwrap();

    // One relay session at a time, refused by name on a second connection.
    let (_second_stream, second) = open_relay(&dir, 48_000, 0, 0);
    assert_named_error(&second, "session_busy");
    assert_eq!(
        relay.current().expect("the first session survives").id,
        session_id
    );

    // A keepalive is kind 2 with no payload; it must refresh the idle timer
    // without ending or re-basing the session.
    // `ABRAS_SABOTAGE_PIPEWIRE_RELAY_KEEPALIVE=1` ends the session instead and
    // makes this assertion the red leg.
    let keepalive = FrameHeader::keepalive(48_000, 512);
    pcm_stream
        .write_all(&keepalive.to_bytes().unwrap())
        .expect("write keepalive");
    pcm_stream.flush().expect("flush pcm stream");
    std::thread::sleep(Duration::from_millis(250));
    assert!(
        relay.session_busy() && relay.current().is_some(),
        "a keepalive must not close the session"
    );
    assert_eq!(relay.current().unwrap().id, session_id);

    drop(pcm_stream);
    let start = Instant::now();
    while relay.session_busy() && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !relay.session_busy(),
        "closing the stream releases the session"
    );
    ipc.stop();
    pcm.stop();
}

#[test]
fn an_unsupported_rate_is_refused_with_the_supported_set() {
    let dir = TempDir::new("rate");
    let socket = dir.control();
    let relay = chain_relay(48_000, 1024, 721);
    let ipc =
        IpcServer::start_with_relay(&socket, control(), relay.clone()).expect("bind temp socket");
    let pcm = PcmServer::start_with_relay(
        &dir.pcm(),
        PcmFeed::new(PCM_FEED_FRAMES),
        48_000,
        relay.clone(),
    )
    .expect("bind temp pcm socket");

    let (_stream, refused) = open_relay(&dir, 44_100, 0, 0);
    assert_named_error(&refused, "rate_unsupported");
    assert_eq!(
        refused["supported"],
        json!([48_000]),
        "the refusal names the rates the chain can build: {refused}"
    );
    assert!(!relay.session_busy(), "a refused handshake opens nothing");
    ipc.stop();
    pcm.stop();
}

#[test]
fn relay_frame_header_matches_the_daemon_header() {
    use abras_pipewire::ipc::{PcmFrameError, PcmFrameHeader, PcmKind};

    for position in [0u64, 1, 123_456, u64::from(u32::MAX) + 7] {
        let daemon = PcmFrameHeader::audio(48_000, 512, position);
        let relay = FrameHeader::audio(48_000, 512, position);
        let daemon_bytes = daemon.to_bytes().unwrap();
        let relay_bytes = relay.to_bytes().unwrap();
        assert_eq!(
            daemon_bytes, relay_bytes,
            "audio header encodings must be byte-identical at position {position}"
        );
        assert_eq!(PcmFrameHeader::from_bytes(&relay_bytes).unwrap(), daemon);
        assert_eq!(FrameHeader::from_bytes(&daemon_bytes).unwrap(), relay);

        let daemon = PcmFrameHeader::flush(48_000, position);
        let relay = FrameHeader::flush(48_000, position);
        assert_eq!(
            daemon.to_bytes().unwrap(),
            relay.to_bytes().unwrap(),
            "flush header encodings must be byte-identical"
        );
        assert_eq!(
            FrameHeader::from_bytes(&daemon.to_bytes().unwrap()).unwrap(),
            relay
        );
    }
    assert_eq!(PcmKind::Audio as u8, FrameKind::Audio as u8);
    assert_eq!(PcmKind::Flush as u8, FrameKind::Flush as u8);

    // The v2 addition is a new kind byte, not a re-encoding: the v1 daemon
    // parser must keep rejecting it, so the two planes cannot silently merge.
    let keepalive = FrameHeader::keepalive(48_000, 4).to_bytes().unwrap();
    assert_eq!(keepalive[4], 2);
    assert_eq!(
        PcmFrameHeader::from_bytes(&keepalive),
        Err(PcmFrameError::UnknownKind(2))
    );
}
