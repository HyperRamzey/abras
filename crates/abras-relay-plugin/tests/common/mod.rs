//! A loopback relay daemon for the tests: the v2 control plane and the PCM
//! plane over real Unix sockets, with no live abras process.
//!
//! The mock serves exactly what `abras-pipewire` serves: `relay_hello`,
//! `relay_stats`/`meter_subscribe` replies plus one event each, `list_sources`,
//! `set_room`/`set_head`, the `pcm_open` reply, and the ABR1 frame reader. It
//! can be configured busy, rate-limited, or to drop the first PCM session to
//! exercise reconnection.

// The mock speaks Unix sockets; on Windows this module is empty and the test
// targets that use it are `#![cfg(unix)]`-gated.
#![cfg(unix)]
#![allow(dead_code)]

use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use abras_relay_plugin::{ShellConfig, pcm_socket_path};
use abras_relay_protocol::frame::{FrameHeader, FrameKind, HEADER_BYTES};
use abras_relay_protocol::wire::{
    ActiveChain, ErrorCode, HeadEntry, MeterPayload, PpmBanks, RELAY_PROTOCOL_VERSION,
    RelayHelloReply, RelayOpenReply, RelayStats, RoomEntry, Sources, active_reply, error_reply,
    meter_event, parse_pcm_open, relay_hello_reply, relay_open_reply, relay_stats_event,
    sources_reply,
};
use serde_json::{Value, json};

pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "abras-relay-plugin-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug)]
pub struct MockConfig {
    pub rate: u32,
    pub latency_samples: u32,
    pub pre_roll_frames: u32,
    pub quantum: u32,
    pub queue_frames: u32,
    pub session_id: u64,
    /// Refuse `pcm_open` with `session_busy` and report `session:"busy"`.
    pub session_busy: bool,
    pub rooms: Vec<(String, String)>,
    pub heads: Vec<(String, String)>,
    /// Close the first PCM session after this many audio frames.
    pub drop_pcm_after_frames: Option<u64>,
    /// Refuse `set_room`/`set_head` while a PCM session is open, as the daemon
    /// does (`latency_change_requires_reactivate`).
    pub refuse_selectors_while_live: bool,
    /// Read `set_room`/`set_head` while a session is open but send no reply
    /// (the daemon's control thread stalled behind a chain bake): the client
    /// times out and would retry if the attempt were not remembered.
    pub silence_selectors_while_live: bool,
    /// Report this relay protocol version in `relay_hello` (default 2).
    pub hello_protocol: Option<u64>,
    /// Report this `pdc_frames` in the `pcm_open` reply, disagreeing with
    /// `pre_roll_frames + latency_samples` (default: the sum).
    pub pdc_override: Option<u32>,
    /// `latency_samples` for the second and later PCM sessions (default: the
    /// same as the first). Drives the reconnect-PDC test.
    pub second_session_latency: Option<u32>,
    /// Report `session_id` on stats/meter events instead of the open reply's id.
    /// The contract requires the shell to discard events from an older session.
    pub event_session_id: Option<u64>,
    /// Omit the `ppm` object from the meter event, so the shell must fall back
    /// to the PPM floor for a bank the event does not carry.
    pub meter_without_ppm: bool,
    /// Delay the `relay_hello` reply, consuming the shell's open deadline.
    pub hello_delay_ms: u64,
    /// Read `relay_stats` but send no reply: the subscription is never
    /// acknowledged, so the shell must not open PCM (F6).
    pub silence_stats_reply: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            rate: 48_000,
            latency_samples: 721,
            pre_roll_frames: 2_304,
            quantum: 1_024,
            queue_frames: 4_800,
            session_id: 7,
            session_busy: false,
            rooms: vec![
                ("anechoic".into(), "Anechoic".into()),
                ("studio".into(), "Studio".into()),
            ],
            heads: vec![("synth".into(), "synth".into())],
            drop_pcm_after_frames: None,
            refuse_selectors_while_live: false,
            silence_selectors_while_live: false,
            hello_protocol: None,
            pdc_override: None,
            second_session_latency: None,
            event_session_id: None,
            meter_without_ppm: false,
            hello_delay_ms: 0,
            silence_stats_reply: false,
        }
    }
}

impl MockConfig {
    pub fn pdc_frames(&self) -> u32 {
        self.pre_roll_frames + self.latency_samples
    }

    pub fn sources(&self) -> Sources {
        Sources {
            rooms: self
                .rooms
                .iter()
                .map(|(id, label)| RoomEntry {
                    id: id.clone(),
                    label: label.clone(),
                })
                .collect(),
            heads: self
                .heads
                .iter()
                .map(|(id, kind)| HeadEntry {
                    id: id.clone(),
                    kind: kind.clone(),
                })
                .collect(),
        }
    }
}

/// One control command the mock received.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedCommand {
    pub cmd: String,
    pub target: Option<String>,
}

#[derive(Default)]
pub struct MockStats {
    pub hellos: AtomicU64,
    pub pcm_opens: AtomicU64,
    pub busy_replies: AtomicU64,
    pub sessions: AtomicU64,
    pub frames: AtomicU64,
    /// A PCM relay session is open, so `set_room`/`set_head` follow the
    /// daemon's session rule.
    pub session_live: AtomicBool,
    /// Suppress every `relay_stats` event while the sockets stay open: the
    /// liveness stream goes silent (the 1 s staleness test).
    pub silence_stats: AtomicBool,
    /// Report this `session_id` on stats/meter events instead of the reply's
    /// (live knob; 0 keeps the configured id).
    pub event_session_id: AtomicU64,
    /// `queued_frames` the stats event reports (live knob; 0 keeps 1_234).
    pub stats_queued: AtomicU64,
    /// Every ABR1 frame header the PCM plane received, in arrival order.
    pub frame_headers: Mutex<Vec<FrameRecord>>,
    pub commands: Mutex<Vec<RecordedCommand>>,
}

/// One ABR1 header the mock's PCM plane received.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRecord {
    pub kind: FrameKind,
    pub sample_rate: u32,
    pub frames: u32,
    pub position: u64,
    pub payload_bytes: usize,
}

pub struct MockRelay {
    dir: TempDir,
    control: PathBuf,
    stop: Arc<AtomicBool>,
    pub config: MockConfig,
    pub stats: Arc<MockStats>,
    listeners: Vec<JoinHandle<()>>,
    handlers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl MockStats {
    /// The `target` field of every received `cmd`, in arrival order.
    pub fn command_targets(&self, cmd: &str) -> Vec<String> {
        self.commands
            .lock()
            .map(|commands| {
                commands
                    .iter()
                    .filter(|command| command.cmd == cmd)
                    .map(|command| command.target.clone().unwrap_or_default())
                    .collect()
            })
            .unwrap_or_default()
    }
}

impl MockRelay {
    pub fn start(config: MockConfig) -> Self {
        let dir = TempDir::new("mock");
        let control = dir.path().join("abras-pipewire.sock");
        let pcm = pcm_socket_path(&control);
        let control_listener = UnixListener::bind(&control).expect("bind mock control socket");
        let pcm_listener = UnixListener::bind(&pcm).expect("bind mock pcm socket");
        control_listener
            .set_nonblocking(true)
            .expect("nonblocking control");
        pcm_listener.set_nonblocking(true).expect("nonblocking pcm");

        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(MockStats::default());
        let handlers = Arc::new(Mutex::new(Vec::new()));

        let control_thread = spawn_listener(control_listener, stop.clone(), handlers.clone(), {
            let config = config.clone();
            let stats = stats.clone();
            let stop = stop.clone();
            move |stream| control_handler(stream, config, stats, stop)
        });
        let pcm_thread = spawn_listener(pcm_listener, stop.clone(), handlers.clone(), {
            let config = config.clone();
            let stats = stats.clone();
            let stop = stop.clone();
            move |stream| pcm_handler(stream, config, stats, stop)
        });

        Self {
            dir,
            control,
            stop,
            config,
            stats,
            listeners: vec![control_thread, pcm_thread],
            handlers,
        }
    }

    pub fn control_path(&self) -> PathBuf {
        self.control.clone()
    }

    pub fn pcm_path(&self) -> PathBuf {
        pcm_socket_path(&self.control)
    }

    pub fn shell_config(&self) -> ShellConfig {
        ShellConfig::fast(self.control.clone())
    }

    pub fn dir(&self) -> &Path {
        self.dir.path()
    }

    pub fn frames(&self) -> u64 {
        self.stats.frames.load(Ordering::Relaxed)
    }

    pub fn sessions(&self) -> u64 {
        self.stats.sessions.load(Ordering::Relaxed)
    }

    /// Stop pushing `relay_stats` events while leaving every socket open.
    pub fn silence_stats(&self) {
        self.stats.silence_stats.store(true, Ordering::Relaxed);
    }

    /// Report `session_id` on every following stats/meter event.
    pub fn set_event_session_id(&self, session_id: u64) {
        self.stats
            .event_session_id
            .store(session_id, Ordering::Relaxed);
    }

    /// Report `queued_frames` on every following stats event.
    pub fn set_stats_queued(&self, queued: u64) {
        self.stats.stats_queued.store(queued, Ordering::Relaxed);
    }

    /// Every ABR1 header the PCM plane has received, in arrival order.
    pub fn frame_headers(&self) -> Vec<FrameRecord> {
        self.stats
            .frame_headers
            .lock()
            .map(|headers| headers.clone())
            .unwrap_or_default()
    }
}

fn stats_interval(hz: u32) -> Duration {
    Duration::from_millis(u64::from(1000 / hz.max(1)))
}

fn event_session_id(config: &MockConfig, stats: &MockStats) -> u64 {
    let live = stats.event_session_id.load(Ordering::Relaxed);
    if live != 0 {
        live
    } else {
        config.event_session_id.unwrap_or(config.session_id)
    }
}

fn mock_stats(config: &MockConfig, stats: &MockStats) -> RelayStats {
    let queued = stats.stats_queued.load(Ordering::Relaxed);
    RelayStats {
        queued_frames: if queued != 0 { queued } else { 1_234 } as u32,
        target_frames: config.pre_roll_frames,
        underrun_frames: 2,
        overrun_frames: 1,
        drift_ppm: 0.0,
        pdc_frames: config.pdc_frames(),
        generation: 3,
    }
}

impl Drop for MockRelay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        for listener in self.listeners.drain(..) {
            let _ = listener.join();
        }
        let handlers = std::mem::take(&mut *self.handlers.lock().unwrap());
        for handler in handlers {
            let _ = handler.join();
        }
    }
}

fn spawn_listener(
    listener: UnixListener,
    stop: Arc<AtomicBool>,
    handlers: Arc<Mutex<Vec<JoinHandle<()>>>>,
    handler: impl FnOnce(UnixStream) + Send + 'static + Clone,
) -> JoinHandle<()> {
    thread::spawn(move || {
        while !stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let one = handler.clone();
                    let handle = thread::spawn(move || one(stream));
                    if let Ok(mut slots) = handlers.lock() {
                        slots.push(handle);
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
    })
}

fn write_line(stream: &mut UnixStream, line: &str) -> bool {
    stream.write_all(line.as_bytes()).is_ok() && stream.write_all(b"\n").is_ok()
}

/// Read one newline-terminated line, buffering partial reads.
/// `Ok(None)` on a read timeout (the caller checks the stop flag), `Err` on
/// EOF or a broken connection.
fn read_line(stream: &mut UnixStream, pending: &mut Vec<u8>) -> std::io::Result<Option<String>> {
    loop {
        if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = pending.drain(..=position).collect();
            return Ok(Some(
                String::from_utf8_lossy(&line[..line.len() - 1]).into_owned(),
            ));
        }
        let mut buffer = [0u8; 4096];
        match stream.read(&mut buffer) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "peer closed",
                ));
            }
            Ok(n) => pending.extend_from_slice(&buffer[..n]),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Ok(None);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

fn control_handler(
    mut stream: UnixStream,
    config: MockConfig,
    stats: Arc<MockStats>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut pending = Vec::new();
    let mut seq = 0u64;
    let mut stats_hz = 0u32;
    let mut next_stats = Instant::now();
    while !stop.load(Ordering::Acquire) {
        // The daemon pushes `relay_stats` on its own clock, not only in reply
        // to a command. Pushing from the loop top is what the 1 s staleness
        // test needs: `silence_stats()` stops the stream with the sockets
        // still open.
        let now = Instant::now();
        if stats_hz > 0 && now >= next_stats {
            if !stats.silence_stats.load(Ordering::Relaxed) {
                seq += 1;
                let event = relay_stats_event(
                    seq,
                    event_session_id(&config, &stats),
                    &mock_stats(&config, &stats),
                );
                if !write_line(&mut stream, event.trim_end()) {
                    return;
                }
            }
            next_stats = now + stats_interval(stats_hz);
        }
        let line = match read_line(&mut stream, &mut pending) {
            Ok(Some(line)) => line,
            Ok(None) => continue,
            Err(_) => return,
        };
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if value.get("v").and_then(Value::as_u64) != Some(RELAY_PROTOCOL_VERSION) {
            continue;
        }
        let id = value.get("id").and_then(Value::as_u64);
        let command = value.get("cmd").and_then(Value::as_str).unwrap_or_default();
        let target = value.get("target").and_then(Value::as_str);
        if let Ok(mut commands) = stats.commands.lock() {
            commands.push(RecordedCommand {
                cmd: command.to_string(),
                target: target.map(str::to_string),
            });
        }
        let reply = match command {
            "relay_hello" => {
                stats.hellos.fetch_add(1, Ordering::Relaxed);
                if config.hello_delay_ms > 0 {
                    thread::sleep(Duration::from_millis(config.hello_delay_ms));
                }
                match config.hello_protocol {
                    Some(protocol) => hello_reply_with_protocol(id, &config, protocol),
                    None => relay_hello_reply(
                        id,
                        &RelayHelloReply {
                            rates: vec![config.rate],
                            latency_samples: config.latency_samples,
                            session_busy: config.session_busy,
                        },
                    ),
                }
            }
            "relay_stats" => {
                if config.silence_stats_reply {
                    // The subscription is read but never acknowledged: the
                    // shell must not reach Live without its liveness clock.
                    continue;
                }
                stats_hz = value
                    .get("hz")
                    .and_then(Value::as_u64)
                    .unwrap_or(10)
                    .clamp(1, 10) as u32;
                let mut reply = ok_line(id);
                if !stats.silence_stats.load(Ordering::Relaxed) {
                    seq += 1;
                    reply.push_str(&relay_stats_event(
                        seq,
                        event_session_id(&config, &stats),
                        &mock_stats(&config, &stats),
                    ));
                }
                next_stats = Instant::now() + stats_interval(stats_hz);
                reply
            }
            "meter_subscribe" => {
                let mut reply = ok_line(id);
                seq += 1;
                let mut event = meter_event(
                    seq,
                    event_session_id(&config, &stats),
                    &MeterPayload {
                        pre_tp_lin: [0.5, 0.25],
                        gr_db: [0.0, 0.0],
                        post_tp_lin: [0.5, 0.25],
                        blocks: 12,
                        ppm: PpmBanks {
                            input_db: [-3.0, -6.0],
                            reduction_db: [0.0, 0.0],
                            output_db: [-3.0, -6.0],
                        },
                        max_gr_db: 0.0,
                    },
                );
                if config.meter_without_ppm
                    && let Ok(mut value) = serde_json::from_str::<Value>(event.trim_end())
                    && let Some(meter) = value.get_mut("meter").and_then(Value::as_object_mut)
                {
                    meter.remove("ppm");
                    event = value.to_string();
                }
                reply.push_str(&event);
                reply
            }
            "reset_meters" => ok_line(id),
            "list_sources" => sources_reply(id, &config.sources()),
            "set_room" | "set_head" => {
                let kind = if command == "set_room" {
                    "room"
                } else {
                    "head"
                };
                let wanted = target.unwrap_or("");
                let live = stats.session_live.load(Ordering::SeqCst);
                if live && config.silence_selectors_while_live {
                    // Stalled control thread: the command is read, no reply
                    // follows, and the client times out.
                    continue;
                }
                if live && config.refuse_selectors_while_live {
                    error_reply(
                        id,
                        ErrorCode::LatencyChangeRequiresReactivate,
                        "a relay session is open; close it and select again",
                    )
                } else {
                    let known = if kind == "room" {
                        config.rooms.iter().any(|(id, _)| id == wanted)
                    } else {
                        config.heads.iter().any(|(id, _)| id == wanted)
                    };
                    if known {
                        active_reply(
                            id,
                            &ActiveChain {
                                kind,
                                id: wanted.to_string(),
                                generation: 1,
                                latency_samples: config.latency_samples,
                            },
                        )
                    } else {
                        error_reply(
                            id,
                            if kind == "room" {
                                ErrorCode::UnknownRoom
                            } else {
                                ErrorCode::UnknownHead
                            },
                            "unknown id",
                        )
                    }
                }
            }
            _ => error_reply(id, ErrorCode::ProtocolError, "unknown command"),
        };
        if !write_line(&mut stream, reply.trim_end()) {
            return;
        }
    }
}

fn ok_line(id: Option<u64>) -> String {
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "ok": true,
    })
    .to_string();
    line.push('\n');
    line
}

fn pcm_handler(
    mut stream: UnixStream,
    config: MockConfig,
    stats: Arc<MockStats>,
    stop: Arc<AtomicBool>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut pending = Vec::new();
    let line = match read_line(&mut stream, &mut pending) {
        Ok(Some(line)) => line,
        _ => return,
    };
    let Ok(request) = parse_pcm_open(&line) else {
        return;
    };
    stats.pcm_opens.fetch_add(1, Ordering::Relaxed);
    if config.session_busy {
        stats.busy_replies.fetch_add(1, Ordering::Relaxed);
        let _ = write_line(
            &mut stream,
            error_reply(
                None,
                ErrorCode::SessionBusy,
                "another relay session is already open",
            )
            .trim_end(),
        );
        return;
    }
    let session_number = stats.sessions.fetch_add(1, Ordering::Relaxed) + 1;
    // A reconnect can land on a daemon whose latency changed while the host
    // held the insert open: the second and later sessions report it.
    let latency_samples = if session_number >= 2 {
        config
            .second_session_latency
            .unwrap_or(config.latency_samples)
    } else {
        config.latency_samples
    };
    let open = match config.pdc_override {
        Some(pdc) => open_reply_with_pdc(&config, pdc),
        None => relay_open_reply(&RelayOpenReply {
            rate: config.rate,
            pre_roll_frames: config.pre_roll_frames,
            latency_samples,
            quantum: config.quantum,
            queue_frames: config.queue_frames,
            session_id: config.session_id,
        }),
    };
    // Publish the session state before the reply can reach the client: a
    // selector command answering the reply must already see the session rule.
    stats.session_live.store(true, Ordering::SeqCst);
    let _live = LiveGuard {
        stats: stats.clone(),
    };
    if !write_line(&mut stream, open.trim_end()) {
        return;
    }
    let mut session_frames = 0u64;
    let mut header = [0u8; HEADER_BYTES];
    while !stop.load(Ordering::Acquire) {
        if !read_exact(&mut stream, &mut header, &stop) {
            return;
        }
        let Ok(frame) = FrameHeader::from_bytes(&header) else {
            return;
        };
        if let Ok(mut headers) = stats.frame_headers.lock() {
            headers.push(FrameRecord {
                kind: frame.kind,
                sample_rate: frame.sample_rate,
                frames: frame.frames,
                position: frame.position,
                payload_bytes: frame.payload_bytes(),
            });
        }
        if frame.sample_rate != request.rate {
            return;
        }
        match frame.kind {
            FrameKind::Audio => {
                let bytes = frame.payload_bytes();
                let mut payload = vec![0u8; bytes];
                if !read_exact(&mut stream, &mut payload, &stop) {
                    return;
                }
                stats
                    .frames
                    .fetch_add(u64::from(frame.frames), Ordering::Relaxed);
                session_frames += u64::from(frame.frames);
                if let Some(limit) = config.drop_pcm_after_frames
                    && session_number == 1
                    && session_frames >= limit
                {
                    // Clear the session rule before the client can see the
                    // close and reconnect (the guard would otherwise drop too
                    // late for the client's pre-open `set_room`).
                    stats.session_live.store(false, Ordering::SeqCst);
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return;
                }
            }
            FrameKind::Flush | FrameKind::Keepalive => {}
        }
    }
}

/// Clears the mock's session rule however the PCM handler exits.
struct LiveGuard {
    stats: Arc<MockStats>,
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.stats.session_live.store(false, Ordering::SeqCst);
    }
}

/// A `relay_hello` reply that reports `protocol` instead of the real version.
fn hello_reply_with_protocol(id: Option<u64>, config: &MockConfig, protocol: u64) -> String {
    let mut value: Value = serde_json::from_str(&relay_hello_reply(
        id,
        &RelayHelloReply {
            rates: vec![config.rate],
            latency_samples: config.latency_samples,
            session_busy: config.session_busy,
        },
    ))
    .expect("the mock's own hello reply is JSON");
    value["relay"]["protocol"] = json!(protocol);
    let mut line = value.to_string();
    line.push('\n');
    line
}

/// A `pcm_open` reply whose `pdc_frames` is `pdc`, disagreeing with
/// `pre_roll_frames + latency_samples`.
fn open_reply_with_pdc(config: &MockConfig, pdc: u32) -> String {
    let mut value: Value = serde_json::from_str(&relay_open_reply(&RelayOpenReply {
        rate: config.rate,
        pre_roll_frames: config.pre_roll_frames,
        latency_samples: config.latency_samples,
        quantum: config.quantum,
        queue_frames: config.queue_frames,
        session_id: config.session_id,
    }))
    .expect("the mock's own open reply is JSON");
    value["pcm"]["pdc_frames"] = json!(pdc);
    let mut line = value.to_string();
    line.push('\n');
    line
}

/// Fill `buffer` from the stream, tolerating read timeouts while the peer is
/// idle. Returns false on EOF or stop.
fn read_exact(stream: &mut UnixStream, buffer: &mut [u8], stop: &AtomicBool) -> bool {
    let mut offset = 0;
    while offset < buffer.len() {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        match stream.read(&mut buffer[offset..]) {
            Ok(0) => return false,
            Ok(n) => offset += n,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return false,
        }
    }
    true
}

/// Poll `condition` until it is true or `timeout` elapses. Returns whether it
/// became true. Used instead of sleeps so a failing test reports the state it
/// observed.
pub fn wait_until(timeout: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        if condition() {
            return true;
        }
        thread::sleep(Duration::from_millis(2));
    }
    condition()
}
