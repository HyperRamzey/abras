//! A loopback relay daemon for the VST 3 tests: the version-2 control plane
//! and the PCM plane over real Unix sockets, with no live abras process.
//!
//! It serves exactly what the shell's open path issues — `relay_hello`,
//! `relay_stats`, `meter_subscribe`, `list_sources`, `reset_meters`,
//! `set_room`/`set_head` and `pcm_open` — replies to the PCM handshake with the
//! protocol crate's own `relay_open_reply`, and then reads `ABR1` frames off
//! the client-to-daemon PCM socket, recording their exact header bytes and
//! payload. After the `pcm_open` reply it never writes another byte, which is
//! what makes the v2 direction testable: any audio a shell emitted from this
//! plane would have to come from its own dry path.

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
    ErrorCode, HeadEntry, RELAY_PROTOCOL_VERSION, RelayHelloReply, RelayOpenReply, RoomEntry,
    Sources, error_reply, parse_pcm_open, relay_hello_reply, relay_open_reply, sources_reply,
};
use serde_json::Value;

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// One `ABR1` frame exactly as it arrived: the 28 header bytes and the
/// little-endian interleaved f32 payload.
#[derive(Clone, Debug)]
pub struct RecordedFrame {
    pub header: FrameHeader,
    pub header_bytes: Vec<u8>,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct MockConfig {
    pub rate: u32,
    pub pre_roll_frames: u32,
    pub latency_samples: u32,
    pub quantum: u32,
    pub queue_frames: u32,
    pub session_id: u64,
    /// Cap on recorded frames; the PCM socket keeps draining past it.
    pub record_limit: usize,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            rate: 48_000,
            pre_roll_frames: 64,
            latency_samples: 64,
            quantum: 1_024,
            queue_frames: 4_800,
            session_id: 7,
            record_limit: 64,
        }
    }
}

impl MockConfig {
    /// The latency the daemon advertises, computed by the protocol crate's own
    /// `pdc_frames = pre_roll_frames + latency_samples` arithmetic.
    #[must_use]
    pub fn pdc_frames(&self) -> u32 {
        RelayOpenReply {
            rate: self.rate,
            pre_roll_frames: self.pre_roll_frames,
            latency_samples: self.latency_samples,
            quantum: self.quantum,
            queue_frames: self.queue_frames,
            session_id: self.session_id,
        }
        .pdc_frames()
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "abras-relay-vst3-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("create mock socket dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub struct MockRelay {
    dir: TempDir,
    control: PathBuf,
    stop: Arc<AtomicBool>,
    config: MockConfig,
    audio_frames: Arc<AtomicU64>,
    /// PCM sessions that completed the `pcm_open` handshake and have not been
    /// closed by the client yet. This is the daemon-side view of the session a
    /// teardown must release.
    open_sessions: Arc<AtomicU64>,
    recorded: Arc<Mutex<Vec<RecordedFrame>>>,
    listeners: Vec<JoinHandle<()>>,
    handlers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl MockRelay {
    pub fn start(config: MockConfig) -> Self {
        let dir = TempDir::new("mock");
        let control = dir.path().join(abras_relay_plugin::SOCKET_FILE);
        let pcm = pcm_socket_path(&control);
        let control_listener = UnixListener::bind(&control).expect("bind mock control socket");
        let pcm_listener = UnixListener::bind(&pcm).expect("bind mock pcm socket");
        control_listener
            .set_nonblocking(true)
            .expect("nonblocking control socket");
        pcm_listener
            .set_nonblocking(true)
            .expect("nonblocking pcm socket");

        let stop = Arc::new(AtomicBool::new(false));
        let audio_frames = Arc::new(AtomicU64::new(0));
        let open_sessions = Arc::new(AtomicU64::new(0));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let handlers = Arc::new(Mutex::new(Vec::new()));

        let control_thread =
            spawn_listener(control_listener, stop.clone(), Arc::clone(&handlers), {
                let config = config.clone();
                let stop = Arc::clone(&stop);
                move |stream| control_handler(stream, &config, &stop)
            });
        let pcm_thread = spawn_listener(pcm_listener, stop.clone(), Arc::clone(&handlers), {
            let config = config.clone();
            let stop = Arc::clone(&stop);
            let audio_frames = Arc::clone(&audio_frames);
            let recorded = Arc::clone(&recorded);
            let open_sessions = Arc::clone(&open_sessions);
            move |stream| {
                pcm_handler(
                    stream,
                    &config,
                    &stop,
                    &recorded,
                    &audio_frames,
                    &open_sessions,
                )
            }
        });

        Self {
            dir,
            control,
            stop,
            config,
            audio_frames,
            open_sessions,
            recorded,
            listeners: vec![control_thread, pcm_thread],
            handlers,
        }
    }

    pub fn shell_config(&self) -> ShellConfig {
        ShellConfig::fast(self.control.clone())
    }

    pub fn config(&self) -> &MockConfig {
        &self.config
    }

    pub fn dir(&self) -> &Path {
        self.dir.path()
    }

    /// Audio frames the daemon has consumed from the client so far.
    pub fn audio_frames(&self) -> u64 {
        self.audio_frames.load(Ordering::Relaxed)
    }

    /// PCM sessions that completed the handshake and are still open. A shell
    /// that stops its worker must take this back to 0; a leaked worker leaves
    /// it at 1.
    pub fn open_sessions(&self) -> u64 {
        self.open_sessions.load(Ordering::Relaxed)
    }

    pub fn recorded(&self) -> Vec<RecordedFrame> {
        self.recorded.lock().unwrap().clone()
    }

    /// Poll until at least `frames` audio frames have arrived, or time out.
    pub fn wait_for_frames(&self, frames: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.audio_frames() >= frames {
                return true;
            }
            thread::sleep(Duration::from_millis(2));
        }
        self.audio_frames() >= frames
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
    handler: impl Fn(UnixStream) + Send + Clone + 'static,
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
/// `Ok(None)` on a read timeout (the caller checks the stop flag).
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
            Ok(count) => pending.extend_from_slice(&buffer[..count]),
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

fn ok_line(id: Option<u64>) -> String {
    let mut line = serde_json::json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "ok": true,
    })
    .to_string();
    line.push('\n');
    line
}

fn mock_sources() -> Sources {
    Sources {
        rooms: vec![RoomEntry {
            id: "studio".into(),
            label: "Studio".into(),
        }],
        heads: vec![HeadEntry {
            id: "synth".into(),
            kind: "synth".into(),
        }],
    }
}

fn control_handler(mut stream: UnixStream, config: &MockConfig, stop: &AtomicBool) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut pending = Vec::new();
    while !stop.load(Ordering::Acquire) {
        let line = match read_line(&mut stream, &mut pending) {
            Ok(Some(line)) => line,
            Ok(None) => continue,
            Err(_) => return,
        };
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let id = value.get("id").and_then(Value::as_u64);
        let command = value.get("cmd").and_then(Value::as_str).unwrap_or_default();
        let reply = match command {
            "relay_hello" => relay_hello_reply(
                id,
                &RelayHelloReply {
                    rates: vec![config.rate],
                    latency_samples: config.latency_samples,
                    session_busy: false,
                },
            ),
            "list_sources" => sources_reply(id, &mock_sources()),
            // The shell only needs an acknowledgement for these; the audio
            // plane carries the data under test.
            "relay_stats" | "meter_subscribe" | "reset_meters" | "set_room" | "set_head" => {
                ok_line(id)
            }
            _ => error_reply(
                id,
                ErrorCode::ProtocolError,
                "the mock serves no such command",
            ),
        };
        if !write_line(&mut stream, reply.trim_end()) {
            return;
        }
    }
}

fn pcm_handler(
    mut stream: UnixStream,
    config: &MockConfig,
    stop: &AtomicBool,
    recorded: &Mutex<Vec<RecordedFrame>>,
    audio_frames: &AtomicU64,
    open_sessions: &AtomicU64,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut pending = Vec::new();
    // The client may connect and write `pcm_open` in separate scheduling
    // steps; a read timeout is not an error, so keep the accepted connection
    // alive until the request line arrives (the control handler does the same).
    let line = loop {
        match read_line(&mut stream, &mut pending) {
            Ok(Some(line)) => break line,
            Ok(None) => {
                if stop.load(Ordering::Acquire) {
                    return;
                }
            }
            Err(_) => return,
        }
    };
    let Ok(request) = parse_pcm_open(&line) else {
        return;
    };
    let reply = relay_open_reply(&RelayOpenReply {
        rate: request.rate,
        pre_roll_frames: config.pre_roll_frames,
        latency_samples: config.latency_samples,
        quantum: config.quantum,
        queue_frames: config.queue_frames,
        session_id: config.session_id,
    });
    if !write_line(&mut stream, reply.trim_end()) {
        return;
    }

    // The handshake completed: count the session for its whole lifetime, so a
    // test can wait for a teardown to bring the count back to zero.
    open_sessions.fetch_add(1, Ordering::Relaxed);
    let _session = SessionGauge(open_sessions);

    // From here on the daemon only reads: the v2 PCM plane is
    // client-to-daemon, so no audio is ever written back.
    let mut header = [0u8; HEADER_BYTES];
    while !stop.load(Ordering::Acquire) {
        if !read_exact(&mut stream, &mut header, stop) {
            return;
        }
        let Ok(frame) = FrameHeader::from_bytes(&header) else {
            return;
        };
        match frame.kind {
            FrameKind::Audio => {
                let mut payload = vec![0u8; frame.payload_bytes()];
                if !read_exact(&mut stream, &mut payload, stop) {
                    return;
                }
                audio_frames.fetch_add(u64::from(frame.frames), Ordering::Relaxed);
                if let Ok(mut frames) = recorded.lock()
                    && frames.len() < config.record_limit
                {
                    frames.push(RecordedFrame {
                        header: frame,
                        header_bytes: header.to_vec(),
                        payload,
                    });
                }
            }
            FrameKind::Flush | FrameKind::Keepalive => {}
        }
    }
}

/// Decrements the open-session gauge when the PCM handler returns, on every
/// exit path (EOF, read error, mock shutdown).
struct SessionGauge<'a>(&'a AtomicU64);

impl Drop for SessionGauge<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Fill `buffer`, tolerating read timeouts while the peer is idle.
fn read_exact(stream: &mut UnixStream, buffer: &mut [u8], stop: &AtomicBool) -> bool {
    let mut offset = 0;
    while offset < buffer.len() {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        match stream.read(&mut buffer[offset..]) {
            Ok(0) => return false,
            Ok(count) => offset += count,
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
