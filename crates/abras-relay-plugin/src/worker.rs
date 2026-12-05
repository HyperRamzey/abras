//! The relay worker: connection, handshake, PCM pump, stats/meters, reconnect.
//!
//! Everything in this module runs off the realtime thread. It owns the two
//! transports (control and PCM), allocates its own scratch buffers and JSON
//! strings freely, and never touches the audio ring's producer index except
//! through the ring's consumer API.
//!
//! Connection state machine:
//!
//! ```text
//! Disconnected --connect+hello--> Connecting --pcm_open ok--> Live
//!       ^                              |  session_busy           |
//!       |                              v                         |
//!       +--------- close/error ---- Busy / Error <--- EOF ------+
//! ```
//!
//! A `session_busy` reply is honoured with the configured busy backoff (2 s by
//! default), never retried in a tight loop: the daemon allows one relay
//! session and a second instance must stay dry until the first closes. After a
//! lost session the worker reconnects on the 250 ms -> 2 s schedule.

use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use abras_relay_protocol::RELAY_PROTOCOL_VERSION;
use abras_relay_protocol::frame::{FrameHeader, MAX_PAYLOAD_BYTES};
use abras_relay_protocol::transport::{self, LocalTransport, Transport};
use abras_relay_protocol::wire::{ErrorCode, PcmMode, PcmOpenRequest, parse_pcm_open};
use serde_json::{Map, Value, json};

use crate::params::EXPLICIT_ID;
use crate::{Sabotage, Shared, ShellConfig, Status};

/// Longest control line this client accepts; a runaway peer is refused
/// instead of growing the buffer without bound.
const MAX_LINE_BYTES: usize = 1 << 20;

/// Largest audio chunk one ABR1 frame can carry.
const MAX_FRAME_FRAMES: usize = MAX_PAYLOAD_BYTES / (2 * 4);

/// A live session that has seen no `relay_stats` event for this long is
/// treated as dead (§2.7: `Live -> Disconnected` on 1 s without a stats
/// event). The worker subscribes at 10 Hz, so a healthy daemon refreshes it
/// ten times per window. `ABRAS_SABOTAGE_PLUGIN_STALE` skips the rule.
const STATS_SILENCE: Duration = Duration::from_secs(1);

/// Published when the daemon never acknowledges the `relay_stats`
/// subscription. The shell stays off `Live` and retries the handshake.
pub(crate) const SUBSCRIBE_REFUSED: &str =
    "relay_stats subscription was not acknowledged; retrying";

/// A buffered newline reader over a transport with a read timeout. Returns
/// `Ok(None)` while the timeout expires with no complete line, so callers can
/// poll a deadline or a stop flag.
#[derive(Debug, Default)]
pub(crate) struct LineReader {
    pending: Vec<u8>,
}

impl LineReader {
    fn next_line<R: Read>(&mut self, reader: &mut R) -> io::Result<Option<String>> {
        loop {
            if let Some(position) = self.pending.iter().position(|&byte| byte == b'\n') {
                let line: Vec<u8> = self.pending.drain(..=position).collect();
                let text = String::from_utf8(line[..line.len() - 1].to_vec())
                    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
                return Ok(Some(text));
            }
            if self.pending.len() > MAX_LINE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "relay line exceeds the 1 MiB cap",
                ));
            }
            let mut buffer = [0u8; 4096];
            match reader.read(&mut buffer) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "relay peer closed the connection",
                    ));
                }
                Ok(n) => self.pending.extend_from_slice(&buffer[..n]),
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    return Ok(None);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "relay handshake deadline elapsed",
        ))
    } else {
        Ok(left)
    }
}

fn configure(transport: &LocalTransport, timeout: Duration) -> io::Result<()> {
    transport.set_read_timeout(Some(timeout))?;
    transport.set_write_timeout(Some(timeout))?;
    Ok(())
}

/// Why `pcm_open` did not produce a live session.
#[derive(Debug)]
pub(crate) enum OpenFailure {
    /// Another instance owns the daemon's one relay session.
    Busy { message: String },
    /// A named refusal such as `rate_unsupported`.
    Named {
        code: Option<ErrorCode>,
        message: String,
    },
    /// The socket could not be reached or the reply was malformed.
    Io(String),
}

impl OpenFailure {
    pub(crate) fn message(&self) -> &str {
        match self {
            Self::Busy { message } | Self::Named { message, .. } | Self::Io(message) => message,
        }
    }

    pub(crate) fn code(&self) -> Option<ErrorCode> {
        match self {
            Self::Named { code, .. } => *code,
            _ => None,
        }
    }
}

/// The v2 `pcm_open` reply fields this core consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OpenReply {
    pub rate: u32,
    pub pre_roll_frames: u32,
    pub latency_samples: u32,
    pub pdc_frames: u32,
    pub quantum: u32,
    pub queue_frames: u32,
    pub session_id: u64,
}

/// The negotiated control connection.
pub(crate) struct Control {
    transport: LocalTransport,
    reader: LineReader,
    next_id: u64,
}

impl Control {
    pub(crate) fn connect(path: &Path, timeout: Duration) -> io::Result<Self> {
        let transport = transport::connect(path)?;
        configure(&transport, timeout)?;
        Ok(Self {
            transport,
            reader: LineReader::default(),
            next_id: 1,
        })
    }

    fn send_value(&mut self, value: &Value) -> io::Result<()> {
        let mut line = value.to_string();
        line.push('\n');
        self.transport.write_all(line.as_bytes())
    }

    /// Read one JSON line, waiting until `deadline`. Returns `Ok(None)` only
    /// if the socket timed out before the deadline; callers that require a
    /// reply treat that as a timeout error themselves.
    fn read_value(&mut self, deadline: Instant, shared: &Shared) -> io::Result<Option<Value>> {
        let left = remaining(deadline)?;
        self.transport.set_read_timeout(Some(left))?;
        match self.reader.next_line(&mut self.transport)? {
            Some(line) => {
                let value: Value = serde_json::from_str(&line).map_err(|error| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("relay line is not JSON: {error}"),
                    )
                })?;
                let _ = apply_event(shared, &value);
                Ok(Some(value))
            }
            None => {
                if Instant::now() >= deadline {
                    Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "relay reply deadline elapsed",
                    ))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Send one command and wait for the reply carrying its request id,
    /// applying any event lines that arrive in between.
    pub(crate) fn request(
        &mut self,
        command: &str,
        extra: Map<String, Value>,
        deadline: Instant,
        shared: &Shared,
    ) -> io::Result<Value> {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let mut object = Map::new();
        object.insert("v".into(), json!(RELAY_PROTOCOL_VERSION));
        object.insert("id".into(), json!(id));
        object.insert("cmd".into(), json!(command));
        for (key, value) in extra {
            object.insert(key, value);
        }
        self.send_value(&Value::Object(object))?;
        loop {
            let Some(value) = self.read_value(deadline, shared)? else {
                continue;
            };
            if value.get("id").and_then(Value::as_u64) == Some(id) {
                return Ok(value);
            }
        }
    }

    /// `relay_hello`; returns `Ok(true)` when the daemon reports a free
    /// session, `Ok(false)` when it is busy.
    pub(crate) fn hello(
        &mut self,
        deadline: Instant,
        shared: &Shared,
        sabotage: Sabotage,
    ) -> Result<bool, OpenFailure> {
        let mut extra = Map::new();
        extra.insert("protocol".into(), json!(RELAY_PROTOCOL_VERSION));
        let reply = self
            .request("relay_hello", extra, deadline, shared)
            .map_err(|error| OpenFailure::Io(error.to_string()))?;
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(named_failure(&reply));
        }
        let relay = reply
            .get("relay")
            .and_then(Value::as_object)
            .ok_or_else(|| OpenFailure::Io("hello reply has no `relay` object".into()))?;
        // A daemon that answers with another relay protocol cannot be driven
        // by this shell; refuse before the PCM plane so the mismatch is named
        // instead of surfacing as a malformed handshake later. Sabotage:
        // `ABRAS_SABOTAGE_PLUGIN_PROTOCOL=1` keeps the unchecked read.
        let protocol = relay.get("protocol").and_then(Value::as_u64);
        if !sabotage.protocol && protocol != Some(RELAY_PROTOCOL_VERSION) {
            return Err(OpenFailure::Named {
                code: Some(ErrorCode::ProtocolError),
                message: format!(
                    "daemon speaks relay protocol {protocol:?}; this shell speaks {RELAY_PROTOCOL_VERSION}"
                ),
            });
        }
        let session = relay
            .get("session")
            .and_then(Value::as_str)
            .unwrap_or("free");
        if let Some(rates) = relay.get("rates").and_then(Value::as_array) {
            let rates: Vec<u32> = rates
                .iter()
                .filter_map(Value::as_u64)
                .filter_map(|rate| u32::try_from(rate).ok())
                .collect();
            if let Ok(mut slot) = shared.rates.lock() {
                *slot = rates;
            }
        }
        Ok(session != "busy")
    }

    /// Subscribe to the event planes and fetch the selector's source lists.
    /// Refusals are non-fatal: audio does not depend on them.
    /// `relay_stats` (10 Hz), `meter_subscribe`, and `list_sources`, each with
    /// its own fresh `budget` deadline — a slow hello must not consume the
    /// subscription's budget. Returns whether the stats subscription was
    /// acknowledged; it is the session's liveness clock, so a shell that did
    /// not get it must not go Live.
    pub(crate) fn subscribe(&mut self, budget: Duration, shared: &Shared) -> bool {
        let mut stats = Map::new();
        stats.insert("hz".into(), json!(10));
        let acknowledged = self
            .request("relay_stats", stats, Instant::now() + budget, shared)
            .map(|reply| reply.get("ok").and_then(Value::as_bool) == Some(true))
            .unwrap_or(false);

        let metering = shared.params.metering();
        let mut meter = Map::new();
        meter.insert(
            "hz".into(),
            json!(if metering { crate::params::METER_HZ } else { 0 }),
        );
        let _ = self.request("meter_subscribe", meter, Instant::now() + budget, shared);

        let _ = self.refresh_sources(Instant::now() + budget, shared);
        acknowledged
    }

    fn refresh_sources(&mut self, deadline: Instant, shared: &Shared) -> io::Result<()> {
        let reply = self.request("list_sources", Map::new(), deadline, shared)?;
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            return Ok(());
        }
        let Some(sources) = reply.get("sources").and_then(Value::as_object) else {
            return Ok(());
        };
        let rooms = sources
            .get("rooms")
            .and_then(Value::as_array)
            .map(|rooms| {
                rooms
                    .iter()
                    .filter_map(|room| {
                        Some(abras_relay_protocol::wire::RoomEntry {
                            id: room.get("id")?.as_str()?.to_string(),
                            label: room.get("label")?.as_str()?.to_string(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let heads = sources
            .get("heads")
            .and_then(Value::as_array)
            .map(|heads| {
                heads
                    .iter()
                    .filter_map(|head| {
                        Some(abras_relay_protocol::wire::HeadEntry {
                            id: head.get("id")?.as_str()?.to_string(),
                            kind: head.get("kind")?.as_str()?.to_string(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        shared
            .params
            .replace_sources(abras_relay_protocol::wire::Sources { rooms, heads });
        Ok(())
    }

    /// Drain queued event lines without blocking the audio pump. A partial
    /// line stays buffered for the next poll. Returns `(lines, saw_stats)`:
    /// a `relay_stats` line refreshes the session's 1 s liveness clock.
    fn poll_events(&mut self, shared: &Shared, max_lines: usize) -> io::Result<(usize, bool)> {
        self.transport
            .set_read_timeout(Some(Duration::from_millis(1)))?;
        let mut count = 0;
        let mut saw_stats = false;
        while count < max_lines {
            match self.reader.next_line(&mut self.transport)? {
                Some(line) => {
                    let value: Value = serde_json::from_str(&line).map_err(|error| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("relay line is not JSON: {error}"),
                        )
                    })?;
                    saw_stats |= apply_event(shared, &value);
                    count += 1;
                }
                None => break,
            }
        }
        Ok((count, saw_stats))
    }

    pub(crate) fn shutdown(&self) {
        let _ = self.transport.shutdown();
    }
}

fn named_failure(reply: &Value) -> OpenFailure {
    let code = reply
        .get("code")
        .and_then(Value::as_str)
        .and_then(ErrorCode::parse);
    let message = reply
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or("relay command refused")
        .to_string();
    OpenFailure::Named { code, message }
}

/// The connected PCM plane.
pub(crate) struct Pcm {
    transport: LocalTransport,
    pub rate: u32,
    /// Timeline position of the next audio frame this session will send.
    pub position: u64,
    payload: Vec<u8>,
}

impl Pcm {
    pub(crate) fn open(
        config: &ShellConfig,
        rate: u32,
        max_frames: u32,
        deadline: Instant,
        sabotage: Sabotage,
    ) -> Result<(Self, OpenReply), OpenFailure> {
        let io_error = |error: io::Error| OpenFailure::Io(error.to_string());
        let mut transport = transport::connect(&config.pcm_path).map_err(io_error)?;
        configure(&transport, remaining(deadline).map_err(io_error)?).map_err(io_error)?;

        let request = PcmOpenRequest {
            version: RELAY_PROTOCOL_VERSION,
            mode: PcmMode::Relay,
            rate,
            channels: 2,
            pre_roll_frames: 0,
            block_frames: max_frames,
        };
        let mut line = json!({
            "v": request.version,
            "cmd": "pcm_open",
            "mode": request.mode.as_str(),
            "rate": request.rate,
            "channels": request.channels,
            "format": "f32le",
            "pre_roll_frames": request.pre_roll_frames,
            "block_frames": request.block_frames,
        })
        .to_string();
        line.push('\n');
        // The handshake is a v2 request this client just built; parsing it back
        // keeps the request shape pinned to the protocol crate's contract.
        let _ = parse_pcm_open(&line).map_err(|error| OpenFailure::Io(error.to_string()))?;
        transport.write_all(line.as_bytes()).map_err(io_error)?;

        let mut reader = LineReader::default();
        let reply = loop {
            let left = remaining(deadline).map_err(io_error)?;
            transport.set_read_timeout(Some(left)).map_err(io_error)?;
            match reader.next_line(&mut transport).map_err(io_error)? {
                Some(line) => {
                    break serde_json::from_str::<Value>(&line).map_err(|error| {
                        OpenFailure::Io(format!("pcm_open reply is not JSON: {error}"))
                    })?;
                }
                None => continue,
            }
        };
        if reply.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(match reply.get("code").and_then(Value::as_str) {
                Some("session_busy") => OpenFailure::Busy {
                    message: "another relay session is already open".into(),
                },
                _ => named_failure(&reply),
            });
        }
        let pcm = reply
            .get("pcm")
            .and_then(Value::as_object)
            .ok_or_else(|| OpenFailure::Io("pcm_open reply has no `pcm` object".into()))?;
        let reply_info = OpenReply {
            rate: u32_field(pcm, "rate")?,
            pre_roll_frames: u32_field(pcm, "pre_roll_frames")?,
            latency_samples: u32_field(pcm, "latency_samples")?,
            pdc_frames: u32_field(pcm, "pdc_frames")?,
            quantum: u32_field(pcm, "quantum").unwrap_or(0),
            queue_frames: u32_field(pcm, "queue_frames").unwrap_or(0),
            session_id: pcm.get("session_id").and_then(Value::as_u64).unwrap_or(0),
        };
        if reply_info.rate != rate {
            return Err(OpenFailure::Io(format!(
                "daemon opened {} Hz for a {} Hz request; resampling is not implemented",
                reply_info.rate, rate
            )));
        }
        // `pdc_frames` is the only latency the host compensates, and the
        // contract defines it as `pre_roll_frames + latency_samples`; a reply
        // that disagrees would delay the dry path by a different number than
        // the wet path arrives at. Sabotage: `ABRAS_SABOTAGE_PLUGIN_PDC=1`
        // keeps the unchecked read.
        let expected_pdc = abras_relay_protocol::pdc_frames(
            reply_info.pre_roll_frames,
            reply_info.latency_samples,
        );
        if !sabotage.pdc && reply_info.pdc_frames != expected_pdc {
            return Err(OpenFailure::Named {
                code: Some(ErrorCode::ProtocolError),
                message: format!(
                    "pcm_open reply is inconsistent: pdc {} != pre_roll {} + latency {}",
                    reply_info.pdc_frames, reply_info.pre_roll_frames, reply_info.latency_samples
                ),
            });
        }
        // The delay line is sized once per activation; a reported PDC above it
        // would be silently clamped by `PdcDelay` while the host is told the
        // larger number. Refuse the open instead: the reported latency is the
        // only number the host compensates.
        let capacity = crate::delay_capacity_frames(rate);
        if !sabotage.pdc_cap && reply_info.pdc_frames > capacity {
            return Err(OpenFailure::Named {
                code: Some(ErrorCode::ProtocolError),
                message: format!(
                    "pcm_open reply reports pdc {} > the {capacity}-frame delay line; \
                     refusing a latency the host cannot be compensated for",
                    reply_info.pdc_frames
                ),
            });
        }
        transport
            .set_write_timeout(Some(config.io_timeout))
            .map_err(io_error)?;
        transport
            .set_read_timeout(Some(config.io_timeout))
            .map_err(io_error)?;
        Ok((
            Self {
                transport,
                rate,
                position: 0,
                payload: Vec::with_capacity(MAX_PAYLOAD_BYTES),
            },
            reply_info,
        ))
    }

    /// Write one interleaved stereo block, split into protocol-sized frames.
    pub(crate) fn send_interleaved(
        &mut self,
        interleaved: &[f32],
        sabotage: Sabotage,
    ) -> io::Result<()> {
        let mut offset = 0;
        let frames = interleaved.len() / 2;
        // The header caps one audio frame at `MAX_FRAME_FRAMES`; a host block
        // above it must be split, never refused. Sabotage: `_FRAME_SPLIT`
        // sends one oversized frame, which the encoder refuses.
        let chunk_cap = if sabotage.frame_split {
            frames.max(1)
        } else {
            MAX_FRAME_FRAMES
        };
        while offset < frames {
            let chunk = (frames - offset).min(chunk_cap);
            let header = FrameHeader::audio(self.rate, chunk as u32, self.position);
            let bytes = header
                .to_bytes()
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
            self.transport.write_all(&bytes)?;
            self.payload.clear();
            for sample in &interleaved[offset * 2..(offset + chunk) * 2] {
                self.payload.extend_from_slice(&sample.to_le_bytes());
            }
            self.transport.write_all(&self.payload)?;
            if !sabotage.frame_position {
                self.position = self.position.saturating_add(chunk as u64);
            }
            offset += chunk;
        }
        Ok(())
    }

    pub(crate) fn send_keepalive(&mut self) -> io::Result<()> {
        let header = FrameHeader::keepalive(self.rate, self.position);
        let bytes = header
            .to_bytes()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        self.transport.write_all(&bytes)
    }

    /// Re-base the timeline: the daemon drops its queued tail and expects the
    /// next audio frame at `position` (contract §2.5). Sent in band with the
    /// audio so the order the daemon sees is the order the host produced.
    pub(crate) fn send_flush(&mut self, position: u64) -> io::Result<()> {
        let header = FrameHeader::flush(self.rate, position);
        let bytes = header
            .to_bytes()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
        self.transport.write_all(&bytes)?;
        self.position = position;
        Ok(())
    }

    fn close(&self) {
        let _ = self.transport.shutdown();
    }
}

fn u32_field(object: &Map<String, Value>, key: &str) -> Result<u32, OpenFailure> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| OpenFailure::Io(format!("pcm_open reply has no `{key}`")))
}

/// Apply one event line to the shared atomics. Unknown events are ignored.
/// Returns whether the line was a `relay_stats` event: that is the session's
/// liveness clock (§2.7's 1 s stats-silence rule).
pub(crate) fn apply_event(shared: &Shared, value: &Value) -> bool {
    // §2.2: after a reconnect the shell discards events from an older session.
    // The open reply's id is the authority; 0 means "no session open" (the
    // daemon sends that with no relay session). Sabotage: `_SESSION_FILTER`
    // accepts the stragglers (the pre-fix behaviour).
    if !shared.session_filter
        && let Some(event) = value.get("session_id").and_then(Value::as_u64)
    {
        let current = shared.session.session_id();
        if event != 0 && current != 0 && event < current {
            return false;
        }
    }
    match value.get("event").and_then(Value::as_str) {
        Some("relay_stats") => {
            let Some(stats) = value.get("stats").and_then(Value::as_object) else {
                return false;
            };
            let parsed = abras_relay_protocol::wire::RelayStats {
                queued_frames: stats
                    .get("queued_frames")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                target_frames: stats
                    .get("target_frames")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                underrun_frames: stats
                    .get("underrun_frames")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                overrun_frames: stats
                    .get("overrun_frames")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                drift_ppm: stats
                    .get("drift_ppm")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                pdc_frames: stats.get("pdc_frames").and_then(Value::as_u64).unwrap_or(0) as u32,
                generation: stats.get("generation").and_then(Value::as_u64).unwrap_or(0),
            };
            shared.stats.store(&parsed);
            true
        }
        Some("meter") => {
            let Some(meter) = value.get("meter").and_then(Value::as_object) else {
                return false;
            };
            // A bank the event omits reads the PPM floor, never full scale.
            let bank = |key: &str, floor: f64| -> [f64; 2] {
                let mut out = [floor; 2];
                if let Some(values) = meter
                    .get("ppm")
                    .and_then(|ppm| ppm.get(key))
                    .and_then(Value::as_array)
                {
                    for (slot, value) in out.iter_mut().zip(values.iter()) {
                        *slot = value.as_f64().unwrap_or(floor);
                    }
                }
                out
            };
            let pair_f32 = |key: &str| -> [f32; 2] {
                let mut out = [0.0f32; 2];
                if let Some(values) = meter.get(key).and_then(Value::as_array) {
                    for (slot, value) in out.iter_mut().zip(values.iter()) {
                        *slot = value.as_f64().unwrap_or(0.0) as f32;
                    }
                }
                out
            };
            let payload = abras_relay_protocol::wire::MeterPayload {
                pre_tp_lin: pair_f32("pre_tp_lin"),
                gr_db: pair_f32("gr_db"),
                post_tp_lin: pair_f32("post_tp_lin"),
                blocks: meter.get("blocks").and_then(Value::as_u64).unwrap_or(0),
                ppm: abras_relay_protocol::wire::PpmBanks {
                    input_db: bank("input_db", shared.meter_floor),
                    reduction_db: bank("reduction_db", 0.0),
                    output_db: bank("output_db", shared.meter_floor),
                },
                max_gr_db: meter
                    .get("max_gr_db")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
            };
            shared.meters.store(&payload);
            false
        }
        _ => false,
    }
}

/// Apply the host's current room/head/meter selection before a session is
/// opened. The daemon refuses latency-changing selector commands while a relay
/// session is open, so this runs between `relay_hello` and `pcm_open`.
///
/// Returns what was acknowledged: the worker inherits it so it does not send
/// the same selector again once the session it just opened is `Live` (the
/// daemon would refuse it, and the refusal would surface as a spurious error).
pub(crate) fn apply_initial_params(
    control: &mut Control,
    shared: &Shared,
    deadline: Instant,
    sabotage: Sabotage,
) -> LastSent {
    let mut last = LastSent::default();
    service_params(control, shared, deadline, &mut last, false, sabotage);
    last
}

/// Resolve a stepped parameter index (or an explicit restored id) against the
/// latest source list. Returns `(index, id)`.
fn resolve(index: u32, ids: &[String], explicit: Option<&str>) -> Option<(u32, String)> {
    if index != EXPLICIT_ID {
        let slot = ids.get(index as usize)?;
        return Some((index, slot.clone()));
    }
    let explicit = explicit?;
    let position = ids.iter().position(|id| id == explicit)?;
    Some((position as u32, explicit.to_string()))
}

/// Selector state the worker has already reconciled with the daemon.
///
/// A room/head command is sent only when the wanted id differs from the one the
/// daemon acknowledged. While a relay session is open the daemon refuses
/// latency-changing switches, so an attempt made then is remembered separately
/// and not repeated every tick; it is retried once the session closes and the
/// daemon accepts the switch again.
#[derive(Default)]
pub(crate) struct LastSent {
    /// The id the daemon acknowledged (`ok:true`).
    room: Option<String>,
    head: Option<String>,
    meter: Option<bool>,
    /// A selector attempt made while a session was open; the daemon could not
    /// apply it then. Cleared when the session closes so the pending selection
    /// is applied before the next `pcm_open`.
    room_pending: Option<String>,
    head_pending: Option<String>,
}

impl LastSent {
    /// A session just ended: whatever was attempted while it was open was not
    /// applied, so retry it before the next `pcm_open`.
    fn session_closed(&mut self) {
        self.room_pending = None;
        self.head_pending = None;
    }

    /// A fresh control connection may reach a restarted daemon whose selection
    /// reset; forget the acknowledged ids so they are re-sent once, pre-open.
    fn daemon_reconnected(&mut self) {
        self.room = None;
        self.head = None;
        self.session_closed();
    }
}

fn service_params(
    control: &mut Control,
    shared: &Shared,
    deadline: Instant,
    last: &mut LastSent,
    live: bool,
    sabotage: Sabotage,
) {
    // Meter on/off: one subscribe command per change, coalesced by the atomics.
    let metering = shared.params.metering();
    if last.meter != Some(metering) {
        let mut extra = Map::new();
        extra.insert(
            "hz".into(),
            json!(if metering { crate::params::METER_HZ } else { 0 }),
        );
        if control
            .request("meter_subscribe", extra, deadline, shared)
            .is_ok()
        {
            last.meter = Some(metering);
        }
    }

    let sources = shared.params.sources_snapshot();
    let selection = shared.params.selection_snapshot();
    let room_ids: Vec<String> = sources.rooms.iter().map(|room| room.id.clone()).collect();
    let head_ids: Vec<String> = sources.heads.iter().map(|head| head.id.clone()).collect();

    if let Some((index, id)) = resolve(
        shared.params.room_index(),
        &room_ids,
        selection.room_id.as_deref(),
    ) {
        let acknowledged = last.room.as_deref() == Some(id.as_str());
        // While live, one attempt per wanted id: the daemon refuses the switch,
        // and repeating it every tick would flood the control plane. The
        // sabotage leg keeps the old lifecycle, which repeats after a timeout.
        let pending =
            !sabotage.last_sent && live && last.room_pending.as_deref() == Some(id.as_str());
        if !acknowledged && !pending {
            let mut extra = Map::new();
            extra.insert("target".into(), json!(id));
            match control.request("set_room", extra, deadline, shared) {
                Ok(reply) if reply.get("ok").and_then(Value::as_bool) == Some(true) => {
                    last.room = Some(id.clone());
                    last.room_pending = None;
                    let mut next = shared.params.selection_snapshot();
                    next.room_id = Some(id);
                    shared.params.replace_selection(next);
                    if shared.params.room_index() == EXPLICIT_ID {
                        shared.params.room_index.store(index, Ordering::Release);
                    }
                }
                Ok(reply) => {
                    if !sabotage.last_sent && live {
                        // Refused because a session is open: remember the
                        // attempt, not an applied value, and retry it when the
                        // session closes.
                        last.room_pending = Some(id);
                    } else {
                        // A real refusal (unknown/locked chain): remembering it
                        // as applied stops a retry every tick; the daemon's
                        // message is published.
                        last.room = Some(id);
                    }
                    shared.set_last_error(
                        reply
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("set_room refused"),
                    );
                }
                Err(_) => {
                    if !sabotage.last_sent && live {
                        // The reply raced the timeout. The daemon cannot apply
                        // a switch while the session is open whatever the
                        // outcome, so suppress the repeat until it closes.
                        last.room_pending = Some(id);
                    }
                }
            }
        }
    } else if !room_ids.is_empty() {
        // An out-of-range index — or a restored id the daemon no longer lists —
        // falls back to step 0, visible through the param value.
        shared.params.room_index.store(0, Ordering::Release);
    }

    if let Some((index, id)) = resolve(
        shared.params.head_index(),
        &head_ids,
        selection.head_id.as_deref(),
    ) {
        let acknowledged = last.head.as_deref() == Some(id.as_str());
        let pending =
            !sabotage.last_sent && live && last.head_pending.as_deref() == Some(id.as_str());
        if !acknowledged && !pending {
            let mut extra = Map::new();
            extra.insert("target".into(), json!(id));
            match control.request("set_head", extra, deadline, shared) {
                Ok(reply) if reply.get("ok").and_then(Value::as_bool) == Some(true) => {
                    last.head = Some(id.clone());
                    last.head_pending = None;
                    let mut next = shared.params.selection_snapshot();
                    next.head_id = Some(id);
                    shared.params.replace_selection(next);
                    if shared.params.head_index() == EXPLICIT_ID {
                        shared.params.head_index.store(index, Ordering::Release);
                    }
                }
                Ok(reply) => {
                    if !sabotage.last_sent && live {
                        last.head_pending = Some(id);
                    } else {
                        last.head = Some(id);
                    }
                    shared.set_last_error(
                        reply
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("set_head refused"),
                    );
                }
                Err(_) => {
                    if !sabotage.last_sent && live {
                        last.head_pending = Some(id);
                    }
                }
            }
        }
    } else if !head_ids.is_empty() {
        shared.params.head_index.store(0, Ordering::Release);
    }
}

/// Sleep in short slices so a stop request is honoured promptly.
fn sleep_unless_stopped(shared: &Shared, duration: Duration) {
    let deadline = Instant::now() + duration;
    loop {
        if shared.stop.load(Ordering::Acquire) {
            return;
        }
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        thread::sleep(Duration::from_millis(2).min(deadline.saturating_duration_since(now)));
    }
}

/// A session the caller already negotiated synchronously in `open_session`,
/// plus the selector state acknowledged before it opened.
pub(crate) type Start = (Control, Option<(Pcm, OpenReply)>, LastSent);

/// A failure no retry can fix: the daemon refused the protocol or the rate, and
/// only a host re-activation (or a different daemon) changes the answer.
fn protocol_terminal(failure: &OpenFailure) -> bool {
    matches!(
        failure.code(),
        Some(ErrorCode::RateUnsupported | ErrorCode::ProtocolError)
    )
}

/// Drop both transports and the session state after a lost session. The ring is
/// cleared because the next session restarts its timeline at position 0; audio
/// queued for the dead session must not be replayed into it.
fn teardown(
    shared: &Shared,
    pcm: &mut Option<Pcm>,
    control: &mut Option<Control>,
    last: &mut LastSent,
) {
    shared.session.clear();
    shared.ring.clear();
    if let Some(session) = pcm.as_ref() {
        session.close();
    }
    *pcm = None;
    *control = None;
    last.session_closed();
}

/// Spawn the worker. `start` carries a session the caller already negotiated
/// synchronously in `open_session`.
pub(crate) fn spawn(
    shared: Arc<Shared>,
    config: ShellConfig,
    rate: u32,
    max_frames: u32,
    sabotage: Sabotage,
    start: Option<Start>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("abras-relay-worker".into())
        .spawn(move || {
            run(shared, config, rate, max_frames, sabotage, start);
        })
        .expect("spawn the relay worker")
}

fn run(
    shared: Arc<Shared>,
    config: ShellConfig,
    rate: u32,
    max_frames: u32,
    sabotage: Sabotage,
    start: Option<Start>,
) {
    let mut control: Option<Control> = None;
    let mut pcm: Option<Pcm> = None;
    let mut last = LastSent::default();
    if let Some((ctl, session, applied)) = start {
        control = Some(ctl);
        // Inherit the selectors `open_session` already acknowledged. Without
        // this the first live tick would re-send them, the daemon would refuse
        // (a session is open), and the refusal would publish a spurious error.
        // Sabotage: `ABRAS_SABOTAGE_PLUGIN_LAST_SENT=1` drops the handoff.
        if !sabotage.last_sent {
            last = applied;
        }
        if let Some((session, reply)) = session {
            shared.session.store(&reply);
            shared.set_status(Status::Live, None);
            pcm = Some(session);
        }
    }

    let scratch_frames = max_frames.max(1024) as usize;
    let mut scratch = vec![0.0f32; scratch_frames * 2];
    let mut last_sent = Instant::now();
    let mut last_stats = Instant::now();
    let mut backoff = config.retry_initial;
    let mut bypassed = shared.params.bypassed();
    // A named refusal that needs a host reactivation (a rate mismatch or a
    // protocol error) is terminal: retrying cannot change the host's frozen
    // latency, so the worker idles until `close_session` stops it.
    let mut terminal = false;

    while !shared.stop.load(Ordering::Acquire) {
        if terminal {
            sleep_unless_stopped(&shared, Duration::from_millis(50));
            continue;
        }

        // 1. Control plane.
        if control.is_none() {
            shared.set_status(Status::Connecting, None);
            let deadline = Instant::now() + config.open_timeout;
            match Control::connect(&config.control_path, config.open_timeout) {
                Ok(mut ctl) => match ctl.hello(deadline, &shared, sabotage) {
                    Ok(true) => {
                        // Fresh deadline per subscription request, and no Live
                        // without the stats acknowledgement: it is the
                        // session's liveness clock. Sabotage: `_SUBSCRIBE`
                        // proceeds anyway (the pre-fix behaviour).
                        if !ctl.subscribe(config.open_timeout, &shared) && !sabotage.subscribe {
                            shared.set_status(Status::Disconnected, Some(SUBSCRIBE_REFUSED.into()));
                            sleep_unless_stopped(&shared, backoff);
                            backoff = next_backoff(backoff, config.retry_max);
                            continue;
                        }
                        control = Some(ctl);
                        // The stats subscription starts the liveness clock; the
                        // daemon pushes an event at 10 Hz from here on.
                        last_stats = Instant::now();
                        // A reconnect may reach a restarted daemon whose
                        // selection reset: re-assert it once, pre-open.
                        last.daemon_reconnected();
                        backoff = config.retry_initial;
                    }
                    Ok(false) => {
                        control = Some(ctl);
                        shared.set_status(
                            Status::Busy,
                            Some("another relay instance owns the daemon session".into()),
                        );
                        let delay = if sabotage.busy {
                            Duration::ZERO
                        } else {
                            config.busy_retry
                        };
                        sleep_unless_stopped(&shared, delay);
                    }
                    Err(failure) => {
                        let named = protocol_terminal(&failure);
                        if named && !sabotage.error_map {
                            // §2.7: a protocol/rate refusal is terminal until
                            // the host re-activates; retrying cannot change the
                            // daemon's answer.
                            shared.set_status(Status::Error, Some(failure.message().to_string()));
                            terminal = true;
                        } else {
                            let status = if named {
                                Status::Error
                            } else {
                                Status::Disconnected
                            };
                            shared.set_status(status, Some(failure.message().to_string()));
                            sleep_unless_stopped(&shared, backoff);
                            backoff = next_backoff(backoff, config.retry_max);
                        }
                    }
                },
                Err(error) => {
                    shared.set_status(Status::Disconnected, Some(error.to_string()));
                    sleep_unless_stopped(&shared, backoff);
                    backoff = next_backoff(backoff, config.retry_max);
                }
            }
            continue;
        }

        // 2. PCM plane. A control connection is established, so selector
        //    changes are applied *before* the session opens: the daemon refuses
        //    latency-changing switches while a relay session is open.
        if pcm.is_none() {
            if sabotage.reconnect {
                // Sabotage leg: a lost session is never re-opened.
                sleep_unless_stopped(&shared, Duration::from_secs(60));
                continue;
            }
            if shared.status() != Status::Busy
                && let Some(ctl) = control.as_mut()
            {
                service_params(
                    ctl,
                    &shared,
                    Instant::now() + config.io_timeout,
                    &mut last,
                    false,
                    sabotage,
                );
            }
            shared.pcm_attempts.fetch_add(1, Ordering::Relaxed);
            let deadline = Instant::now() + config.open_timeout;
            match Pcm::open(&config, rate, max_frames, deadline, sabotage) {
                Ok((session, reply)) => {
                    // §2.7 / D4: the PDC is fixed for the activation. A smaller
                    // reconnected PDC is padded (the delay line keeps the
                    // original); a larger one cannot be honoured, so stay dry
                    // and require the host to re-activate. `shared.latency` is
                    // 0 when `open_session` never opened a session, so a
                    // worker-opened first session with any real PDC is refused
                    // too: the host was told it compensates nothing.
                    let fixed = shared.latency.load(Ordering::Acquire);
                    if !sabotage.reconnect_pdc && reply.pdc_frames > fixed {
                        session.close();
                        shared.session.clear();
                        shared.set_status(
                            Status::Error,
                            Some(format!(
                                "reconnected session reports pdc {} > fixed {fixed}; \
                                 latency_change_requires_reactivate",
                                reply.pdc_frames
                            )),
                        );
                        terminal = true;
                        continue;
                    }
                    shared.session.store(&reply);
                    shared.set_status(Status::Live, None);
                    last_sent = Instant::now();
                    last_stats = Instant::now();
                    pcm = Some(session);
                    backoff = config.retry_initial;
                }
                Err(OpenFailure::Busy { message }) => {
                    shared.set_status(Status::Busy, Some(message));
                    let delay = if sabotage.busy {
                        Duration::ZERO
                    } else {
                        config.busy_retry
                    };
                    sleep_unless_stopped(&shared, delay);
                }
                Err(failure) => {
                    if !sabotage.error_map && protocol_terminal(&failure) {
                        shared.set_status(Status::Error, Some(failure.message().to_string()));
                        terminal = true;
                    } else {
                        // The pre-fix mapping (also the sabotage leg): only
                        // `rate_unsupported` is Error; everything else is a
                        // retried Disconnected.
                        let status = if failure.code() == Some(ErrorCode::RateUnsupported) {
                            Status::Error
                        } else {
                            Status::Disconnected
                        };
                        shared.set_status(status, Some(failure.message().to_string()));
                        sleep_unless_stopped(&shared, backoff);
                        backoff = next_backoff(backoff, config.retry_max);
                    }
                }
            }
            continue;
        }

        // 3. Service the open session.
        let mut poll_error: Option<String> = None;
        if let Some(ctl) = control.as_mut() {
            match ctl.poll_events(&shared, 64) {
                Ok((_lines, saw_stats)) => {
                    if saw_stats {
                        last_stats = Instant::now();
                    }
                }
                Err(error) => poll_error = Some(error.to_string()),
            }
            if poll_error.is_none() {
                // Parameter changes coalesce here. The daemon refuses a
                // latency-changing selector while a session is open: one
                // attempt per wanted id is made and remembered as pending,
                // then retried once the session closes.
                service_params(
                    ctl,
                    &shared,
                    Instant::now() + config.io_timeout,
                    &mut last,
                    true,
                    sabotage,
                );
            }
        }
        if let Some(error) = poll_error {
            shared.set_status(Status::Disconnected, Some(error));
            teardown(&shared, &mut pcm, &mut control, &mut last);
            continue;
        }
        // §2.7: a Live session with no stats event for 1 s is dead. The stats
        // subscription is the liveness clock; a daemon whose control plane
        // stalled while the PCM socket still buffers audio must not stay Live.
        if !sabotage.stale && last_stats.elapsed() >= STATS_SILENCE {
            shared.set_status(
                Status::Disconnected,
                Some(format!(
                    "no relay_stats event for {} ms; treating the session as dead",
                    STATS_SILENCE.as_millis()
                )),
            );
            teardown(&shared, &mut pcm, &mut control, &mut last);
            continue;
        }

        let now_bypassed = shared.params.bypassed();
        if now_bypassed != bypassed {
            if now_bypassed {
                shared.ring.clear();
            }
            bypassed = now_bypassed;
        }

        // Host seek/stop: drop the queued tail and re-base the daemon timeline
        // with a kind=1 frame, in band with the audio. Sabotage: `_FLUSH`
        // ignores the request (the pre-fix shell had no flush call site).
        if !sabotage.flush
            && let Some(target) = shared.take_flush()
        {
            shared.ring.clear();
            let mut lost = None;
            if let Some(session) = pcm.as_mut() {
                if let Err(error) = session.send_flush(target) {
                    lost = Some(error);
                } else {
                    last_sent = Instant::now();
                }
            }
            if let Some(error) = lost {
                shared.set_status(Status::Disconnected, Some(error.to_string()));
                shared.session.clear();
                if let Some(session) = pcm.as_ref() {
                    session.close();
                }
                pcm = None;
                last.session_closed();
                continue;
            }
        }

        if !bypassed {
            let mut lost = None;
            for _chunk in 0..8 {
                let frames = shared.ring.pop_interleaved(&mut scratch);
                if frames == 0 {
                    break;
                }
                if let Some(session) = pcm.as_mut()
                    && let Err(error) = session.send_interleaved(&scratch[..frames * 2], sabotage)
                {
                    lost = Some(error);
                    break;
                }
                shared
                    .sent_frames
                    .fetch_add(frames as u64, Ordering::Relaxed);
                last_sent = Instant::now();
                if frames < scratch_frames {
                    break;
                }
            }
            if let Some(error) = lost {
                shared.set_status(Status::Disconnected, Some(error.to_string()));
                shared.session.clear();
                shared.ring.clear();
                if let Some(session) = pcm.as_ref() {
                    session.close();
                }
                pcm = None;
                last.session_closed();
                continue;
            }
        }

        if last_sent.elapsed() >= config.keepalive
            && let Some(session) = pcm.as_mut()
        {
            match session.send_keepalive() {
                Ok(()) => last_sent = Instant::now(),
                Err(error) => {
                    shared.set_status(Status::Disconnected, Some(error.to_string()));
                    shared.session.clear();
                    session.close();
                    pcm = None;
                    last.session_closed();
                    continue;
                }
            }
        }

        shared.queue_depth.store(
            shared.ring.queued_frames().min(u32::MAX as usize) as u32,
            Ordering::Relaxed,
        );

        thread::sleep(Duration::from_millis(2));
    }

    if let Some(session) = pcm.as_ref() {
        session.close();
    }
    if let Some(ctl) = control.as_ref() {
        ctl.shutdown();
    }
    // Teardown: discard whatever the producer queued after the last send, so a
    // core that is closed and re-opened never replays stale audio. This runs on
    // the consumer side, so the ring's single-writer rule for `tail` holds.
    shared.ring.clear();
    shared.session.clear();
    shared.set_status(Status::Disconnected, None);
}

fn next_backoff(current: Duration, max: Duration) -> Duration {
    (current * 2).min(max)
}
