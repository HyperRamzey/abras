//! Typed client for the `abras-pipewire` v1 control socket, used by
//! `abras-mcp`.
//!
//! The daemon's wire contract lives in `abras-daemon-core/src/ipc.rs`. This
//! module is a *mirror*, not a link: `abras-cli` deliberately does not depend
//! on the daemon crate (the MCP server must be startable without it), so the
//! request builders, reply parser, and named error codes below are kept
//! string-identical to the daemon's by tests rather than by a shared type.
//!
//! Three verbs plus the read-only snapshot are exposed:
//!
//! | command    | fields                                      |
//! |------------|---------------------------------------------|
//! | `state`    | —                                           |
//! | `shutdown` | — (reply is the snapshot, then exit 0)      |
//! | `set_xtc`  | `span_deg`,`dist_m`,`reg_beta`,`bass_hz`    |
//!
//! `set_xtc` is specified in `docs/handoffs/daemon-lifecycle-xtc-2026-12-04.md`
//! §2.2: four required numbers, a document rather than a delta. The bounds
//! checked here (finite, span 1..=60, dist 0.2..=4.0, reg 0..=10, bass >= 0)
//! are the parse-time bounds the daemon applies before it builds the
//! canceller; the sample-rate-dependent bass check stays in the daemon's
//! builder because this client does not know the stream rate.
//!
//! Replies are typed: `{"v":1,"id":N,"ok":true,"state":{…}}` or
//! `{"v":1,"id":N,"ok":false,"error":"…","code":"…"}`. A missing or ill-typed
//! field is a protocol error, never a default — the same rule the daemon's
//! `parse_request` applies in the other direction.
//!
//! Sabotage switches (always compiled; the integration tests in
//! `tests/mcp_protocol.rs` drive each red leg in a child process):
//!   `ABRAS_SABOTAGE_MCP_CONTROL_LINE_CAP=1`   remove the reply-line cap
//!   `ABRAS_SABOTAGE_MCP_SET_XTC_SKIP_BOUNDS=1` skip the four-value bounds check
//!   `ABRAS_SABOTAGE_MCP_REFUSAL_REQUIRE_CODE=1` make a code-less refusal malformed

use serde_json::{Map, Value, json};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

/// Wire version this client speaks.
pub const PROTOCOL_VERSION: u64 = 1;

/// Socket file name inside the runtime directory (daemon-core's
/// `DEFAULT_SOCKET_FILE`).
pub const DEFAULT_SOCKET_FILE: &str = "abras-pipewire.sock";

/// Explicit socket override, matching the GUI's `ABRAS_DAEMON_SOCKET`. An
/// empty value means unset.
pub const SOCKET_ENV: &str = "ABRAS_DAEMON_SOCKET";

/// Longest accepted reply line. A telemetry snapshot is a few KiB; the cap
/// keeps a peer that streams bytes without a newline from growing the client
/// buffer without bound. An oversized line is a typed error, never truncated
/// into unparseable JSON.
pub const MAX_LINE_BYTES: usize = 1 << 20;

/// Deadlines for one write/read exchange. `set_xtc` builds a canceller on the
/// control thread (an FFT design), so the read side is the generous one. The
/// local `UnixStream::connect` itself has no timeout in std; a refused or
/// absent socket fails immediately, which is the case that matters here.
const WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

fn sabotage(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// The cap in force. The sabotage leg must go red without editing the tree.
fn max_line_bytes() -> usize {
    if sabotage("ABRAS_SABOTAGE_MCP_CONTROL_LINE_CAP") {
        usize::MAX
    } else {
        MAX_LINE_BYTES
    }
}

/// Resolve the control endpoint exactly as the daemon and the GUI do: the
/// `ABRAS_DAEMON_SOCKET` override wins, then `PIPEWIRE_RUNTIME_DIR`, then
/// `XDG_RUNTIME_DIR`. `None` when nothing is set or the override is empty;
/// callers report that state rather than guessing a shared path.
pub fn resolve_socket_path() -> Option<PathBuf> {
    std::env::var_os(SOCKET_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("PIPEWIRE_RUNTIME_DIR")
                .or_else(|| std::env::var_os("XDG_RUNTIME_DIR"))
                .map(|dir| PathBuf::from(dir).join(DEFAULT_SOCKET_FILE))
        })
}

/// One request/reply exchange over a control socket.
///
/// `exchange` receives the request as one JSON document *without* its
/// terminator and returns the reply line without its newline. `Ok(None)` means
/// the peer closed the connection without a reply — which `shutdown` treats as
/// success and every other verb treats as an error. Implementations must be
/// bounded and must not retry: one call is one round trip.
pub trait Transport {
    fn exchange(&mut self, request: &str) -> io::Result<Option<String>>;
}

#[cfg(unix)]
pub struct UnixTransport {
    reader: io::BufReader<std::os::unix::net::UnixStream>,
}

#[cfg(unix)]
impl UnixTransport {
    pub fn connect(path: &Path) -> io::Result<Self> {
        let stream = std::os::unix::net::UnixStream::connect(path)?;
        stream.set_read_timeout(Some(READ_TIMEOUT))?;
        stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
        Ok(Self {
            reader: io::BufReader::new(stream),
        })
    }
}

#[cfg(unix)]
impl Transport for UnixTransport {
    fn exchange(&mut self, request: &str) -> io::Result<Option<String>> {
        let stream = self.reader.get_mut();
        stream.write_all(request.as_bytes())?;
        stream.write_all(b"\n")?;
        stream.flush()?;
        read_line_capped(&mut self.reader, max_line_bytes())
    }
}

/// Connect the platform transport. On Unix this is a real `UnixStream`; on
/// platforms without a control-socket implementation the error names that
/// instead of silently reporting a dead daemon.
#[cfg(unix)]
pub fn connect(path: &Path) -> io::Result<Box<dyn Transport>> {
    Ok(Box::new(UnixTransport::connect(path)?))
}

#[cfg(not(unix))]
pub fn connect(_path: &Path) -> io::Result<Box<dyn Transport>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "the abras-pipewire control socket is only implemented on Unix",
    ))
}

/// The named daemon error codes (`abras-relay-protocol/src/wire.rs`), plus a
/// passthrough for a code a newer daemon invents. `Unknown` keeps the original
/// string so an MCP client still sees what the daemon said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonErrorCode {
    RateUnsupported,
    UnknownRoom,
    UnknownHead,
    SessionBusy,
    NotNegotiated,
    LatencyChangeRequiresReactivate,
    ProtocolError,
    Unknown(String),
}

impl DaemonErrorCode {
    #[must_use]
    pub fn parse(value: &str) -> Self {
        match value {
            "rate_unsupported" => Self::RateUnsupported,
            "unknown_room" => Self::UnknownRoom,
            "unknown_head" => Self::UnknownHead,
            "session_busy" => Self::SessionBusy,
            "not_negotiated" => Self::NotNegotiated,
            "latency_change_requires_reactivate" => Self::LatencyChangeRequiresReactivate,
            "protocol_error" => Self::ProtocolError,
            other => Self::Unknown(other.to_string()),
        }
    }

    /// The wire string. For `Unknown` this is the string the daemon sent.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::RateUnsupported => "rate_unsupported",
            Self::UnknownRoom => "unknown_room",
            Self::UnknownHead => "unknown_head",
            Self::SessionBusy => "session_busy",
            Self::NotNegotiated => "not_negotiated",
            Self::LatencyChangeRequiresReactivate => "latency_change_requires_reactivate",
            Self::ProtocolError => "protocol_error",
            Self::Unknown(value) => value,
        }
    }
}

/// The four `set_xtc` knobs. All four are required on the wire: a document,
/// not a delta, so a lost or duplicated line cannot leave a half-applied
/// configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XtcSpec {
    pub span_deg: f64,
    pub dist_m: f64,
    pub reg_beta: f64,
    pub bass_hz: f64,
}

impl XtcSpec {
    /// The daemon's parse-time bounds (`ipc.rs` `set_xtc` arm, mirrored from
    /// `main.rs` / `xtc.rs`). The sample-rate-dependent `bass < 0.45 * rate`
    /// check belongs to the daemon's builder, which knows the stream rate.
    pub fn validate(&self) -> Result<(), String> {
        if sabotage("ABRAS_SABOTAGE_MCP_SET_XTC_SKIP_BOUNDS") {
            return Ok(());
        }
        for (name, value) in [
            ("span_deg", self.span_deg),
            ("dist_m", self.dist_m),
            ("reg_beta", self.reg_beta),
            ("bass_hz", self.bass_hz),
        ] {
            if !value.is_finite() {
                return Err(format!("`{name}` must be finite, got {value}"));
            }
        }
        if !(1.0..=60.0).contains(&self.span_deg) {
            return Err(format!(
                "`span_deg` must be in 1..=60, got {}",
                self.span_deg
            ));
        }
        if !(0.2..=4.0).contains(&self.dist_m) {
            return Err(format!(
                "`dist_m` must be in 0.2..=4.0, got {}",
                self.dist_m
            ));
        }
        if !(0.0..=10.0).contains(&self.reg_beta) {
            return Err(format!(
                "`reg_beta` must be in 0..=10, got {}",
                self.reg_beta
            ));
        }
        if self.bass_hz < 0.0 {
            return Err(format!("`bass_hz` must be >= 0, got {}", self.bass_hz));
        }
        Ok(())
    }

    fn fields(&self) -> Value {
        json!({
            "span_deg": self.span_deg,
            "dist_m": self.dist_m,
            "reg_beta": self.reg_beta,
            "bass_hz": self.bass_hz,
        })
    }

    #[must_use]
    pub fn to_value(self) -> Value {
        self.fields()
    }
}

/// The published `state.xtc` telemetry block. `None` on the daemon (no
/// canceller was armed at startup) becomes `None` here; a present-but-ill-typed
/// block is a protocol error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XtcTelemetry {
    pub span_deg: f64,
    pub dist_m: f64,
    pub reg_beta: f64,
    pub bass_hz: f64,
    pub latency_samples: u64,
    pub generation: u64,
}

impl XtcTelemetry {
    fn from_value(value: &Value) -> Result<Self, ProtocolError> {
        let object = value
            .as_object()
            .ok_or_else(|| malformed("`state.xtc` must be an object"))?;
        Ok(Self {
            span_deg: xtc_number(object, "span_deg")?,
            dist_m: xtc_number(object, "dist_m")?,
            reg_beta: xtc_number(object, "reg_beta")?,
            bass_hz: xtc_number(object, "bass_hz")?,
            latency_samples: xtc_integer(object, "latency_samples")?,
            generation: xtc_integer(object, "generation")?,
        })
    }

    #[must_use]
    pub fn to_value(self) -> Value {
        json!({
            "span_deg": self.span_deg,
            "dist_m": self.dist_m,
            "reg_beta": self.reg_beta,
            "bass_hz": self.bass_hz,
            "latency_samples": self.latency_samples,
            "generation": self.generation,
        })
    }
}

/// The typed subset of `DaemonState` this client reasons about: the two node
/// labels, the block/rate/latency frame, and the optional XTC telemetry. The
/// full snapshot is kept as `raw` for callers that want every field.
#[derive(Debug, Clone, PartialEq)]
pub struct DaemonSnapshot {
    pub playback_state: String,
    pub capture_state: String,
    pub blocks: u64,
    pub sample_rate: u64,
    pub latency_samples: u64,
    pub xtc: Option<XtcTelemetry>,
    pub raw: Value,
}

impl DaemonSnapshot {
    pub fn from_state(state: &Value) -> Result<Self, ProtocolError> {
        let object = state
            .as_object()
            .ok_or_else(|| malformed("reply `state` must be an object"))?;
        let playback_state = text(object, "playback_state")?;
        let capture_state = text(object, "capture_state")?;
        let blocks = integer(object, "blocks")?;
        let sample_rate = integer(object, "sample_rate")?;
        let latency_samples = integer(object, "latency_samples")?;
        let xtc = match object.get("xtc") {
            None | Some(Value::Null) => None,
            Some(value) => Some(XtcTelemetry::from_value(value)?),
        };
        Ok(Self {
            playback_state,
            capture_state,
            blocks,
            sample_rate,
            latency_samples,
            xtc,
            raw: state.clone(),
        })
    }

    /// The daemon's node-label vocabulary starts at `"unconnected"`; anything
    /// else means a stream exists. This is the only lease evidence the v1
    /// state publishes, so the status tool reports it verbatim and never
    /// upgrades it into an idle verdict.
    #[must_use]
    pub fn playback_connected(&self) -> bool {
        self.playback_state != "unconnected"
    }

    #[must_use]
    pub fn capture_connected(&self) -> bool {
        self.capture_state != "unconnected"
    }
}

/// One decoded reply.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub id: Option<u64>,
    pub outcome: ReplyOutcome,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ReplyOutcome {
    Ok {
        state: Value,
    },
    Refused {
        code: Option<DaemonErrorCode>,
        message: String,
    },
}

/// A typed transport/protocol failure.
#[derive(Debug)]
pub enum ProtocolError {
    /// The socket could not be reached or the exchange failed. On a platform
    /// without a control-socket implementation this carries
    /// [`io::ErrorKind::Unsupported`].
    Io(io::Error),
    /// The reply line is not the v1 shape, has the wrong id, or is missing a
    /// mandatory field.
    Malformed(String),
    /// The reply speaks a different wire version.
    UnsupportedVersion { got: u64, expected: u64 },
    /// The peer closed after the request was written without replying.
    Eof { id: u64 },
    /// A local `set_xtc` value is outside the daemon's parse-time bounds.
    InvalidSpec(String),
    /// The daemon refused the command with (optionally) a named code.
    Refused {
        code: Option<DaemonErrorCode>,
        message: String,
    },
}

impl std::fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "control socket I/O: {error}"),
            Self::Malformed(detail) => write!(f, "malformed control reply: {detail}"),
            Self::UnsupportedVersion { got, expected } => write!(
                f,
                "the daemon speaks control protocol version {got}; this client speaks {expected}"
            ),
            Self::Eof { id } => write!(
                f,
                "the daemon closed the control connection after request {id} without a reply"
            ),
            Self::InvalidSpec(detail) => write!(f, "invalid set_xtc value: {detail}"),
            Self::Refused { message, .. } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ProtocolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

fn malformed(detail: impl Into<String>) -> ProtocolError {
    ProtocolError::Malformed(detail.into())
}

fn integer(object: &Map<String, Value>, key: &str) -> Result<u64, ProtocolError> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(format!("`{key}` must be an unsigned integer")))
}

fn xtc_number(object: &Map<String, Value>, key: &str) -> Result<f64, ProtocolError> {
    object
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| malformed(format!("`state.xtc.{key}` must be a number")))
}

fn xtc_integer(object: &Map<String, Value>, key: &str) -> Result<u64, ProtocolError> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(format!("`state.xtc.{key}` must be an unsigned integer")))
}

fn text(object: &Map<String, Value>, key: &str) -> Result<String, ProtocolError> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| malformed(format!("`{key}` must be a string")))
}

/// Parse one reply line. `expected_id` is the id this client sent; the daemon
/// echoes it, and a mismatch is a protocol error rather than a reply we might
/// attribute to the wrong request.
pub fn parse_reply(line: &str, expected_id: Option<u64>) -> Result<Reply, ProtocolError> {
    let trimmed = line.trim_end_matches(['\n', '\r']);
    let value: Value =
        serde_json::from_str(trimmed).map_err(|error| malformed(format!("not JSON: {error}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| malformed("reply must be a JSON object"))?;
    if object.contains_key("event") && !object.contains_key("ok") {
        return Err(malformed(
            "unexpected telemetry event on a request connection",
        ));
    }
    let version = object
        .get("v")
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed("`v` must be an integer"))?;
    if version != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion {
            got: version,
            expected: PROTOCOL_VERSION,
        });
    }
    let id = match object.get("id") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .ok_or_else(|| malformed("`id` must be an integer or null"))?,
        ),
    };
    if let (Some(expected), Some(got)) = (expected_id, id)
        && expected != got
    {
        return Err(malformed(format!(
            "reply id {got} does not match request id {expected}"
        )));
    }
    let ok = object
        .get("ok")
        .and_then(Value::as_bool)
        .ok_or_else(|| malformed("`ok` must be true or false"))?;
    if ok {
        let state = object
            .get("state")
            .ok_or_else(|| malformed("an ok reply must carry `state`"))?;
        if !state.is_object() {
            return Err(malformed("`state` must be an object"));
        }
        Ok(Reply {
            id,
            outcome: ReplyOutcome::Ok {
                state: state.clone(),
            },
        })
    } else {
        let message = object
            .get("error")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed("a refusal must carry a string `error`"))?
            .to_string();
        let code = match object.get("code") {
            None | Some(Value::Null) => {
                if sabotage("ABRAS_SABOTAGE_MCP_REFUSAL_REQUIRE_CODE") {
                    return Err(malformed(
                        "a refusal must carry `code` (test-only perturbation)",
                    ));
                }
                None
            }
            Some(value) => {
                Some(DaemonErrorCode::parse(value.as_str().ok_or_else(|| {
                    malformed("`code` must be a string or null")
                })?))
            }
        };
        Ok(Reply {
            id,
            outcome: ReplyOutcome::Refused { code, message },
        })
    }
}

/// Read one newline-terminated line, refusing to buffer more than `cap` bytes.
/// Returns `Ok(None)` on a clean EOF before any byte. A final line without a
/// newline is returned as-is (the caller's JSON parser decides whether it is a
/// truncated reply); the cap applies either way.
pub fn read_line_capped<R: BufRead>(reader: &mut R, cap: usize) -> io::Result<Option<String>> {
    let mut line = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            break;
        }
        match available.iter().position(|&byte| byte == b'\n') {
            Some(end) => {
                if line.len() + end > cap {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("reply line exceeded {cap} bytes"),
                    ));
                }
                line.extend_from_slice(&available[..end]);
                reader.consume(end + 1);
                break;
            }
            None => {
                let len = available.len();
                if line.len() + len > cap {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("reply line exceeded {cap} bytes"),
                    ));
                }
                line.extend_from_slice(available);
                reader.consume(len);
            }
        }
    }
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    String::from_utf8(line)
        .map(Some)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// A one-connection client. Ids start at 1 and advance per request; every
/// request is one newline-terminated JSON document.
pub struct ControlClient {
    transport: Box<dyn Transport>,
    next_id: u64,
}

/// What a `shutdown` produced. `Closed` is a success: the daemon's reply is
/// written *before* the exit flag is set, but a listener that already began
/// tearing down may close the accepted connection without a line. A write
/// failure is never `Closed` — it is an `Io` error.
#[derive(Debug, Clone, PartialEq)]
pub enum ShutdownOutcome {
    Replied(DaemonSnapshot),
    Closed,
}

impl ControlClient {
    #[must_use]
    pub fn new(transport: Box<dyn Transport>) -> Self {
        Self {
            transport,
            next_id: 1,
        }
    }

    fn request(&mut self, cmd: &str, fields: Value) -> Result<Reply, ProtocolError> {
        let id = self.next_id;
        self.next_id += 1;
        let mut object = Map::new();
        object.insert("v".to_string(), json!(PROTOCOL_VERSION));
        object.insert("id".to_string(), json!(id));
        object.insert("cmd".to_string(), json!(cmd));
        if let Value::Object(fields) = fields {
            for (key, value) in fields {
                object.insert(key, value);
            }
        }
        let line = Value::Object(object).to_string();
        match self.transport.exchange(&line).map_err(ProtocolError::Io)? {
            Some(reply) => parse_reply(&reply, Some(id)),
            None => Err(ProtocolError::Eof { id }),
        }
    }

    /// Read the daemon snapshot (`cmd:"state"`).
    pub fn state(&mut self) -> Result<DaemonSnapshot, ProtocolError> {
        let reply = self.request("state", json!({}))?;
        snapshot_from_reply(reply)
    }

    /// Ask the daemon to exit 0. Idempotent; a closed connection after the
    /// request was written is success.
    pub fn shutdown(&mut self) -> Result<ShutdownOutcome, ProtocolError> {
        match self.request("shutdown", json!({})) {
            Ok(reply) => snapshot_from_reply(reply).map(ShutdownOutcome::Replied),
            Err(ProtocolError::Eof { .. }) => Ok(ShutdownOutcome::Closed),
            Err(error) => Err(error),
        }
    }

    /// Stage a live canceller rebuild. The reply means *accepted for the next
    /// render block*, not rendered; the caller must watch `state.xtc.generation`
    /// to observe the drain.
    pub fn set_xtc(&mut self, spec: &XtcSpec) -> Result<DaemonSnapshot, ProtocolError> {
        spec.validate().map_err(ProtocolError::InvalidSpec)?;
        let reply = self.request("set_xtc", spec.fields())?;
        snapshot_from_reply(reply)
    }
}

fn snapshot_from_reply(reply: Reply) -> Result<DaemonSnapshot, ProtocolError> {
    match reply.outcome {
        ReplyOutcome::Ok { state } => DaemonSnapshot::from_state(&state),
        ReplyOutcome::Refused { code, message } => Err(ProtocolError::Refused { code, message }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    /// A scripted transport. `None` scripts a clean EOF; an empty script is a
    /// test bug and panics rather than silently returning EOF.
    struct Stub {
        replies: VecDeque<Option<String>>,
        requests: Arc<Mutex<Vec<Value>>>,
    }

    impl Transport for Stub {
        fn exchange(&mut self, request: &str) -> io::Result<Option<String>> {
            self.requests.lock().unwrap().push(
                serde_json::from_str(request)
                    .unwrap_or_else(|error| panic!("client sent non-JSON {request:?}: {error}")),
            );
            Ok(self.replies.pop_front().expect("scripted reply"))
        }
    }

    fn client(replies: Vec<Option<&str>>) -> (ControlClient, Arc<Mutex<Vec<Value>>>) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stub = Stub {
            replies: replies
                .into_iter()
                .map(|reply| reply.map(str::to_string))
                .collect(),
            requests: requests.clone(),
        };
        (ControlClient::new(Box::new(stub)), requests)
    }

    fn state_value(xtc: Option<Value>) -> Value {
        let mut state = json!({
            "ab_side": "a",
            "blocks": 42,
            "sample_rate": 48_000,
            "latency_samples": 1024,
            "playback_state": "streaming",
            "capture_state": "unconnected",
        });
        if let Some(xtc) = xtc {
            state["xtc"] = xtc;
        }
        state
    }

    fn ok_reply(id: u64, state: Value) -> String {
        json!({ "v": 1, "id": id, "ok": true, "state": state }).to_string()
    }

    #[test]
    fn state_pins_the_v1_request_and_reads_the_typed_snapshot() {
        let (mut client, requests) = client(vec![Some(&ok_reply(1, state_value(None)))]);
        let snapshot = client.state().expect("state");
        assert_eq!(
            *requests.lock().unwrap(),
            vec![json!({ "v": 1, "id": 1, "cmd": "state" })]
        );
        assert_eq!(snapshot.playback_state, "streaming");
        assert_eq!(snapshot.capture_state, "unconnected");
        assert!(snapshot.playback_connected());
        assert!(!snapshot.capture_connected());
        assert_eq!(snapshot.blocks, 42);
        assert_eq!(snapshot.sample_rate, 48_000);
        assert_eq!(snapshot.latency_samples, 1_024);
        assert_eq!(snapshot.xtc, None);
    }

    #[test]
    fn the_optional_xtc_block_is_typed() {
        let xtc = json!({
            "span_deg": 20.0,
            "dist_m": 0.9,
            "reg_beta": 0.02,
            "bass_hz": 120.0,
            "latency_samples": 1024,
            "generation": 7,
        });
        let (mut client, _) = client(vec![Some(&ok_reply(1, state_value(Some(xtc))))]);
        let snapshot = client.state().expect("state");
        let telemetry = snapshot.xtc.expect("xtc");
        assert_eq!(telemetry.span_deg, 20.0);
        assert_eq!(telemetry.dist_m, 0.9);
        assert_eq!(telemetry.reg_beta, 0.02);
        assert_eq!(telemetry.bass_hz, 120.0);
        assert_eq!(telemetry.latency_samples, 1024);
        assert_eq!(telemetry.generation, 7);
    }

    #[test]
    fn a_missing_field_is_a_typed_error_not_a_default() {
        let mut state = state_value(None);
        state.as_object_mut().unwrap().remove("blocks");
        let (mut client, _) = client(vec![Some(&ok_reply(1, state))]);
        let error = client.state().expect_err("missing blocks must fail");
        match error {
            ProtocolError::Malformed(detail) => assert!(detail.contains("blocks"), "{detail}"),
            other => panic!("expected Malformed, got {other:?}"),
        }
    }

    #[test]
    fn a_present_but_ill_typed_xtc_block_is_refused() {
        let (mut client, _) = client(vec![Some(&ok_reply(
            1,
            state_value(Some(json!("not an object"))),
        ))]);
        let error = client.state().expect_err("ill-typed xtc must fail");
        assert!(
            matches!(error, ProtocolError::Malformed(ref detail) if detail.contains("state.xtc")),
            "{error}"
        );
    }

    #[test]
    fn shutdown_accepts_a_closed_listener_after_a_written_request() {
        let (mut client, requests) = client(vec![None]);
        let outcome = client.shutdown().expect("shutdown");
        assert_eq!(outcome, ShutdownOutcome::Closed);
        assert_eq!(
            *requests.lock().unwrap(),
            vec![json!({ "v": 1, "id": 1, "cmd": "shutdown" })]
        );
    }

    #[test]
    fn shutdown_reads_the_snapshot_when_the_daemon_replies() {
        let (mut client, _) = client(vec![Some(&ok_reply(1, state_value(None)))]);
        match client.shutdown().expect("shutdown") {
            ShutdownOutcome::Replied(snapshot) => {
                assert_eq!(snapshot.sample_rate, 48_000);
            }
            other => panic!("expected a reply, got {other:?}"),
        }
    }

    #[test]
    fn set_xtc_serializes_the_four_field_document() {
        let (mut client, requests) = client(vec![Some(&ok_reply(1, state_value(None)))]);
        let spec = XtcSpec {
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        };
        client.set_xtc(&spec).expect("set_xtc");
        assert_eq!(
            *requests.lock().unwrap(),
            vec![json!({
                "v": 1,
                "id": 1,
                "cmd": "set_xtc",
                "span_deg": 20.0,
                "dist_m": 0.9,
                "reg_beta": 0.02,
                "bass_hz": 120.0,
            })]
        );
    }

    #[test]
    fn set_xtc_refuses_out_of_range_values_before_the_wire() {
        let (mut client, requests) = client(vec![]);
        let cases = [
            (
                XtcSpec {
                    span_deg: 0.0,
                    dist_m: 0.9,
                    reg_beta: 0.02,
                    bass_hz: 120.0,
                },
                "span_deg",
            ),
            (
                XtcSpec {
                    dist_m: 0.1,
                    span_deg: 20.0,
                    reg_beta: 0.02,
                    bass_hz: 120.0,
                },
                "dist_m",
            ),
            (
                XtcSpec {
                    reg_beta: 11.0,
                    span_deg: 20.0,
                    dist_m: 0.9,
                    bass_hz: 120.0,
                },
                "reg_beta",
            ),
            (
                XtcSpec {
                    bass_hz: -1.0,
                    span_deg: 20.0,
                    dist_m: 0.9,
                    reg_beta: 0.02,
                },
                "bass_hz",
            ),
        ];
        for (spec, field) in cases {
            let error = client.set_xtc(&spec).expect_err("out of range");
            assert!(
                matches!(error, ProtocolError::InvalidSpec(ref detail) if detail.contains(field)),
                "{field}: {error}"
            );
        }
        assert!(requests.lock().unwrap().is_empty(), "no wire traffic");
    }

    #[test]
    fn set_xtc_propagates_the_named_daemon_code() {
        let reply = json!({
            "v": 1,
            "id": 1,
            "ok": false,
            "error": "a relay session is open",
            "code": "session_busy",
        })
        .to_string();
        let (mut client, _) = client(vec![Some(&reply)]);
        let spec = XtcSpec {
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        };
        let error = client.set_xtc(&spec).expect_err("refused");
        match error {
            ProtocolError::Refused {
                code: Some(DaemonErrorCode::SessionBusy),
                message,
            } => assert!(message.contains("relay"), "{message}"),
            other => panic!("expected SessionBusy, got {other:?}"),
        }
    }

    /// The daemon emits code-less refusals too: an unarmed canceller, an
    /// explicit `--xtc*` flag conflict, and a failed design all use
    /// `error_reply` (no `code`). That is a typed refusal with `code: None`,
    /// not a protocol error and not a default string.
    #[test]
    fn a_plain_refusal_without_a_code_is_still_typed() {
        let reply = json!({
            "v": 1,
            "id": 1,
            "ok": false,
            "error": "this daemon has no live XTC stage",
        })
        .to_string();
        let parsed = parse_reply(&reply, Some(1)).expect("reply");
        match parsed.outcome {
            ReplyOutcome::Refused { code, message } => {
                assert_eq!(code, None);
                assert!(message.contains("live XTC stage"), "{message}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn an_unknown_daemon_code_is_preserved_verbatim() {
        let reply = json!({
            "v": 1,
            "id": 1,
            "ok": false,
            "error": "future refusal",
            "code": "future_code",
        })
        .to_string();
        let parsed = parse_reply(&reply, Some(1)).expect("reply");
        match parsed.outcome {
            ReplyOutcome::Refused { code, .. } => {
                assert_eq!(code, Some(DaemonErrorCode::Unknown("future_code".into())));
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_reply_for_another_id_is_malformed() {
        let line = ok_reply(9, state_value(None));
        let error = parse_reply(&line, Some(1)).expect_err("id mismatch");
        assert!(
            matches!(error, ProtocolError::Malformed(ref detail) if detail.contains("request id 1")),
            "{error}"
        );
    }

    #[test]
    fn an_unsupported_version_is_typed() {
        let line = json!({ "v": 2, "id": 1, "ok": true, "state": {} }).to_string();
        let error = parse_reply(&line, Some(1)).expect_err("version");
        match error {
            ProtocolError::UnsupportedVersion { got, expected } => {
                assert_eq!((got, expected), (2, 1));
            }
            other => panic!("expected UnsupportedVersion, got {other:?}"),
        }
    }

    #[test]
    fn an_oversized_line_is_refused_instead_of_buffered() {
        let mut bytes = vec![b'x'; MAX_LINE_BYTES + 1];
        bytes.push(b'\n');
        let error = read_line_capped(&mut Cursor::new(bytes), MAX_LINE_BYTES)
            .expect_err("an oversized line must fail");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn the_line_cap_counts_bytes_before_the_newline() {
        let mut exact = vec![b'x'; MAX_LINE_BYTES];
        exact.push(b'\n');
        let line = read_line_capped(&mut Cursor::new(exact), MAX_LINE_BYTES)
            .expect("a line at the cap is accepted")
            .expect("a line");
        assert_eq!(line.len(), MAX_LINE_BYTES);
        let mut over = vec![b'x'; MAX_LINE_BYTES + 1];
        over.push(b'\n');
        assert!(read_line_capped(&mut Cursor::new(over), MAX_LINE_BYTES).is_err());
    }

    #[test]
    fn a_clean_eof_before_any_byte_is_none() {
        assert_eq!(
            read_line_capped(&mut Cursor::new(Vec::new()), MAX_LINE_BYTES).expect("eof"),
            None
        );
    }

    #[test]
    fn a_telemetry_event_on_a_request_connection_is_malformed() {
        let line = json!({ "v": 1, "event": "telemetry", "state": {} }).to_string();
        assert!(matches!(
            parse_reply(&line, None),
            Err(ProtocolError::Malformed(_))
        ));
    }
}
