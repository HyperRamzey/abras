//! Version-2 control and PCM-handshake types and their wire builders.
//!
//! Every string here is the contract: the daemon and both plugin shells import
//! these constants instead of typing message names twice.

use serde_json::{Value, json};

pub use crate::RELAY_PROTOCOL_VERSION;

use crate::{SUPPORTED_RATES, pdc_frames};

/// `relay_hello` — negotiate version 2 and learn the daemon's capabilities.
pub const CMD_RELAY_HELLO: &str = "relay_hello";
/// `relay_stats` — queue/PDC statistics subscription.
pub const CMD_RELAY_STATS: &str = "relay_stats";
/// `meter_subscribe` — limiter/PPM meter subscription.
pub const CMD_METER_SUBSCRIBE: &str = "meter_subscribe";
/// `reset_meters` — clear the max-GR latch and the PPM holds.
pub const CMD_RESET_METERS: &str = "reset_meters";
/// `list_sources` — enumerate rooms and heads.
pub const CMD_LIST_SOURCES: &str = "list_sources";
/// `set_room` — select a room by id.
pub const CMD_SET_ROOM: &str = "set_room";
/// `set_head` — select a head by id.
pub const CMD_SET_HEAD: &str = "set_head";

/// Every control command this version defines.
pub const RELAY_COMMANDS: [&str; 7] = [
    CMD_RELAY_HELLO,
    CMD_RELAY_STATS,
    CMD_METER_SUBSCRIBE,
    CMD_RESET_METERS,
    CMD_LIST_SOURCES,
    CMD_SET_ROOM,
    CMD_SET_HEAD,
];

/// Features a version-2 daemon reports in `relay_hello`.
pub const RELAY_FEATURES: [&str; 3] = ["meters", "selector", "relay"];

/// Named error codes. A shell branches on `code`; `error` stays for logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ErrorCode {
    #[error("rate_unsupported")]
    RateUnsupported,
    #[error("unknown_room")]
    UnknownRoom,
    #[error("unknown_head")]
    UnknownHead,
    #[error("session_busy")]
    SessionBusy,
    #[error("not_negotiated")]
    NotNegotiated,
    #[error("latency_change_requires_reactivate")]
    LatencyChangeRequiresReactivate,
    #[error("protocol_error")]
    ProtocolError,
}

impl ErrorCode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RateUnsupported => "rate_unsupported",
            Self::UnknownRoom => "unknown_room",
            Self::UnknownHead => "unknown_head",
            Self::SessionBusy => "session_busy",
            Self::NotNegotiated => "not_negotiated",
            Self::LatencyChangeRequiresReactivate => "latency_change_requires_reactivate",
            Self::ProtocolError => "protocol_error",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "rate_unsupported" => Self::RateUnsupported,
            "unknown_room" => Self::UnknownRoom,
            "unknown_head" => Self::UnknownHead,
            "session_busy" => Self::SessionBusy,
            "not_negotiated" => Self::NotNegotiated,
            "latency_change_requires_reactivate" => Self::LatencyChangeRequiresReactivate,
            "protocol_error" => Self::ProtocolError,
            _ => return None,
        })
    }
}

/// Why a relay line was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WireError {
    #[error("malformed relay message: {0}")]
    Malformed(String),
    #[error("unsupported relay protocol version {got}; this build speaks version {expected}")]
    UnsupportedVersion { got: u64, expected: u64 },
}

/// Parse one control or handshake line into its JSON object.
fn parse_object(line: &str) -> Result<serde_json::Map<String, Value>, WireError> {
    let value: Value = serde_json::from_str(line)
        .map_err(|error| WireError::Malformed(format!("not JSON: {error}")))?;
    match value {
        Value::Object(object) => Ok(object),
        _ => Err(WireError::Malformed(
            "relay message must be a JSON object".into(),
        )),
    }
}

fn version(object: &serde_json::Map<String, Value>, expected: u64) -> Result<u64, WireError> {
    let got = object
        .get("v")
        .and_then(Value::as_u64)
        .ok_or_else(|| WireError::Malformed("`v` must be an integer".into()))?;
    if got != expected {
        return Err(WireError::UnsupportedVersion { got, expected });
    }
    Ok(got)
}

fn string<'a>(object: &'a serde_json::Map<String, Value>, key: &str) -> Result<&'a str, WireError> {
    object
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| WireError::Malformed(format!("`{key}` must be a string")))
}

fn integer(object: &serde_json::Map<String, Value>, key: &str) -> Result<u64, WireError> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| WireError::Malformed(format!("`{key}` must be an unsigned integer")))
}

fn optional_integer(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<u64>, WireError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| WireError::Malformed(format!("`{key}` must be an unsigned integer"))),
    }
}

fn command(object: &serde_json::Map<String, Value>) -> Result<&str, WireError> {
    string(object, "cmd")
}

/// A parsed `relay_hello` request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelayHello {
    pub protocol: u64,
}

/// Parse `{"v":2,"cmd":"relay_hello","protocol":2}`.
pub fn parse_relay_hello(line: &str) -> Result<RelayHello, WireError> {
    let object = parse_object(line)?;
    version(&object, RELAY_PROTOCOL_VERSION)?;
    if command(&object)? != CMD_RELAY_HELLO {
        return Err(WireError::Malformed(format!(
            "expected command `{CMD_RELAY_HELLO}`"
        )));
    }
    let protocol = integer(&object, "protocol")?;
    if protocol != RELAY_PROTOCOL_VERSION {
        return Err(WireError::Malformed(format!(
            "`protocol` must be {RELAY_PROTOCOL_VERSION}, got {protocol}"
        )));
    }
    Ok(RelayHello { protocol })
}

/// The daemon's `relay_hello` reply body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelayHelloReply {
    pub rates: Vec<u32>,
    pub latency_samples: u32,
    pub session_busy: bool,
}

impl RelayHelloReply {
    /// Advertise the standard set; used by a build whose chain accepts any rate.
    #[must_use]
    pub fn standard(latency_samples: u32, session_busy: bool) -> Self {
        Self {
            rates: SUPPORTED_RATES.to_vec(),
            latency_samples,
            session_busy,
        }
    }
}

/// Build the `relay_hello` reply line.
#[must_use]
pub fn relay_hello_reply(id: Option<u64>, reply: &RelayHelloReply) -> String {
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "ok": true,
        "relay": {
            "protocol": RELAY_PROTOCOL_VERSION,
            "rates": reply.rates,
            "max_payload_bytes": crate::MAX_PAYLOAD_BYTES,
            "latency_samples": reply.latency_samples,
            "session": if reply.session_busy { "busy" } else { "free" },
            "features": RELAY_FEATURES,
        }
    })
    .to_string();
    line.push('\n');
    line
}

/// PCM session mode. `Player` is the v1 file-player behaviour, unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmMode {
    Player,
    Relay,
}

impl PcmMode {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Player => "player",
            Self::Relay => "relay",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "player" => Some(Self::Player),
            "relay" => Some(Self::Relay),
            _ => None,
        }
    }
}

/// One parsed `pcm_open` handshake, version 1 or 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcmOpenRequest {
    /// `1` or `2`, as received.
    pub version: u64,
    pub mode: PcmMode,
    pub rate: u32,
    pub channels: u16,
    /// Client's requested pre-roll; `0` means "not requested".
    pub pre_roll_frames: u32,
    /// The host's block size, when it states one; `0` means "not stated".
    pub block_frames: u32,
}

impl PcmOpenRequest {
    #[must_use]
    pub fn is_relay(&self) -> bool {
        self.mode == PcmMode::Relay
    }
}

/// Parse the one-line `pcm_open` handshake.
///
/// Version 1 requires `rate`, `channels` and `format` exactly as the daemon
/// has always accepted them. Version 2 adds `mode`, `pre_roll_frames` and
/// `block_frames`; an absent `mode` still means `player`, so a v2 daemon can
/// parse a v1-shaped line and keep its old behaviour.
pub fn parse_pcm_open(line: &str) -> Result<PcmOpenRequest, WireError> {
    let object = parse_object(line)?;
    let version = object
        .get("v")
        .and_then(Value::as_u64)
        .ok_or_else(|| WireError::Malformed("`v` must be an integer".into()))?;
    if version != 1 && version != RELAY_PROTOCOL_VERSION {
        return Err(WireError::UnsupportedVersion {
            got: version,
            expected: RELAY_PROTOCOL_VERSION,
        });
    }
    if command(&object)? != "pcm_open" {
        return Err(WireError::Malformed("expected command `pcm_open`".into()));
    }
    let format = string(&object, "format")?;
    if format != "f32le" {
        return Err(WireError::Malformed(format!(
            "`format` must be \"f32le\", got \"{format}\""
        )));
    }
    let rate = integer(&object, "rate")?;
    let rate = u32::try_from(rate)
        .ok()
        .filter(|rate| *rate > 0)
        .ok_or_else(|| WireError::Malformed("`rate` must be a positive 32-bit integer".into()))?;
    let channels = integer(&object, "channels")?;
    let channels = u16::try_from(channels)
        .map_err(|_| WireError::Malformed("`channels` does not fit in 16 bits".into()))?;
    if channels != 2 {
        return Err(WireError::Malformed(format!(
            "`channels` must be 2, got {channels}"
        )));
    }
    let mode = match object.get("mode") {
        None => PcmMode::Player,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| WireError::Malformed("`mode` must be a string".into()))?;
            PcmMode::parse(text).ok_or_else(|| {
                WireError::Malformed(format!("unknown `mode` \"{text}\" (player, relay)"))
            })?
        }
    };
    let pre_roll_frames = optional_integer(&object, "pre_roll_frames")?.unwrap_or(0);
    let pre_roll_frames = u32::try_from(pre_roll_frames)
        .map_err(|_| WireError::Malformed("`pre_roll_frames` does not fit in 32 bits".into()))?;
    let block_frames = optional_integer(&object, "block_frames")?.unwrap_or(0);
    let block_frames = u32::try_from(block_frames)
        .map_err(|_| WireError::Malformed("`block_frames` does not fit in 32 bits".into()))?;
    Ok(PcmOpenRequest {
        version,
        mode,
        rate,
        channels,
        pre_roll_frames,
        block_frames,
    })
}

/// The daemon's authoritative version-2 handshake reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelayOpenReply {
    pub rate: u32,
    pub pre_roll_frames: u32,
    pub latency_samples: u32,
    pub quantum: u32,
    pub queue_frames: u32,
    pub session_id: u64,
}

impl RelayOpenReply {
    #[must_use]
    pub fn pdc_frames(&self) -> u32 {
        pdc_frames(self.pre_roll_frames, self.latency_samples)
    }
}

/// Build the version-2 `pcm_open` reply line.
#[must_use]
pub fn relay_open_reply(reply: &RelayOpenReply) -> String {
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "ok": true,
        "pcm": {
            "rate": reply.rate,
            "channels": 2,
            "format": "f32le",
            "max_payload_bytes": crate::MAX_PAYLOAD_BYTES,
            "pre_roll_frames": reply.pre_roll_frames,
            "latency_samples": reply.latency_samples,
            "pdc_frames": reply.pdc_frames(),
            "quantum": reply.quantum,
            "queue_frames": reply.queue_frames,
            "session_id": reply.session_id,
        }
    })
    .to_string();
    line.push('\n');
    line
}

/// Queue and PDC statistics carried by a `relay_stats` event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelayStats {
    pub queued_frames: u32,
    pub target_frames: u32,
    pub underrun_frames: u64,
    pub overrun_frames: u64,
    /// Measured clock-ratio error; `0.0` on a daemon whose input and output
    /// share one clock and which therefore has nothing to measure.
    pub drift_ppm: f64,
    pub pdc_frames: u32,
    pub generation: u64,
}

/// Build a `relay_stats` event line.
#[must_use]
pub fn relay_stats_event(seq: u64, session_id: u64, stats: &RelayStats) -> String {
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "event": "relay_stats",
        "seq": seq,
        "session_id": session_id,
        "stats": {
            "queued_frames": stats.queued_frames,
            "target_frames": stats.target_frames,
            "underrun_frames": stats.underrun_frames,
            "overrun_frames": stats.overrun_frames,
            "drift_ppm": stats.drift_ppm,
            "pdc_frames": stats.pdc_frames,
            "generation": stats.generation,
        }
    })
    .to_string();
    line.push('\n');
    line
}

/// The three PPM Type II display banks, already in dB.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PpmBanks {
    pub input_db: [f64; 2],
    pub reduction_db: [f64; 2],
    pub output_db: [f64; 2],
}

/// One meter event's payload.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeterPayload {
    pub pre_tp_lin: [f32; 2],
    pub gr_db: [f32; 2],
    pub post_tp_lin: [f32; 2],
    /// Blocks observed since the previous event. `0` means the render path did
    /// not run; the shell must not advance its hold latch.
    pub blocks: u64,
    pub ppm: PpmBanks,
    pub max_gr_db: f64,
}

/// Build a `meter` event line.
#[must_use]
pub fn meter_event(seq: u64, session_id: u64, meter: &MeterPayload) -> String {
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "event": "meter",
        "seq": seq,
        "session_id": session_id,
        "meter": {
            "pre_tp_lin": meter.pre_tp_lin,
            "gr_db": meter.gr_db,
            "post_tp_lin": meter.post_tp_lin,
            "blocks": meter.blocks,
            "ppm": {
                "input_db": meter.ppm.input_db,
                "reduction_db": meter.ppm.reduction_db,
                "output_db": meter.ppm.output_db,
            },
            "max_gr_db": meter.max_gr_db,
        }
    })
    .to_string();
    line.push('\n');
    line
}

/// One selectable room.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoomEntry {
    pub id: String,
    pub label: String,
}

/// One selectable head. `kind` is `synth`, `sofa`, `mesh` or `profile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadEntry {
    pub id: String,
    pub kind: String,
}

/// The `list_sources` payload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sources {
    pub rooms: Vec<RoomEntry>,
    pub heads: Vec<HeadEntry>,
}

/// Build a `list_sources` reply line.
#[must_use]
pub fn sources_reply(id: Option<u64>, sources: &Sources) -> String {
    let rooms: Vec<Value> = sources
        .rooms
        .iter()
        .map(|room| json!({"id": room.id, "label": room.label}))
        .collect();
    let heads: Vec<Value> = sources
        .heads
        .iter()
        .map(|head| json!({"id": head.id, "kind": head.kind}))
        .collect();
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "ok": true,
        "sources": {"rooms": rooms, "heads": heads},
    })
    .to_string();
    line.push('\n');
    line
}

/// An applied room/head selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveChain {
    /// `"room"` or `"head"`.
    pub kind: &'static str,
    pub id: String,
    pub generation: u64,
    pub latency_samples: u32,
}

/// Build the `set_room`/`set_head` acceptance line.
#[must_use]
pub fn active_reply(id: Option<u64>, active: &ActiveChain) -> String {
    let mut line = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "ok": true,
        "active": {
            active.kind: active.id,
            "generation": active.generation,
            "latency_samples": active.latency_samples,
        }
    })
    .to_string();
    line.push('\n');
    line
}

/// Build a named version-2 error reply.
#[must_use]
pub fn error_reply(id: Option<u64>, code: ErrorCode, message: &str) -> String {
    error_reply_with_supported(id, code, message, &[])
}

/// Build a named version-2 error reply that also carries the supported rates,
/// which is what `rate_unsupported` must answer with.
#[must_use]
pub fn error_reply_with_supported(
    id: Option<u64>,
    code: ErrorCode,
    message: &str,
    supported: &[u32],
) -> String {
    let mut value = json!({
        "v": RELAY_PROTOCOL_VERSION,
        "id": id,
        "ok": false,
        "code": code.as_str(),
        "error": message,
    });
    if !supported.is_empty()
        && let Some(object) = value.as_object_mut()
    {
        object.insert("supported".to_string(), json!(supported));
    }
    let mut line = value.to_string();
    line.push('\n');
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_named_error_code_round_trips() {
        for code in [
            ErrorCode::RateUnsupported,
            ErrorCode::UnknownRoom,
            ErrorCode::UnknownHead,
            ErrorCode::SessionBusy,
            ErrorCode::NotNegotiated,
            ErrorCode::LatencyChangeRequiresReactivate,
            ErrorCode::ProtocolError,
        ] {
            assert_eq!(ErrorCode::parse(code.as_str()), Some(code));
        }
        assert_eq!(ErrorCode::parse("nope"), None);
    }

    #[test]
    fn hello_parses_only_version_2() {
        assert_eq!(
            parse_relay_hello(r#"{"v":2,"cmd":"relay_hello","protocol":2}"#).unwrap(),
            RelayHello { protocol: 2 }
        );
        assert!(matches!(
            parse_relay_hello(r#"{"v":1,"cmd":"relay_hello","protocol":2}"#),
            Err(WireError::UnsupportedVersion { got: 1, .. })
        ));
        assert!(parse_relay_hello(r#"{"v":2,"cmd":"relay_hello"}"#).is_err());
    }

    #[test]
    fn pcm_open_accepts_v1_and_v2_shapes() {
        let v1 = parse_pcm_open(
            r#"{"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#,
        )
        .unwrap();
        assert_eq!(v1.version, 1);
        assert_eq!(v1.mode, PcmMode::Player);
        assert_eq!(v1.pre_roll_frames, 0);

        let v2 = parse_pcm_open(
            r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":2,"format":"f32le","pre_roll_frames":960,"block_frames":512}"#,
        )
        .unwrap();
        assert_eq!(v2.mode, PcmMode::Relay);
        assert_eq!(v2.pre_roll_frames, 960);
        assert_eq!(v2.block_frames, 512);
        assert!(v2.is_relay());

        assert!(matches!(
            parse_pcm_open(
                r#"{"v":3,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}"#
            ),
            Err(WireError::UnsupportedVersion { got: 3, .. })
        ));
        for bad in [
            r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":0,"channels":2,"format":"f32le"}"#,
            r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":1,"format":"f32le"}"#,
            r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":2,"format":"f64le"}"#,
            r#"{"v":2,"cmd":"pcm_open","mode":"nope","rate":48000,"channels":2,"format":"f32le"}"#,
        ] {
            assert!(parse_pcm_open(bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn replies_carry_every_contract_field() {
        let hello: Value = serde_json::from_str(
            relay_hello_reply(
                Some(3),
                &RelayHelloReply {
                    rates: vec![48_000],
                    latency_samples: 721,
                    session_busy: false,
                },
            )
            .trim_end(),
        )
        .unwrap();
        assert_eq!(hello["relay"]["protocol"], 2);
        assert_eq!(hello["relay"]["rates"][0], 48_000);
        assert_eq!(hello["relay"]["max_payload_bytes"], 65_536);
        assert_eq!(hello["relay"]["session"], "free");
        assert_eq!(hello["relay"]["features"][0], "meters");

        let open: Value = serde_json::from_str(
            relay_open_reply(&RelayOpenReply {
                rate: 48_000,
                pre_roll_frames: 2_304,
                latency_samples: 721,
                quantum: 1024,
                queue_frames: 4_800,
                session_id: 7,
            })
            .trim_end(),
        )
        .unwrap();
        assert_eq!(open["pcm"]["pre_roll_frames"], 2_304);
        assert_eq!(open["pcm"]["pdc_frames"], 3_025);
        assert_eq!(open["pcm"]["session_id"], 7);
    }
}
