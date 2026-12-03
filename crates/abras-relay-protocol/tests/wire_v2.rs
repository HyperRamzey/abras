//! M0 gate: the version-2 wire contract, exercised through the public API.
//!
//! Every test here is a contract pin, not an example: the message names, the
//! error-code strings, the handshake fields, the keepalive kind, the idle
//! window, the supported-rate set and the pre-roll arithmetic are the numbers
//! the plugin shells will branch on.

use abras_relay_protocol::frame::{FrameHeader, FrameKind, HEADER_BYTES};
use abras_relay_protocol::ppm::PpmFollower;
use abras_relay_protocol::wire::{
    self, ActiveChain, ErrorCode, HeadEntry, MeterPayload, PcmMode, PpmBanks, RelayHelloReply,
    RelayOpenReply, RelayStats, RoomEntry, Sources,
};
use abras_relay_protocol::{
    GRID_FRAMES, KEEPALIVE_INTERVAL, MAX_PAYLOAD_BYTES, METER_DEFAULT_HZ, METER_MAX_HZ,
    QUEUE_CAPACITY_MS, QUEUE_MIN_MS, RELAY_IDLE_TIMEOUT, RELAY_PROTOCOL_VERSION, STATS_DEFAULT_HZ,
    STATS_MAX_HZ, SUPPORTED_RATES, clamp_pre_roll, minimum_queue_frames, pdc_frames,
    pre_roll_bounds, queue_frames,
};
use serde_json::Value;
use std::time::Duration;

fn parse(line: &str) -> Value {
    serde_json::from_str(line.trim_end()).expect("reply is one JSON line")
}

#[test]
fn the_message_set_is_exactly_the_contract() {
    assert_eq!(
        wire::RELAY_COMMANDS,
        [
            "relay_hello",
            "relay_stats",
            "meter_subscribe",
            "reset_meters",
            "list_sources",
            "set_room",
            "set_head"
        ]
    );
    assert_eq!(RELAY_PROTOCOL_VERSION, 2);
    assert_eq!(MAX_PAYLOAD_BYTES, 65_536);
    assert_eq!(METER_DEFAULT_HZ, 30);
    assert_eq!(METER_MAX_HZ, 60);
    assert_eq!(STATS_DEFAULT_HZ, 10);
    assert_eq!(STATS_MAX_HZ, 10);
    assert_eq!(QUEUE_MIN_MS, 5);
    assert_eq!(QUEUE_CAPACITY_MS, 100);
    assert_eq!(RELAY_IDLE_TIMEOUT, Duration::from_secs(60));
    assert_eq!(KEEPALIVE_INTERVAL, Duration::from_secs(5));
}

#[test]
fn the_supported_rate_set_is_the_contract_set() {
    assert_eq!(
        SUPPORTED_RATES,
        [44_100, 48_000, 88_200, 96_000, 176_400, 192_000]
    );
}

#[test]
fn every_error_code_parses_back_and_appears_in_a_reply() {
    for code in [
        ErrorCode::RateUnsupported,
        ErrorCode::UnknownRoom,
        ErrorCode::UnknownHead,
        ErrorCode::SessionBusy,
        ErrorCode::NotNegotiated,
        ErrorCode::LatencyChangeRequiresReactivate,
        ErrorCode::ProtocolError,
    ] {
        let line = wire::error_reply(Some(9), code, "detail");
        let value = parse(&line);
        assert_eq!(value["v"], 2);
        assert_eq!(value["id"], 9);
        assert_eq!(value["ok"], false);
        assert_eq!(value["code"], code.as_str());
        assert_eq!(value["error"], "detail");
        assert_eq!(ErrorCode::parse(code.as_str()), Some(code));
    }
    let rate = parse(&wire::error_reply_with_supported(
        None,
        ErrorCode::RateUnsupported,
        "no",
        &[48_000],
    ));
    assert_eq!(rate["code"], "rate_unsupported");
    assert_eq!(rate["supported"][0], 48_000);
}

#[test]
fn hello_reply_carries_every_negotiation_field() {
    let line = wire::relay_hello_reply(
        Some(1),
        &RelayHelloReply {
            rates: vec![48_000],
            latency_samples: 721,
            session_busy: true,
        },
    );
    let value = parse(&line);
    assert_eq!(value["relay"]["protocol"], 2);
    assert_eq!(value["relay"]["rates"], serde_json::json!([48_000]));
    assert_eq!(value["relay"]["max_payload_bytes"], 65_536);
    assert_eq!(value["relay"]["latency_samples"], 721);
    assert_eq!(value["relay"]["session"], "busy");
    assert_eq!(
        value["relay"]["features"],
        serde_json::json!(["meters", "selector", "relay"])
    );
    assert_eq!(
        wire::parse_relay_hello(r#"{"v":2,"cmd":"relay_hello","protocol":2}"#)
            .unwrap()
            .protocol,
        2
    );
}

#[test]
fn handshake_v2_matrix_stays_on_the_grid_and_inside_the_bounds() {
    for rate in SUPPORTED_RATES {
        let queue = queue_frames(rate);
        let min = minimum_queue_frames(rate);
        assert_eq!(queue % GRID_FRAMES, 0);
        assert_eq!(min % GRID_FRAMES, 0);
        assert!(min <= queue, "{rate}: min {min} > queue {queue}");
        for quantum in [64u32, 128, 256, 512, 1024, 2048] {
            let (lower, upper) = pre_roll_bounds(quantum, queue);
            assert_eq!(lower % GRID_FRAMES, 0);
            assert_eq!(upper % GRID_FRAMES, 0);
            assert!(lower <= upper);
            for requested in [0u32, 1, 928, 960, 2_304, 4_800, 65_536, u32::MAX] {
                let honored = clamp_pre_roll(requested, quantum, queue);
                assert_eq!(honored % GRID_FRAMES, 0, "{rate}/{quantum}/{requested}");
                assert!(
                    (lower..=upper).contains(&honored),
                    "{rate}/{quantum}/{requested}: {honored} outside [{lower}, {upper}]"
                );
            }
        }
    }

    // The v2 handshake request and reply agree on the honored pre-roll and the
    // PDC total is exactly pre-roll + algorithmic latency.
    let request = wire::parse_pcm_open(
        r#"{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":2,"format":"f32le","pre_roll_frames":960,"block_frames":512}"#,
    )
    .unwrap();
    assert_eq!(request.mode, PcmMode::Relay);
    let queue = queue_frames(request.rate);
    let honored = clamp_pre_roll(request.pre_roll_frames, 1024, queue);
    let reply = wire::relay_open_reply(&RelayOpenReply {
        rate: request.rate,
        pre_roll_frames: honored,
        latency_samples: 721,
        quantum: 1024,
        queue_frames: queue,
        session_id: 42,
    });
    let value = parse(&reply);
    assert_eq!(value["pcm"]["pre_roll_frames"], honored);
    assert_eq!(value["pcm"]["latency_samples"], 721);
    assert_eq!(value["pcm"]["pdc_frames"], honored + 721);
    assert_eq!(value["pcm"]["quantum"], 1024);
    assert_eq!(value["pcm"]["queue_frames"], queue);
    assert_eq!(value["pcm"]["session_id"], 42);
    assert_eq!(pdc_frames(honored, 721), honored + 721);
}

#[test]
fn keepalive_is_kind_two_on_the_wire() {
    let header = FrameHeader::keepalive(48_000, 9_600);
    let bytes = header.to_bytes().unwrap();
    assert_eq!(bytes.len(), HEADER_BYTES);
    assert_eq!(&bytes[..4], b"ABR1");
    assert_eq!(bytes[4], 2);
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(bytes[20..28].try_into().unwrap()), 9_600);
    let parsed = FrameHeader::from_bytes(&bytes).unwrap();
    assert_eq!(parsed.kind, FrameKind::Keepalive);
    assert_eq!(parsed.position, 9_600);
}

#[test]
fn stats_and_meter_events_carry_the_contract_objects() {
    let stats = parse(&wire::relay_stats_event(
        3,
        42,
        &RelayStats {
            queued_frames: 2_400,
            target_frames: 2_304,
            underrun_frames: 0,
            overrun_frames: 1,
            drift_ppm: 0.0,
            pdc_frames: 3_025,
            generation: 2,
        },
    ));
    assert_eq!(stats["event"], "relay_stats");
    assert_eq!(stats["seq"], 3);
    assert_eq!(stats["session_id"], 42);
    assert_eq!(stats["stats"]["queued_frames"], 2_400);
    assert_eq!(stats["stats"]["target_frames"], 2_304);
    assert_eq!(stats["stats"]["pdc_frames"], 3_025);
    assert_eq!(stats["stats"]["generation"], 2);
    assert_eq!(stats["stats"]["drift_ppm"], 0.0);

    let meter = parse(&wire::meter_event(
        4,
        42,
        &MeterPayload {
            pre_tp_lin: [0.5, 0.25],
            gr_db: [1.5, 0.0],
            post_tp_lin: [0.375, 0.25],
            blocks: 7,
            ppm: PpmBanks {
                input_db: [-6.0, -12.0],
                reduction_db: [1.5, 0.0],
                output_db: [-7.5, -12.0],
            },
            max_gr_db: 3.0,
        },
    ));
    assert_eq!(meter["event"], "meter");
    assert_eq!(meter["meter"]["pre_tp_lin"], serde_json::json!([0.5, 0.25]));
    assert_eq!(meter["meter"]["gr_db"], serde_json::json!([1.5, 0.0]));
    assert_eq!(
        meter["meter"]["post_tp_lin"],
        serde_json::json!([0.375, 0.25])
    );
    assert_eq!(meter["meter"]["blocks"], 7);
    assert_eq!(meter["meter"]["ppm"]["input_db"][0], -6.0);
    assert_eq!(meter["meter"]["ppm"]["reduction_db"][0], 1.5);
    assert_eq!(meter["meter"]["ppm"]["output_db"][1], -12.0);
    assert_eq!(meter["meter"]["max_gr_db"], 3.0);
}

/// Contract pin: internal meter state is N-channel (`LimiterReading::channels`
/// in `abras-core`), but the relay wire is the legacy 2-lane mirror by
/// contract. A future multichannel wire needs a protocol version bump rather
/// than silently widening these arrays or adding a `channels` field.
#[test]
fn meter_event_carries_exactly_the_two_wide_legacy_mirror() {
    let payload = MeterPayload {
        pre_tp_lin: [0.625, 0.375],
        gr_db: [2.5, 4.75],
        post_tp_lin: [0.875, 0.125],
        blocks: 7,
        ppm: PpmBanks {
            input_db: [-6.25, -12.5],
            reduction_db: [1.5, 0.0],
            output_db: [-7.75, -11.25],
        },
        max_gr_db: 3.5,
    };

    // Compile-time width pins: widening a wire field is a compile error at
    // this test site, before any JSON assertion can run.
    let _: [f32; 2] = payload.pre_tp_lin;
    let _: [f32; 2] = payload.gr_db;
    let _: [f32; 2] = payload.post_tp_lin;
    let _: [f64; 2] = payload.ppm.input_db;
    let _: [f64; 2] = payload.ppm.reduction_db;
    let _: [f64; 2] = payload.ppm.output_db;

    let line = wire::meter_event(7, 42, &payload);
    println!("meter line: {}", line.trim_end());
    let value = parse(&line);

    assert_eq!(value["v"], 2);
    assert_eq!(value["event"], "meter");
    assert_eq!(value["seq"], 7);
    assert_eq!(value["session_id"], 42);

    let meter = value["meter"].as_object().expect("meter is an object");
    assert!(
        !meter.contains_key("channels"),
        "the N-channel vector must not appear on the legacy wire"
    );
    assert_eq!(meter["blocks"], 7);
    assert_eq!(meter["max_gr_db"], 3.5);

    let lanes = |object: &serde_json::Map<String, Value>, key: &str, label: &str| -> Vec<f64> {
        let array = object[key]
            .as_array()
            .unwrap_or_else(|| panic!("`{label}` is a JSON array"));
        assert_eq!(array.len(), 2, "`{label}` is the legacy 2-lane mirror");
        array
            .iter()
            .map(|lane| lane.as_f64().expect("lane is a number"))
            .collect()
    };

    assert_eq!(
        lanes(meter, "pre_tp_lin", "meter.pre_tp_lin"),
        [0.625, 0.375]
    );
    assert_eq!(lanes(meter, "gr_db", "meter.gr_db"), [2.5, 4.75]);
    assert_eq!(
        lanes(meter, "post_tp_lin", "meter.post_tp_lin"),
        [0.875, 0.125]
    );

    let ppm = meter["ppm"].as_object().expect("ppm is an object");
    assert_eq!(lanes(ppm, "input_db", "meter.ppm.input_db"), [-6.25, -12.5]);
    assert_eq!(
        lanes(ppm, "reduction_db", "meter.ppm.reduction_db"),
        [1.5, 0.0]
    );
    assert_eq!(
        lanes(ppm, "output_db", "meter.ppm.output_db"),
        [-7.75, -11.25]
    );
}

#[test]
fn sources_and_active_chain_replies_have_the_documented_shape() {
    let sources = parse(&wire::sources_reply(
        Some(5),
        &Sources {
            rooms: vec![RoomEntry {
                id: "anechoic".into(),
                label: "Anechoic".into(),
            }],
            heads: vec![HeadEntry {
                id: "synthesized".into(),
                kind: "synth".into(),
            }],
        },
    ));
    assert_eq!(sources["sources"]["rooms"][0]["id"], "anechoic");
    assert_eq!(sources["sources"]["rooms"][0]["label"], "Anechoic");
    assert_eq!(sources["sources"]["heads"][0]["id"], "synthesized");
    assert_eq!(sources["sources"]["heads"][0]["kind"], "synth");

    let active = parse(&wire::active_reply(
        Some(6),
        &ActiveChain {
            kind: "room",
            id: "control-room".into(),
            generation: 2,
            latency_samples: 721,
        },
    ));
    assert_eq!(active["active"]["room"], "control-room");
    assert_eq!(active["active"]["generation"], 2);
    assert_eq!(active["active"]["latency_samples"], 721);
}

#[test]
fn ppm_type_ii_falls_24_db_in_2_8_seconds() {
    let mut follower = PpmFollower::new(-60.0);
    follower.update_db(0.0, 0.0);
    follower.update_db(f64::NEG_INFINITY, 2.8);
    assert!((follower.db() - -24.0).abs() < 1e-9);
    // At the 30 Hz default the same wall-clock interval gives the same fall.
    let mut sixty = PpmFollower::new(-60.0);
    sixty.update_db(0.0, 0.0);
    for _ in 0..168 {
        sixty.update_db(f64::NEG_INFINITY, 2.8 / 168.0);
    }
    assert!((sixty.db() - follower.db()).abs() < 1e-6);
}

/// Unix-only: the in-process `pair()` is the documented way a test obtains a
/// transport, and it is the only constructor that exists on every target.
#[cfg(unix)]
#[test]
fn the_local_transport_carries_a_megabyte_byte_identically() {
    use abras_relay_protocol::transport::{LocalTransport, Transport};
    use std::io::{Read, Write};

    let (mut client, mut server) = LocalTransport::pair().expect("in-process transport pair");
    let server = std::thread::spawn(move || {
        let mut got = vec![0u8; 1 << 20];
        server.read_exact(&mut got).unwrap();
        server.write_all(&got).unwrap();
        server.shutdown().unwrap();
    });

    let payload: Vec<u8> = (0..(1usize << 20)).map(|i| (i % 251) as u8).collect();
    client.write_all(&payload).unwrap();
    let mut echoed = vec![0u8; payload.len()];
    client.read_exact(&mut echoed).unwrap();
    assert_eq!(echoed, payload);
    server.join().unwrap();
}
