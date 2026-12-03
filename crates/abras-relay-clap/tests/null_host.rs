//! The shell against a host that knows only the C ABI and nothing else: no
//! daemon, no `clack-host`, no GUI.
//!
//! One test runs the whole matrix so the process-global pieces (`clap_entry`
//! init, `ABRAS_DAEMON_SOCKET`, the sabotage switches) have a single writer.
//! The daemon-backed behaviour lives in `live_daemon.rs`, which is a separate
//! process for the same reason.
//!
//! Sabotage legs (each must be shown to turn its assertion red):
//! * `ABRAS_SABOTAGE_PLUGIN_ALLOC=1` — the 10,000-block gate must report
//!   allocations instead of zero.
//! * `ABRAS_SABOTAGE_CLAP_PANIC=0` — exported before the first activation, it
//!   must leave the panic hook disarmed. The armed `=1` leg is
//!   `process_panic.rs`, a separate process because the switch is cached once
//!   per process and cannot be flipped mid-run.

mod support;

use abras_alloc_gate::CountingAllocator;
use clap_sys::ext::audio_ports::{CLAP_AUDIO_PORT_IS_MAIN, CLAP_PORT_STEREO};
use clap_sys::ext::params::{
    CLAP_PARAM_IS_AUTOMATABLE, CLAP_PARAM_IS_BYPASS, CLAP_PARAM_IS_ENUM, CLAP_PARAM_IS_STEPPED,
    CLAP_PARAM_REQUIRES_PROCESS,
};

use support::{
    EventQueue, F64Ports, Harness, PROCESS_CONTINUE, Ports, RESCAN_FLAGS, entry_deinit,
    entry_factory_id, entry_init, entry_version, host_params,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = abras_alloc_gate::GLOBAL;

const ROOM: u32 = 0;
const HEAD: u32 = 1;
const METER: u32 = 2;
const BYPASS: u32 = 3;

fn feature_list(descriptor: &clap_sys::plugin::clap_plugin_descriptor) -> Vec<String> {
    let mut features = Vec::new();
    let mut cursor = descriptor.features;
    while !cursor.is_null() {
        let feature = unsafe { *cursor };
        if feature.is_null() {
            break;
        }
        features.push(
            unsafe { std::ffi::CStr::from_ptr(feature) }
                .to_string_lossy()
                .into_owned(),
        );
        cursor = unsafe { cursor.add(1) };
    }
    features
}

fn ramp(frames: usize, scale: f32) -> (Vec<f32>, Vec<f32>) {
    let left = (0..frames).map(|frame| frame as f32 * scale).collect();
    let right = (0..frames)
        .map(|frame| 1000.0 + frame as f32 * scale)
        .collect();
    (left, right)
}

#[test]
fn the_exported_entry_and_plugin_survive_a_minimal_host() {
    // Never touch the operator's daemon: a path whose parent does not exist
    // makes every connect fail immediately.
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var(
            "ABRAS_DAEMON_SOCKET",
            "/nonexistent/abras-relay-clap-tests/abras-pipewire.sock",
        );
    }
    // Set the panic switch to `0` before the first activation: this whole
    // matrix then proves the audited defect stays fixed — a present `=0` must
    // not arm the hook. A presence-only predicate would turn every
    // `PROCESS_CONTINUE` assertion below red.
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var("ABRAS_SABOTAGE_CLAP_PANIC", "0");
    }

    // ---- entry -----------------------------------------------------------
    let (major, _, _) = entry_version();
    assert!(major >= 1, "the entry advertises CLAP {major}");
    assert!(entry_init(), "clap_entry.init returned false");
    assert!(
        !entry_factory_id().is_null(),
        "the entry exposed no factory"
    );

    let harness = Harness::new(Some(host_params()));
    assert_eq!(harness.factory_count(), 1);

    // ---- descriptor ------------------------------------------------------
    let descriptor = harness.descriptor(0).expect("a descriptor");
    let id = unsafe { std::ffi::CStr::from_ptr(descriptor.id) };
    let name = unsafe { std::ffi::CStr::from_ptr(descriptor.name) };
    let vendor = unsafe { std::ffi::CStr::from_ptr(descriptor.vendor) };
    let version = unsafe { std::ffi::CStr::from_ptr(descriptor.version) };
    assert_eq!(id.to_str().unwrap(), "com.abras.relay");
    assert_eq!(name.to_str().unwrap(), "ABRAS Relay");
    assert_eq!(vendor.to_str().unwrap(), "ABRAS");
    assert_eq!(version.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
    let features = feature_list(descriptor);
    assert!(features.iter().any(|feature| feature == "audio-effect"));
    assert!(features.iter().any(|feature| feature == "stereo"));
    assert!(harness.descriptor(1).is_none());
    assert!(
        harness.create_unknown(c"com.example.not-this-plugin"),
        "the factory created a plugin for an id it was never given"
    );

    // ---- extensions ------------------------------------------------------
    assert!(harness.audio_ports().is_some(), "clap.audio-ports missing");
    assert!(harness.params().is_some(), "clap.params missing");
    assert!(harness.state().is_some(), "clap.state missing");
    assert!(harness.latency().is_some(), "clap.latency missing");
    assert!(harness.tail().is_some(), "clap.tail missing");
    assert!(harness.unknown_extension(c"clap.gui"));

    // ---- audio ports -----------------------------------------------------
    assert_eq!(harness.audio_port_count(false), 1);
    assert_eq!(harness.audio_port_count(true), 1);
    let input = harness.audio_port(0, true).expect("input port 0");
    let output = harness.audio_port(0, false).expect("output port 0");
    for port in [&input, &output] {
        assert_eq!(port.channel_count, 2);
        assert_eq!(
            port.flags & CLAP_AUDIO_PORT_IS_MAIN,
            CLAP_AUDIO_PORT_IS_MAIN
        );
        assert_eq!(
            port.port_type.as_deref(),
            Some(CLAP_PORT_STEREO.to_str().unwrap())
        );
        assert_eq!(port.in_place_pair, 0);
    }
    assert_eq!(input.id, output.id);
    assert!(harness.audio_port(1, true).is_none());

    // ---- parameters before any daemon -----------------------------------
    assert_eq!(harness.param_count(), 4);
    let room = harness.param_info(ROOM).expect("room descriptor");
    assert_eq!(room.id, ROOM);
    assert_eq!(room.name, "Room");
    let flags = room.flags;
    for flag in [
        CLAP_PARAM_IS_STEPPED,
        CLAP_PARAM_IS_AUTOMATABLE,
        CLAP_PARAM_IS_ENUM,
        CLAP_PARAM_REQUIRES_PROCESS,
    ] {
        assert_eq!(flags & flag, flag, "room is missing flag {flag:#x}");
    }
    // One legal step while the source list is empty.
    assert_eq!(
        (room.min_value, room.max_value, room.default_value),
        (0.0, 0.0, 0.0)
    );
    let head = harness.param_info(HEAD).expect("head descriptor");
    assert_eq!(head.max_value, 0.0);
    let meter = harness.param_info(METER).expect("meter descriptor");
    assert_eq!(meter.default_value, 1.0);
    let bypass = harness.param_info(BYPASS).expect("bypass descriptor");
    assert_eq!(bypass.default_value, 0.0);
    assert_eq!(bypass.flags & CLAP_PARAM_IS_BYPASS, CLAP_PARAM_IS_BYPASS);
    assert!(harness.param_info(4).is_none());

    assert_eq!(harness.param_value(ROOM), Some(0.0));
    assert_eq!(harness.param_value(METER), Some(1.0));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));
    assert_eq!(harness.param_value(99), None);
    assert_eq!(harness.param_text(METER, 1.0).as_deref(), Some("On"));
    assert_eq!(harness.param_text(METER, 0.0).as_deref(), Some("Off"));
    assert_eq!(harness.param_text(ROOM, 0.0).as_deref(), Some("(none)"));
    assert_eq!(harness.text_value(BYPASS, c"on"), Some(1.0));
    assert_eq!(harness.text_value(BYPASS, c"Off"), Some(0.0));
    assert_eq!(harness.text_value(ROOM, c"0"), Some(0.0));
    assert_eq!(harness.text_value(ROOM, c"1"), None);
    assert_eq!(harness.text_value(ROOM, c"bogus"), None);

    // ---- state before any daemon ----------------------------------------
    let json: serde_json::Value =
        serde_json::from_slice(&harness.save_state()).expect("state.save must emit JSON");
    assert_eq!(json["schema"], "abras-relay-state/1");
    assert_eq!(json["room"], serde_json::Value::Null);
    assert_eq!(json["head"], serde_json::Value::Null);
    assert_eq!(json["meter"], true);
    assert_eq!(json["bypass"], false);

    assert!(harness.load_state(
        br#"{"schema":"abras-relay-state/1","room":"studio","head":"synth","meter":false,"bypass":true}"#
    ));
    assert_eq!(harness.param_value(METER), Some(0.0));
    assert_eq!(harness.param_value(BYPASS), Some(1.0));
    let json: serde_json::Value =
        serde_json::from_slice(&harness.save_state()).expect("state.save must emit JSON");
    assert_eq!(json["room"], "studio");
    assert_eq!(json["head"], "synth");

    // A rejected blob must not disturb the live values.
    assert!(!harness.load_state(br#"{"room":"studio"}"#));
    assert!(!harness.load_state(b"not json"));
    assert!(!harness.load_state(&[b'x'; 70 * 1024]));
    assert_eq!(harness.param_value(BYPASS), Some(1.0));
    assert_eq!(harness.param_value(METER), Some(0.0));

    // A parameter change after the load makes the pending blob stale: the
    // next activation must not resurrect `bypass: true`.
    harness.flush_params(&EventQueue::new(&[(0, BYPASS, 0.0)]));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));

    // ---- activation without a daemon ------------------------------------
    assert_eq!(harness.latency_frames(), 0);
    assert_eq!(harness.tail_frames(), 0);
    assert!(harness.activate(48_000.0, 1, 512), "activate failed");
    assert_eq!(
        harness.param_value(BYPASS),
        Some(0.0),
        "a stale state blob overwrote a newer parameter value"
    );
    assert_eq!(
        RESCAN_FLAGS.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "a failed session must not ask the host to rescan"
    );
    assert_eq!(harness.latency_frames(), 0, "no session, no PDC");
    assert!(harness.start_processing());

    let mut ports = Ports::new(512);
    let silent = EventQueue::new(&[]);

    // A silent block must come out silent, not as host garbage.
    ports.fill_output(f32::NAN);
    assert_eq!(harness.process(&mut ports, 512, &silent), PROCESS_CONTINUE);
    assert!(ports.output_l().iter().all(|&sample| sample == 0.0));
    assert!(ports.output_r().iter().all(|&sample| sample == 0.0));

    // Without a session the dry path is a direct copy, so the output must be
    // bit-identical to the input.
    let (left, right) = ramp(512, 1.0 / 512.0);
    ports.set_input(&left, &right);
    ports.fill_output(f32::NAN);
    let events = EventQueue::new(&[(5, ROOM, 1.0), (10, BYPASS, 1.0), (20, METER, 0.0)]);
    assert_eq!(harness.process(&mut ports, 512, &events), PROCESS_CONTINUE);
    assert_eq!(ports.output_l(), left.as_slice());
    assert_eq!(ports.output_r(), right.as_slice());
    // The host asked for room 1 while only one step exists: the shell clamps.
    assert_eq!(harness.param_value(ROOM), Some(0.0));
    assert_eq!(harness.param_value(BYPASS), Some(1.0));
    assert_eq!(harness.param_value(METER), Some(0.0));

    // A zero-frame block is a flush: accepted, and nothing is written.
    ports.fill_output(7.0);
    assert_eq!(harness.process(&mut ports, 0, &silent), PROCESS_CONTINUE);
    assert!(ports.output_l().iter().all(|&sample| sample == 7.0));

    // A host that uses the declared in_place_pair hands one buffer twice.
    ports.fill_output(f32::NAN);
    ports.share_buffers();
    ports.set_input(&left, &right);
    assert_eq!(harness.process(&mut ports, 512, &silent), PROCESS_CONTINUE);
    assert_eq!(ports.buffer_l(), left.as_slice());
    assert_eq!(ports.buffer_r(), right.as_slice());

    // A mono host gets the left channel on both sides.
    let mut mono = Ports::new(8);
    mono.set_mono();
    mono.set_input(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[0.0; 8]);
    assert_eq!(harness.process(&mut mono, 8, &silent), PROCESS_CONTINUE);
    assert_eq!(mono.output_l(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

    // 64-bit buffers cannot be rendered into; they must be silenced.
    let mut f64_ports = F64Ports::new(8, 9.0);
    assert_eq!(
        harness.process_raw(&f64_ports.input, &mut f64_ports.output, 8, &silent),
        PROCESS_CONTINUE
    );
    assert!(f64_ports.output_l().iter().all(|&sample| sample == 0.0));
    assert!(f64_ports.output_r().iter().all(|&sample| sample == 0.0));

    // ---- the realtime gate ----------------------------------------------
    // 10,000 blocks through the exported ABI, with parameter events, must not
    // allocate. Sabotage: ABRAS_SABOTAGE_PLUGIN_ALLOC=1 makes the core
    // allocate per block and this reports a non-zero count.
    let mut gate = Ports::new(512);
    let mut in_l = vec![0.0f32; 512];
    let mut in_r = vec![0.0f32; 512];
    for frame in 0..512 {
        in_l[frame] = frame as f32 / 512.0 - 0.5;
        in_r[frame] = 0.25 - frame as f32 / 1024.0;
    }
    gate.set_input(&in_l, &in_r);
    let automation = EventQueue::new(&[(0, BYPASS, 0.0), (32, METER, 1.0), (64, BYPASS, 1.0)]);
    let mut every_block_continued = true;
    abras_alloc_gate::arm();
    for _ in 0..10_000 {
        let status = harness.process(&mut gate, 512, &automation);
        every_block_continued &= status == PROCESS_CONTINUE;
    }
    let allocations = abras_alloc_gate::disarm();
    assert!(every_block_continued, "a block did not return CONTINUE");
    assert_eq!(
        allocations, 0,
        "the exported process allocated {allocations} times across 10,000 blocks"
    );
    assert_eq!(harness.param_value(BYPASS), Some(1.0));

    // ---- `ABRAS_SABOTAGE_CLAP_PANIC=0` stays disarmed --------------------
    // This process exported the switch as `0` before its first activation (see
    // the top of the test), so a block still continues and never reaches the
    // panic. The armed `=1` containment leg is `process_panic.rs`, which runs
    // in its own process.
    assert_eq!(harness.process(&mut gate, 512, &silent), PROCESS_CONTINUE);
    harness.stop_processing();
    harness.deactivate();

    // A host-visible sample rate of zero is refused, not clamped.
    assert!(!harness.activate(0.0, 1, 512));
    assert!(!harness.activate(f64::NAN, 1, 512));

    drop(harness);
    entry_deinit();
}
