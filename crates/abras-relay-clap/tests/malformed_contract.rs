//! Malformed host and malformed plugin input through the exported CLAP ABI.
//!
//! Every test here has one product switch that turns its central assertion red;
//! the switch name is named in the test. The armed legs are separate runs of
//! this binary filtered by test name, because each switch is cached once per
//! process and cannot be flipped mid-run.
//!
//! `clap_entry.init` and the daemon socket path are process-global, so they are
//! set once before any harness exists. The socket path's parent does not exist:
//! every session open fails immediately and no live daemon is involved.

mod support;

use std::ffi::CStr;
use std::sync::Once;
use std::sync::atomic::Ordering;

use support::{
    EventQueue, Harness, PROCESS_CONTINUE, Ports, RESCAN_FLAGS, entry_init, host_params,
};

const METER: u32 = 2;
const BYPASS: u32 = 3;

/// The shell's `state::MAX_STATE_BYTES`, which is private to the crate.
const MAX_STATE_BYTES: usize = 64 * 1024;

const GOOD_STATE: &str =
    r#"{"schema":"abras-relay-state/1","room":null,"head":null,"meter":false,"bypass":true}"#;

fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // Never touch the operator's daemon: a path whose parent does not
        // exist makes every connect fail immediately.
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe {
            std::env::set_var(
                "ABRAS_DAEMON_SOCKET",
                "/nonexistent/abras-relay-clap-malformed/abras-pipewire.sock",
            );
        }
        // Keep the panic hook disarmed; `process_panic.rs` owns the armed leg.
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe {
            std::env::set_var("ABRAS_SABOTAGE_CLAP_PANIC", "0");
        }
        assert!(entry_init(), "clap_entry.init returned false");
    });
}

/// The factory advertises this plugin, and only this plugin.
///
/// Red under `ABRAS_SABOTAGE_CLAP_DESCRIPTOR=1`, which changes the advertised
/// id, name and version.
#[test]
fn the_exported_surface_advertises_only_this_plugin() {
    init();
    let harness = Harness::new(Some(host_params()));

    assert_eq!(harness.factory_count(), 1, "one plugin must be listed");
    let descriptor = harness.descriptor(0).expect("the factory listed no plugin");
    let field = |value: *const std::ffi::c_char| {
        assert!(!value.is_null(), "a descriptor field is null");
        unsafe { CStr::from_ptr(value) }
            .to_string_lossy()
            .into_owned()
    };
    assert_eq!(field(descriptor.id), "com.abras.relay");
    assert_eq!(field(descriptor.name), "ABRAS Relay");
    assert_eq!(field(descriptor.vendor), "ABRAS");
    assert_eq!(field(descriptor.version), env!("CARGO_PKG_VERSION"));

    assert!(
        harness.descriptor(1).is_none(),
        "the factory listed a plugin past the first"
    );
    assert!(
        harness.create_unknown(c"com.example.not-abras-relay"),
        "create_plugin accepted an id the factory does not advertise"
    );
    assert!(
        harness.unknown_extension(c"clap.gui"),
        "get_extension returned an extension the shell never declares"
    );
}

/// A host that offers no extensions at all is still a legal host.
///
/// Red under `ABRAS_SABOTAGE_CLAP_REQUIRE_HOST_PARAMS=1`, which demands the
/// `clap.params` host extension unconditionally.
#[test]
fn a_host_without_extensions_still_activates_and_processes() {
    init();
    let harness = Harness::new(None);

    assert!(
        harness.activate(48_000.0, 1, 64),
        "a host with no extensions must still activate"
    );
    assert_eq!(harness.param_count(), 4, "the four relay parameters");
    assert_eq!(
        RESCAN_FLAGS.load(Ordering::SeqCst),
        0,
        "without clap.params there is nobody to rescan"
    );

    let mut ports = Ports::new(64);
    ports.fill_output(f32::NAN);
    let events = EventQueue::new(&[]);
    assert_eq!(
        harness.process(&mut ports, 64, &events),
        PROCESS_CONTINUE,
        "a block from an extension-less host must render"
    );
    assert!(
        ports.output_l().iter().all(|&sample| sample == 0.0),
        "the dry path must stay silent in and silent out: {:?}",
        ports.output_l()
    );
    harness.deactivate();
}

/// A sample rate a host cannot legitimately pass is refused at activation.
///
/// Red under `ABRAS_SABOTAGE_CLAP_BAD_RATE=1`, which skips the rate guard.
#[test]
fn malformed_activation_rates_are_refused() {
    init();
    let harness = Harness::new(Some(host_params()));

    for rate in [0.0, -48_000.0, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(
            !harness.activate(rate, 1, 64),
            "host sample rate {rate} must be refused"
        );
    }
}

/// A block longer than the negotiated maximum is clamped, never rendered.
///
/// Red under `ABRAS_SABOTAGE_CLAP_UNCLAMPED_FRAMES=1`; the resulting scratch
/// overrun is caught at the ABI boundary and surfaces as `PROCESS_ERROR`.
#[test]
fn a_block_over_the_negotiated_maximum_is_clamped() {
    init();
    let harness = Harness::new(Some(host_params()));
    assert!(harness.activate(48_000.0, 1, 64), "activate");

    let input_l: Vec<f32> = (0..512).map(|frame| frame as f32 * 0.25 + 1.0).collect();
    let input_r: Vec<f32> = (0..512).map(|frame| -(frame as f32) - 1.0).collect();
    let mut ports = Ports::new(512);
    ports.set_input(&input_l, &input_r);
    ports.fill_output(7.0);

    let events = EventQueue::new(&[]);
    assert_eq!(
        harness.process(&mut ports, 512, &events),
        PROCESS_CONTINUE,
        "an oversized block must be clamped, not refused"
    );
    assert_eq!(&ports.output_l()[..64], &input_l[..64]);
    assert_eq!(&ports.output_r()[..64], &input_r[..64]);
    assert!(
        ports.output_l()[64..].iter().all(|&sample| sample == 7.0),
        "samples past the negotiated maximum must be left untouched: {:?}",
        &ports.output_l()[64..]
    );
    harness.deactivate();
}

/// An id the shell does not own is ignored by the render and flush paths.
///
/// Red under `ABRAS_SABOTAGE_CLAP_ALIAS_UNKNOWN_ID=1`, which aliases a foreign
/// id to `Bypass` instead of returning `None`.
#[test]
fn foreign_parameter_ids_are_ignored_in_process_and_flush() {
    init();
    let harness = Harness::new(Some(host_params()));
    assert!(harness.activate(48_000.0, 1, 64), "activate");
    assert_eq!(harness.param_value(METER), Some(1.0));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));

    // ... in the sample-accurate process event stream ...
    let mut ports = Ports::new(64);
    let events = EventQueue::new(&[(0, 999, 1.0)]);
    assert_eq!(harness.process(&mut ports, 64, &events), PROCESS_CONTINUE);
    assert_eq!(
        harness.param_value(BYPASS),
        Some(0.0),
        "a foreign process event changed the bypass parameter"
    );

    // ... in the main-thread flush ...
    harness.flush_params(&events);
    assert_eq!(
        harness.param_value(BYPASS),
        Some(0.0),
        "a foreign flush event changed the bypass parameter"
    );
    harness.deactivate();
}

/// An id the shell does not own is refused by all three parameter queries.
///
/// Red under `ABRAS_SABOTAGE_CLAP_ALIAS_UNKNOWN_ID=1`, which aliases a foreign
/// id to `Bypass` instead of returning `None`.
#[test]
fn foreign_parameter_ids_are_ignored_by_the_parameter_queries() {
    init();
    let harness = Harness::new(Some(host_params()));
    assert_eq!(harness.param_value(999), None, "get_value aliased id 999");
    assert_eq!(
        harness.param_text(999, 1.0),
        None,
        "value_to_text aliased id 999"
    );
    assert_eq!(
        harness.text_value(999, c"on"),
        None,
        "text_to_value aliased id 999"
    );
}

/// A host state blob that is not UTF-8 is refused without moving live values.
///
/// Red under `ABRAS_SABOTAGE_CLAP_STATE_LIMITS=1`, which reads the blob
/// lossily, turning the invalid room id into a legal string.
#[test]
fn non_utf8_state_blobs_are_refused() {
    init();
    let harness = Harness::new(Some(host_params()));
    assert_eq!(harness.param_value(METER), Some(1.0));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));

    let invalid_utf8 = b"{\"schema\":\"abras-relay-state/1\",\"room\":\"a\xffb\",\"head\":null,\"meter\":false,\"bypass\":true}";
    assert!(
        !harness.load_state(invalid_utf8),
        "a non-UTF-8 state blob must be refused"
    );
    assert_eq!(
        harness.param_value(METER),
        Some(1.0),
        "a refused non-UTF-8 blob changed live values"
    );
    assert_eq!(harness.param_value(BYPASS), Some(0.0));
}

/// A host state blob larger than the size limit is refused, while the exact
/// limit is legal.
///
/// Red under `ABRAS_SABOTAGE_CLAP_STATE_LIMITS=1`, which skips the size gate.
#[test]
fn oversize_state_blobs_are_refused() {
    init();
    let harness = Harness::new(Some(host_params()));
    assert_eq!(harness.param_value(METER), Some(1.0));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));

    let mut at_limit = GOOD_STATE.as_bytes().to_vec();
    at_limit.resize(MAX_STATE_BYTES, b' ');
    assert!(
        harness.load_state(&at_limit),
        "a blob exactly at the size limit must load"
    );
    assert_eq!(harness.param_value(METER), Some(0.0));
    assert_eq!(harness.param_value(BYPASS), Some(1.0));

    let mut over_limit = GOOD_STATE.as_bytes().to_vec();
    over_limit.resize(MAX_STATE_BYTES + 1, b' ');
    over_limit.extend_from_slice(b"   ");
    assert!(
        !harness.load_state(&over_limit),
        "a state blob larger than 64 KiB must be refused"
    );
    assert_eq!(
        harness.param_value(METER),
        Some(0.0),
        "a refused oversize blob changed live values"
    );
    assert_eq!(harness.param_value(BYPASS), Some(1.0));
}

/// A blob the core parser rejects is refused by the state extension.
///
/// Red under `ABRAS_SABOTAGE_CLAP_STATE_PARSE=1`, which swallows the parser's
/// refusal instead of propagating it to the host.
#[test]
fn state_blobs_the_core_parser_rejects_are_refused() {
    init();
    let harness = Harness::new(Some(host_params()));

    let refused: [&[u8]; 4] = [
        b"not json",
        br#"{"schema":"abras-relay-state/2","meter":false,"bypass":true}"#,
        br#"{"schema":"abras-relay-state/1","meter":"yes"}"#,
        b"[]",
    ];
    for blob in refused {
        assert!(
            !harness.load_state(blob),
            "a blob the core parser rejects must be refused: {:?}",
            String::from_utf8_lossy(blob)
        );
    }
    assert_eq!(harness.param_value(METER), Some(1.0));
    assert_eq!(harness.param_value(BYPASS), Some(0.0));

    // Control: the same extension does accept the writer's own document.
    assert!(harness.load_state(GOOD_STATE.as_bytes()));
    assert_eq!(harness.param_value(METER), Some(0.0));
    assert_eq!(harness.param_value(BYPASS), Some(1.0));
}
