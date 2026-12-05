//! ABI conformance against `abras-relay-protocol`, driven through the exported
//! CLAP entry.
//!
//! The shell does not encode audio frames itself — `abras-relay-plugin`'s
//! worker does — but the shell, the worker and the daemon all share one binary
//! plane, and these are the facts the shell's `process` contract rests on:
//!
//! * the `ABR1` v2 frame is a 28-byte little-endian header at the protocol's
//!   documented offsets, and audio / flush / keepalive headers round-trip;
//! * the PCM plane is client -> daemon only: v2 defines exactly three frame
//!   kinds, all originated by the client, so there is no daemon-to-client
//!   audio frame to read. The shell's output is the host input delayed by
//!   exactly `pdc_frames` and nothing else — the comparison below is
//!   bit-exact, so any wet return mixed into the output would fail it;
//! * the daemon's `pdc_frames` open reply reaches `clap.latency` and the delay
//!   applied in `process`.
//!
//! A single test function because `clap_entry` init, `ABRAS_DAEMON_SOCKET` and
//! the allocation gate are process-global; the pure frame section runs first
//! and needs no host state.
//!
//! Sabotage legs (each must be shown to turn its assertion red):
//! * `ABRAS_SABOTAGE_FRAME_LAYOUT=1` — the protocol encoder writes
//!   `sample_rate`/`position` big-endian, so the offset assertions go red.
//! * `ABRAS_SABOTAGE_PLUGIN_LATENCY=1` — the core reports `pdc + 1` while the
//!   delay still applies `pdc`, so both the `clap.latency` assertion and the
//!   bit-exact dry-path comparison go red.
//! * `ABRAS_SABOTAGE_PLUGIN_ALLOC=1` — the live 10,000-block gate reports a
//!   non-zero allocation count.

// The shared mock relay is a Unix-socket server, so this target is Unix-only.
#![cfg(unix)]

mod support;

#[path = "../../abras-relay-plugin/tests/common/mod.rs"]
mod common;

use std::time::Duration;

use abras_alloc_gate::CountingAllocator;
use abras_relay_protocol::frame::{
    CHANNELS, FrameHeader, FrameKind, HEADER_BYTES, MAGIC, SAMPLE_BYTES,
};

use common::{MockConfig, MockRelay, wait_until};
use support::{
    EventQueue, Harness, PROCESS_CONTINUE, Ports, entry_deinit, entry_init, host_params,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = abras_alloc_gate::GLOBAL;

const RATE: u32 = 48_000;
const BLOCK: u32 = 512;
const BYPASS: u32 = 3;
const METER: u32 = 2;

#[test]
fn the_shared_plane_conforms_through_the_clap_abi() {
    // ---- ABR1 v2 frame contract (abras-relay-protocol) --------------------
    // One 512-frame process block at the shell's activation rate.
    assert_eq!(HEADER_BYTES, 28, "the ABR1 header is a 28-byte contract");
    assert_eq!(MAGIC, *b"ABR1");
    assert_eq!(CHANNELS, 2);
    assert_eq!(SAMPLE_BYTES, 4);

    let position = 0x0000_0001_0000_0002u64;
    let header = FrameHeader::audio(RATE, BLOCK, position);
    let encoded = header
        .to_bytes()
        .expect("a 512-frame 48 kHz audio header is encodable");
    assert_eq!(encoded.len(), HEADER_BYTES);
    assert_eq!(&encoded[..4], b"ABR1");
    assert_eq!(encoded[4], 0, "audio kind is 0");
    assert_eq!(&encoded[5..8], &[0, 0, 0], "flags and reserved are zero");
    assert_eq!(
        u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
        RATE,
        "sample_rate is little-endian at offset 8"
    );
    assert_eq!(
        u32::from_le_bytes(encoded[12..16].try_into().unwrap()),
        BLOCK,
        "frame_count is little-endian at offset 12"
    );
    assert_eq!(
        u32::from_le_bytes(encoded[16..20].try_into().unwrap()),
        BLOCK * u32::from(CHANNELS) * SAMPLE_BYTES as u32,
        "payload_bytes is little-endian at offset 16"
    );
    assert_eq!(
        u64::from_le_bytes(encoded[20..28].try_into().unwrap()),
        position,
        "position is little-endian at offset 20"
    );
    assert_eq!(
        FrameHeader::from_bytes(&encoded).unwrap(),
        header,
        "the audio header round-trips"
    );

    // The complete wire frame is the header plus interleaved f32le L/R, which
    // is what the shell's worker hands the socket for one process block.
    let mut wire = encoded.to_vec();
    for frame in 0..BLOCK {
        wire.extend_from_slice(&(frame as f32).to_le_bytes());
        wire.extend_from_slice(&(-(frame as f32)).to_le_bytes());
    }
    assert_eq!(wire.len(), HEADER_BYTES + header.payload_bytes());
    let parsed = FrameHeader::from_bytes(&wire).expect("the full frame parses from its front");
    assert_eq!(parsed, header);
    assert_eq!(parsed.payload_bytes(), wire.len() - HEADER_BYTES);

    // v2 adds keepalive and defines exactly three kinds. There is no
    // daemon-to-client audio kind: nothing on this plane can be read back as
    // wet audio, which is why the shell's output is dry-only.
    assert_eq!(FrameKind::from_byte(0), Some(FrameKind::Audio));
    assert_eq!(FrameKind::from_byte(1), Some(FrameKind::Flush));
    assert_eq!(FrameKind::from_byte(2), Some(FrameKind::Keepalive));
    for byte in 3u8..=u8::MAX {
        assert_eq!(
            FrameKind::from_byte(byte),
            None,
            "v2 defines no frame kind {byte}; the PCM plane is client -> daemon only"
        );
    }
    for header in [
        FrameHeader::flush(RATE, 96),
        FrameHeader::keepalive(RATE, 96),
    ] {
        let bytes = header.to_bytes().expect("a no-payload header is encodable");
        assert_eq!(bytes[12..16], [0, 0, 0, 0], "{header:?} carries no frames");
        assert_eq!(bytes[16..20], [0, 0, 0, 0], "{header:?} carries no payload");
        assert_eq!(FrameHeader::from_bytes(&bytes).unwrap(), header);
    }

    // ---- the shell's PCM plane is client -> daemon, dry output delayed ----
    let config = MockConfig {
        // A short PDC so the delay line primes inside the first block.
        latency_samples: 4,
        pre_roll_frames: 0,
        quantum: BLOCK,
        queue_frames: 4_800,
        rooms: vec![
            ("anechoic".into(), "Anechoic".into()),
            ("studio".into(), "Studio".into()),
        ],
        heads: vec![("synth".into(), "synth".into())],
        ..MockConfig::default()
    };
    let mock = MockRelay::start(config);
    // SAFETY: single-threaded test setup, no concurrent env access.
    unsafe {
        std::env::set_var("ABRAS_DAEMON_SOCKET", mock.control_path());
    }

    assert!(entry_init());
    let harness = Harness::new(Some(host_params()));
    assert!(harness.activate(48_000.0, 1, BLOCK), "activate failed");

    let pdc = mock.config.pdc_frames();
    assert_eq!(pdc, 4);
    assert_eq!(
        harness.latency_frames(),
        pdc,
        "the daemon's pdc_frames must reach clap.latency"
    );
    assert!(harness.start_processing());

    // Three blocks of a signal with no repeated sample, so a wet mix, a
    // one-frame slip or a block-boundary bug cannot hide behind coincidence.
    let total = 3 * BLOCK as usize;
    let input_l: Vec<f32> = (0..total).map(|i| i as f32 * 0.001 - 0.5).collect();
    let input_r: Vec<f32> = (0..total).map(|i| 0.25 - i as f32 * 0.000_7).collect();
    let expected_l: Vec<f32> = (0..total)
        .map(|i| {
            if i < pdc as usize {
                0.0
            } else {
                input_l[i - pdc as usize]
            }
        })
        .collect();
    let expected_r: Vec<f32> = (0..total)
        .map(|i| {
            if i < pdc as usize {
                0.0
            } else {
                input_r[i - pdc as usize]
            }
        })
        .collect();

    let mut ports = Ports::new(BLOCK as usize);
    let silent = EventQueue::new(&[]);
    for block in 0..3usize {
        let start = block * BLOCK as usize;
        let end = start + BLOCK as usize;
        ports.set_input(&input_l[start..end], &input_r[start..end]);
        ports.fill_output(f32::NAN);
        assert_eq!(
            harness.process(&mut ports, BLOCK, &silent),
            PROCESS_CONTINUE
        );
        assert_eq!(
            ports.output_l(),
            &expected_l[start..end],
            "block {block}: the output is not the host input delayed by exactly pdc_frames"
        );
        assert_eq!(
            ports.output_r(),
            &expected_r[start..end],
            "block {block}: the output is not the host input delayed by exactly pdc_frames"
        );
    }

    assert!(
        wait_until(Duration::from_secs(2), || mock.frames() >= total as u64),
        "the daemon received {} frames, expected {total}",
        mock.frames()
    );
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(
        mock.frames(),
        total as u64,
        "the PCM plane must carry exactly the host input, block for block, to the daemon"
    );

    // ---- process() is allocation-free with a live session -----------------
    // The null-host gate covers the same exported ABI with no session. Here
    // the session is live, so the preallocated SPSC ring and the PDC delay
    // line at a non-zero delay are on the path. 10,000 blocks, with events,
    // must allocate zero times on the audio thread; the worker and mock
    // allocate on their own threads and are not counted.
    let automation = EventQueue::new(&[(0, BYPASS, 0.0), (32, METER, 1.0), (64, BYPASS, 0.0)]);
    let mut gate = Ports::new(BLOCK as usize);
    gate.set_input(&input_l[..BLOCK as usize], &input_r[..BLOCK as usize]);
    abras_alloc_gate::arm();
    let mut every_block_continued = true;
    for _ in 0..10_000 {
        every_block_continued &= harness.process(&mut gate, BLOCK, &automation) == PROCESS_CONTINUE;
    }
    let allocations = abras_alloc_gate::disarm();
    assert!(
        every_block_continued,
        "a live block did not return CONTINUE"
    );
    assert_eq!(
        allocations, 0,
        "the live process path allocated {allocations} times across 10,000 blocks"
    );

    harness.stop_processing();
    harness.deactivate();
    assert_eq!(harness.latency_frames(), 0, "deactivation must clear PDC");
    drop(harness);
    entry_deinit();
    drop(mock);
}
