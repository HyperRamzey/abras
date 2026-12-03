//! ABI conformance between the shipped VST 3 shell and the shared version-2
//! plane in `abras-relay-protocol`.
//!
//! Three contracts are pinned here, against the shell a host actually loads
//! rather than against the protocol crate's own unit tests:
//!
//! 1. The `ABR1` header is exactly 28 bytes, little-endian, with the field
//!    offsets the daemon parses (`frame::HEADER_BYTES`).
//! 2. The negotiated `pdc_frames` (`pre_roll_frames + latency_samples`) is what
//!    `IAudioProcessor::getLatencySamples` reports and what
//!    `IAudioProcessor::getTailSamples` returns as the finite tail, and
//!    `process()` emits the host's dry mix delayed by exactly that many frames.
//! 3. The PCM plane is client-to-daemon only: the loopback daemon receives the
//!    host's stereo mix as `ABR1` audio frames and never sends audio back, so
//!    every sample the host monitors from the plugin is the dry path.
//!
//! Sabotage legs for the live test: `ABRAS_SABOTAGE_VST3_LATENCY=1` reports
//! `pdc + 1` from `getLatencySamples`, `ABRAS_SABOTAGE_VST3_DRY=1` swaps the
//! dry channels before the core (and therefore the daemon) sees them, and
//! `ABRAS_SABOTAGE_VST3_ZERO_TAIL=1` reports `kNoTail` from `getTailSamples`
//! (the pre-fix answer). Each switch must turn its test red.

mod common;

#[cfg(unix)]
use std::ptr;
#[cfg(unix)]
use std::time::Duration;

use abras_relay_protocol::frame::{
    CHANNELS, FrameHeader, FrameKind, HEADER_BYTES, MAGIC, SAMPLE_BYTES,
};
#[cfg(unix)]
use abras_relay_vst3::create_processor;
#[cfg(unix)]
use common::mock_relay::{MockConfig, MockRelay};
#[cfg(unix)]
use common::{BusBuffers, process_data};
#[cfg(unix)]
use vst3::{Steinberg::Vst::*, Steinberg::*};

/// The 28-byte v2 header layout, byte for byte.
#[test]
fn abr1_header_is_the_28_byte_v2_contract() {
    assert_eq!(HEADER_BYTES, 28);
    assert_eq!(MAGIC, *b"ABR1");
    assert_eq!(CHANNELS, 2);
    assert_eq!(SAMPLE_BYTES, 4);

    let header = FrameHeader::audio(48_000, 512, 96);
    assert_eq!(header.payload_bytes(), 4_096);
    let bytes = header.to_bytes().expect("encode an in-range audio header");
    assert_eq!(bytes.len(), HEADER_BYTES);
    assert_eq!(&bytes[0..4], b"ABR1");
    assert_eq!(bytes[4], 0, "kind: audio = 0");
    assert_eq!(bytes[5], 0, "flags must be 0");
    assert_eq!(bytes[6..8], [0, 0], "reserved must be 0");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 48_000);
    assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 512);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 4_096);
    assert_eq!(u64::from_le_bytes(bytes[20..28].try_into().unwrap()), 96);
    assert_eq!(FrameHeader::from_bytes(&bytes).unwrap(), header);

    for header in [
        FrameHeader::flush(48_000, 7),
        FrameHeader::keepalive(48_000, 7),
    ] {
        let bytes = header.to_bytes().expect("encode a no-payload header");
        assert_eq!(bytes.len(), HEADER_BYTES);
        assert_eq!(header.payload_bytes(), 0);
        assert_eq!(FrameHeader::from_bytes(&bytes).unwrap(), header);
    }

    assert_eq!(
        FrameHeader::keepalive(48_000, 7).to_bytes().unwrap()[4],
        FrameKind::Keepalive as u8
    );
    assert_eq!(
        FrameHeader::flush(48_000, 7).to_bytes().unwrap()[4],
        FrameKind::Flush as u8
    );
}

#[cfg(unix)]
const FRAMES: usize = 64;
#[cfg(unix)]
const BLOCKS: usize = 8;

/// A live session with `pdc_frames = pre_roll + latency`: the host is told the
/// latency, `process()` emits the dry mix delayed by exactly it, and the
/// daemon receives that same mix as `ABR1` frames — no audio comes back.
#[cfg(unix)]
#[test]
fn v2_plane_is_client_to_daemon_only_and_pdc_delays_the_dry_output() {
    let mock = MockRelay::start(MockConfig::default());
    assert_eq!(mock.config().pre_roll_frames, 64);
    assert_eq!(mock.config().latency_samples, 64);
    let expected_pdc = mock.config().pdc_frames();
    assert_eq!(expected_pdc, 128, "pdc_frames = pre_roll + latency");

    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    // The host's mix and what the shell emitted, kept for the assertions below.
    let mut sent = [[[0.0f32; FRAMES]; 2]; BLOCKS];
    let mut heard = [[[0.0f32; FRAMES]; 2]; BLOCKS];
    let total = (BLOCKS * FRAMES) as u64;

    unsafe {
        let mut setup = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: FRAMES as int32,
            sampleRate: f64::from(mock.config().rate),
        };
        assert_eq!(audio.setupProcessing(&mut setup), kResultOk);
        assert_eq!(
            audio.getLatencySamples(),
            expected_pdc,
            "the host must be told the daemon's pdc_frames"
        );
        assert_eq!(component.setActive(1), kResultOk);

        // Render BLOCKS of the host's mix and keep both sides of the path.
        let mut input = BusBuffers::new(FRAMES);
        let mut output = BusBuffers::new(FRAMES);
        for block in 0..BLOCKS {
            for index in 0..FRAMES {
                let position = (block * FRAMES + index) as f32;
                let left = position * 1e-4 - 0.5;
                let right = 0.5 - position * 5e-5;
                input.channels[0][index] = left;
                input.channels[1][index] = right;
                sent[block][0][index] = left;
                sent[block][1][index] = right;
            }
            let mut data = process_data(FRAMES, &mut input, &mut output, ptr::null_mut());
            assert_eq!(audio.process(&mut data), kResultOk);
            heard[block][0].copy_from_slice(&output.channels[0]);
            heard[block][1].copy_from_slice(&output.channels[1]);
        }

        // The line is primed for exactly pdc_frames; the first two 64-frame
        // blocks are that priming silence.
        for (block, rendered) in heard.iter().take(2).enumerate() {
            assert!(
                rendered.iter().flatten().all(|sample| *sample == 0.0),
                "block {block} must be silent while the PDC line primes"
            );
        }
        // From then on every sample is the dry input delayed by pdc_frames.
        for block in 2..BLOCKS {
            assert_eq!(
                heard[block],
                sent[block - 2],
                "block {block} must be the dry mix delayed by {expected_pdc} frames"
            );
        }

        // This test isolates the plane/PDC contract from worker scheduling:
        // let the daemon consume the whole render first. The deterministic
        // deactivation-drain contract (queued audio must be sent before the
        // worker stops) is pinned by `tests/lifecycle.rs`.
        assert!(
            mock.wait_for_frames(total, Duration::from_secs(5)),
            "the daemon consumed {} of {total} audio frames",
            mock.audio_frames()
        );

        assert_eq!(component.setActive(0), kResultOk);
    }

    // Nothing rendered before deactivation may have been lost.
    assert_eq!(
        mock.audio_frames(),
        total,
        "the daemon must hold every frame the host rendered while active"
    );
    let frames = mock.recorded();
    assert!(!frames.is_empty(), "the daemon recorded no frames");

    let mut expected = Vec::with_capacity(BLOCKS * FRAMES);
    for block in sent.iter() {
        for index in 0..FRAMES {
            expected.push((block[0][index], block[1][index]));
        }
    }

    let mut received = Vec::new();
    let mut timeline = 0u64;
    for frame in &frames {
        assert_eq!(
            frame.header_bytes.len(),
            HEADER_BYTES,
            "one ABR1 header is 28 bytes"
        );
        assert_eq!(&frame.header_bytes[0..4], b"ABR1");
        assert_eq!(
            FrameHeader::from_bytes(&frame.header_bytes).unwrap(),
            frame.header,
            "the recorded bytes parse back to the header the daemon read"
        );
        assert_eq!(frame.header.kind, FrameKind::Audio);
        assert_eq!(frame.header.sample_rate, mock.config().rate);
        assert_eq!(
            frame.header.position, timeline,
            "ABR1 positions are contiguous on the client timeline"
        );
        assert_eq!(
            frame.payload.len(),
            frame.header.payload_bytes(),
            "payload_bytes must match the interleaved stereo payload"
        );
        assert_eq!(
            frame.payload.len(),
            frame.header.frames as usize * usize::from(CHANNELS) * SAMPLE_BYTES
        );
        timeline += u64::from(frame.header.frames);
        for pair in frame.payload.as_chunks::<8>().0 {
            received.push((
                f32::from_le_bytes(pair[0..4].try_into().unwrap()),
                f32::from_le_bytes(pair[4..8].try_into().unwrap()),
            ));
        }
    }
    assert!(
        !received.is_empty(),
        "the daemon recorded audio frames with no payload"
    );
    assert!(
        received.len() <= expected.len(),
        "the daemon received {} frames but the host rendered {BLOCKS} x {FRAMES}",
        received.len()
    );
    // Client-to-daemon only: the mock wrote nothing after the pcm_open reply,
    // so the samples above can only be the dry path this shell rendered.
    assert_eq!(
        &received[..],
        &expected[..received.len()],
        "the daemon must receive the host's mix bit-exactly"
    );
}

/// The reported tail is the PDC delay line: after the host's input stops, the
/// dry output keeps sounding for exactly `pdc_frames`, so `getTailSamples`
/// must report that finite tail instead of `kNoTail`.
///
/// Red under `ABRAS_SABOTAGE_VST3_ZERO_TAIL=1`, which restores the pre-fix `0`.
#[cfg(unix)]
#[test]
fn the_reported_tail_is_the_pdc_delay_line() {
    let mock = MockRelay::start(MockConfig::default());
    let expected = mock.config().pdc_frames();
    assert_eq!(expected, 128, "default mock pdc = pre_roll 64 + latency 64");

    let component = create_processor(mock.shell_config()).expect("processor");
    let audio = component
        .cast::<IAudioProcessor>()
        .expect("IAudioProcessor");

    // SAFETY: COM calls below follow the VST 3 lifecycle contract; the
    // component and its cast live for the whole test.
    unsafe {
        assert_eq!(
            audio.getTailSamples(),
            0,
            "a processor that never saw setupProcessing has no tail"
        );

        let mut setup = ProcessSetup {
            processMode: ProcessModes_::kRealtime as int32,
            symbolicSampleSize: SymbolicSampleSizes_::kSample32 as int32,
            maxSamplesPerBlock: FRAMES as i32,
            sampleRate: f64::from(mock.config().rate),
        };
        assert_eq!(audio.setupProcessing(&mut setup), kResultOk);
        assert_eq!(
            audio.getTailSamples(),
            expected,
            "getTailSamples must be the PDC delay-line length: the dry output \
             keeps sounding for pdc_frames after the host's input stops"
        );
        assert_eq!(audio.getLatencySamples(), expected);

        assert_eq!(component.setActive(1), kResultOk);
        assert_eq!(
            audio.getTailSamples(),
            expected,
            "the tail is the activation's PDC and does not change while active"
        );

        // setActive(0) joins the worker and closes the session; the processor
        // then falls out of scope with nothing left running.
        assert_eq!(component.setActive(0), kResultOk);
    }
}
