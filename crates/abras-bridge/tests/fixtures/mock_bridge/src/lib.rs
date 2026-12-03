//! Minimal bridge_api 0.6.0 plugin used by the abras-bridge loader tests.
//!
//! It decodes nothing: `push_packet` returns one canned frame with two PCM
//! channels and one OAMD object, which is enough to prove the host opens the
//! library, checks its version, enumerates the decoders, creates an instance,
//! and converts the PCM and object metadata across the ABI.

use abi_stable::prefix_type::PrefixTypeTrait;
use abi_stable::sabi_trait::TD_Opaque;
use abi_stable::std_types::{ROption, RSlice, RStr, RString, RVec};
use bridge_api::{
    BridgeLib, BridgeLibRef, FormatBridge, FormatBridgeBox, RChannelLabel, RCoordinateFormat,
    RDecodedFrame, REvent, RInputTransport, RMetadataFrame, RNameUpdate, RObjectChannel, RProbe,
    RProbeVerdict, RPushResult, RSourceFamily, RVbapCartesianDefaults, RVbapTableMode,
};

struct MockBridge;

/// Test-only delay, in milliseconds, applied to every push when
/// `ABRAS_TEST_MOCK_RENDER_MS` is set.
///
/// The cancellation test needs a stream that is still being decoded after the
/// first frame has reached the bed on disk, so a SIGINT has a window to land
/// in. Every other test runs with the variable unset, where this costs one
/// environment lookup per push.
fn test_delay() {
    if let Ok(ms) = std::env::var("ABRAS_TEST_MOCK_RENDER_MS") {
        if let Ok(ms) = ms.parse::<u64>() {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
}

/// Sabotage switch: `ABRAS_TEST_MOCK_OMIT_NAME_UPDATES=1` keeps the canned
/// frame's `name_updates` list empty, so the loader test's asserted name update
/// disappears and that assertion goes red against the same host code.
fn omit_name_updates() -> bool {
    matches!(
        std::env::var("ABRAS_TEST_MOCK_OMIT_NAME_UPDATES")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    )
}

/// Samples per channel in the canned frame: 4 unless
/// `ABRAS_TEST_MOCK_FRAME_SAMPLES` asks for a longer stream.
///
/// The mid-DSP cancellation test uses this to hand the real renderer enough
/// audio that the DSP loop runs for seconds, so a SIGINT can land inside it
/// rather than during a sleep. Unset, the frame is byte-for-byte the one the
/// other tests assert on.
fn frame_samples() -> usize {
    std::env::var("ABRAS_TEST_MOCK_FRAME_SAMPLES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(4)
}

impl FormatBridge for MockBridge {
    fn push_packet(
        &mut self,
        _data: RSlice<'_, u8>,
        _transport: RInputTransport,
        _data_type: u8,
    ) -> RPushResult {
        test_delay();
        let samples = frame_samples();
        // Same 8-value pattern at any length: small amplitudes, so the render
        // neither clips nor engages the limiter.
        let pcm: Vec<i32> = if samples == 4 {
            vec![1, -2, 3, -4, 5, -6, 7, -8]
        } else {
            (0..samples * 2).map(|i| (i % 8) as i32 - 4).collect()
        };
        let frame = RDecodedFrame {
            sampling_frequency: 48_000,
            sample_count: samples as u32,
            channel_count: 2,
            pcm: RVec::from(pcm),
            channel_labels: RVec::from(vec![RChannelLabel::L, RChannelLabel::R]),
            metadata: RVec::from(vec![RMetadataFrame {
                events: RVec::from(vec![REvent {
                    id: 7,
                    sample_pos: 0,
                    has_pos: true,
                    pos: [0.5, -0.25, 0.75],
                    gain_db: -6,
                    size: [0.1, 0.2, 0.3],
                    ramp_duration: 32,
                }]),
                object_channels: RVec::from(vec![RObjectChannel { id: 7, channel: 1 }]),
                channel_gains: RVec::new(),
                name_updates: if omit_name_updates() {
                    RVec::new()
                } else {
                    RVec::from(vec![RNameUpdate {
                        id: 7,
                        name: RString::from("dialog"),
                    }])
                },
                sample_pos: 0,
                ramp_duration: 32,
            }]),
            drc_gain: 1.0,
            drc_ramp_duration: 0,
            dialogue_level: ROption::RSome(-27),
            is_new_segment: false,
        };
        RPushResult {
            frames: RVec::from(vec![frame]),
            error_message: RString::new(),
            did_reset: false,
        }
    }

    fn reset(&mut self) {}

    fn is_ready(&self) -> bool {
        true
    }

    fn has_objects(&self) -> bool {
        true
    }

    fn configure(&mut self, _key: RStr<'_>, _value: RStr<'_>) -> bool {
        true
    }

    fn coordinate_format(&self) -> RCoordinateFormat {
        RCoordinateFormat::Cartesian
    }

    fn vbap_cartesian_defaults(&self) -> RVbapCartesianDefaults {
        RVbapCartesianDefaults {
            x_size: 62,
            y_size: 62,
            z_size: 15,
            z_neg_size: 0,
            allow_negative_z: false,
        }
    }

    fn preferred_vbap_table_mode(&self) -> RVbapTableMode {
        RVbapTableMode::Cartesian
    }

    fn supported_drc_modes(&self) -> RVec<RString> {
        RVec::from(vec![RString::from("film")])
    }

    fn set_drc_mode(&mut self, _mode: RStr<'_>) -> bool {
        true
    }

    fn fixed_channel_poses(&self) -> RVec<bridge_api::RChannelPose> {
        RVec::new()
    }
}

extern "C" fn new_bridge(_strict: bool) -> FormatBridgeBox {
    FormatBridgeBox::from_value(MockBridge, TD_Opaque)
}

extern "C" fn set_host_log_sink(_sink: usize) {}

extern "C" fn source_families() -> RVec<RSourceFamily> {
    RVec::from(vec![RSourceFamily {
        name: RString::from("mock"),
        label: RString::from("Mock"),
        default_mode: RString::from("room"),
    }])
}

/// Stream prefixes that make the mock answer `Pending` and `None` instead of
/// `Claim`.
///
/// The loader's `detect` must route on `Claim` alone, so its test needs the
/// other two verdicts from this same plugin. Choosing by prefix keeps all
/// three reachable in one parallel test process, where a process-global
/// switch would leak into the other tests that share this mock. Any other
/// prefix — including real E-AC-3 sync words — still claims.
const PENDING_PREFIX: &[u8] = b"pending:";
const DECLINE_PREFIX: &[u8] = b"decline:";
const PENDING_NEEDED: u32 = 4096;

extern "C" fn probe(data: RSlice<'_, u8>, _transport: RInputTransport, _data_type: u8) -> RProbe {
    let bytes = data.as_slice();
    if bytes.starts_with(PENDING_PREFIX) {
        RProbe {
            verdict: RProbeVerdict::Pending,
            offset: 0,
            needed: PENDING_NEEDED,
        }
    } else if bytes.starts_with(DECLINE_PREFIX) {
        RProbe {
            verdict: RProbeVerdict::None,
            offset: 0,
            needed: 0,
        }
    } else {
        RProbe {
            verdict: RProbeVerdict::Claim,
            offset: 0,
            needed: 0,
        }
    }
}

extern "C" fn input_codecs() -> RVec<RString> {
    RVec::from(vec![RString::from("mock")])
}

#[abi_stable::export_root_module]
pub fn mock_bridge_library() -> BridgeLibRef {
    BridgeLib {
        new_bridge,
        set_host_log_sink,
        source_families,
        probe,
        input_codecs,
    }
    .leak_into_prefix()
}
