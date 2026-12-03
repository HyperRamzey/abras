//! SPA raw-audio format construction, parsing, and byte/frame arithmetic.
//!
//! The sink fixes one format (F32P, the configured rate, the configured
//! positions) in its `EnumFormat` param, so negotiation normally returns that
//! format unchanged. The parser still accepts the interleaved and f64 variants
//! because a peer or a future `SPA_PARAM_Buffers` change can hand them to us;
//! the buffer arithmetic below is the single place that converts between a
//! chunk's byte count and its frame count.

use crate::error::FormatError;
use crate::mapping::ChannelMap;
use pipewire::spa;
use spa::param::ParamType;
use spa::param::audio::{AudioFormat, AudioInfoRaw};
use spa::param::format::{MediaSubtype, MediaType};
use spa::param::format_utils;
use spa::pod::serialize::PodSerializer;
use spa::pod::{Object, Pod, Value};
use spa::utils::SpaTypes;
use std::io::Cursor;

/// The sample formats this crate can consume and produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    F32,
    F32P,
    F64,
    F64P,
}

impl SampleFormat {
    pub fn from_audio_format(format: AudioFormat) -> Option<Self> {
        // libspa has no native-endian `F32` alias: interleaved float is
        // explicitly LE or BE. The renderer's host is little-endian and the
        // sink advertises planar F32P, so LE is accepted and BE is refused
        // rather than decoded with the wrong byte order.
        if format == AudioFormat::F32LE {
            Some(Self::F32)
        } else if format == AudioFormat::F32P {
            Some(Self::F32P)
        } else if format == AudioFormat::F64LE {
            Some(Self::F64)
        } else if format == AudioFormat::F64P {
            Some(Self::F64P)
        } else {
            None
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F32P => "F32P",
            Self::F64 => "F64",
            Self::F64P => "F64P",
        }
    }

    pub fn bytes_per_sample(self) -> usize {
        match self {
            Self::F32 | Self::F32P => 4,
            Self::F64 | Self::F64P => 8,
        }
    }

    pub fn is_planar(self) -> bool {
        matches!(self, Self::F32P | Self::F64P)
    }
}

/// A format parsed out of a `param_changed` event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NegotiatedFormat {
    pub format: SampleFormat,
    pub rate: u32,
    pub channels: usize,
    /// SPA positions in stream order; all zero when the peer sent none.
    pub positions: Vec<u32>,
}

impl NegotiatedFormat {
    pub fn is_positioned(&self) -> bool {
        self.positions.first().copied().unwrap_or(0) != 0
    }

    /// The stream's channel map. An unpositioned stream is accepted only when
    /// its channel count matches the configured layout, in which case the
    /// configured order is reused; guessing an order is how channels end up in
    /// the wrong ear.
    pub fn channel_map(&self, fallback: &ChannelMap) -> Result<ChannelMap, FormatError> {
        if self.is_positioned() {
            Ok(ChannelMap::from_positions(&self.positions)?)
        } else if self.channels == fallback.channel_count() {
            Ok(fallback.clone())
        } else {
            Err(FormatError::UnpositionedMismatch {
                channels: self.channels,
                configured: fallback.channel_count(),
            })
        }
    }

    pub fn describe(&self, map: &ChannelMap) -> String {
        format!(
            "{} {} Hz {} ch [{}]",
            self.format.label(),
            self.rate,
            self.channels,
            map.format_spa()
        )
    }
}

/// Build the `EnumFormat` pod the sink advertises: F32P, fixed rate, fixed
/// channel positions.
pub fn format_pod(sample_rate: u32, map: &ChannelMap) -> Result<Vec<u8>, FormatError> {
    let mut info = AudioInfoRaw::new();
    info.set_format(AudioFormat::F32P);
    info.set_rate(sample_rate);
    info.set_channels(map.channel_count() as u32);
    let mut positions = [0u32; 64];
    for (slot, channel) in positions.iter_mut().zip(map.channels.iter()) {
        *slot = channel.position;
    }
    info.set_position(positions);

    let object = Object {
        type_: SpaTypes::ObjectParamFormat.as_raw(),
        id: ParamType::EnumFormat.as_raw(),
        properties: info.into(),
    };
    let (cursor, _) = PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(object))
        .map_err(|e| FormatError::PodBuild(format!("{e:?}")))?;
    Ok(cursor.into_inner())
}

/// Parse a negotiated format param.
pub fn parse_negotiated(pod: &Pod) -> Result<NegotiatedFormat, FormatError> {
    let (media_type, media_subtype) =
        format_utils::parse_format(pod).map_err(|e| FormatError::Parse(format!("{e:?}")))?;
    if media_type != MediaType::Audio || media_subtype != MediaSubtype::Raw {
        return Err(FormatError::NotRawAudio {
            media_type: format!("{media_type:?}"),
            subtype: format!("{media_subtype:?}"),
        });
    }

    let mut info = AudioInfoRaw::new();
    info.parse(pod)
        .map_err(|e| FormatError::Parse(format!("{e:?}")))?;
    let format = SampleFormat::from_audio_format(info.format())
        .ok_or_else(|| FormatError::UnsupportedSampleFormat(format!("{:?}", info.format())))?;
    let channels = info.channels() as usize;
    if channels == 0 {
        return Err(FormatError::Parse(
            "format declares zero channels".to_string(),
        ));
    }
    if channels > 64 {
        return Err(FormatError::Parse(format!(
            "format declares {channels} channels; SPA carries at most 64"
        )));
    }
    let positions = info.position()[..channels].to_vec();
    Ok(NegotiatedFormat {
        format,
        rate: info.rate(),
        channels,
        positions,
    })
}

// --- byte ↔ frame arithmetic ------------------------------------------------

/// Frames in one planar plane of `bytes` bytes.
pub fn frames_in_plane(bytes: usize, format: SampleFormat) -> Option<usize> {
    let bytes_per_sample = format.bytes_per_sample();
    bytes
        .is_multiple_of(bytes_per_sample)
        .then_some(bytes / bytes_per_sample)
}

/// Frames in one interleaved buffer of `bytes` bytes.
pub fn frames_interleaved(bytes: usize, format: SampleFormat, channels: usize) -> Option<usize> {
    if channels == 0 {
        return None;
    }
    let stride = format.bytes_per_sample().checked_mul(channels)?;
    bytes.is_multiple_of(stride).then_some(bytes / stride)
}

/// Frames in a buffer of `bytes` bytes, for whichever layout the format uses.
pub fn frames_for_buffer(bytes: usize, format: SampleFormat, channels: usize) -> Option<usize> {
    if format.is_planar() {
        frames_in_plane(bytes, format)
    } else {
        frames_interleaved(bytes, format, channels)
    }
}

pub fn plane_bytes(frames: usize, format: SampleFormat) -> Option<usize> {
    frames.checked_mul(format.bytes_per_sample())
}

pub fn interleaved_bytes(frames: usize, format: SampleFormat, channels: usize) -> Option<usize> {
    plane_bytes(frames, format)?.checked_mul(channels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mapping::{ChannelMap, layout_by_name};
    use pipewire::spa::sys::{
        SPA_AUDIO_CHANNEL_FC, SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR, SPA_AUDIO_CHANNEL_LFE,
        SPA_AUDIO_CHANNEL_RL, SPA_AUDIO_CHANNEL_RR,
    };

    fn map(name: &str) -> ChannelMap {
        ChannelMap::from_layout(&layout_by_name(name).unwrap()).unwrap()
    }

    #[test]
    fn format_pod_round_trips_stereo_and_five_one() {
        for (name, positions) in [
            ("stereo", vec![SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR]),
            (
                "5.1",
                vec![
                    SPA_AUDIO_CHANNEL_FL,
                    SPA_AUDIO_CHANNEL_FR,
                    SPA_AUDIO_CHANNEL_FC,
                    SPA_AUDIO_CHANNEL_LFE,
                    SPA_AUDIO_CHANNEL_RL,
                    SPA_AUDIO_CHANNEL_RR,
                ],
            ),
        ] {
            let expected = map(name);
            let bytes = format_pod(48_000, &expected).unwrap();
            let pod = Pod::from_bytes(&bytes).expect("generated pod must parse");
            let negotiated = parse_negotiated(pod).unwrap();
            assert_eq!(negotiated.format, SampleFormat::F32P);
            assert_eq!(negotiated.rate, 48_000);
            assert_eq!(negotiated.channels, expected.channel_count());
            assert_eq!(negotiated.positions, positions);
            // The parsed map gets a position-derived name (`FL FR …`) rather
            // than the layout's table name (`5.1`); compare what actually
            // reaches the renderer, not the diagnostic label.
            let round_tripped = negotiated.channel_map(&expected).unwrap();
            assert_eq!(round_tripped.mask, expected.mask);
            assert_eq!(round_tripped.slots(), expected.slots());
            assert_eq!(round_tripped.positions(), expected.positions());
            assert_eq!(round_tripped.format(), expected.format());
        }
    }

    #[test]
    fn an_unpositioned_format_reuses_the_configured_order_only_at_the_same_width() {
        let stereo = map("stereo");
        let unpositioned = NegotiatedFormat {
            format: SampleFormat::F32P,
            rate: 48_000,
            channels: 2,
            positions: vec![0, 0],
        };
        assert!(!unpositioned.is_positioned());
        assert_eq!(unpositioned.channel_map(&stereo).unwrap(), stereo);

        let mismatch = NegotiatedFormat {
            channels: 6,
            positions: vec![0; 6],
            ..unpositioned
        };
        assert_eq!(
            mismatch.channel_map(&stereo).unwrap_err(),
            FormatError::UnpositionedMismatch {
                channels: 6,
                configured: 2
            }
        );
    }

    #[test]
    fn a_positioned_format_with_an_unknown_position_is_named() {
        let stereo = map("stereo");
        let bad = NegotiatedFormat {
            format: SampleFormat::F32P,
            rate: 48_000,
            channels: 2,
            positions: vec![SPA_AUDIO_CHANNEL_FL, 0x77],
        };
        let err = bad.channel_map(&stereo).unwrap_err();
        assert!(err.to_string().contains("0x77"), "{err}");
    }

    #[test]
    fn buffer_arithmetic_matches_the_wire_layouts() {
        // 1024 frames of stereo F32P = 4096 bytes per plane.
        assert_eq!(frames_in_plane(4096, SampleFormat::F32P), Some(1024));
        // 1024 frames of stereo F32 = 8192 bytes in one interleaved buffer.
        assert_eq!(frames_interleaved(8192, SampleFormat::F32, 2), Some(1024));
        // 1024 frames of 5.1 F32 = 24576 bytes.
        assert_eq!(frames_interleaved(24_576, SampleFormat::F32, 6), Some(1024));
        // f64 doubles every size.
        assert_eq!(frames_in_plane(8192, SampleFormat::F64P), Some(1024));
        assert_eq!(frames_interleaved(8192, SampleFormat::F64, 1), Some(1024));
        // A partial sample is not a frame.
        assert_eq!(frames_in_plane(4095, SampleFormat::F32P), None);
        assert_eq!(frames_interleaved(8190, SampleFormat::F32, 2), None);
        assert_eq!(frames_interleaved(100, SampleFormat::F32, 0), None);
        assert_eq!(frames_for_buffer(4096, SampleFormat::F32P, 2), Some(1024));
        assert_eq!(frames_for_buffer(8192, SampleFormat::F32, 2), Some(1024));
        assert_eq!(plane_bytes(1024, SampleFormat::F32P), Some(4096));
        assert_eq!(interleaved_bytes(1024, SampleFormat::F32, 2), Some(8192));
    }

    #[test]
    fn an_unsupported_format_is_rejected_with_its_name() {
        let mut info = AudioInfoRaw::new();
        info.set_format(AudioFormat::S16LE);
        info.set_rate(48_000);
        info.set_channels(2);
        let object = Object {
            type_: SpaTypes::ObjectParamFormat.as_raw(),
            id: ParamType::EnumFormat.as_raw(),
            properties: info.into(),
        };
        let (cursor, _) =
            PodSerializer::serialize(Cursor::new(Vec::new()), &Value::Object(object)).unwrap();
        let bytes = cursor.into_inner();
        let pod = Pod::from_bytes(&bytes).unwrap();
        let err = parse_negotiated(pod).unwrap_err();
        assert!(
            matches!(err, FormatError::UnsupportedSampleFormat(ref name) if name.contains("S16")),
            "{err}"
        );
    }
}
