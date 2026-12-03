//! The `ABR1` binary frame header, version 2.
//!
//! Layout, little-endian (28 bytes):
//!
//! ```text
//! offset size field
//! 0      4    magic "ABR1"
//! 4      1    kind: 0 = audio, 1 = flush, 2 = keepalive
//! 5      1    flags, must be 0
//! 6      2    reserved, must be 0
//! 8      4    sample_rate, must equal the negotiated rate
//! 12     4    frame_count (0 for flush and keepalive)
//! 16     4    payload_bytes = frame_count * 2 channels * 4 bytes
//! 20     8    position: timeline frame of the first audio sample, the new
//!             base for a flush, or the next timeline frame for a keepalive
//! 28     …    interleaved f32le payload (L, R, L, R, …)
//! ```
//!
//! Version 2 adds `kind=2`, a keepalive: no audio effect, no payload, and it
//! refreshes the relay session's 60 s idle timer.

use thiserror::Error;

/// Magic that starts every binary frame.
pub const MAGIC: [u8; 4] = *b"ABR1";

/// Bytes in one binary frame header.
pub const HEADER_BYTES: usize = 28;

/// Interleaved channels per frame.
pub const CHANNELS: u16 = 2;

/// Bytes per sample on the wire.
pub const SAMPLE_BYTES: usize = 4;

/// Largest audio payload one frame may carry: 8192 stereo f32 frames.
///
/// One definition, at the crate root: the handshake advertises the same number
/// that [`FrameHeader::from_bytes`] enforces.
pub use crate::MAX_PAYLOAD_BYTES;

/// Frame kinds.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    /// Interleaved audio; `frames` samples per channel follow the header.
    Audio = 0,
    /// Drop everything queued and re-base the timeline at `position`.
    Flush = 1,
    /// No audio; refresh the idle timer. `position` is the next timeline frame.
    Keepalive = 2,
}

impl FrameKind {
    #[must_use]
    pub fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            0 => Some(Self::Audio),
            1 => Some(Self::Flush),
            2 => Some(Self::Keepalive),
            _ => None,
        }
    }
}

/// One binary frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub sample_rate: u32,
    pub frames: u32,
    pub position: u64,
}

impl FrameHeader {
    #[must_use]
    pub fn audio(sample_rate: u32, frames: u32, position: u64) -> Self {
        Self {
            kind: FrameKind::Audio,
            sample_rate,
            frames,
            position,
        }
    }

    #[must_use]
    pub fn flush(sample_rate: u32, position: u64) -> Self {
        Self {
            kind: FrameKind::Flush,
            sample_rate,
            frames: 0,
            position,
        }
    }

    /// A keepalive naming the next timeline frame the sender will produce.
    #[must_use]
    pub fn keepalive(sample_rate: u32, position: u64) -> Self {
        Self {
            kind: FrameKind::Keepalive,
            sample_rate,
            frames: 0,
            position,
        }
    }

    /// Payload bytes this header promises.
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        match self.kind {
            FrameKind::Audio => self.frames as usize * usize::from(CHANNELS) * SAMPLE_BYTES,
            FrameKind::Flush | FrameKind::Keepalive => 0,
        }
    }

    /// Encode the header. Refused, never truncated, when `frames` makes a
    /// payload that does not fit the 32-bit `payload_bytes` field or exceeds
    /// [`MAX_PAYLOAD_BYTES`], and refused when the header carries a value the
    /// parser must reject (zero rate, zero audio frames, samples on a
    /// no-payload kind): a header the peer's parser must reject is not a
    /// header this encoder produces.
    pub fn to_bytes(&self) -> Result<[u8; HEADER_BYTES], FrameError> {
        if !encode_validate_sabotage() {
            self.check_encodable()?;
        }
        let payload = match self.kind {
            FrameKind::Audio => {
                let bytes = u64::from(self.frames) * u64::from(CHANNELS) * SAMPLE_BYTES as u64;
                let payload = u32::try_from(bytes).map_err(|_| FrameError::PayloadOverflow {
                    frames: self.frames,
                    bytes,
                })?;
                if payload as usize > MAX_PAYLOAD_BYTES && !encode_cap_sabotage() {
                    return Err(FrameError::PayloadTooLarge(payload as usize));
                }
                payload
            }
            FrameKind::Flush | FrameKind::Keepalive => 0,
        };
        let mut out = [0u8; HEADER_BYTES];
        out[..4].copy_from_slice(&MAGIC);
        out[4] = self.kind as u8;
        if encode_layout_sabotage() {
            out[8..12].copy_from_slice(&self.sample_rate.to_be_bytes());
            out[20..28].copy_from_slice(&self.position.to_be_bytes());
        } else {
            out[8..12].copy_from_slice(&self.sample_rate.to_le_bytes());
            out[20..28].copy_from_slice(&self.position.to_le_bytes());
        }
        out[12..16].copy_from_slice(&self.frames.to_le_bytes());
        out[16..20].copy_from_slice(&payload.to_le_bytes());
        Ok(out)
    }

    /// The field checks [`Self::from_bytes`] applies that do not depend on the
    /// encoded bytes, applied before encoding so the encoder cannot emit a
    /// header its own parser refuses.
    fn check_encodable(&self) -> Result<(), FrameError> {
        if self.sample_rate == 0 {
            return Err(FrameError::ZeroRate);
        }
        match self.kind {
            FrameKind::Audio if self.frames == 0 => Err(FrameError::ZeroFrames),
            FrameKind::Flush | FrameKind::Keepalive if self.frames != 0 => {
                Err(FrameError::NoPayloadKind {
                    kind: self.kind,
                    frames: self.frames,
                    bytes: 0,
                })
            }
            _ => Ok(()),
        }
    }

    /// Parse exactly one header's worth of bytes. Extra bytes are ignored, so a
    /// caller can parse from the front of a receive buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FrameError> {
        if bytes.len() < HEADER_BYTES {
            return Err(FrameError::ShortHeader { got: bytes.len() });
        }
        if bytes[..4] != MAGIC {
            return Err(FrameError::BadMagic);
        }
        let kind = FrameKind::from_byte(bytes[4]).ok_or(FrameError::UnknownKind(bytes[4]))?;
        if bytes[5] != 0 || bytes[6] != 0 || bytes[7] != 0 {
            return Err(FrameError::NonZeroFlags {
                flags: bytes[5],
                reserved: u16::from_le_bytes([bytes[6], bytes[7]]),
            });
        }
        let sample_rate = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if sample_rate == 0 {
            return Err(FrameError::ZeroRate);
        }
        let frames = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let payload = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let position = u64::from_le_bytes([
            bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
        ]);
        match kind {
            FrameKind::Audio => {
                if frames == 0 {
                    return Err(FrameError::ZeroFrames);
                }
                let expected = frames.saturating_mul(u32::from(CHANNELS) * SAMPLE_BYTES as u32);
                if expected != payload {
                    return Err(FrameError::PayloadSize {
                        frames,
                        bytes: payload,
                        expected,
                    });
                }
                if payload as usize > MAX_PAYLOAD_BYTES {
                    return Err(FrameError::PayloadTooLarge(payload as usize));
                }
            }
            FrameKind::Flush | FrameKind::Keepalive => {
                if frames != 0 || payload != 0 {
                    return Err(FrameError::NoPayloadKind {
                        kind,
                        frames,
                        bytes: payload,
                    });
                }
            }
        }
        Ok(Self {
            kind,
            sample_rate,
            frames,
            position,
        })
    }
}

/// `ABRAS_SABOTAGE_*` values are affirmative only: exactly `"1"` or `"true"`.
/// Anything else — unset, empty, `"0"`, `"false"`, `"no"`, whitespace — leaves
/// the invariant on.
#[cfg(any(test, debug_assertions))]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_FRAME_ENCODE_CAP=1`: let `to_bytes` encode an audio payload
/// past [`MAX_PAYLOAD_BYTES`] again, so
/// `encoding_refuses_what_parsing_refuses` goes red.
#[cfg(any(test, debug_assertions))]
fn encode_cap_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_FRAME_ENCODE_CAP")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped protocol ignores the switch, so the name string
/// above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn encode_cap_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_FRAME_ENCODE_VALIDATE=1`: skip
/// [`FrameHeader::check_encodable`], restoring the encoder that emitted headers
/// the parser rejects, so
/// `encoding_refuses_headers_the_parser_would_reject` goes red.
#[cfg(any(test, debug_assertions))]
fn encode_validate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_FRAME_ENCODE_VALIDATE")
                .ok()
                .as_deref(),
        )
    })
}

/// Release twin: the shipped protocol ignores the switch, so the name string
/// above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn encode_validate_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_FRAME_LAYOUT=1`: write `sample_rate` and `position`
/// big-endian, so `header_layout_is_28_bytes_little_endian_at_the_contract_offsets`
/// goes red.
#[cfg(any(test, debug_assertions))]
fn encode_layout_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_FRAME_LAYOUT").ok().as_deref())
    })
}

/// Release twin: the shipped protocol ignores the switch, so the name string
/// above is not compiled into the artifact.
#[cfg(not(any(test, debug_assertions)))]
fn encode_layout_sabotage() -> bool {
    false
}

/// Why a binary frame was refused.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FrameError {
    #[error("frame header is {got} bytes; {HEADER_BYTES} are required")]
    ShortHeader { got: usize },
    #[error("frame does not start with the ABR1 magic")]
    BadMagic,
    #[error("unknown frame kind {0}")]
    UnknownKind(u8),
    #[error("frame flags {flags} / reserved {reserved} must be zero")]
    NonZeroFlags { flags: u8, reserved: u16 },
    #[error("frame sample rate must be non-zero")]
    ZeroRate,
    #[error("audio frame carries zero frames")]
    ZeroFrames,
    #[error("audio frame claims {frames} frames but {bytes} payload bytes (expected {expected})")]
    PayloadSize {
        frames: u32,
        bytes: u32,
        expected: u32,
    },
    #[error("audio payload of {0} bytes exceeds the {MAX_PAYLOAD_BYTES}-byte cap")]
    PayloadTooLarge(usize),
    #[error(
        "audio frame count {frames} makes a {bytes}-byte payload, which does not fit the 32-bit header field"
    )]
    PayloadOverflow { frames: u32, bytes: u64 },
    #[error("{kind:?} frame must carry no samples (got {frames} frames, {bytes} payload bytes)")]
    NoPayloadKind {
        kind: FrameKind,
        frames: u32,
        bytes: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_round_trips_and_payload_math_holds() {
        let header = FrameHeader::audio(48_000, 512, 96);
        assert_eq!(header.payload_bytes(), 4_096);
        let bytes = header.to_bytes().unwrap();
        assert_eq!(&bytes[..4], b"ABR1");
        assert_eq!(bytes[4], 0);
        assert_eq!(FrameHeader::from_bytes(&bytes).unwrap(), header);
    }

    #[test]
    fn keepalive_is_kind_2_and_carries_nothing() {
        let header = FrameHeader::keepalive(48_000, 12_345);
        assert_eq!(header.kind, FrameKind::Keepalive);
        let bytes = header.to_bytes().unwrap();
        assert_eq!(bytes[4], 2);
        assert_eq!(bytes[12..16], [0, 0, 0, 0]);
        assert_eq!(bytes[16..20], [0, 0, 0, 0]);
        assert_eq!(FrameHeader::from_bytes(&bytes).unwrap(), header);

        // A keepalive with audio is a protocol error, not silently ignored.
        let mut bad = bytes;
        bad[12] = 1;
        assert!(matches!(
            FrameHeader::from_bytes(&bad),
            Err(FrameError::NoPayloadKind { .. })
        ));
    }

    /// `to_bytes` and `from_bytes` must enforce the same cap. The parser has
    /// always refused a payload over 64 KiB; the encoder used to emit one and
    /// leave the peer to reject it. Sabotage:
    /// `ABRAS_SABOTAGE_FRAME_ENCODE_CAP=1` restores the one-sided check.
    #[test]
    fn encoding_refuses_what_parsing_refuses() {
        let over = FrameHeader::audio(48_000, 8_193, 0);
        assert_eq!(
            over.to_bytes(),
            Err(FrameError::PayloadTooLarge(65_544)),
            "8193 stereo f32 frames is 8 bytes past the cap"
        );
        let at_cap = FrameHeader::audio(48_000, 8_192, 0).to_bytes().unwrap();
        assert_eq!(at_cap[16..20], 65_536u32.to_le_bytes());
        assert!(FrameHeader::from_bytes(&at_cap).is_ok());

        // The 32-bit field refusal still comes first: 2^29 frames is 4 GiB.
        assert!(matches!(
            FrameHeader::audio(48_000, 1 << 29, 0).to_bytes(),
            Err(FrameError::PayloadOverflow { .. })
        ));
    }

    /// The same both-sides rule for the header's own fields: `to_bytes` used to
    /// encode a zero rate, a zero-frame audio header, or samples on a
    /// no-payload kind, and leave the peer's parser to reject the result.
    /// Sabotage: `ABRAS_SABOTAGE_FRAME_ENCODE_VALIDATE=1` restores that.
    #[test]
    fn encoding_refuses_headers_the_parser_would_reject() {
        assert_eq!(
            FrameHeader::audio(0, 512, 0).to_bytes(),
            Err(FrameError::ZeroRate)
        );
        assert_eq!(
            FrameHeader::audio(48_000, 0, 0).to_bytes(),
            Err(FrameError::ZeroFrames)
        );
        let flush_with_samples = FrameHeader {
            kind: FrameKind::Flush,
            sample_rate: 48_000,
            frames: 3,
            position: 0,
        };
        assert_eq!(
            flush_with_samples.to_bytes(),
            Err(FrameError::NoPayloadKind {
                kind: FrameKind::Flush,
                frames: 3,
                bytes: 0,
            })
        );
        let keepalive_with_samples = FrameHeader {
            kind: FrameKind::Keepalive,
            sample_rate: 48_000,
            frames: 1,
            position: 0,
        };
        assert_eq!(
            keepalive_with_samples.to_bytes(),
            Err(FrameError::NoPayloadKind {
                kind: FrameKind::Keepalive,
                frames: 1,
                bytes: 0,
            })
        );
        // The old encoder produced exactly these bytes; the parser refuses them
        // with the same error the encoder now returns, so encoder and parser
        // agree by value, not only by kind.
        let mut old = FrameHeader::flush(48_000, 0).to_bytes().unwrap();
        old[12..16].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            FrameHeader::from_bytes(&old),
            Err(FrameError::NoPayloadKind {
                kind: FrameKind::Flush,
                frames: 3,
                bytes: 0,
            })
        );
    }

    /// The 28-byte layout is the contract both shells parse: each field at its
    /// documented offset, little-endian. The chosen values give every field a
    /// distinct byte pattern, so a swapped field, offset or endianness changes
    /// the array. Sabotage: `ABRAS_SABOTAGE_FRAME_LAYOUT=1` writes
    /// `sample_rate`/`position` big-endian and this goes red.
    #[test]
    fn header_layout_is_28_bytes_little_endian_at_the_contract_offsets() {
        assert_eq!(HEADER_BYTES, 28);
        let header = FrameHeader::audio(0x0102_0304, 0x0506, 0x1112_1314_1516_1718);
        let bytes = header.to_bytes().unwrap();
        assert_eq!(bytes.len(), HEADER_BYTES);
        #[rustfmt::skip]
        let expected: [u8; HEADER_BYTES] = [
            b'A', b'B', b'R', b'1',             // 0  magic
            0, 0, 0, 0,                         // 4  kind, flags, reserved
            0x04, 0x03, 0x02, 0x01,             // 8  sample_rate le
            0x06, 0x05, 0x00, 0x00,             // 12 frame_count le
            0x30, 0x28, 0x00, 0x00,             // 16 payload_bytes = 0x2830 le
            0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, // 20 position le
        ];
        assert_eq!(bytes, expected, "28-byte little-endian header layout");
    }

    /// `ABRAS_SABOTAGE_*` switches are affirmative only.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
            Some("TRUE"),
        ] {
            assert!(
                !sabotage_flag_enabled(value),
                "{value:?} must not enable a sabotage switch"
            );
        }
        for value in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(value),
                "{value:?} must enable a sabotage switch"
            );
        }
    }

    #[test]
    fn unknown_kinds_and_non_zero_flags_are_refused() {
        let bytes = FrameHeader::audio(48_000, 1, 0).to_bytes().unwrap();
        let mut unknown = bytes;
        unknown[4] = 3;
        assert_eq!(
            FrameHeader::from_bytes(&unknown),
            Err(FrameError::UnknownKind(3))
        );
        let mut flags = bytes;
        flags[5] = 1;
        assert!(matches!(
            FrameHeader::from_bytes(&flags),
            Err(FrameError::NonZeroFlags { flags: 1, .. })
        ));
    }
}
