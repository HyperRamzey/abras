//! Minimal RIFF/WAVE and RF64 reader and writer.
//!
//! ffmpeg handles every real container; this exists for the places where
//! spawning a process for a handful of bytes is silly: the CLI wraps its
//! rendered PCM output in a WAV header, the verifier writes fixture WAVs, and
//! the tests build and check their own. RF64 (EBU Tech 3306, also read under
//! its ITU-R BS.2088 name BW64) exists because the 64-channel order-7 bus of a
//! feature-length program does not fit RIFF's 32-bit size fields.
//!
//! Multi-channel files are written as `WAVE_FORMAT_EXTENSIBLE` with an explicit
//! channel mask, because that mask is exactly the field the C reference and
//! ffmpeg both read to learn the channel *order*. A plain PCM header carries no
//! order at all, which is how 7.1 files end up with their surrounds in the front
//! slots. The mask is written only when the layout is known: callers pass the
//! exact mask, and a mask-free file falls back to [`guess_mask`], which names a
//! default only for the channel counts whose conventional layout is unambiguous.
//! Every other count (and every count above 18, where a WFX mask cannot name one
//! bit per channel) is written as zero ("unspecified"), so the file makes no
//! order claim instead of asserting a fabricated one.
//!
//! On read, the mask is reported exactly as declared: no `fmt `-level mask field
//! is `None` (classic WAVEFORMATEX), a zero field — or one whose popcount
//! disagrees with the channel count — is `Some(0)` ("present, unspecified"), and
//! a declared mask is `Some(m)` with one bit per channel. The reader never
//! substitutes a count-based guess: that would relabel a 5.1(side) or a
//! decoder-order 7.1 file as 5.1/7.1.

use crate::error::{Error, Result};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// EBU Tech 3306 `RF64` magic; `BW64` is the ITU-R BS.2088 name for the same
/// on-disk structure and is accepted on read.
const RF64_MAGIC: &[u8; 4] = b"RF64";
const BW64_MAGIC: &[u8; 4] = b"BW64";
/// A 32-bit size field carrying this value means "the real size is in `ds64`".
const RF64_SIZE_SENTINEL: u32 = u32::MAX;
/// `ds64` body this writer emits: riffSize, dataSize and sampleCount (u64
/// each) plus a zero `tableLength` (u32), 28 bytes.
const DS64_BODY: u32 = 28;
/// Largest payload an RF64 writer will declare. The format's size fields are
/// 64-bit, but a runaway producer should hit a typed refusal before it fills
/// the filesystem; 1 TiB is about 24 h of 64-channel f32 at 48 kHz.
pub const RF64_MAX_DATA: u64 = 1 << 40;

const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const SUBTYPE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Widest channel count a WFX mask can name: `dwChannelMask` must carry
/// exactly one bit per channel, and this module models 18 speaker positions.
/// Wider layouts have no representable mask; the field is written as zero.
const GUESS_MASK_CHANNELS: u16 = 18;

/// Default channel mask for a mask-free file of `channels` channels, or 0
/// ("unspecified").
///
/// A channel count alone names a layout only where the conventional WFX
/// default is unambiguous. The documented cases are exact: mono is `FC`
/// (`0x4`), stereo `0x3`, 3.0 `0x7`, 5.1 `0x3f`, 7.1 `0x63f`.
/// Every other count returns 0 rather than fabricating a set no standard
/// layout uses: 4 channels can be quad, 4.0 or 3.1; 5 can be 5.0 or
/// 5.0(side); 6 can be 5.1 or 5.1(side); 7 can be 6.1 or 7.0; 12 can be
/// 7.1.4 or 5.1.6. A caller that knows the real layout (the decoder's
/// channel labels) must pass its mask explicitly; a count-based guess there
/// would route a speaker plane to the wrong slot.
///
/// This is a writer-side default for a mask-free file only. [`read_info`]
/// never calls it: a zero mask in a file is a statement, not a gap to fill.
pub fn guess_mask(channels: u16) -> u32 {
    // SABOTAGE (cfg(test), env-gated): restore the pre-fix fabricated table
    // so the refusal test can be shown red.
    if let Some(mask) = sabotage_guess_mask(channels) {
        return mask;
    }
    match channels {
        1 => 0x4,   // mono: FC (SPEAKER_FRONT_CENTER)
        2 => 0x3,   // stereo: FL FR
        3 => 0x7,   // 3.0: FL FR FC
        6 => 0x3f,  // 5.1: FL FR FC LFE BL BR
        8 => 0x63f, // 7.1: FL FR FC LFE BL BR SL SR
        _ => 0,
    }
}

/// The fabricated count-to-mask table this function used before refusing
/// ambiguous counts. Compiled only in test builds, and returned only under
/// `ABRAS_SABOTAGE_WAV_GUESS_MASK=1`, so the refusal test can be shown red.
#[cfg(test)]
fn sabotage_guess_mask(channels: u16) -> Option<u32> {
    if !sabotage_flag("ABRAS_SABOTAGE_WAV_GUESS_MASK") {
        return None;
    }
    const BITS: [u32; GUESS_MASK_CHANNELS as usize] = [
        0x1,     // FL
        0x2,     // FR
        0x4,     // FC
        0x8,     // LFE
        0x10,    // BL
        0x20,    // BR
        0x200,   // SL
        0x400,   // SR
        0x40,    // FLC
        0x80,    // FRC
        0x100,   // BC
        0x800,   // TC  (SPEAKER_TOP_CENTER)
        0x1000,  // TFL (SPEAKER_TOP_FRONT_LEFT)
        0x2000,  // TFC (SPEAKER_TOP_FRONT_CENTER)
        0x4000,  // TFR (SPEAKER_TOP_FRONT_RIGHT)
        0x8000,  // TBL (SPEAKER_TOP_BACK_LEFT)
        0x10000, // TBC (SPEAKER_TOP_BACK_CENTER)
        0x20000, // TBR (SPEAKER_TOP_BACK_RIGHT)
    ];
    Some(
        BITS.iter()
            .take(channels.min(GUESS_MASK_CHANNELS) as usize)
            .fold(0, |acc, bit| acc | bit),
    )
}

/// Production stub: never sabotaged outside test builds.
#[cfg(not(test))]
fn sabotage_guess_mask(_channels: u16) -> Option<u32> {
    None
}

/// `ABRAS_SABOTAGE_READ_MASK_GUESS`: restore the pre-fix reader that dropped a
/// zero `dwChannelMask` and re-guessed it from the channel count. Cached once:
/// the flag is constant for the process, and a per-call `env::var` in the read
/// path would be a syscall per file in test builds.
#[cfg(test)]
fn read_mask_guess_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_READ_MASK_GUESS"))
}

#[cfg(not(test))]
#[inline]
fn read_mask_guess_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_WAV_MASK_COUNT`: skip the one-bit-per-channel check on both
/// the read and write side.
#[cfg(test)]
fn mask_count_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_WAV_MASK_COUNT"))
}

#[cfg(not(test))]
#[inline]
fn mask_count_sabotage() -> bool {
    false
}

/// Classic 44-byte header when the file is 1–2 channels and needs no mask,
/// otherwise the 68-byte extensible header; a float file adds the 12-byte
/// `fact` chunk that non-PCM WAVE requires.
pub fn header(
    rate: u32,
    channels: u16,
    bits: u32,
    float: bool,
    mask: Option<u32>,
) -> Result<Vec<u8>> {
    header_for(false, rate, channels, bits, float, mask)
}

/// The same `fmt `/`fact`/`data` layout inside an EBU Tech 3306 RF64 container:
/// a 12-byte `RF64`/`WAVE` preamble, a 36-byte `ds64` chunk whose sizes
/// [`WavWriter::finish`] patches, and a `data` chunk carrying the 0xFFFFFFFF
/// sentinel instead of a 32-bit size.
fn header_rf64(
    rate: u32,
    channels: u16,
    bits: u32,
    float: bool,
    mask: Option<u32>,
) -> Result<Vec<u8>> {
    header_for(true, rate, channels, bits, float, mask)
}

fn header_for(
    rf64: bool,
    rate: u32,
    channels: u16,
    bits: u32,
    float: bool,
    mask: Option<u32>,
) -> Result<Vec<u8>> {
    if channels == 0 {
        return Err(Error::msg("WAV needs at least one channel"));
    }
    if rate == 0 {
        return Err(Error::msg("WAV needs a nonzero sample rate"));
    }
    if bits == 0 || !bits.is_multiple_of(8) {
        return Err(Error::msg(format!(
            "WAV bits per sample must be a positive multiple of 8 (got {bits})"
        )));
    }
    if bits > u32::from(u16::MAX) {
        return Err(Error::msg(format!(
            "WAV bits per sample {bits} does not fit the 16-bit wBitsPerSample field"
        )));
    }
    // dwChannelMask must carry exactly one bit per channel; a mask that does
    // not describes no layout. Refused rather than written, because every reader
    // (this one included) would have to discard it or mislabel the planes.
    if let Some(m) = mask {
        let counted = m == 0 || m.count_ones() == u32::from(channels);
        if !counted && !mask_count_sabotage() {
            return Err(Error::msg(format!(
                "WAV channel mask 0x{m:04x} names {} positions for {channels} channels",
                m.count_ones()
            )));
        }
    }
    let block = u32::from(channels)
        .checked_mul(bits / 8)
        .ok_or_else(|| Error::msg("WAV block alignment overflows a 32-bit field"))?;
    if block > u32::from(u16::MAX) {
        return Err(Error::msg(format!(
            "{channels} channels at {bits} bits exceed the 16-bit WAV block alignment"
        )));
    }
    let byte_rate = rate
        .checked_mul(block)
        .ok_or_else(|| Error::msg("WAV byte rate overflows a 32-bit field"))?;
    // A mask is guessed only where the count names one unambiguous standard
    // layout; every other count (and every count above 18, which no mask can
    // name) leaves dwChannelMask == 0, "unspecified".
    let guessed = (channels <= GUESS_MASK_CHANNELS).then(|| guess_mask(channels));
    let extensible = channels > 2 || mask.is_some_and(|m| Some(m) != guessed);
    // A 36-byte `ds64` chunk (8-byte header + 28-byte body) sits between the
    // preamble and `fmt ` in an RF64 file.
    let header_len =
        (if extensible { 68 } else { 44 }) + if float { 12 } else { 0 } + if rf64 { 36 } else { 0 };
    let mut h = Vec::with_capacity(header_len);
    let tag = if float {
        WAVE_FORMAT_IEEE_FLOAT
    } else {
        WAVE_FORMAT_PCM
    };
    let fmt_tag = if extensible {
        WAVE_FORMAT_EXTENSIBLE
    } else {
        tag
    };
    let fmt_len = if extensible { 40u32 } else { 16u32 };
    if rf64 {
        // RF64/EBU 3306: both 32-bit size fields carry the sentinel; the real
        // sizes live in ds64 and are patched by the writer on finish.
        h.extend_from_slice(RF64_MAGIC);
        h.extend_from_slice(&RF64_SIZE_SENTINEL.to_le_bytes());
        h.extend_from_slice(b"WAVE");
        h.extend_from_slice(b"ds64");
        h.extend_from_slice(&DS64_BODY.to_le_bytes());
        h.extend_from_slice(&0u64.to_le_bytes()); // riffSize
        h.extend_from_slice(&0u64.to_le_bytes()); // dataSize
        h.extend_from_slice(&0u64.to_le_bytes()); // sampleCount
        h.extend_from_slice(&0u32.to_le_bytes()); // tableLength
    } else {
        // RIFF header: size is patched by the writer, so zero it here.
        h.extend_from_slice(b"RIFF");
        h.extend_from_slice(&0u32.to_le_bytes());
        h.extend_from_slice(b"WAVE");
    }
    h.extend_from_slice(b"fmt ");
    h.extend_from_slice(&fmt_len.to_le_bytes());
    h.extend_from_slice(&fmt_tag.to_le_bytes());
    h.extend_from_slice(&channels.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&byte_rate.to_le_bytes());
    h.extend_from_slice(&(block as u16).to_le_bytes());
    h.extend_from_slice(&(bits as u16).to_le_bytes());
    if extensible {
        // wValidBitsPerSample: the container and the payload have the same width
        // here, because ffmpeg hands us exactly the precision we asked for.
        h.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        h.extend_from_slice(&(bits as u16).to_le_bytes()); // wValidBitsPerSample
        h.extend_from_slice(&mask.or(guessed).unwrap_or(0).to_le_bytes());
        h.extend_from_slice(if float { &SUBTYPE_FLOAT } else { &SUBTYPE_PCM });
    }
    if float {
        // Non-PCM WAVE requires a fact chunk; `WavWriter::finish` patches
        // dwSampleLength once the frame count is known.
        h.extend_from_slice(b"fact");
        h.extend_from_slice(&4u32.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes());
    }
    h.extend_from_slice(b"data");
    let data_size = if rf64 { RF64_SIZE_SENTINEL } else { 0 };
    h.extend_from_slice(&data_size.to_le_bytes());
    Ok(h)
}

/// Streaming WAV writer: header first, sizes patched on [`finish`].
///
/// [`WavWriter::create`] emits RIFF, unchanged, and still refuses a payload
/// that cannot fit its 32-bit fields. [`WavWriter::create_rf64`] emits an RF64
/// file whose `ds64` chunk carries 64-bit riff/data sizes and a sample count,
/// so a multi-gigabyte bus can be streamed and read back.
pub struct WavWriter {
    f: std::fs::File,
    /// The length of the header that was actually written. Not a constant: a classic
    /// 2-channel header is 44 bytes, a `WAVE_FORMAT_EXTENSIBLE` one is 68, and an RF64
    /// header adds the 36-byte `ds64` chunk; every size field patched at the end is
    /// measured from it.
    hdr_len: u64,
    data_len: u64,
    /// Bytes per frame, from the validated header; `finish` divides the payload
    /// by it to patch the `fact` chunk's frame count.
    block: u32,
    /// Offset of the `fact` chunk's `dwSampleLength` for a float file; `None`
    /// for PCM, which has no fact chunk.
    fact_off: Option<u64>,
    /// RF64/EBU 3306 container instead of RIFF: the two 32-bit size fields hold
    /// 0xFFFFFFFF and the real sizes are patched into `ds64`.
    rf64: bool,
}

impl WavWriter {
    pub fn create(
        path: &Path,
        rate: u32,
        channels: u16,
        bits: u32,
        float: bool,
        mask: Option<u32>,
    ) -> Result<Self> {
        Self::create_in(false, path, rate, channels, bits, float, mask)
    }

    /// Create an RF64 writer. The `ds64` sizes are placeholders until
    /// [`Self::finish`], exactly as the RIFF sizes are.
    pub fn create_rf64(
        path: &Path,
        rate: u32,
        channels: u16,
        bits: u32,
        float: bool,
        mask: Option<u32>,
    ) -> Result<Self> {
        Self::create_in(true, path, rate, channels, bits, float, mask)
    }

    fn create_in(
        rf64: bool,
        path: &Path,
        rate: u32,
        channels: u16,
        bits: u32,
        float: bool,
        mask: Option<u32>,
    ) -> Result<Self> {
        let hdr = if rf64 {
            header_rf64(rate, channels, bits, float, mask)?
        } else {
            header(rate, channels, bits, float, mask)?
        };
        // Recorded rather than recomputed at the end: the header that exists and the
        // header guessed from the channel count are different lengths as soon as a custom
        // mask is involved, and the two size fields live at the end of whichever one was
        // actually written.
        let hdr_len = hdr.len() as u64;
        // `header` validated the product and capped it at the 16-bit field.
        let block = u32::from(channels) * (bits / 8);
        // A float header ends with fmt, fact (12 bytes) and the 8-byte data
        // header, so dwSampleLength is 12 bytes before the end.
        let fact_off = float.then(|| hdr_len - 12);
        let mut f = std::fs::File::create(path)?;
        f.write_all(&hdr)?;
        Ok(Self {
            f,
            hdr_len,
            data_len: 0,
            block,
            fact_off,
            rf64,
        })
    }

    pub fn write(&mut self, pcm: &[u8]) -> Result<()> {
        if self.rf64 {
            let projected = self
                .data_len
                .checked_add(pcm.len() as u64)
                .ok_or_else(|| Error::msg("RF64 WAV size overflows a 64-bit field"))?;
            if projected > RF64_MAX_DATA {
                return Err(Error::msg(format!(
                    "RF64 WAV data would be {projected} bytes, past the {RF64_MAX_DATA}-byte cap"
                )));
            }
        }
        self.f.write_all(pcm)?;
        self.data_len += pcm.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        let total = self.data_len;
        let pad = total % 2;
        let overflow = if self.rf64 {
            "RF64 WAV size overflows a 64-bit field"
        } else {
            "WAV exceeds 4 GiB RIFF limit"
        };
        let riff_size = total
            .checked_add(pad)
            .and_then(|t| t.checked_add(self.hdr_len - 8))
            .ok_or_else(|| Error::msg(overflow))?;
        if self.rf64 {
            if total > RF64_MAX_DATA {
                return Err(Error::msg(format!(
                    "RF64 WAV data is {total} bytes, past the {RF64_MAX_DATA}-byte cap"
                )));
            }
            let frames = total / u64::from(self.block);
            // RIFF size = file size - 8 (pad included); dataSize and sampleCount
            // are the payload and its frame count. The ds64 body starts at byte
            // 20: 12-byte RF64/WAVE preamble + 8-byte chunk header.
            self.f.seek(SeekFrom::Start(4))?;
            self.f.write_all(&RF64_SIZE_SENTINEL.to_le_bytes())?;
            self.f.seek(SeekFrom::Start(20))?;
            self.f.write_all(&riff_size.to_le_bytes())?;
            self.f.seek(SeekFrom::Start(28))?;
            self.f.write_all(&total.to_le_bytes())?;
            self.f.seek(SeekFrom::Start(36))?;
            self.f.write_all(&frames.to_le_bytes())?;
            // The data chunk keeps the sentinel; ds64.dataSize is authoritative.
            self.f.seek(SeekFrom::Start(self.hdr_len - 4))?;
            self.f.write_all(&RF64_SIZE_SENTINEL.to_le_bytes())?;
            if let Some(off) = self.fact_off {
                // fact is a 32-bit field; ds64.sampleCount carries the full count.
                self.f.seek(SeekFrom::Start(off))?;
                self.f
                    .write_all(&(frames.min(u64::from(u32::MAX)) as u32).to_le_bytes())?;
            }
        } else {
            if riff_size > u32::MAX as u64 {
                return Err(Error::msg("WAV exceeds 4 GiB RIFF limit"));
            }
            // RIFF chunk size = file size - 8; data chunk size = payload. Both measured
            // from `hdr_len`, because a hard-coded 36 (the 44-byte classic header minus
            // 8) writes a RIFF size 24 bytes short onto every 68-byte extensible file —
            // which is every multichannel WAV this program writes. A strict parser honours
            // that size and drops the last 24 bytes of audio, so the file plays and is
            // quietly truncated.
            self.f.seek(SeekFrom::Start(4))?;
            self.f.write_all(&(riff_size as u32).to_le_bytes())?;
            // The header ends with "data" followed by its 4-byte size, so the size
            // field is the last 4 bytes of the header — writing 8 bytes back would
            // land on the "data" tag itself and ffmpeg would reject the file.
            self.f.seek(SeekFrom::Start(self.hdr_len - 4))?;
            self.f.write_all(&(total as u32).to_le_bytes())?;
            if let Some(off) = self.fact_off {
                // A non-PCM WAVE fact chunk carries dwSampleLength, in frames.
                let frames = total / u64::from(self.block);
                self.f.seek(SeekFrom::Start(off))?;
                self.f.write_all(&(frames as u32).to_le_bytes())?;
            }
        }
        if pad != 0 {
            self.f.seek(SeekFrom::Start(self.hdr_len + total))?;
            self.f.write_all(&[0u8])?;
        }
        self.f.flush()?;
        Ok(total)
    }
}

/// Convenience used by the tests: an s32 WAV with a standard mask.
pub fn write_pcm_s32(path: &Path, rate: u32, channels: u16, pcm: &[u8]) -> Result<()> {
    let mut w = WavWriter::create(path, rate, channels, 32, false, None)?;
    w.write(pcm)?;
    w.finish()?;
    Ok(())
}

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a shipped
/// binary.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate. Test-only: a shipped build compiles the read out, and the stub
/// ignores the name, so a stray variable cannot perturb a written file.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// Write interleaved IEEE-float samples in the layout kode54's HeSuVi converter
/// accepts: a 16-byte `fmt ` chunk with format tag 3, a `fact` chunk carrying
/// the frame count, then `data`. HeSuVi's own `hrir/*.wav` files additionally
/// carry a `PEAK` chunk between `fact` and `data` (measured: `data` starts at
/// byte 176 in a shipped file); the converter accepts files without it, so this
/// writer omits `PEAK`.
///
/// This deliberately bypasses [`WavWriter`]. That writer emits
/// `WAVE_FORMAT_EXTENSIBLE` for any file with more than two channels, and
/// kode54's HeSuVi converter accepts only format tag 3 (`memcmp` at
/// `20 + fmt_size`) with a `fact` chunk immediately after `fmt ` (and
/// 32-bit floats). A multichannel extensible file is a valid WAV and the wrong
/// file here; it is rejected rather than quietly converted.
pub fn write_f32_fact(path: &Path, rate: u32, channels: u16, interleaved: &[f32]) -> Result<()> {
    if channels == 0 {
        return Err(Error::msg("WAV needs at least one channel"));
    }
    if rate == 0 {
        return Err(Error::msg("WAV needs a nonzero sample rate"));
    }
    let channels_usize = usize::from(channels);
    if !interleaved.len().is_multiple_of(channels_usize) {
        return Err(Error::msg(format!(
            "interleaved sample count {} is not a multiple of {channels} channels",
            interleaved.len()
        )));
    }
    let frames = interleaved.len() / channels_usize;
    let data_len = interleaved.len() as u64 * 4;
    let block = u32::from(channels) * 4;
    if block > u32::from(u16::MAX) {
        return Err(Error::msg(format!(
            "{channels} channels exceed the 16-bit WAV block alignment"
        )));
    }
    let byte_rate = rate
        .checked_mul(block)
        .ok_or_else(|| Error::msg("WAV byte rate overflows a 32-bit field"))?;
    let riff_size = 48u64
        .checked_add(data_len)
        .ok_or_else(|| Error::msg("WAV exceeds 4 GiB RIFF limit"))?;
    if riff_size > u32::MAX as u64 || frames as u64 > u32::MAX as u64 {
        return Err(Error::msg("WAV exceeds 4 GiB RIFF limit"));
    }
    let mut bytes = Vec::with_capacity(riff_size as usize + 8);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(riff_size as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    // SABOTAGE (env-gated, test-only): emit the extensible tag so the HeSuVi
    // container test can be shown red.
    let fmt_tag = if sabotage_flag("ABRAS_SABOTAGE_WAV_F32_FACT_TAG") {
        WAVE_FORMAT_EXTENSIBLE
    } else {
        WAVE_FORMAT_IEEE_FLOAT
    };
    bytes.extend_from_slice(&fmt_tag.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&(block as u16).to_le_bytes());
    bytes.extend_from_slice(&32u16.to_le_bytes());
    bytes.extend_from_slice(b"fact");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&(frames as u32).to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data_len as u32).to_le_bytes());
    for sample in interleaved {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// What a WAV header claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WavInfo {
    pub rate: u32,
    pub channels: u16,
    pub bits: u32,
    pub float: bool,
    /// The `dwChannelMask` claim: `None` when the file has no mask field at all
    /// (classic WAVEFORMATEX), `Some(0)` when the field is present but states no
    /// layout (zero, or a position count that disagrees with `channels`), and
    /// `Some(m)` for a declared mask with exactly one bit per channel. Never a
    /// count-based guess: only a writer may fall back to [`guess_mask`].
    pub mask: Option<u32>,
    pub data_len: u64,
    /// True when the file used the RF64/BW64 container (its real sizes came
    /// from a `ds64` chunk rather than the 32-bit RIFF fields).
    pub rf64: bool,
}

impl WavInfo {
    pub fn frames(&self) -> u64 {
        let b = (self.channels as u64) * (self.bits as u64 / 8);
        // A header claiming zero bytes per frame is corrupt, not infinite.
        self.data_len.checked_div(b).unwrap_or(0)
    }
}

/// Parse a WAV header and report where the samples start.
pub fn read_info(path: &Path) -> Result<(WavInfo, u64)> {
    read_info_file(&mut std::fs::File::open(path)?)
}

pub fn read_info_file(f: &mut std::fs::File) -> Result<(WavInfo, u64)> {
    let mut riff = [0u8; 12];
    f.read_exact(&mut riff).map_err(short)?;
    let magic = &riff[0..4];
    let rf64 = magic == RF64_MAGIC || magic == BW64_MAGIC;
    if !(magic == b"RIFF" || rf64) || &riff[8..12] != b"WAVE" {
        return Err(Error::msg("not a RIFF/RF64/WAVE file"));
    }
    let mut info = WavInfo {
        rate: 0,
        channels: 0,
        bits: 0,
        float: false,
        mask: None,
        data_len: 0,
        rf64,
    };
    // The two ds64 fields the reader trusts: RF64's 32-bit sentinels are
    // resolved from them. riffSize is skipped because the file's own length is
    // the stronger fact.
    struct Ds64 {
        data_size: u64,
        sample_count: u64,
    }
    let mut ds64: Option<Ds64> = None;
    loop {
        let mut ch = [0u8; 8];
        match f.read_exact(&mut ch) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(Error::msg("WAV has no data chunk"));
            }
            Err(e) => return Err(Error::Io(e)),
        }
        // The chunk header is 4 bytes of id followed by 4 bytes of size.
        let id = &ch[0..4];
        let size = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as u64;
        if id == b"ds64" {
            if !rf64 {
                // A ds64 outside an RF64/BW64 container names nothing; skip it
                // like any other unknown chunk.
                f.seek(SeekFrom::Current(size as i64 + (size & 1) as i64))?;
                continue;
            }
            if size < u64::from(DS64_BODY) {
                return Err(Error::msg(format!(
                    "malformed WAV ds64 chunk: {size} bytes is shorter than the \
                     {DS64_BODY}-byte body"
                )));
            }
            // The emitted chunk is 28 bytes. A cap keeps a hostile header from
            // asking for a huge allocation before its content is read; a table
            // of extra chunk sizes is not needed for a single PCM stream.
            if size > 4096 {
                return Err(Error::msg("absurd WAV ds64 chunk size"));
            }
            let mut b = vec![0u8; size as usize];
            f.read_exact(&mut b).map_err(short)?;
            if size & 1 == 1 {
                f.seek(SeekFrom::Current(1))?;
            }
            let u64_at = |off: usize| -> u64 {
                let mut v = [0u8; 8];
                v.copy_from_slice(&b[off..off + 8]);
                u64::from_le_bytes(v)
            };
            ds64 = Some(Ds64 {
                data_size: u64_at(8),
                sample_count: u64_at(16),
            });
        } else if id == b"fmt " {
            // Cap checked before the allocation, not after. A chunk header can claim any
            // 32-bit size, and `vec![0u8; size]` on the strength of it means a 44-byte
            // file can ask for 4 GiB of RAM before anything reads it and notices. The
            // largest fmt chunk that exists in the wild is 40 bytes.
            if size > 1024 {
                return Err(Error::msg("absurd WAV fmt chunk size"));
            }
            let mut b = vec![0u8; size as usize];
            f.read_exact(&mut b).map_err(short)?;
            if size & 1 == 1 {
                f.seek(SeekFrom::Current(1))?;
            }
            if b.len() < 16 {
                return Err(Error::msg("short WAV fmt chunk"));
            }
            let tag = u16::from_le_bytes([b[0], b[1]]);
            info.channels = u16::from_le_bytes([b[2], b[3]]);
            info.rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            info.bits = u16::from_le_bytes([b[14], b[15]]) as u32;
            match tag {
                WAVE_FORMAT_PCM => info.float = false,
                WAVE_FORMAT_IEEE_FLOAT => info.float = true,
                WAVE_FORMAT_EXTENSIBLE => {
                    if b.len() < 40 {
                        return Err(Error::msg("short WAVE_FORMAT_EXTENSIBLE fmt chunk"));
                    }
                    // cbSize is at 16, dwChannelMask at 20, 16-byte SubFormat GUID at 24..40.
                    let mask = u32::from_le_bytes([b[20], b[21], b[22], b[23]]);
                    // The field is present, so its statement is reported as
                    // written: zero (and a mask whose popcount disagrees with
                    // the channel count) means "no layout", not "guess one".
                    // ffmpeg's riffdec likewise ignores a mismatched WFX layout,
                    // leaving AV_CHANNEL_ORDER_UNSPEC.
                    let counted = mask == 0 || mask.count_ones() == u32::from(info.channels);
                    info.mask = Some(if counted || mask_count_sabotage() {
                        mask
                    } else {
                        0
                    });
                    let guid = &b[24..40];
                    if guid == SUBTYPE_FLOAT {
                        info.float = true;
                    } else if guid == SUBTYPE_PCM {
                        info.float = false;
                    } else {
                        return Err(Error::msg("unsupported WAVE_FORMAT_EXTENSIBLE subtype"));
                    }
                }
                other => {
                    return Err(Error::msg(format!(
                        "unsupported WAV format tag 0x{other:04x}"
                    )));
                }
            }
            // Pre-fix behavior, restored only under sabotage: a zero field was
            // dropped and re-guessed from the count, which relabels planes (a
            // silent 5.1 gains BL/BR, a decoder-order 7.1 gains BL/BR/SL/SR).
            // The shipped reader reports what the file declared.
            if read_mask_guess_sabotage() {
                if info.mask == Some(0) {
                    info.mask = None;
                }
                if info.mask.is_none() && info.channels > 2 && info.channels <= GUESS_MASK_CHANNELS
                {
                    info.mask = Some(guess_mask(info.channels));
                }
            }
        } else if id == b"data" {
            // Samples with no format in front of them are not a stream. Returned as a
            // parsed header it says 0 channels at 0 Hz and 0 bits, which every caller
            // believes until it divides.
            if info.channels == 0
                || info.rate == 0
                || info.bits == 0
                || !info.bits.is_multiple_of(8)
            {
                return Err(Error::msg(
                    "WAV data chunk before a valid byte-aligned fmt chunk",
                ));
            }
            let off = f.stream_position()?;
            let mut data_len = size;
            if rf64 {
                let Some(d) = &ds64 else {
                    return Err(Error::msg("RF64 data chunk without a preceding ds64 chunk"));
                };
                if size == u64::from(RF64_SIZE_SENTINEL) {
                    // Sentinels mean "read ds64": prefer dataSize, fall back to
                    // sampleCount * block align for a file finalized by sample
                    // count alone, then to 0 = "read to EOF" for an unfinished
                    // writer (the same convention RIFF uses for a zero size).
                    data_len = if d.data_size != 0 && d.data_size != u64::from(RF64_SIZE_SENTINEL) {
                        d.data_size
                    } else if d.sample_count != 0 {
                        let block = u64::from(info.channels) * (info.bits as u64 / 8);
                        d.sample_count.checked_mul(block).ok_or_else(|| {
                            Error::msg("WAV ds64 sample count overflows the data size")
                        })?
                    } else {
                        0
                    };
                }
            }
            info.data_len = data_len;
            return Ok((info, off));
        } else {
            f.seek(SeekFrom::Current(size as i64 + (size & 1) as i64))?;
        }
    }
}

fn short(e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::msg("file is shorter than its WAV header")
    } else {
        Error::Io(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("abras-wav-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    /// The declared sizes of an 8-channel file, read back as bytes rather than through
    /// this module's own reader: a reader that trusts the header cannot catch a header
    /// that lies, and `finish()` used to patch 36 bytes of header onto a 68-byte one.
    #[test]
    fn multichannel_wav_declares_its_real_sizes() {
        let p = tmp("8ch-sizes.wav");
        let pcm = vec![0x5au8; 1024 * 8 * 4];
        write_pcm_s32(&p, 48000, 8, &pcm).unwrap();
        let b = std::fs::read(&p).unwrap();
        let len = b.len() as u64;
        assert_eq!(len, 68 + pcm.len() as u64, "extensible header is 68 bytes");
        assert_eq!(&b[60..64], b"data", "data chunk must sit at 60");
        let riff = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as u64;
        let data = u32::from_le_bytes([b[64], b[65], b[66], b[67]]) as u64;
        assert_eq!(
            riff,
            len - 8,
            "RIFF size is the file minus its first 8 bytes"
        );
        assert_eq!(data, pcm.len() as u64, "data size is the payload");
    }

    /// Two channels with a non-default mask is extensible too, and the mask is not passed
    /// to the patch-up pass: `finish()` rebuilt the header with `mask: None`, got a 44-byte
    /// layout, and wrote the data size over the SubFormat GUID while leaving the real data
    /// size at zero. The mask must also be valid for the count: two positions, not the
    /// old `0x4` (a single FC position, which the writer now refuses for two channels).
    #[test]
    fn a_custom_mask_on_two_channels_keeps_its_guid_and_sizes() {
        let p = tmp("2ch-mask.wav");
        let pcm = vec![0x11u8; 512 * 2 * 2];
        let mut w = WavWriter::create(&p, 48000, 2, 16, false, Some(0x5)).unwrap();
        w.write(&pcm).unwrap();
        w.finish().unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[60..64], b"data", "header stayed extensible");
        assert_eq!(
            &b[44..50],
            &SUBTYPE_PCM[0..6],
            "the SubFormat GUID must survive the size patch"
        );
        let riff = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as u64;
        assert_eq!(riff, b.len() as u64 - 8);
        let data = u32::from_le_bytes([b[64], b[65], b[66], b[67]]) as u64;
        assert_eq!(data, pcm.len() as u64, "the real data size, not zero");
        let (info, off) = read_info(&p).unwrap();
        assert_eq!(info.mask, Some(0x5));
        assert_eq!(info.frames(), 512);
        assert_eq!(off as usize + pcm.len(), b.len());
    }

    /// A `data` chunk before any `fmt ` describes nothing. Returned as a valid file it
    /// becomes a stream with 0 channels and 0 Hz, and the frame count is a division that
    /// only a `checked_div` keeps out of trouble.
    #[test]
    fn data_before_fmt_is_refused_not_trusted() {
        let p = tmp("data-first.wav");
        let mut b: Vec<u8> = b"RIFF".to_vec();
        b.extend_from_slice(&36u32.to_le_bytes());
        b.extend_from_slice(b"WAVE");
        b.extend_from_slice(b"data");
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 8]);
        std::fs::write(&p, &b).unwrap();
        let e = read_info(&p).unwrap_err();
        assert!(
            e.to_string().contains("fmt"),
            "the error has to name what is missing: {e}"
        );
    }

    /// A 4 GiB `fmt ` size in a 44-byte file must be refused by looking at the number.
    /// Allocating first means a corrupt or hostile header asks for 4 GiB of RAM before
    /// anything notices the file is shorter than its own chunk.
    #[test]
    fn an_absurd_fmt_size_is_refused_before_it_is_allocated() {
        let p = tmp("huge-fmt.wav");
        let mut b: Vec<u8> = b"RIFF".to_vec();
        b.extend_from_slice(&400u32.to_le_bytes());
        b.extend_from_slice(b"WAVE");
        b.extend_from_slice(b"fmt ");
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        b.extend_from_slice(&[0u8; 16]);
        std::fs::write(&p, &b).unwrap();
        let e = read_info(&p).unwrap_err();
        assert!(e.to_string().contains("fmt"), "got: {e}");
    }

    #[test]
    fn roundtrip_8ch_s32_carries_the_7_1_mask() {
        let p = tmp("8ch.wav");
        let pcm = vec![0u8; 48000 * 8 * 4];
        write_pcm_s32(&p, 48000, 8, &pcm).unwrap();
        let (info, off) = read_info(&p).unwrap();
        assert_eq!(info.channels, 8);
        assert_eq!(info.rate, 48000);
        assert_eq!(info.bits, 32);
        assert_eq!(info.mask, Some(0x63f), "7.1 mask");
        // 12 (RIFF) + 8 + 40 (fmt with 40-byte extensible body) + 8 (data header)
        assert_eq!(off as usize, 68, "extensible header is 68 bytes");
        assert_eq!(info.frames(), 48000);
        std::fs::remove_file(&p).ok();
    }

    /// Counts whose conventional layout is ambiguous must make no claim. The
    /// pre-fix table fabricated a set for 4 (3.1), 5, 7 and 9..18 channels
    /// (4 -> FL FR FC LFE, 5 -> FL FR FC LFE BL, 7 -> FL FR FC LFE BL BR SL,
    /// 12 -> the legacy twelve), which a reader then decodes in ascending-bit
    /// order: the wrong planes.
    #[test]
    fn guess_mask_refuses_ambiguous_channel_counts() {
        for channels in [4u16, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 64] {
            assert_eq!(
                guess_mask(channels),
                0,
                "{channels} channels has no unambiguous standard WFX layout"
            );
        }
        assert_ne!(
            guess_mask(4),
            0xf,
            "4 channels can be quad, 4.0 or 3.1; it must not guess 3.1"
        );
        assert_ne!(
            guess_mask(7),
            0x23f,
            "7 channels must not claim FL FR FC LFE BL BR SL"
        );
        assert_ne!(
            guess_mask(12),
            0xfff,
            "12 channels must not claim the legacy twelve set"
        );
        assert_ne!(
            guess_mask(12),
            0x2d63f,
            "12 channels can also be 5.1.6; it must not guess 7.1.4"
        );
    }

    #[test]
    fn guess_mask_standard_defaults_are_exact() {
        for (channels, mask, what) in [
            (1u16, 0x4u32, "mono is FC"),
            (2, 0x3, "stereo"),
            (3, 0x7, "3.0"),
            (6, 0x3f, "5.1"),
            (8, 0x63f, "7.1"),
        ] {
            assert_eq!(guess_mask(channels), mask, "{channels} channels: {what}");
        }
    }

    #[test]
    fn stereo_stays_classic_44_bytes() {
        let p = tmp("st.wav");
        write_pcm_s32(&p, 44100, 2, &vec![0u8; 44100 * 2 * 4]).unwrap();
        let (info, off) = read_info(&p).unwrap();
        assert_eq!(off as usize, 44);
        assert_eq!(info.mask, None);
        assert_eq!(info.frames(), 44100);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn patched_sizes_are_right() {
        let p = tmp("sizes.wav");
        let pcm = vec![7u8; 1000];
        let mut w = WavWriter::create(&p, 48000, 2, 16, false, None).unwrap();
        w.write(&pcm).unwrap();
        w.finish().unwrap();
        let len = std::fs::metadata(&p).unwrap().len();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(len, 44 + 1000);
        assert_eq!(u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as u64, len - 8);
        assert_eq!(
            u32::from_le_bytes([b[40], b[41], b[42], b[43]]) as u64,
            1000,
            "data chunk size"
        );
        assert_eq!(&b[44..], &pcm[..]);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn rejects_non_wav() {
        let p = tmp("bad.wav");
        std::fs::write(&p, b"not a wav at all, really").unwrap();
        assert!(read_info(&p).is_err());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn f64_float_header_roundtrip() {
        let p = tmp("f64.wav");
        let h = header(48000, 8, 64, true, Some(0x63f)).unwrap();
        assert_eq!(h.len(), 80, "68-byte extensible header + 12-byte fact");
        assert_eq!(u16::from_le_bytes([h[20], h[21]]), WAVE_FORMAT_EXTENSIBLE);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&h).unwrap();
        f.write_all(&[0u8; 64]).unwrap();
        drop(f);
        let (info, _) = read_info(&p).unwrap();
        assert!(info.float);
        assert_eq!(info.bits, 64);
        assert_eq!(info.mask, Some(0x63f));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn odd_data_length_is_riff_padded() {
        let p = tmp("odd.wav");
        let mut w = WavWriter::create(&p, 48000, 1, 24, false, None).unwrap();
        w.write(&[1, 2, 3]).unwrap();
        w.finish().unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes.len(), 48);
        assert_eq!(bytes[47], 0, "pad byte must be zero");
        let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(riff_size, 40, "riff size must be file size (48) - 8");
        let data_size = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
        assert_eq!(data_size, 3, "data chunk size does not include pad byte");
        std::fs::remove_file(&p).ok();
    }

    /// An extensible file whose `dwChannelMask` is zero states "no layout", and
    /// that statement must survive the read. Re-guessing it from the count
    /// relabels planes: a 6-channel zero field became `0x3f` (5.1, BL/BR) and
    /// an 8-channel one `0x63f` (7.1, BL/BR/SL/SR), while the producer may have
    /// written 5.1(side) or the 7.1 decoder order (SL/SR in the BL/BR slots).
    /// The 8-channel 24-bit writer round trip mirrors `DecodeWavSink::begin`,
    /// whose non-ascending label orders write `Some(0)`.
    #[test]
    fn extensible_zero_mask_stays_unspecified() {
        for channels in [6u16, 8, 16] {
            let p = tmp(&format!("zero-{channels}ch.wav"));
            let h = header(48_000, channels, 24, false, Some(0)).unwrap();
            let mut f = std::fs::File::create(&p).unwrap();
            f.write_all(&h).unwrap();
            f.write_all(&vec![0u8; 24 * usize::from(channels)]).unwrap();
            drop(f);
            let (info, _) = read_info(&p).unwrap();
            assert_eq!(
                info.mask,
                Some(0),
                "{channels} channels with an explicit zero mask must stay unspecified"
            );
            std::fs::remove_file(&p).ok();
        }

        let p = tmp("sink-8ch-zero.wav");
        let mut w = WavWriter::create(&p, 48_000, 8, 24, false, Some(0)).unwrap();
        w.write(&vec![0u8; 24 * 8 * 4]).unwrap();
        w.finish().unwrap();
        let (info, _) = read_info(&p).unwrap();
        assert_eq!(info.channels, 8);
        assert_eq!(info.mask, Some(0), "the sink's zero mask must round-trip");
        std::fs::remove_file(&p).ok();
    }

    /// A 2-channel file can still carry an extensible header whose mask is
    /// explicitly zero: the producer refused to claim a stereo order (e.g. a
    /// reversed R/L stream). `None` would mean "no field" and the writer's count
    /// guess would then invent `0x3`; `Some(0)` writes the zero field and reads
    /// back as a present, unspecified mask.
    #[test]
    fn explicit_zero_mask_on_stereo_round_trips() {
        let p = tmp("2ch-zero.wav");
        let mut w = WavWriter::create(&p, 48_000, 2, 24, false, Some(0)).unwrap();
        w.write(&[0u8; 24 * 2 * 4]).unwrap();
        w.finish().unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(
            &b[60..64],
            b"data",
            "an explicit zero mask uses the extensible header"
        );
        assert_eq!(
            u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            0,
            "the raw dwChannelMask field is zero"
        );
        let (info, _) = read_info(&p).unwrap();
        assert_eq!(info.mask, Some(0), "a present zero mask is not 'no field'");
        std::fs::remove_file(&p).ok();
    }

    /// `dwChannelMask` carries exactly one bit per channel; a count mismatch
    /// describes nothing (ffmpeg's riffdec ignores such a layout the same way).
    /// The reader reports the field as present-but-unspecified, and the writer
    /// refuses to produce one.
    #[test]
    fn mask_popcount_must_match_the_channel_count() {
        // A corrupted or foreign header: six channels declaring two positions.
        let p = tmp("mask-count-read.wav");
        let mut h = header(48_000, 6, 24, false, Some(0x3f)).unwrap();
        h[40..44].copy_from_slice(&3u32.to_le_bytes());
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&h).unwrap();
        f.write_all(&[0u8; 24 * 6]).unwrap();
        drop(f);
        let (info, _) = read_info(&p).unwrap();
        assert_eq!(
            info.mask,
            Some(0),
            "a mask whose popcount disagrees with the channel count is unspecified"
        );
        std::fs::remove_file(&p).ok();

        let p = tmp("mask-count-write.wav");
        let Err(e) = WavWriter::create(&p, 48_000, 6, 24, false, Some(0x3)) else {
            panic!("a mask with the wrong popcount must be refused");
        };
        assert!(
            e.to_string().contains("mask"),
            "the error names the field: {e}"
        );
        assert!(!p.exists(), "a refused header must not create a file");
        assert!(
            header(48_000, 6, 24, false, Some(0x3)).is_err(),
            "the raw header builder refuses it too"
        );
    }

    /// The `WavInfo::mask` contract, pinned: `None` means the file carries no
    /// mask field (classic WAVEFORMATEX, which this writer emits for 1–2
    /// channels with no explicit mask), `Some(0)` means the field is present
    /// and states no layout, and `Some(m)` is a declared mask with one bit per
    /// channel.
    #[test]
    fn wavinfo_mask_distinguishes_absent_from_unspecified() {
        let p = tmp("contract-absent.wav");
        let mut w = WavWriter::create(&p, 44_100, 2, 16, false, None).unwrap();
        w.write(&[0u8; 8]).unwrap();
        w.finish().unwrap();
        assert_eq!(
            std::fs::metadata(&p).unwrap().len(),
            52,
            "classic 44-byte header plus 8 data bytes"
        );
        assert_eq!(read_info(&p).unwrap().0.mask, None, "no field -> None");
        std::fs::remove_file(&p).ok();

        let p = tmp("contract-unspecified.wav");
        let mut w = WavWriter::create(&p, 48_000, 8, 24, false, Some(0)).unwrap();
        w.write(&[0u8; 24 * 8]).unwrap();
        w.finish().unwrap();
        assert_eq!(
            read_info(&p).unwrap().0.mask,
            Some(0),
            "zero field -> Some(0)"
        );
        std::fs::remove_file(&p).ok();

        let p = tmp("contract-declared.wav");
        let mut w = WavWriter::create(&p, 48_000, 8, 24, false, Some(0x63f)).unwrap();
        w.write(&[0u8; 24 * 8]).unwrap();
        w.finish().unwrap();
        assert_eq!(
            read_info(&p).unwrap().0.mask,
            Some(0x63f),
            "declared mask -> Some(m)"
        );
        std::fs::remove_file(&p).ok();
    }

    /// A `Result` constructor must refuse invalid caller input: the header
    /// builder used to `assert!` on the bit width (a panic through `create`),
    /// silently truncate `nBlockAlign`/`wBitsPerSample` to 16 bits, and saturate
    /// the byte rate. Each case below returned `Ok` and wrote a malformed file.
    #[test]
    fn invalid_inputs_are_refused_by_both_writers() {
        let p = tmp("invalid.wav");
        let cases: &[(&str, u32, u16, u32, Option<u32>)] = &[
            ("zero bits", 48_000, 2, 0, None),
            ("non-byte bits", 48_000, 2, 7, None),
            ("zero channels", 48_000, 0, 16, None),
            ("zero rate", 0, 2, 16, None),
            ("bits beyond wBitsPerSample", 48_000, 2, 65_536, None),
            (
                "block alignment overflow",
                48_000,
                65_535,
                64,
                Some(0x3FFFF),
            ),
            ("byte rate overflow", u32::MAX, 2, 16, None),
        ];
        for &(what, rate, channels, bits, mask) in cases {
            assert!(
                WavWriter::create(&p, rate, channels, bits, false, mask).is_err(),
                "{what}: WavWriter::create must return an error"
            );
            assert!(
                !p.exists(),
                "{what}: a refused header must not create a file"
            );
        }
        // The float writer validates the same rate field on its own path.
        assert!(
            write_f32_fact(&p, 0, 2, &[0.0, 0.0]).is_err(),
            "a zero-rate float WAV must be refused"
        );
        std::fs::remove_file(&p).ok();
    }

    /// The guess table has 18 speaker positions. A 64-channel file cannot carry
    /// a valid `dwChannelMask` (the field has 32 bits, the spec requires one bit
    /// per channel and the table stops at 18), so the writer emits zero,
    /// "unspecified" — and the reader reports that zero field as `Some(0)`
    /// (present, unspecified), never as a fabricated mask.
    #[test]
    fn more_channels_than_the_guess_table_get_an_unspecified_mask() {
        let p = tmp("64ch.wav");
        write_pcm_s32(&p, 48_000, 64, &vec![0u8; 64 * 4 * 4]).unwrap();
        let b = std::fs::read(&p).unwrap();
        let mask = u32::from_le_bytes([b[40], b[41], b[42], b[43]]);
        assert_eq!(mask, 0, "an 18-bit mask on a 64-channel file is malformed");
        let (info, _) = read_info(&p).unwrap();
        assert_eq!(info.channels, 64);
        assert_eq!(
            info.mask,
            Some(0),
            "the zero field reads back as present and unspecified"
        );
        std::fs::remove_file(&p).ok();
    }

    /// Non-PCM WAVE requires a `fact` chunk carrying the frame count. The
    /// streaming float header omitted it — the same non-conformance that makes
    /// kode54's HeSuVi converter reject a float file without one — and `finish`
    /// must patch the real frame count, not leave the placeholder zero.
    #[test]
    fn float_headers_carry_a_patched_fact_chunk() {
        let p = tmp("f32-fact.wav");
        let frames = 3u32;
        let mut w = WavWriter::create(&p, 48_000, 2, 32, true, None).unwrap();
        w.write(&vec![0u8; frames as usize * 2 * 4]).unwrap();
        w.finish().unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(
            b.len(),
            56 + frames as usize * 8,
            "44-byte classic header + 12-byte fact"
        );
        assert_eq!(&b[36..40], b"fact", "fact must follow fmt");
        assert_eq!(u32::from_le_bytes([b[40], b[41], b[42], b[43]]), 4);
        assert_eq!(
            u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
            frames,
            "dwSampleLength is the frame count, not the byte count"
        );
        assert_eq!(&b[48..52], b"data");
        assert_eq!(u32::from_le_bytes([b[52], b[53], b[54], b[55]]), frames * 8);
        let (info, off) = read_info(&p).unwrap();
        assert!(info.float);
        assert_eq!(off, 56);
        assert_eq!(info.frames(), u64::from(frames));

        // Extensible float: the fact chunk follows the 40-byte fmt body, so the
        // header is 80 bytes and the frame count is patched at hdr_len - 12.
        let q = tmp("f32-fact-6ch.wav");
        let mut w = WavWriter::create(&q, 48_000, 6, 32, true, None).unwrap();
        w.write(&[0u8; 2 * 6 * 4]).unwrap();
        w.finish().unwrap();
        let b = std::fs::read(&q).unwrap();
        assert_eq!(b.len(), 80 + 2 * 6 * 4);
        assert_eq!(&b[60..64], b"fact");
        assert_eq!(u32::from_le_bytes([b[64], b[65], b[66], b[67]]), 4);
        assert_eq!(u32::from_le_bytes([b[68], b[69], b[70], b[71]]), 2);
        assert_eq!(&b[72..76], b"data");
        std::fs::remove_file(&p).ok();
        std::fs::remove_file(&q).ok();
    }

    /// Sabotage switches are affirmative-only: a gate or profiling matrix that
    /// exports every flag as `0`, `false`, or empty must not perturb the writer.
    #[test]
    fn sabotage_switches_require_an_explicit_affirmative() {
        for on in [Some("1"), Some("true")] {
            assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
        }
        // Exercise the environment path under a name no production switch uses.
        let name = "ABRAS_SABOTAGE_TEST_WAV_SEMANTICS";
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::remove_var(name) };
        assert!(!sabotage_flag(name), "unset must be disabled");
        for off in ["0", "false", ""] {
            // SAFETY: single-threaded test setup, no concurrent env access.
            unsafe { std::env::set_var(name, off) };
            assert!(!sabotage_flag(name), "{off:?} must be disabled");
        }
        for on in ["1", "true"] {
            // SAFETY: single-threaded test setup, no concurrent env access.
            unsafe { std::env::set_var(name, on) };
            assert!(sabotage_flag(name), "{on:?} must be enabled");
        }
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::remove_var(name) };
        assert!(!sabotage_flag(name), "removed must be disabled");
    }

    /// RF64 (EBU 3306): sentinels in both 32-bit size fields, the real sizes in
    /// `ds64`, and a payload that reads back sample-exact. BW64 is the same
    /// structure under its ITU-R BS.2088 name.
    #[test]
    fn rf64_round_trip_is_sample_exact_and_patches_ds64() {
        let p = tmp("rf64.wav");
        let channels = 64u16;
        let frames = 5usize;
        let pcm: Vec<u8> = (0..frames * channels as usize)
            .flat_map(|i| ((i as f32) * 1.25).to_le_bytes())
            .collect();
        let mut w = WavWriter::create_rf64(&p, 48_000, channels, 32, true, None).unwrap();
        w.write(&pcm).unwrap();
        let total = w.finish().unwrap();
        assert_eq!(total, pcm.len() as u64);

        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[0..4], b"RF64", "RF64 magic");
        assert_eq!(
            u32::from_le_bytes(b[4..8].try_into().unwrap()),
            u32::MAX,
            "the 32-bit riff size field is the sentinel"
        );
        assert_eq!(&b[8..12], b"WAVE");
        assert_eq!(&b[12..16], b"ds64");
        assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), 28);
        assert_eq!(
            u64::from_le_bytes(b[20..28].try_into().unwrap()),
            b.len() as u64 - 8,
            "ds64 riffSize is the file minus its first 8 bytes"
        );
        assert_eq!(
            u64::from_le_bytes(b[28..36].try_into().unwrap()),
            pcm.len() as u64,
            "ds64 dataSize is the payload"
        );
        assert_eq!(
            u64::from_le_bytes(b[36..44].try_into().unwrap()),
            frames as u64,
            "ds64 sampleCount is in frames"
        );
        assert_eq!(
            u32::from_le_bytes(b[44..48].try_into().unwrap()),
            0,
            "no ds64 size table"
        );

        let (info, off) = read_info(&p).unwrap();
        assert!(info.rf64, "the reader must report the RF64 container");
        assert!(info.float);
        assert_eq!(info.channels, channels);
        assert_eq!(info.rate, 48_000);
        assert_eq!(info.bits, 32);
        assert_eq!(info.data_len, pcm.len() as u64);
        assert_eq!(info.frames(), frames as u64);
        assert_eq!(
            u32::from_le_bytes(b[off as usize - 4..off as usize].try_into().unwrap()),
            u32::MAX,
            "the data chunk keeps the sentinel"
        );
        let mut f = std::fs::File::open(&p).unwrap();
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut got = vec![0u8; pcm.len()];
        f.read_exact(&mut got).unwrap();
        assert_eq!(got, pcm, "the RF64 payload must be sample-exact");

        // BW64 names the identical structure; detection is by magic only.
        let mut bw = b.clone();
        bw[0..4].copy_from_slice(BW64_MAGIC);
        std::fs::write(&p, &bw).unwrap();
        let (info, off) = read_info(&p).unwrap();
        assert!(info.rf64);
        assert_eq!(info.data_len, pcm.len() as u64);
        assert_eq!(
            off as usize, 116,
            "68-byte extensible header + 36-byte ds64 + 12-byte fact"
        );
        std::fs::remove_file(&p).ok();
    }

    /// A malformed or absent `ds64` is a typed refusal, never a best-effort
    /// parse: the 0xFFFFFFFF data sentinel has no size without it.
    #[test]
    fn malformed_or_missing_rf64_ds64_is_refused() {
        let p = tmp("rf64-short-ds64.wav");
        let mut b = Vec::new();
        b.extend_from_slice(RF64_MAGIC);
        b.extend_from_slice(&RF64_SIZE_SENTINEL.to_le_bytes());
        b.extend_from_slice(b"WAVE");
        b.extend_from_slice(b"ds64");
        b.extend_from_slice(&20u32.to_le_bytes()); // shorter than the 28-byte body
        b.extend_from_slice(&[0u8; 20]);
        std::fs::write(&p, &b).unwrap();
        let e = read_info(&p).unwrap_err();
        assert!(
            e.to_string().contains("ds64"),
            "the refusal must name ds64: {e}"
        );

        // An RF64 file whose data chunk has no ds64 in front of it describes
        // nothing: reading the sentinel as a real size would claim 4 GiB.
        let q = tmp("rf64-no-ds64.wav");
        let mut w = WavWriter::create(&q, 48_000, 2, 32, true, None).unwrap();
        w.write(&[0u8; 8]).unwrap();
        w.finish().unwrap();
        let mut bytes = std::fs::read(&q).unwrap();
        bytes[0..4].copy_from_slice(RF64_MAGIC);
        bytes[4..8].copy_from_slice(&RF64_SIZE_SENTINEL.to_le_bytes());
        bytes[52..56].copy_from_slice(&RF64_SIZE_SENTINEL.to_le_bytes());
        std::fs::write(&q, &bytes).unwrap();
        let e = read_info(&q).unwrap_err();
        assert!(
            e.to_string().contains("ds64"),
            "the refusal must name the missing ds64: {e}"
        );
        std::fs::remove_file(&p).ok();
        std::fs::remove_file(&q).ok();
    }

    /// The pre-fix writer refused every RIFF payload past 4 GiB. RF64 has to
    /// accept it (`ds64` is 64-bit); the payload is simulated because writing
    /// 4 GiB in a unit test would be absurd, but `finish` reads the same field
    /// the streaming writes update. The RIFF writer keeps its old refusal.
    #[test]
    fn rf64_writer_accepts_a_projected_payload_past_four_gib() {
        let p = tmp("rf64-past-4gib.wav");
        let mut w = WavWriter::create_rf64(&p, 48_000, 64, 32, true, None).unwrap();
        w.data_len = u32::MAX as u64 + 8;
        assert_eq!(w.finish().unwrap(), u32::MAX as u64 + 8);
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[0..4], b"RF64");
        assert_eq!(
            u64::from_le_bytes(b[28..36].try_into().unwrap()),
            u32::MAX as u64 + 8,
            "ds64 dataSize must carry the projected size past 4 GiB"
        );
        assert_eq!(
            u64::from_le_bytes(b[36..44].try_into().unwrap()),
            (u32::MAX as u64 + 8) / (64 * 4),
            "frame count"
        );
        std::fs::remove_file(&p).ok();

        let q = tmp("riff-past-4gib.wav");
        let mut r = WavWriter::create(&q, 48_000, 2, 16, false, None).unwrap();
        r.data_len = u32::MAX as u64;
        let e = r.finish().unwrap_err();
        assert!(
            e.to_string().contains("4 GiB"),
            "the RIFF writer keeps its 4 GiB refusal: {e}"
        );
        std::fs::remove_file(&q).ok();
    }
}
