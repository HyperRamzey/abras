//! WAV decoding for the ISO 3382 harness.
//!
//! The header parser is the workspace's own `abras_core::wav::read_info_file`
//! (it already understands RIFF, `WAVE_FORMAT_EXTENSIBLE`, and the channel
//! mask); this module only adds the sample decoder the verifier did not need.
//! Supported encodings: unsigned 8-bit PCM, signed 16/24/32-bit PCM, and
//! IEEE-754 float 32/64. Everything else is rejected by name rather than
//! silently misread.

use crate::metrics::Rir;
use abras_core::wav::{WavInfo, read_info_file};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

type Result<T> = std::result::Result<T, String>;

/// Refuse to allocate a sample buffer larger than this from an untrusted
/// header. A claimed 2 GiB data chunk is a corrupt file, not a long RIR.
const MAX_DATA_BYTES: u64 = 2 << 30;

/// Read a WAV file as de-interleaved f64 channels.
pub fn read_wav(path: &Path) -> Result<Rir> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("{}: cannot open: {e}", path.display()))?;
    let (info, offset) = read_info_file(&mut file)
        .map_err(|e| format!("{}: bad WAV header: {e}", path.display()))?;
    let bytes = read_data(&mut file, &info, offset, path)?;
    let samples =
        decode(&bytes, info.bits, info.float).map_err(|e| format!("{}: {e}", path.display()))?;
    deinterleave(samples, info.channels as usize)
        .map(|channels| Rir {
            sample_rate: info.rate,
            channels,
        })
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn read_data(
    file: &mut std::fs::File,
    info: &WavInfo,
    offset: u64,
    path: &Path,
) -> Result<Vec<u8>> {
    if info.data_len > MAX_DATA_BYTES {
        return Err(format!(
            "{}: data chunk claims {} bytes, above the {} byte cap",
            path.display(),
            info.data_len,
            MAX_DATA_BYTES
        ));
    }
    let len = usize::try_from(info.data_len)
        .map_err(|_| format!("{}: data chunk does not fit in memory", path.display()))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("{}: seek failed: {e}", path.display()))?;
    let mut bytes = vec![0u8; len];
    file.read_exact(&mut bytes)
        .map_err(|e| format!("{}: truncated sample data: {e}", path.display()))?;
    Ok(bytes)
}

/// Test-only switch that disables the partial-sample and partial-frame guards
/// so their tests can be shown to discriminate. Only the explicit values
/// `1`/`true` enable it.
#[cfg(test)]
fn partial_sample_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_WAV_PARTIAL").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn partial_sample_sabotage() -> bool {
    false
}

/// Decode raw sample bytes to f64 in [-1, 1) for integer PCM (0 dBFS = 1.0).
fn decode(bytes: &[u8], bits: u32, float: bool) -> Result<Vec<f64>> {
    let width = match (float, bits) {
        (false, 8) => 1,
        (false, 16) => 2,
        (false, 24) => 3,
        (false, 32) | (true, 32) => 4,
        (true, 64) => 8,
        (float, bits) => {
            return Err(format!(
                "unsupported sample encoding: {}{bits}-bit",
                if float { "float " } else { "PCM " }
            ));
        }
    };
    // A trailing partial sample is a corrupt payload; `as_chunks` drops it and
    // the analysis would run on silently truncated data.
    if !bytes.len().is_multiple_of(width) && !partial_sample_sabotage() {
        return Err(format!(
            "sample data is {} bytes, not a multiple of the {width}-byte sample size",
            bytes.len()
        ));
    }
    match (float, bits) {
        (false, 8) => Ok(bytes.iter().map(|b| (*b as f64 - 128.0) / 128.0).collect()),
        (false, 16) => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c) as f64 / 32768.0)
            .collect()),
        (false, 24) => Ok(bytes
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                let v = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8; // sign-extend
                v as f64 / 8_388_608.0
            })
            .collect()),
        (false, 32) => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f64 / 2_147_483_648.0)
            .collect()),
        (true, 32) => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c) as f64)
            .collect()),
        (true, 64) => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()),
        _ => unreachable!("sample width was validated above"),
    }
}

fn deinterleave(samples: Vec<f64>, channels: usize) -> Result<Vec<Vec<f64>>> {
    if channels == 0 {
        return Err("zero channels".into());
    }
    // A data chunk that is a whole number of samples but not of frames is
    // corrupt; `chunks_exact` would silently drop the trailing samples and the
    // analysis would run on a shortened response.
    if !samples.len().is_multiple_of(channels) && !partial_sample_sabotage() {
        return Err(format!(
            "{} samples do not form whole {channels}-channel frames",
            samples.len()
        ));
    }
    let frames = samples.len() / channels;
    if frames == 0 {
        return Err("no complete audio frames".into());
    }
    let mut out: Vec<Vec<f64>> = (0..channels).map(|_| Vec::with_capacity(frames)).collect();
    for frame in samples.chunks_exact(channels) {
        for (dst, s) in out.iter_mut().zip(frame.iter()) {
            dst.push(*s);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{TempDir, write_wav_f32, write_wav_i16, write_wav_i24};

    #[test]
    fn float32_round_trips_exactly() {
        let dir = TempDir::new("wav-f32");
        let path = dir.path().join("stereo.wav");
        let left: Vec<f64> = (0..64).map(|i| i as f64 / 64.0 - 0.5).collect();
        let right: Vec<f64> = left.iter().map(|v| -v).collect();
        write_wav_f32(&path, 48_000, &[left.clone(), right.clone()]);
        let rir = read_wav(&path).expect("read float32 WAV");
        assert_eq!(rir.sample_rate, 48_000);
        assert_eq!(rir.channels.len(), 2);
        assert_eq!(rir.frames(), 64);
        // f32 can represent these dyadic values exactly.
        assert_eq!(rir.channels[0], left);
        assert_eq!(rir.channels[1], right);
    }

    #[test]
    fn int16_and_int24_normalize_by_the_full_scale_power_of_two() {
        let dir = TempDir::new("wav-int");
        let p16 = dir.path().join("mono16.wav");
        write_wav_i16(&p16, 44_100, &[vec![0.5, -0.5, 0.0, 32_767.0 / 32_768.0]]);
        let rir = read_wav(&p16).expect("read PCM16");
        assert_eq!(rir.sample_rate, 44_100);
        assert!((rir.channels[0][0] - 0.5).abs() < 1e-15);
        assert!((rir.channels[0][1] + 0.5).abs() < 1e-15);
        assert_eq!(rir.channels[0][2], 0.0);

        let p24 = dir.path().join("mono24.wav");
        write_wav_i24(&p24, 48_000, &[vec![0.5, -0.25, 8_388_607.0 / 8_388_608.0]]);
        let rir = read_wav(&p24).expect("read PCM24");
        assert!(
            (rir.channels[0][0] - 0.5).abs() < 1e-15,
            "{:?}",
            rir.channels[0]
        );
        assert!((rir.channels[0][1] + 0.25).abs() < 1e-15);
        // Negative values must be sign-extended, not read as large positives.
        assert!(rir.channels[0][1] < 0.0);
    }

    #[test]
    fn decoding_rejects_unknown_encodings() {
        assert!(decode(&[0u8; 8], 64, false).is_err());
        assert!(decode(&[0u8; 8], 12, true).is_err());
    }

    /// A trailing partial sample is corrupt data, not something to drop:
    /// `as_chunks` would silently discard the remainder and the analysis would
    /// run on a truncated response.
    /// Sabotage leg: `ABRAS_SABOTAGE_WAV_PARTIAL=1` disables the guard, the odd
    /// payloads decode to `Ok`, and the `is_err` assertions fail.
    #[test]
    fn partial_sample_bytes_are_rejected() {
        assert!(decode(&[0u8; 5], 16, false).is_err());
        assert!(decode(&[0u8; 7], 24, false).is_err());
        assert!(decode(&[0u8; 9], 64, true).is_err());
        // Whole samples still decode.
        assert!(decode(&[0u8; 6], 16, false).is_ok());
    }

    /// A block that is a whole number of samples but not of frames is corrupt:
    /// `chunks_exact` would silently drop the remainder. Six samples over four
    /// channels is one frame plus two dropped samples.
    /// Sabotage: `ABRAS_SABOTAGE_WAV_PARTIAL=1` disables the guard, deinterleave
    /// returns one frame, and the `is_err` assertion fails.
    #[test]
    fn partial_frames_are_rejected() {
        assert!(deinterleave(vec![0.0; 6], 4).is_err());
        // Whole frames still deinterleave.
        let ok = deinterleave(vec![1.0; 8], 4).expect("two whole 4-channel frames");
        assert_eq!(ok.len(), 4);
        assert_eq!(ok[0].len(), 2);
    }
}
