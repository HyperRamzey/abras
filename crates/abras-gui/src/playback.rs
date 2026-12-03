//! GUI-driven playback through the `abras-pipewire` daemon.
//!
//! The GUI never opens an audio device. [`Playback`] decodes a FLAC or WAV
//! track in-process (Symphonia, pure Rust, content-probed) and streams
//! interleaved stereo f32 frames to the daemon's binary PCM data plane: a
//! Unix stream socket next to the control socket (see [`pcm_socket_path`]).
//! The daemon pulls its bounded feed on the target sink's clock, renders the
//! frames through the same renderer and A/B path as any other client, and
//! counts a short pull as silence. Play/pause/stop/seek therefore live on this
//! side; the daemon needs no transport command beyond the stream itself.
//!
//! # Wire format (version 1)
//!
//! The control socket stays newline JSON. The PCM socket speaks:
//!
//! ```text
//! client -> daemon  {"v":1,"cmd":"pcm_open","rate":48000,"channels":2,"format":"f32le"}\n
//! daemon -> client  {"v":1,"ok":true,"pcm":{"rate":48000,...}}\n
//! then binary frames, each a 28-byte little-endian header and its payload:
//!
//! offset size field
//! 0      4    magic "ABR1"
//! 4      1    kind: 0 = audio, 1 = flush (pause/seek)
//! 5      1    flags, 0
//! 6      2    reserved, 0
//! 8      4    sample_rate
//! 12     4    frame_count (0 for flush)
//! 16     4    payload_bytes = frame_count * 2 * 4
//! 20     8    position: timeline frame of the first sample, or a flush base
//! 28     …    interleaved f32le samples (L, R, L, R, …)
//! ```
//!
//! The daemon owns the authoritative copy of these shapes
//! (`crates/abras-pipewire/src/ipc.rs`); this module cannot depend on it (that
//! crate links libpipewire), so the constants are duplicated and both sides
//! pin the same 28-byte sequence in tests.
//!
//! # Pacing and buffering
//!
//! The sender thread decodes at most [`PCM_CHUNK_FRAMES`] per write and never
//! buffers more than one chunk itself: when the daemon's queue is full the
//! kernel socket fills, `write` returns `WouldBlock`, and the thread waits
//! (still servicing commands) instead of growing memory. The daemon's feed is
//! 8192 frames (about 170 ms at 48 kHz) plus the kernel socket buffer and the
//! daemon's own output ring; pause and seek send a flush frame, which drops
//! everything the daemon has queued and re-bases the timeline.
//!
//! The daemon also closes a version-1 PCM session that delivers no complete
//! frame for 10 s (`PCM_STREAM_IDLE_TIMEOUT` in `abras-pipewire/src/ipc.rs`);
//! a session left open but idle (paused, stopped, or opened before the first
//! Play) would otherwise be reaped and the next Play would write into a closed
//! socket. Version 1 has no keepalive frame kind, so while the sender has
//! nothing else to send it repeats a flush at the position already flushed
//! every `PCM_KEEPALIVE_INTERVAL`: the daemon drops an empty queue and re-bases
//! the timeline at the same point, so the keepalive is inaudible.
//!
//! # Preview level path
//!
//! The sender delivers the decoded track **uncolored**: no gain trim and no
//! limiter are applied before the socket. The daemon owns the single
//! processing point — spatial render, dry B, optional limiter and match gain —
//! so A/B's dry side hears the track itself and a ceiling applied before HRTF
//! convolution cannot be re-exceeded by it.
//!
//! A [`PreviewChain`] still runs on a *copy* of each chunk, purely so the
//! limiter's per-block readings exist for the TruePeak display; those readings
//! describe the level a file render of the same configuration would carry, not
//! the samples on the wire. Publishing is gated on a display watching (one
//! relaxed atomic load per chunk), but the chain itself always advances so a
//! display opened mid-track reads a continuous stream. The control plane
//! carries the live changes: `set_output_gain_db` trims the programme after
//! the limiter on the next block, `list_sources`/`set_room`/`set_head` rebuild
//! the chain under the daemon's render mutex while the PCM session keeps
//! playing, and `set_renderer` is typed — it accepts the active renderer and
//! refuses any other by name. The limiter stays startup-fixed: it is a
//! mastering decision, not a monitoring trim.
//!
//! # A/B
//!
//! [`toggle_ab`] flips the daemon's existing `set_ab_side` (A = binaural
//! render, B = dry, delayed, level-matched bypass) and [`set_match_gain_db`]
//! validates and applies the manual trim. The automatic `LUFS(A) - LUFS(B)`
//! match is measured and refreshed by the daemon every 25 blocks (~0.533 s);
//! nothing is estimated here.
//!
//! # Integration (for `abras-gui/src/main.rs`)
//!
//! ```ignore
//! mod playback;
//!
//! // Resolve the control socket first (`ipc::resolve_socket_path`), then:
//! let pcm = playback::pcm_socket_path(&control_path);
//! let rate = client.state().map_or(48_000, |state| state.sample_rate);
//! let player = playback::Playback::open(&track, &pcm, rate, &settings.render_cfg())?;
//! player.play();
//! player.pause();
//! player.seek(12.5);              // seconds
//! let side = playback::toggle_ab(&client);
//! playback::set_match_gain_db(&client, -1.5)?;
//! // Each GUI frame: player.state(), player.position_seconds(), player.error().
//! ```

// On Windows the whole PCM transport is compiled out (`cfg(unix)`): its
// constants, error paths and sender commands then have no caller, and the
// state-machine test is Unix-gated. The allowance is scoped to exactly those
// Windows builds; Linux compiles every item and gets no allowance at all.
#![cfg_attr(not(unix), allow(dead_code))]

use crate::ipc::{AbSide, Client};
use abras_core::meter::{LimiterDisplay, Meters};
use abras_core::pipeline::PreviewChain;
use abras_core::stages::RenderCfg;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{Decoder, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Wire version of the PCM data plane; the daemon refuses any other by name.
pub const PCM_PROTOCOL_VERSION: u64 = 1;

/// Sample format carried by every PCM payload in version 1.
pub const PCM_FORMAT_F32LE: &str = "f32le";

/// Channels per PCM frame in version 1 (interleaved L, R).
pub const PCM_CHANNELS: u16 = 2;

/// Magic that starts every binary frame.
pub const PCM_MAGIC: [u8; 4] = *b"ABR1";

/// Bytes in one binary frame header.
pub const PCM_HEADER_BYTES: usize = 28;

/// Uncompressed frames decoded and sent per chunk.
pub const PCM_CHUNK_FRAMES: usize = 1024;

/// Largest audio payload one frame may carry, as advertised by the daemon.
pub const PCM_MAX_PAYLOAD_BYTES: usize = 64 * 1024;

/// `ABRAS_SABOTAGE_GUI_PLAYBACK_PAUSE=1`: pause does not flush the daemon's
/// queue, so the state-machine test's pause invariant goes red. The read is
/// test-only (the exercising test is this module's `#[cfg(test)]` state
/// machine, which `tests/playback.rs` also runs with `cfg(test)` active), it
/// happens once per process, and only an explicit `1`/`true` enables it.
fn pause_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_GUI_PLAYBACK_PAUSE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_GUI_PLAYBACK_SEEK=1`: seek neither repositions the decoder
/// nor flushes the daemon, so the seek invariant goes red. Test-only (this
/// module's `#[cfg(test)]` state machine), read once per process, and only an
/// explicit `1`/`true` enables it.
fn seek_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_GUI_PLAYBACK_SEEK")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_GUI_PLAYBACK_RATE_CHECK=1`: accept a track whose rate is not
/// the daemon's, so the rate-mismatch test goes red. Test-only (this module's
/// `#[cfg(test)]` tests), read once per process, and only an explicit
/// `1`/`true` enables it.
fn rate_check_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_GUI_PLAYBACK_RATE_CHECK")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_GUI_PLAYBACK_TELEMETRY=1`: the sender enables and publishes
/// limiter telemetry even when no display is watching, so the
/// unmetered-preview invariant test goes red. Test-only (this module's
/// `#[cfg(test)]` tests), read once per process, and only an explicit
/// `1`/`true` enables it.
fn telemetry_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_GUI_PLAYBACK_TELEMETRY")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_GUI_PLAYBACK_PREGAIN=1`: restores the old behaviour of
/// writing the preview chain's output back into the chunk sent to the daemon,
/// so the uncolored-PCM invariant test goes red. Test-only, read once per
/// process, and only an explicit `1`/`true` enables it.
fn pregain_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_GUI_PLAYBACK_PREGAIN")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_GUI_PLAYBACK_KEEPALIVE=1`: stop sending the idle/paused
/// keepalive flush, so the daemon's 10 s PCM stream idle window reaps the
/// session and the paused-session test goes red. Test-only, read once per
/// process, and only an explicit `1`/`true` enables it.
fn keepalive_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_GUI_PLAYBACK_KEEPALIVE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Why a track or session could not be opened, or why it stopped.
#[derive(Debug, thiserror::Error)]
pub enum PlaybackError {
    #[error("cannot read `{path}`: {detail}")]
    Io { path: PathBuf, detail: String },
    #[error("cannot decode `{path}`: {detail}")]
    Decode { path: PathBuf, detail: String },
    #[error("unsupported track: {0}")]
    Unsupported(String),
    #[error(
        "track is {file} Hz but the daemon renders at {daemon} Hz; resampling is not implemented"
    )]
    RateMismatch { file: u32, daemon: u32 },
    #[error("daemon refused the PCM session: {0}")]
    Refused(String),
    #[error("PCM transport: {0}")]
    Transport(String),
    #[error("PCM socket `{path}`: {detail}")]
    Socket { path: PathBuf, detail: String },
    #[error("playback thread failed to start: {0}")]
    Thread(String),
}

/// Transport state, as reported to the UI.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackState {
    /// Opened; no audio sent yet.
    Idle = 0,
    Playing = 1,
    Paused = 2,
    /// Stopped and rewound to the start.
    Stopped = 3,
    /// The decoder reached the end of the track.
    Ended = 4,
    Failed = 5,
}

impl PlaybackState {
    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Idle,
            1 => Self::Playing,
            2 => Self::Paused,
            3 => Self::Stopped,
            4 => Self::Ended,
            _ => Self::Failed,
        }
    }
}

/// What the decoder learned from the track headers.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackInfo {
    pub sample_rate: u32,
    pub channels: usize,
    pub total_frames: Option<u64>,
    pub duration_seconds: Option<f64>,
}

/// The daemon's PCM socket, derived from the control socket path with the same
/// rule both sides use (`abras-pipewire/src/ipc.rs`): `.sock` becomes
/// `.pcm.sock`, otherwise `.pcm` is appended. The derivation runs on the
/// path's own bytes, not through `to_string_lossy`: `ipc::resolve_socket_path`
/// accepts a non-Unicode `--socket`/`ABRAS_DAEMON_SOCKET` path, and a lossy
/// round-trip would name a sibling the daemon never bound.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_PCM_PATH_LOSSY=1`
/// restores the old lossy derivation; the byte-preserving test goes red.
pub fn pcm_socket_path(control: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_PCM_PATH_LOSSY") {
            return pcm_socket_path_lossy(control);
        }
        let name = control
            .file_name()
            .map(|name| name.as_bytes())
            .unwrap_or(crate::ipc::DEFAULT_SOCKET_FILE.as_bytes());
        let mut bytes = name.to_vec();
        match bytes.strip_suffix(b".sock".as_slice()) {
            Some(stem) => {
                let mut replaced = stem.to_vec();
                replaced.extend_from_slice(b".pcm.sock");
                bytes = replaced;
            }
            None => bytes.extend_from_slice(b".pcm"),
        }
        control.with_file_name(std::ffi::OsString::from_vec(bytes))
    }
    #[cfg(not(unix))]
    {
        pcm_socket_path_lossy(control)
    }
}

/// The pre-fix lossy derivation, kept for the non-Unix build (where the daemon
/// does not exist) and as the sabotage leg's control.
fn pcm_socket_path_lossy(control: &Path) -> PathBuf {
    let name = control
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| crate::ipc::DEFAULT_SOCKET_FILE.to_string());
    let derived = match name.strip_suffix(".sock") {
        Some(stem) => format!("{stem}.pcm.sock"),
        None => format!("{name}.pcm"),
    };
    control.with_file_name(derived)
}

// --- FLAC / WAV decoding ---------------------------------------------------

/// A FLAC or WAV file decoded to interleaved stereo f32. Mono is duplicated to
/// both channels; anything beyond stereo is refused at open.
pub struct TrackSource {
    path: PathBuf,
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    info: TrackInfo,
    /// Decoded stereo samples not yet handed out.
    pending: Vec<f32>,
    pending_read: usize,
    /// Frames to discard after an accurate seek lands before the request.
    skip_frames: u64,
    eof: bool,
}

impl TrackSource {
    /// Open and probe a FLAC or WAV file by content, validating its rate and
    /// channel count. The extension is deliberately not used as a probed-format
    /// hint: a mislabeled file must decode by its magic bytes, and a file whose
    /// bytes this build cannot decode must fail with the codec list, not a
    /// guess from its name.
    pub fn open(path: &Path) -> Result<Self, PlaybackError> {
        // SABOTAGE (env-gated, test-only): restore the pre-WAV build's refusal
        // by content. The red leg is `wav_probe_is_by_content_not_extension`;
        // production never sets the switch.
        if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_WAV_PROBE") {
            use std::io::Read as _;
            let mut magic = [0u8; 4];
            let mut probe = std::fs::File::open(path).map_err(|error| PlaybackError::Io {
                path: path.to_path_buf(),
                detail: error.to_string(),
            })?;
            let read = probe.read(&mut magic).unwrap_or(0);
            if read < 4 || &magic != b"fLaC" {
                return Err(PlaybackError::Decode {
                    path: path.to_path_buf(),
                    detail: "this build decodes FLAC only (sabotaged pre-WAV probe)".to_string(),
                });
            }
        }
        let file = std::fs::File::open(path).map_err(|error| PlaybackError::Io {
            path: path.to_path_buf(),
            detail: error.to_string(),
        })?;
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        // Probe by content only. Symphonia reads each registered demuxer's
        // magic instead of trusting the file name, so a `.wav` that is really
        // FLAC (and the reverse) still decodes, and an undecodable file is
        // refused by its bytes with the enabled-format list below.
        let hint = Hint::new();
        let probed = symphonia::default::get_probe()
            .format(
                &hint,
                mss,
                &FormatOptions {
                    enable_gapless: true,
                    ..Default::default()
                },
                &MetadataOptions::default(),
            )
            .map_err(|error| PlaybackError::Decode {
                path: path.to_path_buf(),
                detail: format!(
                    "this build decodes FLAC and WAV only (symphonia `flac`, `wav`, `pcm` \
                     features): {error}"
                ),
            })?;
        let format = probed.format;
        let track = format.default_track().ok_or_else(|| {
            PlaybackError::Unsupported(format!("`{}` has no audio track", path.display()))
        })?;
        let params = track.codec_params.clone();
        let track_id = track.id;
        let sample_rate = params.sample_rate.ok_or_else(|| {
            PlaybackError::Unsupported(format!("`{}` states no sample rate", path.display()))
        })?;
        if sample_rate == 0 {
            return Err(PlaybackError::Unsupported(format!(
                "`{}` states a zero sample rate",
                path.display()
            )));
        }
        let channels = params
            .channels
            .map(|channels| channels.count())
            .ok_or_else(|| {
                PlaybackError::Unsupported(format!("`{}` states no channel layout", path.display()))
            })?;
        if channels != 1 && channels != 2 {
            return Err(PlaybackError::Unsupported(format!(
                "`{}` has {channels} channels; the PCM plane carries mono or stereo",
                path.display()
            )));
        }
        let decoder = symphonia::default::get_codecs()
            .make(&params, &DecoderOptions::default())
            .map_err(|error| PlaybackError::Decode {
                path: path.to_path_buf(),
                detail: format!("no decoder for this track: {error}"),
            })?;
        let total_frames = params.n_frames;
        let info = TrackInfo {
            sample_rate,
            channels,
            total_frames,
            duration_seconds: total_frames.map(|frames| frames as f64 / f64::from(sample_rate)),
        };
        Ok(Self {
            path: path.to_path_buf(),
            format,
            decoder,
            track_id,
            info,
            pending: Vec::new(),
            pending_read: 0,
            skip_frames: 0,
            eof: false,
        })
    }

    pub fn info(&self) -> &TrackInfo {
        &self.info
    }

    /// Decode the next block of interleaved stereo f32 no larger than
    /// `max_frames`. Returns 0 at the end of the track.
    pub fn next_block(
        &mut self,
        out: &mut Vec<f32>,
        max_frames: usize,
    ) -> Result<usize, PlaybackError> {
        if max_frames == 0 {
            return Ok(0);
        }
        while self.skip_frames > 0 {
            let available = (self.pending.len() - self.pending_read) / 2;
            if available == 0 {
                if !self.decode_packet()? {
                    self.skip_frames = 0;
                    break;
                }
                continue;
            }
            let drop = self.skip_frames.min(available as u64) as usize;
            self.pending_read += drop * 2;
            self.skip_frames -= drop as u64;
        }
        while self.pending.len() - self.pending_read < max_frames * 2 {
            if !self.decode_packet()? {
                break;
            }
        }
        let available = (self.pending.len() - self.pending_read) / 2;
        let frames = available.min(max_frames);
        out.clear();
        out.extend_from_slice(&self.pending[self.pending_read..self.pending_read + frames * 2]);
        self.pending_read += frames * 2;
        if self.pending_read == self.pending.len() {
            self.pending.clear();
            self.pending_read = 0;
        }
        Ok(frames)
    }

    /// Seek to an absolute frame. Returns the requested frame; an accurate
    /// seek that lands before it discards the difference on the next reads.
    pub fn seek_to(&mut self, frame: u64) -> Result<u64, PlaybackError> {
        let target = self
            .info
            .total_frames
            .map_or(frame, |total| frame.min(total));
        let seeked = self
            .format
            .seek(
                SeekMode::Accurate,
                SeekTo::TimeStamp {
                    ts: target,
                    track_id: self.track_id,
                },
            )
            .map_err(|error| PlaybackError::Decode {
                path: self.path.clone(),
                detail: format!("seek to frame {target}: {error}"),
            })?;
        self.decoder.reset();
        self.pending.clear();
        self.pending_read = 0;
        self.eof = false;
        self.skip_frames = target.saturating_sub(seeked.actual_ts);
        Ok(target)
    }

    /// Decode one packet into `pending`. `Ok(false)` is the end of the track.
    fn decode_packet(&mut self) -> Result<bool, PlaybackError> {
        if self.eof {
            return Ok(false);
        }
        loop {
            let packet = match self.format.next_packet() {
                Ok(packet) => packet,
                Err(SymphoniaError::IoError(error))
                    if error.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    self.eof = true;
                    return Ok(false);
                }
                Err(error) => {
                    return Err(PlaybackError::Decode {
                        path: self.path.clone(),
                        detail: error.to_string(),
                    });
                }
            };
            if packet.track_id() != self.track_id {
                continue;
            }
            match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    let spec = *decoded.spec();
                    if spec.rate != self.info.sample_rate {
                        return Err(PlaybackError::Decode {
                            path: self.path.clone(),
                            detail: format!(
                                "sample rate changed mid-stream ({} -> {})",
                                self.info.sample_rate, spec.rate
                            ),
                        });
                    }
                    let channels = spec.channels.count();
                    if channels != 1 && channels != 2 {
                        return Err(PlaybackError::Unsupported(format!(
                            "`{}` decoded {channels} channels; the PCM plane carries mono or stereo",
                            self.path.display()
                        )));
                    }
                    let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                    buffer.copy_interleaved_ref(decoded);
                    let samples = buffer.samples();
                    if channels == 1 {
                        self.pending.reserve(samples.len() * 2);
                        for &sample in samples {
                            self.pending.push(sample);
                            self.pending.push(sample);
                        }
                    } else {
                        self.pending.extend_from_slice(samples);
                    }
                    return Ok(true);
                }
                // A corrupt packet is skipped; the next packet may decode.
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(error) => {
                    return Err(PlaybackError::Decode {
                        path: self.path.clone(),
                        detail: error.to_string(),
                    });
                }
            }
        }
    }
}

// --- binary frame writer ----------------------------------------------------

/// One frame header, exactly the daemon's 28-byte layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PcmHeader {
    kind: u8,
    sample_rate: u32,
    frames: u32,
    position: u64,
}

impl PcmHeader {
    fn audio(sample_rate: u32, frames: u32, position: u64) -> Self {
        Self {
            kind: 0,
            sample_rate,
            frames,
            position,
        }
    }

    fn flush(sample_rate: u32, position: u64) -> Self {
        Self {
            kind: 1,
            sample_rate,
            frames: 0,
            position,
        }
    }

    fn payload_bytes(&self) -> usize {
        self.frames as usize * usize::from(PCM_CHANNELS) * 4
    }

    fn to_bytes(self) -> [u8; PCM_HEADER_BYTES] {
        let mut out = [0u8; PCM_HEADER_BYTES];
        out[..4].copy_from_slice(&PCM_MAGIC);
        out[4] = self.kind;
        out[8..12].copy_from_slice(&self.sample_rate.to_le_bytes());
        out[12..16].copy_from_slice(&self.frames.to_le_bytes());
        out[16..20].copy_from_slice(&(self.payload_bytes() as u32).to_le_bytes());
        out[20..28].copy_from_slice(&self.position.to_le_bytes());
        out
    }
}

fn handshake_line(sample_rate: u32) -> String {
    format!(
        "{{\"v\":{PCM_PROTOCOL_VERSION},\"cmd\":\"pcm_open\",\"rate\":{sample_rate},\"channels\":{PCM_CHANNELS},\"format\":\"{PCM_FORMAT_F32LE}\"}}\n"
    )
}

/// Validate the daemon's `pcm_open` acceptance line and return the maximum
/// frame payload it advertised. The reply is a contract, not a greeting: a
/// session whose rate, channel count, sample format or payload cap disagrees
/// with what this client sends is refused here, before a binary frame can
/// desynchronise the daemon's parser. A missing `pcm` block is refused instead
/// of being read as a 0 Hz acceptance.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_PCM_REPLY_LENIENT=1`
/// restores the old check (version, ok and rate only); the field-by-field
/// refusal test goes red.
fn parse_pcm_open_reply(reply: &str, sample_rate: u32) -> Result<usize, PlaybackError> {
    let value: serde_json::Value = serde_json::from_str(reply).map_err(|error| {
        PlaybackError::Refused(format!("handshake reply is not JSON: {error}: {reply}"))
    })?;
    let version = value.get("v").and_then(|value| value.as_u64()).unwrap_or(0);
    if version != PCM_PROTOCOL_VERSION {
        return Err(PlaybackError::Refused(format!(
            "daemon speaks PCM version {version}; this GUI speaks {PCM_PROTOCOL_VERSION}"
        )));
    }
    if value.get("ok").and_then(|value| value.as_bool()) != Some(true) {
        let message = value
            .get("error")
            .and_then(|value| value.as_str())
            .unwrap_or("daemon refused the PCM session");
        return Err(PlaybackError::Refused(message.to_string()));
    }
    // The negotiated block is a structural prerequisite: without it there is
    // no rate to read, and "accepted 0 Hz" would misdescribe the break.
    let pcm = value
        .get("pcm")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| PlaybackError::Refused("handshake reply has no pcm block".to_string()))?;
    let accepted = pcm
        .get("rate")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    if accepted != u64::from(sample_rate) {
        return Err(PlaybackError::Refused(format!(
            "daemon accepted {accepted} Hz, requested {sample_rate} Hz"
        )));
    }
    if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_PCM_REPLY_LENIENT") {
        return Ok(PCM_MAX_PAYLOAD_BYTES);
    }
    let channels = pcm
        .get("channels")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            PlaybackError::Refused("handshake reply states no channel count".to_string())
        })?;
    if channels != u64::from(PCM_CHANNELS) {
        return Err(PlaybackError::Refused(format!(
            "daemon PCM session carries {channels} channels; this GUI sends {PCM_CHANNELS}"
        )));
    }
    let format = pcm
        .get("format")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            PlaybackError::Refused("handshake reply states no sample format".to_string())
        })?;
    if format != PCM_FORMAT_F32LE {
        return Err(PlaybackError::Refused(format!(
            "daemon PCM format is `{format}`; this GUI sends `{PCM_FORMAT_F32LE}`"
        )));
    }
    let cap = pcm
        .get("max_payload_bytes")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            PlaybackError::Refused("handshake reply states no payload cap".to_string())
        })?;
    let chunk_bytes = (PCM_CHUNK_FRAMES * usize::from(PCM_CHANNELS) * 4) as u64;
    if cap < chunk_bytes {
        return Err(PlaybackError::Refused(format!(
            "daemon accepts at most {cap} payload bytes per frame; this GUI sends {chunk_bytes}"
        )));
    }
    usize::try_from(cap).map_err(|_| {
        PlaybackError::Refused(format!("daemon payload cap {cap} does not fit this host"))
    })
}

// --- transport and state machine --------------------------------------------

#[cfg(unix)]
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::sync::mpsc::{self, Receiver, Sender as CommandSender};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
const PCM_CHUNK_SAMPLES: usize = PCM_CHUNK_FRAMES * 2;

/// How often an idle or paused session repeats its flush frame. The daemon
/// closes a version-1 PCM session that delivers no complete frame for 10 s
/// (`PCM_STREAM_IDLE_TIMEOUT` in `abras-pipewire/src/ipc.rs`); a fifth of
/// that window keeps the session alive with room for scheduler delay.
#[cfg(unix)]
const PCM_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(2);

/// Default budget for the daemon's reply to `pcm_open` on an already-serving
/// host. The audition worker overrides it with its remaining start budget,
/// because a preset-room build keeps the reservation's listener in the
/// backlog for minutes before anything is answered.
#[cfg(unix)]
pub const PCM_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(2);

#[cfg(unix)]
struct PcmSocket {
    stream: UnixStream,
    sample_rate: u32,
    /// Largest payload the daemon's handshake accepted for one frame.
    max_payload_bytes: usize,
    /// Bytes not yet accepted by the kernel: at most one audio frame plus a
    /// flush header queued behind it.
    out: Vec<u8>,
    out_pos: usize,
    /// When the last byte was accepted by the kernel, for the idle keepalive.
    last_write: Instant,
}

#[cfg(unix)]
impl PcmSocket {
    /// Open the session with the shipping 2 s handshake budget.
    fn connect(path: &Path, sample_rate: u32) -> Result<Self, PlaybackError> {
        Self::connect_with_timeout(path, sample_rate, PCM_HANDSHAKE_TIMEOUT)
    }

    /// Open the session and wait up to `handshake_timeout` for the daemon's
    /// `pcm_open` reply. A socket that is bound but not yet served (the
    /// daemon's bind-early reservation during a room build) accepts the
    /// connect into the listen backlog and answers only once the build
    /// finishes, so the caller chooses how long to wait.
    fn connect_with_timeout(
        path: &Path,
        sample_rate: u32,
        handshake_timeout: Duration,
    ) -> Result<Self, PlaybackError> {
        let mut stream = UnixStream::connect(path).map_err(|error| PlaybackError::Socket {
            path: path.to_path_buf(),
            detail: error.to_string(),
        })?;
        stream
            .set_read_timeout(Some(handshake_timeout))
            .and_then(|_| stream.set_write_timeout(Some(PCM_HANDSHAKE_TIMEOUT)))
            .map_err(|error| PlaybackError::Socket {
                path: path.to_path_buf(),
                detail: error.to_string(),
            })?;
        stream
            .write_all(handshake_line(sample_rate).as_bytes())
            .map_err(|error| PlaybackError::Socket {
                path: path.to_path_buf(),
                detail: format!("handshake write: {error}"),
            })?;
        let reply = read_reply_line(&mut stream).map_err(|detail| PlaybackError::Socket {
            path: path.to_path_buf(),
            detail,
        })?;
        let max_payload_bytes = parse_pcm_open_reply(&reply, sample_rate)?;
        stream
            .set_nonblocking(true)
            .map_err(|error| PlaybackError::Socket {
                path: path.to_path_buf(),
                detail: error.to_string(),
            })?;
        Ok(Self {
            stream,
            sample_rate,
            max_payload_bytes,
            out: Vec::with_capacity(PCM_HEADER_BYTES + PCM_MAX_PAYLOAD_BYTES),
            out_pos: 0,
            last_write: Instant::now(),
        })
    }

    /// Queue one audio frame and push as much as the socket accepts.
    fn send_audio(&mut self, position: u64, interleaved: &[f32]) -> Result<(), String> {
        let frames = interleaved.len() / 2;
        if !interleaved.len().is_multiple_of(2) {
            return Err(format!(
                "refusing a {}-sample chunk on the stereo PCM plane",
                interleaved.len()
            ));
        }
        if frames * 8 > self.max_payload_bytes {
            return Err(format!(
                "refusing a {frames}-frame chunk on a PCM plane capped at {} payload bytes",
                self.max_payload_bytes
            ));
        }
        let header = PcmHeader::audio(self.sample_rate, frames as u32, position);
        self.out.extend_from_slice(&header.to_bytes());
        self.out.reserve(interleaved.len() * 4);
        for sample in interleaved {
            self.out.extend_from_slice(&sample.to_le_bytes());
        }
        self.flush_some().map(|_| ())
    }

    /// Queue a flush base after whatever is still unsent. A partly written
    /// frame must be completed before the flush header: the daemon parses a
    /// byte stream, and cutting it mid-frame would desynchronise it. The
    /// daemon drops every queued sample when the flush arrives, so the audio
    /// in front of it is discarded, not played.
    fn flush_to(&mut self, position: u64) -> Result<(), String> {
        self.out
            .extend_from_slice(&PcmHeader::flush(self.sample_rate, position).to_bytes());
        self.flush_some().map(|_| ())
    }

    /// Write what the kernel accepts; `Ok(false)` means the caller must retry.
    fn flush_some(&mut self) -> Result<bool, String> {
        while self.out_pos < self.out.len() {
            match self.stream.write(&self.out[self.out_pos..]) {
                Ok(0) => return Err("the daemon closed the PCM socket".to_string()),
                Ok(written) => {
                    self.out_pos += written;
                    self.last_write = Instant::now();
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(format!("PCM socket write: {error}")),
            }
        }
        self.out.clear();
        self.out_pos = 0;
        Ok(true)
    }

    /// Time since the daemon last had bytes accepted from this session.
    fn idle_for(&self) -> Duration {
        self.last_write.elapsed()
    }

    /// Nothing is queued behind a would-block, so a keepalive would be the
    /// very next frame on the wire.
    fn is_drained(&self) -> bool {
        self.out_pos >= self.out.len()
    }
}

#[cfg(unix)]
fn read_reply_line(stream: &mut UnixStream) -> Result<String, String> {
    let mut pending: Vec<u8> = Vec::new();
    let mut buf = [0u8; 256];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => return Err("daemon closed the PCM socket during the handshake".to_string()),
            Ok(count) => {
                pending.extend_from_slice(&buf[..count]);
                if let Some(position) = pending.iter().position(|&byte| byte == b'\n') {
                    return String::from_utf8(pending[..position].to_vec())
                        .map_err(|error| format!("handshake reply is not UTF-8: {error}"));
                }
                if pending.len() > 64 * 1024 {
                    return Err("handshake reply exceeds 64 KiB".to_string());
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(format!("handshake read: {error}")),
        }
    }
}

/// A blocking writer for one finite audition segment on the daemon's v1 PCM
/// plane.
///
/// The Playback window's [`Playback`] owns a long-lived session and decodes a
/// FLAC/WAV track; this is the other use of the same wire: the A/B audition backend
/// synthesizes a finite stereo program and needs the write to be paced by the
/// daemon (its bounded feed blocks the server thread, which fills the socket,
/// which blocks [`PcmSender::send_blocking`]). Callers run it on a worker
/// thread; it never touches the egui thread.
#[cfg(unix)]
pub struct PcmSender {
    socket: PcmSocket,
    position: u64,
}

#[cfg(unix)]
impl PcmSender {
    /// Open a v1 PCM session on `control`'s sibling socket and handshake at
    /// `sample_rate`, with the shipping [`PCM_HANDSHAKE_TIMEOUT`] budget.
    pub fn connect(control: &Path, sample_rate: u32) -> Result<Self, PlaybackError> {
        Self::connect_with_timeout(control, sample_rate, PCM_HANDSHAKE_TIMEOUT)
    }

    /// Open the same session, waiting up to `handshake_timeout` for the
    /// daemon's acceptance. The audition worker uses this as its readiness
    /// probe: a completed handshake is the only proof that the PCM server is
    /// serving (a bare connect also succeeds against the daemon's bind-early
    /// reservation while a room build still owns the server), and the returned
    /// sender is the very session the trial streams on, so one trial opens
    /// exactly one PCM session.
    pub fn connect_with_timeout(
        control: &Path,
        sample_rate: u32,
        handshake_timeout: Duration,
    ) -> Result<Self, PlaybackError> {
        Ok(Self {
            socket: PcmSocket::connect_with_timeout(
                &pcm_socket_path(control),
                sample_rate,
                handshake_timeout,
            )?,
            position: 0,
        })
    }

    /// Send one interleaved stereo block, waiting until the kernel has
    /// accepted it. The daemon's feed is bounded, so sustained sending is
    /// paced at the sink's clock; a short write is retried, never dropped.
    pub fn send_blocking(&mut self, interleaved: &[f32]) -> Result<(), PlaybackError> {
        if interleaved.is_empty() {
            return Ok(());
        }
        self.socket
            .send_audio(self.position, interleaved)
            .map_err(PlaybackError::Transport)?;
        loop {
            match self.socket.flush_some() {
                Ok(true) => break,
                Ok(false) => std::thread::sleep(Duration::from_millis(1)),
                Err(detail) => return Err(PlaybackError::Transport(detail)),
            }
        }
        self.position += (interleaved.len() / 2) as u64;
        Ok(())
    }
}

struct SharedState {
    state: AtomicU8,
    position: AtomicU64,
    error: Mutex<Option<String>>,
}

impl SharedState {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(PlaybackState::Idle as u8),
            position: AtomicU64::new(0),
            error: Mutex::new(None),
        }
    }

    fn set_state(&self, state: PlaybackState) {
        self.state.store(state as u8, Ordering::SeqCst);
    }

    fn state(&self) -> PlaybackState {
        PlaybackState::from_u8(self.state.load(Ordering::SeqCst))
    }

    fn set_position(&self, position: u64) {
        self.position.store(position, Ordering::SeqCst);
    }

    fn position(&self) -> u64 {
        self.position.load(Ordering::SeqCst)
    }

    fn set_error(&self, message: String) {
        *self
            .error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(message);
    }

    fn error(&self) -> Option<String> {
        self.error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

enum Command {
    Play,
    Pause,
    Stop,
    Seek(u64),
    Shutdown,
}

/// Everything the sender thread owns: the decoder, the socket, and the
/// transport state. The public [`Playback`] is the command/observe half.
#[cfg(unix)]
struct Streamer {
    source: TrackSource,
    transport: PcmSocket,
    shared: Arc<SharedState>,
    playing: bool,
    dead: bool,
    position: u64,
    buffer: Vec<f32>,
    /// Telemetry-only preview chain: it runs on a copy of each chunk so the
    /// TruePeak display can show the limiter readings a file render would
    /// produce. Its output is never sent; the daemon owns the audible chain.
    chain: PreviewChain,
    /// The config the telemetry chain was built from, kept so a seek or stop
    /// can rebuild it: the limiter's delay lines must not carry pre-seek
    /// programme across.
    cfg: RenderCfg,
    rate: u32,
    /// How often an idle/paused session repeats its flush keepalive.
    keepalive: Duration,
    /// Where the limiter's block readings go while a display is watching.
    meters: Arc<Meters>,
    /// Set by the GUI while Tab::TruePeak is visible; read once per chunk.
    watched: Arc<AtomicBool>,
    /// Planar scratch, reused per chunk so playback allocates nothing steady-state.
    left: Vec<f64>,
    right: Vec<f64>,
}

#[cfg(unix)]
impl Streamer {
    fn run(mut self, commands: Receiver<Command>) {
        loop {
            let mut shutdown = false;
            while let Ok(command) = commands.try_recv() {
                if self.apply(command) {
                    shutdown = true;
                }
            }
            if shutdown || self.dead {
                break;
            }
            if !self.playing {
                match commands.recv_timeout(Duration::from_millis(20)) {
                    Ok(command) => {
                        if self.apply(command) {
                            break;
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
                // A pause/seek/stop flush may still be partly unwritten;
                // keep pushing it even though no audio is being decoded.
                if let Err(error) = self.transport.flush_some() {
                    self.fail(error);
                    break;
                }
                // Version 1 has no keepalive frame kind, and the daemon reaps
                // a session that sends no complete frame for 10 s. A flush at
                // the position already flushed drops an empty queue and
                // re-bases the timeline there, so repeating it while the
                // sender has nothing to play keeps the session open without
                // touching audio. If a Play command just arrived, the audio
                // path below keeps the session alive by itself.
                if !self.playing
                    && !keepalive_sabotage()
                    && self.transport.is_drained()
                    && self.transport.idle_for() >= self.keepalive
                    && let Err(error) = self.transport.flush_to(self.position)
                {
                    self.fail(error);
                    break;
                }
                continue;
            }
            // Never decode ahead of the socket: one chunk at most is in
            // flight, so a full daemon queue blocks this thread while
            // commands stay responsive.
            match self.transport.flush_some() {
                Ok(true) => {}
                Ok(false) => {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Err(error) => {
                    self.fail(error);
                    break;
                }
            }
            match self.source.next_block(&mut self.buffer, PCM_CHUNK_FRAMES) {
                Ok(0) => {
                    self.playing = false;
                    self.shared.set_state(PlaybackState::Ended);
                }
                Ok(frames) => {
                    self.master(frames);
                    let position = self.position;
                    match self
                        .transport
                        .send_audio(position, &self.buffer[..frames * 2])
                    {
                        Ok(()) => {
                            self.position += frames as u64;
                            self.shared.set_position(self.position);
                        }
                        Err(error) => {
                            self.fail(error);
                            break;
                        }
                    }
                }
                Err(error) => {
                    self.fail(error.to_string());
                    break;
                }
            }
        }
    }

    /// Run the telemetry-only preview chain over a *copy* of one decoded chunk
    /// and publish its limiter readings while a display is watching.
    ///
    /// The samples in `self.buffer` are never modified: the daemon owns gain,
    /// limiting and the spatial render, so the wire carries the uncolored
    /// track and the dry side of A/B hears it too. The chain exists only so
    /// the TruePeak tab can show the readings a file render of the same
    /// configuration would produce.
    fn master(&mut self, frames: usize) {
        // The sabotage flag is a test-only OR: production never reads it.
        let wanted = self.watched.load(Ordering::Relaxed) || telemetry_sabotage();
        let old_write_back = pregain_sabotage();
        // The chain runs on every chunk even while no display watches, so its
        // limiter delay lines describe the live stream and a display opened
        // mid-track sees a continuous reading rather than a cold start. It
        // only ever touches the scratch copy.
        if let Some(limiter) = self.chain.limiter_mut()
            && limiter.telemetry_enabled() != wanted
        {
            limiter.set_telemetry(wanted);
        }
        self.left.clear();
        self.right.clear();
        for pair in self.buffer[..frames * 2].as_chunks::<2>().0 {
            self.left.push(f64::from(pair[0]));
            self.right.push(f64::from(pair[1]));
        }
        self.chain.process(&mut self.left, &mut self.right);
        if wanted
            && let Some(limiter) = self.chain.limiter()
            && limiter.telemetry_enabled()
        {
            self.meters.limiter().observe(
                limiter.block_pre_tp_lin(),
                limiter.block_gr_db(),
                limiter.block_post_tp_lin(),
            );
        }
        if old_write_back {
            // SABOTAGE (env-gated, test-only): the old pre-gain path wrote the
            // chain output back into the chunk; the uncolored-PCM test must
            // go red under it.
            for (i, pair) in self.buffer[..frames * 2]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                pair[0] = self.left[i] as f32;
                pair[1] = self.right[i] as f32;
            }
        }
    }

    /// Rebuild the telemetry chain after a discontinuity (seek, stop, rewind).
    /// Its limiter's delay lines and detectors describe the old timeline; a
    /// stale reading would attribute pre-seek programme to the new position.
    fn rebuild_chain(&mut self) {
        self.chain = PreviewChain::new(&self.cfg, self.rate, false);
        self.left.clear();
        self.right.clear();
    }

    /// Apply one command. Returns `true` when the thread should exit.
    fn apply(&mut self, command: Command) -> bool {
        if self.dead {
            return true;
        }
        match command {
            Command::Play => {
                if self.shared.state() == PlaybackState::Ended {
                    self.rewind();
                }
                if !self.dead {
                    self.playing = true;
                    self.shared.set_state(PlaybackState::Playing);
                }
            }
            Command::Pause => {
                if self.playing {
                    self.playing = false;
                    if !pause_sabotage()
                        && let Err(error) = self.transport.flush_to(self.position)
                    {
                        self.fail(error);
                    }
                    if !self.dead {
                        self.shared.set_state(PlaybackState::Paused);
                    }
                }
            }
            Command::Stop => {
                self.playing = false;
                self.position = 0;
                self.shared.set_position(0);
                if let Err(error) = self.source.seek_to(0) {
                    self.fail(error.to_string());
                }
                self.rebuild_chain();
                if !self.dead
                    && let Err(error) = self.transport.flush_to(0)
                {
                    self.fail(error);
                }
                if !self.dead {
                    self.shared.set_state(PlaybackState::Stopped);
                }
            }
            Command::Seek(frame) => {
                // Sabotage: keep decoding and playing from the old position.
                if seek_sabotage() {
                    return false;
                }
                match self.source.seek_to(frame) {
                    Ok(actual) => {
                        self.position = actual;
                        self.shared.set_position(actual);
                        self.rebuild_chain();
                        if let Err(error) = self.transport.flush_to(actual) {
                            self.fail(error);
                        }
                    }
                    Err(error) => self.fail(error.to_string()),
                }
            }
            Command::Shutdown => return true,
        }
        false
    }

    fn rewind(&mut self) {
        match self.source.seek_to(0) {
            Ok(_) => {
                self.position = 0;
                self.shared.set_position(0);
                self.rebuild_chain();
                if let Err(error) = self.transport.flush_to(0) {
                    self.fail(error);
                }
            }
            Err(error) => self.fail(error.to_string()),
        }
    }

    fn fail(&mut self, message: String) {
        self.shared.set_error(message);
        self.shared.set_state(PlaybackState::Failed);
        self.playing = false;
        self.dead = true;
    }
}

/// A playing (or paused) track streamed to the daemon.
pub struct Playback {
    info: TrackInfo,
    shared: Arc<SharedState>,
    /// Lock-free limiter readings the sender publishes while a display watches.
    meters: Arc<Meters>,
    /// Ballistic state for the rack, owned by the session: a hold survives GUI
    /// frames and tab switches for as long as this track is loaded.
    display: Arc<Mutex<LimiterDisplay>>,
    /// Set by the GUI while a meter display is on screen.
    watched: Arc<AtomicBool>,
    #[cfg(unix)]
    commands: Option<CommandSender<Command>>,
    #[cfg(unix)]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Playback {
    /// Probe `track`, open the PCM socket, perform the handshake, and start
    /// the sender thread. The handshake is synchronous (2 s timeouts), so a
    /// missing or refusing daemon is reported here rather than mid-playback.
    ///
    /// `render_cfg` is the config a file render would use. The streamed PCM is
    /// uncolored — the daemon owns gain, limiting and the spatial render — and
    /// the config only feeds a telemetry-only preview chain whose limiter
    /// readings the TruePeak tab displays.
    pub fn open(
        track: &Path,
        pcm_socket: &Path,
        daemon_rate: u32,
        render_cfg: &RenderCfg,
    ) -> Result<Self, PlaybackError> {
        #[cfg(unix)]
        {
            Self::open_with(
                track,
                pcm_socket,
                daemon_rate,
                render_cfg,
                PCM_KEEPALIVE_INTERVAL,
            )
        }
        #[cfg(not(unix))]
        {
            let _ = render_cfg;
            let source = TrackSource::open(track)?;
            let info = source.info().clone();
            if !rate_check_sabotage() && info.sample_rate != daemon_rate {
                return Err(PlaybackError::RateMismatch {
                    file: info.sample_rate,
                    daemon: daemon_rate,
                });
            }
            Err(PlaybackError::Socket {
                path: pcm_socket.to_path_buf(),
                detail: "the daemon PCM data plane is Unix-only".to_string(),
            })
        }
    }

    /// The Unix implementation. `keepalive` is the idle/paused flush cadence;
    /// production passes [`PCM_KEEPALIVE_INTERVAL`], and tests pass a short one
    /// so the paused-session leg does not wait out the production interval.
    #[cfg(unix)]
    fn open_with(
        track: &Path,
        pcm_socket: &Path,
        daemon_rate: u32,
        render_cfg: &RenderCfg,
        keepalive: Duration,
    ) -> Result<Self, PlaybackError> {
        let source = TrackSource::open(track)?;
        let info = source.info().clone();
        if !rate_check_sabotage() && info.sample_rate != daemon_rate {
            return Err(PlaybackError::RateMismatch {
                file: info.sample_rate,
                daemon: daemon_rate,
            });
        }
        let shared = Arc::new(SharedState::new());
        let meters = Arc::new(Meters::new());
        let display = Arc::new(Mutex::new(LimiterDisplay::default()));
        let watched = Arc::new(AtomicBool::new(false));
        let transport = PcmSocket::connect(pcm_socket, daemon_rate)?;
        let (tx, rx) = mpsc::channel();
        let streamer = Streamer {
            source,
            transport,
            shared: shared.clone(),
            playing: false,
            dead: false,
            position: 0,
            buffer: Vec::with_capacity(PCM_CHUNK_SAMPLES),
            // Telemetry starts off; the sender turns it on when the GUI
            // says a display is watching.
            chain: PreviewChain::new(render_cfg, daemon_rate, false),
            cfg: render_cfg.clone(),
            rate: daemon_rate,
            keepalive,
            meters: meters.clone(),
            watched: watched.clone(),
            left: Vec::with_capacity(PCM_CHUNK_FRAMES),
            right: Vec::with_capacity(PCM_CHUNK_FRAMES),
        };
        let thread = std::thread::Builder::new()
            .name("abras-playback".to_string())
            .spawn(move || streamer.run(rx))
            .map_err(|error| PlaybackError::Thread(error.to_string()))?;
        Ok(Self {
            info,
            shared,
            meters,
            display,
            watched,
            commands: Some(tx),
            thread: Some(thread),
        })
    }

    /// The lock-free limiter readings this session publishes.
    pub fn meters(&self) -> Arc<Meters> {
        self.meters.clone()
    }

    /// The rack's ballistic display state for this session.
    pub fn limiter_display(&self) -> Arc<Mutex<LimiterDisplay>> {
        self.display.clone()
    }

    /// Tell the sender whether a meter display is on screen. Off (the default)
    /// means the limiter runs without its extra post-limiter detector and
    /// publishes nothing.
    pub fn set_meter_watched(&self, on: bool) {
        self.watched.store(on, Ordering::Relaxed);
    }

    pub fn info(&self) -> &TrackInfo {
        &self.info
    }

    pub fn state(&self) -> PlaybackState {
        self.shared.state()
    }

    pub fn error(&self) -> Option<String> {
        self.shared.error()
    }

    /// Position of the next sample the daemon has not received yet, in
    /// seconds of the source timeline.
    pub fn position_seconds(&self) -> f64 {
        self.shared.position() as f64 / f64::from(self.info.sample_rate)
    }

    pub fn duration_seconds(&self) -> Option<f64> {
        self.info.duration_seconds
    }

    pub fn play(&self) {
        self.send(Command::Play);
    }

    pub fn pause(&self) {
        self.send(Command::Pause);
    }

    /// Stop and rewind to the start.
    pub fn stop(&self) {
        self.send(Command::Stop);
    }

    /// Seek to `seconds`, clamped to the track. Allowed while playing,
    /// paused, or stopped; a flush drops the daemon's queued audio.
    pub fn seek(&self, seconds: f64) {
        let frame = (seconds.max(0.0) * f64::from(self.info.sample_rate)).round() as u64;
        let frame = self
            .info
            .total_frames
            .map_or(frame, |total| frame.min(total));
        self.send(Command::Seek(frame));
    }

    fn send(&self, command: Command) {
        #[cfg(unix)]
        if let Some(commands) = &self.commands {
            let _ = commands.send(command);
        }
        #[cfg(not(unix))]
        let _ = command;
    }
}

impl Drop for Playback {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            if let Some(commands) = self.commands.take() {
                let _ = commands.send(Command::Shutdown);
            }
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

// --- loudness-matched A/B over the existing control plane -------------------

fn next_side(current: AbSide) -> AbSide {
    match current {
        AbSide::A => AbSide::B,
        AbSide::B => AbSide::A,
    }
}

/// Flip the daemon's A/B side from the last telemetry snapshot (A when no
/// snapshot has arrived) and return the side now selected. Uses the daemon's
/// existing `set_ab_side`; B is the dry, delayed, level-matched bypass.
pub fn toggle_ab(control: &Client) -> AbSide {
    let current = control
        .state()
        .map(|state| state.ab_side)
        .unwrap_or(AbSide::A);
    let next = next_side(current);
    control.set_ab_side(next);
    next
}

/// Apply the manual match trim with the daemon's own contract: finite and
/// within ±60 dB. The daemon still validates it; refusing locally keeps an
/// invalid value off the wire and gives the UI the same message.
pub fn set_match_gain_db(control: &Client, db: f64) -> Result<(), String> {
    if !db.is_finite() || db.abs() > crate::ipc::MAX_GAIN_DB {
        return Err(format!(
            "match gain {db} dB is not finite or exceeds ±{} dB",
            crate::ipc::MAX_GAIN_DB
        ));
    }
    control.set_match_gain_db(db);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_STEREO: (&str, &str) = (
        "tone_stereo_48k.flac",
        "465e918f44682dcf6c2c08abcf437ffbaca3c56331a3a791a5a8b1798df52fdd",
    );
    const FIXTURE_44100: (&str, &str) = (
        "tone_mono_44100.flac",
        "a3d8511ec85efe0a7b8395d604511bca0bb890ffcb0644f5fda415f7a00710d8",
    );

    /// Resolve a fixture. `ABRAS_PLAYBACK_FIXTURE` points at any path for the
    /// missing-fixture red leg; a missing file PANICS, it never skips.
    ///
    /// Regeneration (ffmpeg 7; both commands reproduce the pinned hashes
    /// byte-for-byte on this machine, and ffmpeg's `sine` source is 0.125
    /// amplitude, which the RMS assertions below rely on):
    ///
    /// ```text
    /// ffmpeg -f lavfi -i "sine=frequency=440:duration=1:sample_rate=48000" \
    ///   -af "pan=stereo|c0=c0|c1=0.5*c0" -sample_fmt s16 -c:a flac tone_stereo_48k.flac
    /// ffmpeg -f lavfi -i "sine=frequency=440:duration=0.25:sample_rate=44100" \
    ///   -sample_fmt s16 -c:a flac tone_mono_44100.flac
    /// ```
    fn fixture(name: &str, sha256: &str) -> PathBuf {
        let path = std::env::var_os("ABRAS_PLAYBACK_FIXTURE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures")
                    .join(name)
            });
        let bytes = std::fs::read(&path).unwrap_or_else(|error| {
            panic!(
                "missing playback fixture `{}` ({error}); regenerate it with the ffmpeg \
                 commands in `fixture()`'s doc comment and update the sha pin",
                path.display()
            )
        });
        use sha2::{Digest, Sha256};
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            sha256,
            "fixture `{}` does not match its pinned sha256",
            path.display()
        );
        path
    }

    fn stereo_fixture() -> PathBuf {
        fixture(FIXTURE_STEREO.0, FIXTURE_STEREO.1)
    }

    /// The 28-byte header is the cross-side wire pin: the daemon's
    /// `ipc::tests::pcm_frame_header_round_trips_and_the_wire_is_pinned`
    /// asserts this exact sequence.
    #[test]
    fn pcm_frame_header_is_the_shared_wire_pin() {
        let audio = PcmHeader::audio(48_000, 2, 0x0102_0304_0506_0708);
        let expected: [u8; PCM_HEADER_BYTES] = [
            0x41, 0x42, 0x52, 0x31, // "ABR1"
            0x00, // kind: audio
            0x00, // flags
            0x00, 0x00, // reserved
            0x80, 0xBB, 0x00, 0x00, // 48 000 Hz
            0x02, 0x00, 0x00, 0x00, // 2 frames
            0x10, 0x00, 0x00, 0x00, // 16 payload bytes
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, // position
        ];
        assert_eq!(audio.to_bytes(), expected);
        assert_eq!(audio.payload_bytes(), 16);
        let flush = PcmHeader::flush(48_000, 100).to_bytes();
        assert_eq!(
            &flush[..8],
            &[0x41, 0x42, 0x52, 0x31, 0x01, 0x00, 0x00, 0x00]
        );
        assert_eq!(&flush[8..12], &48_000u32.to_le_bytes());
        assert_eq!(&flush[20..28], &100u64.to_le_bytes());
    }

    /// Both sides derive the PCM socket from the control path with one rule.
    #[test]
    fn pcm_socket_path_matches_the_daemon_derivation() {
        assert_eq!(
            pcm_socket_path(Path::new("/run/user/1000/abras-pipewire.sock")),
            PathBuf::from("/run/user/1000/abras-pipewire.pcm.sock")
        );
        assert_eq!(
            pcm_socket_path(Path::new("/tmp/custom.sock")),
            PathBuf::from("/tmp/custom.pcm.sock")
        );
        assert_eq!(
            pcm_socket_path(Path::new("/tmp/custom")),
            PathBuf::from("/tmp/custom.pcm")
        );
    }

    /// The derivation runs on the path's bytes, not through
    /// `to_string_lossy`: `ipc::resolve_socket_path` can return a non-Unicode
    /// path, and a lossy sibling would name a socket the daemon never bound.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_PCM_PATH_LOSSY=1` restores the lossy
    /// rule and this test goes red on the replaced byte.
    #[cfg(unix)]
    #[test]
    fn a_non_unicode_control_path_derives_the_same_sibling_bytes() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let control = PathBuf::from(std::ffi::OsString::from_vec(
            b"/tmp/abras-\xff.sock".to_vec(),
        ));
        let derived = pcm_socket_path(&control);
        assert_eq!(
            derived.file_name().map(|name| name.as_bytes().to_vec()),
            Some(b"abras-\xff.pcm.sock".to_vec()),
            "a non-Unicode socket path must keep its bytes"
        );
        assert_eq!(derived.parent(), control.parent());
    }

    /// The handshake reply is a contract: a daemon that accepts the session
    /// but describes a channel count, sample format or payload cap this client
    /// cannot use must be refused at open, before a binary frame can
    /// desynchronise its parser.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_PCM_REPLY_LENIENT=1` restores the old
    /// version/ok/rate-only check, so the three strict refusals below parse
    /// `Ok` and the test goes red.
    #[test]
    fn a_handshake_reply_is_validated_field_by_field() {
        let ok = r#"{"v":1,"ok":true,"pcm":{"rate":48000,"channels":2,"format":"f32le","max_payload_bytes":65536,"queue_frames":8192}}"#;
        assert_eq!(parse_pcm_open_reply(ok, 48_000).unwrap(), 65_536);

        let refused = |reply: &str, rate: u32| match parse_pcm_open_reply(reply, rate) {
            Err(PlaybackError::Refused(message)) => message,
            other => panic!("expected a typed refusal, got {other:?}"),
        };
        assert!(refused(ok, 44_100).contains("48000 Hz"));
        assert!(
            refused(r#"{"v":1,"ok":true}"#, 48_000).contains("no pcm block"),
            "an ok reply without the negotiated block is a protocol break"
        );
        assert!(
            refused(
                r#"{"v":1,"ok":true,"pcm":{"rate":48000,"channels":1,"format":"f32le","max_payload_bytes":65536}}"#,
                48_000
            )
            .contains("channels"),
            "mono would make every stereo frame a protocol error"
        );
        assert!(
            refused(
                r#"{"v":1,"ok":true,"pcm":{"rate":48000,"channels":2,"format":"s16le","max_payload_bytes":65536}}"#,
                48_000
            )
            .contains("s16le"),
            "a different sample format must not be sent f32"
        );
        assert!(
            refused(
                r#"{"v":1,"ok":true,"pcm":{"rate":48000,"channels":2,"format":"f32le","max_payload_bytes":4096}}"#,
                48_000
            )
            .contains("payload bytes"),
            "a cap below one chunk would refuse the first frame mid-stream"
        );
        assert!(
            refused(
                r#"{"v":2,"ok":true,"pcm":{"rate":48000,"channels":2,"format":"f32le","max_payload_bytes":65536}}"#,
                48_000
            )
            .contains("version 2"),
            "a foreign protocol version is refused by name"
        );
        assert!(
            refused(
                r#"{"v":1,"ok":false,"error":"another PCM session is already open"}"#,
                48_000
            )
            .contains("another PCM session"),
            "the daemon's own refusal message is surfaced"
        );
    }

    /// The production keepalive must fit inside the daemon's 10 s
    /// `PCM_STREAM_IDLE_TIMEOUT` with room for scheduler delay.
    #[cfg(unix)]
    #[test]
    fn the_keepalive_fits_inside_the_daemons_idle_window() {
        assert!(PCM_KEEPALIVE_INTERVAL > Duration::ZERO);
        assert!(PCM_KEEPALIVE_INTERVAL < Duration::from_secs(10));
    }

    #[test]
    fn a_rate_mismatch_is_refused_before_the_socket_is_touched() {
        // The 44.1 kHz fixture against a 48 kHz daemon: refused by name, and
        // the bogus socket path proves no connection was attempted. With
        // `ABRAS_SABOTAGE_GUI_PLAYBACK_RATE_CHECK=1` this becomes a socket
        // error and the test reds.
        let path = fixture(FIXTURE_44100.0, FIXTURE_44100.1);
        let error = Playback::open(
            &path,
            Path::new("/nonexistent/abras.pcm.sock"),
            48_000,
            &RenderCfg::with_defaults(),
        )
        .err()
        .expect("a 44.1 kHz track must not be streamed to a 48 kHz daemon");
        match error {
            PlaybackError::RateMismatch { file, daemon } => {
                assert_eq!(file, 44_100);
                assert_eq!(daemon, 48_000);
            }
            other => panic!("expected RateMismatch, got {other:?}"),
        }
    }

    #[test]
    fn a_missing_fixture_fails_instead_of_skipping() {
        // The fail-not-skip rule, pinned directly: an absent fixture is an
        // error the caller must see.
        let error = TrackSource::open(Path::new("/nonexistent/abras-missing.flac"))
            .err()
            .expect("a missing fixture is an error");
        assert!(matches!(error, PlaybackError::Io { .. }), "{error}");
    }

    #[test]
    fn the_flac_fixture_decodes_to_stereo_at_the_daemon_rate() {
        let path = stereo_fixture();
        let mut source = TrackSource::open(&path).expect("decode fixture");
        assert_eq!(source.info().sample_rate, 48_000);
        assert_eq!(source.info().channels, 2);
        assert_eq!(source.info().total_frames, Some(48_000));
        let mut out = Vec::new();
        let (mut frames_total, mut sum_l, mut sum_r) = (0u64, 0.0f64, 0.0f64);
        loop {
            let frames = source.next_block(&mut out, PCM_CHUNK_FRAMES).unwrap();
            if frames == 0 {
                break;
            }
            assert_eq!(out.len(), frames * 2, "interleaved stereo");
            for frame in 0..frames {
                sum_l += f64::from(out[frame * 2]).powi(2);
                sum_r += f64::from(out[frame * 2 + 1]).powi(2);
            }
            frames_total += frames as u64;
        }
        assert_eq!(frames_total, 48_000, "the whole fixture decoded");
        let rms_l = (sum_l / frames_total as f64).sqrt();
        let rms_r = (sum_r / frames_total as f64).sqrt();
        // ffmpeg's sine is 0.125 amplitude; the fixture pans c1 at half c0.
        assert!((rms_l - 0.0884).abs() < 0.005, "left RMS {rms_l}");
        assert!((rms_r - rms_l * 0.5).abs() < 0.001, "right RMS {rms_r}");
    }

    /// A minimal 16-bit PCM WAV: 48 kHz stereo, `frames` frames, left 0.25,
    /// right 0.125 full scale. Hand-built so the test depends on no encoder.
    fn wav_bytes(frames: u32) -> Vec<u8> {
        let channels: u16 = 2;
        let bits: u16 = 16;
        let rate: u32 = 48_000;
        let block_align = channels * bits / 8;
        let data_len = frames * u32::from(block_align);
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for _ in 0..frames {
            out.extend_from_slice(&8192i16.to_le_bytes()); // 0.25
            out.extend_from_slice(&4096i16.to_le_bytes()); // 0.125
        }
        out
    }

    /// A unique scratch directory for one test, removed by the caller.
    fn scratch_dir(tag: &str) -> PathBuf {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// The WAV feature is real and the probe trusts content: a valid WAV named
    /// `.flac` decodes, and the refusal for undecodable bytes names both
    /// enabled formats instead of the old FLAC-only text. SABOTAGE
    /// `ABRAS_SABOTAGE_GUI_WAV_PROBE=1` restores the extension-hinted probe,
    /// so a WAV named `.flac` is routed to the FLAC demuxer first and fails.
    #[test]
    fn wav_probe_is_by_content_not_extension() {
        let dir = scratch_dir("wav-probe");
        let disguised = dir.join("track.flac");
        std::fs::write(&disguised, wav_bytes(480)).expect("write wav");
        let opened = TrackSource::open(&disguised);
        std::fs::remove_dir_all(&dir).ok();
        let mut source = opened.expect("a WAV file named .flac must probe as WAV");
        assert_eq!(source.info().sample_rate, 48_000);
        assert_eq!(source.info().channels, 2);
        assert_eq!(source.info().total_frames, Some(480));
        let mut out = Vec::new();
        let frames = source.next_block(&mut out, 1024).unwrap();
        assert_eq!(frames, 480, "the whole hand-built WAV decodes");
        assert!((out[0] - 0.25).abs() < 1e-3, "left {}", out[0]);
        assert!((out[1] - 0.125).abs() < 1e-3, "right {}", out[1]);
    }

    #[test]
    fn an_undecodable_file_is_refused_with_both_enabled_formats() {
        let dir = scratch_dir("wav-refuse");
        let bogus = dir.join("not-audio.wav");
        std::fs::write(&bogus, b"this is not a RIFF or FLAC stream").expect("write bogus");
        let error = TrackSource::open(&bogus)
            .err()
            .expect("undecodable bytes are an error even with a .wav name");
        std::fs::remove_dir_all(&dir).ok();
        let PlaybackError::Decode { detail, .. } = error else {
            panic!("expected Decode, got {error:?}");
        };
        assert!(detail.contains("FLAC and WAV"), "{detail}");
        assert!(!detail.contains("FLAC only"), "{detail}");
    }

    #[test]
    fn seeking_repositions_the_flac_decoder() {
        let path = stereo_fixture();
        let mut source = TrackSource::open(&path).expect("decode fixture");
        let mut out = Vec::new();
        assert_eq!(source.seek_to(24_000).unwrap(), 24_000);
        let frames = source.next_block(&mut out, 1024).unwrap();
        assert_eq!(frames, 1024, "audio is available after the seek");
    }

    #[test]
    fn toggle_ab_flips_both_ways() {
        assert_eq!(next_side(AbSide::A), AbSide::B);
        assert_eq!(next_side(AbSide::B), AbSide::A);
    }

    // --- state machine against a mock daemon socket -------------------------

    #[cfg(unix)]
    mod mock {
        use super::*;
        use serde_json::Value;
        use std::io::{Read, Write};
        use std::os::unix::net::UnixListener;
        use std::time::{Duration, Instant};

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) struct Recorded {
            pub kind: u8,
            pub position: u64,
            pub frames: u32,
        }

        pub(super) struct MockDaemon {
            pub path: PathBuf,
            pub frames: Arc<Mutex<Vec<Recorded>>>,
            /// Interleaved f32 bodies of the audio frames, in `frames` order.
            pub bodies: Arc<Mutex<Vec<Vec<f32>>>>,
            pub handshake: Arc<Mutex<Option<Value>>>,
            stop: Arc<std::sync::atomic::AtomicBool>,
            /// Set when the mock dropped an accepted session: EOF, a read
            /// error, or the idle window expiring with no complete frame.
            closed: Arc<std::sync::atomic::AtomicBool>,
            thread: Option<std::thread::JoinHandle<()>>,
        }

        /// Marks a session closed when the mock thread leaves its frame loop,
        /// whichever way it leaves (EOF, a read error, the idle window, or a
        /// panic in one of the wire assertions).
        struct ClosedOnDrop(Arc<std::sync::atomic::AtomicBool>);

        impl Drop for ClosedOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        impl MockDaemon {
            /// Accept one session, answer the handshake, and record every
            /// frame, sleeping `chunk_pause_ms` per audio frame to emulate a
            /// sink that drains at its own rate. No idle window: the session
            /// stays open until the client closes it.
            pub fn start(dir: &Path, chunk_pause_ms: u64) -> Self {
                Self::start_with_idle(dir, chunk_pause_ms, None)
            }

            /// As [`start`](Self::start), but with the daemon's
            /// `PCM_STREAM_IDLE_TIMEOUT`: once the handshake is answered, a
            /// frame read that stays incomplete for `idle` closes the session
            /// and sets [`closed`](Self::closed), standing in for the daemon's
            /// keepalive guard.
            pub fn start_with_idle(
                dir: &Path,
                chunk_pause_ms: u64,
                idle: Option<Duration>,
            ) -> Self {
                let path = dir.join("abras-pipewire.pcm.sock");
                let listener = UnixListener::bind(&path).expect("bind mock PCM socket");
                let frames = Arc::new(Mutex::new(Vec::new()));
                let bodies = Arc::new(Mutex::new(Vec::new()));
                let handshake = Arc::new(Mutex::new(None));
                let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let recorded = frames.clone();
                let payloads = bodies.clone();
                let seen = handshake.clone();
                let stopping = stop.clone();
                let closed_on_exit = closed.clone();
                let thread = std::thread::spawn(move || {
                    // Poll accept so a test that panics before `Playback::open`
                    // (for example on a missing fixture) can still join us.
                    listener.set_nonblocking(true).unwrap();
                    let mut stream = loop {
                        match listener.accept() {
                            Ok((stream, _)) => break stream,
                            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                                if stopping.load(Ordering::SeqCst) {
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            Err(_) => return,
                        }
                    };
                    stream.set_nonblocking(false).unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(5)))
                        .unwrap();
                    let mut line = Vec::new();
                    let mut byte = [0u8; 1];
                    while line.len() < 64 * 1024 {
                        match stream.read(&mut byte) {
                            Ok(0) => return,
                            Ok(_) if byte[0] == b'\n' => break,
                            Ok(_) => line.push(byte[0]),
                            Err(_) => return,
                        }
                    }
                    let value: Value = serde_json::from_slice(&line).expect("handshake JSON");
                    *seen.lock().unwrap() = Some(value);
                    stream
                        .write_all(
                            b"{\"v\":1,\"ok\":true,\"pcm\":{\"rate\":48000,\"channels\":2,\
                              \"format\":\"f32le\",\"max_payload_bytes\":65536,\
                              \"queue_frames\":8192}}\n",
                        )
                        .unwrap();
                    // A session is open now: any later exit from this thread
                    // is a close the test can observe.
                    let _session = ClosedOnDrop(closed_on_exit);
                    if let Some(idle) = idle {
                        stream.set_read_timeout(Some(idle)).unwrap();
                    }
                    loop {
                        let mut header = [0u8; PCM_HEADER_BYTES];
                        if !read_exact(&mut stream, &mut header) {
                            return;
                        }
                        assert_eq!(&header[..4], &PCM_MAGIC, "frame magic");
                        assert_eq!(
                            u32::from_le_bytes([header[8], header[9], header[10], header[11]]),
                            48_000
                        );
                        let kind = header[4];
                        let frames =
                            u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
                        let payload =
                            u32::from_le_bytes([header[16], header[17], header[18], header[19]])
                                as usize;
                        let position = u64::from_le_bytes([
                            header[20], header[21], header[22], header[23], header[24], header[25],
                            header[26], header[27],
                        ]);
                        let mut body = vec![0u8; payload];
                        if !read_exact(&mut stream, &mut body) {
                            return;
                        }
                        if kind == 0 {
                            payloads.lock().unwrap().push(
                                body.as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|b| f32::from_le_bytes(*b))
                                    .collect(),
                            );
                        }
                        recorded.lock().unwrap().push(Recorded {
                            kind,
                            position,
                            frames,
                        });
                        if kind == 0 {
                            std::thread::sleep(Duration::from_millis(chunk_pause_ms));
                        }
                    }
                });
                Self {
                    path,
                    frames,
                    bodies,
                    handshake,
                    stop,
                    closed,
                    thread: Some(thread),
                }
            }

            /// Whether the mock dropped an accepted session. A client that is
            /// merely silent keeps this false only while keepalive frames
            /// arrive inside the idle window.
            pub fn closed(&self) -> bool {
                self.closed.load(Ordering::SeqCst)
            }

            pub fn wait_for(&self, mut condition: impl FnMut(&[Recorded]) -> bool) {
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline {
                    if condition(&self.frames.lock().unwrap()) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                panic!("mock daemon did not see the expected frames in 5 s");
            }

            pub fn handshake(&self) -> Value {
                self.handshake
                    .lock()
                    .unwrap()
                    .clone()
                    .expect("the GUI completed the handshake")
            }

            /// Every interleaved audio sample the daemon received, in wire
            /// order (flush frames carry no payload and are not included).
            pub fn audio_samples(&self) -> Vec<f32> {
                self.bodies
                    .lock()
                    .unwrap()
                    .iter()
                    .flat_map(|body| body.iter().copied())
                    .collect()
            }
        }

        impl Drop for MockDaemon {
            fn drop(&mut self) {
                self.stop.store(true, Ordering::SeqCst);
                if let Some(thread) = self.thread.take() {
                    let _ = thread.join();
                }
                let _ = std::fs::remove_file(&self.path);
            }
        }

        fn read_exact(stream: &mut std::os::unix::net::UnixStream, buf: &mut [u8]) -> bool {
            let mut filled = 0;
            while filled < buf.len() {
                match stream.read(&mut buf[filled..]) {
                    Ok(0) => return false,
                    Ok(count) => filled += count,
                    // Same EINTR policy as the daemon's production reader: a
                    // signal is not the end of the session.
                    Err(error) if error.kind() == ErrorKind::Interrupted => {}
                    Err(_) => return false,
                }
            }
            true
        }

        /// A fresh 0700 directory, removed on drop.
        pub(super) struct TempDir(PathBuf);

        impl TempDir {
            pub fn new(tag: &str) -> Self {
                static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let path = std::env::temp_dir().join(format!(
                    "abras-gui-{tag}-{}-{}",
                    std::process::id(),
                    COUNTER.fetch_add(1, Ordering::Relaxed)
                ));
                std::fs::create_dir_all(&path).unwrap();
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
                Self(path)
            }

            pub fn path(&self) -> &Path {
                &self.0
            }
        }

        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn play_pause_seek_reach_the_daemon_in_order() {
        let dir = mock::TempDir::new("playback");
        let daemon = mock::MockDaemon::start(dir.path(), 2);
        let path = stereo_fixture();
        let playback = Playback::open(&path, &daemon.path, 48_000, &RenderCfg::with_defaults())
            .expect("open playback session");
        let handshake = daemon.handshake();
        assert_eq!(handshake["cmd"], "pcm_open");
        assert_eq!(handshake["rate"], 48_000);
        assert_eq!(handshake["channels"], 2);
        assert_eq!(handshake["format"], PCM_FORMAT_F32LE);
        assert_eq!(playback.state(), PlaybackState::Idle);

        playback.play();
        daemon.wait_for(|frames| frames.iter().filter(|frame| frame.kind == 0).count() >= 3);
        assert_eq!(playback.state(), PlaybackState::Playing);
        let first_audio = daemon
            .frames
            .lock()
            .unwrap()
            .iter()
            .find(|frame| frame.kind == 0)
            .copied()
            .expect("audio on the wire");
        assert_eq!(first_audio.position, 0, "first chunk starts at frame 0");
        assert_eq!(first_audio.frames as usize, PCM_CHUNK_FRAMES);

        // Pause: a flush marks the cut, and nothing follows it while paused.
        playback.pause();
        daemon.wait_for(|frames| frames.iter().any(|frame| frame.kind == 1));
        let paused = daemon.frames.lock().unwrap().clone();
        let pause_index = paused
            .iter()
            .position(|frame| frame.kind == 1)
            .expect("pause flush");
        let pause_position = paused[pause_index].position;
        assert!(pause_position > 0, "pause is mid-track");
        assert!(
            paused[pause_index + 1..].is_empty(),
            "no audio may follow the pause flush: {:?}",
            &paused[pause_index + 1..]
        );
        assert_eq!(playback.state(), PlaybackState::Paused);
        std::thread::sleep(Duration::from_millis(80));
        let after_pause = daemon.frames.lock().unwrap().len();
        assert_eq!(after_pause, pause_index + 1, "paused means silence");

        // Seek to 0.5 s while paused: a flush at exactly 24000, then audio
        // from 24000 once playback resumes.
        playback.seek(0.5);
        daemon.wait_for(|frames| frames.iter().skip(after_pause).any(|frame| frame.kind == 1));
        let after_seek = daemon.frames.lock().unwrap().clone();
        let seek_index = after_seek
            .iter()
            .enumerate()
            .skip(after_pause)
            .find(|(_, frame)| frame.kind == 1)
            .map(|(index, _)| index)
            .expect("seek flush");
        assert_eq!(after_seek[seek_index].position, 24_000);
        assert!(
            !after_seek[..seek_index]
                .iter()
                .skip(after_pause)
                .any(|frame| frame.kind == 0)
        );

        playback.play();
        daemon.wait_for(|frames| {
            frames
                .iter()
                .skip(seek_index + 1)
                .any(|frame| frame.kind == 0)
        });
        let resumed = daemon.frames.lock().unwrap().clone();
        let first_after_seek = resumed
            .iter()
            .skip(seek_index + 1)
            .find(|frame| frame.kind == 0)
            .copied()
            .expect("audio after resume");
        assert_eq!(
            first_after_seek.position, 24_000,
            "resume must continue at the seek target, not the old position"
        );
        assert!(
            resumed[seek_index + 1..]
                .iter()
                .filter(|frame| frame.kind == 0)
                .all(|frame| frame.position >= 24_000)
        );

        // Stop rewinds to zero with a final flush.
        playback.stop();
        daemon.wait_for(|frames| {
            frames
                .iter()
                .skip(seek_index + 1)
                .any(|frame| frame.kind == 1 && frame.position == 0)
        });
        assert_eq!(playback.state(), PlaybackState::Stopped);
        drop(playback);
    }

    /// A paused session must outlive the daemon's idle window. Version 1 has
    /// no keepalive frame kind, and `PCM_STREAM_IDLE_TIMEOUT` reaps a session
    /// that sends no complete frame for 10 s; the sender repeats a flush at
    /// the position already flushed, which drops an empty queue and re-bases
    /// the timeline there — inaudible, but a complete frame on the wire.
    ///
    /// The mock's idle window is 400 ms and the short keepalive is 100 ms, so
    /// a silent-but-live session survives 1.6 s of no audio by forty-fold
    /// margin in the wrong direction for a broken sender.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_PLAYBACK_KEEPALIVE=1` stops the repeat,
    /// the mock's idle window expires, and the first assertion goes red.
    #[cfg(unix)]
    #[test]
    fn a_paused_session_is_kept_alive_past_the_daemons_idle_window() {
        let dir = mock::TempDir::new("playback-keepalive");
        // 40 ms per chunk keeps the track mid-play when the pause lands (the
        // fixture is six chunks) and leaves the 400 ms window far above the
        // chunk cadence, so only a silent sender can trip it.
        let daemon =
            mock::MockDaemon::start_with_idle(dir.path(), 40, Some(Duration::from_millis(400)));
        let path = stereo_fixture();
        let playback = Playback::open_with(
            &path,
            &daemon.path,
            48_000,
            &RenderCfg::with_defaults(),
            Duration::from_millis(100),
        )
        .expect("open playback session");

        playback.play();
        daemon.wait_for(|frames| frames.iter().filter(|frame| frame.kind == 0).count() >= 2);
        playback.pause();
        daemon.wait_for(|frames| frames.iter().any(|frame| frame.kind == 1));
        let paused = daemon.frames.lock().unwrap().clone();
        let pause_index = paused
            .iter()
            .position(|frame| frame.kind == 1)
            .expect("pause flush");
        let pause_position = paused[pause_index].position;
        let flushes_at_pause = paused.iter().filter(|frame| frame.kind == 1).count();

        std::thread::sleep(Duration::from_millis(1600));
        assert!(
            !daemon.closed(),
            "the daemon reaped a paused session that sent no keepalive"
        );
        let flushes_after = daemon
            .frames
            .lock()
            .unwrap()
            .iter()
            .filter(|frame| frame.kind == 1)
            .count();
        assert!(
            flushes_after > flushes_at_pause,
            "no keepalive flush arrived during 1.6 s of silence"
        );

        // Resume: audio continues from the pause position, and the session
        // never failed.
        playback.play();
        daemon.wait_for(|frames| {
            frames
                .iter()
                .skip(pause_index + 1)
                .any(|frame| frame.kind == 0)
        });
        let resumed = daemon.frames.lock().unwrap().clone();
        let first_after_pause = resumed
            .iter()
            .skip(pause_index + 1)
            .find(|frame| frame.kind == 0)
            .copied()
            .expect("audio after resume");
        assert_eq!(first_after_pause.position, pause_position);
        assert_eq!(playback.error(), None);
        drop(playback);
    }

    /// The preview chain is telemetry-only now: it runs on a copy so the
    /// limiter readings describe the level path a file render would carry,
    /// while the samples sent to the daemon stay uncolored. Readings are
    /// published only while a display is watching; hidden, the chain is
    /// skipped and the lock-free cells stay empty. The TruePeak tab consumes
    /// the same reading through [`LimiterDisplay`], so this test also pins the
    /// ballistic route.
    #[cfg(unix)]
    #[test]
    fn playback_limiter_telemetry_is_published_only_while_a_display_watches() {
        let dir = mock::TempDir::new("playback-telemetry");
        let daemon = mock::MockDaemon::start(dir.path(), 2);
        let path = stereo_fixture();
        // The fixture is a 440 Hz tone at 0.125 amplitude; a -30 dBTP ceiling
        // forces real gain reduction, so pre, GR and post all move.
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -30.0;
        let playback =
            Playback::open(&path, &daemon.path, 48_000, &cfg).expect("open playback session");

        // Hidden display: play several chunks, then nothing may have been
        // published for the meter thread to consume.
        playback.play();
        daemon.wait_for(|frames| frames.iter().filter(|frame| frame.kind == 0).count() >= 4);
        std::thread::sleep(Duration::from_millis(50));
        let off = playback.meters().limiter().take();
        assert_eq!(off.blocks, 0, "an unwatched audition published telemetry");
        assert_eq!(off.pre_tp_lin, [0.0, 0.0], "unwatched pre-TP is not zero");

        // Visible display: the sender enables the post-limiter detector and
        // publishes one reading per processed chunk.
        playback.set_meter_watched(true);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut reading = abras_core::meter::LimiterReading::default();
        while std::time::Instant::now() < deadline {
            reading = playback.meters().limiter().take();
            if reading.blocks > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            reading.blocks > 0,
            "no telemetry arrived while the display was watching"
        );
        assert!(
            reading.pre_tp_lin.iter().any(|v| *v > 0.0),
            "the pre-limiter true peak never arrived: {:?}",
            reading.pre_tp_lin
        );
        assert!(
            reading.gr_db.iter().any(|v| *v > 1.0),
            "a -30 dBTP ceiling on a 0.125-peak tone must reduce gain: {:?}",
            reading.gr_db
        );
        assert!(
            reading.post_tp_lin.iter().any(|v| *v > 0.0),
            "the post-limiter true peak never arrived: {:?}",
            reading.post_tp_lin
        );

        // The GUI's consume step, at the wall-clock interval it uses.
        let mut display = LimiterDisplay::default();
        display.consume(&reading, 1.0 / 60.0);
        assert!(
            display.input[0].db() > abras_core::meter::PPM_FLOOR_DB,
            "the input bank stayed at its floor: {} dB",
            display.input[0].db()
        );
        assert!(
            display.max_reduction_db() > 1.0,
            "the max-GR latch did not record the reduction: {} dB",
            display.max_reduction_db()
        );

        // Hiding the display switches the extra detector back off. One chunk
        // that sampled the watcher before this store may already be in flight,
        // and the sender's chunk cadence is paced by the daemon and the
        // scheduler, not by a fixed wall-clock interval; synchronize on the
        // sender's chunk boundary instead of sleeping a guessed duration. The
        // position store is SeqCst and follows every publish, so once the
        // position has passed the value read here, any in-flight publish is
        // already visible to `take`.
        playback.set_meter_watched(false);
        let chunk_s = PCM_CHUNK_FRAMES as f64 / 48_000.0;
        let hidden_at = playback.position_seconds();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while playback.position_seconds() < hidden_at + 0.5 * chunk_s
            && playback.state() != PlaybackState::Ended
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the sender stopped advancing before the in-flight chunk finished"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // The in-flight chunk, if any, has now published; drain it.
        let _ = playback.meters().limiter().take();
        // One more boundary: this chunk sampled the hidden state, so it must
        // publish nothing. An ended track cannot publish again either.
        let after_flight = playback.position_seconds();
        while playback.state() != PlaybackState::Ended
            && playback.position_seconds() < after_flight + 0.5 * chunk_s
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the sender stopped advancing while waiting for a post-hide chunk"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let quiet = playback.meters().limiter().take();
        assert_eq!(
            quiet.blocks, 0,
            "telemetry kept publishing after the display was hidden"
        );
        drop(playback);
    }

    /// R2-2: the bytes on the PCM socket are the decoded track, not a
    /// pre-gained/pre-limited version of it. The daemon owns gain, limiting
    /// and the spatial render, and the dry side of A/B must hear the track
    /// itself — so a configuration with -12 dB output gain and a -30 dBTP
    /// limiter must still put the untouched decode on the wire.
    #[cfg(unix)]
    #[test]
    fn the_daemon_receives_uncolored_pcm() {
        let dir = mock::TempDir::new("playback-uncolored");
        let daemon = mock::MockDaemon::start(dir.path(), 2);
        let path = stereo_fixture();
        let mut cfg = RenderCfg::with_defaults();
        cfg.output_gain_db = -12.0;
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -30.0;
        let playback =
            Playback::open(&path, &daemon.path, 48_000, &cfg).expect("open playback session");
        playback.play();
        daemon.wait_for(|frames| frames.iter().filter(|frame| frame.kind == 0).count() >= 2);
        playback.pause();

        let sent = daemon.audio_samples();
        assert!(!sent.is_empty(), "no audio reached the daemon");
        let mut source = TrackSource::open(&path).expect("reopen the fixture");
        let mut decoded = Vec::new();
        let mut block = Vec::new();
        while decoded.len() < sent.len() {
            let frames = source
                .next_block(&mut block, PCM_CHUNK_FRAMES)
                .expect("decode the fixture");
            if frames == 0 {
                break;
            }
            decoded.extend_from_slice(&block);
        }
        assert!(
            decoded.len() >= sent.len(),
            "the fixture decoded shorter than the wire capture"
        );
        for (index, (got, want)) in sent.iter().zip(&decoded).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "sample {index} was colored before the daemon: got {got}, want {want}"
            );
        }
        drop(playback);
    }
}
