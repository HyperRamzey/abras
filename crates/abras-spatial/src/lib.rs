//! Atmos / TrueHD ingest and the non-coloring object bus.
//!
//! This crate is the seam the CLI and the GUI share:
//!
//! 1. **Container ingest.** Matroska (`.mka`/`.mkv`) is detected by EBML magic
//!    or extension and demuxed with ffmpeg to a private TrueHD elementary
//!    stream. The installed plugins parse elementary streams, not EBML: handed
//!    a raw `.mka` they decode ~0.755 s and stop
//!    (`restart_sync_word must be 0x31EA…`). Every other container (MP4/MOV,
//!    MPEG-TS, …) is demuxed the same way, taking the caller's audio-relative
//!    `--stream`/`AtmosOptions::stream` index and keeping its own codec
//!    (`-c copy`), so E-AC-3 in MP4 reaches the plugin without a manual
//!    pre-extraction step.
//! 2. **Decode.** The plugin is driven in 64 KiB chunks; the caller's
//!    [`DecodeSink`] sees the decoded frames exactly as the plugin returned
//!    them and, when it asks for the bus, the canonical bus:
//!    the untouched decoded bed as `f64` (`i32 / 2^23`, no gain, no
//!    normalization, no limiter), every OAMD event with its exact position /
//!    size / gain, and an order-7 HOA encoding (`eval_sh_order7`, ACN/N3D,
//!    amplitude `10^(gain_db/20)`) of the object channels.
//! 3. **Explicit renders.** [`render_bed`] pans objects onto the 7.1.4/9.1.6
//!    speaker layouts (unity bed gains, the same `pan_object` law the CLI used);
//!    [`render_hoa7_bus`] streams the same canonical HOA bus to the caller
//!    (the CLI writes it as a 64-channel f32 WAV); [`render_hoa7_binaural`] is
//!    the optional binaural convenience step (snowman / BEM / SOFA head) — it
//!    is never the library default.
//!
//! Nothing in the ingest or bus stage applies HRTF, room, EQ, limiter,
//! loudness matching, resampling or extra quantization. Only the caller's
//! downstream pipeline colors the sound.
//!
//! SABOTAGE switches (env-gated, affirmative values `1`/`true`). The CLI's
//! integration harness spawns the real binary, so these are honored by
//! non-test builds too; `0`, an empty value or an unset variable disables them.
//! - `ABRAS_SABOTAGE_SPATIAL_TRUNCATE` adds `-t 1` to the demux, reproducing the
//!   0.755 s mis-parse; the container-vs-raw parity test must go red under it.
//! - `ABRAS_SABOTAGE_SPATIAL_NO_CONTAINER_EXTRACT` skips the generic container
//!   demux and hands the container bytes to the plugin (the pre-fix
//!   behaviour); the MP4/E-AC-3 demux test and bus run must go red under it.
//! - `ABRAS_SABOTAGE_SPATIAL_BUS_COLOR` injects a -6.02 dB normalization into the
//!   HOA bus; the transparency test must go red under it.
//! - `ABRAS_SABOTAGE_SPATIAL_DROP_EVENTS` counts zero OAMD events, reproducing
//!   the report bug where only bus sinks counted; the event-count test must go
//!   red under it.
//! - `ABRAS_SABOTAGE_SPATIAL_BUS_IGNORE_CANCEL` makes the hoa7-bus run ignore
//!   `HoaBusSink::cancelled`; the cancellation/cleanup test must go red.
//! - `ABRAS_SABOTAGE_PAN_CACHE` skips the object-state version bump.
//! - `ABRAS_SABOTAGE_HOA7_RETAIN` skips the HOA7 output drain.
//! - `ABRAS_SABOTAGE_SPATIAL_EMPTY_INTRO` restores the pre-fix `?` on an intro
//!   block before any object binds; the intro-block test must go red under it.
//!
//! Unit-test-only switches (compiled into this crate's test binary only, each
//! with a production twin that returns `false`, so a shipped library never
//! reads their environment): `ABRAS_SABOTAGE_SPATIAL_WAV_ABANDON`,
//! `ABRAS_SABOTAGE_SPATIAL_SPREAD_UNBOUND`,
//! `ABRAS_SABOTAGE_SPATIAL_SPREAD_ORDER`, `ABRAS_SABOTAGE_SPATIAL_NO_OBJECTS_OK`,
//! `ABRAS_SABOTAGE_SPATIAL_NAN_POS`, `ABRAS_SABOTAGE_SPATIAL_PCM_WRAP`,
//! `ABRAS_SABOTAGE_SPATIAL_PAN_SLOT_ORDER` (re-emits the bed sorted by WFX slot,
//! the contract the old `ObjectPanner::pan` doc claimed),
//! `ABRAS_SABOTAGE_SPATIAL_BUS_MASK` (declares a speaker mask on the 64-channel
//! ACN bus), `ABRAS_SABOTAGE_PAN_MIX_DROP_OBJECT` (drops object 0 from the GPU
//! mix, so the CUDA pan and HOA-encode parity tests go red).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub use abras_bridge::ObjectEvent;
use abras_bridge::{BridgeHost, ChannelLabel, CoordinateFormat, DecodedBatch, MetadataFrame};
use abras_core::pipeline::{ObjectHoaRenderer, ObjectHoaSource};

pub use abras_pan::Layout;

pub const PCM24_FULL_SCALE: f64 = 8_388_608.0;
pub const HOA_ORDER: usize = abras_core::hoa::HOA_ORDER;
pub const HOA_CHANNELS: usize = abras_core::hoa::HOA_CH;

const CHUNK_BYTES: usize = 64 * 1024;
const HEAD_BYTES: usize = 64 * 1024;
const EBML_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed refusals from the ingest seam: a container without an object stream,
/// a missing ffmpeg/ffprobe or plugin, a failed extraction, or a decode that
/// stops mid-stream. Never a silent fallback or a truncated decode.
#[derive(Debug)]
pub enum AtmosError {
    Io {
        path: PathBuf,
        detail: String,
    },
    Probe {
        src: PathBuf,
        detail: String,
    },
    NoObjectStream {
        src: PathBuf,
        /// Codec names of every audio stream in container order.
        audio: Vec<String>,
    },
    /// The caller asked for an audio-relative stream the container does not
    /// have (`--stream N` out of range).
    StreamOutOfRange {
        src: PathBuf,
        stream: usize,
        /// Codec names of every audio stream in container order.
        audio: Vec<String>,
    },
    Extract {
        src: PathBuf,
        detail: String,
    },
    EmptyExtract {
        src: PathBuf,
        stream: usize,
    },
    /// No plugin, or no plugin claims the stream and the codec is unknown.
    Bridge {
        detail: String,
    },
    /// A mid-stream decode failure (plugin error, layout change, bad PCM).
    Decode {
        detail: String,
    },
    /// The stream decoded zero frames.
    NoFrames,
    /// No metadata binds any audio channel to an OAMD object.
    NoObjects,
    /// The sink asked to stop; the caller removes its partial output.
    Cancelled,
    /// The order-7 bus cannot carry an OAMD size/spread without inventing a
    /// spread law; the `size` stays exact on the events and the HOA slice is
    /// left empty.
    Spread {
        id: u32,
        size: [f64; 3],
    },
    /// A head-model or render configuration refusal.
    Refusal {
        detail: String,
    },
}

impl std::fmt::Display for AtmosError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, detail } => write!(f, "cannot access {}: {detail}", path.display()),
            Self::Probe { src, detail } => write!(f, "cannot inspect {}: {detail}", src.display()),
            Self::NoObjectStream { src, audio } => {
                write!(f, "{} carries no TrueHD/MLP object stream", src.display())?;
                if audio.is_empty() {
                    write!(f, " (no audio streams)")
                } else {
                    write!(f, "; audio streams: {}", audio.join(", "))
                }
            }
            Self::StreamOutOfRange { src, stream, audio } => {
                write!(f, "{} has no audio stream 0:a:{stream}", src.display())?;
                if audio.is_empty() {
                    write!(f, " (no audio streams)")
                } else {
                    write!(f, "; audio streams: {}", audio.join(", "))
                }
            }
            Self::Extract { src, detail } => write!(
                f,
                "ffmpeg could not demux an audio stream from {}: {detail}",
                src.display()
            ),
            Self::EmptyExtract { src, stream } => write!(
                f,
                "ffmpeg wrote no data for audio stream 0:a:{stream} of {}",
                src.display()
            ),
            Self::Bridge { detail } => f.write_str(detail),
            Self::Decode { detail } => write!(f, "bridge decode error: {detail}"),
            Self::NoFrames => f.write_str("the bridge decoded no frames from this stream"),
            Self::NoObjects => f.write_str(
                "the stream carries no OAMD object channels to render (no metadata binds \
                 any audio channel to an object)",
            ),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Spread { id, size } => write!(
                f,
                "object {id} carries OAMD size [{:.3}, {:.3}, {:.3}]; the order-7 bus does \
                 not implement spread/focus — the size is preserved on the events, but the \
                 HOA slice is refused rather than collapsed to a point source",
                size[0], size[1], size[2]
            ),
            Self::Refusal { detail } => f.write_str(detail),
        }
    }
}

impl std::error::Error for AtmosError {}

pub type Result<T> = std::result::Result<T, AtmosError>;

// ---------------------------------------------------------------------------
// Options and stream description
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct AtmosOptions {
    /// Directory the bridge plugins are loaded from.
    pub bridge_dir: PathBuf,
    /// Directory for the extracted elementary stream. `None` uses the input
    /// file's parent. The temp file deletes itself on success and on refusal.
    pub work_dir: Option<PathBuf>,
    /// Audio-relative stream index (`-map 0:a:<stream>`, the CLI's `--stream`)
    /// used when a container has to be demuxed. Raw elementary streams carry
    /// exactly one stream and ignore it.
    pub stream: usize,
}

impl Default for AtmosOptions {
    fn default() -> Self {
        Self {
            bridge_dir: PathBuf::from(abras_bridge::DEFAULT_BRIDGE_DIR),
            work_dir: None,
            stream: 0,
        }
    }
}

/// One plugin that loaded, and the codecs it claims, for a UI capability panel.
#[derive(Clone, Debug)]
pub struct BridgeProbe {
    pub dir: PathBuf,
    pub usable: bool,
    pub plugins: Vec<PathBuf>,
    pub codecs: Vec<ProbeCodec>,
    pub failures: Vec<(PathBuf, String)>,
    /// The loader's own absence sentence when `usable` is false.
    pub absence: String,
}

#[derive(Clone, Debug)]
pub struct ProbeCodec {
    pub codec: String,
    pub plugin: PathBuf,
    pub family: String,
    pub default_mode: String,
}

/// Probe a plugin directory without decoding anything. An empty or missing
/// directory is an honest absence, never a load error.
pub fn probe(bridge_dir: &Path) -> BridgeProbe {
    let host = BridgeHost::probe(bridge_dir);
    BridgeProbe {
        dir: host.dir().to_path_buf(),
        usable: !host.is_empty(),
        plugins: host
            .plugins()
            .iter()
            .map(|p| p.path().to_path_buf())
            .collect(),
        codecs: host
            .codecs()
            .into_iter()
            .map(|c| ProbeCodec {
                codec: c.codec,
                plugin: c.plugin,
                family: c.family,
                default_mode: c.default_mode,
            })
            .collect(),
        failures: host
            .failures()
            .iter()
            .map(|(path, e)| (path.clone(), e.to_string()))
            .collect(),
        absence: host.absence_message(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemuxInfo {
    /// Container family the stream was demuxed from (`matroska`, `mp4`, …).
    pub container: String,
    /// Audio-relative stream index (`-map 0:a:<stream>`).
    pub stream: usize,
    pub codec: String,
    pub elementary_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct StreamInfo {
    pub sample_rate: u32,
    pub channels: u32,
    pub channel_labels: Vec<ChannelLabel>,
    pub plugin: PathBuf,
    pub codec: String,
    pub coordinate_format: CoordinateFormat,
    pub demux: Option<DemuxInfo>,
}

#[derive(Clone, Debug)]
pub struct DecodeReport {
    pub frames: u64,
    /// Interleaved samples handed to the sink.
    pub samples: u64,
    pub oamd_frames: u64,
    pub object_events: u64,
    pub plugin: PathBuf,
    pub codec: String,
    pub demux: Option<DemuxInfo>,
    pub coordinate_format: CoordinateFormat,
}

/// Everything needed to rebuild the CLI sidecar for one decoded frame, in the
/// plugin's own field order.
#[derive(Clone, Debug)]
pub struct FrameRecord {
    pub sample_rate: u32,
    pub sample_count: u32,
    pub channel_count: u32,
    pub channel_labels: Vec<ChannelLabel>,
    pub drc_gain: f32,
    pub drc_ramp_duration: u32,
    pub dialogue_level: Option<i8>,
    pub is_new_segment: bool,
    pub metadata: Vec<MetadataFrame>,
}

impl FrameRecord {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "sample_rate": self.sample_rate,
            "sample_count": self.sample_count,
            "channel_count": self.channel_count,
            "channel_labels": self
                .channel_labels
                .iter()
                .map(|&l| abras_bridge::channel_label_name(l))
                .collect::<Vec<_>>(),
            "drc_gain": self.drc_gain,
            "drc_ramp_duration": self.drc_ramp_duration,
            "dialogue_level": self.dialogue_level,
            "is_new_segment": self.is_new_segment,
            "metadata": self.metadata.iter().map(|m| serde_json::json!({
                "sample_pos": m.sample_pos,
                "ramp_duration": m.ramp_duration,
                "events": m.events.iter().map(|e| serde_json::json!({
                    "id": e.id,
                    "sample_pos": e.sample_pos,
                    "has_pos": e.has_pos,
                    "pos": e.pos,
                    "gain_db": e.gain_db,
                    "size": e.size,
                    "ramp_duration": e.ramp_duration,
                })).collect::<Vec<_>>(),
                "object_channels": m.object_channels.iter().map(|o| serde_json::json!({
                    "id": o.id,
                    "channel": o.channel,
                })).collect::<Vec<_>>(),
                "channel_gains": m.channel_gains.iter().map(|g| serde_json::json!({
                    "channel": g.channel,
                    "gain_db": g.gain_db,
                })).collect::<Vec<_>>(),
                "name_updates": m.name_updates.iter().map(|n| serde_json::json!({
                    "id": n.id,
                    "name": n.name,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    }
}

// ---------------------------------------------------------------------------
// The decoded block and the sink contract
// ---------------------------------------------------------------------------

/// One decoded frame, exactly as the plugin returned it, plus the canonical
/// bus slices when the sink asked for them.
///
/// `pcm` is the plugin's 24-bit-scale `i32` PCM. `events` repeats every OAMD
/// event of this frame with its exact position, size and gain, always. When
/// the sink asked for the bus, `bed` is the same audio as `f64` divided by
/// `2^23` — exact, unity, untouched — and `hoa` is the order-7 ACN/N3D
/// encoding of every object-bound channel, 64 interleaved channels per sample;
/// `hoa` is empty with `spread` set when a bound (audio-carrying) object
/// carries a size.
pub struct DecodedBlock<'a> {
    pub sample_rate: u32,
    pub sample_count: u32,
    pub channel_count: u32,
    pub pcm: &'a [i32],
    pub channel_labels: &'a [ChannelLabel],
    pub metadata: &'a [MetadataFrame],
    pub drc_gain: f32,
    pub drc_ramp_duration: u32,
    pub dialogue_level: Option<i8>,
    pub is_new_segment: bool,
    pub bed: &'a [f64],
    pub events: &'a [ObjectEvent],
    pub hoa: &'a [f64],
    pub spread: Option<u32>,
}

impl DecodedBlock<'_> {
    pub fn record(&self) -> FrameRecord {
        FrameRecord {
            sample_rate: self.sample_rate,
            sample_count: self.sample_count,
            channel_count: self.channel_count,
            channel_labels: self.channel_labels.to_vec(),
            drc_gain: self.drc_gain,
            drc_ramp_duration: self.drc_ramp_duration,
            dialogue_level: self.dialogue_level,
            is_new_segment: self.is_new_segment,
            metadata: self.metadata.to_vec(),
        }
    }
}

/// One per-file consumer. [`decode_file`] drives the plugin and the demux; the
/// sink only consumes what it was asked for.
pub trait DecodeSink {
    fn begin(&mut self, info: &StreamInfo) -> Result<()>;
    fn block(&mut self, block: &DecodedBlock<'_>) -> Result<()>;
    fn finish(&mut self, report: &DecodeReport) -> Result<()>;
    /// The canonical bus (`bed`, `events`, `hoa`). A CLI WAV writer returns
    /// `false` and pays no HOA cost.
    fn wants_bus(&self) -> bool {
        false
    }
    /// Cooperative stop, checked once per decoded frame.
    fn cancelled(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// Sabotage switches
// ---------------------------------------------------------------------------

/// Form C reader: present only in unit-test and `test-support` builds. Every caller is
/// cfg-split, so a default release build has neither the read nor any `ABRAS_SABOTAGE_*`
/// literal from this crate.
#[cfg(any(test, feature = "test-support"))]
fn sabotage_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// Truncate the demuxed object list (`-t 1`), reproducing the pre-fix
/// first-object-only read. Form C: the reader and its literal exist only in
/// unit-test and `test-support` builds; the default release twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn truncate_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_TRUNCATE"))
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn truncate_sabotage() -> bool {
    false
}

/// Hand non-Matroska containers straight to the plugin, the pre-fix behaviour
/// where an MP4/E-AC-3 input failed with "the bridge decoded no frames".
/// Proves the MP4 demux test and the real-media bus run discriminate the
/// container demux. Form C: reader and literal only in unit-test and
/// `test-support` builds; the default release twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn container_extract_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_NO_CONTAINER_EXTRACT"))
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn container_extract_sabotage() -> bool {
    false
}

/// -6.02 dB normalization injected into the HOA bus. Proves the transparency
/// test discriminates a colored bus.
#[cfg(test)]
fn bus_color_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_BUS_COLOR"))
}

#[cfg(not(test))]
#[inline]
fn bus_color_sabotage() -> bool {
    false
}

/// Zero the per-frame OAMD event count, reproducing the bug where a render
/// path counted events only when its sink had asked for the bus. Proves the
/// event-count test discriminates that regression.
#[cfg(test)]
fn drop_events_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_DROP_EVENTS"))
}

#[cfg(not(test))]
#[inline]
fn drop_events_sabotage() -> bool {
    false
}

/// The hoa7-bus run ignores its sink's cancellation, reproducing the bug where
/// a cancelled bus render kept decoding to EOF. Proves the cancellation and
/// cleanup test discriminates it. Form C: reader and literal only in unit-test
/// and `test-support` builds; the default release twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn bus_ignore_cancel_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_BUS_IGNORE_CANCEL"))
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn bus_ignore_cancel_sabotage() -> bool {
    false
}

/// Restore the pre-fix `?` on `mono_tracks_into` in `Hoa7Run::block`, so a
/// valid intro block with no bound object fails again and the regression test
/// goes red. The direct `mono_tracks_into` error is intentionally unchanged.
#[cfg(test)]
fn empty_intro_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_EMPTY_INTRO"))
}

#[cfg(not(test))]
#[inline]
fn empty_intro_sabotage() -> bool {
    false
}

/// Every OAMD event of one frame, counted the one way all three report paths
/// use. `DecodedBlock::events` is filled unconditionally, so this is the same
/// number the sink saw, whether or not it asked for the bus.
fn count_object_events(metadata: &[MetadataFrame]) -> u64 {
    if drop_events_sabotage() {
        return 0;
    }
    metadata.iter().map(|m| m.events.len() as u64).sum()
}

#[cfg(test)]
fn pan_cache_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_PAN_CACHE"))
}

#[cfg(not(test))]
#[inline]
fn pan_cache_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_PAN_SLOT_ORDER=1|true`: re-emit
/// [`ObjectPanner::pan`]'s bed sorted by WFX slot instead of the layout's own
/// speaker order — the contract the old doc claimed. Proves
/// `directional_object_bed_index_follows_layout_order_not_slot_order` and
/// `bed_sink_receives_blocks_in_layout_speaker_order` discriminate the bed
/// order instead of only checking the slot table.
#[cfg(test)]
fn pan_slot_order_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_PAN_SLOT_ORDER"))
}

#[cfg(not(test))]
#[inline]
fn pan_slot_order_sabotage() -> bool {
    false
}

/// Test-only: object index the GPU object mix must drop, or `-1` for the real
/// mix. The production twin is the constant `-1`, so a shipped library never
/// reads this environment; the CUDA pan and HOA-encode parity tests must go
/// red under `ABRAS_SABOTAGE_PAN_MIX_DROP_OBJECT=1`.
#[cfg(all(test, feature = "cuda"))]
fn pan_mix_skip_object() -> i32 {
    if sabotage_flag("ABRAS_SABOTAGE_PAN_MIX_DROP_OBJECT") {
        0
    } else {
        -1
    }
}

#[cfg(all(not(test), feature = "cuda"))]
fn pan_mix_skip_object() -> i32 {
    -1
}

#[cfg(test)]
fn hoa7_retain_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_HOA7_RETAIN"))
}

#[cfg(not(test))]
#[inline]
fn hoa7_retain_sabotage() -> bool {
    false
}

// --- Unit-test-only legs ---------------------------------------------------
// Each leg below exists only in this crate's test binary; the `cfg(not(test))`
// twin is the shipped build's answer (`false`, never a `getenv`).

/// `ABRAS_SABOTAGE_SPATIAL_WAV_ABANDON=1|true`: keep an abandoned bus WAV on
/// disk, the pre-fix behaviour. Red leg for
/// `abandoned_bus_writer_leaves_no_partial_wav`.
#[cfg(test)]
fn wav_abandon_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_WAV_ABANDON"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn wav_abandon_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_SPREAD_UNBOUND=1|true`: refuse a sized object that
/// has no channel binding, the pre-fix behaviour where an object that carries
/// no audio could fail the whole bus. Red leg for
/// `sized_unbound_objects_do_not_refuse_a_valid_bus`.
#[cfg(test)]
fn spread_unbound_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_SPREAD_UNBOUND"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn spread_unbound_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_SPREAD_ORDER=1|true`: report the highest sized
/// object id instead of the lowest, a deterministic stand-in for the pre-fix
/// `HashMap` iteration order. Red leg for
/// `spread_refusal_names_the_lowest_sized_object_id`.
#[cfg(test)]
fn spread_order_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_SPREAD_ORDER"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn spread_order_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_NO_OBJECTS_OK=1|true`: treat a stream that never
/// binds an object to a channel as a successful render of zero objects, the
/// pre-fix `render_hoa7_binaural` behaviour. Red leg for
/// `every_explicit_render_refuses_a_stream_with_no_bound_object`.
#[cfg(test)]
fn no_objects_ok_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_NO_OBJECTS_OK"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn no_objects_ok_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_NAN_POS=1|true`: accept a non-finite OAMD position
/// into object state, the pre-fix behaviour where NaN reached the HOA encoder
/// and poisoned all 64 channels. Red leg for
/// `non_finite_object_positions_are_refused_before_they_poison_the_bus`.
#[cfg(test)]
fn nan_pos_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_NAN_POS"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn nan_pos_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_PCM_WRAP=1|true`: compute a frame header's
/// interleaved length with the pre-fix `u32` product, so `65536 x 65536`
/// wraps to `0` and an empty PCM slice validates. Red leg for
/// `frame_pcm_length_uses_a_non_wrapping_product`. The call site is itself
/// `#[cfg(test)]`, so there is no shipped twin to read.
#[cfg(test)]
fn pcm_wrap_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_PCM_WRAP"))
}

// ---------------------------------------------------------------------------
// Frame integrity
// ---------------------------------------------------------------------------

/// Interleaved sample count for a frame header. The product is computed in
/// `usize` with `checked_mul`: the pre-fix `u32` product could wrap
/// (`65536 x 65536 == 0`), letting a frame whose PCM disagrees with its header
/// pass the length check.
fn frame_len(sample_count: u32, channel_count: u32) -> Option<usize> {
    #[cfg(test)]
    {
        if pcm_wrap_sabotage() {
            return Some(sample_count.wrapping_mul(channel_count) as usize);
        }
    }
    (sample_count as usize).checked_mul(channel_count as usize)
}

/// Refuse a frame whose PCM slice disagrees with its header. The stream loop,
/// the mono extractor, the HOA encoder and the panner all run this one check,
/// so a plugin cannot smuggle a short frame past one of them.
fn check_frame_pcm(pcm: &[i32], sample_count: u32, channel_count: u32) -> Result<()> {
    let expected = frame_len(sample_count, channel_count).ok_or_else(|| AtmosError::Decode {
        detail: format!("frame header {sample_count} samples x {channel_count} channels overflows"),
    })?;
    if pcm.len() != expected {
        return Err(AtmosError::Decode {
            detail: format!(
                "frame PCM has {} samples, header says {expected}",
                pcm.len()
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Object state and the canonical HOA encoder
// ---------------------------------------------------------------------------

/// One OAMD object's live state while a stream is decoded.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObjectState {
    /// Decoded channel carrying the object's audio, once metadata binds it.
    pub channel: Option<u32>,
    /// Internal direction (0 = front, `+` = left), as `abras-pan` uses.
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    /// Raw OAMD size triple, preserved exactly.
    pub size: [f64; 3],
    pub gain_db: f64,
    pub pan_version: u64,
}

/// Folds metadata into object state. A position update applies only when
/// `has_pos`; size and gain always apply. A position that yields a non-finite
/// direction is a typed `Decode` refusal: NaN in the tracker would poison
/// every channel of the order-7 bus (the panner, by contrast, silently
/// substitutes front centre, so the two render paths must not see one).
#[derive(Default)]
pub struct ObjectTracker {
    objects: HashMap<u32, ObjectState>,
}

impl ObjectTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn objects(&self) -> &HashMap<u32, ObjectState> {
        &self.objects
    }

    pub fn object(&self, id: u32) -> Option<&ObjectState> {
        self.objects.get(&id)
    }

    pub fn fold(&mut self, format: CoordinateFormat, metadata: &[MetadataFrame]) -> Result<()> {
        let sabotaged = pan_cache_sabotage();
        for m in metadata {
            for binding in &m.object_channels {
                self.objects.entry(binding.id).or_default().channel = Some(binding.channel);
            }
            for event in &m.events {
                let object = self.objects.entry(event.id).or_default();
                let mut changed = false;
                if event.has_pos {
                    let (azimuth_deg, elevation_deg) = match format {
                        CoordinateFormat::Cartesian => {
                            abras_pan::adm_cartesian_to_direction(event.pos)
                        }
                        CoordinateFormat::Polar => abras_pan::bridge_polar_to_direction(event.pos),
                    };
                    if (!azimuth_deg.is_finite() || !elevation_deg.is_finite())
                        && !nan_pos_sabotage()
                    {
                        return Err(AtmosError::Decode {
                            detail: format!(
                                "object {} carries a position [{}, {}, {}] that yields a \
                                 non-finite direction",
                                event.id, event.pos[0], event.pos[1], event.pos[2]
                            ),
                        });
                    }
                    if object.azimuth_deg != azimuth_deg || object.elevation_deg != elevation_deg {
                        object.azimuth_deg = azimuth_deg;
                        object.elevation_deg = elevation_deg;
                        changed = true;
                    }
                }
                if object.size != event.size {
                    object.size = event.size;
                    changed = true;
                }
                let gain_db = f64::from(event.gain_db);
                if object.gain_db != gain_db {
                    object.gain_db = gain_db;
                    changed = true;
                }
                if changed && !sabotaged {
                    object.pan_version += 1;
                }
            }
        }
        Ok(())
    }

    /// The order-7 bus has no spread law: a nonzero OAMD size on an object
    /// that actually carries audio (a bound channel) is refused rather than
    /// silently collapsed to a point source. An unbound object contributes no
    /// samples, so its size cannot reach the bus and must not fail the stream.
    /// The refusal names the lowest sized object id, so the report is
    /// deterministic.
    pub fn refuse_spread(&self) -> Result<()> {
        let mut ids: Vec<u32> = self.objects.keys().copied().collect();
        ids.sort_unstable();
        if spread_order_sabotage() {
            ids.reverse();
        }
        let consider_unbound = spread_unbound_sabotage();
        for id in ids {
            let object = &self.objects[&id];
            if object.channel.is_none() && !consider_unbound {
                continue;
            }
            if object.size.iter().any(|component| *component != 0.0) {
                return Err(AtmosError::Spread {
                    id,
                    size: object.size,
                });
            }
        }
        Ok(())
    }

    /// Deinterleave every object-bound channel of one frame into mono
    /// `[-1, 1]` tracks keyed by OAMD object id, in deterministic id order.
    /// Track buffers are reused across frames.
    pub fn mono_tracks_into(
        &self,
        pcm: &[i32],
        sample_count: u32,
        channel_count: u32,
        track_bufs: &mut HashMap<u32, Vec<f64>>,
    ) -> Result<Vec<u32>> {
        let channels = channel_count as usize;
        let samples = sample_count as usize;
        check_frame_pcm(pcm, sample_count, channel_count)?;
        let mut ids: Vec<u32> = self.objects.keys().copied().collect();
        ids.sort_unstable();
        let mut bound = Vec::new();
        for id in ids {
            let Some(channel) = self.objects[&id].channel else {
                continue;
            };
            let channel = channel as usize;
            if channel >= channels {
                return Err(AtmosError::Decode {
                    detail: format!(
                        "object {id} is bound to channel {channel}, but the frame has {channels}"
                    ),
                });
            }
            let track = track_bufs.entry(id).or_default();
            track.clear();
            track.reserve(samples);
            for sample in 0..samples {
                track.push(f64::from(pcm[sample * channels + channel]) / PCM24_FULL_SCALE);
            }
            bound.push(id);
        }
        if bound.is_empty() {
            return Err(AtmosError::NoObjects);
        }
        Ok(bound)
    }
}

/// How many objects the stream bound to a channel — the objects an explicit
/// render can actually render. A stream that never binds one is a typed
/// [`AtmosError::NoObjects`] refusal on every explicit render (bed, order-7
/// bus, binaural), never a successful run of silence.
fn rendered_object_count(tracker: &ObjectTracker) -> Result<u64> {
    let bound = tracker
        .objects()
        .values()
        .filter(|object| object.channel.is_some())
        .count() as u64;
    if bound == 0 && !no_objects_ok_sabotage() {
        return Err(AtmosError::NoObjects);
    }
    Ok(bound)
}

/// Object bindings in ascending id order: `(id, channel)` for every object the
/// metadata has bound to a decoded channel. A binding outside the frame is a
/// typed refusal naming the object, its channel and the frame width.
///
/// The ascending order is the accumulation order of both mix loops (CPU and
/// GPU): floating-point addition is not associative, so the sort is part of
/// the bit-exact contract, not a convenience.
fn object_bindings(tracker: &ObjectTracker, channels: usize) -> Result<Vec<(u32, usize)>> {
    let mut ids: Vec<u32> = tracker.objects.keys().copied().collect();
    ids.sort_unstable();
    let mut bindings = Vec::with_capacity(ids.len());
    for id in ids {
        let object = tracker.objects[&id];
        let Some(channel) = object.channel else {
            continue;
        };
        let channel = channel as usize;
        if channel >= channels {
            return Err(AtmosError::Decode {
                detail: format!(
                    "object {id} is bound to channel {channel}, but the frame has {channels}"
                ),
            });
        }
        bindings.push((id, channel));
    }
    Ok(bindings)
}

// ---------------------------------------------------------------------------
// Measured GPU dispatch gate
// ---------------------------------------------------------------------------

/// Measured crossover for the GPU bed mix: `objects × samples` below this stays
/// on the CPU body.
///
/// `object_pan_benchmark_table` (release, RTX 5070 / sm_120a, end-to-end
/// dispatch: gain/value staging + H2D + kernel + D2H) measured, in µs/op:
///
/// | objects | samples | 7.1.4 CPU/GPU | 9.1.6 CPU/GPU |
/// |---|---|---|---|
/// | 8 | 64 | 2.7/18.8 (0.14x) | 3.0/17.4 (0.17x) |
/// | 8 | 256 | 9.5/22.6 (0.42x) | 10.9/23.4 (0.47x) |
/// | 8 | 1024 | 37.1/55.6 (0.67x) | 43.2/49.5 (0.87x) |
/// | 8 | 4096 | 171.3/143.8 (1.19x) | 173.0/151.0 (1.15x) |
/// | 24 | 64 | 7.4/21.7 (0.34x) | 8.7/22.1 (0.39x) |
/// | 24 | 256 | 27.3/32.3 (0.84x) | 31.4/33.7 (0.93x) |
/// | 24 | 1024 | 109.1/81.8 (1.33x) | 124.5/97.4 (1.28x) |
/// | 24 | 4096 | 435.0/272.2 (1.60x) | 501.2/301.1 (1.66x) |
///
/// The smallest measured win is 24×1024 = 24,576 object-samples (1.28x); every
/// measured loss is at or below 8,192 (8×1024 = 0.67x/0.87x). 24,576 is the
/// gate, so an 8-object 1024-sample block — the shape the review flagged —
/// stays on the CPU.
#[cfg(feature = "cuda")]
const PAN_GPU_MIN_OBJECT_SAMPLES: usize = 24_576;

/// Measured crossover for the GPU HOA encode (same benchmark table, `hoa7`
/// rows). The eight-object shapes never win (8×4096 = 32,768 object-samples is
/// a 1.00x tie), and the 24-object shapes win from 24×1024 = 24,576 (1.57x)
/// upward (1.84x at 24×4096). The 24×256 cell (6,144; 1.06x) is inside the
/// noise band and is not treated as a win, hence the object floor as well.
///
/// Boundary re-probe (8×4096, the only losing shape near a tie), best-of-7
/// batch means on a loaded fleet: 1.190x and 1.096x (1-min loadavg 11.2/12.5 at
/// run start), against 1.00x in the table and 1.28x in one earlier loaded
/// rerun. It does not reproduce above 1.15x, so this gate deliberately keeps
/// 8×4096 on the CPU; flip it only on a stable >1.15x sample.
/// `bench_hoa_boundary_cell` reproduces the row (cpu, forced-gpu, prod, ratio,
/// bit-exact, load at start).
#[cfg(feature = "cuda")]
const HOA_GPU_MIN_OBJECTS: usize = 16;
#[cfg(feature = "cuda")]
const HOA_GPU_MIN_OBJECT_SAMPLES: usize = 24_576;

/// Whether the GPU bed mix is measured to beat the CPU body for this shape.
#[cfg(feature = "cuda")]
fn pan_gpu_eligible(objects: usize, samples: usize) -> bool {
    objects > 0 && samples > 0 && objects.saturating_mul(samples) >= PAN_GPU_MIN_OBJECT_SAMPLES
}

/// Whether the GPU HOA encode is measured to beat the CPU body for this shape.
#[cfg(feature = "cuda")]
fn hoa_encode_gpu_eligible(objects: usize, samples: usize) -> bool {
    objects >= HOA_GPU_MIN_OBJECTS
        && samples > 0
        && objects.saturating_mul(samples) >= HOA_GPU_MIN_OBJECT_SAMPLES
}

/// Test-only: dispatch the GPU mix below the measured crossover (the pre-gate
/// behaviour), so `dispatch_gate_keeps_losing_shapes_on_the_cpu` is shown red
/// before the gate counts. Shipped builds answer a constant, never `getenv`.
#[cfg(all(test, feature = "cuda"))]
fn pan_dispatch_always_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_PAN_DISPATCH_ALWAYS"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(all(not(test), feature = "cuda"))]
#[inline]
fn pan_dispatch_always_sabotage() -> bool {
    false
}

/// Test-only twin of [`pan_dispatch_always_sabotage`] for the HOA encode.
#[cfg(all(test, feature = "cuda"))]
fn hoa_dispatch_always_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_HOA_DISPATCH_ALWAYS"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(all(not(test), feature = "cuda"))]
#[inline]
fn hoa_dispatch_always_sabotage() -> bool {
    false
}

/// Accumulation depth handed to the HOA bed-encode kernel: all feeds in a
/// shipped build, one fewer under `ABRAS_SABOTAGE_HOA_BED_TERMS=1`.
///
/// The depth is a kernel-side knob (`abras_hoa_bed_encode`'s `terms`), so the
/// red leg perturbs device arithmetic — the staged SH rows and feed block are
/// untouched — and `hoa_encode_gpu_matches_cpu_bit_exact` is shown red before
/// its green counts. This replaces the retired `pan_mix` object-drop leg, which
/// no longer reaches the HOA encode after the backend switch.
#[cfg(all(test, feature = "cuda"))]
fn hoa_bed_terms_sabotage(n_feeds: usize) -> usize {
    if n_feeds > 1 && sabotage_flag("ABRAS_SABOTAGE_HOA_BED_TERMS") {
        n_feeds - 1
    } else {
        n_feeds
    }
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(all(not(test), feature = "cuda"))]
#[inline]
fn hoa_bed_terms_sabotage(n_feeds: usize) -> usize {
    n_feeds
}

/// Encode every object-bound channel of one block into the order-7 HOA bus
/// (ACN channel order, N3D normalization, `abras_core::hoa::eval_sh_order7`).
///
/// `out` is cleared then filled with `sample_count * 64` interleaved `f64`:
/// channel `c` of sample `n` is `sum_objects sample * 10^(gain_db/20) * Y_c`.
/// Positions, sizes and gains come from the tracker's exact state; no
/// normalization, no HRTF, no filtering.
///
/// With the `cuda` feature the mix runs through
/// [`abras_core::gpu_hoa::hoa_bed_encode`] (`abras_hoa_bed_encode` in
/// `hoa_bed_encode.cu`): each object's SH row is a weight row, the staged
/// `(pcm / 2^23) * gain` block is the feed row, and the kernel accumulates the
/// feeds in ascending order from `+0.0` — the same ordered multiply/add as
/// [`encode_hoa_block_cpu`], hence bit-identical. Shapes at or above the
/// measured crossover documented on the gate constants run the device; smaller
/// blocks run the CPU body and record that choice (with the shape) in
/// `cuda_report`. Any device refusal falls back to the bed encoder's CPU
/// reference and is recorded under `hoa-bed-encode`.
pub fn encode_hoa_block(
    tracker: &ObjectTracker,
    pcm: &[i32],
    sample_count: u32,
    channel_count: u32,
    out: &mut Vec<f64>,
) -> Result<()> {
    tracker.refuse_spread()?;
    let channels = channel_count as usize;
    let samples = sample_count as usize;
    check_frame_pcm(pcm, sample_count, channel_count)?;
    out.clear();
    out.resize(samples * HOA_CHANNELS, 0.0);
    if samples == 0 {
        return Ok(());
    }
    let sabotage_gain = if bus_color_sabotage() { 0.5 } else { 1.0 };
    let bindings = object_bindings(tracker, channels)?;
    #[cfg(feature = "cuda")]
    if !bindings.is_empty() && samples > 0 {
        if hoa_dispatch_always_sabotage() || hoa_encode_gpu_eligible(bindings.len(), samples) {
            if let Some(gpu) =
                encode_hoa_block_gpu(tracker, &bindings, pcm, samples, channels, sabotage_gain)
            {
                out.clear();
                out.extend_from_slice(&gpu);
                return Ok(());
            }
        } else {
            abras_core::cuda_report::record_cpu_fallback(
                "spatial-hoa-encode",
                format!(
                    "below the measured GPU crossover: objects={} samples={samples} \
                     objects*samples={} < {HOA_GPU_MIN_OBJECT_SAMPLES}",
                    bindings.len(),
                    bindings.len().saturating_mul(samples)
                ),
            );
        }
    }
    encode_hoa_block_cpu(
        tracker,
        &bindings,
        pcm,
        samples,
        channels,
        sabotage_gain,
        out,
    );
    Ok(())
}

/// CPU body of [`encode_hoa_block`]: objects in ascending id order, one
/// `row[c] += ((pcm / PCM24_FULL_SCALE) * gain) * Y_c` per object and sample.
///
/// Zero coefficients are multiplied, not skipped, while the GPU bed-encode
/// kernel skips exact-zero weights. For finite feeds the two are bit-identical:
/// adding `x * ±0.0` leaves a non-zero accumulator untouched, and a cell that
/// only ever sees zero products stays `+0.0` in both bodies (the sum of
/// opposite-signed zeros rounds to `+0.0`). `hoa_encode_gpu_matches_cpu_bit_exact`
/// pins a direction whose order-7 row contains exact zeros, so that equivalence
/// is compared, not assumed.
fn encode_hoa_block_cpu(
    tracker: &ObjectTracker,
    bindings: &[(u32, usize)],
    pcm: &[i32],
    samples: usize,
    channels: usize,
    sabotage_gain: f64,
    out: &mut [f64],
) {
    for &(id, channel) in bindings {
        let object = tracker.objects[&id];
        let gain = abras_pan::gain_db_to_linear(object.gain_db) * sabotage_gain;
        let y = abras_core::hoa::eval_sh_order7(
            object.azimuth_deg.to_radians(),
            object.elevation_deg.to_radians(),
        );
        for sample in 0..samples {
            let value = f64::from(pcm[sample * channels + channel]) / PCM24_FULL_SCALE * gain;
            let row = &mut out[sample * HOA_CHANNELS..(sample + 1) * HOA_CHANNELS];
            for (speaker, &coefficient) in y.iter().enumerate() {
                row[speaker] += value * coefficient;
            }
        }
    }
}

/// GPU dispatch of [`encode_hoa_block`] through the order-7 bed encoder:
/// the SH row of each object is a weight row, the staged
/// `(pcm / 2^23) * gain` block is the feed row, and `abras_hoa_bed_encode`
/// accumulates the feeds in ascending order from `+0.0`, exactly like
/// [`encode_hoa_block_cpu`].
///
/// Dispatch accounting lives in [`abras_core::gpu_hoa::hoa_bed_encode`]
/// (`hoa-bed-encode`: GPU call or CPU fallback with its reason). `None` here
/// means "use the CPU body": an empty object set, or a defensive length
/// mismatch from the device.
#[cfg(feature = "cuda")]
fn encode_hoa_block_gpu(
    tracker: &ObjectTracker,
    bindings: &[(u32, usize)],
    pcm: &[i32],
    samples: usize,
    channels: usize,
    sabotage_gain: f64,
) -> Option<Vec<f64>> {
    if bindings.is_empty() {
        return None;
    }
    let mut weights: Vec<[f64; HOA_CHANNELS]> = Vec::with_capacity(bindings.len());
    let mut feeds = Vec::with_capacity(bindings.len() * samples);
    for &(id, channel) in bindings {
        let object = tracker.objects[&id];
        let gain = abras_pan::gain_db_to_linear(object.gain_db) * sabotage_gain;
        weights.push(abras_core::hoa::eval_sh_order7(
            object.azimuth_deg.to_radians(),
            object.elevation_deg.to_radians(),
        ));
        for sample in 0..samples {
            feeds.push(f64::from(pcm[sample * channels + channel]) / PCM24_FULL_SCALE * gain);
        }
    }
    let terms = hoa_bed_terms_sabotage(weights.len());
    let bus = abras_core::gpu_hoa::hoa_bed_encode(&weights, &feeds, samples, terms);
    if bus.len() == samples * HOA_CHANNELS {
        Some(bus)
    } else {
        abras_core::cuda_report::record_cpu_fallback(
            "spatial-hoa-encode",
            format!(
                "device returned {} values, expected {} for {samples} samples x \
                 {HOA_CHANNELS} channels",
                bus.len(),
                samples * HOA_CHANNELS
            ),
        );
        None
    }
}

// ---------------------------------------------------------------------------
// Object panning onto the 7.1.4 / 9.1.6 beds
// ---------------------------------------------------------------------------

type PanCache = HashMap<u32, (u64, Vec<f64>)>;

#[cfg(test)]
thread_local! {
    /// `pan_object` recomputations on this thread — cache misses.
    static PAN_COMPUTE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn pan_compute_calls() -> usize {
    PAN_COMPUTE_CALLS.with(|calls| calls.get())
}

#[cfg(test)]
fn reset_pan_compute_calls() {
    PAN_COMPUTE_CALLS.with(|calls| calls.set(0));
}

/// Streams OAMD objects onto a fixed speaker layout with the `pan_object`
/// law, preserving each object's exact gain (no bed normalization).
pub struct ObjectPanner {
    layout: &'static Layout,
    cache: PanCache,
    current: Vec<f64>,
    bed: Vec<f64>,
}

impl ObjectPanner {
    pub fn new(layout: &'static Layout) -> Self {
        Self {
            layout,
            cache: HashMap::new(),
            current: Vec::new(),
            bed: Vec::new(),
        }
    }

    pub fn layout(&self) -> &'static Layout {
        self.layout
    }

    /// Capacity of the reused interleaved bed buffer. A steady-state stream
    /// never reallocates it.
    pub fn bed_capacity(&self) -> usize {
        self.bed.capacity()
    }

    fn gains_into(&mut self, id: u32, object: &ObjectState) {
        let entry = self.cache.entry(id).or_insert((u64::MAX, Vec::new()));
        let stale = entry.0 != object.pan_version || entry.1.len() != self.layout.speakers.len();
        if stale {
            #[cfg(test)]
            PAN_COMPUTE_CALLS.with(|calls| calls.set(calls.get() + 1));
            let mut gains = std::mem::take(&mut entry.1);
            abras_pan::pan_object_into(
                self.layout,
                object.azimuth_deg,
                object.elevation_deg,
                object.size,
                object.gain_db,
                &mut gains,
            );
            entry.1 = gains;
            entry.0 = object.pan_version;
        }
        self.current.clear();
        self.current.extend_from_slice(&entry.1);
    }

    /// Mix one decoded block onto the layout. Returns the interleaved bed:
    /// `sample_count * speakers` `f64` in `layout.speakers` order, cleared and
    /// refilled (capacity retained). That order is the layout's own, not
    /// ascending WFX slot order: `LAYOUT_916` is orender's yaml order, where
    /// `FWL` sits at bed index 4 while its ascending-slot position is 12, so a
    /// consumer that sorts the bed by slot gets a scrambled 3D image. Each
    /// object keeps its exact OAMD gain, so the sum is nominally within
    /// `[-1, 1]` but may exceed it when objects overlap — there is no limiter
    /// or normalization here by design.
    ///
    /// With the `cuda` feature the mix runs on `abras_cuda`'s `pan_mix.cu`,
    /// which replays the CPU accumulation bit for bit, for shapes at or above
    /// the measured `PAN_GPU_MIN_OBJECT_SAMPLES` crossover; smaller blocks run
    /// [`ObjectPanner::pan_cpu`] and record that choice in `cuda_report`. Any
    /// device refusal falls back to the CPU body and is recorded too. The gain
    /// law (`pan_object`) always stays on the host, where the per-object cache
    /// makes it a per-block, not per-sample, cost.
    pub fn pan(
        &mut self,
        tracker: &ObjectTracker,
        pcm: &[i32],
        sample_count: u32,
        channel_count: u32,
    ) -> Result<&[f64]> {
        let channels = channel_count as usize;
        let samples = sample_count as usize;
        let speakers = self.layout.speakers.len();
        check_frame_pcm(pcm, sample_count, channel_count)?;
        self.bed.clear();
        self.bed.resize(samples * speakers, 0.0);
        let bindings = object_bindings(tracker, channels)?;
        #[cfg(feature = "cuda")]
        if !bindings.is_empty() && samples > 0 {
            if pan_dispatch_always_sabotage() || pan_gpu_eligible(bindings.len(), samples) {
                if self.pan_gpu(tracker, &bindings, pcm, samples, channels) {
                    return Ok(&self.bed);
                }
            } else {
                abras_core::cuda_report::record_cpu_fallback(
                    "spatial-object-pan",
                    format!(
                        "below the measured GPU crossover: objects={} samples={samples} \
                         objects*samples={} < {PAN_GPU_MIN_OBJECT_SAMPLES}",
                        bindings.len(),
                        bindings.len().saturating_mul(samples)
                    ),
                );
            }
        }
        self.pan_cpu(tracker, &bindings, pcm, samples, channels);
        Ok(&self.bed)
    }

    /// CPU body of [`ObjectPanner::pan`]: objects in ascending id order, one
    /// `row[speaker] += gain * (pcm / PCM24_FULL_SCALE)` per object and sample.
    fn pan_cpu(
        &mut self,
        tracker: &ObjectTracker,
        bindings: &[(u32, usize)],
        pcm: &[i32],
        samples: usize,
        channels: usize,
    ) {
        let speakers = self.layout.speakers.len();
        for &(id, channel) in bindings {
            let object = tracker.objects[&id];
            self.gains_into(id, &object);
            let gains = std::mem::take(&mut self.current);
            for sample in 0..samples {
                let value = f64::from(pcm[sample * channels + channel]) / PCM24_FULL_SCALE;
                let row = &mut self.bed[sample * speakers..(sample + 1) * speakers];
                for (speaker, &gain) in gains.iter().enumerate() {
                    row[speaker] += gain * value;
                }
            }
            self.current = gains;
        }
        if pan_slot_order_sabotage() {
            // Wrong contract, test-only: re-emit every frame sorted by WFX
            // slot, the order the old doc claimed. `FWL`'s gain moves from
            // layout index 4 to ascending-slot index 12 on `LAYOUT_916`.
            let mut by_slot: Vec<usize> = (0..speakers).collect();
            by_slot.sort_by_key(|&index| self.layout.speakers[index].slot);
            let mut reordered = vec![0.0; speakers];
            for sample in 0..samples {
                let start = sample * speakers;
                let end = start + speakers;
                let row = &self.bed[start..end];
                for (position, &index) in by_slot.iter().enumerate() {
                    reordered[position] = row[index];
                }
                self.bed[start..end].copy_from_slice(&reordered);
            }
        }
    }

    /// GPU dispatch of [`ObjectPanner::pan`]. `false` means "use the CPU
    /// body": no CUDA runtime, an empty object set, or a device refusal
    /// (recorded with its reason).
    #[cfg(feature = "cuda")]
    fn pan_gpu(
        &mut self,
        tracker: &ObjectTracker,
        bindings: &[(u32, usize)],
        pcm: &[i32],
        samples: usize,
        channels: usize,
    ) -> bool {
        if bindings.is_empty() {
            return false;
        }
        let speakers = self.layout.speakers.len();
        let Some(rt) = abras_core::blackwell::shared_cuda_runtime() else {
            return false;
        };
        let mut gains = Vec::with_capacity(bindings.len() * speakers);
        for &(id, _) in bindings {
            self.gains_into(id, &tracker.objects[&id]);
            gains.extend_from_slice(&self.current);
        }
        let mut values = Vec::with_capacity(bindings.len() * samples);
        for &(_, channel) in bindings {
            for sample in 0..samples {
                values.push(f64::from(pcm[sample * channels + channel]) / PCM24_FULL_SCALE);
            }
        }
        match rt.run_pan_bed_mix(
            &gains,
            &values,
            bindings.len(),
            samples,
            speakers,
            pan_mix_skip_object(),
        ) {
            Ok(bed) if bed.len() == samples * speakers => {
                self.bed.clear();
                self.bed.extend_from_slice(&bed);
                abras_core::cuda_report::record_gpu(
                    "spatial-object-pan",
                    format!(
                        "kernel=abras_pan_bed_mix, objects={}, samples={samples}, \
                         speakers={speakers}, layout={}",
                        bindings.len(),
                        self.layout.name
                    ),
                );
                true
            }
            Ok(bed) => {
                abras_core::cuda_report::record_cpu_fallback(
                    "spatial-object-pan",
                    format!(
                        "device returned {} values, expected {} for {samples} samples x \
                         {speakers} speakers",
                        bed.len(),
                        samples * speakers
                    ),
                );
                false
            }
            Err(e) => {
                abras_core::cuda_report::record_cpu_fallback("spatial-object-pan", e);
                false
            }
        }
    }

    /// CPU reference for the GPU parity tests: the production CPU body, run
    /// unconditionally into the bed and returned as a copy.
    #[cfg(all(test, feature = "cuda"))]
    fn pan_cpu_reference(
        &mut self,
        tracker: &ObjectTracker,
        pcm: &[i32],
        sample_count: u32,
        channel_count: u32,
    ) -> Result<Vec<f64>> {
        let channels = channel_count as usize;
        let samples = sample_count as usize;
        let speakers = self.layout.speakers.len();
        check_frame_pcm(pcm, sample_count, channel_count)?;
        self.bed.clear();
        self.bed.resize(samples * speakers, 0.0);
        let bindings = object_bindings(tracker, channels)?;
        self.pan_cpu(tracker, &bindings, pcm, samples, channels);
        Ok(self.bed.clone())
    }
}

// ---------------------------------------------------------------------------
// Matroska demux
// ---------------------------------------------------------------------------

/// A demuxed elementary stream that deletes itself when dropped: refused,
/// cancelled, or finished, the temp file never survives the call.
pub struct TempExtract {
    path: PathBuf,
}

impl TempExtract {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempExtract {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// EBML magic, or a `.mka`/`.mkv` extension. The extension is authoritative on
/// its own — a renamed `.thd` container still demuxes — and an EBML head is
/// authoritative regardless of the name. A `.mka` that really holds raw
/// elementary data is still sent to ffmpeg and fails there as a typed
/// `Extract` error, never fed to the plugin as TrueHD.
fn is_matroska(src: &Path, head: &[u8]) -> bool {
    head.starts_with(&EBML_MAGIC)
        || src
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("mka") || e.eq_ignore_ascii_case("mkv"))
            .unwrap_or(false)
}

fn stderr_tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return "the tool failed with no stderr".to_string();
    }
    lines[lines.len().saturating_sub(6)..].join("\n  ")
}

fn read_head(path: &Path, limit: usize) -> Result<Vec<u8>> {
    use std::io::Read as _;
    let file = std::fs::File::open(path).map_err(|e| AtmosError::Io {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;
    let mut head = Vec::with_capacity(limit);
    file.take(limit as u64)
        .read_to_end(&mut head)
        .map_err(|e| AtmosError::Io {
            path: path.to_path_buf(),
            detail: e.to_string(),
        })?;
    Ok(head)
}

/// `ffprobe -select_streams a` in container order. Position `i` in the list is
/// `-map 0:a:i` (audio-relative; the `index` field is the global stream index).
fn probe_audio_streams(src: &Path) -> Result<Vec<serde_json::Value>> {
    let tools = abras_core::probe::Tools::discover();
    let output = std::process::Command::new(&tools.ffprobe)
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("a")
        .arg("-show_entries")
        .arg("stream=index,codec_name")
        .arg("-of")
        .arg("json")
        .arg(src)
        .output()
        .map_err(|e| AtmosError::Probe {
            src: src.to_path_buf(),
            detail: format!(
                "{}: {e} (install ffmpeg, or set ABRAS_FFPROBE)",
                tools.ffprobe.display()
            ),
        })?;
    if !output.status.success() {
        return Err(AtmosError::Probe {
            src: src.to_path_buf(),
            detail: stderr_tail(&output.stderr),
        });
    }
    let probe: serde_json::Value =
        serde_json::from_slice(&output.stdout).map_err(|e| AtmosError::Probe {
            src: src.to_path_buf(),
            detail: format!("ffprobe JSON: {e}"),
        })?;
    Ok(probe
        .get("streams")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default())
}

/// Index (audio-relative) of the first TrueHD/MLP stream. TrueHD is the
/// object-audio carrier; ffprobe reports legacy MLP as `mlp`.
fn pick_spatial_audio_index(streams: &[serde_json::Value]) -> Option<usize> {
    streams.iter().position(|s| {
        matches!(
            s.get("codec_name").and_then(|c| c.as_str()),
            Some("truehd" | "mlp")
        )
    })
}

static EXTRACT_SEQ: AtomicU64 = AtomicU64::new(0);

fn create_extract_path(dir: &Path, stem: &str, ext: &str) -> std::io::Result<PathBuf> {
    for _ in 0..1024 {
        let seq = EXTRACT_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = dir.join(format!(
            ".{stem}.abras-spatial-{}-{seq}-{nanos}.{ext}",
            std::process::id()
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "no unique extraction name after 1024 attempts",
    ))
}

fn codec_names(streams: &[serde_json::Value]) -> Vec<String> {
    streams
        .iter()
        .map(|s| {
            s.get("codec_name")
                .and_then(|c| c.as_str())
                .unwrap_or("unknown")
                .to_string()
        })
        .collect()
}

/// ffmpeg muxer and temp-file extension for a probed codec name. Unknown
/// codecs fall back to the raw `data` muxer; the bridge then refuses the
/// stream with its own typed error if no plugin claims it.
fn codec_muxer(codec: &str) -> (&'static str, &'static str) {
    match codec {
        "truehd" | "mlp" => ("truehd", "thd"),
        "eac3" => ("eac3", "eac3"),
        "ac3" => ("ac3", "ac3"),
        "dts" => ("dts", "dts"),
        "iamf" => ("iamf", "iamf"),
        _ => ("data", "bin"),
    }
}

/// The probed codec name as a bridge codec-table name, when the bridge knows
/// one. `detect` still gets first refusal on the elementary bytes.
fn bridge_codec(codec: &str) -> Option<&'static str> {
    match codec {
        "truehd" | "mlp" => Some("truehd"),
        "eac3" => Some("eac3"),
        "ac3" => Some("ac3"),
        "dts" => Some("dts"),
        "iamf" => Some("iamf"),
        _ => None,
    }
}

/// Demux one audio-relative stream with ffmpeg (`-c copy`: the plugin receives
/// the original bitstream untouched). The temp file is owned by the returned
/// [`TempExtract`] and deleted on every exit path.
fn run_extract(
    src: &Path,
    dir: &Path,
    stream: usize,
    muxer: &str,
    ext: &str,
) -> Result<TempExtract> {
    std::fs::create_dir_all(dir).map_err(|e| AtmosError::Io {
        path: dir.to_path_buf(),
        detail: e.to_string(),
    })?;
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "input".to_owned());
    let path = create_extract_path(dir, &stem, ext).map_err(|e| AtmosError::Io {
        path: dir.to_path_buf(),
        detail: e.to_string(),
    })?;
    let temp = TempExtract { path };
    let tools = abras_core::probe::Tools::discover();
    let mut cmd = std::process::Command::new(&tools.ffmpeg);
    cmd.arg("-nostdin")
        .arg("-hide_banner")
        .arg("-v")
        .arg("error")
        .arg("-y")
        .arg("-i")
        .arg(src)
        .arg("-map")
        .arg(format!("0:a:{stream}"))
        .arg("-vn")
        .arg("-sn")
        .arg("-dn")
        .arg("-c")
        .arg("copy")
        .arg("-f")
        .arg(muxer);
    if truncate_sabotage() {
        cmd.arg("-t").arg("1");
    }
    cmd.arg(temp.path());
    let output = cmd.output().map_err(|e| AtmosError::Extract {
        src: src.to_path_buf(),
        detail: format!(
            "{}: {e} (install ffmpeg, or set ABRAS_FFMPEG)",
            tools.ffmpeg.display()
        ),
    })?;
    if !output.status.success() {
        return Err(AtmosError::Extract {
            src: src.to_path_buf(),
            detail: stderr_tail(&output.stderr),
        });
    }
    match std::fs::metadata(temp.path()) {
        Ok(meta) if meta.len() > 0 => {}
        Ok(_) => {
            return Err(AtmosError::EmptyExtract {
                src: src.to_path_buf(),
                stream,
            });
        }
        Err(e) => {
            return Err(AtmosError::Io {
                path: temp.path().to_path_buf(),
                detail: e.to_string(),
            });
        }
    }
    Ok(temp)
}

/// Demux the first TrueHD/MLP stream out of a Matroska container. This is the
/// historical path and keeps selecting the object carrier regardless of the
/// caller's stream index.
fn extract_spatial_stream(src: &Path, dir: &Path) -> Result<(TempExtract, usize, String)> {
    let streams = probe_audio_streams(src)?;
    let Some(stream) = pick_spatial_audio_index(&streams) else {
        return Err(AtmosError::NoObjectStream {
            src: src.to_path_buf(),
            audio: codec_names(&streams),
        });
    };
    let codec = streams[stream]
        .get("codec_name")
        .and_then(|c| c.as_str())
        .unwrap_or("truehd")
        .to_string();
    let temp = run_extract(src, dir, stream, "truehd", "thd")?;
    Ok((temp, stream, codec))
}

/// Demux the caller's audio-relative stream out of any container, keeping the
/// stream's own codec.
fn extract_selected_stream(src: &Path, dir: &Path, stream: usize) -> Result<(TempExtract, String)> {
    let streams = probe_audio_streams(src)?;
    let Some(entry) = streams.get(stream) else {
        return Err(AtmosError::StreamOutOfRange {
            src: src.to_path_buf(),
            stream,
            audio: codec_names(&streams),
        });
    };
    let codec = entry
        .get("codec_name")
        .and_then(|c| c.as_str())
        .unwrap_or("unknown")
        .to_string();
    let (muxer, ext) = codec_muxer(&codec);
    let temp = run_extract(src, dir, stream, muxer, ext)?;
    Ok((temp, codec))
}

/// The directory an extracted elementary stream goes to: the caller's work
/// dir, else the input's directory, else the current directory.
fn extract_dir(src: &Path, work_dir: Option<&Path>) -> PathBuf {
    work_dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| {
            src.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Short container family for the demux report: the input's extension, else
/// `container`. Matroska is always `matroska` (its extension can be either).
fn container_label(src: &Path) -> String {
    src.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_else(|| "container".to_string())
}

struct Elementary {
    path: PathBuf,
    head: Vec<u8>,
    codec: Option<&'static str>,
    demux: Option<DemuxInfo>,
    _extract: Option<TempExtract>,
}

fn codec_for_input(src: &Path) -> Option<&'static str> {
    match src
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("thd" | "mlp") => Some("truehd"),
        Some("ac3") => Some("ac3"),
        Some("eac3" | "ec3") => Some("eac3"),
        Some("dts" | "dtshd") => Some("dts"),
        Some("iamf") => Some("iamf"),
        _ => None,
    }
}

fn prepare_elementary(src: &Path, work_dir: Option<&Path>, stream: usize) -> Result<Elementary> {
    let head = read_head(src, HEAD_BYTES)?;
    if is_matroska(src, &head) {
        let dir = extract_dir(src, work_dir);
        let (temp, stream, codec_name) = extract_spatial_stream(src, &dir)?;
        let elementary_bytes = std::fs::metadata(temp.path()).map(|m| m.len()).unwrap_or(0);
        let head = read_head(temp.path(), HEAD_BYTES)?;
        return Ok(Elementary {
            path: temp.path().to_path_buf(),
            head,
            codec: Some("truehd"),
            demux: Some(DemuxInfo {
                container: "matroska".to_string(),
                stream,
                codec: codec_name,
                elementary_bytes,
            }),
            _extract: Some(temp),
        });
    }
    // A recognised elementary extension is already the plugin's input. Any
    // other non-Matroska file is a container (MP4/MOV, MPEG-TS, …) and must
    // be demuxed: the plugins parse elementary streams, not container bytes.
    if codec_for_input(src).is_some() || container_extract_sabotage() {
        return Ok(Elementary {
            path: src.to_path_buf(),
            head,
            codec: codec_for_input(src),
            demux: None,
            _extract: None,
        });
    }
    let dir = extract_dir(src, work_dir);
    let (temp, codec_name) = extract_selected_stream(src, &dir, stream)?;
    let elementary_bytes = std::fs::metadata(temp.path()).map(|m| m.len()).unwrap_or(0);
    let head = read_head(temp.path(), HEAD_BYTES)?;
    Ok(Elementary {
        path: temp.path().to_path_buf(),
        head,
        codec: bridge_codec(&codec_name),
        demux: Some(DemuxInfo {
            container: container_label(src),
            stream,
            codec: codec_name,
            elementary_bytes,
        }),
        _extract: Some(temp),
    })
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

fn open_decoder(
    host: &BridgeHost,
    src: &Path,
    head: &[u8],
    codec: Option<&'static str>,
) -> Result<(PathBuf, abras_bridge::Decoder)> {
    match host.detect(head) {
        Some(lib) => Ok((lib.path().to_path_buf(), lib.decoder())),
        None => match codec {
            Some(codec) => match host.open_decoder(codec) {
                Ok(decoder) => {
                    // `open_decoder` just resolved this name through the same
                    // table; a miss here is still a typed refusal, never a panic.
                    let lib = host.find_codec(codec).ok_or_else(|| AtmosError::Bridge {
                        detail: format!(
                            "the bridge that opened {codec} is no longer in the codec table"
                        ),
                    })?;
                    Ok((lib.path().to_path_buf(), decoder))
                }
                Err(e) => Err(AtmosError::Bridge {
                    detail: e.to_string(),
                }),
            },
            None => Err(AtmosError::Bridge {
                detail: format!(
                    "no installed bridge claims this stream and its extension names no codec ({})",
                    src.extension().and_then(|e| e.to_str()).unwrap_or("none")
                ),
            }),
        },
    }
}

/// Feed a whole file through the plugin in 64 KiB chunks. The filled-chunk
/// reader reproduces the old whole-file `chunks(64 * 1024)` boundaries exactly.
fn stream_through_decoder<F>(
    path: &Path,
    decoder: &mut abras_bridge::Decoder,
    mut consume: F,
) -> Result<()>
where
    F: FnMut(DecodedBatch) -> Result<()>,
{
    use std::io::Read as _;
    let file = std::fs::File::open(path).map_err(|e| AtmosError::Io {
        path: path.to_path_buf(),
        detail: e.to_string(),
    })?;
    let mut reader = std::io::BufReader::with_capacity(CHUNK_BYTES, file);
    let mut chunk = vec![0u8; CHUNK_BYTES];
    loop {
        let mut filled = 0;
        while filled < chunk.len() {
            match reader.read(&mut chunk[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(AtmosError::Io {
                        path: path.to_path_buf(),
                        detail: e.to_string(),
                    });
                }
            }
        }
        if filled == 0 {
            break;
        }
        consume(decoder.decode(&chunk[..filled]))?;
    }
    consume(decoder.flush())?;
    Ok(())
}

/// Decode one file — a raw elementary stream or a Matroska container — into
/// the sink. The canonical bus is computed only when [`DecodeSink::wants_bus`].
pub fn decode_file(
    src: &Path,
    opts: &AtmosOptions,
    sink: &mut dyn DecodeSink,
) -> Result<DecodeReport> {
    let host = BridgeHost::probe(&opts.bridge_dir);
    if host.is_empty() {
        return Err(AtmosError::Bridge {
            detail: host.absence_message(),
        });
    }
    let elementary = prepare_elementary(src, opts.work_dir.as_deref(), opts.stream)?;
    let (plugin, mut decoder) = open_decoder(&host, src, &elementary.head, elementary.codec)?;
    let format = decoder.coordinate_format();
    let wants_bus = sink.wants_bus();
    let codec = elementary
        .codec
        .map(str::to_string)
        .unwrap_or_else(|| "auto".to_string());

    let mut tracker = ObjectTracker::new();
    let mut events: Vec<ObjectEvent> = Vec::new();
    let mut bed: Vec<f64> = Vec::new();
    let mut hoa: Vec<f64> = Vec::new();
    let mut started = false;
    let mut frames = 0u64;
    let mut samples = 0u64;
    let mut oamd_frames = 0u64;
    let mut object_events = 0u64;
    let mut rate = 0u32;
    let mut channels = 0u32;
    let mut spread: Option<u32> = None;

    let mut handle = |frame: abras_bridge::DecodedFrame| -> Result<()> {
        if sink.cancelled() {
            return Err(AtmosError::Cancelled);
        }
        if !started {
            rate = frame.sample_rate;
            channels = frame.channel_count;
            if rate == 0 || channels == 0 {
                return Err(AtmosError::Decode {
                    detail: "bridge returned a frame with no sample rate or channels".into(),
                });
            }
            sink.begin(&StreamInfo {
                sample_rate: rate,
                channels,
                channel_labels: frame.channel_labels.clone(),
                plugin: plugin.clone(),
                codec: codec.clone(),
                coordinate_format: format,
                demux: elementary.demux.clone(),
            })?;
            started = true;
        } else if frame.sample_rate != rate || frame.channel_count != channels {
            return Err(AtmosError::Decode {
                detail: format!(
                    "frame layout changed mid-stream: {} Hz/{} ch after {rate} Hz/{channels} ch",
                    frame.sample_rate, frame.channel_count
                ),
            });
        }
        check_frame_pcm(&frame.pcm, frame.sample_count, frame.channel_count)?;
        // Events are small and every consumer counts them; fill them whether
        // or not the sink asked for the bus.
        events.clear();
        for m in &frame.metadata {
            events.extend_from_slice(&m.events);
        }
        if wants_bus {
            tracker.fold(format, &frame.metadata)?;
            bed.clear();
            bed.reserve(frame.pcm.len());
            for &sample in &frame.pcm {
                bed.push(f64::from(sample) / PCM24_FULL_SCALE);
            }
            hoa.clear();
            if spread.is_none()
                && let Err(e) = encode_hoa_block(
                    &tracker,
                    &frame.pcm,
                    frame.sample_count,
                    frame.channel_count,
                    &mut hoa,
                )
            {
                match e {
                    AtmosError::Spread { id, .. } => spread = Some(id),
                    other => return Err(other),
                }
                hoa.clear();
            }
        }
        let block = DecodedBlock {
            sample_rate: frame.sample_rate,
            sample_count: frame.sample_count,
            channel_count: frame.channel_count,
            pcm: &frame.pcm,
            channel_labels: &frame.channel_labels,
            metadata: &frame.metadata,
            drc_gain: frame.drc_gain,
            drc_ramp_duration: frame.drc_ramp_duration,
            dialogue_level: frame.dialogue_level,
            is_new_segment: frame.is_new_segment,
            bed: &bed,
            events: &events,
            hoa: &hoa,
            spread,
        };
        sink.block(&block)?;
        frames += 1;
        samples += frame.pcm.len() as u64;
        oamd_frames += frame.metadata.len() as u64;
        object_events += count_object_events(&frame.metadata);
        Ok(())
    };

    stream_through_decoder(&elementary.path, &mut decoder, |batch| {
        if let Some(e) = batch.error_message {
            return Err(AtmosError::Decode { detail: e });
        }
        for frame in batch.frames {
            handle(frame)?;
        }
        Ok(())
    })?;
    if !started || frames == 0 {
        return Err(AtmosError::NoFrames);
    }
    let report = DecodeReport {
        frames,
        samples,
        oamd_frames,
        object_events,
        plugin,
        codec,
        demux: elementary.demux.clone(),
        coordinate_format: format,
    };
    sink.finish(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Canonical bus collection
// ---------------------------------------------------------------------------

/// The canonical pre-HRTF bus in memory: decoded bed, exact OAMD events and
/// the order-7 HOA encoding. Memory is
/// `samples * (channels + 64) * 8` bytes; prefer [`decode_file`] with a
/// streaming sink for long programs.
pub struct AtmosBus {
    pub info: StreamInfo,
    pub report: DecodeReport,
    pub bed: Vec<f64>,
    pub events: Vec<ObjectEvent>,
    /// Encoded prefix only: encoding stops at the first block that reports a
    /// spread (the size lives on the events, and the HOA slice is refused
    /// rather than collapsed to a point source), so this keeps the blocks
    /// encoded before that point and is empty only when the spread is present
    /// from the first block.
    pub hoa: Vec<f64>,
    pub spread: Option<u32>,
}

struct BusCollector {
    info: Option<StreamInfo>,
    bed: Vec<f64>,
    events: Vec<ObjectEvent>,
    hoa: Vec<f64>,
    spread: Option<u32>,
}

impl DecodeSink for BusCollector {
    fn wants_bus(&self) -> bool {
        true
    }
    fn begin(&mut self, info: &StreamInfo) -> Result<()> {
        self.info = Some(info.clone());
        Ok(())
    }
    fn block(&mut self, block: &DecodedBlock<'_>) -> Result<()> {
        self.bed.extend_from_slice(block.bed);
        self.events.extend_from_slice(block.events);
        self.hoa.extend_from_slice(block.hoa);
        if block.spread.is_some() {
            self.spread = block.spread;
        }
        Ok(())
    }
    fn finish(&mut self, _report: &DecodeReport) -> Result<()> {
        Ok(())
    }
}

pub fn collect_bus(src: &Path, opts: &AtmosOptions) -> Result<AtmosBus> {
    let mut collector = BusCollector {
        info: None,
        bed: Vec::new(),
        events: Vec::new(),
        hoa: Vec::new(),
        spread: None,
    };
    let report = decode_file(src, opts, &mut collector)?;
    Ok(AtmosBus {
        info: collector.info.expect("begin ran before the first block"),
        report,
        bed: collector.bed,
        events: collector.events,
        hoa: collector.hoa,
        spread: collector.spread,
    })
}

// ---------------------------------------------------------------------------
// Explicit render: the order-7 bus, streamed or written as f32 WAV
// ---------------------------------------------------------------------------

/// What [`render_hoa7_bus`] decoded and streamed. `channels` is always
/// [`HOA_CHANNELS`] (64); `sample_rate` is the stream's own rate, never
/// resampled.
#[derive(Clone, Debug)]
pub struct Hoa7BusReport {
    pub decode: DecodeReport,
    pub sample_rate: u32,
    pub source_channels: u32,
    pub channels: u32,
    pub rendered_objects: u64,
    pub object_events: u64,
    pub frame_metadata: Vec<FrameRecord>,
}

/// One consumer of the canonical order-7 bus. Blocks arrive exactly as
/// [`encode_hoa_block`] produced them: `sample_count * 64` interleaved `f64`,
/// ACN/N3D, unity gains, no HRTF/room/limiter/quantization.
pub trait HoaBusSink {
    fn bus(&mut self, sample_rate: u32, hoa: &[f64]) -> Result<()>;
    fn cancelled(&self) -> bool {
        false
    }
}

struct HoaBusRun<'a> {
    sink: &'a mut dyn HoaBusSink,
    tracker: ObjectTracker,
    format: CoordinateFormat,
    rate: u32,
    source_channels: u32,
    object_events: u64,
    records: Vec<FrameRecord>,
}

impl DecodeSink for HoaBusRun<'_> {
    fn begin(&mut self, info: &StreamInfo) -> Result<()> {
        self.format = info.coordinate_format;
        self.rate = info.sample_rate;
        self.source_channels = info.channels;
        Ok(())
    }
    fn block(&mut self, block: &DecodedBlock<'_>) -> Result<()> {
        self.tracker.fold(self.format, block.metadata)?;
        // Spread has no defensible order-7 encoding: refuse it with the object
        // id and size rather than writing a zeroed or point-collapsed block.
        self.tracker.refuse_spread()?;
        let expected = block.sample_count as usize * HOA_CHANNELS;
        if block.hoa.len() != expected {
            return Err(AtmosError::Decode {
                detail: format!(
                    "HOA block has {} samples, header says {expected} ({HOA_CHANNELS} \
                     channels for {} frames)",
                    block.hoa.len(),
                    block.sample_count
                ),
            });
        }
        self.sink.bus(block.sample_rate, block.hoa)?;
        self.object_events += count_object_events(block.metadata);
        self.records.push(block.record());
        Ok(())
    }
    fn finish(&mut self, _report: &DecodeReport) -> Result<()> {
        Ok(())
    }
    fn wants_bus(&self) -> bool {
        true
    }
    fn cancelled(&self) -> bool {
        if bus_ignore_cancel_sabotage() {
            return false;
        }
        self.sink.cancelled()
    }
}

/// Decode one file and stream its canonical order-7 bus to `sink` — the CLI's
/// `--bridge-mode hoa7-bus` and the GUI's pre-HRTF seam. No binaural decode,
/// no HRTF, no normalization, no limiter/EQ, no resampling: each object is
/// SH-encoded at its exact OAMD direction and gain, and an OAMD size/spread is
/// a typed refusal.
pub fn render_hoa7_bus(
    src: &Path,
    opts: &AtmosOptions,
    sink: &mut dyn HoaBusSink,
) -> Result<Hoa7BusReport> {
    let mut run = HoaBusRun {
        sink,
        tracker: ObjectTracker::new(),
        format: CoordinateFormat::Cartesian,
        rate: 0,
        source_channels: 0,
        object_events: 0,
        records: Vec::new(),
    };
    let report = decode_file(src, opts, &mut run)?;
    let rendered_objects = rendered_object_count(&run.tracker)?;
    Ok(Hoa7BusReport {
        decode: report,
        sample_rate: run.rate,
        source_channels: run.source_channels,
        channels: HOA_CHANNELS as u32,
        rendered_objects,
        object_events: run.object_events,
        frame_metadata: run.records,
    })
}

/// Append the canonical bus to `out` as `f32`, exactly `value as f32` per
/// sample (round-to-nearest, no scaling, dither, gain or normalization).
/// `hoa` must hold a whole number of [`HOA_CHANNELS`]-channel frames.
pub fn hoa7_bus_f32(hoa: &[f64], out: &mut Vec<f32>) -> Result<()> {
    if !hoa.len().is_multiple_of(HOA_CHANNELS) {
        return Err(AtmosError::Decode {
            detail: format!(
                "HOA slice has {} samples, not a whole number of {HOA_CHANNELS}-channel \
                 frames",
                hoa.len()
            ),
        });
    }
    out.reserve(hoa.len());
    out.extend(hoa.iter().map(|&value| value as f32));
    Ok(())
}

/// Write a canonical order-7 bus as a 32-bit float RF64 WAV: [`HOA_CHANNELS`]
/// interleaved channels at `sample_rate`, samples exactly [`hoa7_bus_f32`].
/// This is the file the GUI reads back bit-exactly; it is the same bus
/// [`collect_bus`] and [`encode_hoa_block`] produce, and the same container
/// [`HoaBusWavWriter`] streams. RF64 is unconditional here because the bus is
/// not bounded by RIFF's 4 GiB size fields. The header declares no speaker
/// mask (`dwChannelMask` 0): the channels are ACN/N3D ambisonic channels, not
/// speaker feeds, and a mask would invite a reader to reorder them.
pub fn write_hoa7_bus_wav(path: &Path, sample_rate: u32, hoa: &[f64]) -> Result<()> {
    if sample_rate == 0 {
        return Err(AtmosError::Refusal {
            detail: "cannot write a bus WAV at 0 Hz".to_string(),
        });
    }
    let mut interleaved = Vec::new();
    hoa7_bus_f32(hoa, &mut interleaved)?;
    let mut bytes = Vec::with_capacity(interleaved.len() * 4);
    for sample in &interleaved {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    let io = |e: abras_core::error::Error| AtmosError::Io {
        path: path.to_path_buf(),
        detail: e.to_string(),
    };
    let mut writer = abras_core::wav::WavWriter::create_rf64(
        path,
        sample_rate,
        HOA_CHANNELS as u16,
        32,
        true,
        bus_wav_mask(),
    )
    .map_err(io)?;
    writer.write(&bytes).map_err(io)?;
    writer.finish().map_err(io)?;
    Ok(())
}

/// Largest 64-channel f32 bus payload the streaming writer will accept. EBU
/// Tech 3306 addresses 2^64 bytes, but a runaway producer should hit a typed
/// refusal before the filesystem does: 1 TiB is about 24 h at 48 kHz.
const BUS_WAV_DATA_LIMIT: u64 = abras_core::wav::RF64_MAX_DATA;

/// `ABRAS_SABOTAGE_BUS_RIFF=1|true`: write the bus as a plain RIFF WAV — the
/// pre-fix container, and with it the old ~4 GiB ceiling. Red leg for
/// `bus_writer_accepts_payloads_past_the_old_riff_limit`.
#[cfg(test)]
fn bus_riff_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_BUS_RIFF"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn bus_riff_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_SPATIAL_BUS_MASK=1|true`: declare the WFX 9.1.6 speaker mask
/// on the 64-channel ACN bus — a mask a careless writer could copy from the bed
/// route. A reader that honours a mask reorders the channels by it, so this is
/// exactly the header the bus must never carry. Proves the bus-header mask
/// assertions in `hoa7_bus_wav_is_64_channel_f32_and_preserves_direction_and_gain`
/// and `streaming_bus_writer_is_byte_identical_to_write_hoa7_bus_wav` go red.
#[cfg(test)]
fn bus_mask_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_SPATIAL_BUS_MASK"))
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn bus_mask_sabotage() -> bool {
    false
}

/// The WAV mask both bus writers declare. `Some(0)` is the explicit
/// statement "the field is present and names no speaker layout": the 64
/// channels are ACN/N3D ambisonic channels, not speaker feeds. `None` would
/// leave the header to `WavWriter`'s count-based fallback, which happens to
/// resolve to zero for 64 channels today but is a guess, not a statement.
fn bus_wav_mask() -> Option<u32> {
    if bus_mask_sabotage() {
        Some(abras_core::dsp::MASK_9_1_6)
    } else {
        Some(0)
    }
}

/// Streaming writer for the canonical order-7 bus WAV: 64 interleaved 32-bit
/// float channels, ACN/N3D, block-by-block so a whole program never sits in
/// memory. Like [`write_hoa7_bus_wav`], the header declares no speaker mask:
/// the channels are ambisonic, not speaker feeds.
///
/// The file is RF64 (EBU Tech 3306) unconditionally: the bus duration is not
/// known while streaming, and a feature-length program exceeds RIFF's 4 GiB
/// ceiling (about 349 s at 48 kHz). The `ds64` sizes and the `fact` frame
/// count are patched on [`finish`](Self::finish); a caller that abandons the
/// writer deletes the file.
pub struct HoaBusWavWriter {
    /// `None` only between [`Self::finish`] taking it and `self` dropping.
    inner: Option<abras_core::wav::WavWriter>,
    path: PathBuf,
    sample_rate: u32,
    data_bytes: u64,
    /// Container-specific payload cap: the RF64 cap normally, the old RIFF cap
    /// under sabotage.
    limit: u64,
    scratch: Vec<u8>,
    finished: bool,
}

impl Drop for HoaBusWavWriter {
    /// An abandoned writer (an error or early return before [`Self::finish`])
    /// leaves no partial WAV behind.
    fn drop(&mut self) {
        if self.finished || wav_abandon_sabotage() {
            return;
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

impl HoaBusWavWriter {
    pub fn create(path: &Path, sample_rate: u32) -> Result<Self> {
        if sample_rate == 0 {
            return Err(AtmosError::Refusal {
                detail: "cannot write a bus WAV at 0 Hz".to_string(),
            });
        }
        let block = (HOA_CHANNELS * 4) as u32;
        // Reject a rate whose byte rate overflows the 32-bit fmt field before
        // anything is created, with the same typed refusal the old header
        // builder used.
        sample_rate
            .checked_mul(block)
            .ok_or_else(|| AtmosError::Refusal {
                detail: format!("sample rate {sample_rate} overflows the WAV byte rate"),
            })?;
        let rf64 = !bus_riff_sabotage();
        let inner = if rf64 {
            abras_core::wav::WavWriter::create_rf64(
                path,
                sample_rate,
                HOA_CHANNELS as u16,
                32,
                true,
                bus_wav_mask(),
            )
        } else {
            abras_core::wav::WavWriter::create(
                path,
                sample_rate,
                HOA_CHANNELS as u16,
                32,
                true,
                bus_wav_mask(),
            )
        }
        .map_err(|e| {
            // A failure while writing the header leaves the file this call
            // created; remove it, exactly as the abandoned-writer Drop does.
            let _ = std::fs::remove_file(path);
            AtmosError::Io {
                path: path.to_path_buf(),
                detail: e.to_string(),
            }
        })?;
        Ok(Self {
            inner: Some(inner),
            path: path.to_path_buf(),
            sample_rate,
            data_bytes: 0,
            limit: if rf64 {
                BUS_WAV_DATA_LIMIT
            } else {
                u32::MAX as u64 - 48
            },
            scratch: Vec::new(),
            finished: false,
        })
    }

    fn wav_error(&self, e: impl std::fmt::Display) -> AtmosError {
        AtmosError::Io {
            path: self.path.clone(),
            detail: e.to_string(),
        }
    }

    /// Refuse a projected payload past this container's ceiling with the typed
    /// size-naming refusal, never a truncated WAV.
    fn check_capacity(&self, total: u64) -> Result<()> {
        if total > self.limit {
            let seconds = self.limit / (HOA_CHANNELS as u64 * 4 * u64::from(self.sample_rate));
            let container = if self.limit == BUS_WAV_DATA_LIMIT {
                "RF64"
            } else {
                "RIFF"
            };
            return Err(AtmosError::Refusal {
                detail: format!(
                    "the 64-channel f32 bus would be {total} bytes; a {container} WAV carries \
                     at most {} bytes (about {seconds} s at {} Hz) — render a shorter excerpt \
                     or split the program",
                    self.limit, self.sample_rate
                ),
            });
        }
        Ok(())
    }

    /// Append one block of the canonical bus (`sample_count * 64` interleaved
    /// `f64`, ACN/N3D). Each sample is widened exactly to `f32`.
    pub fn write(&mut self, hoa: &[f64]) -> Result<()> {
        if !hoa.len().is_multiple_of(HOA_CHANNELS) {
            return Err(AtmosError::Decode {
                detail: format!(
                    "HOA slice has {} samples, not a whole number of {HOA_CHANNELS}-channel \
                     frames",
                    hoa.len()
                ),
            });
        }
        let add = hoa.len() as u64 * 4;
        let total = self
            .data_bytes
            .checked_add(add)
            .ok_or_else(|| AtmosError::Refusal {
                detail: "the 64-channel f32 bus size overflows a 64-bit field".to_string(),
            })?;
        self.check_capacity(total)?;
        self.scratch.clear();
        self.scratch.reserve(hoa.len() * 4);
        for &value in hoa {
            self.scratch
                .extend_from_slice(&(value as f32).to_le_bytes());
        }
        // Keep the mutable borrow of `inner` in its own statement so the error
        // mapping can borrow `self` for the path.
        let written = self
            .inner
            .as_mut()
            .expect("the writer exists until finish")
            .write(&self.scratch);
        written.map_err(|e| self.wav_error(e))?;
        self.data_bytes = total;
        Ok(())
    }

    /// Patch the `ds64` sizes and `fact` frame count, then return the number
    /// of data bytes written.
    pub fn finish(mut self) -> Result<u64> {
        let total = self.data_bytes;
        let inner = self.inner.take().expect("the writer exists until finish");
        inner.finish().map_err(|e| self.wav_error(e))?;
        self.finished = true;
        Ok(total)
    }
}

// ---------------------------------------------------------------------------
// Explicit render: 7.1.4 / 9.1.6 bed
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BedReport {
    pub decode: DecodeReport,
    pub sample_rate: u32,
    pub source_channels: u32,
    pub object_events: u64,
    pub rendered_objects: u64,
    pub frame_metadata: Vec<FrameRecord>,
}

pub trait BedSink {
    /// One interleaved bed block: `layout.speakers.len()` channels of `f64`,
    /// in the order of the layout passed to [`render_bed`] — for `LAYOUT_916`
    /// that is orender's yaml order (`FWL` at index 4), not ascending WFX slot
    /// order. Unity gains, no normalization. The sum is nominally within
    /// `[-1, 1]` per object but may exceed it when objects overlap: the bed is
    /// not limited, by design.
    fn bed(&mut self, sample_rate: u32, bed: &[f64]) -> Result<()>;
    fn cancelled(&self) -> bool {
        false
    }
}

struct BedRun<'a> {
    panner: ObjectPanner,
    tracker: ObjectTracker,
    sink: &'a mut dyn BedSink,
    format: CoordinateFormat,
    rate: u32,
    source_channels: u32,
    object_events: u64,
    records: Vec<FrameRecord>,
}

impl DecodeSink for BedRun<'_> {
    fn begin(&mut self, info: &StreamInfo) -> Result<()> {
        self.format = info.coordinate_format;
        self.rate = info.sample_rate;
        self.source_channels = info.channels;
        Ok(())
    }
    fn block(&mut self, block: &DecodedBlock<'_>) -> Result<()> {
        self.tracker.fold(self.format, block.metadata)?;
        let bed = self.panner.pan(
            &self.tracker,
            block.pcm,
            block.sample_count,
            block.channel_count,
        )?;
        self.sink.bed(block.sample_rate, bed)?;
        self.object_events += count_object_events(block.metadata);
        self.records.push(block.record());
        Ok(())
    }
    fn finish(&mut self, _report: &DecodeReport) -> Result<()> {
        Ok(())
    }
    fn cancelled(&self) -> bool {
        self.sink.cancelled()
    }
}

/// Decode one file and pan its OAMD objects onto `layout`. The layout's
/// speaker gains are unit, and each object keeps its exact OAMD gain: this is
/// a routing, not a mixdown — no normalization.
pub fn render_bed(
    src: &Path,
    opts: &AtmosOptions,
    layout: &'static Layout,
    sink: &mut dyn BedSink,
) -> Result<BedReport> {
    let mut run = BedRun {
        panner: ObjectPanner::new(layout),
        tracker: ObjectTracker::new(),
        sink,
        format: CoordinateFormat::Cartesian,
        rate: 0,
        source_channels: 0,
        object_events: 0,
        records: Vec::new(),
    };
    let report = decode_file(src, opts, &mut run)?;
    let rendered_objects = rendered_object_count(&run.tracker)?;
    Ok(BedReport {
        decode: report,
        sample_rate: run.rate,
        source_channels: run.source_channels,
        object_events: run.object_events,
        rendered_objects,
        frame_metadata: run.records,
    })
}

// ---------------------------------------------------------------------------
// Explicit render: order-7 HOA binaural convenience
// ---------------------------------------------------------------------------

/// Head model for [`render_hoa7_binaural`]. Mirrors the CLI's `--upmix-layout
/// hoa7` knobs one-for-one; nothing here runs unless the caller asks for this
/// render.
#[derive(Clone, Debug, Default)]
pub struct Hoa7Config {
    pub sofa: Option<PathBuf>,
    pub head_mesh: Option<PathBuf>,
    pub sofa_itd_radius_m: Option<f64>,
    pub sofa_source_radius_m: Option<f64>,
    pub masked_magls: bool,
    pub use_cuda: bool,
}

#[derive(Clone, Debug)]
pub struct Hoa7Report {
    pub decode: DecodeReport,
    pub latency_samples: usize,
    /// `"measured-sofa"`, `"bem-head"` or `"snowman"`.
    pub decoder: &'static str,
    pub rendered_objects: u64,
    pub object_events: u64,
    pub frame_metadata: Vec<FrameRecord>,
    pub sample_rate: u32,
    pub source_channels: u32,
}

pub trait StereoSink {
    /// Called once, before the first block, with the output rate and the
    /// renderer's STFT latency (the output is `input + latency` samples).
    fn begin(&mut self, sample_rate: u32, latency_samples: usize) -> Result<()>;
    fn stereo(&mut self, left: &[f64], right: &[f64]) -> Result<()>;
    fn cancelled(&self) -> bool {
        false
    }
}

/// Keep the renderer's retained output bounded: drop everything but the last
/// `keep` samples, rebasing `written`. `ObjectHoaRenderer::process` only
/// appends and `flush` truncates only the tail beyond its counters, so the
/// drop is exactly the samples already written to the sink.
fn drain_output(out_l: &mut Vec<f64>, out_r: &mut Vec<f64>, written: &mut usize, keep: usize) {
    if hoa7_retain_sabotage() {
        return;
    }
    if out_l.len() > keep {
        let drop = out_l.len() - keep;
        out_l.drain(..drop);
        out_r.drain(..drop);
        *written -= drop;
    }
}

struct Hoa7Run<'a> {
    cfg: &'a Hoa7Config,
    sink: &'a mut dyn StereoSink,
    tracker: ObjectTracker,
    track_bufs: HashMap<u32, Vec<f64>>,
    format: CoordinateFormat,
    renderer: Option<ObjectHoaRenderer>,
    out_l: Vec<f64>,
    out_r: Vec<f64>,
    written: usize,
    latency: usize,
    rate: u32,
    source_channels: u32,
    object_events: u64,
    records: Vec<FrameRecord>,
}

impl Hoa7Run<'_> {
    fn emit(&mut self) -> Result<()> {
        if self.out_l.len() > self.written {
            self.sink
                .stereo(&self.out_l[self.written..], &self.out_r[self.written..])?;
            self.written = self.out_l.len();
        }
        Ok(())
    }
}

impl DecodeSink for Hoa7Run<'_> {
    fn begin(&mut self, info: &StreamInfo) -> Result<()> {
        self.format = info.coordinate_format;
        self.rate = info.sample_rate;
        self.source_channels = info.channels;
        let measured = match &self.cfg.sofa {
            Some(path) => Some(
                abras_core::plus::MeasuredHead::load(
                    path,
                    info.sample_rate,
                    self.cfg.sofa_itd_radius_m,
                    self.cfg.sofa_source_radius_m,
                    self.cfg.masked_magls,
                )
                .map_err(|e| AtmosError::Refusal {
                    detail: format!("--sofa {}: {e}", path.display()),
                })?,
            ),
            None => None,
        };
        let mesh = match &self.cfg.head_mesh {
            Some(path) => Some(abras_core::bem::TriangleMesh::from_obj_file(path).map_err(
                |e| AtmosError::Refusal {
                    detail: format!("--head-mesh {}: {e}", path.display()),
                },
            )?),
            None => None,
        };
        let renderer = ObjectHoaRenderer::new(
            info.sample_rate,
            mesh.as_ref(),
            measured.as_ref(),
            self.cfg.use_cuda,
        )
        .map_err(|e| AtmosError::Refusal {
            detail: e.to_string(),
        })?;
        self.latency = renderer.latency_samples();
        self.renderer = Some(renderer);
        self.sink.begin(info.sample_rate, self.latency)
    }

    fn block(&mut self, block: &DecodedBlock<'_>) -> Result<()> {
        self.tracker.fold(self.format, block.metadata)?;
        self.tracker.refuse_spread()?;
        let samples = block.sample_count as usize;
        let silence;
        let sources: Vec<ObjectHoaSource> = match self.tracker.mono_tracks_into(
            block.pcm,
            block.sample_count,
            block.channel_count,
            &mut self.track_bufs,
        ) {
            Ok(bound) => bound
                .iter()
                .map(|id| {
                    let object = &self.tracker.objects()[id];
                    ObjectHoaSource {
                        // Ring key: the stable OAMD object id, not the frame's
                        // channel number, so a channel rebind cannot swap tracks.
                        channel: *id as usize,
                        samples: &self.track_bufs[id],
                        azimuth_deg: object.azimuth_deg,
                        elevation_deg: object.elevation_deg,
                        gain_db: object.gain_db,
                    }
                })
                .collect(),
            Err(AtmosError::NoObjects) if !empty_intro_sabotage() => {
                // A valid container can carry an intro block before any OAMD
                // metadata binds a channel to an object. That is not a
                // malformed frame: render silence for this block so the
                // renderer's timeline, STFT latency and any ring tails stay
                // aligned with the input. `ObjectHoaRenderer::process` returns
                // early for an empty source list, so feed silent tracks for
                // the known object ids (or one synthetic id when none exist).
                silence = vec![0.0; samples];
                let mut ids: Vec<u32> = self.tracker.objects().keys().copied().collect();
                ids.sort_unstable();
                if ids.is_empty() {
                    ids.push(0);
                }
                ids.iter()
                    .map(|id| {
                        let object = self.tracker.objects().get(id);
                        ObjectHoaSource {
                            channel: *id as usize,
                            samples: &silence,
                            azimuth_deg: object.map_or(0.0, |object| object.azimuth_deg),
                            elevation_deg: object.map_or(0.0, |object| object.elevation_deg),
                            gain_db: object.map_or(0.0, |object| object.gain_db),
                        }
                    })
                    .collect()
            }
            Err(error) => return Err(error),
        };
        self.renderer
            .as_mut()
            .expect("begin ran before the first block")
            .process(&sources, &mut self.out_l, &mut self.out_r)
            .map_err(|e| AtmosError::Refusal {
                detail: e.to_string(),
            })?;
        self.emit()?;
        drain_output(
            &mut self.out_l,
            &mut self.out_r,
            &mut self.written,
            self.latency,
        );
        self.object_events += count_object_events(block.metadata);
        self.records.push(block.record());
        Ok(())
    }

    fn finish(&mut self, _report: &DecodeReport) -> Result<()> {
        if let Some(renderer) = self.renderer.as_mut() {
            // Drain the STFT latency: the output is exactly input + latency.
            renderer.flush(&mut self.out_l, &mut self.out_r);
            self.emit()?;
        }
        Ok(())
    }

    fn cancelled(&self) -> bool {
        self.sink.cancelled()
    }
}

/// Decode one file and render its OAMD objects straight to binaural stereo
/// through the order-7 HOA path — no speaker bed and no panner. Each object's
/// mono channel is SH-encoded at its own direction and summed in the HOA
/// domain (`abras_core::pipeline::ObjectHoaRenderer`), so no 12/16-speaker
/// quantization enters the chain.
///
/// This is the CLI's `--bridge-mode hoa7` and is deliberately an explicit
/// call, never the library default: it is the step that colors the sound.
pub fn render_hoa7_binaural(
    src: &Path,
    opts: &AtmosOptions,
    cfg: &Hoa7Config,
    sink: &mut dyn StereoSink,
) -> Result<Hoa7Report> {
    if let (Some(sofa), Some(mesh)) = (&cfg.sofa, &cfg.head_mesh) {
        return Err(AtmosError::Refusal {
            detail: format!(
                "--sofa ({}) and --head-mesh ({}) are mutually exclusive head models; drop one",
                sofa.display(),
                mesh.display()
            ),
        });
    }
    let decoder: &'static str = if cfg.sofa.is_some() {
        "measured-sofa"
    } else if cfg.head_mesh.is_some() {
        "bem-head"
    } else {
        "snowman"
    };
    let mut run = Hoa7Run {
        cfg,
        sink,
        tracker: ObjectTracker::new(),
        track_bufs: HashMap::new(),
        format: CoordinateFormat::Cartesian,
        renderer: None,
        out_l: Vec::new(),
        out_r: Vec::new(),
        written: 0,
        latency: 0,
        rate: 0,
        source_channels: 0,
        object_events: 0,
        records: Vec::new(),
    };
    let report = decode_file(src, opts, &mut run)?;
    let rendered_objects = rendered_object_count(&run.tracker)?;
    Ok(Hoa7Report {
        decode: report,
        latency_samples: run.latency,
        decoder,
        rendered_objects,
        object_events: run.object_events,
        frame_metadata: run.records,
        sample_rate: run.rate,
        source_channels: run.source_channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_bridge::ObjectChannel;

    /// One mono object on `object_channel` of a `channel_count`-channel frame,
    /// every sample at `pcm_value`, with one metadata frame carrying the
    /// object binding and `events`.
    fn oamd_frame(
        sample_count: u32,
        channel_count: u32,
        object_channel: u32,
        pcm_value: i32,
        events: Vec<ObjectEvent>,
    ) -> abras_bridge::DecodedFrame {
        let mut pcm = Vec::with_capacity((sample_count * channel_count) as usize);
        for _ in 0..sample_count {
            for channel in 0..channel_count {
                pcm.push(if channel == object_channel {
                    pcm_value
                } else {
                    0
                });
            }
        }
        abras_bridge::DecodedFrame {
            sample_rate: 48_000,
            sample_count,
            channel_count,
            pcm,
            channel_labels: Vec::new(),
            metadata: vec![MetadataFrame {
                events,
                object_channels: vec![ObjectChannel {
                    id: 7,
                    channel: object_channel,
                }],
                channel_gains: Vec::new(),
                name_updates: Vec::new(),
                sample_pos: 0,
                ramp_duration: 0,
            }],
            drc_gain: 0.0,
            drc_ramp_duration: 0,
            dialogue_level: None,
            is_new_segment: false,
        }
    }

    fn oamd_event(pos: [f64; 3], gain_db: i8, size: [f64; 3]) -> ObjectEvent {
        ObjectEvent {
            id: 7,
            sample_pos: 0,
            has_pos: true,
            pos,
            gain_db,
            size,
            ramp_duration: 0,
        }
    }

    /// ADM Cartesian [x right, y front, z up]: 30 degrees to the left.
    fn front_left() -> [f64; 3] {
        [-0.5, 0.866_025_403_784_438_6, 0.0]
    }

    /// ADM Cartesian direction of a layout speaker. The panner's internal
    /// azimuth is 0 = front, `+` = left, so x (right) is negative on the left.
    fn speaker_direction(speaker: &abras_pan::Speaker) -> [f64; 3] {
        let azimuth = speaker.azimuth_deg.to_radians();
        let elevation = speaker.elevation_deg.to_radians();
        [
            -elevation.cos() * azimuth.sin(),
            elevation.cos() * azimuth.cos(),
            elevation.sin(),
        ]
    }

    fn tracker_for(frame: &abras_bridge::DecodedFrame) -> ObjectTracker {
        let mut tracker = ObjectTracker::new();
        tracker
            .fold(CoordinateFormat::Cartesian, &frame.metadata)
            .expect("test frame metadata folds");
        tracker
    }

    fn bed_for(layout: &'static Layout, frame: &abras_bridge::DecodedFrame) -> Vec<f64> {
        let tracker = tracker_for(frame);
        let mut panner = ObjectPanner::new(layout);
        panner
            .pan(
                &tracker,
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
            )
            .unwrap()
            .to_vec()
    }

    fn speaker_energies(bed: &[f64], speakers: usize) -> Vec<f64> {
        let mut energy = vec![0.0_f64; speakers];
        for (index, &value) in bed.iter().enumerate() {
            energy[index % speakers] += value * value;
        }
        energy
    }

    #[test]
    fn matroska_detection_uses_magic_and_extensions() {
        assert!(is_matroska(Path::new("song.mka"), b""));
        assert!(is_matroska(Path::new("movie.MKV"), b""));
        // The magic is authoritative for a file with no telling extension.
        assert!(is_matroska(Path::new("capture"), &EBML_MAGIC));
        assert!(!is_matroska(Path::new("tone.eac3"), b"\x0b\x77"));
        assert!(!is_matroska(Path::new("tone.thd"), b"\xf8\x72\x6f\xba"));
    }

    #[test]
    fn spatial_stream_selection_picks_the_first_truehd_or_mlp_stream() {
        fn streams(names: &[&str]) -> Vec<serde_json::Value> {
            names
                .iter()
                .map(|name| serde_json::json!({ "codec_name": name }))
                .collect()
        }
        // Audio-relative order, not the global stream index: `0:a:1` here.
        // `Charles_DV7.mkv` is exactly this shape: truehd at global index 1,
        // flac at global index 2, so the flac stream must never be chosen.
        assert_eq!(
            pick_spatial_audio_index(&streams(&["eac3", "truehd"])),
            Some(1)
        );
        assert_eq!(
            pick_spatial_audio_index(&streams(&["flac", "truehd", "flac"])),
            Some(1)
        );
        assert_eq!(pick_spatial_audio_index(&streams(&["mlp"])), Some(0));
        assert_eq!(
            pick_spatial_audio_index(&streams(&["truehd", "truehd"])),
            Some(0),
            "the first object stream is the one demuxed"
        );
        assert_eq!(pick_spatial_audio_index(&streams(&["flac", "ac3"])), None);
        assert_eq!(pick_spatial_audio_index(&[]), None);
    }

    #[test]
    fn no_object_stream_refusal_names_the_audio_streams() {
        let err = AtmosError::NoObjectStream {
            src: PathBuf::from("movie.mkv"),
            audio: vec!["eac3".into(), "flac".into()],
        };
        let message = err.to_string();
        assert!(message.contains("no TrueHD/MLP object stream"), "{message}");
        assert!(message.contains("eac3, flac"), "{message}");
    }

    #[test]
    fn extract_temp_names_are_unique_and_deleted_on_drop() {
        let dir = std::env::temp_dir().join(format!("abras_spatial_tmp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let a = create_extract_path(&dir, "mix", "thd").unwrap();
        let b = create_extract_path(&dir, "mix", "thd").unwrap();
        assert_ne!(a, b, "two extractions must never share a temp path");
        assert!(a.is_file() && b.is_file());
        drop(TempExtract { path: a.clone() });
        assert!(!a.exists(), "the temp stream must not survive its guard");
        assert!(b.exists());
        drop(TempExtract { path: b });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spread_is_refused_and_bound_channels_are_extracted_exactly() {
        let frame = oamd_frame(
            64,
            2,
            1,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), -6, [0.0; 3])],
        );
        let tracker = tracker_for(&frame);
        tracker
            .refuse_spread()
            .expect("a point source has no spread to refuse");
        let mut track_bufs = std::collections::HashMap::new();
        let bound = tracker
            .mono_tracks_into(
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
                &mut track_bufs,
            )
            .expect("one bound object channel");
        assert_eq!(bound.len(), 1, "only the bound channel becomes a track");
        assert_eq!(bound[0], 7);
        assert_eq!(track_bufs[&7].len(), 64);
        assert!(
            track_bufs[&7].iter().all(|v| (*v - 0.5).abs() < 1e-12),
            "the bound channel's half-scale samples must survive deinterleaving exactly"
        );
        // ADM Cartesian (x right, y front, z up); this is 30 degrees to the
        // left in the internal convention the order-7 SH encoder expects.
        let object = tracker.object(7).expect("object 7");
        assert!(
            (object.azimuth_deg - 30.0).abs() < 1e-9,
            "azimuth {}",
            object.azimuth_deg
        );
        assert!(object.elevation_deg.abs() < 1e-9);

        // The same object with a size triple is refused, naming the object and
        // the size the bus cannot carry.
        let mut sized = tracker_for(&frame);
        sized
            .fold(
                CoordinateFormat::Cartesian,
                &[MetadataFrame {
                    events: vec![oamd_event(front_left(), -6, [0.4, 0.2, 0.0])],
                    object_channels: Vec::new(),
                    channel_gains: Vec::new(),
                    name_updates: Vec::new(),
                    sample_pos: 0,
                    ramp_duration: 0,
                }],
            )
            .expect("a sized event folds");
        let err = sized.refuse_spread().unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("object 7") && message.contains("size"),
            "{message}"
        );
        assert!(
            message.contains("order-7 bus"),
            "the refusal must name the path that cannot carry spread: {message}"
        );

        // A stream with no object binding is an error, not silence.
        let unbound = oamd_frame(64, 2, 1, 0, Vec::new());
        let err = ObjectTracker::new()
            .mono_tracks_into(&unbound.pcm, 64, 2, &mut std::collections::HashMap::new())
            .unwrap_err();
        assert!(err.to_string().contains("no OAMD object channels"), "{err}");
    }

    #[test]
    fn front_left_object_reaches_only_fl() {
        let frame = oamd_frame(
            64,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), 0, [0.0; 3])],
        );
        let layout = &abras_pan::LAYOUT_714;
        let bed = bed_for(layout, &frame);
        assert_eq!(bed.len(), 64 * layout.speakers.len());
        let energy = speaker_energies(&bed, layout.speakers.len());
        let source = 64.0 * 0.25; // 64 samples at half scale
        let fl = layout
            .speakers
            .iter()
            .position(|s| s.name == "FL")
            .expect("7.1.4 has FL");
        assert!(
            (energy[fl] - source).abs() <= source * 1e-9,
            "FL energy {} != {source}",
            energy[fl]
        );
        for (index, &e) in energy.iter().enumerate() {
            if index != fl {
                assert!(
                    e <= source * 1e-12,
                    "{} received {e} from a front-left object",
                    layout.speakers[index].name
                );
            }
        }
    }

    #[test]
    fn back_centre_lands_in_bl_and_br() {
        let frame = oamd_frame(
            32,
            2,
            0,
            2_097_152, // quarter scale
            vec![oamd_event([0.0, -1.0, 0.0], 0, [0.0; 3])],
        );
        let layout = &abras_pan::LAYOUT_714;
        let bed = bed_for(layout, &frame);
        let energy = speaker_energies(&bed, layout.speakers.len());
        let source = 32.0 * 0.0625;
        let position = |name: &str| {
            layout
                .speakers
                .iter()
                .position(|s| s.name == name)
                .unwrap_or_else(|| panic!("7.1.4 has {name}"))
        };
        let (bl, br) = (position("BL"), position("BR"));
        assert!(
            (energy[bl] - source / 2.0).abs() <= source * 1e-9,
            "BL energy {} != {}",
            energy[bl],
            source / 2.0
        );
        assert!(
            (energy[br] - source / 2.0).abs() <= source * 1e-9,
            "BR energy {} != {}",
            energy[br],
            source / 2.0
        );
        for (index, &e) in energy.iter().enumerate() {
            if index != bl && index != br {
                assert!(
                    e <= source * 1e-12,
                    "{} received {e} from a back-centre object",
                    layout.speakers[index].name
                );
            }
        }
    }

    #[test]
    fn layout_916_never_feeds_bc_or_tc() {
        // The exact orender/BS.2051 set: FWL/FWR and TSL/TSR own slots 18-21,
        // and FLC/FRC/TFC/TBC are not members.
        let layout = &abras_pan::LAYOUT_916;
        assert_eq!(layout.speakers.len(), 16);
        let slots: Vec<usize> = layout.speakers.iter().map(|s| s.slot).collect();
        assert_eq!(
            slots,
            vec![0, 1, 2, 3, 18, 19, 9, 10, 4, 5, 12, 14, 20, 21, 15, 17],
            "the exact 9.1.6 bed must be MASK_9_1_6_BS2051 in yaml order"
        );
        assert!(layout.speakers.iter().all(|s| s.slot != 8 && s.slot != 11));
        // The WFX set remains available for the upmixer route.
        let wfx_slots: Vec<usize> = abras_pan::LAYOUT_916_WFX
            .speakers
            .iter()
            .map(|s| s.slot)
            .collect();
        assert_eq!(
            wfx_slots,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16, 17],
            "the WFX 9.1.6 bed must be MASK_9_1_6 in WFX order"
        );

        // Back centre stays BL/BR on 9.1.6 too; there is no virtual BC to
        // receive it and no TC above it.
        let frame = oamd_frame(
            16,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event([0.0, -1.0, 0.0], 0, [0.0; 3])],
        );
        let bed = bed_for(layout, &frame);
        assert_eq!(bed.len(), 16 * 16);
        let energy = speaker_energies(&bed, 16);
        let source = 16.0 * 0.25;
        let position = |name: &str| {
            layout
                .speakers
                .iter()
                .position(|s| s.name == name)
                .unwrap_or_else(|| panic!("9.1.6 has {name}"))
        };
        let (bl, br) = (position("BL"), position("BR"));
        assert!((energy[bl] + energy[br] - source).abs() <= source * 1e-9);
        for (index, &e) in energy.iter().enumerate() {
            if index != bl && index != br {
                assert!(
                    e <= source * 1e-12,
                    "{} received {e} from a back-centre object",
                    layout.speakers[index].name
                );
            }
        }
    }

    /// `ObjectPanner::pan`'s bed is in `layout.speakers` order, not WFX slot
    /// order: on `LAYOUT_916` (orender's yaml order) `FWL` is bed index 4 while
    /// its ascending-slot position is 12, so a consumer that trusted the old
    /// "WFX slot order" doc would read the object eight channels away.
    /// `ABRAS_SABOTAGE_SPATIAL_PAN_SLOT_ORDER=1` re-emits the bed sorted by
    /// slot and this test goes red at both indices.
    #[test]
    fn directional_object_bed_index_follows_layout_order_not_slot_order() {
        let layout = &abras_pan::LAYOUT_916;
        let fwl = layout
            .speakers
            .iter()
            .position(|speaker| speaker.name == "FWL")
            .expect("the exact 9.1.6 set has FWL");
        assert_eq!(fwl, 4, "orender's yaml order puts FWL at bed index 4");
        let mut by_slot: Vec<usize> = (0..layout.speakers.len()).collect();
        by_slot.sort_by_key(|&index| layout.speakers[index].slot);
        let fwl_slot_position = by_slot
            .iter()
            .position(|&index| index == fwl)
            .expect("FWL is in the slot order");
        assert_eq!(
            fwl_slot_position, 12,
            "FWL's ascending WFX slot position on the exact set is 12"
        );

        let samples = 16u32;
        let frame = oamd_frame(
            samples,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(
                speaker_direction(&layout.speakers[fwl]),
                0,
                [0.0; 3],
            )],
        );
        let bed = bed_for(layout, &frame);
        let energy = speaker_energies(&bed, layout.speakers.len());
        let source = f64::from(samples) * 0.25;
        assert!(
            (energy[fwl] - source).abs() <= source * 1e-9,
            "FWL (bed index {fwl}) must own an object panned at its own direction: \
             {} != {source}",
            energy[fwl]
        );
        for (index, &e) in energy.iter().enumerate() {
            if index != fwl {
                assert!(
                    e <= source * 1e-9,
                    "{} (bed index {index}) received {e} from an FWL object; the bed is \
                     in layout speaker order, not slot order",
                    layout.speakers[index].name
                );
            }
        }
    }

    /// The [`BedSink`] contract at the `BedRun` seam: the block handed to the
    /// sink is interleaved in `layout.speakers` order. Same invariant as
    /// `directional_object_bed_index_follows_layout_order_not_slot_order`, one
    /// layer up — the path `render_bed` drives for the CLI's bed route.
    /// `ABRAS_SABOTAGE_SPATIAL_PAN_SLOT_ORDER=1` reds it too.
    #[test]
    fn bed_sink_receives_blocks_in_layout_speaker_order() {
        struct Collect {
            blocks: Vec<Vec<f64>>,
        }
        impl BedSink for Collect {
            fn bed(&mut self, _sample_rate: u32, bed: &[f64]) -> Result<()> {
                self.blocks.push(bed.to_vec());
                Ok(())
            }
        }

        let layout = &abras_pan::LAYOUT_916;
        let fwl = layout
            .speakers
            .iter()
            .position(|speaker| speaker.name == "FWL")
            .expect("the exact 9.1.6 set has FWL");
        let frame = oamd_frame(
            4,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(
                speaker_direction(&layout.speakers[fwl]),
                0,
                [0.0; 3],
            )],
        );
        let events: Vec<ObjectEvent> = frame
            .metadata
            .iter()
            .flat_map(|metadata| metadata.events.clone())
            .collect();
        let mut sink = Collect { blocks: Vec::new() };
        {
            let mut run = BedRun {
                panner: ObjectPanner::new(layout),
                tracker: ObjectTracker::new(),
                sink: &mut sink,
                format: CoordinateFormat::Cartesian,
                rate: 0,
                source_channels: 0,
                object_events: 0,
                records: Vec::new(),
            };
            let block = block_with(&frame.metadata, &events, &frame.pcm, &[]);
            run.block(&block).expect("the bed run renders the block");
        }
        assert_eq!(sink.blocks.len(), 1, "one decoded block, one bed block");
        let bed = &sink.blocks[0];
        assert_eq!(bed.len(), 4 * layout.speakers.len());
        let energy = speaker_energies(bed, layout.speakers.len());
        let source = 4.0 * 0.25;
        assert!(
            (energy[fwl] - source).abs() <= source * 1e-9,
            "the sink's bed must carry FWL at layout index {fwl}: {} != {source}",
            energy[fwl]
        );
        for (index, &e) in energy.iter().enumerate() {
            if index != fwl {
                assert!(
                    e <= source * 1e-9,
                    "{} (bed index {index}) received {e} from an FWL object at the sink",
                    layout.speakers[index].name
                );
            }
        }
    }

    #[test]
    fn total_energy_follows_the_oamd_gain() {
        let source = 32.0 * 0.25; // 32 samples at half scale
        for gain_db in [-20i8, -6, -1, 0, 3] {
            for layout in [&abras_pan::LAYOUT_714, &abras_pan::LAYOUT_916] {
                let frame = oamd_frame(
                    32,
                    2,
                    0,
                    (PCM24_FULL_SCALE / 2.0) as i32,
                    vec![oamd_event([-0.2, 0.9, 0.1], gain_db, [0.4, 0.4, 0.0])],
                );
                let bed = bed_for(layout, &frame);
                let total: f64 = bed.iter().map(|x| x * x).sum();
                let expected = source * 10f64.powf(f64::from(gain_db) / 10.0);
                assert!(
                    (total - expected).abs() <= expected * 1e-9,
                    "{} at {gain_db} dB: total energy {total} != {expected}",
                    layout.name
                );
            }
        }
    }

    #[test]
    fn bed_drops_objects_without_a_channel_binding() {
        // An event for an object the stream never binds to a channel must not
        // invent audio for it, and a bound object must still render.
        let mut frame = oamd_frame(
            8,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![
                oamd_event(front_left(), 0, [0.0; 3]),
                ObjectEvent {
                    id: 9,
                    sample_pos: 0,
                    has_pos: true,
                    pos: [0.0, 1.0, 0.0],
                    gain_db: 0,
                    size: [0.0; 3],
                    ramp_duration: 0,
                },
            ],
        );
        frame.metadata[0].object_channels.truncate(1); // only object 7 is bound
        let layout = &abras_pan::LAYOUT_714;
        let bed = bed_for(layout, &frame);
        let energy = speaker_energies(&bed, layout.speakers.len());
        let source = 8.0 * 0.25;
        let fl = layout.speakers.iter().position(|s| s.name == "FL").unwrap();
        let fc = layout.speakers.iter().position(|s| s.name == "FC").unwrap();
        assert!((energy[fl] - source).abs() <= source * 1e-9);
        assert!(
            energy[fc] <= source * 1e-12,
            "an unbound object at front centre leaked into FC"
        );
    }

    #[test]
    fn bed_clamps_an_overshooting_sum_instead_of_wrapping() {
        // Two full-scale objects in the same direction sum past full scale;
        // the 24-bit conversion must clamp, never sign-wrap.
        let mut frame = oamd_frame(
            4,
            4,
            0,
            (PCM24_FULL_SCALE * 0.75) as i32,
            vec![oamd_event([0.0, 1.0, 0.0], 0, [0.0; 3])],
        );
        frame.metadata[0]
            .object_channels
            .push(ObjectChannel { id: 8, channel: 2 });
        frame.metadata[0].events.push(ObjectEvent {
            id: 8,
            sample_pos: 0,
            has_pos: true,
            pos: [0.0, 1.0, 0.0],
            gain_db: 0,
            size: [0.0; 3],
            ramp_duration: 0,
        });
        for sample in 0..4 {
            frame.pcm[sample * 4 + 2] = (PCM24_FULL_SCALE * 0.75) as i32;
        }
        let layout = &abras_pan::LAYOUT_714;
        let bed = bed_for(layout, &frame);
        let pcm: Vec<i32> = bed
            .iter()
            .map(|&x| {
                (x * PCM24_FULL_SCALE)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i32
            })
            .collect();
        assert_eq!(pcm.len(), bed.len());
        const RANGE: std::ops::RangeInclusive<i32> = -(1 << 23)..=(1 << 23) - 1;
        assert!(pcm.iter().all(|&s| RANGE.contains(&s)));
        let fc = layout.speakers.iter().position(|s| s.name == "FC").unwrap();
        // Front centre, two objects at 0.75: 1.5 full scale, clamped.
        assert_eq!(pcm[fc], (1 << 23) - 1);
    }

    #[test]
    fn pan_cache_invalidates_when_an_object_moves() {
        let layout = &abras_pan::LAYOUT_714;
        let pcm_value = (PCM24_FULL_SCALE / 2.0) as i32;
        // ADM Cartesian [x right, y front, z up]: front centre, then 30° left.
        let at_front = oamd_frame(
            8,
            2,
            0,
            pcm_value,
            vec![oamd_event([0.0, 1.0, 0.0], 0, [0.0; 3])],
        );
        let at_left = oamd_frame(
            8,
            2,
            0,
            pcm_value,
            vec![oamd_event(front_left(), 0, [0.0; 3])],
        );

        let mut tracker = tracker_for(&at_front);
        let mut panner = ObjectPanner::new(layout);
        let first = panner.pan(&tracker, &at_front.pcm, 8, 2).unwrap().to_vec();
        tracker
            .fold(CoordinateFormat::Cartesian, &at_left.metadata)
            .expect("the moved frame folds");
        let moved = panner.pan(&tracker, &at_left.pcm, 8, 2).unwrap().to_vec();

        // Reference: fresh object state and a fresh cache for the moved frame.
        let fresh = tracker_for(&at_left);
        let reference = ObjectPanner::new(layout)
            .pan(&fresh, &at_left.pcm, 8, 2)
            .unwrap()
            .to_vec();
        assert_ne!(first, moved);
        assert_eq!(
            moved, reference,
            "the gain cache served the old direction after the object moved"
        );
    }

    #[test]
    fn pan_cache_hit_skips_recomputation_and_keeps_buffer_capacity() {
        let layout = &abras_pan::LAYOUT_714;
        let frame = oamd_frame(
            512,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), -3, [0.2, 0.1, 0.0])],
        );
        let tracker = tracker_for(&frame);
        let mut panner = ObjectPanner::new(layout);
        reset_pan_compute_calls();
        for _ in 0..64 {
            let bed = panner.pan(&tracker, &frame.pcm, 512, 2).unwrap();
            assert_eq!(bed.len(), 512 * layout.speakers.len());
        }
        let capacity = panner.bed_capacity();
        let recomputes = pan_compute_calls();
        println!(
            "pan cache: {recomputes} gain recomputation(s) over 64 identical-state frames; \
             bed capacity {capacity} f64"
        );
        assert_eq!(
            recomputes, 1,
            "a steady-state stream recomputed pan gains {recomputes} times, not once"
        );
        assert!(capacity >= 512 * layout.speakers.len());
    }

    /// Transparency over a moving event stream: a persistent cache fed 64
    /// frames of position/gain/size updates must produce bit-identical beds to
    /// re-folding fresh object state and a fresh cache on every frame. Under
    /// `ABRAS_SABOTAGE_PAN_CACHE=1|true` the stale direction diverges on frame 1.
    #[test]
    fn pan_cache_is_transparent_over_a_moving_event_stream() {
        let layout = &abras_pan::LAYOUT_714;
        let mut tracker = ObjectTracker::new();
        let mut panner = ObjectPanner::new(layout);
        for tick in 0..64u32 {
            let angle = tick as f64 * 0.2;
            let pos = [
                angle.sin() * 0.8,
                angle.cos() * 0.8,
                0.2 * (tick as f64 * 0.1).sin(),
            ];
            let gain_db = -12 + (tick % 7) as i8;
            let size = if tick % 5 == 0 {
                [0.3, 0.2, 0.0]
            } else {
                [0.0; 3]
            };
            let frame = oamd_frame(
                64,
                2,
                0,
                (PCM24_FULL_SCALE / 2.0) as i32,
                vec![oamd_event(pos, gain_db, size)],
            );
            tracker
                .fold(CoordinateFormat::Cartesian, &frame.metadata)
                .expect("moving event folds");
            let cached_bed = panner.pan(&tracker, &frame.pcm, 64, 2).unwrap().to_vec();
            let fresh = tracker_for(&frame);
            let reference = ObjectPanner::new(layout)
                .pan(&fresh, &frame.pcm, 64, 2)
                .unwrap()
                .to_vec();
            assert_eq!(
                cached_bed, reference,
                "frame {tick} diverged from a fresh pan"
            );
        }
    }

    /// The canonical bus must be transparent: one object at a known direction
    /// and gain appears in the HOA slice as exactly `sample * 10^(dB/20) * Y`,
    /// with no normalization, no HRTF, no filtering. `ABRAS_SABOTAGE_SPATIAL_BUS_COLOR`
    /// injects -6.02 dB and this test goes red.
    #[test]
    fn hoa_bus_preserves_every_oamd_direction_and_gain() {
        let samples = 8u32;
        let channels = 4u32;
        let frame = oamd_frame(
            samples,
            channels,
            1,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), -6, [0.0; 3])],
        );
        let tracker = tracker_for(&frame);
        let mut hoa = Vec::new();
        encode_hoa_block(&tracker, &frame.pcm, samples, channels, &mut hoa).unwrap();
        assert_eq!(hoa.len(), samples as usize * HOA_CHANNELS);
        let y = abras_core::hoa::eval_sh_order7(30f64.to_radians(), 0.0);
        let gain = abras_pan::gain_db_to_linear(-6.0);
        assert!(
            (gain - 0.501_187_233_627_272_8).abs() < 1e-15,
            "the OAMD gain law must stay 10^(dB/20)"
        );
        for sample in 0..samples as usize {
            for channel in 0..HOA_CHANNELS {
                let got = hoa[sample * HOA_CHANNELS + channel];
                let want = 0.5 * gain * y[channel];
                assert!(
                    (got - want).abs() <= 1e-12,
                    "HOA[{sample}][{channel}] = {got}, expected exactly {want} \
                     (direction/gain must survive the bus untouched)"
                );
            }
        }
    }

    #[test]
    fn hoa_bus_refuses_spread_rather_than_collapsing_to_a_point() {
        let frame = oamd_frame(
            4,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), 0, [0.4, 0.2, 0.0])],
        );
        let tracker = tracker_for(&frame);
        let mut hoa = Vec::new();
        match encode_hoa_block(&tracker, &frame.pcm, 4, 2, &mut hoa) {
            Err(AtmosError::Spread { id, size }) => {
                assert_eq!(id, 7);
                assert_eq!(size, [0.4, 0.2, 0.0]);
            }
            other => panic!("a sized object must be refused, got {other:?}"),
        }
    }

    /// One deterministic non-silent signal for the HOA7 drain tests.
    fn hoa7_test_signal(len: usize) -> Vec<f64> {
        let mut x = vec![0.0; len];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for value in &mut x {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *value = 0.2 * ((state >> 33) as f64 / (1u64 << 31) as f64 - 1.0);
        }
        x
    }

    /// Drive `ObjectHoaRenderer` through the exact append/emit/drain loop of
    /// `Hoa7Run` and return the interleaved output plus the largest retained
    /// span seen after a drain.
    fn hoa7_render(signal: &[f64], frame: usize, drain: bool) -> (Vec<f64>, usize, usize) {
        let mut renderer = ObjectHoaRenderer::new(8_000, None, None, false).expect("renderer");
        let latency = renderer.latency_samples();
        let mut out_l: Vec<f64> = Vec::new();
        let mut out_r: Vec<f64> = Vec::new();
        let mut written = 0usize;
        let mut emitted: Vec<f64> = Vec::new();
        let mut max_retained = 0usize;
        for chunk in signal.chunks(frame) {
            let sources = [ObjectHoaSource {
                channel: 0,
                samples: chunk,
                azimuth_deg: 30.0,
                elevation_deg: 0.0,
                gain_db: -3.0,
            }];
            renderer
                .process(&sources, &mut out_l, &mut out_r)
                .expect("process");
            if out_l.len() > written {
                for i in written..out_l.len() {
                    emitted.push(out_l[i]);
                    emitted.push(out_r[i]);
                }
                written = out_l.len();
            }
            if drain {
                drain_output(&mut out_l, &mut out_r, &mut written, latency);
            }
            max_retained = max_retained.max(out_l.len());
            assert_eq!(out_l.len(), out_r.len());
        }
        renderer.flush(&mut out_l, &mut out_r);
        if out_l.len() > written {
            for i in written..out_l.len() {
                emitted.push(out_l[i]);
                emitted.push(out_r[i]);
            }
        }
        (emitted, max_retained, latency)
    }

    /// The retained HOA7 output is bounded by the STFT latency tail, not the
    /// stream length. `ABRAS_SABOTAGE_HOA7_RETAIN=1` skips every drain and the
    /// bound goes red; unset, it is green.
    #[test]
    fn hoa7_retained_output_stays_bounded_across_a_long_stream() {
        let frame = 512usize;
        let signal = hoa7_test_signal(frame * 64);
        let (_, max_retained, latency) = hoa7_render(&signal, frame, true);
        let bound = 2 * latency + 2 * frame;
        println!(
            "hoa7 retained span: max {max_retained} samples over 64 frames; \
             latency {latency}, bound {bound}"
        );
        assert!(
            max_retained <= bound,
            "retained {max_retained} samples exceeds the O(latency) bound {bound}"
        );
    }

    /// Draining changes storage only: the same stream rendered with the drain
    /// and with whole-stream retention must produce identical output samples.
    #[test]
    fn hoa7_drain_is_storage_only_and_preserves_every_sample() {
        let frame = 300usize; // deliberately not hop-aligned
        let signal = hoa7_test_signal(frame * 48);
        let (drained, drained_max, latency) = hoa7_render(&signal, frame, true);
        let (retained, retained_max, _) = hoa7_render(&signal, frame, false);
        println!(
            "hoa7 drain equivalence: {} samples identical; retained max {drained_max} \
             (drained) vs {retained_max} (undrained) samples, latency {latency}",
            drained.len()
        );
        assert_eq!(
            drained.len(),
            retained.len(),
            "the drained and retained renders wrote different sample counts"
        );
        assert_eq!(drained, retained, "draining the output changed samples");
    }

    #[test]
    fn probe_reports_a_missing_plugin_dir_as_an_absence_not_an_error() {
        let dir = std::env::temp_dir().join(format!("abras_spatial_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let probe = probe(&dir);
        assert!(!probe.usable, "an empty plugin dir must not be usable");
        assert!(probe.plugins.is_empty());
        assert!(probe.codecs.is_empty());
        assert!(!probe.absence.is_empty(), "the absence must be explainable");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn codec_extension_fallback_names_only_bridge_codecs() {
        assert_eq!(codec_for_input(Path::new("a.thd")), Some("truehd"));
        assert_eq!(codec_for_input(Path::new("a.MLP")), Some("truehd"));
        assert_eq!(codec_for_input(Path::new("a.ac3")), Some("ac3"));
        assert_eq!(codec_for_input(Path::new("a.eac3")), Some("eac3"));
        assert_eq!(codec_for_input(Path::new("a.ec3")), Some("eac3"));
        assert_eq!(codec_for_input(Path::new("a.dtshd")), Some("dts"));
        assert_eq!(codec_for_input(Path::new("a.iamf")), Some("iamf"));
        // Everything else is unclaimed by extension and must stay unclaimed.
        assert_eq!(codec_for_input(Path::new("a.mka")), None);
        assert_eq!(codec_for_input(Path::new("a.wav")), None);
        assert_eq!(codec_for_input(Path::new("a")), None);
    }

    fn two_event_metadata() -> Vec<MetadataFrame> {
        vec![MetadataFrame {
            events: vec![
                oamd_event(front_left(), -6, [0.0; 3]),
                oamd_event(front_left(), 0, [0.0; 3]),
            ],
            object_channels: vec![ObjectChannel { id: 7, channel: 0 }],
            channel_gains: Vec::new(),
            name_updates: Vec::new(),
            sample_pos: 0,
            ramp_duration: 0,
        }]
    }

    fn block_with<'a>(
        metadata: &'a [MetadataFrame],
        events: &'a [ObjectEvent],
        pcm: &'a [i32],
        hoa: &'a [f64],
    ) -> DecodedBlock<'a> {
        DecodedBlock {
            sample_rate: 48_000,
            sample_count: 4,
            channel_count: 2,
            pcm,
            channel_labels: &[],
            metadata,
            drc_gain: 0.0,
            drc_ramp_duration: 0,
            dialogue_level: None,
            is_new_segment: false,
            bed: &[],
            events,
            hoa,
            spread: None,
        }
    }

    /// `object_events` is a property of the stream, not of the sink: a bed run
    /// (whose `wants_bus` is false) and the hoa7-bus run must count exactly the
    /// OAMD events the decode loop saw. `ABRAS_SABOTAGE_SPATIAL_DROP_EVENTS=1`
    /// counts zero, the pre-fix behaviour, and this test goes red.
    #[test]
    fn object_events_are_counted_whether_or_not_the_bus_was_requested() {
        let metadata = two_event_metadata();
        let events: Vec<ObjectEvent> = metadata.iter().flat_map(|m| m.events.clone()).collect();
        let pcm = vec![0i32; 8];
        let block = block_with(&metadata, &events, &pcm, &[]);
        assert_eq!(count_object_events(&metadata), 2);

        struct NullBed;
        impl BedSink for NullBed {
            fn bed(&mut self, _sample_rate: u32, _bed: &[f64]) -> Result<()> {
                Ok(())
            }
        }
        let mut bed_sink = NullBed;
        let mut bed_run = BedRun {
            panner: ObjectPanner::new(&abras_pan::LAYOUT_714),
            tracker: ObjectTracker::new(),
            sink: &mut bed_sink,
            format: CoordinateFormat::Cartesian,
            rate: 0,
            source_channels: 0,
            object_events: 0,
            records: Vec::new(),
        };
        assert!(
            !bed_run.wants_bus(),
            "the bed run must not pay the HOA cost"
        );
        bed_run.block(&block).expect("a bound object pans");
        assert_eq!(
            bed_run.object_events, 2,
            "the bed report dropped OAMD events because its sink did not ask for the bus"
        );
        drop(bed_run);

        struct Collect(Vec<f64>);
        impl HoaBusSink for Collect {
            fn bus(&mut self, _sample_rate: u32, hoa: &[f64]) -> Result<()> {
                self.0.extend_from_slice(hoa);
                Ok(())
            }
        }
        let hoa = vec![0.0f64; 4 * HOA_CHANNELS];
        let bus_block = block_with(&metadata, &events, &pcm, &hoa);
        let mut collect = Collect(Vec::new());
        let mut bus_run = HoaBusRun {
            sink: &mut collect,
            tracker: ObjectTracker::new(),
            format: CoordinateFormat::Cartesian,
            rate: 0,
            source_channels: 0,
            object_events: 0,
            records: Vec::new(),
        };
        assert!(bus_run.wants_bus());
        bus_run.block(&bus_block).expect("one bus block");
        assert_eq!(bus_run.object_events, 2, "the bus report dropped events");
        drop(bus_run);
        assert_eq!(collect.0.len(), hoa.len(), "the whole bus reached the sink");

        // The binaural report is the third counting path; it shares the same
        // helper and must report the same number, with no bus requested.
        struct NullStereo;
        impl StereoSink for NullStereo {
            fn begin(&mut self, _sample_rate: u32, _latency_samples: usize) -> Result<()> {
                Ok(())
            }
            fn stereo(&mut self, _left: &[f64], _right: &[f64]) -> Result<()> {
                Ok(())
            }
        }
        let cfg = Hoa7Config::default();
        let mut stereo = NullStereo;
        let mut hoa7_run = Hoa7Run {
            cfg: &cfg,
            sink: &mut stereo,
            tracker: ObjectTracker::new(),
            track_bufs: HashMap::new(),
            format: CoordinateFormat::Cartesian,
            renderer: None,
            out_l: Vec::new(),
            out_r: Vec::new(),
            written: 0,
            latency: 0,
            rate: 0,
            source_channels: 0,
            object_events: 0,
            records: Vec::new(),
        };
        hoa7_run
            .begin(&StreamInfo {
                sample_rate: 8_000,
                channels: 2,
                channel_labels: Vec::new(),
                plugin: PathBuf::from("test-plugin"),
                codec: "truehd".to_string(),
                coordinate_format: CoordinateFormat::Cartesian,
                demux: None,
            })
            .expect("build the snowman renderer");
        hoa7_run.block(&block).expect("one binaural block");
        assert_eq!(
            hoa7_run.object_events, 2,
            "the binaural report dropped OAMD events"
        );
        drop(hoa7_run);
    }

    /// A valid container can deliver an intro block before any OAMD metadata
    /// binds an object. `Hoa7Run::block` used to propagate `NoObjects` and fail
    /// the whole stream; it must render silence for that block instead.
    /// `ABRAS_SABOTAGE_SPATIAL_EMPTY_INTRO=1` restores the `?` and turns the
    /// first block below red.
    #[test]
    fn hoa7_accepts_an_intro_block_before_any_object_binds() {
        struct CountStereo {
            begins: usize,
            latency: usize,
            samples: usize,
        }
        impl StereoSink for CountStereo {
            fn begin(&mut self, _sample_rate: u32, latency_samples: usize) -> Result<()> {
                self.begins += 1;
                self.latency = latency_samples;
                Ok(())
            }
            fn stereo(&mut self, left: &[f64], right: &[f64]) -> Result<()> {
                assert_eq!(left.len(), right.len());
                self.samples += left.len();
                Ok(())
            }
        }

        let cfg = Hoa7Config::default();
        let mut sink = CountStereo {
            begins: 0,
            latency: 0,
            samples: 0,
        };
        let mut run = Hoa7Run {
            cfg: &cfg,
            sink: &mut sink,
            tracker: ObjectTracker::new(),
            track_bufs: HashMap::new(),
            format: CoordinateFormat::Cartesian,
            renderer: None,
            out_l: Vec::new(),
            out_r: Vec::new(),
            written: 0,
            latency: 0,
            rate: 0,
            source_channels: 0,
            object_events: 0,
            records: Vec::new(),
        };
        run.begin(&StreamInfo {
            sample_rate: 8_000,
            channels: 2,
            channel_labels: Vec::new(),
            plugin: PathBuf::from("test-plugin"),
            codec: "truehd".to_string(),
            coordinate_format: CoordinateFormat::Cartesian,
            demux: None,
        })
        .expect("build the snowman renderer");

        // The direct extractor keeps its typed refusal: only the streaming run
        // treats an unbound-but-valid frame as an intro.
        let mut bufs = HashMap::new();
        assert!(
            matches!(
                run.tracker.mono_tracks_into(&[0i32; 8], 4, 2, &mut bufs),
                Err(AtmosError::NoObjects)
            ),
            "mono_tracks_into must keep `NoObjects` for its direct callers"
        );

        let pcm = vec![0i32; 8];
        let intro = block_with(&[], &[], &pcm, &[]);
        run.block(&intro)
            .expect("a valid intro block before objects bind renders silence");

        let metadata = two_event_metadata();
        let events: Vec<ObjectEvent> = metadata.iter().flat_map(|m| m.events.clone()).collect();
        let bound = block_with(&metadata, &events, &pcm, &[]);
        run.block(&bound)
            .expect("the first bound object block still renders");
        assert_eq!(run.object_events, 2);
        drop(run);
        assert_eq!(sink.begins, 1);
        assert!(sink.latency > 0);
        // At 8 kHz the renderer's STFT latency is longer than the four-frame
        // intro, so no audio is expected yet; the point is that the timeline
        // advanced instead of the run failing.
        assert!(sink.samples <= 8);
    }

    /// The bus WAV is the GUI's contract: 64 interleaved channels of 32-bit
    /// float, samples exactly `f64 as f32`, and the same exact direction/gain
    /// as the canonical bus. `ABRAS_SABOTAGE_SPATIAL_BUS_COLOR=1` halves the bus
    /// and this test goes red.
    #[test]
    fn hoa7_bus_wav_is_64_channel_f32_and_preserves_direction_and_gain() {
        let samples = 8u32;
        let channels = 4u32;
        let frame = oamd_frame(
            samples,
            channels,
            1,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), -6, [0.0; 3])],
        );
        let tracker = tracker_for(&frame);
        let mut hoa = Vec::new();
        encode_hoa_block(&tracker, &frame.pcm, samples, channels, &mut hoa).unwrap();
        assert_eq!(hoa.len(), samples as usize * HOA_CHANNELS);

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras_spatial_buswav_{}_{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bus.wav");
        write_hoa7_bus_wav(&path, 48_000, &hoa).expect("write the bus WAV");

        let (info, data_off) = abras_core::wav::read_info(&path).expect("parse the bus WAV");
        assert!(info.float, "the bus must be float, not integer PCM");
        assert_eq!(info.bits, 32, "the bus must be 32-bit float");
        assert_eq!(info.channels as usize, HOA_CHANNELS);
        assert_eq!(
            info.mask,
            Some(0),
            "the ACN bus must declare no speaker layout: a mask would let a reader \
             reorder the 64 ambisonic channels"
        );
        assert_eq!(info.rate, 48_000);
        assert_eq!(info.data_len as usize, hoa.len() * 4);

        use std::io::{Read as _, Seek as _};
        let mut file = std::fs::File::open(&path).unwrap();
        file.seek(std::io::SeekFrom::Start(data_off)).unwrap();
        let mut raw = vec![0u8; info.data_len as usize];
        file.read_exact(&mut raw).unwrap();
        let (words, _) = raw.as_chunks::<4>();
        assert_eq!(words.len(), hoa.len());
        let y = abras_core::hoa::eval_sh_order7(30f64.to_radians(), 0.0);
        let gain = abras_pan::gain_db_to_linear(-6.0);
        for (index, chunk) in words.iter().enumerate() {
            let got = f32::from_le_bytes(*chunk);
            let want = hoa[index] as f32;
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "bus sample {index} is not the exact f64 -> f32 widening: {got} != {want}"
            );
            let exact = 0.5 * gain * y[index % HOA_CHANNELS];
            assert!(
                (f64::from(got) - exact).abs() <= 1e-6,
                "bus sample {index} = {got}, expected {exact}: the direction/gain was \
                 colored before the bus"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The streaming writer used for whole programs must produce byte-for-byte
    /// the same file as `write_hoa7_bus_wav` / `write_f32_fact` for the same
    /// bus split across blocks, and report the data size it wrote.
    #[test]
    fn streaming_bus_writer_is_byte_identical_to_write_hoa7_bus_wav() {
        let frame_a = oamd_frame(
            8,
            4,
            1,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), -6, [0.0; 3])],
        );
        let tracker_a = tracker_for(&frame_a);
        let mut hoa = Vec::new();
        encode_hoa_block(&tracker_a, &frame_a.pcm, 8, 4, &mut hoa).unwrap();
        let frame_b = oamd_frame(
            8,
            4,
            1,
            (PCM24_FULL_SCALE / 3.0) as i32,
            vec![oamd_event([0.0, 0.6, 0.8], -3, [0.0; 3])],
        );
        let tracker_b = tracker_for(&frame_b);
        let mut hoa_b = Vec::new();
        encode_hoa_block(&tracker_b, &frame_b.pcm, 8, 4, &mut hoa_b).unwrap();
        hoa.extend_from_slice(&hoa_b);

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras_spatial_buswriter_{}_{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let reference = dir.join("reference.wav");
        let streamed = dir.join("streamed.wav");
        write_hoa7_bus_wav(&reference, 48_000, &hoa).expect("write the reference WAV");

        let mut writer = HoaBusWavWriter::create(&streamed, 48_000).expect("create the stream");
        writer.write(&hoa[..8 * HOA_CHANNELS]).expect("first block");
        writer
            .write(&hoa[8 * HOA_CHANNELS..])
            .expect("second block");
        let data_bytes = writer.finish().expect("patch the header");
        assert_eq!(
            data_bytes as usize,
            hoa.len() * 4,
            "finish must report exactly the data bytes written"
        );

        let want = std::fs::read(&reference).unwrap();
        let got = std::fs::read(&streamed).unwrap();
        assert_eq!(
            want.len(),
            got.len(),
            "the streamed file has a different size"
        );
        assert_eq!(
            want, got,
            "the streaming writer's bytes must match write_hoa7_bus_wav exactly"
        );
        let (info, _) = abras_core::wav::read_info(&streamed).expect("parse the streamed WAV");
        assert!(info.float);
        assert_eq!(info.bits, 32);
        assert_eq!(info.channels as usize, HOA_CHANNELS);
        assert_eq!(
            info.mask,
            Some(0),
            "the streamed ACN bus must declare no speaker layout either"
        );
        assert_eq!(info.frames(), 16);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The streaming bus writer must not stop at RIFF's 32-bit size boundary:
    /// the old container refused any projection past 4 GiB (about 349 s at
    /// 48 kHz) and dropped a real episode to the bed route. The payload is
    /// simulated — writing 4 GiB in a unit test would be absurd — but the
    /// capacity decision and the emitted container are the production ones.
    /// `ABRAS_SABOTAGE_BUS_RIFF=1` restores RIFF and the old ceiling, and this
    /// test goes red.
    #[test]
    fn bus_writer_accepts_payloads_past_the_old_riff_limit() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras_spatial_rf64_boundary_{}_{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("long-bus.wav");

        let mut writer = HoaBusWavWriter::create(&path, 48_000).expect("create");
        let past_riff = u32::MAX as u64 + 1;
        assert!(
            writer.check_capacity(past_riff).is_ok(),
            "an RF64 bus must accept a projected payload past 4 GiB"
        );
        assert!(
            writer.check_capacity(BUS_WAV_DATA_LIMIT + 1).is_err(),
            "the writer must still refuse a payload past its own cap"
        );
        writer
            .write(&vec![0.0f64; HOA_CHANNELS])
            .expect("one frame");
        assert_eq!(writer.finish().expect("finish"), (HOA_CHANNELS * 4) as u64);

        let bytes = std::fs::read(&path).expect("read back");
        assert_eq!(&bytes[0..4], b"RF64", "the bus must be an RF64 file");
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            u32::MAX,
            "the RF64 riff size field carries the sentinel"
        );
        assert_eq!(
            u64::from_le_bytes(bytes[20..28].try_into().unwrap()),
            bytes.len() as u64 - 8,
            "ds64 riffSize"
        );
        let (info, off) = abras_core::wav::read_info(&path).expect("parse the RF64 bus");
        assert!(info.rf64);
        assert_eq!(info.channels as usize, HOA_CHANNELS);
        assert_eq!(info.data_len, (HOA_CHANNELS * 4) as u64);
        assert_eq!(off as usize + info.data_len as usize, bytes.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The bus run refuses an OAMD size/spread with the object id and size,
    /// before the sink sees a block — never a zeroed or point-collapsed HOA
    /// frame.
    #[test]
    fn hoa7_bus_run_refuses_spread_before_the_sink() {
        let sized = vec![MetadataFrame {
            events: vec![oamd_event(front_left(), -6, [0.4, 0.2, 0.0])],
            object_channels: vec![ObjectChannel { id: 7, channel: 0 }],
            channel_gains: Vec::new(),
            name_updates: Vec::new(),
            sample_pos: 0,
            ramp_duration: 0,
        }];
        let events: Vec<ObjectEvent> = sized.iter().flat_map(|m| m.events.clone()).collect();
        let pcm = vec![0i32; 8];
        let block = block_with(&sized, &events, &pcm, &[]);

        struct Counting(usize);
        impl HoaBusSink for Counting {
            fn bus(&mut self, _sample_rate: u32, hoa: &[f64]) -> Result<()> {
                self.0 += hoa.len();
                Ok(())
            }
        }
        let mut sink = Counting(0);
        let mut run = HoaBusRun {
            sink: &mut sink,
            tracker: ObjectTracker::new(),
            format: CoordinateFormat::Cartesian,
            rate: 0,
            source_channels: 0,
            object_events: 0,
            records: Vec::new(),
        };
        match run.block(&block) {
            Err(AtmosError::Spread { id, size }) => {
                assert_eq!(id, 7);
                assert_eq!(size, [0.4, 0.2, 0.0]);
            }
            other => panic!("a sized object must be refused, got {other:?}"),
        }
        drop(run);
        assert_eq!(sink.0, 0, "a refused block must never reach the sink");
    }

    /// An abandoned streaming writer must not leave a partial WAV behind; a
    /// finished one must keep its file. `ABRAS_SABOTAGE_SPATIAL_WAV_ABANDON=1`
    /// skips the cleanup, the pre-fix behaviour, and this test goes red.
    #[test]
    fn abandoned_bus_writer_leaves_no_partial_wav() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras_spatial_abandon_{}_{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let block = vec![0.0f64; HOA_CHANNELS];

        let abandoned = dir.join("abandoned.wav");
        {
            let mut writer = HoaBusWavWriter::create(&abandoned, 48_000).expect("create");
            writer.write(&block).expect("write one block");
            assert!(abandoned.is_file(), "the writer must create its file");
        }
        assert!(
            !abandoned.exists(),
            "an abandoned writer left a partial WAV on disk"
        );

        let finished = dir.join("finished.wav");
        let mut writer = HoaBusWavWriter::create(&finished, 48_000).expect("create");
        writer.write(&block).expect("write one block");
        let bytes = writer.finish().expect("finish");
        assert_eq!(bytes as usize, block.len() * 4);
        assert!(finished.is_file(), "a finished writer must keep its WAV");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An object that never carries audio cannot spread anything: its OAMD
    /// size must not refuse a bus the bound objects can carry.
    /// `ABRAS_SABOTAGE_SPATIAL_SPREAD_UNBOUND=1` restores the pre-fix refusal
    /// and this test goes red.
    #[test]
    fn sized_unbound_objects_do_not_refuse_a_valid_bus() {
        let frame = oamd_frame(
            8,
            2,
            0,
            (PCM24_FULL_SCALE / 2.0) as i32,
            vec![oamd_event(front_left(), 0, [0.0; 3])],
        );
        let mut tracker = tracker_for(&frame);
        tracker
            .fold(
                CoordinateFormat::Cartesian,
                &[MetadataFrame {
                    events: vec![ObjectEvent {
                        id: 9,
                        sample_pos: 0,
                        has_pos: true,
                        pos: [0.0, 1.0, 0.0],
                        gain_db: 0,
                        size: [0.4, 0.2, 0.0],
                        ramp_duration: 0,
                    }],
                    object_channels: Vec::new(),
                    channel_gains: Vec::new(),
                    name_updates: Vec::new(),
                    sample_pos: 0,
                    ramp_duration: 0,
                }],
            )
            .expect("a sized unbound event folds");
        tracker
            .refuse_spread()
            .expect("an unbound object carries no audio, so its size cannot reach the bus");
        let mut hoa = Vec::new();
        encode_hoa_block(&tracker, &frame.pcm, 8, 2, &mut hoa)
            .expect("the bound point source still encodes");
    }

    /// The spread refusal must name the lowest sized object id regardless of
    /// the tracker's hash order. `ABRAS_SABOTAGE_SPATIAL_SPREAD_ORDER=1`
    /// reports the highest instead and this test goes red.
    #[test]
    fn spread_refusal_names_the_lowest_sized_object_id() {
        let mut tracker = ObjectTracker::new();
        let sized = |id: u32| ObjectEvent {
            id,
            sample_pos: 0,
            has_pos: true,
            pos: [0.0, 1.0, 0.0],
            gain_db: 0,
            size: [0.1 * f64::from(id), 0.0, 0.0],
            ramp_duration: 0,
        };
        tracker
            .fold(
                CoordinateFormat::Cartesian,
                &[MetadataFrame {
                    events: vec![sized(9), sized(3)],
                    object_channels: vec![
                        ObjectChannel { id: 9, channel: 1 },
                        ObjectChannel { id: 3, channel: 0 },
                    ],
                    channel_gains: Vec::new(),
                    name_updates: Vec::new(),
                    sample_pos: 0,
                    ramp_duration: 0,
                }],
            )
            .expect("two sized bound events fold");
        match tracker.refuse_spread() {
            Err(AtmosError::Spread { id, .. }) => assert_eq!(
                id, 3,
                "the refusal must name the lowest sized object id, not hash order"
            ),
            other => panic!("two sized bound objects must be refused, got {other:?}"),
        }
    }

    /// Every explicit render refuses a stream that never binds an object to a
    /// channel; none may report a successful run of silence.
    /// `ABRAS_SABOTAGE_SPATIAL_NO_OBJECTS_OK=1` restores the pre-fix
    /// binaural behaviour and this test goes red.
    #[test]
    fn every_explicit_render_refuses_a_stream_with_no_bound_object() {
        assert!(matches!(
            rendered_object_count(&ObjectTracker::new()),
            Err(AtmosError::NoObjects)
        ));

        // An event-only object (no channel binding) carries no audio: it is
        // still not renderable.
        let mut unbound = ObjectTracker::new();
        unbound
            .fold(
                CoordinateFormat::Cartesian,
                &[MetadataFrame {
                    events: vec![oamd_event(front_left(), 0, [0.0; 3])],
                    object_channels: Vec::new(),
                    channel_gains: Vec::new(),
                    name_updates: Vec::new(),
                    sample_pos: 0,
                    ramp_duration: 0,
                }],
            )
            .expect("an event without a binding folds");
        assert!(matches!(
            rendered_object_count(&unbound),
            Err(AtmosError::NoObjects)
        ));

        let frame = oamd_frame(4, 2, 0, 0, vec![oamd_event(front_left(), 0, [0.0; 3])]);
        assert_eq!(
            rendered_object_count(&tracker_for(&frame)).expect("one bound object"),
            1
        );
    }

    /// A position that produces a non-finite direction must be a typed refusal
    /// before it reaches object state: a NaN direction would poison all 64
    /// channels of the order-7 bus. `ABRAS_SABOTAGE_SPATIAL_NAN_POS=1` accepts
    /// it (the pre-fix behaviour) and this test goes red.
    #[test]
    fn non_finite_object_positions_are_refused_before_they_poison_the_bus() {
        let metadata = |pos: [f64; 3]| {
            vec![MetadataFrame {
                events: vec![ObjectEvent {
                    pos,
                    ..oamd_event([0.0, 1.0, 0.0], 0, [0.0; 3])
                }],
                object_channels: vec![ObjectChannel { id: 7, channel: 0 }],
                channel_gains: Vec::new(),
                name_updates: Vec::new(),
                sample_pos: 0,
                ramp_duration: 0,
            }]
        };
        for bad in [
            [f64::NAN, 0.0, 1.0],
            [0.0, f64::NAN, 1.0],
            [0.0, 1.0, f64::NAN],
            // Horizontal magnitude zero: the pole branch used to launder this
            // into front centre, so the tracker never saw a non-finite
            // direction.
            [0.0, 0.0, f64::NAN],
        ] {
            let mut tracker = ObjectTracker::new();
            match tracker.fold(CoordinateFormat::Cartesian, &metadata(bad)) {
                Err(AtmosError::Decode { detail }) => {
                    assert!(detail.contains("object 7"), "{detail}");
                    assert!(detail.contains("non-finite direction"), "{detail}");
                }
                Ok(()) => panic!("a non-finite position {bad:?} entered object state"),
                Err(other) => panic!("unexpected refusal: {other}"),
            }
        }
        // A finite position still folds and reaches the bus.
        let mut tracker = ObjectTracker::new();
        tracker
            .fold(CoordinateFormat::Cartesian, &metadata([0.0, 1.0, 0.0]))
            .expect("a finite position folds");
    }

    /// The frame length check must not wrap: `65536 x 65536` interleaved
    /// samples is `2^32` (an impossible slice), not `0`.
    /// `ABRAS_SABOTAGE_SPATIAL_PCM_WRAP=1` restores the pre-fix wrapping
    /// product and this test goes red.
    #[test]
    fn frame_pcm_length_uses_a_non_wrapping_product() {
        assert!(check_frame_pcm(&[0i32; 8], 4, 2).is_ok());
        match check_frame_pcm(&[0i32; 7], 4, 2) {
            Err(AtmosError::Decode { detail }) => {
                assert!(detail.contains("header says 8"), "{detail}")
            }
            other => panic!("a short frame must be refused, got {other:?}"),
        }
        match check_frame_pcm(&[], 65_536, 65_536) {
            Err(AtmosError::Decode { detail }) => {
                assert!(detail.contains("header says 4294967296"), "{detail}")
            }
            Ok(()) => {
                panic!("65536 x 65536 samples wrapped to zero and an empty frame validated")
            }
            Err(other) => panic!("unexpected refusal: {other}"),
        }
    }

    /// CUDA object-mix parity, sabotage and benchmark legs. Gated on the
    /// `cuda` feature because they compare the production GPU dispatch against
    /// the CPU body; without the feature both sides are the same code and the
    /// comparison would be vacuous.
    ///
    /// Red leg: `ABRAS_SABOTAGE_PAN_MIX_DROP_OBJECT=1` makes the GPU mix drop
    /// object 0's term, so both parity tests must fail.
    #[cfg(feature = "cuda")]
    mod cuda_object_pan {
        use super::*;
        use abras_bridge::ObjectChannel;

        /// One object in a synthetic multi-object frame.
        struct TestObject {
            id: u32,
            channel: u32,
            pos: [f64; 3],
            gain_db: i8,
            size: [f64; 3],
        }

        /// Eight interleaved ear/top directions, reused (with distinct ids) for
        /// larger object counts. Metadata is written in descending id order, so
        /// a mix that forgot the ascending sort would accumulate in a
        /// different order and diverge.
        fn scene_objects(count: usize, spread: bool) -> Vec<TestObject> {
            const IDS: [u32; 8] = [19, 3, 17, 5, 13, 2, 11, 7];
            const POS: [[f64; 3]; 8] = [
                [-0.5, 0.866_025_403_784_438_6, 0.0],
                [0.5, 0.866_025_403_784_438_6, 0.0],
                [0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [
                    0.0,
                    std::f64::consts::FRAC_1_SQRT_2,
                    std::f64::consts::FRAC_1_SQRT_2,
                ],
                [
                    -std::f64::consts::FRAC_1_SQRT_2,
                    0.0,
                    std::f64::consts::FRAC_1_SQRT_2,
                ],
                [0.2, 0.9, 0.3],
            ];
            const GAIN_DB: [i8; 8] = [0, -3, -6, 3, -12, 0, -1, 6];
            (0..count)
                .map(|i| {
                    let k = i % IDS.len();
                    TestObject {
                        id: IDS[k] + (i / IDS.len()) as u32 * 32,
                        channel: i as u32,
                        pos: POS[k],
                        gain_db: GAIN_DB[k],
                        size: if spread && i % 3 == 1 {
                            [0.3, 0.2, 0.0]
                        } else {
                            [0.0; 3]
                        },
                    }
                })
                .collect()
        }

        /// A frame with one channel per object, deterministic signed PCM in
        /// `±2^23`, and the last object's first sample exactly zero so
        /// exact-zero terms are compared too.
        fn multi_object_frame(
            sample_count: u32,
            objects: &[TestObject],
        ) -> abras_bridge::DecodedFrame {
            let channel_count = objects.len() as u32;
            let mut pcm = vec![0i32; (sample_count * channel_count) as usize];
            for sample in 0..sample_count {
                for object in objects {
                    let t = sample as i32;
                    let c = object.channel as i32;
                    let raw = ((t * 37 + c * 101) % 4001 - 2000) * 4000;
                    pcm[(sample * channel_count + object.channel) as usize] =
                        if sample == 0 && object.channel == channel_count - 1 {
                            0
                        } else {
                            raw
                        };
                }
            }
            let mut object_channels: Vec<ObjectChannel> = objects
                .iter()
                .map(|object| ObjectChannel {
                    id: object.id,
                    channel: object.channel,
                })
                .collect();
            object_channels.reverse();
            let mut events: Vec<ObjectEvent> = objects
                .iter()
                .map(|object| ObjectEvent {
                    id: object.id,
                    sample_pos: 0,
                    has_pos: true,
                    pos: object.pos,
                    gain_db: object.gain_db,
                    size: object.size,
                    ramp_duration: 0,
                })
                .collect();
            events.reverse();
            abras_bridge::DecodedFrame {
                sample_rate: 48_000,
                sample_count,
                channel_count,
                pcm,
                channel_labels: Vec::new(),
                metadata: vec![MetadataFrame {
                    events,
                    object_channels,
                    channel_gains: Vec::new(),
                    name_updates: Vec::new(),
                    sample_pos: 0,
                    ramp_duration: 0,
                }],
                drc_gain: 0.0,
                drc_ramp_duration: 0,
                dialogue_level: None,
                is_new_segment: false,
            }
        }

        /// Same skip/fail contract as the crate's other CUDA device tests: a
        /// missing runtime skips loudly, and `ABRAS_REQUIRE_CUDA_TESTS=1`
        /// turns that into a hard failure. `ABRAS_SABOTAGE_CUDA_UNAVAILABLE`
        /// forces the failure leg.
        fn runtime_or_skip(
            test_name: &str,
        ) -> Option<std::sync::Arc<abras_cuda::AbrasCudaRuntime>> {
            let forced = matches!(
                std::env::var("ABRAS_SABOTAGE_CUDA_UNAVAILABLE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            );
            let runtime = if forced {
                None
            } else {
                abras_core::blackwell::shared_cuda_runtime()
            };
            match runtime {
                Some(rt) => Some(rt),
                None => {
                    let reason = abras_core::cuda_report::summary()
                        .init_error
                        .unwrap_or_else(|| "CUDA runtime unavailable".to_string());
                    let required = std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
                        .map(|value| !value.is_empty() && value != "0")
                        .unwrap_or(false);
                    if required {
                        panic!(
                            "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA device test `{test_name}` \
                             cannot run: {reason}"
                        );
                    }
                    eprintln!(
                        "warning: skipping CUDA device test `{test_name}`: {reason}; set \
                         ABRAS_REQUIRE_CUDA_TESTS=1 to make this a hard failure"
                    );
                    None
                }
            }
        }

        /// Serializes the tests that assert `cuda_report` stage counts. The
        /// report is process-global and the harness runs tests in parallel
        /// threads, so two of these interleaving would let a before/after
        /// count delta see the other test's dispatch (the same reason
        /// `abras-core`'s FDN stage tests take a process lock).
        fn stage_count_test_lock() -> std::sync::MutexGuard<'static, ()> {
            static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
            LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
        }

        fn assert_flat_bits(label: &str, gpu: &[f64], cpu: &[f64]) {
            assert_eq!(gpu.len(), cpu.len(), "{label}: length");
            for (i, (g, c)) in gpu.iter().zip(cpu.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    c.to_bits(),
                    "{label}: value {i} gpu {g:e} vs cpu {c:e}"
                );
            }
        }

        /// CPU reference for [`encode_hoa_block`], run unconditionally so the
        /// parity test never compares the CPU body against itself.
        fn encode_hoa_block_cpu_reference(
            tracker: &ObjectTracker,
            pcm: &[i32],
            sample_count: u32,
            channel_count: u32,
            out: &mut Vec<f64>,
        ) -> Result<()> {
            tracker.refuse_spread()?;
            let channels = channel_count as usize;
            let samples = sample_count as usize;
            check_frame_pcm(pcm, sample_count, channel_count)?;
            out.clear();
            out.resize(samples * HOA_CHANNELS, 0.0);
            if samples == 0 {
                return Ok(());
            }
            let sabotage_gain = if bus_color_sabotage() { 0.5 } else { 1.0 };
            let bindings = object_bindings(tracker, channels)?;
            encode_hoa_block_cpu(
                tracker,
                &bindings,
                pcm,
                samples,
                channels,
                sabotage_gain,
                out,
            );
            Ok(())
        }

        #[test]
        fn object_pan_gpu_matches_cpu_bit_exact() {
            let Some(_rt) = runtime_or_skip("object_pan_gpu_matches_cpu_bit_exact") else {
                return;
            };
            let _stage = stage_count_test_lock();
            // 8 x 4096 = 32,768 object-samples is inside the measured GPU win
            // region (1.19x / 1.15x); the gate keeps smaller blocks on the CPU.
            let frame = multi_object_frame(4_096, &scene_objects(8, true));
            let tracker = tracker_for(&frame);
            for layout in [&abras_pan::LAYOUT_714, &abras_pan::LAYOUT_916] {
                let mut gpu_panner = ObjectPanner::new(layout);
                let gpu = gpu_panner
                    .pan(
                        &tracker,
                        &frame.pcm,
                        frame.sample_count,
                        frame.channel_count,
                    )
                    .expect("GPU object pan")
                    .to_vec();
                let mut cpu_panner = ObjectPanner::new(layout);
                let cpu = cpu_panner
                    .pan_cpu_reference(
                        &tracker,
                        &frame.pcm,
                        frame.sample_count,
                        frame.channel_count,
                    )
                    .expect("CPU object pan reference");
                assert_eq!(
                    gpu.len(),
                    frame.sample_count as usize * layout.speakers.len()
                );
                assert_flat_bits(layout.name, &gpu, &cpu);
                println!(
                    "object pan {}: {} values bit-identical ({} objects x {} samples x {} \
                     speakers)",
                    layout.name,
                    cpu.len(),
                    tracker.objects().len(),
                    frame.sample_count,
                    layout.speakers.len()
                );
            }
            let report = abras_core::cuda_report::summary();
            assert!(
                report
                    .lines
                    .iter()
                    .any(|line| line.starts_with("stage spatial-object-pan: GPU")),
                "the GPU object-pan stage was never recorded, so the parity comparison ran \
                 CPU-vs-CPU: {:?}",
                report.lines
            );
        }

        #[test]
        fn hoa_encode_gpu_matches_cpu_bit_exact() {
            let Some(_rt) = runtime_or_skip("hoa_encode_gpu_matches_cpu_bit_exact") else {
                return;
            };
            let _stage = stage_count_test_lock();
            // `encode_hoa_block` refuses spread, so this scene has zero sizes.
            // 24 x 1024 = 24,576 object-samples is the smallest measured HOA
            // win (1.57x); eight-object shapes are all at or below a tie.
            let frame = multi_object_frame(1_024, &scene_objects(24, false));
            let tracker = tracker_for(&frame);
            let mut gpu = Vec::new();
            encode_hoa_block(
                &tracker,
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
                &mut gpu,
            )
            .expect("GPU HOA encode");
            let mut cpu = Vec::new();
            encode_hoa_block_cpu_reference(
                &tracker,
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
                &mut cpu,
            )
            .expect("CPU HOA encode reference");
            assert_eq!(gpu.len(), frame.sample_count as usize * HOA_CHANNELS);
            assert_flat_bits("hoa encode", &gpu, &cpu);
            // The GPU kernel skips exact-zero weights, the CPU body multiplies
            // them. Require the scene to exercise that difference: at least one
            // object's order-7 row must contain an exact zero, or the parity
            // comparison never reaches the skip path.
            let zero_weight_objects = tracker
                .objects()
                .values()
                .filter(|object| {
                    abras_core::hoa::eval_sh_order7(
                        object.azimuth_deg.to_radians(),
                        object.elevation_deg.to_radians(),
                    )
                    .contains(&0.0)
                })
                .count();
            assert!(
                zero_weight_objects > 0,
                "the parity scene has no order-7 row with exact zeros, so the kernel's \
                 zero-weight skip is never compared against the CPU body's multiply-by-zero"
            );
            println!(
                "HOA encode: {} values bit-identical ({} objects x {} samples x {} channels, \
                 {zero_weight_objects} object(s) with exact-zero SH rows)",
                cpu.len(),
                tracker.objects().len(),
                frame.sample_count,
                HOA_CHANNELS
            );
            let report = abras_core::cuda_report::summary();
            assert!(
                report
                    .lines
                    .iter()
                    .any(|line| line.starts_with("stage hoa-bed-encode: GPU")),
                "the GPU HOA bed-encode stage was never recorded, so the parity comparison ran \
                 CPU-vs-CPU: {:?}",
                report.lines
            );
        }

        /// The measured gate itself: every benchmarked shape must be classified
        /// the way the measured table says — wins dispatch the GPU, losses stay
        /// on the CPU. Pure predicate, no device needed.
        #[test]
        fn dispatch_gate_matches_the_measured_crossover() {
            // Bed pan: 24x1024 (1.28x) and 8x4096 (1.15x) win; 8x1024 loses.
            for (objects, samples, want) in [
                (8usize, 64usize, false),
                (8, 256, false),
                (8, 1024, false),
                (8, 4096, true),
                (24, 64, false),
                (24, 256, false),
                (24, 1024, true),
                (24, 4096, true),
            ] {
                assert_eq!(
                    pan_gpu_eligible(objects, samples),
                    want,
                    "bed pan gate {objects}x{samples}"
                );
            }
            // HOA encode: eight-object shapes never win (8x4096 is a 1.00x
            // tie); 24x1024 and above win.
            for (objects, samples, want) in [
                (8usize, 64usize, false),
                (8, 256, false),
                (8, 1024, false),
                (8, 4096, false),
                (24, 64, false),
                (24, 256, false),
                (24, 1024, true),
                (24, 4096, true),
            ] {
                assert_eq!(
                    hoa_encode_gpu_eligible(objects, samples),
                    want,
                    "HOA encode gate {objects}x{samples}"
                );
            }
            // Degenerate shapes: empty never dispatches; the product must
            // saturate rather than wrap to a zero that reads as "below".
            assert!(!pan_gpu_eligible(0, 4096));
            assert!(!hoa_encode_gpu_eligible(0, 4096));
            assert!(pan_gpu_eligible(usize::MAX, usize::MAX));
            assert!(hoa_encode_gpu_eligible(usize::MAX, usize::MAX));
        }

        /// The gate must be load-bearing in the production paths: a losing
        /// shape stays on the CPU and records that choice, a winning shape
        /// dispatches the device. Red legs:
        /// `ABRAS_SABOTAGE_PAN_DISPATCH_ALWAYS=1` and
        /// `ABRAS_SABOTAGE_HOA_DISPATCH_ALWAYS=1` reopen each gate and fail
        /// the corresponding CPU assertion.
        #[test]
        fn dispatch_gate_keeps_losing_shapes_on_the_cpu() {
            let Some(_rt) = runtime_or_skip("dispatch_gate_keeps_losing_shapes_on_the_cpu") else {
                return;
            };
            let _stage = stage_count_test_lock();

            // Bed: 8 x 1024 = 8,192 object-samples < 24,576 (measured 0.67x).
            let frame = multi_object_frame(1_024, &scene_objects(8, true));
            let tracker = tracker_for(&frame);
            let before = abras_core::cuda_report::stage_counts("spatial-object-pan");
            let bed = ObjectPanner::new(&abras_pan::LAYOUT_714)
                .pan(
                    &tracker,
                    &frame.pcm,
                    frame.sample_count,
                    frame.channel_count,
                )
                .expect("gated bed mix")
                .to_vec();
            let after = abras_core::cuda_report::stage_counts("spatial-object-pan");
            assert_eq!(
                after.0, before.0,
                "an 8x1024 bed mix dispatched the GPU below the measured crossover"
            );
            assert!(
                after.1 > before.1,
                "the gate-selected CPU path was not recorded in cuda_report"
            );
            let mut cpu_panner = ObjectPanner::new(&abras_pan::LAYOUT_714);
            let cpu_bed = cpu_panner
                .pan_cpu_reference(
                    &tracker,
                    &frame.pcm,
                    frame.sample_count,
                    frame.channel_count,
                )
                .expect("CPU bed reference");
            assert_flat_bits("gate bed 8x1024", &bed, &cpu_bed);

            // HOA: 8 x 1024 is below both the object floor and the product
            // gate (measured 0.84x).
            let frame = multi_object_frame(1_024, &scene_objects(8, false));
            let tracker = tracker_for(&frame);
            let before = abras_core::cuda_report::stage_counts("spatial-hoa-encode");
            let mut hoa = Vec::new();
            encode_hoa_block(
                &tracker,
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
                &mut hoa,
            )
            .expect("gated HOA encode");
            let after = abras_core::cuda_report::stage_counts("spatial-hoa-encode");
            assert_eq!(
                after.0, before.0,
                "an 8x1024 HOA encode dispatched the GPU below the measured crossover"
            );
            assert!(
                after.1 > before.1,
                "the gate-selected CPU path was not recorded in cuda_report"
            );
            let mut cpu = Vec::new();
            encode_hoa_block_cpu_reference(
                &tracker,
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
                &mut cpu,
            )
            .expect("CPU HOA reference");
            assert_flat_bits("gate hoa 8x1024", &hoa, &cpu);
        }

        /// The complementary half: a measured-winning shape still dispatches
        /// the device, so the gate is a gate and not a CPU-only switch.
        #[test]
        fn dispatch_gate_sends_winning_shapes_to_the_gpu() {
            let Some(_rt) = runtime_or_skip("dispatch_gate_sends_winning_shapes_to_the_gpu") else {
                return;
            };
            let _stage = stage_count_test_lock();

            // Bed: 8 x 4096 = 32,768 >= 24,576 (measured 1.19x / 1.15x).
            let frame = multi_object_frame(4_096, &scene_objects(8, true));
            let tracker = tracker_for(&frame);
            let before = abras_core::cuda_report::stage_counts("spatial-object-pan");
            let bed = ObjectPanner::new(&abras_pan::LAYOUT_714)
                .pan(
                    &tracker,
                    &frame.pcm,
                    frame.sample_count,
                    frame.channel_count,
                )
                .expect("winning bed mix")
                .to_vec();
            let after = abras_core::cuda_report::stage_counts("spatial-object-pan");
            assert!(
                after.0 > before.0,
                "a measured-winning bed shape (8x4096) stayed on the CPU"
            );
            assert_eq!(bed.len(), frame.sample_count as usize * 12);

            // HOA: 24 x 1024 = 24,576 >= 24,576 with 24 >= 16 objects
            // (measured 1.57x). The device dispatch records under the bed
            // encoder's own stage (`hoa-bed-encode`).
            let frame = multi_object_frame(1_024, &scene_objects(24, false));
            let tracker = tracker_for(&frame);
            let before = abras_core::cuda_report::stage_counts("hoa-bed-encode");
            let mut hoa = Vec::new();
            encode_hoa_block(
                &tracker,
                &frame.pcm,
                frame.sample_count,
                frame.channel_count,
                &mut hoa,
            )
            .expect("winning HOA encode");
            let after = abras_core::cuda_report::stage_counts("hoa-bed-encode");
            assert!(
                after.0 > before.0,
                "a measured-winning HOA shape (24x1024) stayed on the CPU"
            );
            assert_eq!(hoa.len(), frame.sample_count as usize * HOA_CHANNELS);
        }

        /// Force the GPU bed mix for the benchmark, bypassing the measured
        /// gate so the losing cells are measured too (the gate is derived from
        /// this table). Mirrors `pan`'s staging exactly, minus the gate.
        fn pan_gpu_forced(
            panner: &mut ObjectPanner,
            tracker: &ObjectTracker,
            frame: &abras_bridge::DecodedFrame,
            samples: u32,
        ) -> Vec<f64> {
            let channels = frame.channel_count as usize;
            let speakers = panner.layout.speakers.len();
            panner.bed.clear();
            panner.bed.resize(samples as usize * speakers, 0.0);
            let bindings = object_bindings(tracker, channels).expect("object bindings");
            assert!(
                panner.pan_gpu(tracker, &bindings, &frame.pcm, samples as usize, channels),
                "the GPU bed mix refused a benchmark shape"
            );
            panner.bed.clone()
        }

        /// Force the GPU HOA encode for the benchmark, bypassing the measured
        /// gate. Mirrors `encode_hoa_block`'s staging exactly, minus the gate.
        fn encode_hoa_gpu_forced(
            tracker: &ObjectTracker,
            frame: &abras_bridge::DecodedFrame,
            samples: u32,
        ) -> Vec<f64> {
            let channels = frame.channel_count as usize;
            let bindings = object_bindings(tracker, channels).expect("object bindings");
            let sabotage_gain = if bus_color_sabotage() { 0.5 } else { 1.0 };
            encode_hoa_block_gpu(
                tracker,
                &bindings,
                &frame.pcm,
                samples as usize,
                channels,
                sabotage_gain,
            )
            .expect("the GPU HOA encode refused a benchmark shape")
        }

        /// The measured HOA dispatch boundary: 8 objects x 4096 samples =
        /// 32,768 object-samples. This is the only shape the gate keeps on the
        /// CPU whose forced GPU pair sat near a tie when the gate was set
        /// (1.00x in the original table, 1.28x in one loaded-fleet rerun), so
        /// a gate change must be decided on a stable, labelled sample.
        ///
        /// Best-of-7 batch means for all three bodies, the 1-minute load
        /// average at run start, and a bit-exact check of both device paths
        /// against the production CPU body. Run:
        ///
        /// `cargo test --release -p abras-spatial --features cuda --lib \
        ///  bench_hoa_boundary_cell -- --ignored --nocapture`
        #[test]
        #[ignore = "boundary bench: run with --release --features cuda --ignored --nocapture"]
        fn bench_hoa_boundary_cell() {
            if runtime_or_skip("bench_hoa_boundary_cell").is_none() {
                return;
            }
            let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
            let load = load.split_whitespace().next().unwrap_or("?").to_string();
            let objects = 8usize;
            let samples = 4_096u32;
            let frame = multi_object_frame(samples, &scene_objects(objects, false));
            let tracker = tracker_for(&frame);

            let mut cpu_out = Vec::new();
            encode_hoa_block_cpu_reference(
                &tracker,
                &frame.pcm,
                samples,
                frame.channel_count,
                &mut cpu_out,
            )
            .expect("CPU HOA boundary reference");
            let forced = encode_hoa_gpu_forced(&tracker, &frame, samples);
            assert_flat_bits("boundary forced", &forced, &cpu_out);
            let mut prod_out = Vec::new();
            encode_hoa_block(
                &tracker,
                &frame.pcm,
                samples,
                frame.channel_count,
                &mut prod_out,
            )
            .expect("production HOA boundary");
            assert_flat_bits("boundary production", &prod_out, &cpu_out);

            let macs = objects * samples as usize * HOA_CHANNELS;
            let iters = ((5_000_000.0 / macs as f64) as usize).clamp(3, 300);
            let mut best = [f64::INFINITY; 3];
            for _ in 0..7 {
                let start = std::time::Instant::now();
                for _ in 0..iters {
                    encode_hoa_block_cpu_reference(
                        &tracker,
                        &frame.pcm,
                        samples,
                        frame.channel_count,
                        &mut cpu_out,
                    )
                    .expect("CPU HOA boundary op");
                    std::hint::black_box(&cpu_out);
                }
                best[0] = best[0].min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let start = std::time::Instant::now();
                for _ in 0..iters {
                    let out = encode_hoa_gpu_forced(&tracker, &frame, samples);
                    std::hint::black_box(&out);
                }
                best[1] = best[1].min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let start = std::time::Instant::now();
                for _ in 0..iters {
                    encode_hoa_block(
                        &tracker,
                        &frame.pcm,
                        samples,
                        frame.channel_count,
                        &mut prod_out,
                    )
                    .expect("production HOA boundary op");
                    std::hint::black_box(&prod_out);
                }
                best[2] = best[2].min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }

            println!(
                "{} CPUs, 1-min loadavg at start {load}; best of 7 batch means, {iters} ops/batch",
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(0)
            );
            println!(
                "| objects | samples | cpu_us | forced_gpu_us | prod_us | forced_ratio | prod_ratio | \
                 gate | bit_exact |"
            );
            println!(
                "| {objects} | {samples} | {:.3} | {:.3} | {:.3} | {:.3}x | {:.3}x | {} | yes |",
                best[0],
                best[1],
                best[2],
                best[0] / best[1],
                best[0] / best[2],
                if hoa_encode_gpu_eligible(objects, samples as usize) {
                    "GPU"
                } else {
                    "CPU"
                }
            );
        }

        /// CPU-vs-GPU object-mix benchmark across block sizes. The CPU column
        /// is the production CPU body (cache warm); the GPU column is the whole
        /// dispatch — gain/value staging, H2D, kernel, D2H — the same boundary
        /// the crate's other CUDA benchmark tables use. Every cell is checked
        /// bit-exact before it is timed. Run:
        ///
        /// `cargo test --release -p abras-spatial --features cuda --lib \
        ///  object_pan_benchmark_table -- --ignored --nocapture`
        #[test]
        #[ignore = "CPU-vs-GPU object-pan benchmark: run with --release --features cuda --ignored --nocapture"]
        fn object_pan_benchmark_table() {
            if runtime_or_skip("object_pan_benchmark_table").is_none() {
                return;
            }
            println!(
                "{:<6} {:>7} {:>8} {:>12} {:>12} {:>9} {:>5} {:>8}",
                "layout",
                "objects",
                "samples",
                "cpu_us/op",
                "gpu_us/op",
                "speedup",
                "gate",
                "parity"
            );
            for layout in [&abras_pan::LAYOUT_714, &abras_pan::LAYOUT_916] {
                for objects in [8usize, 24] {
                    let scene = scene_objects(objects, true);
                    for samples in [64u32, 256, 1_024, 4_096] {
                        let frame = multi_object_frame(samples, &scene);
                        let tracker = tracker_for(&frame);
                        let mut cpu_panner = ObjectPanner::new(layout);
                        let mut gpu_panner = ObjectPanner::new(layout);
                        let cpu = cpu_panner
                            .pan_cpu_reference(&tracker, &frame.pcm, samples, frame.channel_count)
                            .expect("CPU benchmark reference");
                        let gpu = pan_gpu_forced(&mut gpu_panner, &tracker, &frame, samples);
                        assert_flat_bits(
                            &format!("bench {} {objects}x{samples}", layout.name),
                            &gpu,
                            &cpu,
                        );

                        let macs = objects * samples as usize * layout.speakers.len();
                        let iters = ((5_000_000.0 / macs as f64) as usize).clamp(3, 300);

                        // Warm both paths (gain cache, module load, page
                        // mapping) before either stopwatch starts.
                        std::hint::black_box(
                            cpu_panner
                                .pan_cpu_reference(
                                    &tracker,
                                    &frame.pcm,
                                    samples,
                                    frame.channel_count,
                                )
                                .expect("CPU warmup"),
                        );
                        std::hint::black_box(pan_gpu_forced(
                            &mut gpu_panner,
                            &tracker,
                            &frame,
                            samples,
                        ));

                        let start = std::time::Instant::now();
                        for _ in 0..iters {
                            let out = cpu_panner
                                .pan_cpu_reference(
                                    &tracker,
                                    &frame.pcm,
                                    samples,
                                    frame.channel_count,
                                )
                                .expect("CPU benchmark op");
                            std::hint::black_box(&out);
                        }
                        let cpu_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                        let start = std::time::Instant::now();
                        for _ in 0..iters {
                            let out = pan_gpu_forced(&mut gpu_panner, &tracker, &frame, samples);
                            std::hint::black_box(&out);
                        }
                        let gpu_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                        println!(
                            "{:<6} {:>7} {:>8} {:>12.3} {:>12.3} {:>8.2}x {:>5} {:>8}",
                            layout.name,
                            objects,
                            samples,
                            cpu_us,
                            gpu_us,
                            cpu_us / gpu_us,
                            if pan_gpu_eligible(objects, samples as usize) {
                                "GPU"
                            } else {
                                "CPU"
                            },
                            "bit-exact"
                        );
                    }
                }
            }

            println!(
                "{:<6} {:>7} {:>8} {:>12} {:>12} {:>12} {:>9} {:>5} {:>8}",
                "hoa7",
                "objects",
                "samples",
                "cpu_us/op",
                "gpu_us/op",
                "prod_us/op",
                "speedup",
                "gate",
                "parity"
            );
            for objects in [8usize, 24] {
                // `encode_hoa_block` refuses spread, so this scene has zero sizes.
                let scene = scene_objects(objects, false);
                for samples in [64u32, 256, 1_024, 4_096] {
                    let frame = multi_object_frame(samples, &scene);
                    let tracker = tracker_for(&frame);
                    let mut cpu_out = Vec::new();
                    encode_hoa_block_cpu_reference(
                        &tracker,
                        &frame.pcm,
                        samples,
                        frame.channel_count,
                        &mut cpu_out,
                    )
                    .expect("CPU HOA benchmark reference");
                    let gpu_out = encode_hoa_gpu_forced(&tracker, &frame, samples);
                    assert_flat_bits(
                        &format!("bench hoa {objects}x{samples}"),
                        &gpu_out,
                        &cpu_out,
                    );

                    let macs = objects * samples as usize * HOA_CHANNELS;
                    let iters = ((5_000_000.0 / macs as f64) as usize).clamp(3, 300);

                    // Warm the device path (module load, page mapping).
                    std::hint::black_box(encode_hoa_gpu_forced(&tracker, &frame, samples));

                    let start = std::time::Instant::now();
                    for _ in 0..iters {
                        encode_hoa_block_cpu_reference(
                            &tracker,
                            &frame.pcm,
                            samples,
                            frame.channel_count,
                            &mut cpu_out,
                        )
                        .expect("CPU HOA benchmark op");
                        std::hint::black_box(&cpu_out);
                    }
                    let cpu_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                    let start = std::time::Instant::now();
                    for _ in 0..iters {
                        let out = encode_hoa_gpu_forced(&tracker, &frame, samples);
                        std::hint::black_box(&out);
                    }
                    let gpu_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

                    // Production path: `encode_hoa_block` with the measured
                    // gate active. Below the gate this is the CPU body; above
                    // it, the same device dispatch the forced column times.
                    let mut prod_out = Vec::new();
                    encode_hoa_block(
                        &tracker,
                        &frame.pcm,
                        samples,
                        frame.channel_count,
                        &mut prod_out,
                    )
                    .expect("production HOA warmup");
                    std::hint::black_box(&prod_out);

                    // Best-of-5 batch means: each sample times `iters`
                    // production dispatches (staging + H2D + kernel + D2H for
                    // gated-in shapes, the CPU body otherwise), and the best
                    // batch mean is reported so a scheduler hiccup cannot make
                    // the production pair look worse than the forced column.
                    let mut prod_best = f64::INFINITY;
                    for _ in 0..5 {
                        let start = std::time::Instant::now();
                        for _ in 0..iters {
                            encode_hoa_block(
                                &tracker,
                                &frame.pcm,
                                samples,
                                frame.channel_count,
                                &mut prod_out,
                            )
                            .expect("production HOA benchmark op");
                            std::hint::black_box(&prod_out);
                        }
                        prod_best =
                            prod_best.min(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
                    }
                    let prod_us = prod_best;
                    assert_flat_bits(
                        &format!("bench hoa production {objects}x{samples}"),
                        &prod_out,
                        &cpu_out,
                    );

                    println!(
                        "{:<6} {:>7} {:>8} {:>12.3} {:>12.3} {:>12.3} {:>8.2}x {:>5} {:>8}",
                        "hoa7",
                        objects,
                        samples,
                        cpu_us,
                        gpu_us,
                        prod_us,
                        cpu_us / prod_us,
                        if hoa_encode_gpu_eligible(objects, samples as usize) {
                            "GPU"
                        } else {
                            "CPU"
                        },
                        "bit-exact"
                    );
                }
            }
        }
    }
}
