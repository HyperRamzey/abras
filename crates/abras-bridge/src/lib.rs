//! Host-side loader for the harletty/Omniphony decoder bridges.
//!
//! The bridges are GPL-3.0-or-later plugins installed by the
//! `harletty-bridge` package. abras never links them at build time: this crate
//! opens `libharletty_{dolby,dts,iamf}_bridge.so` at runtime through
//! `abi_stable`, checks the `bridge_api` version, and hands back decoded PCM
//! plus OAMD object metadata. The production entry point is [`BridgeHost`]:
//! [`BridgeHost::probe`] enumerates the installed plugins and their codecs,
//! [`BridgeHost::open_decoder`] opens a decoder by codec or family name, and
//! [`BridgeHost::open_for_stream`] lets the plugins route a stream prefix.
//! Absence is typed ([`BridgeError::NoPlugins`], [`BridgeError::UnsupportedCodec`])
//! so a caller can keep its existing ffmpeg decode path unchanged; see also
//! [`BridgeSet::report_line`] and [`BridgeSet::fallback_line`].
//!
//! The ABI declarations live in the sibling `bridge_api` crate, a
//! declaration-only AGPL-3.0-only mirror of the published 0.6.0 interface. See that
//! crate's README for provenance.

use std::fmt;
use std::path::{Path, PathBuf};

use abi_stable::library::{LibHeader, lib_header_from_path};
use abi_stable::sabi_types::VersionNumber;
use abi_stable::std_types::ROption;
use bridge_api::{
    BridgeLibRef, FormatBridgeBox, RChannelLabel, RDecodedFrame, REvent, RMetadataFrame, RProbe,
    RProbeVerdict, RSourceFamily, VERSION as BRIDGE_API_VERSION,
};

/// Directory the `harletty-bridge` package installs its plugins into.
pub const DEFAULT_BRIDGE_DIR: &str = "/usr/lib/orender";

/// Plugin file names loaded from a bridge directory, in this order.
pub const BRIDGE_LIBRARY_NAMES: [&str; 3] = [
    "libharletty_dolby_bridge.so",
    "libharletty_dts_bridge.so",
    "libharletty_iamf_bridge.so",
];

/// The `bridge_api` major/minor this host accepts. A bridge must declare the
/// same major and minor; the patch is free, matching the upstream host's rule.
pub const REQUIRED_API_MAJOR: u32 = 0;
pub const REQUIRED_API_MINOR: u32 = 6;

pub use bridge_api::{
    RChannelLabel as ChannelLabel, RCoordinateFormat as CoordinateFormat,
    RInputTransport as InputTransport,
};

/// A source family declared by a plugin (`dolby`, `dts`, `auro`, `iamf`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFamily {
    pub name: String,
    pub label: String,
    pub default_mode: String,
}

/// One object position/gain/size update, with the OAMD fields a renderer needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectEvent {
    pub id: u32,
    pub sample_pos: u64,
    pub has_pos: bool,
    pub pos: [f64; 3],
    pub gain_db: i8,
    pub size: [f64; 3],
    pub ramp_duration: u32,
}

/// Object-to-channel binding carried by a metadata frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectChannel {
    pub id: u32,
    pub channel: u32,
}

/// Fixed-channel gain automation carried by a metadata frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelGain {
    pub channel: u32,
    pub gain_db: i8,
}

/// A sparse object-name update carried by a metadata frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameUpdate {
    pub id: u32,
    pub name: String,
}

/// Metadata for one decoded frame.
#[derive(Clone, Debug, Default)]
pub struct MetadataFrame {
    pub events: Vec<ObjectEvent>,
    pub object_channels: Vec<ObjectChannel>,
    pub channel_gains: Vec<ChannelGain>,
    pub name_updates: Vec<NameUpdate>,
    pub sample_pos: u64,
    pub ramp_duration: u32,
}

/// One decoded frame: interleaved i32 PCM (24-bit scale) plus metadata.
#[derive(Clone, Debug)]
pub struct DecodedFrame {
    pub sample_rate: u32,
    pub sample_count: u32,
    pub channel_count: u32,
    pub pcm: Vec<i32>,
    pub channel_labels: Vec<ChannelLabel>,
    pub metadata: Vec<MetadataFrame>,
    pub drc_gain: f32,
    pub drc_ramp_duration: u32,
    pub dialogue_level: Option<i8>,
    pub is_new_segment: bool,
}

/// Frames and recovery state produced by one [`Decoder::push_packet`] call.
#[derive(Clone, Debug, Default)]
pub struct DecodedBatch {
    pub frames: Vec<DecodedFrame>,
    pub error_message: Option<String>,
    pub did_reset: bool,
}

/// A loaded plugin and what it declares.
pub struct LoadedBridge {
    path: PathBuf,
    api_version: VersionNumber,
    families: Vec<SourceFamily>,
    codecs: Vec<String>,
    lib: BridgeLibRef,
}

impl fmt::Debug for LoadedBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedBridge")
            .field("path", &self.path)
            .field("api_version", &self.api_version)
            .field("families", &self.families)
            .field("codecs", &self.codecs)
            .finish_non_exhaustive()
    }
}

impl LoadedBridge {
    /// Open one plugin, check its `bridge_api` version, and enumerate what it
    /// decodes. The library stays resident for the life of the process.
    pub fn open(path: &Path) -> Result<Self, BridgeError> {
        if !path.is_file() {
            return Err(BridgeError::Missing(path.to_path_buf()));
        }
        let header = lib_header_from_path(path).map_err(|e| BridgeError::Load {
            path: path.to_path_buf(),
            detail: format!("{e:?}"),
        })?;
        let api_version = check_header_version(path, header)?;
        let lib = header
            .init_root_module::<BridgeLibRef>()
            .map_err(|e| BridgeError::Load {
                path: path.to_path_buf(),
                detail: format!("{e:?}"),
            })?;
        let families = (lib.source_families())()
            .iter()
            .map(|f: &RSourceFamily| SourceFamily {
                name: f.name.as_str().to_owned(),
                label: f.label.as_str().to_owned(),
                default_mode: f.default_mode.as_str().to_owned(),
            })
            .collect();
        let codecs = (lib.input_codecs())()
            .iter()
            .map(|c| c.as_str().to_owned())
            .collect();
        Ok(Self {
            path: path.to_path_buf(),
            api_version,
            families,
            codecs,
            lib,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The `bridge_api` version this plugin was compiled against.
    pub fn api_version(&self) -> VersionNumber {
        self.api_version
    }

    pub fn families(&self) -> &[SourceFamily] {
        &self.families
    }

    pub fn codecs(&self) -> &[String] {
        &self.codecs
    }

    /// `probe` the plugin's own stream detection, used to route bytes when
    /// several plugins are loaded. Stateless and cheap.
    pub fn probe(&self, data: &[u8], transport: InputTransport, data_type: u8) -> Probe {
        let answer: RProbe = (self.lib.probe())(
            abi_stable::std_types::RSlice::from_slice(data),
            transport,
            data_type,
        );
        Probe {
            verdict: answer.verdict,
            offset: answer.offset,
            needed: answer.needed,
        }
    }

    /// Create a fresh decoder instance from this plugin.
    pub fn decoder(&self) -> Decoder {
        Decoder {
            inner: (self.lib.new_bridge())(false),
        }
    }

    /// Coordinate convention this plugin's decoders interpret [`ObjectEvent::pos`]
    /// in. Declared per decoder instance by the ABI; a fresh decoder answers
    /// before it has seen a stream.
    pub fn coordinate_format(&self) -> CoordinateFormat {
        self.decoder().coordinate_format()
    }
}

/// The verdict of [`LoadedBridge::probe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Probe {
    pub verdict: bridge_api::RProbeVerdict,
    pub offset: u32,
    pub needed: u32,
}

/// A stateful decoder instance owned by the host.
pub struct Decoder {
    inner: FormatBridgeBox,
}

impl Decoder {
    /// Push one input unit. `data_type` is zero for raw byte streams and the
    /// IEC 61937 burst type otherwise.
    pub fn push_packet(
        &mut self,
        data: &[u8],
        transport: InputTransport,
        data_type: u8,
    ) -> DecodedBatch {
        let result = self.inner.push_packet(
            abi_stable::std_types::RSlice::from_slice(data),
            transport,
            data_type,
        );
        let error_message = if result.error_message.is_empty() {
            None
        } else {
            Some(result.error_message.as_str().to_owned())
        };
        DecodedBatch {
            frames: result.frames.iter().map(convert_frame).collect(),
            error_message,
            did_reset: result.did_reset,
        }
    }

    /// Decode one raw chunk of the encoded byte stream. This is the production
    /// entry point: the stream carries its own framing, so `transport` is
    /// `Raw` and `data_type` is zero. PCM and OAMD metadata are returned
    /// together, frame by frame.
    pub fn decode(&mut self, data: &[u8]) -> DecodedBatch {
        self.push_packet(data, InputTransport::Raw, 0)
    }

    /// Push an empty chunk so the plugin drains anything it buffered. A plugin
    /// that needs no drain returns an empty batch, never an error.
    pub fn flush(&mut self) -> DecodedBatch {
        self.decode(&[])
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn is_ready(&self) -> bool {
        self.inner.is_ready()
    }

    pub fn has_objects(&self) -> bool {
        self.inner.has_objects()
    }

    pub fn configure(&mut self, key: &'static str, value: &'static str) -> bool {
        self.inner.configure(
            abi_stable::std_types::RStr::from_str(key),
            abi_stable::std_types::RStr::from_str(value),
        )
    }

    pub fn coordinate_format(&self) -> CoordinateFormat {
        self.inner.coordinate_format()
    }

    /// The DRC modes this bridge advertises.
    pub fn supported_drc_modes(&self) -> Vec<String> {
        self.inner
            .supported_drc_modes()
            .iter()
            .map(|m| m.as_str().to_owned())
            .collect()
    }
}

/// Why a plugin could not be used, or why the host refused to decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BridgeError {
    /// A named plugin file is not present.
    Missing(PathBuf),
    /// A plugin loaded but was built against an incompatible `bridge_api`.
    Version {
        path: PathBuf,
        bridge: String,
        host: String,
    },
    /// A plugin file exists but could not be opened as an `abi_stable` root module.
    Load { path: PathBuf, detail: String },
    /// The bridge directory yielded no usable plugin at all. The caller keeps
    /// its ffmpeg decode path.
    NoPlugins { dir: PathBuf },
    /// No loaded plugin declares this codec (or source-family) name.
    UnsupportedCodec {
        codec: String,
        available: Vec<String>,
    },
    /// No loaded plugin claimed the stream prefix handed to [`BridgeHost::detect`].
    UnclaimedStream { tried: Vec<PathBuf> },
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(path) => write!(f, "not found: {}", path.display()),
            Self::Version { path, bridge, host } => write!(
                f,
                "{} declares bridge_api {bridge}, this host requires {host} (same major.minor)",
                path.display()
            ),
            Self::Load { path, detail } => {
                write!(f, "cannot load {}: {detail}", path.display())
            }
            Self::NoPlugins { dir } => write!(
                f,
                "no decoder bridge found in {}; the ffmpeg decode path is unchanged",
                dir.display()
            ),
            Self::UnsupportedCodec { codec, available } => write!(
                f,
                "no loaded bridge decodes '{codec}'; available codecs: {}",
                if available.is_empty() {
                    "(none)".to_owned()
                } else {
                    available.join(", ")
                }
            ),
            Self::UnclaimedStream { tried } => write!(
                f,
                "no loaded bridge claimed the stream prefix (tried {})",
                tried
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

impl std::error::Error for BridgeError {}

/// The result of looking for plugins in one directory.
#[derive(Debug, Default)]
pub struct BridgeSet {
    loaded: Vec<LoadedBridge>,
    failed: Vec<(PathBuf, BridgeError)>,
}

impl BridgeSet {
    /// Load every known plugin file present in `dir`. Absence and per-file
    /// failures are recorded, never fatal: the caller decides whether the
    /// fallback path runs.
    pub fn discover(dir: &Path) -> Self {
        let mut set = Self::default();
        for name in BRIDGE_LIBRARY_NAMES {
            let path = dir.join(name);
            if !path.is_file() {
                set.failed.push((path.clone(), BridgeError::Missing(path)));
                continue;
            }
            match LoadedBridge::open(&path) {
                Ok(lib) => set.loaded.push(lib),
                Err(e) => set.failed.push((path, e)),
            }
        }
        set
    }

    pub fn loaded(&self) -> &[LoadedBridge] {
        &self.loaded
    }

    pub fn failed(&self) -> &[(PathBuf, BridgeError)] {
        &self.failed
    }

    pub fn is_empty(&self) -> bool {
        self.loaded.is_empty()
    }

    /// A human-readable report line for CLI/daemon startup logs.
    pub fn report_line(&self) -> String {
        if self.loaded.is_empty() {
            return self.fallback_line();
        }
        let parts: Vec<String> = self
            .loaded
            .iter()
            .map(|lib| {
                let families: Vec<&str> = lib.families.iter().map(|f| f.name.as_str()).collect();
                format!(
                    "{} [{}] {} codec(s)",
                    lib.path.file_name().map_or_else(
                        || lib.path.display().to_string(),
                        |n| n.to_string_lossy().into_owned()
                    ),
                    families.join(","),
                    lib.codecs.len()
                )
            })
            .collect();
        let mut line = format!(
            "bridge: {} plugin(s) loaded (bridge_api {}): {}",
            self.loaded.len(),
            BRIDGE_API_VERSION,
            parts.join("; ")
        );
        // A plugin file that is simply not installed is absent, not unusable;
        // only a present-but-rejected file earns the "unusable" count, matching
        // `fallback_line`'s filter.
        let unusable = self
            .failed
            .iter()
            .filter(|(_, e)| !matches!(e, BridgeError::Missing(_)))
            .count();
        if unusable > 0 {
            line.push_str(&format!("; {unusable} unusable"));
        }
        line
    }

    /// The fallback line printed when no plugin can be used.
    pub fn fallback_line(&self) -> String {
        let reasons: Vec<String> = self
            .failed
            .iter()
            .filter(|(_, e)| !matches!(e, BridgeError::Missing(_)))
            .map(|(path, e)| format!("{}: {e}", path.display()))
            .collect();
        if reasons.is_empty() {
            "bridge: no decoder bridge found; using the ffmpeg decode path".to_owned()
        } else {
            format!(
                "bridge: no usable decoder bridge; using the ffmpeg decode path ({})",
                reasons.join("; ")
            )
        }
    }
}

/// One codec name and the loaded plugin that decodes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecRoute {
    pub codec: String,
    pub plugin: PathBuf,
    /// The plugin's first declared source family (`dolby`, `dts`, `iamf`).
    pub family: String,
    pub default_mode: String,
}

/// A probed bridge directory: the production entry point used by the CLI and
/// any daemon. It answers the two questions a caller has — *what can these
/// plugins decode* ([`BridgeHost::codecs`]) and *give me a decoder*
/// ([`BridgeHost::open_decoder`] / [`BridgeHost::open_for_stream`]) — and it
/// reports an empty directory as an honest absence, never as a load error.
pub struct BridgeHost {
    dir: PathBuf,
    set: BridgeSet,
}

impl BridgeHost {
    /// Load every known plugin file in `dir` and enumerate what it declares.
    /// Absence is recorded, not fatal: the caller keeps its ffmpeg path.
    pub fn probe(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        let set = BridgeSet::discover(&dir);
        Self { dir, set }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn plugins(&self) -> &[LoadedBridge] {
        self.set.loaded()
    }

    pub fn failures(&self) -> &[(PathBuf, BridgeError)] {
        self.set.failed()
    }

    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// Every codec name the loaded plugins declare, with its plugin route.
    pub fn codecs(&self) -> Vec<CodecRoute> {
        let mut routes = Vec::new();
        for lib in self.set.loaded() {
            let family = lib.families.first();
            for codec in &lib.codecs {
                routes.push(CodecRoute {
                    codec: codec.clone(),
                    plugin: lib.path.clone(),
                    family: family.map(|f| f.name.clone()).unwrap_or_default(),
                    default_mode: family.map(|f| f.default_mode.clone()).unwrap_or_default(),
                });
            }
        }
        routes
    }

    /// The declared codec names, in plugin order, without duplicates.
    pub fn codec_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for route in self.codecs() {
            if !names.iter().any(|n| n.eq_ignore_ascii_case(&route.codec)) {
                names.push(route.codec);
            }
        }
        names
    }

    /// The plugin that declares `codec`, matched case-insensitively. A source
    /// family name (`dolby`, `dts`, `auro`, `iamf`) is accepted as an alias so
    /// a caller that only knows the family can still open a decoder.
    pub fn find_codec(&self, codec: &str) -> Option<&LoadedBridge> {
        let want = codec.trim();
        self.set.loaded().iter().find(|lib| {
            lib.codecs.iter().any(|c| c.eq_ignore_ascii_case(want))
                || lib
                    .families
                    .iter()
                    .any(|f| f.name.eq_ignore_ascii_case(want))
        })
    }

    /// Open a stateful decoder for `codec`. Absence is typed: [`BridgeError::NoPlugins`]
    /// when the directory yielded nothing, [`BridgeError::UnsupportedCodec`] when
    /// the loaded plugins do not declare the name.
    pub fn open_decoder(&self, codec: &str) -> Result<Decoder, BridgeError> {
        if self.set.is_empty() {
            return Err(BridgeError::NoPlugins {
                dir: self.dir.clone(),
            });
        }
        match self.find_codec(codec) {
            Some(lib) => Ok(lib.decoder()),
            None => Err(BridgeError::UnsupportedCodec {
                codec: codec.to_owned(),
                available: self.codec_names(),
            }),
        }
    }

    /// The plugin whose own `probe` claims this stream prefix. Only `Claim`
    /// selects a plugin: both `Pending` (the prefix is too short for the plugin
    /// to decide) and `None` read as "not this plugin" here, so `detect` cannot
    /// tell a caller that more bytes would help. A caller that needs the
    /// pending signal calls [`LoadedBridge::probe`] on each plugin and retries
    /// with a longer prefix once one answers `Pending`.
    pub fn detect(&self, head: &[u8]) -> Option<&LoadedBridge> {
        self.set
            .loaded()
            .iter()
            .find(|lib| lib.probe(head, InputTransport::Raw, 0).verdict == RProbeVerdict::Claim)
    }

    /// Detect the plugin from the stream prefix and open a decoder for it.
    pub fn open_for_stream(&self, head: &[u8]) -> Result<Decoder, BridgeError> {
        if self.set.is_empty() {
            return Err(BridgeError::NoPlugins {
                dir: self.dir.clone(),
            });
        }
        match self.detect(head) {
            Some(lib) => Ok(lib.decoder()),
            None => Err(BridgeError::UnclaimedStream {
                tried: self
                    .set
                    .loaded()
                    .iter()
                    .map(|lib| lib.path.clone())
                    .collect(),
            }),
        }
    }

    /// The measured plugin/codec table, one line per plugin, for `--bridge-probe`
    /// and startup logs. When nothing loaded, the table names each absent file
    /// and ends with the honest fallback line.
    pub fn report_lines(&self) -> Vec<String> {
        let mut lines = vec![format!("bridge directory: {}", self.dir.display())];
        if self.set.is_empty() {
            for (path, error) in self.set.failed() {
                lines.push(format!(
                    "  {}: {error}",
                    path.file_name().map_or_else(
                        || path.display().to_string(),
                        |n| n.to_string_lossy().into_owned()
                    )
                ));
            }
            lines.push(self.absence_message());
            return lines;
        }
        for lib in self.set.loaded() {
            let families: Vec<String> = lib
                .families
                .iter()
                .map(|f| format!("{}({})", f.name, f.default_mode))
                .collect();
            lines.push(format!(
                "  {}  api {}  families {}  codecs {}",
                lib.path.file_name().map_or_else(
                    || lib.path.display().to_string(),
                    |n| n.to_string_lossy().into_owned()
                ),
                lib.api_version,
                families.join(", "),
                lib.codecs.join(", ")
            ));
        }
        for (path, error) in self.set.failed() {
            if !matches!(error, BridgeError::Missing(_)) {
                lines.push(format!(
                    "  {}: {error}",
                    path.file_name().map_or_else(
                        || path.display().to_string(),
                        |n| n.to_string_lossy().into_owned()
                    )
                ));
            }
        }
        lines.push(format!(
            "bridge: {} plugin(s), {} codec name(s) across {} source families",
            self.set.loaded().len(),
            self.codec_names().len(),
            self.set
                .loaded()
                .iter()
                .flat_map(|lib| lib.families.iter().map(|f| f.name.as_str()))
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        ));
        lines
    }

    /// The line printed when no plugin can be used. It names the ffmpeg
    /// fallback explicitly so an absent bridge never reads as a broken host.
    pub fn absence_message(&self) -> String {
        format!(
            "bridge: no decoder bridge found in {}; the ffmpeg decode path is unchanged",
            self.dir.display()
        )
    }
}

/// Stable name for the coordinate convention an `ObjectEvent::pos` triple uses.
/// Lower-case so it can be written into JSON reports without a Debug-format
/// dependency on the enum's variant names.
pub fn coordinate_format_name(format: CoordinateFormat) -> &'static str {
    match format {
        CoordinateFormat::Cartesian => "cartesian",
        CoordinateFormat::Polar => "polar",
    }
}

/// Stable, human-readable name for a decoded channel label. The names are the
/// OAMD/layout vocabulary the CLI writes into its `.oamd.json` sidecar; they do
/// not change when the enum's discriminants move.
pub fn channel_label_name(label: ChannelLabel) -> &'static str {
    match label {
        RChannelLabel::L => "L",
        RChannelLabel::R => "R",
        RChannelLabel::C => "C",
        RChannelLabel::LFE => "LFE",
        RChannelLabel::Ls => "Ls",
        RChannelLabel::Rs => "Rs",
        RChannelLabel::Tfl => "Tfl",
        RChannelLabel::Tfr => "Tfr",
        RChannelLabel::Tsl => "Tsl",
        RChannelLabel::Tsr => "Tsr",
        RChannelLabel::Tbl => "Tbl",
        RChannelLabel::Tbr => "Tbr",
        RChannelLabel::Lsc => "Lsc",
        RChannelLabel::Rsc => "Rsc",
        RChannelLabel::Lb => "Lb",
        RChannelLabel::Rb => "Rb",
        RChannelLabel::Cb => "Cb",
        RChannelLabel::Tc => "Tc",
        RChannelLabel::Lsd => "Lsd",
        RChannelLabel::Rsd => "Rsd",
        RChannelLabel::Lw => "Lw",
        RChannelLabel::Rw => "Rw",
        RChannelLabel::Tfc => "Tfc",
        RChannelLabel::LFE2 => "LFE2",
        RChannelLabel::Object => "Object",
        RChannelLabel::Lh => "Lh",
        RChannelLabel::Rh => "Rh",
        RChannelLabel::Ch => "Ch",
        RChannelLabel::Lhs => "Lhs",
        RChannelLabel::Rhs => "Rhs",
        RChannelLabel::Unknown => "Unknown",
    }
}

fn check_header_version(path: &Path, header: &LibHeader) -> Result<VersionNumber, BridgeError> {
    let bridge = header
        .version_strings()
        .parsed()
        .map_err(|e| BridgeError::Load {
            path: path.to_path_buf(),
            detail: format!("unparsable bridge_api version: {e}"),
        })?;
    if !bridge_api_compatible(REQUIRED_API_MAJOR, REQUIRED_API_MINOR, bridge) {
        return Err(BridgeError::Version {
            path: path.to_path_buf(),
            bridge: bridge.to_string(),
            host: format!("{REQUIRED_API_MAJOR}.{REQUIRED_API_MINOR}.x"),
        });
    }
    Ok(bridge)
}

/// Same rule as the upstream host: major and minor must match; the patch is
/// free (pre-1.0, minor is the compatibility boundary).
fn bridge_api_compatible(host_major: u32, host_minor: u32, bridge: VersionNumber) -> bool {
    bridge.major == host_major && bridge.minor == host_minor
}

fn convert_frame(frame: &RDecodedFrame) -> DecodedFrame {
    DecodedFrame {
        sample_rate: frame.sampling_frequency,
        sample_count: frame.sample_count,
        channel_count: frame.channel_count,
        pcm: frame.pcm.iter().copied().collect(),
        channel_labels: frame.channel_labels.iter().copied().collect(),
        metadata: frame.metadata.iter().map(convert_metadata).collect(),
        drc_gain: frame.drc_gain,
        drc_ramp_duration: frame.drc_ramp_duration,
        dialogue_level: match frame.dialogue_level {
            ROption::RSome(v) => Some(v),
            ROption::RNone => None,
        },
        is_new_segment: frame.is_new_segment,
    }
}

fn convert_metadata(meta: &RMetadataFrame) -> MetadataFrame {
    MetadataFrame {
        events: meta.events.iter().map(convert_event).collect(),
        object_channels: meta
            .object_channels
            .iter()
            .map(|o| ObjectChannel {
                id: o.id,
                channel: o.channel,
            })
            .collect(),
        channel_gains: meta
            .channel_gains
            .iter()
            .map(|g| ChannelGain {
                channel: g.channel,
                gain_db: g.gain_db,
            })
            .collect(),
        name_updates: meta
            .name_updates
            .iter()
            .map(|n| NameUpdate {
                id: n.id,
                name: n.name.as_str().to_owned(),
            })
            .collect(),
        sample_pos: meta.sample_pos,
        ramp_duration: meta.ramp_duration,
    }
}

fn convert_event(event: &REvent) -> ObjectEvent {
    ObjectEvent {
        id: event.id,
        sample_pos: event.sample_pos,
        has_pos: event.has_pos,
        pos: event.pos,
        gain_db: event.gain_db,
        size: event.size,
        ramp_duration: event.ramp_duration,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn version(major: u32, minor: u32, patch: u32) -> VersionNumber {
        VersionNumber {
            major,
            minor,
            patch,
        }
    }

    #[test]
    fn accepts_any_patch_of_the_same_minor() {
        assert!(bridge_api_compatible(0, 6, version(0, 6, 0)));
        assert!(bridge_api_compatible(0, 6, version(0, 6, 7)));
    }

    #[test]
    fn rejects_other_majors_and_minors() {
        assert!(!bridge_api_compatible(0, 6, version(0, 5, 9)));
        assert!(!bridge_api_compatible(0, 6, version(0, 7, 0)));
        assert!(!bridge_api_compatible(0, 6, version(1, 6, 0)));
    }

    #[test]
    fn a_missing_directory_falls_back() {
        let set = BridgeSet::discover(Path::new("/nonexistent/abras/bridge-dir"));
        assert!(set.is_empty());
        assert_eq!(set.loaded().len(), 0);
        assert_eq!(set.failed().len(), BRIDGE_LIBRARY_NAMES.len());
        assert!(set.report_line().contains("ffmpeg decode path"));
    }

    #[test]
    fn an_absent_host_reports_absence_and_types_the_error() {
        let dir = Path::new("/nonexistent/abras/bridge-dir");
        let host = BridgeHost::probe(dir);
        assert!(host.is_empty());
        assert_eq!(host.plugins().len(), 0);
        assert!(host.codecs().is_empty());
        let table = host.report_lines().join("\n");
        assert!(table.contains("no decoder bridge found"), "{table}");
        assert!(table.contains("ffmpeg decode path is unchanged"), "{table}");
        assert!(table.contains("libharletty_dolby_bridge.so"), "{table}");

        let err = host
            .open_decoder("eac3")
            .err()
            .expect("absent bridge must fail");
        match err {
            BridgeError::NoPlugins { dir: d } => assert_eq!(d, dir),
            other => panic!("expected NoPlugins, got {other:?}"),
        }
        let err = host
            .open_for_stream(b"\x0b\x77")
            .err()
            .expect("absent bridge must fail");
        assert!(matches!(err, BridgeError::NoPlugins { .. }));
        assert_eq!(
            host.absence_message(),
            format!(
                "bridge: no decoder bridge found in {}; the ffmpeg decode path is unchanged",
                dir.display()
            )
        );
    }

    #[test]
    fn channel_label_names_are_stable() {
        assert_eq!(channel_label_name(ChannelLabel::L), "L");
        assert_eq!(channel_label_name(ChannelLabel::LFE), "LFE");
        assert_eq!(channel_label_name(ChannelLabel::LFE2), "LFE2");
        assert_eq!(channel_label_name(ChannelLabel::Object), "Object");
        assert_eq!(channel_label_name(ChannelLabel::Unknown), "Unknown");
    }

    /// The version the host accepts must be the declaration mirror's own
    /// package version. The two live in different crates, so a bump of
    /// `bridge_api` that misses these constants silently refuses every
    /// installed plugin with `BridgeError::Version`, while the reverse accepts
    /// plugins the declarations no longer describe. 0.6.0 is the ABI version
    /// the installed harletty-bridge 0.9.0 plugins report; bumping it is a
    /// deliberate contract change, not a routine edit.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_BRIDGE_VERSION=1` bumps the parsed mirror
    /// minor, and this test goes red.
    #[test]
    fn required_api_version_matches_the_declaration_mirror() {
        assert_eq!(BRIDGE_API_VERSION, "0.6.0");
        let mut parts = BRIDGE_API_VERSION.split('.');
        let major: u32 = parts
            .next()
            .expect("major component")
            .parse()
            .expect("numeric major");
        let mut minor: u32 = parts
            .next()
            .expect("minor component")
            .parse()
            .expect("numeric minor");
        assert!(parts.next().is_some(), "patch component missing");
        assert_eq!(parts.next(), None, "unexpected fourth component");
        if matches!(
            std::env::var("ABRAS_SABOTAGE_BRIDGE_VERSION")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        ) {
            minor += 1;
        }
        assert_eq!(
            (major, minor),
            (REQUIRED_API_MAJOR, REQUIRED_API_MINOR),
            "host acceptance {REQUIRED_API_MAJOR}.{REQUIRED_API_MINOR} must equal bridge_api {BRIDGE_API_VERSION}"
        );
    }

    #[test]
    fn convert_metadata_keeps_every_name_update_verbatim() {
        // The ABI list is sparse: duplicate ids within one frame, empty names
        // and arbitrarily long UTF-8 are all legal, and the safe mirror is the
        // only place a host can see them. It must not dedupe, reorder, truncate
        // or mangle a single entry.
        use abi_stable::std_types::{RString, RVec};
        use bridge_api::RNameUpdate;

        let long = "名前".repeat(512);
        let meta = RMetadataFrame {
            events: RVec::new(),
            object_channels: RVec::new(),
            channel_gains: RVec::new(),
            name_updates: RVec::from(vec![
                RNameUpdate {
                    id: 7,
                    name: RString::from("dialog"),
                },
                RNameUpdate {
                    id: 7,
                    name: RString::from(long.as_str()),
                },
                RNameUpdate {
                    id: 7,
                    name: RString::from(""),
                },
            ]),
            sample_pos: 480,
            ramp_duration: 32,
        };
        let safe = convert_metadata(&meta);
        assert_eq!(safe.sample_pos, 480);
        assert_eq!(safe.ramp_duration, 32);
        assert_eq!(
            safe.name_updates,
            vec![
                NameUpdate {
                    id: 7,
                    name: "dialog".into(),
                },
                NameUpdate {
                    id: 7,
                    name: long.clone(),
                },
                NameUpdate {
                    id: 7,
                    name: String::new(),
                },
            ]
        );
    }
}
