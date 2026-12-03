// `#[sabi_trait]` generates an impl inside an anonymous const; the lint fires
// on macro-generated code we do not control.
#![allow(non_local_definitions)]

// ABI declaration mirror for the harletty/Omniphony decoder bridges.
//
// Transcribed from the machine-generated `abi-baseline.txt` of
// `mgth/Omniphony` at commit 353e135f (bridge_api 0.6.0). This crate contains
// declarations only: no decoder code, no upstream implementation text. See
// README.md for provenance and for why the package identity is part of the
// ABI.

use abi_stable::{
    StableAbi, declare_root_module_statics,
    library::RootModule,
    package_version_strings, sabi_trait,
    sabi_types::VersionStrings,
    std_types::{RBox, ROption, RSlice, RStr, RString, RVec},
};

/// The bridge_api version this declaration set describes.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// How the host hands encoded bytes to a bridge.
#[repr(u8)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RInputTransport {
    Raw = 0,
    Iec61937 = 1,
}

/// A bridge's answer to `probe`.
#[repr(u8)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RProbeVerdict {
    Claim = 0,
    Pending = 1,
    None = 2,
}

/// Where a stream starts, or how many bytes are still needed to decide.
#[repr(C)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RProbe {
    pub verdict: RProbeVerdict,
    pub offset: u32,
    pub needed: u32,
}

/// Log severity a bridge uses towards the host sink.
#[repr(u8)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RLogLevel {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
    Trace = 5,
}

/// Host callback a bridge may call to forward diagnostics.
pub type BridgeHostLogSink = extern "C" fn(level: RLogLevel, target: RStr<'_>, message: RStr<'_>);

/// One object's position/gain/size update.
#[repr(C)]
#[derive(StableAbi, Clone, Debug)]
pub struct REvent {
    pub id: u32,
    pub sample_pos: u64,
    pub has_pos: bool,
    pub pos: [f64; 3],
    pub gain_db: i8,
    pub size: [f64; 3],
    pub ramp_duration: u32,
}

/// A sparse object-name update.
#[repr(C)]
#[derive(StableAbi, Clone)]
pub struct RNameUpdate {
    pub id: u32,
    pub name: RString,
}

/// Speaker/object channel labels used by a decoded frame.
#[repr(u8)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RChannelLabel {
    L = 0,
    R = 1,
    C = 2,
    LFE = 3,
    Ls = 4,
    Rs = 5,
    Tfl = 6,
    Tfr = 7,
    Tsl = 8,
    Tsr = 9,
    Tbl = 10,
    Tbr = 11,
    Lsc = 12,
    Rsc = 13,
    Lb = 14,
    Rb = 15,
    Cb = 16,
    Tc = 17,
    Lsd = 18,
    Rsd = 19,
    Lw = 20,
    Rw = 21,
    Tfc = 22,
    LFE2 = 23,
    Object = 24,
    Lh = 25,
    Rh = 26,
    Ch = 27,
    Lhs = 28,
    Rhs = 29,
    Unknown = 255,
}

/// Binds a dynamic object id to the PCM channel that carries it.
#[repr(C)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RObjectChannel {
    pub id: u32,
    pub channel: u32,
}

/// Gain automation for one fixed channel.
#[repr(C)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RChannelGain {
    pub channel: u32,
    pub gain_db: i8,
}

/// A format-stated pose for a fixed channel.
#[repr(C)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq)]
pub struct RChannelPose {
    pub label: RChannelLabel,
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
}

/// A tag placed on a subset of a frame's channels.
#[repr(C)]
#[derive(StableAbi, Clone, Debug, PartialEq, Eq)]
pub struct RChannelTag {
    pub kind: RString,
    pub language: RString,
    pub label: RString,
    pub channels: RVec<u32>,
}

/// A source family the plugin declares.
#[repr(C)]
#[derive(StableAbi, Clone, Debug, PartialEq, Eq)]
pub struct RSourceFamily {
    pub name: RString,
    pub label: RString,
    pub default_mode: RString,
}

/// Object metadata belonging to one decoded frame.
#[repr(C)]
#[derive(StableAbi)]
pub struct RMetadataFrame {
    pub events: RVec<REvent>,
    pub object_channels: RVec<RObjectChannel>,
    pub channel_gains: RVec<RChannelGain>,
    pub name_updates: RVec<RNameUpdate>,
    pub sample_pos: u64,
    pub ramp_duration: u32,
}

/// Full-scale value of the i32 PCM handed over by a bridge (24-bit signed).
pub const I32_PCM_FULL_SCALE: i32 = 1 << 23;

/// One fully decoded audio frame and its metadata.
#[repr(C)]
#[derive(StableAbi)]
pub struct RDecodedFrame {
    pub sampling_frequency: u32,
    pub sample_count: u32,
    pub channel_count: u32,
    pub pcm: RVec<i32>,
    pub channel_labels: RVec<RChannelLabel>,
    pub metadata: RVec<RMetadataFrame>,
    pub drc_gain: f32,
    pub drc_ramp_duration: u32,
    pub dialogue_level: ROption<i8>,
    pub is_new_segment: bool,
}

/// What `push_packet` produced for one input unit.
#[repr(C)]
#[derive(StableAbi)]
pub struct RPushResult {
    pub frames: RVec<RDecodedFrame>,
    pub error_message: RString,
    pub did_reset: bool,
}

/// Coordinate convention used by `REvent::pos`.
#[repr(u8)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RCoordinateFormat {
    Cartesian = 0,
    Polar = 1,
}

/// VBAP grid hint declared by a bridge.
#[repr(C)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RVbapCartesianDefaults {
    pub x_size: u32,
    pub y_size: u32,
    pub z_size: u32,
    pub z_neg_size: u32,
    pub allow_negative_z: bool,
}

/// Preferred VBAP table mode declared by a bridge.
#[repr(u8)]
#[derive(StableAbi, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RVbapTableMode {
    Polar = 0,
    Cartesian = 1,
}

/// The per-instance decoder interface exported by a bridge plugin.
#[sabi_trait]
pub trait FormatBridge: Send + Sync + 'static {
    fn push_packet(
        &mut self,
        data: RSlice<'_, u8>,
        transport: RInputTransport,
        data_type: u8,
    ) -> RPushResult;
    fn reset(&mut self);
    fn is_ready(&self) -> bool;
    fn has_objects(&self) -> bool;
    fn configure(&mut self, key: RStr<'_>, value: RStr<'_>) -> bool;
    fn coordinate_format(&self) -> RCoordinateFormat;
    fn vbap_cartesian_defaults(&self) -> RVbapCartesianDefaults;
    fn preferred_vbap_table_mode(&self) -> RVbapTableMode;
    fn supported_drc_modes(&self) -> RVec<RString>;
    fn set_drc_mode(&mut self, mode: RStr<'_>) -> bool;
    #[sabi(last_prefix_field)]
    fn fixed_channel_poses(&self) -> RVec<RChannelPose>;
    fn source_family(&self) -> RString {
        RString::new()
    }
    fn source_label(&self) -> RString {
        RString::new()
    }
    fn channel_tags(&self) -> RVec<RChannelTag> {
        RVec::new()
    }
}

/// Owned decoder instance handed out by `BridgeLib::new_bridge`.
pub type FormatBridgeBox = FormatBridge_TO<RBox<()>>;

/// The root module a bridge plugin exports.
#[repr(C)]
#[derive(StableAbi)]
#[sabi(kind(Prefix(prefix_ref = BridgeLibRef)))]
pub struct BridgeLib {
    pub new_bridge: extern "C" fn(strict: bool) -> FormatBridgeBox,
    pub set_host_log_sink: extern "C" fn(usize),
    pub source_families: extern "C" fn() -> RVec<RSourceFamily>,
    pub probe:
        extern "C" fn(data: RSlice<'_, u8>, transport: RInputTransport, data_type: u8) -> RProbe,
    #[sabi(last_prefix_field)]
    pub input_codecs: extern "C" fn() -> RVec<RString>,
}

impl RootModule for BridgeLibRef {
    declare_root_module_statics! {BridgeLibRef}
    const BASE_NAME: &'static str = "format_bridge";
    const NAME: &'static str = "format_bridge";
    const VERSION_STRINGS: VersionStrings = package_version_strings!();
}
