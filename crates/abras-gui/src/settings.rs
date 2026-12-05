//! Every knob the CLI exposes, as a single plain struct.
//!
//! The rule this file exists to enforce: **the GUI and the CLI must not be able to
//! disagree.** Both build a [`RenderCfg`] from the same core types, and the
//! translations here are written to match `Cli::render_cfg` in the CLI crate
//! field for field — including the parts that are easy to get subtly wrong, like
//! keeping `irnorm=-1` (so `afir` does not normalise the IR and change the
//! calibration) and leaving `out.resample` at `None` (rate changes belong before
//! the downmix, because the filter coefficients model the hardware at its own
//! rate).
//!
//! Options that don't exist are kept as `checkbox + value` pairs rather than
//! `Option`, because egui binds to `&mut T` and an unchecking action needs to
//! leave the last value visible for re-checking.

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::batch::BatchCfg;
use abras_core::blackwell::CudaTensorPrecision;
use abras_core::enhance::EnhanceCfg;
use abras_core::equal_loudness::{HptfTargetPolicy, TargetBasis};
use abras_core::limiter::LimiterStyle;
use abras_core::mask::{self, Slot};
use abras_core::meter::{MeterHold, MeterOptions, MeterScale, PpmType};
use abras_core::pcm::{BitDepth, Dither};
use abras_core::pipeline;
use abras_core::plus::{PlusCfg, PlusProfile, RendererMode};
use abras_core::probe::Caps;
use abras_core::retinex::RetinexCfg;
use abras_core::room::{RoomGeometry, RoomPreset, RoomQuality, ShoeboxPreset};
use abras_core::scan::EAR_LANDMARK_NAMES;
use abras_core::stages::{AmbisonicRouting, Gtype, IrCfg, OutFormat, RenderCfg};
use abras_core::tp::Ratio;
use abras_core::tracking::Pose;
use abras_core::transducer::{TransducerCalibration, TransducerProfile};
use abras_core::unmask::UnmaskCfg;
use abras_core::upmix::{UpmixCfg, UpmixLayout, UpmixMode};
use abras_core::util;
use abras_core::vbe::VbeCfg;
use abras_core::xtc::XtcConfig;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The only profile sidecar schema this build writes and accepts.
///
/// `abras-profile/1` hardcoded `engine: "3d"` and forced the 3D mode on load, so a
/// file could claim a head or a room the engine mode never had; /2 makes
/// `engine.mode` authoritative and refuses what cannot be honored.
pub const PROFILE_SCHEMA: &str = "abras-profile/2";

/// The only session-config sidecar schema this build writes and accepts.
///
/// A config is the GUI's Save/Load session snapshot: the profile sections a
/// `abras-profile/2` carries plus the render, mastering, resample, IR and
/// advanced knobs a profile does not. See [`Settings::save_config`].
pub const CONFIG_SCHEMA: &str = "abras-config/1";

/// Default `hptf.target_selection`: the operator's KB5000_7 baseline file
/// recipe, which is also the HP TF picker's default (`kb5000_7`).
pub const HPTF_DEFAULT_TARGET_SELECTION: &str = "kb5000_7";

/// A typed refusal from the arbitrary-path bundle API.
///
/// The [`String`]-returning [`Settings::save_config`] / [`Settings::load_config`]
/// surface predates this enum and stays for the wired Save/Load buttons; the
/// typed surface ([`Settings::save_to_path`], [`Settings::load_from_path`])
/// lets a dialog distinguish "no file yet" from "bad JSON at line L column C"
/// from "this is a profile, not a config" without parsing prose. `kind` is
/// `"config"` for every current caller, so the variant renders the right
/// sentence.
#[derive(Clone, Debug, PartialEq)]
pub enum BundleError {
    /// The bundle file does not exist or cannot be read.
    MissingFile {
        kind: &'static str,
        path: PathBuf,
        message: String,
    },
    /// Invalid JSON; `line` and `column` are serde's one-based positions.
    MalformedJson {
        kind: &'static str,
        path: PathBuf,
        line: usize,
        column: usize,
        message: String,
    },
    /// The document's schema tag is not the expected one.
    SchemaMismatch {
        kind: &'static str,
        path: PathBuf,
        found: Option<String>,
        expected: &'static str,
    },
    /// The destination exists and the caller did not ask to overwrite it.
    AlreadyExists { path: PathBuf },
    /// The destination directory cannot be created or written.
    UnwritableDirectory { path: PathBuf, message: String },
    /// The final write or rename failed; the destination was not replaced.
    WriteFailed {
        kind: &'static str,
        path: PathBuf,
        message: String,
    },
    /// A well-formed bundle whose contents were refused (asset missing or
    /// hash-mismatched, wrong-typed value, a panel state the schema cannot
    /// express, an empty path).
    Refused { message: String },
}

impl std::fmt::Display for BundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingFile {
                kind,
                path,
                message,
            } => write!(f, "cannot read the {kind} `{}`: {message}", path.display()),
            Self::MalformedJson {
                kind,
                path,
                line: _,
                column: _,
                message,
            } => write!(
                f,
                "{kind} `{}` is not valid JSON: {message}",
                path.display()
            ),
            Self::SchemaMismatch {
                kind,
                path,
                found,
                expected,
            } => write!(
                f,
                "{kind}: `{}` has schema `{}`, expected {expected}",
                path.display(),
                found.as_deref().unwrap_or("<missing>")
            ),
            Self::AlreadyExists { path } => write!(
                f,
                "`{}` already exists; pass overwrite to replace it",
                path.display()
            ),
            Self::UnwritableDirectory { path, message } => {
                write!(f, "cannot write in `{}`: {message}", path.display())
            }
            Self::WriteFailed {
                kind,
                path,
                message,
            } => write!(f, "cannot write the {kind} `{}`: {message}", path.display()),
            Self::Refused { message } => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for BundleError {}

// ---------------------------------------------------------------------------
// Shared control bounds.
//
// One definition each, used by both the panel and the tests. A bound written
// twice is a bound that will disagree with itself, and the CLI already showed
// what that costs: a slider that can produce a state the renderer refuses.
// ---------------------------------------------------------------------------

/// Snowman head-to-torso spacing, millimetres. Core validates `0.20..=0.38 m`
/// (`plus.rs` `PlusCfg::validate`) and defaults to `0.26 m`.
pub const TORSO_MIN_MM: f64 = 200.0;
pub const TORSO_MAX_MM: f64 = 380.0;
pub const TORSO_DEFAULT_MM: f64 = 260.0;

/// Non-legacy upmix bounds, matching `UpmixCfg::validate` (`upmix.rs`).
pub const UPMIX_TOP_HPF_MIN_HZ: f64 = 180.0;
pub const UPMIX_TOP_HPF_MAX_HZ: f64 = 220.0;
pub const UPMIX_TOP_LPF_MIN_HZ: f64 = 1_000.0;
pub const UPMIX_TOP_LPF_MAX_HZ: f64 = 20_000.0;
pub const UPMIX_TILT_MIN_DB_OCT: f64 = -6.0;
pub const UPMIX_TILT_MAX_DB_OCT: f64 = 6.0;
pub const UPMIX_WIDE_PAN_MIN: f64 = 0.0;
pub const UPMIX_WIDE_PAN_MAX: f64 = 1.0;

/// `afir` wet/dry mix, matching the CLI's `parse_ir_mix` (`0.0 ..= 10.0`).
pub const IR_MIX_MAX: f64 = 10.0;

/// Render block and queue depth, matching the CLI's `--block` / `--queue`
/// (`int_arg!(parse_block, 64, 1_048_576)` and `parse_queue, 1, 1_024`).
pub const BLOCK_MIN: u32 = 64;
pub const BLOCK_MAX: u32 = 1_048_576;
pub const QUEUE_MIN: u32 = 1;
pub const QUEUE_MAX: u32 = 1_024;

/// Measured-SOFA ITD rescaling radii, matching `--sofa-itd-radius-mm` /
/// `--sofa-source-radius-mm` (`30 ..= 150 mm`).
pub const SOFA_RADIUS_MIN_MM: f64 = 30.0;
pub const SOFA_RADIUS_MAX_MM: f64 = 150.0;

/// The sample-rate window `abras_core::profile_bundle` accepts
/// (`8000 ..= 384000`). A profile loader that accepted anything the JSON
/// number could hold would apply a rate the canonical loader refuses.
const SAMPLE_RATE_MIN_HZ: u32 = 8_000;
const SAMPLE_RATE_MAX_HZ: u32 = 384_000;

/// Scan lane bounds, mirroring `abras-scan`'s CLI.
/// Ear-graft skull envelope, mirroring the scan CLI's `--head-*-mm` parsers.
///
/// The core itself only checks positive finite centimetres, so the GUI states these
/// as the CLI's bounds (the boundary every preview command crosses), not as a core
/// guarantee.
pub const EAR_HEAD_WIDTH_MIN_MM: f64 = 100.0;
pub const EAR_HEAD_WIDTH_MAX_MM: f64 = 250.0;
pub const EAR_HEAD_HEIGHT_MIN_MM: f64 = 150.0;
pub const EAR_HEAD_HEIGHT_MAX_MM: f64 = 280.0;
pub const EAR_HEAD_DEPTH_MIN_MM: f64 = 150.0;
pub const EAR_HEAD_DEPTH_MAX_MM: f64 = 280.0;
/// Graft grid resolution: core clamps to 8..=96, the CLI raises it to 64^3.
pub const EAR_GRID_MIN: usize = 8;
pub const EAR_GRID_MAX: usize = 96;
pub const EAR_GRID_DEFAULT: usize = 96;

pub const SCAN_ANCHOR_MM_DEFAULT: f64 = 40.0;
pub const SCAN_MAX_EDGE_MM_DEFAULT: f64 = 25.0;
pub const SCAN_GRID_RES_DEFAULT: usize = 24;
pub const SCAN_GRID_RES_MIN: usize = 10;
pub const SCAN_GRID_RES_MAX: usize = 192;
/// `abras-scan --top-k` bound: the HUTUBS table has 96 subjects.
pub const SCAN_TOP_K_MIN: usize = 1;
pub const SCAN_TOP_K_MAX: usize = 96;
pub const SCAN_TOP_K_DEFAULT: usize = 6;

/// The two product engines. This is the master switch: it decides which
/// settings the render config is allowed to carry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineMode {
    /// The Normal engine: papers-based renderer, physical head/torso/physics
    /// only, no scans, no measured head (SOFA or BEM mesh). Rooms are
    /// non-personalized papers — the core's `RoomNeedsPlusRenderer` — so the
    /// room presets are live here; only the 3D engine carries a measured head.
    #[default]
    Plus,
    /// Normal with the scan-based head and the 3D room, selected through the
    /// 3D tab.
    ThreeD,
}

impl EngineMode {
    pub const ALL: [Self; 2] = [Self::Plus, Self::ThreeD];

    pub fn label(self) -> &'static str {
        match self {
            // The operator's product name for the universal engine. The
            // variant, `RendererMode::Plus`, the `plus` settings key and the
            // `--plus-*` CLI flags keep the internal name.
            Self::Plus => "Normal",
            Self::ThreeD => "3D",
        }
    }

    /// The schema token for `engine.mode` in a `abras-profile/2` sidecar.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plus => "plus",
            Self::ThreeD => "three-d",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Plus => {
                "Normal universal binaural renderer from papers-based head/torso physics. This \
                 is the engine page that carries the universal soundfield and body controls, \
                 and the 3D room presets are live here — they are non-personalized papers. \
                 Scanned or measured heads (SOFA, BEM mesh) are hidden because they need the \
                 3D engine."
            }
            Self::ThreeD => {
                "Normal with scan-based personalization: measured SOFA or BEM head, HUTUBS \
                 anthropometric match, and the 3D room presets. Its 3D page holds Head & \
                 Ears, Room, Spatial, Bake, and Live Test; the Spatial page edits the \
                 Normal cues the measured-head render still consumes, including the shared \
                 Body & physics panel, while profile & soundfield stay on the Normal page. \
                 The scan lane is its own top-level tab in both engines."
            }
        }
    }

    /// The renderer this engine maps onto: both engines run the Plus DSP path;
    /// 3D is the same renderer with measured/personalized inputs.
    pub fn renderer(self) -> RendererMode {
        RendererMode::Plus
    }

    /// Measured heads (SOFA / BEM mesh) exist only in 3D.
    pub fn uses_personalization(self) -> bool {
        self == Self::ThreeD
    }

    /// Whether the Normal universal-cue panel (profile & soundfield, body &
    /// physics) is the page the selected engine presents.
    ///
    /// Only Normal. The 3D render runs through the same Plus DSP path and consumes
    /// the same `PlusCfg`, so those values are not dormant in 3D — but the full
    /// profile & soundfield panel is edited on the Normal page. The section the
    /// measured-head render still consumes is edited on the 3D page's Spatial
    /// sub-page: the spatial/mix cues (stage width, center/surround balance,
    /// bass management, LFE, speaker distance) plus the shared Body & physics
    /// panel, whose pinna shelf, ear-canal compensation, tail taper, rear
    /// all-pass, FDN/velvet layer and exact-NTT arithmetic act on the final bank
    /// even with a measured head. A 3D profile still carries the whole snapshot
    /// in `engine.plus_cfg`, and the loader restores it, so an existing 3D
    /// profile keeps rendering the cues it was baked with.
    ///
    /// Sabotage (test-only, `1`): `ABRAS_SABOTAGE_ENGINE_PANEL_MERGE` restores
    /// the old merged page — the universal panel shown for 3D and the
    /// personalization page hidden — so the engine-separation tests can be
    /// shown red.
    #[must_use]
    pub fn shows_universal_panel(self) -> bool {
        if profile_sabotage("ABRAS_SABOTAGE_ENGINE_PANEL_MERGE") {
            return true;
        }
        self == Self::Plus
    }

    /// Whether the personalization page (measured head/SOFA/BEM mesh, room,
    /// Bake, Live Test) is the page the selected engine presents. The scan lane
    /// is a top-level tab, not a 3D sub-page.
    ///
    /// Only 3D. The same sabotage switch above also hides this page, which is
    /// the second half of the old merged-panel bug.
    #[must_use]
    pub fn shows_personalization_panel(self) -> bool {
        if profile_sabotage("ABRAS_SABOTAGE_ENGINE_PANEL_MERGE") {
            return false;
        }
        self == Self::ThreeD
    }

    /// Rooms are papers-based and non-personalized: Normal and 3D both carry one.
    ///
    /// The core encodes the same rule as `RoomNeedsPlusRenderer`; both engines
    /// run that renderer, so a room is always available.
    pub fn uses_rooms(self) -> bool {
        true
    }

    /// True when the Plus renderer (and therefore `PlusCfg`) is in use.
    pub fn uses_plus(self) -> bool {
        true
    }
}

/// Room selection, spanning the three legacy presets and all eleven Tier-A
/// shoebox presets. Non-legacy presets travel through the same
/// `abras-preset://` room-spec channel the CLI uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RoomChoice {
    #[default]
    Anechoic,
    Shoebox(ShoeboxPreset),
}

impl RoomChoice {
    pub fn all() -> Vec<Self> {
        std::iter::once(Self::Anechoic)
            .chain(ShoeboxPreset::ALL.iter().copied().map(Self::Shoebox))
            .collect()
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Anechoic => "Anechoic (no room)",
            Self::Shoebox(p) => p.label(),
        }
    }

    /// The legacy `RoomPreset` the plus config can carry directly.
    pub fn legacy_preset(self) -> RoomPreset {
        match self {
            Self::Anechoic => RoomPreset::Anechoic,
            Self::Shoebox(p) => p.legacy_room_preset().unwrap_or(RoomPreset::Anechoic),
        }
    }

    /// The preset with no `RoomPreset` counterpart, carried as a room spec.
    pub fn room_spec_preset(self) -> Option<ShoeboxPreset> {
        match self {
            Self::Anechoic => None,
            Self::Shoebox(p) => p.legacy_room_preset().is_none().then_some(p),
        }
    }

    pub fn shoebox(self) -> Option<ShoeboxPreset> {
        match self {
            Self::Anechoic => None,
            Self::Shoebox(p) => Some(p),
        }
    }
}

/// Queue-level routing of the Atmos object bus (the 64-channel pre-HRTF
/// order-7 bus the bridge writes). Mirrors the core's [`AmbisonicRouting`],
/// with the historical room-dependent `Auto` behavior as the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AtmosRouting {
    /// A room selection selects the bit-exact 7.1.4/9.1.6 bed decode + Plus
    /// renderer; an anechoic room keeps the direct MagLS binaural decode.
    /// This is the core's historical behavior and the pre-existing default.
    #[default]
    Auto,
    /// Always the anechoic order-7 MagLS binaural decode; a room selection is
    /// refused rather than silently dropped.
    Hoa7,
    /// Always the bit-exact bed decode into the configured 7.1.4/9.1.6 bed,
    /// followed by the Plus renderer (the room may be anechoic).
    BedAuto,
}

impl AtmosRouting {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Hoa7, Self::BedAuto];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (a room selects the bed, else HOA7 binaural)",
            Self::Hoa7 => "HOA7 binaural (anechoic)",
            Self::BedAuto => "Bed room (bit-exact 7.1.4/9.1.6)",
        }
    }

    /// Compact button label for the queue-level selector.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Hoa7 => "HOA7 binaural",
            Self::BedAuto => "Bed room",
        }
    }

    /// One-line explanation shown on hover.
    pub fn hint(self) -> &'static str {
        match self {
            Self::Auto => {
                "A room selection decodes the bus to its native 7.1.4/9.1.6 bed \
                 (bit-exact, fixed matrix) and runs the Normal room renderer; \
                 an anechoic room keeps the direct order-7 MagLS binaural decode."
            }
            Self::Hoa7 => {
                "Always the anechoic order-7 MagLS binaural decode. A room \
                 selection is refused rather than silently dropped."
            }
            Self::BedAuto => {
                "Always the bit-exact 7.1.4/9.1.6 bed decode followed by the \
                 Normal room renderer; the room may be anechoic."
            }
        }
    }

    /// Stable token for `abras-config/1` and `abras-profile/2`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hoa7 => "hoa7",
            Self::BedAuto => "bed-auto",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "hoa7" | "hoa7-binaural" | "binaural" => Some(Self::Hoa7),
            "bed-auto" | "bed_auto" | "bed" => Some(Self::BedAuto),
            _ => None,
        }
    }

    /// The core routing this selection requests.
    pub fn core(self) -> AmbisonicRouting {
        match self {
            Self::Auto => AmbisonicRouting::Auto,
            Self::Hoa7 => AmbisonicRouting::Hoa7Binaural,
            Self::BedAuto => AmbisonicRouting::BedAuto,
        }
    }
}

/// Metric anchor used by the scan lane (`abras-scan --anchor`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScanAnchor {
    #[default]
    RussianCard,
    RussianCardVertical,
    UsCard,
    UsCardVertical,
    EuCard,
    EuCardVertical,
    Apriltag3,
    Charuco,
}

impl ScanAnchor {
    pub const ALL: [Self; 8] = [
        Self::RussianCard,
        Self::RussianCardVertical,
        Self::UsCard,
        Self::UsCardVertical,
        Self::EuCard,
        Self::EuCardVertical,
        Self::Apriltag3,
        Self::Charuco,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RussianCard => "russian-card",
            Self::RussianCardVertical => "russian-card-vertical",
            Self::UsCard => "us-card",
            Self::UsCardVertical => "us-card-vertical",
            Self::EuCard => "eu-card",
            Self::EuCardVertical => "eu-card-vertical",
            Self::Apriltag3 => "apriltag3",
            Self::Charuco => "charuco",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RussianCard => "Russian debit card (85.60 × 53.98 mm)",
            Self::RussianCardVertical => "Russian debit card, vertical",
            Self::UsCard => "US payment card (CR80, 85.60 × 53.98 mm)",
            Self::UsCardVertical => "US payment card, vertical",
            Self::EuCard => "EU payment card (ISO/IEC 7810 ID-1)",
            Self::EuCardVertical => "EU payment card, vertical",
            Self::Apriltag3 => "AprilTag3-style square fiducial",
            Self::Charuco => "ChArUco square",
        }
    }

    pub fn uses_anchor_mm(self) -> bool {
        matches!(self, Self::Apriltag3 | Self::Charuco)
    }

    /// The six ISO/IEC 7810 ID-1 payment cards: the only anchors `--card-corners` applies to.
    pub fn is_payment_card(self) -> bool {
        matches!(
            self,
            Self::RussianCard
                | Self::RussianCardVertical
                | Self::UsCard
                | Self::UsCardVertical
                | Self::EuCard
                | Self::EuCardVertical
        )
    }
}

/// Output container, mirroring `--format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Flac,
    Wav,
}

impl Format {
    pub const ALL: [Format; 2] = [Format::Flac, Format::Wav];

    pub fn label(self) -> &'static str {
        match self {
            Format::Flac => "FLAC",
            Format::Wav => "WAV",
        }
    }
}

/// One-click true-peak / headroom mastering presets for the True Peak tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MasteringPreset {
    /// Default transparent brickwall protection (-3.0 dBTP, unity trim, 8x detector).
    Transparent,
    /// Streaming / broadcast safety (-1.0 dBTP, unity trim, DC block, 8x detector).
    StreamingSafe,
    /// Clean headroom setpoint (-3.0 dB pre-gain trim + -3.0 dBTP ceiling, DC block).
    HeadroomSetpoint,
    /// Untouched bit-exact pass (limiter off, 0 dB trim, DC block off).
    BitExactOff,
}

impl MasteringPreset {
    pub const ALL: [Self; 4] = [
        Self::Transparent,
        Self::StreamingSafe,
        Self::HeadroomSetpoint,
        Self::BitExactOff,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Transparent => "Transparent (-3 dBTP)",
            Self::StreamingSafe => "Streaming (-1 dBTP)",
            Self::HeadroomSetpoint => "Headroom Setpoint (-3 dB)",
            Self::BitExactOff => "Bit-Exact (Limiter Off)",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Transparent => {
                "Default two-stage lookahead limiter at -3.0 dBTP ceiling with 0 dB pre-gain."
            }
            Self::StreamingSafe => {
                "Caps true peaks at -1.0 dBTP for streaming/AAC/Opus codecs with 5 Hz DC blocker."
            }
            Self::HeadroomSetpoint => {
                "Trims level by -3.0 dB and caps at -3.0 dBTP so the limiter only catches stray crests."
            }
            Self::BitExactOff => {
                "Disables limiter, gain trim, and DC blocker so samples pass through bit-for-bit untouched."
            }
        }
    }
}

/// Default directory for baked 3D profiles.
///
/// `$XDG_DATA_HOME/abras/profiles`, or `~/.local/share/abras/profiles` when
/// `XDG_DATA_HOME` is unset or relative (the XDG spec says a relative value is
/// invalid and must be ignored).
#[must_use]
pub fn default_profile_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("abras").join("profiles")
}

/// The `hptf.processing` section: the ensemble selectors the HP TF tab shows
/// and the bake action resolves through
/// [`crate::hptf_ui::ProcessingPlan`].
///
/// `alpha` is the upper-variance weight and is authoritative: `mode` keeps
/// only the collapse kind, so editing α never has to rewrite two fields in
/// step. [`Self::from_json_words`] is the only reader, and it refuses an
/// unknown word instead of guessing a mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HptfProcessing {
    pub mode: abras_core::hptf::ensemble::EnsembleMode,
    pub alpha: f64,
    pub regularize: abras_core::hptf::global_fit::RegularizeMode,
    pub fec: abras_core::hptf::fec::FecPolicy,
    pub acoustic_class: abras_core::hptf::fec::AcousticClass,
}

impl Default for HptfProcessing {
    fn default() -> Self {
        Self {
            mode: abras_core::hptf::ensemble::EnsembleMode::Rms,
            alpha: abras_core::hptf::ensemble::UPPER_VARIANCE_DEFAULT_ALPHA,
            regularize: abras_core::hptf::global_fit::RegularizeMode::Auto,
            fec: abras_core::hptf::fec::FecPolicy::Auto,
            acoustic_class: abras_core::hptf::fec::AcousticClass::Unknown,
        }
    }
}

impl HptfProcessing {
    /// The `hptf.processing` JSON object this section writes.
    fn json(&self) -> serde_json::Value {
        use abras_core::hptf::global_fit::RegularizeMode;
        serde_json::json!({
            "mode": self.mode.as_str(),
            "alpha": self.alpha,
            "regularize": match self.regularize {
                RegularizeMode::Auto => "auto",
                RegularizeMode::On => "on",
                RegularizeMode::Off => "off",
            },
            "fec": match self.fec {
                abras_core::hptf::fec::FecPolicy::Auto => "auto",
                abras_core::hptf::fec::FecPolicy::Off => "off",
            },
            "acoustic_class": self.acoustic_class.label(),
        })
    }

    /// Read one `hptf.processing` object, absent keys keeping the defaults.
    ///
    /// An unknown mode/regularize/fec/class word or an out-of-range α is a
    /// typed refusal naming the key: the loader never guesses a selector the
    /// operator did not choose.
    fn apply_json(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), String> {
        use abras_core::hptf::fec::{AcousticClass, FecPolicy};
        use abras_core::hptf::global_fit::RegularizeMode;
        // α first: `EnsembleMode::parse` needs it.
        if let Some(alpha) = config_f64(object, "alpha", "hptf.processing")? {
            if !(0.0..=10.0).contains(&alpha) {
                return Err(format!(
                    "config: `hptf.processing.alpha` {alpha} is outside 0..=10"
                ));
            }
            self.alpha = alpha;
        }
        if let Some(mode) = config_str(object, "mode", "hptf.processing")? {
            self.mode = abras_core::hptf::ensemble::EnsembleMode::parse(mode, self.alpha)
                .ok_or_else(|| {
                    format!(
                        "config: unknown `hptf.processing.mode` `{mode}`; expected one of \
                         median, rms, upper-variance, average"
                    )
                })?;
        } else if matches!(
            self.mode,
            abras_core::hptf::ensemble::EnsembleMode::UpperVariance { .. }
        ) {
            self.mode =
                abras_core::hptf::ensemble::EnsembleMode::UpperVariance { alpha: self.alpha };
        }
        if let Some(regularize) = config_str(object, "regularize", "hptf.processing")? {
            self.regularize = RegularizeMode::parse(regularize).ok_or_else(|| {
                format!(
                    "config: unknown `hptf.processing.regularize` `{regularize}`; expected \
                     auto, on or off"
                )
            })?;
        }
        if let Some(fec) = config_str(object, "fec", "hptf.processing")? {
            self.fec = FecPolicy::parse(fec).ok_or_else(|| {
                format!("config: unknown `hptf.processing.fec` `{fec}`; expected auto or off")
            })?;
        }
        if let Some(class) = config_str(object, "acoustic_class", "hptf.processing")? {
            self.acoustic_class = AcousticClass::parse(class).ok_or_else(|| {
                format!(
                    "config: unknown `hptf.processing.acoustic_class` `{class}`; expected \
                     open-back, closed-back, in-ear or unknown"
                )
            })?;
        }
        Ok(())
    }
}

/// `hptf.stand_to_ear`: the capture reference of the measured set the Regime-2
/// bake reads.
///
/// GUI mirror of [`abras_core::stand_to_ear::StandToEarCfg`]. `Copy` because it
/// is persisted state edited inline like the other HP TF selectors, and the
/// measured-source impedance curve is CLI-only (a GUI curve needs its own file
/// import flow; the two analytic sources cover a free-field stand and an
/// open-circuit probe).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HptfStandToEar {
    pub mode: abras_core::stand_to_ear::CaptureMode,
    pub canal_mm: f64,
    pub probe_depth_mm: f64,
    pub source: HptfStandToEarSource,
}

/// The analytic source-impedance choices [`HptfStandToEar`] persists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HptfStandToEarSource {
    /// Unflanged-pipe radiation impedance (a loudspeaker stand capture).
    #[default]
    FreeField,
    /// Open circuit (`Z_source = 0`, pressure division exactly 1).
    Ideal,
}

impl HptfStandToEarSource {
    /// Both values, in display order.
    pub const ALL: [Self; 2] = [Self::FreeField, Self::Ideal];

    /// The stable config spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FreeField => "free-field",
            Self::Ideal => "ideal",
        }
    }

    /// Parse [`Self::as_str`] plus the obvious alias.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "free-field" | "free_field" | "freefield" | "stand" => Some(Self::FreeField),
            "ideal" | "open" => Some(Self::Ideal),
            _ => None,
        }
    }
}

impl Default for HptfStandToEar {
    fn default() -> Self {
        Self {
            mode: abras_core::stand_to_ear::CaptureMode::Off,
            canal_mm: abras_core::scattering::DEFAULT_EAR_CANAL_MM,
            probe_depth_mm: 0.0,
            source: HptfStandToEarSource::default(),
        }
    }
}

impl HptfStandToEar {
    /// The validated core config this state names.
    pub fn cfg(self) -> Result<abras_core::stand_to_ear::StandToEarCfg, String> {
        let cfg = abras_core::stand_to_ear::StandToEarCfg {
            mode: self.mode,
            canal_mm: self.canal_mm,
            probe_depth_mm: self.probe_depth_mm,
            source: match self.source {
                HptfStandToEarSource::FreeField => abras_core::stand_to_ear::SourceModel::FreeField,
                HptfStandToEarSource::Ideal => abras_core::stand_to_ear::SourceModel::Ideal,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// The `hptf.stand_to_ear` JSON object this section writes.
    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "mode": self.mode.as_str(),
            "canal_mm": self.canal_mm,
            "probe_depth_mm": self.probe_depth_mm,
            "source": self.source.as_str(),
        })
    }

    /// Read one `hptf.stand_to_ear` object, absent keys keeping the defaults.
    ///
    /// Unknown mode/source words and out-of-range lengths are typed refusals
    /// naming the key; the core validator is the single range authority.
    fn apply_json(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), String> {
        if let Some(mode) = config_str(object, "mode", "hptf.stand_to_ear")? {
            self.mode = abras_core::stand_to_ear::CaptureMode::parse(mode).ok_or_else(|| {
                format!(
                    "config: unknown `hptf.stand_to_ear.mode` `{mode}`; expected off, \
                     blocked or in-ear"
                )
            })?;
        }
        if let Some(mm) = config_f64(object, "canal_mm", "hptf.stand_to_ear")? {
            self.canal_mm = mm;
        }
        if let Some(mm) = config_f64(object, "probe_depth_mm", "hptf.stand_to_ear")? {
            self.probe_depth_mm = mm;
        }
        if let Some(source) = config_str(object, "source", "hptf.stand_to_ear")? {
            self.source = HptfStandToEarSource::parse(source).ok_or_else(|| {
                format!(
                    "config: unknown `hptf.stand_to_ear.source` `{source}`; expected \
                     free-field or ideal"
                )
            })?;
        }
        self.cfg()
            .map_err(|e| format!("config: `hptf.stand_to_ear`: {e}"))?;
        Ok(())
    }
}

/// The `hptf.target_policy` selector: whether the Regime-2 bake fits the
/// operator's target knots unchanged (`flat`, the pre-H13 path) or adds the
/// ISO 226:2023 level-dependent equal-loudness compensation to them
/// (`iso226`). Resolved into
/// [`Regime2Config::target_policy`](abras_core::sofa::Regime2Config::target_policy)
/// by [`Settings::hptf_target_policy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HptfTargetPolicyCfg {
    /// No policy object: the exact pre-wiring bake.
    #[default]
    Flat,
    /// ISO 226 level compensation on the flat diffuse-field basis.
    Iso226,
}

impl HptfTargetPolicyCfg {
    /// Every selector value, in display order.
    pub const ALL: [Self; 2] = [Self::Flat, Self::Iso226];

    /// The stable config spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Iso226 => "iso226",
        }
    }

    /// The UI label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Flat => "flat (caller's knots unchanged)",
            Self::Iso226 => "iso226 (equal-loudness compensation)",
        }
    }

    /// Parse the config spelling; unknown words are refused by the caller.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "flat" => Some(Self::Flat),
            "iso226" => Some(Self::Iso226),
            _ => None,
        }
    }
}

/// Everything the user can set, in the order the panels show it.
#[derive(Clone, Debug)]
pub struct Settings {
    // ---- queue -------------------------------------------------------------
    /// Files and folders, in the order added.
    pub inputs: Vec<PathBuf>,
    pub use_out_dir: bool,
    pub out_dir: PathBuf,
    pub recursive: bool,
    /// Files rendered at once. DSP stays single-threaded inside each file.
    pub threads: usize,

    // ---- renderer ----------------------------------------------------------
    /// Product engine: Normal (non-personalized) or 3D (scan-based).
    pub engine: EngineMode,
    /// Runtime-tweakable Plus soundfield parameters & profile.
    pub plus: PlusCfg,
    /// 3D room selection (all 11 Tier-A presets plus anechoic).
    pub room: RoomChoice,
    /// Optional custom 3D room geometry JSON path (`--room-json`).
    pub use_room_json: bool,
    pub room_json: PathBuf,
    /// Optional 3D head/pinna `.obj` / `.ply` scan path (`--head-mesh`) for exact FMM-BEM HRTF.
    pub use_head_mesh: bool,
    pub head_mesh: PathBuf,
    /// Routing of the Atmos/order-7 object bus. The queue-level recipe uses
    /// this instead of forcing every object render anechoic.
    pub atmos_routing: AtmosRouting,

    // ---- measured SOFA head (3D only) --------------------------------------
    pub use_sofa: bool,
    pub sofa: PathBuf,
    /// Rescale the measured set's ITD to this effective head radius.
    pub use_sofa_itd_radius: bool,
    pub sofa_itd_radius_mm: f64,
    /// Override the source radius the dataset's ITD corresponds to.
    pub use_sofa_source_radius: bool,
    pub sofa_source_radius_mm: f64,
    pub masked_magls: bool,

    // ---- XTC (two loudspeakers) -------------------------------------------
    /// Transaural crosstalk cancellation, mirroring the CLI's `--xtc` /
    /// `--xtc-stereo` modes. Off by default; the panel is the only writer.
    pub xtc: XtcSettings,

    // ---- head & ears measurements (HUTUBS match) ---------------------------
    pub use_head_circ: bool,
    pub head_circ_cm: f64,
    pub use_head_width: bool,
    pub head_width_cm: f64,
    pub use_head_height: bool,
    pub head_height_cm: f64,
    pub use_head_depth: bool,
    pub head_depth_cm: f64,
    /// HUTUBS `AntrhopometricMeasures.csv` path; also settable via `ABRAS_HUTUBS_CSV`.
    pub hutubs_csv: PathBuf,

    // ---- profile / bake ----------------------------------------------------
    /// Directory baked profiles are written to and read from.
    pub profile_dir: PathBuf,
    /// Name of the profile the Bake section writes.
    pub profile_name: String,
    /// Whether Bake also exports the HUTUBS-matched subject's ITD-customized SOFA.
    pub bake_export_sofa: bool,
    /// Last arbitrary-path sidecar chosen in the Profiles tab's load/save row
    /// (roadmap row 4): an `abras-profile/2` file anywhere on disk, not only
    /// `profile_dir`. Persisted under `profile.sidecar_path` so a config
    /// reload repopulates the row; empty means nothing chosen yet. A relative
    /// value resolves against the config's own directory on load, the same
    /// rule every other persisted path follows.
    pub profile_sidecar_path: String,

    // ---- HP TF (headphone transfer function) -------------------------------
    /// `hptf.processing`: the ensemble selectors the HP TF tab shows and the
    /// bake action consumes.
    pub hptf_processing: HptfProcessing,
    /// `hptf.target_curve`: operator-supplied diffuse-field knots file. Empty
    /// means absent or `null`: the bake refuses naming the key; no curve is
    /// ever fabricated.
    pub hptf_target_curve: PathBuf,
    /// `hptf.target_selection`: the HP TF picker's token, independent of
    /// [`Self::hptf_target_curve`]. [`HPTF_DEFAULT_TARGET_SELECTION`]
    /// (`kb5000_7`) reads the operator baseline file; any other key is a
    /// bundled `autoeq:*` catalogue curve drawn from the binary, which leaves
    /// the operator path untouched. A missing or unknown selection loads as
    /// the default rather than refusing the config.
    pub hptf_target_selection: String,
    /// `hptf.target_policy`: `flat` (default) fits the target knots unchanged
    /// and keeps the bake bit-identical to the pre-H13 path; `iso226` adds the
    /// ISO 226:2023 level-dependent compensation between
    /// `hptf.iso226_playback_phon` and `hptf.iso226_reference_phon`.
    pub hptf_target_policy: HptfTargetPolicyCfg,
    /// `hptf.iso226_playback_phon`: playback loudness level (phon at 1 kHz)
    /// for the `iso226` policy. Ignored under `flat`.
    pub hptf_iso226_playback_phon: f64,
    /// `hptf.iso226_reference_phon`: reference (mastering) loudness level for
    /// the `iso226` policy. Ignored under `flat`.
    pub hptf_iso226_reference_phon: f64,
    /// `hptf.canal_gain_db`: the ear-canal preference the tuner can persist.
    /// `None` (`null`) skips the peaking stage and keeps the bake bit-identical.
    pub hptf_canal_gain_db: Option<f64>,
    /// `hptf.stand_to_ear`: capture reference of the measured set the bake
    /// reads. `off` (default) skips the conversion exactly and keeps the bake
    /// bit-identical; `blocked`/`in-ear` convert to the eardrum reference with
    /// the Webster canal and the Møller pressure division before the fit.
    pub hptf_stand_to_ear: HptfStandToEar,
    /// `hptf.last_bake`: the sidecar of the last successful bake. The HP TF
    /// tab's provenance row reads only this key; empty means no row.
    pub hptf_last_bake: PathBuf,
    /// `hptf.dataset_dir`: the downloaded HUTUBS measured subset directory the
    /// measured-subject section resolves through `HutubsSubset`. Empty means
    /// absent or `null`: the loader refuses naming this key and no directory
    /// is defaulted.
    pub hptf_dataset_dir: PathBuf,
    /// `hptf.chosen_subject`: a subject id from the subset (the `ppN` file
    /// prefix and the SOFA `ListenerShortName`). Empty means no subject is
    /// chosen: the loader refuses naming this key, and an id the dataset does
    /// not contain is likewise a typed refusal naming this key, never a
    /// substitute.
    pub hptf_chosen_subject: String,

    // ---- ear graft (3D only) ----------------------------------------------
    /// Use the paired per-ear burst graft instead of the single-capture scan.
    pub use_ear_graft: bool,
    pub ear_left_burst: PathBuf,
    pub ear_right_burst: PathBuf,
    /// Per-ear landmark seed JSON: `{"ear":"left","landmarks_uv":[[u,v] x 11]}`.
    pub ear_left_landmarks: PathBuf,
    pub ear_right_landmarks: PathBuf,
    /// Detect the 11 frame-0 pinna landmark UVs from each ear's burst instead
    /// of reading the manual seed JSONs (`abras-scan --auto-landmarks`). The
    /// CLI refuses the seed flags beside it; a frame with no confident pinna
    /// is still a hard error, so a failed detection falls back to the seeds.
    pub ear_auto_landmarks: bool,
    /// HUTUBS skull dimensions in millimetres (the CLI's own unit at this boundary).
    pub ear_head_width_mm: f64,
    pub ear_head_height_mm: f64,
    pub ear_head_depth_mm: f64,
    /// Graft grid resolution; the CLI raises it to its 64^3 pinna minimum.
    pub ear_grid_res: usize,

    // ---- scan lane (top-level tab; both engines) ---------------------------
    /// DNG input paths, one per line.
    pub scan_dng_text: String,
    pub scan_ref_opcodes: PathBuf,
    pub scan_burst: PathBuf,
    pub scan_anchor: ScanAnchor,
    pub scan_anchor_mm: f64,
    pub scan_card_corners: String,
    pub scan_match_hutubs: bool,
    pub scan_sofa_out: PathBuf,
    /// Directory for the top `scan_top_k` ranked HUTUBS subjects' ITD-customized
    /// AES69 SOFAs (`abras-scan --sofa-out-dir`), the Live Test's A/B set.
    /// Empty = no ranked export; `--sofa-out` still writes the top-1 match.
    pub scan_sofa_out_dir: PathBuf,
    /// How many ranked HUTUBS listeners `scan_sofa_out_dir` exports
    /// (`--top-k`, 1..=96, CLI default 6).
    pub scan_top_k: usize,
    pub scan_max_edge_mm: f64,
    pub scan_remesh_max_faces: usize,
    pub scan_grid_res: usize,
    pub scan_out: PathBuf,
    pub scan_cuda: bool,
    pub scan_cuda_precision: CudaTensorPrecision,
    /// Ambient atmosphere of the scan room. The four `--room-*`/`--co2-ppm`
    /// flags reach `abras-scan` only when a value differs from the core
    /// default, so an untouched scan emits no atmosphere arguments and the CLI
    /// default (the core default) is unchanged bit for bit.
    pub scan_atmosphere: AtmosphereCfg,

    // ---- output ------------------------------------------------------------
    pub format: Format,
    /// FLAC compression level, 0..=12 on ffmpeg's encoder scale. Lossless at every
    /// level; the reference `flac` CLI's `-0..-8` presets are a different scale.
    pub flac_level: u32,
    pub depth: BitDepth,
    /// Output quantization dither (applied when reducing bit depth to the output container).
    pub dither: Dither,
    pub copy_metadata: bool,
    pub overwrite: bool,
    pub sha256: bool,

    // ---- true peak ---------------------------------------------------------
    /// Over-sampling ratio every file's true peak is measured at. Affects the reported
    /// number only, never a byte of output.
    pub tp_ratio: Ratio,
    /// Hold the delivered file under a true-peak ceiling. The last stage before the
    /// encoder, so this is the real ceiling on the file. On by default: a file that leaves
    /// here over 0 dBTP is a file that clips somewhere downstream, and the limiter is what
    /// makes the reported ceiling true.
    pub limiter: bool,
    /// One number doing two jobs: the file is trimmed by this much and capped here. The
    /// cheap way to hold a level, because a constant gain does the work on every sample and
    /// the limiter only ever sees the peaks that survive the trim. `None` leaves the gain
    /// and the ceiling to their own fields.
    pub setpoint_db: Option<f64>,
    /// Gain staging on its own, dB, applied before the limiter.
    pub gain_db: f64,
    /// How fast the slow stage's reduction arrives, ms.
    pub attack_ms: f64,
    /// How fast the slow stage lets go, ms.
    pub release_ms: f64,
    /// Channel linking of the transient stage, percent.
    pub link_transient_pct: f64,
    /// Channel linking of the slow stage, percent. Lower than the transient one by
    /// default: a slow shared gain move is what pulls a stereo image about.
    pub link_release_pct: f64,
    /// Ceiling in dBTP.
    pub ceiling_db: f64,
    /// Lookahead the limiter may ask for, ms; the effective value is reported per file
    /// because a deep filter cannot honour a shallow request.
    pub lookahead_ms: f64,
    /// Ratio the limiter's own detector runs at. `None` = the default ratio (X8),
    /// which enforces a sample-peak floor to guarantee brickwall ceiling protection.
    pub limit_ratio: Option<Ratio>,
    /// Limiter character: `Transparent` (default bit-exact linear ramp) vs `Punchy`
    /// (Luff (2022) C^1 2-stage boxcar lookahead + log-domain slow stage + ADAA2 soft clipper).
    pub limit_style: LimiterStyle,
    /// Pre-limiter Residual ADAA2 C^2 soft-clipper drive in dB (`0.0..=6.0`, active in `Punchy`).
    pub limit_clip_db: f64,
    /// Strip DC before the trim and the limiter, with a 5 Hz first-order blocker.
    ///
    /// Off by default, which is the bit-exact path: the downmixer port is the linear
    /// reference and has no DC term of its own, so leaving the blocker off changes
    /// nothing for a source that carries no offset. What this is for is DC that came in
    /// with the source — every render reports `dc_offset`, so the decision is made from
    /// the file's own number rather than from a guess. It belongs beside the limiter
    /// rather than inside it because it earns its keep with the limiter off too: an
    /// offset ships in the file either way.
    pub dc_block: bool,
    /// Non-intrusive Klippel + King–Agerkvist electro-mechanical-thermal transducer assessment.
    pub transducer: TransducerProfile,
    /// Operator calibration of the real driver (voice-coil resistance,
    /// sensitivity, listening level) for the excursion monitor. Persisted in
    /// `abras-config/1` under `true_peak.transducer_calibration`; a missing
    /// section loads [`TransducerCalibration::default`] (32 Ω, 97 dB/mW,
    /// 0 dBFS = 94 dB SPL) exactly like a config written before it existed.
    pub transducer_calibration: TransducerCalibration,

    // ---- mastering & spatial suite (all opt-in, default off) ---------------
    /// 2.0 → 7.1 Primary-Ambient Extraction upmixer (He PCA+ASE + APES + Kraft-Zölzer decorrelators).
    pub upmix: UpmixCfg,
    /// Shared-STN Zero-IMD Psychoacoustic Virtual Bass + Micro-Detail & Presence Enhancer.
    pub enhance: EnhanceCfg,
    /// Moore 2016 / ISO 532-2 Auditory-Model Perceptual Unmasking Dynamic EQ (minimum-phase FIR).
    pub unmask: UnmaskCfg,
    /// RBass-class time-domain Virtual Bass Enhancement in the mastering tail
    /// (zero latency: LR4 crossover, level-invariant harmonics, soft-knee dynamics).
    pub vbe: VbeCfg,
    /// Multi-scale Retinex micro-detail enhancer, last in the mastering
    /// coloration chain (one sample of latency when engaged, off is exact).
    pub retinex: RetinexCfg,

    // ---- resample ----------------------------------------------------------
    pub resample: bool,
    pub rate: u32,
    pub resample_depth: BitDepth,
    pub use_resample_depth: bool,
    /// soxr quality in bits, 15..=33.
    pub precision: f64,
    /// Dither applied inside the input resampler (when resampling / quantizing on input).
    pub resample_dither: Dither,
    pub cheby: bool,

    // ---- IR calibration ----------------------------------------------------
    pub ir: bool,
    pub ir_file: PathBuf,
    pub ir_norm: f64,
    pub ir_gtype: Option<Gtype>,
    pub ir_wet: f64,
    pub ir_dry: f64,
    pub use_ir_dry: bool,
    pub ir_minp: u32,
    pub ir_maxp: u32,
    /// `afir`'s `length`: a fraction of the IR, not a duration. `0` means "the whole IR",
    /// which is what the option already defaults to, so it is sent as absent.
    pub ir_length: f64,

    // ---- advanced ----------------------------------------------------------
    /// `None` = trust the decoder's channel order.
    pub order: Option<Vec<Slot>>,
    /// Text box the order is edited in (`FL,FR,FC,LFE,BL,BR,SL,SR`).
    pub order_text: String,
    pub block: u32,
    pub queue_blocks: u32,
    pub stream: u32,

    // ---- meters -------------------------------------------------------------
    /// PPM ballistic of the level meters (`PpmFollower::with_options`).
    pub meter_ppm_type: PpmType,
    /// Peak-hold window: 1.5 s or infinite.
    pub meter_hold: MeterHold,
    /// dB display window (bar floor and top).
    pub meter_scale: MeterScale,
}

/// How the crosstalk canceller is driven: the GUI's mirror of `--xtc` and
/// `--xtc-stereo`.
///
/// The CLI refuses `--xtc-span-deg`/`--xtc-dist-m`/`--xtc-reg-beta`/
/// `--xtc-bass-hz` without one of these modes, so the panel never emits knobs
/// while this is [`XtcMode::Off`]; the fields keep their last values so
/// re-enabling restores the setup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum XtcMode {
    /// No canceller: the stereo render is left alone.
    #[default]
    Off,
    /// `--xtc`: the binaural render (Plus or 3D head/room) is the canceller's
    /// input; two desk speakers reproduce the binaural image.
    Binaural,
    /// `--xtc-stereo`: the input's two channels go straight into the canceller,
    /// with no binaural renderer at all.
    Stereo,
}

impl XtcMode {
    pub const ALL: [XtcMode; 3] = [Self::Off, Self::Binaural, Self::Stereo];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Binaural => "Binaural render (--xtc)",
            Self::Stereo => "Plain stereo (--xtc-stereo)",
        }
    }

    /// Stable token for `abras-config/1` and `abras-profile/2`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Binaural => "binaural",
            Self::Stereo => "stereo",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        // Exact-match, exactly like the core loader's `BundleXtcMode::parse`
        // (`abras-core/src/profile_bundle.rs`): no trimming, no case folding.
        // Anything looser here would let a bundle load in the GUI and fail in
        // `abras --profile-load` (G2).
        // SABOTAGE (env-gated, test-only): restore the old lenient spellings so
        // the core-parity test reds.
        let text = if xtc_gui_case_fold_sabotage() {
            std::borrow::Cow::Owned(text.trim().to_ascii_lowercase())
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        match text.as_ref() {
            "off" | "none" => Some(Self::Off),
            "binaural" | "xtc" => Some(Self::Binaural),
            "stereo" | "xtc-stereo" | "xtc_stereo" => Some(Self::Stereo),
            _ => None,
        }
    }

    /// The CLI flag this mode selects; `None` for [`XtcMode::Off`].
    pub fn flag(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Binaural => Some("--xtc"),
            Self::Stereo => Some("--xtc-stereo"),
        }
    }
}

/// Where the canceller's four FIRs get their head-related responses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum XtcHrirSource {
    /// Closed-form rigid-sphere model (`XtcProcessor::from_sphere`): works
    /// everywhere, no data file, and the CLI's default.
    #[default]
    Sphere,
    /// Nearest measured HRIRs from the session's SOFA set (`--sofa`).
    Measured,
}

impl XtcHrirSource {
    pub const ALL: [XtcHrirSource; 2] = [Self::Sphere, Self::Measured];

    pub fn label(self) -> &'static str {
        match self {
            Self::Sphere => "Sphere model (no data file)",
            Self::Measured => "Measured set (session SOFA)",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sphere => "sphere",
            Self::Measured => "measured",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        // Exact-match, like the core loader's `BundleXtcHrir::parse`: no
        // trimming, no case folding (G2).
        // SABOTAGE (env-gated, test-only): restore the old lenient spellings so
        // the core-parity test reds.
        let text = if xtc_gui_case_fold_sabotage() {
            std::borrow::Cow::Owned(text.trim().to_ascii_lowercase())
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        match text.as_ref() {
            "sphere" | "model" => Some(Self::Sphere),
            "measured" | "sofa" => Some(Self::Measured),
            _ => None,
        }
    }
}

/// The XTC panel's settings, and the one place that turns them into the CLI's
/// `--xtc*` flags, the core's [`XtcConfig`], or the persistent JSON form.
///
/// Defaults mirror [`XtcConfig::default`] field for field: 20° half-span at
/// 0.9 m, Tikhonov `beta = 0.02`, and the 120 Hz LR4 bass bypass. Only the
/// mode differs — the GUI starts with the canceller off.
#[derive(Clone, Debug, PartialEq)]
pub struct XtcSettings {
    /// Which of the two CLI modes drives the stage.
    pub mode: XtcMode,
    /// Speaker half-span, degrees: speakers sit at `±span_deg` around straight
    /// ahead, so 20 is a 40° total stage.
    pub span_deg: f64,
    /// Distance from the head centre to each speaker, metres.
    pub dist_m: f64,
    /// Tikhonov regularization relative to the largest singular value.
    pub reg_beta: f64,
    /// Run the LR4 bass bypass at all. Off sends `--xtc-bass-hz 0`.
    pub bass_bypass: bool,
    /// Bass-bypass corner, Hz (the core's 120 Hz LR4 default).
    pub bass_hz: f64,
    /// Optimal spectral division (the SVD `σ_min` floor) in the design
    /// preview. See [`Self::sigma_floor`] for how the render path treats it.
    pub osd: bool,
    /// Head-related-filter source.
    pub hrir: XtcHrirSource,
}

impl Default for XtcSettings {
    fn default() -> Self {
        Self {
            mode: XtcMode::Off,
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_bypass: true,
            bass_hz: 120.0,
            osd: true,
            hrir: XtcHrirSource::Sphere,
        }
    }
}

impl XtcSettings {
    /// The `σ_min` floor the design preview uses for [`Self::osd`].
    ///
    /// The shipped render stage (`abras --xtc`) runs OSD unconditionally at the
    /// core default floor, 0.03: there is no `--xtc-osd` flag, and the panel
    /// says so. This value governs the preview report the panel computes with
    /// the same core [`XtcProcessor`] the render uses.
    pub fn sigma_floor(&self) -> f64 {
        if self.osd { 0.03 } else { 0.0 }
    }

    pub fn is_active(&self) -> bool {
        self.mode != XtcMode::Off
    }

    /// `bass_hz` as the CLI takes it: `0` disables the LR4 bypass.
    pub fn bass_hz_flag(&self) -> f64 {
        if self.bass_bypass { self.bass_hz } else { 0.0 }
    }

    /// The core configuration these settings describe, at a render rate.
    pub fn config(&self, sample_rate: u32) -> XtcConfig {
        XtcConfig {
            sample_rate: f64::from(sample_rate),
            span_deg: self.span_deg,
            dist_m: self.dist_m,
            reg_beta: self.reg_beta,
            sigma_floor: self.sigma_floor(),
            bass_hz: self.bass_hz_flag(),
            enabled: self.is_active(),
            ..XtcConfig::default()
        }
    }

    /// Modeling delay the designed filters insert, samples.
    pub fn latency_samples(&self, sample_rate: u32) -> usize {
        self.config(sample_rate)
            .effective_modeling_delay_samples(Pose::ZERO)
    }

    /// The same delay in milliseconds at the given rate.
    pub fn latency_ms(&self, sample_rate: u32) -> f64 {
        if sample_rate == 0 {
            return 0.0;
        }
        self.latency_samples(sample_rate) as f64 * 1000.0 / f64::from(sample_rate)
    }

    /// The SOFA set [`XtcHrirSource::Measured`] would read.
    ///
    /// 3D sessions carry it in `head.sofa` ([`Settings::sofa_path`]); Normal
    /// sessions carry it on the Plus config, which `profile_json` deliberately
    /// normalizes away, so the render argv passes `--sofa` explicitly there.
    #[must_use]
    pub fn measured_sofa(&self, settings: &Settings) -> Option<PathBuf> {
        if settings.engine.uses_personalization() {
            settings.sofa_path()
        } else {
            settings
                .plus
                .sofa
                .clone()
                .filter(|path| !path.as_os_str().is_empty())
        }
    }

    /// Problems that must block a render. These mirror the CLI's own refusals
    /// so the run never starts only to be refused by the child.
    pub fn problems(&self, settings: &Settings) -> Vec<String> {
        let mut p = Vec::new();
        if !self.is_active() {
            return p;
        }
        if !(self.span_deg.is_finite() && (1.0..=60.0).contains(&self.span_deg)) {
            p.push("XTC speaker half-span must be in 1..=60 degrees.".to_string());
        }
        if !(self.dist_m.is_finite() && (0.2..=4.0).contains(&self.dist_m)) {
            p.push("XTC speaker distance must be in 0.2..=4.0 m.".to_string());
        }
        if !(self.reg_beta.is_finite() && (0.0..=10.0).contains(&self.reg_beta)) {
            p.push("XTC regularization must be in 0..=10.".to_string());
        }
        if !(settings.rate >= 8_000 && settings.rate <= 384_000) {
            p.push(format!(
                "XTC needs a sample rate in 8000..=384000 Hz; the session rate is {}.",
                settings.rate
            ));
        }
        if self.bass_bypass {
            let ceiling = f64::from(settings.rate) * 0.45;
            if !(self.bass_hz.is_finite() && (0.0..=ceiling).contains(&self.bass_hz)) {
                p.push(format!(
                    "XTC bass-bypass crossover must be in 0..={ceiling:.0} Hz at {} Hz.",
                    settings.rate
                ));
            }
        }
        if settings.engine.uses_personalization()
            && settings.sofa_path().is_none()
            && !(settings.use_head_mesh && !settings.head_mesh.as_os_str().is_empty())
        {
            p.push(
                "XTC renders through the `abras` CLI, and a 3D profile must carry a loadable \
                 head: select a measured SOFA or a BEM head mesh."
                    .to_string(),
            );
        }
        if self.hrir == XtcHrirSource::Measured && self.measured_sofa(settings).is_none() {
            p.push(
                "XTC HRIR source is the measured set, but no measured SOFA is selected."
                    .to_string(),
            );
        }
        if self.mode == XtcMode::Stereo {
            if settings.upmix.enable {
                p.push(
                    "Plain-stereo XTC (--xtc-stereo) processes the two input channels; the \
                     upmixer builds a 7.1 bed and is available only on the binaural --xtc path."
                        .to_string(),
                );
            }
            if settings.engine.uses_rooms()
                && (settings.room != RoomChoice::Anechoic || settings.use_room_json)
            {
                p.push(
                    "Plain-stereo XTC (--xtc-stereo) has no binaural room render; clear the \
                     room selection or use the binaural --xtc path."
                        .to_string(),
                );
            }
            if settings.use_head_mesh {
                p.push(
                    "Plain-stereo XTC (--xtc-stereo) cancels from a measured SOFA set or the \
                     sphere model; the BEM head mesh is available only on the binaural --xtc \
                     path."
                        .to_string(),
                );
            }
            if settings.engine.uses_personalization() && settings.masked_magls {
                p.push(
                    "Plain-stereo XTC (--xtc-stereo) never builds the MagLS room decoder, where \
                     the masked-MagLS paper mask applies. Untick it or use the binaural path."
                        .to_string(),
                );
            }
        }
        p
    }

    /// The CLI flags these settings select, in a fixed order: the mode flag,
    /// then the four knobs the CLI refuses without one. Empty when Off.
    pub fn cli_flags(&self) -> Vec<String> {
        let Some(mode) = self.mode.flag() else {
            return Vec::new();
        };
        // SABOTAGE (env-gated, test-only): drop the mode flag, so the argv test
        // (`xtc_argv_carries_the_mode_and_every_knob`) reds. The knobs would
        // then be refused by the CLI's own knob-without-mode check.
        if profile_sabotage("ABRAS_SABOTAGE_XTC_GUI") {
            return Vec::new();
        }
        vec![
            mode.to_string(),
            "--xtc-span-deg".to_string(),
            format!("{}", self.span_deg),
            "--xtc-dist-m".to_string(),
            format!("{}", self.dist_m),
            "--xtc-reg-beta".to_string(),
            format!("{}", self.reg_beta),
            "--xtc-bass-hz".to_string(),
            format!("{}", self.bass_hz_flag()),
        ]
    }

    /// The persistent form: one object in `abras-config/1` (`xtc`) and in the
    /// profile's `engine.xtc` when the mode is not Off.
    pub fn to_json(&self) -> serde_json::Value {
        // SABOTAGE (env-gated, test-only): write the default span over the live
        // one, so the round-trip test reds.
        let span = if profile_sabotage("ABRAS_SABOTAGE_XTC_GUI_ROUNDTRIP") {
            20.0
        } else {
            self.span_deg
        };
        serde_json::json!({
            "mode": self.mode.as_str(),
            "span_deg": span,
            "dist_m": self.dist_m,
            "reg_beta": self.reg_beta,
            "bass_bypass": self.bass_bypass,
            "bass_hz": self.bass_hz,
            "osd": self.osd,
            "hrir": self.hrir.as_str(),
        })
    }

    /// Parse [`Self::to_json`]'s form. `at` names the document (`config` or
    /// `profile`) and `key` the object's path, so a refusal quotes the exact
    /// JSON pointer the way every other loader in this file does.
    pub fn from_json(value: &serde_json::Value, at: &str, key: &str) -> Result<Self, String> {
        let map = value
            .as_object()
            .ok_or_else(|| format!("{at}: `{key}` must be an object"))?;
        let mut s = Self::default();
        if let Some(mode) = map.get("mode") {
            let raw = mode
                .as_str()
                .ok_or_else(|| format!("{at}: `{key}.mode` must be a string"))?;
            s.mode = XtcMode::parse(raw).ok_or_else(|| {
                format!(
                    "{at}: unknown `{key}.mode` `{raw}`; expected `off`, `binaural` or `stereo`"
                )
            })?;
        }
        for (name, slot, lo, hi) in [
            ("span_deg", &mut s.span_deg, 1.0, 60.0),
            ("dist_m", &mut s.dist_m, 0.2, 4.0),
            ("reg_beta", &mut s.reg_beta, 0.0, 10.0),
            ("bass_hz", &mut s.bass_hz, 0.0, 24_000.0),
        ] {
            if let Some(value) = map.get(name) {
                let v = value
                    .as_f64()
                    .ok_or_else(|| format!("{at}: `{key}.{name}` must be a number"))?;
                if !(v.is_finite() && (lo..=hi).contains(&v)) {
                    return Err(format!("{at}: `{key}.{name}` {v} is outside {lo}..={hi}"));
                }
                *slot = v;
            }
        }
        for (name, slot) in [("bass_bypass", &mut s.bass_bypass), ("osd", &mut s.osd)] {
            if let Some(value) = map.get(name) {
                *slot = value
                    .as_bool()
                    .ok_or_else(|| format!("{at}: `{key}.{name}` must be a boolean"))?;
            }
        }
        if let Some(hrir) = map.get("hrir") {
            let raw = hrir
                .as_str()
                .ok_or_else(|| format!("{at}: `{key}.hrir` must be a string"))?;
            s.hrir = XtcHrirSource::parse(raw).ok_or_else(|| {
                format!("{at}: unknown `{key}.hrir` `{raw}`; expected `sphere` or `measured`")
            })?;
        }
        Ok(s)
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            inputs: Vec::new(),
            use_out_dir: false,
            out_dir: PathBuf::from("."),
            // A music library is a tree; the exception is rarer than the rule.
            recursive: true,
            threads: abras_core::batch::default_workers(),
            engine: EngineMode::Plus,
            plus: PlusCfg::default(),
            room: RoomChoice::Anechoic,
            use_room_json: false,
            room_json: PathBuf::new(),
            use_head_mesh: false,
            head_mesh: PathBuf::new(),
            atmos_routing: AtmosRouting::default(),
            use_sofa: false,
            sofa: PathBuf::new(),
            use_sofa_itd_radius: false,
            sofa_itd_radius_mm: 87.5,
            use_sofa_source_radius: false,
            sofa_source_radius_mm: 87.5,
            masked_magls: false,
            xtc: XtcSettings::default(),
            use_head_circ: false,
            head_circ_cm: 57.0,
            use_head_width: false,
            head_width_cm: 15.5,
            use_head_height: false,
            head_height_cm: 22.5,
            use_head_depth: false,
            head_depth_cm: 19.5,
            hutubs_csv: PathBuf::new(),
            profile_dir: default_profile_dir(),
            profile_name: String::new(),
            bake_export_sofa: true,
            profile_sidecar_path: String::new(),
            hptf_processing: HptfProcessing::default(),
            hptf_target_curve: PathBuf::new(),
            hptf_target_selection: HPTF_DEFAULT_TARGET_SELECTION.to_string(),
            hptf_target_policy: HptfTargetPolicyCfg::default(),
            hptf_iso226_playback_phon: 60.0,
            hptf_iso226_reference_phon: 83.0,
            hptf_canal_gain_db: None,
            hptf_stand_to_ear: HptfStandToEar::default(),
            hptf_last_bake: PathBuf::new(),
            hptf_dataset_dir: PathBuf::new(),
            hptf_chosen_subject: String::new(),
            use_ear_graft: false,
            ear_left_burst: PathBuf::new(),
            ear_right_burst: PathBuf::new(),
            ear_left_landmarks: PathBuf::new(),
            ear_right_landmarks: PathBuf::new(),
            ear_auto_landmarks: false,
            ear_head_width_mm: 168.0,
            ear_head_height_mm: 209.6,
            ear_head_depth_mm: 213.0,
            ear_grid_res: EAR_GRID_DEFAULT,
            scan_dng_text: String::new(),
            scan_ref_opcodes: PathBuf::new(),
            scan_burst: PathBuf::new(),
            scan_anchor: ScanAnchor::RussianCard,
            scan_anchor_mm: SCAN_ANCHOR_MM_DEFAULT,
            scan_card_corners: String::new(),
            scan_match_hutubs: false,
            scan_sofa_out: PathBuf::new(),
            scan_sofa_out_dir: PathBuf::new(),
            scan_top_k: SCAN_TOP_K_DEFAULT,
            scan_max_edge_mm: SCAN_MAX_EDGE_MM_DEFAULT,
            scan_remesh_max_faces: abras_core::bem::DEFAULT_MAX_REMESH_FACES,
            scan_grid_res: SCAN_GRID_RES_DEFAULT,
            scan_out: PathBuf::new(),
            scan_cuda: false,
            scan_cuda_precision: CudaTensorPrecision::Auto,
            scan_atmosphere: AtmosphereCfg::default(),
            format: Format::Flac,
            flac_level: 8,
            depth: BitDepth::S24,
            dither: Dither::None,
            copy_metadata: true,
            overwrite: false,
            sha256: false,
            // x4 is what BS.1770 measures at, so a reported dBTP is comparable with any
            // other tool's without the user knowing it.
            tp_ratio: Ratio::X4,
            // On: a file that leaves here above the ceiling is a file that clips somewhere
            // downstream, and the ceiling in the report would be a claim rather than a
            // fact. Turning it off is `--no-limit`'s job, or this checkbox's.
            limiter: true,
            setpoint_db: None,
            gain_db: 0.0,
            ceiling_db: abras_core::limiter::DEFAULT_CEILING_DB,
            lookahead_ms: abras_core::limiter::DEFAULT_LOOKAHEAD_MS,
            attack_ms: default_attack_ms(),
            release_ms: default_release_ms(),
            link_transient_pct: default_link_transient(),
            link_release_pct: default_link_release(),
            limit_ratio: None,
            limit_style: LimiterStyle::Transparent,
            limit_clip_db: 0.0,
            dc_block: false,
            transducer: TransducerProfile::None,
            transducer_calibration: TransducerCalibration::default(),
            upmix: UpmixCfg::default(),
            enhance: EnhanceCfg::default(),
            unmask: UnmaskCfg::default(),
            vbe: VbeCfg::default(),
            retinex: RetinexCfg::default(),
            resample: false,
            rate: 48000,
            resample_depth: BitDepth::S32,
            use_resample_depth: false,
            precision: 33.0,
            resample_dither: Dither::None,
            cheby: false,
            ir: false,
            ir_file: PathBuf::new(),
            // -1 = no automatic gain: a measured correction filter must keep the
            // level it was measured at.
            ir_norm: -1.0,
            ir_gtype: None,
            ir_wet: 1.0,
            ir_dry: 1.0,
            use_ir_dry: false,
            // The operator's perfect-quality partition pair, same as
            // `IrCfg::default()`: 512-sample head, 4096-sample tail.
            ir_minp: 512,
            ir_maxp: 4096,
            ir_length: 0.0,
            order: None,
            order_text: String::new(),
            // 4096 frames is ~85 ms at 48 kHz: large enough that ffmpeg's pipe
            // rarely sees a short read, small enough to stay responsive.
            block: 4096,
            queue_blocks: 16,
            stream: 0,
            meter_ppm_type: MeterOptions::DEFAULT.ppm_type,
            meter_hold: MeterOptions::DEFAULT.hold,
            meter_scale: MeterOptions::DEFAULT.scale,
        }
    }
}

/// Settings keep linking as percent because that is what the panel shows; core takes a
/// fraction. These are the boundary, so a default cannot be written twice in two units.
fn default_attack_ms() -> f64 {
    abras_core::limiter::DEFAULT_ATTACK_MS
}

fn default_release_ms() -> f64 {
    abras_core::limiter::DEFAULT_RELEASE_MS
}

fn default_link_transient() -> f64 {
    abras_core::limiter::DEFAULT_LINK_TRANSIENT * 100.0
}

fn default_link_release() -> f64 {
    abras_core::limiter::DEFAULT_LINK_RELEASE * 100.0
}

impl Settings {
    /// The three meter selectors resolved into the one value
    /// [`abras_core::meter::PpmFollower::with_options`] takes.
    #[must_use]
    pub fn meter_options(&self) -> MeterOptions {
        MeterOptions {
            ppm_type: self.meter_ppm_type,
            hold: self.meter_hold,
            scale: self.meter_scale,
        }
    }

    /// The ceiling both CLI and GUI share, so neither can offer a thread count
    /// the machine cannot run.
    pub fn max_threads() -> usize {
        util::max_threads()
    }

    pub fn threads(&self) -> usize {
        util::clamp_threads(self.threads)
    }

    pub fn out_format(&self) -> OutFormat {
        match self.format {
            Format::Flac => OutFormat::Flac {
                // ffmpeg's FLAC encoder counts 0..=12; 12 packs smallest.
                level: self.flac_level.min(12),
            },
            Format::Wav => OutFormat::Wav,
        }
    }

    /// Apply a one-click mastering preset to the true-peak / limiter controls.
    pub fn apply_mastering_preset(&mut self, preset: MasteringPreset) {
        self.lookahead_ms = abras_core::limiter::DEFAULT_LOOKAHEAD_MS;
        self.attack_ms = default_attack_ms();
        self.release_ms = default_release_ms();
        self.link_transient_pct = default_link_transient();
        self.link_release_pct = default_link_release();
        self.limit_ratio = None;
        self.limit_style = LimiterStyle::Transparent;
        self.limit_clip_db = 0.0;
        match preset {
            MasteringPreset::Transparent => {
                self.limiter = true;
                self.setpoint_db = None;
                self.gain_db = 0.0;
                self.ceiling_db = abras_core::limiter::DEFAULT_CEILING_DB;
                self.dc_block = false;
            }
            MasteringPreset::StreamingSafe => {
                self.limiter = true;
                self.setpoint_db = None;
                self.gain_db = 0.0;
                self.ceiling_db = -1.0;
                self.dc_block = true;
            }
            MasteringPreset::HeadroomSetpoint => {
                self.limiter = true;
                self.setpoint_db = Some(-3.0);
                self.gain_db = 0.0;
                self.ceiling_db = -3.0;
                self.dc_block = true;
            }
            MasteringPreset::BitExactOff => {
                self.limiter = false;
                self.setpoint_db = None;
                self.gain_db = 0.0;
                self.ceiling_db = abras_core::limiter::DEFAULT_CEILING_DB;
                self.dc_block = false;
            }
        }
    }

    /// Reset all rendering, output, limiter, resample, IR, and advanced settings to defaults
    /// while preserving the queued input paths and output folder choice.
    pub fn reset_preserving_queue(&mut self) {
        let inputs = std::mem::take(&mut self.inputs);
        let use_out_dir = self.use_out_dir;
        let out_dir = std::mem::take(&mut self.out_dir);
        let recursive = self.recursive;
        *self = Self::default();
        self.inputs = inputs;
        self.use_out_dir = use_out_dir;
        self.out_dir = out_dir;
        self.recursive = recursive;
    }

    /// Mirror of the CLI's translation. Keep the two in step.
    /// The side-chain ratio, with the limiter's own default behind it.
    ///
    /// One accessor rather than a fallback written at each call site: the panel built its
    /// `Cfg` twice, both times with `unwrap_or_default()`, and `Ratio::default` is the *meter's*
    /// x4. So the limiter ran a step shallower than `Cfg::default`, the CLI help and the
    /// README each said it did, and the prose under the controls printed the 0.62 dB guard
    /// that goes with 4x while the box offered 8x.
    #[must_use]
    pub fn limiter_ratio(&self) -> Ratio {
        self.limit_ratio
            .unwrap_or(abras_core::limiter::DEFAULT_RATIO)
    }

    /// The engine's renderer, as the pipeline sees it.
    #[must_use]
    pub fn renderer(&self) -> RendererMode {
        self.engine.renderer()
    }

    /// The measured SOFA path, only when the 3D engine has one selected.
    #[must_use]
    pub fn sofa_path(&self) -> Option<PathBuf> {
        (self.engine.uses_personalization() && self.use_sofa && !self.sofa.as_os_str().is_empty())
            .then(|| self.sofa.clone())
    }

    pub fn render_cfg(&self) -> RenderCfg {
        let ir = IrCfg {
            enable: self.ir,
            file: (!self.ir_file.as_os_str().is_empty()).then(|| self.ir_file.clone()),
            // `IrCfg::default()` is the only source of truth for these two; the
            // CLI does the same, so an edit here applies to both front ends.
            irnorm: Some(self.ir_norm),
            gtype: self.ir_gtype,
            wet: Some(self.ir_wet),
            dry: self.use_ir_dry.then_some(self.ir_dry),
            length: (self.ir_length > 0.0).then_some(self.ir_length),
            link: None,
            minp: self.ir_minp,
            maxp: self.ir_maxp,
        };
        // The mode gate is enforced here, not only in the panel: a hidden control
        // must not be able to leak a measured head or a room into a mode whose
        // contract says it does not exist. Measured heads are 3D-only; rooms are
        // papers-based, so both Normal and 3D carry them.
        let mut plus = self.plus.clone();
        if self.engine.uses_personalization() {
            plus.sofa = self.sofa_path();
            plus.sofa_itd_radius_m = self
                .use_sofa_itd_radius
                .then_some(self.sofa_itd_radius_mm / 1_000.0);
            plus.sofa_source_radius_m = self
                .use_sofa_source_radius
                .then_some(self.sofa_source_radius_mm / 1_000.0);
            plus.masked_magls = self.masked_magls && plus.sofa.is_some();
        } else {
            plus.sofa = None;
            plus.sofa_itd_radius_m = None;
            plus.sofa_source_radius_m = None;
            plus.masked_magls = false;
        }
        let (room_json, head_mesh) = if self.engine.uses_rooms() {
            plus.room_preset = self.room.legacy_preset();
            let room_json = if self.use_room_json && !self.room_json.as_os_str().is_empty() {
                Some(self.room_json.clone())
            } else {
                self.room.room_spec_preset().map(pipeline::preset_room_spec)
            };
            let head_mesh = (self.engine.uses_personalization()
                && self.use_head_mesh
                && !self.head_mesh.as_os_str().is_empty())
            .then(|| self.head_mesh.clone());
            (room_json, head_mesh)
        } else {
            plus.room_preset = RoomPreset::Anechoic;
            (None, None)
        };
        RenderCfg {
            renderer: self.renderer(),
            plus,
            room_json,
            head_mesh,
            // The live preview always feeds decoded channels. The Atmos object
            // export overrides this per batch in `batch_cfg_ambisonic_input`,
            // which hands the CLI's 64-channel HOA bus to the core decoder
            // exactly once.
            input_ambisonic: false,
            ambisonic_routing: self.atmos_routing.core(),
            // The operator's driver calibration feeds the excursion monitor;
            // `enabled = false` (the default) leaves every built-in profile
            // bit-identical.
            transducer_calibration: self.transducer_calibration,
            dc_block: self.dc_block,
            resample: abras_core::stages::ResampleCfg {
                enable: self.resample,
                rate: self.rate,
                depth: self.use_resample_depth.then_some(self.resample_depth),
                precision: self.precision,
                dither: self.resample_dither,
                cheby: self.cheby,
            },
            ir,
            out: abras_core::stages::OutCfg {
                format: self.out_format(),
                depth: self.depth,
                // Rate conversion happens before the downmix, never after.
                resample: None,
                precision: self.precision,
                dither: self.dither,
                copy_metadata: self.copy_metadata,
                overwrite: self.overwrite,
                filter_threads: None,
            },
            upmix: self.upmix.clone(),
            enhance: self.enhance,
            unmask: self.unmask.clone(),
            vbe: self.vbe,
            retinex: self.retinex,
            // Bed-only orders keep the exact legacy field (same slots, same JSON);
            // an above-horizon channel cannot be expressed there, so it switches
            // to the versioned 18-position path — the same split the CLI makes.
            order: self.order.as_ref().and_then(|o| {
                o.iter()
                    .map(|s| s.speaker().legacy_slot())
                    .collect::<Option<Vec<Slot>>>()
            }),
            order_v2: self.order.as_ref().and_then(|o| {
                if o.iter().any(|s| s.speaker().legacy_slot().is_none()) {
                    Some(abras_core::stages::OrderV2::new(
                        o.iter().map(|s| s.speaker()).collect(),
                    ))
                } else {
                    None
                }
            }),
            true_peak: self.tp_ratio,
            output_gain_db: if self.limiter {
                self.setpoint_db.unwrap_or(self.gain_db)
            } else {
                self.gain_db
            },
            limiter: abras_core::limiter::Cfg {
                enable: self.limiter,
                ceiling_db: self.setpoint_db.unwrap_or(self.ceiling_db),
                ratio: self.limiter_ratio(),
                lookahead_ms: self.lookahead_ms,
                attack_ms: self.attack_ms,
                release_ms: self.release_ms,
                link_transient: self.link_transient_pct / 100.0,
                link_release: self.link_release_pct / 100.0,
                style: self.limit_style,
                clip_drive_db: self.limit_clip_db,
            },
            block: self.block as usize,
            queue_blocks: self.queue_blocks as usize,
            stream: self.stream as usize,
            sha256: self.sha256,
            transducer: self.transducer,
        }
    }

    /// The batch as the settings describe it. `taps` is left empty: meters belong to
    /// the window, not to the render settings, so `App::start_run` fills this in and
    /// anything else driving the same settings renders blind.
    pub fn batch_cfg(&self) -> BatchCfg {
        BatchCfg {
            inputs: self.inputs.clone(),
            out_dir: self.use_out_dir.then(|| self.out_dir.clone()),
            recursive: self.recursive,
            workers: self.threads(),
            render: self.render_cfg(),
            taps: Default::default(),
        }
    }

    /// The batch config for a pre-HRTF order-7 bus (`--bridge-mode hoa7-bus`).
    ///
    /// The core's `input_ambisonic` path decodes the 64-channel bus exactly
    /// once with the configured head (`plus.sofa` wins over `head_mesh`, the
    /// same precedence `render_cfg` already establishes). The routing selects
    /// the decode target: `Auto` keeps the selected room (a room selects the
    /// bit-exact 7.1.4/9.1.6 bed decode + Plus renderer), `BedAuto` always
    /// builds that bed, and `Hoa7` is the anechoic binaural decode, where the
    /// room is cleared because the core refuses it.
    /// [`Self::ambisonic_input_conflicts`] names every setting the caller must
    /// clear before this config is usable.
    pub fn batch_cfg_ambisonic_input(&self) -> BatchCfg {
        let mut cfg = self.batch_cfg();
        // SABOTAGE (env-gated, test-only): leave `input_ambisonic` false, so
        // the object-bus end-to-end test renders the 64-channel WAV through
        // the speaker-bed path (and its plan is not the ambisonic one).
        cfg.render.input_ambisonic =
            !crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_NOT_AMBISONIC");
        // SABOTAGE (env-gated, test-only): restore the old forced-anechoic
        // recipe for every routing, so the routing/room test reds.
        let force_anechoic = self.atmos_routing == AtmosRouting::Hoa7
            || crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_FORCE_ANECHOIC");
        cfg.render.ambisonic_routing = self.atmos_routing.core();
        if force_anechoic {
            cfg.render.room_json = None;
            cfg.render.plus.room_preset = RoomPreset::Anechoic;
        }
        cfg
    }

    /// Settings the core's `input_ambisonic` path refuses, one typed line each.
    ///
    /// Empty means the object-bus batch can run. The list mirrors
    /// `pipeline::plan_ambisonic_file` exactly: the resampler, an input IR, the
    /// PAE upmixer and a speaker order have no meaning on a pre-HRTF bus in
    /// either routing. A room is a conflict only on the anechoic `Hoa7`
    /// routing; the bed routing needs a `7.1.4`/`9.1.6` upmix layout.
    #[must_use]
    pub fn ambisonic_input_conflicts(&self) -> Vec<String> {
        // SABOTAGE (env-gated, test-only): report no conflicts, so the
        // preflight test must fail.
        if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_SKIP_CONFLICTS") {
            return Vec::new();
        }
        let render = self.render_cfg();
        let mut conflicts = Vec::new();
        if render.resample.enable {
            conflicts.push(
                "the order-7 bus is decoded at its own rate: disable the input resampler for \
                 the object render"
                    .to_string(),
            );
        }
        if render.ir.enable {
            conflicts.push(
                "an input IR would color the pre-HRTF bus before its single decode: disable \
                 the IR for the object render"
                    .to_string(),
            );
        }
        if render.upmix.enable {
            conflicts.push(
                "the input already is the order-7 ACN/N3D bus: disable the 2.0 -> bed PAE \
                 upmixer for the object render"
                    .to_string(),
            );
        }
        if render.order.is_some() || render.order_v2.is_some() {
            conflicts.push(
                "the bus has no speaker bed to order: clear the channel order for the object \
                 render"
                    .to_string(),
            );
        }
        let room_selected =
            render.room_json.is_some() || render.plus.room_preset != RoomPreset::Anechoic;
        match self.atmos_routing {
            AtmosRouting::Hoa7 if room_selected => conflicts.push(
                "the HOA7 binaural routing decodes straight to L/R and never builds the Normal \
                 room renderer: set the room to anechoic, or choose the bed routing"
                    .to_string(),
            ),
            // A room on `Auto`, or any `BedAuto` render, needs the bed decoder
            // to have a bed to decode into.
            AtmosRouting::Auto | AtmosRouting::BedAuto
                if render.upmix.layout == UpmixLayout::Hoa7
                    && (room_selected || self.atmos_routing == AtmosRouting::BedAuto) =>
            {
                conflicts.push(
                    "the bed routing needs a speaker bed to render into: choose the 7.1.4 or \
                     9.1.6 upmix layout"
                        .to_string(),
                );
            }
            _ => {}
        }
        conflicts
    }

    /// The same render with the mastering chain switched out, for the A/B control.
    ///
    /// What "bypass" means here, exactly: no limiter, no output trim, no DC block,
    /// no upmix, no enhancement, no unmask EQ, and no transducer model. What it
    /// deliberately leaves alone is everything that decides whether the two files
    /// are comparable at all — the renderer and its geometry (room, head mesh), the
    /// rate conversion, the user's IR, the output format and the channel order.
    ///
    /// The core has no decode-level dry path: `pipeline::render_file` always runs
    /// the renderer, so this is a mastering bypass on top of the same spatial
    /// render, not an unprocessed copy of the source. `ab.rs` states that in the
    /// window instead of letting the label imply otherwise.
    #[must_use]
    pub fn ab_bypass_cfg(&self) -> RenderCfg {
        let mut c = self.render_cfg();
        c.limiter = abras_core::limiter::Cfg {
            enable: false,
            ..c.limiter
        };
        c.output_gain_db = 0.0;
        c.dc_block = false;
        c.upmix.enable = false;
        c.enhance = EnhanceCfg::default();
        c.unmask.enable = false;
        c.vbe.enable = false;
        c.retinex.enable = false;
        c.transducer = TransducerProfile::None;
        c
    }

    /// The selected room's published metadata, as the profile sidecar records it.
    ///
    /// Every number here comes from the same [`RoomGeometry::from_shoebox_preset`]
    /// the pipeline builds, so a baked profile cannot disagree with the render
    /// about the room it names.
    #[must_use]
    pub fn room_metadata(&self) -> Option<serde_json::Value> {
        let preset = self.room.shoebox()?;
        let geom = RoomGeometry::from_shoebox_preset(preset);
        let (volume, rt60, model, g, c80, bass, iacc, itdg, source) = match &geom.targets {
            Some(t) => (
                t.acoustic_volume_m3,
                Some(t.mid_rt60_s),
                match t.model {
                    abras_core::room::Rt60Model::MidBandOnly => {
                        "mid-band only (FDTD owns the bass)"
                    }
                    abras_core::room::Rt60Model::EyringDesign => {
                        "Eyring per-band design curve (TVr predictors for EDT/G/C80)"
                    }
                },
                t.strength_g_db,
                t.clarity_c80_db,
                t.bass_lf,
                t.one_minus_iacc,
                t.itdg_ms,
                t.source.clone(),
            ),
            None => (
                None,
                Some(geom.target_rt60_s),
                "mid-band only (FDTD owns the bass)",
                None,
                None,
                None,
                None,
                None,
                String::new(),
            ),
        };
        Some(serde_json::json!({
            "preset": preset.as_str(),
            "name": geom.name,
            "dims_m": geom.dims_m,
            "volume_m3": volume,
            "mid_rt60_s": rt60,
            "model": model,
            "strength_g_db": g,
            "clarity_c80_db": c80,
            "bass_lf": bass,
            "one_minus_iacc": iacc,
            "itdg_ms": itdg,
            "quality": self.plus.room_quality.as_str(),
            "source": source,
        }))
    }

    /// The `abras-profile/2` sidecar a Bake writes.
    ///
    /// `name` is the display name; `hutubs` is the matched subject and distance;
    /// `sofa_asset` is the SOFA the bake actually wrote or copied (its path and
    /// hash become `head.sofa`); `room_brir` is the synthesized room IR the easy
    /// install ships (its path and hash become `bake.assets.brir`). Every loaded
    /// asset is hashed, so a load can prove the bytes are the ones the profile
    /// was baked from.
    ///
    /// The writer refuses what the frozen schema cannot express: a 3D profile with
    /// no loadable head, an ambiguous head (SOFA and mesh), or a room asset that
    /// does not exist.
    pub fn profile_json(
        &self,
        name: &str,
        hutubs: Option<(u32, f64)>,
        sofa_asset: Option<&Path>,
        room_brir: Option<&Path>,
    ) -> Result<serde_json::Value, String> {
        let mut engine = serde_json::Map::new();
        engine.insert("mode".into(), serde_json::json!(self.engine.as_str()));
        engine.insert(
            "plus_cfg".into(),
            serde_json::to_value(self.normalized_plus_cfg())
                .map_err(|e| format!("cannot serialise engine.plus_cfg: {e}"))?,
        );
        // `sample_rate_hz` means "resample the render to this rate" (the CLI's
        // logical `-r`): present iff the input-resample toggle is on, absent
        // means native. Writing the target rate unconditionally would change
        // the CLI's behaviour for a profile whose GUI had resampling off.
        if self.resample || profile_sabotage("ABRAS_SABOTAGE_PROFILE_RATE_ALWAYS") {
            engine.insert("sample_rate_hz".into(), serde_json::json!(self.rate));
        }
        engine.insert("layout".into(), serde_json::json!("stereo"));
        // XTC belongs to the engine selection: a profile that names a canceller
        // mode must restore it on load. Off is left absent so a profile saved
        // without XTC does not add an unknown key to the CLI's bundle count.
        if self.xtc.is_active() {
            engine.insert("xtc".into(), self.xtc.to_json());
        }
        // VBE is a mastering-tail stage, but the profile must restore it on
        // load. The documented default (off, every knob at its default) is left
        // absent, so a profile that never used VBE keeps the exact shape it had
        // before the key existed. A profile with any non-default knob states the
        // whole `VbeCfg`, because the loader replaces the block wholesale.
        if self.vbe != VbeCfg::default() {
            // SABOTAGE (env-gated, test-only): write the default over the live
            // block, so the profile round-trip test reds.
            let vbe = if profile_sabotage("ABRAS_SABOTAGE_VBE_GUI_ROUNDTRIP") {
                VbeCfg::default()
            } else {
                self.vbe
            };
            engine.insert(
                "vbe".into(),
                serde_json::to_value(vbe)
                    .map_err(|e| format!("cannot serialise engine.vbe: {e}"))?,
            );
        }
        // Retinex follows the same rule as VBE: the exact default block is left
        // absent so a profile predating the key keeps its shape, and any
        // non-default block is stated whole because the loader replaces it.
        if self.retinex != RetinexCfg::default() {
            // SABOTAGE (env-gated, test-only): write the default over the live
            // block, so the profile round-trip test reds.
            let retinex = if profile_sabotage("ABRAS_SABOTAGE_RETINEX_GUI_ROUNDTRIP") {
                RetinexCfg::default()
            } else {
                self.retinex
            };
            engine.insert(
                "retinex".into(),
                serde_json::to_value(retinex)
                    .map_err(|e| format!("cannot serialise engine.retinex: {e}"))?,
            );
        }
        // The object-bus routing belongs to the render statement. `Auto` is the
        // default for a profile that predates the key, so only an explicit
        // non-default selection is written.
        if self.atmos_routing != AtmosRouting::Auto {
            // SABOTAGE (env-gated, test-only): write the default token over the
            // live routing, so the profile round-trip test reds.
            let token = if profile_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_ROUTING_ROUNDTRIP") {
                "auto"
            } else {
                self.atmos_routing.as_str()
            };
            engine.insert("ambisonic_routing".into(), serde_json::json!(token));
        }

        let mut root = serde_json::Map::new();
        root.insert("schema".into(), serde_json::json!(PROFILE_SCHEMA));
        root.insert("name".into(), serde_json::json!(name));
        root.insert(
            "created_unix_s".into(),
            serde_json::json!(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
            ),
        );
        root.insert("build".into(), profile_build_provenance());
        root.insert("engine".into(), serde_json::Value::Object(engine));
        if self.engine.uses_personalization() {
            root.insert("head".into(), self.head_section(hutubs, sofa_asset)?);
        }
        if self.engine.uses_rooms() {
            root.insert("room".into(), self.room_section()?);
            if let Some(bake) = self.bake_section(room_brir)? {
                root.insert("bake".into(), bake);
            }
        }
        if self.engine.uses_personalization()
            && let Some(scan) = self.scan_section()
        {
            root.insert("scan".into(), scan);
        }
        Ok(serde_json::Value::Object(root))
    }

    /// The Plus snapshot with every personalization value normalized to neutral.
    ///
    /// `head.*`/`room.*` are the single home for those values, so `plus_cfg` must
    /// not carry a second copy: on save the SOFA, radii, masked MagLS, room preset,
    /// and room quality are cleared here. The machine knobs (`use_cuda`,
    /// `cuda_tensor_precision`) stay as they are — they describe this machine, not
    /// the profile.
    fn normalized_plus_cfg(&self) -> PlusCfg {
        let mut plus = self.plus.clone();
        plus.sofa = None;
        // Sabotage: let the stale radii and masked MagLS survive, so
        // `profile_v2_round_trips_head_room_and_provenance` can be shown red.
        if !profile_sabotage("ABRAS_SABOTAGE_PROFILE_KEEP_STALE_HEAD") {
            plus.sofa_itd_radius_m = None;
            plus.sofa_source_radius_m = None;
            plus.masked_magls = false;
        }
        plus.room_preset = RoomPreset::Anechoic;
        plus.room_quality = RoomQuality::Preview;
        plus
    }

    /// The `head` section: 3D only, exactly one loadable head, hashes included.
    fn head_section(
        &self,
        hutubs: Option<(u32, f64)>,
        sofa_asset: Option<&Path>,
    ) -> Result<serde_json::Value, String> {
        let sofa = sofa_asset
            .map(Path::to_path_buf)
            .or_else(|| self.sofa_path());
        let mesh = (self.use_head_mesh && !self.head_mesh.as_os_str().is_empty())
            .then(|| self.head_mesh.clone());
        match (&sofa, &mesh) {
            (Some(_), Some(_)) => {
                return Err(
                    "3D head is ambiguous: both a measured SOFA and a BEM head mesh are selected; \
                     pick exactly one (the renderer refuses the pair)"
                        .to_string(),
                );
            }
            (None, None) => {
                return Err(
                    "a 3D profile needs a loadable head: select a measured SOFA or a BEM head \
                     mesh. Measurements alone are provenance, not a head — produce a SOFA with \
                     `abras-scan --sofa-out` first"
                        .to_string(),
                );
            }
            _ => {}
        }
        let mut head = serde_json::Map::new();
        if let Some(path) = &sofa {
            head.insert("source".into(), serde_json::json!("measured-sofa"));
            head.insert(
                "sofa".into(),
                serde_json::json!({
                    "path": path.display().to_string(),
                    "sha256": sha256_file_hex(path)?,
                    "itd_radius_mm": self.use_sofa_itd_radius.then_some(self.sofa_itd_radius_mm),
                    "source_radius_mm": self
                        .use_sofa_source_radius
                        .then_some(self.sofa_source_radius_mm),
                    "masked_magls": self.masked_magls,
                }),
            );
        } else if let Some(path) = &mesh {
            head.insert("source".into(), serde_json::json!("bem-mesh"));
            head.insert(
                "head_mesh".into(),
                serde_json::json!({
                    "path": path.display().to_string(),
                    "sha256": sha256_file_hex(path)?,
                }),
            );
        }
        let measured = |on: bool, v: f64| on.then_some(v);
        head.insert(
            "measurements".into(),
            serde_json::json!({
                "head_circumference_cm": measured(self.use_head_circ, self.head_circ_cm),
                "head_width_cm": measured(self.use_head_width, self.head_width_cm),
                "head_height_cm": measured(self.use_head_height, self.head_height_cm),
                "head_depth_cm": measured(self.use_head_depth, self.head_depth_cm),
            }),
        );
        if let Some((id, distance)) = hutubs {
            head.insert(
                "hutubs_match".into(),
                serde_json::json!({
                    "subject_id": format!("pp{id:02}"),
                    "distance": distance,
                    "measured_set": format!("pp{id:02}_HRIRs_measured_uncompressed.sofa"),
                }),
            );
        }
        if self.use_ear_graft && !gui_ear_graft_roundtrip_sabotage() {
            head.insert(
                "ear_graft".into(),
                serde_json::json!({
                    "left_burst": self.ear_left_burst.display().to_string(),
                    "right_burst": self.ear_right_burst.display().to_string(),
                    "left_landmarks": self.ear_left_landmarks.display().to_string(),
                    "right_landmarks": self.ear_right_landmarks.display().to_string(),
                    "head_width_mm": self.ear_head_width_mm,
                    "head_height_mm": self.ear_head_height_mm,
                    "head_depth_mm": self.ear_head_depth_mm,
                    "grid_res": self.ear_grid_res,
                    "landmarks": "manual frame-0 UV clicks; no detector",
                }),
            );
        }
        Ok(serde_json::Value::Object(head))
    }

    /// The room JSON path the `room` section will write, if one is selected.
    ///
    /// Single definition for the discriminator: `room.*` and the reserved
    /// `bake.room_spec` must never disagree about which room a profile names.
    fn room_json_path(&self) -> Option<PathBuf> {
        (self.use_room_json && !self.room_json.as_os_str().is_empty())
            .then(|| self.room_json.clone())
    }

    /// The `room` section, present in Normal and 3D.
    ///
    /// `room.preset` and `room.json` are mutually exclusive; `room.source` is the
    /// derived discriminator the loader must find in agreement. An anechoic
    /// selection has no room, so its quality is pinned to `preview` (the core's
    /// quality-needs-room guard would refuse anything else).
    fn room_section(&self) -> Result<serde_json::Value, String> {
        let json_path = self.room_json_path();
        let mut room = serde_json::Map::new();
        if let Some(path) = &json_path {
            room.insert(
                "json".into(),
                serde_json::json!({
                    "path": path.display().to_string(),
                    "sha256": sha256_file_hex(path)?,
                }),
            );
            room.insert("source".into(), serde_json::json!("json"));
        } else if let Some(preset) = self.room.shoebox() {
            room.insert("preset".into(), serde_json::json!(preset.as_str()));
            room.insert("source".into(), serde_json::json!("preset"));
        } else {
            room.insert("source".into(), serde_json::json!("anechoic"));
        }
        let quality = if json_path.is_some() || self.room.shoebox().is_some() {
            self.plus.room_quality
        } else {
            RoomQuality::Preview
        };
        room.insert("quality".into(), serde_json::json!(quality.as_str()));
        if let Some(meta) = self.room_metadata() {
            room.insert("metadata".into(), meta);
        }
        Ok(serde_json::Value::Object(room))
    }

    /// The `scan` provenance section, emitted only when the 3D lane actually
    /// holds scan inputs or outputs.
    ///
    /// The schema reserves `scan` as provenance: no consumer renders from it,
    /// but a bake that forgets which DNG set, anchor, or target produced the
    /// head cannot be reproduced. Defaults alone are not provenance, so an
    /// untouched scan lane emits no section at all.
    fn scan_section(&self) -> Option<serde_json::Value> {
        let dng: Vec<String> = self
            .scan_dng_paths()
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let present = !dng.is_empty()
            || !self.scan_ref_opcodes.as_os_str().is_empty()
            || !self.scan_burst.as_os_str().is_empty()
            || !self.scan_card_corners.trim().is_empty()
            || !self.scan_sofa_out.as_os_str().is_empty()
            || !self.scan_sofa_out_dir.as_os_str().is_empty()
            || !self.scan_out.as_os_str().is_empty()
            || self.scan_atmosphere != AtmosphereCfg::default()
            || profile_sabotage("ABRAS_SABOTAGE_PROFILE_SCAN_ALWAYS");
        if !present {
            return None;
        }
        let mut scan = serde_json::Map::new();
        if !dng.is_empty() {
            scan.insert("dng".into(), serde_json::json!(dng));
        }
        for (key, path) in [
            ("ref_opcodes", &self.scan_ref_opcodes),
            ("burst", &self.scan_burst),
            ("sofa_out", &self.scan_sofa_out),
            ("sofa_out_dir", &self.scan_sofa_out_dir),
            ("out", &self.scan_out),
        ] {
            if !path.as_os_str().is_empty() {
                scan.insert(key.into(), serde_json::json!(path.display().to_string()));
            }
        }
        scan.insert(
            "anchor".into(),
            serde_json::json!(self.scan_anchor.as_str()),
        );
        if self.scan_anchor.uses_anchor_mm() {
            scan.insert("anchor_mm".into(), serde_json::json!(self.scan_anchor_mm));
        }
        if !self.scan_card_corners.trim().is_empty() {
            scan.insert(
                "card_corners".into(),
                serde_json::json!(self.scan_card_corners.trim()),
            );
        }
        scan.insert(
            "max_edge_mm".into(),
            serde_json::json!(self.scan_max_edge_mm),
        );
        scan.insert(
            "remesh_max_faces".into(),
            serde_json::json!(self.scan_remesh_max_faces),
        );
        scan.insert("grid_res".into(), serde_json::json!(self.scan_grid_res));
        scan.insert("top_k".into(), serde_json::json!(self.scan_top_k));
        let atmosphere_default = AtmosphereCfg::default();
        if self.scan_atmosphere != atmosphere_default {
            let mut atmosphere = serde_json::Map::new();
            for (key, value, default_value) in [
                (
                    "temp_c",
                    self.scan_atmosphere.temp_c,
                    atmosphere_default.temp_c,
                ),
                (
                    "rh_pct",
                    self.scan_atmosphere.rh_pct,
                    atmosphere_default.rh_pct,
                ),
                (
                    "co2_ppm",
                    self.scan_atmosphere.co2_ppm,
                    atmosphere_default.co2_ppm,
                ),
                (
                    "pressure_kpa",
                    self.scan_atmosphere.pressure_kpa,
                    atmosphere_default.pressure_kpa,
                ),
            ] {
                if value != default_value {
                    atmosphere.insert(key.into(), serde_json::json!(value));
                }
            }
            scan.insert("atmosphere".into(), serde_json::Value::Object(atmosphere));
        }
        if self.scan_match_hutubs {
            scan.insert("match_hutubs".into(), serde_json::json!(true));
        }
        if self.scan_cuda {
            scan.insert("cuda".into(), serde_json::json!(true));
            scan.insert(
                "cuda_precision".into(),
                serde_json::json!(self.scan_cuda_precision.as_str()),
            );
        }
        Some(serde_json::Value::Object(scan))
    }

    /// The `bake` section: `room_spec` repeats the selected shoebox preset in
    /// the canonical `abras-preset://` form, so it can never disagree with
    /// `room.*`, and `assets.brir` names the room IR the installer supplies.
    ///
    /// Emitted only when a preset room is selected: an anechoic profile has no
    /// room for the spec to name, and a room-JSON selection is already carried
    /// by `room.json` (the CLI's expected `room_spec` there is the resolved
    /// asset path). `assets.brir` is present when the install step passes the
    /// synthesized IR; its path and hash are recorded exactly like
    /// `head.sofa`'s, so a load can prove the bytes.
    fn bake_section(&self, room_brir: Option<&Path>) -> Result<Option<serde_json::Value>, String> {
        if self.room_json_path().is_some() {
            return Ok(None);
        }
        let Some(preset) = self.room.shoebox() else {
            return Ok(None);
        };
        let spec = if profile_sabotage("ABRAS_SABOTAGE_PROFILE_BAKE_SPEC") {
            format!("{}anechoic", pipeline::PRESET_ROOM_SCHEME)
        } else {
            format!("{}{}", pipeline::PRESET_ROOM_SCHEME, preset.as_str())
        };
        let mut bake = serde_json::Map::new();
        bake.insert("room_spec".into(), serde_json::json!(spec));
        if let Some(path) = room_brir
            && !profile_sabotage("ABRAS_SABOTAGE_PROFILE_SKIP_BRIR")
        {
            bake.insert(
                "assets".into(),
                serde_json::json!({
                    "brir": {
                        "path": path.display().to_string(),
                        "sha256": sha256_file_hex(path)?,
                    }
                }),
            );
        }
        Ok(Some(serde_json::Value::Object(bake)))
    }

    /// Load a `abras-profile/2` sidecar into this panel, all-or-nothing.
    ///
    /// `base_dir` is the sidecar's own directory: relative asset paths resolve
    /// against it, absolute paths are used as-is. On success the panel holds the
    /// profile's mode, Plus config, head, and room; on error nothing changes.
    /// The returned string is a human note (ignored keys counted — unknown
    /// fields and the stated machine knobs, which describe the writing host —
    /// plus a version mismatch); it is empty when there is nothing to report.
    pub fn apply_profile_json(
        &mut self,
        v: &serde_json::Value,
        base_dir: &Path,
    ) -> Result<String, String> {
        let root = v
            .as_object()
            .ok_or_else(|| "profile: the top level must be a JSON object".to_string())?;
        match root.get("schema").and_then(|s| s.as_str()) {
            Some(PROFILE_SCHEMA) => {}
            Some("abras-profile/1") if profile_sabotage("ABRAS_SABOTAGE_PROFILE_ALLOW_V1") => {}
            Some("abras-profile/1") => {
                return Err(
                    "abras-profile/1 is refused: it hardcoded the 3D engine and could name a head \
                     or room the selected mode cannot honor; re-bake the profile with this build \
                     to emit abras-profile/2"
                        .to_string(),
                );
            }
            other => {
                return Err(format!(
                    "profile: schema `{}` is not {PROFILE_SCHEMA}",
                    other.unwrap_or("<missing>")
                ));
            }
        }
        let mut unknown: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        count_unknown_keys(
            root,
            &[
                "schema",
                "name",
                "created_unix_s",
                "build",
                "engine",
                "head",
                "room",
                "scan",
                "bake",
            ],
            "profile",
            &mut unknown,
        );
        if let Some(build) = root.get("build").and_then(|b| b.as_object()) {
            count_unknown_keys(
                build,
                &["abras_version", "git_commit", "target", "cuda"],
                "build",
                &mut unknown,
            );
            if let Some(version) = build.get("abras_version").and_then(|v| v.as_str())
                && version != env!("CARGO_PKG_VERSION")
            {
                notes.push(format!(
                    "baked by abras {version}; this build is {} — values are still applied",
                    env!("CARGO_PKG_VERSION")
                ));
            }
        }

        let engine_obj = root
            .get("engine")
            .and_then(|e| e.as_object())
            .ok_or_else(|| "profile: missing the required `engine` object".to_string())?;
        // The engine keys [`Self::profile_json`] states, paired with the
        // test-only switch that drops each one from the known-key list. Keep
        // the keys in lock-step with the writer above: a key the loader applies
        // but does not recognise is reported as an ignored unknown key by the
        // Profiles tab even though it changed the render (`engine.retinex` was
        // exactly that drift). One switch per key keeps every round-trip leg
        // independently falsifiable.
        const ENGINE_KEYS: [(&str, &str); 8] = [
            ("mode", "ABRAS_SABOTAGE_GUI_ENGINE_MODE_UNKNOWN"),
            ("plus_cfg", "ABRAS_SABOTAGE_GUI_ENGINE_PLUS_CFG_UNKNOWN"),
            ("sample_rate_hz", "ABRAS_SABOTAGE_GUI_ENGINE_RATE_UNKNOWN"),
            ("layout", "ABRAS_SABOTAGE_GUI_ENGINE_LAYOUT_UNKNOWN"),
            ("xtc", "ABRAS_SABOTAGE_GUI_ENGINE_XTC_UNKNOWN"),
            ("vbe", "ABRAS_SABOTAGE_GUI_ENGINE_VBE_UNKNOWN"),
            ("retinex", "ABRAS_SABOTAGE_GUI_ENGINE_RETINEX_UNKNOWN"),
            (
                "ambisonic_routing",
                "ABRAS_SABOTAGE_GUI_ENGINE_ROUTING_UNKNOWN",
            ),
        ];
        let engine_known: Vec<&str> = ENGINE_KEYS
            .iter()
            .filter(|(_, switch)| !profile_sabotage(switch))
            .map(|(key, _)| *key)
            .collect();
        count_unknown_keys(engine_obj, &engine_known, "engine", &mut unknown);
        let mode = match engine_obj.get("mode").and_then(|m| m.as_str()) {
            Some("plus") => EngineMode::Plus,
            // The canonical token is `three-d`; `3d` is the legacy spelling
            // the shipped `abras-profile/2` fixtures and the core loader keep
            // accepting.
            Some("3d" | "three-d") => EngineMode::ThreeD,
            Some(other) => {
                return Err(format!(
                    "profile: unknown engine.mode `{other}`; expected `plus` or `three-d`"
                ));
            }
            None => return Err("profile: missing the required string `engine.mode`".to_string()),
        };
        let mode = if profile_sabotage("ABRAS_SABOTAGE_PROFILE_FORCE_MODE") {
            EngineMode::ThreeD
        } else {
            mode
        };
        if let Some(layout) = optional_str(engine_obj, "layout", "engine")? {
            // The core loader accepts any ASCII case
            // (`eq_ignore_ascii_case("stereo")`, `profile_bundle.rs`); a bundle
            // must not load here and fail in `abras --profile-load` (G3).
            // SABOTAGE (env-gated, test-only): restore the exact-match check so
            // the parity test reds.
            let accepted = if gui_layout_case_exact_sabotage() {
                layout == "stereo"
            } else {
                layout.eq_ignore_ascii_case("stereo")
            };
            if !accepted {
                return Err(format!(
                    "profile: unsupported engine.layout `{layout}`; only `stereo` is accepted"
                ));
            }
        }
        let plus_value = engine_obj
            .get("plus_cfg")
            .ok_or_else(|| "profile: missing the required `engine.plus_cfg` object".to_string())?;
        let plus_object = plus_value
            .as_object()
            .ok_or_else(|| "profile: `engine.plus_cfg` must be an object".to_string())?;
        let stated_plus: PlusCfg = serde_json::from_value(plus_value.clone())
            .map_err(|e| format!("profile: `engine.plus_cfg` is not a valid PlusCfg: {e}"))?;
        // The CLI (`apply_plus_key` over `PlusCfg::from_profile`) and the live
        // daemon (`bundle_dsp_tunables`) apply only the keys the document
        // states; every unstated tunable comes from the stated preset. A bare
        // `serde_json::from_value` would fill the gaps from serde's `Default`
        // — the Studio preset — silently turning a partial Cinema/Pure bundle
        // into a Studio hybrid the file never named (G1).
        // SABOTAGE (env-gated, test-only): keep the serde fill so the
        // preset-merge test reds.
        let plus = if profile_plus_merge_ignored_sabotage() {
            stated_plus
        } else {
            merge_plus_over_preset(&stated_plus, plus_object)?
        };
        let known_plus = serde_json::to_value(PlusCfg::default())
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        count_unknown_dynamic(plus_object, &known_plus, "engine.plus_cfg", &mut unknown);
        // Machine knobs describe the host that wrote the bundle, not this render:
        // the core loader never applies them and moves a stated knob from
        // `plus_keys` into `ignored` (`profile_bundle.rs:951-958`). The panel
        // keeps its own values (assigned onto `staged.plus` below), so listing
        // them in the note is the only visible effect — exactly the CLI's note.
        // SABOTAGE (env-gated, test-only): skip the count so the machine-knob
        // parity test reds.
        if !gui_machine_knob_not_ignored_sabotage() {
            for key in ["use_cuda", "cuda_tensor_precision"] {
                if plus_object.contains_key(key) {
                    unknown.push(format!("engine.plus_cfg.{key}"));
                }
            }
        }
        // `atmosphere` is the one nested object in the snapshot; serde drops an
        // unknown sub-key without a trace, so count them here exactly like the
        // core loader (`engine.plus_cfg.atmosphere.<key>`, `profile_bundle.rs`)
        // (gate 6). SABOTAGE (env-gated, test-only): skip the nested counts so
        // the unknown-key parity test reds.
        if !gui_nested_unknown_skip_sabotage()
            && let Some(serde_json::Value::Object(atmosphere)) = plus_object.get("atmosphere")
        {
            let known_atmosphere = serde_json::to_value(AtmosphereCfg::default())
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            count_unknown_dynamic(
                atmosphere,
                &known_atmosphere,
                "engine.plus_cfg.atmosphere",
                &mut unknown,
            );
        }
        // `profile: "custom"` is a full-snapshot statement: with no preset to fill
        // the unstated tunables, every renderable `PlusCfg` key must be present.
        // This is the core loader's rule (`profile_bundle.rs`); without it the
        // panel would accept a half-stated custom bundle and silently apply
        // Studio defaults the file never named. The machine knobs are host facts
        // and may stay absent.
        if plus.profile == PlusProfile::Custom
            && !profile_sabotage("ABRAS_SABOTAGE_PROFILE_CUSTOM_SNAPSHOT_ALLOW")
        {
            let missing: Vec<&str> = known_plus
                .keys()
                .filter(|key| !matches!(key.as_str(), "use_cuda" | "cuda_tensor_precision"))
                .filter(|key| !plus_object.contains_key(key.as_str()))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "profile: `profile: \"custom\"` needs the full `engine.plus_cfg` snapshot; \
                     missing: {}",
                    missing.join(", ")
                ));
            }
        }

        let head_obj = root.get("head").and_then(|h| h.as_object());
        let room_obj = root.get("room").and_then(|r| r.as_object());
        let head_sofa = head_obj
            .and_then(|h| h.get("sofa"))
            .and_then(|s| s.as_object());

        // Personalization has one home: head.*/room.*. If plus_cfg states one of
        // those values too, it must agree exactly after unit normalization — a
        // disagreement is two sources claiming different truths, not a fallback.
        if !profile_sabotage("ABRAS_SABOTAGE_PROFILE_SKIP_CONFLICT") {
            if let Some(sofa) = &plus.sofa {
                match head_sofa
                    .and_then(|s| s.get("path"))
                    .and_then(|p| p.as_str())
                {
                    Some(path) if Path::new(path) == sofa.as_path() => {}
                    Some(path) => {
                        return Err(format!(
                            "profile states the head SOFA twice and the two disagree: \
                             engine.plus_cfg.sofa = `{}`, head.sofa.path = `{path}`; head.* is \
                             the single home for a personalization value",
                            sofa.display()
                        ));
                    }
                    None => {
                        return Err(format!(
                            "profile states the head SOFA in engine.plus_cfg (`{}`) but \
                             head.sofa.path is absent; head.* is the single home for a \
                             personalization value",
                            sofa.display()
                        ));
                    }
                }
            }
            let sofa_radius_m = head_sofa
                .and_then(|s| s.get("itd_radius_mm"))
                .and_then(|n| n.as_f64())
                .map(|mm| mm / 1_000.0);
            agree_personalization_f64(
                plus.sofa_itd_radius_m,
                sofa_radius_m,
                "the SOFA ITD radius (engine.plus_cfg in metres, head.sofa in millimetres)",
            )?;
            let source_radius_m = head_sofa
                .and_then(|s| s.get("source_radius_mm"))
                .and_then(|n| n.as_f64())
                .map(|mm| mm / 1_000.0);
            agree_personalization_f64(
                plus.sofa_source_radius_m,
                source_radius_m,
                "the SOFA source radius (engine.plus_cfg in metres, head.sofa in millimetres)",
            )?;
            if plus.masked_magls {
                let head_masked = head_sofa
                    .and_then(|s| s.get("masked_magls"))
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                if !head_masked {
                    return Err(
                        "profile states masked_magls in engine.plus_cfg (true) but head.sofa does \
                         not; head.* is the single home for a personalization value"
                            .to_string(),
                    );
                }
            }
            if plus.room_preset != RoomPreset::Anechoic {
                // Compare parsed presets, not raw spellings: `room.preset` is
                // one vocabulary (aliases included, see
                // [`parse_profile_room_preset`]), and the core loader's
                // duplicate-statement check compares the resolved preset too.
                // A present but wrong-typed value is refused by the room
                // section's own `optional_str` read below, naming the key.
                let stated = room_obj.and_then(|r| r.get("preset"));
                match stated.and_then(|p| p.as_str()) {
                    Some(preset) => {
                        let choice = parse_profile_room_preset(preset)
                            .map_err(|e| format!("profile: room.preset: {e}"))?;
                        if choice.legacy_preset() != plus.room_preset {
                            return Err(format!(
                                "profile states the room preset twice and the two disagree: \
                                 engine.plus_cfg.room_preset = `{}`, room.preset = `{preset}`; \
                                 room.* is the single home for the room",
                                plus.room_preset.as_str()
                            ));
                        }
                    }
                    None if stated.is_some() => {}
                    None => {
                        return Err(format!(
                            "profile states the room preset in engine.plus_cfg (`{}`) but \
                             room.preset is absent; room.* is the single home for the room",
                            plus.room_preset.as_str()
                        ));
                    }
                }
            }
            if plus.room_quality != RoomQuality::Preview {
                match room_obj
                    .and_then(|r| r.get("quality"))
                    .and_then(|q| q.as_str())
                {
                    Some(quality) if quality == plus.room_quality.as_str() => {}
                    Some(quality) => {
                        return Err(format!(
                            "profile states the room quality twice and the two disagree: \
                             engine.plus_cfg.room_quality = `{}`, room.quality = `{quality}`; \
                             room.* is the single home for the room",
                            plus.room_quality.as_str()
                        ));
                    }
                    None => {
                        return Err(format!(
                            "profile states the room quality in engine.plus_cfg (`{}`) but \
                             room.quality is absent; room.* is the single home for the room",
                            plus.room_quality.as_str()
                        ));
                    }
                }
            }
        }

        // Stage everything on a clone: a failure below leaves the panel untouched.
        let plus_quality = plus.room_quality;
        let mut staged = self.clone();
        staged.engine = mode;
        staged.plus = plus;
        // Machine knobs describe this machine, not the profile: never applied.
        staged.plus.use_cuda = self.plus.use_cuda;
        staged.plus.cuda_tensor_precision = self.plus.cuda_tensor_precision;
        // `sample_rate_hz` present ⇒ resample to that rate; absent ⇒ native. The
        // toggle follows the field, not the other way round: applying only the
        // rate would let a profile say 96 kHz while the panel kept resampling
        // off, and a re-bake would then drop the field the profile stated.
        staged.resample = engine_obj.contains_key("sample_rate_hz");
        if let Some(rate) = engine_obj.get("sample_rate_hz") {
            let rate = rate.as_u64().ok_or_else(|| {
                "profile: `engine.sample_rate_hz` must be a positive integer".to_string()
            })?;
            // SABOTAGE (env-gated, test-only): accept the old `1..=u32::MAX`
            // window, so the out-of-range tests go red.
            if profile_sabotage("ABRAS_SABOTAGE_PROFILE_RATE_UNBOUNDED") {
                if rate == 0 || rate > u64::from(u32::MAX) {
                    return Err(
                        "profile: `engine.sample_rate_hz` must be a positive integer".to_string(),
                    );
                }
            } else if !(u64::from(SAMPLE_RATE_MIN_HZ)..=u64::from(SAMPLE_RATE_MAX_HZ))
                .contains(&rate)
            {
                return Err(format!(
                    "profile: `engine.sample_rate_hz` {rate} is outside the \
                     {SAMPLE_RATE_MIN_HZ}..={SAMPLE_RATE_MAX_HZ} Hz range"
                ));
            }
            staged.rate = rate as u32;
        }
        // XTC is part of the engine statement: an absent `engine.xtc` means Off,
        // never "keep whatever the panel had". This is the render contract, not
        // GUI-only state: the core loader parses `engine.xtc` into `BundleXtc`
        // (`profile_bundle.rs`) and `abras --profile-load` applies it
        // (`abras-cli/src/main.rs:9524-9600`).
        staged.xtc = XtcSettings::default();
        if let Some(xtc) = engine_obj.get("xtc") {
            // Serde drops an unknown sub-key without a trace; count it exactly
            // like the core loader (`engine.xtc.<key>`) (gate 6). SABOTAGE
            // (env-gated, test-only): skip every nested count below so the
            // unknown-key parity test reds.
            if !gui_nested_unknown_skip_sabotage()
                && let Some(map) = xtc.as_object()
            {
                count_unknown_keys(
                    map,
                    &[
                        "mode",
                        "span_deg",
                        "dist_m",
                        "reg_beta",
                        "bass_bypass",
                        "bass_hz",
                        "osd",
                        "hrir",
                    ],
                    "engine.xtc",
                    &mut unknown,
                );
            }
            staged.xtc = XtcSettings::from_json(xtc, "profile", "engine.xtc")?;
        }
        // VBE is part of the profile's mastering statement: an absent
        // `engine.vbe` is the documented default (off), never "keep whatever
        // the panel had". Validate once here at the CLI pre-flight's nominal
        // rate, naming the key, so a hand-edited profile is refused on load
        // rather than at render time; the render re-validates at the real
        // working rate.
        staged.vbe = VbeCfg::default();
        if let Some(vbe) = engine_obj.get("vbe") {
            if !gui_nested_unknown_skip_sabotage()
                && let Some(map) = vbe.as_object()
            {
                let known_vbe = serde_json::to_value(VbeCfg::default())
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                count_unknown_dynamic(map, &known_vbe, "engine.vbe", &mut unknown);
            }
            let parsed: VbeCfg = serde_json::from_value(vbe.clone())
                .map_err(|e| format!("profile: `engine.vbe` is not a valid VbeCfg: {e}"))?;
            // Validate at the bundle's stated rate when it states one, exactly
            // like the core loader (`sample_rate_hz.unwrap_or(48_000)`,
            // `profile_bundle.rs`) and the daemon's effective-rate check. The
            // render re-validates at the real working rate, but a hard-coded
            // 48 kHz nominal would load a bundle both other consumers refuse
            // before their first block (gap 4).
            // SABOTAGE (env-gated, test-only): force the old 48 kHz nominal so
            // the stated-rate test reds.
            let vbe_rate = if gui_vbe_rate_nominal_sabotage() {
                48_000
            } else if engine_obj.contains_key("sample_rate_hz") {
                staged.rate
            } else {
                48_000
            };
            parsed
                .validate(vbe_rate)
                .map_err(|e| format!("profile: `engine.vbe`: {e}"))?;
            staged.vbe = parsed;
        }
        staged.retinex = RetinexCfg::default();
        if let Some(retinex) = engine_obj.get("retinex") {
            if !gui_nested_unknown_skip_sabotage()
                && let Some(map) = retinex.as_object()
            {
                let known_retinex = serde_json::to_value(RetinexCfg::default())
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                count_unknown_dynamic(map, &known_retinex, "engine.retinex", &mut unknown);
            }
            let parsed: RetinexCfg = serde_json::from_value(retinex.clone())
                .map_err(|e| format!("profile: `engine.retinex` is not a valid RetinexCfg: {e}"))?;
            parsed
                .validate()
                .map_err(|e| format!("profile: `engine.retinex`: {e}"))?;
            staged.retinex = parsed;
        }
        // An absent key is `Auto`, the behavior of every profile written
        // before the object-bus routing existed.
        staged.atmos_routing = AtmosRouting::Auto;
        if let Some(routing) = engine_obj.get("ambisonic_routing") {
            let raw = routing.as_str().ok_or_else(|| {
                "profile: `engine.ambisonic_routing` must be a string".to_string()
            })?;
            staged.atmos_routing = AtmosRouting::parse(raw).ok_or_else(|| {
                format!(
                    "profile: unknown `engine.ambisonic_routing` `{raw}`; expected `auto`, \
                     `hoa7` or `bed-auto`"
                )
            })?;
        }

        if mode == EngineMode::Plus
            && let Some(head) = head_obj
            && (head.get("sofa").is_some() || head.get("head_mesh").is_some())
        {
            return Err(
                "profile: a plus profile must not carry a measured head (SOFA or BEM \
                 mesh); measured heads exist only in the 3D engine"
                    .to_string(),
            );
        }

        if mode == EngineMode::ThreeD {
            let head = head_obj.ok_or_else(|| {
                "profile: a 3d profile needs a `head` section with one loadable SOFA or BEM \
                 mesh; re-bake with a measured head, or produce one with `abras-scan --sofa-out` \
                 first"
                    .to_string()
            })?;
            count_unknown_keys(
                head,
                &[
                    "source",
                    "sofa",
                    "head_mesh",
                    "measurements",
                    "hutubs_match",
                    "ear_graft",
                ],
                "head",
                &mut unknown,
            );
            // `head.source` is optional in the frozen schema (the CLI checks it
            // only when present), and a value is only meaningful when it names
            // the head this profile can actually load.
            if profile_sabotage("ABRAS_SABOTAGE_PROFILE_HEAD_SOURCE_REQUIRED")
                && head.get("source").is_none()
            {
                return Err("profile: `head.source` is required in a 3d profile".to_string());
            }
            match optional_str(head, "source", "head")? {
                None => {}
                Some("sofa" | "measured-sofa") if head_sofa.is_some() => {}
                Some(src @ ("sofa" | "measured-sofa")) => {
                    return Err(format!(
                        "profile: `head.source` is `{src}` but the `head.sofa` section is \
                         absent; the source must name the head that is actually present"
                    ));
                }
                Some("bem-mesh" | "scan-bem") if head.get("head_mesh").is_some() => {}
                Some(src @ ("bem-mesh" | "scan-bem")) => {
                    return Err(format!(
                        "profile: `head.source` is `{src}` but the `head.head_mesh` section \
                         is absent; the source must name the head that is actually present"
                    ));
                }
                Some(src @ ("measurements" | "synthetic" | "papers")) => {
                    return Err(format!(
                        "profile: `head.source` `{src}` names no loadable head; a 3d profile \
                         needs a measured SOFA or a BEM mesh — produce a SOFA with \
                         `abras-scan --sofa-out` first"
                    ));
                }
                Some(source) => {
                    return Err(format!(
                        "profile: unknown head.source `{source}`; expected one of sofa, \
                         measured-sofa, bem-mesh, scan-bem, measurements, synthetic, papers"
                    ));
                }
            }
            let mesh_obj = head.get("head_mesh").map(|m| {
                m.as_object().ok_or_else(|| {
                    "profile: `head.head_mesh` must be an object with path and sha256".to_string()
                })
            });
            let mesh_obj = mesh_obj.transpose()?;
            match (head_sofa, mesh_obj) {
                (Some(_), Some(_)) => {
                    return Err(
                        "profile: `head.sofa` and `head.head_mesh` are mutually exclusive; \
                         exactly one loadable head is required"
                            .to_string(),
                    );
                }
                (None, None) => {
                    return Err(
                        "profile: a 3d profile needs a loadable head: `head.sofa` or \
                         `head.head_mesh`. Measurements/synthetic/papers are provenance, not a \
                         head — produce a SOFA with `abras-scan --sofa-out` first"
                            .to_string(),
                    );
                }
                _ => {}
            }
            // Clear the previous head so a load cannot mix two profiles.
            staged.use_sofa = false;
            staged.sofa = PathBuf::new();
            staged.use_sofa_itd_radius = false;
            staged.use_sofa_source_radius = false;
            staged.masked_magls = false;
            staged.use_head_mesh = false;
            staged.head_mesh = PathBuf::new();
            if let Some(sofa) = head_sofa {
                count_unknown_keys(
                    sofa,
                    &[
                        "path",
                        "sha256",
                        "itd_radius_mm",
                        "source_radius_mm",
                        "masked_magls",
                    ],
                    "head.sofa",
                    &mut unknown,
                );
                let raw = sofa
                    .get("path")
                    .and_then(|p| p.as_str())
                    .ok_or_else(|| "profile: `head.sofa.path` is a required string".to_string())?;
                let path = resolve_asset_path(raw, base_dir);
                verify_asset(
                    &path,
                    sofa.get("sha256").and_then(|s| s.as_str()),
                    "head SOFA",
                )?;
                staged.use_sofa = true;
                staged.sofa = path;
                if let Some(mm) = optional_f64(sofa, "itd_radius_mm", "head.sofa")? {
                    if !(SOFA_RADIUS_MIN_MM..=SOFA_RADIUS_MAX_MM).contains(&mm) {
                        return Err(format!(
                            "profile: head.sofa.itd_radius_mm {mm} is outside the \
                             {SOFA_RADIUS_MIN_MM}..={SOFA_RADIUS_MAX_MM} mm range"
                        ));
                    }
                    staged.use_sofa_itd_radius = true;
                    staged.sofa_itd_radius_mm = mm;
                }
                if let Some(mm) = optional_f64(sofa, "source_radius_mm", "head.sofa")? {
                    // SABOTAGE (env-gated, test-only): accept any positive
                    // length, so the out-of-range tests go red.
                    if profile_sabotage("ABRAS_SABOTAGE_PROFILE_RADIUS_UNBOUNDED") {
                        if !(mm.is_finite() && mm > 0.0) {
                            return Err(format!(
                                "profile: head.sofa.source_radius_mm {mm} must be a positive \
                                 length in millimetres"
                            ));
                        }
                    } else if !(SOFA_RADIUS_MIN_MM..=SOFA_RADIUS_MAX_MM).contains(&mm) {
                        return Err(format!(
                            "profile: head.sofa.source_radius_mm {mm} is outside the \
                             {SOFA_RADIUS_MIN_MM}..={SOFA_RADIUS_MAX_MM} mm range"
                        ));
                    }
                    staged.use_sofa_source_radius = true;
                    staged.sofa_source_radius_mm = mm;
                }
                staged.masked_magls = optional_bool(sofa, "masked_magls", "head.sofa")?
                    .unwrap_or(false)
                    && staged.sofa.is_file();
            }
            if let Some(mesh) = mesh_obj {
                count_unknown_keys(mesh, &["path", "sha256"], "head.mesh", &mut unknown);
                let raw = mesh.get("path").and_then(|p| p.as_str()).ok_or_else(|| {
                    "profile: `head.head_mesh.path` is a required string".to_string()
                })?;
                let path = resolve_asset_path(raw, base_dir);
                verify_asset(
                    &path,
                    mesh.get("sha256").and_then(|s| s.as_str()),
                    "head mesh",
                )?;
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or_default();
                // The CLI stages `.ply` through the same conversion path; only a
                // sabotage run restores the old `.obj`-only refusal.
                let obj_only = profile_sabotage("ABRAS_SABOTAGE_PROFILE_OBJ_ONLY");
                let ext_ok = ext.eq_ignore_ascii_case("obj")
                    || (!obj_only && ext.eq_ignore_ascii_case("ply"));
                if !ext_ok {
                    return Err(format!(
                        "profile: head mesh `{}` must be a .obj or .ply file",
                        path.display()
                    ));
                }
                staged.use_head_mesh = true;
                staged.head_mesh = path;
            }
            if let Some(measurements) = head.get("measurements").and_then(|m| m.as_object()) {
                count_unknown_keys(
                    measurements,
                    &[
                        "head_circumference_cm",
                        "head_width_cm",
                        "head_height_cm",
                        "head_depth_cm",
                    ],
                    "head.measurements",
                    &mut unknown,
                );
                staged.use_head_circ = false;
                staged.use_head_width = false;
                staged.use_head_height = false;
                staged.use_head_depth = false;
                let load = |key: &str, on: &mut bool, value: &mut f64| -> Result<(), String> {
                    match optional_f64(measurements, key, "head.measurements")? {
                        Some(x) => {
                            *on = true;
                            *value = x;
                            Ok(())
                        }
                        None => Ok(()),
                    }
                };
                load(
                    "head_circumference_cm",
                    &mut staged.use_head_circ,
                    &mut staged.head_circ_cm,
                )?;
                load(
                    "head_width_cm",
                    &mut staged.use_head_width,
                    &mut staged.head_width_cm,
                )?;
                load(
                    "head_height_cm",
                    &mut staged.use_head_height,
                    &mut staged.head_height_cm,
                )?;
                load(
                    "head_depth_cm",
                    &mut staged.use_head_depth,
                    &mut staged.head_depth_cm,
                )?;
            }
            if let Some(ear) = head.get("ear_graft").and_then(|e| e.as_object()) {
                count_unknown_keys(
                    ear,
                    &[
                        "left_burst",
                        "right_burst",
                        "left_landmarks",
                        "right_landmarks",
                        "head_width_mm",
                        "head_height_mm",
                        "head_depth_mm",
                        "grid_res",
                        "landmarks",
                    ],
                    "head.ear_graft",
                    &mut unknown,
                );
                let path = |key: &str| -> Result<PathBuf, String> {
                    Ok(optional_str(ear, key, "head.ear_graft")?
                        .map(|raw| resolve_asset_path(raw, base_dir))
                        .unwrap_or_default())
                };
                staged.use_ear_graft = true;
                staged.ear_left_burst = path("left_burst")?;
                staged.ear_right_burst = path("right_burst")?;
                staged.ear_left_landmarks = path("left_landmarks")?;
                staged.ear_right_landmarks = path("right_landmarks")?;
                for (key, slot) in [
                    ("head_width_mm", &mut staged.ear_head_width_mm),
                    ("head_height_mm", &mut staged.ear_head_height_mm),
                    ("head_depth_mm", &mut staged.ear_head_depth_mm),
                ] {
                    if let Some(mm) = optional_f64(ear, key, "head.ear_graft")? {
                        *slot = mm;
                    }
                }
                if let Some(grid) = ear.get("grid_res") {
                    let grid = grid
                        .as_u64()
                        .filter(|g| (EAR_GRID_MIN as u64..=EAR_GRID_MAX as u64).contains(g))
                        .ok_or_else(|| {
                            format!(
                                "profile: `head.ear_graft.grid_res` must be an integer in \
                                 {EAR_GRID_MIN}..={EAR_GRID_MAX}"
                            )
                        })?;
                    staged.ear_grid_res = grid as usize;
                }
            } else {
                if head.get("ear_graft").is_some() {
                    return Err("profile: `head.ear_graft` must be an object".to_string());
                }
                staged.use_ear_graft = false;
            }
        }

        if let Some(room) = room_obj {
            count_unknown_keys(
                room,
                &["preset", "json", "quality", "source", "metadata"],
                "room",
                &mut unknown,
            );
            let preset = optional_str(room, "preset", "room")?;
            let json = room.get("json").map(|j| {
                j.as_object().ok_or_else(|| {
                    "profile: `room.json` must be an object with path and sha256".to_string()
                })
            });
            let json = json.transpose()?;
            if let (Some(_), Some(_)) = (preset, json) {
                return Err(
                    "profile: `room.preset` and `room.json` are mutually exclusive".to_string(),
                );
            }
            let derived = if json.is_some() {
                "json"
            } else if preset.is_some() {
                "preset"
            } else {
                "anechoic"
            };
            if let Some(source) = optional_str(room, "source", "room")?
                && source != derived
            {
                return Err(format!(
                    "profile: `room.source` says `{source}` but the room section is \
                         `{derived}`; the two must agree"
                ));
            }
            let quality = match optional_str(room, "quality", "room")? {
                Some(q) => {
                    RoomQuality::parse(q).map_err(|e| format!("profile: room.quality: {e}"))?
                }
                None => RoomQuality::Preview,
            };
            if quality != RoomQuality::Preview && derived == "anechoic" {
                return Err(
                    "profile: room.quality is not `preview` but no room is selected; choose \
                         a preset or a room JSON first"
                        .to_string(),
                );
            }
            if let Some(json) = json {
                count_unknown_keys(json, &["path", "sha256"], "room.json", &mut unknown);
                let raw = json
                    .get("path")
                    .and_then(|p| p.as_str())
                    .ok_or_else(|| "profile: `room.json.path` is a required string".to_string())?;
                let path = resolve_asset_path(raw, base_dir);
                verify_asset(
                    &path,
                    json.get("sha256").and_then(|s| s.as_str()),
                    "room JSON",
                )?;
                staged.use_room_json = true;
                staged.room_json = path;
                staged.room = RoomChoice::Anechoic;
            } else {
                staged.use_room_json = false;
                staged.room_json = PathBuf::new();
                staged.room = match preset {
                    None => RoomChoice::Anechoic,
                    Some(name) => parse_profile_room_preset(name)
                        .map_err(|e| format!("profile: room.preset: {e}"))?,
                };
            }
            staged.plus.room_quality = quality;
        } else {
            if plus_quality != RoomQuality::Preview {
                return Err(format!(
                    "profile: `engine.plus_cfg.room_quality` is `{}` but no room is \
                         selected; choose a preset or a room JSON first",
                    plus_quality.as_str()
                ));
            }
            staged.use_room_json = false;
            staged.room_json = PathBuf::new();
            staged.room = RoomChoice::Anechoic;
            staged.plus.room_quality = RoomQuality::Preview;
        }
        staged.plus.room_preset = RoomPreset::Anechoic;

        if let Some(bake) = root.get("bake").and_then(|b| b.as_object()) {
            count_unknown_keys(bake, &["assets", "room_spec"], "bake", &mut unknown);
            // `bake.assets.brir` is the pre-baked room IR the GUI's synthesis
            // step writes for the daemon. It is a normal bundle asset: resolved
            // against the sidecar directory and digest-verified like
            // `head.sofa` / `room.json`, with unknown siblings counted — the
            // core loader's rule (`profile_bundle.rs`). The panel keeps no copy
            // of the path, but a bundle the daemon will refuse must not load
            // here first. Null is "not stated", exactly like the core.
            if let Some(assets) = bake.get("assets").filter(|v| !v.is_null()) {
                let assets = assets
                    .as_object()
                    .ok_or_else(|| "profile: `bake.assets` must be an object".to_string())?;
                count_unknown_keys(assets, &["brir"], "bake.assets", &mut unknown);
                if let Some(brir) = assets.get("brir").filter(|v| !v.is_null()) {
                    let brir = brir.as_object().ok_or_else(|| {
                        "profile: `bake.assets.brir` must be an object with path and sha256"
                            .to_string()
                    })?;
                    count_unknown_keys(brir, &["path", "sha256"], "bake.assets.brir", &mut unknown);
                    let raw = brir.get("path").and_then(|p| p.as_str()).ok_or_else(|| {
                        "profile: `bake.assets.brir.path` is a required string".to_string()
                    })?;
                    let path = resolve_asset_path(raw, base_dir);
                    verify_asset(
                        &path,
                        brir.get("sha256").and_then(|s| s.as_str()),
                        "bake room BRIR",
                    )?;
                }
            }
            // The reserved `bake.room_spec` must agree with `room.*`, exactly as
            // the core loader checks it: a room JSON spec resolves against the
            // sidecar's directory and must name the same asset (the CLI writes
            // the sidecar-relative spelling; an absolute one keeps loading), a
            // preset room expects the scheme form, and the bare preset name is
            // the legacy spelling the core also accepts. Null is "not stated".
            if let Some(spec) = bake.get("room_spec").filter(|v| !v.is_null()) {
                let spec = spec
                    .as_str()
                    .ok_or_else(|| "profile: `bake.room_spec` must be a string".to_string())?;
                if staged.use_room_json {
                    let expected = staged.room_json.to_string_lossy();
                    // Canonical rule (the core loader's, R2-12): `room.json.path`
                    // and `bake.room_spec` name the same asset in the same
                    // spelling — the sidecar-relative form the CLI writer emits.
                    // Both sides resolve against the sidecar's directory before
                    // the comparison, so a spec written relative to a sidecar
                    // whose directory is not "." still matches. An absolute spec
                    // resolves to itself, so older bundles keep loading.
                    // SABOTAGE (env-gated, test-only): compare the raw spellings
                    // again, restoring the sidecar-relative refusal. This is the
                    // GUI twin of the core's `ABRAS_SABOTAGE_PROFILE_BAKE_SPEC_RAW`.
                    let matches = if profile_sabotage("ABRAS_SABOTAGE_SETTINGS_BAKE_SPEC_RAW") {
                        spec == expected
                    } else {
                        resolve_asset_path(spec, base_dir) == staged.room_json
                    };
                    if !matches {
                        return Err(format!(
                            "profile: `bake.room_spec` = `{spec}` disagrees with the room \
                             JSON `{expected}`"
                        ));
                    }
                } else if let Some(preset) = staged.room.shoebox() {
                    // Sabotage: refuse the two legacy presets again, as the old
                    // `room_spec_preset`-only check did, so
                    // `bake_room_spec_accepts_every_preset_and_room_json_like_the_core`
                    // can be shown red.
                    if preset.legacy_room_preset().is_some()
                        && profile_sabotage("ABRAS_SABOTAGE_PROFILE_BAKE_LEGACY_REFUSE")
                    {
                        return Err(format!(
                            "profile: `bake.room_spec` = `{spec}` but the room section names \
                             no preset room"
                        ));
                    }
                    let expected = format!("{}{}", pipeline::PRESET_ROOM_SCHEME, preset.as_str());
                    if spec != expected && spec != preset.as_str() {
                        return Err(format!(
                            "profile: `bake.room_spec` = `{spec}` disagrees with the room \
                             section's `{expected}`"
                        ));
                    }
                } else {
                    return Err(format!(
                        "profile: `bake.room_spec` = `{spec}` but the room section selects no \
                         room"
                    ));
                }
            }
        }

        // The canonical loader validates the whole Plus recipe before it
        // commits; a field the controls would clamp must not enter through a
        // profile. SABOTAGE (env-gated, test-only) skips this so the
        // out-of-range test must fail.
        if !profile_sabotage("ABRAS_SABOTAGE_PROFILE_SKIP_PLUS_VALIDATE") {
            staged
                .plus
                .validate()
                .map_err(|e| format!("profile: engine.plus_cfg: {e}"))?;
        }

        // One home per value: the Plus snapshot no longer carries copies.
        staged.plus.sofa = None;
        staged.plus.sofa_itd_radius_m = None;
        staged.plus.sofa_source_radius_m = None;
        staged.plus.masked_magls = false;

        *self = staged;
        if !unknown.is_empty() {
            notes.push(format!(
                "ignored {} unknown profile key(s): {}",
                unknown.len(),
                unknown.join(", ")
            ));
        }
        Ok(notes.join("; "))
    }

    /// The `abras-config/1` session sidecar a GUI Save writes.
    ///
    /// This is the user-visible settings snapshot. The `engine`, `head`, `room`,
    /// `bake` and `scan` sections are exactly the ones [`Settings::profile_json`]
    /// writes for a `abras-profile/2` — same keys, same hashes, same
    /// normalization — so a config and a profile cannot disagree about a value
    /// they share; loading feeds those sections back through
    /// [`Settings::apply_profile_json`]. The config-only sections carry the rest
    /// of what a render depends on:
    ///
    /// - `profile` — profile directory, Bake's SOFA-export toggle and HUTUBS CSV;
    ///   the profile *name* is the top-level `name`, as in a profile.
    /// - `output` — container, FLAC level, depth, dither, metadata/overwrite/SHA.
    /// - `true_peak` — TP ratio, limiter trim/attack/release/link/ceiling/
    ///   lookahead/detector/style/clip/DC knobs, transducer profile and the
    ///   operator's driver calibration.
    /// - `mastering` — `UpmixCfg`, `EnhanceCfg`, `UnmaskCfg` snapshots.
    /// - `resample` — target rate, input depth/dither, soxr precision, cheby.
    /// - `ir` — calibration file, gain type, wet/dry, partition sizes, length.
    /// - `advanced` — committed channel order (`mask::format_order` text; `""` is
    ///   the decoder's own order), render block, queue depth, stream.
    ///
    /// Deliberately not persisted:
    ///
    /// - `inputs`, `use_out_dir`, `out_dir`, `recursive` — the batch queue and
    ///   its destination are chosen per session.
    /// - `threads` — machine capacity, not a session value.
    /// - `order_text` and `scan_dng_text` — editor buffers; the committed
    ///   `advanced.order` / `scan.dng` are persisted and the text is rebuilt.
    /// - `plus.use_cuda` and `plus.cuda_tensor_precision` are written inside
    ///   `engine.plus_cfg` (they are part of `PlusCfg`) but never applied on
    ///   load, exactly like [`Settings::apply_profile_json`]: they describe the
    ///   machine. The personalization copies inside `PlusCfg` (`sofa`, both
    ///   radii, `masked_magls`, `room_preset`, `room_quality`) are normalized to
    ///   their single homes in `head.*`/`room.*`, again matching the profile
    ///   writer.
    ///
    /// The write is atomic: the JSON goes to a same-directory temporary file
    /// that is synced and then renamed over `path`; a failed save removes the
    /// temporary. An unknown key on load is ignored, the policy
    /// [`Settings::apply_profile_json`] already applies to a profile. Like
    /// [`Settings::profile_json`], the save refuses a state no later load could
    /// apply without guessing (a 3D panel whose head is missing or ambiguous, or
    /// a selected asset that does not exist).
    pub fn save_config(&self, path: &Path) -> Result<(), String> {
        self.save_to_path(path, true)
            .map_err(|error| error.to_string())
    }

    /// Save this session as a `abras-config/1` bundle at an explicit path.
    ///
    /// The Save button writes the fixed `<profile_dir>/abras-config.json`; this
    /// is the Save-As entry point for a path the operator chooses. Refuses an
    /// existing destination unless `overwrite` is true, creates a missing
    /// parent directory, and writes atomically (same-directory temporary plus
    /// `rename`), so a failed save leaves any previous file untouched.
    pub fn save_to_path(&self, path: &Path, overwrite: bool) -> Result<(), BundleError> {
        let value = self
            .config_json()
            .map_err(|message| BundleError::Refused { message })?;
        // SABOTAGE (env-gated, test-only): write to the old fixed config
        // location instead of the requested path, so the arbitrary-path test
        // can be shown red.
        let target = if profile_sabotage("ABRAS_SABOTAGE_SETTINGS_PINNED_PATH") {
            if self.profile_dir.as_os_str().is_empty() {
                return Err(BundleError::Refused {
                    message: "config: choose a profiles folder before saving".to_string(),
                });
            }
            self.profile_dir.join("abras-config.json")
        } else {
            path.to_path_buf()
        };
        write_bundle_value(&target, &value, "config", overwrite)
    }

    /// Load a `abras-config/1` bundle from an explicit path.
    ///
    /// Relative asset paths inside the document resolve against the file's own
    /// directory. Typed variants distinguish a missing file, malformed JSON
    /// (with serde's line and column), a foreign schema, and a well-formed
    /// document whose contents were refused. [`Settings::load_config`] routes
    /// here whenever the caller passes the file's own directory, which is what
    /// the wired Load button does.
    pub fn load_from_path(path: &Path) -> Result<Settings, BundleError> {
        let base_dir = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        Self::load_config_typed(path, base_dir)
    }

    /// The `abras-config/1` document for this panel (no I/O).
    fn config_json(&self) -> Result<serde_json::Value, String> {
        let profile = self.profile_json(self.profile_name.as_str(), None, None, None)?;
        let mut root = match profile {
            serde_json::Value::Object(map) => map,
            _ => return Err("config: profile_json did not return an object".to_string()),
        };
        // The `hptf` section is live persistence: every key written here has a
        // reader — the HP TF tab's selectors, the bake action, the tuner's
        // canal-gain preference, the provenance row, and the measured-subject
        // section's `HutubsSubset` consumer (H5b).
        let hptf_optional_path = |path: &Path| -> serde_json::Value {
            if path.as_os_str().is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::json!(path.display().to_string())
            }
        };
        root.insert(
            "hptf".into(),
            serde_json::json!({
                "processing": self.hptf_processing.json(),
                "target_curve": hptf_optional_path(&self.hptf_target_curve),
                "target_selection": self.hptf_target_selection,
                "target_policy": self.hptf_target_policy.as_str(),
                "iso226_playback_phon": self.hptf_iso226_playback_phon,
                "iso226_reference_phon": self.hptf_iso226_reference_phon,
                "canal_gain_db": self.hptf_canal_gain_db,
                "stand_to_ear": self.hptf_stand_to_ear.json(),
                "last_bake": hptf_optional_path(&self.hptf_last_bake),
                "dataset_dir": hptf_optional_path(&self.hptf_dataset_dir),
                "chosen_subject": if self.hptf_chosen_subject.is_empty() {
                    serde_json::Value::Null
                } else {
                    serde_json::json!(self.hptf_chosen_subject)
                },
            }),
        );
        root.insert("schema".into(), serde_json::json!(CONFIG_SCHEMA));
        root.insert(
            "profile".into(),
            serde_json::json!({
                "dir": self.profile_dir.display().to_string(),
                "bake_export_sofa": self.bake_export_sofa,
                "hutubs_csv": self.hutubs_csv.display().to_string(),
                "sidecar_path": self.profile_sidecar_path,
            }),
        );
        root.insert(
            "output".into(),
            serde_json::json!({
                "format": match self.format {
                    Format::Flac => "flac",
                    Format::Wav => "wav",
                },
                "flac_level": self.flac_level,
                "depth": self.depth,
                "dither": self.dither,
                "copy_metadata": self.copy_metadata,
                "overwrite": self.overwrite,
                "sha256": self.sha256,
            }),
        );
        root.insert(
            "true_peak".into(),
            serde_json::json!({
                "ratio": self.tp_ratio,
                "limiter": self.limiter,
                "setpoint_db": self.setpoint_db,
                "gain_db": self.gain_db,
                "attack_ms": self.attack_ms,
                "release_ms": self.release_ms,
                "link_transient_pct": self.link_transient_pct,
                "link_release_pct": self.link_release_pct,
                "ceiling_db": self.ceiling_db,
                "lookahead_ms": self.lookahead_ms,
                "limit_ratio": self.limit_ratio,
                "limit_style": self.limit_style,
                "limit_clip_db": self.limit_clip_db,
                "dc_block": self.dc_block,
                "transducer": self.transducer,
                "transducer_calibration": self.transducer_calibration,
            }),
        );
        root.insert(
            "mastering".into(),
            serde_json::json!({
                "upmix": &self.upmix,
                "enhance": &self.enhance,
                "unmask": &self.unmask,
                "vbe": &self.vbe,
                "retinex": &self.retinex,
            }),
        );
        root.insert(
            "resample".into(),
            serde_json::json!({
                "rate": self.rate,
                "depth": self.resample_depth,
                "use_depth": self.use_resample_depth,
                "precision": self.precision,
                "dither": self.resample_dither,
                "cheby": self.cheby,
            }),
        );
        root.insert(
            "ir".into(),
            serde_json::json!({
                "enabled": self.ir,
                "file": self.ir_file.display().to_string(),
                "norm": self.ir_norm,
                "gtype": self.ir_gtype,
                "wet": self.ir_wet,
                "dry": self.ir_dry,
                "use_dry": self.use_ir_dry,
                "minp": self.ir_minp,
                "maxp": self.ir_maxp,
                "length": self.ir_length,
            }),
        );
        root.insert("xtc".into(), self.xtc.to_json());
        root.insert(
            "advanced".into(),
            serde_json::json!({
                "order": self.order.as_ref().map(|order| mask::format_order(order)),
                "block": self.block,
                "queue_blocks": self.queue_blocks,
                "stream": self.stream,
            }),
        );
        root.insert(
            "meters".into(),
            serde_json::json!({
                "ppm_type": ppm_type_tag(self.meter_ppm_type),
                "hold": meter_hold_tag(self.meter_hold),
                "scale": meter_scale_tag(self.meter_scale),
            }),
        );
        Ok(serde_json::Value::Object(root))
    }

    /// Load a `abras-config/1` sidecar, all-or-nothing.
    ///
    /// `base_dir` is the config file's own directory: relative asset, profile,
    /// IR, HUTUBS and scan paths resolve against it, absolute paths are used as
    /// is — the same rule [`Settings::apply_profile_json`] applies to a profile.
    /// The returned [`Settings`] starts from [`Settings::default`], so the
    /// session fields the config does not persist (batch queue, output
    /// destination, worker count) come back at their defaults; everything the
    /// config does carry is restored. Unknown keys are ignored, matching the
    /// profile loader's policy. A schema other than [`CONFIG_SCHEMA`], invalid
    /// JSON, or a wrong-typed value is refused.
    ///
    /// When `base_dir` is the file's own directory (the wired Load button
    /// passes exactly that), this is [`Settings::load_from_path`]; a caller
    /// rooting a config's assets elsewhere keeps the explicit-base form.
    pub fn load_config(path: &Path, base_dir: &Path) -> Result<Settings, String> {
        let derived = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let loaded = if derived == base_dir {
            Self::load_from_path(path)
        } else {
            Self::load_config_typed(path, base_dir)
        };
        loaded.map_err(|error| error.to_string())
    }

    /// Typed core of [`Settings::load_config`], with an explicit `base_dir`.
    fn load_config_typed(path: &Path, base_dir: &Path) -> Result<Settings, BundleError> {
        let value = read_bundle_json(path, "config")?;
        let found = value
            .get("schema")
            .and_then(|schema| schema.as_str())
            .map(str::to_string);
        // SABOTAGE (env-gated, test-only): skip the typed pre-check so the
        // schema-mismatch test sees `Refused` instead of `SchemaMismatch`.
        if !profile_sabotage("ABRAS_SABOTAGE_SETTINGS_SCHEMA")
            && found.as_deref() != Some(CONFIG_SCHEMA)
        {
            return Err(BundleError::SchemaMismatch {
                kind: "config",
                path: path.to_path_buf(),
                found,
                expected: CONFIG_SCHEMA,
            });
        }
        Self::apply_config_json(&value, base_dir)
            .map_err(|message| BundleError::Refused { message })
    }

    /// Apply a parsed `abras-config/1` document to a fresh [`Settings`].
    fn apply_config_json(value: &serde_json::Value, base_dir: &Path) -> Result<Settings, String> {
        let root = value
            .as_object()
            .ok_or_else(|| "config: the top level must be a JSON object".to_string())?;
        match root.get("schema").and_then(|schema| schema.as_str()) {
            Some(CONFIG_SCHEMA) => {}
            other => {
                return Err(format!(
                    "config: schema `{}` is not {CONFIG_SCHEMA}",
                    other.unwrap_or("<missing>")
                ));
            }
        }
        // The profile-shaped view is the section set `apply_profile_json` reads
        // and `profile_json` writes; unknown keys inside it keep that loader's
        // ignore policy.
        let mut profile = serde_json::Map::new();
        profile.insert("schema".into(), serde_json::json!(PROFILE_SCHEMA));
        for key in ["engine", "head", "room", "bake", "scan"] {
            if let Some(section) = root.get(key) {
                profile.insert(key.to_string(), section.clone());
            }
        }
        let mut staged = Settings::default();
        staged.apply_profile_json(&serde_json::Value::Object(profile), base_dir)?;
        if let Some(name) = root.get("name") {
            staged.profile_name = name
                .as_str()
                .ok_or_else(|| "config: `name` must be a string".to_string())?
                .to_string();
        }
        if let Some(profile) = config_object(root, "profile")? {
            if let Some(dir) = config_str(profile, "dir", "profile")?
                && !dir.is_empty()
            {
                staged.profile_dir = resolve_asset_path(dir, base_dir);
            }
            if let Some(bake_export_sofa) = config_bool(profile, "bake_export_sofa", "profile")? {
                staged.bake_export_sofa = bake_export_sofa;
            }
            if let Some(csv) = config_str(profile, "hutubs_csv", "profile")? {
                staged.hutubs_csv = config_path_from(csv, base_dir);
            }
            if let Some(sidecar) = config_str(profile, "sidecar_path", "profile")? {
                // SABOTAGE (env-gated, test-only): ignore the persisted G5
                // sidecar path, so its round-trip test goes red.
                if !profile_sabotage("ABRAS_SABOTAGE_SETTINGS_IGNORE_PROFILE_SIDECAR_PATH") {
                    staged.profile_sidecar_path =
                        config_path_from(sidecar, base_dir).display().to_string();
                }
            }
        }
        if let Some(output) = config_object(root, "output")? {
            if let Some(format) = config_str(output, "format", "output")? {
                staged.format = match format {
                    "flac" => Format::Flac,
                    "wav" => Format::Wav,
                    other => {
                        return Err(format!(
                            "config: unknown `output.format` `{other}`; expected `flac` or `wav`"
                        ));
                    }
                };
            }
            if let Some(level) = config_u64(output, "flac_level", "output")? {
                let level = u32::try_from(level).map_err(|_| {
                    format!("config: `output.flac_level` {level} is outside 0..=12")
                })?;
                if level > 12 {
                    return Err(format!(
                        "config: `output.flac_level` {level} is outside 0..=12"
                    ));
                }
                staged.flac_level = level;
            }
            if let Some(depth) = output.get("depth") {
                staged.depth = serde_json::from_value(depth.clone())
                    .map_err(|e| format!("config: `output.depth`: {e}"))?;
            }
            if let Some(dither) = output.get("dither") {
                staged.dither = serde_json::from_value(dither.clone())
                    .map_err(|e| format!("config: `output.dither`: {e}"))?;
            }
            if let Some(copy_metadata) = config_bool(output, "copy_metadata", "output")? {
                staged.copy_metadata = copy_metadata;
            }
            if let Some(overwrite) = config_bool(output, "overwrite", "output")? {
                staged.overwrite = overwrite;
            }
            if let Some(sha256) = config_bool(output, "sha256", "output")? {
                staged.sha256 = sha256;
            }
        }
        if let Some(tp) = config_object(root, "true_peak")? {
            if let Some(ratio) = tp.get("ratio") {
                staged.tp_ratio = serde_json::from_value(ratio.clone())
                    .map_err(|e| format!("config: `true_peak.ratio`: {e}"))?;
            }
            if let Some(limiter) = config_bool(tp, "limiter", "true_peak")? {
                staged.limiter = limiter;
            }
            if let Some(setpoint) = tp.get("setpoint_db") {
                staged.setpoint_db = if setpoint.is_null() {
                    None
                } else {
                    Some(setpoint.as_f64().ok_or_else(|| {
                        format!(
                            "config: `true_peak.setpoint_db` must be a number or null, found \
                             {setpoint}"
                        )
                    })?)
                };
            }
            for (key, slot) in [
                ("gain_db", &mut staged.gain_db),
                ("attack_ms", &mut staged.attack_ms),
                ("release_ms", &mut staged.release_ms),
                ("link_transient_pct", &mut staged.link_transient_pct),
                ("link_release_pct", &mut staged.link_release_pct),
                ("ceiling_db", &mut staged.ceiling_db),
                ("lookahead_ms", &mut staged.lookahead_ms),
                ("limit_clip_db", &mut staged.limit_clip_db),
            ] {
                if let Some(value) = config_f64(tp, key, "true_peak")? {
                    *slot = value;
                }
            }
            if let Some(limit_ratio) = tp.get("limit_ratio") {
                staged.limit_ratio = if limit_ratio.is_null() {
                    None
                } else {
                    Some(
                        serde_json::from_value(limit_ratio.clone())
                            .map_err(|e| format!("config: `true_peak.limit_ratio`: {e}"))?,
                    )
                };
            }
            if let Some(style) = tp.get("limit_style") {
                staged.limit_style = serde_json::from_value(style.clone())
                    .map_err(|e| format!("config: `true_peak.limit_style`: {e}"))?;
            }
            if let Some(dc_block) = config_bool(tp, "dc_block", "true_peak")? {
                staged.dc_block = dc_block;
            }
            if let Some(transducer) = tp.get("transducer") {
                staged.transducer = serde_json::from_value(transducer.clone())
                    .map_err(|e| format!("config: `true_peak.transducer`: {e}"))?;
            }
            if let Some(calibration) = tp.get("transducer_calibration") {
                // SABOTAGE (env-gated, test-only): ignore the persisted
                // calibration, so its round-trip test goes red.
                if !profile_sabotage("ABRAS_SABOTAGE_SETTINGS_IGNORE_CALIBRATION") {
                    staged.transducer_calibration = serde_json::from_value(calibration.clone())
                        .map_err(|e| format!("config: `true_peak.transducer_calibration`: {e}"))?;
                }
            }
            // A config written before the calibration existed leaves the
            // defaults in place (staged starts from Settings::default()).
        }
        if let Some(mastering) = config_object(root, "mastering")? {
            if let Some(upmix) = mastering.get("upmix") {
                staged.upmix = serde_json::from_value(upmix.clone())
                    .map_err(|e| format!("config: `mastering.upmix`: {e}"))?;
            }
            if let Some(enhance) = mastering.get("enhance") {
                staged.enhance = serde_json::from_value(enhance.clone())
                    .map_err(|e| format!("config: `mastering.enhance`: {e}"))?;
            }
            if let Some(unmask) = mastering.get("unmask") {
                staged.unmask = serde_json::from_value(unmask.clone())
                    .map_err(|e| format!("config: `mastering.unmask`: {e}"))?;
            }
            if let Some(vbe) = mastering.get("vbe") {
                // SABOTAGE (env-gated, test-only): ignore the config's
                // authoritative VBE block, so its round-trip test reds.
                if !profile_sabotage("ABRAS_SABOTAGE_SETTINGS_IGNORE_VBE") {
                    staged.vbe = serde_json::from_value(vbe.clone())
                        .map_err(|e| format!("config: `mastering.vbe`: {e}"))?;
                }
            }
            if let Some(retinex) = mastering.get("retinex") {
                // SABOTAGE (env-gated, test-only): ignore the config's
                // authoritative Retinex block, so its round-trip test reds.
                if !profile_sabotage("ABRAS_SABOTAGE_SETTINGS_IGNORE_RETINEX") {
                    staged.retinex = serde_json::from_value(retinex.clone())
                        .map_err(|e| format!("config: `mastering.retinex`: {e}"))?;
                }
            }
        }
        let engine_rate = root
            .get("engine")
            .and_then(|engine| engine.get("sample_rate_hz"))
            .and_then(|rate| rate.as_u64());
        if let Some(resample) = config_object(root, "resample")? {
            if let Some(rate) = config_u64(resample, "rate", "resample")? {
                if let Some(engine_rate) = engine_rate
                    && rate != engine_rate
                {
                    return Err(format!(
                        "config: `engine.sample_rate_hz` = {engine_rate} and `resample.rate` \
                             = {rate} disagree; engine.* is the single home for the resample \
                             target"
                    ));
                }
                let rate = u32::try_from(rate)
                    .ok()
                    .filter(|rate| *rate > 0)
                    .ok_or_else(|| {
                        format!(
                            "config: `resample.rate` must be a positive 32-bit rate, found {rate}"
                        )
                    })?;
                staged.rate = rate;
            }
            if let Some(depth) = resample.get("depth") {
                staged.resample_depth = serde_json::from_value(depth.clone())
                    .map_err(|e| format!("config: `resample.depth`: {e}"))?;
            }
            if let Some(use_depth) = config_bool(resample, "use_depth", "resample")? {
                staged.use_resample_depth = use_depth;
            }
            if let Some(precision) = config_f64(resample, "precision", "resample")? {
                if !(15.0..=33.0).contains(&precision) {
                    return Err(format!(
                        "config: `resample.precision` {precision} is outside 15..=33"
                    ));
                }
                staged.precision = precision;
            }
            if let Some(dither) = resample.get("dither") {
                staged.resample_dither = serde_json::from_value(dither.clone())
                    .map_err(|e| format!("config: `resample.dither`: {e}"))?;
            }
            if let Some(cheby) = config_bool(resample, "cheby", "resample")? {
                staged.cheby = cheby;
            }
        }
        if let Some(ir) = config_object(root, "ir")? {
            if let Some(enabled) = config_bool(ir, "enabled", "ir")? {
                staged.ir = enabled;
            }
            if let Some(file) = config_path(ir, "file", "ir", base_dir)? {
                staged.ir_file = file;
            }
            if let Some(norm) = config_f64(ir, "norm", "ir")? {
                staged.ir_norm = norm;
            }
            if let Some(gtype) = ir.get("gtype") {
                staged.ir_gtype = if gtype.is_null() {
                    None
                } else {
                    Some(
                        serde_json::from_value(gtype.clone())
                            .map_err(|e| format!("config: `ir.gtype`: {e}"))?,
                    )
                };
            }
            if let Some(wet) = config_f64(ir, "wet", "ir")? {
                staged.ir_wet = wet;
            }
            if let Some(dry) = config_f64(ir, "dry", "ir")? {
                staged.ir_dry = dry;
            }
            if let Some(use_dry) = config_bool(ir, "use_dry", "ir")? {
                staged.use_ir_dry = use_dry;
            }
            if let Some(minp) = config_u64(ir, "minp", "ir")? {
                staged.ir_minp = u32::try_from(minp)
                    .map_err(|_| format!("config: `ir.minp` {minp} is not a 32-bit value"))?;
            }
            if let Some(maxp) = config_u64(ir, "maxp", "ir")? {
                staged.ir_maxp = u32::try_from(maxp)
                    .map_err(|_| format!("config: `ir.maxp` {maxp} is not a 32-bit value"))?;
            }
            if let Some(length) = config_f64(ir, "length", "ir")? {
                staged.ir_length = length;
            }
        }
        if let Some(advanced) = config_object(root, "advanced")? {
            if let Some(order) = config_str(advanced, "order", "advanced")? {
                staged.order_text = order.to_string();
                staged.apply_order_text()?;
            }
            if let Some(block) = config_u64(advanced, "block", "advanced")? {
                if !(u64::from(BLOCK_MIN)..=u64::from(BLOCK_MAX)).contains(&block) {
                    return Err(format!(
                        "config: `advanced.block` {block} is outside {BLOCK_MIN}..={BLOCK_MAX}"
                    ));
                }
                // Sabotage: skip this restore so the re-save cannot match the
                // first save; the round-trip test must fail.
                if !profile_sabotage("ABRAS_SABOTAGE_CONFIG_SKIP_RESTORE") {
                    staged.block = block as u32;
                }
            }
            if let Some(queue) = config_u64(advanced, "queue_blocks", "advanced")? {
                if !(u64::from(QUEUE_MIN)..=u64::from(QUEUE_MAX)).contains(&queue) {
                    return Err(format!(
                        "config: `advanced.queue_blocks` {queue} is outside \
                         {QUEUE_MIN}..={QUEUE_MAX}"
                    ));
                }
                staged.queue_blocks = queue as u32;
            }
            if let Some(stream) = config_u64(advanced, "stream", "advanced")? {
                staged.stream = u32::try_from(stream).map_err(|_| {
                    format!("config: `advanced.stream` {stream} is not a 32-bit value")
                })?;
            }
        }
        if let Some(meters) = config_object(root, "meters")? {
            if let Some(tag) = config_str(meters, "ppm_type", "meters")? {
                staged.meter_ppm_type = ppm_type_from_tag(tag).ok_or_else(|| {
                    format!(
                        "config: unknown `meters.ppm_type` `{tag}`; expected `I`, `II` or `fast`"
                    )
                })?;
            }
            if let Some(tag) = config_str(meters, "hold", "meters")? {
                staged.meter_hold = meter_hold_from_tag(tag).ok_or_else(|| {
                    format!("config: unknown `meters.hold` `{tag}`; expected `1.5s` or `infinite`")
                })?;
            }
            if let Some(tag) = config_str(meters, "scale", "meters")? {
                staged.meter_scale = meter_scale_from_tag(tag).ok_or_else(|| {
                    format!(
                        "config: unknown `meters.scale` `{tag}`; expected `rack`, `full` or `legacy`"
                    )
                })?;
            }
        }
        if let Some(scan) = config_object(root, "scan")? {
            staged.scan_dng_text = match scan.get("dng") {
                None => String::new(),
                Some(serde_json::Value::Array(items)) => {
                    let mut paths = Vec::with_capacity(items.len());
                    for item in items {
                        paths.push(
                            item.as_str()
                                .ok_or_else(|| {
                                    "config: `scan.dng` must be an array of strings".to_string()
                                })?
                                .to_string(),
                        );
                    }
                    paths.join("\n")
                }
                Some(other) => {
                    return Err(format!(
                        "config: `scan.dng` must be an array of strings, found {other}"
                    ));
                }
            };
            staged.scan_ref_opcodes =
                config_path(scan, "ref_opcodes", "scan", base_dir)?.unwrap_or_default();
            staged.scan_burst = config_path(scan, "burst", "scan", base_dir)?.unwrap_or_default();
            staged.scan_sofa_out =
                config_path(scan, "sofa_out", "scan", base_dir)?.unwrap_or_default();
            staged.scan_sofa_out_dir =
                config_path(scan, "sofa_out_dir", "scan", base_dir)?.unwrap_or_default();
            staged.scan_out = config_path(scan, "out", "scan", base_dir)?.unwrap_or_default();
            staged.scan_anchor = match config_str(scan, "anchor", "scan")? {
                Some(anchor) => parse_scan_anchor(anchor)?,
                None => ScanAnchor::default(),
            };
            staged.scan_anchor_mm =
                config_f64(scan, "anchor_mm", "scan")?.unwrap_or(SCAN_ANCHOR_MM_DEFAULT);
            staged.scan_card_corners = config_str(scan, "card_corners", "scan")?
                .unwrap_or_default()
                .to_string();
            staged.scan_max_edge_mm =
                config_f64(scan, "max_edge_mm", "scan")?.unwrap_or(SCAN_MAX_EDGE_MM_DEFAULT);
            staged.scan_remesh_max_faces = match config_u64(scan, "remesh_max_faces", "scan")? {
                Some(faces) => usize::try_from(faces)
                    .ok()
                    .filter(|faces| *faces > 0)
                    .ok_or_else(|| {
                        format!("config: `scan.remesh_max_faces` {faces} must be positive")
                    })?,
                None => abras_core::bem::DEFAULT_MAX_REMESH_FACES,
            };
            staged.scan_grid_res = match config_u64(scan, "grid_res", "scan")? {
                Some(grid) => usize::try_from(grid)
                    .ok()
                    .filter(|grid| (SCAN_GRID_RES_MIN..=SCAN_GRID_RES_MAX).contains(grid))
                    .ok_or_else(|| {
                        format!(
                            "config: `scan.grid_res` must be in \
                             {SCAN_GRID_RES_MIN}..={SCAN_GRID_RES_MAX}"
                        )
                    })?,
                None => SCAN_GRID_RES_DEFAULT,
            };
            staged.scan_top_k = match config_u64(scan, "top_k", "scan")? {
                Some(k) => usize::try_from(k)
                    .ok()
                    .filter(|k| (SCAN_TOP_K_MIN..=SCAN_TOP_K_MAX).contains(k))
                    .ok_or_else(|| {
                        format!(
                            "config: `scan.top_k` must be in \
                             {SCAN_TOP_K_MIN}..={SCAN_TOP_K_MAX}"
                        )
                    })?,
                None => SCAN_TOP_K_DEFAULT,
            };
            if let Some(atmosphere) = config_object(scan, "atmosphere")? {
                let mut loaded = staged.scan_atmosphere;
                if let Some(value) = config_f64(atmosphere, "temp_c", "scan.atmosphere")? {
                    loaded.temp_c = value;
                }
                if let Some(value) = config_f64(atmosphere, "rh_pct", "scan.atmosphere")? {
                    loaded.rh_pct = value;
                }
                if let Some(value) = config_f64(atmosphere, "co2_ppm", "scan.atmosphere")? {
                    loaded.co2_ppm = value;
                }
                if let Some(value) = config_f64(atmosphere, "pressure_kpa", "scan.atmosphere")? {
                    loaded.pressure_kpa = value;
                }
                loaded
                    .validate()
                    .map_err(|error| format!("config: scan.atmosphere: {error}"))?;
                staged.scan_atmosphere = loaded;
            }
            staged.scan_match_hutubs = config_bool(scan, "match_hutubs", "scan")?.unwrap_or(false);
            staged.scan_cuda = config_bool(scan, "cuda", "scan")?.unwrap_or(false);
            if let Some(precision) = config_str(scan, "cuda_precision", "scan")? {
                // The scan section writes the CLI spelling (`nvfp4`), not the
                // serde variant name, so parse it the way `--cuda-precision` does.
                staged.scan_cuda_precision =
                    CudaTensorPrecision::parse(precision).ok_or_else(|| {
                        format!("config: unknown `scan.cuda_precision` `{precision}`")
                    })?;
            }
        }
        if let Some(hptf) = config_object(root, "hptf")? {
            if let Some(processing) = config_object(hptf, "processing")? {
                staged.hptf_processing.apply_json(processing)?;
            }
            if let Some(target) = config_path(hptf, "target_curve", "hptf", base_dir)? {
                staged.hptf_target_curve = target;
            }
            if let Some(selection) = config_str(hptf, "target_selection", "hptf")? {
                // The selection is the picker's token, not a render contract
                // (that is `hptf.target_curve`): a missing or unknown value
                // falls back to the KB5000_7 default instead of refusing the
                // whole config, while a wrong-typed value is still refused by
                // `config_str` naming the key. Aliases of a bundled recipe
                // canonicalise to the key the picker can select.
                staged.hptf_target_selection = canonical_target_selection(selection);
            }
            if let Some(policy) = config_str(hptf, "target_policy", "hptf")? {
                staged.hptf_target_policy =
                    HptfTargetPolicyCfg::parse(policy).ok_or_else(|| {
                        format!(
                            "config: unknown `hptf.target_policy` `{policy}`; expected \
                             flat or iso226"
                        )
                    })?;
            }
            for (key, field) in [
                (
                    "iso226_playback_phon",
                    &mut staged.hptf_iso226_playback_phon,
                ),
                (
                    "iso226_reference_phon",
                    &mut staged.hptf_iso226_reference_phon,
                ),
            ] {
                if let Some(phon) = config_f64(hptf, key, "hptf")? {
                    if !(abras_core::equal_loudness::ISO226_MIN_PHON
                        ..=abras_core::equal_loudness::ISO226_MAX_PHON)
                        .contains(&phon)
                    {
                        return Err(format!(
                            "config: `hptf.{key}` {phon} is outside the ISO 226 span \
                             {}..={} phon",
                            abras_core::equal_loudness::ISO226_MIN_PHON,
                            abras_core::equal_loudness::ISO226_MAX_PHON
                        ));
                    }
                    *field = phon;
                }
            }
            if let Some(gain) = config_f64(hptf, "canal_gain_db", "hptf")? {
                if !gain.is_finite() {
                    return Err(format!(
                        "config: `hptf.canal_gain_db` must be finite, found {gain}"
                    ));
                }
                staged.hptf_canal_gain_db = Some(gain);
            }
            if let Some(stand_to_ear) = config_object(hptf, "stand_to_ear")? {
                staged.hptf_stand_to_ear.apply_json(stand_to_ear)?;
            }
            if let Some(last) = config_path(hptf, "last_bake", "hptf", base_dir)? {
                staged.hptf_last_bake = last;
            }
            if let Some(dir) = config_path(hptf, "dataset_dir", "hptf", base_dir)? {
                staged.hptf_dataset_dir = dir;
            }
            if let Some(subject) = config_str(hptf, "chosen_subject", "hptf")? {
                staged.hptf_chosen_subject = subject.to_string();
            }
        }
        // The config-level `xtc` section is authoritative over the profile-shaped
        // `engine.xtc` (which `apply_profile_json` already applied): a config
        // always writes both, and the section is the one that also records Off.
        if let Some(xtc) = root.get("xtc") {
            staged.xtc = XtcSettings::from_json(xtc, "config", "xtc")?;
        }
        Ok(staged)
    }

    /// The measured head SOFA the HP TF bake reads, or `None`.
    ///
    /// The corrected H4 surface points at [`Settings::sofa`] — the measured
    /// head set the render chain loads — not `ir.file`, which is the
    /// convolution IR *wav*. The bake action's typed refusal names
    /// `head.sofa.path`, the config key this value comes from.
    #[must_use]
    pub fn hptf_head_sofa(&self) -> Option<&Path> {
        (!self.sofa.as_os_str().is_empty()).then_some(self.sofa.as_path())
    }

    /// `hptf.target_curve` as a path, or `None` when the key is absent/`null`.
    #[must_use]
    pub fn hptf_target_curve_path(&self) -> Option<&Path> {
        (!self.hptf_target_curve.as_os_str().is_empty()).then_some(self.hptf_target_curve.as_path())
    }

    /// The `Regime2Config.target_policy` this session names.
    ///
    /// `flat` returns `None`, which is the exact pre-wiring bake path;
    /// `iso226` validates the persisted phon pair through the core and returns
    /// the policy on the flat diffuse-field basis. An out-of-range level is a
    /// typed refusal naming the key, never a silently clamped policy.
    pub fn hptf_target_policy(&self) -> Result<Option<HptfTargetPolicy>, String> {
        match self.hptf_target_policy {
            HptfTargetPolicyCfg::Flat => Ok(None),
            HptfTargetPolicyCfg::Iso226 => HptfTargetPolicy::new(
                TargetBasis::FlatDiffuseField,
                self.hptf_iso226_playback_phon,
                self.hptf_iso226_reference_phon,
            )
            .map(Some)
            .map_err(|e| format!("`hptf.target_policy` iso226: {e}")),
        }
    }

    /// DNG paths typed into the Scan section, one per line.
    #[must_use]
    pub fn scan_dng_paths(&self) -> Vec<PathBuf> {
        self.scan_dng_text
            .lines()
            .flat_map(|l| l.split(';'))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    }

    /// Validate one per-ear landmark seed file, mirroring `load_landmark_seeds`
    /// in the scan CLI.
    ///
    /// The seeds are **manual** frame-0 pixel coordinates: no detector exists, so a
    /// file claiming automatic landmarks would be lying. The schema is
    /// `{"ear":"left","landmarks_uv":[[u,v] x 11]}` with normalized UVs in
    /// [`EAR_LANDMARK_NAMES`] order.
    pub fn validate_landmark_seeds(
        path: &std::path::Path,
        side: &str,
    ) -> Result<[[f64; 2]; 11], String> {
        if path.as_os_str().is_empty() {
            return Err(format!("{side} ear landmark seeds: no file chosen"));
        }
        let text = std::fs::read_to_string(path).map_err(|e| {
            format!(
                "{side} ear landmark seeds `{}`: cannot read the file: {e}",
                path.display()
            )
        })?;
        let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
            format!(
                "{side} ear landmark seeds `{}`: invalid JSON: {e}",
                path.display()
            )
        })?;
        let object = value.as_object().ok_or_else(|| {
            format!(
                "{side} ear landmark seeds `{}`: the top level must be a JSON object",
                path.display()
            )
        })?;
        match object.get("ear").and_then(|v| v.as_str()) {
            Some(declared) if declared == side => {}
            Some(declared) => {
                return Err(format!(
                    "{side} ear landmark seeds `{}`: the file declares ear `{declared}` but \
                     this is the {side} landmark file",
                    path.display()
                ));
            }
            None => {
                return Err(format!(
                    "{side} ear landmark seeds `{}`: missing string field `ear`",
                    path.display()
                ));
            }
        }
        let pairs = object
            .get("landmarks_uv")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                format!(
                    "{side} ear landmark seeds `{}`: missing array field `landmarks_uv`",
                    path.display()
                )
            })?;
        if pairs.len() != 11 {
            return Err(format!(
                "{side} ear landmark seeds `{}`: `landmarks_uv` has {} pairs, expected 11",
                path.display(),
                pairs.len()
            ));
        }
        let mut seeds = [[0.0_f64; 2]; 11];
        for (i, pair) in pairs.iter().enumerate() {
            let uv = pair.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
                format!(
                    "{side} ear landmark seeds `{}`: `landmarks_uv[{i}]` ({}) is not a [u,v] \
                     pair",
                    path.display(),
                    EAR_LANDMARK_NAMES[i]
                )
            })?;
            let (u, v) = (uv[0].as_f64(), uv[1].as_f64());
            match (u, v) {
                (Some(u), Some(v)) if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) => {
                    seeds[i] = [u, v];
                }
                _ => {
                    return Err(format!(
                        "{side} ear landmark seeds `{}`: `landmarks_uv[{i}]` ({}) is \
                         [{}, {}], but both values must be normalized to 0..=1",
                        path.display(),
                        EAR_LANDMARK_NAMES[i],
                        u.map(|x| format!("{x}")).unwrap_or_else(|| "?".into()),
                        v.map(|x| format!("{x}")).unwrap_or_else(|| "?".into()),
                    ));
                }
            }
        }
        Ok(seeds)
    }

    /// The ear-graft mode's argument vector: paired per-ear bursts, two landmark
    /// seed files and the HUTUBS skull dimensions in millimetres.
    pub fn ear_graft_args(&self) -> Result<Vec<String>, String> {
        if self.ear_left_burst.as_os_str().is_empty() || self.ear_right_burst.as_os_str().is_empty()
        {
            return Err("ear graft needs both --left-burst and --right-burst".to_string());
        }
        if self.ear_left_burst == self.ear_right_burst {
            return Err(
                "the left and right bursts are the same directory; each ear needs its own \
                 capture, otherwise one pinna is grafted onto both sides"
                    .to_string(),
            );
        }
        for (flag, v, lo, hi) in [
            (
                "--head-width-mm",
                self.ear_head_width_mm,
                EAR_HEAD_WIDTH_MIN_MM,
                EAR_HEAD_WIDTH_MAX_MM,
            ),
            (
                "--head-height-mm",
                self.ear_head_height_mm,
                EAR_HEAD_HEIGHT_MIN_MM,
                EAR_HEAD_HEIGHT_MAX_MM,
            ),
            (
                "--head-depth-mm",
                self.ear_head_depth_mm,
                EAR_HEAD_DEPTH_MIN_MM,
                EAR_HEAD_DEPTH_MAX_MM,
            ),
        ] {
            if !(v.is_finite() && (lo..=hi).contains(&v)) {
                return Err(format!(
                    "{flag} {v} mm is outside the CLI's {lo}-{hi} mm HUTUBS envelope; the \
                     value is millimetres here, not centimetres"
                ));
            }
        }
        if !(EAR_GRID_MIN..=EAR_GRID_MAX).contains(&self.ear_grid_res) {
            return Err(format!(
                "--grid-res must be {EAR_GRID_MIN}..={EAR_GRID_MAX} in the ear-graft mode"
            ));
        }
        if self.scan_out.as_os_str().is_empty() {
            return Err("ear graft needs an output .obj path".to_string());
        }
        if self.scan_match_hutubs || !self.scan_sofa_out.as_os_str().is_empty() {
            return Err(
                "the ear-graft mode writes a head mesh, not HRIRs: --match-hutubs/--sofa-out \
                 belong to the single-capture path (the CLI returns before grafting when \
                 --match-hutubs has no --dng/--burst)"
                    .to_string(),
            );
        }
        // Content is validated on import and again by `problems()` at run start; the
        // per-frame command preview only needs the files to exist. The automatic
        // detector reads no seed files, so they are not required — and the CLI
        // refuses the seed flags beside `--auto-landmarks`.
        if !self.ear_auto_landmarks {
            for (side, path) in [
                ("left", &self.ear_left_landmarks),
                ("right", &self.ear_right_landmarks),
            ] {
                if !path.is_file() {
                    return Err(format!(
                        "{side} ear landmark seeds `{}` does not exist",
                        path.display()
                    ));
                }
            }
        }
        let mut a = Vec::new();
        if self.ear_auto_landmarks {
            a.push("--auto-landmarks".into());
        }
        let mut push = |flag: &str, value: String| {
            a.push(flag.to_string());
            a.push(value);
        };
        push("--left-burst", self.ear_left_burst.display().to_string());
        push("--right-burst", self.ear_right_burst.display().to_string());
        if !self.ear_auto_landmarks {
            push(
                "--left-landmarks",
                self.ear_left_landmarks.display().to_string(),
            );
            push(
                "--right-landmarks",
                self.ear_right_landmarks.display().to_string(),
            );
        }
        push("--head-width-mm", format!("{}", self.ear_head_width_mm));
        push("--head-height-mm", format!("{}", self.ear_head_height_mm));
        push("--head-depth-mm", format!("{}", self.ear_head_depth_mm));
        a.push("--anchor".into());
        a.push(self.scan_anchor.as_str().into());
        if self.scan_anchor.uses_anchor_mm() {
            a.push("--anchor-mm".into());
            a.push(format!("{}", self.scan_anchor_mm));
        }
        // The ear path still reconstructs per-ear bursts through the same frame-0
        // anchor refinement, so manual card clicks apply here too.
        if !self.scan_card_corners.trim().is_empty() && self.scan_anchor.is_payment_card() {
            a.push("--card-corners".into());
            a.push(self.scan_card_corners.trim().to_string());
        }
        if !self.scan_ref_opcodes.as_os_str().is_empty() {
            a.push("--ref-opcodes".into());
            a.push(self.scan_ref_opcodes.display().to_string());
        }
        a.extend(self.scan_atmosphere_args()?);
        a.push("--grid-res".into());
        a.push(self.ear_grid_res.to_string());
        a.push("--out".into());
        a.push(self.scan_out.display().to_string());
        if self.scan_cuda {
            a.push("--cuda".into());
            a.push("--cuda-precision".into());
            a.push(self.scan_cuda_precision.as_str().into());
        }
        Ok(a)
    }

    /// The four atmosphere flags, emitted only when they differ from the core
    /// default. `AtmosphereCfg::validate` runs first, so an out-of-range value
    /// (typed into a `DragValue`, or loaded from a hand-edited config) refuses
    /// the command instead of producing an `abras-scan` invocation the CLI's
    /// parsers would reject.
    fn scan_atmosphere_args(&self) -> Result<Vec<String>, String> {
        let atmosphere = &self.scan_atmosphere;
        atmosphere
            .validate()
            .map_err(|error| format!("scan atmosphere: {error}"))?;
        let default = AtmosphereCfg::default();
        // SABOTAGE (env-gated, test-only): emit every atmosphere flag even at
        // the core default, so `scan_atmosphere_flags_are_emitted_only_when_non_default`
        // goes red. Production never sets the switch.
        let force = crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_SCAN_ATMOSPHERE");
        let mut a = Vec::new();
        for (flag, value, default_value) in [
            ("--room-temp-c", atmosphere.temp_c, default.temp_c),
            ("--room-rh", atmosphere.rh_pct, default.rh_pct),
            ("--co2-ppm", atmosphere.co2_ppm, default.co2_ppm),
            (
                "--room-pressure-kpa",
                atmosphere.pressure_kpa,
                default.pressure_kpa,
            ),
        ] {
            if value != default_value || force {
                a.push(flag.to_string());
                a.push(format!("{value}"));
            }
        }
        Ok(a)
    }

    /// The exact `abras-scan` argument vector the panel describes.
    ///
    /// Kept as data rather than a shell string so the preview can be copied and
    /// the same vector can be handed to `Command::args` unchanged.
    pub fn scan_args(&self) -> Result<Vec<String>, String> {
        if self.use_ear_graft {
            return self.ear_graft_args();
        }
        let dngs = self.scan_dng_paths();
        if dngs.is_empty() && self.scan_burst.as_os_str().is_empty() {
            return Err("scan needs at least one DNG path or a burst directory".to_string());
        }
        if !(self.scan_anchor_mm.is_finite() && self.scan_anchor_mm > 0.0) {
            return Err("scan anchor size must be a positive length in mm".to_string());
        }
        if !(self.scan_max_edge_mm.is_finite() && self.scan_max_edge_mm > 0.0) {
            return Err("scan max edge must be a positive length in mm".to_string());
        }
        if !(SCAN_GRID_RES_MIN..=SCAN_GRID_RES_MAX).contains(&self.scan_grid_res) {
            return Err(format!(
                "scan grid resolution must be {SCAN_GRID_RES_MIN}..={SCAN_GRID_RES_MAX}"
            ));
        }
        if self.scan_out.as_os_str().is_empty() {
            return Err("scan output .obj path is required".to_string());
        }
        if !self.scan_sofa_out.as_os_str().is_empty() && !self.scan_match_hutubs {
            return Err("scan --sofa-out requires the HUTUBS match".to_string());
        }
        if !self.scan_sofa_out_dir.as_os_str().is_empty() && !self.scan_match_hutubs {
            return Err("scan --sofa-out-dir requires the HUTUBS match".to_string());
        }
        if !(SCAN_TOP_K_MIN..=SCAN_TOP_K_MAX).contains(&self.scan_top_k) {
            return Err(format!(
                "scan --top-k must be {SCAN_TOP_K_MIN}..={SCAN_TOP_K_MAX} (the HUTUBS table \
                 has 96 subjects)"
            ));
        }
        let mut a: Vec<String> = Vec::new();
        for p in &dngs {
            a.push("--dng".into());
            a.push(p.display().to_string());
        }
        if !self.scan_ref_opcodes.as_os_str().is_empty() {
            a.push("--ref-opcodes".into());
            a.push(self.scan_ref_opcodes.display().to_string());
        }
        if !self.scan_burst.as_os_str().is_empty() {
            a.push("--burst".into());
            a.push(self.scan_burst.display().to_string());
        }
        a.push("--anchor".into());
        a.push(self.scan_anchor.as_str().into());
        if self.scan_anchor.uses_anchor_mm() {
            a.push("--anchor-mm".into());
            a.push(format!("{}", self.scan_anchor_mm));
        }
        if !self.scan_card_corners.trim().is_empty() && self.scan_anchor.is_payment_card() {
            a.push("--card-corners".into());
            a.push(self.scan_card_corners.trim().to_string());
        }
        a.extend(self.scan_atmosphere_args()?);
        if self.scan_match_hutubs {
            a.push("--match-hutubs".into());
            if !self.hutubs_csv.as_os_str().is_empty() {
                a.push("--hutubs-csv".into());
                a.push(self.hutubs_csv.display().to_string());
            }
            if self.use_head_circ {
                a.push("--head-circ-cm".into());
                a.push(format!("{}", self.head_circ_cm));
            }
            if self.use_head_width {
                a.push("--head-width-cm".into());
                a.push(format!("{}", self.head_width_cm));
            }
        }
        a.push("--max-edge-mm".into());
        a.push(format!("{}", self.scan_max_edge_mm));
        a.push("--remesh-max-faces".into());
        a.push(self.scan_remesh_max_faces.to_string());
        a.push("--grid-res".into());
        a.push(self.scan_grid_res.to_string());
        a.push("--out".into());
        a.push(self.scan_out.display().to_string());
        if !self.scan_sofa_out.as_os_str().is_empty() {
            a.push("--sofa-out".into());
            a.push(self.scan_sofa_out.display().to_string());
        }
        if !self.scan_sofa_out_dir.as_os_str().is_empty() {
            a.push("--sofa-out-dir".into());
            a.push(self.scan_sofa_out_dir.display().to_string());
            a.push("--top-k".into());
            a.push(self.scan_top_k.to_string());
        }
        if self.scan_cuda {
            a.push("--cuda".into());
            a.push("--cuda-precision".into());
            a.push(self.scan_cuda_precision.as_str().into());
        }
        Ok(a)
    }

    /// A copy-pasteable shell rendering of [`Self::scan_args`].
    ///
    /// Every argument outside a conservative POSIX-safe set is single-quoted, so
    /// a path holding `$`, `;`, `&`, `#`, an asterisk or a quote is copied as
    /// data instead of being expanded or executed by the shell.
    pub fn scan_command_preview(&self) -> Result<String, String> {
        let args = self.scan_args()?;
        let mut s = String::from("abras-scan");
        for a in args {
            s.push(' ');
            s.push_str(&shell_quote(&a));
        }
        Ok(s)
    }

    /// `None` when the queue can start; otherwise the reasons, one per line, in
    /// the order a person would want to fix them.
    ///
    /// These are the cases that would otherwise fail halfway through a batch,
    /// after the first file has already burned a few minutes.
    pub fn problems(&self, caps: &Caps) -> Vec<String> {
        let mut p = Vec::new();
        if self.inputs.is_empty() {
            p.push("Nothing queued — add a file or a folder.".to_string());
        }
        let missing: Vec<PathBuf> = self
            .inputs
            .iter()
            .filter(|i| !i.exists())
            .cloned()
            .collect();
        if !missing.is_empty() {
            p.push(format!(
                "{} queued path(s) no longer exist, e.g. {}",
                missing.len(),
                missing[0].display()
            ));
        }
        if self.use_out_dir && !self.out_dir.is_dir() {
            p.push(format!(
                "output folder {} is not a folder",
                self.out_dir.display()
            ));
        }
        if self.resample && !caps.can_resample() {
            p.push(
                "Resample is on but this ffmpeg has no libsoxr — turn it off, or install \
                 an ffmpeg built with --enable-libsoxr."
                    .to_string(),
            );
        }
        if self.ir && !caps.afir {
            p.push("IR calibration is on but this ffmpeg has no `afir` filter.".to_string());
        }
        if self.ir && self.ir_file.as_os_str().is_empty() {
            p.push("IR calibration is on but no IR file is chosen.".to_string());
        } else if self.ir && !self.ir_file.is_file() {
            p.push(format!(
                "IR file {} does not exist.",
                self.ir_file.display()
            ));
        }
        if self.depth == BitDepth::S24 && self.format == Format::Flac && !caps.flac24 {
            p.push(
                "This ffmpeg failed the 24-bit FLAC check (see the capabilities window). \
                 Choose 16-bit FLAC, or WAV for 24/32-bit and float."
                    .to_string(),
            );
        }
        if self.ir && !(self.ir_norm >= -1.0 && self.ir_norm <= 2.0) {
            p.push("IR `irnorm` must be between -1 and 2.".to_string());
        }
        if self.ir && (self.ir_minp == 0 || self.ir_maxp < self.ir_minp) {
            p.push("IR partition size needs 0 < minp <= maxp.".to_string());
        }
        if self.block < BLOCK_MIN || self.block > BLOCK_MAX {
            p.push(format!(
                "Block size must be between {BLOCK_MIN} and {BLOCK_MAX} frames."
            ));
        }
        if self.queue_blocks < QUEUE_MIN || self.queue_blocks > QUEUE_MAX {
            p.push(format!(
                "Queue depth must be between {QUEUE_MIN} and {QUEUE_MAX} blocks."
            ));
        }
        if self.format == Format::Flac && self.flac_level > 12 {
            p.push("FLAC level is 0..=12 (ffmpeg's encoder; 12 is smallest).".to_string());
        }
        if self.format == Format::Flac
            && matches!(self.depth, BitDepth::S32 | BitDepth::F32 | BitDepth::F64)
        {
            p.push(
                "FLAC carries 16- or 24-bit integers only. Use WAV for 32-bit or float."
                    .to_string(),
            );
        }
        if self.use_resample_depth && self.resample_depth.is_float() {
            p.push(format!(
                "Resample target {} makes the intermediate float — the point of the \
                 resample step is to land on integer samples. {}",
                self.resample_depth.label(),
                BitDepth::quantize_note()
            ));
        }
        if self.resample && self.resample_dither.is_in_app_only() {
            p.push(format!(
                "Resample dither '{}' is an in-app output quantizer only (choose it on the Output tab, not Resample).",
                self.resample_dither.label()
            ));
        }
        p.extend(self.xtc.problems(self));
        if self.engine.uses_plus()
            && let Err(e) = self.plus.validate()
        {
            p.push(format!("Normal renderer: {e}"));
        }
        if self.engine.uses_rooms() && self.use_room_json && !self.room_json.is_file() {
            p.push(format!(
                "Room JSON {} does not exist.",
                self.room_json.display()
            ));
        }
        if self.engine.uses_personalization() {
            if self.use_head_mesh && !self.head_mesh.is_file() {
                p.push(format!(
                    "Head mesh {} does not exist (expected .obj or .ply).",
                    self.head_mesh.display()
                ));
            } else if self.use_head_mesh {
                let ext_ok = self
                    .head_mesh
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| {
                        e.eq_ignore_ascii_case("obj") || e.eq_ignore_ascii_case("ply")
                    });
                if !ext_ok {
                    p.push(format!(
                        "Head mesh {} must be a Wavefront .obj or a .ply file — the two \
                         formats the CLI and the FMM-BEM staging path accept.",
                        self.head_mesh.display()
                    ));
                }
            }
            // `pipeline::render_file` refuses these combinations before the
            // encoder exists; saying so here means the run never starts.
            if self.use_sofa && self.use_head_mesh {
                p.push(
                    "SOFA and the 3D head mesh are mutually exclusive head models — \
                     drop one (they are two different measured/synthesized heads)."
                        .to_string(),
                );
            }
            if self.use_sofa {
                if self.sofa.as_os_str().is_empty() {
                    p.push("Measured SOFA is on but no .sofa file is chosen.".to_string());
                } else if !self.sofa.is_file() {
                    p.push(format!(
                        "Measured SOFA {} does not exist.",
                        self.sofa.display()
                    ));
                }
            } else if self.masked_magls {
                p.push(
                    "Masked MagLS needs a measured SOFA head: the paper mask is applied \
                     to the measured-set MagLS decoder."
                        .to_string(),
                );
            }
            for (on, mm, flag) in [
                (
                    self.use_sofa_itd_radius,
                    self.sofa_itd_radius_mm,
                    "--sofa-itd-radius-mm",
                ),
                (
                    self.use_sofa_source_radius,
                    self.sofa_source_radius_mm,
                    "--sofa-source-radius-mm",
                ),
            ] {
                if on
                    && !(mm.is_finite() && (SOFA_RADIUS_MIN_MM..=SOFA_RADIUS_MAX_MM).contains(&mm))
                {
                    p.push(format!(
                        "{flag} must be in {SOFA_RADIUS_MIN_MM}..={SOFA_RADIUS_MAX_MM} mm \
                         (got {mm}); it is the effective head radius the measured ITD is \
                         rescaled to."
                    ));
                }
            }
            if self.use_ear_graft {
                for (side, dir) in [
                    ("left", &self.ear_left_burst),
                    ("right", &self.ear_right_burst),
                ] {
                    if !dir.is_dir() {
                        p.push(format!(
                            "Ear graft: the {side} burst directory {} does not exist.",
                            dir.display()
                        ));
                    }
                }
                if self.ear_left_burst == self.ear_right_burst {
                    p.push(
                        "Ear graft: the left and right bursts are the same directory — each \
                         ear needs its own capture."
                            .to_string(),
                    );
                }
                for (side, path) in [
                    ("left", &self.ear_left_landmarks),
                    ("right", &self.ear_right_landmarks),
                ] {
                    if let Err(e) = Self::validate_landmark_seeds(path, side) {
                        p.push(format!("Ear graft: {e}"));
                    }
                }
                for (flag, v, lo, hi) in [
                    (
                        "--head-width-mm",
                        self.ear_head_width_mm,
                        EAR_HEAD_WIDTH_MIN_MM,
                        EAR_HEAD_WIDTH_MAX_MM,
                    ),
                    (
                        "--head-height-mm",
                        self.ear_head_height_mm,
                        EAR_HEAD_HEIGHT_MIN_MM,
                        EAR_HEAD_HEIGHT_MAX_MM,
                    ),
                    (
                        "--head-depth-mm",
                        self.ear_head_depth_mm,
                        EAR_HEAD_DEPTH_MIN_MM,
                        EAR_HEAD_DEPTH_MAX_MM,
                    ),
                ] {
                    if !(v.is_finite() && (lo..=hi).contains(&v)) {
                        p.push(format!(
                            "Ear graft: {flag} {v} mm is outside the CLI's {lo}-{hi} mm \
                             envelope (millimetres, not centimetres)."
                        ));
                    }
                }
                if !(EAR_GRID_MIN..=EAR_GRID_MAX).contains(&self.ear_grid_res) {
                    p.push(format!(
                        "Ear graft: grid resolution must be {EAR_GRID_MIN}..={EAR_GRID_MAX}."
                    ));
                }
                if self.scan_out.as_os_str().is_empty() {
                    p.push("Ear graft needs an output .obj path.".to_string());
                }
                if self.scan_match_hutubs || !self.scan_sofa_out.as_os_str().is_empty() {
                    p.push(
                        "Ear graft writes a head mesh, not HRIRs: turn off the HUTUBS match / \
                         SOFA export (the CLI returns before grafting when --match-hutubs has \
                         no --dng/--burst)."
                            .to_string(),
                    );
                }
            }
        }
        let cfg = self.render_cfg();
        if let Err(e) = cfg.out.validate(caps) {
            let msg = e.to_string();
            // Avoid duplicating format/depth messages already pushed above.
            if !p.iter().any(|existing| {
                (existing.contains("24-bit FLAC") && msg.contains("24-bit FLAC"))
                    || (existing.contains("FLAC carries")
                        && (msg.contains("FLAC is integer-only") || msg.contains("32-bit FLAC")))
                    || (existing.contains("FLAC level") && msg.contains("FLAC compression level"))
            }) {
                p.push(msg);
            }
        }
        if cfg.limiter.enable
            && let Err(e) = cfg.limiter.validate()
        {
            p.push(format!("Limiter: {e}"));
        }
        if let Err(e) = cfg.upmix.validate() {
            p.push(format!("PAE Upmix: {e}"));
        }
        // The pipeline's own refusal rules, stated here so the run never starts
        // down a path that `check_upmix_mode` will reject for a stereo source.
        if self.upmix.enable && self.upmix.layout == UpmixLayout::Hoa7 {
            if self.upmix.mode == UpmixMode::Legacy {
                p.push(
                    "Upmix layout hoa7 is the order-7 binaural path: the legacy engine \
                     emits a 7.1 bed and ignores the layout. Choose exact-itu or \
                     immersive-3d."
                        .to_string(),
                );
            }
            if self.engine.uses_plus()
                && (self.room != RoomChoice::Anechoic
                    || (self.use_room_json && !self.room_json.as_os_str().is_empty()))
            {
                p.push(
                    "Upmix layout hoa7 is anechoic-only: it decodes straight to binaural \
                     and does not run the Normal room renderer. Pick Anechoic, or use the \
                     7.1.4 / 9.1.6 layout for a room render."
                        .to_string(),
                );
            }
        }
        if let Err(e) = cfg.enhance.validate() {
            p.push(format!("STN Enhance: {e}"));
        }
        if let Err(e) = cfg.unmask.validate() {
            p.push(format!("Unmask EQ: {e}"));
        }
        // Ranges only: the band-top check is sample-rate dependent and the queue
        // may mix rates, so the pipeline validates it at each file's real rate.
        if let Err(e) = cfg.vbe.validate(48_000) {
            p.push(format!("VBE: {e}"));
        }
        if let Err(e) = cfg.retinex.validate() {
            p.push(format!("Retinex: {e}"));
        }
        if let Err(e) = self.hptf_stand_to_ear.cfg() {
            p.push(format!("HpTF stand->ear: {e}"));
        }
        p
    }

    /// Peak memory a single file can hold, for the label next to the queue depth.
    pub fn peak_bytes_per_file(&self) -> u64 {
        // f64 interleaved, `queue_blocks` in flight, plus the same again for the
        // encode side: this is the bound `RenderCfg::queue_blocks` documents.
        (self.block as u64) * (self.queue_blocks as u64) * 8 * 12 * 2
    }

    /// Parse [`Self::order_text`], leaving it untouched if it does not parse.
    /// Returns an error message the panel shows in place of the text box.
    pub fn apply_order_text(&mut self) -> Result<(), String> {
        let t = self.order_text.trim();
        if t.is_empty() {
            self.order = None;
            return Ok(());
        }
        // A named layout is shorthand for its whole channel list. `7.1.4` is the
        // one that matters here: its four heights cannot live in the legacy field.
        if let Some((_, speakers)) = mask::named_layouts()
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(t))
        {
            self.order = Some(speakers.iter().map(|s| s.slot()).collect());
            return Ok(());
        }
        let mut out = Vec::new();
        for part in t.split([',', ' ', ';', '|']) {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let s = Slot::parse(p).ok_or_else(|| {
                format!(
                    "'{p}' is not a channel name. Known: {}",
                    mask::format_order(&Slot::ALL_22)
                )
            })?;
            out.push(s);
        }
        if out.is_empty() {
            return Err("Channel order is empty.".to_string());
        }
        if !mask::is_downmixable(&out) {
            return Err(format!(
                "{} has no front left and right pair, so nothing can be downmixed",
                mask::format_order(&out)
            ));
        }
        self.order = Some(out);
        Ok(())
    }
}

/// Test-only perturbation switch: unset, `0`, or anything but an explicit
/// `1`/`true` keeps the real check.
///
/// One name per profile invariant, so a test can be shown red without editing the
/// tree (the sabotage rule): `ABRAS_SABOTAGE_PROFILE_ALLOW_V1`,
/// `..._FORCE_MODE`, `..._SKIP_HASH`, `..._SKIP_CONFLICT`, `..._RATE_ALWAYS`,
/// `..._SCAN_ALWAYS`, `..._BAKE_SPEC`, `..._SKIP_BRIR` (omit the install's
/// `bake.assets.brir`), `..._HEAD_SOURCE_REQUIRED`, `..._OBJ_ONLY`,
/// `..._KEEP_STALE_HEAD`, `..._CUSTOM_SNAPSHOT_ALLOW`, `..._BAKE_LEGACY_REFUSE`,
/// `ABRAS_SABOTAGE_PROFILE_PLUS_MERGE_IGNORED` (fill unstated `plus_cfg`
/// tunables from serde's Studio default instead of the stated preset),
/// `ABRAS_SABOTAGE_XTC_GUI_CASE_FOLD` (accept trimmed/case-folded XTC tokens
/// the core loader refuses), `ABRAS_SABOTAGE_GUI_LAYOUT_CASE_EXACT` (refuse
/// `engine.layout` spellings the core accepts case-insensitively),
/// `ABRAS_SABOTAGE_GUI_NESTED_UNKNOWN_SKIP` (stop counting unknown
/// `xtc`/`vbe`/`retinex`/`atmosphere` sub-keys),
/// `ABRAS_SABOTAGE_GUI_VBE_RATE_NOMINAL` (validate `engine.vbe` at the
/// hard-coded 48 kHz nominal instead of the bundle's stated rate),
/// `ABRAS_SABOTAGE_GUI_MACHINE_KNOB_NOT_IGNORED` (omit the stated
/// `engine.plus_cfg` machine knobs from the ignored-key note),
/// `ABRAS_SABOTAGE_GUI_EAR_GRAFT_ROUNDTRIP` (omit the written
/// `head.ear_graft` block, so the ear-graft round-trip goes red),
/// `ABRAS_SABOTAGE_SETTINGS_ROOM_PRESET_STRICT` (restore the exact-only
/// `room.preset` rule, dropping the anechoic switches and `cinema-hall`),
/// `ABRAS_SABOTAGE_SETTINGS_TARGET_SELECTION_RAW` (accept any resolvable
/// catalogue spelling in `hptf.target_selection` verbatim instead of
/// canonicalising to the picker's vocabulary),
/// `ABRAS_SABOTAGE_CONFIG_SKIP_RESTORE` (drop one config restore assignment),
/// `ABRAS_SABOTAGE_SETTINGS_PINNED_PATH` (write a config to the old
/// `<profile_dir>/abras-config.json` location instead of the requested path),
/// `ABRAS_SABOTAGE_SETTINGS_IGNORE_CALIBRATION` (skip the persisted transducer
/// calibration on load, so its round-trip goes red),
/// `ABRAS_SABOTAGE_SETTINGS_NONATOMIC` (truncate the destination before the
/// temporary-file write, so a failed save destroys the old file),
/// `ABRAS_SABOTAGE_SETTINGS_OVERWRITE` (replace an existing destination even
/// when the caller passed `overwrite = false`),
/// `ABRAS_SABOTAGE_SETTINGS_SCHEMA` (skip the typed schema pre-check, so a
/// foreign document surfaces as a content refusal),
/// `ABRAS_SABOTAGE_SETTINGS_LENIENT_JSON` (treat invalid JSON as an empty
/// document, so a malformed bundle surfaces as a schema mismatch),
/// `ABRAS_SABOTAGE_ENGINE_PANEL_MERGE` (show the Plus universal panel for 3D),
/// `ABRAS_SABOTAGE_DESCRIBE_IGNORE_JSON` (describe the preset while a room JSON
/// renders), `ABRAS_SABOTAGE_DESCRIBE_IGNORE_LAYOUT` (describe the upmix by mode
/// alone, ignoring the layout), `ABRAS_SABOTAGE_GUI_SHELL_QUOTE` (paste the scan
/// preview's words bare).
///
/// Each switch is read at most once per process and cached; a sabotage leg runs
/// in a fresh process by design. The read is gated on `test` or the non-default
/// `test-support` feature, so a default release build compiles it out and
/// returns `false`. The profile-keys levers below route through per-lever Form C
/// pairs so their literals leave the default release as well.
fn profile_sabotage(name: &str) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        static FLAGS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<String, bool>>,
        > = std::sync::OnceLock::new();
        let flags = FLAGS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut flags = flags.lock().unwrap_or_else(|poison| poison.into_inner());
        *flags.entry(name.to_string()).or_insert_with(|| {
            matches!(
                std::env::var(name).ok().as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = name;
        false
    }
}

// Form C levers: the reader and its literal exist only in unit-test and
// `test-support` builds. The default release compiles the `false` twin, so
// neither the environment read nor the name survives in the shipped binary.
// Unit tests exercise the readers via `cargo test -p abras-gui --bin abras-gui`;
// the presence audit builds with `--features test-support`.
#[cfg(any(test, feature = "test-support"))]
fn xtc_gui_case_fold_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_XTC_GUI_CASE_FOLD")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn xtc_gui_case_fold_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn gui_layout_case_exact_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_GUI_LAYOUT_CASE_EXACT")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn gui_layout_case_exact_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn profile_plus_merge_ignored_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_PROFILE_PLUS_MERGE_IGNORED")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn profile_plus_merge_ignored_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn gui_machine_knob_not_ignored_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_GUI_MACHINE_KNOB_NOT_IGNORED")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn gui_machine_knob_not_ignored_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn gui_ear_graft_roundtrip_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_GUI_EAR_GRAFT_ROUNDTRIP")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn gui_ear_graft_roundtrip_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn gui_nested_unknown_skip_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_GUI_NESTED_UNKNOWN_SKIP")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn gui_nested_unknown_skip_sabotage() -> bool {
    false
}

#[cfg(any(test, feature = "test-support"))]
fn gui_vbe_rate_nominal_sabotage() -> bool {
    profile_sabotage("ABRAS_SABOTAGE_GUI_VBE_RATE_NOMINAL")
}

#[cfg(not(any(test, feature = "test-support")))]
#[inline]
fn gui_vbe_rate_nominal_sabotage() -> bool {
    false
}

/// Quote one word for a POSIX shell command line: safe words stay bare, anything
/// else is single-quoted, and an embedded `'` becomes `'\''`. The scan preview is
/// data a person may paste, never a command this app runs: nothing inside the
/// quotes is expanded, and an empty word becomes `''` rather than vanishing.
fn shell_quote(arg: &str) -> String {
    if profile_sabotage("ABRAS_SABOTAGE_GUI_SHELL_QUOTE") {
        return arg.to_string();
    }
    let safe = !arg.is_empty()
        && arg.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'_' | b'.' | b'/' | b':' | b'=' | b'@' | b'%' | b'+' | b',' | b'-'
                )
        });
    if safe {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

/// Count object keys that are not in `known`, appending `at.key` names.
fn count_unknown_keys(
    object: &serde_json::Map<String, serde_json::Value>,
    known: &[&str],
    at: &str,
    out: &mut Vec<String>,
) {
    for key in object.keys() {
        if !known.contains(&key.as_str()) {
            out.push(format!("{at}.{key}"));
        }
    }
}

/// Count object keys absent from a reference object (the full `PlusCfg` snapshot).
fn count_unknown_dynamic(
    object: &serde_json::Map<String, serde_json::Value>,
    known: &serde_json::Map<String, serde_json::Value>,
    at: &str,
    out: &mut Vec<String>,
) {
    for key in object.keys() {
        if !known.contains_key(key) {
            out.push(format!("{at}.{key}"));
        }
    }
}

/// Merge a stated `engine.plus_cfg` over the preset its `profile` names.
///
/// The CLI (`apply_plus_key` over `PlusCfg::from_profile`) and the daemon
/// (`bundle_dsp_tunables`) apply only the keys the document states; every
/// unstated tunable comes from the stated preset. Deserializing the block alone
/// would fill the gaps from serde's `Default` — the Studio preset — and turn a
/// partial Cinema/Pure bundle into a Studio hybrid the file never named (G1).
/// Round-tripping through the serialized preset keeps the merge reflected from
/// `PlusCfg` itself instead of a hand-maintained field list.
fn merge_plus_over_preset(
    stated: &PlusCfg,
    stated_keys: &serde_json::Map<String, serde_json::Value>,
) -> Result<PlusCfg, String> {
    let mut merged = serde_json::to_value(PlusCfg::from_profile(stated.profile)).map_err(|e| {
        format!(
            "profile: cannot represent the `{}` Plus preset: {e}",
            stated.profile.label()
        )
    })?;
    let object = merged
        .as_object_mut()
        .ok_or_else(|| "profile: the Plus preset did not serialize as a JSON object".to_string())?;
    for (key, value) in stated_keys {
        object.insert(key.clone(), value.clone());
    }
    serde_json::from_value(merged)
        .map_err(|e| format!("profile: `engine.plus_cfg` is not a valid PlusCfg: {e}"))
}

/// A required-type read: absent or `null` is `Ok(None)`, a wrong type is refused.
fn optional_str<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<&'a str>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s)),
        Some(other) => Err(format!(
            "profile: `{at}.{key}` must be a string, found {other}"
        )),
    }
}

/// A required-type number read: absent or `null` is `Ok(None)`.
fn optional_f64(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<f64>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("profile: `{at}.{key}` must be a number, found {v}")),
    }
}

/// A required-type bool read: absent or `null` is `Ok(None)`.
fn optional_bool(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<bool>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(format!(
            "profile: `{at}.{key}` must be a boolean, found {other}"
        )),
    }
}

/// Resolve a sidecar-relative asset path against the sidecar's directory.
/// Stable `abras-config/1` tags for the meter selectors.
///
/// The core enums are display types with no serde form, so the bundle names
/// them here and [`apply_config_json`] maps them back. An unknown tag is
/// refused by the loader, never defaulted; a missing `meters` section keeps the
/// shipped DEFAULT.
fn ppm_type_tag(value: PpmType) -> &'static str {
    match value {
        PpmType::I => "I",
        PpmType::Ii => "II",
        PpmType::Fast => "fast",
    }
}

fn ppm_type_from_tag(tag: &str) -> Option<PpmType> {
    match tag {
        "I" => Some(PpmType::I),
        "II" => Some(PpmType::Ii),
        "fast" => Some(PpmType::Fast),
        _ => None,
    }
}

fn meter_hold_tag(value: MeterHold) -> &'static str {
    match value {
        MeterHold::OnePointFiveSeconds => "1.5s",
        MeterHold::Infinite => "infinite",
    }
}

fn meter_hold_from_tag(tag: &str) -> Option<MeterHold> {
    match tag {
        "1.5s" => Some(MeterHold::OnePointFiveSeconds),
        "infinite" => Some(MeterHold::Infinite),
        _ => None,
    }
}

fn meter_scale_tag(value: MeterScale) -> &'static str {
    if value == MeterScale::RACK {
        "rack"
    } else if value == MeterScale::LEGACY {
        "legacy"
    } else {
        "full"
    }
}

fn meter_scale_from_tag(tag: &str) -> Option<MeterScale> {
    match tag {
        "rack" => Some(MeterScale::RACK),
        "full" => Some(MeterScale::FULL),
        "legacy" => Some(MeterScale::LEGACY),
        _ => None,
    }
}

fn resolve_asset_path(raw: &str, base_dir: &Path) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    }
}

/// Resolve one config path string: `""` is the empty (unset) path, anything
/// else follows the profile rule (relative joins `base_dir`).
fn config_path_from(raw: &str, base_dir: &Path) -> PathBuf {
    if raw.is_empty() {
        PathBuf::new()
    } else {
        resolve_asset_path(raw, base_dir)
    }
}

/// Read an optional object-valued config section; absent or `null` is `None`.
fn config_object<'a>(
    root: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<&'a serde_json::Map<String, serde_json::Value>>, String> {
    match root.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Object(object)) => Ok(Some(object)),
        Some(other) => Err(format!("config: `{key}` must be an object, found {other}")),
    }
}

/// A config string read: absent or `null` is `None`, a wrong type is refused.
fn config_str<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<&'a str>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value)),
        Some(other) => Err(format!(
            "config: `{at}.{key}` must be a string, found {other}"
        )),
    }
}

/// A config boolean read: absent or `null` is `None`.
fn config_bool(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<bool>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(format!(
            "config: `{at}.{key}` must be a boolean, found {other}"
        )),
    }
}

/// A config number read: absent or `null` is `None`.
fn config_f64(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<f64>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("config: `{at}.{key}` must be a number, found {value}")),
    }
}

/// A config non-negative-integer read: absent or `null` is `None`.
fn config_u64(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
) -> Result<Option<u64>, String> {
    match object.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            format!("config: `{at}.{key}` must be a non-negative integer, found {value}")
        }),
    }
}

/// A config path read: absent or `null` is `None`; `""` is the empty path and
/// anything else resolves against the config's directory, like a profile asset.
fn config_path(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    at: &str,
    base_dir: &Path,
) -> Result<Option<PathBuf>, String> {
    Ok(config_str(object, key, at)?.map(|raw| config_path_from(raw, base_dir)))
}

/// The inverse of [`ScanAnchor::as_str`] for a config file.
fn parse_scan_anchor(name: &str) -> Result<ScanAnchor, String> {
    match name {
        "russian-card" => Ok(ScanAnchor::RussianCard),
        "russian-card-vertical" => Ok(ScanAnchor::RussianCardVertical),
        "us-card" => Ok(ScanAnchor::UsCard),
        "us-card-vertical" => Ok(ScanAnchor::UsCardVertical),
        "eu-card" => Ok(ScanAnchor::EuCard),
        "eu-card-vertical" => Ok(ScanAnchor::EuCardVertical),
        "apriltag3" => Ok(ScanAnchor::Apriltag3),
        "charuco" => Ok(ScanAnchor::Charuco),
        other => Err(format!(
            "config: unknown `scan.anchor` `{other}`; expected one of russian-card, \
             russian-card-vertical, us-card, us-card-vertical, eu-card, eu-card-vertical, \
             apriltag3, charuco"
        )),
    }
}

/// The `room.preset` vocabulary, mirroring the core loader
/// (`profile_bundle::parse_room_preset`), the CLI (`abras`'s
/// `parse_room_preset`) and the daemon (`RoomSelection::parse`): the anechoic
/// switches, the legacy `cinema-hall` alias, then every
/// [`ShoeboxPreset::parse`] spelling.
///
/// The preset keys are one vocabulary across the CLI, the core, the daemon and
/// the GUI; this reader must not be a fourth. Before this mirror, a bundle the
/// CLI writes with `room.preset: "cinema-hall"` or `"off"` loaded in the core
/// and was refused here.
fn parse_profile_room_preset(text: &str) -> Result<RoomChoice, String> {
    // SABOTAGE (env-gated, test-only): restore the pre-fix exact-only rule so
    // `room_preset_spellings_match_the_core_and_cli` reds on every alias.
    if profile_sabotage("ABRAS_SABOTAGE_SETTINGS_ROOM_PRESET_STRICT") {
        return match text {
            "anechoic" => Ok(RoomChoice::Anechoic),
            other => ShoeboxPreset::parse(other).map(RoomChoice::Shoebox),
        };
    }
    match text.trim().to_ascii_lowercase().as_str() {
        "anechoic" | "none" | "off" => Ok(RoomChoice::Anechoic),
        // Pre-shoebox CLI alias; the shoebox parser names this room `theater`.
        "cinema-hall" => Ok(RoomChoice::Shoebox(ShoeboxPreset::TheaterStage)),
        other => ShoeboxPreset::parse(other).map(RoomChoice::Shoebox),
    }
}

/// Canonical `hptf.target_selection` token: exactly what the HP TF picker
/// offers, or the default.
///
/// The picker offers the operator's KB5000_7 baseline
/// ([`HPTF_DEFAULT_TARGET_SELECTION`]) and the bundled AutoEq recipes
/// ([`crate::hptf_ui::eq_target_plot::bundled_preset_keys`]). A persisted token
/// outside that set names a curve the picker cannot draw, and Easy Mode's bake
/// cannot resolve (the catalogue's `flat`/`harman-2018`/`beta-2024` recipes
/// need an external baseline file). Accept the catalogue's own aliases on the
/// way in — trimmed, case-insensitive, `_` folded to `-`, the same
/// normalisation `hptf_target::target_preset` applies — but store the
/// canonical key; anything else loads as the default rather than breaking the
/// whole config.
fn canonical_target_selection(text: &str) -> String {
    let key = text.trim();
    // SABOTAGE (env-gated, test-only): restore the pre-fix rule — accept any
    // resolvable catalogue spelling verbatim — so the canonicalisation test
    // reds on the alias legs.
    if profile_sabotage("ABRAS_SABOTAGE_SETTINGS_TARGET_SELECTION_RAW") {
        if key.eq_ignore_ascii_case(HPTF_DEFAULT_TARGET_SELECTION) {
            return HPTF_DEFAULT_TARGET_SELECTION.to_string();
        }
        if abras_core::hptf_target::target_preset(key).is_some() {
            return key.to_string();
        }
        return HPTF_DEFAULT_TARGET_SELECTION.to_string();
    }
    if key.is_empty() || key.eq_ignore_ascii_case(HPTF_DEFAULT_TARGET_SELECTION) {
        return HPTF_DEFAULT_TARGET_SELECTION.to_string();
    }
    let Some(preset) = abras_core::hptf_target::target_preset(key) else {
        return HPTF_DEFAULT_TARGET_SELECTION.to_string();
    };
    if crate::hptf_ui::eq_target_plot::bundled_preset_keys().contains(&preset.key) {
        return preset.key.to_string();
    }
    HPTF_DEFAULT_TARGET_SELECTION.to_string()
}

/// Write `value` to `path` atomically: pretty JSON goes to a same-directory
/// temporary file opened with `create_new`, is synced, and is renamed over
/// `path`. Every error path removes the temporary, so a failed save leaves no
/// half-written file and any previous target intact.
///
/// `kind` names the document in error messages (`"config"` or `"profile"`).
/// A parent directory that cannot be created or written is reported as
/// [`BundleError::UnwritableDirectory`]; every other I/O failure as
/// [`BundleError::WriteFailed`].
fn write_json_atomic(
    path: &Path,
    value: &serde_json::Value,
    kind: &'static str,
) -> Result<(), BundleError> {
    use std::io::Write as _;
    let mut text =
        serde_json::to_string_pretty(value).map_err(|error| BundleError::WriteFailed {
            kind,
            path: path.to_path_buf(),
            message: format!("cannot serialise the {kind}: {error}"),
        })?;
    text.push('\n');
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path.file_name().ok_or_else(|| BundleError::WriteFailed {
        kind,
        path: path.to_path_buf(),
        message: format!("{kind} path `{}` names no file", path.display()),
    })?;
    // SABOTAGE (env-gated, test-only): truncate the destination in place
    // before attempting the temporary-file write, so the atomicity test (a
    // pre-existing target in an unwritable directory) goes red: a failed save
    // loses the old file instead of leaving it untouched.
    if profile_sabotage("ABRAS_SABOTAGE_SETTINGS_NONATOMIC") {
        let _ = std::fs::File::create(path);
    }
    static NEXT_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp = parent.join(format!(
        ".{}.tmp-{}-{}",
        name.to_string_lossy(),
        std::process::id(),
        NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let written = (|| -> std::io::Result<()> {
        // `create_new` refuses a pre-existing temporary (including a symlink a
        // concurrent process might have planted at the predictable name), so
        // the write can never follow or truncate something else.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if let Err(error) = written {
        let _ = std::fs::remove_file(&tmp);
        if matches!(
            error.kind(),
            std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::NotFound
        ) {
            return Err(BundleError::UnwritableDirectory {
                path: parent.to_path_buf(),
                message: error.to_string(),
            });
        }
        return Err(BundleError::WriteFailed {
            kind,
            path: path.to_path_buf(),
            message: error.to_string(),
        });
    }
    Ok(())
}

/// Write a bundle `value` to `path`, creating a missing parent directory and
/// refusing an existing destination unless `overwrite` is true.
fn write_bundle_value(
    path: &Path,
    value: &serde_json::Value,
    kind: &'static str,
    overwrite: bool,
) -> Result<(), BundleError> {
    if path.as_os_str().is_empty() {
        return Err(BundleError::Refused {
            message: format!("{kind}: no {kind} path given"),
        });
    }
    // SABOTAGE (env-gated, test-only): ignore `overwrite = false`, so the
    // already-exists test goes red (the old target is silently replaced).
    if !overwrite && !profile_sabotage("ABRAS_SABOTAGE_SETTINGS_OVERWRITE") && path.exists() {
        return Err(BundleError::AlreadyExists {
            path: path.to_path_buf(),
        });
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        std::fs::create_dir_all(parent).map_err(|error| BundleError::UnwritableDirectory {
            path: parent.to_path_buf(),
            message: error.to_string(),
        })?;
    }
    write_json_atomic(path, value, kind)
}

/// Read and parse a bundle document.
///
/// A missing or unreadable file is [`BundleError::MissingFile`]; invalid JSON
/// is [`BundleError::MalformedJson`] carrying serde's one-based line and
/// column. An empty path is refused before any I/O.
fn read_bundle_json(path: &Path, kind: &'static str) -> Result<serde_json::Value, BundleError> {
    if path.as_os_str().is_empty() {
        return Err(BundleError::Refused {
            message: format!("{kind}: no {kind} path given"),
        });
    }
    let text = std::fs::read_to_string(path).map_err(|error| BundleError::MissingFile {
        kind,
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    // SABOTAGE (env-gated, test-only): accept invalid JSON as an empty
    // document, so the malformed-JSON test goes red (the typed variant becomes
    // a schema mismatch instead).
    if profile_sabotage("ABRAS_SABOTAGE_SETTINGS_LENIENT_JSON") {
        return Ok(serde_json::Value::Null);
    }
    serde_json::from_str(&text).map_err(|error| BundleError::MalformedJson {
        kind,
        path: path.to_path_buf(),
        line: error.line(),
        column: error.column(),
        message: error.to_string(),
    })
}

/// Lowercase hex SHA-256 of a file, or an error naming it.
fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read `{}` for its sha256: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

/// Require an existing asset whose bytes hash to the recorded digest.
///
/// A missing hash is a hard error, not a skip: the schema requires one for every
/// loaded asset, and a load that cannot prove the bytes is a load that guesses.
fn verify_asset(path: &Path, expected: Option<&str>, at: &str) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("profile: {at} `{}` does not exist", path.display()));
    }
    if profile_sabotage("ABRAS_SABOTAGE_PROFILE_SKIP_HASH") {
        return Ok(());
    }
    let expected = expected
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("profile: {at} `{}` has no sha256", path.display()))?;
    let actual = sha256_file_hex(path)?;
    if !expected.eq_ignore_ascii_case(&actual) {
        return Err(format!(
            "profile: {at} `{}`: sha256 mismatch (expected {expected}, actual {actual})",
            path.display()
        ));
    }
    Ok(())
}

/// Build provenance for the sidecar header; optional, never refused on load.
fn profile_build_provenance() -> serde_json::Value {
    let mut build = serde_json::Map::new();
    build.insert(
        "abras_version".into(),
        serde_json::json!(env!("CARGO_PKG_VERSION")),
    );
    if let Some(commit) = option_env!("ABRAS_GIT_COMMIT") {
        build.insert("git_commit".into(), serde_json::json!(commit));
    }
    build.insert(
        "target".into(),
        serde_json::json!(format!(
            "{}-{}",
            std::env::consts::ARCH,
            std::env::consts::OS
        )),
    );
    build.insert("cuda".into(), serde_json::json!(cfg!(feature = "cuda")));
    serde_json::Value::Object(build)
}

/// The self-consistency rule for a value stated in both `plus_cfg` and `head.*`:
/// equal after unit normalization, or the load names both sources and stops.
fn agree_personalization_f64(
    plus: Option<f64>,
    head: Option<f64>,
    what: &str,
) -> Result<(), String> {
    match (plus, head) {
        (None, _) => Ok(()),
        (Some(p), Some(h)) if (p - h).abs() <= 1e-12 => Ok(()),
        (Some(p), Some(h)) => Err(format!(
            "profile states {what} twice and the two disagree: {p} vs {h}; head.* is the single \
             home for a personalization value"
        )),
        (Some(p), None) => Err(format!(
            "profile states {what} in engine.plus_cfg ({p}) but the head section omits it; \
             head.* is the single home for a personalization value"
        )),
    }
}

/// A one-line summary of what a render will do, for the status bar and the log.
///
/// Deliberately written in plain words rather than filter syntax: this is the line
/// a person reads to confirm the run is what they meant before pressing Start.
pub fn describe(s: &Settings) -> String {
    describe_batch(s, None)
}

/// The recipe with the batch size, when the caller knows it.
///
/// `Batch::start` clamps workers to `min(threads, 64, files)` (`batch.rs:812`),
/// so a render of one file must not advertise eight workers. `None` states the
/// request and the clamp rule instead of inventing an applied count.
pub fn describe_batch(s: &Settings, files: Option<usize>) -> String {
    let mut v = Vec::new();
    v.push(format!(
        "{} {}{}",
        s.depth.label(),
        match s.format {
            Format::Flac => format!("FLAC -{}", s.flac_level.min(12)),
            Format::Wav => "WAV".to_string(),
        },
        if s.dither == Dither::None {
            String::new()
        } else {
            format!(" ({})", s.dither.label())
        }
    ));
    if s.resample {
        // soxr's `precision` is its internal precision in bits; the intermediate
        // sample depth is a separate choice (`aformat`), and `cheby` changes the
        // filter itself. Each must be named or the recipe hides a lossy step.
        let depth = if s.use_resample_depth {
            format!("{} intermediate", s.resample_depth.label())
        } else {
            "source intermediate".to_string()
        };
        v.push(format!(
            "soxr {} Hz @ {:.0}-bit precision, {depth}{}{}",
            s.rate,
            s.precision,
            if s.cheby { ", cheby" } else { "" },
            if s.resample_dither == Dither::None {
                " no dither".to_string()
            } else {
                format!(" {}", s.resample_dither.label())
            }
        ));
    } else {
        v.push("resampleless".to_string());
    }
    if s.ir {
        v.push(format!(
            "IR {} (irnorm={g}, wet={w})",
            s.ir_file
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "<none>".to_string()),
            g = s.ir_norm,
            w = s.ir_wet
        ));
    }
    let requested = s.threads();
    v.push(match files {
        Some(files) => {
            let applied = requested.min(64).min(files.max(1));
            if applied == requested {
                format!("{applied} threads")
            } else {
                format!("{requested} threads requested · {applied} applied (batch)")
            }
        }
        None => {
            format!("{requested} threads requested (batch applies min(threads, 64, files))")
        }
    });
    match s.engine {
        EngineMode::Plus => {
            v.push(format!("f64 Plus {}", s.plus.summary()));
            // The FDTD budget is `plus.room_quality`'s, so a room in the Plus
            // engine must be described with the quality the render will use.
            if let Some(room) = room_recipe(s) {
                v.push(room);
            }
        }
        EngineMode::ThreeD => {
            let head = if s.sofa_path().is_some() {
                "measured SOFA".to_string()
            } else if s.use_head_mesh && !s.head_mesh.as_os_str().is_empty() {
                "BEM head mesh".to_string()
            } else {
                "papers head".to_string()
            };
            let room = room_recipe(s).unwrap_or_else(|| "Anechoic (no room)".to_string());
            v.push(format!("f64 Plus 3D ({room}, {head})"))
        }
    }
    if s.upmix.enable {
        v.push(upmix_recipe(s));
    }
    if s.enhance.is_enabled() {
        v.push(s.enhance.summary());
    }
    if s.unmask.enable {
        v.push("Unmask EQ".to_string());
    }
    if s.vbe.enable && !profile_sabotage("ABRAS_SABOTAGE_DESCRIBE_IGNORE_VBE") {
        v.push(if s.vbe.is_active() {
            format!(
                "VBE {:.0} Hz · {:.0}% wet · {}-harmonic {:.1} dB/oct{}",
                s.vbe.cutoff_hz,
                s.vbe.amount * 100.0,
                s.vbe.harmonics,
                s.vbe.decay_db_oct,
                if s.vbe.original_bass < 1.0 {
                    " · original bass out"
                } else {
                    ""
                }
            )
        } else {
            // Enabled but the knobs make it inert: report the truth, because
            // this render is bit-identical to one with the stage off.
            "VBE (exact bypass)".to_string()
        });
    }
    if s.retinex.is_active() {
        v.push(s.retinex.summary());
    }
    if s.limiter && s.limit_style == LimiterStyle::Punchy {
        v.push(if s.limit_clip_db > 0.0 {
            format!("Punchy +{:.1}dB ADAA2", s.limit_clip_db)
        } else {
            "Punchy".to_string()
        });
    }
    if s.transducer != TransducerProfile::None {
        v.push(format!("assess:{}", s.transducer.as_str()));
    }
    v.join(" · ")
}

/// The VBE panel's provenance line: what the stage will do in this render.
///
/// Off is not "a stage at amount 0": the pipeline builds no VBE processor at
/// all, so the mastering tail is a bit-exact passthrough. An enabled stage
/// whose knobs make it inert (`amount = 0`, `original_bass = 1`) is named
/// separately from an active one, because the two renders differ in intent even
/// though the samples are identical. The line is derived from the same
/// [`VbeCfg`] the render consumes, so the panel cannot disagree with the file.
///
/// Sabotage: `ABRAS_SABOTAGE_VBE_STATUS_OFF=1` reports the off text for an
/// enabled stage, so `vbe_status_line_states_off_on_and_exact_bypass` reds.
pub fn vbe_status(v: &VbeCfg) -> String {
    if profile_sabotage("ABRAS_SABOTAGE_VBE_STATUS_OFF") || !v.enable {
        return "VBE off — the mastering tail is a bit-exact passthrough; the pipeline \
                builds no VBE stage."
            .to_string();
    }
    if !v.is_active() {
        return "VBE on — exact bypass (amount 0, original bass in): the stage runs but \
                returns every sample unchanged."
            .to_string();
    }
    format!(
        "VBE on — {:.0} Hz crossover, {:.0}% wet harmonic send, {}-harmonic series \
         decaying {:.1} dB/oct, original bass {:.0}%, zero latency (0 samples of PDC).",
        v.cutoff_hz,
        v.amount * 100.0,
        v.harmonics,
        v.decay_db_oct,
        v.original_bass * 100.0,
    )
}

/// The room the render will actually use, with its FDTD quality.
///
/// Mirrors `render_cfg`: an explicit `room.json` (toggle on, path set) is what
/// the pipeline resolves as the custom room and wins over the preset; otherwise
/// the chosen preset travels as a legacy `room_preset` or a `abras-preset://`
/// spec. `None` means no room (an anechoic selection).
fn room_recipe(s: &Settings) -> Option<String> {
    if !s.engine.uses_rooms() {
        return None;
    }
    if !profile_sabotage("ABRAS_SABOTAGE_DESCRIBE_IGNORE_JSON")
        && let Some(path) = s.room_json_path()
    {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        return Some(format!(
            "room JSON {name} ({})",
            s.plus.room_quality.as_str()
        ));
    }
    let preset = s.room.shoebox()?;
    Some(format!(
        "{} ({})",
        preset.label(),
        s.plus.room_quality.as_str()
    ))
}

/// What the upmixer will emit: the layout decides the bed, and the mode only
/// matters where a bed exists. `hoa7` decodes binaural and has no bed, so the
/// mode is not part of its recipe; legacy always emits 7.1 and ignores layout.
fn upmix_recipe(s: &Settings) -> String {
    if profile_sabotage("ABRAS_SABOTAGE_DESCRIBE_IGNORE_LAYOUT") {
        return match s.upmix.mode {
            UpmixMode::Legacy => "2.0→7.1 PAE".to_string(),
            UpmixMode::ExactItu => "2.0→7.1.4 exact-itu".to_string(),
            UpmixMode::Immersive3d => "2.0→3D immersive".to_string(),
        };
    }
    match (s.upmix.layout, s.upmix.mode) {
        (UpmixLayout::Hoa7, UpmixMode::Legacy) => {
            "2.0→HOA7 binaural (refused in legacy mode)".to_string()
        }
        (UpmixLayout::Hoa7, _) => "2.0→HOA7 binaural".to_string(),
        (UpmixLayout::Surround714, UpmixMode::Legacy) => "2.0→7.1 PAE".to_string(),
        (UpmixLayout::Surround714, UpmixMode::ExactItu) => "2.0→7.1.4 exact-itu".to_string(),
        (UpmixLayout::Surround714, UpmixMode::Immersive3d) => "2.0→7.1.4 3D immersive".to_string(),
        (UpmixLayout::Surround916, UpmixMode::Legacy) => {
            "2.0→7.1 PAE (legacy ignores the 9.1.6 layout)".to_string()
        }
        (UpmixLayout::Surround916, UpmixMode::ExactItu) => "2.0→9.1.6 exact-itu".to_string(),
        (UpmixLayout::Surround916, UpmixMode::Immersive3d) => "2.0→9.1.6 3D immersive".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// One scratch directory per test, unique per process and thread, removed on
    /// drop. The profile tests need real files because every asset is hashed.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "abras-gui-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create the scratch directory");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }

        fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, bytes).expect("write the scratch file");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn defaults_are_loss_neutral() {
        // The stock path must be decode -> f64 -> downmix -> encode with nothing
        // done to the samples. Any default that alters audio is a bug.
        let s = Settings::default();
        let c = s.render_cfg();
        assert!(!c.resample.enable, "no resampling by default");
        assert!(!c.ir.enable, "no convolution by default");
        assert_eq!(c.out.dither, Dither::None, "no dither by default");
        assert!(c.out.resample.is_none(), "never resample after the downmix");
        assert!(c.order.is_none(), "trust the decoder's channel order");
        assert!(!c.sha256, "hashing is opt-in, not a surprise cost");
        assert!(
            c.out.copy_metadata,
            "metadata is carried unless told otherwise"
        );
        assert!(!c.out.overwrite, "never clobber an existing file unasked");
        assert!(!c.upmix.enable, "upmix must be opt-in");
        assert!(!c.enhance.is_enabled(), "vbass/detail must be opt-in");
        assert!(!c.unmask.enable, "unmask EQ must be opt-in");
        assert_eq!(c.limiter.style, LimiterStyle::Transparent);
        assert_eq!(c.limiter.clip_drive_db, 0.0);
    }

    /// The partition pair the GUI hands the encoder without the operator
    /// touching a slider is core's default pair, not a GUI-local guess: a
    /// literal that drifts here would silently change the graph the CLI and
    /// the GUI build from the same `IrCfg`.
    #[test]
    fn the_ir_partition_defaults_are_cores_defaults() {
        let c = Settings::default().render_cfg();
        assert_eq!(c.ir.minp, IrCfg::default().minp);
        assert_eq!(c.ir.maxp, IrCfg::default().maxp);
        assert_eq!(
            (c.ir.minp, c.ir.maxp),
            (512, 4096),
            "the 512-head / 4096-tail pair the profiles were measured on"
        );
    }

    /// The object-bus batch must take the core's `input_ambisonic` path (one
    /// decode with the configured head), never a speaker-bed render of the
    /// 64-channel WAV. The routing decides the decode target: `hoa7` clears
    /// the room the core refuses; `bed-auto`/`auto` keep it for the bit-exact
    /// bed decode through the Normal renderer.
    ///
    /// `ABRAS_SABOTAGE_GUI_ATMOS_FORCE_ANECHOIC=1` restores the old forced
    /// anechoic recipe, so the bed-routing assertions red.
    #[test]
    fn ambisonic_input_batch_config_takes_the_bus_and_honours_the_routing() {
        let base = Settings {
            // Measured heads are 3D-only by the engine-mode gate.
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: PathBuf::from("/heads/measured.sofa"),
            use_room_json: true,
            room_json: PathBuf::from("/rooms/room.json"),
            ..Settings::default()
        };

        // The anechoic binaural routing clears the room; the core refuses it
        // there, so leaving it in the recipe would fail at the plan.
        let s = Settings {
            atmos_routing: AtmosRouting::Hoa7,
            ..base.clone()
        };
        let cfg = s.batch_cfg_ambisonic_input();
        assert!(
            cfg.render.input_ambisonic,
            "the order-7 bus must take the ambisonic input path"
        );
        assert_eq!(cfg.render.ambisonic_routing, AmbisonicRouting::Hoa7Binaural);
        assert_eq!(
            cfg.render.plus.room_preset,
            RoomPreset::Anechoic,
            "the HOA7 binaural routing never builds the Normal room renderer"
        );
        assert!(
            cfg.render.room_json.is_none(),
            "a room JSON must not leak into the anechoic binaural recipe"
        );
        assert_eq!(
            cfg.render.plus.sofa.as_deref(),
            Some(Path::new("/heads/measured.sofa")),
            "the configured measured head must be the one the bus is decoded with"
        );
        assert_eq!(
            cfg.render.out.format,
            s.render_cfg().out.format,
            "the output format still comes from the session settings"
        );

        // The bed routing keeps the room: decoding to the bed and running the
        // Normal renderer is the point of the mode.
        let s = Settings {
            atmos_routing: AtmosRouting::BedAuto,
            ..base.clone()
        };
        let cfg = s.batch_cfg_ambisonic_input();
        assert_eq!(cfg.render.ambisonic_routing, AmbisonicRouting::BedAuto);
        assert_eq!(
            cfg.render.room_json.as_deref(),
            Some(Path::new("/rooms/room.json")),
            "the bed routing must not silently force the room anechoic"
        );

        // `Auto` follows the room: the same selection selects the bed.
        let s = Settings {
            atmos_routing: AtmosRouting::Auto,
            ..base
        };
        let cfg = s.batch_cfg_ambisonic_input();
        assert_eq!(cfg.render.ambisonic_routing, AmbisonicRouting::Auto);
        assert_eq!(
            cfg.render.room_json.as_deref(),
            Some(Path::new("/rooms/room.json")),
            "auto + room is the bed render, not the anechoic decode"
        );
    }

    /// The object-bus routing round-trips through the profile/config engine
    /// statement; an absent key keeps the historical `Auto`.
    ///
    /// `ABRAS_SABOTAGE_GUI_ATMOS_ROUTING_ROUNDTRIP=1` writes `auto` over the
    /// live selection, so the round-trip assertion reds.
    #[test]
    fn atmos_routing_round_trips_through_the_profile_engine_statement() {
        let mut s = Settings {
            atmos_routing: AtmosRouting::BedAuto,
            ..Settings::default()
        };
        let v = s.profile_json("route", None, None, None).expect("profile");
        assert_eq!(v["engine"]["ambisonic_routing"], "bed-auto");
        let mut loaded = Settings {
            atmos_routing: AtmosRouting::Hoa7,
            ..Settings::default()
        };
        loaded
            .apply_profile_json(&v, Path::new("."))
            .expect("a profile we wrote must load");
        assert_eq!(loaded.atmos_routing, AtmosRouting::BedAuto);

        s.atmos_routing = AtmosRouting::Auto;
        let v = s
            .profile_json("route-auto", None, None, None)
            .expect("profile");
        assert!(
            v["engine"].get("ambisonic_routing").is_none(),
            "Auto is the default and must not add a key"
        );
        let mut loaded = Settings {
            atmos_routing: AtmosRouting::Hoa7,
            ..Settings::default()
        };
        loaded
            .apply_profile_json(&v, Path::new("."))
            .expect("a profile we wrote must load");
        assert_eq!(loaded.atmos_routing, AtmosRouting::Auto);
    }

    /// Every speaker-bed setting the core's `input_ambisonic` path refuses is
    /// named before a child process is spawned, so the object mode refuses
    /// with a reason instead of rendering the wrong path.
    #[test]
    fn ambisonic_input_conflicts_name_every_speaker_bed_setting() {
        let mut s = Settings::default();
        assert!(
            s.ambisonic_input_conflicts().is_empty(),
            "the default recipe is decodable"
        );

        s.resample = true;
        s.ir = true;
        s.upmix.enable = true;
        s.order = Some(vec![Slot::Fl, Slot::Fr]);
        s.room = RoomChoice::Shoebox(ShoeboxPreset::ControlRoom);
        // `Auto` + a room is the bed routing, which accepts the room; only the
        // four bed-path settings are conflicts.
        let conflicts = s.ambisonic_input_conflicts();
        assert_eq!(
            conflicts.len(),
            4,
            "one line per refused setting: {conflicts:?}"
        );
        for needle in ["resampler", "IR", "upmix", "channel order"] {
            assert!(
                conflicts.iter().any(|c| c.contains(needle)),
                "the refusal set lost `{needle}`: {conflicts:?}"
            );
        }

        // The anechoic binaural routing has no room renderer: that room is a
        // conflict, one more line.
        s.atmos_routing = AtmosRouting::Hoa7;
        let conflicts = s.ambisonic_input_conflicts();
        assert_eq!(
            conflicts.len(),
            5,
            "the Hoa7 routing must refuse the room: {conflicts:?}"
        );
        assert!(
            conflicts.iter().any(|c| c.contains("room")),
            "the refusal set lost the room line: {conflicts:?}"
        );

        // The bed routing needs a bed layout; `hoa7` names none.
        s.atmos_routing = AtmosRouting::BedAuto;
        s.upmix.layout = UpmixLayout::Hoa7;
        let conflicts = s.ambisonic_input_conflicts();
        assert!(
            conflicts.iter().any(|c| c.contains("7.1.4 or 9.1.6")),
            "the bed layout refusal is missing: {conflicts:?}"
        );

        // An anechoic room with no JSON is the one room the bus path accepts.
        s.atmos_routing = AtmosRouting::Auto;
        s.upmix.layout = UpmixLayout::Surround714;
        s.room = RoomChoice::Anechoic;
        s.use_room_json = false;
        assert!(
            s.ambisonic_input_conflicts()
                .iter()
                .all(|c| !c.contains("room")),
            "an anechoic room must not be reported as a conflict"
        );
    }

    #[test]
    fn ab_bypass_switches_out_the_mastering_chain_only() {
        let s = Settings {
            limiter: true,
            gain_db: -6.0,
            setpoint_db: Some(-1.0),
            dc_block: true,
            upmix: UpmixCfg {
                enable: true,
                ..Default::default()
            },
            enhance: EnhanceCfg {
                vbass: abras_core::enhance::VirtualBassCfg {
                    enable: true,
                    amount: 0.5,
                    ..Default::default()
                },
                ..Default::default()
            },
            unmask: UnmaskCfg {
                enable: true,
                ..Default::default()
            },
            transducer: TransducerProfile::StudioMonitor5In,
            use_room_json: true,
            room_json: PathBuf::from("/tmp/room.json"),
            order: Some(vec![
                Slot::Fl,
                Slot::Fr,
                Slot::Fc,
                Slot::Lfe,
                Slot::Bl,
                Slot::Br,
                Slot::Sl,
                Slot::Sr,
            ]),
            ..Default::default()
        };
        let a = s.render_cfg();
        let b = s.ab_bypass_cfg();

        // The fixture must actually have the chain on, or half of this test is vacuous.
        assert!(a.limiter.enable);
        assert!(a.dc_block);
        assert!(a.upmix.enable);
        assert!(a.enhance.is_enabled());
        assert!(a.unmask.enable);
        assert_eq!(
            a.output_gain_db, -1.0,
            "setpoint wins while the limiter is on"
        );

        assert!(!b.limiter.enable, "limiter must be out of the bypass path");
        assert_eq!(b.output_gain_db, 0.0, "no trim on the reference side");
        assert!(!b.dc_block);
        assert!(!b.upmix.enable);
        assert!(!b.enhance.is_enabled());
        assert!(!b.unmask.enable);
        assert_eq!(b.transducer, TransducerProfile::None);

        // Everything that makes the two renders comparable stays identical.
        assert_eq!(a.renderer, b.renderer);
        assert_eq!(a.plus, b.plus);
        assert_eq!(a.room_json, b.room_json);
        assert_eq!(a.head_mesh, b.head_mesh);
        assert_eq!(a.resample, b.resample);
        assert_eq!(a.ir, b.ir);
        assert_eq!(a.out, b.out);
        assert_eq!(a.order, b.order);
        assert_eq!(a.true_peak, b.true_peak);
        assert_eq!(a.block, b.block);
        assert_eq!(a.queue_blocks, b.queue_blocks);
        assert_eq!(a.stream, b.stream);
        assert_eq!(a.sha256, b.sha256);
    }

    #[test]
    fn irnorm_survives_every_path() {
        // afir's own default is peak normalisation, which would silently change the
        // IR's gain and therefore the whole calibration.
        let mut s = Settings {
            ir: true,
            ir_file: PathBuf::from("/tmp/ir.wav"),
            ..Default::default()
        };
        let c = s.render_cfg();
        assert_eq!(c.ir.irnorm, Some(-1.0));
        assert_eq!(c.ir.wet, Some(1.0));
        s.ir_norm = 0.5;
        assert_eq!(s.render_cfg().ir.irnorm, Some(0.5));
    }

    #[test]
    fn unset_optionals_stay_unset() {
        let mut s = Settings {
            ir: true,
            ..Default::default()
        };
        let c = s.render_cfg();
        assert!(c.ir.dry.is_none(), "dry must not be sent unless asked for");
        assert!(c.ir.length.is_none());
        assert!(c.ir.gtype.is_none());
        assert!(c.resample.depth.is_none());
        s.use_ir_dry = true;
        s.ir_length = 0.5;
        s.use_resample_depth = true;
        let c = s.render_cfg();
        assert_eq!(c.ir.dry, Some(1.0));
        assert_eq!(c.ir.length, Some(0.5));
        assert_eq!(c.resample.depth, Some(BitDepth::S32));
    }

    #[test]
    fn threads_are_clamped_to_the_machine() {
        let mut s = Settings {
            threads: 100_000,
            ..Default::default()
        };
        assert_eq!(s.threads(), Settings::max_threads());
        s.threads = 0;
        assert_eq!(s.threads(), 1);
    }

    /// The bound is the encoder's, not the reference CLI's: ffmpeg's FLAC encoder
    /// accepts 0..=12 and refuses 13 at init.
    #[test]
    fn flac_level_is_bounded_like_ffmpeg_flac() {
        let s = Settings {
            flac_level: 99,
            ..Default::default()
        };
        match s.out_format() {
            OutFormat::Flac { level } => assert_eq!(level, 12),
            other => panic!("expected flac, got {other:?}"),
        }
        let ok = Settings {
            flac_level: 12,
            ..Default::default()
        };
        assert!(
            !ok.problems(&caps_none())
                .iter()
                .any(|p| p.contains("FLAC level"))
        );
    }

    fn caps_none() -> Caps {
        Caps {
            ffmpeg_version: "test".into(),
            lavfi: true,
            ..Default::default()
        }
    }

    /// The panel's DC control has to reach the pipeline, and its default has to be the
    /// bit-exact one.
    ///
    /// Tested at the boundary rather than trusting the field: `render_cfg` is the only path
    /// from a ticked box to a rendered byte, and a control that sets a field nobody reads is
    /// indistinguishable from no control at all.
    /// The panel's fallback has to be the limiter's ratio, not the meter's.
    ///
    /// The same slip the CLI had: `unwrap_or_default()` reads as "the default", and
    /// `Ratio::default` is x4 because that is where metering starts. A limiter at x4 aims
    /// 0.62 dB below its ceiling instead of 0.04 dB, so every file landed half a dB lower
    /// than the number in the box said.
    #[test]
    fn the_limiter_ratio_default_is_the_limiters_not_the_meters() {
        assert_eq!(Ratio::default(), Ratio::X4, "the meter's default moved");
        assert_eq!(abras_core::limiter::DEFAULT_RATIO, Ratio::X8);
        assert_eq!(
            Settings::default().limiter_ratio(),
            abras_core::limiter::DEFAULT_RATIO,
            "the panel fell back to the meter's x4"
        );
        assert_eq!(
            Settings::default().render_cfg().limiter.ratio,
            abras_core::limiter::DEFAULT_RATIO,
            "the accessor and the render config disagree about the default"
        );
        let s = Settings {
            limit_ratio: Some(Ratio::X16),
            ..Settings::default()
        };
        assert_eq!(s.limiter_ratio(), Ratio::X16);
        assert_eq!(s.render_cfg().limiter.ratio, Ratio::X16);
    }

    #[test]
    fn dc_block_defaults_off_and_reaches_the_render_config() {
        let s = Settings::default();
        assert!(!s.dc_block, "DC blocking must be off by default");
        assert!(
            !s.render_cfg().dc_block,
            "the default render must stay bit-exact"
        );

        let on = Settings {
            dc_block: true,
            ..Settings::default()
        };
        assert!(on.render_cfg().dc_block, "the ticked box never arrived");
        // Blocking DC is a DSP step of its own: it has to survive with the limiter off,
        // because an offset ships in the file whether or not anything is holding peaks.
        let no_limit = Settings {
            dc_block: true,
            limiter: false,
            ..Settings::default()
        };
        let cfg = no_limit.render_cfg();
        assert!(cfg.dc_block, "DC blocking vanished with the limiter off");
        assert!(
            !cfg.limiter.enable,
            "the limiter stopped being opt-out-able"
        );
    }

    #[test]
    fn problems_catches_the_expensive_mistakes() {
        let caps = Caps {
            ffmpeg_version: "test".into(),
            soxr: false,
            afir: false,
            flac: false,
            lavfi: true,
            flac24: false,
            notes: Vec::new(),
        };
        let mut s = Settings::default();
        assert!(
            s.problems(&caps)
                .iter()
                .any(|p| p.contains("Nothing queued")),
            "empty queue must be caught"
        );
        s.inputs = vec![PathBuf::from("/nonexistent/thing.mka")];
        assert!(
            s.problems(&caps)
                .iter()
                .any(|p| p.contains("no longer exist"))
        );
        s.resample = true;
        s.ir = true;
        assert!(s.problems(&caps).iter().any(|p| p.contains("libsoxr")));
        assert!(s.problems(&caps).iter().any(|p| p.contains("afir")));
        assert!(
            s.problems(&caps)
                .iter()
                .any(|p| p.contains("failed the 24-bit FLAC check"))
        );
        // 24-bit on an ffmpeg that fails the round-trip check must be refused
        // before any file is opened.
        s.depth = BitDepth::S16;
        assert!(!s.problems(&caps).iter().any(|p| p.contains("24-bit FLAC")));
    }

    #[test]
    fn channel_order_parses_and_rejects() {
        let mut s = Settings {
            order_text: "FL, FR, FC, LFE, BL, BR, SL, SR".into(),
            ..Default::default()
        };
        s.apply_order_text().expect("valid order");
        assert_eq!(s.order.as_ref().map(|o| o.len()), Some(8));

        s.order_text = "FL,FR,NOPE".into();
        assert!(s.apply_order_text().is_err());
        assert_eq!(
            s.order.as_ref().map(|o| o.len()),
            Some(8),
            "kept the last good order"
        );

        s.order_text = String::new();
        s.apply_order_text().unwrap();
        assert!(s.order.is_none(), "empty box means auto");

        // Re-arm a working order, then check that a rejected edit leaves it alone.
        s.order_text = "FL, FR".into();
        s.apply_order_text()
            .expect("a stereo order is still an order");

        s.order_text = "FC,LFE".into();
        let e = s
            .apply_order_text()
            .expect_err("no front pair means nothing to downmix to");
        assert!(e.contains("front left"), "unhelpful error: {e}");
        assert_eq!(
            s.order.as_ref().map(|o| o.len()),
            Some(2),
            "a rejected edit must leave the working order alone"
        );
    }

    /// A height order typed into the settings box takes the versioned
    /// `order_v2` path; a bed order still writes the legacy `order` field only,
    /// exactly as today.
    #[test]
    fn a_gui_height_order_routes_to_order_v2_and_a_bed_order_keeps_the_legacy_field() {
        let mut s = Settings {
            order_text: "7.1.4".into(),
            ..Default::default()
        };
        s.apply_order_text().expect("7.1.4 is a named layout");
        assert_eq!(s.order.as_ref().map(|o| o.len()), Some(12));
        let c = s.render_cfg();
        assert!(
            c.order.is_none(),
            "a height must never be squeezed into the legacy field: {:?}",
            c.order
        );
        let v2 = c.order_v2.as_ref().expect("7.1.4 must use order_v2");
        assert_eq!(v2.version, abras_core::stages::OrderV2::VERSION);
        let names: Vec<&str> = v2.channels.iter().map(|sp| sp.name()).collect();
        assert_eq!(
            names,
            [
                "FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR"
            ]
        );
        assert!(v2.channels.iter().any(|sp| sp.is_height()));

        // The same split when the heights are typed as names, not a layout name.
        let mut explicit = Settings {
            order_text: "FL FR FC LFE BL BR SL SR TFL TFR TBL TBR".into(),
            ..Default::default()
        };
        explicit.apply_order_text().expect("explicit height order");
        assert!(explicit.render_cfg().order_v2.is_some());
        assert!(
            explicit.render_cfg().order.is_none(),
            "explicit heights must not land in the legacy field either"
        );

        // A bed layout keeps today's shape: legacy field only, no order_v2.
        let mut bed = Settings {
            order_text: "5.1".into(),
            ..Default::default()
        };
        bed.apply_order_text().expect("5.1 is a named layout");
        let c = bed.render_cfg();
        let legacy = c
            .order
            .as_ref()
            .expect("bed order stays in the legacy field");
        assert_eq!(mask::format_order(legacy), "FL FR FC LFE BL BR");
        assert!(
            c.order_v2.is_none(),
            "a bed render must not write order_v2: {:?}",
            c.order_v2
        );
    }

    #[test]
    fn description_names_every_lossy_step() {
        let mut s = Settings::default();
        let d = describe(&s);
        assert!(d.contains("resampleless"), "{d}");
        assert!(d.contains("24-bit") || d.contains("24"), "{d}");
        assert!(!d.contains("IR"), "{d}");
        s.resample = true;
        s.use_resample_depth = true;
        s.resample_depth = BitDepth::S24;
        s.cheby = true;
        s.ir = true;
        s.ir_file = PathBuf::from("/home/u/.config/mpv/ir.wav");
        let d = describe(&s);
        assert!(d.contains("soxr") && d.contains("ir.wav"), "{d}");
        assert!(
            d.contains("24-bit int intermediate"),
            "the intermediate depth is a lossy step and must be named: {d}"
        );
        assert!(d.contains("precision"), "soxr precision, not depth: {d}");
        assert!(
            d.contains("cheby"),
            "the cheby filter changes the render: {d}"
        );
    }

    /// `describe` must name the room the pipeline will run, not the preset the
    /// panel happens to hold: a profile-loaded room JSON wins over `RoomChoice`,
    /// which `apply_profile_json` leaves at `Anechoic`.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_DESCRIBE_IGNORE_JSON=1` restores the old
    /// preset-only line and turns the JSON assertions red.
    #[test]
    fn describe_names_the_resolved_room_and_its_quality() {
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            ..Default::default()
        };
        s.plus.room_quality = RoomQuality::Production;
        let d = describe(&s);
        assert!(
            d.contains("Vienna Musikverein, Grosser Saal (production)"),
            "{d}"
        );

        // The profile-loaded form: JSON room, `room` left anechoic.
        s.room = RoomChoice::Anechoic;
        s.use_room_json = true;
        s.room_json = PathBuf::from("/rooms/musikverein.json");
        let d = describe(&s);
        assert!(d.contains("room JSON musikverein.json (production)"), "{d}");
        assert!(
            !d.contains("Anechoic (no room)"),
            "the render runs the JSON room, not silence: {d}"
        );

        // Plus runs the same FDTD budget from `plus.room_quality`.
        let mut plus = Settings {
            engine: EngineMode::Plus,
            room: RoomChoice::Shoebox(ShoeboxPreset::ControlRoom),
            ..Default::default()
        };
        plus.plus.room_quality = RoomQuality::Production;
        let d = describe(&plus);
        assert!(d.contains("Control Room (BS.1116) (production)"), "{d}");
    }

    /// The upmix line names the bed the renderer actually decodes: 9.1.6 is not
    /// 7.1.4, and `hoa7` is binaural, so its mode cannot change the path.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_DESCRIBE_IGNORE_LAYOUT=1` restores the old
    /// mode-only line and turns these assertions red.
    #[test]
    fn describe_names_the_upmix_layout_the_renderer_uses() {
        let mut s = Settings::default();
        s.upmix.enable = true;
        s.upmix.mode = UpmixMode::ExactItu;
        s.upmix.layout = UpmixLayout::Surround916;
        let d = describe(&s);
        assert!(d.contains("2.0→9.1.6 exact-itu"), "{d}");
        assert!(!d.contains("7.1.4"), "9.1.6 is not 7.1.4: {d}");

        s.upmix.mode = UpmixMode::Immersive3d;
        s.upmix.layout = UpmixLayout::Hoa7;
        let d = describe(&s);
        assert!(d.contains("2.0→HOA7 binaural"), "{d}");
        assert!(
            !d.contains("3D immersive"),
            "the HOA decoder ignores the mode: {d}"
        );

        // Legacy emits a 7.1 bed whatever layout is selected.
        s.upmix.mode = UpmixMode::Legacy;
        s.upmix.layout = UpmixLayout::Surround916;
        let d = describe(&s);
        assert!(d.contains("2.0→7.1 PAE"), "{d}");
    }

    /// The recipe states the workers the batch will run, not only the request:
    /// `Batch::start` clamps to `min(threads, 64, files)`.
    #[test]
    fn describe_states_the_applied_worker_count() {
        let s = Settings {
            threads: Settings::max_threads().max(64),
            ..Default::default()
        };
        let requested = s.threads();
        let d = describe_batch(&s, Some(1));
        if requested == 1 {
            // A single-core machine cannot demonstrate the batch clamp.
            assert!(d.contains("1 threads"), "{d}");
        } else {
            assert!(d.contains(&format!("{requested} threads requested")), "{d}");
            assert!(d.contains("1 applied (batch)"), "{d}");
        }
        let d = describe_batch(&s, Some(1000));
        assert_eq!(
            d.contains("applied"),
            requested > 64,
            "only the 64/file clamp may change the count: {d}"
        );
        assert!(describe(&s).contains("batch applies min(threads, 64, files)"));
    }

    #[test]
    fn peak_memory_label_tracks_the_queue_settings() {
        let mut s = Settings::default();
        let bytes = s.peak_bytes_per_file();
        assert!(bytes > 0 && bytes < 1 << 30, "{bytes} bytes is not sane");
        s.queue_blocks *= 2;
        assert_eq!(
            s.peak_bytes_per_file(),
            bytes * 2,
            "the label must be honest"
        );
    }

    #[test]
    fn renderer_mode_defaults_to_plus_and_forwards_plus_settings() {
        let mut s = Settings::default();
        assert_eq!(s.render_cfg().renderer, RendererMode::Plus);
        s.plus = PlusCfg::from_profile(abras_core::plus::PlusProfile::Cinema);
        let cfg = s.render_cfg();
        assert_eq!(cfg.renderer, RendererMode::Plus);
        assert_eq!(cfg.plus.profile, abras_core::plus::PlusProfile::Cinema);
        assert!((cfg.plus.bass_trim_db - (-2.1)).abs() < 1e-6);
        assert!((cfg.plus.phantom_decomb - 0.75).abs() < 1e-6);
        assert!(cfg.plus.lfe_gain_db.abs() < 1e-6);
        assert!(!cfg.plus.lfe_lf_trim);
        assert!(describe(&s).contains("Plus cinema"));

        s.plus.bass_trim_db = -3.0;
        s.plus.phantom_decomb = 0.90;
        s.plus.lfe_gain_db = -4.5;
        s.plus.lfe_lf_trim = true;
        s.plus.sync_profile();
        let custom_cfg = s.render_cfg();
        assert_eq!(
            custom_cfg.plus.profile,
            abras_core::plus::PlusProfile::Custom
        );
        assert!((custom_cfg.plus.bass_trim_db - (-3.0)).abs() < 1e-6);
        assert!((custom_cfg.plus.phantom_decomb - 0.90).abs() < 1e-6);
        assert!((custom_cfg.plus.lfe_gain_db - (-4.5)).abs() < 1e-6);
        assert!(custom_cfg.plus.lfe_lf_trim);
    }

    #[test]
    fn limiter_off_ignores_setpoint_and_dithers_are_independent() {
        let s = Settings {
            limiter: false,
            setpoint_db: Some(-4.0),
            gain_db: 0.0,
            dither: Dither::Triangular,
            resample_dither: Dither::Rectangular,
            ..Default::default()
        };
        let cfg = s.render_cfg();
        assert!(
            !cfg.limiter.enable && cfg.output_gain_db == 0.0,
            "limiter off must not apply setpoint_db as output_gain_db (got {})",
            cfg.output_gain_db
        );
        assert_eq!(cfg.out.dither, Dither::Triangular);
        assert_eq!(cfg.resample.dither, Dither::Rectangular);

        let caps = Caps {
            flac: true,
            flac24: true,
            soxr: true,
            ..Default::default()
        };
        let bad_dither = Settings {
            inputs: vec![PathBuf::from(".")],
            depth: BitDepth::S24,
            dither: Dither::Shibata,
            ..Default::default()
        };
        assert!(
            bad_dither
                .problems(&caps)
                .iter()
                .any(|p| p.contains("shibata") || p.contains("noise-shaping")),
            "problems() must reject noise-shaping dither on 24-bit output: {:?}",
            bad_dither.problems(&caps)
        );
    }

    #[test]
    fn mastering_presets_and_reset_preserving_queue_behave_cleanly() {
        let mut s = Settings {
            inputs: vec![PathBuf::from("/music/album")],
            use_out_dir: true,
            out_dir: PathBuf::from("/out"),
            recursive: false,
            ..Default::default()
        };
        s.apply_mastering_preset(MasteringPreset::StreamingSafe);
        let cfg = s.render_cfg();
        assert!(cfg.limiter.enable);
        assert_eq!(cfg.limiter.ceiling_db, -1.0);
        assert_eq!(cfg.output_gain_db, 0.0);
        assert!(cfg.dc_block);

        s.apply_mastering_preset(MasteringPreset::HeadroomSetpoint);
        let cfg = s.render_cfg();
        assert!(cfg.limiter.enable);
        assert_eq!(cfg.limiter.ceiling_db, -3.0);
        assert_eq!(cfg.output_gain_db, -3.0);
        assert!(cfg.dc_block);

        s.apply_mastering_preset(MasteringPreset::BitExactOff);
        let cfg = s.render_cfg();
        assert!(!cfg.limiter.enable);
        assert_eq!(cfg.output_gain_db, 0.0);
        assert!(!cfg.dc_block);

        s.format = Format::Wav;
        s.engine = EngineMode::ThreeD;
        s.resample = true;
        s.reset_preserving_queue();
        assert_eq!(s.format, Format::Flac);
        assert_eq!(s.engine, EngineMode::Plus);
        assert!(!s.resample);
        assert_eq!(s.inputs, vec![PathBuf::from("/music/album")]);
        assert!(s.use_out_dir);
        assert_eq!(s.out_dir, PathBuf::from("/out"));
        assert!(!s.recursive);
    }

    #[test]
    fn physics_anatomy_and_external_assets_forward_to_render_cfg() {
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            use_room_json: true,
            room_json: PathBuf::from("/tmp/custom_room.json"),
            use_head_mesh: true,
            head_mesh: PathBuf::from("/tmp/myhead.obj"),
            ..Settings::default()
        };
        s.plus.physics_engine = abras_core::plus::PhysicsEngine::HankelSnowmanMagLs;
        s.room = RoomChoice::Shoebox(abras_core::room::ShoeboxPreset::ControlRoom);
        s.plus.head_radius_m = 0.092;
        s.plus.torso_height_m = 0.340;
        s.plus.pinna_shelf_db = 1.5;
        s.plus.distance_m = 3.25;
        s.plus.ear_canal_mm = 31.5;
        s.plus.use_slepian_tail = true;
        s.plus.use_fdn_velvet = true;
        s.plus.use_warped_decorr = true;
        s.plus.exact_ntt = true;
        s.plus.room_quality = abras_core::room::RoomQuality::Production;
        s.plus.use_cuda = true;
        s.plus.cuda_tensor_precision = abras_core::blackwell::CudaTensorPrecision::Fp8E4m3;
        s.dither = Dither::Wannamaker;
        s.transducer = TransducerProfile::HeadphoneDynamic32;

        let cfg = s.render_cfg();
        assert_eq!(
            cfg.plus.physics_engine,
            abras_core::plus::PhysicsEngine::HankelSnowmanMagLs
        );
        assert_eq!(
            cfg.plus.room_preset,
            abras_core::room::RoomPreset::ControlRoom
        );
        assert_eq!(
            cfg.plus.room_quality,
            abras_core::room::RoomQuality::Production
        );
        assert!(cfg.plus.use_cuda);
        assert_eq!(
            cfg.plus.cuda_tensor_precision,
            abras_core::blackwell::CudaTensorPrecision::Fp8E4m3
        );
        assert_eq!(cfg.out.dither, Dither::Wannamaker);
        assert_eq!(cfg.transducer, TransducerProfile::HeadphoneDynamic32);
        assert!((cfg.plus.head_radius_m - 0.092).abs() < 1e-9);
        assert!((cfg.plus.torso_height_m - 0.340).abs() < 1e-9);
        assert!((cfg.plus.pinna_shelf_db - 1.5).abs() < 1e-9);
        assert!((cfg.plus.distance_m - 3.25).abs() < 1e-9);
        assert!((cfg.plus.ear_canal_mm - 31.5).abs() < 1e-9);
        assert!(cfg.plus.use_slepian_tail);
        assert!(cfg.plus.use_fdn_velvet);
        assert!(cfg.plus.use_warped_decorr);
        assert!(cfg.plus.exact_ntt);
        assert_eq!(cfg.room_json, Some(PathBuf::from("/tmp/custom_room.json")));
        assert_eq!(cfg.head_mesh, Some(PathBuf::from("/tmp/myhead.obj")));
        assert!(describe(&s).contains("assess:headphone-dynamic"));
    }

    /// The torso slider's bounds and stale-default bug, pinned against the core.
    #[test]
    fn torso_bounds_match_core_validation_and_the_real_default() {
        assert_eq!(
            TORSO_DEFAULT_MM,
            PlusCfg::default().torso_height_m * 1_000.0,
            "the tooltip's 'default 260 mm' must be the core default"
        );
        for mm in [TORSO_MIN_MM, TORSO_MAX_MM, TORSO_DEFAULT_MM] {
            let p = PlusCfg {
                torso_height_m: mm / 1_000.0,
                ..PlusCfg::default()
            };
            assert!(p.validate().is_ok(), "{mm} mm is rejected by the core");
        }
        let too_big = PlusCfg {
            torso_height_m: (TORSO_MAX_MM + 1.0) / 1_000.0,
            ..PlusCfg::default()
        };
        assert!(too_big.validate().is_err(), "the upper bound moved");
    }

    /// The seven 3D upmix fields exist in the core; their GUI bounds have to be
    /// values `UpmixCfg::validate` accepts, at both ends.
    #[test]
    fn upmix_3d_bounds_match_core_validation() {
        let at = |hpf: f64, lpf: Option<f64>, tilt: f64, wide: f64| UpmixCfg {
            enable: true,
            mode: UpmixMode::ExactItu,
            layout: UpmixLayout::Surround714,
            top_hpf_hz: hpf,
            top_lpf_hz: lpf,
            tilt_db_per_oct: tilt,
            wide_pan: wide,
            ..UpmixCfg::default()
        };
        for (hpf, lpf, tilt, wide) in [
            (
                UPMIX_TOP_HPF_MIN_HZ,
                None,
                UPMIX_TILT_MIN_DB_OCT,
                UPMIX_WIDE_PAN_MIN,
            ),
            (
                UPMIX_TOP_HPF_MAX_HZ,
                Some(UPMIX_TOP_LPF_MIN_HZ),
                UPMIX_TILT_MAX_DB_OCT,
                UPMIX_WIDE_PAN_MAX,
            ),
            (200.0, Some(UPMIX_TOP_LPF_MAX_HZ), 0.0, 0.0),
        ] {
            assert!(
                at(hpf, lpf, tilt, wide).validate().is_ok(),
                "GUI bound ({hpf}, {lpf:?}, {tilt}, {wide}) is outside the core range"
            );
        }
        assert!(
            at(UPMIX_TOP_HPF_MIN_HZ - 1.0, None, 0.0, 0.0)
                .validate()
                .is_err()
        );
        assert!(
            at(UPMIX_TOP_HPF_MAX_HZ + 1.0, None, 0.0, 0.0)
                .validate()
                .is_err()
        );
    }

    /// IR wet/dry and the block/queue ranges: the GUI must accept exactly what
    /// the CLI's parsers accept, and `problems()` must reject the rest.
    #[test]
    fn ir_mix_and_buffer_ranges_match_the_cli() {
        assert_eq!(IR_MIX_MAX, 10.0, "CLI `parse_ir_mix` accepts 0..=10");
        // Pin the CLI's literal bounds, not just the panel's own constants: the
        // sabotage check showed a self-consistent pair of wrong numbers passing.
        assert_eq!(BLOCK_MIN, 64, "CLI --block floor is 64 frames");
        assert_eq!(
            BLOCK_MAX, 1_048_576,
            "CLI --block ceiling is 1048576 frames"
        );
        assert_eq!(QUEUE_MIN, 1, "CLI --queue floor is 1 block");
        assert_eq!(QUEUE_MAX, 1_024, "CLI --queue ceiling is 1024 blocks");
        let caps = caps_none();
        let mut s = Settings {
            inputs: vec![PathBuf::from(".")],
            block: BLOCK_MIN,
            queue_blocks: QUEUE_MIN,
            ..Settings::default()
        };
        let has = |s: &Settings, needle: &str| s.problems(&caps).iter().any(|p| p.contains(needle));
        assert!(!has(&s, "Block size"), "lower block bound was refused");
        assert!(!has(&s, "Queue depth"), "lower queue bound was refused");
        s.block = BLOCK_MIN - 1;
        assert!(has(&s, "Block size"));
        s.block = BLOCK_MAX;
        assert!(!has(&s, "Block size"));
        s.block = BLOCK_MAX + 1;
        assert!(has(&s, "Block size"));
        s.block = 4096;
        s.queue_blocks = QUEUE_MAX;
        assert!(!has(&s, "Queue depth"));
        s.queue_blocks = QUEUE_MAX + 1;
        assert!(has(&s, "Queue depth"));
        s.queue_blocks = 0;
        assert!(has(&s, "Queue depth"));
    }

    /// Plus must not forward a measured head or a BEM mesh, even when those
    /// fields still hold a stale selection from a previous 3D session.
    #[test]
    fn engine_gate_strips_personalization_outside_3d() {
        let mut s = Settings {
            use_sofa: true,
            sofa: PathBuf::from("/tmp/pp61.sofa"),
            use_head_mesh: true,
            head_mesh: PathBuf::from("/tmp/head.obj"),
            use_room_json: true,
            room_json: PathBuf::from("/tmp/room.json"),
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            masked_magls: true,
            ..Settings::default()
        };
        // Plus keeps the room — rooms are non-personalized papers, and the core
        // encodes the same rule as `RoomNeedsPlusRenderer` — but never a head.
        s.engine = EngineMode::Plus;
        let c = s.render_cfg();
        assert_eq!(c.renderer, RendererMode::Plus);
        assert!(c.plus.sofa.is_none(), "Plus leaked a SOFA head");
        assert!(c.head_mesh.is_none(), "Plus leaked a BEM mesh");
        assert!(!c.plus.masked_magls);
        assert_eq!(c.plus.room_preset, RoomPreset::Anechoic);
        assert_eq!(
            c.room_json,
            Some(PathBuf::from("/tmp/room.json")),
            "Plus must keep the selected room; an explicit room JSON wins over the preset"
        );
        s.engine = EngineMode::ThreeD;
        let c = s.render_cfg();
        assert_eq!(c.renderer, RendererMode::Plus);
        assert_eq!(c.plus.sofa, Some(PathBuf::from("/tmp/pp61.sofa")));
        assert!(c.plus.masked_magls);
        assert_eq!(c.head_mesh, Some(PathBuf::from("/tmp/head.obj")));
        assert_eq!(
            c.room_json,
            Some(PathBuf::from("/tmp/room.json")),
            "an explicit room JSON wins over the preset, as in the CLI"
        );
    }

    /// Operator rename: the universal engine's product name is "Normal" in
    /// every string the user reads. The variant, the `plus` settings key and
    /// `RendererMode::Plus` are internal names and deliberately unchanged.
    #[test]
    fn the_universal_engine_reads_normal_to_the_user() {
        assert_eq!(EngineMode::Plus.label(), "Normal");
        assert_eq!(EngineMode::ThreeD.label(), "3D");
        for mode in EngineMode::ALL {
            let text = mode.description();
            assert!(
                !text.contains("Plus"),
                "{mode:?}'s hint still names the engine Plus: {text}"
            );
            assert!(
                text.contains("Normal"),
                "{mode:?}'s hint does not name the engine Normal: {text}"
            );
        }
        // The identifiers behind the label keep the old name by design.
        assert_eq!(EngineMode::Plus.renderer(), RendererMode::Plus);
        assert_eq!(EngineMode::Plus.as_str(), "plus");
    }

    /// The engine pages are separated: Plus is the universal (non-personalized)
    /// page, 3D is the personalization page. A 3D profile still carries the
    /// shared Plus cues in `engine.plus_cfg` and the loader restores them, so the
    /// 3D render keeps consuming them even though its page never shows the Plus
    /// panel. Shown red by `ABRAS_SABOTAGE_ENGINE_PANEL_MERGE=1`, which restores
    /// the old merged page.
    #[test]
    fn engine_pages_stay_separated_across_a_3d_profile_round_trip() {
        let dir = TempDir::new("engine-pages");
        let sofa = dir.file("measured.sofa", b"measured-sofa-bytes");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            use_sofa: true,
            sofa: sofa.clone(),
            ..Settings::default()
        };
        // Universal cues edited on the Plus page; the 3D engine shares them.
        s.plus = PlusCfg::from_profile(PlusProfile::Cinema);
        s.plus.bass_mono_hz = 90.0;
        s.plus.externalize = 0.42;
        // Neither is a 3D page control, but both stay live in the 3D render:
        // `head_radius_m` is the FDTD ear-spacing offset (plus.rs ear positions)
        // and `distance_m` places the room's speaker ring, so the shared snapshot
        // must carry them through the profile round trip untouched.
        s.plus.head_radius_m = 0.0925;
        s.plus.distance_m = 2.4;
        s.plus.sync_profile();
        assert_eq!(
            s.plus.profile,
            PlusProfile::Custom,
            "the test needs a non-preset snapshot"
        );

        // Panel state: 3D presents the personalization page, never the Plus page.
        assert!(s.engine.shows_personalization_panel());
        assert!(
            !s.engine.shows_universal_panel(),
            "the Plus universal panel must not be the 3D engine's page"
        );
        // …while the render still consumes those shared cues.
        let live = s.render_cfg();
        assert_eq!(live.renderer, RendererMode::Plus);
        assert!((live.plus.bass_mono_hz - 90.0).abs() < 1e-9);
        assert!((live.plus.externalize - 0.42).abs() < 1e-9);

        // Saved JSON: the cues live in engine.plus_cfg next to head/room.
        let v = s
            .profile_json("3d with shared cues", None, None, None)
            .expect("a 3D profile with a measured head and a room");
        assert_eq!(v["engine"]["mode"], "three-d");
        assert_eq!(v["engine"]["plus_cfg"]["profile"], "custom");
        assert!((v["engine"]["plus_cfg"]["bass_mono_hz"].as_f64().unwrap() - 90.0).abs() < 1e-9);
        assert!((v["engine"]["plus_cfg"]["externalize"].as_f64().unwrap() - 0.42).abs() < 1e-9);
        assert!(
            (v["engine"]["plus_cfg"]["head_radius_m"].as_f64().unwrap() - 0.0925).abs() < 1e-9,
            "the shared snapshot must keep the radius the 3D FDTD ear spacing reads"
        );
        assert!((v["engine"]["plus_cfg"]["distance_m"].as_f64().unwrap() - 2.4).abs() < 1e-9);
        assert_eq!(v["head"]["source"], "measured-sofa");
        assert_eq!(v["room"]["preset"], "musikverein");

        // Round trip into a fresh panel: mode, head, room and shared cues return.
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, dir.path())
            .expect("the profile we wrote must load");
        assert_eq!(loaded.engine, EngineMode::ThreeD);
        assert!(loaded.engine.shows_personalization_panel());
        assert!(!loaded.engine.shows_universal_panel());
        assert_eq!(loaded.sofa, sofa);
        assert!(loaded.use_sofa);
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Musikverein));
        assert!((loaded.plus.bass_mono_hz - 90.0).abs() < 1e-9);
        assert!((loaded.plus.externalize - 0.42).abs() < 1e-9);
        assert!((loaded.plus.head_radius_m - 0.0925).abs() < 1e-9);
        assert!((loaded.plus.distance_m - 2.4).abs() < 1e-9);
        let reloaded = loaded.render_cfg();
        assert!(
            (reloaded.plus.bass_mono_hz - 90.0).abs() < 1e-9,
            "the 3D render must consume the profile's engine.plus_cfg"
        );
        assert!(
            (reloaded.plus.head_radius_m - 0.0925).abs() < 1e-9,
            "the 3D render still reads the shared head radius as FDTD ear spacing"
        );
        assert!((reloaded.plus.distance_m - 2.4).abs() < 1e-9);

        // Plus keeps its own page: universal cues yes, personalization no.
        let mut plus = Settings {
            engine: EngineMode::Plus,
            ..Settings::default()
        };
        plus.plus = PlusCfg::from_profile(PlusProfile::Studio);
        plus.plus.bass_mono_hz = 120.0;
        plus.plus.sync_profile();
        assert!(plus.engine.shows_universal_panel());
        assert!(!plus.engine.shows_personalization_panel());
        let pv = plus
            .profile_json("plus cues", None, None, None)
            .expect("a Plus profile needs no measured head");
        assert_eq!(pv["engine"]["mode"], "plus");
        assert!(
            pv.get("head").is_none(),
            "a Plus profile must not carry a measured head"
        );
        let mut plus_loaded = Settings::default();
        plus_loaded
            .apply_profile_json(&pv, dir.path())
            .expect("a Plus profile must load");
        assert_eq!(plus_loaded.engine, EngineMode::Plus);
        assert!(plus_loaded.engine.shows_universal_panel());
        assert!(!plus_loaded.engine.shows_personalization_panel());
        assert!((plus_loaded.plus.bass_mono_hz - 120.0).abs() < 1e-9);

        // The operator's existing `three_d_room.json` still loads: its empty
        // `engine.plus_cfg: {}` means Studio defaults, and the mode/head/room
        // sections alone must restore a working 3D page.
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../abras-core/tests/fixtures/profile_bundle");
        let text = std::fs::read_to_string(fixtures.join("three_d_room.json"))
            .expect("the shipped 3d profile fixture is present");
        let shipped: serde_json::Value = serde_json::from_str(&text).expect("the fixture is JSON");
        let mut from_shipped = Settings::default();
        from_shipped
            .apply_profile_json(&shipped, &fixtures)
            .expect("the shipped three_d_room profile must keep loading");
        assert_eq!(from_shipped.engine, EngineMode::ThreeD);
        assert!(from_shipped.engine.shows_personalization_panel());
        assert_eq!(
            from_shipped.room,
            RoomChoice::Shoebox(ShoeboxPreset::Musikverein)
        );
        assert_eq!(from_shipped.sofa, fixtures.join("head.sofa"));
        assert_eq!(from_shipped.plus.profile, PlusProfile::Studio);
    }

    /// Legacy presets ride `plus.room_preset`; the nine Tier-A presets travel
    /// through the `abras-preset://` room-spec channel, exactly like the CLI.
    #[test]
    fn room_choice_routes_legacy_and_preset_spec_like_the_cli() {
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            ..Settings::default()
        };
        let c = s.render_cfg();
        assert_eq!(c.plus.room_preset, RoomPreset::Anechoic);
        assert!(c.room_json.is_none());

        s.room = RoomChoice::Shoebox(ShoeboxPreset::ControlRoom);
        let c = s.render_cfg();
        assert_eq!(c.plus.room_preset, RoomPreset::ControlRoom);
        assert!(c.room_json.is_none(), "a legacy room needs no spec channel");

        s.room = RoomChoice::Shoebox(ShoeboxPreset::StudioLiveRoom);
        let c = s.render_cfg();
        assert_eq!(c.plus.room_preset, RoomPreset::Anechoic);
        assert_eq!(
            c.room_json,
            Some(pipeline::preset_room_spec(ShoeboxPreset::StudioLiveRoom))
        );

        let meta = s.room_metadata().expect("Studio Live Room has metadata");
        assert_eq!(meta["preset"], "studio");
        assert!(meta["volume_m3"].as_f64().unwrap() > 0.0);
        assert!(meta["source"].as_str().unwrap().contains("research doc"));
    }

    /// The measured-head conflicts the pipeline refuses are refused here first.
    #[test]
    fn sofa_conflicts_are_caught_before_start() {
        let caps = caps_none();
        let mut s = Settings {
            inputs: vec![PathBuf::from(".")],
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: PathBuf::from("/definitely/not/here.sofa"),
            ..Settings::default()
        };
        assert!(
            s.problems(&caps)
                .iter()
                .any(|p| p.contains("does not exist"))
        );
        s.use_head_mesh = true;
        s.head_mesh = PathBuf::from("/definitely/not/here.obj");
        assert!(
            s.problems(&caps)
                .iter()
                .any(|p| p.contains("mutually exclusive"))
        );
        s.use_sofa = false;
        s.masked_magls = true;
        assert!(s.problems(&caps).iter().any(|p| p.contains("Masked MagLS")));
    }

    /// A baked profile is a text sidecar: head source, all four head
    /// measurements, the source radius, masked MagLS, the full ear-graft block,
    /// HUTUBS match, room metadata and bake provenance must survive a round
    /// trip.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_EAR_GRAFT_ROUNDTRIP=1` omits the written
    /// `head.ear_graft` block, so the ear-graft assertions red; the stale plus
    /// copies are covered by `ABRAS_SABOTAGE_PROFILE_KEEP_STALE_HEAD`.
    #[test]
    fn profile_v2_round_trips_head_room_and_provenance() {
        let dir = TempDir::new("v2-roundtrip");
        let sofa = dir.file("pp61.sofa", b"measured-sofa-bytes");
        let ear_left_burst = dir.file("left_burst.cfa", b"left-ear-burst");
        let ear_right_burst = dir.file("right_burst.cfa", b"right-ear-burst");
        let ear_left_landmarks = dir.file("left_landmarks.json", b"{\"ear\":\"left\"}");
        let ear_right_landmarks = dir.file("right_landmarks.json", b"{\"ear\":\"right\"}");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            use_sofa: true,
            sofa: sofa.clone(),
            use_sofa_itd_radius: true,
            sofa_itd_radius_mm: 92.0,
            use_sofa_source_radius: true,
            sofa_source_radius_mm: 87.5,
            masked_magls: true,
            use_head_circ: true,
            head_circ_cm: 58.5,
            use_head_width: true,
            head_width_cm: 15.8,
            use_head_height: true,
            head_height_cm: 23.4,
            use_head_depth: true,
            head_depth_cm: 19.8,
            use_ear_graft: true,
            ear_left_burst: ear_left_burst.clone(),
            ear_right_burst: ear_right_burst.clone(),
            ear_left_landmarks: ear_left_landmarks.clone(),
            ear_right_landmarks: ear_right_landmarks.clone(),
            ear_head_width_mm: 171.2,
            ear_head_height_mm: 211.5,
            ear_head_depth_mm: 214.5,
            ear_grid_res: 72,
            ..Settings::default()
        };
        s.plus.room_quality = RoomQuality::Production;
        // Stale copies must be normalized out of the Plus snapshot: the SOFA,
        // both radii, masked MagLS, and the room fields have a single home in
        // `head.*`/`room.*`.
        s.plus.sofa = Some(PathBuf::from("/stale.sofa"));
        s.plus.sofa_itd_radius_m = Some(0.092);
        s.plus.sofa_source_radius_m = Some(0.0875);
        s.plus.masked_magls = true;
        s.plus.room_preset = RoomPreset::TheaterStage;

        let v = s
            .profile_json("Living room", Some((61, 0.762244)), None, None)
            .expect("a measured head and a room bake");
        assert_eq!(v["schema"], PROFILE_SCHEMA);
        assert_eq!(v["engine"]["mode"], "three-d");
        // Resampling is off by default, so the profile means native: the rate
        // must be absent, not the panel's current 48 kHz target.
        assert!(
            v["engine"].get("sample_rate_hz").is_none(),
            "engine.sample_rate_hz must be absent when the resample toggle is off"
        );
        assert_eq!(v["engine"]["layout"], "stereo");
        assert!(v["engine"]["plus_cfg"]["sofa"].is_null());
        assert!(
            v["engine"]["plus_cfg"]["sofa_itd_radius_m"].is_null(),
            "the ITD radius lives in head.sofa.itd_radius_mm, not plus_cfg"
        );
        assert!(
            v["engine"]["plus_cfg"]["sofa_source_radius_m"].is_null(),
            "the source radius lives in head.sofa.source_radius_mm, not plus_cfg"
        );
        assert_eq!(v["engine"]["plus_cfg"]["masked_magls"], false);
        assert_eq!(v["engine"]["plus_cfg"]["room_preset"], "anechoic");
        assert_eq!(v["engine"]["plus_cfg"]["room_quality"], "preview");
        assert_eq!(v["head"]["source"], "measured-sofa");
        assert_eq!(
            v["head"]["sofa"]["path"].as_str().unwrap(),
            sofa.display().to_string()
        );
        assert_eq!(
            v["head"]["sofa"]["sha256"].as_str().unwrap(),
            sha256_file_hex(&sofa).unwrap()
        );
        assert_eq!(v["head"]["sofa"]["source_radius_mm"], 87.5);
        assert_eq!(v["head"]["sofa"]["masked_magls"], true);
        assert_eq!(v["head"]["measurements"]["head_height_cm"], 23.4);
        assert_eq!(v["head"]["measurements"]["head_depth_cm"], 19.8);
        let ear = v["head"]["ear_graft"]
            .as_object()
            .expect("the ear-graft block is written");
        assert_eq!(ear.len(), 9, "{ear:?}");
        for (key, path) in [
            ("left_burst", &ear_left_burst),
            ("right_burst", &ear_right_burst),
            ("left_landmarks", &ear_left_landmarks),
            ("right_landmarks", &ear_right_landmarks),
        ] {
            assert_eq!(
                v["head"]["ear_graft"][key],
                path.display().to_string(),
                "{key}"
            );
        }
        assert_eq!(ear["head_width_mm"], 171.2);
        assert_eq!(ear["head_height_mm"], 211.5);
        assert_eq!(ear["head_depth_mm"], 214.5);
        assert_eq!(ear["grid_res"], 72);
        assert_eq!(ear["landmarks"], "manual frame-0 UV clicks; no detector");
        assert_eq!(v["head"]["hutubs_match"]["subject_id"], "pp61");
        assert_eq!(v["room"]["preset"], "musikverein");
        assert_eq!(v["room"]["quality"], "production");
        assert_eq!(v["room"]["source"], "preset");
        assert!(v["created_unix_s"].as_u64().unwrap() > 0);
        assert!(
            v["room"]["metadata"]["model"]
                .as_str()
                .unwrap()
                .contains("TVr")
        );

        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&v, dir.path())
            .expect("a profile we wrote must load");
        // The writer states the two machine knobs (`normalized_plus_cfg` keeps
        // them: they describe this machine). The core loader counts them in
        // `ignored` and applies neither, so the GUI note names them too.
        assert_eq!(
            note,
            "ignored 2 unknown profile key(s): engine.plus_cfg.use_cuda, \
             engine.plus_cfg.cuda_tensor_precision"
        );
        assert_eq!(loaded.engine, EngineMode::ThreeD);
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Musikverein));
        assert_eq!(loaded.sofa, sofa);
        assert!(loaded.use_sofa);
        assert!((loaded.sofa_itd_radius_mm - 92.0).abs() < 1e-9);
        assert!((loaded.head_circ_cm - 58.5).abs() < 1e-9);
        assert!(loaded.use_head_width);
        assert!(loaded.use_sofa_source_radius);
        assert!((loaded.sofa_source_radius_mm - 87.5).abs() < 1e-9);
        assert!(loaded.masked_magls);
        assert!(loaded.use_head_height);
        assert!((loaded.head_height_cm - 23.4).abs() < 1e-9);
        assert!(loaded.use_head_depth);
        assert!((loaded.head_depth_cm - 19.8).abs() < 1e-9);
        assert!(loaded.use_ear_graft);
        assert_eq!(loaded.ear_left_burst, ear_left_burst);
        assert_eq!(loaded.ear_right_burst, ear_right_burst);
        assert_eq!(loaded.ear_left_landmarks, ear_left_landmarks);
        assert_eq!(loaded.ear_right_landmarks, ear_right_landmarks);
        assert!((loaded.ear_head_width_mm - 171.2).abs() < 1e-9);
        assert!((loaded.ear_head_height_mm - 211.5).abs() < 1e-9);
        assert!((loaded.ear_head_depth_mm - 214.5).abs() < 1e-9);
        assert_eq!(loaded.ear_grid_res, 72);
        assert_eq!(loaded.plus.room_quality, RoomQuality::Production);
    }

    /// The corrected mode matrix: rooms live in Plus AND 3D, measured heads only
    /// in 3D.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_FORCE_MODE=1` reads every profile as
    /// three-d, so the plus+measured-head refusal below loads instead;
    /// `ABRAS_SABOTAGE_PROFILE_SKIP_CONFLICT=1` disables the one-home check,
    /// so the orphan `plus_cfg.sofa` refusal loads. Either lever reds the test.
    #[test]
    fn profile_v2_mode_matrix_is_enforced() {
        let dir = TempDir::new("v2-matrix");
        let sofa = dir.file("head.sofa", b"head-bytes");
        let hash = sha256_file_hex(&sofa).unwrap();

        // Plus: a room is allowed and live; a head is not.
        let plus = Settings {
            engine: EngineMode::Plus,
            room: RoomChoice::Shoebox(ShoeboxPreset::Cinema),
            ..Settings::default()
        };
        let v_plus = plus
            .profile_json("plus", None, None, None)
            .expect("a plus profile with a room");
        assert!(v_plus.get("head").is_none());
        assert_eq!(v_plus["room"]["preset"], "cinema");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v_plus, dir.path())
            .expect("a plus profile with a room must load");
        assert_eq!(loaded.engine, EngineMode::Plus);
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Cinema));

        // Plus refuses a measured head.
        let mut bad = v_plus.clone();
        bad["head"] = serde_json::json!({
            "source": "measured-sofa",
            "sofa": {"path": sofa.display().to_string(), "sha256": hash},
        });
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("plus + measured head must be refused");
        assert!(err.contains("must not carry a measured head"), "{err}");

        // A plus profile may not smuggle the legacy `plus_cfg.sofa` statement
        // in place of a head either: with no `head.sofa.path` the value has no
        // home and is refused instead of silently applied. The conflict block
        // is skipped by `ABRAS_SABOTAGE_PROFILE_SKIP_CONFLICT=1`, which turns
        // this refusal into a load and reds the assertion.
        let mut bad = v_plus.clone();
        bad["engine"]["plus_cfg"]["sofa"] = serde_json::json!("legacy-head.sofa");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("plus_cfg.sofa without head.sofa.path must be refused");
        assert!(err.contains("head.sofa.path is absent"), "{err}");

        // 3D requires a loadable head with the scan hint.
        let mut bad = v_plus.clone();
        bad["engine"]["mode"] = serde_json::json!("three-d");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("three-d without a head must be refused");
        assert!(err.contains("--sofa-out"), "{err}");
    }

    /// Unknown keys are counted in a note and change nothing else; unknown
    /// values in known keys stop the load.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_ENGINE_MODE_UNKNOWN=1` drops `mode` from
    /// the engine known-key list, so the clean profile's note gains
    /// `engine.mode` and the exact-count assertion reds.
    #[test]
    fn profile_v2_counts_unknown_keys_and_refuses_unknown_values() {
        let dir = TempDir::new("v2-unknown");
        let sofa = dir.file("pp07.sofa", b"sofa-seven");
        let s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa,
            ..Settings::default()
        };
        let v = s.profile_json("seven", None, None, None).unwrap();

        let mut with_extra = v.clone();
        with_extra["mystery"] = serde_json::json!({"x": 1});
        with_extra["engine"]["future_knob"] = serde_json::json!(true);
        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&with_extra, dir.path())
            .expect("unknown keys are ignored, not refused");
        assert!(note.contains("profile.mystery"), "{note}");
        assert!(note.contains("engine.future_knob"), "{note}");
        // The GUI-written profile states the two machine knobs; the loader
        // counts them as ignored host facts (same rule as the core loader).
        assert!(note.contains("engine.plus_cfg.use_cuda"), "{note}");
        assert!(
            note.contains("engine.plus_cfg.cuda_tensor_precision"),
            "{note}"
        );
        assert!(note.contains("4 unknown profile key"), "{note}");
        // The note is the only effect: the unknown keys must not change the
        // applied panel relative to the identical profile without them.
        let mut clean = Settings::default();
        clean
            .apply_profile_json(&v, dir.path())
            .expect("the clean profile loads");
        assert_eq!(loaded.engine, clean.engine);
        assert_eq!(loaded.plus, clean.plus);
        assert_eq!(loaded.room, clean.room);
        assert_eq!(loaded.use_sofa, clean.use_sofa);

        let mut bad = v.clone();
        bad["engine"]["mode"] = serde_json::json!("quadraphonic");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("an unknown engine mode must be refused");
        assert!(err.contains("unknown engine.mode"), "{err}");

        // The retired mode is an unknown mode now: refused with the generic
        // message that names the accepted tokens, not with a special case.
        let mut bad = v.clone();
        bad["engine"]["mode"] = serde_json::json!("reference");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("the retired mode must be refused");
        assert!(err.contains("unknown engine.mode"), "{err}");
        assert!(err.contains("`plus`") && err.contains("`three-d`"), "{err}");

        let mut bad = v.clone();
        bad["room"]["source"] = serde_json::json!("json");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("a room source that disagrees must be refused");
        assert!(err.contains("room.source"), "{err}");

        let mut bad = v;
        bad["schema"] = serde_json::json!("abras-profile/1");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("v1 must be refused with a migration hint");
        assert!(err.contains("re-bake"), "{err}");
    }

    /// Asset hashes and the one-home-per-value rule both stop a bad load, and a
    /// failed load leaves the panel untouched.
    #[test]
    fn profile_v2_verifies_hashes_and_refuses_cross_source_conflicts() {
        let dir = TempDir::new("v2-hash");
        let sofa = dir.file("head.sofa", b"original-bytes");
        let s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: sofa.clone(),
            ..Settings::default()
        };
        let v = s.profile_json("head", None, None, None).unwrap();

        // Tamper with the asset after the bake: the recorded hash no longer matches.
        dir.file("head.sofa", b"tampered-bytes");
        let mut loaded = Settings::default();
        let err = loaded
            .apply_profile_json(&v, dir.path())
            .expect_err("a tampered asset must be refused");
        assert!(err.contains("sha256 mismatch"), "{err}");
        assert!(err.contains("head SOFA"), "{err}");
        // All-or-nothing: a failed load changed nothing.
        assert_eq!(loaded.engine, EngineMode::Plus);
        assert!(!loaded.use_sofa);

        // The same value stated twice with different truths names both sources.
        let mut bad = v.clone();
        bad["engine"]["plus_cfg"]["sofa"] = serde_json::json!("/elsewhere/other.sofa");
        let err = loaded
            .apply_profile_json(&bad, dir.path())
            .expect_err("a cross-source conflict must be refused");
        assert!(err.contains("engine.plus_cfg.sofa"), "{err}");
        assert!(err.contains("head.sofa.path"), "{err}");
    }

    /// `engine.sample_rate_hz` has exactly one meaning: present ⇒ resample to
    /// it, absent ⇒ native. The writer emits it only with the toggle on, and the
    /// loader restores the toggle from the field's presence in both directions.
    #[test]
    fn profile_v2_rate_is_written_only_when_resampling() {
        let dir = TempDir::new("v2-rate");
        let sofa = dir.file("head.sofa", b"native-head-bytes");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa,
            rate: 96_000,
            ..Settings::default()
        };
        assert!(!s.resample, "the resample toggle is off by default");
        let native = s.profile_json("native", None, None, None).unwrap();
        assert!(
            native["engine"].get("sample_rate_hz").is_none(),
            "toggle off ⇒ absent (native), even though the target rate is {}",
            s.rate
        );

        s.resample = true;
        let resampled = s.profile_json("resampled", None, None, None).unwrap();
        assert_eq!(
            resampled["engine"]["sample_rate_hz"], 96_000,
            "toggle on ⇒ present and equal to the target rate"
        );

        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&resampled, dir.path())
            .expect("a resampled profile must load");
        assert!(loaded.resample, "a stated rate turns the resampler on");
        assert_eq!(loaded.rate, 96_000);

        let mut loaded = Settings {
            resample: true,
            rate: 44_100,
            ..Settings::default()
        };
        loaded
            .apply_profile_json(&native, dir.path())
            .expect("a native profile must load");
        assert!(!loaded.resample, "an absent rate means native");
        assert_eq!(loaded.rate, 44_100, "an absent rate leaves the value alone");
    }

    /// A loadable 3D profile with a real SOFA asset, for the apply-time
    /// boundary tests (hash verification needs the file to exist).
    fn three_d_profile(dir: &TempDir) -> serde_json::Value {
        let sofa = dir.file("boundary-head.sofa", b"boundary head bytes");
        let s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa,
            resample: true,
            rate: 96_000,
            use_sofa_itd_radius: true,
            sofa_itd_radius_mm: 90.0,
            use_sofa_source_radius: true,
            sofa_source_radius_mm: 90.0,
            ..Settings::default()
        };
        s.profile_json("boundary", None, None, None)
            .expect("boundary profile JSON")
    }

    /// `apply_profile_json` applies exactly the canonical loader's sample-rate
    /// window: 8 kHz and 384 kHz load, one step outside is refused typed.
    #[test]
    fn apply_profile_json_enforces_the_canonical_sample_rate_window() {
        let dir = TempDir::new("rate-window");
        let base = three_d_profile(&dir);
        for (hz, accepted) in [
            (7_999u64, false),
            (8_000, true),
            (384_000, true),
            (384_001, false),
        ] {
            let mut json = base.clone();
            json["engine"]["sample_rate_hz"] = serde_json::json!(hz);
            let mut loaded = Settings::default();
            match loaded.apply_profile_json(&json, dir.path()) {
                Ok(_) if accepted => {
                    assert!(loaded.resample, "a stated rate turns the resampler on");
                    assert_eq!(loaded.rate, hz as u32);
                }
                Ok(_) => panic!("{hz} Hz must be refused, not applied"),
                Err(e) => {
                    assert!(!accepted, "{hz} Hz must load: {e}");
                    assert!(e.contains("Hz range"), "the refusal lost its range: {e}");
                }
            }
        }
    }

    /// Both SOFA radius fields use the 30..=150 mm window at apply time; the
    /// source radius no longer accepts "any positive length".
    #[test]
    fn apply_profile_json_enforces_the_sofa_radius_window() {
        let dir = TempDir::new("radius-window");
        let base = three_d_profile(&dir);
        for field in ["itd_radius_mm", "source_radius_mm"] {
            for (mm, accepted) in [
                (29.9f64, false),
                (30.0, true),
                (150.0, true),
                (150.1, false),
            ] {
                let mut json = base.clone();
                json["head"]["sofa"][field] = serde_json::json!(mm);
                let mut loaded = Settings::default();
                match loaded.apply_profile_json(&json, dir.path()) {
                    Ok(_) if accepted => {}
                    Ok(_) => panic!("{field} = {mm} must be refused, not applied"),
                    Err(e) => {
                        assert!(!accepted, "{field} = {mm} must load: {e}");
                        assert!(e.contains("mm range"), "the refusal lost its range: {e}");
                    }
                }
            }
        }
    }

    /// The canonical Plus ranges are checked when a profile is applied, not
    /// only when the render settings are questioned later.
    #[test]
    fn apply_profile_json_validates_the_plus_recipe_at_apply_time() {
        let dir = TempDir::new("plus-validate");
        let base = three_d_profile(&dir);
        let mut json = base.clone();
        json["engine"]["plus_cfg"]["width"] = serde_json::json!(2.0);
        let mut loaded = Settings::default();
        let err = loaded
            .apply_profile_json(&json, dir.path())
            .expect_err("an out-of-range plus.width must be refused at apply time");
        assert!(
            err.contains("plus.width"),
            "the refusal must name the field: {err}"
        );
        assert_eq!(
            loaded.plus.width,
            Settings::default().plus.width,
            "a refused profile must not partially apply"
        );

        let mut ok = base;
        ok["engine"]["plus_cfg"]["width"] = serde_json::json!(1.0);
        loaded
            .apply_profile_json(&ok, dir.path())
            .expect("the boundary width must load");
        assert_eq!(loaded.plus.width, 1.0);
    }

    /// The reserved `scan`/`bake` provenance is emitted only when it exists, and
    /// `bake.room_spec` always names the room the `room` section names.
    #[test]
    fn profile_v2_scan_and_bake_provenance_are_present_only_when_set() {
        let dir = TempDir::new("v2-provenance");
        let sofa = dir.file("head.sofa", b"provenance-head");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa,
            ..Settings::default()
        };
        let bare = s.profile_json("bare", None, None, None).unwrap();
        assert!(
            bare.get("scan").is_none(),
            "an untouched scan lane is not provenance"
        );
        assert!(
            bare.get("bake").is_none(),
            "no room selected ⇒ no bake.room_spec to agree with"
        );

        s.scan_dng_text = "/captures/a.dng\n/captures/b.dng".into();
        s.scan_burst = PathBuf::from("/captures/burst");
        s.scan_anchor = ScanAnchor::Apriltag3;
        s.scan_anchor_mm = 40.0;
        s.scan_sofa_out = PathBuf::from("/out/head.sofa");
        s.scan_match_hutubs = true;
        s.scan_grid_res = 32;
        s.room = RoomChoice::Shoebox(ShoeboxPreset::Cinema);
        s.plus.room_quality = RoomQuality::Production;
        let v = s.profile_json("full", None, None, None).unwrap();
        assert_eq!(
            v["scan"]["dng"],
            serde_json::json!(["/captures/a.dng", "/captures/b.dng"])
        );
        assert_eq!(v["scan"]["anchor"], "apriltag3");
        assert_eq!(v["scan"]["anchor_mm"], 40.0);
        assert_eq!(v["scan"]["grid_res"], 32);
        assert_eq!(v["scan"]["match_hutubs"], true);
        assert_eq!(
            v["bake"]["room_spec"],
            format!("{}cinema", pipeline::PRESET_ROOM_SCHEME),
            "bake.room_spec must name the room.preset the room section selects"
        );
        assert_eq!(v["room"]["preset"], "cinema");
        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&v, dir.path())
            .expect("provenance plus a room must load");
        // Only the two stated machine knobs are ignored, as in the core loader.
        assert_eq!(
            note,
            "ignored 2 unknown profile key(s): engine.plus_cfg.use_cuda, \
             engine.plus_cfg.cuda_tensor_precision"
        );
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Cinema));

        // A room JSON wins the room section, so it emits no `room_spec`.
        let json = dir.file("room.json", b"{}");
        s.use_room_json = true;
        s.room_json = json;
        let v = s.profile_json("json-room", None, None, None).unwrap();
        assert!(
            v.get("bake").is_none(),
            "a room-JSON selection carries its path, not a preset room_spec"
        );
        assert_eq!(v["room"]["source"], "json");
        Settings::default()
            .apply_profile_json(&v, dir.path())
            .expect("a room-JSON profile must load");
    }

    /// B1: `scan` is provenance, not panel state. The loader never applies
    /// `scan.*`, so a load→re-save must carry the source section through
    /// verbatim instead of replacing it with the panel's untouched defaults.
    #[test]
    fn profile_v2_scan_provenance_survives_load_resave() {
        let dir = TempDir::new("v2-scan-retain");
        let sofa = dir.file("head.sofa", b"scan-retain-head");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa,
            ..Settings::default()
        };
        s.scan_dng_text = "/captures/a.dng\n/captures/b.dng".into();
        s.scan_burst = PathBuf::from("/captures/burst");
        s.scan_anchor = ScanAnchor::Apriltag3;
        s.scan_anchor_mm = 40.0;
        s.scan_grid_res = 32;
        s.scan_top_k = 12;
        let v = s.profile_json("scan-keep", None, None, None).unwrap();
        assert!(v.get("scan").is_some(), "the source profile states scan");

        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, dir.path())
            .expect("a 3d profile with scan provenance loads");
        assert_eq!(loaded.engine, EngineMode::ThreeD);

        // The panel's own scan lane is untouched, so the re-save must emit the
        // source section, not a fresh default one and not nothing.
        let re = loaded.profile_json("scan-keep", None, None, None).unwrap();
        assert_eq!(
            re["scan"], v["scan"],
            "a GUI load→re-save must preserve the source scan provenance (B1)"
        );
    }

    /// B7: a profile baked by a different build loads with its values applied;
    /// the version difference is a note, never a refusal or an unknown key.
    #[test]
    fn profile_v2_version_mismatch_is_noted_and_values_still_apply() {
        let dir = TempDir::new("v2-version");
        let sofa = dir.file("head.sofa", b"version-head");
        let s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: sofa.clone(),
            ..Settings::default()
        };
        let mut v = s.profile_json("old-build", None, None, None).unwrap();
        v["build"]["abras_version"] = serde_json::json!("0.0.0-old");
        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&v, dir.path())
            .expect("a foreign build version is a note, not a refusal");
        let expected = format!(
            "baked by abras 0.0.0-old; this build is {} — values are still applied",
            env!("CARGO_PKG_VERSION")
        );
        assert!(note.contains(&expected), "{note}");
        assert!(!note.contains("build.abras_version"), "{note}");
        assert_eq!(loaded.engine, EngineMode::ThreeD);
        assert_eq!(loaded.sofa, sofa);
    }

    /// B8: `created_unix_s`, `head.hutubs_match` and `room.metadata` are
    /// provenance only — accepted on load, applied to nothing, and refreshed
    /// (never copied) by the next save.
    #[test]
    fn profile_v2_provenance_only_keys_are_accepted_and_refreshed() {
        let dir = TempDir::new("v2-provenance-only");
        let sofa = dir.file("head.sofa", b"provenance-only-head");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: sofa.clone(),
            ..Settings::default()
        };
        s.room = RoomChoice::Shoebox(ShoeboxPreset::Cinema);
        s.plus.room_quality = RoomQuality::Production;
        let mut source = s
            .profile_json("prov", Some((61, 0.762244)), None, None)
            .unwrap();
        source["created_unix_s"] = serde_json::json!(1_234_567_890u64);
        source["head"]["hutubs_match"] = serde_json::json!({
            "subject_id": "pp61",
            "distance": 0.762244,
            "measured_set": "pp61_HRIRs_measured_uncompressed.sofa",
        });
        source["room"]["metadata"] = serde_json::json!({"model": "stale-model", "future": 1});

        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&source, dir.path())
            .expect("provenance-only keys are accepted");
        for key in ["created_unix_s", "hutubs_match", "room.metadata"] {
            assert!(!note.contains(key), "`{key}` must not be reported: {note}");
        }
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Cinema));
        assert_eq!(loaded.plus.room_quality, RoomQuality::Production);
        assert_eq!(loaded.sofa, sofa);

        let re = loaded.profile_json("prov", None, None, None).unwrap();
        assert!(
            re["created_unix_s"].as_u64().unwrap() > 1_234_567_890,
            "a save stamps fresh creation time"
        );
        assert!(
            re["head"].get("hutubs_match").is_none(),
            "no matched subject was passed, so none is written"
        );
        let model = re["room"]["metadata"]["model"].as_str().unwrap();
        assert!(model.contains("TVr"), "{model}");
        assert_ne!(model, "stale-model");
    }

    /// `profile: "custom"` is a full-snapshot statement, exactly as in the core
    /// loader: a partial custom `plus_cfg` must be refused, not silently filled
    /// from `PlusCfg::default()`.
    #[test]
    fn profile_v2_custom_requires_the_full_plus_snapshot() {
        let mut s = Settings {
            engine: EngineMode::Plus,
            ..Settings::default()
        };
        s.plus = PlusCfg::from_profile(PlusProfile::Custom);
        let v = s.profile_json("custom", None, None, None).unwrap();
        // The writer always states the full snapshot; it must load.
        Settings::default()
            .apply_profile_json(&v, Path::new("."))
            .expect("a full custom snapshot must load");

        // Drop one tunable and the file states only half the truth: refuse it,
        // naming the key, instead of applying a Studio default it never named.
        let mut partial = v.clone();
        partial["engine"]["plus_cfg"]
            .as_object_mut()
            .unwrap()
            .remove("width");
        let err = Settings::default()
            .apply_profile_json(&partial, Path::new("."))
            .expect_err("a partial custom snapshot must be refused");
        assert!(err.contains("full `engine.plus_cfg` snapshot"), "{err}");
        assert!(err.contains("width"), "{err}");

        // The machine knobs are host facts: their absence stays legal.
        let mut no_knobs = v.clone();
        let cfg = no_knobs["engine"]["plus_cfg"].as_object_mut().unwrap();
        cfg.remove("use_cuda");
        cfg.remove("cuda_tensor_precision");
        Settings::default()
            .apply_profile_json(&no_knobs, Path::new("."))
            .expect("the machine knobs may stay absent");

        // Only `custom` is a full-snapshot statement: a preset profile may omit
        // tunables, which are then filled from the preset `profile` names (the
        // CLI/daemon merge), not from serde's Studio default.
        let mut preset_partial = v;
        preset_partial["engine"]["plus_cfg"]["profile"] = serde_json::json!("studio");
        preset_partial["engine"]["plus_cfg"]
            .as_object_mut()
            .unwrap()
            .remove("width");
        Settings::default()
            .apply_profile_json(&preset_partial, Path::new("."))
            .expect("a preset profile may omit tunables");
    }

    /// G1: a partial non-Studio `plus_cfg` merges over the preset its `profile`
    /// names, exactly like the CLI (`apply_plus_key` over
    /// `PlusCfg::from_profile`) and the daemon (`bundle_dsp_tunables`). Stated
    /// keys win; every unstated tunable is the preset's, never serde's Studio
    /// fill.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_PLUS_MERGE_IGNORED=1` keeps the bare
    /// serde deserialization, so the unstated `center_focus`/`externalize`
    /// fall back to Studio and this test reds.
    #[test]
    fn profile_v2_partial_non_studio_plus_merges_over_the_stated_preset() {
        let v = serde_json::json!({
            "schema": PROFILE_SCHEMA,
            "engine": {
                "mode": "plus",
                "plus_cfg": {"profile": "cinema", "width": 1.1},
            },
        });
        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&v, Path::new("."))
            .expect("a partial cinema bundle must load");
        assert!(note.is_empty(), "unexpected note: {note}");

        // The exact values the CLI and the daemon compute: `from_profile` of
        // the stated preset, with the document's stated keys on top.
        let cinema = PlusCfg::from_profile(PlusProfile::Cinema);
        let studio = PlusCfg::from_profile(PlusProfile::Studio);
        assert_ne!(cinema.center_focus, studio.center_focus);
        assert_ne!(cinema.externalize, studio.externalize);
        assert_eq!(loaded.plus.profile, PlusProfile::Cinema);
        assert_eq!(loaded.plus.width, 1.1, "the stated key wins");
        assert_eq!(loaded.plus.center_focus, cinema.center_focus);
        assert_eq!(loaded.plus.externalize, cinema.externalize);
        assert_eq!(loaded.plus.surround_depth, cinema.surround_depth);
        assert_eq!(loaded.plus.bass_mono_hz, cinema.bass_mono_hz);
        assert_eq!(loaded.plus.bass_trim_db, cinema.bass_trim_db);
        assert_eq!(loaded.plus.phantom_decomb, cinema.phantom_decomb);

        // The merge follows the stated token, not one hard-coded preset.
        let mut pure = v.clone();
        pure["engine"]["plus_cfg"]["profile"] = serde_json::json!("pure");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&pure, Path::new("."))
            .expect("a partial pure bundle must load");
        let pure = PlusCfg::from_profile(PlusProfile::Pure);
        assert_eq!(loaded.plus.width, 1.1, "the stated key still wins");
        assert_eq!(loaded.plus.center_focus, pure.center_focus);
        assert_eq!(loaded.plus.externalize, pure.externalize);
        assert_eq!(loaded.plus.phantom_decomb, pure.phantom_decomb);
    }

    /// G2: the GUI's XTC token vocabulary is the core loader's, token for
    /// token — exact match, no trimming, no case folding. A bundle accepted
    /// here must be accepted by `abras --profile-load`, and a token the core
    /// refuses must not be silently normalized by the GUI.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_XTC_GUI_CASE_FOLD=1` restores the old
    /// trim+case folding, so the GUI accepts `Binaural`/` binaural ` while the
    /// core does not and the parity assertions red.
    #[test]
    fn xtc_tokens_match_the_core_loader_exactly() {
        use abras_core::profile_bundle::{BundleXtcHrir, BundleXtcMode};
        for token in [
            "off",
            "none",
            "binaural",
            "xtc",
            "stereo",
            "xtc-stereo",
            "xtc_stereo",
        ] {
            assert!(XtcMode::parse(token).is_some(), "GUI must accept `{token}`");
            assert!(
                BundleXtcMode::parse(token).is_some(),
                "the core must accept `{token}`"
            );
        }
        for token in [
            "Off",
            "OFF",
            "Binaural",
            " binaural ",
            "binaural ",
            "stereo\n",
            "",
        ] {
            assert_eq!(
                XtcMode::parse(token).is_some(),
                BundleXtcMode::parse(token).is_some(),
                "GUI and core must agree on `{token}`"
            );
            assert!(
                XtcMode::parse(token).is_none(),
                "`{token}` is not a core token"
            );
        }
        for token in ["sphere", "model", "measured", "sofa"] {
            assert!(
                XtcHrirSource::parse(token).is_some(),
                "GUI must accept `{token}`"
            );
            assert!(
                BundleXtcHrir::parse(token).is_some(),
                "the core must accept `{token}`"
            );
        }
        for token in ["Sphere", "SPHERE", " measured ", "sofa ", ""] {
            assert_eq!(
                XtcHrirSource::parse(token).is_some(),
                BundleXtcHrir::parse(token).is_some(),
                "GUI and core must agree on `{token}`"
            );
            assert!(
                XtcHrirSource::parse(token).is_none(),
                "`{token}` is not a core token"
            );
        }
    }

    /// G3: `engine.layout` is case-insensitive in the core loader
    /// (`eq_ignore_ascii_case("stereo")`); the GUI must accept the same
    /// spellings instead of refusing a bundle the CLI loads.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_LAYOUT_CASE_EXACT=1` restores the
    /// case-sensitive check, so `STEREO` is refused and this test reds.
    #[test]
    fn profile_v2_layout_case_matches_the_core() {
        let base = serde_json::json!({
            "schema": PROFILE_SCHEMA,
            "engine": {
                "mode": "plus",
                "plus_cfg": {},
            },
        });
        for spelling in ["stereo", "STEREO", "Stereo", "sTeReO"] {
            let mut v = base.clone();
            v["engine"]["layout"] = serde_json::json!(spelling);
            Settings::default()
                .apply_profile_json(&v, Path::new("."))
                .unwrap_or_else(|e| panic!("layout `{spelling}` must load: {e}"));
        }
        // Neither loader trims, so surrounding whitespace stays refused.
        for spelling in ["5.1", " stereo", "stereo ", "quad"] {
            let mut v = base.clone();
            v["engine"]["layout"] = serde_json::json!(spelling);
            let err = Settings::default()
                .apply_profile_json(&v, Path::new("."))
                .expect_err("the unsupported layout must be refused");
            assert!(err.contains("unsupported engine.layout"), "{err}");
        }
    }

    /// gate 6: unknown keys nested inside `engine.xtc` / `engine.vbe` /
    /// `engine.retinex` and `engine.plus_cfg.atmosphere` are counted in the
    /// load note, exactly like the core loader. Serde would drop them without
    /// a trace.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_NESTED_UNKNOWN_SKIP=1` skips all four
    /// counts, so the note misses the keys and this test reds.
    #[test]
    fn profile_v2_counts_nested_unknown_keys_like_the_core() {
        let mut v = serde_json::json!({
            "schema": PROFILE_SCHEMA,
            "engine": {
                "mode": "plus",
                "plus_cfg": {
                    "atmosphere": {"temp_c": 21.5, "future_atmos": 1},
                },
                "xtc": {"mode": "off", "future_xtc": 1},
                "vbe": {"enable": false, "future_vbe": 1},
                "retinex": {"enable": false, "future_retinex": 1},
            },
        });
        let note = Settings::default()
            .apply_profile_json(&v, Path::new("."))
            .expect("unknown nested keys are counted, not refused");
        for key in [
            "engine.xtc.future_xtc",
            "engine.vbe.future_vbe",
            "engine.retinex.future_retinex",
            "engine.plus_cfg.atmosphere.future_atmos",
        ] {
            assert!(note.contains(key), "`{key}` missing from: {note}");
        }
        assert!(note.contains("4 unknown profile key"), "{note}");

        // The same profile without the nested extras must stay note-free, so
        // the count is the unknown keys' doing and not a blanket note.
        v["engine"]["plus_cfg"] = serde_json::json!({});
        v["engine"]["xtc"] = serde_json::json!({"mode": "off"});
        v["engine"]["vbe"] = serde_json::json!({"enable": false});
        v["engine"]["retinex"] = serde_json::json!({"enable": false});
        let note = Settings::default()
            .apply_profile_json(&v, Path::new("."))
            .expect("the clean profile loads");
        assert!(note.is_empty(), "unexpected note: {note}");
    }

    /// gap 4: `engine.vbe` is validated at the bundle's stated rate when it
    /// states one, exactly like the core loader
    /// (`sample_rate_hz.unwrap_or(48_000)`, `profile_bundle.rs`). An 8 kHz
    /// bundle whose active VBE band top (300 Hz × 2^4 = 4800 Hz) reaches
    /// 0.45 × 8000 = 3600 Hz must be refused on load, not accepted at the
    /// 48 kHz nominal; the same block without a stated rate loads because the
    /// nominal is 48 kHz.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_VBE_RATE_NOMINAL=1` restores the hard-coded
    /// 48 kHz check, so the 8 kHz refusal leg loads and this test reds.
    #[test]
    fn profile_v2_vbe_validates_at_the_stated_rate() {
        let mut v = serde_json::json!({
            "schema": PROFILE_SCHEMA,
            "engine": {
                "mode": "plus",
                "plus_cfg": {},
                "sample_rate_hz": 8_000,
                "vbe": {"enable": true, "cutoff_hz": 300.0, "band_hi_oct": 4.0},
            },
        });
        let err = Settings::default()
            .apply_profile_json(&v, Path::new("."))
            .expect_err("the active VBE above 0.45 × 8 kHz must be refused");
        assert!(err.contains("engine.vbe"), "{err}");
        assert!(err.contains("harmonic band top"), "{err}");

        // Without the stated rate the 48 kHz nominal applies, where the same
        // block is legal (4800 Hz < 0.45 × 48000 = 21600 Hz).
        v["engine"]
            .as_object_mut()
            .unwrap()
            .remove("sample_rate_hz");
        Settings::default()
            .apply_profile_json(&v, Path::new("."))
            .expect("the 48 kHz nominal accepts the same block");

        // A stated rate that fits the band top is accepted too, so the check
        // follows the field rather than always refusing a stated rate.
        v["engine"]["sample_rate_hz"] = serde_json::json!(48_000);
        Settings::default()
            .apply_profile_json(&v, Path::new("."))
            .expect("a stated 48 kHz accepts the same block");
    }

    /// The stated `engine.plus_cfg` machine knobs are host facts: the core
    /// loader moves them from `plus_keys` into `ignored` and never applies them
    /// (`profile_bundle.rs:951-958`, pinned by
    /// `profile_bundle_contract.rs::custom_profile_with_the_full_snapshot_loads`).
    /// The GUI must count them the same way — its note names them — while the
    /// panel keeps the knob values belonging to this machine.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_MACHINE_KNOB_NOT_IGNORED=1` skips the
    /// count, so the note loses both names and this test reds.
    #[test]
    fn profile_v2_counts_machine_knobs_as_ignored_like_the_core() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../abras-core/tests/fixtures/profile_bundle");
        let path = fixtures.join("custom_full.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()));
        let value: serde_json::Value = serde_json::from_str(&text).expect("the fixture is JSON");

        // The core on the same bytes: both knobs are ignored, neither is
        // applied, and its note names them.
        let core = abras_core::profile_bundle::load(&path).expect("the core loads its fixture");
        for key in ["use_cuda", "cuda_tensor_precision"] {
            let dotted = format!("engine.plus_cfg.{key}");
            assert!(core.ignored.contains(&dotted), "{:?}", core.ignored);
            assert!(!core.plus_keys.contains(key), "{:?}", core.plus_keys);
        }
        let core_note = core.ignored_note().expect("a note is produced");
        assert!(
            core_note.contains("engine.plus_cfg.use_cuda"),
            "{core_note}"
        );
        assert!(
            core_note.contains("engine.plus_cfg.cuda_tensor_precision"),
            "{core_note}"
        );

        // The GUI on the same bytes: the same two names in the note, the same
        // two values never applied — the panel's own knobs survive the load.
        let mut gui = Settings::default();
        gui.plus.use_cuda = true;
        gui.plus.cuda_tensor_precision = abras_core::blackwell::CudaTensorPrecision::Fp8E4m3;
        let note = gui
            .apply_profile_json(&value, &fixtures)
            .expect("the GUI loads the core's fixture");
        assert_eq!(
            note,
            "ignored 2 unknown profile key(s): engine.plus_cfg.use_cuda, \
             engine.plus_cfg.cuda_tensor_precision"
        );
        assert!(gui.plus.use_cuda, "the panel's use_cuda must stand");
        assert_eq!(
            gui.plus.cuda_tensor_precision,
            abras_core::blackwell::CudaTensorPrecision::Fp8E4m3,
            "the panel's precision must stand"
        );
    }

    /// The `custom` required set is reflected from `PlusCfg`'s serde shape in
    /// both readers. Prove the GUI stays in lockstep with the core by loading
    /// the core contract's own fixture family and by removing every required
    /// key in turn: no key may be silently defaulted, no machine knob required.
    #[test]
    fn the_core_custom_fixtures_load_and_every_required_key_is_enforced() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../abras-core/tests/fixtures/profile_bundle");
        let read = |name: &str| -> serde_json::Value {
            let path = fixtures.join(name);
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()));
            serde_json::from_str(&text).expect("the fixture is JSON")
        };

        // The core's positive half: a full custom snapshot loads in the GUI
        // reader with the values the core contract asserts. The fixture states
        // the two machine knobs; the core's contract pins `ignored` to exactly
        // those two, so the GUI note must name exactly those two.
        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&read("custom_full.json"), &fixtures)
            .expect("the core's full custom fixture must load in the GUI reader");
        assert_eq!(
            note,
            "ignored 2 unknown profile key(s): engine.plus_cfg.use_cuda, \
             engine.plus_cfg.cuda_tensor_precision"
        );
        assert_eq!(loaded.engine, EngineMode::Plus);
        assert_eq!(loaded.plus.profile, PlusProfile::Custom);
        assert!((loaded.plus.width - 1.33).abs() < f64::EPSILON);
        assert!(loaded.plus.exact_ntt);

        // `nupola` is outside the serde shape: counted in the note, never
        // applied and never required — the core loader's unknown-key rule.
        let mut nupola = Settings::default();
        let note = nupola
            .apply_profile_json(&read("custom_nupola_ignored.json"), &fixtures)
            .expect("an unstatable `nupola` must not stop the load");
        assert!(note.contains("nupola"), "{note}");
        // `nupola` plus the fixture's two stated machine knobs: the core
        // contract pins the same three-key `ignored` set.
        assert!(note.contains("3 unknown profile key"), "{note}");
        assert!(nupola.plus.nupola, "the serde default must stand");

        // Every renderable key the fixture states is required: removing any one
        // must be refused, with that exact key named in the missing list. With
        // the positive load above, the set is pinned exactly: the GUI requires
        // no key the fixture omits, and requires every key it states — the same
        // 28 the core contract asserts for `custom_full.json`.
        let full = read("custom_full.json");
        let plus = full["engine"]["plus_cfg"]
            .as_object()
            .expect("the fixture states a plus_cfg object");
        let mut required: Vec<&str> = plus
            .keys()
            .map(String::as_str)
            .filter(|key| !matches!(*key, "use_cuda" | "cuda_tensor_precision"))
            .collect();
        required.sort_unstable();
        assert_eq!(required.len(), 28, "{required:?}");
        // `profile` is the statement itself, not a tunable: without it serde's
        // default (Studio) applies and the file no longer claims a custom
        // snapshot. The core loader behaves the same way (`plus.profile` gates
        // its rule), so this is parity, not a hole.
        let mut unstated = full.clone();
        unstated["engine"]["plus_cfg"]
            .as_object_mut()
            .expect("plus_cfg stays an object")
            .remove("profile");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&unstated, &fixtures)
            .expect("without `profile` the file no longer claims `custom`");
        assert_eq!(loaded.plus.profile, PlusProfile::Studio);
        for key in required.into_iter().filter(|key| *key != "profile") {
            let mut partial = full.clone();
            partial["engine"]["plus_cfg"]
                .as_object_mut()
                .expect("plus_cfg stays an object")
                .remove(key);
            let err = Settings::default()
                .apply_profile_json(&partial, &fixtures)
                .err()
                .unwrap_or_else(|| panic!("removing `{key}` must be refused"));
            assert!(
                err.contains("full `engine.plus_cfg` snapshot"),
                "{key}: {err}"
            );
            let missing = err
                .split("missing: ")
                .nth(1)
                .unwrap_or_else(|| panic!("the refusal must list the missing keys: {err}"));
            assert!(
                missing.split(", ").any(|named| named == key),
                "`{key}` must be named in `{missing}`"
            );
        }

        // The machine knobs are host facts: their absence stays legal.
        let mut knobs = full;
        {
            let cfg = knobs["engine"]["plus_cfg"]
                .as_object_mut()
                .expect("plus_cfg stays an object");
            cfg.remove("use_cuda");
            cfg.remove("cuda_tensor_precision");
        }
        Settings::default()
            .apply_profile_json(&knobs, &fixtures)
            .expect("the machine knobs are host facts and may stay absent");
    }

    /// The reserved `bake.room_spec` must accept every room the `room` section
    /// can name — including the two legacy presets and a room JSON — exactly as
    /// the core loader does, so a profile this panel writes round-trips here and
    /// a CLI-written profile loads here.
    #[test]
    fn bake_room_spec_accepts_every_preset_and_room_json_like_the_core() {
        for preset in ShoeboxPreset::ALL {
            let s = Settings {
                engine: EngineMode::Plus,
                room: RoomChoice::Shoebox(preset),
                ..Settings::default()
            };
            let v = s.profile_json("preset", None, None, None).unwrap();
            assert_eq!(v["room"]["preset"], preset.as_str());
            assert_eq!(
                v["bake"]["room_spec"],
                format!("{}{}", pipeline::PRESET_ROOM_SCHEME, preset.as_str()),
                "{preset:?} must carry its room spec"
            );
            let mut loaded = Settings::default();
            loaded
                .apply_profile_json(&v, Path::new("."))
                .unwrap_or_else(|e| panic!("{preset:?} must round-trip: {e}"));
            assert_eq!(loaded.room, RoomChoice::Shoebox(preset));
            // The bare preset name is the core's other accepted spelling.
            let mut bare = v.clone();
            bare["bake"]["room_spec"] = serde_json::json!(preset.as_str());
            Settings::default()
                .apply_profile_json(&bare, Path::new("."))
                .unwrap_or_else(|e| panic!("{preset:?} bare spelling must load: {e}"));
            // Null is "not stated", never a contradiction, and `bake` may carry
            // no `room_spec` at all.
            let mut unstated = v.clone();
            unstated["bake"]["room_spec"] = serde_json::Value::Null;
            Settings::default()
                .apply_profile_json(&unstated, Path::new("."))
                .unwrap_or_else(|e| panic!("{preset:?} null room_spec must load: {e}"));
            let mut empty_bake = v.clone();
            empty_bake["bake"] = serde_json::json!({ "assets": { "note": "baked" } });
            Settings::default()
                .apply_profile_json(&empty_bake, Path::new("."))
                .unwrap_or_else(|e| panic!("{preset:?} bake without room_spec must load: {e}"));
            // A spec naming another room is still refused.
            let mut wrong = v.clone();
            wrong["bake"]["room_spec"] =
                serde_json::json!(format!("{}anechoic", pipeline::PRESET_ROOM_SCHEME));
            assert!(
                Settings::default()
                    .apply_profile_json(&wrong, Path::new("."))
                    .is_err(),
                "{preset:?} must refuse a disagreeing spec"
            );
        }

        // A room JSON carries its own path as the spec, as the CLI writes it.
        let dir = TempDir::new("bake-json");
        let json = dir.file("room.json", b"{}");
        let s = Settings {
            engine: EngineMode::Plus,
            use_room_json: true,
            room_json: json.clone(),
            ..Settings::default()
        };
        let mut v = s.profile_json("json", None, None, None).unwrap();
        assert!(
            v.get("bake").is_none(),
            "the writer states no spec for a room JSON"
        );
        v["bake"] = serde_json::json!({ "room_spec": json.display().to_string() });
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, dir.path())
            .expect("a CLI-style room-JSON spec must load");
        assert!(loaded.use_room_json);
        assert_eq!(loaded.room_json, json);
        // Null is "not stated" for a room JSON too; a bare preset name is not
        // its resolved path and stays refused.
        let mut unstated = v.clone();
        unstated["bake"] = serde_json::json!({ "room_spec": null });
        Settings::default()
            .apply_profile_json(&unstated, dir.path())
            .expect("a null room_spec is not stated");
        // An absolute spec still matches: a relative `room.json.path` resolves
        // against the profile's own directory, exactly like the core's
        // `asset.path`, so the older resolved-path spelling keeps loading.
        let mut relative = v.clone();
        relative["room"]["json"]["path"] = serde_json::json!("room.json");
        relative["bake"] = serde_json::json!({ "room_spec": json.display().to_string() });
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&relative, dir.path())
            .expect("a relative room JSON is compared after resolving it");
        assert_eq!(loaded.room_json, json);
        // R2-12: the CLI writer emits one canonical form for both — the
        // sidecar-relative spelling (`"room.json"`), resolved against the
        // sidecar's own directory before the comparison.
        let mut sidecar_relative = v.clone();
        sidecar_relative["room"]["json"]["path"] = serde_json::json!("room.json");
        sidecar_relative["bake"] = serde_json::json!({ "room_spec": "room.json" });
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&sidecar_relative, dir.path())
            .expect("the CLI writer's sidecar-relative spec must load");
        assert_eq!(loaded.room_json, json);
        // Resolving must not turn the check into a wildcard: a spec naming a
        // different asset in the same directory is still refused.
        let mut other_asset = sidecar_relative.clone();
        other_asset["bake"] = serde_json::json!({ "room_spec": "other.json" });
        assert!(
            Settings::default()
                .apply_profile_json(&other_asset, dir.path())
                .is_err(),
            "a spec naming another relative asset must be refused"
        );
        let mut bare = v.clone();
        bare["bake"]["room_spec"] = serde_json::json!("cinema");
        assert!(
            Settings::default()
                .apply_profile_json(&bare, dir.path())
                .is_err(),
            "a bare preset name is not a room JSON's resolved path"
        );
        // A preset spec with a room JSON contradicts the selection.
        v["bake"]["room_spec"] =
            serde_json::json!(format!("{}cinema", pipeline::PRESET_ROOM_SCHEME));
        assert!(
            Settings::default()
                .apply_profile_json(&v, dir.path())
                .is_err()
        );
    }

    /// The easy-flow install passes the synthesized room IR; the writer records
    /// it in `bake.assets.brir` with the same path-and-hash shape as
    /// `head.sofa`, and the profile loads with the asset present. A missing IR
    /// is refused, not hashed as empty, and a sidecar written without one
    /// carries no `bake.assets` at all.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_PROFILE_SKIP_BRIR=1` drops the asset and the
    /// path/hash assertions go red.
    #[test]
    fn bake_assets_record_the_room_brir_path_and_hash() {
        let dir = TempDir::new("bake-brir");
        let brir = dir.file("brir.wav", b"room-brir-bytes");
        let s = Settings {
            engine: EngineMode::Plus,
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            ..Settings::default()
        };

        let v = s
            .profile_json("room", None, None, Some(&brir))
            .expect("a profile with a room IR writes");
        assert_eq!(
            v["bake"]["room_spec"],
            format!(
                "{}{}",
                pipeline::PRESET_ROOM_SCHEME,
                ShoeboxPreset::Musikverein.as_str()
            ),
            "the spec still ships beside the asset"
        );
        assert_eq!(
            v["bake"]["assets"]["brir"]["path"],
            brir.display().to_string()
        );
        assert_eq!(
            v["bake"]["assets"]["brir"]["sha256"],
            sha256_file_hex(&brir).expect("the fixture hashes")
        );

        // The loader accepts the section and still resolves the room.
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, dir.path())
            .expect("a profile carrying bake.assets.brir must load");
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Musikverein));

        // A sidecar written without the IR (the plain bake path) states no
        // assets: absent, not an empty object.
        let plain = s.profile_json("plain", None, None, None).unwrap();
        assert!(plain["bake"].get("assets").is_none());

        // A missing IR is a refusal naming the file, never a hash of nothing.
        let missing = dir.path().join("absent.wav");
        let err = s
            .profile_json("missing", None, None, Some(&missing))
            .unwrap_err();
        assert!(err.contains("absent.wav"), "{err}");
    }

    /// A minimal `abras-profile/2` document for the room-spelling tests: Plus
    /// mode (rooms allowed, no measured head), an empty Plus snapshot, and the
    /// given `room` object.
    fn plus_room_profile(room: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "schema": PROFILE_SCHEMA,
            "name": "room-spellings",
            "engine": { "mode": "plus", "plus_cfg": {} },
            "room": room,
        })
    }

    /// `room.preset` is one vocabulary across the CLI, the core, the daemon and
    /// the GUI: the anechoic switches, the legacy `cinema-hall` alias, and
    /// every `ShoeboxPreset::parse` spelling. A bundle the CLI writes must not
    /// be refused here, and the duplicate-statement check must compare the
    /// resolved preset, not the raw spelling.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_SETTINGS_ROOM_PRESET_STRICT=1` restores the
    /// pre-fix exact-only rule, so every alias leg below reds.
    #[test]
    fn room_preset_spellings_match_the_core_and_cli() {
        for text in ["anechoic", "none", "off", "ANECHOIC", " off "] {
            let mut loaded = Settings::default();
            loaded
                .apply_profile_json(
                    &plus_room_profile(serde_json::json!({ "preset": text })),
                    Path::new("."),
                )
                .unwrap_or_else(|e| panic!("{text:?} must load as anechoic: {e}"));
            assert_eq!(loaded.room, RoomChoice::Anechoic, "{text:?}");
        }
        for (text, preset) in [
            ("cinema-hall", ShoeboxPreset::TheaterStage),
            ("theater-stage", ShoeboxPreset::TheaterStage),
            ("Theatre", ShoeboxPreset::TheaterStage),
            ("musikverein", ShoeboxPreset::Musikverein),
            ("Vienna", ShoeboxPreset::Musikverein),
            ("live-room", ShoeboxPreset::StudioLiveRoom),
        ] {
            let mut loaded = Settings::default();
            loaded
                .apply_profile_json(
                    &plus_room_profile(serde_json::json!({ "preset": text })),
                    Path::new("."),
                )
                .unwrap_or_else(|e| panic!("{text:?} must load: {e}"));
            assert_eq!(loaded.room, RoomChoice::Shoebox(preset), "{text:?}");
        }
        // Every canonical name the GUI writer emits reads back as itself.
        for preset in ShoeboxPreset::ALL {
            let mut loaded = Settings::default();
            loaded
                .apply_profile_json(
                    &plus_room_profile(serde_json::json!({ "preset": preset.as_str() })),
                    Path::new("."),
                )
                .unwrap_or_else(|e| panic!("{preset:?} canonical name must load: {e}"));
            assert_eq!(loaded.room, RoomChoice::Shoebox(preset), "{preset:?}");
        }
        // Unknown and wrong-typed values are still refused, naming the key.
        let err = Settings::default()
            .apply_profile_json(
                &plus_room_profile(serde_json::json!({ "preset": "bogus" })),
                Path::new("."),
            )
            .unwrap_err();
        assert!(err.contains("room.preset"), "{err}");
        let err = Settings::default()
            .apply_profile_json(
                &plus_room_profile(serde_json::json!({ "preset": 7 })),
                Path::new("."),
            )
            .unwrap_err();
        assert!(err.contains("room.preset"), "{err}");

        // The `engine.plus_cfg.room_preset` duplicate-statement check compares
        // the parsed preset: an alias spelling agrees with the canonical
        // legacy name, and a genuinely different preset is still refused.
        let mut agreeing = plus_room_profile(serde_json::json!({ "preset": "cinema-hall" }));
        agreeing["engine"]["plus_cfg"]["room_preset"] = serde_json::json!("theater-stage");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&agreeing, Path::new("."))
            .expect("an alias must agree with the canonical legacy name");
        assert_eq!(
            loaded.room,
            RoomChoice::Shoebox(ShoeboxPreset::TheaterStage)
        );
        let mut disagreeing = plus_room_profile(serde_json::json!({ "preset": "cinema-hall" }));
        disagreeing["engine"]["plus_cfg"]["room_preset"] = serde_json::json!("control-room");
        let err = Settings::default()
            .apply_profile_json(&disagreeing, Path::new("."))
            .unwrap_err();
        assert!(err.contains("room.preset"), "{err}");

        // `bake.room_spec` resolves the alias to its preset, exactly like the
        // core loader's `spec == preset.as_str()` arm.
        let mut baked = plus_room_profile(serde_json::json!({ "preset": "cinema-hall" }));
        baked["bake"] = serde_json::json!({
            "room_spec": format!("{}theater", pipeline::PRESET_ROOM_SCHEME),
        });
        Settings::default()
            .apply_profile_json(&baked, Path::new("."))
            .expect("the scheme spec names the room the alias resolves to");
    }

    /// `bake.assets.brir` is verified exactly like the core loader: the stated
    /// path resolves against the sidecar directory, the digest must match, and
    /// unknown siblings inside `bake.assets` are counted. Before this check
    /// the GUI accepted a bundle whose room IR had been changed or deleted —
    /// one the core/daemon refuses.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_PROFILE_SKIP_HASH=1` skips the digest
    /// comparison, so the tamper leg below reds.
    #[test]
    fn bake_assets_brir_is_verified_like_the_core() {
        let dir = TempDir::new("bake-brir-verify");
        let brir = dir.file("brir.wav", b"room-brir-bytes");
        let s = Settings {
            engine: EngineMode::Plus,
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            ..Settings::default()
        };
        let v = s.profile_json("room", None, None, Some(&brir)).unwrap();

        // The recorded bytes load.
        Settings::default()
            .apply_profile_json(&v, dir.path())
            .expect("the recorded BRIR loads");

        // The digest is load-bearing: tamper with the bytes.
        dir.file("brir.wav", b"tampered-brir-bytes");
        let err = Settings::default()
            .apply_profile_json(&v, dir.path())
            .expect_err("a tampered room IR must be refused");
        assert!(err.contains("sha256 mismatch"), "{err}");
        assert!(err.contains("BRIR"), "{err}");
        dir.file("brir.wav", b"room-brir-bytes");

        // A missing hash and a missing file are refusals, never silent skips.
        let mut no_hash = v.clone();
        no_hash["bake"]["assets"]["brir"]
            .as_object_mut()
            .unwrap()
            .remove("sha256");
        let err = Settings::default()
            .apply_profile_json(&no_hash, dir.path())
            .expect_err("a BRIR without a hash must be refused");
        assert!(err.contains("sha256"), "{err}");
        let mut gone = v.clone();
        gone["bake"]["assets"]["brir"]["path"] =
            serde_json::json!(dir.path().join("absent.wav").display().to_string());
        let err = Settings::default()
            .apply_profile_json(&gone, dir.path())
            .expect_err("a missing BRIR must be refused");
        assert!(err.contains("does not exist"), "{err}");

        // Unknown siblings inside `bake.assets` are counted, not swallowed.
        let mut sibling = v.clone();
        sibling["bake"]["assets"]["note"] = serde_json::json!("baked");
        let note = Settings::default()
            .apply_profile_json(&sibling, dir.path())
            .expect("an unknown asset sibling still loads");
        assert!(note.contains("bake.assets.note"), "{note}");

        // The section itself must be an object.
        let mut bad = v.clone();
        bad["bake"]["assets"] = serde_json::json!(7);
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .unwrap_err();
        assert!(err.contains("bake.assets"), "{err}");
    }

    /// `head.source` is optional, and when present it must name the head the
    /// profile actually carries; `.ply` meshes load like `.obj`.
    #[test]
    fn profile_v2_head_source_is_optional_and_ply_meshes_load() {
        let dir = TempDir::new("v2-head-source");
        let sofa = dir.file("head.sofa", b"sofa-head");
        let s = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa,
            ..Settings::default()
        };
        let v = s.profile_json("measured", None, None, None).unwrap();

        // Omitted source: the present section decides, exactly like the CLI.
        let mut without = v.clone();
        without["head"].as_object_mut().unwrap().remove("source");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&without, dir.path())
            .expect("head.source is optional in abras-profile/2");
        assert!(loaded.use_sofa);
        assert_eq!(loaded.sofa, s.sofa);

        // A source naming an absent head is refused.
        let mut bad = v.clone();
        bad["head"]["source"] = serde_json::json!("bem-mesh");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("bem-mesh with no head_mesh must be refused");
        assert!(err.contains("head.head_mesh"), "{err}");

        // A source that names no loadable head is refused with the scan hint.
        let mut bad = v.clone();
        bad["head"]["source"] = serde_json::json!("synthetic");
        let err = Settings::default()
            .apply_profile_json(&bad, dir.path())
            .expect_err("a source that names no loadable head must be refused");
        assert!(err.contains("names no loadable head"), "{err}");

        // A `.ply` mesh is loadable, exactly like the CLI's staging path.
        let ply = dir.file("head.ply", b"ply\nformat ascii 1.0\n");
        let mesh = Settings {
            engine: EngineMode::ThreeD,
            use_head_mesh: true,
            head_mesh: ply.clone(),
            ..Settings::default()
        };
        let v = mesh.profile_json("ply-head", None, None, None).unwrap();
        assert_eq!(v["head"]["source"], "bem-mesh");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, dir.path())
            .expect("a .ply BEM head must load");
        assert!(loaded.use_head_mesh);
        assert_eq!(loaded.head_mesh, ply);
    }

    /// The scan submenu's argument vector has to be the CLI's own spelling.
    #[test]
    fn scan_args_mirror_the_scan_cli() {
        let mut s = Settings::default();
        assert!(s.scan_args().is_err(), "an empty scan cannot be planned");
        s.scan_dng_text = "/captures/a.dng\n/captures/b.dng".into();
        s.scan_anchor = ScanAnchor::Apriltag3;
        s.scan_anchor_mm = 40.0;
        s.scan_burst = PathBuf::from("/captures/burst");
        s.scan_match_hutubs = true;
        s.hutubs_csv = PathBuf::from("/data/AntrhopometricMeasures.csv");
        s.use_head_circ = true;
        s.head_circ_cm = 57.0;
        s.scan_out = PathBuf::from("/out/head.obj");
        s.scan_sofa_out = PathBuf::from("/out/head.sofa");
        let a = s.scan_args().expect("complete scan plan");
        assert_eq!(a.iter().filter(|x| *x == "--dng").count(), 2, "{a:?}");
        let get = |flag: &str| a.iter().position(|x| x == flag).map(|i| a[i + 1].as_str());
        assert_eq!(get("--anchor"), Some("apriltag3"));
        assert_eq!(get("--anchor-mm"), Some("40"));
        assert_eq!(get("--burst"), Some("/captures/burst"));
        assert_eq!(get("--head-circ-cm"), Some("57"));
        assert_eq!(get("--sofa-out"), Some("/out/head.sofa"));
        assert_eq!(get("--out"), Some("/out/head.obj"));
        assert!(
            s.scan_command_preview()
                .unwrap()
                .starts_with("abras-scan --dng /captures/a.dng")
        );
        // The preview is shell data, not a command: a path holding shell
        // metacharacters must be quoted, or copy-paste would expand it.
        let mut risky = s.clone();
        risky.scan_out = PathBuf::from("/out/$(rm -rf ~).obj");
        let preview = risky.scan_command_preview().unwrap();
        assert!(
            preview.contains("'/out/$(rm -rf ~).obj'"),
            "an unsafe path must be single-quoted: {preview}"
        );
        s.scan_match_hutubs = false;
        assert!(s.scan_args().is_err(), "--sofa-out requires the match");
    }

    /// The CLI's automatic pinna-landmark detector is reachable: with the
    /// toggle on, the ear-graft argv carries `--auto-landmarks` and neither
    /// seed flag (the CLI refuses the pair), and a missing seed file is no
    /// longer an error. Off keeps the manual path and its existence guard.
    #[test]
    fn ear_graft_auto_landmarks_omit_the_seed_files() {
        let mut s = Settings {
            use_ear_graft: true,
            ear_left_burst: PathBuf::from("/bursts/left"),
            ear_right_burst: PathBuf::from("/bursts/right"),
            scan_out: PathBuf::from("/out/head.obj"),
            ear_auto_landmarks: true,
            ..Settings::default()
        };
        let argv = s
            .ear_graft_args()
            .expect("auto landmarks need no seed files");
        assert!(argv.iter().any(|w| w == "--auto-landmarks"), "{argv:?}");
        for absent in ["--left-landmarks", "--right-landmarks"] {
            assert!(
                !argv.iter().any(|w| w == absent),
                "{absent} conflicts with --auto-landmarks: {argv:?}"
            );
        }
        s.ear_auto_landmarks = false;
        let error = s
            .ear_graft_args()
            .expect_err("the manual path requires the seed files");
        assert!(error.contains("does not exist"), "{error}");
    }

    /// The ranked HUTUBS export the CLI documents for the GUI Live Test is
    /// reachable: a directory plus `--top-k` reach the argv, and the pair
    /// without `--match-hutubs` is refused like `--sofa-out`.
    #[test]
    fn scan_ranked_sofa_export_reaches_the_argv() {
        let mut s = Settings {
            scan_dng_text: "/captures/a.dng".into(),
            scan_out: PathBuf::from("/out/head.obj"),
            scan_match_hutubs: true,
            scan_sofa_out_dir: PathBuf::from("/out/ranked"),
            scan_top_k: 12,
            ..Settings::default()
        };
        let a = s.scan_args().expect("a ranked export plans");
        let get = |flag: &str| a.iter().position(|x| x == flag).map(|i| a[i + 1].as_str());
        assert_eq!(get("--sofa-out-dir"), Some("/out/ranked"), "{a:?}");
        assert_eq!(get("--top-k"), Some("12"), "{a:?}");
        // Writer and reader: the ranked export is part of the `scan` section
        // (`abras-config/1` carries it through the profile-shaped view; the
        // profile itself states `scan` only for a personalization session).
        let section = s.scan_section().expect("scan inputs emit provenance");
        assert_eq!(section["sofa_out_dir"], "/out/ranked", "{section}");
        assert_eq!(section["top_k"], 12, "{section}");
        let engine = Settings::default()
            .profile_json("scan reader", None, None, None)
            .expect("a Normal profile writes")
            .get("engine")
            .cloned()
            .expect("the profile states an engine");
        let doc = serde_json::json!({
            "schema": CONFIG_SCHEMA,
            "engine": engine,
            "scan": {"dng": ["/captures/a.dng"], "sofa_out_dir": "/out/ranked", "top_k": 12},
        });
        let loaded = Settings::apply_config_json(&doc, Path::new("/")).expect("the section loads");
        assert_eq!(loaded.scan_sofa_out_dir, PathBuf::from("/out/ranked"));
        assert_eq!(loaded.scan_top_k, 12);
        s.scan_match_hutubs = false;
        let error = s
            .scan_args()
            .expect_err("--sofa-out-dir requires the HUTUBS match");
        assert!(error.contains("sofa-out-dir"), "{error}");
    }

    /// The four atmosphere flags reach `abras-scan` only when they differ from
    /// the core default, and an out-of-range value refuses the whole command
    /// instead of producing an argv the CLI parser rejects. SABOTAGE
    /// `ABRAS_SABOTAGE_GUI_SCAN_ATMOSPHERE=1` forces every flag, so the
    /// untouched-default leg goes red.
    #[test]
    fn scan_atmosphere_flags_are_emitted_only_when_non_default() {
        let mut s = Settings {
            scan_dng_text: "/captures/a.dng".into(),
            scan_out: PathBuf::from("/out/head.obj"),
            ..Settings::default()
        };
        let default_args = s.scan_args().expect("a scan with defaults plans");
        for flag in [
            "--room-temp-c",
            "--room-rh",
            "--co2-ppm",
            "--room-pressure-kpa",
        ] {
            assert!(
                !default_args.iter().any(|arg| arg == flag),
                "default atmosphere must not emit {flag}: {default_args:?}"
            );
        }

        s.scan_atmosphere = AtmosphereCfg {
            temp_c: 0.0,
            rh_pct: 100.0,
            co2_ppm: 10_000.0,
            pressure_kpa: 50.0,
        };
        let args = s.scan_args().expect("a non-default atmosphere plans");
        let get = |flag: &str| {
            args.iter()
                .position(|x| x == flag)
                .map(|i| args[i + 1].as_str())
        };
        assert_eq!(get("--room-temp-c"), Some("0"));
        assert_eq!(get("--room-rh"), Some("100"));
        assert_eq!(get("--co2-ppm"), Some("10000"));
        assert_eq!(get("--room-pressure-kpa"), Some("50"));

        // One flag outside the CLI's span refuses the command by name.
        s.scan_atmosphere.rh_pct = 100.1;
        let error = s.scan_args().expect_err("out-of-range humidity refuses");
        assert!(error.contains("atmosphere"), "{error}");

        // Provenance carries the non-default values and nothing at defaults.
        s.scan_atmosphere = AtmosphereCfg {
            temp_c: 18.25,
            ..AtmosphereCfg::default()
        };
        let scan = s.scan_section().expect("scan inputs emit provenance");
        assert_eq!(scan["atmosphere"]["temp_c"], 18.25);
        assert!(scan["atmosphere"].get("rh_pct").is_none());
        let default_scan = Settings {
            scan_dng_text: "/captures/a.dng".into(),
            scan_out: PathBuf::from("/out/head.obj"),
            ..Settings::default()
        }
        .scan_section()
        .expect("scan inputs emit provenance");
        assert!(default_scan.get("atmosphere").is_none());
    }

    /// The card roster is complete and stable: six ISO/IEC 7810 ID-1 payment cards in
    /// RU/US/EU horizontal+vertical order, unique CLI names, and the four new variants
    /// serialise and reach the scan argv under those names.
    #[test]
    fn scan_anchor_roster_lists_every_payment_card_in_stable_order() {
        assert_eq!(ScanAnchor::ALL.len(), 8);
        let names: Vec<&str> = ScanAnchor::ALL.iter().map(|a| a.as_str()).collect();
        assert_eq!(
            names,
            [
                "russian-card",
                "russian-card-vertical",
                "us-card",
                "us-card-vertical",
                "eu-card",
                "eu-card-vertical",
                "apriltag3",
                "charuco",
            ],
            "roster order is stable: RU h/v, US h/v, EU h/v, then fiducials"
        );
        assert_eq!(
            ScanAnchor::ALL
                .iter()
                .filter(|a| a.is_payment_card())
                .count(),
            6
        );
        for a in ScanAnchor::ALL {
            assert!(!a.label().is_empty(), "{a:?} needs a label");
            assert_eq!(a.is_payment_card(), !a.uses_anchor_mm(), "{a:?}");
        }

        for (anchor, name) in [
            (ScanAnchor::UsCard, "us-card"),
            (ScanAnchor::UsCardVertical, "us-card-vertical"),
            (ScanAnchor::EuCard, "eu-card"),
            (ScanAnchor::EuCardVertical, "eu-card-vertical"),
        ] {
            let mut s = Settings {
                scan_dng_text: "/captures/a.dng".into(),
                scan_anchor: anchor,
                ..Settings::default()
            };
            let scan = s.scan_section().expect("scan inputs emit provenance");
            assert_eq!(scan["anchor"], name, "{name}");
            assert!(
                scan.get("anchor_mm").is_none(),
                "a payment card takes no --anchor-mm: {name}"
            );

            // The argv round-trip: the same name reaches `abras-scan --anchor`.
            s.scan_out = PathBuf::from("/out/head.obj");
            let args = s.scan_args().expect("a scan with an anchor plans");
            let got = args
                .windows(2)
                .find(|w| w[0] == "--anchor")
                .map(|w| w[1].as_str());
            assert_eq!(got, Some(name));
            assert!(
                !args.iter().any(|x| x == "--anchor-mm"),
                "a payment card takes no --anchor-mm: {args:?}"
            );
        }
    }

    /// The scan preview is shell data, not a command: every argument is quoted
    /// for a POSIX shell, and the quoting is checked by feeding it back to `sh`.
    #[test]
    fn the_scan_preview_quotes_every_unsafe_word_for_a_posix_shell() {
        for safe in ["abras-scan", "--dng", "/out/head.obj", "a=b@c%+d,e"] {
            assert_eq!(shell_quote(safe), safe);
        }
        // Empty, only-`$`, embedded quote, embedded newline, backslash, globs.
        assert_eq!(shell_quote(""), "''");
        assert_eq!(shell_quote("$"), "'$'");
        assert_eq!(shell_quote("$(rm -rf ~)"), "'$(rm -rf ~)'");
        assert_eq!(shell_quote("it's"), r#"'it'\''s'"#);
        assert_eq!(shell_quote("a\nb"), "'a\nb'");
        assert_eq!(shell_quote("back\\slash"), "'back\\slash'");
        assert_eq!(shell_quote("* ? [x]"), "'* ? [x]'");

        // The rule is only right if a real shell gives the word back unchanged.
        // The samples are harmless on purpose: if quoting ever broke, the worst
        // one runs `echo x`, never a destructive command.
        #[cfg(unix)]
        for arg in [
            "",
            "$",
            "a b",
            "it's",
            "line\nbreak",
            "back\\slash",
            "semi;colon",
            "sub$(echo x)",
            "tab\there",
        ] {
            let script = format!("printf %s {}", shell_quote(arg));
            let out = std::process::Command::new("sh")
                .arg("-c")
                .arg(&script)
                .output()
                .expect("sh must be available for the quoting round-trip");
            assert!(out.status.success(), "{script:?}: {out:?}");
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                arg,
                "script {script:?} did not reproduce the argument"
            );
        }
    }

    fn read_config(path: &Path) -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).expect("read the saved config"))
            .expect("parse the saved config")
    }

    /// A 3D session with every persisted knob moved off its default, so a
    /// round-trip that drops one field cannot pass.
    fn fully_customized_config_session(dir: &TempDir) -> Settings {
        let sofa = dir.file("head.sofa", b"config-roundtrip-sofa-bytes");
        let boost = dir.file("boost.ir", b"config-roundtrip-ir-bytes");
        let hutubs = dir.file("hutubs.csv", b"subject,distance\npp01,0.5\n");
        let mut s = Settings {
            engine: EngineMode::ThreeD,
            room: RoomChoice::Shoebox(ShoeboxPreset::Musikverein),
            use_sofa: true,
            sofa,
            use_sofa_itd_radius: true,
            sofa_itd_radius_mm: 92.5,
            use_sofa_source_radius: true,
            sofa_source_radius_mm: 88.5,
            masked_magls: true,
            use_head_circ: true,
            head_circ_cm: 58.5,
            use_head_width: true,
            head_width_cm: 15.7,
            use_head_height: true,
            head_height_cm: 22.9,
            use_head_depth: true,
            head_depth_cm: 19.9,
            hutubs_csv: hutubs,
            profile_dir: dir.path().join("profiles"),
            profile_name: "Evening session".to_string(),
            bake_export_sofa: false,
            profile_sidecar_path: dir
                .path()
                .join("chosen/arbitrary-sidecar.json")
                .display()
                .to_string(),
            use_ear_graft: true,
            ear_left_burst: dir.path().join("left-burst"),
            ear_right_burst: dir.path().join("right-burst"),
            ear_left_landmarks: dir.path().join("left-landmarks.json"),
            ear_right_landmarks: dir.path().join("right-landmarks.json"),
            ear_head_width_mm: 170.0,
            ear_head_height_mm: 210.5,
            ear_head_depth_mm: 215.5,
            ear_grid_res: 48,
            scan_dng_text: "frame0.png\nframe1.png".to_string(),
            scan_ref_opcodes: dir.path().join("opcodes.dng"),
            scan_burst: dir.path().join("burst"),
            scan_anchor: ScanAnchor::Apriltag3,
            scan_anchor_mm: 55.0,
            scan_card_corners: "1,2,3,4,5,6,7,8".to_string(),
            scan_match_hutubs: true,
            scan_sofa_out: dir.path().join("scan-out.sofa"),
            scan_max_edge_mm: 12.5,
            scan_remesh_max_faces: 28000,
            scan_grid_res: 32,
            scan_out: dir.path().join("scan.obj"),
            scan_cuda: true,
            scan_cuda_precision: CudaTensorPrecision::Nvfp4E2m1,
            format: Format::Wav,
            flac_level: 3,
            depth: BitDepth::F32,
            dither: Dither::TriangularHp,
            copy_metadata: false,
            overwrite: true,
            sha256: true,
            tp_ratio: Ratio::X16,
            limiter: true,
            setpoint_db: Some(-2.5),
            gain_db: -1.25,
            attack_ms: 3.5,
            release_ms: 120.0,
            link_transient_pct: 80.0,
            link_release_pct: 40.0,
            ceiling_db: -1.5,
            lookahead_ms: 7.5,
            limit_ratio: Some(Ratio::X8),
            limit_style: LimiterStyle::Punchy,
            limit_clip_db: 1.5,
            dc_block: true,
            transducer: TransducerProfile::StudioMonitor5In,
            transducer_calibration: TransducerCalibration {
                enabled: true,
                re0_ohm: 300.0,
                sensitivity_db_mw: 101.5,
                drive_spl_db: 96.0,
            },
            resample: true,
            rate: 96000,
            resample_depth: BitDepth::S16,
            use_resample_depth: true,
            precision: 27.0,
            resample_dither: Dither::Wannamaker,
            cheby: true,
            ir: true,
            ir_file: boost,
            ir_norm: 0.5,
            ir_gtype: Some(Gtype::Peak),
            ir_wet: 0.8,
            ir_dry: 0.3,
            use_ir_dry: true,
            ir_minp: 2048,
            ir_maxp: 8192,
            ir_length: 0.5,
            order: Some(vec![
                Slot::Fl,
                Slot::Fr,
                Slot::Fc,
                Slot::Lfe,
                Slot::Bl,
                Slot::Br,
                Slot::Sl,
                Slot::Sr,
            ]),
            block: 8192,
            queue_blocks: 32,
            stream: 1,
            meter_ppm_type: PpmType::Fast,
            meter_hold: MeterHold::Infinite,
            meter_scale: MeterScale::RACK,
            ..Settings::default()
        };
        s.plus.width = 1.25;
        s.plus.center_focus = 0.85;
        s.plus.surround_depth = 1.20;
        s.plus.externalize = 0.40;
        s.plus.bass_mono_hz = 95.0;
        s.plus.bass_trim_db = -1.5;
        s.plus.phantom_decomb = 0.25;
        s.plus.lfe_gain_db = 2.5;
        s.plus.lfe_lf_trim = true;
        s.plus.lfe_lpf = false;
        s.plus.distance_m = 2.4;
        s.plus.head_radius_m = 0.091;
        s.plus.torso_height_m = 0.29;
        s.plus.pinna_shelf_db = 1.25;
        s.plus.ear_canal_mm = 27.0;
        s.plus.use_slepian_tail = true;
        s.plus.use_fdn_velvet = true;
        s.plus.use_warped_decorr = true;
        s.plus.exact_ntt = true;
        s.plus.room_quality = RoomQuality::Production;
        s.upmix.enable = true;
        s.upmix.center_extract = 0.65;
        s.upmix.surround_level = 1.10;
        s.upmix.rear_level = 0.95;
        s.upmix.lfe_cutoff_hz = 90.0;
        s.upmix.decorrelate = 0.8;
        s.upmix.top_hpf_hz = 190.0;
        s.upmix.top_lpf_hz = Some(16000.0);
        s.upmix.tilt_db_per_oct = 1.5;
        s.upmix.wide_pan = 0.4;
        s.upmix.stn_assist = false;
        s.enhance.vbass.enable = true;
        s.enhance.vbass.cutoff_hz = 85.0;
        s.enhance.vbass.gain_db = 3.0;
        s.enhance.vbass.amount = 0.6;
        s.enhance.vbass.harmonic_decay = 0.7;
        s.enhance.vbass.transient_punch = 0.9;
        s.enhance.detail.enable = true;
        s.enhance.detail.intensity = 0.5;
        s.enhance.detail.bias = 0.6;
        s.enhance.detail.transient_weight = 1.0;
        s.enhance.detail.presence_tilt_db = 3.5;
        s.unmask.enable = true;
        s.unmask.recover = 0.5;
        s.unmask.tame = 0.25;
        s.unmask.max_gain_db = 6.0;
        s.unmask.bias = -0.3;
        s.unmask.brighten = 0.4;
        s
    }

    #[test]
    fn config_round_trips_a_fully_customized_3d_session() {
        let dir = TempDir::new("config-roundtrip-3d");
        let session = fully_customized_config_session(&dir);
        let first = dir.path().join("session.json");
        session
            .save_config(&first)
            .expect("a full 3D session saves");

        let saved = read_config(&first);
        assert_eq!(saved["schema"], CONFIG_SCHEMA);
        assert_eq!(saved["name"], "Evening session");
        assert_eq!(saved["engine"]["mode"], "three-d");
        assert_eq!(saved["engine"]["sample_rate_hz"].as_u64(), Some(96000));
        assert_eq!(saved["profile"]["bake_export_sofa"], false);
        assert_eq!(
            saved["profile"]["sidecar_path"].as_str(),
            Some(session.profile_sidecar_path.as_str()),
            "the G5 sidecar path must be part of the config bundle"
        );
        assert_eq!(saved["output"]["format"], "wav");
        assert_eq!(saved["output"]["flac_level"].as_u64(), Some(3));
        assert_eq!(saved["advanced"]["order"], "FL FR FC LFE BL BR SL SR");
        assert_eq!(saved["advanced"]["block"].as_u64(), Some(8192));
        assert_eq!(saved["ir"]["gtype"], "Peak");
        assert_eq!(saved["true_peak"]["limit_style"], "Punchy");
        assert_eq!(saved["true_peak"]["limit_ratio"], "x8");
        assert_eq!(
            saved["mastering"]["upmix"]["center_extract"].as_f64(),
            Some(0.65)
        );
        assert_eq!(
            saved["mastering"]["unmask"]["max_gain_db"].as_f64(),
            Some(6.0)
        );
        assert_eq!(saved["meters"]["ppm_type"], "fast");
        assert_eq!(saved["meters"]["hold"], "infinite");
        assert_eq!(saved["meters"]["scale"], "rack");

        let loaded =
            Settings::load_config(&first, dir.path()).expect("a config we wrote must load");
        assert_eq!(loaded.engine, EngineMode::ThreeD);
        assert_eq!(loaded.room, RoomChoice::Shoebox(ShoeboxPreset::Musikverein));
        assert_eq!(loaded.sofa, session.sofa);
        assert!(loaded.use_sofa && loaded.masked_magls);
        assert!((loaded.sofa_itd_radius_mm - 92.5).abs() < 1e-12);
        assert!((loaded.sofa_source_radius_mm - 88.5).abs() < 1e-12);
        assert_eq!(loaded.profile_name, "Evening session");
        assert_eq!(loaded.profile_dir, session.profile_dir);
        assert_eq!(
            loaded.profile_sidecar_path, session.profile_sidecar_path,
            "the config reload dropped the chosen abras-profile/2 path"
        );
        assert_eq!(loaded.hutubs_csv, session.hutubs_csv);
        assert!(!loaded.bake_export_sofa);
        assert_eq!(loaded.ear_grid_res, 48);
        assert_eq!(loaded.ear_left_burst, session.ear_left_burst);
        assert!(loaded.use_ear_graft);
        assert_eq!(loaded.format, Format::Wav);
        assert_eq!(loaded.depth, BitDepth::F32);
        assert_eq!(loaded.dither, Dither::TriangularHp);
        assert_eq!(loaded.tp_ratio, Ratio::X16);
        assert_eq!(loaded.limit_ratio, Some(Ratio::X8));
        assert_eq!(loaded.limit_style, LimiterStyle::Punchy);
        assert_eq!(loaded.transducer, TransducerProfile::StudioMonitor5In);
        assert_eq!(loaded.setpoint_db, Some(-2.5));
        assert!((loaded.gain_db + 1.25).abs() < 1e-12);
        assert_eq!(loaded.rate, 96000);
        assert!(loaded.resample && loaded.cheby && loaded.use_resample_depth);
        assert!((loaded.precision - 27.0).abs() < 1e-12);
        assert_eq!(loaded.resample_dither, Dither::Wannamaker);
        assert_eq!(loaded.ir_gtype, Some(Gtype::Peak));
        assert_eq!(loaded.ir_file, session.ir_file);
        assert!((loaded.ir_wet - 0.8).abs() < 1e-12);
        assert_eq!(loaded.ir_minp, 2048);
        assert_eq!(loaded.ir_maxp, 8192);
        assert_eq!(loaded.order, session.order);
        assert_eq!(loaded.block, 8192);
        assert_eq!(loaded.queue_blocks, 32);
        assert_eq!(loaded.stream, 1);
        assert_eq!(loaded.scan_anchor, ScanAnchor::Apriltag3);
        assert_eq!(loaded.scan_anchor_mm, 55.0);
        assert_eq!(loaded.scan_dng_text, "frame0.png\nframe1.png");
        assert_eq!(loaded.scan_grid_res, 32);
        assert_eq!(loaded.scan_remesh_max_faces, 28000);
        assert_eq!(loaded.scan_max_edge_mm, 12.5);
        assert!(loaded.scan_cuda);
        assert_eq!(loaded.scan_cuda_precision, CudaTensorPrecision::Nvfp4E2m1);
        assert!((loaded.upmix.center_extract - 0.65).abs() < 1e-12);
        assert_eq!(loaded.upmix.top_lpf_hz, Some(16000.0));
        assert!(loaded.enhance.vbass.enable && loaded.enhance.detail.enable);
        assert!((loaded.unmask.max_gain_db - 6.0).abs() < 1e-12);
        assert!((loaded.plus.width - 1.25).abs() < 1e-12);
        assert!((loaded.plus.torso_height_m - 0.29).abs() < 1e-12);
        assert!(loaded.plus.use_fdn_velvet && loaded.plus.exact_ntt);
        assert_eq!(loaded.plus.room_quality, RoomQuality::Production);
        assert_eq!(loaded.meter_ppm_type, PpmType::Fast);
        assert_eq!(loaded.meter_hold, MeterHold::Infinite);
        assert_eq!(loaded.meter_scale, MeterScale::RACK);
        assert_eq!(loaded.meter_options(), session.meter_options());

        // Every persisted field, not a chosen subset: a config must re-save to
        // itself except for the creation timestamp. The sabotage switch drops one
        // restore assignment and this comparison must go red.
        let second = dir.path().join("resaved.json");
        loaded
            .save_config(&second)
            .expect("the loaded session re-saves");
        let mut before = read_config(&first);
        let mut after = read_config(&second);
        before.as_object_mut().unwrap().remove("created_unix_s");
        after.as_object_mut().unwrap().remove("created_unix_s");
        assert_eq!(
            before, after,
            "a dropped or unrestored config field shows up here"
        );
    }

    /// The G5 sidecar path follows the config's own path rule: a relative value
    /// resolves against the config file's directory, so a moved bundle still
    /// names its sidecar, and a non-string value is refused typed rather than
    /// silently defaulted. `ABRAS_SABOTAGE_SETTINGS_IGNORE_PROFILE_SIDECAR_PATH=1`
    /// drops the reader and the first assertion reds.
    #[test]
    fn the_profile_sidecar_path_resolves_against_the_config_directory() {
        let dir = TempDir::new("config-sidecar-path");
        // A default session is a complete loadable config; only the path under
        // test differs from it.
        let mut raw = Settings::default()
            .config_json()
            .expect("a default session writes a config");
        raw["profile"]["sidecar_path"] = serde_json::json!("sidecars/session.json");
        let loaded =
            Settings::apply_config_json(&raw, dir.path()).expect("a complete config loads");
        assert_eq!(
            loaded.profile_sidecar_path,
            dir.path()
                .join("sidecars/session.json")
                .display()
                .to_string(),
            "a relative sidecar path must resolve against the config directory"
        );

        let mut bad = Settings::default()
            .config_json()
            .expect("a default session writes a config");
        bad["profile"]["sidecar_path"] = serde_json::json!(7);
        let error = Settings::apply_config_json(&bad, dir.path())
            .expect_err("a non-string sidecar path must be refused");
        assert!(
            error.contains("`profile.sidecar_path` must be a string"),
            "the refusal must name the key, got: {error}"
        );
    }

    #[test]
    fn config_round_trips_plus_engine() {
        let dir = TempDir::new("config-roundtrip-modes");
        let room = dir.file("plus-room.json", b"{\"name\":\"plus room\"}");

        // Plus: a room JSON (relative-asset path) plus Plus/room knobs.
        let mut plus = Settings {
            engine: EngineMode::Plus,
            use_room_json: true,
            room_json: room.clone(),
            format: Format::Wav,
            ..Settings::default()
        };
        plus.plus.width = 1.1;
        plus.plus.room_quality = RoomQuality::Production;
        plus.upmix.enable = true;
        let plus_path = dir.path().join("plus.json");
        plus.save_config(&plus_path).expect("a plus session saves");
        let loaded = Settings::load_config(&plus_path, dir.path()).expect("plus loads");
        assert_eq!(loaded.engine, EngineMode::Plus);
        assert!(loaded.use_room_json);
        assert_eq!(loaded.room_json, room);
        assert_eq!(loaded.room, RoomChoice::Anechoic);
        assert!((loaded.plus.width - 1.1).abs() < 1e-12);
        assert_eq!(loaded.plus.room_quality, RoomQuality::Production);
        assert!(loaded.upmix.enable);
        let plus_resaved = dir.path().join("plus-resaved.json");
        loaded.save_config(&plus_resaved).expect("plus re-saves");
        let mut before = read_config(&plus_path);
        let mut after = read_config(&plus_resaved);
        before.as_object_mut().unwrap().remove("created_unix_s");
        after.as_object_mut().unwrap().remove("created_unix_s");
        assert_eq!(before, after);
    }

    /// H4 item 7: the `hptf` section is live persistence — save/load
    /// round-trips every key, a re-save is byte-identical, and the frozen
    /// `abras-profile/2` document carries none of it (two sessions differing
    /// only in hptf fields write the same profile bytes).
    #[test]
    fn hptf_config_round_trips_and_the_profile_schema_is_untouched() {
        use abras_core::hptf::ensemble::EnsembleMode;
        use abras_core::hptf::fec::{AcousticClass, FecPolicy};
        use abras_core::hptf::global_fit::RegularizeMode;

        let dir = TempDir::new("config-hptf");
        let target = dir.file(
            "target.csv",
            b"# df target\n20,-6.0\n1000,0.0\n20000,-4.5\n",
        );
        let session = Settings {
            hptf_processing: HptfProcessing {
                mode: EnsembleMode::UpperVariance { alpha: 1.5 },
                alpha: 1.5,
                regularize: RegularizeMode::On,
                fec: FecPolicy::Off,
                acoustic_class: AcousticClass::InEar,
            },
            hptf_target_curve: target.clone(),
            hptf_target_policy: HptfTargetPolicyCfg::Iso226,
            hptf_iso226_playback_phon: 55.0,
            hptf_iso226_reference_phon: 80.0,
            hptf_canal_gain_db: Some(2.5),
            hptf_stand_to_ear: HptfStandToEar {
                mode: abras_core::stand_to_ear::CaptureMode::InEar,
                canal_mm: 26.0,
                probe_depth_mm: 5.0,
                source: HptfStandToEarSource::Ideal,
            },
            hptf_last_bake: dir.path().join("head.hptf.json"),
            hptf_dataset_dir: dir.path().join("hutubs"),
            hptf_chosen_subject: "pp61".to_string(),
            ..Settings::default()
        };
        let path = dir.path().join("config.json");
        session.save_config(&path).expect("an hptf session saves");

        let saved = read_config(&path);
        assert_eq!(saved["schema"], CONFIG_SCHEMA);
        assert_eq!(saved["hptf"]["processing"]["mode"], "upper-variance");
        assert_eq!(saved["hptf"]["processing"]["alpha"].as_f64(), Some(1.5));
        assert_eq!(saved["hptf"]["processing"]["regularize"], "on");
        assert_eq!(saved["hptf"]["processing"]["fec"], "off");
        assert_eq!(saved["hptf"]["processing"]["acoustic_class"], "in-ear");
        assert_eq!(
            saved["hptf"]["target_curve"].as_str(),
            Some(target.display().to_string().as_str())
        );
        assert_eq!(saved["hptf"]["target_policy"], "iso226");
        assert_eq!(saved["hptf"]["iso226_playback_phon"].as_f64(), Some(55.0));
        assert_eq!(saved["hptf"]["iso226_reference_phon"].as_f64(), Some(80.0));
        assert_eq!(saved["hptf"]["canal_gain_db"].as_f64(), Some(2.5));
        assert_eq!(saved["hptf"]["stand_to_ear"]["mode"], "in-ear");
        assert_eq!(
            saved["hptf"]["stand_to_ear"]["canal_mm"].as_f64(),
            Some(26.0)
        );
        assert_eq!(
            saved["hptf"]["stand_to_ear"]["probe_depth_mm"].as_f64(),
            Some(5.0)
        );
        assert_eq!(saved["hptf"]["stand_to_ear"]["source"], "ideal");
        assert_eq!(
            saved["hptf"]["last_bake"].as_str(),
            Some(session.hptf_last_bake.display().to_string().as_str())
        );
        assert_eq!(
            saved["hptf"]["dataset_dir"].as_str(),
            Some(session.hptf_dataset_dir.display().to_string().as_str())
        );
        assert_eq!(saved["hptf"]["chosen_subject"].as_str(), Some("pp61"));

        let loaded = Settings::load_config(&path, dir.path()).expect("the hptf config loads");
        assert_eq!(loaded.hptf_processing, session.hptf_processing);
        assert_eq!(loaded.hptf_target_curve, target);
        assert_eq!(loaded.hptf_target_policy, HptfTargetPolicyCfg::Iso226);
        assert_eq!(loaded.hptf_iso226_playback_phon, 55.0);
        assert_eq!(loaded.hptf_iso226_reference_phon, 80.0);
        let resolved_policy = loaded
            .hptf_target_policy()
            .expect("the loaded iso226 policy resolves")
            .expect("iso226 must return a policy");
        assert_eq!(resolved_policy.compensation().playback_phon(), 55.0);
        assert_eq!(resolved_policy.compensation().reference_phon(), 80.0);
        assert!(
            Settings::default()
                .hptf_target_policy()
                .expect("flat resolves")
                .is_none(),
            "the default (flat) session has no policy object"
        );
        assert_eq!(loaded.hptf_canal_gain_db, Some(2.5));
        assert_eq!(loaded.hptf_stand_to_ear, session.hptf_stand_to_ear);
        assert_eq!(loaded.hptf_last_bake, session.hptf_last_bake);
        assert_eq!(loaded.hptf_dataset_dir, session.hptf_dataset_dir);
        assert_eq!(loaded.hptf_chosen_subject, session.hptf_chosen_subject);

        // Every persisted field, not a chosen subset: the re-save must match the
        // first save except for the creation timestamp.
        let second = dir.path().join("resaved.json");
        loaded
            .save_config(&second)
            .expect("the loaded session re-saves");
        let mut before = read_config(&path);
        let mut after = read_config(&second);
        before.as_object_mut().unwrap().remove("created_unix_s");
        after.as_object_mut().unwrap().remove("created_unix_s");
        assert_eq!(before, after, "an unrestored hptf field shows up here");

        // A sidecar-relative target resolves against the config's own directory
        // (the R2-12 rule `ir.file` and `scan.*` already follow).
        let mut relative = before.clone();
        relative["hptf"]["target_curve"] = serde_json::json!("target.csv");
        relative["hptf"]["dataset_dir"] = serde_json::json!("hutubs");
        let relative_path = dir.path().join("relative.json");
        std::fs::write(
            &relative_path,
            serde_json::to_vec_pretty(&relative).expect("encode"),
        )
        .expect("write the relative config");
        let resolved =
            Settings::load_config(&relative_path, dir.path()).expect("a relative target resolves");
        assert_eq!(resolved.hptf_target_curve, target);
        assert_eq!(resolved.hptf_dataset_dir, session.hptf_dataset_dir);

        // Wrong-typed measured-subject keys are refused naming the key, never
        // coerced or dropped.
        for (key, value) in [
            ("chosen_subject", serde_json::json!(61)),
            ("dataset_dir", serde_json::json!(61)),
            ("target_policy", serde_json::json!(61)),
            ("iso226_playback_phon", serde_json::json!("loud")),
            ("iso226_reference_phon", serde_json::json!("loud")),
        ] {
            let mut bad = before.clone();
            bad["hptf"][key] = value;
            let path = dir.path().join(format!("wrong-{key}.json"));
            std::fs::write(&path, serde_json::to_vec_pretty(&bad).expect("encode"))
                .expect("write the wrong-typed config");
            let err = Settings::load_config(&path, dir.path()).unwrap_err();
            assert!(
                err.to_string().contains(&format!("hptf.{key}")),
                "a wrong-typed `hptf.{key}` must be refused naming the key, got: {err}"
            );
        }
        // An unknown policy word and an out-of-span phon level are refused
        // naming the key, never guessed or clamped.
        for (key, value, needle) in [
            ("target_policy", serde_json::json!("loud"), "flat or iso226"),
            (
                "iso226_playback_phon",
                serde_json::json!(200.0),
                "ISO 226 span",
            ),
        ] {
            let mut bad = before.clone();
            bad["hptf"][key] = value;
            let path = dir.path().join(format!("bad-value-{key}.json"));
            std::fs::write(&path, serde_json::to_vec_pretty(&bad).expect("encode"))
                .expect("write the bad-value config");
            let err = Settings::load_config(&path, dir.path()).unwrap_err();
            assert!(
                err.to_string().contains(&format!("hptf.{key}"))
                    && err.to_string().contains(needle),
                "a bad `hptf.{key}` must be refused naming the key and the rule: {err}"
            );
        }

        // `abras-profile/2` stays frozen: two sessions differing only in hptf
        // fields must produce identical profile documents.
        let mut other = session.clone();
        other.hptf_processing = HptfProcessing::default();
        other.hptf_target_curve = PathBuf::new();
        other.hptf_target_policy = HptfTargetPolicyCfg::Flat;
        other.hptf_iso226_playback_phon = 60.0;
        other.hptf_iso226_reference_phon = 83.0;
        other.hptf_canal_gain_db = None;
        other.hptf_stand_to_ear = HptfStandToEar::default();
        other.hptf_last_bake = PathBuf::new();
        other.hptf_dataset_dir = PathBuf::new();
        other.hptf_chosen_subject = String::new();
        let mut a = session
            .profile_json("hptf", None, None, None)
            .expect("profile a");
        let mut b = other
            .profile_json("hptf", None, None, None)
            .expect("profile b");
        for doc in [&mut a, &mut b] {
            doc.as_object_mut().unwrap().remove("created_unix_s");
        }
        assert_eq!(
            a, b,
            "hptf state leaked into the frozen abras-profile/2 document"
        );
        assert!(
            a.get("hptf").is_none(),
            "the profile carries no hptf section"
        );
        assert_eq!(a["schema"], PROFILE_SCHEMA);
    }

    /// `hptf.target_selection` persists the picker's token across a restart:
    /// a bundled `autoeq:*` selection must survive a save/load even when the
    /// independent operator `hptf.target_curve` path is also stated, and the
    /// default is the KB5000_7 file recipe.
    #[test]
    fn hptf_target_selection_round_trips_independently_of_the_target_curve() {
        let dir = TempDir::new("config-target-selection");
        let target = dir.file("kb5000_7.csv", b"# operator baseline\n20,-3.0\n1000,0.0\n");
        let session = Settings {
            hptf_target_curve: target.clone(),
            hptf_target_selection: "autoeq:harman-over-ear-2018".to_string(),
            ..Settings::default()
        };
        let path = dir.path().join("config.json");
        session
            .save_config(&path)
            .expect("a session with a selection saves");

        let saved = read_config(&path);
        assert_eq!(
            saved["hptf"]["target_selection"],
            "autoeq:harman-over-ear-2018"
        );
        assert_eq!(
            saved["hptf"]["target_curve"].as_str(),
            Some(target.display().to_string().as_str()),
            "the independent operator path is written unchanged"
        );

        let loaded = Settings::load_config(&path, dir.path()).expect("the config loads");
        assert_eq!(
            loaded.hptf_target_selection, "autoeq:harman-over-ear-2018",
            "a bundled autoeq selection must survive a restart"
        );
        assert_eq!(
            loaded.hptf_target_curve, target,
            "restoring the selection must not disturb the operator curve path"
        );

        // The default is the KB5000_7 file recipe, and it stays in lock-step
        // with the panel's own recipe constant.
        assert_eq!(
            Settings::default().hptf_target_selection,
            HPTF_DEFAULT_TARGET_SELECTION
        );
        assert_eq!(
            HPTF_DEFAULT_TARGET_SELECTION,
            crate::hptf_ui::eq_target_plot::RECIPE
        );
    }

    /// A config that predates `hptf.target_selection` (key absent) and a
    /// config naming a selection the picker cannot draw both load as the
    /// default; only a wrong JSON type is refused.
    #[test]
    fn hptf_target_selection_falls_back_when_missing_or_unknown() {
        let dir = TempDir::new("config-target-selection-fallback");
        let session = Settings {
            hptf_target_selection: "autoeq:harman-in-ear-2019".to_string(),
            ..Settings::default()
        };
        let path = dir.path().join("config.json");
        session.save_config(&path).expect("saves");
        let saved = read_config(&path);

        let mut missing = saved.clone();
        missing["hptf"]
            .as_object_mut()
            .expect("hptf is an object")
            .remove("target_selection");
        let missing_path = dir.path().join("missing.json");
        std::fs::write(
            &missing_path,
            serde_json::to_vec_pretty(&missing).expect("encode"),
        )
        .expect("write the keyless config");
        let loaded = Settings::load_config(&missing_path, dir.path())
            .expect("a config without the key still loads");
        assert_eq!(
            loaded.hptf_target_selection, HPTF_DEFAULT_TARGET_SELECTION,
            "a missing selection falls back to kb5000_7"
        );

        let mut unknown = saved.clone();
        unknown["hptf"]["target_selection"] = serde_json::json!("autoeq:not-a-curve");
        let unknown_path = dir.path().join("unknown.json");
        std::fs::write(
            &unknown_path,
            serde_json::to_vec_pretty(&unknown).expect("encode"),
        )
        .expect("write the unknown-selection config");
        let loaded = Settings::load_config(&unknown_path, dir.path())
            .expect("an unknown selection falls back, it does not refuse the config");
        assert_eq!(
            loaded.hptf_target_selection, HPTF_DEFAULT_TARGET_SELECTION,
            "an unknown selection falls back to kb5000_7"
        );

        let mut bad = saved.clone();
        bad["hptf"]["target_selection"] = serde_json::json!(7);
        let bad_path = dir.path().join("bad-type.json");
        std::fs::write(&bad_path, serde_json::to_vec_pretty(&bad).expect("encode"))
            .expect("write the wrong-typed config");
        let err = Settings::load_config(&bad_path, dir.path()).unwrap_err();
        assert!(
            err.to_string().contains("hptf.target_selection"),
            "a wrong-typed selection must be refused naming the key: {err}"
        );
    }

    /// The persisted `hptf.target_selection` is canonicalised to the picker's
    /// own vocabulary on load: the bundled AutoEq recipes (including the
    /// catalogue's case/underscore aliases) round-trip as their stable keys,
    /// and the KB5000_7 hyphen-alias family loads as the operator-baseline
    /// token. A catalogue recipe the picker does not offer — the external-CSV
    /// `flat`/`harman-2018`/`beta-2024` entries — falls back to the default
    /// rather than naming a curve the panel cannot draw (or Easy Mode resolve
    /// without a baseline file).
    ///
    /// Sabotage: `ABRAS_SABOTAGE_SETTINGS_TARGET_SELECTION_RAW=1` restores the
    /// pre-fix verbatim acceptance, so the alias and fallback legs red.
    #[test]
    fn target_selection_aliases_normalize_to_the_picker_vocabulary() {
        let dir = TempDir::new("config-target-selection-aliases");
        let path = dir.path().join("config.json");
        Settings::default().save_config(&path).expect("saves");
        let base = read_config(&path);
        let load_with = |selection: serde_json::Value| -> String {
            let mut doc = base.clone();
            doc["hptf"]["target_selection"] = selection;
            let edited = dir.path().join("edited.json");
            std::fs::write(&edited, serde_json::to_vec_pretty(&doc).expect("encode"))
                .expect("write the edited config");
            Settings::load_config(&edited, dir.path())
                .expect("a selection alias loads")
                .hptf_target_selection
        };

        // The catalogue normalises case and folds `_` to `-`; the stored token
        // must be the exact key the picker offers.
        for (stated, expected) in [
            ("AutoEq:Harman_Over_Ear_2018", "autoeq:harman-over-ear-2018"),
            (
                "autoeq:harman_over_ear_2018_without_bass",
                "autoeq:harman-over-ear-2018-without-bass",
            ),
        ] {
            assert_eq!(load_with(serde_json::json!(stated)), expected, "{stated}");
        }
        for key in crate::hptf_ui::eq_target_plot::bundled_preset_keys() {
            assert_eq!(load_with(serde_json::json!(key)), key, "{key}");
        }

        // The catalogue's KB5000_7 recipe is the same measured baseline the
        // operator's RECIPE token names; its hyphen aliases canonicalise to
        // that token, not to an external-CSV preset.
        for stated in ["kb5000-7", "kb5000-7-olive-clark-2025", "harman-kb5000-7"] {
            assert_eq!(
                load_with(serde_json::json!(stated)),
                HPTF_DEFAULT_TARGET_SELECTION,
                "{stated}"
            );
        }
        // Catalogue recipes outside the picker's set need an external baseline
        // file and are not selectable; they load as the default.
        for stated in ["flat", "harman-2018", "beta-2024"] {
            assert_eq!(
                load_with(serde_json::json!(stated)),
                HPTF_DEFAULT_TARGET_SELECTION,
                "{stated} is not in the picker"
            );
        }
    }

    /// R2-12 item 4: `load_config` funnels the profile-shaped sections through
    /// `apply_profile_json`, so a config carrying the CLI's canonical pair — the
    /// sidecar-relative `room.json.path` AND `bake.room_spec` — must load, while
    /// a spec naming another asset in the same directory stays a contradiction.
    #[test]
    fn config_load_resolves_a_sidecar_relative_bake_room_spec() {
        let dir = TempDir::new("config-bake-spec");
        let room = dir.file("room.json", b"{\"name\":\"config room\"}");
        let session = Settings {
            engine: EngineMode::Plus,
            use_room_json: true,
            room_json: room.clone(),
            ..Settings::default()
        };
        let path = dir.path().join("sidecar.json");
        session.save_config(&path).expect("the session saves");

        // Rewrite to the CLI writer's canonical spelling, as a CLI-saved bundle
        // would store it.
        let mut doc = read_config(&path);
        doc["room"]["json"]["path"] = serde_json::json!("room.json");
        doc["bake"] = serde_json::json!({ "room_spec": "room.json" });
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).expect("rewrite config");

        let loaded = Settings::load_config(&path, dir.path())
            .expect("a config with the canonical sidecar-relative pair must load");
        assert!(loaded.use_room_json);
        assert_eq!(loaded.room_json, room);

        doc["bake"] = serde_json::json!({ "room_spec": "other.json" });
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).expect("rewrite config");
        assert!(
            Settings::load_config(&path, dir.path()).is_err(),
            "a spec naming another relative asset must stay refused through load_config"
        );
    }

    #[test]
    fn config_resolves_relative_assets_against_the_configs_directory() {
        let dir = TempDir::new("config-relative");
        let sofa = dir.file("head.sofa", b"relative-sofa-bytes");
        let mut session = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: sofa.clone(),
            ..Settings::default()
        };
        session.plus = PlusCfg::default();
        let path = dir.path().join("session.json");
        session.save_config(&path).expect("saves");

        // The writer stores the path it was given; rewrite it to a relative
        // spelling to prove the loader joins it to the sidecar's directory.
        let mut saved = read_config(&path);
        saved["head"]["sofa"]["path"] = serde_json::json!("head.sofa");
        std::fs::write(&path, serde_json::to_string(&saved).unwrap()).unwrap();

        let loaded = Settings::load_config(&path, dir.path()).expect("loads");
        assert_eq!(loaded.sofa, sofa);
        assert!(loaded.use_sofa);
    }

    #[test]
    fn config_refuses_foreign_schemas_and_malformed_json() {
        let dir = TempDir::new("config-refuse");
        let wrong_version = dir.file("wrong-version.json", br#"{"schema":"abras-config/2"}"#);
        let err = Settings::load_config(&wrong_version, dir.path()).unwrap_err();
        assert!(err.contains("abras-config/1"), "{err}");

        let profile = dir.file(
            "profile.json",
            br#"{"schema":"abras-profile/2","engine":{"mode":"plus","plus_cfg":{}}}"#,
        );
        let err = Settings::load_config(&profile, dir.path()).unwrap_err();
        assert!(err.contains("abras-config/1"), "{err}");

        let missing_schema = dir.file("no-schema.json", br#"{"engine":{"mode":"plus"}}"#);
        let err = Settings::load_config(&missing_schema, dir.path()).unwrap_err();
        assert!(err.contains("<missing>"), "{err}");

        let malformed = dir.file("malformed.json", b"{not json");
        let err = Settings::load_config(&malformed, dir.path()).unwrap_err();
        assert!(err.contains("not valid JSON"), "{err}");

        let wrong_type = dir.file(
            "wrong-type.json",
            br#"{"schema":"abras-config/1","engine":{"mode":"plus","plus_cfg":{}},"advanced":{"block":"big"}}"#,
        );
        let err = Settings::load_config(&wrong_type, dir.path()).unwrap_err();
        assert!(err.contains("advanced.block"), "{err}");

        let missing = dir.path().join("missing.json");
        let err = Settings::load_config(&missing, dir.path()).unwrap_err();
        assert!(err.contains("cannot read"), "{err}");
    }

    #[test]
    fn config_write_is_atomic_and_removes_its_temporary_on_failure() {
        let dir = TempDir::new("config-atomic");
        let session = Settings::default();
        let path = dir.path().join("session.json");
        session.save_config(&path).expect("a session saves");
        let _ = read_config(&path);

        let temporaries = |dir: &Path| -> Vec<String> {
            std::fs::read_dir(dir)
                .unwrap()
                .filter_map(Result::ok)
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .filter(|name| name.contains(".tmp-"))
                .collect()
        };
        assert!(
            temporaries(dir.path()).is_empty(),
            "a successful save left {:?}",
            temporaries(dir.path())
        );

        // A failed save (the target is a directory) must clean its temporary.
        let target_dir = dir.path().join("target-dir");
        std::fs::create_dir_all(&target_dir).unwrap();
        let err = session.save_config(&target_dir).unwrap_err();
        assert!(err.contains("cannot write the config"), "{err}");
        assert!(
            temporaries(dir.path()).is_empty(),
            "a failed save left {:?}",
            temporaries(dir.path())
        );
    }

    #[test]
    fn config_bundles_save_and_load_through_an_arbitrary_path() {
        let assets = TempDir::new("config-path-assets");
        let store = TempDir::new("config-path-store");
        let mut session = fully_customized_config_session(&assets);
        // The wired Save button writes `profile_dir/abras-config.json`; the
        // typed Save-As entry point must use the path it is given instead.
        session.profile_dir = assets.path().join("profiles");
        let out = store.path().join("elsewhere").join("session.json");
        session
            .save_to_path(&out, false)
            .expect("a config must save at the requested path");
        assert!(out.is_file(), "the config was not written at the path");
        assert!(
            !session.profile_dir.join("abras-config.json").exists(),
            "save_to_path must not fall back to the pinned config location"
        );

        let loaded = Settings::load_from_path(&out).expect("the saved config must load");
        // A handful of fields moved off their defaults, so a loader that
        // returns `Settings::default()` cannot pass.
        assert_eq!(loaded.engine, EngineMode::ThreeD);
        assert_eq!(loaded.profile_name, session.profile_name);
        assert_eq!(loaded.profile_dir, session.profile_dir);
        assert_eq!(loaded.room, session.room);
        assert_eq!(loaded.rate, 96000);
        assert_eq!(loaded.format, Format::Wav);
        assert_eq!(loaded.depth, BitDepth::F32);
        assert_eq!(loaded.limit_style, LimiterStyle::Punchy);
        assert_eq!(loaded.ir_file, session.ir_file);
        assert_eq!(loaded.order, session.order);
        assert_eq!(loaded.sofa, session.sofa);
        assert_eq!(
            loaded.transducer_calibration, session.transducer_calibration,
            "the operator's driver calibration must survive the round trip"
        );
    }

    /// The calibration is persisted under `true_peak`, next to the profile it
    /// overrides, and a non-default driver round-trips exactly.
    /// `ABRAS_SABOTAGE_SETTINGS_IGNORE_CALIBRATION=1` (the parser skips the
    /// persisted value) is the perturbation that turns this test red.
    #[test]
    fn config_bundles_persist_the_transducer_calibration_under_true_peak() {
        let dir = TempDir::new("config-transducer-cal");
        let session = Settings {
            transducer_calibration: TransducerCalibration {
                enabled: true,
                re0_ohm: 250.0,
                sensitivity_db_mw: 105.5,
                drive_spl_db: 100.0,
            },
            ..Settings::default()
        };
        assert_ne!(
            session.transducer_calibration,
            TransducerCalibration::default(),
            "the fixture must move every persisted number off its default"
        );
        let out = dir.path().join("session.json");
        session.save_to_path(&out, false).expect("the config saves");

        let saved = read_config(&out);
        assert_eq!(
            saved
                .get("true_peak")
                .and_then(|tp| tp.get("transducer_calibration")),
            Some(&serde_json::json!({
                "enabled": true,
                "re0_ohm": 250.0,
                "sensitivity_db_mw": 105.5,
                "drive_spl_db": 100.0,
            })),
            "the calibration must persist under true_peak"
        );

        let loaded = Settings::load_from_path(&out).expect("the saved config loads");
        assert_eq!(
            loaded.transducer_calibration, session.transducer_calibration,
            "the persisted calibration was not applied on load"
        );
    }

    /// A config written before the calibration existed has no
    /// `true_peak.transducer_calibration` key; it must load the core defaults
    /// rather than refuse.
    #[test]
    fn config_load_defaults_a_missing_transducer_calibration() {
        let dir = TempDir::new("config-transducer-default");
        let session = Settings::default();
        let out = dir.path().join("session.json");
        session.save_to_path(&out, false).expect("the config saves");
        let mut saved = read_config(&out);
        saved
            .get_mut("true_peak")
            .and_then(|tp| tp.as_object_mut())
            .expect("true_peak is an object")
            .remove("transducer_calibration");
        std::fs::write(&out, serde_json::to_vec_pretty(&saved).unwrap()).unwrap();

        let loaded = Settings::load_from_path(&out).expect("the older config loads");
        assert_eq!(
            loaded.transducer_calibration,
            TransducerCalibration::default()
        );
    }

    /// The operator's calibration must reach the render configuration the
    /// engine consumes, not just the settings file.
    #[test]
    fn the_render_cfg_carries_the_transducer_calibration() {
        assert!(
            !Settings::default()
                .render_cfg()
                .transducer_calibration
                .enabled,
            "an untouched session leaves the built-in profiles bit-identical"
        );
        let s = Settings {
            transducer_calibration: TransducerCalibration {
                enabled: true,
                re0_ohm: 250.0,
                sensitivity_db_mw: 105.5,
                drive_spl_db: 100.0,
            },
            ..Settings::default()
        };
        assert_eq!(
            s.render_cfg().transducer_calibration,
            s.transducer_calibration,
            "render_cfg dropped the driver calibration"
        );
    }

    #[test]
    fn config_save_refuses_to_overwrite_unless_asked() {
        let dir = TempDir::new("config-overwrite");
        let session = Settings::default();
        let out = dir.path().join("session.json");
        session.save_to_path(&out, false).expect("the first save");
        let before = std::fs::read(&out).unwrap();
        match session.save_to_path(&out, false) {
            Err(BundleError::AlreadyExists { path }) => assert_eq!(path, out),
            other => panic!("expected AlreadyExists, got {other:?}"),
        }
        assert_eq!(
            std::fs::read(&out).unwrap(),
            before,
            "a refused overwrite must not touch the target"
        );
        session
            .save_to_path(&out, true)
            .expect("overwrite=true replaces the target");
    }

    #[test]
    fn config_load_refuses_with_typed_variants() {
        let dir = TempDir::new("config-typed-refuse");
        let session = Settings::default();

        match session.save_to_path(Path::new(""), false) {
            Err(BundleError::Refused { message }) => {
                assert!(message.contains("no config path"), "{message}");
            }
            other => panic!("expected Refused, got {other:?}"),
        }
        match Settings::load_from_path(Path::new("")) {
            Err(BundleError::Refused { message }) => {
                assert!(message.contains("no config path"), "{message}");
            }
            other => panic!("expected Refused, got {other:?}"),
        }

        let missing = dir.path().join("absent.json");
        match Settings::load_from_path(&missing) {
            Err(BundleError::MissingFile { kind, path, .. }) => {
                assert_eq!(kind, "config");
                assert_eq!(path, missing);
            }
            other => panic!("expected MissingFile, got {other:?}"),
        }

        let malformed = dir.file("broken.json", b"{\"schema\": ");
        match Settings::load_from_path(&malformed) {
            Err(BundleError::MalformedJson {
                kind, line, column, ..
            }) => {
                assert_eq!(kind, "config");
                assert!(
                    line >= 1 && column >= 1,
                    "serde must report a one-based position: line {line} column {column}"
                );
            }
            other => panic!("expected MalformedJson, got {other:?}"),
        }

        let foreign = dir.file("profile.json", br#"{"schema":"abras-profile/2"}"#);
        match Settings::load_from_path(&foreign) {
            Err(BundleError::SchemaMismatch {
                kind,
                found,
                expected,
                ..
            }) => {
                assert_eq!(kind, "config");
                assert_eq!(found.as_deref(), Some(PROFILE_SCHEMA));
                assert_eq!(expected, CONFIG_SCHEMA);
            }
            other => panic!("expected SchemaMismatch, got {other:?}"),
        }

        // The parent path exists as a regular file, so neither the directory
        // nor the temporary can be created — a typed unwritable directory, not
        // a write failure against the target.
        let blocker = dir.file("not-a-directory", b"x");
        let nested = blocker.join("session.json");
        match session.save_to_path(&nested, false) {
            Err(BundleError::UnwritableDirectory { path, .. }) => assert_eq!(path, blocker),
            other => panic!("expected UnwritableDirectory, got {other:?}"),
        }
    }

    /// A failed save must leave an existing target byte-identical: the atomic
    /// temporary-and-rename is what guarantees it, and
    /// `ABRAS_SABOTAGE_SETTINGS_NONATOMIC` (a truncating in-place write) is the
    /// perturbation that turns this test red.
    #[cfg(unix)]
    #[test]
    fn config_save_never_destroys_a_preexisting_target_when_the_write_fails() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::new("config-atomic-keep");
        let session = Settings::default();
        let out = dir.path().join("session.json");
        std::fs::write(&out, b"previous good config").unwrap();
        let before = std::fs::read(&out).unwrap();
        // Read-only directory: the same-directory temporary cannot be created,
        // while an in-place write to the still-writable target would succeed.
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
        let result = session.save_to_path(&out, true);
        // Restore before asserting, so a red run still cleans its scratch dir.
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        match result {
            Err(BundleError::UnwritableDirectory { .. }) => {}
            other => panic!("expected UnwritableDirectory, got {other:?}"),
        }
        assert_eq!(
            std::fs::read(&out).unwrap(),
            before,
            "a failed save destroyed the previous target"
        );
    }

    /// The XTC section round-trips through `abras-config/1`, and the profile
    /// bundle carries it under `engine.xtc` so a CLI-launched XTC render gets
    /// the same engine statement.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_XTC_GUI_ROUNDTRIP` writes the default span
    /// over the live one in `to_json`, so this test goes red.
    #[test]
    fn xtc_settings_round_trip_through_the_config() {
        let dir = TempDir::new("config-roundtrip-xtc");
        let mut session = Settings::default();
        session.xtc.mode = XtcMode::Binaural;
        session.xtc.span_deg = 17.5;
        session.xtc.dist_m = 1.25;
        session.xtc.reg_beta = 0.035;
        session.xtc.bass_bypass = true;
        session.xtc.bass_hz = 90.0;
        session.xtc.osd = false;
        session.xtc.hrir = XtcHrirSource::Measured;
        let out = dir.path().join("session.json");
        session.save_config(&out).expect("the config saves");

        let saved = read_config(&out);
        assert_eq!(saved["xtc"]["mode"], "binaural");
        assert_eq!(saved["xtc"]["span_deg"].as_f64(), Some(17.5));
        assert_eq!(saved["xtc"]["hrir"], "measured");
        assert_eq!(saved["engine"]["xtc"]["mode"], "binaural");

        let loaded = Settings::load_config(&out, dir.path()).expect("the config loads");
        assert_eq!(loaded.xtc, session.xtc);

        // The profile bundle view is the CLI's `--profile-load` input: a 3D
        // session needs a head, so this leg uses the Normal engine where the
        // bundle is already valid.
        let profile = session.profile_json("xtc", None, None, None).unwrap();
        let engine = profile["engine"].as_object().unwrap();
        let xtc = XtcSettings::from_json(&engine["xtc"], "profile", "engine.xtc")
            .expect("the profile's engine.xtc parses");
        assert_eq!(xtc, session.xtc);

        // Off is absent from the profile (the CLI would count it as unknown)
        // but always present in the config, where it is the authoritative copy.
        let mut idle = Settings::default();
        idle.xtc.mode = XtcMode::Off;
        let profile = idle.profile_json("idle", None, None, None).unwrap();
        assert!(profile["engine"].get("xtc").is_none());
        let out = dir.path().join("idle.json");
        idle.save_config(&out).expect("the idle config saves");
        let saved = read_config(&out);
        assert_eq!(saved["xtc"]["mode"], "off");
        let loaded = Settings::load_config(&out, dir.path()).unwrap();
        assert_eq!(loaded.xtc.mode, XtcMode::Off);
    }

    /// A fully non-default VBE block, one value per field, so a round-trip that
    /// drops any field cannot pass by falling back to a default.
    fn custom_vbe() -> VbeCfg {
        VbeCfg {
            enable: true,
            cutoff_hz: 90.0,
            amount: 0.8,
            original_bass: 0.0,
            drive_db: -3.0,
            decay_db_oct: 4.0,
            harmonics: 7,
            band_lo_oct: 0.75,
            band_hi_oct: 2.0,
            env_ms: 30.0,
            comp_threshold_db: -6.0,
            comp_ratio: 4.0,
            comp_knee_db: 3.0,
            comp_attack_ms: 2.0,
            comp_release_ms: 80.0,
            limit_db: -1.0,
            output_db: 1.5,
        }
    }

    /// VBE is a profile statement: every `VbeCfg` field round-trips through
    /// `engine.vbe`, the documented default stays absent and loads as off
    /// (never "keep whatever the panel had"), and an out-of-range knob is
    /// refused on load naming the exact key.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_VBE_GUI_ROUNDTRIP=1` writes the default over
    /// the live block, so the field-equality assertions go red.
    #[test]
    fn vbe_profile_round_trips_through_the_engine_statement() {
        let s = Settings {
            vbe: custom_vbe(),
            ..Settings::default()
        };
        let v = s.profile_json("vbe", None, None, None).expect("profile");
        assert_eq!(v["engine"]["vbe"]["enable"], true);
        assert_eq!(v["engine"]["vbe"]["cutoff_hz"].as_f64(), Some(90.0));
        assert_eq!(v["engine"]["vbe"]["amount"].as_f64(), Some(0.8));
        assert_eq!(v["engine"]["vbe"]["decay_db_oct"].as_f64(), Some(4.0));
        assert_eq!(v["engine"]["vbe"]["harmonics"], 7);
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, Path::new("."))
            .expect("a profile we wrote must load");
        assert_eq!(loaded.vbe, s.vbe);

        // The documented default adds no key; loading such a profile restores
        // off even when the panel held an active block.
        let idle = Settings::default();
        let v = idle.profile_json("idle", None, None, None).unwrap();
        assert!(
            v["engine"].get("vbe").is_none(),
            "the documented default must not add an engine.vbe key"
        );
        let mut loaded = Settings {
            vbe: custom_vbe(),
            ..Settings::default()
        };
        loaded.apply_profile_json(&v, Path::new(".")).unwrap();
        assert_eq!(loaded.vbe, VbeCfg::default());

        // The apply-time range check names the key, not a bare serde error.
        let mut bad = s.profile_json("vbe-bad", None, None, None).unwrap();
        bad["engine"]["vbe"]["amount"] = serde_json::json!(2.0);
        let err = Settings::default()
            .apply_profile_json(&bad, Path::new("."))
            .expect_err("amount outside 0..=1 must be refused");
        assert!(
            err.contains("engine.vbe") && err.contains("amount"),
            "{err}"
        );
    }

    /// The config is the authoritative copy (it records off too): a custom VBE
    /// block survives `save_config`/`load_config` field for field, and the
    /// `mastering.vbe` section alone restores it even when the profile-shaped
    /// `engine.vbe` copy is absent.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_SETTINGS_IGNORE_VBE=1` skips the config
    /// section, so the load in the second half falls back to the default and
    /// the equality assertion reds.
    #[test]
    fn vbe_settings_round_trip_through_the_config() {
        let dir = TempDir::new("config-roundtrip-vbe");
        let session = Settings {
            vbe: custom_vbe(),
            ..Settings::default()
        };
        let out = dir.path().join("session.json");
        session.save_config(&out).expect("the config saves");

        let mut saved = read_config(&out);
        assert_eq!(saved["mastering"]["vbe"]["enable"], true);
        assert_eq!(saved["mastering"]["vbe"]["cutoff_hz"].as_f64(), Some(90.0));
        assert_eq!(saved["mastering"]["vbe"]["harmonics"], 7);
        // `config_json` is rooted in `profile_json`, so the profile-shaped
        // view carries the same block for a profile saved from this session.
        assert_eq!(saved["engine"]["vbe"]["cutoff_hz"].as_f64(), Some(90.0));

        let loaded = Settings::load_config(&out, dir.path()).expect("the config loads");
        assert_eq!(loaded.vbe, session.vbe);

        // Prove the config section's own reader: delete the profile-shaped
        // copy; `mastering.vbe` must still restore every field.
        saved["engine"].as_object_mut().unwrap().remove("vbe");
        std::fs::write(&out, serde_json::to_string_pretty(&saved).unwrap()).unwrap();
        let loaded = Settings::load_config(&out, dir.path()).expect("the config loads");
        assert_eq!(loaded.vbe, session.vbe);

        // Off is always written by the config and loads as off.
        let idle_out = dir.path().join("idle.json");
        Settings::default().save_config(&idle_out).unwrap();
        let saved = read_config(&idle_out);
        assert_eq!(saved["mastering"]["vbe"]["enable"], false);
        let loaded = Settings::load_config(&idle_out, dir.path()).unwrap();
        assert_eq!(loaded.vbe, VbeCfg::default());
    }

    /// A fully non-default Retinex block, one value per field, so a round-trip
    /// that drops any field cannot pass by falling back to a default.
    fn custom_retinex() -> RetinexCfg {
        RetinexCfg {
            enable: true,
            intensity: 0.65,
            bias: 0.4,
            max_boost_db: 6.5,
            detail_range_db: 12.0,
            silence_gate_db: -70.0,
        }
    }

    /// Retinex is a profile statement and a config statement: every field
    /// round-trips through `engine.retinex` and `mastering.retinex`, the
    /// documented default stays absent from the profile and loads as off
    /// (never "keep whatever the panel had"), and an out-of-range knob is
    /// refused on load naming the exact key.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_RETINEX_GUI_ROUNDTRIP=1` writes the default
    /// over the live profile block, and `ABRAS_SABOTAGE_SETTINGS_IGNORE_RETINEX=1`
    /// skips the config section; either makes the field-equality assertions red.
    #[test]
    fn retinex_round_trips_through_the_profile_and_config() {
        let s = Settings {
            retinex: custom_retinex(),
            ..Settings::default()
        };
        let v = s
            .profile_json("retinex", None, None, None)
            .expect("profile");
        assert_eq!(v["engine"]["retinex"]["enable"], true);
        assert_eq!(v["engine"]["retinex"]["intensity"].as_f64(), Some(0.65));
        assert_eq!(v["engine"]["retinex"]["bias"].as_f64(), Some(0.4));
        assert_eq!(
            v["engine"]["retinex"]["detail_range_db"].as_f64(),
            Some(12.0)
        );
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&v, Path::new("."))
            .expect("a profile we wrote must load");
        assert_eq!(loaded.retinex, s.retinex);

        // The documented default adds no key; loading such a profile restores
        // off even when the panel held an active block.
        let idle = Settings::default();
        let v = idle.profile_json("idle", None, None, None).unwrap();
        assert!(
            v["engine"].get("retinex").is_none(),
            "the documented default must not add an engine.retinex key"
        );
        let mut loaded = Settings {
            retinex: custom_retinex(),
            ..Settings::default()
        };
        loaded.apply_profile_json(&v, Path::new(".")).unwrap();
        assert_eq!(loaded.retinex, RetinexCfg::default());

        // The apply-time range check names the key, not a bare serde error.
        let mut bad = s.profile_json("retinex-bad", None, None, None).unwrap();
        bad["engine"]["retinex"]["intensity"] = serde_json::json!(2.0);
        let err = Settings::default()
            .apply_profile_json(&bad, Path::new("."))
            .expect_err("intensity outside 0..=1 must be refused");
        assert!(
            err.contains("engine.retinex") && err.contains("intensity"),
            "{err}"
        );

        // The config is the authoritative copy: it records the block (off too)
        // and restores it even when the profile-shaped copy is deleted.
        let dir = TempDir::new("config-roundtrip-retinex");
        let out = dir.path().join("session.json");
        s.save_config(&out).expect("the config saves");
        let mut saved = read_config(&out);
        assert_eq!(saved["mastering"]["retinex"]["enable"], true);
        assert_eq!(
            saved["mastering"]["retinex"]["intensity"].as_f64(),
            Some(0.65)
        );
        assert_eq!(saved["mastering"]["retinex"]["bias"].as_f64(), Some(0.4));
        saved["engine"].as_object_mut().unwrap().remove("retinex");
        std::fs::write(&out, serde_json::to_string_pretty(&saved).unwrap()).unwrap();
        let loaded = Settings::load_config(&out, dir.path()).expect("the config loads");
        assert_eq!(loaded.retinex, s.retinex);

        let idle_out = dir.path().join("idle.json");
        Settings::default().save_config(&idle_out).unwrap();
        let saved = read_config(&idle_out);
        assert_eq!(saved["mastering"]["retinex"]["enable"], false);
        let loaded = Settings::load_config(&idle_out, dir.path()).unwrap();
        assert_eq!(loaded.retinex, RetinexCfg::default());
    }

    /// The panel/status line distinguishes off, the enabled exact bypass, and an
    /// active stage; an inert stage is never described as an effect, and an
    /// active one never as off.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_VBE_STATUS_OFF=1` reports the off text for an
    /// enabled stage, so the on and bypass assertions red.
    #[test]
    fn vbe_status_line_states_off_on_and_exact_bypass() {
        let line = vbe_status(&VbeCfg::default());
        assert!(
            line.contains("VBE off") && line.contains("bit-exact passthrough"),
            "{line}"
        );

        let bypass = VbeCfg {
            enable: true,
            amount: 0.0,
            original_bass: 1.0,
            ..VbeCfg::default()
        };
        let line = vbe_status(&bypass);
        assert!(
            line.contains("VBE on") && line.contains("exact bypass"),
            "{line}"
        );
        assert!(
            !line.contains("VBE off"),
            "an enabled stage must not be reported off: {line}"
        );

        let on = VbeCfg {
            enable: true,
            amount: 0.8,
            original_bass: 0.0,
            ..VbeCfg::default()
        };
        let line = vbe_status(&on);
        assert!(
            line.contains("VBE on")
                && line.contains("120 Hz")
                && line.contains("80% wet")
                && line.contains("original bass 0%"),
            "{line}"
        );
    }

    /// `describe` names VBE only when the stage exists, names an inert enabled
    /// stage as an exact bypass, and carries the knobs the render will use.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_DESCRIBE_IGNORE_VBE=1` drops the line, so the
    /// on assertions red.
    #[test]
    fn vbe_describe_states_off_on_and_exact_bypass() {
        assert!(
            !describe(&Settings::default()).contains("VBE"),
            "an off stage must not claim a line"
        );

        let s = Settings {
            vbe: VbeCfg {
                enable: true,
                cutoff_hz: 90.0,
                amount: 0.8,
                original_bass: 0.0,
                decay_db_oct: 4.0,
                harmonics: 7,
                ..VbeCfg::default()
            },
            ..Settings::default()
        };
        let d = describe(&s);
        assert!(d.contains("VBE 90 Hz"), "{d}");
        assert!(
            d.contains("80% wet")
                && d.contains("7-harmonic")
                && d.contains("4.0 dB/oct")
                && d.contains("original bass out"),
            "{d}"
        );

        let mut s = Settings::default();
        s.vbe.enable = true;
        s.vbe.amount = 0.0;
        s.vbe.original_bass = 1.0;
        assert!(
            describe(&s).contains("VBE (exact bypass)"),
            "{}",
            describe(&s)
        );
    }
}
