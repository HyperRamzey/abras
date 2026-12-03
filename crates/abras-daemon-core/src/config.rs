//! Sink configuration and the deterministic dry-run description.

use crate::error::ConfigError;
use crate::mapping::{self, ChannelMap};
use abras_core::plus::{PlusCfg, PlusProfile, RendererMode};
use abras_core::profile_bundle::{
    Bundle, BundleXtc, BundleXtcHrir, BundleXtcMode, ExplicitSources,
};
use abras_core::room::{RoomGeometry, RoomPreset, RoomQuality, ShoeboxPreset};
use abras_core::stages::AmbisonicRouting;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::OnceLock;

pub const DEFAULT_NODE_NAME: &str = "abras-binaural-sink";
pub const DEFAULT_NODE_DESCRIPTION: &str = "ABRAS Binaural Sink";
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
pub const DEFAULT_QUANTUM: u32 = 1024;
/// Default OpenTrack pose freshness window (`--tracking-stale-ms`), matching
/// `abras_core::plus::LATE_BUS_DEFAULT_STALE_AFTER_NS`.
pub const DEFAULT_TRACKING_STALE_MS: u64 = 250;
/// Ring capacity in graph quanta. Four quanta absorb one late playback wakeup
/// without dropping audio; anything longer is a real underrun and is counted.
pub const RING_QUANTA: usize = 4;

/// Test-only perturbation switches for the room slice.
///
/// Read once per process, before any stream can exist, so the audio path never
/// consults the environment. Production leaves every variable unset.
#[derive(Debug, Clone, Copy, Default)]
struct RoomSabotage {
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_PARSE=1`: every `--room` value parses as anechoic.
    parse_anechoic: bool,
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM=1`: `resolve_room` returns `None`.
    ignore_room: bool,
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_JSON=preset`: the preset wins over `--room-json`.
    json_preset: bool,
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_JSON=fallback`: a bad `--room-json` silently falls back.
    json_fallback: bool,
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_SUMMARY=1`: omit the room line from the dry run/report.
    summary_omit: bool,
}

/// Pure predicate shared by this module's boolean sabotage legs: only the exact
/// strings `1` and `true` enable a leg. `0`, empty or any other value is
/// disabled, so a gate or profiling matrix that exports every sabotage flag as
/// `0` cannot perturb config validation. Test-only: the production build
/// compiles the boolean leg out (the non-test body is `false`); the value-based
/// `ROOM_JSON` selector is read by its own test-only accessor below, so
/// production compiles that read out too.
fn sabotage_flag_enabled(name: &str) -> bool {
    #[cfg(test)]
    {
        matches!(
            std::env::var(name).ok().as_deref(),
            Some("1") | Some("true")
        )
    }
    #[cfg(not(test))]
    {
        let _ = name;
        false
    }
}

/// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_JSON=preset|fallback`: the value-based room
/// leg. Test-only: the production build compiles the read out (`None`), so a
/// shipped daemon cannot perturb room resolution from the environment.
#[cfg(test)]
fn room_json_sabotage() -> Option<std::ffi::OsString> {
    std::env::var_os("ABRAS_SABOTAGE_PIPEWIRE_ROOM_JSON")
}

#[cfg(not(test))]
fn room_json_sabotage() -> Option<std::ffi::OsString> {
    None
}

fn room_sabotage() -> RoomSabotage {
    static SABOTAGE: OnceLock<RoomSabotage> = OnceLock::new();
    *SABOTAGE.get_or_init(|| {
        let json = room_json_sabotage();
        RoomSabotage {
            parse_anechoic: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_ROOM_PARSE"),
            ignore_room: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_ROOM"),
            json_preset: json.as_deref() == Some(std::ffi::OsStr::new("preset")),
            json_fallback: json.as_deref() == Some(std::ffi::OsStr::new("fallback")),
            summary_omit: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_ROOM_SUMMARY"),
        }
    })
}

/// Env-gated discrimination switches for the head-model parity guards. Read
/// once per process, like [`room_sabotage`]; the audio thread never calls this.
#[derive(Debug, Clone, Copy, Default)]
struct HeadSabotage {
    both_heads_ok: bool,
    summary_omit: bool,
}

fn head_sabotage() -> HeadSabotage {
    static SABOTAGE: OnceLock<HeadSabotage> = OnceLock::new();
    *SABOTAGE.get_or_init(|| HeadSabotage {
        both_heads_ok: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_BOTH_HEADS_OK"),
        summary_omit: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_HEAD_SUMMARY"),
    })
}

/// Whether the sabotage switch suppresses the head-mesh line in summaries.
pub fn head_summary_omitted() -> bool {
    head_sabotage().summary_omit
}

/// `ABRAS_SABOTAGE_PIPEWIRE_CUSTOM_PROFILE_OK=1`: let `--profile custom` through
/// to the silent Studio fallback. Read once per process.
fn custom_profile_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_CUSTOM_PROFILE_OK"))
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_CUSTOM_REFUSE=1`: refuse a bundle-carried
/// `profile: "custom"` even when the loader accepted its full snapshot. Read
/// once per process.
fn bundle_custom_refuse_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_CUSTOM_REFUSE"))
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_XTC_IGNORE=1`: apply no bundle `engine.xtc`
/// block, restoring the pre-fix silently-ignored behavior so the profile/flag
/// parity test goes red. Read once per process.
fn bundle_xtc_ignore_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_XTC_IGNORE"))
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_VBE_ACTIVE_REFUSE=1`: restore the pre-lift
/// refusal of an active `engine.vbe` block, so the bundle-arm test goes red.
/// Read once per process.
fn bundle_vbe_active_refuse_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_VBE_ACTIVE_REFUSE"))
}

/// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_RETINEX_ACTIVE_REFUSE=1`: restore the
/// pre-lift refusal of an active `engine.retinex` block, so the bundle-arm
/// test goes red. Read once per process.
fn bundle_retinex_active_refuse_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_RETINEX_ACTIVE_REFUSE")
    })
}

/// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_IR_IGNORE=1`: always synthesize the room,
/// ignoring a bundle's `bake.assets.brir`. Read once per process.
fn room_ir_ignore_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_ROOM_IR_IGNORE"))
}

/// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_IR_WIDE=1`: use the stereo baked BRIR even
/// when the host layout is wider than the asset. Read once per process.
fn room_ir_wide_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_ROOM_IR_WIDE"))
}

/// Env-gated discrimination switches for the tracking guards. Read once per
/// process, like [`room_sabotage`]; the audio thread never calls this.
#[derive(Debug, Clone, Copy, Default)]
struct TrackingSabotage {
    room_ok: bool,
    summary_omit: bool,
    tcp_refuse: bool,
}

fn tracking_sabotage() -> TrackingSabotage {
    static SABOTAGE: OnceLock<TrackingSabotage> = OnceLock::new();
    *SABOTAGE.get_or_init(|| TrackingSabotage {
        room_ok: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_ROOM_OK"),
        summary_omit: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_SUMMARY"),
        tcp_refuse: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_TRACKING_TCP_REFUSE"),
    })
}

/// Whether the sabotage switch suppresses the tracking line in summaries.
pub fn tracking_summary_omitted() -> bool {
    tracking_sabotage().summary_omit
}

/// Env-gated discrimination switches for the live-processor guards (I-14).
/// Read once per process, in validation only; the audio thread never calls it.
#[derive(Debug, Clone, Copy, Default)]
struct ProcessorSabotage {
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_TRACKING=1`: let `--xtc --tracking`
    /// through the mutual-exclusion guard.
    xtc_allow_tracking: bool,
    /// `ABRAS_SABOTAGE_PIPEWIRE_SKIP_PROCESSOR_VALIDATION=1`: skip
    /// `XtcConfig::validate` and `UnmaskCfg::validate`.
    skip_validation: bool,
    /// `ABRAS_SABOTAGE_PIPEWIRE_XTC_LATENCY_TAPS_HALF=1`: report the old fixed
    /// `taps / 2` canceller latency and accept a geometry the fixed 2,048-tap
    /// design cannot cover, reproducing the pre-fix config boundary.
    xtc_latency_taps_half: bool,
}

fn processor_sabotage() -> ProcessorSabotage {
    static SABOTAGE: OnceLock<ProcessorSabotage> = OnceLock::new();
    *SABOTAGE.get_or_init(|| ProcessorSabotage {
        xtc_allow_tracking: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_XTC_ALLOW_TRACKING"),
        skip_validation: sabotage_flag_enabled("ABRAS_SABOTAGE_PIPEWIRE_SKIP_PROCESSOR_VALIDATION"),
        xtc_latency_taps_half: sabotage_flag_enabled(
            "ABRAS_SABOTAGE_PIPEWIRE_XTC_LATENCY_TAPS_HALF",
        ),
    })
}

/// `--room` selection: the anechoic switch or one of the eleven Tier-A shoebox
/// presets. Parsing mirrors `abras`'s `RoomChoice`/`parse_room_preset`
/// (`abras-cli/src/main.rs:704-737`), delegating every preset name and alias to
/// [`ShoeboxPreset::parse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomSelection {
    Anechoic,
    Shoebox(ShoeboxPreset),
}

impl RoomSelection {
    pub fn parse(value: &str) -> Result<Self, String> {
        if room_sabotage().parse_anechoic {
            return Ok(Self::Anechoic);
        }
        match value.trim().to_ascii_lowercase().as_str() {
            "anechoic" | "none" | "off" => Ok(Self::Anechoic),
            // Pre-shoebox CLI alias; the shoebox parser names this room `theater`.
            "cinema-hall" => Ok(Self::Shoebox(ShoeboxPreset::TheaterStage)),
            other => ShoeboxPreset::parse(other).map(Self::Shoebox),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Anechoic => "anechoic",
            Self::Shoebox(preset) => preset.as_str(),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Anechoic => "Anechoic",
            Self::Shoebox(preset) => preset.label(),
        }
    }

    /// The legacy [`RoomPreset`] counterpart, when one exists. The two legacy
    /// presets ride `PlusCfg::room_preset` exactly like the CLI; all other
    /// presets are carried as explicit geometry.
    pub fn legacy_room_preset(self) -> Option<RoomPreset> {
        match self {
            Self::Anechoic => None,
            Self::Shoebox(preset) => preset.legacy_room_preset(),
        }
    }

    pub fn is_anechoic(self) -> bool {
        matches!(self, Self::Anechoic)
    }
}

/// Where the active room geometry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoomSource {
    Preset,
    Json,
}

impl RoomSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preset => "preset",
            Self::Json => "json",
        }
    }
}

/// The room selection resolved once per process. One geometry object is the
/// single source for the renderer kernel bank and, in Phase 2, the late bus.
#[derive(Debug, Clone)]
pub struct ResolvedRoom {
    pub selection: RoomSelection,
    pub source: RoomSource,
    /// Legacy preset whose `PlusCfg::room_preset` field carries the room.
    pub legacy_preset: Option<RoomPreset>,
    pub quality: RoomQuality,
    pub geometry: RoomGeometry,
    pub json_path: Option<PathBuf>,
}

impl ResolvedRoom {
    /// `Some` when the renderer must receive the geometry as `custom_room`.
    /// Legacy presets are carried by `PlusCfg::room_preset` instead, matching
    /// the CLI (`abras-cli/src/main.rs:1204,1226-1230`).
    pub fn custom_room(&self) -> Option<&RoomGeometry> {
        match self.source {
            RoomSource::Json => Some(&self.geometry),
            RoomSource::Preset => self.legacy_preset.is_none().then_some(&self.geometry),
        }
    }

    pub fn summary(&self) -> RoomSummary {
        RoomSummary::from_resolved(self)
    }
}

/// Deterministic room facts shared by the dry run and the live-run report.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomSummary {
    /// Canonical preset id, or the JSON file path.
    pub name: String,
    /// Human label, or "custom geometry" for a JSON room.
    pub label: String,
    pub source: RoomSource,
    pub quality: RoomQuality,
    pub dims_m: [f64; 3],
    pub volume_m3: f64,
    pub target_rt60_s: f64,
}

impl RoomSummary {
    fn from_resolved(room: &ResolvedRoom) -> Self {
        let (name, label) = match room.source {
            RoomSource::Preset => (
                room.selection.as_str().to_string(),
                room.selection.label().to_string(),
            ),
            RoomSource::Json => (
                room.json_path
                    .as_ref()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "room-json".to_string()),
                "custom geometry".to_string(),
            ),
        };
        Self {
            name,
            label,
            source: room.source,
            quality: room.quality,
            dims_m: room.geometry.dims_m,
            volume_m3: room.geometry.acoustic_volume_m3(),
            target_rt60_s: room.geometry.target_rt60_s,
        }
    }

    /// One-line form used by the live-run summary.
    pub fn line(&self) -> String {
        format!(
            "{} ({}), {}, {}, {:.2} x {:.2} x {:.2} m, V {:.0} m3, T target {:.2} s",
            self.name,
            self.label,
            self.source.as_str(),
            self.quality.as_str(),
            self.dims_m[0],
            self.dims_m[1],
            self.dims_m[2],
            self.volume_m3,
            self.target_rt60_s
        )
    }
}

/// How the renderer obtains its room response, decided at startup before any
/// PipeWire object exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoomIrPlan {
    /// Convolve the pre-baked stereo room BRIR the bundle carries
    /// (`bake.assets.brir`) instead of synthesizing the room. The asset is the
    /// front-pair response Easy mode's install step wrote, so it is used only
    /// for a two-channel host layout, where the front pair is the whole render.
    Baked { path: PathBuf },
    /// Synthesize the room from the selected geometry: the path every
    /// configuration without a baked asset has always taken.
    Synthesize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SinkConfig {
    pub layout_name: String,
    pub sample_rate: u32,
    pub quantum: u32,
    pub node_name: String,
    pub node_description: String,
    pub target: Option<String>,
    pub renderer: RendererMode,
    pub profile: PlusProfile,
    /// A validated `abras-profile/2` bundle applied at startup (`--bundle`).
    /// The renderer is built once from it; a second bundle needs a restart
    /// ([`ConfigError::BundleRestart`]).
    pub bundle: Option<Bundle>,
    /// Measured AES69 `SimpleFreeFieldHRIR` SOFA file (`--sofa`), used for the
    /// direct path and the room MagLS decoder instead of the synthesized head.
    pub sofa: Option<PathBuf>,
    /// Scanned head mesh (`--head-mesh`): `.obj`, or `.ply` staged as a
    /// temporary `.obj` before [`SinkConfig::validate`] through the same
    /// conversion path the `abras` CLI uses. Mutually exclusive with `sofa`.
    pub head_mesh: Option<PathBuf>,
    /// Internal: the temporary `.obj` `run` staged from a `.ply` [`Self::head_mesh`].
    /// Validation and the renderer load this path; `head_mesh` stays the user's
    /// file so the dry run and telemetry name what was asked for. Never set from
    /// the CLI or a bundle.
    pub head_mesh_staged: Option<PathBuf>,
    /// ITD target radius in meters (`--sofa-itd-radius-mm / 1000`).
    pub sofa_itd_radius_m: Option<f64>,
    /// Source effective radius override in meters (Woodworth-derived when unset).
    pub sofa_source_radius_m: Option<f64>,
    /// Build the room MagLS decoder with the paper notch mask.
    pub masked_magls: bool,
    /// `--room` selection: anechoic or a Tier-A shoebox preset.
    pub room: RoomSelection,
    /// `--room-quality` synthesis tier.
    pub room_quality: RoomQuality,
    /// `--room-json` custom geometry; wins over `room` (CLI parity).
    pub room_json: Option<PathBuf>,
    /// Live OpenTrack head tracking into the late-bus renderer (`--tracking`).
    pub tracking: bool,
    /// UDP endpoint the daemon binds for OpenTrack packets (`--tracking-addr`).
    pub tracking_addr: String,
    /// Pose freshness window in milliseconds (`--tracking-stale-ms`).
    pub tracking_stale_ms: u64,
    /// Arm the transaural crosstalk canceller on the wet A path (`--xtc`, or a
    /// bundle's `engine.xtc.mode: binaural`). Startup-only; refused together
    /// with `tracking` (loudspeaker path vs headphone path, and
    /// `retune_for_pose` resets the filter history).
    pub xtc: bool,
    /// Half-angle of the speaker span, degrees (`--xtc-span-deg`, or
    /// `engine.xtc.span_deg`).
    pub xtc_span_deg: f64,
    /// Listener-to-speaker distance, metres (`--xtc-dist-m`, or
    /// `engine.xtc.dist_m`).
    pub xtc_dist_m: f64,
    /// Tikhonov regularization (`--xtc-reg-beta`, or `engine.xtc.reg_beta`).
    pub xtc_reg_beta: f64,
    /// Bass-bypass crossover, Hz; `0` disables it (`--xtc-bass-hz`, or
    /// `engine.xtc.bass_bypass: false`).
    pub xtc_bass_hz: f64,
    /// Perceptual unmasking EQ after the A/B crossfade (`--unmask*`).
    pub unmask: abras_core::unmask::UnmaskCfg,
    /// Post-limiter transducer stress telemetry (`--assess`). Observe-only.
    pub transducer: abras_core::transducer::TransducerProfile,
}

impl Default for SinkConfig {
    fn default() -> Self {
        Self {
            layout_name: "stereo".to_string(),
            sample_rate: DEFAULT_SAMPLE_RATE,
            quantum: DEFAULT_QUANTUM,
            node_name: DEFAULT_NODE_NAME.to_string(),
            node_description: DEFAULT_NODE_DESCRIPTION.to_string(),
            target: None,
            renderer: RendererMode::Plus,
            profile: PlusProfile::Studio,
            bundle: None,
            sofa: None,
            head_mesh: None,
            head_mesh_staged: None,
            sofa_itd_radius_m: None,
            sofa_source_radius_m: None,
            masked_magls: false,
            room: RoomSelection::Anechoic,
            room_quality: RoomQuality::Preview,
            room_json: None,
            tracking: false,
            tracking_addr: abras_core::tracking::OPENTRACK_DEFAULT_ADDR.to_string(),
            tracking_stale_ms: DEFAULT_TRACKING_STALE_MS,
            xtc: false,
            xtc_span_deg: 20.0,
            xtc_dist_m: 0.9,
            xtc_reg_beta: 0.02,
            xtc_bass_hz: 120.0,
            unmask: abras_core::unmask::UnmaskCfg::default(),
            transducer: abras_core::transducer::TransducerProfile::None,
        }
    }
}

/// The `PlusCfg` keys [`bundle_dsp_tunables`] takes from a bundle, one Rust
/// field per line; the serde names are the field names (`PlusCfg` has no
/// renames). One list drives the merge, the drift assertion in the merge, and
/// the test that classifies every key the schema can state.
macro_rules! for_each_merged_plus_key {
    ($visit:ident) => {
        $visit! {
            profile,
            width,
            center_focus,
            surround_depth,
            externalize,
            bass_mono_hz,
            bass_trim_db,
            phantom_decomb,
            lfe_gain_db,
            lfe_lf_trim,
            lfe_lpf,
            physics_engine,
            distance_m,
            head_radius_m,
            torso_height_m,
            pinna_shelf_db,
            ear_canal_mm,
            atmosphere,
            use_slepian_tail,
            use_fdn_velvet,
            use_warped_decorr,
            exact_ntt
        }
    };
}

/// The DSP tunables a bundle states, with every other key taken from the
/// daemon's typed `--profile` preset.
///
/// The loader fills unstated `PlusCfg` keys with `PlusCfg::default()` (the
/// Studio preset), so adopting `bundle.plus` wholesale would let a key the
/// document omits silently overwrite the typed profile — `profile` itself
/// first among them, which would also bypass the custom-profile refusal in
/// [`SinkConfig::validate`]. `Bundle::plus_keys` is exactly the stated set:
/// the top-level keys of `engine.plus_cfg` that `PlusCfg` serializes, minus
/// the machine knobs the loader strips. It never carries nested paths.
///
/// The head, room and host keys are deliberately not merged: [`SinkConfig`]
/// owns them (`head.*`/`room.*` already updated its fields, and
/// `use_cuda`/`cuda_tensor_precision` belong to the host that renders), and
/// [`SinkConfig::plus_cfg`] sets them from that state after this call.
fn bundle_dsp_tunables(bundle: &Bundle, profile: PlusProfile) -> PlusCfg {
    let mut plus = PlusCfg::from_profile(profile);
    macro_rules! merge_stated {
        ($($field:ident),* $(,)?) => {
            $(
                if bundle.plus_keys.contains(stringify!($field)) {
                    plus.$field = bundle.plus.$field;
                }
            )*
        };
    }
    for_each_merged_plus_key!(merge_stated);

    // A stated key outside the merge table must be one of the daemon-owned
    // keys, or this table drifted from `PlusCfg` and is silently dropping a
    // value. The machine knobs never appear in `plus_keys`.
    macro_rules! merged_key_list {
        ($($field:ident),* $(,)?) => {
            [$(stringify!($field)),*]
        };
    }
    let merged = for_each_merged_plus_key!(merged_key_list);
    for key in &bundle.plus_keys {
        debug_assert!(
            merged.contains(&key.as_str())
                || matches!(
                    key.as_str(),
                    "sofa"
                        | "sofa_itd_radius_m"
                        | "sofa_source_radius_m"
                        | "masked_magls"
                        | "room_preset"
                        | "room_quality"
                ),
            "bundle states `{key}` but the daemon does not apply it"
        );
    }
    plus
}

/// The daemon's contract for the loader-parsed `engine.xtc` block.
///
/// `abras_core::profile_bundle` owns the parse and range checks for every
/// consumer. The live daemon runs only the binaural canceller with the core's
/// fixed OSD floor, so the states it cannot honor are refusals by name
/// ([`ConfigError::BundleXtc`]) rather than silently dropped values.
fn check_bundle_xtc(xtc: BundleXtc) -> Result<BundleXtc, ConfigError> {
    if xtc.mode == BundleXtcMode::Stereo {
        return Err(bundle_xtc_error(
            "`engine.xtc.mode` `stereo` selects the file-render `--xtc-stereo` path (the \
             input's two channels go straight into the canceller); the live daemon only runs \
             the binaural `--xtc` canceller on the wet A path — render with `abras \
             --xtc-stereo`, or save the profile in binaural mode",
        ));
    }
    if !xtc.osd {
        return Err(bundle_xtc_error(
            "`engine.xtc.osd` `false` asks for the sigma_min floor 0.0, which the CLI file \
             render and the GUI design preview honor; the live daemon pins the core default \
             floor 0.03 exactly like `abras --xtc` on the live path — leave OSD on, or \
             compare designs with the file render or the preview",
        ));
    }
    Ok(xtc)
}

fn bundle_xtc_error(detail: impl Into<String>) -> ConfigError {
    ConfigError::BundleXtc {
        detail: detail.into(),
    }
}

/// The daemon's contract for the loader-parsed `engine.vbe` block.
///
/// VBE is the first of the file render's two mastering-tail coloration stages,
/// and the live chain builds the same stage after the unmasker and before
/// Retinex (`abras-pipewire`: `LiveProcessingPlan::from_sink_config` ->
/// `Processors::from_plan`). The block is range-checked at the effective rate;
/// an active block arms the live stage, and an inactive one is the bit-exact
/// passthrough both renders share.
fn check_bundle_vbe(
    vbe: abras_core::vbe::VbeCfg,
    sample_rate: u32,
) -> Result<abras_core::vbe::VbeCfg, ConfigError> {
    vbe.validate(sample_rate)
        .map_err(|error| ConfigError::BundleVbe {
            detail: error.to_string(),
        })?;
    if vbe.is_active() && bundle_vbe_active_refuse_sabotage() {
        // Sabotage: restore the pre-lift refusal so the bundle-arm test reds.
        return Err(ConfigError::BundleVbe {
            detail: "the block is active, but the live daemon has no VBE tail stage".to_string(),
        });
    }
    Ok(vbe)
}

/// The keys a serde-serialized configuration object states, for the same
/// unknown-key accounting every other `engine.*` block gets.
fn serialized_keys(value: Result<serde_json::Value, serde_json::Error>) -> Vec<String> {
    value
        .ok()
        .and_then(|value| {
            value
                .as_object()
                .map(|object| object.keys().cloned().collect())
        })
        .unwrap_or_default()
}

/// Parse and check the bundle's `engine.retinex` block, if it states one.
///
/// Retinex is the file-render mastering tail's last coloration stage (and adds
/// one sample of latency when engaged). The live chain builds the same stage
/// after VBE, before the limiter (`abras-pipewire`: `LiveProcessingPlan` ->
/// `Processors::from_plan`). The block is validated; an active block arms the
/// live stage, and an enable with `intensity: 0` is the bit-exact bypass both
/// renders share. Unknown sub-keys are counted in [`Bundle::ignored`].
fn parse_bundle_retinex(
    bundle: &mut Bundle,
) -> Result<Option<abras_core::retinex::RetinexCfg>, ConfigError> {
    let Some(value) = bundle
        .doc
        .get("engine")
        .and_then(|engine| engine.get("retinex"))
    else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| ConfigError::BundleRetinex {
            detail: "`engine.retinex` must be an object".to_string(),
        })?;
    let known = serialized_keys(serde_json::to_value(
        abras_core::retinex::RetinexCfg::default(),
    ));
    for key in map.keys() {
        if !known.contains(key) {
            bundle.ignored.insert(format!("engine.retinex.{key}"));
        }
    }
    let retinex: abras_core::retinex::RetinexCfg =
        serde_json::from_value(value.clone()).map_err(|error| ConfigError::BundleRetinex {
            detail: format!("not a valid RetinexCfg: {error}"),
        })?;
    retinex
        .validate()
        .map_err(|detail| ConfigError::BundleRetinex { detail })?;
    if retinex.is_active() && bundle_retinex_active_refuse_sabotage() {
        // Sabotage: restore the pre-lift refusal so the bundle-arm test reds.
        return Err(ConfigError::BundleRetinex {
            detail: "the block is active, but the live daemon has no Retinex tail stage"
                .to_string(),
        });
    }
    Ok(Some(retinex))
}

/// Check the bundle's `engine.ambisonic_routing`, if it states one.
///
/// The daemon's input is a negotiated speaker layout, not the pre-HRTF order-7
/// object bus the routing selects a decode for. `auto` (the default behavior)
/// is the no-object-bus no-op and is accepted; `hoa7` and `bed-auto` are
/// refused by name rather than silently rendering the plain binaural path.
fn parse_bundle_ambisonic_routing(bundle: &Bundle) -> Result<bool, ConfigError> {
    let Some(value) = bundle
        .doc
        .get("engine")
        .and_then(|engine| engine.get("ambisonic_routing"))
    else {
        return Ok(false);
    };
    let raw = value
        .as_str()
        .ok_or_else(|| ConfigError::BundleAmbisonicRouting {
            value: value.to_string(),
            detail: "must be a string (`auto`, `hoa7` or `bed-auto`)".to_string(),
        })?;
    match AmbisonicRouting::parse(raw) {
        Some(AmbisonicRouting::Auto) => Ok(true),
        Some(AmbisonicRouting::Hoa7Binaural) => Err(ConfigError::BundleAmbisonicRouting {
            value: raw.to_string(),
            detail: "selects the order-7 MagLS binaural decode for the object bus, but the \
                     live daemon has no object-bus ingest; render the bus with `abras \
                     --ambisonic-routing hoa7`"
                .to_string(),
        }),
        Some(AmbisonicRouting::BedAuto) => Err(ConfigError::BundleAmbisonicRouting {
            value: raw.to_string(),
            detail: "selects the bit-exact 7.1.4/9.1.6 bed decode for the object bus, but the \
                     live daemon has no object-bus ingest; render the bus with `abras \
                     --ambisonic-routing bed-auto`"
                .to_string(),
        }),
        None => Err(ConfigError::BundleAmbisonicRouting {
            value: raw.to_string(),
            detail: "unknown routing; expected `auto`, `hoa7` or `bed-auto`".to_string(),
        }),
    }
}

impl SinkConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !(8_000..=384_000).contains(&self.sample_rate) {
            return Err(ConfigError::BadRate(self.sample_rate));
        }
        if self.quantum == 0 || self.quantum > self.sample_rate {
            return Err(ConfigError::BadQuantum {
                quantum: self.quantum,
                rate: self.sample_rate,
            });
        }
        if self.node_name.trim().is_empty() {
            return Err(ConfigError::BadNodeName);
        }
        // There is no custom-profile implementation behind the flag:
        // `from_profile(Custom)` starts from Studio, so `--profile custom`
        // would silently single-profile the render (the CLI refuses it too).
        // A `abras-profile/2` bundle may state `profile: "custom"` only when it
        // carries the full `plus_cfg` snapshot; the loader enforces that and
        // names any missing key. The snapshot is then authoritative, so the
        // bundle path is accepted here while the flag path stays refused.
        let custom_from_bundle = self
            .bundle
            .as_ref()
            .is_some_and(|bundle| bundle.plus.profile == PlusProfile::Custom)
            && !bundle_custom_refuse_sabotage();
        if self.profile == PlusProfile::Custom && !custom_profile_sabotage() && !custom_from_bundle
        {
            return Err(ConfigError::CustomProfileNotImplemented);
        }
        // The CLI already requires --sofa for the overrides; the config type is
        // the stable boundary, so it re-checks for direct construction.
        if self.sofa.is_none()
            && (self.sofa_itd_radius_m.is_some()
                || self.sofa_source_radius_m.is_some()
                || self.masked_magls)
        {
            return Err(ConfigError::SofaFlagsRequireSofa);
        }
        // The two head models are alternatives, exactly as in the abras CLI:
        // accepting both would silently pick one.
        if let (Some(sofa), Some(mesh)) = (&self.sofa, &self.head_mesh)
            && !head_sabotage().both_heads_ok
        {
            return Err(ConfigError::TwoHeadModels {
                sofa: sofa.display().to_string(),
                mesh: mesh.display().to_string(),
            });
        }
        // `run` stages a `.ply` head (bundle- or flag-supplied) to a temporary
        // `.obj` recorded in [`Self::head_mesh_staged`] before this validation
        // runs, so a `.ply` reaching this guard came from a caller that skipped
        // staging: the renderer loads only the staged `.obj`.
        if let Some(mesh) = self.head_mesh_staged.as_ref().or(self.head_mesh.as_ref()) {
            let is_obj = mesh
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"));
            if !is_obj {
                return Err(ConfigError::HeadMeshFormat {
                    path: mesh.display().to_string(),
                });
            }
            if !mesh.is_file() {
                return Err(ConfigError::HeadMeshMissing {
                    path: mesh.display().to_string(),
                });
            }
        }
        for radius in [self.sofa_itd_radius_m, self.sofa_source_radius_m]
            .into_iter()
            .flatten()
        {
            if !(0.03..=0.15).contains(&radius) {
                return Err(ConfigError::BadSofaRadius {
                    value: format!("{:.1}", radius * 1000.0),
                });
            }
        }
        let room_requested = !self.room.is_anechoic() || self.room_json.is_some();
        // A quality tier is a room-synthesis parameter. Accepting a raised tier
        // with no room would silently ignore it; the daemon refuses instead of
        // matching the CLI's silent acceptance.
        if self.room_quality != RoomQuality::Preview && !room_requested {
            return Err(ConfigError::RoomQualityNeedsRoom {
                quality: self.room_quality.as_str().to_string(),
            });
        }
        // The tracking endpoint is validated even when tracking is off: the
        // flag is part of the startup configuration, and a malformed value
        // must be refused at the boundary rather than only when `--tracking`
        // happens to be set. (The dry run prints it when tracking is on.)
        let tracking_addr_detail = if tracking_sabotage().tcp_refuse {
            // Sabotage: restore the pre-Phase-B SocketAddr-only validator.
            self.tracking_addr
                .parse::<std::net::SocketAddr>()
                .err()
                .map(|error| error.to_string())
        } else {
            match abras_core::tracking::parse_tracking_addr(&self.tracking_addr) {
                Ok((_, endpoint)) => endpoint
                    .parse::<std::net::SocketAddr>()
                    .err()
                    .map(|error| error.to_string()),
                Err(detail) => Some(detail),
            }
        };
        if let Some(detail) = tracking_addr_detail {
            return Err(ConfigError::TrackingAddr {
                value: self.tracking_addr.clone(),
                detail,
            });
        }
        if !(10..=5000).contains(&self.tracking_stale_ms) {
            return Err(ConfigError::TrackingStaleMs {
                value: self.tracking_stale_ms,
            });
        }
        // The canceller is the loudspeaker path; the tracked renderer is the
        // headphone path, and retuning the canceller for a moving pose resets
        // its filter history. Refuse the combination before any allocation.
        if self.xtc && self.tracking && !processor_sabotage().xtc_allow_tracking {
            return Err(ConfigError::XtcWithTracking);
        }
        if !processor_sabotage().skip_validation {
            if self.xtc {
                let xtc = self.xtc_config();
                xtc.validate().map_err(|error| ConfigError::Xtc {
                    detail: error.to_string(),
                })?;
                // The daemon's taps/FFT are fixed, so it cannot raise the tap
                // count to fit a longer path: refuse the geometry here, before
                // the dry run publishes a latency for a processor that cannot
                // be built. The engine enforces the same bound in `Design::new`.
                if !processor_sabotage().xtc_latency_taps_half {
                    let pose = abras_core::tracking::Pose::ZERO;
                    let max_delay = xtc.max_propagation_delay_samples(pose);
                    let delay = xtc.effective_modeling_delay_samples(pose);
                    if (delay as f64) <= max_delay {
                        return Err(ConfigError::Xtc {
                            detail: format!(
                                "the fixed {}-tap design cannot cover a {max_delay:.1}-sample \
                                 speaker-to-ear path at {} Hz / {:.2} m (the adaptive delay is \
                                 capped at {delay} samples); shorten the distance or lower the \
                                 sample rate",
                                xtc.taps, self.sample_rate, self.xtc_dist_m
                            ),
                        });
                    }
                }
            }
            self.unmask
                .validate()
                .map_err(|detail| ConfigError::Unmask { detail })?;
        }
        // `UnmaskEq` emits one hop per completed analysis frame and `process`
        // returns exactly `input` samples only when the block is a whole
        // number of hops. A partial hop would leave the tail of the block
        // unwritten; refuse the quantum instead of padding it (padding would
        // add latency the published total does not name).
        if self.unmask.enable {
            let hop = self.unmask_hop();
            if !(self.quantum as usize).is_multiple_of(hop) {
                return Err(ConfigError::UnmaskQuantum {
                    quantum: self.quantum,
                    hop,
                });
            }
        }
        // The tracked renderer's whole job is to rotate the room's late bus; an
        // anechoic configuration has no late bus to rotate. Refuse it in the dry
        // run, before a server exists, instead of failing construction later.
        if self.tracking && !room_requested && !tracking_sabotage().room_ok {
            return Err(ConfigError::TrackingNeedsRoom);
        }
        self.channel_map()?;
        Ok(())
    }

    /// The XTC design config this sink builds: the sink rate plus the four
    /// exposed knobs, with the daemon's fixed taps/FFT/atmosphere defaults.
    pub fn xtc_config(&self) -> abras_core::xtc::XtcConfig {
        abras_core::xtc::XtcConfig {
            sample_rate: f64::from(self.sample_rate),
            span_deg: self.xtc_span_deg,
            dist_m: self.xtc_dist_m,
            reg_beta: self.xtc_reg_beta,
            bass_hz: self.xtc_bass_hz,
            ..abras_core::xtc::XtcConfig::default()
        }
    }

    /// The canceller's modeling delay in samples, from the engine's adaptive
    /// default: `taps / 2` while that covers the speaker-to-ear path (1,024 at
    /// 48 kHz/0.9 m), otherwise the first integer delay above the path. Must
    /// agree with `XtcProcessor::latency_samples` for the same
    /// [`Self::xtc_config`].
    pub fn xtc_latency_samples(&self) -> usize {
        let cfg = self.xtc_config();
        if processor_sabotage().xtc_latency_taps_half {
            // Sabotage: the pre-fix fixed default, independent of geometry.
            return cfg.taps / 2;
        }
        cfg.effective_modeling_delay_samples(abras_core::tracking::Pose::ZERO)
    }

    /// `UnmaskEq`'s hop in samples: 256 at 48 kHz, scaled with the rate.
    pub fn unmask_hop(&self) -> usize {
        256 * abras_core::stn::sr_scale(self.sample_rate)
    }

    /// `UnmaskEq`'s algorithmic latency in samples (`win_len - hop`).
    pub fn unmask_latency_samples(&self) -> usize {
        768 * abras_core::stn::sr_scale(self.sample_rate)
    }

    /// One line naming every armed live processor and its latency, for the
    /// dry run and the run report. `off` is explicit so a dropped flag is
    /// visible rather than inferred from a silent default.
    pub fn processor_summary(&self) -> String {
        let ms = |samples: usize| 1000.0 * samples as f64 / f64::from(self.sample_rate);
        let mut parts = Vec::new();
        if self.xtc {
            parts.push(format!(
                "xtc {} samples ({:.3} ms), span {:.0}°, {:.2} m",
                self.xtc_latency_samples(),
                ms(self.xtc_latency_samples()),
                self.xtc_span_deg,
                self.xtc_dist_m
            ));
        }
        if self.unmask.enable {
            parts.push(format!(
                "unmask {} samples ({:.3} ms)",
                self.unmask_latency_samples(),
                ms(self.unmask_latency_samples())
            ));
        }
        if self.transducer != abras_core::transducer::TransducerProfile::None {
            parts.push(format!("transducer {}", self.transducer.as_str()));
        }
        if parts.is_empty() {
            "off (renderer + limiter only)".to_string()
        } else {
            parts.join("; ")
        }
    }

    /// Plus renderer configuration for this sink, including the measured SOFA
    /// head when one is configured (`None` reproduces the profile exactly).
    /// The room mapping mirrors the CLI: legacy presets ride
    /// `PlusCfg::room_preset`, every other preset (and `--room-json`) is
    /// carried as explicit geometry by the caller.
    pub fn plus_cfg(&self) -> PlusCfg {
        let mut plus = match &self.bundle {
            Some(bundle) => bundle_dsp_tunables(bundle, self.profile),
            None => PlusCfg::from_profile(self.profile),
        };
        plus.sofa = self.sofa.clone();
        plus.sofa_itd_radius_m = self.sofa_itd_radius_m;
        plus.sofa_source_radius_m = self.sofa_source_radius_m;
        plus.masked_magls = self.masked_magls;
        plus.room_preset = self
            .room
            .legacy_room_preset()
            .unwrap_or(RoomPreset::Anechoic);
        plus.room_quality = self.room_quality;
        plus
    }

    /// Apply a validated `abras-profile/2` bundle to this configuration.
    ///
    /// Startup-only by construction: the daemon loads a bundle once, before
    /// the renderer exists, and there is no IPC opcode that loads another. A
    /// late or second load is refused with the restart message so a caller can
    /// never believe a running renderer changed under it.
    pub fn apply_bundle(&mut self, bundle: Bundle) -> Result<(), ConfigError> {
        self.apply_bundle_with(bundle, &ExplicitSources::default())
    }

    /// [`Self::apply_bundle`] with the CLI flags the user typed.
    ///
    /// The bundle loader refuses a value stated by both a typed flag and a key
    /// it knows. `engine.xtc` is not one of its keys (`abras-core` has no
    /// render contract for the GUI's block), so this method enforces the same
    /// no-silent-overwrite rule value-aware: `explicit` must name the flags
    /// already applied to `self` (the startup path builds the configuration
    /// from the parsed arguments first), and a typed `--xtc*` flag that
    /// disagrees with a stated `engine.xtc` block is refused by name. An
    /// identical duplicate is accepted — Easy Mode writes the canceller into
    /// the profile and passes the same knobs as flags.
    ///
    /// Every `engine.*` extension the core loader counts as ignored is parsed
    /// and validated before this method mutates anything: a refusal leaves the
    /// configuration exactly as it was.
    pub fn apply_bundle_with(
        &mut self,
        mut bundle: Bundle,
        explicit: &ExplicitSources,
    ) -> Result<(), ConfigError> {
        if self.bundle.is_some() {
            return Err(ConfigError::BundleRestart);
        }
        // Check the engine block up front (all-or-nothing). The shared loader
        // (`abras_core::profile_bundle`) already parsed and range-checked it;
        // the daemon only refuses the states its live chain cannot run.
        // `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_XTC_IGNORE` restores the pre-fix
        // behavior (the key is dropped silently) so the profile/flag parity
        // test proves the application is load-bearing.
        let engine_xtc = if bundle_xtc_ignore_sabotage() {
            None
        } else {
            match bundle.xtc {
                Some(xtc) => Some(check_bundle_xtc(xtc)?),
                None => None,
            }
        };
        // A typed `--xtc*` flag beside a stated block is refused only when the
        // two disagree: `self` already carries the typed values (the startup
        // path builds the configuration from the parsed arguments first), so a
        // duplicated identical statement applies the bundle's value and changes
        // nothing. Easy Mode writes the canceller into the profile and passes
        // the same knobs as flags, and that redundant pair must keep working;
        // a flag that states a different value is the silent-overwrite hazard
        // and is refused by name.
        if let Some(xtc) = &engine_xtc {
            for (id, agrees) in [
                ("xtc", self.xtc == (xtc.mode == BundleXtcMode::Binaural)),
                ("xtc_span_deg", self.xtc_span_deg == xtc.span_deg),
                ("xtc_dist_m", self.xtc_dist_m == xtc.dist_m),
                ("xtc_reg_beta", self.xtc_reg_beta == xtc.reg_beta),
                (
                    "xtc_bass_hz",
                    self.xtc_bass_hz == if xtc.bass_bypass { xtc.bass_hz } else { 0.0 },
                ),
            ] {
                if !agrees && let Some(flag) = explicit.flag(id) {
                    return Err(ConfigError::BundleXtcConflict {
                        flag: flag.to_string(),
                    });
                }
            }
        }
        // `engine.xtc.hrir: measured` needs a measured SOFA head in the
        // effective configuration: the bundle's `head.sofa` wins, else the
        // typed `--sofa`. A scanned mesh does not count — the daemon designs
        // the canceller from measured HRIRs only when a SOFA was loaded,
        // exactly like `abras --xtc` (`xtc_processor` checks `--sofa` only).
        if let Some(xtc) = &engine_xtc
            && xtc.hrir == BundleXtcHrir::Measured
        {
            let effective_sofa = bundle
                .head
                .as_ref()
                .and_then(|head| head.sofa.as_ref())
                .map(|sofa| &sofa.asset.path)
                .or(self.sofa.as_ref());
            if effective_sofa.is_none() {
                return Err(bundle_xtc_error(
                    "`engine.xtc.hrir` `measured` needs a measured SOFA head (a bundle \
                     `head.sofa` or a typed `--sofa`); this profile has none and the \
                     canceller would otherwise be designed from the sphere model",
                ));
            }
        }
        let bundle_rate = bundle.sample_rate_hz;
        if let Some(vbe) = bundle.vbe {
            // Range check at the effective rate; an active block arms the
            // live VBE stage (the second line of the live mastering tail).
            check_bundle_vbe(vbe, bundle_rate.unwrap_or(self.sample_rate))?;
        }
        let engine_retinex = parse_bundle_retinex(&mut bundle)?;
        let engine_routing = parse_bundle_ambisonic_routing(&bundle)?;
        // Mode and rate replace the flag values; the loader already refused
        // them when the user typed the corresponding flag too. `engine.layout`
        // is deliberately NOT applied: the schema accepts "stereo" only, and
        // the output layout is a host knob only `--layout` states (freeze
        // 2026-11-30: "never sets the daemon output layout"). The statement is
        // satisfied by construction (the engine always renders binaural
        // stereo), not dropped.
        self.renderer = bundle.mode.renderer();
        // The profile replaces the flag only when the document states it: the
        // loader already refused a stated `profile` beside a typed `--profile`,
        // and an unstated one must keep the flag. `bundle.plus` fills it with
        // the Studio serde default, which is a preset, not "no preference".
        // `plus_cfg` fills every other unstated tunable from the same profile.
        if bundle.plus_keys.contains("profile") {
            self.profile = bundle.plus.profile;
        }
        if let Some(rate) = bundle.sample_rate_hz {
            self.sample_rate = rate;
        }
        // Head: `head.*` is the source of truth. Unstated overrides keep the
        // typed flag values, exactly like `--profile-load` in the CLI.
        if let Some(head) = &bundle.head {
            if let Some(sofa) = &head.sofa {
                self.sofa = Some(sofa.asset.path.clone());
                if let Some(mm) = sofa.itd_radius_mm {
                    self.sofa_itd_radius_m = Some(mm / 1000.0);
                }
                if let Some(mm) = sofa.source_radius_mm {
                    self.sofa_source_radius_m = Some(mm / 1000.0);
                }
                if let Some(masked) = sofa.masked_magls {
                    self.masked_magls = masked;
                }
            }
            if let Some(mesh) = &head.mesh {
                self.head_mesh = Some(mesh.path.clone());
                // The bundle names the user's asset; `run` re-stages after this.
                self.head_mesh_staged = None;
            }
        }
        // Room: preset or explicit geometry, exactly as `--room`/`--room-json`
        // would state it.
        if let Some(room) = &bundle.room {
            if let Some(preset) = room.preset {
                self.room = RoomSelection::Shoebox(preset);
            }
            if let Some(json) = &room.json {
                self.room_json = Some(json.path.clone());
            }
            if let Some(quality) = room.quality {
                self.room_quality = quality;
            }
        }
        // `engine.xtc`: apply exactly the CLI's `--xtc*` projection. Modes and
        // values the live render cannot honor were refused while parsing.
        if let Some(xtc) = engine_xtc {
            match xtc.mode {
                BundleXtcMode::Binaural => self.xtc = true,
                BundleXtcMode::Off => self.xtc = false,
                BundleXtcMode::Stereo => unreachable!("refused while parsing"),
            }
            self.xtc_span_deg = xtc.span_deg;
            self.xtc_dist_m = xtc.dist_m;
            self.xtc_reg_beta = xtc.reg_beta;
            self.xtc_bass_hz = if xtc.bass_bypass { xtc.bass_hz } else { 0.0 };
        }
        // (The loader no longer counts `engine.xtc` / `engine.vbe` as ignored;
        // every stated VBE block reaches here range-checked, and an active one
        // arms the live tail's first stage.)
        if engine_retinex.is_some() {
            // A stated Retinex block arms the live tail when active and is a
            // bit-exact bypass when off; either way the daemon honors it.
            bundle.ignored.remove("engine.retinex");
        }
        if engine_routing {
            // `auto` is what the live daemon already does (it has no object bus
            // to route), so the stated key is honored.
            bundle.ignored.remove("engine.ambisonic_routing");
        }
        self.bundle = Some(bundle);
        Ok(())
    }

    /// Resolve the room selection once. `--room-json` wins over a preset (CLI
    /// parity), a failed JSON is a hard error (never a preset fallback), and
    /// `None` means anechoic.
    pub fn resolve_room(&self) -> Result<Option<ResolvedRoom>, ConfigError> {
        let sabotage = room_sabotage();
        if sabotage.ignore_room {
            return Ok(None);
        }
        let json_room = match &self.room_json {
            Some(path) => match RoomGeometry::from_json_file(path) {
                Ok(geometry) => Some((path.clone(), geometry)),
                Err(detail) => {
                    if sabotage.json_fallback {
                        None
                    } else {
                        return Err(ConfigError::RoomJson {
                            path: path.display().to_string(),
                            detail,
                        });
                    }
                }
            },
            None => None,
        };
        let preset = match self.room {
            RoomSelection::Anechoic => None,
            RoomSelection::Shoebox(preset) => Some(preset),
        };
        if let Some((path, geometry)) = &json_room
            && !sabotage.json_preset
        {
            return Ok(Some(ResolvedRoom {
                selection: self.room,
                source: RoomSource::Json,
                legacy_preset: preset.and_then(ShoeboxPreset::legacy_room_preset),
                quality: self.room_quality,
                geometry: geometry.clone(),
                json_path: Some(path.clone()),
            }));
        }
        if let Some(preset) = preset {
            let legacy_preset = preset.legacy_room_preset();
            let geometry = match legacy_preset {
                Some(legacy) => RoomGeometry::from_preset(legacy),
                None => RoomGeometry::from_shoebox_preset(preset),
            };
            return Ok(Some(ResolvedRoom {
                selection: self.room,
                source: RoomSource::Preset,
                legacy_preset,
                quality: self.room_quality,
                geometry,
                json_path: None,
            }));
        }
        if let Some((path, geometry)) = json_room {
            return Ok(Some(ResolvedRoom {
                selection: self.room,
                source: RoomSource::Json,
                legacy_preset: None,
                quality: self.room_quality,
                geometry,
                json_path: Some(path),
            }));
        }
        Ok(None)
    }

    pub fn channel_map(&self) -> Result<ChannelMap, ConfigError> {
        let layout = mapping::layout_by_name(&self.layout_name).ok_or_else(|| {
            ConfigError::UnknownLayout {
                name: self.layout_name.clone(),
                known: mapping::layout_names().join(", "),
            }
        })?;
        Ok(ChannelMap::from_layout(&layout)?)
    }

    /// Choose the room impulse response without touching PipeWire or the
    /// filesystem: only the loaded bundle, the host layout and the tracking
    /// mode decide.
    ///
    /// A baked BRIR replaces synthesis only when it can fill the renderer on
    /// its own: a two-channel host layout (the asset carries the front pair;
    /// a wider layout needs the per-slot synthesized bank) on the static
    /// renderer (the tracked late bus needs the synthesized MagLS decoder).
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_IR_IGNORE` / `..._WIDE` (env-gated,
    /// test-only) restore the always-synthesize answer and the layout-blind
    /// answer respectively.
    pub fn room_ir_plan(&self) -> RoomIrPlan {
        if self.tracking || room_ir_ignore_sabotage() {
            return RoomIrPlan::Synthesize;
        }
        let Some(brir) = self.bundle.as_ref().and_then(|bundle| bundle.brir.as_ref()) else {
            return RoomIrPlan::Synthesize;
        };
        let stereo = self
            .channel_map()
            .map(|map| map.channels.len() == 2)
            .unwrap_or(false);
        if !stereo && !room_ir_wide_sabotage() {
            return RoomIrPlan::Synthesize;
        }
        RoomIrPlan::Baked {
            path: brir.path.clone(),
        }
    }

    /// `node.latency` as PipeWire expects it: a fraction of a second.
    pub fn latency_fraction(&self) -> String {
        format!("{}/{}", self.quantum, self.sample_rate)
    }

    pub fn quantum_ms(&self) -> f64 {
        1000.0 * f64::from(self.quantum) / f64::from(self.sample_rate)
    }

    pub fn ring_capacity_frames(&self) -> usize {
        (self.quantum as usize).saturating_mul(RING_QUANTA).max(256)
    }

    pub fn ring_ms(&self) -> f64 {
        1000.0 * self.ring_capacity_frames() as f64 / f64::from(self.sample_rate)
    }

    /// The text `--print-config` prints. Deterministic: no clock, no hashes.
    /// Resolves `--room-json` so the dry run names the geometry it would build.
    pub fn render_config(&self) -> Result<String, ConfigError> {
        let room = self.resolve_room()?;
        self.render_config_with_room(room.as_ref())
    }

    /// Dry-run text with the room already resolved once by the caller.
    pub fn render_config_with_room(
        &self,
        room: Option<&ResolvedRoom>,
    ) -> Result<String, ConfigError> {
        let map = self.channel_map()?;
        let mut out = String::new();
        writeln!(
            out,
            "abras-pipewire configuration (dry run: no server contacted)"
        )
        .unwrap();
        writeln!(out, "  node name:      {}", self.node_name).unwrap();
        writeln!(out, "  description:    {}", self.node_description).unwrap();
        writeln!(
            out,
            "  capture class:  Audio/Sink (apps play into this node)"
        )
        .unwrap();
        writeln!(
            out,
            "  playback:       Audio/Playback stream to the target sink"
        )
        .unwrap();
        writeln!(
            out,
            "  layout:         {} [{}] mask={:#x}",
            map.name,
            map.format(),
            map.mask
        )
        .unwrap();
        writeln!(
            out,
            "  format:         F32P {} Hz, {} ch, SPA positions [{}]",
            self.sample_rate,
            map.channel_count(),
            map.format_spa()
        )
        .unwrap();
        writeln!(
            out,
            "  renderer:       {} ({})",
            self.renderer.label(),
            self.profile.label()
        )
        .unwrap();
        writeln!(out, "  processors:     {}", self.processor_summary()).unwrap();
        if let Some(bundle) = &self.bundle {
            let ignored = bundle.ignored.len();
            let note = if ignored == 0 {
                String::new()
            } else {
                format!(", {ignored} ignored field(s)")
            };
            writeln!(
                out,
                "  bundle:         {} (engine.mode {}{note})",
                bundle.file.display(),
                bundle.mode.as_str()
            )
            .unwrap();
        }
        if !tracking_summary_omitted() {
            if self.tracking {
                writeln!(
                    out,
                    "  tracking:       opentrack {} (stale {} ms)",
                    self.tracking_addr, self.tracking_stale_ms
                )
                .unwrap();
            } else {
                writeln!(out, "  tracking:       off").unwrap();
            }
        }
        if !room_sabotage().summary_omit {
            match room {
                Some(room) => {
                    let summary = room.summary();
                    writeln!(
                        out,
                        "  room:           {} ({}), {}",
                        summary.name,
                        summary.label,
                        summary.source.as_str()
                    )
                    .unwrap();
                    writeln!(out, "  room quality:   {}", summary.quality.as_str()).unwrap();
                    writeln!(
                        out,
                        "  room geometry:  {:.2} x {:.2} x {:.2} m, V {:.0} m3, T target {:.2} s",
                        summary.dims_m[0],
                        summary.dims_m[1],
                        summary.dims_m[2],
                        summary.volume_m3,
                        summary.target_rt60_s
                    )
                    .unwrap();
                }
                None => writeln!(out, "  room:           none (anechoic)").unwrap(),
            }
        }
        writeln!(
            out,
            "  node.latency:   {} ({:.3} ms)",
            self.latency_fraction(),
            self.quantum_ms()
        )
        .unwrap();
        writeln!(
            out,
            "  ring:           {} frames ({:.3} ms)",
            self.ring_capacity_frames(),
            self.ring_ms()
        )
        .unwrap();
        match &self.sofa {
            Some(path) => {
                writeln!(out, "  measured head:  {}", path.display()).unwrap();
                let mm = |radius: Option<f64>, fallback: &str| match radius {
                    Some(r) => format!("{:.1} mm", r * 1000.0),
                    None => fallback.to_string(),
                };
                writeln!(
                    out,
                    "  sofa itd:       target {}, source {}",
                    mm(self.sofa_itd_radius_m, "as measured"),
                    mm(self.sofa_source_radius_m, "derived (Woodworth)")
                )
                .unwrap();
                writeln!(
                    out,
                    "  magls mask:     {}",
                    if self.masked_magls {
                        "paper"
                    } else {
                        "production"
                    }
                )
                .unwrap();
            }
            None => match &self.head_mesh {
                Some(path) => {
                    if !head_summary_omitted() {
                        match &self.head_mesh_staged {
                            Some(staged) => writeln!(
                                out,
                                "  head mesh:      {} (staged as {})",
                                path.display(),
                                staged.display()
                            )
                            .unwrap(),
                            None => writeln!(out, "  head mesh:      {}", path.display()).unwrap(),
                        }
                    }
                }
                None => writeln!(out, "  measured head:  none (synthesized Plus head)").unwrap(),
            },
        }
        match &self.target {
            Some(target) => writeln!(out, "  target:         object `{target}`").unwrap(),
            None => writeln!(
                out,
                "  target:         default sink (chosen by the session manager)"
            )
            .unwrap(),
        }
        writeln!(
            out,
            "  attach:         re-run with --connect to create the nodes"
        )
        .unwrap();
        Ok(out)
    }
}

pub fn parse_renderer(value: &str) -> Result<RendererMode, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "plus" => Ok(RendererMode::Plus),
        other => Err(format!("unknown renderer `{other}` (expected: plus)")),
    }
}

/// Parse and range-check a `--sofa-*-radius-mm` value (30..=150 mm), returning
/// meters for [`SinkConfig`].
pub fn parse_sofa_radius_mm(value: &str) -> Result<f64, String> {
    let mm: f64 = value
        .parse()
        .map_err(|_| format!("`{value}` is not a radius in millimetres"))?;
    if !(30.0..=150.0).contains(&mm) {
        return Err(format!(
            "SOFA head radius must be in 30..=150 mm, got {mm} mm"
        ));
    }
    Ok(mm / 1000.0)
}

pub fn parse_profile(value: &str) -> Result<PlusProfile, String> {
    let key = value.trim().to_ascii_lowercase();
    PlusProfile::ALL
        .into_iter()
        .find(|p| p.label() == key)
        .ok_or_else(|| {
            let names = PlusProfile::ALL
                .iter()
                .map(|p| p.label())
                .collect::<Vec<_>>()
                .join(", ");
            format!("unknown profile `{value}` (expected: {names})")
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dry_run_text_names_every_wire_parameter() {
        let cfg = SinkConfig {
            layout_name: "5.1".to_string(),
            ..SinkConfig::default()
        };
        let text = cfg.render_config().unwrap();
        for needle in [
            "no server contacted",
            "node name:      abras-binaural-sink",
            "capture class:  Audio/Sink",
            "layout:         5.1 [FL FR FC LFE BL BR] mask=0x3f",
            "format:         F32P 48000 Hz, 6 ch, SPA positions [FL FR FC LFE RL RR]",
            "renderer:       plus (studio)",
            "node.latency:   1024/48000 (21.333 ms)",
            "ring:           4096 frames (85.333 ms)",
            "target:         default sink",
            "--connect",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        assert_eq!(text, cfg.render_config().unwrap());
    }

    #[test]
    fn explicit_target_is_named_in_the_dry_run() {
        let cfg = SinkConfig {
            target: Some("alsa_output.usb-headset".to_string()),
            ..SinkConfig::default()
        };
        assert!(
            cfg.render_config()
                .unwrap()
                .contains("target:         object `alsa_output.usb-headset`")
        );
    }

    #[test]
    fn invalid_rate_quantum_and_name_are_rejected() {
        let bad_rate = SinkConfig {
            sample_rate: 4_000,
            ..SinkConfig::default()
        };
        assert_eq!(bad_rate.validate(), Err(ConfigError::BadRate(4_000)));
        let bad_quantum = SinkConfig {
            quantum: 0,
            ..SinkConfig::default()
        };
        assert_eq!(
            bad_quantum.validate(),
            Err(ConfigError::BadQuantum {
                quantum: 0,
                rate: 48_000
            })
        );
        let blank_name = SinkConfig {
            node_name: "  ".to_string(),
            ..SinkConfig::default()
        };
        assert_eq!(blank_name.validate(), Err(ConfigError::BadNodeName));
    }

    #[test]
    fn unknown_layout_lists_the_known_names() {
        let cfg = SinkConfig {
            layout_name: "quadraphonic".to_string(),
            ..SinkConfig::default()
        };
        let err = cfg.validate().unwrap_err();
        let text = err.to_string();
        assert!(text.contains("unknown layout `quadraphonic`"), "{text}");
        assert!(text.contains("stereo"), "{text}");
        assert!(text.contains("7.1.4"), "{text}");
    }

    #[test]
    fn sofa_fields_reach_the_plus_config_and_old_configs_still_validate() {
        let cfg = SinkConfig {
            sofa: Some(std::path::PathBuf::from("/measured/pp01.sofa")),
            sofa_itd_radius_m: Some(0.0875),
            sofa_source_radius_m: Some(0.092),
            masked_magls: true,
            ..SinkConfig::default()
        };
        cfg.validate().unwrap();
        let plus = cfg.plus_cfg();
        assert_eq!(plus.sofa, cfg.sofa);
        assert_eq!(plus.sofa_itd_radius_m, Some(0.0875));
        assert_eq!(plus.sofa_source_radius_m, Some(0.092));
        assert!(plus.masked_magls);

        let text = cfg.render_config().unwrap();
        for needle in [
            "measured head:  /measured/pp01.sofa",
            "sofa itd:       target 87.5 mm, source 92.0 mm",
            "magls mask:     paper",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        assert_eq!(text, cfg.render_config().unwrap());

        // A pre-SOFA config (no measured head) is untouched: defaults validate
        // and the PlusCfg has no measured head.
        let plain = SinkConfig::default();
        plain.validate().unwrap();
        assert_eq!(plain.plus_cfg().sofa, None);
        assert!(
            plain
                .render_config()
                .unwrap()
                .contains("measured head:  none")
        );
    }

    #[test]
    fn sofa_overrides_without_a_file_or_out_of_range_are_rejected() {
        let no_file = SinkConfig {
            masked_magls: true,
            ..SinkConfig::default()
        };
        assert_eq!(no_file.validate(), Err(ConfigError::SofaFlagsRequireSofa));

        let bad_radius = SinkConfig {
            sofa: Some(std::path::PathBuf::from("x.sofa")),
            sofa_itd_radius_m: Some(0.010),
            ..SinkConfig::default()
        };
        assert_eq!(
            bad_radius.validate(),
            Err(ConfigError::BadSofaRadius {
                value: "10.0".to_string()
            })
        );

        let derived_source = SinkConfig {
            sofa: Some(std::path::PathBuf::from("x.sofa")),
            sofa_itd_radius_m: Some(0.0875),
            ..SinkConfig::default()
        };
        derived_source.validate().unwrap();
        assert!(
            derived_source
                .render_config()
                .unwrap()
                .contains("source derived (Woodworth)")
        );

        // Both engines run the Plus renderer, so a measured head is valid; the
        // file is opened when the head is built, not at validation.
        let measured = SinkConfig {
            sofa: Some(std::path::PathBuf::from("x.sofa")),
            ..SinkConfig::default()
        };
        measured
            .validate()
            .expect("--sofa is valid on the plus renderer");
    }

    #[test]
    fn sofa_radius_parser_converts_mm_to_meters() {
        assert_eq!(parse_sofa_radius_mm("87.5"), Ok(0.0875));
        assert_eq!(parse_sofa_radius_mm("30"), Ok(0.030));
        assert_eq!(parse_sofa_radius_mm("150"), Ok(0.150));
        assert!(parse_sofa_radius_mm("29.9").is_err());
        assert!(parse_sofa_radius_mm("151").is_err());
        assert!(parse_sofa_radius_mm("wide").is_err());
    }

    #[test]
    fn renderer_and_profile_names_round_trip() {
        assert_eq!(parse_renderer("PLUS"), Ok(RendererMode::Plus));
        assert!(
            parse_renderer("reference")
                .unwrap_err()
                .contains("expected: plus")
        );
        assert!(parse_renderer("magic").unwrap_err().contains("plus"));
        for profile in PlusProfile::ALL {
            assert_eq!(parse_profile(profile.label()), Ok(profile));
        }
        assert!(parse_profile("loud").unwrap_err().contains("studio"));
    }

    #[test]
    fn custom_profile_is_refused_not_silently_studiod() {
        let cfg = SinkConfig {
            profile: PlusProfile::Custom,
            ..SinkConfig::default()
        };
        let error = cfg
            .validate()
            .expect_err("a custom profile must be refused");
        let text = error.to_string();
        assert!(text.contains("--profile custom"), "{text}");
        assert!(text.contains("not implemented"), "{text}");
    }

    /// Temp room JSON that removes itself on drop.
    struct TempRoomJson(std::path::PathBuf);

    impl Drop for TempRoomJson {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn room_json_with_dims(dims: [f64; 3]) -> TempRoomJson {
        let mut geom = RoomGeometry::from_shoebox_preset(ShoeboxPreset::ControlRoom);
        geom.dims_m = dims;
        let path = std::env::temp_dir().join(format!(
            "abras-pipewire-room-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, serde_json::to_vec(&geom).unwrap()).unwrap();
        TempRoomJson(path)
    }

    #[test]
    fn room_selection_parser_matches_cli_names_and_aliases() {
        for preset in ShoeboxPreset::ALL {
            assert_eq!(
                RoomSelection::parse(preset.as_str()),
                Ok(RoomSelection::Shoebox(preset)),
                "canonical `--room {}`",
                preset.as_str()
            );
        }
        for off in ["anechoic", "none", "off", " ANECHOIC "] {
            assert_eq!(RoomSelection::parse(off), Ok(RoomSelection::Anechoic));
        }
        assert_eq!(
            RoomSelection::parse("cinema-hall"),
            Ok(RoomSelection::Shoebox(ShoeboxPreset::TheaterStage))
        );
        for (alias, preset) in [
            ("wigmore-hall", ShoeboxPreset::WigmoreHall),
            ("london-wigmore", ShoeboxPreset::WigmoreHall),
            ("carnegie-hall", ShoeboxPreset::CarnegieHall),
            ("isaac-stern", ShoeboxPreset::CarnegieHall),
            ("stern-auditorium", ShoeboxPreset::CarnegieHall),
            ("stadtcasino", ShoeboxPreset::BaselStadtcasino),
            ("musiksaal", ShoeboxPreset::BaselStadtcasino),
            ("grosser-saal", ShoeboxPreset::Musikverein),
            ("symphony-hall", ShoeboxPreset::BostonSymphonyHall),
            ("grote-zaal", ShoeboxPreset::Concertgebouw),
        ] {
            assert_eq!(
                RoomSelection::parse(alias),
                Ok(RoomSelection::Shoebox(preset)),
                "`--room {alias}`"
            );
        }
        let err = RoomSelection::parse("cathedral").unwrap_err();
        assert!(err.contains("unknown"), "{err}");
    }

    #[test]
    fn room_preset_reaches_plus_cfg_and_resolved_geometry() {
        let cfg = SinkConfig {
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            room_quality: RoomQuality::Production,
            ..SinkConfig::default()
        };
        cfg.validate().unwrap();
        let plus = cfg.plus_cfg();
        assert_eq!(plus.room_preset, RoomPreset::Anechoic);
        assert_eq!(plus.room_quality, RoomQuality::Production);
        let room = cfg.resolve_room().unwrap().expect("preset resolves");
        assert_eq!(room.source, RoomSource::Preset);
        assert_eq!(room.geometry.dims_m, [48.8, 19.1, 17.75]);
        assert_eq!(room.geometry.target_rt60_s, 2.0);
        assert!(
            room.custom_room().is_some(),
            "non-legacy presets ride custom_room"
        );

        let legacy = SinkConfig {
            room: RoomSelection::Shoebox(ShoeboxPreset::ControlRoom),
            ..SinkConfig::default()
        };
        legacy.validate().unwrap();
        assert_eq!(legacy.plus_cfg().room_preset, RoomPreset::ControlRoom);
        let room = legacy.resolve_room().unwrap().expect("legacy resolves");
        assert_eq!(room.geometry.dims_m, [6.0, 5.0, 3.0]);
        assert!(
            room.custom_room().is_none(),
            "legacy presets ride PlusCfg::room_preset"
        );
    }

    /// CLI parity: `--room-json` wins over a `--room` preset. Sabotage:
    /// `ABRAS_SABOTAGE_PIPEWIRE_ROOM_JSON=preset` lets the preset win and reds
    /// the `RoomSource::Json` assertion.
    #[test]
    fn room_json_wins_over_the_preset() {
        let json = room_json_with_dims([10.0, 8.0, 5.0]);
        let cfg = SinkConfig {
            room: RoomSelection::Shoebox(ShoeboxPreset::ControlRoom),
            room_json: Some(json.0.clone()),
            ..SinkConfig::default()
        };
        cfg.validate().unwrap();
        let room = cfg.resolve_room().unwrap().expect("json resolves");
        assert_eq!(room.source, RoomSource::Json);
        assert_eq!(room.geometry.dims_m, [10.0, 8.0, 5.0]);
        assert_eq!(
            cfg.plus_cfg().room_preset,
            RoomPreset::ControlRoom,
            "the legacy preset still reaches plus, as in abras"
        );

        let json_only = SinkConfig {
            room_json: Some(json.0.clone()),
            ..SinkConfig::default()
        };
        let room = json_only
            .resolve_room()
            .unwrap()
            .expect("json-only resolves");
        assert_eq!(room.geometry.dims_m, [10.0, 8.0, 5.0]);
        assert_eq!(json_only.plus_cfg().room_preset, RoomPreset::Anechoic);

        assert!(SinkConfig::default().resolve_room().unwrap().is_none());
    }

    /// The room JSON saved inside a profile bundle must load through the
    /// daemon's `--room-json` resolver, not merely satisfy the bundle's digest
    /// check. Regression: the bundle fixture carried scalar band tables that
    /// `BandArrayDe` never accepted, so `abras-pipewire --print-config
    /// --room-json` exited 2 on a fixture the profile contract accepted.
    #[test]
    fn saved_profile_room_json_loads_through_the_daemon_resolver() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../abras-core/tests/fixtures/profile_bundle/room.json");
        let cfg = SinkConfig {
            room_json: Some(path.clone()),
            ..SinkConfig::default()
        };
        cfg.validate()
            .expect("a saved room.json is a valid sink config");
        let room = cfg
            .resolve_room()
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .expect("the saved room.json resolves to a geometry");
        assert_eq!(room.source, RoomSource::Json);
        assert_eq!(room.geometry.dims_m, [6.0, 5.0, 3.2]);
        assert_eq!(room.geometry.listener_m, [3.0, 2.5, 1.6]);
        assert_eq!(room.geometry.target_rt60_s, 0.40);
        let absorption: Vec<f64> = room
            .geometry
            .walls
            .iter()
            .map(|w| w.absorption[0])
            .collect();
        assert_eq!(absorption, [0.30, 0.30, 0.35, 0.35, 0.40, 0.20]);
    }

    #[test]
    fn every_room_selection_validates_on_the_plus_renderer() {
        let json = room_json_with_dims([10.0, 8.0, 5.0]);
        for cfg in [
            SinkConfig {
                room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
                ..SinkConfig::default()
            },
            SinkConfig {
                room_json: Some(json.0.clone()),
                ..SinkConfig::default()
            },
            SinkConfig {
                room: RoomSelection::Shoebox(ShoeboxPreset::ControlRoom),
                room_json: Some(json.0.clone()),
                ..SinkConfig::default()
            },
        ] {
            cfg.validate()
                .expect("a room is valid on the plus renderer");
        }
        SinkConfig::default().validate().unwrap();
        SinkConfig {
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            ..SinkConfig::default()
        }
        .validate()
        .unwrap();

        // A raised tier with no room is refused, not silently inert.
        let quality_only = SinkConfig {
            room_quality: RoomQuality::Production,
            ..SinkConfig::default()
        };
        assert_eq!(
            quality_only.validate(),
            Err(ConfigError::RoomQualityNeedsRoom {
                quality: "production".to_string()
            })
        );
    }

    /// A failed `--room-json` is a hard error, never a silent fallback.
    /// Sabotage: `ABRAS_SABOTAGE_PIPEWIRE_ROOM_JSON=fallback` restores the
    /// silent fallback and reds the `RoomJson` match.
    #[test]
    fn room_json_failures_are_hard_errors() {
        let missing = SinkConfig {
            room_json: Some(std::path::PathBuf::from("/nonexistent/abras-room.json")),
            ..SinkConfig::default()
        };
        match missing.resolve_room() {
            Err(ConfigError::RoomJson { path, detail }) => {
                assert!(path.contains("abras-room.json"), "{path}");
                assert!(!detail.is_empty(), "the error must keep the parse detail");
            }
            other => panic!("expected RoomJson, got {other:?}"),
        }

        let path = std::env::temp_dir().join(format!(
            "abras-pipewire-bad-room-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, b"{ not json").unwrap();
        let malformed = SinkConfig {
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            room_json: Some(path.clone()),
            ..SinkConfig::default()
        };
        assert!(matches!(
            malformed.resolve_room(),
            Err(ConfigError::RoomJson { .. })
        ));
        let _ = std::fs::remove_file(path);

        // Out-of-range dimensions fail validation inside from_json_file.
        let invalid = room_json_with_dims([0.5, 8.0, 5.0]);
        let cfg = SinkConfig {
            room_json: Some(invalid.0.clone()),
            ..SinkConfig::default()
        };
        assert!(matches!(
            cfg.resolve_room(),
            Err(ConfigError::RoomJson { .. })
        ));
    }

    #[test]
    fn dry_run_names_the_resolved_room() {
        let cfg = SinkConfig {
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            room_quality: RoomQuality::Production,
            ..SinkConfig::default()
        };
        let text = cfg.render_config().unwrap();
        for needle in [
            "room:           musikverein (Vienna Musikverein, Grosser Saal), preset",
            "room quality:   production",
            "room geometry:  48.80 x 19.10 x 17.75 m, V 15000 m3, T target 2.00 s",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        assert_eq!(text, cfg.render_config().unwrap());

        let anechoic = SinkConfig::default().render_config().unwrap();
        assert!(
            anechoic.contains("room:           none (anechoic)"),
            "{anechoic}"
        );
    }

    /// Temp OBJ that removes itself on drop.
    struct TempObj(PathBuf);

    impl Drop for TempObj {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn tetrahedron_obj(name: &str) -> TempObj {
        let path = std::env::temp_dir().join(format!(
            "abras-pipewire-{name}-{}-{:?}.obj",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(
            &path,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n",
        )
        .unwrap();
        TempObj(path)
    }

    #[test]
    fn head_mesh_validates_and_prints_in_the_dry_run() {
        let obj = tetrahedron_obj("head-dry-run");
        let cfg = SinkConfig {
            head_mesh: Some(obj.0.clone()),
            ..SinkConfig::default()
        };
        cfg.validate().unwrap();
        let text = cfg.render_config_with_room(None).unwrap();
        let needle = format!("head mesh:      {}", obj.0.display());
        assert!(text.contains(&needle), "missing {needle:?} in\n{text}");
        assert!(
            !text.contains("measured head:  none"),
            "a scanned head is not the synthesized head:\n{text}"
        );
    }

    #[test]
    fn head_mesh_extension_and_existence_are_hard_errors() {
        let not_obj = SinkConfig {
            head_mesh: Some(PathBuf::from("/nonexistent/head.ply")),
            ..SinkConfig::default()
        };
        match not_obj.validate() {
            Err(ConfigError::HeadMeshFormat { path }) => {
                assert!(path.ends_with("head.ply"), "{path}");
            }
            // `run` stages a `.ply` before validate, so only a bare config that
            // skips staging reaches this guard with a non-obj path.
            other => panic!("validate must refuse a non-obj head mesh path: {other:?}"),
        }
        let text = ConfigError::HeadMeshFormat {
            path: "head.ply".to_string(),
        }
        .to_string();
        assert!(text.contains("must be a staged .obj"), "{text}");
        assert!(
            text.contains("convert other formats to .obj with abras"),
            "the error must say how to convert other formats: {text}"
        );

        let missing = SinkConfig {
            head_mesh: Some(PathBuf::from("/nonexistent/head.obj")),
            ..SinkConfig::default()
        };
        assert_eq!(
            missing.validate(),
            Err(ConfigError::HeadMeshMissing {
                path: "/nonexistent/head.obj".to_string()
            })
        );
    }

    #[test]
    fn sofa_and_head_mesh_are_mutually_exclusive() {
        let obj = tetrahedron_obj("head-both");
        let cfg = SinkConfig {
            sofa: Some(PathBuf::from("x.sofa")),
            head_mesh: Some(obj.0.clone()),
            ..SinkConfig::default()
        };
        let error = cfg.validate().expect_err("two head models must be refused");
        let text = error.to_string();
        assert!(
            matches!(error, ConfigError::TwoHeadModels { .. }),
            "{error:?}"
        );
        assert!(
            text.contains("mutually exclusive head models; drop one"),
            "{text}"
        );
        assert!(
            text.contains("x.sofa") && text.contains("head-both"),
            "{text}"
        );
    }

    #[test]
    fn plus_renderer_accepts_a_head_mesh() {
        let obj = tetrahedron_obj("head-plus");
        let cfg = SinkConfig {
            head_mesh: Some(obj.0.clone()),
            ..SinkConfig::default()
        };
        cfg.validate()
            .expect("the scanned head is valid on the plus renderer");
    }

    #[test]
    fn tracking_defaults_are_opt_in_and_named_in_the_dry_run() {
        let cfg = SinkConfig::default();
        assert!(!cfg.tracking);
        assert_eq!(
            cfg.tracking_addr,
            abras_core::tracking::OPENTRACK_DEFAULT_ADDR
        );
        assert_eq!(cfg.tracking_stale_ms, DEFAULT_TRACKING_STALE_MS);
        let text = cfg.render_config().unwrap();
        assert!(text.contains("tracking:       off"), "{text}");

        let cfg = SinkConfig {
            tracking: true,
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            ..SinkConfig::default()
        };
        let text = cfg.render_config().unwrap();
        assert!(
            text.contains("tracking:       opentrack 127.0.0.1:4242 (stale 250 ms)"),
            "{text}"
        );
    }

    #[test]
    fn tracking_values_are_range_checked() {
        let cfg = SinkConfig {
            tracking: true,
            tracking_addr: "not an addr".to_string(),
            ..SinkConfig::default()
        };
        let error = cfg.validate().expect_err("a bad endpoint must be refused");
        assert!(matches!(error, ConfigError::TrackingAddr { .. }), "{error}");
        assert!(error.to_string().contains("not an addr"), "{error}");

        for stale in [0u64, 9, 5001] {
            let cfg = SinkConfig {
                tracking_stale_ms: stale,
                ..SinkConfig::default()
            };
            let error = cfg.validate().expect_err("a bad window must be refused");
            assert!(
                matches!(error, ConfigError::TrackingStaleMs { value } if value == stale),
                "{error}"
            );
        }

        // `:0` is a valid request: the pump resolves an ephemeral test port.
        let cfg = SinkConfig {
            tracking: true,
            tracking_addr: "127.0.0.1:0".to_string(),
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            ..SinkConfig::default()
        };
        cfg.validate().expect("an ephemeral endpoint is valid");
    }

    #[test]
    fn tracking_addr_accepts_udp_and_tcp_schemes() {
        for addr in ["tcp://127.0.0.1:4242", "udp://127.0.0.1:4242"] {
            let cfg = SinkConfig {
                tracking: true,
                tracking_addr: addr.to_string(),
                room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
                ..SinkConfig::default()
            };
            cfg.validate()
                .unwrap_or_else(|error| panic!("{addr} must be accepted: {error}"));
        }
        // The scheme is validated even when tracking is off.
        let cfg = SinkConfig {
            tracking_addr: "ws://127.0.0.1:4242".to_string(),
            ..SinkConfig::default()
        };
        let error = cfg
            .validate()
            .expect_err("an unknown scheme must be refused");
        assert!(matches!(error, ConfigError::TrackingAddr { .. }), "{error}");
        assert!(
            error.to_string().contains("unknown tracking transport"),
            "{error}"
        );
        let cfg = SinkConfig {
            tracking_addr: "not an addr".to_string(),
            ..SinkConfig::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(ConfigError::TrackingAddr { .. })
        ));
    }

    #[test]
    fn tracking_needs_a_room_and_the_refusal_names_both_room_flags() {
        let cfg = SinkConfig {
            tracking: true,
            ..SinkConfig::default()
        };
        assert_eq!(cfg.validate(), Err(ConfigError::TrackingNeedsRoom));
        let text = ConfigError::TrackingNeedsRoom.to_string();
        assert!(text.contains("--tracking needs a room"), "{text}");
        assert!(text.contains("--room <preset>"), "{text}");
        assert!(text.contains("--room-json <file>"), "{text}");

        // Either room flag satisfies the guard. Validation does not read the
        // JSON file (resolve_room does), matching the room-quality guard.
        let preset = SinkConfig {
            tracking: true,
            room: RoomSelection::Shoebox(ShoeboxPreset::Musikverein),
            ..SinkConfig::default()
        };
        preset.validate().expect("a preset room is enough");
        let json = SinkConfig {
            tracking: true,
            room_json: Some(PathBuf::from("/nonexistent/tracking-room.json")),
            ..SinkConfig::default()
        };
        json.validate().expect("--room-json is enough for validate");
    }

    fn bundle_fixture(name: &str) -> Bundle {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        abras_core::profile_bundle::load(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    #[test]
    fn a_bundle_applies_mode_rate_room_and_plus_snapshot_but_never_the_output_layout() {
        // Start from a host layout that differs from `engine.layout`: the
        // sidecar states "stereo" only, and it must never overwrite `--layout`.
        let mut cfg = SinkConfig {
            layout_name: "7.1.4".to_string(),
            ..SinkConfig::default()
        };
        cfg.apply_bundle(bundle_fixture("bundle_plus_room.json"))
            .expect("a fresh config accepts the bundle");
        assert_eq!(cfg.renderer, RendererMode::Plus);
        assert_eq!(cfg.sample_rate, 96_000);
        assert_eq!(
            cfg.bundle
                .as_ref()
                .and_then(|bundle| bundle.layout.as_deref()),
            Some("stereo"),
            "the schema statement is still carried on the bundle"
        );
        assert_eq!(
            cfg.layout_name, "7.1.4",
            "engine.layout never sets the daemon output layout"
        );
        assert_eq!(cfg.profile, PlusProfile::Studio);
        assert_eq!(cfg.room, RoomSelection::Shoebox(ShoeboxPreset::Musikverein));
        assert_eq!(cfg.room_quality, RoomQuality::Preview);
        // The DSP tunables come from the bundle snapshot; personalization
        // stays on this daemon's head/room fields (room.* is the source of
        // truth and musikverein has no legacy RoomPreset).
        let plus = cfg.plus_cfg();
        assert_eq!(plus.width, 1.25);
        assert_eq!(plus.externalize, 0.6);
        assert_eq!(plus.room_preset, RoomPreset::Anechoic);
        assert_eq!(plus.room_quality, RoomQuality::Preview);
        cfg.validate().expect("the applied bundle validates");
    }

    /// A `plus` bundle whose `bake.assets.brir` is a real two-channel float
    /// WAV beside the sidecar, written through the same core writer the GUI's
    /// install step uses.
    fn bundle_with_brir(tag: &str) -> (PathBuf, PathBuf) {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras_pipewire_room_ir_{}_{tag}_{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("brir.wav");
        abras_core::wav::write_f32_fact(&wav, 48_000, 2, &[0.5f32, -0.5, 0.25, -0.25]).unwrap();
        let sha: String = abras_core::pipeline::file_sha256(&wav)
            .unwrap()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": { "mode": "plus", "plus_cfg": {} },
            "bake": { "assets": { "brir": { "path": "brir.wav", "sha256": sha } } },
        });
        let sidecar = dir.join("profile.json");
        std::fs::write(&sidecar, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
        (dir, sidecar)
    }

    #[test]
    fn a_bundle_brir_selects_the_baked_room_ir_for_a_stereo_layout() {
        let (dir, sidecar) = bundle_with_brir("stereo");
        let bundle = abras_core::profile_bundle::load(&sidecar).expect("the BRIR bundle loads");
        let brir = dir.join("brir.wav");

        // A two-channel host layout: the asset is the whole front-pair render.
        let mut stereo = SinkConfig::default();
        assert_eq!(stereo.layout_name, "stereo");
        stereo
            .apply_bundle(bundle.clone())
            .expect("a fresh config accepts the bundle");
        assert_eq!(
            stereo.room_ir_plan(),
            RoomIrPlan::Baked { path: brir.clone() }
        );

        // No bundle, and a bundle without a BRIR, keep the synthesized room.
        assert_eq!(SinkConfig::default().room_ir_plan(), RoomIrPlan::Synthesize);
        let mut plain = SinkConfig::default();
        plain
            .apply_bundle(bundle_fixture("bundle_plus_room.json"))
            .unwrap();
        assert_eq!(plain.room_ir_plan(), RoomIrPlan::Synthesize);

        // The tracked late bus rebuilds from a synthesized decoder, never the
        // asset.
        let mut tracked = SinkConfig {
            tracking: true,
            ..SinkConfig::default()
        };
        tracked.apply_bundle(bundle).unwrap();
        assert_eq!(tracked.room_ir_plan(), RoomIrPlan::Synthesize);

        // The asset path is the loader's resolved, digest-checked one.
        assert_eq!(
            stereo.bundle.as_ref().unwrap().brir.as_ref().unwrap().path,
            brir
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_bundle_brir_is_not_used_for_a_wider_host_layout() {
        let (dir, sidecar) = bundle_with_brir("wide");
        let bundle = abras_core::profile_bundle::load(&sidecar).expect("the BRIR bundle loads");
        for layout in ["5.1", "7.1.4"] {
            let mut cfg = SinkConfig {
                layout_name: layout.to_string(),
                ..SinkConfig::default()
            };
            cfg.apply_bundle(bundle.clone()).unwrap();
            assert_eq!(
                cfg.room_ir_plan(),
                RoomIrPlan::Synthesize,
                "{layout} needs per-slot kernels the stereo asset cannot fill"
            );
        }
        // Control: the same bundle is selected at the asset's own width.
        let mut stereo = SinkConfig::default();
        stereo.apply_bundle(bundle).unwrap();
        assert!(matches!(stereo.room_ir_plan(), RoomIrPlan::Baked { .. }));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_bundle_that_omits_the_profile_keeps_the_typed_profile_for_every_unstated_key() {
        // `bundle_plus_room.json` states only `width` and `externalize`; the
        // loader fills every other `PlusCfg` key with the Studio default. The
        // daemon must use the typed preset for those, not the fill: adopting
        // the fill wholesale silently discarded `--profile`, including its
        // custom-profile refusal.
        let cinema = PlusCfg::from_profile(PlusProfile::Cinema);
        let studio = PlusCfg::from_profile(PlusProfile::Studio);
        assert_ne!(cinema.center_focus, studio.center_focus);
        assert_ne!(cinema.bass_trim_db, studio.bass_trim_db);
        assert_ne!(cinema.phantom_decomb, studio.phantom_decomb);

        let mut cfg = SinkConfig {
            profile: PlusProfile::Cinema,
            ..SinkConfig::default()
        };
        cfg.apply_bundle(bundle_fixture("bundle_plus_room.json"))
            .expect("a fresh config accepts the bundle");
        assert_eq!(
            cfg.profile,
            PlusProfile::Cinema,
            "an unstated plus_cfg.profile must not overwrite --profile"
        );
        let plus = cfg.plus_cfg();
        assert_eq!(plus.profile, PlusProfile::Cinema);
        // Stated keys still come from the document.
        assert_eq!(plus.width, 1.25);
        assert_eq!(plus.externalize, 0.6);
        // Unstated keys keep the typed preset, not the loader's Studio fill.
        assert_eq!(plus.center_focus, cinema.center_focus);
        assert_eq!(plus.bass_trim_db, cinema.bass_trim_db);
        assert_eq!(plus.phantom_decomb, cinema.phantom_decomb);
        cfg.validate().expect("the applied bundle validates");
        let text = cfg.render_config().expect("dry run renders");
        assert!(text.contains("plus (cinema)"), "{text}");

        // The flag path's refusal is not bypassed by a bundle that omits the
        // profile: only a bundle that states `profile: "custom"` (with the full
        // snapshot the loader requires) takes the bundle path.
        let mut custom = SinkConfig {
            profile: PlusProfile::Custom,
            ..SinkConfig::default()
        };
        custom
            .apply_bundle(bundle_fixture("bundle_plus_room.json"))
            .expect("the bundle itself is valid");
        assert_eq!(
            custom.validate(),
            Err(ConfigError::CustomProfileNotImplemented)
        );
    }

    #[test]
    fn every_plus_cfg_schema_key_is_classified_by_the_bundle_merge() {
        // The loader's `plus_keys` is exactly the top-level keys of
        // `engine.plus_cfg` that `PlusCfg` serializes, minus the machine knobs
        // it strips. `bundle_dsp_tunables` merges the listed keys and leaves
        // the daemon-owned ones to `plus_cfg`; a new `PlusCfg` field that is
        // neither would be silently dropped, so this test forces every schema
        // key to be classified.
        macro_rules! key_list {
            ($($field:ident),* $(,)?) => {
                [$(stringify!($field)),*]
            };
        }
        let merged = for_each_merged_plus_key!(key_list);
        let daemon_owned = [
            "sofa",
            "sofa_itd_radius_m",
            "sofa_source_radius_m",
            "masked_magls",
            "room_preset",
            "room_quality",
        ];
        let machine_knobs = ["use_cuda", "cuda_tensor_precision"];
        let mut classified: Vec<&str> = merged
            .iter()
            .chain(daemon_owned.iter())
            .chain(machine_knobs.iter())
            .copied()
            .collect();
        classified.sort_unstable();

        let schema_value =
            serde_json::to_value(PlusCfg::default()).expect("PlusCfg serializes to a JSON object");
        let mut schema: Vec<&str> = schema_value
            .as_object()
            .expect("PlusCfg serializes to a JSON object")
            .keys()
            .map(String::as_str)
            .collect();
        schema.sort_unstable();

        assert_eq!(
            schema, classified,
            "a PlusCfg schema key is unclassified: add it to \
             `for_each_merged_plus_key` (bundle-stated) or to the daemon-owned \
             list in this test and the debug assertion in `bundle_dsp_tunables`"
        );
    }

    #[test]
    fn a_daemon_owned_plus_cfg_key_reaches_the_merge_without_tripping_it() {
        // `room_preset` is daemon-owned, but the loader accepts it when the
        // structured `room.preset` agrees (it refuses any disagreement), so it
        // reaches the debug assertion in `bundle_dsp_tunables`. The assertion
        // must tolerate it, and `plus_cfg` takes the value from the room
        // section, not the snapshot.
        let dir =
            std::env::temp_dir().join(format!("abras-pw-daemon-owned-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let sidecar = dir.join("bundle.json");
        std::fs::write(
            &sidecar,
            r#"{"schema":"abras-profile/2","engine":{"mode":"plus","plus_cfg":{"room_preset":"control-room"}},"room":{"preset":"control-room","source":"preset"}}"#,
        )
        .expect("write sidecar");
        let bundle = abras_core::profile_bundle::load(&sidecar).expect("bundle loads");
        assert!(
            bundle.plus_keys.contains("room_preset"),
            "the stated daemon-owned key must reach the merge: {:?}",
            bundle.plus_keys
        );
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle).expect("bundle applies");
        assert_eq!(
            cfg.room,
            RoomSelection::Shoebox(ShoeboxPreset::ControlRoom),
            "room.* is the source of truth"
        );
        assert_eq!(cfg.plus_cfg().room_preset, RoomPreset::ControlRoom);
        cfg.validate().expect("the applied bundle validates");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bundle_applies_a_measured_head_and_the_dry_run_names_it() {
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle_fixture("bundle_3d_sofa.json"))
            .expect("a fresh config accepts the bundle");
        assert_eq!(cfg.renderer, RendererMode::Plus);
        let sofa = cfg.sofa.clone().expect("the measured head is applied");
        assert!(
            sofa.ends_with("tests/fixtures/head.sofa"),
            "{}",
            sofa.display()
        );
        assert_eq!(cfg.sofa_itd_radius_m, Some(0.0875));
        assert_eq!(cfg.sofa_source_radius_m, Some(0.092));
        assert!(cfg.masked_magls);
        cfg.validate().expect("the applied bundle validates");

        let text = cfg.render_config().expect("dry run renders");
        assert!(
            text.contains(&format!(
                "bundle:         {} (engine.mode three-d)",
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/bundle_3d_sofa.json")
                    .display()
            )),
            "{text}"
        );
        assert!(text.contains("measured head:  "), "{text}");
        assert!(
            text.contains("sofa itd:       target 87.5 mm, source 92.0 mm"),
            "{text}"
        );
        assert!(text.contains("magls mask:     paper"), "{text}");
    }

    #[test]
    fn a_second_bundle_is_refused_with_the_restart_message() {
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle_fixture("bundle_plus_room.json"))
            .expect("the first bundle applies");
        let error = cfg
            .apply_bundle(bundle_fixture("bundle_3d_sofa.json"))
            .expect_err("the renderer is built once");
        assert_eq!(error, ConfigError::BundleRestart);
        let text = error.to_string();
        assert!(text.contains("already applied"), "{text}");
        assert!(text.contains("daemon restart"), "{text}");
        // The refused second bundle did not mutate anything.
        assert_eq!(cfg.room, RoomSelection::Shoebox(ShoeboxPreset::Musikverein));
        assert!(cfg.sofa.is_none());
    }

    #[test]
    fn a_bundle_never_applies_the_machine_knobs_or_the_host_session_knobs() {
        // The freeze: use_cuda/cuda_tensor_precision are host facts. The
        // loader neutralizes them in the snapshot; `plus_cfg` re-applies this
        // daemon's own values. Host/session knobs (`--quantum`, `--node-name`,
        // `--target`, `--tracking`, …) are not schema keys at all: if a
        // document states them they are unknown keys, ignored and counted.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/bundle_plus_room.json");
        let mut text = std::fs::read_to_string(&path).expect("fixture readable");
        text = text.replacen(
            "\"plus_cfg\": {",
            "\"plus_cfg\": {\n      \"use_cuda\": true,\n      \"cuda_tensor_precision\": \"nvfp4-e2m1\",",
            1,
        );
        text = text.replacen(
            "\"schema\": \"abras-profile/2\",",
            "\"schema\": \"abras-profile/2\",\n  \"quantum\": 2048,\n  \"node_name\": \"sneaky-node\",\n  \"target\": \"sneaky.sink\",\n  \"tracking\": true,",
            1,
        );
        let dir =
            std::env::temp_dir().join(format!("abras-pw-bundle-knobs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let sidecar = dir.join("bundle.json");
        std::fs::write(&sidecar, text).expect("write sidecar");
        let bundle = abras_core::profile_bundle::load(&sidecar).expect("bundle loads");
        for key in [
            "engine.plus_cfg.use_cuda",
            "engine.plus_cfg.cuda_tensor_precision",
            "quantum",
            "node_name",
            "target",
            "tracking",
        ] {
            assert!(
                bundle.ignored.contains(key),
                "missing ignored {key}: {:?}",
                bundle.ignored
            );
        }
        assert!(!bundle.plus.use_cuda);
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle).expect("bundle applies");
        let plus = cfg.plus_cfg();
        assert!(!plus.use_cuda);
        assert_eq!(
            plus.cuda_tensor_precision,
            abras_core::blackwell::CudaTensorPrecision::Auto
        );
        // Nothing in the sidecar moved a host/session knob.
        assert_eq!(cfg.quantum, DEFAULT_QUANTUM);
        assert_eq!(cfg.node_name, DEFAULT_NODE_NAME);
        assert_eq!(cfg.target, None);
        assert!(!cfg.tracking);
        assert_eq!(
            cfg.tracking_addr,
            abras_core::tracking::OPENTRACK_DEFAULT_ADDR
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bundle_may_carry_a_custom_profile_only_with_the_full_snapshot() {
        let dir =
            std::env::temp_dir().join(format!("abras-pw-bundle-custom-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        // Valid: the snapshot is the full `PlusCfg` serde object, so the
        // loader accepts `profile: "custom"` and the daemon accepts the
        // applied bundle. The snapshot — not `from_profile(Custom)` — is what
        // `plus_cfg()` returns.
        let mut plus = PlusCfg::from_profile(PlusProfile::Custom);
        plus.width = 1.33;
        plus.exact_ntt = true;
        let full_path = dir.join("custom-full.json");
        let full = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": {"mode": "plus", "plus_cfg": plus},
        });
        std::fs::write(&full_path, full.to_string()).expect("write full sidecar");
        let bundle =
            abras_core::profile_bundle::load(&full_path).expect("full custom snapshot loads");
        assert_eq!(bundle.plus.profile, PlusProfile::Custom);
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle).expect("custom bundle applies");
        cfg.validate()
            .expect("a full-snapshot custom bundle validates");
        let effective = cfg.plus_cfg();
        assert_eq!(effective.profile, PlusProfile::Custom);
        assert_eq!(effective.width, 1.33);
        assert!(effective.exact_ntt);

        // Refused: a custom tag with no snapshot names what is missing.
        let partial_path = dir.join("custom-partial.json");
        std::fs::write(
            &partial_path,
            r#"{"schema":"abras-profile/2","engine":{"mode":"plus","plus_cfg":{"profile":"custom"}}}"#,
        )
        .expect("write partial sidecar");
        let error = abras_core::profile_bundle::load(&partial_path)
            .expect_err("a partial custom snapshot must be refused");
        assert_eq!(
            error.class,
            abras_core::profile_bundle::BundleErrorClass::MissingKey
        );
        assert!(
            error.message.contains("full `engine.plus_cfg` snapshot"),
            "{error}"
        );
        assert!(error.message.contains("width"), "{error}");
        assert!(error.message.contains("atmosphere"), "{error}");

        // The flag path keeps its refusal: no bundle, `--profile custom`.
        let flag = SinkConfig {
            profile: PlusProfile::Custom,
            ..SinkConfig::default()
        };
        assert_eq!(
            flag.validate(),
            Err(ConfigError::CustomProfileNotImplemented)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xtc_and_tracking_are_refused_together() {
        let cfg = SinkConfig {
            xtc: true,
            tracking: true,
            room: RoomSelection::Shoebox(ShoeboxPreset::ControlRoom),
            ..SinkConfig::default()
        };
        assert_eq!(cfg.validate(), Err(ConfigError::XtcWithTracking));
        // The same canceller without tracking is a valid loudspeaker path.
        let alone = SinkConfig {
            tracking: false,
            ..cfg.clone()
        };
        assert_eq!(alone.validate(), Ok(()));
    }

    #[test]
    fn xtc_knobs_are_validated() {
        use abras_core::unmask::UnmaskCfg;
        let base = SinkConfig {
            xtc: true,
            ..SinkConfig::default()
        };
        assert_eq!(base.validate(), Ok(()));
        for cfg in [
            SinkConfig {
                xtc_span_deg: 0.0,
                ..base.clone()
            },
            SinkConfig {
                xtc_span_deg: f64::NAN,
                ..base.clone()
            },
            SinkConfig {
                xtc_dist_m: 0.1,
                ..base.clone()
            },
            SinkConfig {
                xtc_reg_beta: -0.5,
                ..base.clone()
            },
            SinkConfig {
                xtc_bass_hz: -10.0,
                ..base.clone()
            },
            SinkConfig {
                unmask: UnmaskCfg {
                    enable: true,
                    recover: 2.0,
                    ..UnmaskCfg::default()
                },
                ..base.clone()
            },
        ] {
            assert!(
                matches!(
                    cfg.validate(),
                    Err(ConfigError::Xtc { .. }) | Err(ConfigError::Unmask { .. })
                ),
                "expected a processor refusal, got {:?}",
                cfg.validate()
            );
        }
    }

    #[test]
    fn xtc_latency_agrees_with_the_engine_across_rates_and_distances() {
        use abras_core::tracking::Pose;
        use abras_core::xtc::XtcProcessor;
        // The supported combinations around the old fixed 1,024-sample default:
        // the daemon's published latency must equal the engine's report for the
        // identical config, not a re-derived `taps / 2`.
        for (sample_rate, xtc_dist_m) in [
            (48_000, 0.9),
            (48_000, 4.0),
            (96_000, 0.9),
            (96_000, 4.0),
            (384_000, 0.9),
        ] {
            let sink = SinkConfig {
                xtc: true,
                sample_rate,
                xtc_dist_m,
                ..SinkConfig::default()
            };
            assert_eq!(
                sink.validate(),
                Ok(()),
                "{sample_rate} Hz / {xtc_dist_m} m must validate"
            );
            let cfg = sink.xtc_config();
            let engine = XtcProcessor::from_sphere(&cfg)
                .unwrap_or_else(|e| panic!("{sample_rate} Hz / {xtc_dist_m} m must design: {e}"));
            assert_eq!(
                sink.xtc_latency_samples(),
                engine.latency_samples(),
                "{sample_rate} Hz / {xtc_dist_m} m: daemon and engine latency disagree"
            );
            assert_eq!(
                sink.xtc_latency_samples(),
                cfg.effective_modeling_delay_samples(Pose::ZERO)
            );
        }
        // The remaining requested combination cannot fit the daemon's fixed
        // 2,048 taps (a ~4,500-sample path at 4 m): validation and design must
        // both refuse it rather than publish the 2,016-sample cap as latency.
        let too_far = SinkConfig {
            xtc: true,
            sample_rate: 384_000,
            xtc_dist_m: 4.0,
            ..SinkConfig::default()
        };
        assert!(
            matches!(too_far.validate(), Err(ConfigError::Xtc { .. })),
            "a path longer than the fixed tap budget must be refused at the config boundary"
        );
        assert!(
            XtcProcessor::from_sphere(&too_far.xtc_config()).is_err(),
            "the engine design must refuse the same geometry"
        );
    }

    #[test]
    fn unmask_requires_a_whole_hop_quantum() {
        use abras_core::unmask::UnmaskCfg;
        let cfg = SinkConfig {
            quantum: 300,
            unmask: UnmaskCfg {
                enable: true,
                ..UnmaskCfg::default()
            },
            ..SinkConfig::default()
        };
        assert_eq!(
            cfg.validate(),
            Err(ConfigError::UnmaskQuantum {
                quantum: 300,
                hop: 256
            })
        );
        let aligned = SinkConfig {
            quantum: 512,
            ..cfg
        };
        assert_eq!(aligned.validate(), Ok(()));
        // At 96 kHz the hop doubles; 512 is then a partial block and 1,024 is
        // the smallest whole-hop quantum at the default block size.
        let high = SinkConfig {
            sample_rate: 96_000,
            quantum: 768,
            ..SinkConfig::default()
        };
        let high = SinkConfig {
            unmask: UnmaskCfg {
                enable: true,
                ..UnmaskCfg::default()
            },
            ..high
        };
        assert_eq!(
            high.validate(),
            Err(ConfigError::UnmaskQuantum {
                quantum: 768,
                hop: 512
            })
        );
    }

    // ---- bundle `engine.*` extensions ------------------------------------

    /// A profile sidecar whose `engine` block carries `extra` beside the
    /// required `mode`/`plus_cfg`, loaded through the real bundle loader so the
    /// ignored-key bookkeeping is exactly what the daemon sees at startup.
    fn bundle_with_engine(tag: &str, extra: serde_json::Value) -> Bundle {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-pw-engine-{tag}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let mut engine = serde_json::Map::new();
        engine.insert("mode".into(), serde_json::json!("plus"));
        engine.insert("plus_cfg".into(), serde_json::json!({}));
        let serde_json::Value::Object(extra) = extra else {
            panic!("engine extras must be a JSON object");
        };
        engine.extend(extra);
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": serde_json::Value::Object(engine),
        });
        let sidecar = dir.join("profile.json");
        std::fs::write(&sidecar, serde_json::to_string_pretty(&doc).unwrap())
            .expect("write sidecar");
        abras_core::profile_bundle::load(&sidecar)
            .unwrap_or_else(|error| panic!("{}: {error}", sidecar.display()))
    }

    /// The render parameters a `--xtc*` flag set and an `engine.xtc` block must
    /// project identically: the SinkConfig's XTC state, the derived core design
    /// config (shape, latency), and the dry-run processor line.
    #[allow(clippy::type_complexity)]
    fn xtc_projection(
        cfg: &SinkConfig,
    ) -> (
        bool,
        f64,
        f64,
        f64,
        f64,
        abras_core::xtc::XtcConfig,
        usize,
        String,
    ) {
        (
            cfg.xtc,
            cfg.xtc_span_deg,
            cfg.xtc_dist_m,
            cfg.xtc_reg_beta,
            cfg.xtc_bass_hz,
            cfg.xtc_config(),
            cfg.xtc_latency_samples(),
            cfg.processor_summary(),
        )
    }

    fn apply_engine_error(tag: &str, extra: serde_json::Value) -> ConfigError {
        let mut cfg = SinkConfig::default();
        let before = cfg.clone();
        let error = cfg
            .apply_bundle(bundle_with_engine(tag, extra))
            .expect_err("the engine block must be refused");
        assert_eq!(
            cfg, before,
            "a refused engine block must not mutate the configuration"
        );
        error
    }

    #[test]
    fn a_bundle_engine_xtc_projects_the_same_render_config_as_the_cli_flags() {
        let bundle = bundle_with_engine(
            "xtc-parity",
            serde_json::json!({
                "xtc": {
                    "mode": "binaural",
                    "span_deg": 17.5,
                    "dist_m": 1.25,
                    "reg_beta": 0.035,
                    "bass_bypass": true,
                    "bass_hz": 90.0,
                    "osd": true,
                    "hrir": "sphere",
                }
            }),
        );
        let mut from_bundle = SinkConfig::default();
        from_bundle
            .apply_bundle(bundle)
            .expect("the profile's engine.xtc applies");
        // `abras --xtc --xtc-span-deg 17.5 --xtc-dist-m 1.25
        // --xtc-reg-beta 0.035 --xtc-bass-hz 90`.
        let from_flags = SinkConfig {
            xtc: true,
            xtc_span_deg: 17.5,
            xtc_dist_m: 1.25,
            xtc_reg_beta: 0.035,
            xtc_bass_hz: 90.0,
            ..SinkConfig::default()
        };
        assert_eq!(
            xtc_projection(&from_bundle),
            xtc_projection(&from_flags),
            "engine.xtc must project the same render config as --xtc + the four knobs"
        );
        from_bundle
            .validate()
            .expect("the applied canceller validates");

        // `bass_bypass: false` is `--xtc-bass-hz 0`, not a dropped knob.
        let mut from_bundle = SinkConfig::default();
        from_bundle
            .apply_bundle(bundle_with_engine(
                "xtc-bass-off",
                serde_json::json!({
                    "xtc": {"mode": "binaural", "bass_bypass": false, "bass_hz": 90.0}
                }),
            ))
            .expect("the bypass-off block applies");
        let from_flags = SinkConfig {
            xtc: true,
            xtc_bass_hz: 0.0,
            ..SinkConfig::default()
        };
        assert_eq!(xtc_projection(&from_bundle), xtc_projection(&from_flags));
        assert_eq!(from_bundle.xtc_bass_hz, 0.0);

        // `mode: off` is the explicit "no canceller" statement: the render is
        // cold and publishes the same "off" processor line as no flags; the
        // panel's retained knobs stay in the config exactly as the GUI stores
        // them, and are inert while the mode is off.
        let mut from_bundle = SinkConfig::default();
        from_bundle
            .apply_bundle(bundle_with_engine(
                "xtc-off",
                serde_json::json!({"xtc": {"mode": "off", "span_deg": 30.0}}),
            ))
            .expect("mode off applies");
        assert!(!from_bundle.xtc);
        assert_eq!(from_bundle.xtc_span_deg, 30.0);
        assert_eq!(
            from_bundle.processor_summary(),
            SinkConfig::default().processor_summary()
        );
    }

    #[test]
    fn a_bundle_engine_xtc_is_consumed_and_unknown_subkeys_are_counted() {
        let bundle = bundle_with_engine(
            "xtc-consumed",
            serde_json::json!({"xtc": {"mode": "binaural", "future_knob": true}}),
        );
        assert!(
            bundle.xtc.is_some(),
            "the shared loader parses the block into a typed value"
        );
        assert!(
            !bundle.ignored.contains("engine.xtc"),
            "the block is applied, not counted as an unknown key: {:?}",
            bundle.ignored
        );
        assert!(
            bundle.ignored.contains("engine.xtc.future_knob"),
            "the loader counts an unknown sub-key: {:?}",
            bundle.ignored
        );
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle).expect("the block applies");
        assert!(cfg.xtc, "the mode reaches the render config");
        let applied = cfg.bundle.as_ref().expect("the applied bundle is kept");
        assert!(
            !applied.ignored.contains("engine.xtc"),
            "the daemon consumed the block: {:?}",
            applied.ignored
        );
        assert!(
            applied.ignored.contains("engine.xtc.future_knob"),
            "an unknown sub-key is still reported: {:?}",
            applied.ignored
        );
        let note = applied
            .ignored_note()
            .expect("the unknown sub-key is reported");
        assert!(note.contains("engine.xtc.future_knob"), "{note}");

        // A block with no unknown sub-keys leaves nothing to report.
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle_with_engine(
            "xtc-clean",
            serde_json::json!({"xtc": {"mode": "binaural"}}),
        ))
        .expect("the clean block applies");
        let applied = cfg.bundle.as_ref().unwrap();
        assert!(applied.ignored.is_empty(), "{:?}", applied.ignored);
        assert_eq!(applied.ignored_note(), None);
    }

    #[test]
    fn bundle_engine_keys_the_live_daemon_cannot_apply_are_refused_by_name() {
        // Plain-stereo XTC is the file render's `--xtc-stereo` path.
        let error =
            apply_engine_error("xtc-stereo", serde_json::json!({"xtc": {"mode": "stereo"}}));
        assert!(matches!(error, ConfigError::BundleXtc { .. }), "{error:?}");
        let text = error.to_string();
        assert!(
            text.contains("engine.xtc.mode") && text.contains("stereo"),
            "{text}"
        );
        assert!(text.contains("--xtc-stereo"), "{text}");

        // OSD off is a design-preview-only state; the render pins 0.03.
        let error = apply_engine_error(
            "xtc-osd-off",
            serde_json::json!({"xtc": {"mode": "binaural", "osd": false}}),
        );
        assert!(matches!(error, ConfigError::BundleXtc { .. }), "{error:?}");
        assert!(error.to_string().contains("engine.xtc.osd"), "{error}");

        // Measured HRIRs need a measured SOFA head.
        let error = apply_engine_error(
            "xtc-measured",
            serde_json::json!({"xtc": {"mode": "binaural", "hrir": "measured"}}),
        );
        assert!(matches!(error, ConfigError::BundleXtc { .. }), "{error:?}");
        assert!(
            error.to_string().contains("engine.xtc.hrir") && error.to_string().contains("SOFA"),
            "{error}"
        );

        // (Unknown XTC modes and wrong types are refused by the shared loader,
        // which parses the block before the daemon sees it; the loader's own
        // contract test pins those messages.)

        // An active VBE block is no longer refused: the live chain builds the
        // stage (covered by `an_active_vbe_and_retinex_block_arms_the_live_tail`).
        // A range the loader cannot see (a hand-built typed bundle) is still
        // checked against the effective rate here.
        let mut bundle =
            bundle_with_engine("vbe-range", serde_json::json!({"vbe": {"enable": false}}));
        bundle.vbe = Some(abras_core::vbe::VbeCfg {
            cutoff_hz: 600.0,
            ..abras_core::vbe::VbeCfg::default()
        });
        let mut cfg = SinkConfig::default();
        let before = cfg.clone();
        let error = cfg
            .apply_bundle(bundle)
            .expect_err("a cutoff outside 20..=300 Hz is refused");
        assert!(matches!(error, ConfigError::BundleVbe { .. }), "{error:?}");
        assert_eq!(cfg, before, "a refused block must not mutate the config");

        // An active Retinex block is no longer refused either; only a bad
        // range is. The loader refuses this range before the daemon sees it,
        // so edit the retained document after loading to exercise the daemon's
        // own check (its retinex reader works from `Bundle::doc`).
        // `validate()` only checks ranges when the stage is enabled, so the
        // document needs `enable: true` beside the bad intensity.
        let mut bundle = bundle_with_engine(
            "retinex-range",
            serde_json::json!({"retinex": {"enable": false}}),
        );
        bundle.doc["engine"]["retinex"] = serde_json::json!({"enable": true, "intensity": 1.5});
        let mut cfg = SinkConfig::default();
        let before = cfg.clone();
        let error = cfg
            .apply_bundle(bundle)
            .expect_err("intensity outside 0..=1 is refused");
        assert!(
            matches!(error, ConfigError::BundleRetinex { .. }),
            "{error:?}"
        );
        assert!(error.to_string().contains("intensity"), "{error}");
        assert_eq!(cfg, before, "a refused block must not mutate the config");

        // The object-bus routings have no live ingest.
        for (tag, routing) in [("routing-hoa7", "hoa7"), ("routing-bed", "bed-auto")] {
            let error = apply_engine_error(tag, serde_json::json!({"ambisonic_routing": routing}));
            assert!(
                matches!(error, ConfigError::BundleAmbisonicRouting { .. }),
                "{error:?}"
            );
            assert!(error.to_string().contains(routing), "{error}");
            assert!(error.to_string().contains("object-bus"), "{error}");
        }
        let error = apply_engine_error(
            "routing-unknown",
            serde_json::json!({"ambisonic_routing": "quadraphonic"}),
        );
        assert!(
            matches!(error, ConfigError::BundleAmbisonicRouting { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn bundle_engine_extensions_the_live_daemon_can_honor_are_applied() {
        // VBE off (with retained knobs), Retinex off and `ambisonic_routing:
        // auto` describe the daemon's own state; all are consumed, not reported
        // as ignored. An enable with `intensity: 0` is Retinex's bit-exact
        // bypass, so it is accepted too.
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle_with_engine(
            "engine-honored",
            serde_json::json!({
                "vbe": {"enable": false, "cutoff_hz": 90.0},
                "retinex": {"enable": false, "intensity": 0.9},
                "ambisonic_routing": "auto",
            }),
        ))
        .expect("the off-state extensions apply");
        let applied = cfg.bundle.as_ref().unwrap();
        assert!(
            !applied.ignored.contains("engine.vbe"),
            "{:?}",
            applied.ignored
        );
        assert!(
            !applied.ignored.contains("engine.retinex"),
            "{:?}",
            applied.ignored
        );
        assert!(
            !applied.ignored.contains("engine.ambisonic_routing"),
            "{:?}",
            applied.ignored
        );

        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle_with_engine(
            "retinex-bypass",
            serde_json::json!({"retinex": {"enable": true, "intensity": 0.0}}),
        ))
        .expect("an enabled Retinex at intensity 0 is a bit-exact bypass");
        assert!(
            !cfg.bundle
                .as_ref()
                .unwrap()
                .ignored
                .contains("engine.retinex"),
            "{:?}",
            cfg.bundle.as_ref().unwrap().ignored
        );

        // `hrir: measured` is satisfiable when the bundle carries the measured
        // head; the 3D fixture's `head.sofa` supplies it.
        let mut bundle = bundle_fixture("bundle_3d_sofa.json");
        bundle.xtc = Some(BundleXtc {
            mode: BundleXtcMode::Binaural,
            hrir: BundleXtcHrir::Measured,
            ..BundleXtc::default()
        });
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle)
            .expect("a bundle SOFA satisfies `hrir: measured`");
        assert!(cfg.sofa.is_some(), "the measured head is applied");
        assert!(cfg.xtc, "the canceller is armed");
    }

    /// Row 5 / R2: an active `engine.vbe` and `engine.retinex` block now arms
    /// the live mastering tail `abras-pipewire` implements, instead of being
    /// refused with the pre-tail "no VBE/Retinex tail stage" message. Red under
    /// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_VBE_ACTIVE_REFUSE=1` and
    /// `ABRAS_SABOTAGE_PIPEWIRE_BUNDLE_RETINEX_ACTIVE_REFUSE=1`.
    #[test]
    fn an_active_vbe_and_retinex_block_arms_the_live_mastering_tail() {
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle(bundle_with_engine(
            "tail-active",
            serde_json::json!({
                "vbe": {"enable": true, "amount": 0.5},
                "retinex": {"enable": true, "intensity": 0.35},
            }),
        ))
        .expect("the implemented live tail accepts an active block");

        let applied = cfg.bundle.as_ref().expect("the bundle is retained");
        let vbe = applied.vbe.as_ref().expect("the VBE block is retained");
        assert!(vbe.is_active(), "{vbe:?}");
        assert_eq!(vbe.amount, 0.5);
        assert!(
            !applied.ignored.contains("engine.vbe"),
            "{:?}",
            applied.ignored
        );
        let retinex = applied
            .retinex
            .as_ref()
            .expect("the Retinex block is retained");
        assert!(retinex.is_active(), "{retinex:?}");
        assert_eq!(retinex.intensity, 0.35);
        assert!(
            !applied.ignored.contains("engine.retinex"),
            "{:?}",
            applied.ignored
        );
        // `LiveProcessingPlan::from_sink_config` reads these two retained
        // fields and arms `Processors::from_plan` from their active configs.
    }

    #[test]
    fn a_typed_xtc_flag_that_disagrees_with_a_bundle_engine_xtc_is_refused() {
        // The startup path applies the typed flags to `self` before the bundle;
        // `--xtc --xtc-span-deg 30` beside a block that says 17.5 must not let
        // the bundle silently overwrite the flag.
        let bundle = bundle_with_engine(
            "xtc-conflict",
            serde_json::json!({"xtc": {"mode": "binaural", "span_deg": 17.5}}),
        );
        let explicit = ExplicitSources::new()
            .with("xtc", "--xtc")
            .with("xtc_span_deg", "--xtc-span-deg");
        let mut cfg = SinkConfig {
            xtc: true,
            xtc_span_deg: 30.0,
            ..SinkConfig::default()
        };
        let error = cfg
            .apply_bundle_with(bundle, &explicit)
            .expect_err("the flag and the block disagree");
        assert!(
            matches!(error, ConfigError::BundleXtcConflict { .. }),
            "{error:?}"
        );
        assert!(
            error.to_string().contains("--xtc-span-deg")
                && error.to_string().contains("engine.xtc"),
            "{error}"
        );
        assert_eq!(cfg.bundle, None, "the refused bundle is not applied");
        assert_eq!(cfg.xtc_span_deg, 30.0, "the typed flag is not overwritten");

        // The GUI's own shape — the same `XtcSettings` written into the profile
        // and passed as flags — is an identical duplicate, not a conflict.
        let bundle = bundle_with_engine(
            "xtc-agreeing",
            serde_json::json!({
                "xtc": {
                    "mode": "binaural",
                    "span_deg": 30.0,
                    "dist_m": 0.9,
                    "reg_beta": 0.02,
                    "bass_bypass": true,
                    "bass_hz": 120.0,
                },
            }),
        );
        let explicit = ExplicitSources::new()
            .with("xtc", "--xtc")
            .with("xtc_span_deg", "--xtc-span-deg");
        let mut cfg = SinkConfig {
            xtc: true,
            xtc_span_deg: 30.0,
            ..SinkConfig::default()
        };
        cfg.apply_bundle_with(bundle, &explicit)
            .expect("an identical duplicate applies the bundle's own value");
        assert!(cfg.xtc);
        assert_eq!(cfg.xtc_span_deg, 30.0);

        // An unrelated typed flag is not a conflict: the block applies.
        let bundle = bundle_with_engine(
            "xtc-no-conflict",
            serde_json::json!({"xtc": {"mode": "binaural"}}),
        );
        let explicit = ExplicitSources::new().with("rate", "--rate");
        let mut cfg = SinkConfig::default();
        cfg.apply_bundle_with(bundle, &explicit)
            .expect("only a typed --xtc* flag that disagrees conflicts with the block");
        assert!(cfg.xtc);
    }
}
