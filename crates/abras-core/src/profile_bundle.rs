//! `abras-profile/2` bundle loader — the frozen sidecar schema.
//!
//! The single source of truth is the schema defined in this module: [`SCHEMA`]
//! and [`Bundle`]. The `abras` CLI (its `profile::load` in
//! `abras-cli/src/main.rs` delegates here) and the `abras-pipewire` daemon share
//! this contract. It is deliberately a pure library: no printing, no `Cli`.
//!
//! ## Contract
//!
//! * **All-or-nothing**: [`load`] validates into a [`Bundle`]; any refusal
//!   returns a [`BundleError`] and nothing is applied.
//! * **Unknown keys**: ignored, counted in [`Bundle::ignored`], reported in one
//!   note ([`Bundle::ignored_note`]). **Unknown values** in known keys are
//!   refused.
//! * **Assets**: `head.sofa`, `head.head_mesh`, `room.json` and
//!   `bake.assets.brir` are read and their sha256 verified
//!   ([`crate::pipeline::file_sha256`]); the digest text must be 64 lowercase
//!   hex digits. Every failure names path, expected and actual.
//! * **Paths**: relative asset paths resolve against the sidecar's own
//!   directory; absolute paths are taken as-is.
//! * **Conflicts**: a value stated by both the bundle and an explicitly typed
//!   flag is a hard error naming both sources. The caller states which flags it
//!   saw in [`ExplicitSources`] (clap ids and exact flag spellings), because
//!   only the front end knows what the user typed.
//! * **Personalization**: `head.*` / `room.*` are the source of truth. A
//!   non-neutral `plus_cfg` personalization value must agree exactly after unit
//!   normalization (radii: `mm / 1000.0` metres).
//! * **Mode matrix**: `plus` allows rooms and refuses a measured head;
//!   `three-d` needs exactly one loadable head and allows rooms. A non-preview
//!   quality with no room is refused.
//! * **Machine knobs**: `use_cuda` / `cuda_tensor_precision` are host facts,
//!   never applied from a loaded bundle (they are counted as ignored and stay
//!   in [`Bundle::doc`] for a later save).
//! * **Ranges**: `engine.plus_cfg` is range-checked with
//!   [`crate::plus::PlusCfg::validate`] here, because the daemon applies
//!   `Bundle::plus` without a second validation pass.
//!
//! ## Sabotage
//!
//! Seventeen sabotage switches (read once per process, consumed by the integration
//! contract tests) restore the bugs the contract tests must catch. Only the
//! exact value `1` (or `true`) enables a switch; `0`, empty, or any other
//! value disables it. Each reds a specific test:
//!
//! * `ABRAS_SABOTAGE_PROFILE_HASH_SKIP` — skip the asset digest comparison
//!   (`asset_digests_are_required_and_checked`).
//! * `ABRAS_SABOTAGE_BUNDLE_BRIR_UNVERIFIED` — skip the `bake.assets.brir`
//!   digest comparison
//!   (`bake_assets_brir_is_verified_and_no_longer_ignored`).
//! * `ABRAS_SABOTAGE_PROFILE_ENGINE_IGNORE` — force `engine.mode` to `three-d`
//!   (`plus_bundle_applies_room_preset_and_snapshot`).
//! * `ABRAS_SABOTAGE_PROFILE_CONFLICT_ALLOW` — restore silent flags-win
//!   (`explicit_flag_conflicts_are_refused_naming_both_sources`).
//! * `ABRAS_SABOTAGE_PROFILE_CUSTOM_SNAPSHOT_ALLOW` — accept a partial
//!   `profile: "custom"` snapshot
//!   (`custom_profile_requires_the_full_snapshot_and_names_what_is_missing`).
//! * `ABRAS_SABOTAGE_PROFILE_PRESENCE_SKIP` — read an absent `engine.mode` /
//!   `engine.plus_cfg` as present (`missing_engine_mode_is_refused`,
//!   `missing_engine_plus_cfg_is_refused`).
//! * `ABRAS_SABOTAGE_PROFILE_RADIUS_SKIP` — skip the 30..=150 mm ITD guard
//!   (`sidecar_itd_radius_outside_30_to_150_is_refused`).
//! * `ABRAS_SABOTAGE_PROFILE_VERSION_SILENT` — drop the `build.abras_version`
//!   mismatch warning (`version_mismatch_is_a_warning_not_a_refusal`).
//! * `ABRAS_SABOTAGE_PROFILE_3D_ROOM_REFUSE` — refuse a room in a `3d` bundle
//!   (`three_d_room_bundle_loads`).
//! * `ABRAS_SABOTAGE_PROFILE_HEAD_SOURCE_ALLOW` — accept `measurements` /
//!   `synthetic` / `papers` head sources
//!   (`head_sources_must_name_a_loadable_path`).
//! * `ABRAS_SABOTAGE_PROFILE_BAKE_SPEC_RAW` — compare `bake.room_spec` to the
//!   resolved `room.json.path` as raw spellings, restoring the sidecar-relative
//!   refusal (`saved_bundle_with_a_sidecar_relative_room_json_reloads`).
//! * `ABRAS_SABOTAGE_PROFILE_NULL_OPTIONAL_STRICT` — read a JSON `null` in an
//!   optional `head.sofa` field as a wrong type instead of "not stated"
//!   (`null_optional_head_fields_are_not_stated`).
//! * `ABRAS_SABOTAGE_PROFILE_PLUS_RANGE_SKIP` — skip the `PlusCfg::validate`
//!   range pass (`plus_cfg_values_outside_their_ranges_are_refused`).
//! * `ABRAS_SABOTAGE_PROFILE_NESTED_UNKNOWN_SKIP` — stop counting unknown keys
//!   nested inside `engine.plus_cfg.atmosphere`
//!   (`unknown_keys_are_counted_once_and_ignored`).
//! * `ABRAS_SABOTAGE_PROFILE_VERSION_LENIENT` — read a wrong-typed
//!   `build.abras_version` as "not stated" instead of refusing it
//!   (`a_wrong_typed_build_version_is_refused_not_ignored`).
//! * `ABRAS_SABOTAGE_ENGINE_RETINEX_DROP` — project a stated `engine.retinex`
//!   block as the bit-exact bypass
//!   (`engine_extension_states_the_file_render_runs_are_accepted`,
//!   `an_active_engine_retinex_block_renders_like_the_flags`).
//! * `ABRAS_SABOTAGE_PROFILE_AMBISONIC_ROUTING` — project every stated
//!   `engine.ambisonic_routing` route as `auto`
//!   (`a_bundle_ambisonic_routing_projects_all_three_routes`).
//!
//! One further switch, `ABRAS_SABOTAGE_PROFILE_PLUS_MAPPING`, is compiled only
//! under `cfg(test)` (production ships a `false` twin) and reds the unit test
//! `every_required_plus_key_is_mapped_or_explicitly_special`.
//!
//! The CLI and the daemon read the same switches, so both front ends are
//! perturbed identically.

use crate::pipeline::file_sha256;
use crate::plus::{PlusCfg, PlusProfile, RendererMode};
use crate::room::{RoomPreset, RoomQuality, ShoeboxPreset};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The only schema this loader reads.
pub const SCHEMA: &str = "abras-profile/2";
/// The predecessor: refused with the documented migration hint.
pub const SCHEMA_V1: &str = "abras-profile/1";

/// `engine.mode`, the authoritative engine choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineMode {
    /// Plus binaural; rooms allowed, measured head refused.
    Plus,
    /// The Plus renderer with exactly one loadable head; rooms allowed.
    ThreeD,
}

impl EngineMode {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "plus" => Some(Self::Plus),
            // `3d` is the spelling the `abras-profile/2` fixtures and the
            // previous writer used; `three-d` is the canonical token.
            "3d" | "three-d" => Some(Self::ThreeD),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plus => "plus",
            Self::ThreeD => "three-d",
        }
    }

    /// The renderer a mode selects (`three-d` is `Plus` plus a personalized head).
    pub fn renderer(self) -> RendererMode {
        match self {
            Self::Plus | Self::ThreeD => RendererMode::Plus,
        }
    }
}

/// The frozen `head.source` vocabulary. The loadable spellings are kept
/// distinct (`sofa` vs `measured-sofa`) so provenance round-trips; both mean the
/// same measured head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadSource {
    Sofa,
    MeasuredSofa,
    BemMesh,
    ScanBem,
    Measurements,
    Synthetic,
    Papers,
}

impl HeadSource {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "sofa" => Some(Self::Sofa),
            "measured-sofa" => Some(Self::MeasuredSofa),
            "bem-mesh" => Some(Self::BemMesh),
            "scan-bem" => Some(Self::ScanBem),
            "measurements" => Some(Self::Measurements),
            "synthetic" => Some(Self::Synthetic),
            "papers" => Some(Self::Papers),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sofa => "sofa",
            Self::MeasuredSofa => "measured-sofa",
            Self::BemMesh => "bem-mesh",
            Self::ScanBem => "scan-bem",
            Self::Measurements => "measurements",
            Self::Synthetic => "synthetic",
            Self::Papers => "papers",
        }
    }

    /// Whether this source names a measured SOFA head.
    pub fn is_sofa(self) -> bool {
        matches!(self, Self::Sofa | Self::MeasuredSofa)
    }

    /// Whether this source names a BEM/scan mesh head.
    pub fn is_mesh(self) -> bool {
        matches!(self, Self::BemMesh | Self::ScanBem)
    }
}

/// `room.source`: what the room selection actually is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoomOrigin {
    Preset,
    Json,
    Anechoic,
}

impl RoomOrigin {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "preset" => Some(Self::Preset),
            "json" => Some(Self::Json),
            "anechoic" => Some(Self::Anechoic),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preset => "preset",
            Self::Json => "json",
            Self::Anechoic => "anechoic",
        }
    }
}

/// One `{path, sha256}` asset, verified and resolved against the sidecar dir.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetRef {
    /// Resolved path (absolute, or the sidecar dir joined with the relative
    /// path the document stated).
    pub path: PathBuf,
    /// The lowercase hex digest exactly as stated (verified against the file).
    pub sha256: String,
}

/// The measured-head section `head.sofa`.
#[derive(Debug, Clone, PartialEq)]
pub struct SofaHead {
    pub asset: AssetRef,
    /// ITD target radius in millimetres (30..=150).
    pub itd_radius_mm: Option<f64>,
    /// Explicit source head radius in millimetres (30..=150).
    pub source_radius_mm: Option<f64>,
    /// Masked MagLS. `None` = the document did not state it.
    pub masked_magls: Option<bool>,
}

/// The `head` section: source vocabulary plus at most one loadable head.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadSpec {
    pub source: Option<HeadSource>,
    pub sofa: Option<SofaHead>,
    pub mesh: Option<AssetRef>,
}

/// The `room` section.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomSpec {
    /// Shoebox preset; `None` covers both "anechoic stated" and "not stated".
    pub preset: Option<ShoeboxPreset>,
    pub json: Option<AssetRef>,
    pub quality: Option<RoomQuality>,
    pub source: Option<RoomOrigin>,
    /// Provenance only (dims, V, T, EDT/G/C80, …): never read by the render.
    pub metadata: Option<Value>,
}

impl RoomSpec {
    /// Whether the document selects real room geometry.
    pub fn selects_room(&self) -> bool {
        self.preset.is_some() || self.json.is_some()
    }
}

/// `engine.xtc`'s mode vocabulary: `off` disarms the canceller, `binaural`
/// is the `--xtc` path, and `stereo` is the plain-stereo `--xtc-stereo` path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BundleXtcMode {
    Off,
    Binaural,
    Stereo,
}

impl BundleXtcMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "off" | "none" => Some(Self::Off),
            "binaural" | "xtc" => Some(Self::Binaural),
            "stereo" | "xtc-stereo" | "xtc_stereo" => Some(Self::Stereo),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Binaural => "binaural",
            Self::Stereo => "stereo",
        }
    }
}

/// `engine.xtc.hrir`: where the canceller's speaker filters come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BundleXtcHrir {
    Sphere,
    Measured,
}

impl BundleXtcHrir {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "sphere" | "model" => Some(Self::Sphere),
            "measured" | "sofa" => Some(Self::Measured),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sphere => "sphere",
            Self::Measured => "measured",
        }
    }
}

/// The validated `engine.xtc` block, with the GUI's `XtcSettings` defaults
/// (`settings.rs`). The loader only proves the shape and the ranges; whether
/// a consumer can run the stated mode is that consumer's contract (the live
/// daemon has no plain-stereo path, the file render does).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BundleXtc {
    pub mode: BundleXtcMode,
    /// Speaker half-span, degrees (`1..=60`).
    pub span_deg: f64,
    /// Speaker distance, metres (`0.2..=4.0`).
    pub dist_m: f64,
    /// Tikhonov regularization (`0..=10`).
    pub reg_beta: f64,
    /// Run the LR4 bass bypass at all; off sends `bass_hz = 0`.
    pub bass_bypass: bool,
    /// Bass-bypass corner, Hz (`0..=24_000`).
    pub bass_hz: f64,
    /// Optimal spectral division in the design preview (`sigma_floor`).
    pub osd: bool,
    /// Speaker-filter source.
    pub hrir: BundleXtcHrir,
}

impl BundleXtc {
    /// The bass-bypass corner the render arms: `0.0` when the bypass is off,
    /// exactly the CLI's `--xtc-bass-hz 0` projection (and the daemon's).
    pub fn effective_bass_hz(&self) -> f64 {
        if self.bass_bypass { self.bass_hz } else { 0.0 }
    }
}

impl Default for BundleXtc {
    fn default() -> Self {
        Self {
            mode: BundleXtcMode::Off,
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_bypass: true,
            bass_hz: 120.0,
            osd: true,
            hrir: BundleXtcHrir::Sphere,
        }
    }
}

/// A validated `abras-profile/2` document.
///
/// `head.*` / `room.*` are the authoritative personalization values;
/// [`Bundle::plus`] carries the full DSP snapshot and is only trusted for the
/// non-personalized tunables (the loader has verified the personalization
/// fields are neutral or in exact agreement).
#[derive(Debug, Clone, PartialEq)]
pub struct Bundle {
    /// The sidecar that was loaded (as stated by the caller).
    pub file: PathBuf,
    /// The parsed document, retained verbatim so a later save can carry
    /// `scan`, `room.metadata`, `head.measurements`, unknown keys and the
    /// machine knobs the loader deliberately does not apply.
    pub doc: Value,
    pub mode: EngineMode,
    /// Full `PlusCfg` snapshot. `plus_cfg` keys the render must ignore
    /// (`use_cuda`, `cuda_tensor_precision`) are neutral here; the loaded
    /// values survive only in [`Bundle::doc`].
    pub plus: PlusCfg,
    /// The `plus_cfg` keys the document stated (a subset of the serialized
    /// `PlusCfg` keys; machine knobs excluded). A front end that applies
    /// key-by-key uses this so unstated keys keep its own defaults.
    pub plus_keys: BTreeSet<String>,
    pub sample_rate_hz: Option<u32>,
    /// `engine.layout`; `None` = not stated. The only accepted value is
    /// `stereo`.
    pub layout: Option<String>,
    /// Validated `engine.xtc`; `None` = not stated. The values are the render
    /// parameters every consumer projects onto its own canceller config.
    pub xtc: Option<BundleXtc>,
    /// Validated `engine.vbe`; `None` = not stated. The stage is part of both
    /// mastering tails: `--profile-load` applies it with full `--vbe*` flag
    /// parity, and the live daemon arms it instead of refusing an active
    /// block — `abras-daemon-core`'s `check_bundle_vbe` range-checks the block
    /// at the effective rate, and an active one arms `abras-pipewire`'s live
    /// stage (`LiveProcessingPlan` -> `Processors::from_plan`).
    pub vbe: Option<crate::vbe::VbeCfg>,
    /// Validated `engine.retinex`; `None` = not stated. The file render's
    /// mastering tail and the live daemon's tail both build the stage:
    /// `abras-daemon-core`'s `parse_bundle_retinex` validates the block and an
    /// active one arms the live stage after VBE; `enable` with `intensity: 0`
    /// is the bit-exact bypass both renders share.
    pub retinex: Option<crate::retinex::RetinexCfg>,
    /// `engine.ambisonic_routing` as stated (`auto`, `hoa7`, `bed-auto`, or an
    /// unknown token kept verbatim); `None` = not stated. The file render has
    /// all three routes, the live daemon has no object bus: each consumer
    /// refuses the values it cannot run.
    pub ambisonic_routing: Option<String>,
    pub head: Option<HeadSpec>,
    pub room: Option<RoomSpec>,
    /// The pre-baked room BRIR (`bake.assets.brir`), resolved and digest-
    /// verified like every other bundle asset. `None` = the bundle carries
    /// none, and the renderer synthesizes the room from `room.*` instead.
    pub brir: Option<AssetRef>,
    /// Every key with no effect on the render, dotted from the root.
    pub ignored: BTreeSet<String>,
    /// Non-fatal notes (for example a `build.abras_version` mismatch). The
    /// caller prints these at startup.
    pub warnings: Vec<String>,
}

impl Bundle {
    /// The one `note:` body for the ignored fields, or `None` when every key
    /// was known. Matches the CLI's wording.
    pub fn ignored_note(&self) -> Option<String> {
        if self.ignored.is_empty() {
            return None;
        }
        let list: Vec<&str> = self.ignored.iter().map(String::as_str).collect();
        Some(format!(
            "{}: ignored {} field(s) with no effect on the render: {}",
            self.file.display(),
            list.len(),
            list.join(", ")
        ))
    }

    /// The effective room quality: the stated `room.quality`, else the
    /// personalization copy inside `plus_cfg`, else `preview`.
    pub fn quality(&self) -> RoomQuality {
        self.room
            .as_ref()
            .and_then(|room| room.quality)
            .unwrap_or(self.plus.room_quality)
    }

    /// Validate the `engine.*` extensions the file renderer consumes.
    ///
    /// The loader parses and range-checks every block; this method is the
    /// file-render consumer's contract, mirroring the live daemon's
    /// `check_bundle_*` discipline. Every state the file render can run is
    /// accepted: `engine.xtc`, `engine.vbe` and `engine.retinex` are projected
    /// with full flag parity (`Cli::apply_engine_keys`), including an active
    /// Retinex block, because the file render has the mastering tail a saved
    /// profile must reproduce. `engine.ambisonic_routing` accepts the three
    /// routes the `--ambisonic-routing` flag accepts (`auto`, `hoa7`,
    /// `bed-auto`); the pipeline's own typed combination checks
    /// (`check_ambisonic_routing` and the hoa7/bed refusal sites) stay the
    /// authority on whether a route can run with the rest of the render. The
    /// one value no consumer can run — an unknown routing token — is refused
    /// here with the accepted vocabulary, exactly as the flag's parser does.
    pub fn check_engine_extensions_for_file_render(&self) -> Result<(), BundleError> {
        if let Some(routing) = &self.ambisonic_routing
            && crate::stages::AmbisonicRouting::parse(routing).is_none()
        {
            return Err(BundleError::new(
                BundleErrorClass::UnknownValue,
                format!(
                    "{}: unknown `engine.ambisonic_routing` `{routing}`; expected \
                     `auto`, `hoa7` or `bed-auto`",
                    self.file.display()
                ),
            ));
        }
        Ok(())
    }

    /// The `engine.retinex` block the file render applies, projected exactly as
    /// the `--retinex*` flags project onto `RenderCfg::retinex`: the stated
    /// block (including a stated `enable: false`, which keeps the stage cold)
    /// when the bundle states one, or `None` when it states none.
    ///
    /// `ABRAS_SABOTAGE_ENGINE_RETINEX_DROP` (env-gated, test-only) returns
    /// `None` for a stated block, so the file render silently takes the
    /// bit-exact bypass and both
    /// `engine_extension_states_the_file_render_runs_are_accepted` (the
    /// projection equality) and the CLI parity test
    /// `an_active_engine_retinex_block_renders_like_the_flags` (the render
    /// bytes) red.
    pub fn retinex_for_file_render(&self) -> Option<crate::retinex::RetinexCfg> {
        if sabotage().engine_retinex_drop {
            return None;
        }
        self.retinex
    }

    /// The `engine.ambisonic_routing` route the file render applies, projected
    /// exactly as `--ambisonic-routing` projects onto
    /// `RenderCfg::ambisonic_routing`: the parsed route from the same
    /// three-token vocabulary (`auto`, `hoa7`, `bed-auto`), or `None` when the
    /// bundle states none or an unknown token (the loader's
    /// [`Self::check_engine_extensions_for_file_render`] refuses the latter
    /// first).
    ///
    /// `ABRAS_SABOTAGE_PROFILE_AMBISONIC_ROUTING` (env-gated, test-only)
    /// forces `auto`, so every concrete route projects as the default and the
    /// CLI projection test
    /// (`a_bundle_ambisonic_routing_projects_all_three_routes`) reds.
    pub fn ambisonic_routing_for_file_render(&self) -> Option<crate::stages::AmbisonicRouting> {
        let parsed = crate::stages::AmbisonicRouting::parse(self.ambisonic_routing.as_deref()?)?;
        if sabotage().ambisonic_routing_auto {
            return Some(crate::stages::AmbisonicRouting::Auto);
        }
        Some(parsed)
    }
}

/// Why a `abras-profile/2` document was refused.
///
/// Each variant names the freeze rule that refused the document, so a caller
/// can react per rule instead of parsing messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BundleErrorClass {
    /// The file could not be read.
    Read,
    /// The file is not valid JSON.
    Json,
    /// `schema` is missing, is v1, or names an unknown version.
    Schema,
    /// A required section or key is absent.
    MissingKey,
    /// A known key carries the wrong JSON type.
    WrongType,
    /// A known key carries a value outside its vocabulary or range.
    UnknownValue,
    /// An asset is missing, unhashable, carries a malformed digest, or changed.
    Asset,
    /// A value is stated by both the bundle and an explicitly typed flag.
    Conflict,
    /// The `engine.mode` matrix is violated.
    ModeMatrix,
    /// A `head.source` value is known but has no loadable path in this bundle.
    HeadSource,
    /// `plus_cfg` personalization disagrees with `head.*` / `room.*`.
    Personalization,
    /// A non-preview quality tier with no room selected.
    QualityNeedsRoom,
    /// Room selection is contradictory (preset vs json, `room.source`,
    /// `bake.room_spec`).
    RoomSelection,
    /// A valid value the consumer cannot honor (for example `engine.xtc.mode`
    /// `stereo`, which selects the file render's `--xtc-stereo` path and that
    /// the live daemon refuses by name).
    Unsupported,
}

/// A refusal naming the sidecar and the JSON pointer at fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleError {
    pub class: BundleErrorClass,
    /// Human-readable message; includes the file and pointer where they apply.
    pub message: String,
}

impl BundleError {
    pub fn new(class: BundleErrorClass, message: impl Into<String>) -> Self {
        Self {
            class,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for BundleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BundleError {}

/// The flags the front end saw on the command line, keyed by the conflict id
/// the loader checks.
///
/// The loader knows *which parameters* a bundle may state; only the front end
/// knows whether the user typed the corresponding flag and how that flag is
/// spelled. The map value is the exact spelling to quote in the refusal
/// (`--renderer`, `--profile`, …), so the message always names both sources.
///
/// Conflict ids are the CLI's ids: `mode`, `rate`, `layout`, `plus_profile`,
/// `plus_width`, `plus_focus`, `plus_surround`, `plus_externalize`,
/// `plus_bass_mono`, `plus_bass_trim`, `plus_decomb`, `plus_lfe_gain`,
/// `plus_lfe_lf_trim`, `no_lfe_lpf`, `plus_physics`, `plus_distance`,
/// `plus_head_radius`, `plus_torso_height`, `plus_pinna_shelf`,
/// `ear_canal_mm`, `plus_slepian`, `plus_fdn`, `plus_warped_decorr`,
/// `exact_ntt`, `room_temp_c`, `room_rh`, `co2_ppm`, `room_pressure_kpa`,
/// `sofa`, `head_mesh`, `sofa_itd_radius_mm`, `sofa_source_radius_mm`,
/// `masked_magls`, `room`, `room_json`, `room_quality`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExplicitSources {
    typed: BTreeMap<String, String>,
}

impl ExplicitSources {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `id`'s parameter was typed as `flag` (for example
    /// `set("sofa", "--sofa")`).
    pub fn set(&mut self, id: &str, flag: impl Into<String>) {
        self.typed.insert(id.to_string(), flag.into());
    }

    /// Builder form of [`ExplicitSources::set`].
    pub fn with(mut self, id: &str, flag: impl Into<String>) -> Self {
        self.set(id, flag);
        self
    }

    /// The typed flag spelling for `id`, when the user typed it.
    pub fn flag(&self, id: &str) -> Option<&str> {
        self.typed.get(id).map(String::as_str)
    }

    pub fn is_empty(&self) -> bool {
        self.typed.is_empty()
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Sabotage {
    hash_skip: bool,
    engine_ignore: bool,
    conflict_allow: bool,
    custom_snapshot_allow: bool,
    presence_skip: bool,
    radius_skip: bool,
    version_silent: bool,
    room_in_3d_refuse: bool,
    head_source_allow: bool,
    bake_spec_raw: bool,
    null_optional_strict: bool,
    brir_unverified: bool,
    plus_range_skip: bool,
    nested_unknown_skip: bool,
    version_lenient: bool,
    engine_keys_ignore: bool,
    engine_retinex_drop: bool,
    ambisonic_routing_auto: bool,
}

/// Only the exact strings `1` and `true` enable a sabotage leg; `0`, empty, or any other
/// value is disabled, so a gate or profiling matrix that exports every sabotage flag as
/// `0` cannot perturb the bundle loader. Each name is read once per process inside
/// [`sabotage`]'s `OnceLock`.
///
/// Form C (policy §1.3): the reader and the name strings exist only in unit-test builds
/// and in the non-default `test-support` build that the integration contracts link. A
/// default release build compiles neither the read nor the literals.
#[cfg(any(test, feature = "test-support"))]
fn sabotage_flag(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

#[cfg(any(test, feature = "test-support"))]
fn sabotage() -> &'static Sabotage {
    static CELL: OnceLock<Sabotage> = OnceLock::new();
    CELL.get_or_init(|| Sabotage {
        hash_skip: sabotage_flag("ABRAS_SABOTAGE_PROFILE_HASH_SKIP"),
        engine_ignore: sabotage_flag("ABRAS_SABOTAGE_PROFILE_ENGINE_IGNORE"),
        conflict_allow: sabotage_flag("ABRAS_SABOTAGE_PROFILE_CONFLICT_ALLOW"),
        custom_snapshot_allow: sabotage_flag("ABRAS_SABOTAGE_PROFILE_CUSTOM_SNAPSHOT_ALLOW"),
        presence_skip: sabotage_flag("ABRAS_SABOTAGE_PROFILE_PRESENCE_SKIP"),
        radius_skip: sabotage_flag("ABRAS_SABOTAGE_PROFILE_RADIUS_SKIP"),
        version_silent: sabotage_flag("ABRAS_SABOTAGE_PROFILE_VERSION_SILENT"),
        room_in_3d_refuse: sabotage_flag("ABRAS_SABOTAGE_PROFILE_3D_ROOM_REFUSE"),
        head_source_allow: sabotage_flag("ABRAS_SABOTAGE_PROFILE_HEAD_SOURCE_ALLOW"),
        bake_spec_raw: sabotage_flag("ABRAS_SABOTAGE_PROFILE_BAKE_SPEC_RAW"),
        null_optional_strict: sabotage_flag("ABRAS_SABOTAGE_PROFILE_NULL_OPTIONAL_STRICT"),
        brir_unverified: sabotage_flag("ABRAS_SABOTAGE_BUNDLE_BRIR_UNVERIFIED"),
        plus_range_skip: sabotage_flag("ABRAS_SABOTAGE_PROFILE_PLUS_RANGE_SKIP"),
        nested_unknown_skip: sabotage_flag("ABRAS_SABOTAGE_PROFILE_NESTED_UNKNOWN_SKIP"),
        version_lenient: sabotage_flag("ABRAS_SABOTAGE_PROFILE_VERSION_LENIENT"),
        engine_keys_ignore: sabotage_flag("ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE"),
        engine_retinex_drop: sabotage_flag("ABRAS_SABOTAGE_ENGINE_RETINEX_DROP"),
        ambisonic_routing_auto: sabotage_flag("ABRAS_SABOTAGE_PROFILE_AMBISONIC_ROUTING"),
    })
}

/// Release twin: every leg off; no `ABRAS_SABOTAGE_*` read or name is compiled in.
#[cfg(not(any(test, feature = "test-support")))]
fn sabotage() -> &'static Sabotage {
    static CELL: OnceLock<Sabotage> = OnceLock::new();
    CELL.get_or_init(Sabotage::default)
}

/// An optional `head.sofa` field. JSON `null` is the schema's encoding of an
/// unstated `Option` (the GUI writer emits it whenever a radius toggle is off),
/// so it reads as absent; a stated value is type-checked by the caller.
///
/// `ABRAS_SABOTAGE_PROFILE_NULL_OPTIONAL_STRICT` (env-gated, test-only) keeps
/// the `null` in the map so the caller's type check refuses it, restoring the
/// pre-fix behavior that broke the GUI→daemon round-trip.
fn optional_value<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    map.get(key)
        .filter(|value| !value.is_null() || sabotage().null_optional_strict)
}

/// Load and validate a `abras-profile/2` sidecar with no explicit flags.
///
/// See [`load_with`] for the conflict-aware entry point.
pub fn load(path: &Path) -> Result<Bundle, BundleError> {
    load_with(path, &ExplicitSources::default())
}

/// Load and validate a `abras-profile/2` sidecar.
///
/// `explicit` names the flags the user typed; a value stated both there and by
/// the bundle is refused. All-or-nothing: on `Err` nothing is applied.
pub fn load_with(path: &Path, explicit: &ExplicitSources) -> Result<Bundle, BundleError> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let text = std::fs::read_to_string(path).map_err(|e| {
        BundleError::new(
            BundleErrorClass::Read,
            format!("cannot read bundle {}: {e}", path.display()),
        )
    })?;
    let doc: Value = serde_json::from_str(&text).map_err(|e| {
        BundleError::new(
            BundleErrorClass::Json,
            format!("{}: not valid JSON: {e}", path.display()),
        )
    })?;
    let root = object(path, "$", &doc)?;
    let mut ignored = BTreeSet::new();
    count_unknown(
        "",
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
        &mut ignored,
    );

    // ---- schema -----------------------------------------------------------
    let schema = root.get("schema").ok_or_else(|| {
        err(
            path,
            "schema",
            BundleErrorClass::MissingKey,
            "missing required `schema`",
        )
    })?;
    let schema = string(path, "schema", schema)?;
    if schema == SCHEMA_V1 {
        return Err(err(
            path,
            "schema",
            BundleErrorClass::Schema,
            "abras-profile/1 cannot express the engine mode or the PlusCfg snapshot; re-save \
             the bundle as abras-profile/2 from the GUI (or migrate: engine \"3d\" + head.sofa \
             -> engine.mode \"3d\" + head.sofa)",
        ));
    }
    if schema != SCHEMA {
        return Err(err(
            path,
            "schema",
            BundleErrorClass::Schema,
            format!("unsupported schema `{schema}`; this loader reads `{SCHEMA}` only"),
        ));
    }

    // ---- provenance (kept in doc, no effect on the render) ----------------
    for pointer in ["name", "created_unix_s", "scan"] {
        if root.contains_key(pointer) {
            ignored.insert(pointer.to_string());
        }
    }
    let mut warnings = Vec::new();
    if let Some(build) = root.get("build") {
        let build = object(path, "build", build)?;
        count_unknown(
            "build",
            build,
            &["abras_version", "git_commit", "target", "cuda"],
            &mut ignored,
        );
        for key in ["git_commit", "target", "cuda"] {
            if build.contains_key(key) {
                ignored.insert(format!("build.{key}"));
            }
        }
        let stated_version = match build.get("abras_version") {
            None => None,
            Some(value) => {
                // SABOTAGE (env-gated, test-only): restore the lenient pre-fix
                // read (`and_then(Value::as_str)`), which read a wrong-typed
                // version as "not stated" and skipped the warning. The
                // wrong-type contract test reds under it.
                if sabotage().version_lenient {
                    value.as_str()
                } else {
                    Some(string(path, "build.abras_version", value)?)
                }
            }
        };
        if let Some(version) = stated_version {
            // SABOTAGE (env-gated, test-only): silence the version warning so
            // the identity contract test proves the warning is load-bearing.
            if version != env!("CARGO_PKG_VERSION") && !sabotage().version_silent {
                warnings.push(format!(
                    "{}: `build.abras_version` {version} differs from this binary ({}); the \
                     bundle is still loaded",
                    path.display(),
                    env!("CARGO_PKG_VERSION")
                ));
            }
        }
    }

    // ---- engine -----------------------------------------------------------
    let engine = root.get("engine").ok_or_else(|| {
        err(
            path,
            "engine",
            BundleErrorClass::MissingKey,
            "missing required `engine` section",
        )
    })?;
    let engine = object(path, "engine", engine)?;
    // `engine.xtc` / `engine.vbe` / `engine.retinex` / `engine.ambisonic_routing`
    // are render parameters, not notes: they are parsed below into typed
    // values. SABOTAGE (env-gated, test-only): count them as unknown again,
    // restoring the pre-fix silent drop so the `--profile-load` application
    // test proves the parse is load-bearing.
    let engine_known: &[&str] = if sabotage().engine_keys_ignore {
        &["mode", "plus_cfg", "sample_rate_hz", "layout"]
    } else {
        &[
            "mode",
            "plus_cfg",
            "sample_rate_hz",
            "layout",
            "xtc",
            "vbe",
            "retinex",
            "ambisonic_routing",
        ]
    };
    count_unknown("engine", engine, engine_known, &mut ignored);
    let raw_mode = match engine.get("mode") {
        Some(value) => value.clone(),
        // SABOTAGE (env-gated, test-only): read an absent mode as `plus` so
        // the presence contract test proves the required-key check is
        // load-bearing.
        None if sabotage().presence_skip => Value::String("plus".into()),
        None => {
            return Err(err(
                path,
                "engine.mode",
                BundleErrorClass::MissingKey,
                "missing required engine mode",
            ));
        }
    };
    let raw_mode = string(path, "engine.mode", &raw_mode)?;
    // SABOTAGE (env-gated, test-only): force the mode so the mode-matrix test
    // proves the mode is read from the file.
    let raw_mode = if sabotage().engine_ignore {
        "three-d"
    } else {
        raw_mode
    };
    let mode = EngineMode::parse(raw_mode).ok_or_else(|| {
        err(
            path,
            "engine.mode",
            BundleErrorClass::UnknownValue,
            format!("unknown engine mode `{raw_mode}` (expected plus, three-d)"),
        )
    })?;
    refuse_conflict(explicit, "mode", "engine.mode")?;

    let plus_value = match engine.get("plus_cfg") {
        Some(value) => value.clone(),
        // SABOTAGE (env-gated, test-only): read an absent plus_cfg as `{}` so
        // the presence contract test proves the required-key check is
        // load-bearing.
        None if sabotage().presence_skip => Value::Object(Map::new()),
        None => {
            return Err(err(
                path,
                "engine.plus_cfg",
                BundleErrorClass::MissingKey,
                "missing required `engine.plus_cfg` (may be `{}`)",
            ));
        }
    };
    let plus_map = object(path, "engine.plus_cfg", &plus_value)?;
    let mut plus: PlusCfg = serde_json::from_value(plus_value.clone())
        .map_err(|e| err(path, "engine.plus_cfg", BundleErrorClass::UnknownValue, e))?;
    // Machine knobs describe the host that wrote the bundle, not this render:
    // never applied. Neutralize them in the snapshot the render reads; the
    // stated values survive in `doc` for a later save.
    plus.use_cuda = false;
    plus.cuda_tensor_precision = crate::blackwell::CudaTensorPrecision::Auto;
    // `PlusCfg::validate` is the schema's numeric range guard, and the loader
    // is its only chance: the daemon applies `Bundle::plus` without running it
    // again, so a hand-edited width/distance/radius must be refused here.
    // SABOTAGE (env-gated, test-only): skip the range pass so the range
    // contract test reds.
    if !sabotage().plus_range_skip {
        plus.validate()
            .map_err(|e| err(path, "engine.plus_cfg", BundleErrorClass::UnknownValue, e))?;
    }
    let known_plus = plus_cfg_keys();
    let mut plus_keys = BTreeSet::new();
    for key in plus_map.keys() {
        if known_plus.contains(key.as_str()) {
            plus_keys.insert(key.clone());
        } else {
            ignored.insert(format!("engine.plus_cfg.{key}"));
        }
    }
    // Machine knobs describe the host that wrote the bundle, not this render:
    // never applied (the freeze says so explicitly).
    plus_keys.retain(|key| {
        if is_machine_knob(key) {
            ignored.insert(format!("engine.plus_cfg.{key}"));
            false
        } else {
            true
        }
    });
    // `atmosphere` is the one nested object in the snapshot; serde drops a key
    // it does not know without a trace, so account for those keys here exactly
    // as the top level does. SABOTAGE (env-gated, test-only): stop counting
    // them so the unknown-key contract test reds.
    if !sabotage().nested_unknown_skip
        && let Some(Value::Object(atmosphere)) = plus_map.get("atmosphere")
    {
        let known = atmosphere_keys();
        let known: Vec<&str> = known.iter().map(String::as_str).collect();
        count_unknown(
            "engine.plus_cfg.atmosphere",
            atmosphere,
            &known,
            &mut ignored,
        );
    }
    for key in &plus_keys {
        if key == "atmosphere" {
            for id in ["room_temp_c", "room_rh", "co2_ppm", "room_pressure_kpa"] {
                refuse_conflict(explicit, id, "engine.plus_cfg.atmosphere")?;
            }
        } else if let Some(id) = plus_flag_for(key) {
            refuse_conflict(explicit, id, &format!("engine.plus_cfg.{key}"))?;
        }
    }
    // `profile: "custom"` is a full-snapshot statement: with no preset to fill
    // the unstated tunables, every renderable `PlusCfg` key must be present.
    // The required set is reflected from `PlusCfg`'s own serde serialization
    // (`plus_cfg_keys`), never hand-maintained, so a field added to `PlusCfg`
    // is required automatically. `nupola` is `#[serde(skip)]` and has no slot
    // in the format: it can be neither stated nor required (the engine default
    // applies), and the freeze's unknown-key rule counts a stated one in
    // `ignored`. The machine knobs are host facts: they may stay absent, and
    // are counted in `ignored` when stated. Refuse naming exactly what is
    // missing (freeze 2026-11-30).
    if plus.profile == PlusProfile::Custom && !sabotage().custom_snapshot_allow {
        let missing = missing_custom_keys(&required_custom_keys(), plus_map);
        if !missing.is_empty() {
            return Err(err(
                path,
                "engine.plus_cfg.profile",
                BundleErrorClass::MissingKey,
                format!(
                    "profile `custom` needs the full `engine.plus_cfg` snapshot; missing: {}",
                    missing.join(", ")
                ),
            ));
        }
    }

    let sample_rate_hz = match engine.get("sample_rate_hz") {
        None => None,
        Some(value) => {
            let n = value.as_u64().ok_or_else(|| {
                err(
                    path,
                    "engine.sample_rate_hz",
                    BundleErrorClass::WrongType,
                    "must be a positive integer",
                )
            })?;
            let n = u32::try_from(n).map_err(|_| {
                err(
                    path,
                    "engine.sample_rate_hz",
                    BundleErrorClass::UnknownValue,
                    format!("{n} is out of range"),
                )
            })?;
            if !(8_000..=384_000).contains(&n) {
                return Err(err(
                    path,
                    "engine.sample_rate_hz",
                    BundleErrorClass::UnknownValue,
                    format!("sample rate (--rate) must be 8000..=384000, got {n}"),
                ));
            }
            refuse_conflict(explicit, "rate", "engine.sample_rate_hz")?;
            Some(n)
        }
    };
    let layout = match engine.get("layout") {
        None => None,
        Some(value) => {
            let layout = string(path, "engine.layout", value)?;
            if !layout.eq_ignore_ascii_case("stereo") {
                return Err(err(
                    path,
                    "engine.layout",
                    BundleErrorClass::UnknownValue,
                    format!("`{layout}` is not supported; this render path is stereo only"),
                ));
            }
            refuse_conflict(explicit, "layout", "engine.layout")?;
            Some("stereo".to_string())
        }
    };
    // The `engine.*` extensions the render applies or refuses. Conflicts with
    // typed flags are value-checked by the front end (the effective values
    // live there: `Cli::xtc_*` / `RenderCfg::vbe`), not here; the loader only
    // proves each block's own shape and ranges, and the consumer refuses the
    // states it cannot honor (`check_engine_extensions_for_file_render`, the
    // daemon's `check_bundle_*`).
    let (xtc, vbe, retinex, ambisonic_routing) = if sabotage().engine_keys_ignore {
        (None, None, None, None)
    } else {
        let xtc = match engine.get("xtc") {
            Some(value) => Some(parse_engine_xtc(path, value, &mut ignored)?),
            None => None,
        };
        let vbe = match engine.get("vbe") {
            Some(value) => Some(parse_engine_vbe(
                path,
                value,
                sample_rate_hz.unwrap_or(48_000),
                &mut ignored,
            )?),
            None => None,
        };
        let retinex = match engine.get("retinex") {
            Some(value) => Some(parse_engine_retinex(path, value, &mut ignored)?),
            None => None,
        };
        let ambisonic_routing = match engine.get("ambisonic_routing") {
            Some(value) => Some(string(path, "engine.ambisonic_routing", value)?.to_string()),
            None => None,
        };
        (xtc, vbe, retinex, ambisonic_routing)
    };

    // ---- head -------------------------------------------------------------
    let mut sofa: Option<SofaHead> = None;
    let mut mesh: Option<AssetRef> = None;
    let mut head_source: Option<HeadSource> = None;
    if let Some(head) = root.get("head") {
        let head = object(path, "head", head)?;
        count_unknown(
            "head",
            head,
            &[
                "source",
                "sofa",
                "head_mesh",
                "measurements",
                "hutubs_match",
                "ear_graft",
            ],
            &mut ignored,
        );
        for key in ["measurements", "hutubs_match", "ear_graft"] {
            if head.contains_key(key) {
                ignored.insert(format!("head.{key}"));
            }
        }
        if let Some(value) = head.get("source") {
            let source = string(path, "head.source", value)?;
            let parsed = HeadSource::parse(source).ok_or_else(|| {
                err(
                    path,
                    "head.source",
                    BundleErrorClass::UnknownValue,
                    format!(
                        "unknown head source `{source}` (sofa, measured-sofa, bem-mesh, \
                         scan-bem, measurements, synthetic, papers)"
                    ),
                )
            })?;
            head_source = Some(parsed);
        }
        if let Some(sofa_obj) = head.get("sofa") {
            let m = object(path, "head.sofa", sofa_obj)?;
            count_unknown(
                "head.sofa",
                m,
                &[
                    "path",
                    "sha256",
                    "itd_radius_mm",
                    "source_radius_mm",
                    "masked_magls",
                ],
                &mut ignored,
            );
            refuse_conflict(explicit, "sofa", "head.sofa")?;
            refuse_conflict(explicit, "head_mesh", "head.sofa")?;
            // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_PROFILE_HASH_SKIP`
            // restores the unverified read so the hash test fails on a flipped
            // digest.
            let asset = read_asset(path, &dir, "head.sofa", m, !sabotage().hash_skip)?;
            let mut itd_radius_mm = None;
            if let Some(value) = optional_value(m, "itd_radius_mm") {
                let mm = number(path, "head.sofa.itd_radius_mm", value)?;
                check_radius_mm(path, "head.sofa.itd_radius_mm", mm)?;
                refuse_conflict(explicit, "sofa_itd_radius_mm", "head.sofa.itd_radius_mm")?;
                itd_radius_mm = Some(mm);
            }
            let mut source_radius_mm = None;
            if let Some(value) = optional_value(m, "source_radius_mm") {
                let mm = number(path, "head.sofa.source_radius_mm", value)?;
                check_radius_mm(path, "head.sofa.source_radius_mm", mm)?;
                refuse_conflict(
                    explicit,
                    "sofa_source_radius_mm",
                    "head.sofa.source_radius_mm",
                )?;
                source_radius_mm = Some(mm);
            }
            let mut masked_magls = None;
            if let Some(value) = optional_value(m, "masked_magls") {
                let masked = boolean(path, "head.sofa.masked_magls", value)?;
                refuse_conflict(explicit, "masked_magls", "head.sofa.masked_magls")?;
                masked_magls = Some(masked);
            }
            sofa = Some(SofaHead {
                asset,
                itd_radius_mm,
                source_radius_mm,
                masked_magls,
            });
        }
        if let Some(mesh_obj) = head.get("head_mesh") {
            let m = object(path, "head.head_mesh", mesh_obj)?;
            count_unknown("head.head_mesh", m, &["path", "sha256"], &mut ignored);
            refuse_conflict(explicit, "head_mesh", "head.head_mesh")?;
            refuse_conflict(explicit, "sofa", "head.head_mesh")?;
            mesh = Some(read_asset(
                path,
                &dir,
                "head.head_mesh",
                m,
                !sabotage().hash_skip,
            )?);
        }
        if let Some(source) = head_source {
            if source.is_sofa() && sofa.is_none() {
                return Err(err(
                    path,
                    "head.source",
                    BundleErrorClass::HeadSource,
                    format!("`{}` requires a `head.sofa` section", source.as_str()),
                ));
            }
            if source.is_mesh() && mesh.is_none() {
                return Err(err(
                    path,
                    "head.source",
                    BundleErrorClass::HeadSource,
                    format!("`{}` requires a `head.head_mesh` section", source.as_str()),
                ));
            }
            let unsynthesizable = matches!(
                source,
                HeadSource::Measurements | HeadSource::Synthetic | HeadSource::Papers
            );
            // SABOTAGE (env-gated, test-only): accept the head sources this
            // loader cannot synthesize so the refusal test proves the arm is
            // load-bearing.
            if unsynthesizable && !sabotage().head_source_allow {
                return Err(err(
                    path,
                    "head.source",
                    BundleErrorClass::HeadSource,
                    format!(
                        "this loader cannot synthesize a head from `{}`; export a SOFA with \
                         --sofa-out first, or save a three-d bundle with head.sofa/head.head_mesh",
                        source.as_str()
                    ),
                ));
            }
        }
    }
    // ---- room -------------------------------------------------------------
    let mut room_preset: Option<ShoeboxPreset> = None;
    let mut room_json: Option<AssetRef> = None;
    let mut room_quality: Option<RoomQuality> = None;
    let mut room_origin: Option<RoomOrigin> = None;
    let mut room_metadata: Option<Value> = None;
    if let Some(room) = root.get("room") {
        let room = object(path, "room", room)?;
        count_unknown(
            "room",
            room,
            &["preset", "json", "quality", "source", "metadata"],
            &mut ignored,
        );
        if let Some(value) = room.get("metadata") {
            ignored.insert("room.metadata".to_string());
            room_metadata = Some(value.clone());
        }
        let mut preset_stated = false;
        if let Some(value) = room.get("preset") {
            preset_stated = true;
            let text = string(path, "room.preset", value)?;
            let choice = parse_room_preset(text)
                .map_err(|e| err(path, "room.preset", BundleErrorClass::UnknownValue, e))?;
            refuse_conflict(explicit, "room", "room.preset")?;
            refuse_conflict(explicit, "room_json", "room.preset")?;
            room_preset = choice;
        }
        if let Some(value) = room.get("json") {
            let m = object(path, "room.json", value)?;
            count_unknown("room.json", m, &["path", "sha256"], &mut ignored);
            refuse_conflict(explicit, "room_json", "room.json")?;
            refuse_conflict(explicit, "room", "room.json")?;
            room_json = Some(read_asset(
                path,
                &dir,
                "room.json",
                m,
                !sabotage().hash_skip,
            )?);
        }
        if let Some(value) = room.get("quality") {
            let text = string(path, "room.quality", value)?;
            let quality = RoomQuality::parse(text)
                .map_err(|e| err(path, "room.quality", BundleErrorClass::UnknownValue, e))?;
            refuse_conflict(explicit, "room_quality", "room.quality")?;
            room_quality = Some(quality);
        }
        if let Some(value) = room.get("source") {
            let source = string(path, "room.source", value)?;
            let origin = RoomOrigin::parse(source).ok_or_else(|| {
                err(
                    path,
                    "room.source",
                    BundleErrorClass::UnknownValue,
                    format!("unknown room source `{source}` (preset, json, anechoic)"),
                )
            })?;
            let agrees = match origin {
                RoomOrigin::Preset => preset_stated && room_json.is_none(),
                RoomOrigin::Json => room_json.is_some(),
                RoomOrigin::Anechoic => room_preset.is_none() && !preset_stated,
            };
            if !agrees {
                return Err(err(
                    path,
                    "room.source",
                    BundleErrorClass::RoomSelection,
                    format!("`{source}` contradicts the room fields present"),
                ));
            }
            room_origin = Some(origin);
        }
        if preset_stated && room_json.is_some() {
            return Err(err(
                path,
                "room",
                BundleErrorClass::RoomSelection,
                "`room.preset` and `room.json` are mutually exclusive; keep one",
            ));
        }
    }
    // ---- bake -------------------------------------------------------------
    // `bake.assets.brir` is the pre-baked room impulse response the GUI's
    // synthesis step writes; the daemon loads it instead of re-synthesizing
    // the room. It is a normal bundle asset: resolved against the sidecar
    // directory and digest-verified like `head.sofa` / `room.json`.
    let mut brir = None;
    if let Some(bake) = root.get("bake") {
        let bake = object(path, "bake", bake)?;
        count_unknown("bake", bake, &["assets", "room_spec"], &mut ignored);
        if let Some(assets) = bake.get("assets").filter(|v| !v.is_null()) {
            let assets = object(path, "bake.assets", assets)?;
            count_unknown("bake.assets", assets, &["brir"], &mut ignored);
            if let Some(value) = assets.get("brir").filter(|v| !v.is_null()) {
                let map = object(path, "bake.assets.brir", value)?;
                count_unknown("bake.assets.brir", map, &["path", "sha256"], &mut ignored);
                // SABOTAGE (env-gated, test-only): skip the digest comparison
                // for this asset only so the BRIR contract test proves it fails
                // on a flipped digest.
                let verify = !(sabotage().hash_skip || sabotage().brir_unverified);
                brir = Some(read_asset(path, &dir, "bake.assets.brir", map, verify)?);
            }
        }
        if let Some(spec) = bake.get("room_spec").filter(|v| !v.is_null()) {
            let spec = string(path, "bake.room_spec", spec)?;
            // Canonical form: every asset path in a bundle, `room.json.path`
            // included, is interpreted relative to the sidecar's own directory
            // (the writer stores an asset it can reach that way in relative
            // form). `bake.room_spec` names the same asset, so it is resolved
            // through the same `resolve` before the comparison: comparing the
            // raw spelling against the already-resolved asset rejected every
            // bundle saved with a sidecar directory other than ".".
            //
            // An absolute spec still matches unchanged — `resolve` returns an
            // absolute path as written — so older bundles that stored the
            // resolved form keep loading.
            let (matches, expected) = if let Some(asset) = &room_json {
                let expected = asset.path.to_string_lossy().into_owned();
                // SABOTAGE (env-gated, test-only): compare the raw spellings
                // again, restoring the sidecar-relative refusal.
                let matches = if sabotage().bake_spec_raw {
                    spec == expected
                } else {
                    resolve(&dir, Path::new(&spec)) == asset.path
                };
                (matches, expected)
            } else if let Some(preset) = room_preset {
                let expected =
                    format!("{}{}", crate::pipeline::PRESET_ROOM_SCHEME, preset.as_str());
                // The bare preset name is the legacy spelling the core also
                // accepts.
                (spec == expected || spec == preset.as_str(), expected)
            } else {
                return Err(err(
                    path,
                    "bake.room_spec",
                    BundleErrorClass::RoomSelection,
                    "present but the bundle selects no room",
                ));
            };
            if !matches {
                return Err(err(
                    path,
                    "bake.room_spec",
                    BundleErrorClass::RoomSelection,
                    format!("`{spec}` contradicts the room selection (`{expected}`)"),
                ));
            }
        }
    }

    // ---- mode matrix (frozen 2026-11-30) ----------------------------------
    match mode {
        EngineMode::Plus => {
            if sofa.is_some() {
                return Err(err(
                    path,
                    "head.sofa",
                    BundleErrorClass::ModeMatrix,
                    "a plus bundle cannot carry a measured head; a personalized head is what \
                     engine.mode \"three-d\" means",
                ));
            }
            if mesh.is_some() {
                return Err(err(
                    path,
                    "head.head_mesh",
                    BundleErrorClass::ModeMatrix,
                    "a plus bundle cannot carry a BEM head; a personalized head is what \
                     engine.mode \"three-d\" means",
                ));
            }
        }
        EngineMode::ThreeD => {
            // three-d allows rooms (freeze :45-55): the room section is parsed
            // mode-independently above and the quality-needs-room guard is
            // global. SABOTAGE (env-gated, test-only): refuse a three-d room so
            // `three_d_room_bundle_loads` proves the allowance is load-bearing.
            if sabotage().room_in_3d_refuse && (room_preset.is_some() || room_json.is_some()) {
                return Err(err(
                    path,
                    "room",
                    BundleErrorClass::ModeMatrix,
                    "a three-d bundle may not carry a room",
                ));
            }
            match (sofa.is_some(), mesh.is_some()) {
                (true, true) => {
                    return Err(err(
                        path,
                        "head",
                        BundleErrorClass::ModeMatrix,
                        "a three-d bundle must name exactly one head model; head.sofa and \
                         head.head_mesh are both present",
                    ));
                }
                (false, false) => {
                    return Err(err(
                        path,
                        "head",
                        BundleErrorClass::ModeMatrix,
                        "a three-d bundle needs exactly one loadable head: head.sofa \
                         (measured) or head.head_mesh (BEM)",
                    ));
                }
                _ => {}
            }
        }
    }

    // ---- personalization agreement ---------------------------------------
    if let Some(value) = plus_map.get("sofa").filter(|v| !v.is_null()) {
        let text = string(path, "engine.plus_cfg.sofa", value)?;
        let stated = resolve(&dir, Path::new(text));
        match sofa.as_ref() {
            Some(head) if head.asset.path == stated => {}
            Some(head) => {
                return Err(BundleError::new(
                    BundleErrorClass::Personalization,
                    format!(
                        "{}: `engine.plus_cfg.sofa` ({}) and `head.sofa.path` ({}) disagree; \
                         keep one head",
                        path.display(),
                        stated.display(),
                        head.asset.path.display()
                    ),
                ));
            }
            None => {
                return Err(err(
                    path,
                    "engine.plus_cfg.sofa",
                    BundleErrorClass::Personalization,
                    "names a measured head but the `head.sofa` section is absent; head.* is \
                     the source of truth",
                ));
            }
        }
    }
    for (cfg_key, section_key, section_value) in [
        (
            "sofa_itd_radius_m",
            "itd_radius_mm",
            sofa.as_ref().and_then(|head| head.itd_radius_mm),
        ),
        (
            "sofa_source_radius_m",
            "source_radius_mm",
            sofa.as_ref().and_then(|head| head.source_radius_mm),
        ),
    ] {
        if let Some(value) = plus_map.get(cfg_key).filter(|v| !v.is_null()) {
            let meters = number(path, &format!("engine.plus_cfg.{cfg_key}"), value)?;
            match section_value {
                // Unit normalization: the section states millimetres, the
                // snapshot metres. Exact equality after `/1000.0` is the
                // freeze's rule (no tolerance).
                Some(mm) if (mm / 1000.0) == meters => {}
                Some(mm) => {
                    return Err(err(
                        path,
                        &format!("engine.plus_cfg.{cfg_key}"),
                        BundleErrorClass::Personalization,
                        format!(
                            "{meters} m disagrees with `head.sofa.{section_key}` ({mm} mm); \
                             head.sofa is the source of truth"
                        ),
                    ));
                }
                None => {
                    return Err(err(
                        path,
                        &format!("engine.plus_cfg.{cfg_key}"),
                        BundleErrorClass::Personalization,
                        "sets an ITD radius but the `head.sofa` section does not; head.sofa \
                         is the source of truth",
                    ));
                }
            }
        }
    }
    if plus.masked_magls && sofa.as_ref().and_then(|head| head.masked_magls) != Some(true) {
        return Err(err(
            path,
            "engine.plus_cfg.masked_magls",
            BundleErrorClass::Personalization,
            "is true but `head.sofa.masked_magls` is not; head.sofa is the source of truth",
        ));
    }
    if plus.room_preset != RoomPreset::Anechoic {
        let expected = room_preset.and_then(|preset| preset.legacy_room_preset());
        if expected != Some(plus.room_preset) {
            return Err(err(
                path,
                "engine.plus_cfg.room_preset",
                BundleErrorClass::Personalization,
                "disagrees with `room.preset`; room.* is the source of truth",
            ));
        }
    }
    if plus.room_quality != RoomQuality::Preview && room_quality != Some(plus.room_quality) {
        return Err(err(
            path,
            "engine.plus_cfg.room_quality",
            BundleErrorClass::Personalization,
            "disagrees with `room.quality`; room.* is the source of truth",
        ));
    }

    // ---- quality needs a room --------------------------------------------
    let selects_room = room_preset.is_some() || room_json.is_some();
    let quality = room_quality.unwrap_or(plus.room_quality);
    if quality != RoomQuality::Preview && !selects_room {
        return Err(err(
            path,
            "room.quality",
            BundleErrorClass::QualityNeedsRoom,
            format!(
                "quality `{}` needs a room; this bundle selects none (RoomQualityNeedsRoom)",
                quality.as_str()
            ),
        ));
    }

    // Built last: the mode matrix, the personalization checks and the bake
    // agreement borrow the head/room locals before they move into the bundle.
    let room = if room_preset.is_none()
        && room_json.is_none()
        && room_quality.is_none()
        && room_origin.is_none()
        && room_metadata.is_none()
    {
        None
    } else {
        Some(RoomSpec {
            preset: room_preset,
            json: room_json,
            quality: room_quality,
            source: room_origin,
            metadata: room_metadata,
        })
    };
    let head = if sofa.is_none() && mesh.is_none() && head_source.is_none() {
        None
    } else {
        Some(HeadSpec {
            source: head_source,
            sofa,
            mesh,
        })
    };

    Ok(Bundle {
        file: path.to_path_buf(),
        doc,
        mode,
        plus,
        plus_keys,
        sample_rate_hz,
        layout,
        xtc,
        vbe,
        retinex,
        ambisonic_routing,
        head,
        room,
        brir,
        ignored,
        warnings,
    })
}

/// Parse and range-check `engine.xtc`, the GUI `XtcSettings` shape
/// (`settings.rs` writer/reader: mode, four knobs, bass bypass, OSD, HRIR
/// source). Unknown sub-keys are counted, never silently dropped.
fn parse_engine_xtc(
    file: &Path,
    value: &Value,
    ignored: &mut BTreeSet<String>,
) -> Result<BundleXtc, BundleError> {
    let map = object(file, "engine.xtc", value)?;
    const KNOWN: [&str; 8] = [
        "mode",
        "span_deg",
        "dist_m",
        "reg_beta",
        "bass_bypass",
        "bass_hz",
        "osd",
        "hrir",
    ];
    for key in map.keys() {
        if !KNOWN.contains(&key.as_str()) {
            ignored.insert(format!("engine.xtc.{key}"));
        }
    }
    let mut xtc = BundleXtc::default();
    if let Some(value) = map.get("mode") {
        let raw = string(file, "engine.xtc.mode", value)?;
        xtc.mode = BundleXtcMode::parse(raw).ok_or_else(|| {
            err(
                file,
                "engine.xtc.mode",
                BundleErrorClass::UnknownValue,
                format!("unknown mode `{raw}` (expected off, binaural or stereo)"),
            )
        })?;
    }
    for (name, slot, lo, hi) in [
        ("span_deg", &mut xtc.span_deg, 1.0, 60.0),
        ("dist_m", &mut xtc.dist_m, 0.2, 4.0),
        ("reg_beta", &mut xtc.reg_beta, 0.0, 10.0),
        ("bass_hz", &mut xtc.bass_hz, 0.0, 24_000.0),
    ] {
        if let Some(value) = map.get(name) {
            let number = number(file, &format!("engine.xtc.{name}"), value)?;
            if !(number.is_finite() && (lo..=hi).contains(&number)) {
                return Err(err(
                    file,
                    &format!("engine.xtc.{name}"),
                    BundleErrorClass::UnknownValue,
                    format!("{number} is outside {lo}..={hi}"),
                ));
            }
            *slot = number;
        }
    }
    for (name, slot) in [("bass_bypass", &mut xtc.bass_bypass), ("osd", &mut xtc.osd)] {
        if let Some(value) = map.get(name) {
            *slot = boolean(file, &format!("engine.xtc.{name}"), value)?;
        }
    }
    if let Some(value) = map.get("hrir") {
        let raw = string(file, "engine.xtc.hrir", value)?;
        xtc.hrir = BundleXtcHrir::parse(raw).ok_or_else(|| {
            err(
                file,
                "engine.xtc.hrir",
                BundleErrorClass::UnknownValue,
                format!("unknown source `{raw}` (expected sphere or measured)"),
            )
        })?;
    }
    Ok(xtc)
}

/// Parse and range-check `engine.vbe` against the bundle's rate (the GUI's
/// reader validates at its 48 kHz pre-flight; the stated rate is at least as
/// precise). Unknown sub-keys are counted.
fn parse_engine_vbe(
    file: &Path,
    value: &Value,
    sample_rate: u32,
    ignored: &mut BTreeSet<String>,
) -> Result<crate::vbe::VbeCfg, BundleError> {
    let map = object(file, "engine.vbe", value)?;
    let known = serde_json::to_value(crate::vbe::VbeCfg::default())
        .ok()
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    for key in map.keys() {
        if !known.contains_key(key.as_str()) {
            ignored.insert(format!("engine.vbe.{key}"));
        }
    }
    let vbe: crate::vbe::VbeCfg = serde_json::from_value(value.clone()).map_err(|error| {
        err(
            file,
            "engine.vbe",
            BundleErrorClass::UnknownValue,
            format!("not a valid VbeCfg: {error}"),
        )
    })?;
    vbe.validate(sample_rate)
        .map_err(|error| err(file, "engine.vbe", BundleErrorClass::UnknownValue, error))?;
    Ok(vbe)
}

/// Parse and range-check `engine.retinex` (the file render's last coloration
/// stage). The GUI's writer emits the serialized `RetinexCfg`; unknown
/// sub-keys are counted. The semantic active/inactive decision belongs to the
/// consumer, exactly like VBE.
fn parse_engine_retinex(
    file: &Path,
    value: &Value,
    ignored: &mut BTreeSet<String>,
) -> Result<crate::retinex::RetinexCfg, BundleError> {
    let map = object(file, "engine.retinex", value)?;
    let known = serde_json::to_value(crate::retinex::RetinexCfg::default())
        .ok()
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    for key in map.keys() {
        if !known.contains_key(key.as_str()) {
            ignored.insert(format!("engine.retinex.{key}"));
        }
    }
    let retinex: crate::retinex::RetinexCfg =
        serde_json::from_value(value.clone()).map_err(|error| {
            err(
                file,
                "engine.retinex",
                BundleErrorClass::UnknownValue,
                format!("not a valid RetinexCfg: {error}"),
            )
        })?;
    retinex.validate().map_err(|error| {
        err(
            file,
            "engine.retinex",
            BundleErrorClass::UnknownValue,
            error,
        )
    })?;
    Ok(retinex)
}

/// Refuse a value stated both by the bundle and by a typed flag.
///
/// `ABRAS_SABOTAGE_PROFILE_CONFLICT_ALLOW` (env-gated, test-only) restores the
/// silent flags-win behavior so the conflict test proves it discriminates.
fn refuse_conflict(explicit: &ExplicitSources, id: &str, pointer: &str) -> Result<(), BundleError> {
    if sabotage().conflict_allow {
        return Ok(());
    }
    let Some(flag) = explicit.flag(id) else {
        return Ok(());
    };
    Err(BundleError::new(
        BundleErrorClass::Conflict,
        format!(
            "{flag} and the bundle's `{pointer}` both set this parameter; the bundle is \
             authoritative for everything it states — drop one, or save a new bundle"
        ),
    ))
}

/// Everything a `PlusCfg` snapshot serializes; used to tell a value the bundle
/// states from an unknown forward-compat key.
///
/// This is the schema reflected at runtime: adding a field to `PlusCfg` without
/// `#[serde(skip)]` adds it here — and to the `custom` required set — with no
/// list to update. The unit test pins the current counts so a new field is a
/// conscious schema decision rather than a silent widening. Serialization
/// cannot fail for this type, so a failure is an invariant violation, not an
/// empty set (an empty set would silently disable both the `custom` guard and
/// the conflict mapping).
fn plus_cfg_keys() -> BTreeSet<String> {
    serde_json::to_value(PlusCfg::default())
        .expect("PlusCfg serializes")
        .as_object()
        .expect("PlusCfg serializes to a JSON object")
        .keys()
        .cloned()
        .collect()
}

/// Everything `AtmosphereCfg` serializes; the nested
/// `engine.plus_cfg.atmosphere` object gets the same reflected unknown-key
/// accounting as the snapshot's top level. Serialization cannot fail for this
/// type, so a failure is an invariant violation, not an empty set (an empty set
/// would count every nested key as unknown).
fn atmosphere_keys() -> BTreeSet<String> {
    serde_json::to_value(crate::atmosphere::AtmosphereCfg::default())
        .expect("AtmosphereCfg serializes")
        .as_object()
        .expect("AtmosphereCfg serializes to a JSON object")
        .keys()
        .cloned()
        .collect()
}

/// Host facts a bundle may state but the loader never applies.
fn is_machine_knob(key: &str) -> bool {
    matches!(key, "use_cuda" | "cuda_tensor_precision")
}

/// The keys a `profile: "custom"` snapshot must state: every serialized
/// `PlusCfg` key except the machine knobs (28 today).
fn required_custom_keys() -> BTreeSet<String> {
    plus_cfg_keys()
        .into_iter()
        .filter(|key| !is_machine_knob(key))
        .collect()
}

/// The required keys absent from `plus_map`, sorted. Pure set algebra so the
/// `custom` rule has one testable body; the required set is a parameter, never
/// a literal, so a front end and a proof can pass their own.
fn missing_custom_keys(required: &BTreeSet<String>, plus_map: &Map<String, Value>) -> Vec<String> {
    required
        .iter()
        .filter(|key| !plus_map.contains_key(key.as_str()))
        .cloned()
        .collect()
}

/// Every `PlusCfg` key that maps to a typed CLI flag, with the conflict id the
/// front end quotes. A table (not a `match`) so the classification test can
/// walk it in both directions: no listed key may fall outside `PlusCfg`'s serde
/// shape, and every key the `custom` rule requires must be listed here or be
/// checked through its section ([`SECTION_CHECKED_PLUS_KEYS`]).
const PLUS_FLAGS: &[(&str, &str)] = &[
    ("profile", "plus_profile"),
    ("width", "plus_width"),
    ("center_focus", "plus_focus"),
    ("surround_depth", "plus_surround"),
    ("externalize", "plus_externalize"),
    ("bass_mono_hz", "plus_bass_mono"),
    ("bass_trim_db", "plus_bass_trim"),
    ("phantom_decomb", "plus_decomb"),
    ("lfe_gain_db", "plus_lfe_gain"),
    ("lfe_lf_trim", "plus_lfe_lf_trim"),
    ("lfe_lpf", "no_lfe_lpf"),
    ("physics_engine", "plus_physics"),
    ("distance_m", "plus_distance"),
    ("head_radius_m", "plus_head_radius"),
    ("torso_height_m", "plus_torso_height"),
    ("pinna_shelf_db", "plus_pinna_shelf"),
    ("ear_canal_mm", "ear_canal_mm"),
    ("use_slepian_tail", "plus_slepian"),
    ("use_fdn_velvet", "plus_fdn"),
    ("use_warped_decorr", "plus_warped_decorr"),
    ("exact_ntt", "exact_ntt"),
];

/// The `PlusCfg` keys whose conflict is proven through the section that owns
/// them (`head.sofa` / `room.*`) or through the nested atmosphere object —
/// never through [`PLUS_FLAGS`]. The classification test asserts this list and
/// [`PLUS_FLAGS`] together cover exactly [`required_custom_keys`].
#[cfg(test)]
const SECTION_CHECKED_PLUS_KEYS: &[&str] = &[
    "atmosphere",
    "room_preset",
    "room_quality",
    "sofa",
    "sofa_itd_radius_m",
    "sofa_source_radius_m",
    "masked_magls",
];

/// `ABRAS_SABOTAGE_PROFILE_PLUS_MAPPING` (compiled only under `cfg(test)`):
/// drop the `exact_ntt` mapping so
/// `every_required_plus_key_is_mapped_or_explicitly_special` reds, proving it
/// catches a `PlusCfg` field that was never classified. Production builds the
/// `false` twin below and never reads the environment.
#[cfg(test)]
fn plus_mapping_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_PROFILE_PLUS_MAPPING").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
fn plus_mapping_sabotage() -> bool {
    false
}

/// The typed flag that states the same parameter as this `PlusCfg` key, if any
/// (the CLI's ids, so a front end only maps ids to its own spellings).
fn plus_flag_for(key: &str) -> Option<&'static str> {
    // SABOTAGE (env-gated, test-only): the production twin is `false`.
    if plus_mapping_sabotage() && key == "exact_ntt" {
        return None;
    }
    PLUS_FLAGS
        .iter()
        .find(|(candidate, _)| *candidate == key)
        .map(|(_, id)| *id)
}

/// Read and verify one `{path, sha256}` asset object, returning the resolved
/// path and the stated digest.
///
/// `verify` gates the digest comparison (which also reads the file); only the
/// env-gated sabotage switches pass `false`, exactly as the shared
/// `ABRAS_SABOTAGE_PROFILE_HASH_SKIP` leg has always done.
fn read_asset(
    file: &Path,
    dir: &Path,
    pointer: &str,
    map: &Map<String, Value>,
    verify: bool,
) -> Result<AssetRef, BundleError> {
    let path = map.get("path").ok_or_else(|| {
        err(
            file,
            pointer,
            BundleErrorClass::MissingKey,
            "missing required `path`",
        )
    })?;
    let path = string(file, &format!("{pointer}.path"), path)?;
    let sha = map.get("sha256").ok_or_else(|| {
        err(
            file,
            pointer,
            BundleErrorClass::MissingKey,
            "missing required `sha256`: a bundle without a hash cannot detect a changed asset",
        )
    })?;
    let sha = string(file, &format!("{pointer}.sha256"), sha)?;
    if sha.len() != 64
        || !sha
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(err(
            file,
            &format!("{pointer}.sha256"),
            BundleErrorClass::Asset,
            format!("`{sha}` is not a 64-digit lowercase hex SHA-256"),
        ));
    }
    let resolved = resolve(dir, Path::new(path));
    if verify {
        let actual = file_sha256(&resolved).map_err(|e| {
            err(
                file,
                pointer,
                BundleErrorClass::Asset,
                format!("cannot hash {}: {e}", resolved.display()),
            )
        })?;
        let actual = hex(&actual);
        if actual != sha {
            return Err(BundleError::new(
                BundleErrorClass::Asset,
                format!(
                    "{}: `{pointer}`: asset {} changed since the bundle was written — \
                     expected sha256 {sha}, actual {actual}",
                    file.display(),
                    resolved.display()
                ),
            ));
        }
    }
    Ok(AssetRef {
        path: resolved,
        sha256: sha.to_string(),
    })
}

/// `--room` spelling: the anechoic switch or one of the Tier-A shoebox presets.
/// Mirrors the CLI's `parse_room_preset` so both loaders accept the same names.
fn parse_room_preset(text: &str) -> Result<Option<ShoeboxPreset>, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "anechoic" | "none" | "off" => Ok(None),
        // Pre-shoebox CLI alias; the shoebox parser names this room `theater`.
        "cinema-hall" => Ok(Some(ShoeboxPreset::TheaterStage)),
        other => ShoeboxPreset::parse(other).map(Some),
    }
}

fn check_radius_mm(file: &Path, pointer: &str, mm: f64) -> Result<(), BundleError> {
    // SABOTAGE (env-gated, test-only): skip the range guard so the sidecar
    // radius contract test proves the check is load-bearing.
    if sabotage().radius_skip {
        return Ok(());
    }
    if !(30.0..=150.0).contains(&mm) {
        return Err(err(
            file,
            pointer,
            BundleErrorClass::UnknownValue,
            format!("SOFA head radius must be in 30..=150 mm, got {mm} mm"),
        ));
    }
    Ok(())
}

fn err(
    file: &Path,
    pointer: &str,
    class: BundleErrorClass,
    msg: impl std::fmt::Display,
) -> BundleError {
    BundleError::new(class, format!("{}: `{pointer}`: {msg}", file.display()))
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Relative paths in a bundle resolve against the sidecar's own directory;
/// absolute paths are taken as-is. That keeps a bundle directory portable.
fn resolve(dir: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        dir.join(path)
    }
}

fn object<'a>(
    file: &Path,
    pointer: &str,
    value: &'a Value,
) -> Result<&'a Map<String, Value>, BundleError> {
    value.as_object().ok_or_else(|| {
        err(
            file,
            pointer,
            BundleErrorClass::WrongType,
            "must be a JSON object",
        )
    })
}

fn string<'a>(file: &Path, pointer: &str, value: &'a Value) -> Result<&'a str, BundleError> {
    value.as_str().ok_or_else(|| {
        err(
            file,
            pointer,
            BundleErrorClass::WrongType,
            "must be a string",
        )
    })
}

fn boolean(file: &Path, pointer: &str, value: &Value) -> Result<bool, BundleError> {
    value.as_bool().ok_or_else(|| {
        err(
            file,
            pointer,
            BundleErrorClass::WrongType,
            "must be true or false",
        )
    })
}

fn number(file: &Path, pointer: &str, value: &Value) -> Result<f64, BundleError> {
    value.as_f64().ok_or_else(|| {
        err(
            file,
            pointer,
            BundleErrorClass::WrongType,
            "must be a number",
        )
    })
}

/// Record every key the loader does not know under `pointer` as ignored.
fn count_unknown(
    pointer: &str,
    map: &Map<String, Value>,
    known: &[&str],
    ignored: &mut BTreeSet<String>,
) {
    for key in map.keys() {
        if !known.contains(&key.as_str()) {
            ignored.insert(if pointer.is_empty() {
                key.clone()
            } else {
                format!("{pointer}.{key}")
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_mode_vocabulary_is_exact() {
        assert_eq!(EngineMode::parse("plus"), Some(EngineMode::Plus));
        assert_eq!(EngineMode::parse("three-d"), Some(EngineMode::ThreeD));
        assert_eq!(EngineMode::parse("3d"), Some(EngineMode::ThreeD));
        assert_eq!(EngineMode::parse("reference"), None);
        assert_eq!(EngineMode::parse("Reference"), None);
        assert_eq!(EngineMode::parse("studio"), None);
        assert_eq!(EngineMode::Plus.renderer(), RendererMode::Plus);
        assert_eq!(EngineMode::ThreeD.renderer(), RendererMode::Plus);
        assert_eq!(EngineMode::Plus.as_str(), "plus");
        assert_eq!(EngineMode::ThreeD.as_str(), "three-d");
    }

    #[test]
    fn head_source_vocabulary_and_families() {
        assert_eq!(
            HeadSource::parse("measured-sofa"),
            Some(HeadSource::MeasuredSofa)
        );
        assert_eq!(HeadSource::parse("scan-bem"), Some(HeadSource::ScanBem));
        assert_eq!(HeadSource::parse("bogus"), None);
        assert!(HeadSource::Sofa.is_sofa() && HeadSource::MeasuredSofa.is_sofa());
        assert!(HeadSource::BemMesh.is_mesh() && HeadSource::ScanBem.is_mesh());
        assert!(!HeadSource::Papers.is_sofa() && !HeadSource::Papers.is_mesh());
    }

    #[test]
    fn plus_cfg_key_set_covers_the_personalization_fields() {
        let keys = plus_cfg_keys();
        for key in [
            "profile",
            "width",
            "atmosphere",
            "room_preset",
            "room_quality",
            "use_cuda",
            "cuda_tensor_precision",
            "sofa",
            "sofa_itd_radius_m",
            "sofa_source_radius_m",
            "masked_magls",
        ] {
            assert!(keys.contains(key), "missing `{key}` in {keys:?}");
        }
        // `nupola` is `#[serde(skip)]`: it is not a key a bundle can state.
        assert!(!keys.contains("nupola"));
    }

    /// The `custom` required set is `PlusCfg`'s serde shape minus the machine
    /// knobs: 30 serialized keys, 28 required. The exact counts are the
    /// tripwire — a field added to `PlusCfg` (or a `#[serde(skip)]` added to an
    /// existing one) must be a conscious schema decision, not a silent drift.
    /// `nupola` is serde-skipped, so it is in neither set.
    #[test]
    fn custom_required_keys_are_the_serde_shape_minus_the_machine_knobs() {
        let all = plus_cfg_keys();
        assert_eq!(all.len(), 30, "serialized PlusCfg keys: {all:?}");
        assert!(
            !all.contains("nupola"),
            "serde-skipped `nupola` leaked into the schema: {all:?}"
        );
        assert!(all.contains("use_cuda") && all.contains("cuda_tensor_precision"));

        let required = required_custom_keys();
        assert_eq!(required.len(), 28, "renderable keys: {required:?}");
        assert!(!required.contains("use_cuda") && !required.contains("cuda_tensor_precision"));

        // The set is exactly the serialized keys minus the two knobs: nothing
        // hand-maintained can disagree with serde.
        let expected: BTreeSet<String> = all
            .into_iter()
            .filter(|key| !is_machine_knob(key))
            .collect();
        assert_eq!(required, expected);
    }

    /// The conflict table is hand-classified, so every `PlusCfg` field must be a
    /// conscious decision: either it maps to a typed flag, or its conflict is
    /// proven through `head.sofa` / `room.*` / the nested atmosphere object.
    /// Without this, a field added to `PlusCfg` would silently lose conflict
    /// detection — a typed `--flag` and a bundle stating the same parameter
    /// would both apply.
    #[test]
    fn every_required_plus_key_is_mapped_or_explicitly_special() {
        // The table names only keys the serde shape actually has, and no id is
        // quoted twice.
        let serialized = plus_cfg_keys();
        let mut ids = BTreeSet::new();
        for (key, id) in PLUS_FLAGS {
            assert!(serialized.contains(*key), "mapping names non-field `{key}`");
            assert!(ids.insert(*id), "duplicate conflict id `{id}`");
        }

        let special: BTreeSet<&str> = SECTION_CHECKED_PLUS_KEYS.iter().copied().collect();
        assert_eq!(
            special.len(),
            SECTION_CHECKED_PLUS_KEYS.len(),
            "duplicate section-checked key"
        );
        for key in &special {
            assert!(
                serialized.contains(*key),
                "section-checked list names non-field `{key}`"
            );
            assert!(
                plus_flag_for(key).is_none(),
                "`{key}` is both mapped and section-checked"
            );
        }

        for key in required_custom_keys() {
            let mapped = plus_flag_for(&key).is_some();
            let section_checked = special.contains(key.as_str());
            assert!(
                mapped || section_checked,
                "`{key}` is required by `profile: custom` but neither maps to a typed flag nor \
                 is checked through its section; classify it in `PLUS_FLAGS` or \
                 `SECTION_CHECKED_PLUS_KEYS`"
            );
        }
    }

    /// The missing-key operand is pure set algebra over the reflected set: an
    /// empty snapshot misses all 28 keys in sorted order, a full serde snapshot
    /// misses none, and a snapshot stating only `profile` misses the other 27.
    #[test]
    fn missing_custom_keys_is_the_reflected_set_difference() {
        let required = required_custom_keys();
        let missing = missing_custom_keys(&required, &Map::new());
        assert_eq!(missing.len(), 28, "{missing:?}");
        assert!(
            missing.windows(2).all(|w| w[0] < w[1]),
            "sorted: {missing:?}"
        );
        assert!(missing.iter().any(|i| i == "profile"));

        let full = serde_json::to_value(PlusCfg::default()).expect("cfg serializes");
        let full = full.as_object().expect("JSON object").clone();
        assert!(missing_custom_keys(&required, &full).is_empty());

        let mut partial = Map::new();
        partial.insert("profile".to_string(), Value::String("custom".to_string()));
        let missing = missing_custom_keys(&required, &partial);
        assert_eq!(missing.len(), 27, "{missing:?}");
        assert!(!missing.iter().any(|i| i == "profile"));
    }

    #[test]
    fn explicit_sources_quote_the_typed_flag() {
        let explicit = ExplicitSources::new()
            .with("sofa", "--sofa")
            .with("mode", "--renderer");
        assert_eq!(explicit.flag("sofa"), Some("--sofa"));
        assert_eq!(explicit.flag("room"), None);
        let refused = refuse_conflict(&explicit, "sofa", "head.sofa").unwrap_err();
        assert_eq!(refused.class, BundleErrorClass::Conflict);
        assert!(
            refused
                .message
                .starts_with("--sofa and the bundle's `head.sofa`")
        );
        assert!(refuse_conflict(&explicit, "room", "room.preset").is_ok());
    }

    #[test]
    fn room_preset_spellings_match_the_cli() {
        assert_eq!(parse_room_preset("anechoic").unwrap(), None);
        assert_eq!(parse_room_preset("none").unwrap(), None);
        assert_eq!(parse_room_preset("off").unwrap(), None);
        assert_eq!(
            parse_room_preset("cinema-hall").unwrap(),
            Some(ShoeboxPreset::TheaterStage)
        );
        assert_eq!(
            parse_room_preset("musikverein").unwrap(),
            Some(ShoeboxPreset::Musikverein)
        );
        assert!(parse_room_preset("bogus").is_err());
        // "studio" is the Tier-A Studio Live Room, not the legacy ControlRoom.
        assert_eq!(
            parse_room_preset("studio").unwrap(),
            Some(ShoeboxPreset::StudioLiveRoom)
        );
    }

    /// Write one minimal `abras-profile/2` sidecar whose `engine` object is
    /// `mode` + an empty `plus_cfg` plus `extra`, then load it through the
    /// public entry point. The temp directory is removed afterwards; the
    /// bundle keeps only the path text and the parsed values.
    fn try_bundle_with_engine(tag: &str, extra: Value) -> Result<Bundle, BundleError> {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-profile-bundle-{tag}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let mut engine = Map::new();
        engine.insert("mode".into(), Value::String("plus".into()));
        engine.insert("plus_cfg".into(), Value::Object(Map::new()));
        let Value::Object(extra) = extra else {
            panic!("engine extras must be a JSON object");
        };
        engine.extend(extra);
        let doc = serde_json::json!({
            "schema": "abras-profile/2",
            "engine": Value::Object(engine),
        });
        let sidecar = dir.join("profile.json");
        std::fs::write(&sidecar, serde_json::to_string_pretty(&doc).unwrap())
            .expect("write sidecar");
        let result = load(&sidecar);
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    fn bundle_with_engine(tag: &str, extra: Value) -> Bundle {
        try_bundle_with_engine(tag, extra)
            .unwrap_or_else(|error| panic!("{tag}: {error:?} {}", error.message))
    }

    /// Parity with the daemon's `engine.xtc` projection tuple: the same block
    /// the daemon test uses parses to the same mode/span/dist/reg/bass/osd/
    /// hrir values, `bass_bypass: false` projects the CLI's 0 Hz, and the key
    /// is consumed rather than counted as ignored.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` drops the parse
    /// and counts `engine.xtc` as unknown, so this test reds.
    #[test]
    fn engine_xtc_projects_the_daemon_tuple_and_is_consumed() {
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
                    "hrir": "sphere"
                }
            }),
        );
        let xtc = bundle.xtc.expect("engine.xtc is parsed");
        assert_eq!(
            xtc,
            BundleXtc {
                mode: BundleXtcMode::Binaural,
                span_deg: 17.5,
                dist_m: 1.25,
                reg_beta: 0.035,
                bass_bypass: true,
                bass_hz: 90.0,
                osd: true,
                hrir: BundleXtcHrir::Sphere,
            }
        );
        assert_eq!(xtc.effective_bass_hz(), 90.0);
        assert!(
            !bundle.ignored.contains("engine.xtc"),
            "{:?}",
            bundle.ignored
        );
        assert!(bundle.check_engine_extensions_for_file_render().is_ok());

        let bundle = bundle_with_engine(
            "xtc-bass-off",
            serde_json::json!({"xtc": {"bass_bypass": false, "bass_hz": 90.0}}),
        );
        let xtc = bundle.xtc.expect("engine.xtc is parsed");
        assert!(!xtc.bass_bypass);
        assert_eq!(
            xtc.effective_bass_hz(),
            0.0,
            "bass_bypass false projects `--xtc-bass-hz 0`"
        );

        let bundle =
            bundle_with_engine("xtc-mode-off", serde_json::json!({"xtc": {"mode": "off"}}));
        assert_eq!(bundle.xtc.unwrap().mode, BundleXtcMode::Off);
    }

    /// The inactive/bit-exact VBE and Retinex states and `auto` routing are
    /// parsed and consumed, not reported as ignored; the file renderer accepts
    /// all of them without changing the render.
    #[test]
    fn engine_extensions_in_their_bit_exact_states_are_consumed() {
        let bundle = bundle_with_engine(
            "engine-inactive",
            serde_json::json!({
                "vbe": {"enable": false, "cutoff_hz": 90.0},
                "retinex": {"enable": true, "intensity": 0.0},
                "ambisonic_routing": "auto",
            }),
        );
        let vbe = bundle.vbe.as_ref().expect("engine.vbe is parsed");
        assert!(!vbe.is_active(), "enable false is the off state");
        let retinex = bundle.retinex.as_ref().expect("engine.retinex is parsed");
        assert!(!retinex.is_active(), "intensity 0 is the exact bypass");
        assert_eq!(bundle.ambisonic_routing.as_deref(), Some("auto"));
        for key in ["engine.vbe", "engine.retinex", "engine.ambisonic_routing"] {
            assert!(!bundle.ignored.contains(key), "{key}: {:?}", bundle.ignored);
        }
        bundle
            .check_engine_extensions_for_file_render()
            .expect("the bit-exact states are consumable");
    }

    /// Every state the file renderer can run is accepted, not refused: an
    /// active Retinex block (the file render has the mastering tail and the
    /// CLI projects it with `--retinex*` parity) and both concrete object-bus
    /// routes (`hoa7`, `bed-auto`) are consumable. The one value no consumer
    /// can run — an unknown routing token — is still refused with the accepted
    /// vocabulary, naming the key and the stated value.
    #[test]
    fn engine_extension_states_the_file_render_runs_are_accepted() {
        for (tag, extra) in [
            (
                "retinex-active",
                serde_json::json!({"retinex": {"enable": true}}),
            ),
            (
                "routing-hoa7",
                serde_json::json!({"ambisonic_routing": "hoa7"}),
            ),
            (
                "routing-bed",
                serde_json::json!({"ambisonic_routing": "bed-auto"}),
            ),
        ] {
            let bundle = bundle_with_engine(tag, extra);
            bundle
                .check_engine_extensions_for_file_render()
                .unwrap_or_else(|error| panic!("{tag}: {error}"));
        }

        // Every accepted route projects through the same typed vocabulary the
        // `--ambisonic-routing` flag uses.
        for (tag, token, want) in [
            (
                "routing-auto",
                "auto",
                crate::stages::AmbisonicRouting::Auto,
            ),
            (
                "routing-hoa7",
                "hoa7",
                crate::stages::AmbisonicRouting::Hoa7Binaural,
            ),
            (
                "routing-bed",
                "bed-auto",
                crate::stages::AmbisonicRouting::BedAuto,
            ),
        ] {
            let bundle = bundle_with_engine(tag, serde_json::json!({"ambisonic_routing": token}));
            assert_eq!(
                bundle.ambisonic_routing_for_file_render(),
                Some(want),
                "{tag}: `{token}` mapped wrong"
            );
        }

        // The active block keeps every field the `--retinex*` flags set; the
        // consumer projects this exact value onto `RenderCfg::retinex`.
        let stated = crate::retinex::RetinexCfg {
            enable: true,
            intensity: 0.6,
            bias: -0.25,
            max_boost_db: 7.0,
            detail_range_db: 11.0,
            silence_gate_db: -90.0,
        };
        let bundle = bundle_with_engine(
            "retinex-active-projected",
            serde_json::json!({
                "retinex": {
                    "enable": true,
                    "intensity": 0.6,
                    "bias": -0.25,
                    "max_boost_db": 7.0,
                    "detail_range_db": 11.0,
                    "silence_gate_db": -90.0,
                },
            }),
        );
        assert_eq!(bundle.retinex, Some(stated));
        assert_eq!(
            bundle.retinex_for_file_render(),
            Some(stated),
            "the stated block is projected whole"
        );

        // A stated-off block stays consumable and projects as the cold stage,
        // never as the defaults (which would arm it).
        let off = bundle_with_engine(
            "retinex-off",
            serde_json::json!({"retinex": {"enable": false, "intensity": 0.7}}),
        );
        assert_eq!(
            off.retinex_for_file_render().map(|retinex| retinex.enable),
            Some(false)
        );
        off.check_engine_extensions_for_file_render()
            .expect("the off state is consumable");

        let bundle = bundle_with_engine(
            "routing-unknown",
            serde_json::json!({"ambisonic_routing": "quadraphonic"}),
        );
        let error = bundle
            .check_engine_extensions_for_file_render()
            .expect_err("an unknown routing token must be refused");
        assert_eq!(error.class, BundleErrorClass::UnknownValue, "{error}");
        for needle in ["engine.ambisonic_routing", "quadraphonic"] {
            assert!(error.message.contains(needle), "{}", error.message);
        }
        assert!(error.message.contains("profile.json"), "{}", error.message);
    }

    /// An active `engine.vbe` block is applied, not refused: the file render
    /// has the mastering stage, so the loader keeps every field the equivalent
    /// `--vbe*` flags set and the consumer accepts the state. The live
    /// daemon's own contract (`abras-daemon-core` `check_bundle_vbe`) is
    /// separate and arms the same active block on its live tail.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_PROFILE_ENGINE_KEYS_IGNORE=1` drops the parse
    /// and counts `engine.vbe` as ignored, so this test reds.
    #[test]
    fn an_active_vbe_block_is_applied_with_flag_parity() {
        // The exact values the `--vbe*` flags set in
        // `profile_load_applies_engine_xtc_and_vbe` (abras-cli).
        let expected = crate::vbe::VbeCfg {
            enable: true,
            cutoff_hz: 90.0,
            amount: 0.8,
            original_bass: 0.6,
            drive_db: 3.0,
            decay_db_oct: 4.0,
            harmonics: 7,
            band_lo_oct: 0.8,
            band_hi_oct: 3.0,
            env_ms: 40.0,
            comp_threshold_db: -6.0,
            comp_ratio: 4.0,
            comp_knee_db: 8.0,
            comp_attack_ms: 3.0,
            comp_release_ms: 80.0,
            limit_db: -1.0,
            output_db: 2.0,
        };
        let bundle = bundle_with_engine(
            "vbe-active-applied",
            serde_json::json!({
                "vbe": {
                    "enable": true,
                    "cutoff_hz": 90.0,
                    "amount": 0.8,
                    "original_bass": 0.6,
                    "drive_db": 3.0,
                    "decay_db_oct": 4.0,
                    "harmonics": 7,
                    "band_lo_oct": 0.8,
                    "band_hi_oct": 3.0,
                    "env_ms": 40.0,
                    "comp_threshold_db": -6.0,
                    "comp_ratio": 4.0,
                    "comp_knee_db": 8.0,
                    "comp_attack_ms": 3.0,
                    "comp_release_ms": 80.0,
                    "limit_db": -1.0,
                    "output_db": 2.0,
                },
            }),
        );
        // Applied, not dropped: every field the `--vbe*` flags would set
        // survives, and the key is consumed rather than counted ignored.
        assert_eq!(
            bundle.vbe,
            Some(expected),
            "engine.vbe must project the --vbe* fields"
        );
        assert!(bundle.vbe.as_ref().unwrap().is_active());
        assert!(
            !bundle.ignored.contains("engine.vbe"),
            "{:?}",
            bundle.ignored
        );
        // The block is not the default, so a loader that "applied" defaults
        // could not pass the equality above.
        assert_ne!(expected, crate::vbe::VbeCfg::default());
        // The file renderer has the VBE tail stage and accepts the active
        // state; it must not refuse what it can run.
        bundle
            .check_engine_extensions_for_file_render()
            .expect("the file render applies engine.vbe with --vbe parity");
    }

    /// A stated sub-key the schema does not know is counted once with its
    /// dotted pointer, for every extension block.
    #[test]
    fn engine_extension_unknown_subkeys_are_counted_once() {
        let bundle = bundle_with_engine(
            "engine-unknown",
            serde_json::json!({
                "xtc": {"mode": "off", "future_knob": 1.0},
                "vbe": {"enable": false, "future_knob": true},
                "retinex": {"enable": false, "future_knob": "x"},
            }),
        );
        for key in [
            "engine.xtc.future_knob",
            "engine.vbe.future_knob",
            "engine.retinex.future_knob",
        ] {
            assert!(bundle.ignored.contains(key), "{key}: {:?}", bundle.ignored);
        }
        assert_eq!(
            bundle
                .ignored
                .iter()
                .filter(|key| key.ends_with("future_knob"))
                .count(),
            3,
            "{:?}",
            bundle.ignored
        );
    }

    /// Shape, vocabulary and range failures stay the loader's job, with the
    /// exact JSON pointer in the message.
    #[test]
    fn engine_extension_ranges_and_types_are_refused_at_load() {
        for (tag, extra, pointer) in [
            (
                "xtc-span",
                serde_json::json!({"xtc": {"span_deg": 61.0}}),
                "engine.xtc.span_deg",
            ),
            (
                "xtc-mode",
                serde_json::json!({"xtc": {"mode": "quad"}}),
                "engine.xtc.mode",
            ),
            (
                "vbe-amount",
                serde_json::json!({"vbe": {"enable": true, "amount": 2.0}}),
                "engine.vbe",
            ),
            (
                "retinex-intensity",
                serde_json::json!({"retinex": {"enable": true, "intensity": 1.5}}),
                "engine.retinex",
            ),
            (
                "routing-type",
                serde_json::json!({"ambisonic_routing": 3}),
                "engine.ambisonic_routing",
            ),
        ] {
            let error = try_bundle_with_engine(tag, extra)
                .expect_err("the engine block must be refused at load");
            assert!(
                error.message.contains(pointer),
                "{tag}: message `{}` does not name `{pointer}`",
                error.message
            );
        }
    }
}
