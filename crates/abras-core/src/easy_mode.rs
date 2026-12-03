//! Easy Mode Master core: questionnaire -> concrete profile settings.
//!
//! Specs (operator specification text, recorded in the team's working notes;
//! the release tree tracks no handoff documents): "Implementation spec — Easy
//! Mode Master (operator) — 15:53" and the FEC/DTF constants in "Implementation
//! spec — binaural transducer coupling, DTF bridge, HyprEQ port" sections A-C
//! and D.3/D.6.
//!
//! The mapping is pure except for explicit filesystem probes: `Path::is_dir`
//! on a requested scan **input** capture directory, and — only when a HUTUBS
//! corpus directory is supplied (`Questionnaire::hutubs_dir`) or resolved by
//! [`plan_steps`] — the installed-subject listing behind the default-fixture
//! fallback. A missing capture directory returns
//! [`EasyModeError::MissingScanDir`] carrying the path — never a silent fallback
//! to the default HRTF (rule 11).
//!
//! Every auto-chosen value is a [`Chosen`] carrying a one-line `auto_why` that
//! names the questionnaire answer that produced it; [`Chosen::with_override`]
//! (and the [`EasySettings::with_*`] helpers) replace the value while retaining
//! the original reason in the record.
//!
//! Mapping heuristics (each pinned by a unit test and a sabotage leg):
//!
//! | headphone class | FEC prior | DTF mode |
//! |---|---|---|
//! | open-back | unity free-air equivalent coupling (0 dB) | downstream KB5000_7 bridge |
//! | closed-back | +1.50 dB peak @ 7 kHz | downstream KB5000_7 bridge |
//! | IEM 711 | anti-resonance notch, 7.2-9.2 kHz | downstream KB5000_7 bridge |
//!
//! `DtfMode::StandaloneBaked` is never auto-selected: baking the correction
//! needs a shipped KB5000/DF_711 diffuse-field target curve
//! (`sofa::Regime2Config::base_target_df_db`), and this tree ships none
//! (wave-G decision 3). Only an explicit
//! [`EasySettings::with_dtf_mode`] override selects it, and the override reason
//! must name the target curve the caller supplies.
//!
//! The auto-selected downstream mode is also a build step: [`plan_steps`]
//! appends a [`PlanStep::DownstreamEq`] that runs the real CLI
//! `--downstream-eq kb5000_7` bridge on the bake's SOFA before room synthesis
//! consumes it, so the installed profile carries the bridged DTF instead of
//! claiming a bridge no step runs. The standalone baked mode folds its
//! correction into the bake itself and plans no bridge step.
//!
//! | content | small room | medium room | large room |
//! |---|---|---|---|
//! | games | GFDN | GFDN | GFDN |
//! | music | FDTD | FDTD | hybrid |
//! | movies | hybrid | hybrid | hybrid |
//!
//! `crate::easy_tuning` fills the sound-quality values the chain leaves open:
//! the Plus profile is `Studio` for games/music and `Cinema` for film; the
//! room-quality tier is `Production` wherever the chain runs the wave solver
//! (FDTD/hybrid) and `Preview` for GFDN. Film enables the upmixer by content
//! rule; games and music enable it when a non-anechoic room is planned,
//! because Plus passes a 2.0 input through `MASK_STEREO` untouched and the
//! room convolution would otherwise never run on a stereo source
//! ([`crate::easy_tuning::room_bed_upgrade_for`]). [`EasySettings::cli_args`]
//! projects the bundle onto the exact `abras` flags, so the same settings are
//! reachable from the CLI.
//!
//! # Best-measurement selection
//!
//! Without a scan, a supplied [`MeasuredIr`] is analysed by
//! [`crate::room::estimate::estimate_room`] (ISO 3382-1 T30 via the shared
//! Lundeby/Chu decay estimator); [`crate::room::estimate::pick_measurement`]
//! then ranks [`crate::room::estimate::builtin_measurement_candidates_in`] for
//! the questionnaire's corpus directory by RT60 distance, size-class agreement
//! and content fit. The candidate id maps back into the profile:
//! `hutubs/pp52` is [`HrtfSource::DefaultPp52`], any other `hutubs/ppN` is
//! [`HrtfSource::HutubsPick`], and a `preset/...` id selects the
//! [`RoomPreset`]. The estimate's `size_class` refines the questionnaire room
//! answer, and the **refined** room drives both the renderer chain and
//! [`PlanStep::RoomSynthesis`] (never the unrefined answer).
//!
//! With no measured IR the spec default is HUTUBS pp52 when it is installed;
//! otherwise [`default_hrtf_source`] resolves an installed subject and records
//! why. A scan and a measured IR together are refused as ambiguous; a scan
//! always means the personalized photos path.
//!
//! # HRTF fixture preflight
//!
//! A fixture-backed source ([`HrtfSource::DefaultPp52`] or
//! [`HrtfSource::HutubsPick`]) needs
//! `ppN_HRIRs_measured_uncompressed.sofa` in the HUTUBS corpus. The corpus
//! directory is the questionnaire's `hutubs_dir` when set, else
//! [`HUTUBS_SUBSET_DIR_ENV`], else `$HOME/.cache/abras-papers/validation/hutubs`.
//! The spec default is pp52 **when installed**; when it is absent but another
//! measured subject is installed, [`default_hrtf_source`] selects that subject
//! and records the reason — a resolved corpus never silently demands a file it
//! does not have. A missing file is
//! [`EasyModeError::MissingHrtfFixture`] carrying the exact path; with no
//! resolved corpus directory the preflight fails rather than probing a
//! CWD-relative name, so nothing skips or substitutes a subject silently
//! (rule 11). `plan()` preflights only when the questionnaire supplies a
//! directory, so the mapping does not depend on a corpus being installed;
//! [`plan_steps`] resolves [`HUTUBS_SUBSET_DIR_ENV`] / the shared cache, applies
//! the same default-subject fallback, and always preflights before step 0.
//!
//! # Executor work-directory convention
//!
//! The executor (CLI/GUI) owns one work directory per build, creates it before
//! step 0, and owns its lifetime. Steps exchange only typed [`StepArtifact`]s
//! at the fixed relative paths in [`WorkDir`]: `scan/`, `hrtf/baked.sofa`
//! (rewritten bridged by [`PlanStep::DownstreamEq`] in downstream mode),
//! `room/brir.wav`, `profile/`, `verify/report.json`, `run/abras-pipewire.sock`.
//! [`PlanStep::inputs`]
//! names the artifacts a step must find and [`PlanStep::outputs`] what it must
//! leave behind, so no later step recomputes an earlier step's path; the
//! [`StepOutcome`] returned for each step carries what it produced.
//!
//! # Live playback (Linux PipeWire)
//!
//! On [`Platform::LinuxPipewire`], [`plan_steps`] appends a
//! [`PlanStep::LivePlayback`] after `verify` and before the terminal `ready`
//! marker. The step **dry-runs by default**: it names the exact
//! `abras-pipewire --connect --ipc-socket … --bundle …` command and the
//! readiness contract, and starts nothing until the operator opts in
//! ([`Questionnaire::live_playback`], or an
//! [`EasySettings::with_live_playback`] override). The step starts a dedicated
//! audition daemon on the work directory's own socket
//! ([`WorkDir::daemon_socket`]), never the operator's system daemon. When
//! `abras-pipewire` cannot be resolved ([`PIPEWIRE_BIN_ENV`] first, then PATH),
//! the step carries the stated reason and [`run_plan`] reports it as skipped
//! without dispatching it. An executor may only report the daemon ready after
//! the daemon itself answered `state` and reported its build facts
//! (`tracking.ready`); a start that fails or times out is a typed
//! [`StepError`], never a silent success. Windows live playback is a separate
//! WASAPI workstream, so no `LivePlayback` step is planned there.

use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::room::estimate::{
    MeasurementCandidate, RoomEstimate, RoomSizeClass, builtin_measurement_candidates_in,
    estimate_room, pick_measurement,
};
use crate::room::{RoomPreset, RoomQuality};
use crate::upmix::{UpmixLayout, UpmixMode};

/// Transducer coupling class (FEC/DTF spec section A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadphoneClass {
    OpenBack,
    ClosedBack,
    Iem711,
}

impl HeadphoneClass {
    /// Human-readable label used in the provenance strings.
    pub fn label(self) -> &'static str {
        match self {
            Self::OpenBack => "open-back",
            Self::ClosedBack => "closed-back",
            Self::Iem711 => "IEM (711)",
        }
    }
}

/// Primary content the profile is built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Content {
    Games,
    Music,
    Movies,
}

impl Content {
    /// Human-readable label used in the provenance strings.
    pub fn label(self) -> &'static str {
        match self {
            Self::Games => "games",
            Self::Music => "music",
            Self::Movies => "movies",
        }
    }
}

/// Whether the user already has a photogrammetric capture to drive the scan
/// pipeline, or must start from a measured default HRTF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanAvailability {
    /// The user's scan **input** capture directory (the frames/metadata handed
    /// to `abras-scan`), validated by existence. It is not the scan output:
    /// [`PlanStep::Scan`] takes it as a parameter and writes its
    /// `StepArtifact::ScanCapture` to the executor's work directory.
    Scanned(PathBuf),
    None,
}

/// Optional measured room impulse response supplied by the user for
/// best-measurement selection.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredIr {
    /// Mono impulse response samples.
    pub samples: Vec<f32>,
    /// Sample rate of `samples`, in Hz.
    pub sample_rate_hz: u32,
}

/// Room-size answer, used to pick the renderer chain together with content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomClass {
    Small,
    Medium,
    Large,
}

impl RoomClass {
    /// Human-readable label used in the provenance strings.
    pub fn label(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }
}

/// The wizard answer and the room-parameter estimator
/// (`crate::room::estimate`) share one room-size vocabulary, so a measured IR
/// can refine the questionnaire answer without a translation table.
impl From<RoomClass> for crate::room::estimate::RoomSizeClass {
    fn from(room: RoomClass) -> Self {
        match room {
            RoomClass::Small => Self::Small,
            RoomClass::Medium => Self::Medium,
            RoomClass::Large => Self::Large,
        }
    }
}

impl From<crate::room::estimate::RoomSizeClass> for RoomClass {
    fn from(size: crate::room::estimate::RoomSizeClass) -> Self {
        match size {
            crate::room::estimate::RoomSizeClass::Small => Self::Small,
            crate::room::estimate::RoomSizeClass::Medium => Self::Medium,
            crate::room::estimate::RoomSizeClass::Large => Self::Large,
        }
    }
}

/// Platform the profile will be installed on. Consumed by the GUI/dispatch
/// slice (PipeWire sink vs WASAPI shared mode vs offline bake); the pure
/// mapping here does not branch on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    LinuxPipewire,
    WindowsWasapi,
    Offline,
}

impl Platform {
    /// Human-readable label used in plan parameters and provenance strings.
    pub fn label(self) -> &'static str {
        match self {
            Self::LinuxPipewire => "Linux PipeWire",
            Self::WindowsWasapi => "Windows WASAPI",
            Self::Offline => "offline",
        }
    }
}

/// DTF output mode (FEC/DTF spec section D.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtfMode {
    /// `--downstream-eq kb5000_7`: emit the KB5000-bridged DTF; the final
    /// Harman convolution stays downstream (mpv `ir.wav` / PipeWire).
    DownstreamKb5000,
    /// `--headphone <model>`: bake the correction into the HRIR/BRIR at
    /// startup; no external IR file.
    StandaloneBaked,
}

impl DtfMode {
    /// Human-readable label used in the provenance strings.
    pub fn label(self) -> &'static str {
        match self {
            Self::DownstreamKb5000 => "downstream KB5000_7 bridge",
            Self::StandaloneBaked => "standalone baked correction",
        }
    }
}

/// Room renderer chain chosen by content + room size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererChain {
    Gfdn,
    Fdtd,
    Hybrid,
}

impl RendererChain {
    /// Every chain, in display order.
    pub const ALL: [Self; 3] = [Self::Gfdn, Self::Fdtd, Self::Hybrid];

    /// Human-readable label used in the provenance strings.
    pub fn label(self) -> &'static str {
        match self {
            Self::Gfdn => "GFDN",
            Self::Fdtd => "FDTD",
            Self::Hybrid => "hybrid (FDTD early + GFDN late)",
        }
    }

    /// The DSP route this chain executes in the room-synthesis step.
    ///
    /// This is the single mapping the executor matches on: a variant that
    /// names no route cannot exist, so a chain label can never describe a path
    /// the backend does not run.
    #[must_use]
    pub fn dsp_route(self) -> RoomDspRoute {
        match self {
            Self::Gfdn => RoomDspRoute::GfdnLateField,
            Self::Fdtd => RoomDspRoute::FdtdEarlyField,
            Self::Hybrid => RoomDspRoute::FdtdEarlyPlusGfdnTail,
        }
    }

    /// Exact call site [`Self::dsp_route`] executes, for provenance strings.
    #[must_use]
    pub fn entry_point(self) -> &'static str {
        match self {
            Self::Gfdn => "room::fdn::gfdn::Gfdn::ir",
            Self::Fdtd => "plus::KernelBank::synthesize_direct_early_cached_with_heights_measured",
            Self::Hybrid => "plus::KernelBank::synthesize_cached_with_heights_measured",
        }
    }
}

/// The engine composition a [`RendererChain`] executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomDspRoute {
    /// Grouped-FDN late field plus the measured direct path; no wave solve.
    GfdnLateField,
    /// FDTD early field only; the synthetic late tail is skipped.
    FdtdEarlyField,
    /// FDTD early field plus the GFDN late tail (the full hybrid bank).
    FdtdEarlyPlusGfdnTail,
}

impl RoomDspRoute {
    /// Human-readable route description for the step status line.
    pub fn label(self) -> &'static str {
        match self {
            Self::GfdnLateField => "GFDN late field + measured direct path",
            Self::FdtdEarlyField => "FDTD early field only (no synthetic late tail)",
            Self::FdtdEarlyPlusGfdnTail => "FDTD early field + GFDN late tail",
        }
    }
}

/// HRTF source chosen from scan availability.
///
/// The scan variant names the **artifact**, not a path: the questionnaire's
/// input capture directory is a [`PlanStep::Scan`] parameter, and the bake
/// consumes the `StepArtifact::ScanCapture` the scan step leaves in the
/// executor's work directory. This keeps one identity for the scan product
/// (artifact) instead of mixing the input path and the output path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HrtfSource {
    /// Personalized HRTF from the scan output artifact (`ScanCapture`).
    ScanCapture,
    /// Spec default when no scan exists: HUTUBS pp52.
    DefaultPp52,
    /// Best-matching HUTUBS subject from the measured-IR refinement
    /// (`room/estimate::pick_measurement`). The subject is the `ppN` token of
    /// the winning `hutubs/ppN` candidate; it is validated before any join.
    HutubsPick { subject: String },
}

impl HrtfSource {
    /// Human-readable label used in provenance strings and plan parameters.
    pub fn label(&self) -> String {
        match self {
            Self::ScanCapture => "scan output (work/scan)".to_string(),
            Self::DefaultPp52 => "default HUTUBS pp52".to_string(),
            Self::HutubsPick { subject } => format!("HUTUBS pick {subject}"),
        }
    }
}

/// Re-export of the canonical transducer-coupling prior
/// ([`crate::hptf::fec::FecPrior`]).
///
/// Easy Mode deliberately defines no second `FecPrior`: the HRTF bake and the
/// SOFA regime-2 target consume `hptf::fec::FecPrior` directly, so a look-alike
/// type here would fail to type-check against that wiring or, worse, be
/// converted by hand and drift. Executor wiring must import
/// `hptf::fec::FecPrior` (this alias names the same type).
pub use crate::hptf::fec::FecPrior;
use crate::hptf::fec::Iem711Params;

/// Label of the headphone class a [`FecPrior`] is applied for, used in plan
/// parameters and provenance strings. `FecPrior` is an enum without a class
/// tag; Easy Mode knows the class from the questionnaire answer.
#[must_use]
pub fn fec_prior_label(prior: &FecPrior) -> &'static str {
    match prior {
        FecPrior::OpenBack => HeadphoneClass::OpenBack.label(),
        FecPrior::ClosedBack => HeadphoneClass::ClosedBack.label(),
        FecPrior::Iem711(_) => HeadphoneClass::Iem711.label(),
    }
}

/// A value chosen by the wizard plus its provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct Chosen<T> {
    /// The value currently in force.
    pub value: T,
    /// Why the auto-mapper chose the original value. Never overwritten by an
    /// override, so the record keeps the original reason.
    pub auto_why: String,
    /// Why a later override replaced `value`; `None` for an auto pick.
    pub override_why: Option<String>,
}

impl<T> Chosen<T> {
    /// Build an auto-chosen value with its provenance.
    pub fn auto(value: T, why: impl Into<String>) -> Self {
        Self {
            value,
            auto_why: why.into(),
            override_why: None,
        }
    }

    /// Replace the value, keeping the original auto reason in the record.
    pub fn with_override(&self, value: T, why: impl Into<String>) -> Self {
        Self {
            value,
            auto_why: self.auto_why.clone(),
            override_why: Some(why.into()),
        }
    }

    /// The reason currently in force (override if set, else the auto reason).
    pub fn why(&self) -> &str {
        self.override_why.as_deref().unwrap_or(&self.auto_why)
    }
}

/// What the optional measured IR contributed: the room estimate and the
/// measurement/preset `pick_measurement` selected for it.
#[derive(Clone, Debug, PartialEq)]
pub struct RoomRefinement {
    /// RT60 / reverberation / size-class / confidence estimated from the IR.
    pub estimate: RoomEstimate,
    /// Winning candidate from the supplied candidate list.
    pub candidate: MeasurementCandidate,
}

/// How the listener actually hears the result — the one answer that decides
/// whether a transaural canceller belongs in the chain at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ListeningSetup {
    /// Headphones: the binaural render is the deliverable; no canceller.
    #[default]
    Headphones,
    /// Two desk speakers: the same render through the XTC stage, so each
    /// speaker cancels at the opposite ear instead of both arriving at both.
    DeskSpeakers,
}

impl ListeningSetup {
    pub const ALL: [Self; 2] = [Self::Headphones, Self::DeskSpeakers];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Headphones => "Headphones",
            Self::DeskSpeakers => "Two desk speakers",
        }
    }

    /// Stable token for the provenance log and the GUI.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Headphones => "headphones",
            Self::DeskSpeakers => "desk-speakers",
        }
    }

    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "headphones" | "headphone" => Some(Self::Headphones),
            "desk-speakers" | "desk_speakers" | "speakers" => Some(Self::DeskSpeakers),
            _ => None,
        }
    }
}

/// The speaker answer as render settings: the canceller's geometry and the
/// bass bypass, with the mode implied by [`ListeningSetup`] (`--xtc`, the
/// binaural path — Easy Mode always builds the full binaural render first).
///
/// The defaults are the core's: 20° half-span at 0.9 m, Tikhonov β 0.02 and
/// the 120 Hz LR4 bass bypass. They are stated here, not read from a `Default`
/// impl, so the provenance row can say exactly what was planned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EasyXtc {
    /// Whether the canceller runs at all.
    pub enabled: bool,
    /// Speaker half-span, degrees.
    pub span_deg: f64,
    /// Head-centre to speaker distance, metres.
    pub dist_m: f64,
    /// Tikhonov regularization.
    pub reg_beta: f64,
    /// LR4 bass-bypass corner, Hz.
    pub bass_hz: f64,
}

impl Default for EasyXtc {
    fn default() -> Self {
        Self {
            enabled: false,
            span_deg: 20.0,
            dist_m: 0.9,
            reg_beta: 0.02,
            bass_hz: 120.0,
        }
    }
}

/// The profile produced by the wizard.
#[derive(Clone, Debug, PartialEq)]
pub struct EasySettings {
    /// Transducer-coupling prior from the headphone class.
    pub fec_prior: Chosen<FecPrior>,
    /// DTF output mode from the headphone class.
    pub dtf_mode: Chosen<DtfMode>,
    /// Plus acoustic profile from the content answer: `Studio` for games and
    /// music, `Cinema` for film ([`crate::easy_tuning::plus_profile_for`]).
    pub plus_profile: Chosen<crate::plus::PlusProfile>,
    /// Room renderer chain from content + room size.
    pub renderer_chain: Chosen<RendererChain>,
    /// Wave-solver fidelity tier from the renderer chain: `Production` where
    /// FDTD runs, `Preview` for the GFDN chain
    /// ([`crate::easy_tuning::room_quality_for`]).
    pub room_quality: Chosen<RoomQuality>,
    /// HRTF source from scan availability or the measured-IR refinement.
    pub hrtf_source: Chosen<HrtfSource>,
    /// Room preset from the engineering prior, or from a `preset/...`
    /// measurement candidate when the measured-IR refinement selected one.
    /// On the no-measured-IR path the preset is the winner of the measured
    /// perceptual preference ranking ([`crate::perceptual_pref`]).
    pub room_preset: Chosen<RoomPreset>,
    /// Measured perceptual preference over the room chains: the ranking, its
    /// per-proxy measurements and the plain-language provenance row. Present
    /// only when no measured IR supplied an authoritative room measurement;
    /// a measured IR is never overridden by the synthetic fixture.
    pub perceptual_preference: Option<Chosen<crate::perceptual_pref::PreferenceRanking>>,
    /// Speaker setup: the transaural canceller is planned only for two desk
    /// speakers ([`ListeningSetup::DeskSpeakers`]).
    pub xtc: Chosen<EasyXtc>,
    /// Whether the 2.0 -> surround upmixer runs. Film enables it by content
    /// rule ([`crate::easy_tuning::upmix_enable_for`]); games and music enable
    /// it when a non-anechoic room is planned, because the room convolution
    /// never runs on a 2.0 input without the bed
    /// ([`crate::easy_tuning::room_bed_upgrade_for`]).
    pub upmix_enable: Chosen<bool>,
    /// Upmix engine mode; inert (`Legacy`) when the upmixer is off.
    pub upmix_mode: Chosen<UpmixMode>,
    /// Upmix speaker bed; recorded even when the upmixer is off.
    pub upmix_layout: Chosen<UpmixLayout>,
    /// Whether the plan starts the audition daemon after the build; `false`
    /// keeps [`PlanStep::LivePlayback`] in dry-run mode.
    pub live_playback: Chosen<bool>,
    /// Present only when the questionnaire supplied a [`MeasuredIr`]; carries
    /// the estimate's `size_class` into [`PlanStep::RoomSynthesis`].
    pub room_refinement: Option<Chosen<RoomRefinement>>,
}

impl EasySettings {
    /// Override the FEC prior, keeping the auto reason in the record.
    pub fn with_fec_prior(&self, value: FecPrior, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.fec_prior = self.fec_prior.with_override(value, why);
        next
    }

    /// Override the DTF mode, keeping the auto reason in the record.
    pub fn with_dtf_mode(&self, value: DtfMode, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.dtf_mode = self.dtf_mode.with_override(value, why);
        next
    }

    /// Override the Plus acoustic profile, keeping the auto reason in the record.
    pub fn with_plus_profile(
        &self,
        value: crate::plus::PlusProfile,
        why: impl Into<String>,
    ) -> Self {
        let mut next = self.clone();
        next.plus_profile = self.plus_profile.with_override(value, why);
        next
    }

    /// Override the renderer chain, keeping the auto reason in the record.
    pub fn with_renderer_chain(&self, value: RendererChain, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.renderer_chain = self.renderer_chain.with_override(value, why);
        next
    }

    /// Override the room-quality tier, keeping the auto reason in the record.
    pub fn with_room_quality(&self, value: RoomQuality, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.room_quality = self.room_quality.with_override(value, why);
        next
    }

    /// Override the HRTF source, keeping the auto reason in the record.
    pub fn with_hrtf_source(&self, value: HrtfSource, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.hrtf_source = self.hrtf_source.with_override(value, why);
        next
    }

    /// Override the room preset, keeping the auto reason in the record.
    pub fn with_room_preset(&self, value: RoomPreset, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.room_preset = self.room_preset.with_override(value, why);
        next
    }

    /// Override the speaker setup, keeping the auto reason in the record.
    pub fn with_xtc(&self, value: EasyXtc, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.xtc = self.xtc.with_override(value, why);
        next
    }

    /// Override the upmix switch, keeping the auto reason in the record.
    pub fn with_upmix_enable(&self, value: bool, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.upmix_enable = self.upmix_enable.with_override(value, why);
        next
    }

    /// Override the upmix engine mode, keeping the auto reason in the record.
    pub fn with_upmix_mode(&self, value: UpmixMode, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.upmix_mode = self.upmix_mode.with_override(value, why);
        next
    }

    /// Override the upmix speaker bed, keeping the auto reason in the record.
    pub fn with_upmix_layout(&self, value: UpmixLayout, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.upmix_layout = self.upmix_layout.with_override(value, why);
        next
    }

    /// Opt in to (or out of) live playback after the build, keeping the auto
    /// reason in the record.
    pub fn with_live_playback(&self, value: bool, why: impl Into<String>) -> Self {
        let mut next = self.clone();
        next.live_playback = self.live_playback.with_override(value, why);
        next
    }

    /// Every auto-chosen value and its reason in force, in a stable order.
    ///
    /// This is the record the executor logs ("choices are logged"): each row
    /// is `(field, "<value>: <why>")`, where the why is the override reason
    /// when one was set and the original auto reason otherwise. The measured
    /// refinement row is present only when a measured IR drove the profile.
    #[must_use]
    pub fn provenance(&self) -> Vec<(&'static str, String)> {
        // SABOTAGE (env-gated, test-only): log the original auto reason and
        // ignore overrides, so the override assertions go red.
        let reason = |override_why: Option<&str>, auto_why: &str| -> String {
            if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_PROVENANCE") {
                return auto_why.to_string();
            }
            override_why.unwrap_or(auto_why).to_string()
        };
        let mut rows = vec![
            (
                "fec_prior",
                format!(
                    "{}: {}",
                    fec_prior_label(&self.fec_prior.value),
                    reason(
                        self.fec_prior.override_why.as_deref(),
                        &self.fec_prior.auto_why
                    )
                ),
            ),
            (
                "dtf_mode",
                format!(
                    "{}: {}",
                    self.dtf_mode.value.label(),
                    reason(
                        self.dtf_mode.override_why.as_deref(),
                        &self.dtf_mode.auto_why
                    )
                ),
            ),
            (
                "plus_profile",
                format!(
                    "{}: {}",
                    self.plus_profile.value.display_name(),
                    reason(
                        self.plus_profile.override_why.as_deref(),
                        &self.plus_profile.auto_why
                    )
                ),
            ),
            (
                "renderer_chain",
                format!(
                    "{}: {}",
                    self.renderer_chain.value.label(),
                    reason(
                        self.renderer_chain.override_why.as_deref(),
                        &self.renderer_chain.auto_why
                    )
                ),
            ),
            (
                "room_quality",
                format!(
                    "{}: {}",
                    self.room_quality.value.label(),
                    reason(
                        self.room_quality.override_why.as_deref(),
                        &self.room_quality.auto_why
                    )
                ),
            ),
            (
                "hrtf_source",
                format!(
                    "{}: {}",
                    self.hrtf_source.value.label(),
                    reason(
                        self.hrtf_source.override_why.as_deref(),
                        &self.hrtf_source.auto_why
                    )
                ),
            ),
            (
                "room_preset",
                format!(
                    "{}: {}",
                    self.room_preset.value.label(),
                    reason(
                        self.room_preset.override_why.as_deref(),
                        &self.room_preset.auto_why
                    )
                ),
            ),
        ];
        if let Some(preference) = &self.perceptual_preference {
            rows.push((
                "perceptual_preference",
                format!(
                    "{}: {}",
                    preference.value.winner().candidate.label(),
                    reason(preference.override_why.as_deref(), &preference.auto_why)
                ),
            ));
        }
        rows.extend([
            (
                "xtc",
                format!(
                    "{}: {}",
                    if self.xtc.value.enabled {
                        format!(
                            "on (two desk speakers, ±{:.0}° at {:.2} m, β {:.2}, {:.0} Hz LR4 \
                             bass bypass)",
                            self.xtc.value.span_deg,
                            self.xtc.value.dist_m,
                            self.xtc.value.reg_beta,
                            self.xtc.value.bass_hz
                        )
                    } else {
                        "off (headphones)".to_string()
                    },
                    reason(self.xtc.override_why.as_deref(), &self.xtc.auto_why)
                ),
            ),
            (
                "upmix_enable",
                format!(
                    "{}: {}",
                    if self.upmix_enable.value { "on" } else { "off" },
                    reason(
                        self.upmix_enable.override_why.as_deref(),
                        &self.upmix_enable.auto_why
                    )
                ),
            ),
            (
                "upmix_mode",
                format!(
                    "{}: {}",
                    crate::easy_tuning::upmix_mode_flag(self.upmix_mode.value),
                    reason(
                        self.upmix_mode.override_why.as_deref(),
                        &self.upmix_mode.auto_why
                    )
                ),
            ),
            (
                "upmix_layout",
                format!(
                    "{}: {}",
                    crate::easy_tuning::upmix_layout_flag(self.upmix_layout.value),
                    reason(
                        self.upmix_layout.override_why.as_deref(),
                        &self.upmix_layout.auto_why
                    )
                ),
            ),
            (
                "live_playback",
                format!(
                    "{}: {}",
                    if self.live_playback.value {
                        "start after the build"
                    } else {
                        "dry run"
                    },
                    reason(
                        self.live_playback.override_why.as_deref(),
                        &self.live_playback.auto_why
                    )
                ),
            ),
        ]);
        if let Some(refinement) = &self.room_refinement {
            // The value is the measured room the refinement selected (RT60,
            // size class and winning candidate), not only the reason; the why
            // follows it on the same line like every other row.
            rows.push((
                "room_measurement",
                format!(
                    "RT60 {:.3} s, {:?}, `{}`: {}",
                    refinement.value.estimate.rt60_s,
                    refinement.value.estimate.size_class,
                    refinement.value.candidate.id,
                    refinement.why()
                ),
            ));
        }
        rows
    }

    /// The exact `abras` command-line flags that reproduce this profile
    /// bundle on the CLI surface, in a stable order.
    ///
    /// Every field that has a CLI flag is projected: the Plus profile
    /// (`--plus-profile`), the head model (`--sofa`), the room preset
    /// (`--room`), the wave-solver tier (`--room-quality`) and the upmix
    /// triple (`--upmix`, `--upmix-mode`, `--upmix-layout`). The FEC prior and
    /// DTF mode are not render flags: they live in the downstream KB5000_7
    /// bridge, and the bake/plan steps carry them. `sofa` is the baked SOFA
    /// the Easy Mode build writes, which is the head the bundle installs.
    #[must_use]
    pub fn cli_args(&self, sofa: &Path) -> Vec<String> {
        let mut args = vec![
            "--mode".to_string(),
            "plus".to_string(),
            "--plus-profile".to_string(),
            crate::easy_tuning::plus_profile_flag(self.plus_profile.value).to_string(),
            "--sofa".to_string(),
            sofa.display().to_string(),
            "--room".to_string(),
            self.room_preset.value.as_str().to_string(),
        ];
        // The CLI refuses `--room-quality` without a room; an Anechoic
        // override leaves the tier inert, so the projection omits the flag
        // rather than emitting a command line the CLI rejects.
        if self.room_preset.value != RoomPreset::Anechoic {
            args.push("--room-quality".to_string());
            args.push(self.room_quality.value.as_str().to_string());
        }
        args.push("--upmix-mode".to_string());
        args.push(crate::easy_tuning::upmix_mode_flag(self.upmix_mode.value).to_string());
        args.push("--upmix-layout".to_string());
        args.push(crate::easy_tuning::upmix_layout_flag(self.upmix_layout.value).to_string());
        if self.upmix_enable.value {
            args.push("--upmix".to_string());
        }
        // The canceller is a mode, not a knob: `--xtc` alone, then the four
        // flags the CLI refuses without it. The plain-stereo `--xtc-stereo`
        // mode is never planned here — Easy Mode's input is always the full
        // binaural render.
        if self.xtc.value.enabled {
            args.push("--xtc".to_string());
            args.push("--xtc-span-deg".to_string());
            args.push(format!("{}", self.xtc.value.span_deg));
            args.push("--xtc-dist-m".to_string());
            args.push(format!("{}", self.xtc.value.dist_m));
            args.push("--xtc-reg-beta".to_string());
            args.push(format!("{}", self.xtc.value.reg_beta));
            args.push("--xtc-bass-hz".to_string());
            args.push(format!("{}", self.xtc.value.bass_hz));
        }
        args
    }
}

/// The answers the wizard collects.
///
/// `#[non_exhaustive]`: answers are added behind this type over time, and
/// external callers must start from [`Questionnaire::default`] and assign the
/// fields they mean to answer, so a new answer never silently defaults in a
/// caller's struct literal.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Questionnaire {
    /// Headphone coupling class.
    pub headphone: HeadphoneClass,
    /// Primary content.
    pub content: Content,
    /// Whether a scan capture already exists.
    pub scan: ScanAvailability,
    /// Room size.
    pub room: RoomClass,
    /// Install platform (consumed by the dispatch slice, not by the mapping).
    pub platform: Platform,
    /// How the result will be heard. `Headphones` (the default) plans the
    /// binaural render alone; `DeskSpeakers` adds the transaural canceller.
    pub listening: ListeningSetup,
    /// Optional measured room IR for the no-scan best-measurement path.
    pub measured_ir: Option<MeasuredIr>,
    /// HUTUBS corpus directory (`ppN_HRIRs_measured_uncompressed.sofa`).
    /// `None` keeps `plan()` pure; `plan_steps` resolves
    /// [`HUTUBS_SUBSET_DIR_ENV`] and the shared cache instead.
    pub hutubs_dir: Option<PathBuf>,
    /// `hptf.target_curve`: the operator-supplied diffuse-field knot file a
    /// [`DtfMode::StandaloneBaked`] plan bakes against. `None` keeps
    /// [`plan_steps`] refusing that mode with a typed error naming the key; no
    /// target curve is ever fabricated.
    pub hptf_target: Option<PathBuf>,
    /// Opt in to live playback after the build. `false` (the default) keeps
    /// the [`PlanStep::LivePlayback`] step in dry-run mode: the plan prints
    /// the daemon command and starts nothing.
    pub live_playback: bool,
    /// `abras-pipewire` program the live-playback step starts. `None` resolves
    /// [`PIPEWIRE_BIN_ENV`] and then PATH in [`plan_steps`]; `Some` pins the
    /// exact program (tests, packaged installs) and is probed for
    /// executability before step 0.
    pub pipewire_bin: Option<PathBuf>,
}

impl Default for Questionnaire {
    fn default() -> Self {
        Self {
            // Spec A.1: open-back free-air coupling is the reference case.
            headphone: HeadphoneClass::OpenBack,
            content: Content::Music,
            scan: ScanAvailability::None,
            room: RoomClass::Medium,
            platform: Platform::LinuxPipewire,
            listening: ListeningSetup::Headphones,
            measured_ir: None,
            hutubs_dir: None,
            hptf_target: None,
            live_playback: false,
            pipewire_bin: None,
        }
    }
}

/// A loud Easy Mode failure. There is deliberately no variant that silently
/// substitutes the default HRTF for a requested scan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EasyModeError {
    /// A scan was requested but the capture directory does not exist.
    MissingScanDir { path: PathBuf },
    /// The capture path exists but is not a directory.
    ScanPathNotDir { path: PathBuf },
    /// A fixture-backed HRTF source needs a HUTUBS corpus file that is missing.
    MissingHrtfFixture { path: PathBuf },
    /// A `HutubsPick` subject is not a bare `ppN` token, so joining it to the
    /// corpus directory could escape that directory.
    InvalidHutubsSubject { subject: String },
    /// [`DtfMode::StandaloneBaked`] needs the operator-supplied diffuse-field
    /// target curve named by `key`; none is configured and none is fabricated.
    MissingHptfTarget { key: &'static str },
    /// The configured `hptf.target_curve` cannot be read or parsed.
    InvalidHptfTarget { path: PathBuf, reason: String },
    /// [`DtfMode::StandaloneBaked`] paired with [`HrtfSource::ScanCapture`]:
    /// a scan bake writes a BEM SOFA and never applies the Regime-2
    /// correction, so the resolved `hptf.target_curve` would be inert. The
    /// plan builder refuses the pair before it becomes a step.
    StandaloneBakedFromScan,
    /// The supplied measured IR could not drive best-measurement selection.
    MeasurementUnavailable { reason: String },
    /// The perceptual preference ranker could not rank the room chains.
    PerceptualPreference { reason: String },
    /// The questionnaire and the (possibly overridden) settings disagree about
    /// what must be built. The plan refuses to guess.
    InconsistentPlan { reason: String },
}

impl fmt::Display for EasyModeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingScanDir { path } => write!(
                f,
                "Easy Mode: a scan was requested but the capture directory does not exist: \
                 {} (rule 11: fail loudly; the default HUTUBS HRTF is never substituted silently)",
                path.display()
            ),
            Self::ScanPathNotDir { path } => write!(
                f,
                "Easy Mode: the scan capture path is not a directory: {}",
                path.display()
            ),
            Self::MissingHrtfFixture { path } => write!(
                f,
                "Easy Mode: the HUTUBS fixture for the chosen HRTF source is missing: {} \
                 (rule 11: fail loudly; no other subject and no synthesized head is \
                 substituted silently)",
                path.display()
            ),
            Self::InvalidHutubsSubject { subject } => write!(
                f,
                "Easy Mode: invalid HUTUBS subject {subject:?}: a subject must be a bare \
                 file stem (no path separators, no `.`/`..`), so it cannot leave the corpus \
                 directory"
            ),
            Self::MissingHptfTarget { key } => write!(
                f,
                "Easy Mode: the standalone baked correction needs `{key}`: no diffuse-field \
                 target curve is configured, and none is fabricated (supply \
                 frequency_hz,level_db knots)"
            ),
            Self::InvalidHptfTarget { path, reason } => write!(
                f,
                "Easy Mode: `hptf.target_curve` `{}` cannot be used: {reason}",
                path.display()
            ),
            Self::StandaloneBakedFromScan => write!(
                f,
                "Easy Mode: the standalone baked correction cannot be applied to a scan \
                 capture: a scan bake writes a BEM SOFA and never applies the Regime-2 \
                 correction, so `hptf.target_curve` would be inert; keep the downstream \
                 KB5000_7 bridge or bake from a measured fixture (refusing to build an \
                 inert step)"
            ),
            Self::MeasurementUnavailable { reason } => write!(
                f,
                "Easy Mode: the measured IR cannot drive best-measurement selection: {reason} \
                 (refusing to fall back to the default HRTF silently)"
            ),
            Self::PerceptualPreference { reason } => write!(
                f,
                "Easy Mode: the perceptual preference ranker cannot rank the room chains: \
                 {reason} (refusing to guess a room preset)"
            ),
            Self::InconsistentPlan { reason } => write!(
                f,
                "Easy Mode: inconsistent plan inputs: {reason} (refusing to guess)"
            ),
        }
    }
}

impl std::error::Error for EasyModeError {}

impl Questionnaire {
    /// Check the answers without choosing anything. The scan check is the same
    /// `is_dir` check the picker performs, but this pre-flight is never
    /// affected by the test-only sabotage switches.
    pub fn validate(&self) -> Result<(), EasyModeError> {
        if let ScanAvailability::Scanned(path) = &self.scan {
            validate_capture_dir(path)?;
        }
        Ok(())
    }

    /// Map the answers to a profile.
    pub fn plan(&self) -> Result<EasySettings, EasyModeError> {
        plan(self)
    }
}

fn validate_capture_dir(path: &Path) -> Result<(), EasyModeError> {
    if !path.exists() {
        return Err(EasyModeError::MissingScanDir {
            path: path.to_path_buf(),
        });
    }
    if !path.is_dir() {
        return Err(EasyModeError::ScanPathNotDir {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

/// Sabotage predicate: only an explicit `1`/`true` enables a leg; `0`,
/// `false`, empty and any other value stay inert.
#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Shared body of the test-only sabotage switches: `umbrella` enables every
/// rule in its group, and `rule` enables exactly one, so a leg can red exactly
/// the assertions for that rule. No-op in production builds.
fn sabotage_with(umbrella: &str, rule: &str) -> bool {
    #[cfg(test)]
    if sabotage_flag_value(std::env::var(umbrella).ok().as_deref())
        || sabotage_flag_value(std::env::var(rule).ok().as_deref())
    {
        return true;
    }
    let _ = (umbrella, rule);
    false
}

/// Picker/mapping sabotage switches. `ABRAS_SABOTAGE_EASY_MODE_PICK` enables
/// all of them; each per-rule flag enables one, so a leg reds exactly the
/// assertions for that rule.
fn sabotage_enabled(rule: &str) -> bool {
    sabotage_with("ABRAS_SABOTAGE_EASY_MODE_PICK", rule)
}

/// FEC prior from the headphone class (FEC/DTF spec section D.3).
pub fn fec_prior_for(class: HeadphoneClass) -> FecPrior {
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_FEC") {
        // Wrong pick: collapse every class to the unity reference.
        return FecPrior::OpenBack;
    }
    match class {
        HeadphoneClass::OpenBack => FecPrior::OpenBack,
        HeadphoneClass::ClosedBack => FecPrior::ClosedBack,
        HeadphoneClass::Iem711 => FecPrior::Iem711(Iem711Params::default()),
    }
}

/// DTF mode from the headphone class (FEC/DTF spec sections C/D.6).
///
/// Every auto pick is [`DtfMode::DownstreamKb5000`]. `StandaloneBaked` needs a
/// shipped KB5000/DF_711 diffuse-field target curve
/// (`sofa::Regime2Config::base_target_df_db`); this tree ships none, so an
/// auto-selected standalone bake would have no curve to correct against
/// (wave-G decision 3). Only an explicit [`EasySettings::with_dtf_mode`]
/// override may select it, and its reason must name the supplied target.
pub fn dtf_mode_for() -> DtfMode {
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_DTF") {
        // Wrong pick: auto-select the gated standalone bake.
        return DtfMode::StandaloneBaked;
    }
    DtfMode::DownstreamKb5000
}

/// Renderer chain from content + room size.
pub fn renderer_chain_for(content: Content, room: RoomClass) -> RendererChain {
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_CHAIN") {
        // Wrong pick: always the cheapest chain.
        return RendererChain::Gfdn;
    }
    match (content, room) {
        (Content::Games, _) => RendererChain::Gfdn,
        (Content::Music, RoomClass::Small | RoomClass::Medium) => RendererChain::Fdtd,
        (Content::Music, RoomClass::Large) => RendererChain::Hybrid,
        (Content::Movies, _) => RendererChain::Hybrid,
    }
}

/// Room preset from content + room size, consistent with [`renderer_chain_for`].
///
/// Engineering prior (not a published pairing): small/medium rooms and
/// non-film content use the ITU-R BS.1116 [`RoomPreset::ControlRoom`]
/// (`RT60 ≈ 0.25 s`, the acoustic target the FDTD chain renders for critical
/// music listening); large rooms and film content use
/// [`RoomPreset::TheaterStage`] (`RT60 ≈ 0.42 s`, the target the hybrid chain
/// renders). Games keep the lighter GFDN chain but use the same room prior as
/// the room size dictates.
pub fn room_preset_for(content: Content, room: RoomClass) -> RoomPreset {
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_ROOM_PRESET") {
        // Wrong pick: always the large stage, ignoring small/medium rooms.
        return RoomPreset::TheaterStage;
    }
    match (content, room) {
        (Content::Movies, _) | (_, RoomClass::Large) => RoomPreset::TheaterStage,
        (Content::Music | Content::Games, RoomClass::Small | RoomClass::Medium) => {
            RoomPreset::ControlRoom
        }
    }
}

fn room_preset_reason(content: Content, room: RoomClass, preset: RoomPreset) -> String {
    let rationale = match preset {
        RoomPreset::ControlRoom => {
            "dry BS.1116 control-room acoustics (RT60 ~0.25 s), the FDTD target"
        }
        RoomPreset::TheaterStage => {
            "theatrical stage acoustics (RT60 ~0.42 s), the hybrid-chain target"
        }
        // The auto mapper never returns Anechoic; an explicit override carries
        // its own reason, so no acoustic prior is claimed for it here.
        _ => "explicit override (no acoustic prior claimed)",
    };
    format!(
        "content={}, room={} -> {}: {rationale}",
        content.label(),
        room.label(),
        preset.label()
    )
}

/// HRTF source from scan availability. A requested-but-missing capture
/// directory is a loud error carrying the path (rule 11).
pub fn hrtf_source_for(scan: &ScanAvailability) -> Result<HrtfSource, EasyModeError> {
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_HRTF") {
        // Wrong pick: silently fall back to the default HRTF even when a scan
        // was requested. The missing-scan and scan-selection tests go red.
        return Ok(HrtfSource::DefaultPp52);
    }
    match scan {
        ScanAvailability::Scanned(path) => {
            validate_capture_dir(path)?;
            Ok(HrtfSource::ScanCapture)
        }
        ScanAvailability::None => Ok(HrtfSource::DefaultPp52),
    }
}

/// The questionnaire's scan **input** directory, if it answered with one.
fn scan_input_dir(q: &Questionnaire) -> Option<&Path> {
    match &q.scan {
        ScanAvailability::Scanned(path) => Some(path.as_path()),
        ScanAvailability::None => None,
    }
}

/// Environment variable holding the HUTUBS corpus directory; the same name
/// the `hrtf_dataset` real-data tests use.
pub const HUTUBS_SUBSET_DIR_ENV: &str = "ABRAS_HUTUBS_SUBSET_DIR";
/// File-name suffix of one HUTUBS measured subject in the corpus.
pub const HUTUBS_FIXTURE_SUFFIX: &str = "_HRIRs_measured_uncompressed.sofa";
/// Shared paper-cache location of the corpus, relative to `$HOME`.
pub const HUTUBS_CACHE_SUBDIR: &str = ".cache/abras-papers/validation/hutubs";

/// Resolve the HUTUBS corpus directory without touching the filesystem:
/// [`HUTUBS_SUBSET_DIR_ENV`] first, then `$HOME/.cache/abras-papers/validation/hutubs`.
#[must_use]
pub fn resolve_hutubs_dir() -> Option<PathBuf> {
    hutubs_dir_from(
        std::env::var_os(HUTUBS_SUBSET_DIR_ENV),
        std::env::var_os("HOME"),
    )
}

/// Pure body of [`resolve_hutubs_dir`], so the empty-value rule is testable
/// without mutating the process environment.
fn hutubs_dir_from(env_dir: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    // An empty value is "unset", not a directory: `Path::new("")` joined with
    // the cache subdir would name `.cache/...` under the process CWD.
    let non_empty = |value: Option<OsString>| {
        // SABOTAGE (env-gated, test-only): accept empty values so the
        // empty-value rule goes red.
        if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_EMPTY_VALUES") {
            return value;
        }
        value.filter(|value| !value.is_empty())
    };
    non_empty(env_dir)
        .map(PathBuf::from)
        .or_else(|| non_empty(home).map(|home| PathBuf::from(home).join(HUTUBS_CACHE_SUBDIR)))
}

/// Treat an empty path as "no corpus directory". Both analysers below take an
/// optional root from a caller, and `Some("")` joins to a relative path — a
/// listing or stat of the process CWD, which no questionnaire answer may cause.
fn corpus_root(root: Option<&Path>) -> Option<&Path> {
    // SABOTAGE (env-gated, test-only): accept an empty root so the guard's
    // assertions go red.
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_EMPTY_VALUES") {
        return root;
    }
    root.filter(|root| !root.as_os_str().is_empty())
}

/// Environment variable naming the `abras-pipewire` daemon program. The GUI's
/// `ipc::PIPEWIRE_BIN_ENV` names the same variable, so one export drives both
/// the autostart client and this plan step.
pub const PIPEWIRE_BIN_ENV: &str = "ABRAS_PIPEWIRE_BIN";

/// Resolve the daemon program the live-playback step starts: an explicit
/// questionnaire path wins, then [`PIPEWIRE_BIN_ENV`], then PATH. An explicit
/// or environment path must be an executable file; it is never silently
/// replaced by a PATH hit, because the operator named it. Absence is a stated
/// skip reason, not an error.
#[must_use]
pub fn resolve_pipewire_bin(explicit: Option<&Path>) -> DaemonTarget {
    if let Some(path) = explicit {
        return daemon_target_for(path, "the questionnaire's pipewire_bin");
    }
    if let Some(path) = std::env::var_os(PIPEWIRE_BIN_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    {
        return daemon_target_for(&path, PIPEWIRE_BIN_ENV);
    }
    match crate::probe::which("abras-pipewire") {
        Some(path) => DaemonTarget::Daemon(path),
        None => DaemonTarget::Absent(format!(
            "abras-pipewire was not found on PATH and {PIPEWIRE_BIN_ENV} is unset; live \
             playback is skipped (build it with `cargo build -p abras-pipewire`)"
        )),
    }
}

/// The daemon program, or the stated reason a named program cannot be used.
fn daemon_target_for(path: &Path, source: &str) -> DaemonTarget {
    if is_executable_program(path) {
        DaemonTarget::Daemon(path.to_path_buf())
    } else {
        DaemonTarget::Absent(format!(
            "{source} names {} but it is not an executable file; live playback is skipped",
            path.display()
        ))
    }
}

/// `probe::which`'s executability test, repeated here for an explicit path.
fn is_executable_program(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// The daemon a live-playback step starts, or the stated reason it cannot run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DaemonTarget {
    /// An executable `abras-pipewire` program resolved before step 0.
    Daemon(PathBuf),
    /// The daemon is absent or not executable; [`run_plan`] reports this text
    /// as the step's skip reason and never dispatches it.
    Absent(String),
}

impl DaemonTarget {
    /// Human-readable label used in plan parameters: the program path, or the
    /// skip reason.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Daemon(path) => path.display().to_string(),
            Self::Absent(why) => format!("absent — {why}"),
        }
    }
}

/// A subject is a bare file stem: no separators, no `.`/`..`, no NUL. It is
/// joined to the corpus directory, so anything else could leave that directory.
#[must_use]
fn hutubs_subject_is_valid(subject: &str) -> bool {
    !subject.is_empty() && !subject.contains(['/', '\\', '\0']) && subject != "." && subject != ".."
}

/// The fixture file a fixture-backed HRTF source needs, or `None` for the scan
/// artifact. An invalid `HutubsPick` subject yields `None` so a caller that
/// skips [`preflight_hrtf_fixture`] still cannot join it onto the corpus root.
/// With no resolved directory the returned path is the bare file name, so the
/// error still names what is missing.
#[must_use]
pub fn hrtf_fixture_path(source: &HrtfSource, root: Option<&Path>) -> Option<PathBuf> {
    let subject = match source {
        HrtfSource::ScanCapture => return None,
        HrtfSource::DefaultPp52 => "pp52",
        HrtfSource::HutubsPick { subject } => {
            if !hutubs_subject_is_valid(subject) {
                return None;
            }
            subject.as_str()
        }
    };
    let file = format!("{subject}{HUTUBS_FIXTURE_SUFFIX}");
    Some(match root {
        Some(root) => root.join(file),
        None => PathBuf::from(file),
    })
}

/// Installed HUTUBS subject stems in `root`, ascending, deduplicated and
/// validated. Sourced from the same catalog the best-measurement picker uses
/// ([`crate::room::estimate::builtin_measurement_candidates_in`]), so the
/// default fixture and the picker can never disagree about what is installed.
#[must_use]
pub fn installed_hutubs_subjects(root: &Path) -> Vec<String> {
    builtin_measurement_candidates_in(Some(root))
        .iter()
        .filter_map(|candidate| candidate.id.strip_prefix("hutubs/").map(str::to_owned))
        .filter(|subject| hutubs_subject_is_valid(subject))
        .collect()
}

/// Default no-scan HRTF source: HUTUBS pp52 when it is installed, else the
/// first installed measured subject with a one-line reason, else pp52 so the
/// preflight fails naming the file it looked for. With no corpus directory the
/// spec default is kept for [`plan_steps`] to resolve.
#[must_use]
pub fn default_hrtf_source(root: Option<&Path>) -> (HrtfSource, String) {
    // SABOTAGE (env-gated, test-only): never consider an installed subject, so
    // the installed-subject fallback test goes red.
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_FIXTURE_FALLBACK") {
        return (
            HrtfSource::DefaultPp52,
            "no scan requested -> spec default HUTUBS pp52".to_string(),
        );
    }
    let Some(root) = corpus_root(root) else {
        return (
            HrtfSource::DefaultPp52,
            "no scan requested and no corpus directory supplied -> spec default HUTUBS pp52 \
             (preflighted at build time)"
                .to_string(),
        );
    };
    let subjects = installed_hutubs_subjects(root);
    if subjects.iter().any(|subject| subject == "pp52") {
        return (
            HrtfSource::DefaultPp52,
            format!(
                "no scan requested -> spec default HUTUBS pp52 is installed in {}",
                root.display()
            ),
        );
    }
    if let Some(subject) = subjects.first() {
        return (
            HrtfSource::HutubsPick {
                subject: subject.clone(),
            },
            format!(
                "HUTUBS pp52 is not installed in {}; using installed subject {subject}",
                root.display()
            ),
        );
    }
    (
        HrtfSource::DefaultPp52,
        format!(
            "no HUTUBS subject is installed in {}; keeping the spec default pp52 so the \
             preflight names the missing file",
            root.display()
        ),
    )
}

/// Refuse a fixture-backed HRTF source whose corpus file does not exist.
/// Nothing skips and nothing substitutes another subject (rule 11).
pub fn preflight_hrtf_fixture(
    source: &HrtfSource,
    root: Option<&Path>,
) -> Result<(), EasyModeError> {
    let root = corpus_root(root);
    // An invalid subject is refused before any path join, even with the
    // sabotage switch on: path safety is not a test-only guard.
    if let HrtfSource::HutubsPick { subject } = source
        && !hutubs_subject_is_valid(subject)
    {
        return Err(EasyModeError::InvalidHutubsSubject {
            subject: subject.clone(),
        });
    }
    // SABOTAGE (env-gated, test-only): accept a missing fixture so the
    // missing-fixture and hutubs-pick tests go red.
    if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_FIXTURE") {
        return Ok(());
    }
    let Some(path) = hrtf_fixture_path(source, root) else {
        return Ok(());
    };
    // With no resolved corpus directory, probing the bare file name would
    // check the process CWD by accident; fail loudly instead.
    if root.is_none() {
        return Err(EasyModeError::MissingHrtfFixture { path });
    }
    if path.is_file() {
        Ok(())
    } else {
        Err(EasyModeError::MissingHrtfFixture { path })
    }
}

/// Resolve and parse `hptf.target_curve` for a [`DtfMode::StandaloneBaked`]
/// bake or the downstream bridge. `None`, a missing file and a rejected knot
/// list are typed refusals; no target curve is ever synthesized here. Returns
/// the knots so the plan and the executor consume exactly the curve that was
/// validated.
///
/// The file goes through the core target importer, so an operator-supplied
/// AutoEq target CSV, a REW text export, a Squiglink CSV or a plain
/// header/commented two-column file all work; a descending export is sorted.
/// KB5000_7 itself remains explicit user data — nothing here embeds or
/// substitutes a curve.
pub fn resolve_hptf_target(path: Option<&Path>) -> Result<Vec<(f64, f64)>, EasyModeError> {
    let path = path.ok_or(EasyModeError::MissingHptfTarget {
        key: "hptf.target_curve",
    })?;
    let text =
        std::fs::read_to_string(path).map_err(|reason| EasyModeError::InvalidHptfTarget {
            path: path.to_path_buf(),
            reason: reason.to_string(),
        })?;
    crate::hptf_target::import_target_text(&text).map_err(|reason| {
        EasyModeError::InvalidHptfTarget {
            path: path.to_path_buf(),
            reason: reason.to_string(),
        }
    })
}

/// Run the room-parameter estimator on one measured IR and rank `candidates`.
///
/// This is the pure core of the no-scan best-measurement path; [`plan`] calls
/// it with [`builtin_measurement_candidates_in`] for the questionnaire's
/// corpus directory. A response the estimator cannot
/// analyse, or a candidate list with no match, is
/// [`EasyModeError::MeasurementUnavailable`] — never a silent default.
pub fn refinement_for(
    ir: &[f32],
    sample_rate_hz: u32,
    content: Content,
    candidates: &[MeasurementCandidate],
) -> Result<RoomRefinement, EasyModeError> {
    let estimate = estimate_room(ir, sample_rate_hz).map_err(|error| {
        EasyModeError::MeasurementUnavailable {
            reason: error.to_string(),
        }
    })?;
    let candidate = pick_measurement(&estimate, content, candidates).map_err(|error| {
        EasyModeError::MeasurementUnavailable {
            reason: error.to_string(),
        }
    })?;
    Ok(RoomRefinement {
        estimate,
        candidate: candidate.clone(),
    })
}

/// Map a winning `hutubs/...` candidate to the HRTF source it names.
/// `hutubs/pp52` is the spec default; any other subject is a measured pick.
/// Returns `None` for `preset/...` and `dechorate/...` ids, which name a room,
/// not a head.
#[must_use]
pub fn hrtf_from_candidate(candidate: &MeasurementCandidate) -> Option<HrtfSource> {
    // The same validator guards the fixture join and the preflight: one rule
    // for what a subject may be, so a pick can never reach a directory join
    // through a weaker check than the one that wrote it.
    let subject = candidate.id.strip_prefix("hutubs/")?;
    // SABOTAGE (env-gated, test-only): restore the old weaker check, which
    // omitted the NUL rule the fixture join enforces.
    let valid = if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_HRTF_CANDIDATE") {
        !subject.is_empty() && !subject.contains(['/', '\\']) && subject != "." && subject != ".."
    } else {
        hutubs_subject_is_valid(subject)
    };
    if !valid {
        return None;
    }
    if subject == "pp52" {
        Some(HrtfSource::DefaultPp52)
    } else {
        Some(HrtfSource::HutubsPick {
            subject: subject.to_string(),
        })
    }
}

/// Map a winning `preset/...` candidate to its room preset; `None` for
/// `hutubs/...` and measured-room ids.
#[must_use]
pub fn room_preset_from_candidate(candidate: &MeasurementCandidate) -> Option<RoomPreset> {
    match candidate.id.as_str() {
        "preset/control-room" => Some(RoomPreset::ControlRoom),
        "preset/theater-stage" => Some(RoomPreset::TheaterStage),
        _ => None,
    }
}

fn fec_reason(class: HeadphoneClass) -> &'static str {
    match class {
        HeadphoneClass::OpenBack => {
            "free-air equivalent coupling reference; prior is unity (spec A.1)"
        }
        HeadphoneClass::ClosedBack => {
            "sealed cup loses ~1.5 dB at 6-8 kHz vs free air; restore +1.50 dB at 7 kHz \
             (Moller 1995, spec A.3)"
        }
        HeadphoneClass::Iem711 => {
            "sealed-canal half-wave resonance 7.2-9.2 kHz; one notch -6 dB Q=6 (spec A.2 trap 1)"
        }
    }
}

fn dtf_reason(class: HeadphoneClass) -> &'static str {
    match class {
        HeadphoneClass::OpenBack => {
            "open-back is the free-air reference; a standalone bake would need a shipped \
             KB5000/DF_711 diffuse-field target curve (Regime2Config.base_target_df_db) and \
             none is shipped, so emit the KB5000-bridged DTF and keep the correction \
             downstream (spec A.1/D.6, wave-G decision 3)"
        }
        HeadphoneClass::ClosedBack => {
            "closed-back reference chain runs HyprEQ KB5000_7 downstream; emit the \
             KB5000-bridged DTF (spec C/D.6, wave-G decision 3: the standalone bake has \
             no shipped target curve)"
        }
        HeadphoneClass::Iem711 => {
            "a standalone 711 correction needs the shipped diffuse-field target curve, which \
             this tree does not have; emit the KB5000-bridged DTF and keep the correction \
             downstream (spec A.2 trap 2, wave-G decision 3)"
        }
    }
}

fn chain_reason(content: Content, room: RoomClass, chain: RendererChain) -> String {
    let rationale = match chain {
        RendererChain::Gfdn => "interactive content: the GFDN late field alone, no wave solve",
        RendererChain::Fdtd => {
            "critical listening: the FDTD early field alone, no synthetic late tail"
        }
        RendererChain::Hybrid => "FDTD early field + GFDN late tail bounds the real-time cost",
    };
    format!(
        "content={}, room={} -> {}: {rationale}",
        content.label(),
        room.label(),
        chain.label()
    )
}

/// Map every answer to a concrete profile, each value paired with its one-line
/// provenance.
///
/// Without a scan and with a [`MeasuredIr`], the room estimator and
/// best-measurement picker run here and their result is carried in
/// [`EasySettings::room_refinement`]. A scan plus a measured IR is refused as
/// ambiguous: the scan means the personalized photos path.
pub fn plan(q: &Questionnaire) -> Result<EasySettings, EasyModeError> {
    let fec = fec_prior_for(q.headphone);
    let fec_why = format!(
        "headphone={} -> {}",
        q.headphone.label(),
        fec_reason(q.headphone)
    );

    let dtf = dtf_mode_for();
    let dtf_why = format!(
        "headphone={} -> {}: {}",
        q.headphone.label(),
        dtf.label(),
        dtf_reason(q.headphone)
    );

    let mut hrtf = hrtf_source_for(&q.scan)?;
    let mut hrtf_why = match &hrtf {
        HrtfSource::ScanCapture => format!(
            "scan requested at {} and the capture directory exists -> personalized HRTF \
             from the scan output artifact",
            scan_input_dir(q)
                .unwrap_or_else(|| Path::new("<unknown>"))
                .display()
        ),
        HrtfSource::DefaultPp52 => "no scan requested -> spec default HUTUBS pp52".to_string(),
        HrtfSource::HutubsPick { subject } => {
            format!("measured-IR refinement picked HUTUBS subject {subject}")
        }
    };
    let mut room = q.room;
    let mut room_preset = room_preset_for(q.content, room);
    let mut room_preset_why = room_preset_reason(q.content, room, room_preset);
    let mut room_refinement = None;

    if let Some(measured) = &q.measured_ir {
        if matches!(q.scan, ScanAvailability::Scanned(_)) {
            return Err(EasyModeError::InconsistentPlan {
                reason: "both a scan capture and a measured room IR were supplied; the scan \
                         path personalizes the HRTF and the IR path selects a measurement, so \
                         choose one instead of silently ignoring the other"
                    .to_string(),
            });
        }
        // SABOTAGE (env-gated, test-only): drop the measured IR so the
        // no-measurement defaults are used and every selection test goes red.
        if !sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_MEASUREMENT") {
            // The corpus the questionnaire supplies seeds the HUTUBS entries;
            // with no directory the catalog keeps the pure pp52 seed so the
            // mapping does not depend on an installed corpus.
            let candidates = builtin_measurement_candidates_in(q.hutubs_dir.as_deref());
            let refinement = refinement_for(
                &measured.samples,
                measured.sample_rate_hz,
                q.content,
                &candidates,
            )?;
            let estimate = refinement.estimate;
            let candidate = refinement.candidate.clone();
            let candidate_id = candidate.id.clone();
            let source_from_candidate = hrtf_from_candidate(&candidate);
            hrtf = source_from_candidate
                .clone()
                // A preset/dechorate id names a room, not a head: keep the
                // spec default head and say so.
                .unwrap_or(HrtfSource::DefaultPp52);
            hrtf_why = if source_from_candidate.is_some() {
                format!(
                    "measured IR: RT60 {:.3} s ({:?}, confidence {:.2}); best measurement \
                     `{candidate_id}` -> {}",
                    estimate.rt60_s,
                    estimate.size_class,
                    estimate.confidence,
                    hrtf.label()
                )
            } else {
                format!(
                    "measured IR: RT60 {:.3} s ({:?}, confidence {:.2}); best measurement \
                     `{candidate_id}` names no HUTUBS subject -> spec default HUTUBS pp52",
                    estimate.rt60_s, estimate.size_class, estimate.confidence
                )
            };
            // The estimate's size class refines the questionnaire answer, so
            // the preset prior and the room-synthesis step both follow it.
            room = RoomClass::from(estimate.size_class);
            let candidate_preset = room_preset_from_candidate(&candidate);
            room_preset = candidate_preset.unwrap_or_else(|| room_preset_for(q.content, room));
            room_preset_why = match candidate_preset {
                Some(preset) => format!(
                    "measured IR: RT60 {:.3} s ({:?}, confidence {:.2}); best measurement \
                     `{candidate_id}` -> room preset {}",
                    estimate.rt60_s,
                    estimate.size_class,
                    estimate.confidence,
                    preset.label()
                ),
                None => room_preset_reason(q.content, room, room_preset),
            };
            room_refinement = Some(Chosen::auto(
                RoomRefinement {
                    estimate,
                    candidate,
                },
                format!(
                    "measured IR: RT60 {:.3} s ({:?}, confidence {:.2}); best measurement \
                     `{candidate_id}`",
                    estimate.rt60_s, estimate.size_class, estimate.confidence
                ),
            ));
        }
    }

    // The refined room, not the raw questionnaire answer, selects the chain: a
    // measured IR that turns out to be a large hall must not leave an FDTD
    // chain and a small-room RoomSynthesis behind.
    let chain_room = if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_UNREFINED_CHAIN") {
        // Wrong pick: ignore the refinement and use the raw answer.
        q.room
    } else {
        room
    };
    let chain = renderer_chain_for(q.content, chain_room);
    let chain_why = chain_reason(q.content, chain_room, chain);

    // The sound-quality choices the architecture leaves open: Plus profile,
    // wave-solver tier and upmix. Each is a pure function of the answers, so
    // no field falls back to a `PlusCfg`/`UpmixCfg` default silently.
    let plus_profile = crate::easy_tuning::plus_profile_for(q.content);
    let plus_profile_why = crate::easy_tuning::plus_profile_reason(q.content, plus_profile);
    let room_quality = crate::easy_tuning::room_quality_for(chain);
    let room_quality_why = crate::easy_tuning::room_quality_reason(chain, room_quality);
    let mut upmix_enable = crate::easy_tuning::upmix_enable_for(q.content);
    let mut upmix_mode = crate::easy_tuning::upmix_mode_for(q.content);
    let upmix_layout = crate::easy_tuning::upmix_layout_for(q.content);

    // Perceptual preference over the room chains. Until now the room preset was
    // the one selection made by a bare engineering rule; on the no-measured-IR
    // path the two content presets are measured on a fixed deterministic
    // fixture (Boren coloration, ISO 226 loudness error, externalization,
    // decay/DRR) and the measured winner takes the plan. A supplied measured IR
    // remains authoritative: it is a real room measurement, so the synthetic
    // ranker does not override it.
    let perceptual_preference = if q.measured_ir.is_none() {
        // The ranker holds the upmix fixed as part of the candidate identity.
        // A planned non-anechoic room already requires the bed (see below), and
        // both ranked presets are non-anechoic, so the ranking records the
        // delivered architecture rather than the content-only half of it.
        let ranked_upmix = upmix_enable
            || crate::easy_tuning::room_bed_upgrade_for(q.content, room_preset).is_some();
        let ranking = crate::perceptual_pref::preference_for_plan(
            q.content,
            room,
            plus_profile,
            chain,
            room_quality,
            ranked_upmix,
            room_preset,
        )
        .map_err(|error| EasyModeError::PerceptualPreference {
            reason: error.to_string(),
        })?;
        // SABOTAGE (env-gated, test-only): adopt the runner-up instead of the
        // measured winner, so the plan-preset assertions in
        // `the_plan_adopts_the_measured_room_preference_winner` go red on the
        // winner wiring. `ABRAS_SABOTAGE_EASY_PREFERENCE` cannot do this: it
        // only drops the sort, which leaves the objective preset first.
        let adopted = if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_PREFERENCE_WINNER") {
            ranking.runner_up().unwrap_or_else(|| ranking.winner())
        } else {
            ranking.winner()
        };
        room_preset = adopted.candidate.room_preset;
        room_preset_why = ranking.provenance.clone();
        Some(Chosen::auto(ranking, room_preset_why.clone()))
    } else {
        None
    };

    // A planned non-anechoic room needs the bed: Plus passes a 2.0 input
    // through `MASK_STEREO` untouched (`plus.rs` `Renderer::process`), and the
    // pipeline builds the upmixer only for a stereo mask, so without this the
    // room convolution never runs on a stereo source and the promised room is
    // inert. Film already enables the upmixer; games/music get it from the
    // room (the upmixer runs only on 2.0, so a multi-channel source keeps its
    // own channels either way).
    let room_bed = crate::easy_tuning::room_bed_upgrade_for(q.content, room_preset);
    if let Some(mode) = room_bed {
        upmix_enable = true;
        upmix_mode = mode;
    }
    let upmix_why = match room_bed {
        Some(mode) => {
            crate::easy_tuning::room_bed_upgrade_reason(q.content, room_preset, mode, upmix_layout)
        }
        None => crate::easy_tuning::upmix_reason(q.content, upmix_enable, upmix_mode, upmix_layout),
    };

    // The speaker answer: two desk speakers keep the same binaural render and
    // add the transaural canceller, because without it both speakers arrive at
    // both ears and the image collapses. Headphones plan no canceller.
    let planned_xtc = EasyXtc {
        enabled: q.listening == ListeningSetup::DeskSpeakers,
        ..EasyXtc::default()
    };
    // SABOTAGE (env-gated, test-only): plan the canceller off even for desk
    // speakers, so `desk_speakers_select_the_xtc_stage` goes red.
    let xtc = if sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_XTC") {
        EasyXtc::default()
    } else {
        planned_xtc
    };
    let xtc_why = if xtc.enabled {
        format!(
            "two desk speakers: the binaural render goes through the transaural crosstalk \
             canceller (--xtc, ±{:.0}° half-span, {:.2} m, Tikhonov β {:.2}, {:.0} Hz LR4 bass \
             bypass), so each speaker's sound cancels at the opposite ear and the image sits in \
             front of the listener instead of inside the head",
            xtc.span_deg, xtc.dist_m, xtc.reg_beta, xtc.bass_hz
        )
    } else {
        "headphones: the binaural render is the deliverable; no crosstalk canceller is planned"
            .to_string()
    };

    // pp52 is the spec default only when it is installed. With a supplied
    // corpus directory and pp52 absent, resolve an installed subject and say
    // why; with no directory the mapping keeps pp52 and plan_steps resolves
    // the env/cache corpus (applying the same fallback) before step 0.
    if matches!(hrtf, HrtfSource::DefaultPp52)
        && let Some(root) = q.hutubs_dir.as_deref()
    {
        let (source, fallback_why) = default_hrtf_source(Some(root));
        hrtf = source;
        hrtf_why = if hrtf_why.starts_with("measured IR:") {
            format!("{hrtf_why}; {fallback_why}")
        } else {
            fallback_why
        };
    }

    // A configured corpus directory is preflighted here so a wrong path is
    // caught by the mapping too; plan_steps always preflights with the
    // resolved env/cache directory.
    if let Some(root) = q.hutubs_dir.as_deref() {
        preflight_hrtf_fixture(&hrtf, Some(root))?;
    }

    let live_playback_why = if !q.live_playback {
        "live playback left in dry-run: the plan prints the daemon command and starts \
         nothing until the operator opts in"
            .to_string()
    } else if q.platform == Platform::LinuxPipewire {
        "questionnaire asked for live playback after the build; the audition daemon starts \
         with the installed bundle on the work-directory socket and must report ready"
            .to_string()
    } else {
        format!(
            "questionnaire asked for live playback, but {} has no live-playback step \
             (Linux PipeWire only; Windows WASAPI is a separate workstream)",
            q.platform.label()
        )
    };

    Ok(EasySettings {
        fec_prior: Chosen::auto(fec, fec_why),
        dtf_mode: Chosen::auto(dtf, dtf_why),
        plus_profile: Chosen::auto(plus_profile, plus_profile_why),
        renderer_chain: Chosen::auto(chain, chain_why),
        room_quality: Chosen::auto(room_quality, room_quality_why),
        hrtf_source: Chosen::auto(hrtf, hrtf_why),
        room_preset: Chosen::auto(room_preset, room_preset_why),
        perceptual_preference,
        xtc: Chosen::auto(xtc, xtc_why),
        upmix_enable: Chosen::auto(upmix_enable, upmix_why.clone()),
        upmix_mode: Chosen::auto(upmix_mode, upmix_why.clone()),
        upmix_layout: Chosen::auto(upmix_layout, upmix_why),
        live_playback: Chosen::auto(q.live_playback, live_playback_why),
        room_refinement,
    })
}

// ---------------------------------------------------------------------------
// Build plan + executor boundary.
//
// The plan is data: each step carries the parameters the executor needs and
// names an existing module entry point or CLI command. No rendering or I/O
// logic lives here. The only I/O is the capture-directory existence check that
// refuses a bad plan before step 0 (`plan_steps`).
// ---------------------------------------------------------------------------

/// The `--downstream-eq` catalogue recipe the Easy Mode plan runs.
///
/// The key is the exact value the CLI action accepts (`--downstream-eq
/// kb5000_7`). Its published baseline curve is measurement data and is not
/// embedded, so the action needs the operator's copy via `--target-base`;
/// [`plan_steps`] carries [`Questionnaire::hptf_target`] as that baseline when
/// the operator supplied one, and otherwise leaves the executor's typed
/// `BaselineRequired` to name `kb5000_7.csv` — no curve is ever fabricated.
pub const DOWNSTREAM_EQ_RECIPE: &str = "kb5000_7";

/// Human-readable name [`DOWNSTREAM_EQ_RECIPE`] resolves to in the catalogue.
pub const DOWNSTREAM_EQ_BRIDGE: &str = "KB5000_7 (Olive & Clark 2025)";

/// One step of the Easy Mode build plan.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanStep {
    /// Photogrammetry through the existing `abras-scan` binary.
    ///
    /// `capture_dir` is the step **input parameter** — the user's capture
    /// directory (frames/metadata). The step's product is the
    /// [`StepArtifact::ScanCapture`] it writes under the executor's work
    /// directory, and that artifact (not this path) is what the HRTF bake
    /// reads.
    Scan { capture_dir: PathBuf },
    /// HRTF bake: load the chosen source and apply the FEC/DTF parameters.
    HrtfBake {
        source: HrtfSource,
        dtf_mode: DtfMode,
        fec_prior: FecPrior,
        /// The resolved `hptf.target_curve` path a
        /// [`DtfMode::StandaloneBaked`] step bakes against; `None` for the
        /// downstream KB5000 bridge, which applies no correction here.
        hptf_target: Option<PathBuf>,
        /// Why an installed subject replaced the spec default pp52 (fixture
        /// fallback or measured-IR pick); `None` when the source is the
        /// questionnaire's own pick or an explicit override.
        source_why: Option<String>,
    },
    /// Apply the downstream KB5000_7 bridge to the baked HRTF set.
    ///
    /// This is the real CLI `abras --downstream-eq kb5000_7 --sofa …` action
    /// ([`DOWNSTREAM_EQ_RECIPE`]): the core
    /// [`crate::sofa::normalize_sofa_to_kb5000_bridge`] divides the set's
    /// diffuse field out and applies the regularized (±3.5 dB) target ratio.
    /// The step both reads and leaves the bake's `hrtf/baked.sofa`, now
    /// bridged, so the room synthesis and the installed profile consume the
    /// bridged DTF instead of the raw HRTF; no later step re-resolves the
    /// path.
    ///
    /// Emitted exactly when the settings select [`DtfMode::DownstreamKb5000`];
    /// the [`DtfMode::StandaloneBaked`] mode folds its correction into the
    /// bake instead and plans no bridge.
    ///
    /// `target_base` is the operator's copy of the recipe's baseline curve
    /// (`--target-base`, the `hptf.target_curve` knot format). The published
    /// KB5000_7 curve is not embedded, so without one the executor's bridge
    /// refuses typed (`BaselineRequired`), naming `kb5000_7.csv`.
    DownstreamEq { target_base: Option<PathBuf> },
    /// Room synthesis with the chosen renderer chain and room preset.
    /// `size_class` uses the `room::estimate` vocabulary; a supplied measured
    /// IR refines the questionnaire answer through
    /// [`EasySettings::room_refinement`].
    RoomSynthesis {
        room: RoomClass,
        size_class: RoomSizeClass,
        chain: RendererChain,
        preset: RoomPreset,
        /// Plus acoustic profile the room bank is synthesized against, so the
        /// BRIR and the installed profile agree on the externalization cue.
        plus_profile: crate::plus::PlusProfile,
        /// Wave-solver fidelity tier; `Production` runs the 260k-voxel FDTD
        /// and 50k rays exactly where `chain` executes the wave solver.
        quality: RoomQuality,
    },
    /// Write/install the profile bundle for the answered platform.
    Install { platform: Platform },
    /// Verify the installed profile with the reference harness.
    Verify,
    /// Live playback through a dedicated `abras-pipewire` daemon loaded with
    /// the built bundle.
    ///
    /// `dry_run` is the default: the executor prints the exact daemon command
    /// and the readiness contract without starting anything. `daemon` is the
    /// program [`plan_steps`] resolved (never re-resolved later); when it is
    /// absent, `skip_why` carries the reason and [`run_plan`] reports the
    /// skip without dispatching the step. The daemon listens on
    /// [`WorkDir::daemon_socket`] and loads `profile/profile.json`.
    ///
    /// There is deliberately no `Stop` step: a plan cannot know a daemon is
    /// running, so a stop step would be unreachable. Stopping the audition
    /// daemon is an operator control the host app performs on the daemon it
    /// owns, outside the build plan.
    LivePlayback {
        dry_run: bool,
        daemon: Option<PathBuf>,
        skip_why: Option<String>,
    },
    /// Terminal marker: the profile is built, installed and verified.
    Ready,
}

/// A typed artifact produced by one plan step and consumed by a later one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepArtifact {
    /// Scan capture directory.
    ScanCapture(PathBuf),
    /// Baked HRTF set (AES69 SOFA) written by the HRTF bake.
    BakedHrtf(PathBuf),
    /// Room BRIR rendered for the chosen preset and chain.
    RoomBrir(PathBuf),
    /// Installed profile bundle **directory**; it contains `profile.json`
    /// (the `abras-profile/2` document). The artifact path is the directory,
    /// not the JSON file.
    ProfileBundle(PathBuf),
    /// `abras-verify --require-all` report.
    Verification(PathBuf),
}

impl StepArtifact {
    /// Path of the artifact inside the executor's work directory.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::ScanCapture(path)
            | Self::BakedHrtf(path)
            | Self::RoomBrir(path)
            | Self::ProfileBundle(path)
            | Self::Verification(path) => path,
        }
    }

    /// Stable artifact name for logs and tests.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ScanCapture(_) => "scan-capture",
            Self::BakedHrtf(_) => "baked-hrtf",
            Self::RoomBrir(_) => "room-brir",
            Self::ProfileBundle(_) => "profile-bundle",
            Self::Verification(_) => "verification",
        }
    }
}

/// Executor-owned work directory.
///
/// The executor creates `root` before step 0 and owns its lifetime. Every step
/// reads earlier steps' [`StepArtifact`]s and writes its own at these fixed
/// relative paths, so no step recomputes another step's location.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkDir {
    root: PathBuf,
}

impl WorkDir {
    /// A work directory rooted at `root` (not created here; the executor owns
    /// creation and cleanup).
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Work-directory root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Scan capture artifact directory (`abras-scan` output: `head.obj` and
    /// its sidecars). This is the artifact the HRTF bake consumes; the user's
    /// input capture directory stays a [`PlanStep::Scan`] parameter.
    #[must_use]
    pub fn scan_capture(&self) -> PathBuf {
        self.root.join("scan")
    }

    /// Baked HRTF set written by the HRTF bake step.
    #[must_use]
    pub fn baked_hrtf(&self) -> PathBuf {
        self.root.join("hrtf/baked.sofa")
    }

    /// Room BRIR written by room synthesis; the install copies it into the
    /// profile bundle as `room/brir.wav` and records it in `bake.assets.brir`.
    #[must_use]
    pub fn room_brir(&self) -> PathBuf {
        self.root.join("room/brir.wav")
    }

    /// Installed profile bundle **directory**; it contains `profile.json`.
    #[must_use]
    pub fn profile_bundle(&self) -> PathBuf {
        self.root.join("profile")
    }

    /// Verification report written by `abras-verify`.
    #[must_use]
    pub fn verify_report(&self) -> PathBuf {
        self.root.join("verify/report.json")
    }

    /// Control socket of the audition daemon this plan starts. A work-dir
    /// socket keeps live playback off the operator's system daemon, which
    /// keeps serving the default socket.
    #[must_use]
    pub fn daemon_socket(&self) -> PathBuf {
        self.root.join("run/abras-pipewire.sock")
    }

    /// `stderr` log of the audition daemon.
    #[must_use]
    pub fn daemon_log(&self) -> PathBuf {
        self.root.join("logs/pipewire.stderr")
    }
}

impl PlanStep {
    /// Stable step name used by progress callbacks and failure reports.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Scan { .. } => "scan",
            Self::HrtfBake { .. } => "hrtf-bake",
            Self::DownstreamEq { .. } => "downstream-eq",
            Self::RoomSynthesis { .. } => "room-synthesis",
            Self::Install { .. } => "install",
            Self::Verify => "verify",
            Self::LivePlayback { .. } => "live-playback",
            Self::Ready => "ready",
        }
    }

    /// The existing module entry point or CLI command this step dispatches to.
    pub fn entry_point(&self) -> &'static str {
        match self {
            Self::Scan { .. } => "abras-scan",
            Self::HrtfBake {
                source, dtf_mode, ..
            } => match source {
                HrtfSource::ScanCapture => "abras --sofa-out (sofa::synthesize_bem_hrirs)",
                // One fixture is one measured subject. The downstream mode
                // routes it through the dataset adapter, which validates the
                // grid, `Data.Delay` and receiver order and normalizes the
                // delay shift, then writes the validated set
                // (`build_from_measured` is not called: it needs at least two
                // subjects, the I-9 dataset path). The standalone mode bakes
                // the Regime-2 correction against the resolved
                // `hptf.target_curve`; `plan_steps` refuses to build that step
                // without one, so this claim is truthful by construction.
                HrtfSource::DefaultPp52 | HrtfSource::HutubsPick { .. } => {
                    // SABOTAGE (env-gated, test-only): restore the old claim,
                    // which names a two-subject builder the executor never runs
                    // and a free function that does not exist. Applies to both
                    // DTF modes so either claim is shown to be falsifiable.
                    if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_ENTRY_POINT") {
                        return "hrtf_dataset::from_sofa + hrtf_dataset::build_from_measured";
                    }
                    match dtf_mode {
                        DtfMode::StandaloneBaked => "sofa::bake_regime2_headphone_correction",
                        DtfMode::DownstreamKb5000 => "hrtf_dataset::MeasuredSubject::from_sofa",
                    }
                }
            },
            // The real CLI file action: the KB5000_7 recipe over the baked
            // set. `--target-base` supplies the operator's copy of the
            // published baseline when the plan carries one; without it the
            // action refuses typed, naming `kb5000_7.csv`.
            Self::DownstreamEq { .. } => {
                "abras --downstream-eq kb5000_7 --sofa <work>/hrtf/baked.sofa \
                 [--target-base <kb5000_7.csv>]"
            }
            // The claim is the executor's own call site (`RendererChain::entry_point`),
            // not a neighbouring engine the backend never invokes.
            Self::RoomSynthesis { chain, .. } => chain.entry_point(),
            // The step writes the profile bundle in-process; the daemon
            // consumes it later with `--connect --bundle` (live playback).
            Self::Install { .. } => {
                if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_ENTRY_POINT") {
                    // Old claim: the startup-only daemon flag, which this step
                    // never runs.
                    return "abras-pipewire --bundle";
                }
                "Settings::profile_json (abras --profile-save)"
            }
            Self::Verify => "abras-verify --require-all",
            Self::LivePlayback { .. } => {
                "abras-pipewire --connect --ipc-socket <work>/run/abras-pipewire.sock \
                 --bundle <work>/profile/profile.json"
            }
            // Ready is a terminal marker, not an entry point: `run_plan`
            // completes it without dispatching any command.
            Self::Ready => "— (terminal marker; no command)",
        }
    }

    /// Concrete parameters this step hands to the executor, as `(name, value)`
    /// pairs for logs, progress and tests.
    pub fn parameters(&self) -> Vec<(&'static str, String)> {
        match self {
            Self::Scan { capture_dir } => {
                vec![("capture_dir", capture_dir.display().to_string())]
            }
            Self::HrtfBake {
                source,
                dtf_mode,
                fec_prior,
                hptf_target,
                source_why,
            } => {
                let mut params = vec![
                    ("hrtf_source", source.label()),
                    ("dtf_mode", dtf_mode.label().to_string()),
                    ("fec_prior", fec_prior_label(fec_prior).to_string()),
                ];
                if let Some(target) = hptf_target {
                    params.push(("hptf_target", target.display().to_string()));
                }
                if let Some(why) = source_why {
                    params.push(("hrtf_source_why", why.clone()));
                }
                params
            }
            Self::DownstreamEq { target_base } => {
                let mut params = vec![
                    ("recipe", DOWNSTREAM_EQ_RECIPE.to_string()),
                    ("bridge", DOWNSTREAM_EQ_BRIDGE.to_string()),
                    (
                        "clamp_db",
                        format!("±{:.1}", crate::sofa::KB5000_BRIDGE_CLAMP_DB),
                    ),
                ];
                if let Some(path) = target_base {
                    params.push(("target_base", path.display().to_string()));
                }
                params
            }
            Self::RoomSynthesis {
                room,
                size_class,
                chain,
                preset,
                plus_profile,
                quality,
            } => vec![
                ("room", room.label().to_string()),
                ("size_class", format!("{size_class:?}")),
                ("chain", chain.label().to_string()),
                ("preset", preset.label().to_string()),
                (
                    "plus_profile",
                    crate::easy_tuning::plus_profile_flag(*plus_profile).to_string(),
                ),
                ("quality", quality.as_str().to_string()),
            ],
            Self::Install { platform } => vec![("platform", platform.label().to_string())],
            Self::LivePlayback {
                dry_run,
                daemon,
                skip_why,
            } => {
                let mut params = vec![
                    (
                        "mode",
                        if *dry_run { "dry run" } else { "start" }.to_string(),
                    ),
                    (
                        "daemon",
                        daemon.as_deref().map_or_else(
                            || "absent".to_string(),
                            |path| path.display().to_string(),
                        ),
                    ),
                ];
                if let Some(why) = skip_why {
                    params.push(("skip_why", why.clone()));
                }
                params
            }
            Self::Verify | Self::Ready => Vec::new(),
        }
    }

    /// Artifacts this step must find in the work directory. The HRTF bake
    /// consumes the scan capture only when its source is
    /// [`HrtfSource::ScanCapture`]; a fixture-backed source is preflighted by
    /// [`plan_steps`] instead. The downstream bridge consumes the bake's
    /// artifact and leaves it bridged in place, so the steps after it read the
    /// same fixed path. Install consumes the baked HRTF it hashes into
    /// `head.sofa` and the room BRIR it ships in the bundle. Verify consumes
    /// no artifact: it checks the build and its harness, not an installed
    /// profile. Live playback consumes the installed
    /// [`StepArtifact::ProfileBundle`] the daemon loads.
    #[must_use]
    pub fn inputs(&self, work: &WorkDir) -> Vec<StepArtifact> {
        match self {
            Self::Scan { .. } | Self::Ready => Vec::new(),
            Self::HrtfBake { source, .. } => match source {
                HrtfSource::ScanCapture => {
                    vec![StepArtifact::ScanCapture(work.scan_capture())]
                }
                HrtfSource::DefaultPp52 | HrtfSource::HutubsPick { .. } => Vec::new(),
            },
            // The bridge reads the bake's set and leaves the bridged DTF at
            // the same fixed path, which is exactly what room synthesis and
            // the install consume.
            Self::DownstreamEq { .. } => vec![StepArtifact::BakedHrtf(work.baked_hrtf())],
            Self::RoomSynthesis { .. } => vec![StepArtifact::BakedHrtf(work.baked_hrtf())],
            // The install hashes the baked HRTF into `head.sofa` and ships the
            // room BRIR inside the bundle (`bake.assets.brir`), so it reads
            // both artifacts.
            Self::Install { .. } => {
                if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_INSTALL_INPUT") {
                    // Old claim: the install read only the baked HRTF.
                    return vec![StepArtifact::BakedHrtf(work.baked_hrtf())];
                }
                vec![
                    StepArtifact::BakedHrtf(work.baked_hrtf()),
                    StepArtifact::RoomBrir(work.room_brir()),
                ]
            }
            // `abras-verify --require-all --json` verifies the build and its
            // reference harness, not an installed bundle, so it consumes no
            // profile artifact (settled decision 4).
            Self::Verify => Vec::new(),
            // The audition daemon loads the bundle the install step wrote.
            Self::LivePlayback { .. } => {
                vec![StepArtifact::ProfileBundle(work.profile_bundle())]
            }
        }
    }

    /// Artifacts this step must leave in the work directory for later steps.
    #[must_use]
    pub fn outputs(&self, work: &WorkDir) -> Vec<StepArtifact> {
        // SABOTAGE (env-gated, test-only): drop room synthesis's output so the
        // artifact-chain test has no producer for the install step's input.
        if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_ARTIFACT")
            && matches!(self, Self::RoomSynthesis { .. })
        {
            return Vec::new();
        }
        match self {
            Self::Scan { .. } => vec![StepArtifact::ScanCapture(work.scan_capture())],
            Self::HrtfBake { .. } => vec![StepArtifact::BakedHrtf(work.baked_hrtf())],
            // The bridge rewrites the bake's artifact in place: the fixed path
            // now holds the KB5000-bridged DTF, so both later consumers see it
            // without a second path to disagree with.
            Self::DownstreamEq { .. } => vec![StepArtifact::BakedHrtf(work.baked_hrtf())],
            Self::RoomSynthesis { .. } => vec![StepArtifact::RoomBrir(work.room_brir())],
            Self::Install { .. } => vec![StepArtifact::ProfileBundle(work.profile_bundle())],
            Self::Verify => vec![StepArtifact::Verification(work.verify_report())],
            Self::LivePlayback { .. } => Vec::new(),
            Self::Ready => Vec::new(),
        }
    }

    /// Why this step must be skipped instead of dispatched, if the plan
    /// already knows it cannot run (the live-playback daemon is absent or not
    /// executable). [`run_plan`] reports the reason and never calls the
    /// executor for such a step, exactly like the terminal `Ready` marker.
    #[must_use]
    pub fn skip_reason(&self) -> Option<&str> {
        match self {
            Self::LivePlayback { skip_why, .. } => skip_why.as_deref(),
            _ => None,
        }
    }
}

impl fmt::Display for PlanStep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} via {}", self.kind(), self.entry_point())
    }
}

/// One successful step, as reported by an [`Executor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    /// One-line description of what the executor did.
    pub detail: String,
    /// Typed artifacts the step produced, at the executor's [`WorkDir`] paths.
    pub artifacts: Vec<StepArtifact>,
}

impl StepOutcome {
    /// Build an outcome with a one-line detail and no artifacts.
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
            artifacts: Vec::new(),
        }
    }

    /// Attach the artifacts the step produced.
    #[must_use]
    pub fn with_artifacts(mut self, artifacts: Vec<StepArtifact>) -> Self {
        self.artifacts = artifacts;
        self
    }

    /// Paths of the produced artifacts.
    pub fn artifact_paths(&self) -> impl Iterator<Item = &Path> {
        self.artifacts.iter().map(StepArtifact::path)
    }
}

/// Error returned by an [`Executor`] for one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepError {
    /// Human-readable failure detail.
    pub message: String,
}

impl StepError {
    /// Build a step error with a one-line message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "step failed: {}", self.message)
    }
}

impl std::error::Error for StepError {}

/// Binds a plan to a real pipeline. The CLI/GUI implements this over the
/// existing scanner, bake, room synthesis and install entry points; this module
/// only drives the sequence.
pub trait Executor {
    /// Run one step. An error aborts the plan.
    fn run_step(&mut self, step: &PlanStep) -> Result<StepOutcome, StepError>;
}

/// Why a plan stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanRunError {
    /// The step at `index` failed; no later step ran. Boxed so the error stays
    /// small enough for `Result` returns (`clippy::result_large_err`): a
    /// [`PlanStep`] carries the fixture path, the target curve and the reason.
    StepFailed {
        index: usize,
        step: Box<PlanStep>,
        error: StepError,
    },
}

impl fmt::Display for PlanRunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepFailed { index, step, error } => write!(
                f,
                "Easy Mode plan failed at step {index} ({}, entry point {}): {error}",
                step.kind(),
                step.entry_point()
            ),
        }
    }
}

impl std::error::Error for PlanRunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::StepFailed { error, .. } => Some(error),
        }
    }
}

/// Plan-guard sabotage switches. `ABRAS_SABOTAGE_EASY_MODE_PLAN` enables all
/// plan guards; the per-guard flags red exactly one guard each.
fn plan_sabotage_enabled(rule: &str) -> bool {
    sabotage_with("ABRAS_SABOTAGE_EASY_MODE_PLAN", rule)
}

/// Resolve the scan **input** directory the plan must scan, if any.
///
/// The settings now name the scan *artifact* ([`HrtfSource::ScanCapture`]), so
/// there is no second path to disagree with: the questionnaire supplies the
/// input directory, and the bake consumes the artifact the scan step leaves.
/// Refuses a requested scan that the settings dropped, and a settings scan
/// with no questionnaire input to run it on.
fn resolve_capture(
    q: &Questionnaire,
    settings: &EasySettings,
) -> Result<Option<PathBuf>, EasyModeError> {
    let requested = scan_input_dir(q).map(Path::to_path_buf);
    let picked = matches!(settings.hrtf_source.value, HrtfSource::ScanCapture);
    match (requested, picked) {
        (Some(requested), true) => {
            validate_capture_dir(&requested)?;
            Ok(Some(requested))
        }
        (Some(requested), false) => Err(EasyModeError::InconsistentPlan {
            reason: format!(
                "questionnaire requests a scan at {} but the HRTF source is {}; \
                 refusing to skip the requested scan (answer ScanAvailability::None to skip it)",
                requested.display(),
                settings.hrtf_source.value.label()
            ),
        }),
        (None, true) => Err(EasyModeError::InconsistentPlan {
            reason: "the settings select the scan output artifact but the questionnaire \
                     answered ScanAvailability::None; there is no capture input to scan"
                .to_string(),
        }),
        (None, false) => Ok(None),
    }
}

/// Build the ordered build plan: scan (only if a capture is used) -> HRTF bake
/// -> downstream KB5000_7 bridge (only for [`DtfMode::DownstreamKb5000`]) ->
/// room synthesis -> install -> verify -> live playback (Linux PipeWire only;
/// dry-run unless opted in) -> ready. Inconsistent inputs, a missing capture
/// directory and a missing HUTUBS fixture are refused here, before any step
/// exists to run. An absent `abras-pipewire` program is not an error: the
/// live-playback step carries the stated skip reason instead.
pub fn plan_steps(
    q: &Questionnaire,
    settings: &EasySettings,
) -> Result<Vec<PlanStep>, EasyModeError> {
    plan_steps_with_roots(
        q,
        settings,
        &crate::hptf_target::Kb5000Roots::from_env(None),
    )
}

/// [`plan_steps`] with explicit KB5000_7 search roots.
///
/// Production callers use [`plan_steps`], which reads the process environment
/// (`$ABRAS_KB5000_CSV`, `$XDG_DATA_HOME`, `$HOME`). Tests pass
/// [`crate::hptf_target::Kb5000Roots::none`] or a temporary data root so the
/// plan is hermetic on a machine where the operator's `kb5000_7.csv` exists.
pub fn plan_steps_with_roots(
    q: &Questionnaire,
    settings: &EasySettings,
    kb5000_roots: &crate::hptf_target::Kb5000Roots,
) -> Result<Vec<PlanStep>, EasyModeError> {
    let capture = resolve_capture(q, settings)?;
    // A fixture-backed HRTF source needs its corpus file before step 0. The
    // questionnaire directory wins; otherwise resolve the same env/cache
    // convention `hrtf_dataset` uses. The spec default pp52 is substituted by
    // an installed subject when pp52 itself is absent, with the reason carried
    // into the bake step.
    let fixture_root = q.hutubs_dir.clone().or_else(resolve_hutubs_dir);
    let (bake_source, bake_source_why) =
        if matches!(settings.hrtf_source.value, HrtfSource::ScanCapture)
            && plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_SCAN_SOURCE")
        {
            // Wrong behaviour: bake from the spec default fixture instead of
            // the scan output artifact, reintroducing the old contradiction
            // between the input capture path and the scan product.
            (HrtfSource::DefaultPp52, None)
        } else if matches!(settings.hrtf_source.value, HrtfSource::DefaultPp52) {
            let (source, why) = default_hrtf_source(fixture_root.as_deref());
            let substituted = source != HrtfSource::DefaultPp52;
            (source, substituted.then_some(why))
        } else {
            // `plan()` may already have resolved the fixture fallback (the
            // questionnaire supplied the corpus): the settings row carries the
            // reason an installed subject replaced pp52, and the bake step must
            // state the same reason. An explicit override keeps the field's
            // contract (`None` when the source is a deliberate pick).
            let source_why = if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_SOURCE_WHY") {
                // Wrong behaviour: drop the reason the settings already carry.
                None
            } else if settings.hrtf_source.override_why.is_none()
                && matches!(settings.hrtf_source.value, HrtfSource::HutubsPick { .. })
            {
                Some(settings.hrtf_source.auto_why.clone())
            } else {
                None
            };
            (settings.hrtf_source.value.clone(), source_why)
        };
    preflight_hrtf_fixture(&bake_source, fixture_root.as_deref())?;
    // A scan bake writes a BEM SOFA and never applies the standalone Regime-2
    // correction, so the resolved `hptf.target_curve` would be inert. The
    // wizard gate never offers the pair, but a hand-built or overridden
    // settings value can still pair them; refuse it here so the invalid
    // combination never becomes a step (the GUI executor keeps its own
    // refusal as defense in depth).
    if !plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_SCAN_TARGET")
        && matches!(bake_source, HrtfSource::ScanCapture)
        && settings.dtf_mode.value == DtfMode::StandaloneBaked
    {
        return Err(EasyModeError::StandaloneBakedFromScan);
    }
    // A standalone baked correction needs the operator-supplied diffuse-field
    // target before step 0. Without one the plan refuses (typed, naming the
    // key) instead of baking against a fabricated curve; the downstream
    // KB5000 bridge carries no target of its own at bake time.
    //
    // The downstream bridge's recipe has the mirror-image requirement: the
    // published KB5000_7 baseline is not embedded, so the executor needs the
    // operator's copy (`--target-base`). The same questionnaire key supplies
    // it when present, validated on the target importer. When the
    // questionnaire names none, the discovery resolver looks in the operator's
    // data/cache directories; a file found there is carried as `target_base`.
    // Nothing found is not a plan refusal (the executor's typed
    // `BaselineRequired` names `kb5000_7.csv`), and no curve is ever
    // fabricated here.
    let (hptf_target, downstream_target_base) = match settings.dtf_mode.value {
        DtfMode::StandaloneBaked => {
            let path = q
                .hptf_target
                .clone()
                .ok_or(EasyModeError::MissingHptfTarget {
                    key: "hptf.target_curve",
                })?;
            resolve_hptf_target(Some(&path))?;
            (Some(path), None)
        }
        DtfMode::DownstreamKb5000 => match q.hptf_target.clone() {
            Some(path) => {
                resolve_hptf_target(Some(&path))?;
                (None, Some(path))
            }
            None => (None, kb5000_roots.resolve()),
        },
    };

    let mut steps = Vec::with_capacity(8);
    if let Some(capture_dir) = capture
        && !plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_SKIP_SCAN")
    {
        steps.push(PlanStep::Scan { capture_dir });
    }

    steps.push(PlanStep::HrtfBake {
        source: bake_source,
        dtf_mode: settings.dtf_mode.value,
        fec_prior: settings.fec_prior.value,
        hptf_target,
        source_why: bake_source_why,
    });
    // The downstream mode's correction is not in the bake: it is the
    // KB5000_7 bridge the CLI `--downstream-eq` action runs on the baked set.
    // The step exists exactly for that mode (the standalone bake folds its
    // correction into the file itself), and it must precede room synthesis,
    // which consumes the bridged DTF as its head.
    if settings.dtf_mode.value == DtfMode::DownstreamKb5000
        && !plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_DOWNSTREAM_STEP")
    {
        steps.push(PlanStep::DownstreamEq {
            target_base: downstream_target_base,
        });
    }
    // The refined room drives the room step exactly as it drives the chain;
    // the raw questionnaire answer must never reappear here.
    let room = settings
        .room_refinement
        .as_ref()
        .map_or(q.room, |refinement| {
            RoomClass::from(refinement.value.estimate.size_class)
        });
    let size_class = RoomSizeClass::from(room);
    steps.push(PlanStep::RoomSynthesis {
        room,
        size_class,
        chain: settings.renderer_chain.value,
        preset: settings.room_preset.value,
        plus_profile: settings.plus_profile.value,
        quality: settings.room_quality.value,
    });
    steps.push(PlanStep::Install {
        platform: q.platform,
    });
    if !plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_SKIP_VERIFY") {
        steps.push(PlanStep::Verify);
    }
    // Live playback is Linux PipeWire only; Windows WASAPI is a separate
    // workstream, so no step is planned on the other platforms. The step
    // dry-runs unless the questionnaire opted in, and carries the daemon
    // program — or the stated reason the step is skipped — so no executor
    // re-resolves it later.
    if q.platform == Platform::LinuxPipewire {
        let (daemon, skip_why) = match resolve_pipewire_bin(q.pipewire_bin.as_deref()) {
            DaemonTarget::Daemon(path) => (Some(path), None),
            DaemonTarget::Absent(why) => (None, Some(why)),
        };
        steps.push(PlanStep::LivePlayback {
            dry_run: !settings.live_playback.value,
            daemon,
            skip_why,
        });
    }
    steps.push(PlanStep::Ready);

    if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_STEP_ORDER") && steps.len() >= 2 {
        // Wrong behaviour: swap the first two steps.
        steps.swap(0, 1);
    }

    Ok(steps)
}

/// Drive the plan through an executor. `progress` fires immediately before each
/// step runs, so its last entry is the failed step on an error. The first
/// failure stops the plan and is returned with its index.
///
/// A step with a [`PlanStep::skip_reason`] (a live-playback step whose daemon
/// is absent) is reported as `skipped: <reason>` and never dispatched, so an
/// executor cannot start something the plan already refused. [`PlanStep::Ready`]
/// is a terminal marker with no entry point: `run_plan` completes it itself
/// (`StepOutcome::new("ready (terminal marker)")`) and never calls
/// [`Executor::run_step`] for it, so an executor cannot invent a command for
/// the end of the plan.
pub fn run_plan(
    executor: &mut dyn Executor,
    steps: &[PlanStep],
    progress: &mut dyn FnMut(usize, &PlanStep),
) -> Result<Vec<StepOutcome>, PlanRunError> {
    let mut outcomes = Vec::with_capacity(steps.len());
    for (index, step) in steps.iter().enumerate() {
        progress(index, step);
        if let Some(why) = step.skip_reason() {
            outcomes.push(StepOutcome::new(format!("skipped: {why}")));
            continue;
        }
        // SABOTAGE (env-gated, test-only): treat live playback as a no-op so
        // the test asserting the step reaches the executor goes red.
        if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_PLAYBACK")
            && matches!(step, PlanStep::LivePlayback { .. })
        {
            outcomes.push(StepOutcome::new(
                "sabotage: live playback treated as a no-op",
            ));
            continue;
        }
        if matches!(step, PlanStep::Ready) {
            outcomes.push(StepOutcome::new("ready (terminal marker)"));
            continue;
        }
        match executor.run_step(step) {
            Ok(outcome) => outcomes.push(outcome),
            Err(error) if plan_sabotage_enabled("ABRAS_SABOTAGE_EASY_MODE_SWALLOW_FAILURE") => {
                // Wrong behaviour: a failed step must abort the plan.
                outcomes.push(StepOutcome::new(format!(
                    "{} failed but the sabotage swallowed the error: {error}",
                    step.kind()
                )));
            }
            Err(error) => {
                return Err(PlanRunError::StepFailed {
                    index,
                    step: Box::new(step.clone()),
                    error,
                });
            }
        }
    }
    Ok(outcomes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage legs accept only an explicit affirmative (`1` or `true`).
    #[test]
    fn easy_mode_sabotage_requires_an_explicit_affirmative() {
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_flag_value(off), "{off:?} must not enable a leg");
        }
    }

    fn manifest_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    /// A HUTUBS fixture directory with the two subjects these tests use. The
    /// files are empty: only their existence is preflighted, and no test bakes
    /// from them. This keeps the default suite independent of the real corpus.
    fn fixture_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "abras-easy-mode-fixture-{}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        for subject in ["pp52", "pp61"] {
            std::fs::write(dir.join(format!("{subject}{HUTUBS_FIXTURE_SUFFIX}")), b"")
                .expect("write fixture file");
        }
        dir
    }

    /// A corpus directory that has pp61 but **not** the spec default pp52,
    /// mirroring a machine where only a non-default subject was installed.
    fn partial_fixture_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "abras-easy-mode-partial-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create partial fixture dir");
        std::fs::write(dir.join(format!("pp61{HUTUBS_FIXTURE_SUFFIX}")), b"")
            .expect("write pp61 fixture file");
        dir
    }

    /// A directory with no `ppN_HRIRs_measured_uncompressed.sofa` file.
    fn empty_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "abras-easy-mode-empty-{}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create empty dir");
        dir
    }

    fn with_fixture_root(mut q: Questionnaire) -> Questionnaire {
        if q.hutubs_dir.is_none() {
            q.hutubs_dir = Some(fixture_root("steps"));
        }
        if q.pipewire_bin.is_none() {
            // Deterministic daemon resolution on any machine: the test binary
            // itself is an executable file, so the live-playback step carries
            // a `Daemon` target instead of depending on PATH.
            q.pipewire_bin = Some(std::env::current_exe().expect("test executable"));
        }
        q
    }

    /// A path that is guaranteed not to be an executable daemon.
    fn absent_daemon_path(tag: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "abras-easy-mode-no-daemon-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// Analytic exponential with a known RT60 (the same generator the
    /// `room::estimate` tests use): energy decays 60 dB per `rt60_s`.
    fn synthetic_exponential(rt60_s: f64, fs: u32) -> Vec<f32> {
        let fs_f = f64::from(fs);
        let samples = ((3.0 * rt60_s).max(0.6) * fs_f).round() as usize;
        (0..samples)
            .map(|i| 10.0_f64.powf(-3.0 * (i as f64 / fs_f) / rt60_s) as f32)
            .collect()
    }

    fn candidate(
        id: &str,
        rt60_s: f64,
        size_class: RoomSizeClass,
        content_fit: crate::room::estimate::ContentFit,
    ) -> MeasurementCandidate {
        MeasurementCandidate {
            id: id.to_string(),
            rt60_s,
            size_class,
            content_fit,
            source: crate::room::estimate::MeasurementSource::Measured,
        }
    }

    #[test]
    fn fec_prior_constants_match_the_spec_data() {
        use crate::hptf::fec;
        // The canonical prior lives in hptf::fec; Easy Mode only maps classes
        // onto it (no second `FecPrior` type exists).
        assert_eq!(fec::CLOSED_BACK_PEAK_HZ, 7_000.0);
        assert_eq!(fec::CLOSED_BACK_PEAK_DB, 1.50);
        assert_eq!(fec::IEM_NOTCH_MIN_HZ, 7_200.0);
        assert_eq!(fec::IEM_NOTCH_MAX_HZ, 9_200.0);
        assert_eq!(fec::IEM_NOTCH_Q, 6.0);
        assert!(
            (fec::IEM_NOTCH_MIN_DEPTH_DB..=fec::IEM_NOTCH_MAX_DEPTH_DB)
                .contains(&fec::IEM_NOTCH_DEFAULT_DEPTH_DB)
        );
        let params = fec::Iem711Params::default();
        assert!(
            (fec::IEM_NOTCH_MIN_HZ..=fec::IEM_NOTCH_MAX_HZ).contains(&params.notch_hz),
            "default notch {} outside the insertion-resonance band",
            params.notch_hz
        );
        assert_eq!(params.q, fec::IEM_NOTCH_Q);
        assert_eq!(
            fec_prior_for(HeadphoneClass::OpenBack),
            fec::FecPrior::OpenBack
        );
        assert_eq!(
            fec_prior_for(HeadphoneClass::ClosedBack),
            fec::FecPrior::ClosedBack
        );
        assert_eq!(
            fec_prior_for(HeadphoneClass::Iem711),
            fec::FecPrior::Iem711(params)
        );
        assert_eq!(fec_prior_label(&fec::FecPrior::OpenBack), "open-back");
        assert_eq!(fec_prior_label(&fec::FecPrior::ClosedBack), "closed-back");
        assert_eq!(fec_prior_label(&fec::FecPrior::Iem711(params)), "IEM (711)");
    }

    #[test]
    fn questionnaire_defaults_are_valid_and_map_to_the_reference_chain() {
        let q = Questionnaire::default();
        q.validate().expect("defaults must validate");
        let s = plan(&q).expect("default plan must succeed");
        assert_eq!(s.fec_prior.value, FecPrior::OpenBack);
        assert_eq!(s.dtf_mode.value, DtfMode::DownstreamKb5000);
        // Music + Medium -> FDTD.
        assert_eq!(s.renderer_chain.value, RendererChain::Fdtd);
        assert_eq!(s.hrtf_source.value, HrtfSource::DefaultPp52);
        assert_eq!(s.room_preset.value, RoomPreset::ControlRoom);
        assert!(
            s.room_refinement.is_none(),
            "no measured IR may fabricate a refinement"
        );
        for why in [
            &s.fec_prior.auto_why,
            &s.dtf_mode.auto_why,
            &s.renderer_chain.auto_why,
            &s.hrtf_source.auto_why,
            &s.room_preset.auto_why,
        ] {
            assert!(!why.is_empty(), "every auto pick must carry a why");
            assert!(!why.contains('\n'), "the why is one line");
        }
    }

    #[test]
    fn open_back_uses_the_unity_fec_and_the_downstream_dtf_bridge() {
        let q = Questionnaire {
            headphone: HeadphoneClass::OpenBack,
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("open-back plan");
        assert_eq!(s.fec_prior.value, FecPrior::OpenBack);
        assert!(s.fec_prior.auto_why.contains("open-back"));
        // Wave-G decision 3: the standalone bake has no shipped target curve,
        // so the auto pick is the downstream bridge and the why says why.
        assert_eq!(s.dtf_mode.value, DtfMode::DownstreamKb5000);
        assert!(
            s.dtf_mode.auto_why.contains("target curve"),
            "{}",
            s.dtf_mode.auto_why
        );
    }

    #[test]
    fn closed_back_prior_is_1_50_db_at_7_khz_and_uses_the_downstream_bridge() {
        let q = Questionnaire {
            headphone: HeadphoneClass::ClosedBack,
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("closed-back plan");
        assert_eq!(s.fec_prior.value, FecPrior::ClosedBack);
        // The canonical prior's constants are pinned in hptf::fec.
        use crate::hptf::fec;
        assert_eq!(fec::CLOSED_BACK_PEAK_HZ, 7_000.0);
        assert_eq!(fec::CLOSED_BACK_PEAK_DB, 1.50);
        assert!(s.fec_prior.auto_why.contains("closed-back"));
        assert_eq!(s.dtf_mode.value, DtfMode::DownstreamKb5000);
        assert!(s.dtf_mode.auto_why.contains("KB5000_7"));
    }

    #[test]
    fn iem_711_prior_is_the_7_2_to_9_2_khz_anti_resonance_notch() {
        let q = Questionnaire {
            headphone: HeadphoneClass::Iem711,
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("IEM plan");
        use crate::hptf::fec;
        let FecPrior::Iem711(params) = s.fec_prior.value else {
            panic!(
                "IEM class must select the Iem711 prior, got {:?}",
                s.fec_prior.value
            )
        };
        assert!(
            (fec::IEM_NOTCH_MIN_HZ..=fec::IEM_NOTCH_MAX_HZ).contains(&params.notch_hz),
            "notch center {} outside the 7.2-9.2 kHz resonance band",
            params.notch_hz
        );
        assert_eq!(params.notch_hz, 8_200.0);
        assert_eq!(params.depth_db, -6.0);
        assert_eq!(params.q, 6.0);
        assert!(s.fec_prior.auto_why.contains("7.2-9.2 kHz"));
        assert_eq!(s.dtf_mode.value, DtfMode::DownstreamKb5000);
        assert!(
            s.dtf_mode.auto_why.contains("target curve"),
            "{}",
            s.dtf_mode.auto_why
        );
    }

    #[test]
    fn content_and_room_select_the_renderer_chain_matrix() {
        let cases = [
            (Content::Games, RoomClass::Small, RendererChain::Gfdn),
            (Content::Games, RoomClass::Medium, RendererChain::Gfdn),
            (Content::Games, RoomClass::Large, RendererChain::Gfdn),
            (Content::Music, RoomClass::Small, RendererChain::Fdtd),
            (Content::Music, RoomClass::Medium, RendererChain::Fdtd),
            (Content::Music, RoomClass::Large, RendererChain::Hybrid),
            (Content::Movies, RoomClass::Small, RendererChain::Hybrid),
            (Content::Movies, RoomClass::Medium, RendererChain::Hybrid),
            (Content::Movies, RoomClass::Large, RendererChain::Hybrid),
        ];
        for (content, room, want) in cases {
            let q = Questionnaire {
                content,
                room,
                ..Questionnaire::default()
            };
            let s = plan(&q).expect("matrix plan");
            assert_eq!(
                s.renderer_chain.value, want,
                "content={:?} room={:?}",
                content, room
            );
            assert!(s.renderer_chain.auto_why.contains(content.label()));
            assert!(s.renderer_chain.auto_why.contains(room.label()));
        }
    }

    /// I-2: every chain names a distinct DSP route and a distinct exact call
    /// site. A chain whose route equals another's would be a label with no
    /// behavior; the executor matches on `dsp_route`, so the routes must be
    /// pairwise distinct.
    #[test]
    fn every_renderer_chain_routes_to_its_own_engine() {
        let routes: Vec<RoomDspRoute> = RendererChain::ALL.iter().map(|c| c.dsp_route()).collect();
        for i in 0..routes.len() {
            for j in (i + 1)..routes.len() {
                assert_ne!(
                    routes[i],
                    routes[j],
                    "{:?} and {:?} share a DSP route",
                    RendererChain::ALL[i],
                    RendererChain::ALL[j]
                );
                assert_ne!(
                    RendererChain::ALL[i].entry_point(),
                    RendererChain::ALL[j].entry_point(),
                    "{:?} and {:?} share an entry point",
                    RendererChain::ALL[i],
                    RendererChain::ALL[j]
                );
            }
        }
        assert_eq!(RendererChain::Gfdn.dsp_route(), RoomDspRoute::GfdnLateField);
        assert_eq!(
            RendererChain::Fdtd.dsp_route(),
            RoomDspRoute::FdtdEarlyField
        );
        assert_eq!(
            RendererChain::Hybrid.dsp_route(),
            RoomDspRoute::FdtdEarlyPlusGfdnTail
        );
        // The provenance string must name the engine the route executes.
        assert!(RendererChain::Gfdn.entry_point().contains("Gfdn"));
        assert!(RendererChain::Fdtd.entry_point().contains("direct_early"));
        assert!(!RendererChain::Hybrid.entry_point().contains("direct_early"));
        for chain in RendererChain::ALL {
            assert!(
                chain.label().len() > 1 && chain.dsp_route().label().len() > 1,
                "chain {chain:?} has an empty label"
            );
        }
    }

    #[test]
    fn an_existing_scan_capture_dir_selects_the_personalized_hrtf() {
        let dir = manifest_dir();
        assert!(dir.is_dir(), "test fixture directory must exist");
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(dir.clone()),
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("scan plan");
        assert_eq!(s.hrtf_source.value, HrtfSource::ScanCapture);
        assert!(s.hrtf_source.auto_why.contains("scan"));
        assert!(s.hrtf_source.auto_why.contains(&dir.display().to_string()));
    }

    #[test]
    fn without_a_scan_the_default_hutubs_pp52_is_chosen_with_a_why() {
        let q = Questionnaire {
            scan: ScanAvailability::None,
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("no-scan plan");
        assert_eq!(s.hrtf_source.value, HrtfSource::DefaultPp52);
        assert!(
            s.hrtf_source.auto_why.contains("pp52"),
            "the no-scan why must name the default HUTUBS pp52, got {:?}",
            s.hrtf_source.auto_why
        );
    }

    #[test]
    fn a_missing_scan_capture_dir_is_a_loud_error_with_the_path() {
        let missing = manifest_dir().join("no-such-easy-mode-capture-dir");
        assert!(!missing.exists(), "fixture path must not exist");
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(missing.clone()),
            ..Questionnaire::default()
        };
        let err = plan(&q).expect_err(
            "a requested scan whose capture dir is missing must never fall back to the default HRTF",
        );
        assert_eq!(
            err,
            EasyModeError::MissingScanDir {
                path: missing.clone()
            }
        );
        let msg = err.to_string();
        assert!(
            msg.contains(&missing.display().to_string()),
            "the error must carry the missing path, got {msg:?}"
        );
        assert!(msg.contains("rule 11"));
        // The un-sabotaged pre-flight agrees and is never overridden by a pick.
        assert_eq!(
            q.validate(),
            Err(EasyModeError::MissingScanDir { path: missing })
        );
    }

    #[test]
    fn a_file_in_place_of_a_capture_dir_is_a_loud_error() {
        let file = manifest_dir().join("Cargo.toml");
        assert!(file.is_file(), "test fixture file must exist");
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(file.clone()),
            ..Questionnaire::default()
        };
        assert_eq!(plan(&q), Err(EasyModeError::ScanPathNotDir { path: file }));
    }

    #[test]
    fn overrides_replace_the_value_but_keep_the_auto_provenance() {
        let base = plan(&Questionnaire::default()).expect("base plan");
        let auto_fec_why = base.fec_prior.auto_why.clone();
        let auto_chain_why = base.renderer_chain.auto_why.clone();
        let tuned = base
            .with_fec_prior(FecPrior::ClosedBack, "user says the cups are closed")
            .with_dtf_mode(
                DtfMode::DownstreamKb5000,
                "user runs a downstream Harman chain",
            )
            .with_renderer_chain(RendererChain::Gfdn, "user prefers the lightest chain")
            .with_hrtf_source(
                HrtfSource::HutubsPick {
                    subject: "pp61".to_string(),
                },
                "estimator picked pp61",
            );

        assert_eq!(tuned.fec_prior.value, FecPrior::ClosedBack);
        assert_eq!(
            tuned.fec_prior.auto_why, auto_fec_why,
            "an override must keep the original auto reason in the record"
        );
        assert_eq!(
            tuned.fec_prior.override_why.as_deref(),
            Some("user says the cups are closed")
        );
        assert_eq!(tuned.fec_prior.why(), "user says the cups are closed");

        assert_eq!(tuned.dtf_mode.value, DtfMode::DownstreamKb5000);
        assert!(!tuned.dtf_mode.auto_why.is_empty());

        assert_eq!(tuned.renderer_chain.value, RendererChain::Gfdn);
        assert_eq!(tuned.renderer_chain.auto_why, auto_chain_why);

        assert_eq!(
            tuned.hrtf_source.value,
            HrtfSource::HutubsPick {
                subject: "pp61".to_string()
            }
        );
        assert_eq!(tuned.hrtf_source.why(), "estimator picked pp61");
    }

    // --- plan construction + executor boundary -----------------------------

    #[derive(Default)]
    struct FakeExecutor {
        calls: Vec<PlanStep>,
        fail_at: Option<usize>,
    }

    impl Executor for FakeExecutor {
        fn run_step(&mut self, step: &PlanStep) -> Result<StepOutcome, StepError> {
            let index = self.calls.len();
            self.calls.push(step.clone());
            if self.fail_at == Some(index) {
                return Err(StepError::new("fake executor failure"));
            }
            Ok(StepOutcome::new(format!("ran {}", step.kind())))
        }
    }

    fn steps_for(q: &Questionnaire) -> Vec<PlanStep> {
        // Every plan needs a corpus to preflight, so the tests pin their own
        // fixture directory instead of depending on the installed cache. The
        // KB5000 roots are empty for the same reason: a discovery test must
        // not pick up the operator's real `kb5000_7.csv`.
        let q = with_fixture_root(q.clone());
        let settings = plan(&q).expect("settings");
        plan_steps_with_roots(&q, &settings, &crate::hptf_target::Kb5000Roots::none())
            .expect("plan steps")
    }

    #[test]
    fn scanned_plan_is_scan_then_bake_then_bridge_then_room_then_install_then_verify_then_live_playback_then_ready()
     {
        let dir = manifest_dir();
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(dir.clone()),
            ..Questionnaire::default()
        };
        let steps = steps_for(&q);
        let kinds: Vec<&str> = steps.iter().map(PlanStep::kind).collect();
        assert_eq!(
            kinds,
            [
                "scan",
                "hrtf-bake",
                "downstream-eq",
                "room-synthesis",
                "install",
                "verify",
                "live-playback",
                "ready"
            ]
        );
        assert_eq!(steps[0].entry_point(), "abras-scan");
        assert_eq!(
            steps[1].entry_point(),
            "abras --sofa-out (sofa::synthesize_bem_hrirs)"
        );
        assert_eq!(
            steps[2].entry_point(),
            "abras --downstream-eq kb5000_7 --sofa <work>/hrtf/baked.sofa \
             [--target-base <kb5000_7.csv>]"
        );
        assert_eq!(
            steps[3].entry_point(),
            "plus::KernelBank::synthesize_direct_early_cached_with_heights_measured"
        );
        assert_eq!(
            steps[4].entry_point(),
            "Settings::profile_json (abras --profile-save)"
        );
        assert_eq!(steps[5].entry_point(), "abras-verify --require-all");
        assert_eq!(
            steps[6].entry_point(),
            "abras-pipewire --connect --ipc-socket <work>/run/abras-pipewire.sock \
             --bundle <work>/profile/profile.json"
        );
        assert_eq!(steps[7].entry_point(), "— (terminal marker; no command)");

        assert_eq!(
            steps[0].parameters(),
            vec![("capture_dir", dir.display().to_string())]
        );
        // The scan step's input is the user's capture directory; its product
        // is the work-dir scan artifact, and the bake consumes that artifact.
        let work = WorkDir::new("/work/easy-mode-scan");
        assert_eq!(
            steps[0].outputs(&work),
            vec![StepArtifact::ScanCapture(work.scan_capture())]
        );
        match &steps[1] {
            PlanStep::HrtfBake {
                source,
                dtf_mode,
                fec_prior,
                hptf_target,
                source_why,
            } => {
                assert_eq!(source, &HrtfSource::ScanCapture);
                assert_eq!(*dtf_mode, DtfMode::DownstreamKb5000);
                assert_eq!(*fec_prior, FecPrior::OpenBack);
                assert!(
                    hptf_target.is_none(),
                    "the downstream bridge carries no target curve"
                );
                assert!(
                    source_why.is_none(),
                    "the scan source needs no fallback why"
                );
                assert_eq!(
                    steps[1].inputs(&work),
                    vec![StepArtifact::ScanCapture(work.scan_capture())],
                    "the bake must consume the scan output artifact"
                );
            }
            other => panic!("step 1 must be HrtfBake, got {other:?}"),
        }
        assert_eq!(
            steps[3].parameters(),
            vec![
                ("room", "medium".to_string()),
                ("size_class", "Medium".to_string()),
                ("chain", "FDTD".to_string()),
                ("preset", "Control Room (BS.1116)".to_string()),
                ("plus_profile", "studio".to_string()),
                ("quality", "production".to_string()),
            ]
        );
        match &steps[6] {
            PlanStep::LivePlayback {
                dry_run,
                daemon,
                skip_why,
            } => {
                assert!(*dry_run, "live playback must dry-run by default");
                assert!(
                    daemon.is_some(),
                    "the test pins an executable daemon program"
                );
                assert!(skip_why.is_none(), "a resolved daemon is never skipped");
            }
            other => panic!("step 6 must be LivePlayback, got {other:?}"),
        }
        assert_eq!(
            steps[6].inputs(&work),
            vec![StepArtifact::ProfileBundle(work.profile_bundle())],
            "the audition daemon loads the installed bundle"
        );
        assert!(steps[6].outputs(&work).is_empty());
    }

    #[test]
    fn unscanned_plan_skips_the_scan_and_bakes_the_default_pp52() {
        let q = Questionnaire::default();
        let steps = steps_for(&q);
        let kinds: Vec<&str> = steps.iter().map(PlanStep::kind).collect();
        assert_eq!(
            kinds,
            [
                "hrtf-bake",
                "downstream-eq",
                "room-synthesis",
                "install",
                "verify",
                "live-playback",
                "ready"
            ]
        );
        assert!(!steps.iter().any(|step| step.kind() == "scan"));
        match &steps[0] {
            PlanStep::HrtfBake { source, .. } => {
                assert_eq!(source, &HrtfSource::DefaultPp52);
            }
            other => panic!("step 0 must be HrtfBake, got {other:?}"),
        }
        assert_eq!(
            steps[0].entry_point(),
            "hrtf_dataset::MeasuredSubject::from_sofa"
        );
    }

    #[test]
    fn every_headphone_class_carries_its_fec_and_dtf_into_the_bake_step() {
        use crate::hptf::fec::Iem711Params;
        let cases = [
            (
                HeadphoneClass::OpenBack,
                FecPrior::OpenBack,
                DtfMode::DownstreamKb5000,
            ),
            (
                HeadphoneClass::ClosedBack,
                FecPrior::ClosedBack,
                DtfMode::DownstreamKb5000,
            ),
            (
                HeadphoneClass::Iem711,
                FecPrior::Iem711(Iem711Params::default()),
                DtfMode::DownstreamKb5000,
            ),
        ];
        for (class, want_fec, want_dtf) in cases {
            let q = Questionnaire {
                headphone: class,
                ..Questionnaire::default()
            };
            let steps = steps_for(&q);
            let bake = steps
                .iter()
                .find_map(|step| match step {
                    PlanStep::HrtfBake {
                        fec_prior,
                        dtf_mode,
                        ..
                    } => Some((*fec_prior, *dtf_mode)),
                    _ => None,
                })
                .expect("plan must contain one HRTF bake step");
            assert_eq!(bake, (want_fec, want_dtf), "class {:?}", class);
        }
    }

    /// A knot file for the standalone-bake tests, written once per tag.
    fn target_curve_file(tag: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "abras-easy-mode-target-{}-{tag}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create target dir");
        let path = dir.join("df-target.csv");
        std::fs::write(&path, text).expect("write the target curve");
        path
    }

    /// H4: a `StandaloneBaked` plan without a resolved `hptf.target_curve`
    /// refuses typed, naming the key — no flat fallback, no step.
    #[test]
    fn standalone_baked_without_a_target_curve_is_refused_typed() {
        let q = with_fixture_root(Questionnaire::default());
        let settings = plan(&q)
            .expect("settings")
            .with_dtf_mode(DtfMode::StandaloneBaked, "test override");
        assert_eq!(
            plan_steps(&q, &settings),
            Err(EasyModeError::MissingHptfTarget {
                key: "hptf.target_curve"
            }),
            "an absent target must refuse the plan, never fabricate a curve"
        );

        // A configured path that does not exist is a typed refusal naming it.
        let missing = target_curve_file("missing", "").with_file_name("gone.csv");
        let q = Questionnaire {
            hptf_target: Some(missing.clone()),
            ..with_fixture_root(Questionnaire::default())
        };
        match plan_steps(&q, &settings) {
            Err(EasyModeError::InvalidHptfTarget { path, .. }) => assert_eq!(path, missing),
            other => panic!("a missing target file must refuse typed, got {other:?}"),
        }

        // A file the importer rejects refuses too, naming the offending line.
        // Reversed frequencies are sorted by the importer, so the fixture is
        // genuinely malformed instead.
        let bad = target_curve_file("malformed", "20,0\nnot-a-number,1\n");
        let q = Questionnaire {
            hptf_target: Some(bad.clone()),
            ..with_fixture_root(Questionnaire::default())
        };
        match plan_steps(&q, &settings) {
            Err(EasyModeError::InvalidHptfTarget { path, reason }) => {
                assert_eq!(path, bad);
                assert!(
                    reason.contains("line 2") && reason.contains("not a number"),
                    "the refusal must carry the parser's reason: {reason}"
                );
            }
            other => panic!("an invalid target curve must refuse typed, got {other:?}"),
        }
    }

    /// H4: with a resolved target the `StandaloneBaked` step carries it and
    /// its entry point names the baker; the downstream step keeps the adapter.
    #[test]
    fn standalone_baked_carries_the_target_and_names_the_baker() {
        let target = target_curve_file("valid", "20,-6.0\n1000,0.0\n20000,-4.5\n");
        let q = Questionnaire {
            hptf_target: Some(target.clone()),
            ..with_fixture_root(Questionnaire::default())
        };
        let auto = plan(&q).expect("settings");
        let standalone = auto
            .clone()
            .with_dtf_mode(DtfMode::StandaloneBaked, "operator supplied a target");
        let steps = plan_steps(&q, &standalone).expect("a target makes the plan buildable");
        match &steps[0] {
            PlanStep::HrtfBake {
                dtf_mode,
                hptf_target,
                ..
            } => {
                assert_eq!(*dtf_mode, DtfMode::StandaloneBaked);
                assert_eq!(hptf_target.as_deref(), Some(target.as_path()));
            }
            other => panic!("step 0 must be HrtfBake, got {other:?}"),
        }
        assert_eq!(
            steps[0].entry_point(),
            "sofa::bake_regime2_headphone_correction"
        );
        assert!(
            steps[0]
                .parameters()
                .contains(&("hptf_target", target.display().to_string())),
            "the step parameters must carry the resolved target: {:?}",
            steps[0].parameters()
        );

        // The downstream bridge takes no target and keeps its adapter claim.
        let downstream = plan_steps(&q, &auto).expect("downstream plan");
        match &downstream[0] {
            PlanStep::HrtfBake { hptf_target, .. } => assert!(hptf_target.is_none()),
            other => panic!("step 0 must be HrtfBake, got {other:?}"),
        }
        assert_eq!(
            downstream[0].entry_point(),
            "hrtf_dataset::MeasuredSubject::from_sofa"
        );
    }

    /// H4b: a scan bake writes a BEM SOFA and cannot apply the standalone
    /// Regime-2 correction, so `plan_steps` refuses the pair before it becomes
    /// a step — the resolved `hptf.target_curve` would be inert. The refusal
    /// names the combination, not the target, so it fires even without one.
    #[test]
    fn standalone_baked_with_a_scan_capture_is_refused_by_the_plan_builder() {
        let target = target_curve_file("scan-standalone", "20,-6.0\n1000,0.0\n20000,-4.5\n");
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(manifest_dir()),
            hptf_target: Some(target),
            ..Questionnaire::default()
        };
        let auto = plan(&q).expect("scan plan");
        assert_eq!(auto.hrtf_source.value, HrtfSource::ScanCapture);
        let standalone = auto
            .clone()
            .with_dtf_mode(DtfMode::StandaloneBaked, "operator supplied a target");
        assert_eq!(
            plan_steps(&q, &standalone),
            Err(EasyModeError::StandaloneBakedFromScan),
            "the invalid pair must never become a step, target or not"
        );

        // The pair is the root cause: the refusal fires before the target is
        // consulted, so an absent target is not the error that surfaces.
        let without_target = Questionnaire {
            hptf_target: None,
            ..q.clone()
        };
        assert_eq!(
            plan_steps(&without_target, &standalone),
            Err(EasyModeError::StandaloneBakedFromScan)
        );

        // The same scan source on the downstream bridge still builds its step
        // (the plan starts with the Scan step, so find the bake by kind).
        let downstream = plan_steps(&q, &auto).expect("downstream scan plan");
        let bake = downstream
            .iter()
            .find(|step| matches!(step, PlanStep::HrtfBake { .. }))
            .expect("the downstream scan plan must contain the bake step");
        assert!(
            matches!(
                bake,
                PlanStep::HrtfBake {
                    source: HrtfSource::ScanCapture,
                    dtf_mode: DtfMode::DownstreamKb5000,
                    hptf_target: None,
                    ..
                }
            ),
            "the downstream scan bake must stay buildable, got {bake:?}"
        );
    }

    /// H9: the auto-selected downstream mode is executable — the plan runs the
    /// real `--downstream-eq kb5000_7` bridge on the bake's artifact, before
    /// room synthesis consumes that artifact as its head.
    #[test]
    fn downstream_plan_emits_the_bridge_step_exactly_when_the_mode_selects_it() {
        let q = with_fixture_root(Questionnaire::default());
        let auto = plan(&q).expect("settings");
        assert_eq!(auto.dtf_mode.value, DtfMode::DownstreamKb5000);
        // Hermetic: no discovery root, so the step carries no `target_base`
        // even on a machine where the operator's kb5000_7.csv exists.
        let steps = plan_steps_with_roots(&q, &auto, &crate::hptf_target::Kb5000Roots::none())
            .expect("downstream plan");
        let position = |kind: &str| {
            steps
                .iter()
                .position(|step| step.kind() == kind)
                .unwrap_or_else(|| panic!("plan has no {kind} step: {steps:?}"))
        };
        let (bake, bridge, room) = (
            position("hrtf-bake"),
            position("downstream-eq"),
            position("room-synthesis"),
        );
        assert!(
            bake < bridge && bridge < room,
            "the bridge must run on the baked set before room synthesis: {steps:?}"
        );
        assert_eq!(
            steps
                .iter()
                .filter(|step| step.kind() == "downstream-eq")
                .count(),
            1,
            "exactly one bridge step, no matter how the mode was selected"
        );
        let step = &steps[bridge];
        assert_eq!(
            step.entry_point(),
            "abras --downstream-eq kb5000_7 --sofa <work>/hrtf/baked.sofa \
             [--target-base <kb5000_7.csv>]"
        );
        assert!(
            step.entry_point().contains("--downstream-eq kb5000_7"),
            "the recipe must name the real CLI flag and the KB5000_7 recipe"
        );
        // The recipe constant is a real catalogue key the CLI action resolves,
        // not a spelling that only exists in this plan.
        let preset = crate::hptf_target::target_preset(DOWNSTREAM_EQ_RECIPE)
            .expect("the plan's recipe must be a real --downstream-eq catalogue key");
        assert_eq!(preset.name, DOWNSTREAM_EQ_BRIDGE);
        assert_eq!(preset.key, "kb5000-7");
        let params = step.parameters();
        assert!(
            params.contains(&("recipe", "kb5000_7".to_string())),
            "{params:?}"
        );
        assert!(
            params.contains(&("bridge", "KB5000_7 (Olive & Clark 2025)".to_string())),
            "the parameters must name the catalogue bridge: {params:?}"
        );
        assert!(
            params.contains(&("clamp_db", "±3.5".to_string())),
            "the step must state the bridge's regularizer: {params:?}"
        );
        assert!(
            !params.iter().any(|(key, _)| *key == "target_base"),
            "without an operator curve the step must not fabricate one: {params:?}"
        );
        // The bridge reads and rewrites the bake's fixed artifact, so both
        // later consumers (room synthesis, install) see the bridged DTF.
        let work = WorkDir::new("/work/easy-mode-downstream");
        assert_eq!(
            step.inputs(&work),
            vec![StepArtifact::BakedHrtf(work.baked_hrtf())]
        );
        assert_eq!(
            step.outputs(&work),
            vec![StepArtifact::BakedHrtf(work.baked_hrtf())]
        );
        assert_eq!(step.skip_reason(), None);

        // An explicit downstream override selects the same step.
        let tuned = auto.clone().with_dtf_mode(
            DtfMode::DownstreamKb5000,
            "user runs a downstream Harman chain",
        );
        let tuned_steps =
            plan_steps_with_roots(&q, &tuned, &crate::hptf_target::Kb5000Roots::none())
                .expect("explicit downstream plan");
        assert_eq!(
            tuned_steps
                .iter()
                .filter(|step| step.kind() == "downstream-eq")
                .count(),
            1
        );
    }

    /// H9: the standalone bake folds its correction into the file, so the plan
    /// must not also run the downstream bridge.
    #[test]
    fn standalone_baked_plan_omits_the_downstream_bridge_step() {
        let target = target_curve_file("downstream-omit", "20,-6.0\n1000,0.0\n20000,-4.5\n");
        let q = Questionnaire {
            hptf_target: Some(target.clone()),
            ..with_fixture_root(Questionnaire::default())
        };
        let auto = plan(&q).expect("settings");
        let standalone = auto
            .clone()
            .with_dtf_mode(DtfMode::StandaloneBaked, "operator supplied a target");
        let steps = plan_steps(&q, &standalone).expect("standalone plan");
        assert!(
            !steps
                .iter()
                .any(|step| matches!(step, PlanStep::DownstreamEq { .. })),
            "the standalone bake applies the correction itself: {steps:?}"
        );
        let kinds: Vec<&str> = steps.iter().map(PlanStep::kind).collect();
        assert_eq!(
            kinds,
            [
                "hrtf-bake",
                "room-synthesis",
                "install",
                "verify",
                "live-playback",
                "ready"
            ],
            "the standalone plan keeps its step sequence"
        );
        // The bake, not a bridge step, carries the operator's target.
        match &steps[0] {
            PlanStep::HrtfBake {
                dtf_mode,
                hptf_target,
                ..
            } => {
                assert_eq!(*dtf_mode, DtfMode::StandaloneBaked);
                assert_eq!(hptf_target.as_deref(), Some(target.as_path()));
            }
            other => panic!("step 0 must be HrtfBake, got {other:?}"),
        }
    }

    /// H9: the bridge recipe's published baseline is not embedded, so the
    /// plan carries the operator's `hptf.target_curve` copy as `--target-base`
    /// when supplied, and validates it before it becomes a step. An absent
    /// curve is not a plan refusal: the executor's typed `BaselineRequired`
    /// names `kb5000_7.csv`, and nothing is fabricated here.
    #[test]
    fn downstream_step_carries_the_operator_baseline_and_refuses_an_invalid_one() {
        let target = target_curve_file("downstream-base", "20,-6.0\n1000,0.0\n20000,-4.5\n");
        let q = Questionnaire {
            hptf_target: Some(target.clone()),
            ..with_fixture_root(Questionnaire::default())
        };
        let settings = plan(&q).expect("settings");
        let steps = plan_steps(&q, &settings).expect("downstream plan");
        let bridge = steps
            .iter()
            .find(|step| matches!(step, PlanStep::DownstreamEq { .. }))
            .expect("the downstream plan must contain the bridge step");
        assert!(
            bridge
                .parameters()
                .contains(&("target_base", target.display().to_string())),
            "the step must carry the operator's baseline: {:?}",
            bridge.parameters()
        );

        // A malformed baseline refuses typed, naming the file and the line,
        // before any step exists. A descending export is *accepted* now (the
        // importer sorts it), so this file is malformed rather than reversed.
        let bad = target_curve_file("downstream-malformed", "20,0\nnot-a-number,1\n");
        let q_bad = Questionnaire {
            hptf_target: Some(bad.clone()),
            ..with_fixture_root(Questionnaire::default())
        };
        let settings_bad = plan(&q_bad).expect("settings");
        match plan_steps(&q_bad, &settings_bad) {
            Err(EasyModeError::InvalidHptfTarget { path, reason }) => {
                assert_eq!(path, bad);
                assert!(reason.contains("line 2"), "{reason}");
                assert!(reason.contains("not a number"), "{reason}");
            }
            other => panic!("an invalid baseline must refuse typed, got {other:?}"),
        }
    }

    /// The downstream plan discovers the operator's KB5000_7 copy when the
    /// questionnaire names none: an empty data root keeps `target_base` absent
    /// (the executor's `BaselineRequired` still fires), and a data root with
    /// the file carries its path. Both branches are exercised with a temporary
    /// XDG data home, so the test is independent of this machine's install.
    #[test]
    fn downstream_plan_discovers_the_kb5000_baseline_when_the_questionnaire_names_none() {
        use crate::hptf_target::{KB5000_BASELINE_FILE, Kb5000Roots};

        let q = with_fixture_root(Questionnaire::default());
        assert_eq!(q.hptf_target, None, "this test needs an absent answer");
        let settings = plan(&q).expect("settings");
        assert_eq!(settings.dtf_mode.value, DtfMode::DownstreamKb5000);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("abras-easy-kb5000-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&root).expect("temp root");

        let target_base = |roots: &Kb5000Roots| {
            plan_steps_with_roots(&q, &settings, roots)
                .expect("downstream plan")
                .into_iter()
                .find_map(|step| match step {
                    PlanStep::DownstreamEq { target_base } => Some(target_base),
                    _ => None,
                })
                .expect("the downstream plan must contain the bridge step")
        };

        let empty = Kb5000Roots {
            xdg_data_home: Some(root.clone()),
            ..Kb5000Roots::none()
        };
        assert_eq!(
            target_base(&empty),
            None,
            "no installed file must leave the executor's BaselineRequired intact"
        );

        let data = root.join("abras");
        std::fs::create_dir_all(&data).expect("temp data dir");
        let file = data.join(KB5000_BASELINE_FILE);
        std::fs::write(&file, "20,-6\n1000,0\n20000,-4.5\n").expect("temp baseline");
        assert_eq!(target_base(&empty), Some(file));

        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[test]
    fn install_step_carries_the_platform_answer_and_its_entry_point() {
        for platform in [
            Platform::LinuxPipewire,
            Platform::WindowsWasapi,
            Platform::Offline,
        ] {
            let q = Questionnaire {
                platform,
                ..Questionnaire::default()
            };
            let steps = steps_for(&q);
            let install = steps
                .iter()
                .find(|step| matches!(step, PlanStep::Install { .. }))
                .expect("plan must contain one install step");
            assert_eq!(install, &PlanStep::Install { platform });
            // The step writes the bundle; `abras-pipewire --bundle` is the
            // startup-only consumer, applied by the live-playback step.
            assert_eq!(
                install.entry_point(),
                "Settings::profile_json (abras --profile-save)"
            );
            let work = WorkDir::new("/work/easy-mode-install");
            assert_eq!(
                install.inputs(&work),
                vec![
                    StepArtifact::BakedHrtf(work.baked_hrtf()),
                    StepArtifact::RoomBrir(work.room_brir()),
                ],
                "install hashes the baked HRTF into head.sofa and ships the room BRIR \
                 inside the bundle (bake.assets.brir)"
            );
            assert_eq!(
                install.parameters(),
                vec![("platform", platform.label().to_string())]
            );
        }
    }

    #[test]
    fn room_class_maps_onto_the_estimator_vocabulary() {
        use crate::room::estimate::RoomSizeClass;
        for (room, size) in [
            (RoomClass::Small, RoomSizeClass::Small),
            (RoomClass::Medium, RoomSizeClass::Medium),
            (RoomClass::Large, RoomSizeClass::Large),
        ] {
            assert_eq!(RoomSizeClass::from(room), size);
            assert_eq!(RoomClass::from(size), room);
        }
    }

    #[test]
    fn a_requested_scan_cannot_be_silently_overridden_away() {
        let dir = manifest_dir();
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(dir.clone()),
            ..Questionnaire::default()
        };
        let settings = plan(&q)
            .expect("scan settings")
            .with_hrtf_source(HrtfSource::DefaultPp52, "test override");
        let err = plan_steps(&q, &settings).expect_err("skipping a requested scan must be refused");
        match &err {
            EasyModeError::InconsistentPlan { reason } => {
                assert!(reason.contains("requests a scan"), "{reason}");
                assert!(reason.contains(&dir.display().to_string()), "{reason}");
            }
            other => panic!("wrong error: {other:?}"),
        }
    }

    #[test]
    fn a_settings_scan_without_a_questionnaire_input_is_refused() {
        // The settings name the scan artifact; without a questionnaire capture
        // input there is nothing for `abras-scan` to read, so the plan refuses
        // instead of inventing a path.
        let settings = plan(&Questionnaire::default())
            .expect("base settings")
            .with_hrtf_source(HrtfSource::ScanCapture, "test override");
        let err = plan_steps(&Questionnaire::default(), &settings)
            .expect_err("a scan artifact with no capture input must be refused");
        match err {
            EasyModeError::InconsistentPlan { reason } => {
                assert!(reason.contains("no capture input"), "{reason}");
            }
            other => panic!("wrong error: {other:?}"),
        }
    }

    #[test]
    fn a_missing_capture_dir_is_refused_before_any_step_is_built() {
        let missing = manifest_dir().join("no-such-easy-mode-plan-capture");
        assert!(!missing.exists(), "fixture path must not exist");
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(missing.clone()),
            ..Questionnaire::default()
        };
        let settings = plan(&Questionnaire::default())
            .expect("base settings")
            .with_hrtf_source(HrtfSource::ScanCapture, "test override");
        let err = plan_steps(&q, &settings)
            .expect_err("a missing capture must refuse the plan before step 0");
        assert_eq!(err, EasyModeError::MissingScanDir { path: missing });
    }

    #[test]
    fn a_failure_stops_the_plan_and_reports_the_failing_step() {
        let steps = steps_for(&Questionnaire::default());
        // hrtf-bake, downstream-eq, room-synthesis, install, verify,
        // live-playback, ready.
        assert_eq!(steps.len(), 7);
        let mut executor = FakeExecutor {
            calls: Vec::new(),
            fail_at: Some(2),
        };
        let mut seen = Vec::new();
        let err = run_plan(&mut executor, &steps, &mut |index, step| {
            seen.push((index, step.kind()));
        })
        .expect_err("the failing step must stop the plan");
        assert_eq!(executor.calls.len(), 3, "no step after the failure may run");
        assert_eq!(executor.calls[2].kind(), "room-synthesis");
        assert_eq!(
            seen,
            [
                (0, "hrtf-bake"),
                (1, "downstream-eq"),
                (2, "room-synthesis")
            ]
        );
        match &err {
            PlanRunError::StepFailed { index, step, error } => {
                assert_eq!(*index, 2);
                assert_eq!(step.kind(), "room-synthesis");
                assert_eq!(error.message, "fake executor failure");
            }
        }
        assert!(err.to_string().contains("step 2"), "{err}");
    }

    #[test]
    fn progress_callback_sees_every_step_in_order() {
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(manifest_dir()),
            ..Questionnaire::default()
        };
        let steps = steps_for(&q);
        let mut executor = FakeExecutor::default();
        let mut seen = Vec::new();
        let outcomes = run_plan(&mut executor, &steps, &mut |index, step| {
            seen.push((index, step.kind()));
        })
        .expect("happy path");
        assert_eq!(outcomes.len(), steps.len());
        let want: Vec<(usize, &str)> = steps
            .iter()
            .enumerate()
            .map(|(index, step)| (index, step.kind()))
            .collect();
        assert_eq!(seen, want);
        // Ready is a terminal marker: `run_plan` synthesizes its outcome and
        // never dispatches it to the executor.
        let dispatched: Vec<PlanStep> = steps
            .iter()
            .filter(|step| !matches!(step, PlanStep::Ready))
            .cloned()
            .collect();
        assert_eq!(executor.calls, dispatched);
        assert_eq!(outcomes.len(), steps.len());
        assert_eq!(
            outcomes.last().expect("last outcome").artifacts,
            Vec::new(),
            "the terminal marker produces no artifact"
        );
    }

    // --- live playback (Easy mode drives the daemon) -----------------------

    /// A fake executor for the live-playback contract: it records the step and
    /// returns the simulated daemon result. The real driver reports ready only
    /// after the daemon's own `state` reply; these tests pin the plan side of
    /// that contract (dispatch identity, dry-run default, skip, abort).
    struct LivePlaybackExecutor {
        calls: Vec<PlanStep>,
        result: Result<String, StepError>,
    }

    impl Executor for LivePlaybackExecutor {
        fn run_step(&mut self, step: &PlanStep) -> Result<StepOutcome, StepError> {
            self.calls.push(step.clone());
            if matches!(step, PlanStep::LivePlayback { .. }) {
                return self.result.clone().map(StepOutcome::new);
            }
            Ok(StepOutcome::new(format!("ran {}", step.kind())))
        }
    }

    fn live_playback_step(q: &Questionnaire) -> (Vec<PlanStep>, usize) {
        let steps = steps_for(q);
        let index = steps
            .iter()
            .position(|step| matches!(step, PlanStep::LivePlayback { .. }))
            .expect("Linux plans carry a live-playback step");
        (steps, index)
    }

    #[test]
    fn live_playback_dry_runs_by_default_and_reaches_the_executor() {
        let (steps, index) = live_playback_step(&Questionnaire::default());
        match &steps[index] {
            PlanStep::LivePlayback {
                dry_run,
                daemon,
                skip_why,
            } => {
                assert!(*dry_run, "the default plan must not start the daemon");
                assert!(daemon.is_some(), "the pinned test binary is the daemon");
                assert!(skip_why.is_none(), "a resolved daemon is never skipped");
            }
            other => panic!("expected LivePlayback, got {other:?}"),
        }
        assert!(
            steps[index]
                .parameters()
                .contains(&("mode", "dry run".to_string())),
            "{:?}",
            steps[index].parameters()
        );
        let mut executor = LivePlaybackExecutor {
            calls: Vec::new(),
            result: Ok("dry run: would start the pinned daemon".to_string()),
        };
        let outcomes = run_plan(&mut executor, &steps, &mut |_, _| {}).expect("dry-run plan");
        // SABOTAGE: `ABRAS_SABOTAGE_EASY_MODE_PLAYBACK=1` replaces this dispatch
        // with a no-op outcome, so this identity assertion goes red.
        assert_eq!(executor.calls[index], steps[index]);
        assert_eq!(
            outcomes[index].detail,
            "dry run: would start the pinned daemon"
        );
    }

    #[test]
    fn an_opted_in_start_is_dispatched_and_ready_follows_only_after_readiness() {
        let q = Questionnaire {
            live_playback: true,
            ..Questionnaire::default()
        };
        let (steps, index) = live_playback_step(&q);
        match &steps[index] {
            PlanStep::LivePlayback { dry_run, .. } => {
                assert!(!dry_run, "the opt-in turns dry-run off");
            }
            other => panic!("expected LivePlayback, got {other:?}"),
        }
        let mut executor = LivePlaybackExecutor {
            calls: Vec::new(),
            result: Ok(
                "daemon reported ready (state from /work/run/abras-pipewire.sock: 48 kHz, \
                 plus renderer, room true)"
                    .to_string(),
            ),
        };
        let outcomes = run_plan(&mut executor, &steps, &mut |_, _| {})
            .expect("a ready daemon completes the plan");
        assert_eq!(executor.calls[index], steps[index]);
        assert!(outcomes[index].detail.contains("daemon reported ready"));
        assert_eq!(
            outcomes.last().expect("terminal").detail,
            "ready (terminal marker)"
        );
    }

    #[test]
    fn a_failed_start_aborts_before_ready_with_the_typed_error() {
        let q = Questionnaire {
            live_playback: true,
            ..Questionnaire::default()
        };
        let (steps, index) = live_playback_step(&q);
        let mut executor = LivePlaybackExecutor {
            calls: Vec::new(),
            result: Err(StepError::new(
                "daemon did not report ready within 15 s; stderr: bundle refused",
            )),
        };
        let err = run_plan(&mut executor, &steps, &mut |_, _| {})
            .expect_err("a failed start must abort the plan");
        match err {
            PlanRunError::StepFailed {
                index: failed,
                step,
                error,
            } => {
                assert_eq!(failed, index, "the live-playback step must be the failure");
                assert!(matches!(*step, PlanStep::LivePlayback { .. }));
                assert!(error.message.contains("did not report ready"));
            }
        }
        assert!(
            !executor
                .calls
                .iter()
                .any(|step| matches!(step, PlanStep::Ready)),
            "ready must never run after a failed start"
        );
    }

    #[test]
    fn an_absent_daemon_skips_live_playback_with_the_stated_reason() {
        let q = Questionnaire {
            pipewire_bin: Some(absent_daemon_path("skip")),
            ..Questionnaire::default()
        };
        let (steps, index) = live_playback_step(&q);
        let why = steps[index]
            .skip_reason()
            .expect("an absent daemon carries a skip reason")
            .to_string();
        assert!(why.contains("not an executable file"), "{why}");
        assert!(why.contains("skipped"), "{why}");
        assert!(matches!(
            &steps[index],
            PlanStep::LivePlayback { daemon: None, .. }
        ));
        assert!(
            steps[index]
                .parameters()
                .iter()
                .any(|(key, _)| *key == "skip_why")
        );
        let mut executor = LivePlaybackExecutor {
            calls: Vec::new(),
            result: Err(StepError::new("a skipped step must never be dispatched")),
        };
        let outcomes = run_plan(&mut executor, &steps, &mut |_, _| {})
            .expect("a skipped step is not a plan failure");
        assert!(
            !executor
                .calls
                .iter()
                .any(|step| matches!(step, PlanStep::LivePlayback { .. })),
            "run_plan must synthesize the skip, not dispatch it"
        );
        assert!(
            outcomes[index].detail.starts_with("skipped: "),
            "{}",
            outcomes[index].detail
        );
        assert!(outcomes[index].detail.contains("not an executable file"));
        assert_eq!(
            outcomes.last().expect("terminal").detail,
            "ready (terminal marker)"
        );
    }

    #[test]
    fn non_linux_platforms_plan_no_live_playback_step() {
        for platform in [Platform::WindowsWasapi, Platform::Offline] {
            let q = Questionnaire {
                platform,
                ..Questionnaire::default()
            };
            let steps = steps_for(&q);
            assert!(
                !steps
                    .iter()
                    .any(|step| matches!(step, PlanStep::LivePlayback { .. })),
                "{platform:?} must not plan live playback"
            );
            assert_eq!(steps.last().map(PlanStep::kind), Some("ready"));
        }
    }

    // --- best-measurement selection (H1) -----------------------------------

    #[test]
    fn an_exact_small_room_measurement_selects_the_pp52_default() {
        let fs = 48_000;
        let q = Questionnaire {
            measured_ir: Some(MeasuredIr {
                samples: synthetic_exponential(0.25, fs),
                sample_rate_hz: fs,
            }),
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("measured plan");
        let refinement = s.room_refinement.as_ref().expect("refinement recorded");
        assert_eq!(refinement.value.candidate.id, "hutubs/pp52");
        assert_eq!(refinement.value.estimate.size_class, RoomSizeClass::Small);
        assert!(
            (0.22..=0.28).contains(&refinement.value.estimate.rt60_s),
            "estimated RT60 {} s is not the 0.25 s room",
            refinement.value.estimate.rt60_s
        );
        assert_eq!(s.hrtf_source.value, HrtfSource::DefaultPp52);
        assert!(
            s.hrtf_source.auto_why.contains("hutubs/pp52"),
            "the measured-IR why must name the winning candidate, got {:?}",
            s.hrtf_source.auto_why
        );
        assert_eq!(s.room_preset.value, RoomPreset::ControlRoom);
    }

    #[test]
    fn content_breaks_a_tie_between_otherwise_identical_measurements() {
        use crate::room::estimate::ContentFit;
        let fs = 48_000;
        let ir = synthetic_exponential(0.40, fs);
        let candidates = [
            candidate(
                "custom/music",
                0.40,
                RoomSizeClass::Medium,
                ContentFit {
                    games: 0.0,
                    music: 1.0,
                    movies: 0.0,
                },
            ),
            candidate(
                "custom/movies",
                0.40,
                RoomSizeClass::Medium,
                ContentFit {
                    games: 0.0,
                    music: 0.0,
                    movies: 1.0,
                },
            ),
        ];
        let music = refinement_for(&ir, fs, Content::Music, &candidates).expect("music refinement");
        assert_eq!(music.candidate.id, "custom/music");
        assert_eq!(music.estimate.size_class, RoomSizeClass::Medium);
        let movies =
            refinement_for(&ir, fs, Content::Movies, &candidates).expect("movies refinement");
        assert_eq!(movies.candidate.id, "custom/movies");
        // An IR the estimator cannot analyse is loud, never a silent default.
        assert!(matches!(
            refinement_for(&[], fs, Content::Music, &candidates),
            Err(EasyModeError::MeasurementUnavailable { .. })
        ));
    }

    #[test]
    fn without_a_measured_ir_the_default_pp52_keeps_its_original_why() {
        let q = Questionnaire {
            measured_ir: None,
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("no-IR plan");
        assert_eq!(s.hrtf_source.value, HrtfSource::DefaultPp52);
        assert_eq!(
            s.hrtf_source.auto_why,
            "no scan requested -> spec default HUTUBS pp52"
        );
        assert!(s.room_refinement.is_none());
        assert_eq!(s.room_preset.value, RoomPreset::ControlRoom);
    }

    #[test]
    fn a_scan_and_a_measured_ir_are_refused_as_ambiguous() {
        let fs = 48_000;
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(manifest_dir()),
            measured_ir: Some(MeasuredIr {
                samples: synthetic_exponential(0.25, fs),
                sample_rate_hz: fs,
            }),
            ..Questionnaire::default()
        };
        match plan(&q) {
            Err(EasyModeError::InconsistentPlan { reason }) => {
                assert!(
                    reason.contains("both a scan capture and a measured room IR"),
                    "{reason}"
                );
            }
            other => panic!("expected InconsistentPlan, got {other:?}"),
        }
    }

    #[test]
    fn a_theater_sized_film_measurement_selects_the_stage_preset() {
        let fs = 48_000;
        let q = Questionnaire {
            content: Content::Movies,
            measured_ir: Some(MeasuredIr {
                samples: synthetic_exponential(0.42, fs),
                sample_rate_hz: fs,
            }),
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("theater plan");
        let refinement = s.room_refinement.as_ref().expect("refinement recorded");
        assert_eq!(refinement.value.candidate.id, "preset/theater-stage");
        assert_eq!(refinement.value.estimate.size_class, RoomSizeClass::Medium);
        assert_eq!(s.room_preset.value, RoomPreset::TheaterStage);
        assert!(
            s.room_preset.why().contains("preset/theater-stage"),
            "{}",
            s.room_preset.why()
        );
        // A preset id names a room, not a head: the spec default head is kept
        // and the why says so.
        assert_eq!(s.hrtf_source.value, HrtfSource::DefaultPp52);
        assert!(
            s.hrtf_source.auto_why.contains("preset/theater-stage"),
            "{}",
            s.hrtf_source.auto_why
        );
    }

    #[test]
    fn a_measured_estimate_refines_the_room_synthesis_size_class() {
        let fs = 48_000;
        let q = with_fixture_root(Questionnaire {
            measured_ir: Some(MeasuredIr {
                samples: synthetic_exponential(0.25, fs),
                sample_rate_hz: fs,
            }),
            ..Questionnaire::default()
        });
        let settings = plan(&q).expect("measured plan");
        assert_eq!(
            settings
                .room_refinement
                .as_ref()
                .expect("refinement")
                .value
                .estimate
                .size_class,
            RoomSizeClass::Small
        );
        let steps = plan_steps(&q, &settings).expect("steps");
        let room = steps
            .iter()
            .find(|step| matches!(step, PlanStep::RoomSynthesis { .. }))
            .expect("room step");
        let (size_class, preset) = match room {
            PlanStep::RoomSynthesis {
                size_class, preset, ..
            } => (*size_class, *preset),
            other => panic!("expected RoomSynthesis, got {other:?}"),
        };
        assert_eq!(size_class, RoomSizeClass::Small, "0.25 s room is Small");
        assert_eq!(preset, RoomPreset::ControlRoom);
        let params = room.parameters();
        assert!(
            params
                .iter()
                .any(|(key, value)| *key == "size_class" && value == "Small"),
            "{params:?}"
        );
    }

    #[test]
    fn a_refined_room_drives_the_chain_and_the_room_step() {
        let fs = 48_000;
        // The answer says Small; the measured IR is a 0.8 s hall (Large).
        let q = with_fixture_root(Questionnaire {
            content: Content::Music,
            room: RoomClass::Small,
            measured_ir: Some(MeasuredIr {
                samples: synthetic_exponential(0.8, fs),
                sample_rate_hz: fs,
            }),
            ..Questionnaire::default()
        });
        let s = plan(&q).expect("measured plan");
        assert_eq!(
            s.room_refinement
                .as_ref()
                .expect("refinement")
                .value
                .estimate
                .size_class,
            RoomSizeClass::Large,
            "a 0.8 s IR is a Large room"
        );
        // Music + refined Large -> hybrid, and the why names the refined room.
        assert_eq!(s.renderer_chain.value, RendererChain::Hybrid);
        assert!(
            s.renderer_chain.auto_why.contains("large"),
            "the chain why must name the refined room, got {:?}",
            s.renderer_chain.auto_why
        );
        let steps = plan_steps(&q, &s).expect("steps");
        let room = steps
            .iter()
            .find_map(|step| match step {
                PlanStep::RoomSynthesis {
                    room, size_class, ..
                } => Some((*room, *size_class)),
                _ => None,
            })
            .expect("room step");
        assert_eq!(room, (RoomClass::Large, RoomSizeClass::Large));
    }

    #[test]
    fn an_installed_subject_replaces_the_missing_pp52_default() {
        let root = partial_fixture_root("fallback");
        let q = Questionnaire {
            hutubs_dir: Some(root.clone()),
            ..Questionnaire::default()
        };
        let s = plan(&q).expect("plan with only pp61 installed");
        assert_eq!(
            s.hrtf_source.value,
            HrtfSource::HutubsPick {
                subject: "pp61".to_string()
            }
        );
        assert!(
            s.hrtf_source.auto_why.contains("pp52 is not installed"),
            "the fallback why must name the missing default, got {:?}",
            s.hrtf_source.auto_why
        );
        assert!(s.hrtf_source.auto_why.contains("pp61"));

        // plan() already resolved the fallback from the questionnaire's corpus;
        // plan_steps must carry that reason into the bake step instead of
        // dropping it because the settings now name a HutubsPick.
        let resolved_steps =
            plan_steps(&q, &s).expect("plan_steps with the settings plan() already resolved");
        match &resolved_steps[0] {
            PlanStep::HrtfBake {
                source, source_why, ..
            } => {
                assert_eq!(
                    source,
                    &HrtfSource::HutubsPick {
                        subject: "pp61".to_string()
                    }
                );
                assert!(
                    source_why
                        .as_deref()
                        .is_some_and(|why| why.contains("pp52 is not installed")),
                    "the bake step must carry the reason plan() already resolved: {source_why:?}"
                );
            }
            other => panic!("step 0 must be HrtfBake, got {other:?}"),
        }

        // The same fallback runs in plan_steps when the settings still carry
        // the spec default (no corpus on the questionnaire) and a corpus is
        // resolved there; the bake step carries the reason.
        let pure = plan(&Questionnaire::default()).expect("pure plan");
        assert_eq!(pure.hrtf_source.value, HrtfSource::DefaultPp52);
        let steps = plan_steps(&q, &pure).expect("plan_steps resolves the installed subject");
        match &steps[0] {
            PlanStep::HrtfBake {
                source, source_why, ..
            } => {
                assert_eq!(
                    source,
                    &HrtfSource::HutubsPick {
                        subject: "pp61".to_string()
                    }
                );
                assert!(
                    source_why
                        .as_deref()
                        .is_some_and(|why| why.contains("pp52 is not installed")),
                    "the bake step must carry the fallback reason: {source_why:?}"
                );
            }
            other => panic!("step 0 must be HrtfBake, got {other:?}"),
        }

        // With pp52 installed the spec default is kept, and says it is.
        let full = fixture_root("fallback-full");
        let (source, why) = default_hrtf_source(Some(&full));
        assert_eq!(source, HrtfSource::DefaultPp52);
        assert!(why.contains("pp52 is installed"), "{why}");
    }

    #[test]
    fn standalone_baked_is_never_auto_selected_for_any_class() {
        for class in [
            HeadphoneClass::OpenBack,
            HeadphoneClass::ClosedBack,
            HeadphoneClass::Iem711,
        ] {
            let q = Questionnaire {
                headphone: class,
                ..Questionnaire::default()
            };
            let s = plan(&q).expect("plan");
            assert_eq!(
                s.dtf_mode.value,
                DtfMode::DownstreamKb5000,
                "class {class:?} must never auto-select the gated standalone bake"
            );
            assert!(
                s.dtf_mode.auto_why.contains("wave-G decision 3"),
                "class {class:?} why must name the gate: {}",
                s.dtf_mode.auto_why
            );
        }
    }

    #[test]
    fn candidate_ids_map_to_hrtf_sources_and_room_presets() {
        use crate::room::estimate::ContentFit;
        let make = |id: &str| candidate(id, 0.25, RoomSizeClass::Small, ContentFit::NEUTRAL);
        assert_eq!(
            hrtf_from_candidate(&make("hutubs/pp52")),
            Some(HrtfSource::DefaultPp52)
        );
        assert_eq!(
            hrtf_from_candidate(&make("hutubs/pp61")),
            Some(HrtfSource::HutubsPick {
                subject: "pp61".to_string()
            })
        );
        assert_eq!(hrtf_from_candidate(&make("hutubs/../pp61")), None);
        // The single subject validator is authoritative: a NUL is invalid too.
        assert_eq!(hrtf_from_candidate(&make("hutubs/a\0b")), None);
        assert_eq!(hrtf_from_candidate(&make("preset/control-room")), None);
        assert_eq!(
            room_preset_from_candidate(&make("preset/control-room")),
            Some(RoomPreset::ControlRoom)
        );
        assert_eq!(
            room_preset_from_candidate(&make("preset/theater-stage")),
            Some(RoomPreset::TheaterStage)
        );
        assert_eq!(room_preset_from_candidate(&make("hutubs/pp52")), None);
        assert_eq!(room_preset_from_candidate(&make("dechorate/office")), None);
    }

    // --- room-preset prior (M1) --------------------------------------------

    #[test]
    fn room_preset_matrix_follows_content_and_room_size() {
        let cases = [
            (Content::Games, RoomClass::Small, RoomPreset::ControlRoom),
            (Content::Games, RoomClass::Medium, RoomPreset::ControlRoom),
            (Content::Games, RoomClass::Large, RoomPreset::TheaterStage),
            (Content::Music, RoomClass::Small, RoomPreset::ControlRoom),
            (Content::Music, RoomClass::Medium, RoomPreset::ControlRoom),
            (Content::Music, RoomClass::Large, RoomPreset::TheaterStage),
            (Content::Movies, RoomClass::Small, RoomPreset::TheaterStage),
            (Content::Movies, RoomClass::Medium, RoomPreset::TheaterStage),
            (Content::Movies, RoomClass::Large, RoomPreset::TheaterStage),
        ];
        for (content, room, want) in cases {
            assert_eq!(
                room_preset_for(content, room),
                want,
                "content={content:?} room={room:?}"
            );
            let q = with_fixture_root(Questionnaire {
                content,
                room,
                ..Questionnaire::default()
            });
            let s = plan(&q).expect("matrix plan");
            assert_eq!(
                s.room_preset.value, want,
                "content={content:?} room={room:?}"
            );
            assert!(
                s.room_preset.auto_why.contains(content.label()),
                "{}",
                s.room_preset.auto_why
            );
            assert!(
                s.room_preset.auto_why.contains(room.label()),
                "{}",
                s.room_preset.auto_why
            );
            assert!(
                s.room_preset.auto_why.contains(want.label()),
                "{}",
                s.room_preset.auto_why
            );
            let steps = plan_steps(&q, &s).expect("steps");
            let carried = steps
                .iter()
                .find_map(|step| match step {
                    PlanStep::RoomSynthesis { preset, .. } => Some(*preset),
                    _ => None,
                })
                .expect("room step");
            assert_eq!(carried, want, "content={content:?} room={room:?}");
        }
    }

    /// The plan adopts the ranker's measured winner, not a coincidentally equal
    /// engineering rule: every no-IR cell carries the winner's preset into the
    /// plan and the ranker's own provenance row as the why. The ranker today
    /// agrees with the objective rule in all nine cells, so the wiring is only
    /// externally observable through `ABRAS_SABOTAGE_EASY_MODE_PREFERENCE_WINNER`
    /// (test-only), which adopts the runner-up and reds this test; the sort
    /// itself is covered by `ABRAS_SABOTAGE_EASY_PREFERENCE` in
    /// `perceptual_pref`.
    #[test]
    fn the_plan_adopts_the_measured_room_preference_winner() {
        let cases = [
            (Content::Games, RoomClass::Small),
            (Content::Games, RoomClass::Medium),
            (Content::Games, RoomClass::Large),
            (Content::Music, RoomClass::Small),
            (Content::Music, RoomClass::Medium),
            (Content::Music, RoomClass::Large),
            (Content::Movies, RoomClass::Small),
            (Content::Movies, RoomClass::Medium),
            (Content::Movies, RoomClass::Large),
        ];
        for (content, room) in cases {
            let q = with_fixture_root(Questionnaire {
                content,
                room,
                ..Questionnaire::default()
            });
            let s = plan(&q).expect("preference plan");
            let preference = s.perceptual_preference.as_ref().unwrap_or_else(|| {
                panic!("no measured IR: ranker missing for {content:?}/{room:?}")
            });
            assert!(
                preference.value.runner_up().is_some(),
                "content={content:?} room={room:?}: the ranker must weigh both presets"
            );
            assert_eq!(
                s.room_preset.value,
                preference.value.winner().candidate.room_preset,
                "content={content:?} room={room:?}: the plan did not adopt the measured winner"
            );
            assert_eq!(
                s.room_preset.auto_why, preference.value.provenance,
                "content={content:?} room={room:?}: the why is not the ranker's provenance"
            );
        }
    }

    // --- sound-quality bundle (profile / quality / upmix) -------------------

    /// Every content x room answer yields a complete, consistent bundle: the
    /// Plus profile comes from the content, the quality tier from the chain
    /// that content+room selected, and the upmix triple from the content plus
    /// the planned room — a non-anechoic room forces the bed, because Plus
    /// passes a 2.0 input through `MASK_STEREO` untouched. The room step
    /// carries the same profile and quality, so the BRIR cannot be synthesized
    /// at a different tier than the installed profile claims.
    #[test]
    fn content_answers_select_the_complete_sound_quality_bundle() {
        use crate::plus::PlusProfile;

        let cases = [
            (
                Content::Games,
                RoomClass::Small,
                RendererChain::Gfdn,
                RoomQuality::Preview,
                PlusProfile::Studio,
                true,
                UpmixMode::Immersive3d,
            ),
            (
                Content::Games,
                RoomClass::Large,
                RendererChain::Gfdn,
                RoomQuality::Preview,
                PlusProfile::Studio,
                true,
                UpmixMode::Immersive3d,
            ),
            (
                Content::Music,
                RoomClass::Medium,
                RendererChain::Fdtd,
                RoomQuality::Production,
                PlusProfile::Studio,
                true,
                UpmixMode::Immersive3d,
            ),
            (
                Content::Music,
                RoomClass::Large,
                RendererChain::Hybrid,
                RoomQuality::Production,
                PlusProfile::Studio,
                true,
                UpmixMode::Immersive3d,
            ),
            (
                Content::Movies,
                RoomClass::Small,
                RendererChain::Hybrid,
                RoomQuality::Production,
                PlusProfile::Cinema,
                true,
                UpmixMode::Immersive3d,
            ),
            (
                Content::Movies,
                RoomClass::Large,
                RendererChain::Hybrid,
                RoomQuality::Production,
                PlusProfile::Cinema,
                true,
                UpmixMode::Immersive3d,
            ),
        ];
        for (content, room, chain, quality, profile, upmix, mode) in cases {
            let q = with_fixture_root(Questionnaire {
                content,
                room,
                ..Questionnaire::default()
            });
            let s = plan(&q).expect("bundle plan");
            assert_eq!(s.renderer_chain.value, chain, "{content:?}/{room:?}");
            assert_eq!(s.room_quality.value, quality, "{content:?}/{room:?}");
            assert!(
                s.room_quality.auto_why.contains(chain.label()),
                "the quality why must name the chain, got {:?}",
                s.room_quality.auto_why
            );
            assert_eq!(s.plus_profile.value, profile, "{content:?}/{room:?}");
            assert!(
                s.plus_profile.auto_why.contains(content.label()),
                "the profile why must name the content, got {:?}",
                s.plus_profile.auto_why
            );
            assert_eq!(s.upmix_enable.value, upmix, "{content:?}/{room:?}");
            assert_eq!(s.upmix_mode.value, mode, "{content:?}/{room:?}");
            assert_eq!(
                s.upmix_layout.value,
                UpmixLayout::Surround714,
                "{content:?}/{room:?}"
            );

            let steps = plan_steps(&q, &s).expect("steps");
            let step = steps
                .iter()
                .find(|step| matches!(step, PlanStep::RoomSynthesis { .. }))
                .expect("room step");
            let params = step.parameters();
            for (key, value) in [
                (
                    "plus_profile",
                    crate::easy_tuning::plus_profile_flag(profile).to_string(),
                ),
                ("quality", quality.as_str().to_string()),
            ] {
                assert!(
                    params.iter().any(|(k, v)| *k == key && *v == value),
                    "room step must carry {key}={value}, got {params:?}"
                );
            }
            match step {
                PlanStep::RoomSynthesis {
                    plus_profile: carried_profile,
                    quality: carried_quality,
                    ..
                } => {
                    assert_eq!(*carried_profile, profile);
                    assert_eq!(*carried_quality, quality);
                }
                other => panic!("expected RoomSynthesis, got {other:?}"),
            }
        }
    }

    /// E14/M6: the speaker answer turns the canceller on with the core's
    /// defaults, logs it, and projects it onto the CLI's `--xtc` flags.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_EASY_MODE_XTC` plans no canceller, so every
    /// `enabled` assertion here goes red.
    #[test]
    fn desk_speakers_select_the_xtc_stage() {
        let headphones =
            plan(&with_fixture_root(Questionnaire::default())).expect("headphone plan");
        assert!(!headphones.xtc.value.enabled);
        assert!(
            !headphones
                .cli_args(Path::new("/w/x.sofa"))
                .iter()
                .any(|arg| arg == "--xtc")
        );

        let speakers = plan(&with_fixture_root(Questionnaire {
            listening: ListeningSetup::DeskSpeakers,
            ..Questionnaire::default()
        }))
        .expect("speaker plan");
        let xtc = speakers.xtc.value;
        assert!(xtc.enabled, "two desk speakers must plan the canceller");
        assert_eq!(xtc.span_deg, 20.0);
        assert_eq!(xtc.dist_m, 0.9);
        assert_eq!(xtc.reg_beta, 0.02);
        assert_eq!(xtc.bass_hz, 120.0);
        assert!(
            speakers
                .provenance()
                .iter()
                .any(|(key, row)| *key == "xtc" && row.starts_with("on (two desk speakers"))
        );

        let args = speakers.cli_args(Path::new("/w/x.sofa"));
        assert_eq!(args.iter().filter(|arg| *arg == "--xtc").count(), 1);
        for (flag, value) in [
            ("--xtc-span-deg", "20"),
            ("--xtc-dist-m", "0.9"),
            ("--xtc-reg-beta", "0.02"),
            ("--xtc-bass-hz", "120"),
        ] {
            let at = args
                .iter()
                .position(|arg| arg == flag)
                .unwrap_or_else(|| panic!("{flag} missing from {args:?}"));
            assert_eq!(args[at + 1], value, "{flag} carries the planned value");
        }
        // The knob-without-mode refusal is unreachable: every knob follows the
        // mode flag in the projection.
        let mode = args.iter().position(|arg| arg == "--xtc").unwrap();
        let first_knob = args.iter().position(|arg| arg == "--xtc-span-deg").unwrap();
        assert!(mode < first_knob);
    }

    /// The same bundle is reachable from the CLI surface: the projection uses
    /// the exact flag names and tokens `abras` parses, and the room preset /
    /// quality tokens round-trip through the core parsers.
    #[test]
    fn the_bundle_projects_onto_exact_cli_flags() {
        let sofa = Path::new("/w/hrtf/baked.sofa");
        let music = plan(&with_fixture_root(Questionnaire {
            content: Content::Music,
            room: RoomClass::Medium,
            ..Questionnaire::default()
        }))
        .expect("music plan");
        let want: Vec<String> = [
            "--mode",
            "plus",
            "--plus-profile",
            "studio",
            "--sofa",
            "/w/hrtf/baked.sofa",
            "--room",
            "control-room",
            "--room-quality",
            "production",
            "--upmix-mode",
            "immersive-3d",
            "--upmix-layout",
            "7.1.4",
            "--upmix",
        ]
        .iter()
        .map(|token| token.to_string())
        .collect();
        assert_eq!(music.cli_args(sofa), want);

        let movies = plan(&with_fixture_root(Questionnaire {
            content: Content::Movies,
            ..Questionnaire::default()
        }))
        .expect("film plan");
        let args = movies.cli_args(sofa);
        for (flag, value) in [
            ("--plus-profile", "cinema"),
            ("--room", "theater"),
            ("--room-quality", "production"),
            ("--upmix-mode", "immersive-3d"),
            ("--upmix-layout", "7.1.4"),
        ] {
            let at = args
                .iter()
                .position(|arg| arg == flag)
                .unwrap_or_else(|| panic!("{flag} missing from {args:?}"));
            assert_eq!(args[at + 1], value, "{flag} must name {value}");
        }
        assert!(
            args.iter().any(|arg| arg == "--upmix"),
            "film content must enable the upmixer: {args:?}"
        );

        // No dead vocabulary: the tokens the projection emits are the ones the
        // core parsers accept.
        assert_eq!(
            RoomPreset::parse(movies.room_preset.value.as_str()),
            Ok(movies.room_preset.value)
        );
        assert_eq!(
            RoomQuality::parse(movies.room_quality.value.as_str()),
            Ok(movies.room_quality.value)
        );

        // An Anechoic override has no room to apply a tier to; the CLI refuses
        // `--room-quality` without a room, so the projection must omit it.
        let anechoic = music.with_room_preset(RoomPreset::Anechoic, "dry override");
        let args = anechoic.cli_args(sofa);
        assert!(
            !args.iter().any(|arg| arg == "--room-quality"),
            "an anechoic bundle must not emit a tier the CLI rejects: {args:?}"
        );
        assert!(args.iter().any(|arg| arg == "--room"));
    }

    /// A 2.0 input reaches Plus as `MASK_STEREO` and is passed through
    /// untouched, and the pipeline builds the bed upmixer only for a stereo
    /// mask; a projected non-anechoic `--room` is therefore audible only when
    /// `--upmix` runs first. Every cell of the documented matrix plans a room,
    /// so every projected argv carries the bed — the projection must be safe
    /// for the default (stereo) source, not only for a multi-channel one.
    /// SABOTAGE `ABRAS_SABOTAGE_EASY_MODE_ROOM_UPMIX=1` restores the pre-fix
    /// inert pair, so this test goes red.
    #[test]
    fn a_planned_room_projects_the_bed_upmix_for_a_stereo_source() {
        let sofa = Path::new("/w/hrtf/baked.sofa");
        for content in [Content::Games, Content::Music, Content::Movies] {
            for room in [RoomClass::Small, RoomClass::Medium, RoomClass::Large] {
                let s = plan(&with_fixture_root(Questionnaire {
                    content,
                    room,
                    ..Questionnaire::default()
                }))
                .expect("plan");
                let args = s.cli_args(sofa);
                let room_at = args
                    .iter()
                    .position(|arg| arg == "--room")
                    .unwrap_or_else(|| panic!("{content:?}/{room:?}: no --room in {args:?}"));
                let room_token = &args[room_at + 1];
                assert_ne!(
                    room_token, "anechoic",
                    "{content:?}/{room:?}: the documented matrix plans a room"
                );
                assert!(
                    args.iter().any(|arg| arg == "--upmix"),
                    "{content:?}/{room:?}: `--room {room_token}` renders nothing on a 2.0 \
                     input without `--upmix`: {args:?}"
                );
                assert_eq!(
                    s.upmix_mode.value,
                    UpmixMode::Immersive3d,
                    "{content:?}/{room:?}"
                );
                assert_eq!(
                    s.upmix_layout.value,
                    UpmixLayout::Surround714,
                    "{content:?}/{room:?}"
                );
                let why = &s.upmix_enable.auto_why;
                if content == Content::Movies {
                    assert!(
                        why.contains("film 2.0"),
                        "{content:?}/{room:?}: film keeps its content-rule reason, got {why:?}"
                    );
                } else {
                    assert!(
                        why.contains("MASK_STEREO"),
                        "{content:?}/{room:?}: the why must name the stereo pass-through, \
                         got {why:?}"
                    );
                }
            }
        }
    }

    // --- provenance record (M4) --------------------------------------------

    #[test]
    fn provenance_logs_every_choice_and_every_override() {
        let base = plan(&Questionnaire::default()).expect("base plan");
        let rows = base.provenance();
        let keys: Vec<&str> = rows.iter().map(|(key, _)| *key).collect();
        assert_eq!(
            keys,
            [
                "fec_prior",
                "dtf_mode",
                "plus_profile",
                "renderer_chain",
                "room_quality",
                "hrtf_source",
                "room_preset",
                "perceptual_preference",
                "xtc",
                "upmix_enable",
                "upmix_mode",
                "upmix_layout",
                "live_playback"
            ]
        );
        for (key, row) in &rows {
            let value = match *key {
                "fec_prior" => fec_prior_label(&base.fec_prior.value).to_string(),
                "dtf_mode" => base.dtf_mode.value.label().to_string(),
                "plus_profile" => base.plus_profile.value.display_name().to_string(),
                "renderer_chain" => base.renderer_chain.value.label().to_string(),
                "room_quality" => base.room_quality.value.label().to_string(),
                "hrtf_source" => base.hrtf_source.value.label(),
                "room_preset" => base.room_preset.value.label().to_string(),
                "perceptual_preference" => base
                    .perceptual_preference
                    .as_ref()
                    .expect("the no-measured-IR plan carries the preference")
                    .value
                    .winner()
                    .candidate
                    .label(),
                "xtc" => "off (headphones)".to_string(),
                "upmix_enable" => {
                    if base.upmix_enable.value {
                        "on".to_string()
                    } else {
                        "off".to_string()
                    }
                }
                "upmix_mode" => {
                    crate::easy_tuning::upmix_mode_flag(base.upmix_mode.value).to_string()
                }
                "upmix_layout" => {
                    crate::easy_tuning::upmix_layout_flag(base.upmix_layout.value).to_string()
                }
                "live_playback" => "dry run".to_string(),
                other => panic!("unexpected provenance key {other}"),
            };
            assert!(
                row.starts_with(&format!("{value}: ")),
                "row {key} must start with the chosen value, got {row:?}"
            );
        }

        let tuned = base
            .with_fec_prior(FecPrior::ClosedBack, "tuned FEC")
            .with_dtf_mode(DtfMode::DownstreamKb5000, "tuned DTF")
            .with_plus_profile(crate::plus::PlusProfile::Pure, "tuned profile")
            .with_renderer_chain(RendererChain::Gfdn, "tuned chain")
            .with_room_quality(RoomQuality::Production, "tuned quality")
            .with_hrtf_source(
                HrtfSource::HutubsPick {
                    subject: "pp61".to_string(),
                },
                "tuned HRTF",
            )
            .with_room_preset(RoomPreset::TheaterStage, "tuned room")
            .with_xtc(
                EasyXtc {
                    enabled: true,
                    ..EasyXtc::default()
                },
                "tuned speakers",
            )
            .with_upmix_enable(true, "tuned upmix")
            .with_upmix_mode(UpmixMode::ExactItu, "tuned upmix mode")
            .with_upmix_layout(UpmixLayout::Surround916, "tuned upmix layout")
            .with_live_playback(true, "tuned playback");
        let rows = tuned.provenance();
        assert_eq!(rows.len(), 13);
        let row_for = |key: &str| {
            rows.iter()
                .find(|(row_key, _)| *row_key == key)
                .map(|(_, row)| row.clone())
                .unwrap_or_else(|| panic!("missing provenance row {key}"))
        };
        assert_eq!(row_for("fec_prior"), "closed-back: tuned FEC");
        assert_eq!(row_for("dtf_mode"), "downstream KB5000_7 bridge: tuned DTF");
        assert_eq!(row_for("plus_profile"), "Pure: tuned profile");
        assert_eq!(row_for("renderer_chain"), "GFDN: tuned chain");
        assert_eq!(
            row_for("room_quality"),
            "Production (50k rays / 260k-voxel FDTD): tuned quality"
        );
        assert_eq!(row_for("hrtf_source"), "HUTUBS pick pp61: tuned HRTF");
        assert_eq!(row_for("room_preset"), "Theater Stage: tuned room");
        assert!(
            row_for("xtc").starts_with("on (two desk speakers")
                && row_for("xtc").ends_with(": tuned speakers"),
            "{}",
            row_for("xtc")
        );
        assert_eq!(row_for("upmix_enable"), "on: tuned upmix");
        assert_eq!(row_for("upmix_mode"), "exact-itu: tuned upmix mode");
        assert_eq!(row_for("upmix_layout"), "9.1.6: tuned upmix layout");
        assert_eq!(
            row_for("live_playback"),
            "start after the build: tuned playback"
        );

        // A measured IR adds the refinement row and names the candidate.
        let fs = 48_000;
        let measured = plan(&Questionnaire {
            measured_ir: Some(MeasuredIr {
                samples: synthetic_exponential(0.25, fs),
                sample_rate_hz: fs,
            }),
            ..Questionnaire::default()
        })
        .expect("measured plan");
        let rows = measured.provenance();
        assert_eq!(rows.len(), 13);
        let measurement = rows
            .iter()
            .find(|(key, _)| *key == "room_measurement")
            .expect("measured IR adds the refinement row");
        assert!(measurement.1.contains("hutubs/pp52"), "{}", measurement.1);
        assert!(
            measurement.1.contains("RT60") && measurement.1.contains("Small"),
            "the row must carry the measured value before the why, got {:?}",
            measurement.1
        );
    }

    // --- HRTF fixture preflight (M3) ---------------------------------------

    #[test]
    fn missing_hrtf_fixture_is_a_loud_error_with_the_exact_path() {
        let empty = empty_dir("missing-pp52");
        let want = empty.join(format!("pp52{HUTUBS_FIXTURE_SUFFIX}"));
        let q = Questionnaire {
            hutubs_dir: Some(empty.clone()),
            ..Questionnaire::default()
        };
        let err = plan(&q).expect_err("an empty corpus must fail the pp52 preflight");
        assert_eq!(
            err,
            EasyModeError::MissingHrtfFixture { path: want.clone() }
        );
        let msg = err.to_string();
        assert!(msg.contains(&want.display().to_string()), "{msg}");
        assert!(msg.contains("rule 11"), "{msg}");

        // Without any resolved corpus the error still names the missing file.
        assert_eq!(
            preflight_hrtf_fixture(&HrtfSource::DefaultPp52, None),
            Err(EasyModeError::MissingHrtfFixture {
                path: PathBuf::from(format!("pp52{HUTUBS_FIXTURE_SUFFIX}"))
            })
        );

        // plan() stays pure without a configured directory, but plan_steps
        // always preflights the resolved corpus before step 0.
        let base = plan(&Questionnaire::default()).expect("pure plan");
        let q2 = Questionnaire {
            hutubs_dir: Some(empty),
            ..Questionnaire::default()
        };
        assert_eq!(
            plan_steps(&q2, &base),
            Err(EasyModeError::MissingHrtfFixture { path: want })
        );

        // With the fixture present both stages pass.
        let q3 = Questionnaire {
            hutubs_dir: Some(fixture_root("present")),
            ..Questionnaire::default()
        };
        plan(&q3).expect("a present pp52 fixture must pass");
        let settings = plan(&Questionnaire::default()).expect("pure plan");
        plan_steps(&q3, &settings).expect("plan steps with a present fixture");
    }

    #[test]
    fn empty_corpus_variables_are_unset_not_cwd_relative() {
        use std::ffi::OsString;
        // An empty ABRAS_HUTUBS_SUBSET_DIR falls through to the cache, like
        // `resolve_pipewire_bin` treats an empty daemon variable.
        assert_eq!(
            hutubs_dir_from(Some(OsString::new()), Some(OsString::from("/home/u"))),
            Some(PathBuf::from("/home/u").join(HUTUBS_CACHE_SUBDIR))
        );
        // An empty HOME resolves to nothing, never to `.cache/...` relative to
        // the process CWD.
        assert_eq!(hutubs_dir_from(None, Some(OsString::new())), None);
        assert_eq!(
            hutubs_dir_from(Some(OsString::new()), Some(OsString::new())),
            None
        );
        // A set value wins.
        assert_eq!(
            hutubs_dir_from(
                Some(OsString::from("/corpus")),
                Some(OsString::from("/home/u"))
            ),
            Some(PathBuf::from("/corpus"))
        );
    }

    #[test]
    fn empty_corpus_root_is_absent_not_cwd_relative() {
        // An empty explicit root is not a corpus directory either: the default
        // fallback must read as "no directory supplied", never as a listing of
        // the process CWD.
        let (source, why) = default_hrtf_source(Some(Path::new("")));
        assert_eq!(source, HrtfSource::DefaultPp52);
        assert!(
            why.contains("no corpus directory supplied"),
            "an empty root must read as absent, got {why:?}"
        );
        // The preflight refuses an empty root as it refuses `None`: the error
        // names the bare file, never a path relative to the process CWD.
        assert_eq!(
            preflight_hrtf_fixture(&HrtfSource::DefaultPp52, Some(Path::new(""))),
            Err(EasyModeError::MissingHrtfFixture {
                path: PathBuf::from(format!("pp52{HUTUBS_FIXTURE_SUFFIX}"))
            })
        );
    }

    #[test]
    fn hutubs_pick_preflights_the_named_subject() {
        let root = fixture_root("pick");
        assert_eq!(
            preflight_hrtf_fixture(
                &HrtfSource::HutubsPick {
                    subject: "pp61".to_string()
                },
                Some(&root)
            ),
            Ok(())
        );
        let want = root.join(format!("pp99{HUTUBS_FIXTURE_SUFFIX}"));
        assert_eq!(
            preflight_hrtf_fixture(
                &HrtfSource::HutubsPick {
                    subject: "pp99".to_string()
                },
                Some(&root)
            ),
            Err(EasyModeError::MissingHrtfFixture { path: want })
        );
        // The scan artifact needs no corpus file.
        assert_eq!(
            hrtf_fixture_path(&HrtfSource::ScanCapture, Some(&root)),
            None
        );
        assert_eq!(
            preflight_hrtf_fixture(&HrtfSource::ScanCapture, Some(&root)),
            Ok(())
        );
        // A subject that is not a bare stem is refused before any join, and
        // the path helper never produces a path for it.
        for bad in ["../pp61", "a/b", "..", "", "pp\\61"] {
            let source = HrtfSource::HutubsPick {
                subject: bad.to_string(),
            };
            assert_eq!(hrtf_fixture_path(&source, Some(&root)), None, "{bad:?}");
            assert_eq!(
                preflight_hrtf_fixture(&source, Some(&root)),
                Err(EasyModeError::InvalidHutubsSubject {
                    subject: bad.to_string()
                }),
                "{bad:?}"
            );
        }
    }

    // --- verify step (M2) --------------------------------------------------

    #[test]
    fn verify_runs_after_install_and_before_ready() {
        let q = Questionnaire {
            scan: ScanAvailability::Scanned(manifest_dir()),
            ..Questionnaire::default()
        };
        let steps = steps_for(&q);
        let position = |kind: &str| {
            steps
                .iter()
                .position(|step| step.kind() == kind)
                .unwrap_or_else(|| panic!("plan has no {kind} step"))
        };
        let (install, verify, playback, ready) = (
            position("install"),
            position("verify"),
            position("live-playback"),
            position("ready"),
        );
        assert!(install < verify, "verify must follow install");
        assert!(verify < ready, "ready must be terminal");
        assert!(
            verify < playback,
            "live playback must follow the verified build"
        );
        assert_eq!(
            playback,
            ready - 1,
            "live playback is the last step before the terminal marker"
        );
        assert_eq!(steps[verify], PlanStep::Verify);
        assert_eq!(steps[verify].entry_point(), "abras-verify --require-all");
        assert!(steps[verify].parameters().is_empty());
        // Verify checks the build and its harness, not an installed bundle.
        let work = WorkDir::new("/work/easy-mode-verify");
        assert!(
            steps[verify].inputs(&work).is_empty(),
            "verify must not consume the profile bundle"
        );
        assert_eq!(
            steps[verify].outputs(&work),
            vec![StepArtifact::Verification(work.verify_report())]
        );

        let mut executor = FakeExecutor::default();
        let mut seen = Vec::new();
        run_plan(&mut executor, &steps, &mut |index, step| {
            seen.push((index, step.kind()));
        })
        .expect("happy path");
        assert_eq!(seen[verify], (verify, "verify"));
    }

    #[test]
    fn a_failure_at_verify_never_reaches_ready() {
        let q = with_fixture_root(Questionnaire::default());
        let settings = plan(&q).expect("settings");
        let steps = plan_steps(&q, &settings).expect("steps");
        let verify_index = steps
            .iter()
            .position(|step| matches!(step, PlanStep::Verify))
            .expect("plan must contain a verify step");
        let mut executor = FakeExecutor {
            calls: Vec::new(),
            fail_at: Some(verify_index),
        };
        let err = run_plan(&mut executor, &steps, &mut |_, _| {})
            .expect_err("a verify failure must abort the plan");
        assert_eq!(executor.calls.len(), verify_index + 1);
        assert_eq!(executor.calls.last().expect("last call").kind(), "verify");
        assert!(
            !executor
                .calls
                .iter()
                .any(|step| matches!(step, PlanStep::Ready)),
            "ready must never run after a failed verify"
        );
        match err {
            PlanRunError::StepFailed { index, step, .. } => {
                assert_eq!(index, verify_index);
                assert_eq!(step.kind(), "verify");
            }
        }
    }

    // --- typed artifacts + work directory (H3) -----------------------------

    #[test]
    fn work_dir_layout_is_fixed() {
        let work = WorkDir::new("/work/easy-mode-7");
        assert_eq!(work.root(), Path::new("/work/easy-mode-7"));
        assert_eq!(work.scan_capture(), PathBuf::from("/work/easy-mode-7/scan"));
        assert_eq!(
            work.baked_hrtf(),
            PathBuf::from("/work/easy-mode-7/hrtf/baked.sofa")
        );
        assert_eq!(
            work.room_brir(),
            PathBuf::from("/work/easy-mode-7/room/brir.wav")
        );
        assert_eq!(
            work.profile_bundle(),
            PathBuf::from("/work/easy-mode-7/profile")
        );
        assert_eq!(
            work.verify_report(),
            PathBuf::from("/work/easy-mode-7/verify/report.json")
        );
        assert_eq!(
            work.daemon_socket(),
            PathBuf::from("/work/easy-mode-7/run/abras-pipewire.sock")
        );
        assert_eq!(
            work.daemon_log(),
            PathBuf::from("/work/easy-mode-7/logs/pipewire.stderr")
        );
    }

    /// An executor that enforces the artifact chain: it refuses a step whose
    /// typed inputs were not produced earlier, and reports what each step left.
    struct ChainExecutor {
        work: WorkDir,
        produced: Vec<PathBuf>,
        seen: Vec<&'static str>,
    }

    impl Executor for ChainExecutor {
        fn run_step(&mut self, step: &PlanStep) -> Result<StepOutcome, StepError> {
            for input in step.inputs(&self.work) {
                if !self
                    .produced
                    .iter()
                    .any(|path| path.as_path() == input.path())
                {
                    return Err(StepError::new(format!(
                        "input {} at {} was never produced",
                        input.kind(),
                        input.path().display()
                    )));
                }
            }
            let outputs = step.outputs(&self.work);
            self.produced
                .extend(outputs.iter().map(|artifact| artifact.path().to_path_buf()));
            self.seen.push(step.kind());
            Ok(StepOutcome::new(format!("ran {}", step.kind())).with_artifacts(outputs))
        }
    }

    fn assert_chain_closed(q: &Questionnaire, scans: bool) {
        let q = with_fixture_root(q.clone());
        let settings = plan(&q).expect("settings");
        let steps = plan_steps(&q, &settings).expect("steps");
        let work = WorkDir::new(fixture_root("chain-work"));
        let mut executor = ChainExecutor {
            work: work.clone(),
            produced: Vec::new(),
            seen: Vec::new(),
        };
        let outcomes = run_plan(&mut executor, &steps, &mut |_, _| {})
            .expect("every step's typed inputs must be produced earlier");
        assert_eq!(outcomes.len(), steps.len());
        // The terminal marker is completed by `run_plan`, not dispatched.
        let want: Vec<&str> = steps
            .iter()
            .filter(|step| !matches!(step, PlanStep::Ready))
            .map(PlanStep::kind)
            .collect();
        let seen: Vec<&str> = executor.seen.to_vec();
        assert_eq!(seen, want);
        assert_eq!(
            executor.produced.contains(&work.scan_capture()),
            scans,
            "the scan artifact must be produced exactly when a scan step runs"
        );
        for artifact in [
            StepArtifact::BakedHrtf(work.baked_hrtf()),
            StepArtifact::RoomBrir(work.room_brir()),
            StepArtifact::ProfileBundle(work.profile_bundle()),
            StepArtifact::Verification(work.verify_report()),
        ] {
            assert!(
                executor.produced.contains(&artifact.path().to_path_buf()),
                "missing {} artifact",
                artifact.kind()
            );
        }
        for (step, outcome) in steps.iter().zip(&outcomes) {
            assert_eq!(
                outcome.artifacts,
                step.outputs(&work),
                "the outcome for {} must report what the step left",
                step.kind()
            );
        }
        let verify_index = steps
            .iter()
            .position(|step| matches!(step, PlanStep::Verify))
            .expect("verify step");
        assert_eq!(
            outcomes[verify_index].artifacts,
            vec![StepArtifact::Verification(work.verify_report())]
        );
    }

    #[test]
    fn artifact_chain_is_closed_for_scanned_and_unscanned_plans() {
        let scanned = Questionnaire {
            scan: ScanAvailability::Scanned(manifest_dir()),
            ..Questionnaire::default()
        };
        assert_chain_closed(&scanned, true);
        assert_chain_closed(&Questionnaire::default(), false);
    }
}
