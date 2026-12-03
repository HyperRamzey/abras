//! Easy Mode guided wizard and its production executor (audit H2/H3).
//!
//! This module owns the six-question wizard, the review page that renders the
//! exact [`abras_core::easy_mode::PlanStep`] list, and the worker that drives
//! `run_plan` against the real scanner, HRTF bake, room synthesis, profile
//! writer and verification harness.
//!
//! Placement: a persistent window opened from the top bar (not a tab). The
//! build runs on one worker thread, so the window can be closed while a build
//! continues; all progress lives in [`EasyRunState`] behind a mutex.
//!
//! The module compiles against the current `main.rs` before wiring: it never
//! names `crate::App`, so the only integration points are the module
//! declaration, one `App` field, a top-bar button and one `show` call.
//!
//! Settled decisions carried here:
//! - the room page offers the three `easy_mode` [`RoomPreset`] variants only;
//!   [`room_choice_for`] maps them onto the GUI's legacy [`RoomChoice`];
//! - `FecPrior` is the canonical `hptf::fec` type (via `easy_mode`'s re-export);
//! - `DtfMode::StandaloneBaked` is gated because no KB5000/DF_711 target curve
//!   is shipped, so the review always executes `DownstreamKb5000`;
//! - `Verify` runs `abras-verify --require-all --json`, which verifies the build
//!   and the reference harness, not an installed profile; the UI says so;
//! - the profile bundle writer is `Settings::profile_json` (the same writer
//!   Bake uses), never a second core writer.
//!
//! Tests never spawn a real binary: [`ToolRunner`] and [`InProcessBackend`] are
//! the seams, with fakes in the test module.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use abras_core::easy_mode::{
    self, Content, DtfMode, EasyModeError, EasySettings, Executor, FecPrior, HeadphoneClass,
    HrtfSource, ListeningSetup, MeasuredIr, PlanRunError, PlanStep, Platform, Questionnaire,
    RoomClass, ScanAvailability, StepArtifact, StepError, StepOutcome, WorkDir, plan_steps,
    run_plan,
};
use abras_core::hptf_target;
use abras_core::plus::{PlusCfg, PlusProfile};
use abras_core::room::{RoomPreset, RoomQuality, ShoeboxPreset};
use abras_core::sofa;
use abras_core::upmix::{UpmixCfg, UpmixLayout, UpmixMode};
use abras_core::wav;

use crate::audition::{DaemonAudition, HostReadiness};
use crate::ipc;
use crate::settings::{EngineMode, RoomChoice, Settings, XtcHrirSource, XtcMode, XtcSettings};

/// Marker written into the profile directory once the wizard completes, so a
/// later launch does not auto-open the wizard again.
pub const WIZARD_MARKER: &str = "easy-mode.seen";

/// Reason attached to the review-page DTF override. `StandaloneBaked` is not
/// offered because the Regime-2 bake needs a caller-supplied KB5000/DF_711
/// diffuse-field target curve and none ships; fabricating one would silently
/// change the target the profile was built against.
pub const DTF_GATE_WHY: &str = "StandaloneBaked is gated: no KB5000/DF_711 diffuse-field target curve is shipped, so the \
     Regime-2 correction cannot be baked; the executable path is the downstream KB5000_7 bridge";

const CANCELLED_MESSAGE: &str = "cancelled by the operator";

/// Sabotage predicate: only an explicit `1`/`true` enables a leg. `0`,
/// `false`, empty and any other value stay inert, so a gate or profiling
/// matrix that exports every flag as `0` cannot perturb a green run.
#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Test-only sabotage switches, following the `easy_mode` pattern: compiled
/// out of production builds, off by default, one flag per invariant.
fn sabotage(rule: &str) -> bool {
    #[cfg(test)]
    if sabotage_flag_value(std::env::var("ABRAS_SABOTAGE_EASY_GUI_ALL").ok().as_deref())
        || sabotage_flag_value(std::env::var(rule).ok().as_deref())
    {
        return true;
    }
    let _ = rule;
    false
}

/// The three easy-mode room presets, mapped onto the GUI's legacy room
/// selection. The eleven shoebox presets stay out of the wizard: `easy_mode`
/// carries only these three and silently widening it would change the plan.
#[must_use]
pub fn room_choice_for(preset: RoomPreset) -> RoomChoice {
    match preset {
        RoomPreset::Anechoic => RoomChoice::Anechoic,
        RoomPreset::ControlRoom => RoomChoice::Shoebox(ShoeboxPreset::ControlRoom),
        RoomPreset::TheaterStage => RoomChoice::Shoebox(ShoeboxPreset::TheaterStage),
    }
}

/// The profile-directory marker path; `None` when the profile directory is
/// empty (the wizard cannot decide). Mirrors the first-run rule in the plan.
#[must_use]
pub fn marker_path(settings: &Settings) -> Option<PathBuf> {
    if settings.profile_dir.as_os_str().is_empty() {
        None
    } else {
        Some(settings.profile_dir.join(WIZARD_MARKER))
    }
}

/// The plan's sound-quality values as mapped into the session: the mapping
/// `profile_settings` applies. Split out so the answer-matrix test pins the
/// whole bundle at once and the test-only sabotage switches can flip one
/// answer dimension at a time (each flag is inert unless set to `1`/`true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MappedBundle {
    plus_profile: PlusProfile,
    room_preset: RoomPreset,
    room_quality: RoomQuality,
    upmix_enable: bool,
    upmix_mode: UpmixMode,
    upmix_layout: UpmixLayout,
    xtc_enabled: bool,
}

fn mapped_bundle(plan: &EasySettings) -> MappedBundle {
    MappedBundle {
        plus_profile: if sabotage("ABRAS_SABOTAGE_EASY_GUI_MAP_PROFILE") {
            // Wrong pick: the free-field profile for every content, so the
            // film cells of the answer matrix go red.
            PlusProfile::Pure
        } else {
            plan.plus_profile.value
        },
        room_preset: if sabotage("ABRAS_SABOTAGE_EASY_GUI_MAP_ROOM") {
            // Wrong pick: the small-room prior for every answer, so the film
            // and large-room cells go red.
            RoomPreset::ControlRoom
        } else {
            plan.room_preset.value
        },
        room_quality: if sabotage("ABRAS_SABOTAGE_EASY_GUI_MAP_QUALITY") {
            // Wrong pick: never pay for the production wave band, so every
            // FDTD/hybrid cell goes red.
            RoomQuality::Preview
        } else {
            plan.room_quality.value
        },
        upmix_enable: if sabotage("ABRAS_SABOTAGE_EASY_GUI_MAP_UPMIX") {
            // Wrong pick: invert the upmix switch, so the film cells go red.
            !plan.upmix_enable.value
        } else {
            plan.upmix_enable.value
        },
        upmix_mode: plan.upmix_mode.value,
        upmix_layout: plan.upmix_layout.value,
        xtc_enabled: if sabotage("ABRAS_SABOTAGE_EASY_GUI_MAP_XTC") {
            // Wrong pick: drop the canceller for desk speakers, so every
            // DeskSpeakers cell goes red.
            false
        } else {
            plan.xtc.value.enabled
        },
    }
}

/// Normalize the session settings into the profile the wizard built:
/// 3D engine, the mapped room, the baked SOFA, the mapped Plus profile /
/// quality tier / upmix triple, and no competing head/room source.
///
/// Every sound-quality field the wizard decided is written here, so the
/// session's `PlusCfg` and `UpmixCfg` never fall back to their defaults after
/// an Easy Mode build. `Settings::profile_json` then hashes exactly these
/// assets, and `Settings::render_cfg` consumes the same values.
#[must_use]
pub fn profile_settings(settings: &Settings, plan: &EasySettings, baked: &Path) -> Settings {
    let mapped = mapped_bundle(plan);
    let mut next = settings.clone();
    next.engine = EngineMode::ThreeD;
    next.room = room_choice_for(mapped.room_preset);
    next.use_room_json = false;
    next.room_json = PathBuf::new();
    next.use_head_mesh = false;
    next.head_mesh = PathBuf::new();
    next.use_sofa = true;
    next.sofa = baked.to_path_buf();
    // The mapped profile carries the soundfield values; the room preset and
    // quality tier are the wizard's own picks, so they override the profile's
    // neutral Anechoic/Preview placeholders. The measured SOFA is the head.
    next.plus = PlusCfg {
        room_preset: mapped.room_preset,
        room_quality: mapped.room_quality,
        sofa: Some(baked.to_path_buf()),
        ..PlusCfg::from_profile(mapped.plus_profile)
    };
    next.upmix = UpmixCfg {
        enable: mapped.upmix_enable,
        mode: mapped.upmix_mode,
        layout: mapped.upmix_layout,
        ..UpmixCfg::default()
    };
    // The mapping is constant per answer, so an invalid bundle is a code bug,
    // not an operator error; the mapping tests assert both validators too.
    debug_assert!(
        next.plus.validate().is_ok(),
        "Easy Mode mapped an invalid PlusCfg: {:?}",
        next.plus.validate()
    );
    debug_assert!(
        next.upmix.validate().is_ok(),
        "Easy Mode mapped an invalid UpmixCfg: {:?}",
        next.upmix.validate()
    );
    // The speaker answer: the wizard plans the binaural canceller only for two
    // desk speakers, and it runs against the measured head just baked. The
    // plan carries only the geometry; the mode, OSD and HRIR source live in
    // the session settings the XTC panel also writes.
    next.xtc = XtcSettings {
        mode: if mapped.xtc_enabled {
            XtcMode::Binaural
        } else {
            XtcMode::Off
        },
        span_deg: plan.xtc.value.span_deg,
        dist_m: plan.xtc.value.dist_m,
        reg_beta: plan.xtc.value.reg_beta,
        bass_bypass: plan.xtc.value.bass_hz > 0.0,
        bass_hz: plan.xtc.value.bass_hz,
        osd: true,
        hrir: if mapped.xtc_enabled {
            XtcHrirSource::Measured
        } else {
            XtcHrirSource::Sphere
        },
    };
    debug_assert!(
        next.xtc.problems(&next).is_empty(),
        "Easy Mode mapped an invalid XTC plan: {:?}",
        next.xtc.problems(&next)
    );
    next
}

/// The `hptf.target_curve` the questionnaire carries for the plan builder.
///
/// [`Settings::hptf_target_selection`] is the HpTF panel's picker, stored
/// independently of the file: the file-recipe token (`kb5000_7`, or an empty
/// string) carries the operator's `hptf.target_curve` into the plan; any other
/// token names a bundled catalogue recipe that supplies its own target, so the
/// file (which may be stale or unreadable) is not carried at all.
#[must_use]
fn questionnaire_hptf_target(settings: &Settings) -> Option<PathBuf> {
    let selection = if sabotage("ABRAS_SABOTAGE_EASY_GUI_TARGET_SELECTION") {
        easy_mode::DOWNSTREAM_EQ_RECIPE
    } else {
        settings.hptf_target_selection.trim()
    };
    if !selection.is_empty() && !selection.eq_ignore_ascii_case(easy_mode::DOWNSTREAM_EQ_RECIPE) {
        return None;
    }
    settings
        .hptf_target_curve_path()
        .map(std::path::Path::to_path_buf)
}

/// The Listening answer a session's XTC settings imply.
///
/// [`profile_settings`] writes [`XtcMode::Binaural`] exactly for
/// [`ListeningSetup::DeskSpeakers`], so the mode is the persisted fact that
/// reopens the wizard on the answer that built the profile. A hand-set
/// plain-stereo (`--xtc-stereo`) selection is not an Easy Mode build and
/// opens on Headphones.
#[must_use]
pub fn listening_for_xtc(xtc: &XtcSettings) -> ListeningSetup {
    // SABOTAGE (env-gated, test-only): always answer Headphones, so the
    // persistence round-trip test goes red.
    if sabotage("ABRAS_SABOTAGE_EASY_GUI_XTC_REOPEN") {
        return ListeningSetup::Headphones;
    }
    if xtc.mode == XtcMode::Binaural {
        ListeningSetup::DeskSpeakers
    } else {
        ListeningSetup::Headphones
    }
}

/// The review page's dedicated XTC line: the span, distance, Tikhonov β and
/// bass bypass the plan will build, plus the plan's own reason. The compact
/// provenance row keeps the same decision; this line names the values.
#[must_use]
pub fn xtc_review_line(plan: &EasySettings) -> String {
    let xtc = plan.xtc.value;
    if xtc.enabled {
        format!(
            "XTC: binaural canceller — span ±{}°, distance {} m, Tikhonov β {}, \
             bass bypass {} Hz. {}",
            xtc.span_deg,
            xtc.dist_m,
            xtc.reg_beta,
            xtc.bass_hz,
            plan.xtc.why()
        )
    } else {
        format!(
            "XTC: no canceller planned (headphones) — the binaural render is the \
             deliverable. {}",
            plan.xtc.why()
        )
    }
}

// ---------------------------------------------------------------------------
// Wizard state machine (pure: no egui, no I/O except the explicit IR loader).
// ---------------------------------------------------------------------------

/// Wizard pages, in navigation order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    #[default]
    Welcome,
    Headphone,
    Content,
    Listening,
    Scan,
    Room,
    MeasuredIr,
    Platform,
    Review,
    Run,
}

impl Page {
    pub const ALL: [Self; 10] = [
        Self::Welcome,
        Self::Headphone,
        Self::Content,
        Self::Listening,
        Self::Scan,
        Self::Room,
        Self::MeasuredIr,
        Self::Platform,
        Self::Review,
        Self::Run,
    ];

    #[must_use]
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|p| *p == self).unwrap_or(0)
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Welcome => "Welcome",
            Self::Headphone => "Headphone",
            Self::Content => "Content",
            Self::Listening => "Speakers",
            Self::Scan => "Scan",
            Self::Room => "Room",
            Self::MeasuredIr => "Measured IR",
            Self::Platform => "Platform",
            Self::Review => "Review",
            Self::Run => "Run",
        }
    }

    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Self::Welcome => "Easy mode: a measured-head profile in six answers",
            Self::Headphone => "What are you listening on?",
            Self::Content => "What is the profile for?",
            Self::Listening => "How will you hear the result?",
            Self::Scan => "Do you already have a head & ear scan?",
            Self::Room => "How large is the listening room?",
            Self::MeasuredIr => "Optional: a measured room impulse response",
            Self::Platform => "Where will the profile run?",
            Self::Review => "Review the plan",
            Self::Run => "Build, install and verify",
        }
    }
}

/// The questionnaire plus the wizard's transient page state. The answers are
/// the single source of truth; `rebuild_plan` derives everything else.
#[derive(Clone, Debug)]
pub struct Wizard {
    pub page: Page,
    pub answers: Questionnaire,
    /// True when the Scan page's "I have a capture directory" radio is
    /// selected. This is deliberately separate from the path text: an empty
    /// path with the scan requested must be refused, never silently treated as
    /// "no scan" (rule 11).
    pub scan_requested: bool,
    pub capture_text: String,
    pub hutubs_text: String,
    pub measured_text: String,
    pub measured_loaded: Option<String>,
    pub settings: Option<EasySettings>,
    pub steps: Vec<PlanStep>,
    pub error: Option<String>,
}

impl Default for Wizard {
    fn default() -> Self {
        Self {
            page: Page::Welcome,
            answers: Questionnaire::default(),
            scan_requested: false,
            capture_text: String::new(),
            hutubs_text: String::new(),
            measured_text: String::new(),
            measured_loaded: None,
            settings: None,
            steps: Vec::new(),
            error: None,
        }
    }
}

impl Wizard {
    /// Re-read the scan page text into the questionnaire. The capture text
    /// being non-empty implies a scan request; an empty text with the request
    /// still set produces `Scanned("")`, which the page validation refuses.
    pub fn sync_scan(&mut self) {
        let text = self.capture_text.trim();
        if !text.is_empty() {
            self.scan_requested = true;
        }
        self.answers.scan = if self.scan_requested {
            ScanAvailability::Scanned(PathBuf::from(text))
        } else {
            ScanAvailability::None
        };
        if self.hutubs_text.trim().is_empty() {
            self.answers.hutubs_dir = None;
        } else {
            self.answers.hutubs_dir = Some(PathBuf::from(self.hutubs_text.trim()));
        }
    }

    /// Advance one page. The Scan page validates the capture directory through
    /// `Questionnaire::validate`; entering Review builds the plan and the step
    /// list, so a bad fixture or an inconsistent answer is refused before any
    /// build row exists. A refusal leaves the wizard on the current page and
    /// stores the `Display` text in `error`.
    pub fn advance(&mut self) -> Result<(), EasyModeError> {
        match self.advance_inner() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.error = Some(error.to_string());
                Err(error)
            }
        }
    }

    fn advance_inner(&mut self) -> Result<(), EasyModeError> {
        self.error = None;
        match self.page {
            Page::Scan => {
                self.sync_scan();
                if !sabotage("ABRAS_SABOTAGE_EASY_GUI_SKIP_VALIDATE") {
                    self.answers.validate()?;
                }
                if matches!(self.answers.scan, ScanAvailability::Scanned(_)) {
                    // A scan personalizes the head; a measured room IR selects a
                    // measurement. `plan()` refuses both, so clear the IR.
                    self.answers.measured_ir = None;
                    self.measured_loaded = None;
                }
            }
            Page::Platform => {
                self.sync_scan();
                self.rebuild_plan()?;
            }
            Page::Review | Page::Run => return Ok(()),
            _ => {}
        }
        self.page = Page::ALL[(self.page.index() + 1).min(Page::ALL.len() - 1)];
        Ok(())
    }

    /// Step back without touching answers or overrides.
    pub fn back(&mut self) {
        self.error = None;
        if self.page.index() > 0 {
            self.page = Page::ALL[self.page.index() - 1];
        }
    }

    /// Derive `EasySettings` and the ordered [`PlanStep`] list from the current
    /// answers. The DTF gate is applied here, so no executor ever sees
    /// `StandaloneBaked` from the wizard.
    pub fn rebuild_plan(&mut self) -> Result<(), EasyModeError> {
        let previous = self.settings.take();
        self.steps.clear();
        let mut plan = easy_mode::plan(&self.answers)?;
        // An explicit room override survives Back/Next: re-applying it keeps
        // its override reason, so the review page never silently reverts a
        // choice the operator made.
        if let Some(previous) = &previous
            && let Some(why) = &previous.room_preset.override_why
        {
            plan = plan.with_room_preset(previous.room_preset.value, why.clone());
        }
        if plan.dtf_mode.value == DtfMode::StandaloneBaked {
            plan = plan.with_dtf_mode(DtfMode::DownstreamKb5000, DTF_GATE_WHY);
        }
        let steps = plan_steps(&self.answers, &plan)?;
        self.settings = Some(plan);
        self.steps = steps;
        self.error = None;
        Ok(())
    }

    /// Override the room preset on the review page, keeping `auto_why`.
    pub fn override_room_preset(
        &mut self,
        preset: RoomPreset,
        why: impl Into<String>,
    ) -> Result<(), EasyModeError> {
        let Some(plan) = self.settings.clone() else {
            return Err(EasyModeError::InconsistentPlan {
                reason: "the plan has not been built yet; advance to the review page first"
                    .to_string(),
            });
        };
        let plan = plan.with_room_preset(preset, why);
        let steps = plan_steps(&self.answers, &plan)?;
        self.settings = Some(plan);
        self.steps = steps;
        self.error = None;
        Ok(())
    }

    /// Decode a measured room IR and store it. A scan and a measured IR are
    /// mutually exclusive, exactly as `plan()` enforces.
    pub fn load_measured_ir(&mut self, path: &Path) -> Result<(), EasyModeError> {
        if matches!(self.answers.scan, ScanAvailability::Scanned(_)) {
            return Err(EasyModeError::InconsistentPlan {
                reason: "a scan capture is selected, and a scan plus a measured room IR is \
                         ambiguous; clear the scan path to use the measured-IR refinement"
                    .to_string(),
            });
        }
        let (samples, sample_rate_hz) =
            decode_wav_mono(path).map_err(|reason| EasyModeError::MeasurementUnavailable {
                reason: format!("{}: {reason}", path.display()),
            })?;
        let detail = format!("{} samples at {sample_rate_hz} Hz", samples.len());
        self.answers.measured_ir = Some(MeasuredIr {
            samples,
            sample_rate_hz,
        });
        self.measured_loaded = Some(detail);
        self.error = None;
        Ok(())
    }

    /// Drop the measured IR and its status line.
    pub fn clear_measured_ir(&mut self) {
        self.answers.measured_ir = None;
        self.measured_loaded = None;
        self.measured_text.clear();
    }

    /// True when a plan and step list are ready to start.
    #[must_use]
    pub fn ready_to_build(&self) -> bool {
        self.settings.is_some() && !self.steps.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Measured-IR WAV decode (GUI helper).
//
// `abras_core::wav` has writers and a header reader, but no sample reader, and
// `MeasuredIr` needs mono f32 plus the rate. This parser is deliberately small
// and strict: RIFF/WAVE, PCM 8/16/24/32 or IEEE float 32/64, channels averaged
// to mono, every sample required finite. No resampling and no channel mixing
// beyond the average, so the estimator sees the measurement's own rate.
// ---------------------------------------------------------------------------

/// The fixed `KSDATAFORMAT_SUBTYPE_*` tails of a `WAVE_FORMAT_EXTENSIBLE`
/// SubFormat GUID; only the first two bytes say which coding the payload uses.
const SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const SUBTYPE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// A parsed `fmt ` chunk. `WAVE_FORMAT_EXTENSIBLE` is resolved to the coding its
/// SubFormat GUID names, and `valid_bits` is the stated `wValidBitsPerSample`
/// (equal to the container width for the classic tags and for extensible files
/// that do not narrow it).
struct WavFormat {
    /// 1 = integer PCM, 3 = IEEE float.
    tag: u16,
    channels: u16,
    rate: u32,
    container_bits: u16,
    valid_bits: u16,
}

fn decode_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read WAV: {e}"))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_string());
    }
    let mut pos = 12usize;
    let mut fmt: Option<WavFormat> = None;
    let mut data: Option<&[u8]> = None;
    while pos.saturating_add(8) <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(
            bytes[pos + 4..pos + 8]
                .try_into()
                .map_err(|_| "truncated WAV chunk length")?,
        ) as usize;
        let start = pos + 8;
        let end = start
            .checked_add(len)
            .ok_or_else(|| "WAV chunk length overflows".to_string())?;
        if end > bytes.len() {
            return Err(format!(
                "truncated WAV chunk at byte {pos} (declares {len} bytes, file ends at {})",
                bytes.len()
            ));
        }
        match id {
            b"fmt " => {
                if len < 16 {
                    return Err("WAV fmt chunk is shorter than 16 bytes".to_string());
                }
                let raw_tag = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
                let channels = u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]);
                let rate = u32::from_le_bytes([
                    bytes[start + 4],
                    bytes[start + 5],
                    bytes[start + 6],
                    bytes[start + 7],
                ]);
                let container_bits = u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]);
                let (tag, valid_bits) = if raw_tag == 0xFFFE {
                    // WAVE_FORMAT_EXTENSIBLE: the classic tag is replaced by the
                    // SubFormat GUID, and wValidBitsPerSample narrows the
                    // left-justified payload inside its container.
                    //
                    // SABOTAGE (env-gated, test-only): restore the old blanket
                    // refusal so the extensible-IR test goes red.
                    if sabotage("ABRAS_SABOTAGE_GUI_WAV_EXTENSIBLE_REFUSE") {
                        return Err(format!("unsupported WAV format tag {raw_tag}"));
                    }
                    if len < 40 {
                        return Err(
                            "WAVE_FORMAT_EXTENSIBLE fmt chunk is shorter than 40 bytes".to_string()
                        );
                    }
                    let cb_size = u16::from_le_bytes([bytes[start + 16], bytes[start + 17]]);
                    if cb_size < 22 {
                        return Err(format!(
                            "WAVE_FORMAT_EXTENSIBLE cbSize {cb_size} is smaller than the 22 \
                             bytes the SubFormat GUID needs"
                        ));
                    }
                    let stated = u16::from_le_bytes([bytes[start + 18], bytes[start + 19]]);
                    let guid = &bytes[start + 24..start + 40];
                    let tag = if guid == SUBTYPE_PCM {
                        1
                    } else if guid == SUBTYPE_FLOAT {
                        3
                    } else {
                        return Err(format!(
                            "unsupported WAVE_FORMAT_EXTENSIBLE subtype 0x{:02x}{:02x}",
                            guid[0], guid[1]
                        ));
                    };
                    // A stated width of zero is what some writers leave behind;
                    // it means the container width, never a zero-bit sample.
                    let valid_bits = if stated == 0 { container_bits } else { stated };
                    (tag, valid_bits)
                } else {
                    (raw_tag, container_bits)
                };
                fmt = Some(WavFormat {
                    tag,
                    channels,
                    rate,
                    container_bits,
                    valid_bits,
                });
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        pos = end + (len & 1);
    }
    let fmt = fmt.ok_or_else(|| "WAV has no fmt chunk".to_string())?;
    let data = data.ok_or_else(|| "WAV has no data chunk".to_string())?;
    if fmt.channels == 0 {
        return Err("WAV declares zero channels".to_string());
    }
    if fmt.rate == 0 {
        return Err("WAV declares a zero sample rate".to_string());
    }
    let bytes_per_sample = match fmt.container_bits {
        8 | 16 | 24 | 32 | 64 => (fmt.container_bits / 8) as usize,
        other => return Err(format!("unsupported WAV sample width {other} bits")),
    };
    if fmt.valid_bits == 0 || fmt.valid_bits > fmt.container_bits {
        return Err(format!(
            "WAV declares {} valid bits in a {}-bit container",
            fmt.valid_bits, fmt.container_bits
        ));
    }
    if fmt.tag == 3 && fmt.valid_bits != fmt.container_bits {
        return Err(format!(
            "IEEE-float WAV declares {} valid bits in a {}-bit container; the float payload \
             must fill its container",
            fmt.valid_bits, fmt.container_bits
        ));
    }
    if fmt.tag != 1 && fmt.tag != 3 {
        return Err(format!("unsupported WAV format tag {}", fmt.tag));
    }
    let frame = bytes_per_sample
        .checked_mul(fmt.channels as usize)
        .ok_or_else(|| "WAV frame size overflows".to_string())?;
    if frame == 0 || data.len() < frame {
        return Err("WAV data chunk holds no complete sample frame".to_string());
    }
    let frames = data.len() / frame;
    let mut mono = Vec::with_capacity(frames);
    for index in 0..frames {
        let mut sum = 0.0f64;
        for channel in 0..fmt.channels as usize {
            let at = index * frame + channel * bytes_per_sample;
            let sample = decode_wav_sample(&data[at..at + bytes_per_sample], &fmt)?;
            if !sample.is_finite() {
                return Err(format!("WAV sample {index}/{channel} is not finite"));
            }
            sum += f64::from(sample);
        }
        mono.push((sum / f64::from(fmt.channels)) as f32);
    }
    if mono.is_empty() {
        return Err("WAV holds no samples".to_string());
    }
    Ok((mono, fmt.rate))
}

/// Sign-extend one integer-PCM container to `i32`. The 24-bit case loads the
/// three little-endian payload bytes into the high 24 bits of the `i32` and
/// shifts them arithmetically back down, so the returned value is the
/// sign-extended 24-bit sample in `[-2^23, 2^23)`. [`decode_wav_sample`]
/// divides it by `pcm_scale(valid_bits)` — 2^23 for a full 24-bit container —
/// never by 2^31.
fn signed_pcm(bytes: &[u8], container_bits: u16) -> i32 {
    match container_bits {
        8 => i32::from(bytes[0] as i8),
        16 => i32::from(i16::from_le_bytes([bytes[0], bytes[1]])),
        24 => i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8,
        32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => 0,
    }
}

/// `2^(valid_bits - 1)`, the full-scale magnitude of a signed integer sample.
fn pcm_scale(valid_bits: u16) -> f32 {
    (1u64 << (u32::from(valid_bits) - 1)) as f32
}

fn decode_wav_sample(bytes: &[u8], fmt: &WavFormat) -> Result<f32, String> {
    let container = fmt.container_bits;
    let valid = fmt.valid_bits;
    // wValidBitsPerSample narrows a left-justified payload inside its
    // container: shifting out the padding leaves the sign-extended sample.
    let shift = u32::from(container - valid);
    match (fmt.tag, container) {
        (1, 8) => {
            // 8-bit PCM is unsigned with a 128 offset.
            let raw = u16::from(bytes[0]) >> shift;
            let scale = (1u32 << (u32::from(valid) - 1)) as f32;
            Ok(raw as f32 / scale - 1.0)
        }
        (1, 16 | 24 | 32) => {
            let value = signed_pcm(bytes, container) >> shift;
            if container == 24 && sabotage("ABRAS_SABOTAGE_GUI_WAV_24_SCALE") {
                // SABOTAGE (env-gated, test-only): the old decode left the
                // sample in the high 24 bits and divided by 2^23, which is
                // +48.16 dB. The 24-bit vector test must go red.
                return Ok(((value << 8) as f32) / 8_388_608.0);
            }
            Ok(value as f32 / pcm_scale(valid))
        }
        (1, 64) => Err("64-bit integer PCM is not supported".to_string()),
        (3, 32) => Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        (3, 64) => {
            let v = f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            Ok(v as f32)
        }
        (tag, bits) => Err(format!("unsupported WAV format tag {tag} at {bits} bits")),
    }
}

// ---------------------------------------------------------------------------
// Run state shared with the UI.
// ---------------------------------------------------------------------------

/// Status of one plan row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowStatus {
    #[default]
    Pending,
    Running,
    Ok,
    /// The plan refused the step before dispatch and stated why; the run is
    /// still successful.
    Skipped,
    Failed,
    Cancelled,
}

impl RowStatus {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Ok => "ok",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Whole-run phase. `Cancelled` is deliberately not `Failed`: an operator
/// cancel is not a defect, and the work directory is kept either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunPhase {
    #[default]
    Idle,
    Running,
    Cancelling,
    Finished,
    Cancelled,
    Failed,
}

impl RunPhase {
    #[must_use]
    pub fn busy(self) -> bool {
        matches!(self, Self::Running | Self::Cancelling)
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Cancelling => "cancelling",
            Self::Finished => "finished",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// One row, 1:1 with a [`PlanStep`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunRow {
    pub kind: &'static str,
    pub status: RowStatus,
    pub detail: String,
    pub error: Option<String>,
    pub artifacts: Vec<StepArtifact>,
}

impl RunRow {
    #[must_use]
    pub fn pending(kind: &'static str) -> Self {
        Self {
            kind,
            status: RowStatus::Pending,
            detail: String::new(),
            error: None,
            artifacts: Vec::new(),
        }
    }
}

/// Everything the Run page reads. Written by the worker, read by the UI.
#[derive(Clone, Debug, Default)]
pub struct EasyRunState {
    pub phase: RunPhase,
    pub rows: Vec<RunRow>,
    /// `PlanRunError::Display` for a real failure; `None` on success/cancel.
    pub error: Option<String>,
    /// True only for a completed, non-cancelled run.
    pub finished: bool,
    pub work_root: PathBuf,
    /// `EasySettings::provenance()` captured before step 0 ("choices are
    /// logged"), so the record survives even if the wizard is edited later.
    pub provenance: Vec<(&'static str, String)>,
    /// True only after the live-playback step proved the daemon's PCM plane
    /// with a completed handshake. This is the typed readiness signal the
    /// window consumes; the row's human-readable text is never parsed for it.
    pub audition_ready: bool,
}

impl EasyRunState {
    /// Build the pending row list for a plan.
    #[must_use]
    pub fn for_steps(steps: &[PlanStep], work_root: PathBuf) -> Self {
        Self {
            phase: RunPhase::Running,
            rows: steps
                .iter()
                .map(|step| RunRow::pending(step.kind()))
                .collect(),
            work_root,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Process seam: every external binary goes through `ToolRunner`.
// ---------------------------------------------------------------------------

/// Resolved tool binaries. Environment overrides match the CLI's own
/// convention; defaults are the PATH names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolPaths {
    pub scan: PathBuf,
    pub render: PathBuf,
    pub verify: PathBuf,
}

impl ToolPaths {
    #[must_use]
    pub fn resolve() -> Self {
        Self {
            scan: env_path("ABRAS_SCAN_BIN").unwrap_or_else(|| PathBuf::from("abras-scan")),
            render: env_path("ABRAS_BIN").unwrap_or_else(|| PathBuf::from("abras")),
            verify: env_path("ABRAS_VERIFY_BIN").unwrap_or_else(|| PathBuf::from("abras-verify")),
        }
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// One external command. `stderr_path` is always a file (never a pipe), so a
/// chatty scanner cannot deadlock on a full pipe while the GUI polls for
/// cancel. `stdout_path` captures the verification report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolSpec {
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub stdout_path: Option<PathBuf>,
    pub stderr_path: PathBuf,
}

impl ToolSpec {
    #[must_use]
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
            args: Vec::new(),
            stdout_path: None,
            stderr_path: PathBuf::new(),
        }
    }

    #[must_use]
    pub fn arg(mut self, value: impl Into<OsString>) -> Self {
        self.args.push(value.into());
        self
    }

    #[must_use]
    pub fn stdout(mut self, path: impl Into<PathBuf>) -> Self {
        self.stdout_path = Some(path.into());
        self
    }

    #[must_use]
    pub fn stderr(mut self, path: impl Into<PathBuf>) -> Self {
        self.stderr_path = path.into();
        self
    }

    /// Program plus arguments as lossy strings, for logs and test assertions.
    #[must_use]
    pub fn argv(&self) -> Vec<String> {
        let mut argv = Vec::with_capacity(self.args.len() + 1);
        argv.push(self.program.display().to_string());
        argv.extend(
            self.args
                .iter()
                .map(|arg| arg.to_string_lossy().into_owned()),
        );
        argv
    }
}

/// What a finished process produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOutput {
    pub code: Option<i32>,
    pub stderr_tail: String,
}

impl ToolOutput {
    #[must_use]
    pub fn success(&self) -> bool {
        self.code == Some(0)
    }

    #[must_use]
    pub fn exit_text(&self) -> String {
        match self.code {
            Some(code) => format!("exit {code}"),
            None => "terminated by a signal".to_string(),
        }
    }
}

/// The only process boundary in this module. Tests inject a recorder; no test
/// spawns `abras-scan`, `abras` or `abras-verify`.
pub trait ToolRunner: Send {
    fn run(&mut self, spec: &ToolSpec, cancel: &AtomicBool) -> Result<ToolOutput, StepError>;
}

/// Spawns the real binary, polls `try_wait` so a cancel kills the child
/// promptly, and keeps stdout/stderr in files under the work directory.
#[derive(Clone, Copy, Debug, Default)]
pub struct RealToolRunner;

impl ToolRunner for RealToolRunner {
    fn run(&mut self, spec: &ToolSpec, cancel: &AtomicBool) -> Result<ToolOutput, StepError> {
        use std::process::{Command, Stdio};

        if cancel.load(Ordering::Relaxed) {
            return Err(StepError::new(CANCELLED_MESSAGE));
        }
        for path in std::iter::once(&spec.stderr_path).chain(spec.stdout_path.iter()) {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| {
                    StepError::new(format!("cannot create {}: {e}", parent.display()))
                })?;
            }
        }
        let stdout =
            match &spec.stdout_path {
                Some(path) => Stdio::from(std::fs::File::create(path).map_err(|e| {
                    StepError::new(format!("cannot create {}: {e}", path.display()))
                })?),
                None => Stdio::null(),
            };
        let stderr = Stdio::from(std::fs::File::create(&spec.stderr_path).map_err(|e| {
            StepError::new(format!("cannot create {}: {e}", spec.stderr_path.display()))
        })?);
        let mut child = Command::new(&spec.program)
            .args(&spec.args)
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr)
            .spawn()
            .map_err(|e| {
                StepError::new(format!(
                    "cannot start {}: {e} (command: {}; set the binary override: \
                     ABRAS_SCAN_BIN, ABRAS_BIN or ABRAS_VERIFY_BIN)",
                    spec.program.display(),
                    spec.argv().join(" ")
                ))
            })?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(StepError::new(CANCELLED_MESSAGE));
            }
            match child.try_wait() {
                Ok(Some(status)) => {
                    let tail = std::fs::read_to_string(&spec.stderr_path)
                        .map(|text| tail_chars(&text, 4_000))
                        .unwrap_or_default();
                    return Ok(ToolOutput {
                        code: status.code(),
                        stderr_tail: tail,
                    });
                }
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(StepError::new(format!(
                        "waiting for {} failed: {e}",
                        spec.program.display()
                    )));
                }
            }
        }
    }
}

fn tail_chars(text: &str, limit: usize) -> String {
    let tail: String = text.chars().rev().take(limit).collect();
    tail.chars().rev().collect::<String>().trim().to_string()
}

// ---------------------------------------------------------------------------
// One-off tool job: the Scan page's execute seam
// ---------------------------------------------------------------------------

/// One [`ToolJob`] snapshot. `tail` is re-read from the log file on every
/// call, so the panel streams a running tool's stderr without a pipe and
/// without a second UI thread. `argv` is the exact vector handed to the
/// process, so the panel shows what actually ran, not a re-rendered preview.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolJobSnapshot {
    pub running: bool,
    pub tail: String,
    /// The child's stdout tail. `--bridge-probe --json` writes its report
    /// there, so the Atmos panel shows the measured plugin table.
    pub stdout_tail: String,
    pub argv: Vec<String>,
    /// `Some` once the worker finished; `Err` carries the runner's message.
    pub outcome: Option<Result<ToolOutput, String>>,
}

/// A single external command on a worker thread.
///
/// The Scan page hands it the previewed `scan_args()` vector. It uses the same
/// [`ToolPaths`] resolution and [`RealToolRunner`] poll/cancel loop as the Easy
/// wizard, so both execution paths spawn, backpressure and cancel identically.
/// The child's stderr is a file (never a pipe), so a chatty scanner cannot
/// deadlock while the GUI polls [`ToolJob::snapshot`] once per frame.
pub struct ToolJob {
    shared: Arc<Mutex<ToolJobShared>>,
    cancel: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[derive(Debug)]
struct ToolJobShared {
    running: bool,
    argv: Vec<String>,
    log_path: PathBuf,
    stdout_path: Option<PathBuf>,
    outcome: Option<Result<ToolOutput, String>>,
}

impl ToolJob {
    /// Spawn `program args...` with stderr captured under a unique temp
    /// directory. The directory is left in place after the run so the panel
    /// (and the operator) can still read the full log.
    pub fn start(program: impl Into<PathBuf>, args: Vec<String>, tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let work = std::env::temp_dir().join(format!(
            "abras-gui-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&work);
        let mut spec = ToolSpec::new(program);
        for arg in &args {
            spec = spec.arg(arg.as_str());
        }
        Self::start_spec(
            spec.stdout(work.join("stdout.log"))
                .stderr(work.join("run.log")),
        )
    }

    fn start_spec(spec: ToolSpec) -> Self {
        Self::start_spec_with(spec, Box::new(RealToolRunner))
    }

    fn start_spec_with(spec: ToolSpec, mut runner: Box<dyn ToolRunner>) -> Self {
        let argv = spec.argv();
        let log_path = spec.stderr_path.clone();
        let stdout_path = spec.stdout_path.clone();
        let shared = Arc::new(Mutex::new(ToolJobShared {
            running: true,
            argv,
            log_path,
            stdout_path,
            outcome: None,
        }));
        let cancel = Arc::new(AtomicBool::new(false));
        // SABOTAGE (env-gated, test-only): report success without spawning or
        // running the tool. The red leg is
        // `tool_job_streams_progress_and_reports_the_exit`; production never
        // sets the switch.
        let thread = if sabotage("ABRAS_SABOTAGE_EASY_SCAN_JOB") {
            let mut state = shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.running = false;
            state.outcome = Some(Ok(ToolOutput {
                code: Some(0),
                stderr_tail: String::new(),
            }));
            None
        } else {
            let worker_shared = Arc::clone(&shared);
            let worker_cancel = Arc::clone(&cancel);
            std::thread::Builder::new()
                .name("abras-tool-job".to_string())
                .spawn(move || {
                    let outcome = runner
                        .run(&spec, &worker_cancel)
                        .map_err(|error| error.message);
                    let mut state = worker_shared
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    state.running = false;
                    state.outcome = Some(outcome);
                })
                .ok()
        };
        Self {
            shared,
            cancel,
            thread,
        }
    }

    /// Current state plus the log tail. Cheap: one short lock and one bounded
    /// file read.
    #[must_use]
    pub fn snapshot(&self) -> ToolJobSnapshot {
        let state = self
            .shared
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let tail = std::fs::read_to_string(&state.log_path)
            .map(|text| tail_chars(&text, 6_000))
            .unwrap_or_default();
        let stdout_tail = state
            .stdout_path
            .as_ref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| tail_chars(&text, 6_000))
            .unwrap_or_default();
        ToolJobSnapshot {
            running: state.running,
            tail,
            stdout_tail,
            argv: state.argv.clone(),
            outcome: state.outcome.clone(),
        }
    }

    /// Ask the runner to kill and reap its child. The loop polls every 50 ms.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

impl Drop for ToolJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

// ---------------------------------------------------------------------------
// In-process seam: the fixture bake and room synthesis are library calls, not
// subprocesses. Tests inject a fake so no SOFA corpus or DSP run is needed.
// ---------------------------------------------------------------------------

/// Library-side work the executor performs in-process.
pub trait InProcessBackend: Send {
    /// Bake a fixture-backed HRTF source into `out` (AES69 SOFA).
    ///
    /// `hptf_target` is the resolved `hptf.target_curve` the plan carried; a
    /// [`DtfMode::StandaloneBaked`] bake refuses typed without it and never
    /// fabricates one.
    fn bake_fixture(
        &mut self,
        source: &Path,
        out: &Path,
        dtf_mode: DtfMode,
        fec_prior: &FecPrior,
        hptf_target: Option<&Path>,
    ) -> Result<String, StepError>;

    /// Synthesize a measured-head room BRIR into `out` (float32 WAV) at the
    /// wizard's Plus profile and room-quality tier. `Production` runs the
    /// 260k-voxel FDTD and 50k rays where the chain executes the wave solver,
    /// so the BRIR is synthesized at the tier the installed profile records.
    #[allow(clippy::too_many_arguments)]
    fn synthesize_room(
        &mut self,
        baked: &Path,
        out: &Path,
        preset: RoomPreset,
        chain: abras_core::easy_mode::RendererChain,
        plus_profile: PlusProfile,
        quality: RoomQuality,
        sample_rate: u32,
    ) -> Result<String, StepError>;
}

/// The real backend: SOFA read/write for fixtures, the measured-head kernel
/// bank for the room.
#[derive(Clone, Copy, Debug, Default)]
pub struct RealBackend;

impl InProcessBackend for RealBackend {
    fn bake_fixture(
        &mut self,
        source: &Path,
        out: &Path,
        dtf_mode: DtfMode,
        fec_prior: &FecPrior,
        hptf_target: Option<&Path>,
    ) -> Result<String, StepError> {
        if dtf_mode == DtfMode::StandaloneBaked {
            // H4b: the standalone mode bakes the Regime-2 correction against
            // the operator's diffuse-field target. A missing, unreadable or
            // rejected target is the core's typed refusal; no curve is ever
            // fabricated here.
            let knots = easy_mode::resolve_hptf_target(hptf_target)
                .map_err(|error| StepError::new(error.to_string()))?;
            let sofa = abras_core::sofa::read_sofa_file(source).map_err(|e| {
                StepError::new(format!(
                    "cannot read the measured HRTF fixture {}: {e}",
                    source.display()
                ))
            })?;
            let cfg = abras_core::sofa::Regime2Config::new(knots).with_fec(*fec_prior);
            let (baked, report) = abras_core::sofa::bake_regime2_headphone_correction(&sofa, &cfg)
                .map_err(|e| {
                    StepError::new(format!(
                        "Regime-2 bake refused the fixture {}: {e}",
                        source.display()
                    ))
                })?;
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    StepError::new(format!("cannot create {}: {e}", parent.display()))
                })?;
            }
            abras_core::sofa::write_sofa_file(out, &baked).map_err(|e| {
                StepError::new(format!(
                    "cannot write the baked SOFA {}: {e}",
                    out.display()
                ))
            })?;
            let executed_path = if sabotage("ABRAS_SABOTAGE_EASY_GUI_BAKE_ENTRY") {
                // SABOTAGE: report the downstream adapter's path instead of the
                // baker the standalone load actually ran, so the
                // claim-equals-executed test goes red.
                "hrtf_dataset::MeasuredSubject::from_sofa"
            } else {
                "sofa::bake_regime2_headphone_correction"
            };
            return Ok(format!(
                "wrote {} via {executed_path} ({} directions, {} taps at \
                 {:.0} Hz, prior {}, regularize auto, preamp {:.2} dB folded in the file, canal \
                 {:+.2} dB, knee {:.1} dB); no downstream bridge may apply the preamp again",
                out.display(),
                baked.m,
                baked.n,
                baked.sampling_rate_hz,
                easy_mode::fec_prior_label(fec_prior),
                report.preamp_db,
                report.canal_gain_db,
                report.knee_db
            ));
        }
        let sofa = abras_core::sofa::read_sofa_file(source).map_err(|e| {
            StepError::new(format!(
                "cannot read the measured HRTF fixture {}: {e}",
                source.display()
            ))
        })?;
        // One fixture is one measured subject. Route it through the dataset
        // adapter before writing anything: the adapter validates the direction
        // grid, `Data.Delay` shape/finiteness and receiver order (typed
        // `HrtfError`s) and normalizes the delay shift the Regime-2 path will
        // consume. Receiver order in these files is left, right, matching
        // `HutubsSubset::read_subject`. `build_from_measured` is deliberately
        // not called: it needs at least two subjects, which is the I-9 dataset
        // path. The downstream mode writes the validated set verbatim; the
        // standalone mode above is the Regime-2 `bake_regime2_headphone_
        // correction` route and is the only one that consumes a target.
        let subject_id = if sabotage("ABRAS_SABOTAGE_EASY_GUI_BAKE_SKIP_ADAPTER") {
            // SABOTAGE: write the fixture without the dataset adapter, so an
            // invalid grid/delay/receiver set is no longer refused.
            "unvalidated".to_string()
        } else {
            abras_core::hrtf_dataset::MeasuredSubject::from_sofa(&sofa, 0, 1)
                .map(|subject| subject.id)
                .map_err(|e| {
                    StepError::new(format!(
                        "HRTF fixture {} refused by hrtf_dataset::MeasuredSubject::from_sofa: {e}",
                        source.display()
                    ))
                })?
        };
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| StepError::new(format!("cannot create {}: {e}", parent.display())))?;
        }
        let write_result = if sabotage("ABRAS_SABOTAGE_EASY_GUI_BAKE_MUTATE_OUTPUT") {
            // SABOTAGE: perturb one sample, so the disabled-bake bit-identity
            // test goes red.
            let mut mutated = sofa.clone();
            if let Some(sample) = mutated.ir.first_mut() {
                *sample += 1.0;
            }
            abras_core::sofa::write_sofa_file(out, &mutated)
        } else {
            abras_core::sofa::write_sofa_file(out, &sofa)
        };
        write_result.map_err(|e| {
            StepError::new(format!(
                "cannot write the baked SOFA {}: {e}",
                out.display()
            ))
        })?;
        let executed_path = if sabotage("ABRAS_SABOTAGE_EASY_GUI_BAKE_ENTRY") {
            // SABOTAGE: report the path the stale `entry_point` claimed.
            "hrtf_dataset::from_sofa + hrtf_dataset::build_from_measured"
        } else {
            "hrtf_dataset::MeasuredSubject::from_sofa"
        };
        Ok(format!(
            "wrote {} via {executed_path} (subject {subject_id:?}, {} directions, {} taps at \
             {:.0} Hz); no correction baked, the {} coupling prior is applied by the downstream \
             KB5000_7 bridge",
            out.display(),
            sofa.m,
            sofa.n,
            sofa.sampling_rate_hz,
            easy_mode::fec_prior_label(fec_prior)
        ))
    }

    fn synthesize_room(
        &mut self,
        baked: &Path,
        out: &Path,
        preset: RoomPreset,
        chain: abras_core::easy_mode::RendererChain,
        plus_profile: PlusProfile,
        quality: RoomQuality,
        sample_rate: u32,
    ) -> Result<String, StepError> {
        let interleaved = synthesize_room_channels(
            baked,
            preset,
            chain,
            plus_profile,
            quality,
            sample_rate,
            None,
        )?;
        let taps = interleaved.len() / 2;
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| StepError::new(format!("cannot create {}: {e}", parent.display())))?;
        }
        wav::write_f32_fact(out, sample_rate, 2, &interleaved).map_err(|e| {
            StepError::new(format!("cannot write the room BRIR {}: {e}", out.display()))
        })?;
        Ok(format!(
            "wrote {} (2 channels, {taps} taps at {sample_rate} Hz, preset {}, chain {} -> {}; \
             plus profile {}, quality {}; measured-head direct path)",
            out.display(),
            preset.label(),
            chain.label(),
            chain.entry_point(),
            plus_profile.label(),
            quality.as_str()
        ))
    }
}

/// Render the room BRIR for `chain`, returning interleaved stereo `f32`.
///
/// `chain.dsp_route()` is matched exhaustively, so every labeled chain runs
/// its own engine: the GFDN route synthesizes the grouped-FDN late field plus
/// the measured direct path (no wave solve), the FDTD route runs the FDTD
/// early field alone (the late-tail synthesis is skipped), and the hybrid
/// route runs the full FDTD-early + GFDN-late bank. `custom_room` is the test
/// seam for a small geometry; production passes `None` and the preset wins.
#[allow(clippy::too_many_arguments)]
fn synthesize_room_channels(
    baked: &Path,
    preset: RoomPreset,
    chain: abras_core::easy_mode::RendererChain,
    plus_profile: PlusProfile,
    quality: RoomQuality,
    sample_rate: u32,
    custom_room: Option<&abras_core::room::RoomGeometry>,
) -> Result<Vec<f32>, StepError> {
    use abras_core::easy_mode::RoomDspRoute;
    use abras_core::plus::{KernelBank, MeasuredHead};

    let head = MeasuredHead::load(baked, sample_rate, None, None, false)
        .map_err(|e| StepError::new(format!("room synthesis: {e}")))?;
    let route = if sabotage("ABRAS_SABOTAGE_EASY_GUI_CHAIN_IGNORED") {
        // SABOTAGE: every chain executes the hybrid path, so the measured
        // per-chain differences collapse and the contract test goes red.
        RoomDspRoute::FdtdEarlyPlusGfdnTail
    } else {
        chain.dsp_route()
    };
    let (left, right) = match route {
        RoomDspRoute::GfdnLateField => gfdn_room_channels(&head, preset, sample_rate)?,
        RoomDspRoute::FdtdEarlyField => {
            let cfg = PlusCfg {
                room_preset: preset,
                room_quality: quality,
                sofa: None,
                ..PlusCfg::from_profile(plus_profile)
            };
            let bank = KernelBank::synthesize_direct_early_cached_with_heights_measured(
                cfg,
                sample_rate,
                custom_room,
                None,
                false,
                Some(&head),
            );
            room_bank_channels(&bank)?
        }
        RoomDspRoute::FdtdEarlyPlusGfdnTail => {
            let cfg = PlusCfg {
                room_preset: preset,
                room_quality: quality,
                sofa: None,
                ..PlusCfg::from_profile(plus_profile)
            };
            let bank = KernelBank::synthesize_cached_with_heights_measured(
                cfg,
                sample_rate,
                custom_room,
                None,
                false,
                Some(&head),
            );
            room_bank_channels(&bank)?
        }
    };
    let taps = left.len().min(right.len());
    if taps == 0 {
        return Err(StepError::new(
            "room synthesis: the engine returned empty IRs",
        ));
    }
    let mut interleaved = Vec::with_capacity(taps * 2);
    for index in 0..taps {
        let l = left[index];
        let r = right[index];
        if !l.is_finite() || !r.is_finite() {
            return Err(StepError::new(format!(
                "room synthesis: non-finite kernel sample at tap {index}"
            )));
        }
        interleaved.push(l as f32);
        interleaved.push(r as f32);
    }
    Ok(interleaved)
}

/// The front-left / front-right kernels of a synthesized bank.
fn room_bank_channels(
    bank: &abras_core::plus::KernelBank,
) -> Result<(Vec<f64>, Vec<f64>), StepError> {
    let left = bank
        .ir_l
        .first()
        .cloned()
        .ok_or_else(|| StepError::new("room synthesis: the kernel bank has no left kernel"))?;
    let right = bank
        .ir_r
        .get(1)
        .or_else(|| bank.ir_r.first())
        .cloned()
        .ok_or_else(|| StepError::new("room synthesis: the kernel bank has no right kernel"))?;
    Ok((left, right))
}

/// The GFDN chain: the grouped-FDN late field of the preset room plus the
/// measured frontal HRIRs as the direct path. No FDTD solve runs here.
fn gfdn_room_channels(
    head: &abras_core::plus::MeasuredHead,
    preset: RoomPreset,
    sample_rate: u32,
) -> Result<(Vec<f64>, Vec<f64>), StepError> {
    use abras_core::room::RoomGeometry;
    use abras_core::room::fdn::gfdn::{Gfdn, GfdnConfig};

    let room = RoomGeometry::from_preset(preset);
    // Same BRIR lengths the room bank uses for the two room presets.
    let n_ir = match preset {
        RoomPreset::TheaterStage => 32_768,
        RoomPreset::ControlRoom | RoomPreset::Anechoic => 16_384,
    };
    let direct = head.nearest_hrirs(&[[1.0, 0.0, 0.0]], n_ir);
    let (direct_l, direct_r) = direct
        .into_iter()
        .next()
        .ok_or_else(|| StepError::new("room synthesis: the measured head has no frontal HRIR"))?;
    // Delay lengths are given at the 48 kHz design rate; scale for other rates.
    let rate = f64::from(sample_rate) / 48_000.0;
    let delays: Vec<usize> = [29usize, 37, 41, 43, 47, 53, 59, 61]
        .iter()
        .map(|&d| ((d as f64) * rate).round().max(1.0) as usize)
        .collect();
    let t60 = room.target_rt60_s.max(0.05);
    let build = |direct_path: Vec<f64>, seed: u64| GfdnConfig {
        delays: vec![delays.clone()],
        t60: vec![vec![t60]],
        sample_rate: f64::from(sample_rate),
        n_ir,
        phi: Vec::new(),
        direct_path,
        seed,
    };
    // Distinct seeds ('L' / 'R') decorrelate the two ears' late fields.
    let left = Gfdn::new(build(direct_l, 0x4C))
        .and_then(|net| net.ir())
        .map_err(|e| StepError::new(format!("room synthesis: GFDN left ear: {e:?}")))?;
    let right = Gfdn::new(build(direct_r, 0x52))
        .and_then(|net| net.ir())
        .map_err(|e| StepError::new(format!("room synthesis: GFDN right ear: {e:?}")))?;
    Ok((left, right))
}

// ---------------------------------------------------------------------------
// Production executor.
// ---------------------------------------------------------------------------

/// Drives the `easy_mode` plan against the real pipeline. One instance lives on
/// one worker thread; the UI only reads [`EasyRunState`].
pub struct GuiExecutor {
    work: WorkDir,
    tools: ToolPaths,
    state: Arc<Mutex<EasyRunState>>,
    cancel: Arc<AtomicBool>,
    ctx: Option<egui::Context>,
    profile: Settings,
    profile_name: String,
    sample_rate: u32,
    hutubs_dir: Option<PathBuf>,
    runner: Box<dyn ToolRunner>,
    backend: Box<dyn InProcessBackend>,
    /// The shared audition backend: the live-playback step starts the host
    /// through it with the built bundle, so the Easy build is heard through
    /// the profile it just installed.
    audition: DaemonAudition,
    /// Index into `EasyRunState::rows`; `run_plan` calls steps in order.
    cursor: usize,
}

impl GuiExecutor {
    /// The worker's constructor: real tools, real backend, resolved binaries.
    /// `audition` is a clone of the host app's shared backend, so a host this
    /// run starts is the same host the status bar and the Playback window's
    /// `Stop audio host` control own.
    #[must_use]
    pub fn new(
        work: WorkDir,
        profile: Settings,
        hutubs_dir: Option<PathBuf>,
        state: Arc<Mutex<EasyRunState>>,
        cancel: Arc<AtomicBool>,
        ctx: Option<egui::Context>,
        audition: DaemonAudition,
    ) -> Self {
        let sample_rate = if profile.rate == 0 {
            48_000
        } else {
            profile.rate
        };
        let profile_name = profile_name(&profile);
        Self {
            work,
            tools: ToolPaths::resolve(),
            state,
            cancel,
            ctx,
            profile,
            profile_name,
            sample_rate,
            hutubs_dir,
            runner: Box::new(RealToolRunner),
            backend: Box::new(RealBackend),
            audition,
            cursor: 0,
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn with_parts(
        work: WorkDir,
        tools: ToolPaths,
        profile: Settings,
        hutubs_dir: Option<PathBuf>,
        state: Arc<Mutex<EasyRunState>>,
        cancel: Arc<AtomicBool>,
        runner: Box<dyn ToolRunner>,
        backend: Box<dyn InProcessBackend>,
        audition: DaemonAudition,
    ) -> Self {
        let sample_rate = if profile.rate == 0 {
            48_000
        } else {
            profile.rate
        };
        let profile_name = profile_name(&profile);
        Self {
            work,
            tools,
            state,
            cancel,
            ctx: None,
            profile,
            profile_name,
            sample_rate,
            hutubs_dir,
            runner,
            backend,
            audition,
            cursor: 0,
        }
    }

    /// Resolve the target the downstream bridge applies.
    ///
    /// [`Settings::hptf_target_selection`] is the HpTF panel's picker, stored
    /// independently of `hptf.target_curve`: the file-recipe token
    /// (`kb5000_7`, or an empty string) keeps the operator's baseline file the
    /// plan carries as `target_base`; any other token must be a bundled
    /// catalogue recipe and is evaluated on the bake's own QP grid, exactly
    /// like `hptf_ui::resolve_hptf_bake_inputs_for` and the CLI
    /// `--target-preset`. The Easy bake's head is the wizard's own baked
    /// fixture, not `head.sofa`, so the panel's head requirement does not
    /// apply here.
    ///
    /// Returns the target's provenance label (the bridge detail names it) and
    /// the knots on the bake grid.
    fn downstream_target(
        &self,
        target_base: Option<&Path>,
    ) -> Result<(String, Vec<(f64, f64)>), StepError> {
        // SABOTAGE (env-gated, test-only): ignore the picker and always take
        // the file recipe, so the bundled-selection test goes red on the
        // artifact equality.
        let selection = if sabotage("ABRAS_SABOTAGE_EASY_GUI_TARGET_SELECTION") {
            easy_mode::DOWNSTREAM_EQ_RECIPE
        } else {
            self.profile.hptf_target_selection.trim()
        };
        let probe = sofa::Regime2Config::new(Vec::new());
        let grid = hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
        if !selection.is_empty() && !selection.eq_ignore_ascii_case(easy_mode::DOWNSTREAM_EQ_RECIPE)
        {
            let preset = hptf_target::target_preset(selection).ok_or_else(|| {
                StepError::new(format!(
                    "`hptf.target_selection` names `{selection}`, which is not a target \
                     recipe (expected `{}` or one of: {})",
                    easy_mode::DOWNSTREAM_EQ_RECIPE,
                    hptf_target::target_preset_keys().join(", ")
                ))
            })?;
            let spec = hptf_target::TargetSpec::from_preset(
                preset,
                None,
                hptf_target::TargetOverrides::default(),
            )
            .map_err(|error| {
                StepError::new(format!("`hptf.target_selection` `{selection}`: {error}"))
            })?;
            return Ok((format!("target `{selection}`"), spec.evaluate_knots(&grid)));
        }
        // h9's contract: resolve the catalogue recipe in-process and run the
        // same bridge the CLI `--downstream-eq` action runs. The published
        // KB5000_7 baseline is measurement data and is not embedded, so an
        // absent `target_base` is the catalogue's typed `BaselineRequired`;
        // no curve is ever fabricated here.
        let preset =
            hptf_target::target_preset(easy_mode::DOWNSTREAM_EQ_RECIPE).ok_or_else(|| {
                StepError::new(format!(
                    "the Easy plan names unknown target preset `{}`; expected one of: {}",
                    easy_mode::DOWNSTREAM_EQ_RECIPE,
                    hptf_target::target_preset_keys().join(", ")
                ))
            })?;
        let supplied = match target_base {
            Some(path) => Some(
                easy_mode::resolve_hptf_target(Some(path))
                    .map_err(|error| StepError::new(error.to_string()))?,
            ),
            None => None,
        };
        let spec = hptf_target::TargetSpec::from_preset(
            preset,
            supplied.as_deref(),
            hptf_target::TargetOverrides::default(),
        )
        .map_err(|error| StepError::new(error.to_string()))?;
        Ok((
            easy_mode::DOWNSTREAM_EQ_BRIDGE.to_string(),
            spec.evaluate_knots(&grid),
        ))
    }

    fn dispatch(&mut self, step: &PlanStep) -> Result<StepOutcome, StepError> {
        let outputs = step.outputs(&self.work);
        match step {
            PlanStep::Scan { capture_dir } => {
                std::fs::create_dir_all(self.work.scan_capture()).map_err(|e| {
                    StepError::new(format!(
                        "cannot create {}: {e}",
                        self.work.scan_capture().display()
                    ))
                })?;
                let head = self.work.scan_capture().join("head.obj");
                let spec = ToolSpec::new(&self.tools.scan)
                    .arg("--dng")
                    .arg(capture_dir)
                    .arg("--out")
                    .arg(&head)
                    .stderr(self.log_path("scan"));
                let output = self.run_tool(&spec)?;
                Ok(StepOutcome::new(format!(
                    "{} ok ({}; mesh at {}); capture {}",
                    spec.program.display(),
                    output.exit_text(),
                    head.display(),
                    capture_dir.display()
                ))
                .with_artifacts(outputs))
            }
            PlanStep::HrtfBake {
                source,
                dtf_mode,
                fec_prior,
                hptf_target,
                ..
            } => match source {
                HrtfSource::ScanCapture => {
                    // A scan bake is the BEM synth: the step writes a measured
                    // HRTF set and the downstream KB5000_7 bridge carries the
                    // correction. Nothing in this arm applies a Regime-2 bake,
                    // so a standalone plan's resolved `hptf.target_curve`
                    // would be silently inert while the plan promised the
                    // correction was folded into the file (and a downstream
                    // bridge must not re-apply its preamp). The wizard gate
                    // never offers the combination, but a hand-built or
                    // overridden plan can; refuse it typed instead of
                    // ignoring the override.
                    if *dtf_mode == DtfMode::StandaloneBaked
                        && !sabotage("ABRAS_SABOTAGE_EASY_GUI_SCAN_TARGET")
                    {
                        return Err(StepError::new(format!(
                            "a scan bake writes a BEM SOFA via `{}` and cannot apply the \
                             standalone Regime-2 correction; `hptf.target_curve` ({}) would \
                             be inert for this step. Use {} or a fixture-backed HRTF source \
                             for a standalone bake",
                            step.entry_point(),
                            hptf_target.as_deref().map_or_else(
                                || "not resolved".to_string(),
                                |path| path.display().to_string()
                            ),
                            DtfMode::DownstreamKb5000.label()
                        )));
                    }
                    let mesh = self.work.scan_capture().join("head.obj");
                    let spec = ToolSpec::new(&self.tools.render)
                        .arg("--mode")
                        .arg("plus")
                        .arg("--head-mesh")
                        .arg(&mesh)
                        .arg("--sofa-out")
                        .arg(self.work.baked_hrtf())
                        .stderr(self.log_path("hrtf-bake"));
                    let output = self.run_tool(&spec)?;
                    Ok(StepOutcome::new(format!(
                        "{} ok ({}; BEM SOFA at {}; downstream KB5000_7 bridge, prior {})",
                        spec.program.display(),
                        output.exit_text(),
                        self.work.baked_hrtf().display(),
                        easy_mode::fec_prior_label(fec_prior)
                    ))
                    .with_artifacts(outputs))
                }
                HrtfSource::DefaultPp52 | HrtfSource::HutubsPick { .. } => {
                    let root = self
                        .hutubs_dir
                        .clone()
                        .or_else(easy_mode::resolve_hutubs_dir);
                    // The preflight refuses an invalid subject before a path
                    // join and fails loudly when no corpus resolves, instead
                    // of probing a CWD-relative file name.
                    easy_mode::preflight_hrtf_fixture(source, root.as_deref())
                        .map_err(|error| StepError::new(error.to_string()))?;
                    let fixture = easy_mode::hrtf_fixture_path(source, root.as_deref())
                        .ok_or_else(|| {
                            StepError::new(
                                "fixture-backed HRTF source has no fixture path; this is a plan bug",
                            )
                        })?;
                    // Execution re-checks the target the plan promised: a
                    // stale or hand-built StandaloneBaked step must not reach
                    // the baker without one, and the refusal is the core's
                    // typed error, never a fabricated curve.
                    if *dtf_mode == DtfMode::StandaloneBaked {
                        easy_mode::resolve_hptf_target(hptf_target.as_deref())
                            .map_err(|error| StepError::new(error.to_string()))?;
                    }
                    let detail = self.backend.bake_fixture(
                        &fixture,
                        &self.work.baked_hrtf(),
                        *dtf_mode,
                        fec_prior,
                        hptf_target.as_deref(),
                    )?;
                    Ok(StepOutcome::new(detail).with_artifacts(outputs))
                }
            },
            PlanStep::DownstreamEq { target_base } => {
                let baked = self.work.baked_hrtf();
                // The target comes from the shared `hptf.target_selection`
                // picker, not from this step's file path alone; see
                // [`Self::downstream_target`] for the file-recipe vs bundled
                // precedence and the bake-grid resolution.
                let (target_label, knots) = self.downstream_target(target_base.as_deref())?;
                // SABOTAGE (env-gated, test-only): claim the bridge without
                // touching the artifact, so the rewrite test goes red.
                if sabotage("ABRAS_SABOTAGE_EASY_GUI_DOWNSTREAM_EQ") {
                    return Ok(StepOutcome::new(
                        "KB5000_7 bridge claimed (sabotage: artifact unchanged)",
                    )
                    .with_artifacts(outputs));
                }
                let set = sofa::read_sofa_file(&baked).map_err(|error| {
                    StepError::new(format!("cannot read {}: {error}", baked.display()))
                })?;
                let (bridged, report) =
                    sofa::normalize_sofa_to_kb5000_bridge_with_report(&set, &knots)
                        .map_err(|error| StepError::new(format!("{target_label}: {error}")))?;
                // The ±3.5 dB clamp is the promise the downstream chain
                // relies on; a band that escaped must fail the build, not be
                // written into the artifact.
                if report.max_abs_applied_db > sofa::KB5000_BRIDGE_CLAMP_DB + 1e-9 {
                    return Err(StepError::new(format!(
                        "{target_label} applied {:.3} dB, above the ±{:.1} dB clamp",
                        report.max_abs_applied_db,
                        sofa::KB5000_BRIDGE_CLAMP_DB
                    )));
                }
                // Write the bridged set back to the bake's fixed artifact:
                // room synthesis and the install consume that one path. The
                // temp-then-rename keeps a crash from leaving a half-written
                // SOFA for the next step.
                let tmp = baked.with_file_name(format!(".baked.bridge.{}", std::process::id()));
                sofa::write_sofa_file(&tmp, &bridged).map_err(|error| {
                    let _ = std::fs::remove_file(&tmp);
                    StepError::new(format!("cannot write {}: {error}", tmp.display()))
                })?;
                std::fs::rename(&tmp, &baked).map_err(|error| {
                    let _ = std::fs::remove_file(&tmp);
                    StepError::new(format!(
                        "cannot publish the bridged set over {}: {error}",
                        baked.display()
                    ))
                })?;
                Ok(StepOutcome::new(format!(
                    "{} bridged {} direction(s), {} receiver(s), {} bin(s); \
                     {} clamped entries, max applied {:.2} dB; artifact at {}",
                    target_label,
                    bridged.m,
                    bridged.r,
                    report.bins,
                    report.clamped_entries,
                    report.max_abs_applied_db,
                    baked.display()
                ))
                .with_artifacts(outputs))
            }
            PlanStep::RoomSynthesis {
                preset,
                chain,
                plus_profile,
                quality,
                ..
            } => {
                let detail = self.backend.synthesize_room(
                    &self.work.baked_hrtf(),
                    &self.work.room_brir(),
                    *preset,
                    *chain,
                    *plus_profile,
                    *quality,
                    self.sample_rate,
                )?;
                Ok(StepOutcome::new(detail).with_artifacts(outputs))
            }
            PlanStep::Install { platform } => {
                std::fs::create_dir_all(self.work.profile_bundle()).map_err(|e| {
                    StepError::new(format!(
                        "cannot create {}: {e}",
                        self.work.profile_bundle().display()
                    ))
                })?;
                let json = self
                    .profile
                    .profile_json(
                        &self.profile_name,
                        None,
                        Some(&self.work.baked_hrtf()),
                        Some(&self.work.room_brir()),
                    )
                    .map_err(|e| StepError::new(format!("profile bundle: {e}")))?;
                let text = serde_json::to_string_pretty(&json)
                    .map_err(|e| StepError::new(format!("profile bundle JSON: {e}")))?;
                let path = self.work.profile_bundle().join("profile.json");
                std::fs::write(&path, text)
                    .map_err(|e| StepError::new(format!("cannot write {}: {e}", path.display())))?;
                Ok(StepOutcome::new(format!(
                    "wrote abras-profile/2 bundle {} for {} (head SOFA + room BRIR); \
                     abras-pipewire --bundle is startup-only, restart the daemon to apply",
                    path.display(),
                    platform.label()
                ))
                .with_artifacts(outputs))
            }
            PlanStep::LivePlayback {
                dry_run,
                daemon,
                // `run_plan` synthesizes the skipped outcome and never
                // dispatches a skip-reason step; the plan owns that decision.
                skip_why: _,
            } => {
                let socket = self.work.daemon_socket();
                let bundle = self.work.profile_bundle();
                let profile_json = bundle.join("profile.json");
                let program = daemon.as_deref().ok_or_else(|| {
                    StepError::new(
                        "the plan carries no resolved abras-pipewire binary but did not mark \
                         the step skipped; this is a plan bug",
                    )
                })?;
                if *dry_run {
                    return Ok(StepOutcome::new(format!(
                        "dry run: nothing started; the opt-in command is {} --connect \
                         --ipc-socket {} --bundle {}; the host is started through the \
                         audition backend and is ready only once its PCM plane accepts a \
                         connection",
                        program.display(),
                        socket.display(),
                        profile_json.display()
                    )));
                }
                // SABOTAGE (env-gated, test-only): claim readiness without
                // starting anything, so the test asserting the start reaches
                // the daemon seam and the ready text names the completed
                // handshake goes red.
                if sabotage("ABRAS_SABOTAGE_EASY_GUI_DAEMON") {
                    return Ok(StepOutcome::new(
                        "daemon reported ready (sabotage: nothing was started)",
                    ));
                }
                // The host is the shared audition backend's: a detached
                // `abras-pipewire --connect --ipc-socket … --bundle …` that
                // serves the bundle this step just wrote. The bundle states
                // the canceller (`engine.xtc`) and the daemon applies it at
                // startup; a typed `--xtc*` flag beside the bundle would be
                // refused as a conflict. An already-serving host is used as
                // it is, because `--bundle` is startup-only.
                self.audition
                    .set_endpoint(Some(socket.clone()), false, self.sample_rate);
                self.audition
                    .ensure_host_with_bundle(Some(&profile_json))
                    .map_err(|refusal| StepError::new(refusal.to_string()))?;
                if self.cancel.load(Ordering::Relaxed) {
                    return Err(StepError::new(CANCELLED_MESSAGE));
                }
                // A start request is not readiness. The daemon binds its PCM
                // socket before it builds a preset room, so only a completed
                // `pcm_open` handshake proves the plane is serving; a host
                // that exits, refuses or never answers surfaces its typed
                // refusal here instead of a fabricated success.
                let readiness = self
                    .audition
                    .wait_for_ready()
                    .map_err(|refusal| StepError::new(refusal.to_string()))?;
                if self.cancel.load(Ordering::Relaxed) {
                    return Err(StepError::new(CANCELLED_MESSAGE));
                }
                // Typed readiness signal for `apply_finished`: the socket is
                // exposed from this flag, never from the row's text.
                if let Ok(mut state) = self.state.lock() {
                    state.audition_ready = true;
                }
                let detail = match readiness {
                    HostReadiness::Started => format!(
                        "daemon ready: completed a PCM handshake on the work-dir plane and \
                         started with the bundle at {} (control socket {})",
                        profile_json.display(),
                        socket.display()
                    ),
                    HostReadiness::AlreadyServing => format!(
                        "daemon ready: completed a PCM handshake on a host that was already \
                         serving, so the bundle at {} was NOT applied (--bundle is \
                         startup-only; restart the daemon to load it); control socket {}",
                        profile_json.display(),
                        socket.display()
                    ),
                };
                Ok(StepOutcome::new(detail))
            }
            PlanStep::Verify => {
                let spec = ToolSpec::new(&self.tools.verify)
                    .arg("--require-all")
                    .arg("--json")
                    .stdout(self.work.verify_report())
                    .stderr(self.log_path("verify"));
                let output = self.run_tool(&spec)?;
                Ok(StepOutcome::new(format!(
                    "{} ok ({}); report at {}; verifies this build and the reference harness, \
                     not an installed profile",
                    spec.program.display(),
                    output.exit_text(),
                    self.work.verify_report().display()
                ))
                .with_artifacts(outputs))
            }
            // `run_plan` completes the terminal marker itself and never calls
            // the executor for it; reaching this arm is a driver bug, not a
            // step to fake success for.
            PlanStep::Ready => Err(StepError::new(
                "the terminal Ready marker is completed by run_plan and is never dispatched",
            )),
        }
    }

    fn run_tool(&mut self, spec: &ToolSpec) -> Result<ToolOutput, StepError> {
        let output = self.runner.run(spec, &self.cancel)?;
        if output.success() {
            return Ok(output);
        }
        let tail = if output.stderr_tail.is_empty() {
            "no stderr".to_string()
        } else {
            output.stderr_tail.clone()
        };
        Err(StepError::new(format!(
            "{} failed ({}): {tail}",
            spec.program.display(),
            output.exit_text()
        )))
    }

    fn log_path(&self, kind: &str) -> PathBuf {
        self.work.root().join("logs").join(format!("{kind}.stderr"))
    }

    /// Pre-dispatch input check: a step must not spawn a tool or a daemon when
    /// an input the plan declares is already missing. `check_artifacts`
    /// repeats the check after the step, but for live playback that would be
    /// after the daemon had already been launched with a broken bundle.
    fn check_inputs(&self, step: &PlanStep) -> Result<(), StepError> {
        if sabotage("ABRAS_SABOTAGE_EASY_GUI_ARTIFACT")
            || sabotage("ABRAS_SABOTAGE_EASY_GUI_SKIP_INPUT_CHECK")
        {
            return Ok(());
        }
        for input in step.inputs(&self.work) {
            if !artifact_ready(&input) {
                return Err(StepError::new(format!(
                    "{}: required input {} is missing at {}; the step was not dispatched",
                    step.kind(),
                    input.kind(),
                    input.path().display()
                )));
            }
        }
        Ok(())
    }

    fn check_artifacts(&self, step: &PlanStep, outcome: &StepOutcome) -> Result<(), StepError> {
        if sabotage("ABRAS_SABOTAGE_EASY_GUI_ARTIFACT") {
            return Ok(());
        }
        for input in step.inputs(&self.work) {
            if !artifact_ready(&input) {
                return Err(StepError::new(format!(
                    "{}: required input {} is missing at {}",
                    step.kind(),
                    input.kind(),
                    input.path().display()
                )));
            }
        }
        let expected = step.outputs(&self.work);
        if outcome.artifacts != expected {
            return Err(StepError::new(format!(
                "{}: executor reported artifacts {:?}, but the plan declares {:?}",
                step.kind(),
                outcome.artifacts,
                expected
            )));
        }
        for output in &expected {
            if !artifact_ready(output) {
                return Err(StepError::new(format!(
                    "{}: declared output {} was not left at {}",
                    step.kind(),
                    output.kind(),
                    output.path().display()
                )));
            }
        }
        Ok(())
    }

    fn update_row(&self, update: impl FnOnce(&mut RunRow)) {
        if let Ok(mut state) = self.state.lock()
            && let Some(row) = state.rows.get_mut(self.cursor)
        {
            update(row);
        }
        self.repaint();
    }

    fn mark_running(&self) {
        self.update_row(|row| {
            row.status = RowStatus::Running;
            row.error = None;
        });
    }

    fn mark_ok(&self, outcome: &StepOutcome) {
        self.update_row(|row| {
            row.status = RowStatus::Ok;
            row.detail = outcome.detail.clone();
            row.artifacts = outcome.artifacts.clone();
            row.error = None;
        });
    }

    fn mark_failed(&self, error: &StepError) {
        self.update_row(|row| {
            row.status = RowStatus::Failed;
            row.error = Some(error.message.clone());
        });
    }

    fn mark_cancelled(&self, error: &StepError) {
        self.update_row(|row| {
            row.status = RowStatus::Cancelled;
            row.error = Some(error.message.clone());
        });
    }

    fn repaint(&self) {
        if let Some(ctx) = &self.ctx {
            ctx.request_repaint();
        }
    }

    /// Move to the next row, clamped so the terminal `Ready` row stays
    /// current when it finishes.
    fn advance_cursor(&mut self) {
        let rows = self.state.lock().map(|state| state.rows.len()).unwrap_or(0);
        self.cursor = (self.cursor + 1).min(rows.saturating_sub(1));
    }
}

impl Executor for GuiExecutor {
    fn run_step(&mut self, step: &PlanStep) -> Result<StepOutcome, StepError> {
        self.mark_running();
        if self.cancel.load(Ordering::Relaxed) {
            let error = StepError::new(CANCELLED_MESSAGE);
            self.mark_cancelled(&error);
            return Err(error);
        }
        if let Err(error) = self.check_inputs(step) {
            self.mark_failed(&error);
            return Err(error);
        }
        let result = self.dispatch(step);
        let result = match result {
            Ok(outcome) => match self.check_artifacts(step, &outcome) {
                Ok(()) => Ok(outcome),
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        };
        // SABOTAGE (env-gated, test-only): report a failed step as success so
        // `run_plan` keeps going and the failure test goes red.
        if result.is_err() && sabotage("ABRAS_SABOTAGE_EASY_GUI_SWALLOW_STEP_ERROR") {
            let outcome = StepOutcome::new(format!(
                "sabotage swallowed the {} failure: {}",
                step.kind(),
                result
                    .as_ref()
                    .err()
                    .map(|e| e.message.as_str())
                    .unwrap_or("")
            ));
            self.mark_ok(&outcome);
            self.advance_cursor();
            return Ok(outcome);
        }
        match &result {
            Ok(outcome) => {
                self.mark_ok(outcome);
                self.advance_cursor();
            }
            Err(error) => {
                if self.cancel.load(Ordering::Relaxed) {
                    self.mark_cancelled(error);
                } else {
                    self.mark_failed(error);
                }
            }
        }
        result
    }
}

fn artifact_ready(artifact: &StepArtifact) -> bool {
    match artifact {
        StepArtifact::ScanCapture(path) => path.join("head.obj").is_file(),
        StepArtifact::BakedHrtf(path) => path
            .metadata()
            .map(|meta| meta.is_file() && meta.len() > 0)
            .unwrap_or(false),
        StepArtifact::RoomBrir(path) => wav::read_info(path).is_ok(),
        StepArtifact::ProfileBundle(path) => path.join("profile.json").is_file(),
        StepArtifact::Verification(path) => std::fs::read_to_string(path)
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .is_some(),
    }
}

fn profile_name(settings: &Settings) -> String {
    let name = settings.profile_name.trim();
    if name.is_empty() {
        "easy-mode".to_string()
    } else {
        name.to_string()
    }
}

/// Apply the terminal phase to the shared state. A cancel wins over the
/// `PlanRunError` sentinel: `run_plan` cannot cancel natively, so the worker
/// maps its own token, never the error text.
fn finish_state(
    state: &Arc<Mutex<EasyRunState>>,
    cancel: &AtomicBool,
    result: &Result<Vec<StepOutcome>, PlanRunError>,
) {
    if let Ok(mut state) = state.lock() {
        if cancel.load(Ordering::Relaxed) {
            state.phase = RunPhase::Cancelled;
            state.finished = false;
            return;
        }
        match result {
            Ok(outcomes) => {
                // SABOTAGE (env-gated, test-only): restore the old blanket
                // rewrite so the test asserting a skipped row keeps its
                // stated reason goes red.
                if sabotage("ABRAS_SABOTAGE_EASY_GUI_SKIP_ROW") {
                    for row in &mut state.rows {
                        if row.status == RowStatus::Pending {
                            row.status = RowStatus::Ok;
                            row.detail = "terminal marker".to_string();
                        }
                    }
                } else {
                    // The executor fills the rows it dispatches. Steps the
                    // plan completes itself — a skip-reason live-playback step
                    // and the terminal `Ready` marker — never reach it, so
                    // their rows are still Pending here. Map the plan's own
                    // outcomes onto those rows: a skipped step keeps its
                    // stated reason and gets the non-green `Skipped` status
                    // instead of a generic "terminal marker" that would hide
                    // why nothing played.
                    for (row, outcome) in state.rows.iter_mut().zip(outcomes) {
                        if row.status != RowStatus::Pending {
                            continue;
                        }
                        row.detail = outcome.detail.clone();
                        row.status = if outcome.detail.starts_with("skipped: ") {
                            RowStatus::Skipped
                        } else {
                            RowStatus::Ok
                        };
                    }
                }
                state.phase = RunPhase::Finished;
                state.finished = true;
                state.error = None;
            }
            Err(error) => {
                state.phase = RunPhase::Failed;
                state.finished = false;
                state.error = Some(error.to_string());
            }
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Create the work root for one build and return it.
///
/// The directory must be new to this run: `check_inputs`/`check_artifacts`
/// prove a step by the artifact's existence, so a root shared with an earlier
/// run would let its stale `hrtf/baked.sofa` or `profile/profile.json` answer
/// for a step that wrote nothing. `create_dir` is the atomic arbiter, so a
/// fast failure followed by a retry inside the same second gets its own root
/// instead of reusing the first one.
fn fresh_build_root(profile_dir: &Path, now: u64) -> std::io::Result<PathBuf> {
    let easy = profile_dir.join("easy");
    std::fs::create_dir_all(&easy)?;
    let stem = format!("build-{now}-{}", std::process::id());
    let mut attempt = 0u32;
    loop {
        let name = if attempt == 0 {
            stem.clone()
        } else {
            format!("{stem}-{attempt}")
        };
        let candidate = easy.join(name);
        // SABOTAGE (env-gated, test-only): restore the old `create_dir_all`
        // that reused an existing root, so the freshness test goes red.
        if sabotage("ABRAS_SABOTAGE_EASY_GUI_REUSE_BUILD_ROOT") {
            std::fs::create_dir_all(&candidate)?;
            return Ok(candidate);
        }
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

// ---------------------------------------------------------------------------
// The window and its pages.
// ---------------------------------------------------------------------------

/// The Easy Mode window. `open` is the only state the top-bar button touches;
/// the rest survives closing/reopening so a long build is never lost.
pub struct EasyUi {
    pub open: bool,
    pub wizard: Wizard,
    run: Arc<Mutex<EasyRunState>>,
    cancel: Arc<AtomicBool>,
    /// The host app's shared audition backend, supplied by
    /// [`EasyUi::with_audition`]. The live-playback step launches through this
    /// clone, so an Easy-Mode host is the one the status bar describes and the
    /// Playback window's stop control owns.
    audition_backend: DaemonAudition,
    applied: bool,
    /// Set when [`EasyUi::apply_finished`] replaced the session's asset paths
    /// (`room_json`, `head_mesh`, `sofa`). The host app takes it once per frame
    /// to re-sync its editable path buffers; otherwise the Engine page keeps
    /// showing paths the wizard just cleared.
    settings_applied: bool,
    /// True while the host app has a render (`Runner::is_running`) or a profile
    /// bake (`BakeState::running`) in flight. `App::windows` assigns this each
    /// frame before [`EasyUi::show`], next to the `pub open` visibility field.
    /// The wizard stays readable; its build action is disabled and refused
    /// while this is true, so a long render is never disturbed by a bake.
    pub running: bool,
    /// The work-dir control socket of an audition daemon that reported ready.
    /// The host app polls [`EasyUi::audition_socket`] to stream live playback
    /// through it; `None` until a run's live-playback step reports ready.
    audition: Option<PathBuf>,
    /// One-line feedback from the Stop control.
    audition_note: Option<String>,
    /// The live canceller document while an audition daemon is followed.
    /// Seeded from the session settings when a run applies, so the four knobs
    /// match the bundle that armed the daemon. Edits stay here and never
    /// re-trigger the wizard's Listening answer through `Settings::xtc`.
    live_xtc: Option<XtcSettings>,
    /// One-line result of the last live `set_xtc` from the Run page.
    live_xtc_note: Option<String>,
    /// The session XTC settings the wizard last adopted. A load that changes
    /// `Settings::xtc` (Load config, a profile sidecar) reopens the Listening
    /// answer; an in-wizard radio edit does not touch settings, so it sticks.
    adopted_xtc: XtcSettings,
}

impl Default for EasyUi {
    /// Tests and headless callers get a private backend; the shipped app uses
    /// [`EasyUi::with_audition`] with the window's shared instance.
    fn default() -> Self {
        Self::with_audition(DaemonAudition::new())
    }
}

impl EasyUi {
    /// The shipped constructor: share the host app's audition backend. The
    /// window must not build its own backend — a host it spawns would be
    /// invisible to the status bar and refused as `NotOwned` by the Playback
    /// window's `Stop audio host` control.
    #[must_use]
    pub fn with_audition(audition: DaemonAudition) -> Self {
        Self {
            open: false,
            wizard: Wizard::default(),
            run: Arc::new(Mutex::new(EasyRunState::default())),
            cancel: Arc::new(AtomicBool::new(false)),
            audition_backend: audition,
            applied: false,
            settings_applied: false,
            running: false,
            audition: None,
            audition_note: None,
            live_xtc: None,
            live_xtc_note: None,
            adopted_xtc: XtcSettings::default(),
        }
    }

    /// Draw the window and, when a run just finished, map the result into the
    /// session settings. Called once per frame from `App::windows`, which
    /// passes the control client the host is following so the Run page can
    /// stage a live `set_xtc` on the audition daemon.
    pub fn show(&mut self, ctx: &egui::Context, settings: &mut Settings, ipc: &ipc::Client) {
        self.drain(settings);
        if !self.open {
            return;
        }
        let mut open = self.open;
        egui::Window::new("Easy mode — guided profile")
            .open(&mut open)
            .default_size([880.0, 640.0])
            .resizable(true)
            .show(ctx, |ui| self.render(ctx, ui, settings, ipc));
        self.open = open;
    }

    fn drain(&mut self, settings: &mut Settings) {
        // A session load (Load config, a profile sidecar) changes `Settings::xtc`
        // without touching the wizard. Adopt it once per change, so a saved
        // DeskSpeakers profile reopens on the Listening answer; an in-wizard
        // radio edit does not write settings, so it is never clobbered.
        if settings.xtc != self.adopted_xtc {
            self.adopted_xtc = settings.xtc.clone();
            self.adopt_profile(settings);
        }
        let finished = self
            .run
            .lock()
            .map(|state| state.phase == RunPhase::Finished)
            .unwrap_or(false);
        if finished && !self.applied {
            self.apply_finished(settings);
        }
    }

    /// Reopen the wizard on the Listening answer the session's XTC settings
    /// imply. A plan that was already built is rebuilt so the Review page
    /// never shows the previous answer.
    pub fn adopt_profile(&mut self, settings: &Settings) {
        self.wizard.answers.listening = listening_for_xtc(&settings.xtc);
        if self.wizard.settings.is_some()
            && let Err(error) = self.wizard.rebuild_plan()
        {
            self.wizard.error = Some(error.to_string());
        }
    }

    fn apply_finished(&mut self, settings: &mut Settings) {
        let (work_root, audition_ready) = match self.run.lock() {
            Ok(state) if state.phase == RunPhase::Finished => {
                // SABOTAGE (env-gated, test-only): treat any green live-playback
                // row as a readiness claim, so the test asserting the typed
                // flag is the only signal goes red.
                let ready = if sabotage("ABRAS_SABOTAGE_EASY_GUI_ROW_READY") {
                    state
                        .rows
                        .iter()
                        .any(|row| row.kind == "live-playback" && row.status == RowStatus::Ok)
                } else {
                    state.audition_ready
                };
                (state.work_root.clone(), ready)
            }
            _ => return,
        };
        let work = WorkDir::new(work_root);
        // Only the live-playback step's typed readiness signal becomes an
        // audition socket; a dry run, a skipped step or the sabotage branch
        // leaves the host app on its own daemon.
        self.audition = if audition_ready {
            Some(work.daemon_socket())
        } else {
            None
        };
        let Some(plan) = self.wizard.settings.clone() else {
            return;
        };
        // One mapping function owns the whole bundle: the build executor's
        // profile and the session settings after the run cannot drift.
        *settings = profile_settings(settings, &plan, &work.baked_hrtf());
        // The Run page's live knobs start from the bundle that armed the
        // daemon; edits there stay local and never reopen the Listening page.
        self.live_xtc = audition_ready.then(|| settings.xtc.clone());
        self.live_xtc_note = None;
        if let Some(marker) = marker_path(settings) {
            if let Some(dir) = marker.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(marker, b"seen\n");
        }
        self.applied = true;
        self.settings_applied = true;
    }

    /// Whether a finished run replaced the session's asset paths since the
    /// last call. Taking clears the flag, so the host syncs once per apply.
    #[must_use]
    pub fn take_settings_applied(&mut self) -> bool {
        std::mem::take(&mut self.settings_applied)
    }

    /// The work-dir socket of an audition daemon that reported ready, for the
    /// host app to stream live playback through. `None` until a run opted in
    /// and the daemon itself reported ready; idempotent, so the host may poll
    /// it every frame.
    ///
    /// The host hook in `App::windows` follows this slot so the daemon controls
    /// target the audition daemon while it runs.
    #[must_use]
    pub fn audition_socket(&self) -> Option<PathBuf> {
        self.audition.clone()
    }

    /// Stop streaming through the audition daemon and drop the socket claim.
    ///
    /// The host is started detached by [`DaemonAudition`] (the same contract
    /// as the GUI's opt-in autostart), so this process owns no child handle to
    /// kill; `Ok(None)` is the honest answer. The daemon keeps running, and
    /// the host app returns to its own daemon on the next frame.
    pub fn stop_live_playback(&mut self) -> Result<Option<String>, StepError> {
        self.audition = None;
        self.live_xtc = None;
        self.live_xtc_note = None;
        self.audition_note = Some(
            "stopped streaming; the audition daemon is detached and keeps running".to_string(),
        );
        Ok(None)
    }

    /// Build the plan from the current answers, create the work directory and
    /// spawn the one worker thread. Errors are shown on the review page.
    pub fn start_run(&mut self, settings: &Settings, ctx: &egui::Context) -> Result<(), String> {
        if self.running {
            return Err(
                "a render or profile bake is running; wait for it to finish before building \
                 the profile"
                    .to_string(),
            );
        }
        let busy = self
            .run
            .lock()
            .map(|state| state.phase.busy())
            .unwrap_or(false);
        if busy {
            return Err("a build is already running".to_string());
        }
        // SABOTAGE (env-gated, test-only): stop the audition daemon before the
        // plan and work directory are validated — the old order — so a refused
        // start kills live playback and the preserved-audition test goes red.
        let stop_before_plan = sabotage("ABRAS_SABOTAGE_EASY_GUI_STOP_BEFORE_PLAN");
        if stop_before_plan {
            self.stop_live_playback()
                .map_err(|error| error.to_string())?;
            self.audition = None;
            self.audition_note = None;
        }
        // Carry the operator's `hptf.target_curve` into the questionnaire even
        // though the wizard's DTF gate forces the downstream bridge today: a
        // StandaloneBaked answer must be judged against the real target (or
        // refuse typed), never against a quietly missing one. A bundled
        // `hptf.target_selection` supplies its own target, so the file — which
        // may be stale or unreadable — must not gate the plan.
        self.wizard.answers.hptf_target = questionnaire_hptf_target(settings);
        self.wizard
            .rebuild_plan()
            .map_err(|error| error.to_string())?;
        let Some(plan) = self.wizard.settings.clone() else {
            return Err("the plan has not been built".to_string());
        };
        let steps = self.wizard.steps.clone();
        if steps.is_empty() {
            return Err("the plan has no steps".to_string());
        }
        if settings.profile_dir.as_os_str().is_empty() {
            return Err("set a profile directory first: Settings.profile_dir is empty".to_string());
        }
        let root = fresh_build_root(&settings.profile_dir, unix_now()).map_err(|error| {
            format!(
                "cannot create a build directory under {}: {error}",
                settings.profile_dir.join("easy").display()
            )
        })?;
        // A new build replaces the profile, so a daemon still streaming the
        // previous one is stopped once this start is known to be viable; a
        // failed stop is a typed error, never an orphaned process behind a
        // fresh build. Every refusal above leaves the current audition alone.
        if !stop_before_plan {
            self.stop_live_playback()
                .map_err(|error| error.to_string())?;
            self.audition = None;
            self.audition_note = None;
        }
        let work = WorkDir::new(root.clone());
        let profile = profile_settings(settings, &plan, &work.baked_hrtf());
        let hutubs = self.wizard.answers.hutubs_dir.clone();
        {
            let mut state = self
                .run
                .lock()
                .map_err(|_| "the run state is poisoned".to_string())?;
            *state = EasyRunState::for_steps(&steps, root);
            state.provenance = plan.provenance();
        }
        self.cancel.store(false, Ordering::SeqCst);
        self.applied = false;
        let state = Arc::clone(&self.run);
        let cancel = Arc::clone(&self.cancel);
        // A clone of the host app's backend: the host this run starts stays
        // the one the status bar and the Playback stop control own.
        let audition = self.audition_backend.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mut executor = GuiExecutor::new(
                work,
                profile,
                hutubs,
                Arc::clone(&state),
                Arc::clone(&cancel),
                Some(ctx.clone()),
                audition,
            );
            let mut progress = |_: usize, _: &PlanStep| {};
            let result = run_plan(&mut executor, &steps, &mut progress);
            finish_state(&state, &cancel, &result);
            ctx.request_repaint();
        });
        Ok(())
    }

    fn render(
        &mut self,
        ctx: &egui::Context,
        ui: &mut egui::Ui,
        settings: &mut Settings,
        ipc: &ipc::Client,
    ) {
        ui.horizontal(|ui| {
            ui.heading(self.wizard.page.label());
            ui.label(format!(
                "page {}/{}",
                self.wizard.page.index() + 1,
                Page::ALL.len()
            ));
        });
        ui.label(self.wizard.page.title());
        ui.separator();
        egui::ScrollArea::vertical()
            .max_height(450.0)
            .show(ui, |ui| self.render_page(ui, settings, ipc));
        ui.separator();
        self.render_nav(ctx, ui, settings);
    }

    fn render_page(&mut self, ui: &mut egui::Ui, settings: &mut Settings, ipc: &ipc::Client) {
        if let Some(error) = &self.wizard.error {
            ui.colored_label(egui::Color32::RED, error);
            ui.separator();
        }
        match self.wizard.page {
            Page::Welcome => self.page_welcome(ui),
            Page::Headphone => self.page_headphone(ui),
            Page::Content => self.page_content(ui),
            Page::Listening => self.page_listening(ui),
            Page::Scan => self.page_scan(ui),
            Page::Room => self.page_room(ui),
            Page::MeasuredIr => self.page_measured_ir(ui),
            Page::Platform => self.page_platform(ui),
            Page::Review => self.page_review(ui),
            Page::Run => self.page_run(ui, settings, ipc),
        }
    }

    fn page_welcome(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "Answer six questions. Easy mode then runs the real pipeline on one worker thread:",
        );
        ui.label("1. scan a head & ear capture, or select a measured HUTUBS head;");
        ui.label("2. bake the HRTF SOFA (downstream KB5000_7 bridge);");
        ui.label("3. synthesize a measured-head room BRIR;");
        ui.label("4. write an abras-profile/2 bundle with the same writer Bake uses;");
        ui.label("5. run abras-verify --require-all --json.");
        ui.add_space(8.0);
        ui.label(
            "The build can take minutes. You can close this window while it runs; progress is \
             kept and the work directory is never deleted on failure.",
        );
        ui.add_space(8.0);
        ui.label(
            "Verify checks this build and the reference harness. It does not inspect an \
             installed profile.",
        );
    }

    fn page_headphone(&mut self, ui: &mut egui::Ui) {
        ui.label("The coupling class selects the FEC prior and the DTF mode.");
        ui.add_space(4.0);
        for class in [
            HeadphoneClass::OpenBack,
            HeadphoneClass::ClosedBack,
            HeadphoneClass::Iem711,
        ] {
            ui.radio_value(&mut self.wizard.answers.headphone, class, class.label());
        }
        ui.add_space(6.0);
        ui.label(match self.wizard.answers.headphone {
            HeadphoneClass::OpenBack => {
                "Open-back: free-air reference, unity prior; the DTF is normalized into the HRIR."
            }
            HeadphoneClass::ClosedBack => {
                "Closed-back: sealed-cup loss restored with +1.5 dB at 7 kHz; KB5000_7 runs downstream."
            }
            HeadphoneClass::Iem711 => {
                "IEM: 7.2-9.2 kHz half-wave resonance notched -6 dB Q=6 against the 711 target."
            }
        });
    }

    fn page_content(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "Content and room size together select the renderer chain, room preset, Plus \
             profile, quality tier and upmix.",
        );
        ui.add_space(4.0);
        for content in [Content::Games, Content::Music, Content::Movies] {
            ui.radio_value(&mut self.wizard.answers.content, content, content.label());
        }
    }

    fn page_listening(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "Headphones keep the binaural render as the deliverable. Two desk speakers need a \
             transaural crosstalk canceller: without it each speaker reaches both ears and the \
             image collapses into the head.",
        );
        ui.add_space(4.0);
        for setup in ListeningSetup::ALL {
            ui.radio_value(&mut self.wizard.answers.listening, setup, setup.label());
        }
        ui.add_space(6.0);
        ui.label(match self.wizard.answers.listening {
            ListeningSetup::Headphones => {
                "Headphones: no canceller — the measured-head binaural render is the whole chain."
            }
            ListeningSetup::DeskSpeakers => {
                "Two desk speakers: adds the canceller with sane defaults — ±20° half-span, 0.9 m \
                 to each speaker, Tikhonov β 0.02, and a 120 Hz LR4 bass bypass so the bass stays \
                 full instead of being cancelled. Every value is editable later in the XTC panel."
            }
        });
    }

    fn page_scan(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "A scan personalizes the HRTF from a capture directory of DNG/JPEG/PNG frames. \
             Without one, the profile uses a measured HUTUBS head.",
        );
        ui.add_space(4.0);
        let mut scanned = self.wizard.scan_requested;
        let none = ui.radio_value(&mut scanned, false, "No scan — use a measured HUTUBS head");
        if none.clicked() {
            self.wizard.scan_requested = false;
            self.wizard.sync_scan();
        }
        let yes = ui.radio_value(
            &mut scanned,
            true,
            "I have a capture directory (DNG/JPEG/PNG frames)",
        );
        if yes.clicked() {
            self.wizard.scan_requested = true;
            self.wizard.sync_scan();
        }
        if self.wizard.scan_requested {
            ui.horizontal(|ui| {
                ui.label("Capture directory:");
                if ui
                    .text_edit_singleline(&mut self.wizard.capture_text)
                    .changed()
                {
                    self.wizard.sync_scan();
                }
            });
            ui.label("The directory is validated when you press Next.");
        }
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("HUTUBS corpus directory:");
            if ui
                .text_edit_singleline(&mut self.wizard.hutubs_text)
                .changed()
            {
                self.wizard.sync_scan();
            }
        });
        ui.label(format!(
            "Empty resolves ABRAS_HUTUBS_SUBSET_DIR, then ~/{}. A missing fixture is refused, \
             never substituted.",
            easy_mode::HUTUBS_CACHE_SUBDIR
        ));
    }

    fn page_room(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "Room size feeds the chain choice; a measured IR can refine it on the review page.",
        );
        ui.add_space(4.0);
        for room in [RoomClass::Small, RoomClass::Medium, RoomClass::Large] {
            ui.radio_value(&mut self.wizard.answers.room, room, room.label());
        }
    }

    fn page_measured_ir(&mut self, ui: &mut egui::Ui) {
        ui.label(
            "Optional. A measured room IR drives the room estimate and best-measurement picker; \
             it cannot be combined with a scan.",
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("WAV:");
            ui.text_edit_singleline(&mut self.wizard.measured_text);
            if ui.button("Load").clicked() {
                let path = PathBuf::from(self.wizard.measured_text.trim());
                if let Err(error) = self.wizard.load_measured_ir(&path) {
                    self.wizard.error = Some(error.to_string());
                }
            }
            if ui.button("Clear").clicked() {
                self.wizard.clear_measured_ir();
            }
        });
        if let Some(status) = &self.wizard.measured_loaded {
            ui.label(format!("Loaded: {status}"));
        }
        if self.wizard.answers.measured_ir.is_some() {
            ui.label("The review page will show the estimate and the winning candidate.");
        }
    }

    fn page_platform(&mut self, ui: &mut egui::Ui) {
        for platform in [
            Platform::LinuxPipewire,
            Platform::WindowsWasapi,
            Platform::Offline,
        ] {
            ui.radio_value(
                &mut self.wizard.answers.platform,
                platform,
                platform.label(),
            );
        }
        ui.add_space(6.0);
        ui.label(
            "Linux PipeWire activation is startup-only: abras-pipewire --bundle reads the bundle \
             when the daemon starts, so restart it after the build.",
        );
        if self.wizard.answers.platform == Platform::LinuxPipewire {
            ui.add_space(8.0);
            ui.checkbox(
                &mut self.wizard.answers.live_playback,
                "Start an audition daemon after the build (live playback)",
            );
            ui.label(
                "Off by default: the plan prints the daemon command and starts nothing. When on, \
                 the build starts a detached abras-pipewire on this work directory's socket with \
                 the bundle it just wrote, and the Playback window streams through it only after \
                 the audition backend's PCM probe proves the host is serving. Your installed \
                 daemon is not restarted.",
            );
        }
    }

    fn page_review(&mut self, ui: &mut egui::Ui) {
        let Some(plan) = self.wizard.settings.clone() else {
            ui.colored_label(
                egui::Color32::RED,
                "No plan yet: go back and finish the Scan page.",
            );
            return;
        };
        ui.heading("What was chosen, and why");
        egui::Grid::new("easy-provenance")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                for (field, why) in plan.provenance() {
                    ui.label(field);
                    ui.label(why);
                    ui.end_row();
                }
            });
        ui.add_space(6.0);
        ui.label(format!("DTF: {}", plan.dtf_mode.why()));
        ui.add_space(6.0);
        // The provenance row above states the choice; this line names the
        // canceller's own four values, so the speaker decision is reviewable
        // without decoding the compact row.
        ui.heading("Speaker / XTC");
        ui.label(xtc_review_line(&plan));
        ui.add_space(6.0);
        ui.heading("Plan steps");
        egui::Grid::new("easy-steps")
            .num_columns(3)
            .striped(true)
            .show(ui, |ui| {
                ui.label("#");
                ui.label("step");
                ui.label("entry point / parameters");
                ui.end_row();
                for (index, step) in self.wizard.steps.iter().enumerate() {
                    ui.label(format!("{}", index + 1));
                    ui.label(step.kind());
                    let params = step
                        .parameters()
                        .into_iter()
                        .map(|(key, value)| format!("{key}={value}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    ui.label(format!("{} — {params}", step.entry_point()));
                    ui.end_row();
                }
            });
        ui.add_space(6.0);
        ui.heading("Room preset override");
        let mut current = plan.room_preset.value;
        let mut picked = None;
        ui.horizontal(|ui| {
            for preset in [
                RoomPreset::Anechoic,
                RoomPreset::ControlRoom,
                RoomPreset::TheaterStage,
            ] {
                if ui
                    .radio_value(&mut current, preset, preset.label())
                    .clicked()
                {
                    picked = Some(preset);
                }
            }
        });
        if let Some(preset) = picked
            && let Err(error) = self.wizard.override_room_preset(
                preset,
                format!("you chose {} on the review page", preset.label()),
            )
        {
            self.wizard.error = Some(error.to_string());
        }
        ui.add_space(6.0);
        ui.label(
            "Install writes an abras-profile/2 bundle; abras-pipewire --bundle is startup-only. \
             Verify runs abras-verify --require-all --json and checks the build and harness, not \
             an installed profile.",
        );
    }

    fn page_run(&mut self, ui: &mut egui::Ui, settings: &mut Settings, ipc: &ipc::Client) {
        let (phase, rows, error, work_root, provenance) = match self.run.lock() {
            Ok(state) => (
                state.phase,
                state.rows.clone(),
                state.error.clone(),
                state.work_root.clone(),
                state.provenance.clone(),
            ),
            Err(_) => {
                ui.colored_label(egui::Color32::RED, "The run state is poisoned.");
                return;
            }
        };
        ui.horizontal(|ui| {
            ui.heading(format!("Run: {}", phase.label()));
            if !work_root.as_os_str().is_empty() {
                ui.label(work_root.display().to_string());
            }
        });
        if let Some(error) = &error {
            ui.colored_label(egui::Color32::RED, error);
        }
        for row in &rows {
            let color = match row.status {
                RowStatus::Ok => egui::Color32::GREEN,
                RowStatus::Skipped => egui::Color32::LIGHT_GRAY,
                RowStatus::Failed => egui::Color32::RED,
                RowStatus::Cancelled => egui::Color32::YELLOW,
                RowStatus::Running => egui::Color32::from_rgb(120, 180, 255),
                RowStatus::Pending => egui::Color32::GRAY,
            };
            ui.horizontal(|ui| {
                ui.colored_label(color, format!("{:<10}", row.status.label()));
                ui.label(row.kind);
                if !row.detail.is_empty() {
                    ui.label(&row.detail);
                }
            });
            if let Some(error) = &row.error {
                ui.colored_label(egui::Color32::RED, format!("    {error}"));
            }
            for artifact in &row.artifacts {
                ui.label(format!(
                    "    {} -> {}",
                    artifact.kind(),
                    artifact.path().display()
                ));
            }
        }
        if !provenance.is_empty() {
            ui.collapsing("Choices logged before the run", |ui| {
                for (field, why) in &provenance {
                    ui.label(format!("{field}: {why}"));
                }
            });
        }
        if let Some(socket) = self.audition.clone() {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(format!(
                    "Audition daemon ready on {} — the Playback window streams through it.",
                    socket.display()
                ));
                if ui.button("Stop streaming").clicked()
                    && let Err(error) = self.stop_live_playback()
                {
                    self.wizard.error = Some(error.to_string());
                }
            });
            if let Some(mut live) = self.live_xtc.clone() {
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Live canceller").strong());
                if !live.is_active() {
                    ui.label(
                        egui::RichText::new(
                            "This run built with the canceller off; the daemon only accepts a \
                             live document when it was armed at startup.",
                        )
                        .weak(),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(
                            "Stages the four knobs on the running daemon for its next render \
                             block; a refusal names its typed code below.",
                        )
                        .weak(),
                    );
                    egui::Grid::new("easy_live_xtc")
                        .num_columns(2)
                        .spacing([12.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Half-span");
                            ui.add(
                                egui::Slider::new(&mut live.span_deg, 1.0..=60.0)
                                    .suffix("°")
                                    .fixed_decimals(1),
                            );
                            ui.end_row();
                            ui.label("Distance");
                            ui.add(
                                egui::Slider::new(&mut live.dist_m, 0.2..=4.0)
                                    .suffix(" m")
                                    .fixed_decimals(2),
                            );
                            ui.end_row();
                            ui.label("Regularization");
                            ui.add(
                                egui::Slider::new(&mut live.reg_beta, 0.0..=0.5).fixed_decimals(3),
                            );
                            ui.end_row();
                            ui.label("Bass bypass");
                            ui.horizontal(|ui| {
                                ui.checkbox(&mut live.bass_bypass, "LR4");
                                ui.add_enabled(
                                    live.bass_bypass,
                                    egui::Slider::new(&mut live.bass_hz, 20.0..=300.0)
                                        .suffix(" Hz"),
                                );
                            });
                            ui.end_row();
                        });
                    let connected = ipc.is_connected();
                    let mut clicked = false;
                    ui.add_enabled_ui(connected, |ui| {
                        clicked = ui.button("Apply canceller to the live daemon").clicked();
                    });
                    if clicked {
                        self.live_xtc_note =
                            Some(ipc::stage_live_xtc(ipc, &crate::xtc_ui::live_spec(&live)));
                    }
                    if !connected {
                        ui.label(
                            egui::RichText::new("No control connection to the daemon yet.").weak(),
                        );
                    }
                    if let Some(note) = &self.live_xtc_note {
                        ui.label(note);
                    }
                }
                if let Some(line) = ipc.xtc_refusal_line() {
                    ui.colored_label(ui.visuals().error_fg_color, line);
                }
                self.live_xtc = Some(live);
            }
        }
        if let Some(note) = &self.audition_note {
            ui.label(note);
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if phase.busy() && ui.button("Cancel").clicked() {
                self.cancel.store(true, Ordering::SeqCst);
                if let Ok(mut state) = self.run.lock()
                    && state.phase == RunPhase::Running
                {
                    state.phase = RunPhase::Cancelling;
                }
            }
            if phase == RunPhase::Finished && ui.button("Finish").clicked() {
                self.apply_finished(settings);
                self.open = false;
            }
            if !phase.busy()
                && !work_root.as_os_str().is_empty()
                && ui.button("Open work dir").clicked()
            {
                open_in_file_manager(&work_root);
            }
            if !phase.busy() && phase != RunPhase::Idle && ui.button("Back to review").clicked() {
                self.wizard.page = Page::Review;
            }
        });
    }

    fn render_nav(&mut self, ctx: &egui::Context, ui: &mut egui::Ui, settings: &mut Settings) {
        let page = self.wizard.page;
        ui.horizontal(|ui| {
            if page != Page::Welcome && page != Page::Run && ui.button("Back").clicked() {
                self.wizard.back();
            }
            match page {
                Page::Review => {
                    let enabled = self.wizard.ready_to_build() && !self.running;
                    if ui
                        .add_enabled(enabled, egui::Button::new("Build profile"))
                        .clicked()
                        && let Err(error) = self.start_run(settings, ctx)
                    {
                        self.wizard.error = Some(error);
                    }
                    if self.running {
                        ui.label(
                            "a render or bake is running — the profile build is disabled until \
                             it finishes",
                        );
                    }
                }
                Page::Run => {}
                _ => {
                    let label = if page == Page::Welcome {
                        "Get started"
                    } else {
                        "Next"
                    };
                    if ui.button(label).clicked() {
                        let _ = self.wizard.advance();
                    }
                }
            }
        });
    }
}

#[cfg(target_os = "linux")]
fn open_in_file_manager(path: &Path) {
    let _ = std::process::Command::new("xdg-open").arg(path).spawn();
}

#[cfg(target_os = "windows")]
fn open_in_file_manager(path: &Path) {
    let _ = std::process::Command::new("explorer").arg(path).spawn();
}

#[cfg(target_os = "macos")]
fn open_in_file_manager(path: &Path) {
    let _ = std::process::Command::new("open").arg(path).spawn();
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn open_in_file_manager(_path: &Path) {}

#[cfg(test)]
mod tests {
    // Test fixtures build `Default` then set fields, and the fake backend's
    // call log is a deliberately explicit tuple type.
    #![allow(clippy::field_reassign_with_default, clippy::type_complexity)]

    use super::*;
    use crate::audition::{AuditionRefusal, HostLauncher, HostLease};
    use abras_core::easy_mode::RendererChain;
    use std::collections::VecDeque;
    use std::io::{Read, Write};

    /// Sabotage legs accept only an explicit affirmative (`1` or `true`); a
    /// gate matrix exporting `0`/`false`/empty must not perturb a green run.
    #[test]
    fn easy_gui_sabotage_requires_an_explicit_affirmative() {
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

    // -- fixtures ---------------------------------------------------------

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("abras-easy-gui-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn fixture_root(tag: &str) -> PathBuf {
        let dir = temp_dir(tag);
        for subject in ["pp52", "pp61"] {
            std::fs::write(
                dir.join(format!("{subject}{}", easy_mode::HUTUBS_FIXTURE_SUFFIX)),
                b"",
            )
            .expect("write fixture file");
        }
        // The downstream KB5000_7 recipe's published baseline is not
        // embedded, so a plan that runs the bridge carries this operator copy.
        std::fs::write(dir.join("kb5000_7.csv"), b"20,0.0\n1000,-1.0\n20000,-3.0\n")
            .expect("write target-curve fixture");
        dir
    }

    fn capture_dir(tag: &str) -> PathBuf {
        let dir = temp_dir(tag);
        std::fs::write(
            dir.join("frame0.dng"),
            b"not a real DNG; only the path is checked",
        )
        .expect("write capture frame");
        dir
    }

    fn settings_for(tag: &str) -> Settings {
        let mut settings = Settings::default();
        settings.profile_dir = temp_dir(&format!("{tag}-profiles"));
        settings.rate = 48_000;
        settings
    }

    fn work_for(tag: &str) -> WorkDir {
        WorkDir::new(temp_dir(&format!("{tag}-work")))
    }

    /// A reviewed wizard with no scan and a preflighted HUTUBS fixture.
    fn reviewed(tag: &str) -> Wizard {
        let mut wizard = Wizard::default();
        wizard.answers.headphone = HeadphoneClass::ClosedBack;
        wizard.answers.content = Content::Music;
        wizard.answers.room = RoomClass::Medium;
        wizard.answers.platform = Platform::Offline;
        let hutubs = fixture_root(&format!("{tag}-hutubs"));
        wizard.hutubs_text = hutubs.display().to_string();
        wizard.answers.hptf_target = Some(hutubs.join("kb5000_7.csv"));
        wizard.answers.hutubs_dir = Some(hutubs);
        wizard.rebuild_plan().expect("fixture plan builds");
        wizard.page = Page::Review;
        wizard
    }

    /// A reviewed wizard with a scan capture (so the first step spawns a tool).
    fn scanned(tag: &str) -> Wizard {
        let mut wizard = Wizard::default();
        wizard.answers.headphone = HeadphoneClass::ClosedBack;
        wizard.answers.content = Content::Movies;
        wizard.answers.room = RoomClass::Medium;
        wizard.answers.platform = Platform::Offline;
        wizard.answers.scan = ScanAvailability::Scanned(capture_dir(&format!("{tag}-capture")));
        wizard.scan_requested = true;
        let hutubs = fixture_root(&format!("{tag}-hutubs"));
        wizard.hutubs_text = hutubs.display().to_string();
        wizard.answers.hptf_target = Some(hutubs.join("kb5000_7.csv"));
        wizard.answers.hutubs_dir = Some(hutubs);
        wizard.rebuild_plan().expect("scan plan builds");
        wizard.page = Page::Review;
        wizard
    }

    // -- fakes ------------------------------------------------------------

    #[derive(Clone)]
    struct FakeRunner {
        calls: Arc<Mutex<Vec<ToolSpec>>>,
        results: VecDeque<Result<ToolOutput, StepError>>,
        create_outputs: bool,
        /// Set to simulate the operator cancelling while a tool is running.
        cancel_on_call: Option<Arc<AtomicBool>>,
    }

    impl FakeRunner {
        fn new(create_outputs: bool) -> Self {
            Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                results: VecDeque::new(),
                create_outputs,
                cancel_on_call: None,
            }
        }

        fn calls(&self) -> Arc<Mutex<Vec<ToolSpec>>> {
            Arc::clone(&self.calls)
        }
    }

    impl ToolRunner for FakeRunner {
        fn run(&mut self, spec: &ToolSpec, _cancel: &AtomicBool) -> Result<ToolOutput, StepError> {
            self.calls.lock().expect("tool log").push(spec.clone());
            if let Some(flag) = &self.cancel_on_call {
                flag.store(true, Ordering::SeqCst);
                return Err(StepError::new(CANCELLED_MESSAGE));
            }
            if self.create_outputs {
                if let Some(path) = &spec.stdout_path {
                    write_file(path, b"{}");
                }
                let argv = spec.argv();
                if let Some(position) = argv.iter().position(|arg| arg == "--out")
                    && let Some(value) = argv.get(position + 1)
                {
                    write_file(Path::new(value), b"fake artifact");
                }
                // The in-process downstream bridge reads this artifact, so a
                // fake bake must leave a readable SOFA set, not a marker.
                if let Some(position) = argv.iter().position(|arg| arg == "--sofa-out")
                    && let Some(value) = argv.get(position + 1)
                {
                    write_sofa_fixture(Path::new(value), 2);
                }
            }
            match self.results.pop_front() {
                Some(result) => result,
                None => Ok(ToolOutput {
                    code: Some(0),
                    stderr_tail: String::new(),
                }),
            }
        }
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create artifact parent");
        }
        std::fs::write(path, bytes).expect("write artifact");
    }

    #[derive(Clone, Default)]
    struct FakeBackend {
        bake_calls: Arc<Mutex<Vec<(PathBuf, PathBuf, DtfMode, FecPrior, Option<PathBuf>)>>>,
        room_calls: Arc<
            Mutex<
                Vec<(
                    PathBuf,
                    PathBuf,
                    RoomPreset,
                    abras_core::easy_mode::RendererChain,
                    PlusProfile,
                    RoomQuality,
                    u32,
                )>,
            >,
        >,
        create: bool,
    }

    impl FakeBackend {
        fn new(create: bool) -> Self {
            Self {
                create,
                ..Self::default()
            }
        }
    }

    impl InProcessBackend for FakeBackend {
        fn bake_fixture(
            &mut self,
            source: &Path,
            out: &Path,
            dtf_mode: DtfMode,
            fec_prior: &FecPrior,
            hptf_target: Option<&Path>,
        ) -> Result<String, StepError> {
            self.bake_calls.lock().expect("bake log").push((
                source.to_path_buf(),
                out.to_path_buf(),
                dtf_mode,
                *fec_prior,
                hptf_target.map(Path::to_path_buf),
            ));
            if self.create {
                // The downstream bridge runs in-process on this artifact, so
                // the fake bake must leave a readable SOFA set, not a marker.
                write_sofa_fixture(out, 2);
            }
            Ok("fake fixture bake".to_string())
        }

        fn synthesize_room(
            &mut self,
            baked: &Path,
            out: &Path,
            preset: RoomPreset,
            chain: abras_core::easy_mode::RendererChain,
            plus_profile: PlusProfile,
            quality: RoomQuality,
            sample_rate: u32,
        ) -> Result<String, StepError> {
            self.room_calls.lock().expect("room log").push((
                baked.to_path_buf(),
                out.to_path_buf(),
                preset,
                chain,
                plus_profile,
                quality,
                sample_rate,
            ));
            if self.create {
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent).expect("create room artifact dir");
                }
                wav::write_f32_fact(out, sample_rate, 2, &[0.0f32; 128])
                    .map_err(|e| StepError::new(e.to_string()))?;
            }
            Ok("fake room synthesis".to_string())
        }
    }

    /// One recorded host start: control socket, bundle, startup-only flags.
    type HostCall = (PathBuf, Option<PathBuf>);

    /// Records every host start; no test spawns `abras-pipewire`. With `bind`
    /// set, the launch binds the PCM sibling socket so the backend's readiness
    /// probe (a completed connect) succeeds, exactly as a started daemon's
    /// would; the fake keeps the listener alive for the run.
    #[derive(Clone, Default)]
    struct FakeHost {
        calls: Arc<Mutex<Vec<HostCall>>>,
        /// `Some` makes the launch refuse with that typed error.
        refusal: Arc<Mutex<Option<AuditionRefusal>>>,
        /// Whether the launch binds and serves the PCM plane.
        bind: bool,
        /// The fake PCM server, kept alive for the host's lifetime; its `Drop`
        /// stops the accept thread and joins it.
        pcm: Arc<Mutex<Option<FakePcmServer>>>,
        /// Flips this token when the launch is entered, proving dispatch gives
        /// the operator's cancel token a chance to stop the run.
        cancel_on_launch: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    }

    /// A stand-in for the daemon's PCM server: accepts a connection, reads the
    /// `pcm_open` line, answers the acceptance reply at the requested rate and
    /// closes. The Easy live-playback step's readiness proof is exactly one
    /// completed handshake, so this is all the fake has to serve.
    struct FakePcmServer {
        stop: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl FakePcmServer {
        fn start(listener: std::os::unix::net::UnixListener) -> Self {
            listener
                .set_nonblocking(true)
                .expect("nonblocking fake PCM accept");
            let stop = Arc::new(AtomicBool::new(false));
            let stopping = Arc::clone(&stop);
            let thread = std::thread::spawn(move || {
                while !stopping.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ =
                                stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                            let mut line = Vec::new();
                            let mut byte = [0u8; 1];
                            while let Ok(1) = stream.read(&mut byte) {
                                if byte[0] == b'\n' || line.len() > 64 * 1024 {
                                    break;
                                }
                                line.push(byte[0]);
                            }
                            let request: serde_json::Value =
                                serde_json::from_slice(&line).unwrap_or(serde_json::Value::Null);
                            let rate = request
                                .get("rate")
                                .and_then(serde_json::Value::as_u64)
                                .unwrap_or(48_000);
                            let reply = format!(
                                "{{\"v\":1,\"ok\":true,\"pcm\":{{\"rate\":{rate},\"channels\":2,\
                                 \"format\":\"f32le\",\"max_payload_bytes\":65536,\
                                 \"queue_frames\":8192}}}}\n"
                            );
                            let _ = stream.write_all(reply.as_bytes());
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                stop,
                thread: Some(thread),
            }
        }
    }

    impl Drop for FakePcmServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    impl FakeHost {
        fn calls(&self) -> Arc<Mutex<Vec<HostCall>>> {
            Arc::clone(&self.calls)
        }

        /// A host that binds and serves the PCM plane when launched: the
        /// live-playback step's readiness wait sees a completed handshake.
        fn binding() -> Self {
            Self {
                bind: true,
                ..Self::default()
            }
        }

        /// A host whose launch refuses with `refusal`.
        fn refusing(refusal: AuditionRefusal) -> Self {
            Self {
                refusal: Arc::new(Mutex::new(Some(refusal))),
                ..Self::default()
            }
        }
    }

    impl HostLauncher for FakeHost {
        fn launch(
            &self,
            control: &Path,
            bundle: Option<&Path>,
        ) -> Result<HostLease, AuditionRefusal> {
            self.calls
                .lock()
                .expect("host log")
                .push((control.to_path_buf(), bundle.map(Path::to_path_buf)));
            if let Some(flag) = self.cancel_on_launch.lock().expect("host cancel").as_ref() {
                flag.store(true, Ordering::SeqCst);
            }
            if let Some(refusal) = self.refusal.lock().expect("host refusal").clone() {
                return Err(refusal);
            }
            if self.bind {
                let pcm = crate::playback::pcm_socket_path(control);
                if let Some(parent) = pcm.parent() {
                    std::fs::create_dir_all(parent).expect("create the PCM parent");
                }
                let listener =
                    std::os::unix::net::UnixListener::bind(&pcm).expect("bind the fake PCM plane");
                *self.pcm.lock().expect("pcm slot") = Some(FakePcmServer::start(listener));
            }
            // The fake owns nothing to stop; the unit lease keeps the test
            // free of a real child while satisfying the launcher contract.
            Ok(HostLease::Unit)
        }

        fn stop(&self, _control: &Path, _lease: &HostLease) -> Result<(), AuditionRefusal> {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn executor_for(
        work: &WorkDir,
        settings: &Settings,
        plan: &EasySettings,
        hutubs: Option<PathBuf>,
        state: Arc<Mutex<EasyRunState>>,
        cancel: Arc<AtomicBool>,
        runner: FakeRunner,
        backend: FakeBackend,
    ) -> GuiExecutor {
        executor_for_host(
            work,
            settings,
            plan,
            hutubs,
            state,
            cancel,
            runner,
            backend,
            FakeHost::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn executor_for_host(
        work: &WorkDir,
        settings: &Settings,
        plan: &EasySettings,
        hutubs: Option<PathBuf>,
        state: Arc<Mutex<EasyRunState>>,
        cancel: Arc<AtomicBool>,
        runner: FakeRunner,
        backend: FakeBackend,
        host: FakeHost,
    ) -> GuiExecutor {
        let profile = profile_settings(settings, plan, &work.baked_hrtf());
        GuiExecutor::with_parts(
            work.clone(),
            ToolPaths {
                scan: PathBuf::from("abras-scan"),
                render: PathBuf::from("abras"),
                verify: PathBuf::from("abras-verify"),
            },
            profile,
            hutubs,
            state,
            cancel,
            Box::new(runner),
            Box::new(backend),
            DaemonAudition::with_launcher(Arc::new(host)),
        )
    }

    /// A reviewed wizard on Linux PipeWire, optionally opted into live
    /// playback. `bin` pins the daemon path so the plan is machine-independent:
    /// the test executable for a resolved daemon, a missing path for a skip.
    fn live_reviewed(tag: &str, opt_in: bool, bin: Option<PathBuf>) -> Wizard {
        let mut wizard = reviewed(tag);
        wizard.answers.platform = Platform::LinuxPipewire;
        wizard.answers.live_playback = opt_in;
        wizard.answers.pipewire_bin =
            Some(bin.unwrap_or_else(|| std::env::current_exe().expect("test executable path")));
        wizard.rebuild_plan().expect("linux pipewire plan builds");
        wizard
    }

    fn live_step(steps: &[PlanStep]) -> usize {
        steps
            .iter()
            .position(|step| step.kind() == "live-playback")
            .expect("a Linux plan carries a live-playback step")
    }

    fn drive(
        executor: &mut GuiExecutor,
        steps: &[PlanStep],
        state: &Arc<Mutex<EasyRunState>>,
        cancel: &AtomicBool,
    ) -> Result<Vec<StepOutcome>, PlanRunError> {
        let mut progress = |_: usize, _: &PlanStep| {};
        let result = run_plan(executor, steps, &mut progress);
        finish_state(state, cancel, &result);
        result
    }

    fn argv(spec: &ToolSpec) -> Vec<String> {
        let mut argv = vec![spec.program.display().to_string()];
        argv.extend(
            spec.args
                .iter()
                .map(|arg| arg.to_string_lossy().into_owned()),
        );
        argv
    }

    // -- pure state machine ----------------------------------------------

    #[test]
    fn pages_build_the_questionnaire_field_by_field() {
        let capture = capture_dir("pages-capture");
        let hutubs = fixture_root("pages-hutubs");
        let mut wizard = Wizard::default();
        assert_eq!(wizard.page, Page::Welcome);
        wizard.advance().expect("welcome -> headphone");
        wizard.answers.headphone = HeadphoneClass::Iem711;
        wizard.advance().expect("headphone -> content");
        wizard.answers.content = Content::Movies;
        wizard.advance().expect("content -> listening");
        wizard.answers.listening = ListeningSetup::DeskSpeakers;
        wizard.advance().expect("listening -> scan");
        wizard.capture_text = capture.display().to_string();
        wizard.hutubs_text = hutubs.display().to_string();
        wizard.advance().expect("scan -> room");
        wizard.answers.room = RoomClass::Large;
        wizard.advance().expect("room -> measured ir");
        wizard.advance().expect("measured ir -> platform");
        wizard.answers.platform = Platform::Offline;
        wizard.advance().expect("platform -> review");

        assert_eq!(wizard.page, Page::Review);
        assert_eq!(wizard.answers.headphone, HeadphoneClass::Iem711);
        assert_eq!(wizard.answers.content, Content::Movies);
        assert_eq!(wizard.answers.listening, ListeningSetup::DeskSpeakers);
        assert_eq!(wizard.answers.room, RoomClass::Large);
        assert_eq!(wizard.answers.platform, Platform::Offline);
        assert_eq!(wizard.answers.scan, ScanAvailability::Scanned(capture));
        assert_eq!(wizard.answers.hutubs_dir, Some(hutubs));
        assert!(wizard.ready_to_build());

        let effective = wizard.settings.clone().expect("plan");
        assert_eq!(
            wizard.steps,
            plan_steps(&wizard.answers, &effective).expect("same plan")
        );
    }

    #[test]
    fn the_scan_page_refuses_a_missing_capture_dir() {
        let missing = std::env::temp_dir().join(format!(
            "abras-easy-gui-missing-{}-{}",
            std::process::id(),
            "capture"
        ));
        let _ = std::fs::remove_dir_all(&missing);
        let mut wizard = Wizard::default();
        wizard.page = Page::Scan;
        wizard.capture_text = missing.display().to_string();
        let error = wizard
            .advance()
            .expect_err("missing capture must be refused");
        assert!(matches!(error, EasyModeError::MissingScanDir { .. }));
        assert_eq!(wizard.page, Page::Scan);
        assert!(
            wizard
                .error
                .as_deref()
                .unwrap_or_default()
                .contains(&missing.display().to_string())
        );
    }

    #[test]
    fn a_requested_scan_with_an_empty_path_is_refused() {
        let mut wizard = Wizard::default();
        wizard.page = Page::Scan;
        wizard.scan_requested = true;
        wizard.capture_text.clear();
        let error = wizard
            .advance()
            .expect_err("a requested scan with no path must be refused");
        assert!(matches!(error, EasyModeError::MissingScanDir { .. }));
        assert_eq!(wizard.page, Page::Scan);
    }

    #[test]
    fn back_preserves_answers_and_room_override() {
        let mut wizard = reviewed("back");
        let answers = wizard.answers.clone();
        let auto_why = wizard
            .settings
            .as_ref()
            .expect("plan")
            .room_preset
            .auto_why
            .clone();
        wizard
            .override_room_preset(
                RoomPreset::TheaterStage,
                "you chose Theater Stage on the review page",
            )
            .expect("override rebuilds");
        wizard.back();
        assert_eq!(wizard.page, Page::Platform);
        assert_eq!(wizard.answers, answers);
        wizard.advance().expect("platform -> review again");
        let plan = wizard.settings.as_ref().expect("plan");
        assert_eq!(plan.room_preset.value, RoomPreset::TheaterStage);
        assert_eq!(plan.room_preset.auto_why, auto_why);
        assert_eq!(
            plan.room_preset.override_why.as_deref(),
            Some("you chose Theater Stage on the review page")
        );
    }

    #[test]
    fn review_rows_are_exactly_the_plan_steps() {
        let wizard = reviewed("rows");
        let plan = wizard.settings.clone().expect("plan");
        let expected = plan_steps(&wizard.answers, &plan).expect("plan steps");
        assert_eq!(wizard.steps, expected);
        assert!(
            !wizard
                .steps
                .iter()
                .any(|step| matches!(step, PlanStep::Scan { .. }))
        );
    }

    #[test]
    fn the_dtf_gate_never_offers_standalone_baked() {
        let mut wizard = Wizard::default();
        wizard.answers.headphone = HeadphoneClass::OpenBack;
        wizard.answers.hutubs_dir = Some(fixture_root("dtf-hutubs"));
        wizard.rebuild_plan().expect("plan");
        let plan = wizard.settings.as_ref().expect("plan");
        assert_eq!(plan.dtf_mode.value, DtfMode::DownstreamKb5000);
        // The core owns the gate now: it never auto-selects the standalone
        // bake and its why names the missing target curve. The wizard does not
        // need a second override to say the same thing.
        assert_eq!(plan.dtf_mode.override_why, None);
        assert!(
            plan.dtf_mode.why().contains("target curve"),
            "the why must explain the gate: {}",
            plan.dtf_mode.why()
        );
    }

    #[test]
    fn room_choice_mapping_covers_the_three_presets() {
        assert_eq!(room_choice_for(RoomPreset::Anechoic), RoomChoice::Anechoic);
        assert_eq!(
            room_choice_for(RoomPreset::ControlRoom),
            RoomChoice::Shoebox(ShoeboxPreset::ControlRoom)
        );
        assert_eq!(
            room_choice_for(RoomPreset::TheaterStage),
            RoomChoice::Shoebox(ShoeboxPreset::TheaterStage)
        );
    }

    #[test]
    fn profile_settings_map_the_whole_sound_quality_bundle() {
        let wizard = reviewed("profile-map");
        let plan = wizard.settings.clone().expect("plan");
        let settings = settings_for("profile-map");
        let baked = Path::new("/tmp/easy/baked.sofa");
        let next = profile_settings(&settings, &plan, baked);
        assert_eq!(next.engine, EngineMode::ThreeD);
        assert_eq!(next.room, room_choice_for(plan.room_preset.value));
        assert!(next.use_sofa);
        assert_eq!(next.sofa, baked);
        assert!(!next.use_head_mesh);
        assert!(!next.use_room_json);
        // The quality bundle is written, not left to PlusCfg/UpmixCfg
        // defaults: a music answer is Studio/FDTD->Production, with the bed
        // upmix on because the planned room needs it on a 2.0 source.
        assert_eq!(next.plus.profile, plan.plus_profile.value);
        assert_eq!(next.plus.profile, PlusProfile::Studio);
        assert_eq!(next.plus.room_preset, plan.room_preset.value);
        assert_eq!(next.plus.room_quality, RoomQuality::Production);
        assert_eq!(next.plus.sofa.as_deref(), Some(baked));
        assert_eq!(next.upmix.enable, plan.upmix_enable.value);
        assert!(next.upmix.enable);
        assert_eq!(next.upmix.mode, plan.upmix_mode.value);
        assert_eq!(next.upmix.layout, plan.upmix_layout.value);
        assert!(next.plus.validate().is_ok(), "{:?}", next.plus.validate());
        assert!(next.upmix.validate().is_ok(), "{:?}", next.upmix.validate());
        // Headphones plan no canceller, and the mapped session says so rather
        // than inheriting whatever the XTC panel last held.
        assert_eq!(next.xtc, XtcSettings::default());
    }

    /// The speaker answer maps into the session: the binaural canceller on,
    /// the plan's geometry, the measured head this run bakes, and the OSD
    /// design preview on. The same settings feed the host render; the
    /// audition daemon receives them through the profile bundle's
    /// `engine.xtc`, not as startup flags.
    #[test]
    fn the_speaker_answer_maps_the_canceller_into_the_session() {
        let mut wizard = reviewed("profile-xtc");
        wizard.answers.listening = ListeningSetup::DeskSpeakers;
        wizard.rebuild_plan().expect("desk-speaker plan builds");
        let plan = wizard.settings.clone().expect("plan");
        assert!(plan.xtc.value.enabled);
        let next = profile_settings(&settings_for("profile-xtc"), &plan, Path::new("/b.sofa"));
        assert_eq!(next.xtc.mode, XtcMode::Binaural);
        assert_eq!(next.xtc.span_deg, plan.xtc.value.span_deg);
        assert_eq!(next.xtc.dist_m, plan.xtc.value.dist_m);
        assert_eq!(next.xtc.reg_beta, plan.xtc.value.reg_beta);
        assert!(next.xtc.bass_bypass);
        assert_eq!(next.xtc.bass_hz, plan.xtc.value.bass_hz);
        assert!(next.xtc.osd);
        assert_eq!(next.xtc.hrir, XtcHrirSource::Measured);
        // The projection the daemon's bundle parser applies to `engine.xtc`;
        // Easy does not append these as startup flags.
        assert_eq!(
            next.xtc.cli_flags(),
            vec![
                "--xtc".to_string(),
                "--xtc-span-deg".to_string(),
                "20".to_string(),
                "--xtc-dist-m".to_string(),
                "0.9".to_string(),
                "--xtc-reg-beta".to_string(),
                "0.02".to_string(),
                "--xtc-bass-hz".to_string(),
                "120".to_string(),
            ]
        );
        assert!(
            next.xtc.problems(&next).is_empty(),
            "{:?}",
            next.xtc.problems(&next)
        );
    }

    /// Gap 2: a saved DeskSpeakers profile reopens the wizard on the Listening
    /// answer that built it, and the reopened answer maps back to the same
    /// session XTC. `ABRAS_SABOTAGE_EASY_GUI_XTC_REOPEN=1` forces Headphones,
    /// so this test goes red.
    #[test]
    fn a_saved_desk_speakers_profile_reopens_on_the_listening_answer() {
        let mut wizard = reviewed("reopen-plan");
        wizard.answers.listening = ListeningSetup::DeskSpeakers;
        wizard.rebuild_plan().expect("desk-speaker plan builds");
        let plan = wizard.settings.clone().expect("plan");
        let mut session = settings_for("reopen");
        session.xtc = profile_settings(&session, &plan, Path::new("/b.sofa")).xtc;
        assert_eq!(session.xtc.mode, XtcMode::Binaural);

        let mut ui = EasyUi::default();
        assert_eq!(ui.wizard.answers.listening, ListeningSetup::Headphones);
        ui.drain(&mut session);
        assert_eq!(
            ui.wizard.answers.listening,
            ListeningSetup::DeskSpeakers,
            "the saved profile must reopen on the answer that built it"
        );
        let plan = easy_mode::plan(&ui.wizard.answers).expect("reopened plan builds");
        let mapped = profile_settings(&session, &plan, Path::new("/b.sofa"));
        assert_eq!(mapped.xtc, session.xtc, "the round-trip must not drift");

        // A headphones session (the default XTC mode) stays on Headphones.
        let mut headphones = settings_for("reopen-headphones");
        let mut default_ui = EasyUi::default();
        default_ui.drain(&mut headphones);
        assert_eq!(
            default_ui.wizard.answers.listening,
            ListeningSetup::Headphones
        );
    }

    /// Gap 3: the review page carries a dedicated line naming the canceller's
    /// span, distance, β and bass bypass, next to the provenance row.
    #[test]
    fn the_review_view_names_the_planned_xtc_values() {
        let mut wizard = reviewed("review-xtc");
        wizard.answers.listening = ListeningSetup::DeskSpeakers;
        wizard.rebuild_plan().expect("desk-speaker plan builds");
        let plan = wizard.settings.clone().expect("plan");
        let line = xtc_review_line(&plan);
        for needle in [
            "binaural canceller",
            "span ±20°",
            "distance 0.9 m",
            "β 0.02",
            "bass bypass 120 Hz",
        ] {
            assert!(
                line.contains(needle),
                "the XTC line must name {needle}: {line}"
            );
        }
        let headphones = reviewed("review-headphones");
        let line = xtc_review_line(&headphones.settings.clone().expect("plan"));
        assert!(line.contains("no canceller planned"), "{line}");
    }

    /// Film answers install the cinema profile, the production tier and the
    /// immersive 7.1.4 upmix; the session's render config must consume exactly
    /// those values (no silent default back to Studio/Preview/off).
    #[test]
    fn film_answers_install_the_cinema_bundle() {
        let mut wizard = reviewed("profile-film");
        wizard.answers.content = Content::Movies;
        wizard.answers.room = RoomClass::Large;
        wizard.rebuild_plan().expect("film plan builds");
        let plan = wizard.settings.clone().expect("plan");
        let next = profile_settings(&settings_for("profile-film"), &plan, Path::new("/b.sofa"));
        assert_eq!(next.plus.profile, PlusProfile::Cinema);
        assert_eq!(next.plus.room_quality, RoomQuality::Production);
        assert_eq!(next.room, RoomChoice::Shoebox(ShoeboxPreset::TheaterStage));
        assert!(next.upmix.enable);
        assert_eq!(next.upmix.mode, abras_core::upmix::UpmixMode::Immersive3d);
        assert_eq!(
            next.upmix.layout,
            abras_core::upmix::UpmixLayout::Surround714
        );
        let cfg = next.render_cfg();
        assert_eq!(cfg.plus.profile, PlusProfile::Cinema);
        assert_eq!(cfg.plus.room_quality, RoomQuality::Production);
        assert_eq!(cfg.plus.room_preset, RoomPreset::TheaterStage);
        assert!(cfg.upmix.enable);
    }

    /// Games answer the cheap truthful tier; the render config must not claim
    /// production FDTD for a chain that runs no wave solve. The planned room
    /// still forces the bed upmix, because a 2.0 input passes Plus untouched
    /// and the room would otherwise be inert.
    #[test]
    fn game_answers_install_the_preview_bundle() {
        let mut wizard = reviewed("profile-game");
        wizard.answers.content = Content::Games;
        wizard.answers.room = RoomClass::Medium;
        wizard.rebuild_plan().expect("game plan builds");
        let plan = wizard.settings.clone().expect("plan");
        let next = profile_settings(&settings_for("profile-game"), &plan, Path::new("/b.sofa"));
        assert_eq!(next.plus.profile, PlusProfile::Studio);
        assert_eq!(next.plus.room_quality, RoomQuality::Preview);
        assert!(next.upmix.enable);
        assert_eq!(next.upmix.mode, abras_core::upmix::UpmixMode::Immersive3d);
    }

    /// The expected sound-quality bundle for a content/room answer, written
    /// from the documented rules rather than read back from `easy_mode`:
    /// games -> GFDN; music small/medium -> FDTD, large -> hybrid; movies ->
    /// hybrid; small/medium non-film -> Control Room, large or film -> Theater
    /// Stage; Production exactly where the wave solver runs; Studio for
    /// games/music, Cinema for film.
    fn documented_bundle(
        content: Content,
        room: RoomClass,
    ) -> (RendererChain, RoomPreset, RoomQuality, PlusProfile) {
        let chain = match (content, room) {
            (Content::Games, _) => RendererChain::Gfdn,
            (Content::Music, RoomClass::Small | RoomClass::Medium) => RendererChain::Fdtd,
            (Content::Music, RoomClass::Large) => RendererChain::Hybrid,
            (Content::Movies, _) => RendererChain::Hybrid,
        };
        let preset = match (content, room) {
            (Content::Movies, _) | (_, RoomClass::Large) => RoomPreset::TheaterStage,
            _ => RoomPreset::ControlRoom,
        };
        let quality = match chain {
            RendererChain::Gfdn => RoomQuality::Preview,
            RendererChain::Fdtd | RendererChain::Hybrid => RoomQuality::Production,
        };
        let profile = match content {
            Content::Games | Content::Music => PlusProfile::Studio,
            Content::Movies => PlusProfile::Cinema,
        };
        (chain, preset, quality, profile)
    }

    /// The full documented answer matrix: content (games/music/movies) × room
    /// size (small/medium/large) × listening (headphones/desk speakers). Each
    /// cell must pick the documented chain, room preset, Plus profile, quality
    /// tier, upmix triple and canceller, carry a one-line provenance naming
    /// the answer, and map the whole bundle into the session unchanged.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_EASY_GUI_MAP_PROFILE`, `_ROOM`, `_QUALITY`,
    /// `_UPMIX` and `_XTC` each flip one dimension inside [`mapped_bundle`];
    /// any one of them turns this matrix red.
    #[test]
    fn the_full_answer_matrix_maps_the_documented_bundle() {
        let hutubs = fixture_root("matrix-hutubs");
        let session = settings_for("matrix");
        let baked = Path::new("/tmp/easy-matrix/baked.sofa");
        let mut cells = 0usize;
        for content in [Content::Games, Content::Music, Content::Movies] {
            for room in [RoomClass::Small, RoomClass::Medium, RoomClass::Large] {
                let (chain, preset, quality, profile) = documented_bundle(content, room);
                for listening in ListeningSetup::ALL {
                    let mut wizard = Wizard::default();
                    wizard.answers.content = content;
                    wizard.answers.room = room;
                    wizard.answers.listening = listening;
                    wizard.answers.platform = Platform::Offline;
                    wizard.answers.hutubs_dir = Some(hutubs.clone());
                    wizard.answers.hptf_target = Some(hutubs.join("kb5000_7.csv"));
                    wizard.rebuild_plan().unwrap_or_else(|error| {
                        panic!("{content:?}/{room:?}/{listening:?}: {error}")
                    });
                    let plan = wizard.settings.clone().expect("plan");
                    let ctx = format!("{content:?}/{room:?}/{listening:?}");

                    // The documented architecture mapping. Every cell plans a
                    // non-anechoic room, and a planned room forces the bed
                    // upmix: a 2.0 input would otherwise pass through Plus
                    // untouched and the room would render nothing.
                    assert_eq!(plan.renderer_chain.value, chain, "{ctx}");
                    assert_eq!(plan.room_preset.value, preset, "{ctx}");
                    assert_eq!(plan.room_quality.value, quality, "{ctx}");
                    assert_eq!(plan.plus_profile.value, profile, "{ctx}");
                    let upmix = true;
                    assert_eq!(plan.upmix_enable.value, upmix, "{ctx}");
                    assert_eq!(plan.upmix_mode.value, UpmixMode::Immersive3d, "{ctx}");
                    assert_eq!(plan.upmix_layout.value, UpmixLayout::Surround714, "{ctx}");
                    assert_eq!(
                        plan.xtc.value.enabled,
                        listening == ListeningSetup::DeskSpeakers,
                        "{ctx}"
                    );

                    // Every choice carries one-line provenance naming the
                    // answer that produced it.
                    let provenance = plan.provenance();
                    let why = |field: &str| {
                        provenance
                            .iter()
                            .find(|(name, _)| *name == field)
                            .map(|(_, why)| why.clone())
                            .unwrap_or_else(|| panic!("{ctx}: no provenance row {field}"))
                    };
                    assert!(why("renderer_chain").contains(chain.label()), "{ctx}");
                    assert!(why("room_preset").contains(preset.label()), "{ctx}");
                    assert!(why("room_quality").contains(quality.label()), "{ctx}");
                    assert!(
                        why("plus_profile").contains(profile.display_name()),
                        "{ctx}"
                    );
                    assert!(
                        why("upmix_enable").starts_with(if upmix { "on: " } else { "off: " }),
                        "{ctx}"
                    );

                    // The GUI mapping carries the whole bundle into the
                    // session, and the render config consumes it.
                    let next = profile_settings(&session, &plan, baked);
                    assert_eq!(next.plus.profile, profile, "{ctx}");
                    assert_eq!(next.plus.room_preset, preset, "{ctx}");
                    assert_eq!(next.plus.room_quality, quality, "{ctx}");
                    assert_eq!(next.plus.sofa.as_deref(), Some(baked), "{ctx}");
                    assert_eq!(next.room, room_choice_for(preset), "{ctx}");
                    assert_eq!(next.upmix.enable, upmix, "{ctx}");
                    assert_eq!(next.upmix.mode, plan.upmix_mode.value, "{ctx}");
                    assert_eq!(next.upmix.layout, plan.upmix_layout.value, "{ctx}");
                    let cfg = next.render_cfg();
                    assert_eq!(cfg.plus.profile, profile, "{ctx}");
                    assert_eq!(cfg.plus.room_preset, preset, "{ctx}");
                    assert_eq!(cfg.plus.room_quality, quality, "{ctx}");
                    assert_eq!(cfg.upmix.enable, upmix, "{ctx}");
                    assert!(
                        next.plus.validate().is_ok(),
                        "{ctx}: {:?}",
                        next.plus.validate()
                    );
                    assert!(
                        next.upmix.validate().is_ok(),
                        "{ctx}: {:?}",
                        next.upmix.validate()
                    );
                    assert!(
                        next.xtc.problems(&next).is_empty(),
                        "{ctx}: {:?}",
                        next.xtc.problems(&next)
                    );
                    if listening == ListeningSetup::DeskSpeakers {
                        assert_eq!(next.xtc.mode, XtcMode::Binaural, "{ctx}");
                        assert_eq!(next.xtc.span_deg, plan.xtc.value.span_deg, "{ctx}");
                        assert_eq!(next.xtc.dist_m, plan.xtc.value.dist_m, "{ctx}");
                        assert_eq!(next.xtc.reg_beta, plan.xtc.value.reg_beta, "{ctx}");
                        assert_eq!(next.xtc.bass_hz, plan.xtc.value.bass_hz, "{ctx}");
                    } else {
                        assert_eq!(next.xtc, XtcSettings::default(), "{ctx}");
                    }
                    cells += 1;
                }
            }
        }
        assert_eq!(
            cells, 18,
            "the matrix must cover 3 contents × 3 rooms × 2 listenings"
        );
    }

    /// Q1 of the roadmap questionnaire: every headphone class carries its FEC
    /// prior and DTF mode into the bake step. The DTF stays the downstream
    /// KB5000 bridge for every class because the standalone bake is gated with
    /// no shipped target curve.
    #[test]
    fn every_headphone_class_maps_its_fec_prior_into_the_bake_step() {
        use abras_core::hptf::fec::Iem711Params;
        for class in [
            HeadphoneClass::OpenBack,
            HeadphoneClass::ClosedBack,
            HeadphoneClass::Iem711,
        ] {
            let mut wizard = reviewed(&format!("fec-{class:?}"));
            wizard.answers.headphone = class;
            wizard.rebuild_plan().expect("class plan builds");
            let plan = wizard.settings.clone().expect("plan");
            let expected = match class {
                HeadphoneClass::OpenBack => FecPrior::OpenBack,
                HeadphoneClass::ClosedBack => FecPrior::ClosedBack,
                HeadphoneClass::Iem711 => FecPrior::Iem711(Iem711Params::default()),
            };
            assert_eq!(plan.fec_prior.value, expected, "{class:?}");
            assert_eq!(plan.dtf_mode.value, DtfMode::DownstreamKb5000, "{class:?}");
            let bake = wizard
                .steps
                .iter()
                .find_map(|step| match step {
                    PlanStep::HrtfBake {
                        fec_prior,
                        dtf_mode,
                        ..
                    } => Some((*fec_prior, *dtf_mode)),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{class:?}: no bake step"));
            assert_eq!(
                bake,
                (expected, DtfMode::DownstreamKb5000),
                "{class:?}: the bake step must carry the class prior"
            );
        }
    }

    #[test]
    fn measured_ir_wav_round_trips_and_garbage_is_refused() {
        let dir = temp_dir("wav");
        let path = dir.join("ir.wav");
        let samples: Vec<f32> = (0..64).map(|index| index as f32 / 64.0).collect();
        wav::write_f32_fact(&path, 48_000, 1, &samples).expect("write test WAV");
        let (decoded, rate) = decode_wav_mono(&path).expect("decode test WAV");
        assert_eq!(rate, 48_000);
        assert_eq!(decoded.len(), samples.len());
        for (got, want) in decoded.iter().zip(&samples) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
        let garbage = dir.join("garbage.wav");
        std::fs::write(&garbage, b"not a RIFF file").expect("write garbage");
        assert!(decode_wav_mono(&garbage).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A hand-computed 24-bit PCM vector: the three payload bytes are the high
    /// 24 bits of an `i32`, so full scale is 2^31 / 2^31 = 1.0, not
    /// `2^23 / 2^23` applied to a value that was never shifted down.
    #[test]
    fn wav_24_bit_pcm_decodes_at_true_scale() {
        let dir = temp_dir("wav24");
        let path = dir.join("pcm24.wav");
        let mut writer =
            wav::WavWriter::create(&path, 48_000, 1, 24, false, None).expect("create 24-bit WAV");
        writer
            .write(&[0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00])
            .expect("write 24-bit samples");
        writer.finish().expect("finish 24-bit WAV");

        let (samples, rate) = decode_wav_mono(&path).expect("decode 24-bit WAV");
        assert_eq!(rate, 48_000);
        assert_eq!(samples.len(), 3);
        // 0x7FFFFF / 2^23 = 0.9999998807907104; the old decode returned
        // 255.999969 (+48.16 dB) for this vector. Compare in f64: the f32
        // sample is exactly 2^23-1 over 2^23.
        let full_scale = 8_388_607.0_f64 / 8_388_608.0;
        assert!(
            (f64::from(samples[0]) - full_scale).abs() < 1e-9,
            "24-bit full scale decoded as {}, want {full_scale}",
            samples[0]
        );
        assert_eq!(samples[1], -1.0, "24-bit minimum must decode to -1.0");
        assert_eq!(samples[2], 0.0, "24-bit silence must decode to 0.0");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A multichannel WAV written by `abras-core`'s own writer: it emits
    /// `WAVE_FORMAT_EXTENSIBLE` for anything above two channels, which the old
    /// decoder refused outright.
    #[test]
    fn wav_extensible_multichannel_pcm_is_decoded() {
        let dir = temp_dir("wav-ext");
        let path = dir.join("ir-6ch.wav");
        let mut writer = wav::WavWriter::create(&path, 48_000, 6, 24, false, None)
            .expect("create 6-channel WAV");
        let mut frame = Vec::new();
        for _ in 0..6 {
            frame.extend_from_slice(&[0xFF, 0xFF, 0x7F]);
        }
        writer.write(&frame).expect("write one 6-channel frame");
        writer.finish().expect("finish 6-channel WAV");

        let (samples, rate) = decode_wav_mono(&path).expect("decode extensible PCM");
        assert_eq!(rate, 48_000);
        assert_eq!(samples.len(), 1);
        let full_scale = 8_388_607.0_f64 / 8_388_608.0;
        assert!(
            (f64::from(samples[0]) - full_scale).abs() < 1e-9,
            "extensible 24-bit average decoded as {}",
            samples[0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `WAVE_FORMAT_EXTENSIBLE` with the IEEE-float SubFormat GUID; the
    /// payload has to be dispatched on the GUID, not refused as tag 0xFFFE.
    #[test]
    fn wav_extensible_float_subformat_is_decoded() {
        let dir = temp_dir("wav-extf");
        let path = dir.join("f32-6ch.wav");
        let mut writer = wav::WavWriter::create(&path, 48_000, 6, 32, true, None)
            .expect("create 6-channel float WAV");
        let mut frame = Vec::new();
        for _ in 0..6 {
            frame.extend_from_slice(&0.5f32.to_le_bytes());
        }
        writer.write(&frame).expect("write one float frame");
        writer.finish().expect("finish 6-channel float WAV");

        let (samples, _) = decode_wav_mono(&path).expect("decode extensible float");
        assert_eq!(samples, vec![0.5]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `wValidBitsPerSample` narrows a left-justified payload: a 24-bit sample
    /// stored in a 32-bit container decodes exactly like its 24-bit packing.
    #[test]
    fn wav_extensible_valid_bits_are_honoured() {
        let dir = temp_dir("wav-valid");
        let path = dir.join("pcm32-valid24.wav");
        let mut writer = wav::WavWriter::create(&path, 48_000, 3, 32, false, None)
            .expect("create 32-bit container WAV");
        let mut frame = Vec::new();
        for _ in 0..3 {
            // 0x7FFFFF left-justified in 32 bits.
            frame.extend_from_slice(&[0x00, 0xFF, 0xFF, 0x7F]);
        }
        writer
            .write(&frame)
            .expect("write one left-justified frame");
        writer.finish().expect("finish WAV");
        // fmt chunk data starts at byte 20; wValidBitsPerSample is at +18.
        let mut bytes = std::fs::read(&path).expect("read back WAV");
        assert_eq!(bytes[20 + 18..20 + 20], 32u16.to_le_bytes());
        bytes[20 + 18..20 + 20].copy_from_slice(&24u16.to_le_bytes());
        std::fs::write(&path, &bytes).expect("patch valid bits");

        let (samples, _) = decode_wav_mono(&path).expect("decode narrowed WAV");
        assert_eq!(samples.len(), 1);
        let full_scale = 8_388_607.0_f64 / 8_388_608.0;
        assert!(
            (f64::from(samples[0]) - full_scale).abs() < 1e-9,
            "24-in-32 valid bits decoded as {}",
            samples[0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An unknown `WAVE_FORMAT_EXTENSIBLE` SubFormat must be refused by name,
    /// not silently decoded as PCM.
    #[test]
    fn wav_unknown_extensible_subformat_is_refused() {
        let dir = temp_dir("wav-unknown");
        let path = dir.join("adpcm.wav");
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0xFFFEu16.to_le_bytes());
        fmt.extend_from_slice(&1u16.to_le_bytes()); // channels
        fmt.extend_from_slice(&48_000u32.to_le_bytes());
        fmt.extend_from_slice(&96_000u32.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&16u16.to_le_bytes()); // valid bits
        fmt.extend_from_slice(&0u32.to_le_bytes()); // channel mask
        let mut subtype = [0u8; 16];
        subtype[0] = 0x02; // KSDATAFORMAT_SUBTYPE_ADPCM
        fmt.extend_from_slice(&subtype);
        let data = [0u8, 0u8, 0u8, 0u8];
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(b"WAVE");
        file.extend_from_slice(b"fmt ");
        file.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        file.extend_from_slice(&fmt);
        file.extend_from_slice(b"data");
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(&data);
        let riff = (file.len() - 8) as u32;
        file[4..8].copy_from_slice(&riff.to_le_bytes());
        std::fs::write(&path, &file).expect("write unknown-subformat WAV");

        let error = decode_wav_mono(&path).expect_err("unknown subtype must be refused");
        assert!(
            error.contains("unsupported WAVE_FORMAT_EXTENSIBLE subtype 0x0200"),
            "refusal must name the subtype, got: {error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_scan_and_a_measured_ir_are_mutually_exclusive() {
        let mut wizard = Wizard::default();
        wizard.answers.scan = ScanAvailability::Scanned(capture_dir("exclusive-capture"));
        let wav_path = temp_dir("exclusive-wav").join("ir.wav");
        wav::write_f32_fact(&wav_path, 48_000, 1, &[0.1f32; 32]).expect("write WAV");
        let error = wizard
            .load_measured_ir(&wav_path)
            .expect_err("scan + IR must be refused");
        assert!(matches!(error, EasyModeError::InconsistentPlan { .. }));
        wizard.answers.scan = ScanAvailability::None;
        wizard
            .load_measured_ir(&wav_path)
            .expect("IR loads without a scan");
        assert!(wizard.answers.measured_ir.is_some());
    }

    // -- executor wiring -------------------------------------------------

    #[test]
    fn scan_and_bake_argv_are_exact() {
        let wizard = scanned("argv");
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let capture = match &wizard.answers.scan {
            ScanAvailability::Scanned(path) => path.clone(),
            ScanAvailability::None => panic!("expected a scan"),
        };
        let settings = settings_for("argv");
        let work = work_for("argv");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = FakeRunner::new(true);
        let calls = runner.calls();
        let backend = FakeBackend::new(true);
        let room_calls = Arc::clone(&backend.room_calls);
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            backend,
        );
        let outcomes = drive(&mut executor, &steps, &state, &cancel).expect("fake plan succeeds");
        assert_eq!(outcomes.len(), steps.len());

        let calls = calls.lock().expect("tool log");
        assert_eq!(calls.len(), 3, "scan, BEM bake and verify spawn");
        let head = work.scan_capture().join("head.obj");
        assert_eq!(
            argv(&calls[0]),
            vec![
                "abras-scan".to_string(),
                "--dng".to_string(),
                capture.display().to_string(),
                "--out".to_string(),
                head.display().to_string(),
            ]
        );
        assert_eq!(
            argv(&calls[1]),
            vec![
                "abras".to_string(),
                "--mode".to_string(),
                "plus".to_string(),
                "--head-mesh".to_string(),
                head.display().to_string(),
                "--sofa-out".to_string(),
                work.baked_hrtf().display().to_string(),
            ]
        );
        // The downstream KB5000_7 bridge runs in-process (no tool call), so
        // the third spawn is the verify step.
        assert_eq!(
            argv(&calls[2]),
            vec![
                "abras-verify".to_string(),
                "--require-all".to_string(),
                "--json".to_string(),
            ]
        );
        assert_eq!(calls[2].stdout_path, Some(work.verify_report()));
        assert_eq!(room_calls.lock().expect("room log").len(), 1);
    }

    // -- downstream KB5000_7 bridge ---------------------------------------

    /// The downstream row is the in-process bridge, not a tool spawn: it reads
    /// the bake's SOFA, applies the KB5000_7 correction and rewrites the same
    /// fixed artifact that room synthesis and the install consume.
    #[test]
    fn the_downstream_step_bridges_the_baked_set_in_place() {
        let csv = fixture_root("bridge-csv").join("kb5000_7.csv");
        let steps = vec![PlanStep::DownstreamEq {
            target_base: Some(csv),
        }];
        let wizard = reviewed("bridge-plan");
        let plan = wizard.settings.clone().expect("plan");
        let settings = settings_for("bridge");
        let work = work_for("bridge");
        write_sofa_fixture(&work.baked_hrtf(), 2);
        let before = std::fs::read(work.baked_hrtf()).expect("read the pre-bridge set");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = FakeRunner::new(true);
        let calls = runner.calls();
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            FakeBackend::new(true),
        );
        let outcomes = drive(&mut executor, &steps, &state, &cancel).expect("the bridge runs");
        assert_eq!(outcomes.len(), 1);
        assert!(
            calls.lock().expect("tool log").is_empty(),
            "the bridge must not spawn a tool"
        );
        let after = std::fs::read(work.baked_hrtf()).expect("read the bridged set");
        assert_ne!(before, after, "the bridge must rewrite the artifact");
        let detail = &outcomes[0].detail;
        assert!(detail.contains("KB5000_7"), "{detail}");
        assert!(detail.contains("2 direction(s)"), "{detail}");
        assert!(detail.contains("2 receiver(s)"), "{detail}");
        assert!(detail.contains("max applied"), "{detail}");
        assert!(
            detail.contains(&work.baked_hrtf().display().to_string()),
            "{detail}"
        );
        let set = sofa::read_sofa_file(&work.baked_hrtf()).expect("the artifact is still a SOFA");
        assert_eq!((set.m, set.r), (2, 2));
        assert_eq!(
            state.lock().expect("run state").rows[0].status,
            RowStatus::Ok
        );
    }

    /// The published KB5000_7 curve is measurement data and is not embedded:
    /// a plan row without `target_base` fails with the catalogue's typed
    /// refusal and leaves the artifact untouched. No curve is ever fabricated.
    #[test]
    fn the_downstream_step_refuses_a_missing_baseline() {
        let steps = vec![PlanStep::DownstreamEq { target_base: None }];
        let wizard = reviewed("bridge-refusal-plan");
        let plan = wizard.settings.clone().expect("plan");
        let settings = settings_for("bridge-refusal");
        let work = work_for("bridge-refusal");
        write_sofa_fixture(&work.baked_hrtf(), 2);
        let before = std::fs::read(work.baked_hrtf()).expect("read the pre-bridge set");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = FakeRunner::new(true);
        let calls = runner.calls();
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            FakeBackend::new(true),
        );
        let error = drive(&mut executor, &steps, &state, &cancel)
            .expect_err("a missing baseline must refuse");
        match error {
            PlanRunError::StepFailed { index, step, error } => {
                assert_eq!(index, 0);
                assert_eq!(step.kind(), "downstream-eq");
                assert!(
                    error
                        .message
                        .contains("needs the operator's baseline curve"),
                    "{}",
                    error.message
                );
                assert!(error.message.contains("kb5000_7.csv"), "{}", error.message);
            }
        }
        assert_eq!(
            std::fs::read(work.baked_hrtf()).expect("read the artifact"),
            before,
            "the refused step must leave the artifact untouched"
        );
        assert!(calls.lock().expect("tool log").is_empty());
        assert_eq!(
            state.lock().expect("run state").rows[0].status,
            RowStatus::Failed
        );
    }

    /// The plan builder side of the picker: a bundled selection must not carry
    /// the operator's `hptf.target_curve` into the questionnaire (the file is
    /// independent and may be stale); the file recipe still does.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_EASY_GUI_TARGET_SELECTION=1` ignores the
    /// picker and always carries the file, so the bundled assertion goes red.
    #[test]
    fn a_bundled_target_selection_is_not_overridden_by_the_target_curve_file() {
        let mut settings = settings_for("target-selection-answer");
        settings.hptf_target_curve = PathBuf::from("/profiles/kb5000_7.csv");
        assert_eq!(
            questionnaire_hptf_target(&settings),
            Some(PathBuf::from("/profiles/kb5000_7.csv"))
        );
        settings.hptf_target_selection = "autoeq:harman-over-ear-2018".to_string();
        assert_eq!(
            questionnaire_hptf_target(&settings),
            None,
            "a bundled selection supplies its own target; the file must not gate the plan"
        );
        settings.hptf_target_selection = "KB5000_7".to_string();
        assert_eq!(
            questionnaire_hptf_target(&settings),
            Some(PathBuf::from("/profiles/kb5000_7.csv")),
            "the file-recipe token is case-insensitive"
        );
        settings.hptf_target_curve = PathBuf::new();
        assert_eq!(
            questionnaire_hptf_target(&settings),
            None,
            "a plain profile without a file still carries nothing"
        );
    }

    /// Rewrite the plan's `hptf.target_curve` baseline as the fixture's own
    /// diffuse field (receiver 0).
    ///
    /// The bridge applies `Reg_{±3.5 dB}(DF_umin - target)`. On the raw
    /// synthetic fixture the diffuse field sits tens of dB above every
    /// catalogue recipe, so every bin saturates the clamp for *every* recipe:
    /// the bundled and file bridges were measured bit-identical, which makes
    /// the discrimination test vacuous. Anchoring the file recipe to the
    /// measured DF makes its request exactly 0 dB (reg = 0), while any
    /// bundled recipe still requests a different correction.
    fn write_df_target(path: &Path, set: &sofa::SimpleFreeFieldHrir) {
        let df = sofa::diffuse_field_umin_db(set).expect("the fixture has a diffuse field");
        assert_eq!(
            df.f_hz.len(),
            3,
            "the n=3 fixture must resolve to three bins (0, 12k, 24k)"
        );
        let db = &df.df_db[0];
        // Pchip clamps below its first knot, so 20 Hz stands for the DC bin.
        let knots = format!(
            "20,{:?}\n{:?},{:?}\n{:?},{:?}\n",
            db[0], df.f_hz[1], db[1], df.f_hz[2], db[2]
        );
        std::fs::write(path, knots).expect("write the DF baseline");
    }

    /// The file recipe's knots on the bake grid, resolved exactly as the
    /// executor's plain branch does: parse the operator file, feed it as the
    /// KB5000_7 catalogue baseline, evaluate on the QP bake grid. (The raw
    /// three-knot file is *not* the bridge input; `TargetSpec` resamples it.)
    fn file_recipe_knots(path: &Path) -> Vec<(f64, f64)> {
        let supplied = easy_mode::resolve_hptf_target(Some(path)).expect("the target file parses");
        let preset = hptf_target::target_preset(easy_mode::DOWNSTREAM_EQ_RECIPE)
            .expect("the KB5000_7 catalogue recipe");
        let probe = sofa::Regime2Config::new(Vec::new());
        let grid = hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
        hptf_target::TargetSpec::from_preset(
            preset,
            Some(&supplied),
            hptf_target::TargetOverrides::default(),
        )
        .expect("the supplied baseline satisfies the recipe")
        .evaluate_knots(&grid)
    }

    /// The bundled preset's knots on the bake's QP grid — the resolution
    /// `hptf_ui::resolve_hptf_bake_inputs_for` and the CLI `--target-preset`
    /// use. Test-local oracle, deliberately independent of the executor's
    /// code path.
    fn bake_knots_for_selection(selection: &str) -> Vec<(f64, f64)> {
        let preset = hptf_target::target_preset(selection).expect("bundled preset key");
        let probe = sofa::Regime2Config::new(Vec::new());
        let grid = hptf_target::log_grid(probe.f_min_hz, probe.f_max_hz, probe.bins_per_octave);
        hptf_target::TargetSpec::from_preset(preset, None, hptf_target::TargetOverrides::default())
            .expect("a bundled preset needs no baseline")
            .evaluate_knots(&grid)
    }

    /// The plan's downstream step and the file baseline it carries.
    fn planned_downstream(wizard: &Wizard) -> (PlanStep, PathBuf) {
        let downstream = wizard
            .steps
            .iter()
            .find(|step| step.kind() == "downstream-eq")
            .cloned()
            .expect("the reviewed plan carries the downstream bridge");
        let target_base = match &downstream {
            PlanStep::DownstreamEq { target_base } => target_base.clone(),
            other => panic!("expected the downstream step, got {}", other.kind()),
        };
        (
            downstream,
            target_base.expect("the reviewed plan carries the operator baseline"),
        )
    }

    /// The shared `hptf.target_selection` picker reaches the Easy plan's
    /// downstream bridge: a bundled catalogue recipe selected in the HpTF
    /// panel must be baked instead of the operator's `hptf.target_curve`
    /// file, which the plan carries independently as `target_base`. The
    /// bridge must equal the bundled preset evaluated on the bake grid, and
    /// must differ from the file recipe's bridge.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_EASY_GUI_TARGET_SELECTION=1` ignores the
    /// picker and takes the file recipe, so the bundled equality goes red.
    #[test]
    fn a_bundled_target_selection_reaches_the_easy_bridge() {
        const SELECTION: &str = "autoeq:harman-over-ear-2018";
        let mut settings = settings_for("bridge-bundled");
        settings.hptf_target_selection = SELECTION.to_string();
        let wizard = reviewed("bridge-bundled-plan");
        let plan = wizard.settings.clone().expect("plan");
        let (downstream, target_base) = planned_downstream(&wizard);
        let steps = std::slice::from_ref(&downstream);
        let work = work_for("bridge-bundled");
        write_sofa_fixture(&work.baked_hrtf(), 2);
        let input = sofa::read_sofa_file(&work.baked_hrtf()).expect("read the pre-bridge set");
        write_df_target(&target_base, &input);
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = FakeRunner::new(true);
        let calls = runner.calls();
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            FakeBackend::new(true),
        );
        let outcomes =
            drive(&mut executor, steps, &state, &cancel).expect("the bundled bridge runs");
        assert_eq!(outcomes.len(), 1);
        assert!(calls.lock().expect("tool log").is_empty());
        // Oracle: bridge the same input with the bundled knots and with the
        // plan's file knots. The two must differ, or the test is vacuous.
        let bundled = bake_knots_for_selection(SELECTION);
        let file = file_recipe_knots(&target_base);
        let (with_bundled, _) = sofa::normalize_sofa_to_kb5000_bridge_with_report(&input, &bundled)
            .expect("the bundled knots bridge");
        let (with_file, _) = sofa::normalize_sofa_to_kb5000_bridge_with_report(&input, &file)
            .expect("the file knots bridge");
        assert_ne!(
            with_bundled.ir, with_file.ir,
            "the two targets must apply different corrections, or this test proves nothing"
        );
        let written = sofa::read_sofa_file(&work.baked_hrtf()).expect("read the bridged set");
        assert_eq!(
            written.ir, with_bundled.ir,
            "the bridge must bake the picker's bundled target, not the plan's file baseline"
        );
        assert!(
            outcomes[0].detail.contains(SELECTION),
            "the bridge detail must name the target it applied: {}",
            outcomes[0].detail
        );
        assert_eq!(
            state.lock().expect("run state").rows[0].status,
            RowStatus::Ok
        );
    }

    /// The default `hptf.target_selection` (`kb5000_7`) keeps the file
    /// recipe: the bridge must equal the knots parsed from the plan's
    /// `target_base`, exactly as before the picker was wired.
    #[test]
    fn a_plain_target_selection_still_bakes_the_file_recipe() {
        let settings = settings_for("bridge-plain");
        assert_eq!(
            settings.hptf_target_selection,
            crate::settings::HPTF_DEFAULT_TARGET_SELECTION
        );
        let wizard = reviewed("bridge-plain-plan");
        let plan = wizard.settings.clone().expect("plan");
        let (downstream, target_base) = planned_downstream(&wizard);
        let steps = std::slice::from_ref(&downstream);
        let work = work_for("bridge-plain");
        write_sofa_fixture(&work.baked_hrtf(), 2);
        let input = sofa::read_sofa_file(&work.baked_hrtf()).expect("read the pre-bridge set");
        write_df_target(&target_base, &input);
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = FakeRunner::new(true);
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            FakeBackend::new(true),
        );
        let outcomes =
            drive(&mut executor, steps, &state, &cancel).expect("the file-recipe bridge runs");
        let file = file_recipe_knots(&target_base);
        let (with_file, _) = sofa::normalize_sofa_to_kb5000_bridge_with_report(&input, &file)
            .expect("the file knots bridge");
        let written = sofa::read_sofa_file(&work.baked_hrtf()).expect("read the bridged set");
        assert_eq!(
            written.ir, with_file.ir,
            "the plain picker must keep the plan's file baseline"
        );
        assert!(
            outcomes[0].detail.contains("KB5000_7"),
            "the file-recipe detail must keep the bridge name: {}",
            outcomes[0].detail
        );
    }

    #[test]
    fn a_failed_step_stops_the_plan_and_names_the_step() {
        let wizard = scanned("failure");
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("failure");
        let work = work_for("failure");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut runner = FakeRunner::new(true);
        runner.results.push_back(Ok(ToolOutput {
            code: Some(3),
            stderr_tail: "boom: the detector refused the card".to_string(),
        }));
        let calls = runner.calls();
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            FakeBackend::new(true),
        );
        let error = drive(&mut executor, &steps, &state, &cancel).expect_err("step must fail");
        match error {
            PlanRunError::StepFailed { index, step, error } => {
                assert_eq!(index, 0);
                assert_eq!(step.kind(), "scan");
                assert!(error.message.contains("exit 3"), "{}", error.message);
                assert!(error.message.contains("boom"), "{}", error.message);
                assert!(error.message.contains("abras-scan"), "{}", error.message);
            }
        }
        assert_eq!(
            calls.lock().expect("tool log").len(),
            1,
            "no later step ran"
        );
        let state = state.lock().expect("run state");
        assert_eq!(state.phase, RunPhase::Failed);
        assert!(state.error.as_deref().unwrap_or_default().contains("scan"));
    }

    #[test]
    fn the_executor_refuses_a_step_that_left_no_artifact() {
        let wizard = reviewed("artifact");
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("artifact");
        let work = work_for("artifact");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(false),
            FakeBackend::new(false),
        );
        let error = drive(&mut executor, &steps, &state, &cancel)
            .expect_err("a step that leaves nothing must fail");
        match error {
            PlanRunError::StepFailed { index, step, error } => {
                assert_eq!(index, 0);
                assert_eq!(step.kind(), "hrtf-bake");
                assert!(error.message.contains("baked-hrtf"), "{}", error.message);
                assert!(error.message.contains("was not left"), "{}", error.message);
            }
        }
        let state = state.lock().expect("run state");
        assert_eq!(state.rows[0].status, RowStatus::Failed);
    }

    #[test]
    fn cancel_maps_to_cancelled_not_failed() {
        let wizard = reviewed("cancel");
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("cancel");
        let work = work_for("cancel");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(true));
        let runner = FakeRunner::new(true);
        let calls = runner.calls();
        let backend = FakeBackend::new(true);
        let bake_calls = Arc::clone(&backend.bake_calls);
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            backend,
        );
        let result = drive(&mut executor, &steps, &state, &cancel);
        assert!(result.is_err(), "the sentinel error still aborts run_plan");
        let state = state.lock().expect("run state");
        assert_eq!(state.phase, RunPhase::Cancelled);
        assert!(!state.finished);
        assert!(state.error.is_none(), "cancel is not a failure");
        assert_eq!(state.rows[0].status, RowStatus::Cancelled);
        assert!(
            state.rows[1..]
                .iter()
                .all(|row| row.status == RowStatus::Pending)
        );
        assert!(calls.lock().expect("tool log").is_empty());
        assert!(bake_calls.lock().expect("bake log").is_empty());
    }

    #[test]
    fn outcomes_equal_step_outputs_on_a_successful_run() {
        let wizard = scanned("outcomes");
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("outcomes");
        let work = work_for("outcomes");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
        );
        let outcomes = drive(&mut executor, &steps, &state, &cancel).expect("plan succeeds");
        assert_eq!(outcomes.len(), steps.len());
        for (outcome, step) in outcomes.iter().zip(&steps) {
            assert_eq!(outcome.artifacts, step.outputs(&work));
        }
        let bundle = work.profile_bundle().join("profile.json");
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&bundle).expect("profile.json was written"),
        )
        .expect("profile.json is JSON");
        assert_eq!(json["schema"], "abras-profile/2");
        assert_eq!(state.lock().expect("run state").phase, RunPhase::Finished);
    }

    #[test]
    fn a_cancel_during_a_tool_stops_the_plan_and_maps_to_cancelled() {
        let wizard = scanned("cancel-mid");
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("cancel-mid");
        let work = work_for("cancel-mid");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut runner = FakeRunner::new(true);
        runner.cancel_on_call = Some(Arc::clone(&cancel));
        let calls = runner.calls();
        let backend = FakeBackend::new(true);
        let bake_calls = Arc::clone(&backend.bake_calls);
        let room_calls = Arc::clone(&backend.room_calls);
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            runner,
            backend,
        );
        let result = drive(&mut executor, &steps, &state, &cancel);
        assert!(result.is_err(), "the sentinel error aborts run_plan");
        let state = state.lock().expect("run state");
        assert_eq!(state.phase, RunPhase::Cancelled);
        assert!(!state.finished);
        assert!(state.error.is_none());
        assert_eq!(state.rows[0].status, RowStatus::Cancelled);
        assert!(
            state.rows[1..]
                .iter()
                .all(|row| row.status == RowStatus::Pending)
        );
        drop(state);
        assert_eq!(calls.lock().expect("tool log").len(), 1);
        assert!(bake_calls.lock().expect("bake log").is_empty());
        assert!(room_calls.lock().expect("room log").is_empty());
    }

    // -- live playback -----------------------------------------------------

    #[test]
    fn a_dry_run_live_playback_reports_the_command_and_starts_nothing() {
        let wizard = live_reviewed("live-dry", false, None);
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("live-dry");
        let work = work_for("live-dry");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let host = FakeHost::default();
        let starts = host.calls();
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        let outcomes = drive(&mut executor, &steps, &state, &cancel).expect("dry plan succeeds");
        let index = live_step(&steps);
        let detail = &outcomes[index].detail;
        assert!(detail.contains("dry run: nothing started"), "{detail}");
        assert!(
            detail.contains(&work.daemon_socket().display().to_string()),
            "the exact opt-in socket must be printed: {detail}"
        );
        assert!(
            detail.contains(
                &work
                    .profile_bundle()
                    .join("profile.json")
                    .display()
                    .to_string()
            ),
            "the exact opt-in bundle must be printed: {detail}"
        );
        assert!(starts.lock().expect("host log").is_empty());
        assert_eq!(state.lock().expect("run state").phase, RunPhase::Finished);
    }

    #[test]
    fn an_opted_in_start_is_dispatched_with_the_work_dir_bundle() {
        let wizard = live_reviewed("live-start", true, None);
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("live-start");
        let work = work_for("live-start");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let host = FakeHost::binding();
        let starts = host.calls();
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        let outcomes = drive(&mut executor, &steps, &state, &cancel).expect("live plan succeeds");
        let index = live_step(&steps);
        assert!(
            outcomes[index].detail.starts_with("daemon ready"),
            "only a proven-ready host may be reported: {}",
            outcomes[index].detail
        );
        assert!(
            outcomes[index].detail.contains("completed a PCM handshake"),
            "the ready text must name the completed handshake, not a bare start: {}",
            outcomes[index].detail
        );
        assert!(
            outcomes[index].detail.contains(
                &work
                    .profile_bundle()
                    .join("profile.json")
                    .display()
                    .to_string()
            ),
            "the ready detail must name the bundle: {}",
            outcomes[index].detail
        );
        let starts = starts.lock().expect("host log");
        assert_eq!(starts.len(), 1, "exactly one host start");
        assert_eq!(starts[0].0, work.daemon_socket(), "work-dir control socket");
        assert_eq!(
            starts[0].1,
            Some(work.profile_bundle().join("profile.json")),
            "the built bundle reaches the host start"
        );
        drop(starts);
        assert_eq!(state.lock().expect("run state").phase, RunPhase::Finished);
        assert_eq!(
            state.lock().expect("run state").rows[index].status,
            RowStatus::Ok
        );
    }

    /// The daemon applies the canceller from the bundle's `engine.xtc` at
    /// startup; Easy must not also pass `--xtc*`, because the daemon refuses a
    /// typed flag that the bundle states. This reads the bundle the step wrote
    /// and asserts the canceller statement, then checks the start carried only
    /// that bundle.
    #[test]
    fn an_easy_desk_speakers_bundle_states_the_canceller_for_the_daemon() {
        let mut wizard = live_reviewed("live-xtc", true, None);
        wizard.answers.listening = ListeningSetup::DeskSpeakers;
        wizard.rebuild_plan().expect("a speakers plan builds");
        let plan = wizard.settings.clone().expect("plan");
        assert!(plan.xtc.value.enabled);
        let steps = wizard.steps.clone();
        let settings = settings_for("live-xtc");
        let work = work_for("live-xtc");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let host = FakeHost::binding();
        let starts = host.calls();
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        drive(&mut executor, &steps, &state, &cancel).expect("speakers plan succeeds");

        let bundle_path = work.profile_bundle().join("profile.json");
        let bundle: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&bundle_path).expect("read the bundle"))
                .expect("parse the bundle");
        let xtc = &bundle["engine"]["xtc"];
        assert_eq!(xtc["mode"], "binaural", "{xtc}");
        assert_eq!(xtc["span_deg"], plan.xtc.value.span_deg, "{xtc}");
        assert_eq!(xtc["dist_m"], plan.xtc.value.dist_m, "{xtc}");
        assert_eq!(xtc["reg_beta"], plan.xtc.value.reg_beta, "{xtc}");
        assert_eq!(xtc["bass_hz"], plan.xtc.value.bass_hz, "{xtc}");

        let starts = starts.lock().expect("host log");
        assert_eq!(starts.len(), 1);
        assert_eq!(starts[0].0, work.daemon_socket());
        assert_eq!(starts[0].1, Some(bundle_path));
    }

    #[test]
    fn a_failed_daemon_start_surfaces_the_typed_error_and_never_reaches_ready() {
        let wizard = live_reviewed("live-fail", true, None);
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("live-fail");
        let work = work_for("live-fail");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let host = FakeHost::refusing(AuditionRefusal::HostStartFailed {
            detail: "the host did not open the PCM plane within 2000 ms".to_string(),
        });
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        let index = live_step(&steps);
        let error = drive(&mut executor, &steps, &state, &cancel)
            .expect_err("a failed start must abort the plan");
        match error {
            PlanRunError::StepFailed {
                index: failed,
                step,
                error,
            } => {
                assert_eq!(failed, index);
                assert_eq!(step.kind(), "live-playback");
                assert!(
                    error.message.contains("did not open"),
                    "the typed error must survive: {}",
                    error.message
                );
            }
        }
        let state = state.lock().expect("run state");
        assert_eq!(state.phase, RunPhase::Failed);
        assert_eq!(state.rows[index].status, RowStatus::Failed);
        assert!(
            state.rows[index + 1..]
                .iter()
                .all(|row| row.status == RowStatus::Pending),
            "Ready must never be dispatched after a failed start"
        );
    }

    #[test]
    fn a_plan_with_no_daemon_skips_live_playback_with_the_stated_reason() {
        let missing =
            std::env::temp_dir().join(format!("abras-easy-gui-no-pipewire-{}", std::process::id()));
        let _ = std::fs::remove_file(&missing);
        let wizard = live_reviewed("live-skip", false, Some(missing.clone()));
        let plan = wizard.settings.clone().expect("plan");
        let steps = wizard.steps.clone();
        let settings = settings_for("live-skip");
        let work = work_for("live-skip");
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let host = FakeHost::default();
        let starts = host.calls();
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        let outcomes =
            drive(&mut executor, &steps, &state, &cancel).expect("a skip does not fail the plan");
        let index = live_step(&steps);
        let detail = &outcomes[index].detail;
        assert!(detail.starts_with("skipped: "), "{detail}");
        assert!(detail.contains("not an executable file"), "{detail}");
        assert!(detail.contains(&missing.display().to_string()), "{detail}");
        assert!(
            starts.lock().expect("host log").is_empty(),
            "a skipped step must never reach the host start"
        );
        let state = state.lock().expect("run state");
        assert_eq!(state.phase, RunPhase::Finished);
        // The skip is visible: the row must not be rewritten to a green
        // "terminal marker" by finish_state.
        assert_eq!(state.rows[index].status, RowStatus::Skipped);
        assert!(
            state.rows[index].detail.starts_with("skipped: "),
            "{}",
            state.rows[index].detail
        );
        assert!(state.rows[index].detail.contains("not an executable file"));
        let ready = state.rows.last().expect("ready row");
        assert_eq!(ready.status, RowStatus::Ok);
        assert_eq!(ready.detail, "ready (terminal marker)");
    }

    #[test]
    fn a_missing_bundle_blocks_the_start_before_the_host_is_launched() {
        // No Install step ran, so the work directory has no profile bundle.
        let work = work_for("live-precheck");
        let steps = vec![
            PlanStep::LivePlayback {
                dry_run: false,
                daemon: Some(std::env::current_exe().expect("test executable path")),
                skip_why: None,
            },
            PlanStep::Ready,
        ];
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let wizard = reviewed("live-precheck-plan");
        let plan = wizard.settings.clone().expect("plan");
        let settings = settings_for("live-precheck");
        let host = FakeHost::default();
        let starts = host.calls();
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        let error = drive(&mut executor, &steps, &state, &cancel)
            .expect_err("a missing bundle must stop the plan before dispatch");
        match error {
            PlanRunError::StepFailed { index, step, error } => {
                assert_eq!(index, 0);
                assert_eq!(step.kind(), "live-playback");
                assert!(
                    error
                        .message
                        .contains("required input profile-bundle is missing"),
                    "{}",
                    error.message
                );
                assert!(
                    error.message.contains("was not dispatched"),
                    "{}",
                    error.message
                );
            }
        }
        assert!(
            starts.lock().expect("host log").is_empty(),
            "the host must not be launched with a bundle that is not there"
        );
    }

    #[test]
    fn a_cancel_during_the_host_start_maps_to_cancelled() {
        let work = work_for("live-cancel");
        std::fs::create_dir_all(work.profile_bundle()).expect("create bundle dir");
        std::fs::write(work.profile_bundle().join("profile.json"), b"{}").expect("write bundle");
        let steps = vec![
            PlanStep::LivePlayback {
                dry_run: false,
                daemon: Some(std::env::current_exe().expect("test executable path")),
                skip_why: None,
            },
            PlanStep::Ready,
        ];
        let state = Arc::new(Mutex::new(EasyRunState::for_steps(
            &steps,
            work.root().to_path_buf(),
        )));
        let cancel = Arc::new(AtomicBool::new(false));
        let wizard = reviewed("live-cancel-plan");
        let plan = wizard.settings.clone().expect("plan");
        let settings = settings_for("live-cancel");
        let host = FakeHost::binding();
        *host.cancel_on_launch.lock().expect("host cancel") = Some(Arc::clone(&cancel));
        let starts = host.calls();
        let mut executor = executor_for_host(
            &work,
            &settings,
            &plan,
            wizard.answers.hutubs_dir.clone(),
            Arc::clone(&state),
            Arc::clone(&cancel),
            FakeRunner::new(true),
            FakeBackend::new(true),
            host,
        );
        let result = drive(&mut executor, &steps, &state, &cancel);
        assert!(result.is_err(), "the cancel sentinel aborts the plan");
        assert_eq!(
            starts.lock().expect("host log").len(),
            1,
            "the start was entered and saw the executor's cancel token"
        );
        let state = state.lock().expect("run state");
        assert_eq!(state.phase, RunPhase::Cancelled);
        assert_eq!(state.rows[0].status, RowStatus::Cancelled);
        assert!(
            state.rows[1..]
                .iter()
                .all(|row| row.status == RowStatus::Pending)
        );
    }

    #[test]
    fn only_a_ready_live_playback_row_exposes_the_audition_socket() {
        let work_root = temp_dir("audition-work");
        let mut session = settings_for("audition");

        let mut ui = EasyUi::default();
        ui.wizard = reviewed("audition");
        {
            let mut state = ui.run.lock().expect("run state");
            state.phase = RunPhase::Finished;
            state.work_root = work_root.clone();
            // The typed readiness flag is the only thing that exposes the
            // socket; the row's human-readable detail is not parsed.
            state.audition_ready = true;
            let mut row = RunRow::pending("live-playback");
            row.status = RowStatus::Ok;
            row.detail = "daemon ready: completed a PCM handshake".to_string();
            state.rows.push(row);
        }
        ui.drain(&mut session);
        assert_eq!(
            ui.audition_socket(),
            Some(WorkDir::new(work_root.clone()).daemon_socket()),
            "the host app must receive the work-dir socket"
        );
        assert!(
            ui.live_xtc.is_some(),
            "a ready daemon seeds the Run page's live canceller document"
        );
        // Stop clears the audition even when this process owns no child (a
        // stale row after a restart); the slot's empty stop is still a success.
        assert_eq!(ui.stop_live_playback().expect("stop succeeds"), None);
        assert_eq!(ui.audition_socket(), None);
        assert!(
            ui.live_xtc.is_none(),
            "stopping the stream drops the live document with the socket"
        );

        // A dry-run row is not a readiness claim: the host stays on its own
        // daemon.
        let mut ui = EasyUi::default();
        ui.wizard = reviewed("audition-dry");
        {
            let mut state = ui.run.lock().expect("run state");
            state.phase = RunPhase::Finished;
            state.work_root = work_root.clone();
            let mut row = RunRow::pending("live-playback");
            row.status = RowStatus::Ok;
            row.detail =
                "dry run: nothing started; the opt-in command is abras-pipewire".to_string();
            state.rows.push(row);
        }
        ui.drain(&mut session);
        assert_eq!(ui.audition_socket(), None);
        assert!(
            ui.live_xtc.is_none(),
            "a dry run never claims a live canceller"
        );

        // The ready *text* without the typed flag is not a readiness claim;
        // the old prefix match on the row detail would expose the socket here.
        let mut ui = EasyUi::default();
        ui.wizard = reviewed("audition-text-only");
        {
            let mut state = ui.run.lock().expect("run state");
            state.phase = RunPhase::Finished;
            state.work_root = work_root.clone();
            let mut row = RunRow::pending("live-playback");
            row.status = RowStatus::Ok;
            row.detail = "daemon ready: completed a PCM handshake".to_string();
            state.rows.push(row);
        }
        ui.drain(&mut session);
        assert_eq!(
            ui.audition_socket(),
            None,
            "the row text must never be the readiness signal"
        );
    }

    #[test]
    fn a_finished_run_maps_the_plan_into_settings() {
        let wizard = reviewed("apply");
        let plan = wizard.settings.clone().expect("plan");
        let mut ui = EasyUi::default();
        ui.wizard = wizard;
        let work_root = temp_dir("apply-work");
        {
            let mut state = ui.run.lock().expect("run state");
            state.phase = RunPhase::Finished;
            state.work_root = work_root.clone();
        }
        let mut session = settings_for("apply");
        ui.drain(&mut session);
        assert_eq!(session.engine, EngineMode::ThreeD);
        assert_eq!(session.room, room_choice_for(plan.room_preset.value));
        assert!(session.use_sofa);
        assert_eq!(session.sofa, work_root.join("hrtf/baked.sofa"));
        // The post-run session is the same bundle the executor installed, so
        // the host app renders with the mapped quality choices, not defaults.
        assert_eq!(session.plus.profile, plan.plus_profile.value);
        assert_eq!(session.plus.room_quality, plan.room_quality.value);
        assert_eq!(session.upmix.enable, plan.upmix_enable.value);
        assert_eq!(session.upmix.mode, plan.upmix_mode.value);
        assert_eq!(session.upmix.layout, plan.upmix_layout.value);
        assert_eq!(session.xtc, XtcSettings::default());
        assert!(session.profile_dir.join(WIZARD_MARKER).is_file());
    }

    #[test]
    fn a_host_render_in_flight_blocks_the_build_action() {
        let mut ui = EasyUi::default();
        ui.wizard = reviewed("running-gate");
        let settings = settings_for("running-gate");
        let ctx = egui::Context::default();
        ui.running = true;
        let error = ui
            .start_run(&settings, &ctx)
            .expect_err("a host render must block a profile build");
        assert!(
            error.contains("render"),
            "the refusal must name the running render: {error}"
        );
        // The refusal happens before any plan rebuild, so no work directory
        // and no worker thread exist; the state stays idle.
        assert_eq!(
            ui.run.lock().expect("run state").phase,
            RunPhase::Idle,
            "a refused start must not touch the run state"
        );
    }

    /// A build root belongs to one run. `check_artifacts` proves a step by the
    /// artifact existing, so a retry inside the same wall-clock second must not
    /// inherit the failed run's directory — its stale baked SOFA or bundle
    /// would answer for a step that wrote nothing.
    /// `ABRAS_SABOTAGE_EASY_GUI_REUSE_BUILD_ROOT=1` restores the old
    /// same-name/`create_dir_all` behavior, so both calls return one path and
    /// this test goes red.
    #[test]
    fn a_retry_in_the_same_second_gets_a_fresh_work_dir() {
        let profile = temp_dir("fresh-root");
        let now = 1_700_000_000;
        let first = fresh_build_root(&profile, now).expect("first root");
        let second = fresh_build_root(&profile, now).expect("second root");
        assert_ne!(
            first,
            second,
            "the second start reused {}; its stale artifacts would pass the checks",
            first.display()
        );
        assert!(first.is_dir() && second.is_dir(), "both roots exist");
        for root in [&first, &second] {
            let name = root
                .file_name()
                .and_then(|name| name.to_str())
                .expect("a UTF-8 root name");
            assert!(
                name.starts_with(&format!("build-{now}-")),
                "{} must carry the run stamp",
                root.display()
            );
        }
    }

    /// A start that cannot build must not kill live playback: the audition
    /// daemon is stopped only once the plan, the profile directory and the work
    /// root are known to be viable. `ABRAS_SABOTAGE_EASY_GUI_STOP_BEFORE_PLAN=1`
    /// restores the old stop-first order, so the audition is cleared and this
    /// test goes red.
    #[test]
    fn a_refused_start_keeps_the_running_audition() {
        let mut ui = EasyUi::default();
        ui.wizard = reviewed("refused-audition");
        let mut settings = settings_for("refused-audition");
        let socket = PathBuf::from("/run/audition.sock");
        ui.audition = Some(socket.clone());
        ui.audition_note = Some("ready".to_string());
        settings.profile_dir = PathBuf::new();
        let ctx = egui::Context::default();
        let error = ui
            .start_run(&settings, &ctx)
            .expect_err("an empty profile directory refuses the start");
        assert!(
            error.contains("profile directory"),
            "the refusal must name the missing profile directory: {error}"
        );
        assert_eq!(
            ui.audition,
            Some(socket),
            "a refused start must leave the audition daemon alone"
        );
        assert_eq!(ui.audition_note.as_deref(), Some("ready"));
    }

    #[test]
    fn headless_render_smoke_does_not_mutate_settings() {
        let mut settings = settings_for("smoke");
        let engine = settings.engine;
        let room = settings.room;
        let mut ui = EasyUi::default();
        ui.open = true;
        let client = ipc::Client::connect(Path::new("/nonexistent/abras-easy-headless.sock"));
        for page in Page::ALL {
            ui.wizard.page = page;
            egui::__run_test_ctx(|ctx| {
                ui.show(ctx, &mut settings, &client);
            });
        }
        assert_eq!(settings.engine, engine);
        assert_eq!(settings.room, room);
    }

    /// R2-6: the host syncs its editable path buffers when `apply_finished`
    /// replaced the paths. The flag must be taken once, or the sync runs every
    /// frame and fights the operator typing into the fields.
    #[test]
    fn the_settings_applied_flag_is_taken_once() {
        let mut ui = EasyUi::default();
        assert!(
            !ui.take_settings_applied(),
            "a fresh wizard must not claim it applied settings"
        );
        ui.settings_applied = true;
        assert!(
            ui.take_settings_applied(),
            "a finished apply must be reported to the host"
        );
        assert!(
            !ui.take_settings_applied(),
            "the flag must clear after the host takes it"
        );
    }

    // -- H3/I-7: fixture bake validation through the dataset adapter ---------

    /// A minimal `SimpleFreeFieldHRIR` record for the bake tests. `receivers`
    /// selects the shape: the dataset adapter requires R >= 2, while the SOFA
    /// writer and reader accept a mono file, which makes it a valid on-disk
    /// probe for the adapter's typed refusal.
    fn write_sofa_fixture(path: &Path, receivers: usize) {
        use abras_core::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create the SOFA fixture dir");
        }
        let m = 2usize;
        let r = receivers;
        let n = 3usize;
        let mut ir = Vec::with_capacity(m * r * n);
        for m_idx in 0..m {
            for r_idx in 0..r {
                for n_idx in 0..n {
                    ir.push((m_idx * 100 + r_idx * 10 + n_idx) as f64);
                }
            }
        }
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata {
                listener_short_name: "pp52".to_string(),
                ..SofaMetadata::default()
            },
            m,
            r,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![1.0; m * r],
            source_position: vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]],
            receiver_position: (0..r)
                .map(|index| [0.0, if index == 0 { 0.09 } else { -0.09 }, 0.0])
                .collect(),
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        abras_core::sofa::write_sofa_file(path, &sofa).expect("write the SOFA fixture");
    }

    /// H3/I-7: the fixture bake validates through the dataset adapter. A mono
    /// SOFA is legal for the reader/writer but has no left/right receiver
    /// pair, so the typed `HrtfError` must reach the step error and no output
    /// may be written.
    #[test]
    fn the_bake_refuses_an_invalid_sofa_with_the_typed_dataset_error() {
        let dir = temp_dir("bake-invalid");
        let source = dir.join("mono.sofa");
        write_sofa_fixture(&source, 1);
        let out = dir.join("baked.sofa");
        let mut backend = RealBackend;
        let error = backend
            .bake_fixture(
                &source,
                &out,
                DtfMode::DownstreamKb5000,
                &FecPrior::OpenBack,
                None,
            )
            .expect_err("a mono fixture has no left/right receiver pair");
        assert!(
            error
                .message
                .contains("SOFA file needs at least two receivers, got 1"),
            "the typed HrtfError must reach the status/log verbatim: {}",
            error.message
        );
        assert!(
            error
                .message
                .contains("hrtf_dataset::MeasuredSubject::from_sofa"),
            "the refusal must name the adapter that rejected it: {}",
            error.message
        );
        assert!(
            !out.exists(),
            "a refused fixture must not leave an output at {}",
            out.display()
        );
    }

    /// H3/I-7: with the standalone correction disabled the bake is a validated
    /// pass-through: the written set reads back as the input clone.
    #[test]
    fn a_disabled_bake_writes_the_validated_input_bit_for_bit() {
        let dir = temp_dir("bake-disabled");
        let source = dir.join("pp52.sofa");
        write_sofa_fixture(&source, 2);
        let input = abras_core::sofa::read_sofa_file(&source).expect("read the fixture");
        let out = dir.join("baked.sofa");
        let mut backend = RealBackend;
        let detail = backend
            .bake_fixture(
                &source,
                &out,
                DtfMode::DownstreamKb5000,
                &FecPrior::OpenBack,
                None,
            )
            .expect("a valid fixture bakes");
        let written = abras_core::sofa::read_sofa_file(&out).expect("read the baked set");
        assert_eq!(
            written, input,
            "with the correction disabled the output must be the input clone"
        );
        assert!(
            detail.contains("no correction baked"),
            "the status must say no correction ran: {detail}"
        );
    }

    /// H3/I-7: the plan's advertised entry point and the executor's report of
    /// what it actually ran must name the same module path.
    /// `ABRAS_SABOTAGE_EASY_GUI_BAKE_ENTRY=1` reports the stale claim, so this
    /// test goes red.
    #[test]
    fn the_bake_entry_point_names_the_path_the_backend_executes() {
        let dir = temp_dir("bake-entry");
        let source = dir.join("pp52.sofa");
        write_sofa_fixture(&source, 2);
        let mut backend = RealBackend;

        let downstream = PlanStep::HrtfBake {
            source: HrtfSource::DefaultPp52,
            dtf_mode: DtfMode::DownstreamKb5000,
            fec_prior: FecPrior::OpenBack,
            hptf_target: None,
            source_why: None,
        };
        let claimed = downstream.entry_point();
        assert_eq!(claimed, "hrtf_dataset::MeasuredSubject::from_sofa");
        let detail = backend
            .bake_fixture(
                &source,
                &dir.join("baked.sofa"),
                DtfMode::DownstreamKb5000,
                &FecPrior::OpenBack,
                None,
            )
            .expect("a valid fixture bakes");
        assert!(
            detail.contains(claimed),
            "the plan advertises `{claimed}` but the backend reported `{detail}`"
        );
    }

    /// H4b: the `StandaloneBaked` leg of the same invariant. The plan step
    /// carries the resolved target, its claim is the baker, and the executed
    /// report names that same module path with the correction actually
    /// applied. `ABRAS_SABOTAGE_EASY_GUI_BAKE_ENTRY=1` reports the downstream
    /// adapter's path instead, so this test goes red.
    #[test]
    fn the_standalone_bake_entry_point_names_the_path_the_backend_executes() {
        let dir = temp_dir("bake-entry-standalone");
        let source = dir.join("pp52.sofa");
        write_sofa_fixture(&source, 2);
        let target = dir.join("df-target.csv");
        std::fs::write(&target, "20,-6.0\n1000,0.0\n20000,-4.5\n").expect("write the target");
        let standalone = PlanStep::HrtfBake {
            source: HrtfSource::DefaultPp52,
            dtf_mode: DtfMode::StandaloneBaked,
            fec_prior: FecPrior::OpenBack,
            hptf_target: Some(target.clone()),
            source_why: None,
        };
        let claimed = standalone.entry_point();
        assert_eq!(claimed, "sofa::bake_regime2_headphone_correction");

        let out = dir.join("standalone.sofa");
        let mut backend = RealBackend;
        let detail = backend
            .bake_fixture(
                &source,
                &out,
                DtfMode::StandaloneBaked,
                &FecPrior::OpenBack,
                Some(&target),
            )
            .expect("a resolved target lets the Regime-2 bake run");
        assert!(
            detail.contains(claimed),
            "the plan advertises `{claimed}` but the backend reported `{detail}`"
        );

        let input = abras_core::sofa::read_sofa_file(&source).expect("read the input set");
        let written = abras_core::sofa::read_sofa_file(&out).expect("read the baked set");
        assert_ne!(
            written.ir, input.ir,
            "the standalone bake must apply the correction, not clone the fixture"
        );
        assert_eq!(
            written.n,
            input.n + 8192 - 1,
            "the correction is convolved in"
        );
    }

    /// H4b: `StandaloneBaked` without a resolved target refuses typed, names
    /// `hptf.target_curve`, and writes nothing; with a resolved target the
    /// baker runs.
    #[test]
    fn standalone_baked_needs_a_resolved_target() {
        let dir = temp_dir("bake-target");
        let source = dir.join("pp52.sofa");
        write_sofa_fixture(&source, 2);
        let out = dir.join("baked.sofa");
        let mut backend = RealBackend;
        let error = backend
            .bake_fixture(
                &source,
                &out,
                DtfMode::StandaloneBaked,
                &FecPrior::OpenBack,
                None,
            )
            .expect_err("no target ships");
        assert!(
            error.message.contains("hptf.target_curve"),
            "the refusal must name the missing key: {}",
            error.message
        );
        assert!(
            error.message.contains("fabricat"),
            "the refusal must say no curve is fabricated: {}",
            error.message
        );
        assert!(!out.exists(), "a refused bake must not write an output");

        // A configured but missing file is the typed invalid-target refusal.
        let missing = dir.join("gone.csv");
        let error = backend
            .bake_fixture(
                &source,
                &out,
                DtfMode::StandaloneBaked,
                &FecPrior::OpenBack,
                Some(&missing),
            )
            .expect_err("a missing target file refuses typed");
        assert!(
            error.message.contains("cannot be used"),
            "the refusal must say the target cannot be used: {}",
            error.message
        );
        assert!(!out.exists(), "a refused bake must not write an output");

        // A resolved target: the bake runs and the output is the correction,
        // with the preamp folded in the file exactly once.
        let target = dir.join("df-target.csv");
        std::fs::write(&target, "20,-6.0\n1000,0.0\n20000,-4.5\n").expect("write the target");
        let detail = backend
            .bake_fixture(
                &source,
                &out,
                DtfMode::StandaloneBaked,
                &FecPrior::OpenBack,
                Some(&target),
            )
            .expect("a resolved target bakes");
        assert!(
            detail.contains("preamp") && detail.contains("folded in the file"),
            "the status must record the preamp fold: {detail}"
        );
        assert!(
            detail.contains("no downstream bridge may apply the preamp again"),
            "the status must say playback must not re-apply the preamp: {detail}"
        );
        assert!(out.is_file(), "the standalone bake writes its output");
    }

    /// H4c: a scan bake runs the BEM synth, and the plan's explicit
    /// `hptf.target_curve` has no executable path in that arm. A
    /// `StandaloneBaked` + `ScanCapture` plan must be refused typed instead of
    /// silently ignoring the operator's target; the same scan source under the
    /// downstream bridge still runs.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_EASY_GUI_SCAN_TARGET=1` restores the old
    /// behavior (ignore the target and run the BEM synth), so the
    /// `expect_err` and the empty tool log go red.
    #[test]
    fn a_scan_bake_refuses_a_standalone_target_instead_of_ignoring_it() {
        let dir = temp_dir("scan-standalone-target");
        let work = work_for("scan-standalone-target");
        let settings = settings_for("scan-standalone-target");
        let wizard = reviewed("scan-standalone-target");
        let plan = wizard.settings.clone().expect("plan");
        let state = Arc::new(Mutex::new(EasyRunState::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let runner = FakeRunner::new(true);
        let calls = runner.calls();
        let mut executor = executor_for(
            &work,
            &settings,
            &plan,
            None,
            state,
            cancel,
            runner,
            FakeBackend::new(true),
        );
        let target = dir.join("df-target.csv");
        std::fs::write(&target, "20,-6.0\n1000,0.0\n20000,-4.5\n").expect("write the target");
        let standalone = PlanStep::HrtfBake {
            source: HrtfSource::ScanCapture,
            dtf_mode: DtfMode::StandaloneBaked,
            fec_prior: FecPrior::OpenBack,
            hptf_target: Some(target.clone()),
            source_why: None,
        };
        let error = executor
            .dispatch(&standalone)
            .expect_err("a scan bake cannot apply the standalone correction");
        assert!(
            error.message.contains("hptf.target_curve"),
            "the refusal must name the inert key: {}",
            error.message
        );
        assert!(
            error.message.contains("BEM") && error.message.contains("inert"),
            "the refusal must say why the target has no executable path: {}",
            error.message
        );
        assert!(
            error.message.contains(&target.display().to_string()),
            "the refusal must name the target it would ignore: {}",
            error.message
        );
        assert!(
            calls.lock().expect("tool log").is_empty(),
            "a refused step must not spawn the bake tool"
        );
        assert!(
            !work.baked_hrtf().exists(),
            "a refused step must not write a SOFA"
        );

        // The executable direction is unchanged: the same scan source under
        // the downstream bridge runs the BEM synth and reports that bridge.
        let downstream = PlanStep::HrtfBake {
            source: HrtfSource::ScanCapture,
            dtf_mode: DtfMode::DownstreamKb5000,
            fec_prior: FecPrior::OpenBack,
            hptf_target: None,
            source_why: None,
        };
        let outcome = executor.dispatch(&downstream).expect("downstream runs");
        let call = calls
            .lock()
            .expect("tool log")
            .first()
            .cloned()
            .expect("the downstream scan bake spawned one tool");
        assert_eq!(call.program, PathBuf::from("abras"));
        assert!(
            outcome.detail.contains("downstream KB5000_7 bridge"),
            "the scan bake must still name its executed bridge: {}",
            outcome.detail
        );
    }

    /// A stereo measured set `MeasuredHead::load` accepts: zero `Data.Delay`,
    /// twelve azimuths, and an ear-dependent decaying impulse per direction.
    /// (The H3 `write_sofa_fixture` carries `Data.Delay = 1`, which the room
    /// loader refuses by design.)
    fn write_measured_sofa_fixture(path: &Path) {
        use abras_core::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
        let m = 12usize;
        let r = 2usize;
        let n = 64usize;
        let mut ir = vec![0.0_f64; m * r * n];
        let mut positions = Vec::with_capacity(m);
        for m_idx in 0..m {
            let az = (m_idx as f64) * 30.0;
            positions.push([az, 0.0, 1.0]);
            let a = az.to_radians();
            let onset_l = ((6.0 * a.sin()).round() as i64).max(0) as usize;
            let onset_r = ((-6.0 * a.sin()).round() as i64).max(0) as usize;
            for (r_idx, onset) in [onset_l, onset_r].into_iter().enumerate() {
                let mut v = 0.8_f64;
                for t in 0..n - onset {
                    ir[(m_idx * r + r_idx) * n + onset + t] = v;
                    v *= if r_idx == 0 { 0.90 } else { 0.88 };
                }
            }
        }
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![0.0; m * r],
            source_position: positions,
            receiver_position: vec![[0.0, 0.09, 0.0], [0.0, -0.09, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        abras_core::sofa::write_sofa_file(path, &sofa).expect("write the measured fixture");
    }

    /// A 2 m cube for the FDTD routes: the same solver and parameter path as
    /// the preset room, at a voxel count the test can afford. Production passes
    /// `None` and the preset geometry wins.
    fn chain_test_room() -> abras_core::room::RoomGeometry {
        let mut room = abras_core::room::RoomGeometry::from_preset(RoomPreset::ControlRoom);
        room.name = "chain-test 2 m cube".to_string();
        room.dims_m = [1.5, 1.5, 1.5];
        room.listener_m = [0.75, 0.75, 0.75];
        room.target_rt60_s = 0.15;
        room.targets = None;
        room.edges.clear();
        room
    }

    fn split_stereo(interleaved: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let left = interleaved
            .iter()
            .step_by(2)
            .map(|&x| f64::from(x))
            .collect();
        let right = interleaved
            .iter()
            .skip(1)
            .step_by(2)
            .map(|&x| f64::from(x))
            .collect();
        (left, right)
    }

    /// `max |a/‖a‖ − b/‖b‖|`, the scale-free shape metric the core room tests
    /// use: a level difference cancels, an engine difference does not.
    fn normalized_shape_delta(a: &[f64], b: &[f64]) -> f64 {
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (na, nb) = (norm(a), norm(b));
        if na == 0.0 || nb == 0.0 {
            panic!("empty chain IR: norm {na} vs {nb}");
        }
        a.iter()
            .zip(b)
            .map(|(x, y)| (x / na - y / nb).abs())
            .fold(0.0_f64, f64::max)
    }

    /// I-2 contract: the three `RendererChain` labels select three different
    /// engines, and the difference is measurable in the rendered BRIR. The
    /// sabotage `ABRAS_SABOTAGE_EASY_GUI_CHAIN_IGNORED` routes every chain to
    /// the hybrid bank, so every pairwise delta collapses to zero and the test
    /// goes red.
    #[test]
    fn each_renderer_chain_selects_a_measurably_different_dsp_path() {
        use abras_core::easy_mode::RendererChain;

        let dir = temp_dir("chain-dsp");
        let source = dir.join("head.sofa");
        write_measured_sofa_fixture(&source);
        let room = chain_test_room();
        let sample_rate = 48_000u32;
        let rendered: Vec<(RendererChain, (Vec<f64>, Vec<f64>))> = RendererChain::ALL
            .iter()
            .map(|&chain| {
                let started = std::time::Instant::now();
                let interleaved = synthesize_room_channels(
                    &source,
                    RoomPreset::ControlRoom,
                    chain,
                    PlusProfile::Studio,
                    RoomQuality::Preview,
                    sample_rate,
                    Some(&room),
                )
                .unwrap_or_else(|e| panic!("chain {chain:?}: {}", e.message));
                eprintln!("chain {chain:?} rendered in {:?}", started.elapsed());
                (chain, split_stereo(&interleaved))
            })
            .collect();
        let shape_delta = |a: &(Vec<f64>, Vec<f64>), b: &(Vec<f64>, Vec<f64>)| {
            normalized_shape_delta(&a.0, &b.0).max(normalized_shape_delta(&a.1, &b.1))
        };
        for i in 0..rendered.len() {
            for j in (i + 1)..rendered.len() {
                let delta = shape_delta(&rendered[i].1, &rendered[j].1);
                eprintln!(
                    "shape delta {:?} vs {:?}: {delta:e}",
                    rendered[i].0, rendered[j].0
                );
                assert!(
                    delta > 1e-4,
                    "{:?} and {:?} render the same BRIR (normalized delta {delta:e})",
                    rendered[i].0,
                    rendered[j].0
                );
            }
        }
        let channels_of = |chain: RendererChain| {
            &rendered
                .iter()
                .find(|(c, _)| *c == chain)
                .expect("every chain rendered")
                .1
        };
        // RMS of `a - b` over `[lo_s, hi_s)` relative to `a`'s whole-IR RMS.
        let relative_diff = |a: &[f64], b: &[f64], lo_s: f64, hi_s: f64| {
            let lo = (lo_s * f64::from(sample_rate)) as usize;
            let hi = ((hi_s * f64::from(sample_rate)) as usize).min(a.len());
            let total: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
            let diff: f64 = a[lo..hi]
                .iter()
                .zip(&b[lo..hi])
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt();
            diff / total
        };
        let pair_diff = |a: &(Vec<f64>, Vec<f64>), b: &(Vec<f64>, Vec<f64>), lo, hi| {
            relative_diff(&a.0, &b.0, lo, hi).max(relative_diff(&a.1, &b.1, lo, hi))
        };
        // The FDTD-only and hybrid routes share the direct/early FDTD path and
        // differ by the synthetic late field. The early path is not compared
        // in absolute level: the full bank's audible-band Parseval
        // normalisation (`TARGET_DF_POWER`, step 5 of
        // `KernelBank::synthesize_with_assets_heights_late`) folds the late
        // tail into the total diffuse power, so the whole room spectrum, early
        // reflections included, comes back scaled by a slightly different
        // broadband gain. Measured on this fixture: every room tap scales by
        // 0.99959 (-0.0036 dB) while the direct-HRIR taps are bit-identical.
        // The invariant is therefore gain-invariant shape identity in the
        // direct window, plus a bound on that one documented gain coupling.
        let fdtd = channels_of(RendererChain::Fdtd);
        let hybrid = channels_of(RendererChain::Hybrid);
        let direct_len = ((0.010 * f64::from(sample_rate)) as usize).min(fdtd.0.len());
        let direct_shape =
            normalized_shape_delta(&fdtd.0[..direct_len], &hybrid.0[..direct_len]).max(
                normalized_shape_delta(&fdtd.1[..direct_len], &hybrid.1[..direct_len]),
            );
        let window_rms = |v: &[f64]| v[..direct_len].iter().map(|x| x * x).sum::<f64>().sqrt();
        let direct_gain = (window_rms(&hybrid.0) + window_rms(&hybrid.1))
            / (window_rms(&fdtd.0) + window_rms(&fdtd.1));
        let late = pair_diff(fdtd, hybrid, 0.010, 0.050);
        eprintln!(
            "FDTD vs hybrid: direct shape {direct_shape:e}, direct gain {direct_gain:.6}, \
             late window {late:e}"
        );
        assert!(
            direct_shape < 1e-4,
            "the FDTD-only and hybrid routes must share the FDTD early path, \
             direct-window shape differs by {direct_shape:e}"
        );
        assert!(
            (direct_gain - 1.0).abs() < 1e-3,
            "the hybrid bank's Parseval normalisation may re-scale the shared \
             early path only slightly, direct-window gain is {direct_gain:.6}"
        );
        assert!(
            late > 1e-3,
            "the hybrid route must add a late field the FDTD-only route lacks, \
             late window differs by only {late:e}"
        );
        // The GFDN route replaces the whole FDTD early path with the measured
        // direct HRIR plus the grouped-FDN tail, so even its first 10 ms differ
        // at O(1) relative RMS.
        for other in [RendererChain::Fdtd, RendererChain::Hybrid] {
            let gfdn = channels_of(RendererChain::Gfdn);
            let first = pair_diff(gfdn, channels_of(other), 0.0, 0.010);
            eprintln!("GFDN vs {other:?}: first window {first:e}");
            assert!(
                first > 0.1,
                "the GFDN route must not reproduce the {other:?} early path, \
                 first window differs by only {first:e}"
            );
        }
    }

    /// The Scan page's execute seam: the job streams the child's stderr while
    /// it runs, then reports the exit and the exact argv. SABOTAGE
    /// `ABRAS_SABOTAGE_EASY_SCAN_JOB=1` reports success without running the
    /// runner, so the tail and argv assertions go red.
    #[test]
    fn tool_job_streams_progress_and_reports_the_exit() {
        struct StreamingRunner;
        impl ToolRunner for StreamingRunner {
            fn run(
                &mut self,
                spec: &ToolSpec,
                _cancel: &AtomicBool,
            ) -> Result<ToolOutput, StepError> {
                use std::io::Write as _;
                let mut log = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&spec.stderr_path)
                    .expect("job log");
                writeln!(log, "scan: frame 1/12").expect("write log");
                writeln!(log, "scan: frame 2/12").expect("write log");
                if let Some(path) = &spec.stdout_path {
                    let mut out = std::fs::File::create(path).expect("job stdout");
                    writeln!(out, "{{\"usable\":true}}").expect("write stdout");
                }
                Ok(ToolOutput {
                    code: Some(0),
                    stderr_tail: String::new(),
                })
            }
        }
        let dir = temp_dir("tool-job");
        let spec = ToolSpec::new("abras-scan")
            .arg("--dng")
            .arg("/captures/a.dng")
            .stdout(dir.join("stdout.log"))
            .stderr(dir.join("run.log"));
        let job = ToolJob::start_spec_with(spec, Box::new(StreamingRunner));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut snapshot = job.snapshot();
        while snapshot.outcome.is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
            snapshot = job.snapshot();
        }
        assert_eq!(
            snapshot.argv,
            vec!["abras-scan", "--dng", "/captures/a.dng"],
            "the job must run the previewed vector unchanged"
        );
        assert!(
            snapshot.tail.contains("frame 2/12"),
            "the running job must stream its stderr tail: {:?}",
            snapshot.tail
        );
        assert!(
            snapshot.stdout_tail.contains("\"usable\":true"),
            "the job must capture stdout too (the bridge probe reports there): {:?}",
            snapshot.stdout_tail
        );
        let outcome = snapshot
            .outcome
            .expect("the worker must finish before the deadline");
        assert_eq!(outcome.expect("no runner error").code, Some(0));
        assert!(!job.snapshot().running);
        std::fs::remove_dir_all(&dir).ok();
    }
}
