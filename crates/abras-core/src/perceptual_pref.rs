//! Deterministic perceptual preference ranking for Easy Mode chain candidates.
//!
//! Easy Mode already generates the candidate chains (the room-preset prior from
//! [`crate::easy_mode::room_preset_for`] and its alternative) and makes the
//! architecture choices (Plus profile from the content answer, renderer chain
//! from content + room size, wave-solver tier from the chain). This module adds
//! the missing *preference* step: each candidate is measured on a fixed,
//! deterministic synthetic fixture with the perceptual models already in the
//! tree, and the candidates are ranked by those measurements.
//!
//! # What is measured
//!
//! | proxy | model | fixture |
//! |---|---|---|
//! | coloration | Boren et al. (ICAD 2015), [`crate::coloration`] | left-ear magnitude of the candidate's synthetic BRIR vs the same head with no room |
//! | loudness-compensation error | ISO 226:2023 target policy, [`crate::equal_loudness`] | low-frequency deviation from the loudspeaker-matched flat diffuse-field target, normalised to 200-400 Hz |
//! | externalization margin | Baumgartner & Majdak (2021), [`crate::externalization`] | score minus [`crate::externalization::EXT_TEMPLATE_LIMITED_DRY_GATE`] |
//! | room decay / DRR | the preset's documented RT60 target and the engine's own DRR readout | the preset target RT60 vs the content/room target, and `PlusCfg::estimated_center_drr_db` vs the profile band |
//!
//! The fixture is a binaural BRIR synthesized from existing, deterministic
//! models only: the pinna-free snowman head/torso HRTF
//! ([`crate::scattering::snowman_hrtf`]) for the direct path and every
//! first-order image source of the preset's shoebox geometry
//! ([`crate::room::image_sources_3d`]), with the profile's `externalize`
//! parameter scaling the reflections exactly as it does in the Plus renderer.
//! No room solve, no filesystem read, no clock and no RNG are involved, so two
//! runs on the same machine produce bit-identical scores.
//!
//! # What it can, and cannot, defend
//!
//! The proxies measure *fidelity to references* (flat coloration, the
//! loudspeaker-matched loudness target, externalization, the documented room
//! decay/DRR targets). They can reject a measurably coloured, loudness-
//! mismatched, insufficiently externalized or wrong-decay chain. They are not a
//! listening test and cannot prove "best sounding": in particular the
//! Baumgartner-Majdak model has **no reverberation term** and its built-in
//! template is pinna-free (`TEMPLATE_LIMITED`), so it cannot rank `Studio` above
//! `Pure` as a profile preference. The profile is therefore fixed by the
//! content answer (the documented critical-listening vs film intent) and this
//! ranker chooses among the room chains within that profile. The missing
//! measurement for a true profile preference is an ABX listening test on the
//! rendered binaural programme (the G15 daemon audition path); see the lane
//! report for the named gap.
//!
//! `ABRAS_SABOTAGE_EASY_PREFERENCE=1` (test builds only) drops the ranker:
//! candidates keep their declaration order, so the deliberately coloured
//! candidate that the ranker must reject wins and the discrimination test goes
//! red.

use crate::coloration::{ColorationMetrics, F_HIGH_HZ, F_LOW_HZ, coloration_metrics};
use crate::easy_mode::{Content, RendererChain, RoomClass};
use crate::equal_loudness::{HptfTargetPolicy, Iso226Error, Presentation};
use crate::externalization::{EXT_TEMPLATE_LIMITED_DRY_GATE, baumgartner_majdak_externalization};
use crate::fft::{Complex, FftPlan};
use crate::plus::{PlusCfg, PlusProfile};
use crate::room::{RoomGeometry, RoomPreset, RoomQuality, image_sources_3d};
use crate::scattering::{SnowmanGeom, snowman_hrtf};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, OnceLock};

/// Fixture sample rate, Hz. Matches the Plus renderer's native rate.
pub const FIXTURE_SAMPLE_RATE_HZ: u32 = 48_000;
/// Fixture FFT/IR length, samples (85.3 ms at 48 kHz). The externalization
/// model's 80 ms early-reflection window fits inside it.
pub const FIXTURE_SAMPLES: usize = 4_096;
/// Fixture source azimuth, degrees (positive left). The production front-left
/// slot and the externalization model's default template direction.
pub const FIXTURE_AZIMUTH_DEG: f64 = 30.0;
/// Fixture source elevation, degrees.
pub const FIXTURE_ELEVATION_DEG: f64 = 0.0;
/// Fixture source distance, metres (the production renderer's default).
pub const FIXTURE_DISTANCE_M: f64 = 2.0;
/// Common causal pre-delay, seconds. The direct impulse sits at 2 ms so the
/// inverse FFT never wraps a negative-time component.
pub const FIXTURE_PRE_DELAY_S: f64 = 0.002;
/// Speed of sound used by the fixture, m/s (20 C, matching `PlusCfg`).
pub const SPEED_OF_SOUND_M_S: f64 = 343.0;
/// Coloration analysis grid points across 50 Hz-21 kHz.
pub const COLORATION_GRID_POINTS: usize = 1_025;
/// Frequency knots used to evaluate a reflection tap's head-related transfer
/// function. The direct path is evaluated on every FFT bin; a reflection's
/// angle-dependent spectrum is interpolated between these knots, which keeps
/// the fixture cheap without changing its delays, levels or broadband cues.
const TAP_KNOTS: usize = 33;

/// Peak-coloration ranking tolerance, dB. A candidate at or above this Boren
/// peak error scores 0 on the coloration term. This is a *ranking* tolerance,
/// deliberately looser than the module's [`crate::coloration::PEAK_ERROR_LIMIT_DB`]
/// transparency gate (0.15 dB).
pub const COLORATION_PEAK_TOLERANCE_DB: f64 = 1.0;
/// ERB-coloration ranking tolerance, dB.
pub const COLORATION_ERB_TOLERANCE_DB: f64 = 1.5;
/// Broadband-coloration ranking tolerance, dB.
pub const COLORATION_BROADBAND_TOLERANCE_DB: f64 = 1.0;
/// Loudness-compensation-error ranking tolerance, dB.
pub const LOUDNESS_TOLERANCE_DB: f64 = 2.0;
/// RT60 ranking tolerance as a natural-log ratio (`ln 1.5`: a factor 1.5).
pub const RT60_LOG_TOLERANCE: f64 = 0.405_465_108_163_439_6;
/// DRR ranking tolerance, dB outside the target band.
pub const DRR_TOLERANCE_DB: f64 = 6.0;
/// DRR cap for a chain with no reflections, dB. Only reached by an anechoic
/// candidate, which the Easy Mode mapper never selects for content listening.
pub const DRR_NO_REFLECTION_CAP_DB: f64 = 60.0;

/// Sabotage switch (test builds only): drop the ranker and keep the
/// declaration order. See the module docs.
pub const SABOTAGE: &str = "ABRAS_SABOTAGE_EASY_PREFERENCE";

#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

#[cfg(test)]
fn sabotage() -> bool {
    sabotage_flag_value(std::env::var(SABOTAGE).ok().as_deref())
}

#[cfg(not(test))]
fn sabotage() -> bool {
    false
}

/// One chain candidate Easy Mode may choose.
///
/// `id` uses the same vocabulary as the measured-IR candidates
/// (`preset/control-room`, `preset/theater-stage`), so a later wave can join
/// the two lists without a translation table. The id is also the deterministic
/// tie-break key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainCandidate {
    /// Stable identifier; exact score ties are broken by ascending id.
    pub id: String,
    /// Plus acoustic profile carried by the chain.
    pub profile: PlusProfile,
    /// Virtual room preset the chain synthesizes.
    pub room_preset: RoomPreset,
    /// Renderer chain (architecture, held fixed by the content/room rule).
    pub chain: RendererChain,
    /// Wave-solver fidelity tier (held fixed by the chain).
    pub room_quality: RoomQuality,
    /// Whether the 2.0 -> surround upmixer runs (held fixed by the content).
    pub upmix: bool,
}

impl ChainCandidate {
    /// Human-readable candidate name, e.g. `Studio + Control Room (BS.1116)`.
    #[must_use]
    pub fn label(&self) -> String {
        format!(
            "{} + {}",
            self.profile.display_name(),
            self.room_preset.label()
        )
    }
}

/// The targets a candidate is scored against.
///
/// Both values are the *documented engineering priors* already used by Easy
/// Mode, expressed as acoustic targets rather than preset ids:
/// [`crate::easy_mode::room_preset_for`] selects the 0.25 s control room for
/// non-film content in small/medium rooms and the 0.42 s stage for film or a
/// large room. The DRR bands are the tree's own Plus gates: `Studio` must stay
/// at or above +7 dB (`plus.rs` `fc_iacc_and_drr`) and `Cinema` at or above
/// +3.5 dB below the Studio value. They are not new psychoacoustic targets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProxyTargets {
    /// Target broadband RT60, seconds.
    pub rt60_s: f64,
    /// Target DRR band `[lo, hi]`, dB.
    pub drr_band_db: [f64; 2],
}

impl ProxyTargets {
    /// Targets for a content answer and room class.
    #[must_use]
    pub fn for_content(content: Content, room: RoomClass) -> Self {
        let rt60_s = match (content, room) {
            (Content::Movies, _) | (_, RoomClass::Large) => 0.42,
            _ => 0.25,
        };
        let drr_band_db = match content {
            Content::Movies => [3.5, 8.0],
            Content::Games | Content::Music => [7.0, 15.0],
        };
        Self {
            rt60_s,
            drr_band_db,
        }
    }

    fn validate(self) -> Result<(), PreferenceError> {
        if !self.rt60_s.is_finite() || self.rt60_s <= 0.0 {
            return Err(PreferenceError::InvalidTarget {
                field: "rt60_s",
                value: self.rt60_s,
            });
        }
        let [lo, hi] = self.drr_band_db;
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(PreferenceError::InvalidTarget {
                field: "drr_band_db",
                value: lo,
            });
        }
        Ok(())
    }
}

/// Everything measured for one candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateProxies {
    /// The candidate these measurements belong to.
    pub candidate: ChainCandidate,
    /// Boren coloration of the fixture response against the direct-only head.
    pub coloration: ColorationMetrics,
    /// RMS low-frequency deviation from the loudspeaker-matched ISO 226
    /// target, dB (0 = matches the flat diffuse-field target).
    pub loudness_error_db: f64,
    /// Baumgartner-Majdak externalization score in `[0, 1]`.
    pub externalization_score: f64,
    /// `externalization_score - EXT_TEMPLATE_LIMITED_DRY_GATE`; positive means
    /// above the template-limited dry gate.
    pub externalization_margin: f64,
    /// The preset's documented broadband RT60, seconds.
    pub measured_rt60_s: f64,
    /// The content/room target RT60 this candidate was compared to, seconds.
    pub target_rt60_s: f64,
    /// DRR readout of the candidate's Plus configuration, dB. `None` for an
    /// anechoic chain, which makes no DRR claim.
    pub drr_db: Option<f64>,
    /// Diagnostic: early-reflection direct-to-reverberant ratio measured on the
    /// synthetic BRIR, dB. Not scored (the model readout above is the engine's
    /// own DRR statement); carried so a reviewer can see the fixture's physics.
    pub measured_early_drr_db: f64,
    /// Target DRR band this candidate was compared to, dB.
    pub drr_band_db: [f64; 2],
}

/// Normalized sub-scores in `[0, 1]`, higher is better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubScores {
    /// Boren coloration term.
    pub coloration: f64,
    /// ISO 226 loudness-compensation term.
    pub loudness: f64,
    /// Externalization term.
    pub externalization: f64,
    /// Room decay/DRR term.
    pub room: f64,
}

/// One ranked candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct RankedCandidate {
    /// Candidate identity and held-fixed architecture.
    pub candidate: ChainCandidate,
    /// The measurements the score was computed from.
    pub proxies: CandidateProxies,
    /// Weighted total in `[0, 1]`.
    pub score: f64,
    /// Per-proxy normalized terms.
    pub sub_scores: SubScores,
}

/// The full preference ordering and its plain-language provenance row.
#[derive(Clone, Debug, PartialEq)]
pub struct PreferenceRanking {
    /// Candidates ordered best first; exact ties by ascending id.
    pub ranked: Vec<RankedCandidate>,
    /// Plain-language row naming the winner, the measured numbers and the
    /// runner-up.
    pub provenance: String,
}

impl PreferenceRanking {
    /// The winning candidate.
    ///
    /// # Panics
    ///
    /// Panics only if constructed with an empty list, which
    /// [`rank_candidates`] rejects.
    #[must_use]
    pub fn winner(&self) -> &RankedCandidate {
        &self.ranked[0]
    }

    /// The runner-up, when at least two candidates were ranked.
    #[must_use]
    pub fn runner_up(&self) -> Option<&RankedCandidate> {
        self.ranked.get(1)
    }
}

/// Scoring weights for one content intent.
///
/// Critical listening (games, music) weights fidelity to the dry reference;
/// film weights the room target, because the documented film intent is the
/// wider cinematic stage. The weights sum to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreferenceWeights {
    /// Boren coloration weight.
    pub coloration: f64,
    /// ISO 226 loudness-compensation weight.
    pub loudness: f64,
    /// Externalization weight.
    pub externalization: f64,
    /// Room decay/DRR weight.
    pub room: f64,
}

impl PreferenceWeights {
    /// Games/music: critical listening, dry-reference fidelity first, with the
    /// largest weight on the room target because a 0.42 s stage chosen for a
    /// 0.25 s room is the most audible mismatch in the set.
    pub const CRITICAL: Self = Self {
        coloration: 0.30,
        loudness: 0.15,
        externalization: 0.15,
        room: 0.40,
    };
    /// Movies: the cinematic stage, room target first.
    pub const CINEMA: Self = Self {
        coloration: 0.20,
        loudness: 0.15,
        externalization: 0.20,
        room: 0.45,
    };

    /// Weights for a content answer.
    #[must_use]
    pub fn for_content(content: Content) -> Self {
        match content {
            Content::Games | Content::Music => Self::CRITICAL,
            Content::Movies => Self::CINEMA,
        }
    }

    #[cfg(test)]
    fn total(self) -> f64 {
        self.coloration + self.loudness + self.externalization + self.room
    }
}

/// Why the preference ranker could not produce an ordering.
#[derive(Clone, Debug, PartialEq)]
pub enum PreferenceError {
    /// No candidates were supplied.
    NoCandidates,
    /// Two candidates share an id, so the tie-break is not deterministic.
    DuplicateId(String),
    /// A target is non-finite or out of range.
    InvalidTarget { field: &'static str, value: f64 },
    /// A measured proxy is non-finite.
    NonFinite {
        candidate: String,
        field: &'static str,
    },
    /// A measured proxy is outside its defined range.
    OutOfRange {
        candidate: String,
        field: &'static str,
        value: f64,
    },
    /// The Boren coloration model rejected the fixture spectrum.
    Coloration { candidate: String, reason: String },
    /// The ISO 226 target policy rejected a fixture knot.
    Iso226 { candidate: String, reason: String },
}

impl fmt::Display for PreferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCandidates => write!(
                f,
                "perceptual preference: no candidate chains were supplied; cannot rank"
            ),
            Self::DuplicateId(id) => write!(
                f,
                "perceptual preference: candidate id `{id}` appears more than once, so the \
                 deterministic tie-break would not be well defined"
            ),
            Self::InvalidTarget { field, value } => write!(
                f,
                "perceptual preference: target `{field}` = {value} is not a usable value"
            ),
            Self::NonFinite { candidate, field } => write!(
                f,
                "perceptual preference: candidate `{candidate}` has a non-finite `{field}`"
            ),
            Self::OutOfRange {
                candidate,
                field,
                value,
            } => write!(
                f,
                "perceptual preference: candidate `{candidate}` has `{field}` = {value} outside \
                 its defined range"
            ),
            Self::Coloration { candidate, reason } => write!(
                f,
                "perceptual preference: Boren coloration failed for candidate `{candidate}`: \
                 {reason}"
            ),
            Self::Iso226 { candidate, reason } => write!(
                f,
                "perceptual preference: ISO 226 target policy failed for candidate \
                 `{candidate}`: {reason}"
            ),
        }
    }
}

impl std::error::Error for PreferenceError {}

/// Measure one candidate on the deterministic fixture.
///
/// The fixture is generated from the candidate's own declared parameters
/// (profile, room preset); no filesystem, clock or RNG is read.
///
/// # Errors
///
/// [`PreferenceError`] when the targets are invalid, the candidate's preset
/// geometry cannot be read, or a perceptual model rejects the fixture.
pub fn measure_candidate(
    candidate: &ChainCandidate,
    targets: ProxyTargets,
) -> Result<CandidateProxies, PreferenceError> {
    targets.validate()?;
    let fixture = Fixture::build(candidate)?;

    let measured_db = fixture.magnitude_db(&fixture.full_l);
    let direct_db = fixture.magnitude_db(&fixture.direct_l);
    let coloration =
        coloration_metrics(&fixture.grid_hz, &measured_db, &direct_db).map_err(|error| {
            PreferenceError::Coloration {
                candidate: candidate.id.clone(),
                reason: error.to_string(),
            }
        })?;

    let loudness_error_db =
        loudness_error_db(&fixture.grid_hz, &measured_db, &direct_db).map_err(|error| {
            PreferenceError::Iso226 {
                candidate: candidate.id.clone(),
                reason: error.to_string(),
            }
        })?;

    let report =
        baumgartner_majdak_externalization(&fixture.ir_l, &fixture.ir_r, FIXTURE_SAMPLE_RATE_HZ);
    if !report.score.is_finite() {
        return Err(PreferenceError::NonFinite {
            candidate: candidate.id.clone(),
            field: "externalization_score",
        });
    }
    let externalization_score = report.score.clamp(0.0, 1.0);
    let externalization_margin = externalization_score - EXT_TEMPLATE_LIMITED_DRY_GATE;

    let geometry = RoomGeometry::from_preset(candidate.room_preset);
    let measured_rt60_s = geometry.target_rt60_s;
    let drr_db = PlusCfg::from_profile(candidate.profile).estimated_center_drr_db();
    let measured_early_drr_db = measured_early_drr_db(&fixture.ir_l, &fixture.ir_r);

    Ok(CandidateProxies {
        candidate: candidate.clone(),
        coloration,
        loudness_error_db,
        externalization_score,
        externalization_margin,
        measured_rt60_s,
        target_rt60_s: targets.rt60_s,
        drr_db,
        measured_early_drr_db,
        drr_band_db: targets.drr_band_db,
    })
}

/// Rank measured candidates for a content answer.
///
/// Higher is better. Exact ties are broken by ascending candidate id, so the
/// ordering is total and deterministic. With [`SABOTAGE`] set the ranker is
/// dropped and the input order is returned unchanged (test builds only).
///
/// # Errors
///
/// [`PreferenceError`] when the list is empty, ids are duplicated, a proxy is
/// non-finite or out of range, or the targets are unusable.
pub fn rank_candidates(
    content: Content,
    candidates: &[CandidateProxies],
) -> Result<PreferenceRanking, PreferenceError> {
    if candidates.is_empty() {
        return Err(PreferenceError::NoCandidates);
    }
    let mut seen = std::collections::BTreeSet::new();
    for proxies in candidates {
        if !seen.insert(proxies.candidate.id.as_str()) {
            return Err(PreferenceError::DuplicateId(proxies.candidate.id.clone()));
        }
        validate_proxies(proxies)?;
    }
    let weights = PreferenceWeights::for_content(content);
    let mut ranked: Vec<RankedCandidate> = candidates
        .iter()
        .map(|proxies| score_candidate(proxies, weights))
        .collect::<Result<_, _>>()?;

    if !sabotage() {
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.candidate.id.cmp(&b.candidate.id))
        });
    }

    let provenance = provenance_row(&ranked);
    Ok(PreferenceRanking { ranked, provenance })
}

/// Generate the room-chain candidates for a plan and rank them.
///
/// The profile, renderer chain, quality tier and upmix choice are held fixed
/// (they are architecture/content-intent decisions, and the proxy set cannot
/// defend a profile preference — see the module docs). The room-preset
/// alternatives are the two content presets; `objective_preset` is placed
/// first so the sabotage fallback is the documented objective rule.
///
/// # Errors
///
/// [`PreferenceError`] from [`measure_candidate`] or [`rank_candidates`].
#[allow(clippy::too_many_arguments)]
pub fn preference_for_plan(
    content: Content,
    room: RoomClass,
    profile: PlusProfile,
    chain: RendererChain,
    room_quality: RoomQuality,
    upmix: bool,
    objective_preset: RoomPreset,
) -> Result<PreferenceRanking, PreferenceError> {
    // A plan is re-derived on every wizard answer and every GUI refresh; the
    // fixture is deterministic, so one ranking per unique input is reused.
    let key = format!(
        "{content:?}|{room:?}|{profile:?}|{chain:?}|{room_quality:?}|{upmix}|{objective_preset:?}|{}",
        sabotage()
    );
    let cache = RANKING_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().ok().and_then(|cache| cache.get(&key).cloned()) {
        return Ok(hit);
    }

    let targets = ProxyTargets::for_content(content, room);
    let alternatives = room_preset_candidates(objective_preset);
    let measured: Vec<CandidateProxies> = alternatives
        .into_iter()
        .map(|room_preset| {
            let candidate = ChainCandidate {
                id: format!("preset/{}", room_preset.as_str()),
                profile,
                room_preset,
                chain,
                room_quality,
                upmix,
            };
            measure_candidate(&candidate, targets)
        })
        .collect::<Result<_, _>>()?;
    let mut ranking = rank_candidates(content, &measured)?;
    ranking.provenance = format!(
        "content={}, room={} -> {}",
        content.label(),
        room.label(),
        ranking.provenance
    );
    if let Ok(mut cache) = cache.lock() {
        cache.insert(key, ranking.clone());
    }
    Ok(ranking)
}

/// One ranking per unique plan input, in-process. Deterministic inputs, so a
/// hit is identical to a recomputation; the sabotage flag is part of the key
/// so a dropped ranker is never served a cached measurement.
static RANKING_CACHE: OnceLock<Mutex<HashMap<String, PreferenceRanking>>> = OnceLock::new();

/// The room presets ranked for content listening, objective preset first.
fn room_preset_candidates(objective_preset: RoomPreset) -> Vec<RoomPreset> {
    let alternative = match objective_preset {
        RoomPreset::ControlRoom => RoomPreset::TheaterStage,
        RoomPreset::TheaterStage | RoomPreset::Anechoic => RoomPreset::ControlRoom,
    };
    if alternative == objective_preset {
        vec![objective_preset]
    } else {
        vec![objective_preset, alternative]
    }
}

fn score_candidate(
    proxies: &CandidateProxies,
    weights: PreferenceWeights,
) -> Result<RankedCandidate, PreferenceError> {
    let sub_scores = SubScores {
        coloration: coloration_score(&proxies.coloration),
        loudness: unit_penalty(proxies.loudness_error_db, LOUDNESS_TOLERANCE_DB),
        externalization: proxies.externalization_score.clamp(0.0, 1.0),
        room: 0.5 * rt60_score(proxies.measured_rt60_s, proxies.target_rt60_s)
            + 0.5 * drr_score(proxies.drr_db, proxies.drr_band_db),
    };
    let score = weights.coloration * sub_scores.coloration
        + weights.loudness * sub_scores.loudness
        + weights.externalization * sub_scores.externalization
        + weights.room * sub_scores.room;
    if !score.is_finite() {
        return Err(PreferenceError::NonFinite {
            candidate: proxies.candidate.id.clone(),
            field: "score",
        });
    }
    Ok(RankedCandidate {
        candidate: proxies.candidate.clone(),
        proxies: proxies.clone(),
        score: score.clamp(0.0, 1.0),
        sub_scores,
    })
}

fn validate_proxies(proxies: &CandidateProxies) -> Result<(), PreferenceError> {
    let id = &proxies.candidate.id;
    let finite = |field: &'static str, value: f64| -> Result<(), PreferenceError> {
        if value.is_finite() {
            Ok(())
        } else {
            Err(PreferenceError::NonFinite {
                candidate: id.clone(),
                field,
            })
        }
    };
    finite("coloration.peak_error_db", proxies.coloration.peak_error_db)?;
    finite(
        "coloration.notch_error_db",
        proxies.coloration.notch_error_db,
    )?;
    finite("coloration.erb_error_db", proxies.coloration.erb_error_db)?;
    finite(
        "coloration.broadband_error_db",
        proxies.coloration.broadband_error_db,
    )?;
    finite("loudness_error_db", proxies.loudness_error_db)?;
    finite("externalization_score", proxies.externalization_score)?;
    finite("externalization_margin", proxies.externalization_margin)?;
    finite("measured_rt60_s", proxies.measured_rt60_s)?;
    finite("target_rt60_s", proxies.target_rt60_s)?;
    finite("measured_early_drr_db", proxies.measured_early_drr_db)?;
    if let Some(drr) = proxies.drr_db {
        finite("drr_db", drr)?;
    }
    if proxies.loudness_error_db < 0.0 {
        return Err(PreferenceError::OutOfRange {
            candidate: id.clone(),
            field: "loudness_error_db",
            value: proxies.loudness_error_db,
        });
    }
    if !(0.0..=1.0).contains(&proxies.externalization_score) {
        return Err(PreferenceError::OutOfRange {
            candidate: id.clone(),
            field: "externalization_score",
            value: proxies.externalization_score,
        });
    }
    if proxies.measured_rt60_s <= 0.0 || proxies.target_rt60_s <= 0.0 {
        return Err(PreferenceError::OutOfRange {
            candidate: id.clone(),
            field: "rt60_s",
            value: proxies.measured_rt60_s,
        });
    }
    let [lo, hi] = proxies.drr_band_db;
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Err(PreferenceError::InvalidTarget {
            field: "drr_band_db",
            value: lo,
        });
    }
    Ok(())
}

fn coloration_score(metrics: &ColorationMetrics) -> f64 {
    let peak = unit_penalty(metrics.peak_error_db, COLORATION_PEAK_TOLERANCE_DB);
    let erb = unit_penalty(metrics.erb_error_db, COLORATION_ERB_TOLERANCE_DB);
    let broadband = unit_penalty(
        metrics.broadband_error_db.abs(),
        COLORATION_BROADBAND_TOLERANCE_DB,
    );
    (peak + erb + broadband) / 3.0
}

/// `1` at zero error, linearly down to `0` at `tolerance`.
fn unit_penalty(error: f64, tolerance: f64) -> f64 {
    if !error.is_finite() || tolerance <= 0.0 {
        return 0.0;
    }
    (1.0 - error / tolerance).clamp(0.0, 1.0)
}

fn rt60_score(measured_s: f64, target_s: f64) -> f64 {
    if !measured_s.is_finite() || !target_s.is_finite() || measured_s <= 0.0 || target_s <= 0.0 {
        return 0.0;
    }
    unit_penalty((measured_s / target_s).ln().abs(), RT60_LOG_TOLERANCE)
}

fn drr_score(drr_db: Option<f64>, band_db: [f64; 2]) -> f64 {
    let Some(drr_db) = drr_db else {
        // An anechoic chain makes no DRR claim; do not invent one. It is not a
        // content-preset candidate, and if it is ranked it is neither rewarded
        // nor punished on this term.
        return 1.0;
    };
    let [lo, hi] = band_db;
    let distance = if drr_db < lo {
        lo - drr_db
    } else if drr_db > hi {
        drr_db - hi
    } else {
        0.0
    };
    unit_penalty(distance, DRR_TOLERANCE_DB)
}

fn provenance_row(ranked: &[RankedCandidate]) -> String {
    let winner = &ranked[0];
    let p = &winner.proxies;
    let mut row = format!(
        "chose {}: perceptual score {:.2} (coloration {:.2} dB peak / {:.2} dB ERB, \
         loudness-compensation error {:.2} dB, externalization margin {:+.2}, RT60 {:.2} s vs \
         {:.2} s target, DRR {} in {:+.1}..{:+.1} dB)",
        winner.candidate.label(),
        winner.score,
        p.coloration.peak_error_db,
        p.coloration.erb_error_db,
        p.loudness_error_db,
        p.externalization_margin,
        p.measured_rt60_s,
        p.target_rt60_s,
        drr_text(p.drr_db),
        p.drr_band_db[0],
        p.drr_band_db[1],
    );
    if let Some(runner) = ranked.get(1) {
        let r = &runner.proxies;
        row.push_str(&format!(
            "; runner-up {} scored {:.2} (coloration {:.2} dB peak / {:.2} dB ERB, \
             externalization margin {:+.2}, RT60 {:.2} s vs {:.2} s target)",
            runner.candidate.label(),
            runner.score,
            r.coloration.peak_error_db,
            r.coloration.erb_error_db,
            r.externalization_margin,
            r.measured_rt60_s,
            r.target_rt60_s,
        ));
    }
    row
}

fn drr_text(drr_db: Option<f64>) -> String {
    match drr_db {
        Some(value) => format!("{value:+.1} dB"),
        None => "no room (anechoic)".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Deterministic fixture.
// ---------------------------------------------------------------------------

/// Direct-path head response for the fixed fixture geometry, computed once per
/// process (it does not depend on the candidate).
struct DirectHeadSpectra {
    left: Vec<Complex>,
    right: Vec<Complex>,
}

static DIRECT_HEAD: OnceLock<DirectHeadSpectra> = OnceLock::new();

fn direct_head_spectra() -> &'static DirectHeadSpectra {
    DIRECT_HEAD.get_or_init(|| {
        let n = FIXTURE_SAMPLES;
        let bins = n / 2 + 1;
        let bin_hz = f64::from(FIXTURE_SAMPLE_RATE_HZ) / n as f64;
        let head = SnowmanGeom::default();
        let mut left = vec![Complex::ZERO; bins];
        let mut right = vec![Complex::ZERO; bins];
        for (k, (left_bin, right_bin)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
            let f = k as f64 * bin_hz;
            if k == 0 {
                *left_bin = Complex::ONE;
                *right_bin = Complex::ONE;
                continue;
            }
            *left_bin = snowman_hrtf(
                f,
                head,
                FIXTURE_AZIMUTH_DEG,
                FIXTURE_ELEVATION_DEG,
                FIXTURE_DISTANCE_M,
                1.0,
                SPEED_OF_SOUND_M_S,
                true,
            );
            *right_bin = snowman_hrtf(
                f,
                head,
                FIXTURE_AZIMUTH_DEG,
                FIXTURE_ELEVATION_DEG,
                FIXTURE_DISTANCE_M,
                -1.0,
                SPEED_OF_SOUND_M_S,
                true,
            );
        }
        DirectHeadSpectra { left, right }
    })
}

/// One reflection tap's angle-dependent head response, sampled on a coarse
/// log-frequency knot grid and linearly interpolated per FFT bin.
struct TapHeadSpectra {
    left: Vec<Complex>,
    right: Vec<Complex>,
}

impl TapHeadSpectra {
    fn at(&self, freq_hz: f64) -> (Complex, Complex) {
        let lo_hz = 20.0_f64;
        let hi_hz = 20_000.0_f64;
        let step = (hi_hz / lo_hz).ln() / (TAP_KNOTS - 1) as f64;
        let position = (freq_hz.clamp(lo_hz, hi_hz) / lo_hz).ln() / step;
        let lo = (position.floor() as usize).min(TAP_KNOTS - 1);
        let hi = (lo + 1).min(TAP_KNOTS - 1);
        let t = (position - lo as f64).clamp(0.0, 1.0);
        let lerp = |a: Complex, b: Complex| -> Complex {
            Complex::new(a.re * (1.0 - t) + b.re * t, a.im * (1.0 - t) + b.im * t)
        };
        (
            lerp(self.left[lo], self.left[hi]),
            lerp(self.right[lo], self.right[hi]),
        )
    }
}

fn tap_head_spectra(tap: &crate::room::ImageSourceTap) -> TapHeadSpectra {
    let head = SnowmanGeom::default();
    let mut left = Vec::with_capacity(TAP_KNOTS);
    let mut right = Vec::with_capacity(TAP_KNOTS);
    for j in 0..TAP_KNOTS {
        let t = j as f64 / (TAP_KNOTS - 1) as f64;
        let f = 20.0_f64 * (20_000.0_f64 / 20.0).powf(t);
        left.push(snowman_hrtf(
            f,
            head,
            tap.az_deg,
            tap.el_deg,
            tap.dist_m,
            1.0,
            SPEED_OF_SOUND_M_S,
            true,
        ));
        right.push(snowman_hrtf(
            f,
            head,
            tap.az_deg,
            tap.el_deg,
            tap.dist_m,
            -1.0,
            SPEED_OF_SOUND_M_S,
            true,
        ));
    }
    TapHeadSpectra { left, right }
}

struct TapFixture {
    gain: f64,
    delay_s: f64,
    head: TapHeadSpectra,
}

struct Fixture {
    /// Left-ear fixture BRIR.
    ir_l: Vec<f64>,
    /// Right-ear fixture BRIR.
    ir_r: Vec<f64>,
    /// Full-response left-ear spectrum.
    full_l: Vec<Complex>,
    /// Direct-only left-ear spectrum (the coloration target).
    direct_l: Vec<Complex>,
    /// Analysis grid, Hz.
    grid_hz: Vec<f64>,
    /// FFT bin spacing, Hz.
    bin_hz: f64,
}

impl Fixture {
    fn build(candidate: &ChainCandidate) -> Result<Self, PreferenceError> {
        let n = FIXTURE_SAMPLES;
        let plan = FftPlan::new(n);
        let bins = n / 2 + 1;
        let bin_hz = f64::from(FIXTURE_SAMPLE_RATE_HZ) / n as f64;
        let geometry = RoomGeometry::from_preset(candidate.room_preset);
        let cfg = PlusCfg::from_profile(candidate.profile);
        let listener = geometry.listener_m;
        let az = FIXTURE_AZIMUTH_DEG.to_radians();
        let source = [
            listener[0] + FIXTURE_DISTANCE_M * az.cos(),
            listener[1] + FIXTURE_DISTANCE_M * az.sin(),
            listener[2],
        ];
        let taps = image_sources_3d(&geometry, source, SPEED_OF_SOUND_M_S, 1);
        // The direct path is identical for every candidate at this fixture
        // geometry, so its frequency-dependent head response is computed once
        // per process. Only the profile/room terms vary per candidate.
        let direct = direct_head_spectra();
        let tap_data: Vec<TapFixture> = taps
            .iter()
            .filter_map(|tap| {
                let spread = (FIXTURE_DISTANCE_M / tap.dist_m.max(0.05)).min(1.0);
                let gain = tap.band_reflection_amp(5) * cfg.externalize * spread;
                (gain > 0.0).then(|| TapFixture {
                    gain,
                    delay_s: tap.delay_s,
                    head: tap_head_spectra(tap),
                })
            })
            .collect();
        let mut full_l = vec![Complex::ZERO; bins];
        let mut full_r = vec![Complex::ZERO; bins];
        let mut direct_l = vec![Complex::ZERO; bins];
        let mut direct_r = vec![Complex::ZERO; bins];
        for k in 0..bins {
            let f = k as f64 * bin_hz;
            let direct_phase =
                Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * f * FIXTURE_PRE_DELAY_S);
            let direct_l_bin = direct.left[k].mul(direct_phase);
            let direct_r_bin = direct.right[k].mul(direct_phase);
            direct_l[k] = direct_l_bin;
            direct_r[k] = direct_r_bin;
            let mut sum_l = direct_l_bin;
            let mut sum_r = direct_r_bin;
            for tap in &tap_data {
                let (tap_l, tap_r) = tap.head.at(f);
                let phase = Complex::from_polar(
                    tap.gain,
                    -2.0 * std::f64::consts::PI * f * (FIXTURE_PRE_DELAY_S + tap.delay_s),
                );
                sum_l = sum_l.add(tap_l.mul(phase));
                sum_r = sum_r.add(tap_r.mul(phase));
            }
            // The profile's bass trim is a first-order low shelf at 340 Hz in
            // PlusCfg. Apply its magnitude to the fixture spectrum; coloration
            // and the ISO 226 term both read magnitude only.
            let trim_db = cfg.bass_trim_db / (1.0 + (f / 340.0).powi(2));
            let trim = 10.0_f64.powf(trim_db / 20.0);
            full_l[k] = sum_l.scale(trim);
            full_r[k] = sum_r.scale(trim);
        }

        let mut scratch = vec![Complex::ZERO; n];
        let mut ir_l = vec![0.0_f64; n];
        let mut ir_r = vec![0.0_f64; n];
        plan.irfft(&full_l, &mut scratch, &mut ir_l);
        plan.irfft(&full_r, &mut scratch, &mut ir_r);

        let grid_hz = log_grid();
        Ok(Self {
            ir_l,
            ir_r,
            full_l,
            direct_l,
            grid_hz,
            bin_hz,
        })
    }

    fn magnitude_db(&self, bins: &[Complex]) -> Vec<f64> {
        self.grid_hz
            .iter()
            .map(|&f| magnitude_db_at(bins, f, self.bin_hz))
            .collect()
    }
}

fn log_grid() -> Vec<f64> {
    let points = COLORATION_GRID_POINTS;
    (0..points)
        .map(|index| {
            let t = index as f64 / (points - 1) as f64;
            F_LOW_HZ * (F_HIGH_HZ / F_LOW_HZ).powf(t)
        })
        .collect()
}

fn magnitude_db_at(bins: &[Complex], freq_hz: f64, bin_hz: f64) -> f64 {
    let position = (freq_hz / bin_hz).clamp(0.0, (bins.len() - 1) as f64);
    let lo = position.floor() as usize;
    let hi = (lo + 1).min(bins.len() - 1);
    let t = position - lo as f64;
    let mag = bins[lo].norm() * (1.0 - t) + bins[hi].norm() * t;
    20.0 * mag.max(1e-12).log10()
}

/// RMS deviation of the fixture's low-frequency balance from the
/// loudspeaker-matched ISO 226 target, relative to the direct-only head.
///
/// The engine's binaural/room rendering reproduces the loudspeaker's eardrum
/// signals, so the correct target basis is
/// [`crate::equal_loudness::TargetBasis::FlatDiffuseField`]; an added +6 dB
/// shelf would double the low-frequency energy. The playback and reference
/// levels are the same (70 phon), so the level-dependent compensation is
/// identically zero. The direct-only head response is subtracted first: the
/// raw snowman HRTF has its own low-frequency shape, and only the *chain's*
/// deviation from that head (bass trim plus room loading, normalised to
/// 200-400 Hz) is a property the ranker is judging.
fn loudness_error_db(
    grid_hz: &[f64],
    measured_db: &[f64],
    direct_db: &[f64],
) -> Result<f64, Iso226Error> {
    let policy =
        HptfTargetPolicy::from_presentation(Presentation::BinauralLoudspeakerMatched, 70.0, 70.0)?;
    let norm_lo = grid_hz.partition_point(|&f| f < 200.0);
    let norm_hi = grid_hz.partition_point(|&f| f <= 400.0);
    if norm_lo >= norm_hi {
        return Ok(0.0);
    }
    let deviation: Vec<f64> = measured_db
        .iter()
        .zip(direct_db)
        .map(|(measured, direct)| measured - direct)
        .collect();
    let mean = deviation[norm_lo..norm_hi].iter().sum::<f64>() / (norm_hi - norm_lo) as f64;
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for (&f, &value) in grid_hz.iter().zip(&deviation) {
        if f > 250.0 {
            continue;
        }
        let target = policy.total_gain_db(f)?;
        let error = (value - mean) - target;
        sum_sq += error * error;
        count += 1;
    }
    if count == 0 {
        return Ok(0.0);
    }
    Ok((sum_sq / count as f64).sqrt())
}

/// Early-reflection direct-to-reverberant ratio measured on the fixture BRIR,
/// using the same windows as the externalization model: direct = 1 ms before
/// to 4 ms after the energy peak, reflections = 5-80 ms after it.
fn measured_early_drr_db(ir_l: &[f64], ir_r: &[f64]) -> f64 {
    let n = ir_l.len().min(ir_r.len());
    let fs = f64::from(FIXTURE_SAMPLE_RATE_HZ);
    let peak = (0..n)
        .max_by(|&a, &b| {
            let ea = ir_l[a] * ir_l[a] + ir_r[a] * ir_r[a];
            let eb = ir_l[b] * ir_l[b] + ir_r[b] * ir_r[b];
            ea.total_cmp(&eb)
        })
        .unwrap_or(0);
    let dir_lo = peak.saturating_sub((0.001 * fs) as usize);
    let dir_hi = (peak + (0.004 * fs) as usize).min(n);
    let refl_lo = (peak + (0.005 * fs) as usize).min(n);
    let refl_hi = (peak + (0.080 * fs) as usize).min(n);
    let energy = |lo: usize, hi: usize| -> f64 {
        (lo..hi)
            .map(|i| ir_l[i] * ir_l[i] + ir_r[i] * ir_r[i])
            .sum::<f64>()
    };
    let direct = energy(dir_lo, dir_hi).max(1e-30);
    let refl = energy(refl_lo, refl_hi);
    if refl <= 1e-18 {
        return DRR_NO_REFLECTION_CAP_DB;
    }
    10.0 * (direct / refl).log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coloration::coloration_metrics_flat;

    fn candidate(id: &str, preset: RoomPreset) -> ChainCandidate {
        ChainCandidate {
            id: id.to_string(),
            profile: PlusProfile::Studio,
            room_preset: preset,
            chain: RendererChain::Fdtd,
            room_quality: RoomQuality::Production,
            upmix: false,
        }
    }

    /// The discrimination leg: a candidate with a deliberate +10 dB Q=10 ringing
    /// peak must lose to the neutral candidate, even when the coloured one is
    /// declared first. `ABRAS_SABOTAGE_EASY_PREFERENCE=1` drops the ranker, so
    /// the coloured candidate keeps first place and this test goes red.
    #[test]
    fn a_deliberately_colored_candidate_loses_to_the_neutral_one() {
        // The neutral response is the direct-only fixture (Pure profile, no
        // room reflections, no bass trim): it measures ~0 coloration.
        let neutral_candidate = ChainCandidate {
            id: "preset/control-room".to_string(),
            profile: PlusProfile::Pure,
            room_preset: RoomPreset::Anechoic,
            chain: RendererChain::Gfdn,
            room_quality: RoomQuality::Preview,
            upmix: false,
        };
        let targets = ProxyTargets::for_content(Content::Music, RoomClass::Small);
        let neutral =
            measure_candidate(&neutral_candidate, targets).expect("neutral fixture measurement");
        assert!(
            neutral.coloration.peak_error_db < 0.05 && neutral.coloration.erb_error_db < 0.05,
            "the direct-only fixture must be neutral: peak {:.3} dB, ERB {:.3} dB",
            neutral.coloration.peak_error_db,
            neutral.coloration.erb_error_db
        );

        // A narrow +10 dB ring at 3 kHz (Q = 10: half-width ~0.05 in ln f),
        // the same deliberate defect the coloration conformance gate uses.
        let grid = log_grid();
        let ring: Vec<f64> = grid
            .iter()
            .map(|&f| {
                let x = (f / 3_000.0).ln() / 0.05;
                10.0 * (-0.5 * x * x).exp()
            })
            .collect();
        let colored_metrics =
            coloration_metrics_flat(&grid, &ring).expect("colored fixture spectrum");
        assert!(
            colored_metrics.peak_error_db > neutral.coloration.peak_error_db,
            "the colored fixture must measure more peak error: colored {:.3} dB vs neutral \
             {:.3} dB",
            colored_metrics.peak_error_db,
            neutral.coloration.peak_error_db
        );
        let mut colored = neutral.clone();
        colored.candidate.id = "preset/theater-stage".to_string();
        colored.candidate.room_preset = RoomPreset::TheaterStage;
        colored.coloration = colored_metrics;

        let ranking = rank_candidates(Content::Music, &[colored, neutral.clone()])
            .expect("ranking must accept the measured proxies");
        assert_eq!(
            ranking.winner().candidate.id,
            "preset/control-room",
            "the neutral candidate must win, got {} (colored score {:.3})",
            ranking.winner().candidate.label(),
            ranking
                .ranked
                .iter()
                .find(|r| r.candidate.id == "preset/theater-stage")
                .expect("colored candidate")
                .score
        );
        assert!(
            ranking.provenance.contains("runner-up"),
            "{}",
            ranking.provenance
        );
    }

    #[test]
    fn the_documented_room_prior_wins_for_every_content_and_room_answer() {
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
        for (content, room, objective) in cases {
            let profile = match content {
                Content::Movies => PlusProfile::Cinema,
                _ => PlusProfile::Studio,
            };
            let ranking = preference_for_plan(
                content,
                room,
                profile,
                RendererChain::Hybrid,
                RoomQuality::Production,
                content == Content::Movies,
                objective,
            )
            .unwrap_or_else(|error| panic!("{content:?}/{room:?}: {error}"));
            assert_eq!(
                ranking.winner().candidate.room_preset,
                objective,
                "{content:?}/{room:?}: ranker chose {} over the documented prior {}: {}",
                ranking.winner().candidate.label(),
                objective.label(),
                ranking.provenance
            );
        }
    }

    #[test]
    fn ranking_is_deterministic_and_ties_break_by_id() {
        let targets = ProxyTargets::for_content(Content::Music, RoomClass::Small);
        let a = measure_candidate(
            &candidate("preset/control-room", RoomPreset::ControlRoom),
            targets,
        )
        .expect("a");
        let b = measure_candidate(
            &candidate("preset/theater-stage", RoomPreset::TheaterStage),
            targets,
        )
        .expect("b");
        let first = rank_candidates(Content::Music, &[a.clone(), b.clone()]).expect("first");
        let second = rank_candidates(Content::Music, &[b.clone(), a.clone()]).expect("second");
        assert_eq!(
            first.ranked, second.ranked,
            "order must not affect the ranking"
        );
        assert_eq!(
            first.provenance, second.provenance,
            "provenance must be order-independent"
        );
        for ranked in &first.ranked {
            assert!(ranked.score.is_finite());
            assert!((0.0..=1.0).contains(&ranked.score));
            assert!(ranked.proxies.loudness_error_db.is_finite());
        }
    }

    #[test]
    fn provenance_names_the_winner_the_runner_up_and_the_measured_numbers() {
        let ranking = preference_for_plan(
            Content::Movies,
            RoomClass::Small,
            PlusProfile::Cinema,
            RendererChain::Hybrid,
            RoomQuality::Production,
            true,
            RoomPreset::TheaterStage,
        )
        .expect("movie ranking");
        let row = &ranking.provenance;
        for needle in [
            "content=movies",
            "chose",
            "runner-up",
            "coloration",
            "loudness-compensation",
            "externalization margin",
            "RT60",
            "DRR",
        ] {
            assert!(row.contains(needle), "provenance missing {needle:?}: {row}");
        }
        assert!(row.contains(&ranking.winner().candidate.label()));
        assert!(
            row.contains(
                &ranking
                    .runner_up()
                    .expect("two candidates")
                    .candidate
                    .label()
            )
        );
    }

    #[test]
    fn empty_duplicate_and_non_finite_inputs_are_loud() {
        assert_eq!(
            rank_candidates(Content::Music, &[]),
            Err(PreferenceError::NoCandidates)
        );
        let targets = ProxyTargets::for_content(Content::Music, RoomClass::Small);
        let mut a = measure_candidate(
            &candidate("preset/control-room", RoomPreset::ControlRoom),
            targets,
        )
        .expect("a");
        let b = a.clone();
        assert!(matches!(
            rank_candidates(Content::Music, &[a.clone(), b]),
            Err(PreferenceError::DuplicateId(_))
        ));
        a.loudness_error_db = f64::NAN;
        assert!(matches!(
            rank_candidates(Content::Music, &[a.clone()]),
            Err(PreferenceError::NonFinite {
                field: "loudness_error_db",
                ..
            })
        ));
        a.loudness_error_db = 0.0;
        a.externalization_score = 1.5;
        assert!(matches!(
            rank_candidates(Content::Music, &[a]),
            Err(PreferenceError::OutOfRange {
                field: "externalization_score",
                ..
            })
        ));
    }

    #[test]
    fn weights_sum_to_one() {
        for content in [Content::Games, Content::Music, Content::Movies] {
            let weights = PreferenceWeights::for_content(content);
            let sum = weights.total();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "{content:?} weights sum to {sum}"
            );
        }
    }

    #[test]
    fn externalization_margin_is_the_score_above_the_dry_gate() {
        let targets = ProxyTargets::for_content(Content::Music, RoomClass::Small);
        let proxies = measure_candidate(
            &candidate("preset/control-room", RoomPreset::ControlRoom),
            targets,
        )
        .expect("fixture measurement");
        assert!(
            (proxies.externalization_margin
                - (proxies.externalization_score - EXT_TEMPLATE_LIMITED_DRY_GATE))
                .abs()
                < 1e-12
        );
        assert!(
            proxies.coloration.peak_error_db.is_finite()
                && proxies.coloration.erb_error_db.is_finite()
        );
    }

    #[test]
    fn sabotage_requires_an_explicit_affirmative() {
        assert!(!sabotage_flag_value(None));
        assert!(!sabotage_flag_value(Some("0")));
        assert!(!sabotage_flag_value(Some("false")));
        assert!(!sabotage_flag_value(Some("")));
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
    }
}
