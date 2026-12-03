//! Room-parameter estimation and measurement selection for the Easy Mode
//! "best measurement" path.
//!
//! One mono impulse response in, the four descriptors the auto-selection
//! needs out: broadband RT60, a reverberation ratio, a room-size class, and a
//! confidence in `[0, 1]`. [`pick_measurement`] then ranks the available
//! measurements/presets for that estimate and the user's content class.
//!
//! # Method and references
//!
//! RT60 is the ISO 3382-1 T30: a least-squares fit of the Schroeder
//! energy-decay curve (EDC) between −5 dB and −35 dB, reported as
//! `RT60 = -60 / slope` (M. R. Schroeder, "New Method of Measuring
//! Reverberation Time," J. Acoust. Soc. Am. **37**, 409–412 (1965);
//! ISO 3382-1:2009, Annex A). The EDC itself is computed by
//! [`crate::room::decay::analyze_ir`], the noise-compensated Lundeby et al.
//! (1995) cross-point iteration with Chu (1978) noise subtraction — the same
//! estimator the room renderers use, so estimation and synthesis share one
//! decay model instead of two. When the record does not span the 35 dB T30
//! window (short or noisy capture), the Lundeby late-decay slope `T_late` is
//! used; a response whose energy is direct-path-only has no measurable decay
//! and is reported as `RT60 = 0`.
//!
//! # Reverberation ratio
//!
//! `reverberation_ratio` is the steady-state (reverberant) to direct energy
//! ratio
//!
//! ```text
//! r = E_rev / E_direct,
//! E_direct = Σ_{n=onset}^{onset+W} h²[n],
//! E_rev    = Σ_{n=onset}^{N} h²[n] − E_direct,
//! ```
//!
//! with `W = 2.5 ms` ([`DIRECT_WINDOW_S`]) and `onset` the first sample within
//! 20 dB of the peak — the same leading-edge rule
//! [`crate::room::decay::analyze_ir`] applies, so the split and the decay
//! analysis agree on where the response starts. `0` is anechoic; for a
//! single-slope exponential `exp(−6 ln10 · t / T60)` it reduces to
//! `1 / (e^{W/τ} − 1)` with `τ = T60 / (6 ln10)`. It is a linear power ratio,
//! not a dB quantity.
//!
//! # Size classes
//!
//! The thresholds are fixed constants derived from Sabine's
//! `RT60 = 0.161 V / (S α)` and the measured tables this crate already ships
//! (`crate::room::datasets`, reduced by the catalog to a 500 Hz–1 kHz mean):
//! the dEchorate rows the catalog calls `Small` span 0.16–0.21 s, the
//! `Medium` rows 0.32–0.58 s, and the single `Large` row is 0.74 s. The
//! presets bracket the split the same way: the 6 × 5 × 3 m `ControlRoom`
//! targets 0.25 s (`α ≈ 0.46` by Sabine) and the 12 × 9.5 × 5.2 m
//! `TheaterStage` targets 0.42 s (`α ≈ 0.50` by Sabine). Hence `Small`
//! ≤ 0.30 s (≤ ~100 m³, well damped), `Medium` 0.30–0.60 s (~100–600 m³),
//! `Large` > 0.60 s (> ~600 m³, hall/stage).
//!
//! # Best-measurement selection
//!
//! [`pick_measurement`] ranks the candidate measurements/presets for a room
//! estimate and a content class. Each candidate is scored in `[0, 1]` as
//!
//! ```text
//! score = RT60_WEIGHT      · 1 / (1 + |ln(candidate.T60 / estimate.T60)|)
//!       + SIZE_CLASS_WEIGHT · [same size class]
//!       + CONTENT_WEIGHT    · content_fit(content),
//! ```
//!
//! so an exact room and content match scores 1.0. Exact score ties are broken
//! by ascending candidate id, which makes a given candidate list deterministic.
//! The winner must lie within a factor [`MAX_RT60_RATIO`] (2×) of the estimated
//! RT60; otherwise the selection fails loudly instead of returning a distant
//! measurement. The list is supplied by the caller;
//! [`builtin_measurement_candidates`] seeds it from data already in the tree
//! (the dEchorate Table 5 rows in `crate::room::datasets` and the built-in
//! room presets), with the spec's no-scan default HUTUBS `pp52` as its only
//! HUTUBS entry. [`builtin_measurement_candidates_in`] takes the corpus
//! directory instead: it lists the measured subjects installed there — the
//! subject the operator actually has (`pp1` here) instead of only the spec
//! name, and `pp52` only while it is installed. HUTUBS HRIRs carry no room
//! RT60, so each subject uses the `ControlRoom` preset's target as this
//! catalog's room reference — a catalog convention, not a documented pairing.
//! The per-content fits of the presets are engineering priors, not published
//! measurements.
//!
//! # Confidence
//!
//! `confidence` is the dynamic range of the measured EDC divided by the 60 dB
//! ISO 3382 decay, clamped to `[0, 1]`. `1.0` means the record covers the
//! full 60 dB decay; lower values mean the estimate leans on less decay
//! before the noise floor (below 35/60 the T30 window is not covered and the
//! Lundeby late slope is used instead). A direct-path-only response reaches
//! the clamp through digital silence, not through a measured 60 dB decay.

use crate::easy_mode::Content;
use crate::error::{Error, Result};
use crate::room::decay::{self, LundebyConfig};
use crate::room::{RoomGeometry, RoomPreset, datasets};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Direct-arrival window used to split direct from reverberant energy, in
/// seconds (2.5 ms). Short enough that the first room reflection of any
/// non-trivial room falls outside it.
pub const DIRECT_WINDOW_S: f64 = 0.0025;

/// Exclusive upper RT60 bound of the `Small` class, in seconds.
///
/// A treated studio / control room: the `ControlRoom` preset (6 × 5 × 3 m)
/// targets 0.25 s (`α ≈ 0.46` by Sabine), and the dEchorate rows the catalog
/// classifies `Small` span 0.16–0.21 s at 500 Hz–1 kHz.
pub const SMALL_MAX_RT60_S: f64 = 0.30;

/// Exclusive upper RT60 bound of the `Medium` class, in seconds; at or above
/// it the room is `Large`.
///
/// Live rooms and theatre stages: the `TheaterStage` preset
/// (12 × 9.5 × 5.2 m ≈ 590 m³) targets 0.42 s (`α ≈ 0.50` by Sabine), and
/// the dEchorate rows the catalog classifies `Medium` span 0.32–0.58 s at
/// 500 Hz–1 kHz. Above 0.6 s only hall-scale volumes (> ~600 m³ at ordinary
/// absorption) remain.
pub const MEDIUM_MAX_RT60_S: f64 = 0.60;

/// Energy fraction at or above which a response is treated as direct-path-only
/// when the decay analysis finds no measurable slope.
const DIRECT_DOMINATED_FRACTION: f64 = 0.999;

/// Room-size class derived from the broadband RT60.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RoomSizeClass {
    /// `RT60 < `[`SMALL_MAX_RT60_S`]: treated studio / control room.
    Small,
    /// [`SMALL_MAX_RT60_S`] `≤ RT60 < `[`MEDIUM_MAX_RT60_S`]: live room /
    /// theatre stage.
    Medium,
    /// `RT60 ≥ `[`MEDIUM_MAX_RT60_S`]: hall / large stage.
    Large,
}

impl RoomSizeClass {
    /// Classify by RT60. The thresholds are exclusive upper bounds: exactly
    /// 0.30 s is `Medium`, exactly 0.60 s is `Large`.
    #[must_use]
    pub fn from_rt60(rt60_s: f64) -> Self {
        let inclusive = sabotage_rule("ABRAS_SABOTAGE_SIZE_CLASS_BOUNDARY");
        let small = if inclusive {
            rt60_s <= SMALL_MAX_RT60_S
        } else {
            rt60_s < SMALL_MAX_RT60_S
        };
        let medium = if inclusive {
            rt60_s <= MEDIUM_MAX_RT60_S
        } else {
            rt60_s < MEDIUM_MAX_RT60_S
        };
        if small {
            Self::Small
        } else if medium {
            Self::Medium
        } else {
            Self::Large
        }
    }
}

/// Room parameters estimated from one impulse response.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoomEstimate {
    /// Broadband RT60 in seconds (ISO 3382-1 T30, or the Lundeby late-decay
    /// slope when the EDC does not span 35 dB; `0` for a direct-path-only
    /// response).
    pub rt60_s: f64,
    /// Reverberant-to-direct energy ratio `E_rev / E_direct` (linear, `0` for
    /// an anechoic response); see the module documentation for the exact
    /// definition.
    pub reverberation_ratio: f64,
    /// Room-size class derived from [`Self::rt60_s`].
    pub size_class: RoomSizeClass,
    /// Confidence in `[0, 1]`: observed EDC dynamic range / 60 dB.
    pub confidence: f64,
}

/// Estimate room parameters from one mono impulse response.
///
/// Fails (rather than returning a default) when the response is empty,
/// silent, non-finite, or when no decay slope can be fitted while its energy
/// is not direct-path-only.
pub fn estimate_room(ir: &[f32], sample_rate_hz: u32) -> Result<RoomEstimate> {
    if sample_rate_hz == 0 {
        return Err(Error::msg("room estimate: sample rate must be non-zero"));
    }
    if ir.is_empty() {
        return Err(Error::msg("room estimate: impulse response is empty"));
    }
    if !sabotage_rule("ABRAS_SABOTAGE_IR_FINITE_CHECK")
        && let Some(index) = ir.iter().position(|sample| !sample.is_finite())
    {
        return Err(Error::msg(format!(
            "room estimate: impulse response contains a non-finite sample at index {index}"
        )));
    }
    let fs = f64::from(sample_rate_hz);
    let ir64: Vec<f64> = ir.iter().map(|&sample| f64::from(sample)).collect();
    let total_energy: f64 = ir64.iter().map(|sample| sample * sample).sum();
    if total_energy <= 0.0 || !total_energy.is_finite() {
        return Err(Error::msg(
            "room estimate: impulse response is silent — no energy to analyse",
        ));
    }

    let (onset, e_direct, e_total) = split_direct(&ir64, fs);
    let reverberation_ratio = (e_total - e_direct).max(0.0) / e_direct;

    let (rt60_s, confidence) = match decay::analyze_ir(&ir64, fs, LundebyConfig::BROADBAND) {
        Ok(result) => {
            // The primary path is the ISO 3382-1 T30 fit; the Lundeby late
            // slope is the documented fallback for a record that does not
            // span the -5..-35 dB window. `..._PREFER_LATE=1` takes the
            // fallback even when T30 exists, so the two-slope test (whose T30
            // and late slope differ by construction) reds.
            let rt60 = if sabotage_rule("ABRAS_SABOTAGE_PREFER_LATE") {
                result.late_rt60_s
            } else {
                result
                    .t30_s
                    .filter(|t| t.is_finite() && *t > 0.0)
                    .unwrap_or_else(|| {
                        if sabotage_rule("ABRAS_SABOTAGE_LATE_RT60_FALLBACK") {
                            // Wrong: substitute a fixed default for the fitted
                            // late-decay slope.
                            0.123
                        } else {
                            result.late_rt60_s
                        }
                    })
            };
            let range_db = edc_range_db(&result.edc_db);
            (rt60, confidence_from_range(range_db))
        }
        Err(reason) => {
            let direct_fraction = e_direct / e_total;
            if direct_fraction < DIRECT_DOMINATED_FRACTION {
                return Err(Error::msg(format!(
                    "room estimate: cannot fit a decay — {reason} (direct energy is {:.1} % of \
                     the total; a response with a reverberant tail must decay at least 5 dB above \
                     the noise floor)",
                    direct_fraction * 100.0
                )));
            }
            let rt60 = if sabotage_rule("ABRAS_SABOTAGE_DIRECT_PATH_RT60") {
                // Wrong: fabricate a default decay time instead of reporting
                // the anechoic limit, exactly what the doc forbids.
                0.4
            } else {
                0.0
            };
            (
                rt60,
                confidence_from_range(raw_edc_range_db(&ir64[onset..])),
            )
        }
    };
    #[cfg(test)]
    let rt60_s = if sabotage_slope() {
        // SABOTAGE, test builds only: halving the fitted slope (doubling the
        // decay time) must red the known-T60 assertions.
        rt60_s * 2.0
    } else {
        rt60_s
    };

    Ok(RoomEstimate {
        rt60_s,
        reverberation_ratio,
        size_class: RoomSizeClass::from_rt60(rt60_s),
        confidence,
    })
}

/// Split the response at its leading edge into direct and total energy.
///
/// `onset` uses the same rule as [`crate::room::decay::analyze_ir`]: the first
/// sample within 20 dB of the peak, searching from the start to the peak.
fn split_direct(ir: &[f64], fs: f64) -> (usize, f64, f64) {
    let peak_idx = ir
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let peak = ir[peak_idx].abs();
    let onset = ir[..=peak_idx]
        .iter()
        .position(|sample| sample.abs() >= peak * 0.1)
        .unwrap_or(peak_idx);
    let window = if sabotage_rule("ABRAS_SABOTAGE_REVERB_DIRECT_WINDOW") {
        // Wrong: treat the whole record as direct energy, so E_rev is always 0.
        ir.len().saturating_sub(onset)
    } else {
        ((DIRECT_WINDOW_S * fs).round() as usize).max(1)
    };
    let direct_end = (onset + window).min(ir.len());
    let e_direct: f64 = ir[onset..direct_end].iter().map(|x| x * x).sum();
    let e_total: f64 = ir[onset..].iter().map(|x| x * x).sum();
    (onset, e_direct, e_total)
}

/// `confidence` from an EDC dynamic range: the range over the 60 dB ISO 3382
/// decay, clamped to `[0, 1]`. `ABRAS_SABOTAGE_CONFIDENCE_SCALE=1` divides by
/// 20 dB instead, so the confidence-scale test reds.
fn confidence_from_range(range_db: f64) -> f64 {
    let divisor = if sabotage_rule("ABRAS_SABOTAGE_CONFIDENCE_SCALE") {
        // Wrong scale: a 20 dB reference instead of the 60 dB ISO decay.
        20.0
    } else {
        60.0
    };
    (range_db / divisor).clamp(0.0, 1.0)
}

/// Dynamic range of a normalized EDC in dB: the last sample's level, negated.
fn edc_range_db(edc_db: &[f64]) -> f64 {
    edc_db.last().map_or(0.0, |&last| (-last).max(0.0))
}

/// Dynamic range of the un-compensated Schroeder EDC over `ir`, in dB. Used
/// only for direct-path-only responses, where the Lundeby iteration has no
/// slope to fit; the last sample carries the tail energy of the record.
fn raw_edc_range_db(ir: &[f64]) -> f64 {
    let total: f64 = ir.iter().map(|x| x * x).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let last = ir.last().map_or(0.0, |x| x * x);
    -(10.0 * (last / total).max(1e-300).log10())
}

/// Where a measurement candidate comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MeasurementSource {
    /// HUTUBS measured subject installed in the local corpus, including the
    /// spec's no-scan default `pp52` when present.
    Hutubs,
    /// Published measured room (dEchorate Table 5).
    Measured,
    /// Built-in room preset ([`RoomPreset`]).
    Default,
}

/// Per-content suitability of a measurement/preset, each value in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContentFit {
    pub games: f64,
    pub music: f64,
    pub movies: f64,
}

impl ContentFit {
    /// No published content preference: every content scores `0.5`.
    pub const NEUTRAL: Self = Self {
        games: 0.5,
        music: 0.5,
        movies: 0.5,
    };

    /// Fit for `content`, in `[0, 1]`.
    #[must_use]
    pub fn for_content(self, content: Content) -> f64 {
        match content {
            Content::Games => self.games,
            Content::Music => self.music,
            Content::Movies => self.movies,
        }
    }
}

/// One selectable measurement/preset for the Easy Mode best-measurement pick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementCandidate {
    /// Stable identifier; exact score ties are broken by ascending id.
    pub id: String,
    /// Broadband RT60 of the room the measurement/preset represents, in
    /// seconds (positive and finite).
    pub rt60_s: f64,
    /// Room-size class of that room.
    pub size_class: RoomSizeClass,
    /// Per-content suitability, each value in `[0, 1]`.
    pub content_fit: ContentFit,
    /// Provenance of the entry.
    pub source: MeasurementSource,
}

/// Scoring weight of the RT60-distance term.
pub const RT60_WEIGHT: f64 = 0.60;
/// Scoring weight of the size-class-agreement term.
pub const SIZE_CLASS_WEIGHT: f64 = 0.25;
/// Scoring weight of the content-fit term.
pub const CONTENT_WEIGHT: f64 = 0.15;
/// Maximum accepted RT60 ratio between the picked measurement and the room
/// estimate (`2.0` = within a factor two, either direction). This is the
/// numeric match threshold: candidates outside it are not a match.
pub const MAX_RT60_RATIO: f64 = 2.0;

/// Pick the best-matching measurement/preset for a room estimate and content.
///
/// Candidates are scored by [`RT60_WEIGHT`] (log-domain distance),
/// [`SIZE_CLASS_WEIGHT`] (agreement) and [`CONTENT_WEIGHT`] (fit); exact score
/// ties go to the smallest id. The winner must lie within a factor
/// [`MAX_RT60_RATIO`] of the estimated RT60.
///
/// Fails loudly (never falls back to a default) when the candidate list is
/// empty, the estimate's RT60 is not a positive finite number (a
/// direct-path-only response estimates `0 s`), any candidate's RT60 or content
/// fit is non-finite or out of range, or no candidate passes the match
/// threshold.
pub fn pick_measurement<'a>(
    estimate: &RoomEstimate,
    content: Content,
    candidates: &'a [MeasurementCandidate],
) -> Result<&'a MeasurementCandidate> {
    if !sabotage_rule("ABRAS_SABOTAGE_ESTIMATE_RT60")
        && (!estimate.rt60_s.is_finite() || estimate.rt60_s <= 0.0)
    {
        return Err(Error::msg(format!(
            "measurement selection: room-estimate RT60 {} s is not a positive finite decay \
             time; cannot rank measurements",
            estimate.rt60_s
        )));
    }
    if candidates.is_empty() {
        return Err(Error::msg("measurement selection: candidate list is empty"));
    }
    // Validate and score every candidate before selecting, so a NaN anywhere
    // in the list is loud even when a good candidate was seen first.
    let mut scored: Vec<(&MeasurementCandidate, f64)> = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        scored.push((candidate, score_candidate(estimate, content, candidate)?));
    }
    let mut best: Option<(&MeasurementCandidate, f64)> = None;
    for (candidate, score) in scored {
        best = match best {
            None => Some((candidate, score)),
            Some((incumbent, incumbent_score)) => {
                let take = score > incumbent_score
                    || (score == incumbent_score
                        && tie_break_prefers(&candidate.id, &incumbent.id));
                Some(if take {
                    (candidate, score)
                } else {
                    (incumbent, incumbent_score)
                })
            }
        };
    }
    let (winner, _) = best.expect("the candidate list is non-empty");
    let ratio = winner.rt60_s.max(estimate.rt60_s) / winner.rt60_s.min(estimate.rt60_s);
    if ratio > MAX_RT60_RATIO && !sabotage_rule("ABRAS_SABOTAGE_MEASUREMENT_THRESHOLD") {
        return Err(Error::msg(format!(
            "measurement selection: best candidate `{}` is {ratio:.2}x away in RT60 \
             ({:.3} s vs estimate {:.3} s); the match threshold is {MAX_RT60_RATIO:.1}x",
            winner.id, winner.rt60_s, estimate.rt60_s
        )));
    }
    Ok(winner)
}

/// Score one candidate in `[0, 1]` (higher is better); validates its fields.
fn score_candidate(
    estimate: &RoomEstimate,
    content: Content,
    candidate: &MeasurementCandidate,
) -> Result<f64> {
    validate_candidate(candidate)?;
    let distance = (candidate.rt60_s / estimate.rt60_s).ln().abs();
    let mut rt_term = 1.0 / (1.0 + distance);
    if sabotage_rule("ABRAS_SABOTAGE_MEASUREMENT_DISTANCE") {
        // Wrong term: prefer the farthest RT60 instead of the nearest.
        rt_term = 1.0 - rt_term;
    }
    let size_term = if candidate.size_class == estimate.size_class {
        1.0
    } else {
        0.0
    };
    let mut content_term = candidate.content_fit.for_content(content);
    if sabotage_rule("ABRAS_SABOTAGE_MEASUREMENT_CONTENT") {
        // Wrong term: ignore content suitability entirely.
        content_term = 0.0;
    }
    Ok(RT60_WEIGHT * rt_term + SIZE_CLASS_WEIGHT * size_term + CONTENT_WEIGHT * content_term)
}

/// Validate the candidate fields the scorer consumes.
fn validate_candidate(candidate: &MeasurementCandidate) -> Result<()> {
    if sabotage_rule("ABRAS_SABOTAGE_MEASUREMENT_VALIDATE") {
        // Wrong: accept unvalidated fields, so a NaN RT60 or an out-of-range
        // content fit leaks into the score instead of failing loudly.
        return Ok(());
    }
    if !candidate.rt60_s.is_finite() || candidate.rt60_s <= 0.0 {
        return Err(Error::msg(format!(
            "measurement selection: candidate `{}` has RT60 {} s, expected a positive finite \
             decay time",
            candidate.id, candidate.rt60_s
        )));
    }
    for (label, fit) in [
        ("games", candidate.content_fit.games),
        ("music", candidate.content_fit.music),
        ("movies", candidate.content_fit.movies),
    ] {
        if !fit.is_finite() || !(0.0..=1.0).contains(&fit) {
            return Err(Error::msg(format!(
                "measurement selection: candidate `{}` has content_fit.{label} = {fit}, \
                 expected a finite value in [0, 1]",
                candidate.id
            )));
        }
    }
    Ok(())
}

/// Exact-tie rule: ascending id. The sabotage switch flips it to the larger
/// id, so the determinism test reds.
fn tie_break_prefers(candidate_id: &str, incumbent_id: &str) -> bool {
    if sabotage_rule("ABRAS_SABOTAGE_MEASUREMENT_TIEBREAK") {
        return candidate_id > incumbent_id;
    }
    candidate_id < incumbent_id
}

/// Subject ids of the HUTUBS measured subjects installed in `hutubs_dir`.
///
/// The corpus directory is the one the Easy Mode loader opens; a subject
/// counts only when its loader file (`<subject>_HRIRs_measured_uncompressed
/// .sofa`, [`crate::easy_mode::HUTUBS_FIXTURE_SUFFIX`]) is present, so every
/// subject offered can pass [`crate::easy_mode::preflight_hrtf_fixture`].
/// Simulated renders and repacked/compressed variants of a measured subject
/// either do not match the suffix or map onto the same one id, so each
/// installed subject appears once. An absent or unreadable directory yields no
/// subjects — the catalog still builds without them.
fn installed_hutubs_subjects(hutubs_dir: &Path) -> Vec<String> {
    // SABOTAGE (test builds only): drop the scan, so the installed-subject
    // test reds and a real corpus is indistinguishable from an empty one.
    if sabotage_rule("ABRAS_SABOTAGE_HUTUBS_DISCOVERY") {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(hutubs_dir) else {
        if sabotage_rule("ABRAS_SABOTAGE_HUTUBS_MISSING_DEFAULT") {
            // Wrong: an absent corpus is not the spec's no-scan default; it
            // must contribute no HUTUBS entry at all.
            return vec!["pp52".to_string()];
        }
        return Vec::new();
    };
    let suffix = crate::easy_mode::HUTUBS_FIXTURE_SUFFIX;
    let mut subjects = std::collections::BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(subject) = name.strip_suffix(suffix) else {
            continue;
        };
        // `preflight_hrtf_fixture` accepts the path only when it is a file, so
        // a directory wearing the suffix must not become a candidate either.
        if !entry.path().is_file() {
            continue;
        }
        // The subject becomes the tail of a `hutubs/<subject>` id that the
        // Easy Mode preflight turns back into a file name; refuse anything
        // that could leave the corpus directory.
        if subject.is_empty() || subject.contains(['/', '\\']) || subject == "." || subject == ".."
        {
            continue;
        }
        subjects.insert(subject.to_owned());
    }
    subjects.into_iter().collect()
}

/// Candidate list seeded from data already in the tree, with the spec's
/// no-scan default `pp52` as the sole HUTUBS entry — the pure form used by
/// callers that have no corpus directory to offer (it reads no filesystem).
///
/// Callers that do have one — `plan()` after its `q.hutubs_dir` →
/// [`crate::easy_mode::resolve_hutubs_dir`] resolution — call
/// [`builtin_measurement_candidates_in`] with it instead.
#[must_use]
pub fn builtin_measurement_candidates() -> Vec<MeasurementCandidate> {
    builtin_measurement_candidates_in(None)
}

/// Candidate list seeded from data already in the tree plus the installed
/// HUTUBS corpus.
///
/// Entries: the ten dEchorate Table 5 configurations
/// (`crate::room::datasets`; RT60 = mean of the 500 Hz and 1 kHz medians —
/// the paper tabulates per-band medians, not a broadband value — neutral
/// content fit; all ten share the paper's single 86.4 m³ room, and their class
/// follows the configuration's RT60 exactly as the estimator's does), the
/// built-in `ControlRoom` and `TheaterStage` presets (RT60 from the same
/// [`RoomGeometry::from_preset`] constructor the renderer uses), and the
/// HUTUBS measured subjects.
///
/// `hutubs_dir` selects what the HUTUBS entries are:
/// - `Some(dir)`: one entry per measured subject installed in `dir`. This is
///   what puts the subject the operator actually has (`pp1` on this machine)
///   in reach of the picker instead of only the spec name `pp52`. `pp52` stays
///   in the list whenever it is installed, preserving the Easy Mode spec's
///   no-scan default ([`crate::easy_mode::HrtfSource::DefaultPp52`]), and an
///   absent directory yields no HUTUBS entry at all.
/// - `None`: no corpus was offered, so the catalog keeps the spec's no-scan
///   default `pp52` entry (the pure in-tree seed) and reads no filesystem.
///
/// HUTUBS HRIRs carry no room RT60, so every subject uses the `ControlRoom`
/// preset's target and content fit as this catalog's room reference — a
/// catalog convention, not a documented pairing. The preset content fits are
/// engineering priors (a dry mastering room for music, a large stage for
/// film), not published measurements.
#[must_use]
pub fn builtin_measurement_candidates_in(hutubs_dir: Option<&Path>) -> Vec<MeasurementCandidate> {
    let installed: Vec<String> = match hutubs_dir {
        Some(dir) => installed_hutubs_subjects(dir),
        None => vec!["pp52".to_string()],
    };
    let mut candidates = Vec::with_capacity(datasets::DECHORATE_TABLE5.len() + 3 + installed.len());
    for row in &datasets::DECHORATE_TABLE5 {
        let rt60_s = (row.rt60_s[0] + row.rt60_s[1]) / 2.0;
        candidates.push(MeasurementCandidate {
            id: format!("dechorate/{}", row.code),
            rt60_s,
            size_class: RoomSizeClass::from_rt60(rt60_s),
            content_fit: ContentFit::NEUTRAL,
            source: MeasurementSource::Measured,
        });
    }
    let control_rt60_s = RoomGeometry::from_preset(RoomPreset::ControlRoom).target_rt60_s;
    let theater_rt60_s = RoomGeometry::from_preset(RoomPreset::TheaterStage).target_rt60_s;
    let control_fit = ContentFit {
        games: 0.4,
        music: 1.0,
        movies: 0.8,
    };
    let theater_fit = ContentFit {
        games: 0.6,
        music: 0.8,
        movies: 1.0,
    };
    for subject in installed {
        candidates.push(MeasurementCandidate {
            id: format!("hutubs/{subject}"),
            rt60_s: control_rt60_s,
            size_class: RoomSizeClass::from_rt60(control_rt60_s),
            content_fit: control_fit,
            source: MeasurementSource::Hutubs,
        });
    }
    candidates.push(MeasurementCandidate {
        id: "preset/control-room".to_string(),
        rt60_s: control_rt60_s,
        size_class: RoomSizeClass::from_rt60(control_rt60_s),
        content_fit: control_fit,
        source: MeasurementSource::Default,
    });
    candidates.push(MeasurementCandidate {
        id: "preset/theater-stage".to_string(),
        rt60_s: theater_rt60_s,
        size_class: RoomSizeClass::from_rt60(theater_rt60_s),
        content_fit: theater_fit,
        source: MeasurementSource::Default,
    });
    candidates
}

/// Sabotage predicate: only an explicit `1`/`true` enables a leg; `0`,
/// `false`, empty and any other value stay inert.
#[cfg(test)]
fn sabotage_flag_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Test-only sabotage switches: `ABRAS_SABOTAGE_<RULE>=1` enables one wrong
/// step (a chooser rule, an estimator rule, or a catalog-discovery rule).
/// Non-test builds never read the environment; every switch is inert there.
fn sabotage_rule(rule: &str) -> bool {
    #[cfg(test)]
    if sabotage_flag_value(std::env::var(rule).ok().as_deref()) {
        return true;
    }
    let _ = rule;
    false
}

/// SABOTAGE switch (test builds only): `ABRAS_SABOTAGE_ROOM_ESTIMATE_SLOPE=1`
/// doubles the fitted decay time, so the known-T60 test must fail.
#[cfg(test)]
fn sabotage_slope() -> bool {
    sabotage_rule("ABRAS_SABOTAGE_ROOM_ESTIMATE_SLOPE")
}

#[cfg(test)]
mod tests {
    use super::*;

    // Red/green matrix (each leg run alone in a fresh process with an explicit
    // `=1`; recorded under
    // `target/agent-logs/release/lane-b/estimate-red-matrix.log`):
    //
    // | test | red under |
    // | --- | --- |
    // | `synthetic_decays_recover_known_t60_and_size_class` | `ABRAS_SABOTAGE_ROOM_ESTIMATE_SLOPE` |
    // | `reverberation_ratio_grows_with_decay_time` | `ABRAS_SABOTAGE_REVERB_DIRECT_WINDOW` |
    // | `direct_path_only_response_is_anechoic_and_small` | `ABRAS_SABOTAGE_DIRECT_PATH_RT60` |
    // | `empty_silent_and_non_finite_responses_are_errors` | `ABRAS_SABOTAGE_IR_FINITE_CHECK` |
    // | `exact_room_and_content_match_is_picked` | `ABRAS_SABOTAGE_MEASUREMENT_CONTENT` |
    // | `nearer_rt60_beats_farther_with_equal_class_and_content` | `ABRAS_SABOTAGE_MEASUREMENT_DISTANCE` |
    // | `content_fit_orders_equal_room_candidates` | `ABRAS_SABOTAGE_MEASUREMENT_CONTENT` |
    // | `score_ties_are_broken_by_the_smallest_id_in_any_order` | `ABRAS_SABOTAGE_MEASUREMENT_TIEBREAK` |
    // | `empty_nan_and_zero_inputs_are_errors` | `ABRAS_SABOTAGE_MEASUREMENT_VALIDATE` (also `ABRAS_SABOTAGE_ESTIMATE_RT60`) |
    // | `distant_candidates_fail_the_match_threshold` | `ABRAS_SABOTAGE_MEASUREMENT_THRESHOLD` |
    // | `builtin_candidates_cover_measured_presets_and_the_hutubs_default` | `ABRAS_SABOTAGE_HUTUBS_DISCOVERY` |
    // | `installed_hutubs_subjects_join_the_candidate_list` | `ABRAS_SABOTAGE_HUTUBS_DISCOVERY` |
    // | `a_missing_hutubs_dir_still_builds_the_catalog` | `ABRAS_SABOTAGE_HUTUBS_MISSING_DEFAULT` |
    //
    // Boundary and fallback legs added by the a6 review are recorded under
    // `target/agent-logs/release/a6-estimate-red-matrix.log`:
    //
    // | test | red under |
    // | --- | --- |
    // | `size_class_bounds_are_exclusive_upper_bounds` | `ABRAS_SABOTAGE_SIZE_CLASS_BOUNDARY` |
    // | `a_capture_shorter_than_the_t30_window_uses_the_late_slope` | `ABRAS_SABOTAGE_LATE_RT60_FALLBACK` (also `ABRAS_SABOTAGE_ROOM_ESTIMATE_SLOPE`) |
    //
    // Legs added by the lane-B review (same log):
    //
    // | test | red under |
    // | --- | --- |
    // | `the_t30_fit_is_preferred_over_the_late_slope` | `ABRAS_SABOTAGE_PREFER_LATE` |
    // | `the_reverberation_ratio_matches_the_documented_closed_form` | `ABRAS_SABOTAGE_REVERB_DIRECT_WINDOW` |
    // | `the_confidence_is_the_edc_range_over_the_60_db_decay` | `ABRAS_SABOTAGE_CONFIDENCE_SCALE` |

    /// Sabotage legs accept only an explicit affirmative (`1` or `true`).
    #[test]
    fn room_estimate_sabotage_requires_an_explicit_affirmative() {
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

    /// The documented class bounds are exclusive upper bounds: exactly 0.30 s
    /// is `Medium` and exactly 0.60 s is `Large`. The boundary sabotage (which
    /// makes both bounds inclusive) reds this test.
    #[test]
    fn size_class_bounds_are_exclusive_upper_bounds() {
        assert_eq!(RoomSizeClass::from_rt60(0.0), RoomSizeClass::Small);
        assert_eq!(
            RoomSizeClass::from_rt60(SMALL_MAX_RT60_S - 1e-9),
            RoomSizeClass::Small
        );
        assert_eq!(
            RoomSizeClass::from_rt60(SMALL_MAX_RT60_S),
            RoomSizeClass::Medium
        );
        assert_eq!(
            RoomSizeClass::from_rt60(MEDIUM_MAX_RT60_S - 1e-9),
            RoomSizeClass::Medium
        );
        assert_eq!(
            RoomSizeClass::from_rt60(MEDIUM_MAX_RT60_S),
            RoomSizeClass::Large
        );
    }

    const FS: u32 = 48_000;

    /// Analytic exponential with a known RT60: the energy decays 60 dB per
    /// `rt60_s`, so `h[n] = 10^(-3 t / T60)` (`-120 dB` amplitude at `T60`).
    /// Three T60s long, with a 0.6 s floor so the shortest case still spans
    /// enough 30 ms Lundeby blocks.
    fn synthetic_exponential(rt60_s: f64, fs: u32) -> Vec<f32> {
        let fs_f = f64::from(fs);
        let samples = ((3.0 * rt60_s).max(0.6) * fs_f).round() as usize;
        (0..samples)
            .map(|i| 10.0_f64.powf(-3.0 * (i as f64 / fs_f) / rt60_s) as f32)
            .collect()
    }

    /// The same analytic exponential truncated to `keep` decay times: the
    /// record ends before the energy has decayed 60 dB, so the T30 window is
    /// not covered.
    fn truncated_exponential(rt60_s: f64, keep: f64, fs: u32) -> Vec<f32> {
        let fs_f = f64::from(fs);
        let samples = (keep * rt60_s * fs_f).round() as usize;
        (0..samples)
            .map(|i| 10.0_f64.powf(-3.0 * (i as f64 / fs_f) / rt60_s) as f32)
            .collect()
    }

    /// The core contract: analytic T60s of 0.2 / 0.4 / 0.8 s at 48 kHz are
    /// recovered within 5 % (decay.rs's own synthetic test recovers T30 within
    /// 2 % at 40 dB SNR; 5 % leaves room for the f32 storage and the finite
    /// 3·T60 record without admitting a wrong fit).
    #[test]
    fn synthetic_decays_recover_known_t60_and_size_class() {
        for (truth, expected) in [
            (0.2_f64, RoomSizeClass::Small),
            (0.4, RoomSizeClass::Medium),
            (0.8, RoomSizeClass::Large),
        ] {
            let ir = synthetic_exponential(truth, FS);
            let estimate = estimate_room(&ir, FS).expect("synthetic exponential must analyse");
            let error = (estimate.rt60_s - truth).abs() / truth;
            eprintln!(
                "T60 {truth:.2} s -> {:.4} s ({:.2} %), ratio {:.3}, class {:?}, confidence {:.3}",
                estimate.rt60_s,
                error * 100.0,
                estimate.reverberation_ratio,
                estimate.size_class,
                estimate.confidence
            );
            assert!(
                error < 0.05,
                "T60 estimate {:.4} s differs from {truth} s by {:.2} % (tolerance 5 %)",
                estimate.rt60_s,
                error * 100.0
            );
            assert_eq!(
                estimate.size_class, expected,
                "T60 {:.3} s classified {:?}, expected {:?}",
                estimate.rt60_s, estimate.size_class, expected
            );
            assert!(
                (0.0..=1.0).contains(&estimate.confidence),
                "confidence {} outside [0, 1]",
                estimate.confidence
            );
            assert!(estimate.reverberation_ratio > 0.0);
        }
    }

    /// A capture that ends before the EDC reaches -35 dB has no T30, so the
    /// documented fallback must return the fitted Lundeby late-decay slope.
    /// The fallback sabotage (a fixed substitute) reds this test.
    #[test]
    fn a_capture_shorter_than_the_t30_window_uses_the_late_slope() {
        let ir = truncated_exponential(0.4, 0.5, FS);
        let ir64: Vec<f64> = ir.iter().map(|&sample| f64::from(sample)).collect();
        let analysis = decay::analyze_ir(&ir64, f64::from(FS), LundebyConfig::BROADBAND)
            .expect("the truncated capture must still yield a late slope");
        assert!(
            analysis.t30_s.is_none(),
            "the fixture must not span the T30 window, got {:?}",
            analysis.t30_s
        );
        let estimate = estimate_room(&ir, FS).expect("the truncated capture is estimable");
        eprintln!(
            "late slope {:.4} s, estimate {:.4} s, confidence {:.3}",
            analysis.late_rt60_s, estimate.rt60_s, estimate.confidence
        );
        assert_eq!(
            estimate.rt60_s, analysis.late_rt60_s,
            "the fallback must return the fitted late-decay slope"
        );
        assert!(
            (0.2..0.8).contains(&estimate.rt60_s),
            "late slope {} s is not near the 0.4 s truth",
            estimate.rt60_s
        );
    }

    /// A two-slope decay: the amplitude falls 60 dB per `early_s` for the
    /// first `early_db` of decay, then 60 dB per `late_s`. The -5..-35 dB T30
    /// window lies inside the early segment while the Lundeby late regression
    /// follows the slow tail, so the two estimators disagree by construction
    /// (for 0.2/0.8 s the T30 fit reads 0.245 s — biased above the 0.2 s
    /// instantaneous rate by the EDC's transition — against a 0.8 s tail).
    /// The amplitude is continuous at the break (both branches give
    /// `10^(-early_db/20)` there).
    fn two_slope_exponential(
        early_s: f64,
        late_s: f64,
        early_db: f64,
        total_s: f64,
        fs: u32,
    ) -> Vec<f32> {
        let fs_f = f64::from(fs);
        let samples = (total_s * fs_f).round() as usize;
        let break_s = early_db / 60.0 * early_s;
        let level_at_break = 10.0_f64.powf(-early_db / 20.0);
        (0..samples)
            .map(|i| {
                let t = i as f64 / fs_f;
                let amplitude = if t <= break_s {
                    10.0_f64.powf(-3.0 * t / early_s)
                } else {
                    level_at_break * 10.0_f64.powf(-3.0 * (t - break_s) / late_s)
                };
                amplitude as f32
            })
            .collect()
    }

    /// The documented primary path is the ISO 3382-1 T30 fit; the Lundeby
    /// late slope is only the fallback for a record that does not span the
    /// -5..-35 dB window. A record where both exist and differ must report
    /// T30. `ABRAS_SABOTAGE_PREFER_LATE=1` always takes the late slope and
    /// reds this test.
    #[test]
    fn the_t30_fit_is_preferred_over_the_late_slope() {
        let early_s = 0.2;
        let late_s = 0.8;
        let ir = two_slope_exponential(early_s, late_s, 40.0, 2.4, FS);
        let ir64: Vec<f64> = ir.iter().map(|&sample| f64::from(sample)).collect();
        let analysis = decay::analyze_ir(&ir64, f64::from(FS), LundebyConfig::BROADBAND)
            .expect("the two-slope fixture must analyse");
        let t30 = analysis
            .t30_s
            .expect("the -5..-35 dB window lies inside the first 40 dB, so T30 must be measurable");
        eprintln!(
            "two-slope: T30 {t30:.4} s, late slope {:.4} s, EDT {:?}",
            analysis.late_rt60_s, analysis.edt_s
        );
        assert!(
            t30 < 1.5 * early_s,
            "fixture T30 {t30:.4} s did not stay on the {early_s} s early segment"
        );
        assert!(
            analysis.late_rt60_s > 2.0 * t30,
            "fixture late slope {:.4} s is not clearly longer than T30 {t30:.4} s",
            analysis.late_rt60_s
        );
        let estimate = estimate_room(&ir, FS).expect("the two-slope fixture is estimable");
        assert_eq!(
            estimate.rt60_s, t30,
            "the estimate must report the ISO 3382-1 T30 fit, not the late slope"
        );
    }

    /// The module documentation gives the closed form for a single-slope
    /// exponential: `r = 1 / (e^{W/τ} - 1)` with `τ = T60 / (6 ln 10)` and
    /// `W = DIRECT_WINDOW_S`. The ordering test only pins `r`'s direction;
    /// this pins its value, so a wrong window scale or a mis-defined
    /// `E_rev / E_direct` cannot pass. The discrete sum differs from the
    /// integral only by the truncated tail (`< 1e-15` here), so 1 % is loose.
    /// `ABRAS_SABOTAGE_REVERB_DIRECT_WINDOW=1` makes the whole record direct
    /// (`r = 0`) and reds this test.
    #[test]
    fn the_reverberation_ratio_matches_the_documented_closed_form() {
        for rt60_s in [0.2_f64, 0.4, 0.8] {
            let estimate =
                estimate_room(&synthetic_exponential(rt60_s, FS), FS).expect("synthetic decay");
            let tau = rt60_s / (6.0 * std::f64::consts::LN_10);
            let expected = 1.0 / ((DIRECT_WINDOW_S / tau).exp() - 1.0);
            let error = (estimate.reverberation_ratio - expected).abs() / expected;
            eprintln!(
                "T60 {rt60_s:.2} s: ratio {:.4}, closed form {expected:.4} ({:.3} %)",
                estimate.reverberation_ratio,
                error * 100.0
            );
            assert!(
                error < 0.01,
                "T60 {rt60_s} s: ratio {:.4} differs from the documented {expected:.4} by {:.2} %",
                estimate.reverberation_ratio,
                error * 100.0
            );
        }
    }

    /// A smooth exponential plus deterministic white noise at a known SNR.
    fn noisy_exponential(rt60_s: f64, noise_rms: f64, fs: u32) -> Vec<f32> {
        let mut ir = synthetic_exponential(rt60_s, fs);
        let mut rng = crate::room::Pcg64::new(0x5eed_1234_abcd_ef01, 0x0f0f_0f0f);
        for sample in &mut ir {
            let sign = if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 };
            *sample += (noise_rms * sign) as f32;
        }
        ir
    }

    /// `confidence` is documented as the EDC dynamic range over the 60 dB ISO
    /// 3382 decay, clamped to `[0, 1]`. The existing tests only bound it to
    /// `[0, 1]`, which a wrong scale satisfies after clamping: at 40 dB SNR a
    /// 20 dB reference would read 1.0 instead of ~0.67.
    /// `ABRAS_SABOTAGE_CONFIDENCE_SCALE=1` divides by 20 dB and reds this
    /// test.
    #[test]
    fn the_confidence_is_the_edc_range_over_the_60_db_decay() {
        let noise_rms = 10.0_f64.powf(-40.0 / 20.0);
        let ir = noisy_exponential(0.4, noise_rms, FS);
        let ir64: Vec<f64> = ir.iter().map(|&sample| f64::from(sample)).collect();
        let analysis = decay::analyze_ir(&ir64, f64::from(FS), LundebyConfig::BROADBAND)
            .expect("a 40 dB SNR capture must analyse");
        let range_db = edc_range_db(&analysis.edc_db);
        let expected = (range_db / 60.0).clamp(0.0, 1.0);
        let estimate = estimate_room(&ir, FS).expect("the noisy fixture is estimable");
        eprintln!(
            "EDC range {range_db:.2} dB, expected confidence {expected:.4}, estimate {:.4}",
            estimate.confidence
        );
        assert!(
            expected < 0.9,
            "fixture EDC range {range_db:.1} dB does not discriminate the confidence scale"
        );
        assert_eq!(
            estimate.confidence, expected,
            "confidence must be the EDC range over 60 dB"
        );
    }

    /// The ratio must follow the decay time, not be a constant: the discrete
    /// exponential's `E_rev / E_direct` is proportional to T60 for a fixed
    /// direct window.
    #[test]
    fn reverberation_ratio_grows_with_decay_time() {
        let short = estimate_room(&synthetic_exponential(0.2, FS), FS).expect("short decay");
        let long = estimate_room(&synthetic_exponential(0.8, FS), FS).expect("long decay");
        eprintln!(
            "ratio T60 0.2 s = {:.2}, T60 0.8 s = {:.2}",
            short.reverberation_ratio, long.reverberation_ratio
        );
        assert!(
            short.reverberation_ratio > 1.0,
            "short decay ratio {} should exceed 1",
            short.reverberation_ratio
        );
        assert!(
            long.reverberation_ratio > 3.0 * short.reverberation_ratio,
            "ratio {:.2} (T60 0.8 s) is not more than 3x {:.2} (T60 0.2 s)",
            long.reverberation_ratio,
            short.reverberation_ratio
        );
    }

    /// A noiseless direct-path-only response is the anechoic limit: no decay
    /// slope exists, so it must come back as RT60 0 / `Small`, not as an
    /// error and not with a fabricated default.
    #[test]
    fn direct_path_only_response_is_anechoic_and_small() {
        let mut ir = vec![0.0_f32; (0.5 * f64::from(FS)) as usize];
        ir[0] = 1.0;
        let estimate = estimate_room(&ir, FS).expect("a direct-path-only response is valid");
        eprintln!(
            "direct-only: rt60 {:.6} s, ratio {:.3e}, class {:?}, confidence {:.3}",
            estimate.rt60_s, estimate.reverberation_ratio, estimate.size_class, estimate.confidence
        );
        assert!(
            estimate.rt60_s < 1e-3,
            "direct-path-only RT60 {} s is not near zero",
            estimate.rt60_s
        );
        assert_eq!(estimate.size_class, RoomSizeClass::Small);
        assert!(
            estimate.reverberation_ratio < 1e-6,
            "direct-path-only ratio {} is not zero",
            estimate.reverberation_ratio
        );
        assert!(
            estimate.confidence >= 0.5,
            "direct-path-only confidence {} too low",
            estimate.confidence
        );
    }

    /// Empty, silent, and non-finite responses are errors, never defaults
    /// (rule 11 spirit: a missing signal must not be silently estimated).
    #[test]
    fn empty_silent_and_non_finite_responses_are_errors() {
        let empty = estimate_room(&[], FS).unwrap_err();
        assert!(
            format!("{empty}").contains("empty"),
            "unexpected empty-IR error: {empty}"
        );
        let silent = estimate_room(&vec![0.0; 24_000], FS).unwrap_err();
        assert!(
            format!("{silent}").contains("silent"),
            "unexpected silent-IR error: {silent}"
        );
        let mut non_finite = synthetic_exponential(0.4, FS);
        non_finite[100] = f32::NAN;
        let bad = estimate_room(&non_finite, FS).unwrap_err();
        assert!(
            format!("{bad}").contains("non-finite"),
            "unexpected NaN-IR error: {bad}"
        );
        assert!(estimate_room(&[1.0], 0).is_err());
    }

    fn room_estimate(rt60_s: f64, size_class: RoomSizeClass) -> RoomEstimate {
        RoomEstimate {
            rt60_s,
            reverberation_ratio: 1.0,
            size_class,
            confidence: 1.0,
        }
    }

    fn candidate(
        id: &str,
        rt60_s: f64,
        size_class: RoomSizeClass,
        content_fit: ContentFit,
    ) -> MeasurementCandidate {
        MeasurementCandidate {
            id: id.to_string(),
            rt60_s,
            size_class,
            content_fit,
            source: MeasurementSource::Measured,
        }
    }

    /// The best possible candidate (exact room, exact class, perfect content
    /// fit) must win outright.
    #[test]
    fn exact_room_and_content_match_is_picked() {
        let estimate = room_estimate(0.42, RoomSizeClass::Medium);
        // The wrong-content exact-room candidate deliberately has the SMALLEST
        // id: if content were ignored, the two exact-room candidates would tie
        // and the ascending-id rule would pick it, so the content sabotage
        // (`ABRAS_SABOTAGE_MEASUREMENT_CONTENT`) reds this test.
        let candidates = vec![
            candidate("c-far", 0.8, RoomSizeClass::Large, ContentFit::NEUTRAL),
            candidate(
                "b-exact",
                0.42,
                RoomSizeClass::Medium,
                ContentFit {
                    games: 0.2,
                    music: 1.0,
                    movies: 0.3,
                },
            ),
            candidate(
                "a-near-wrong-content",
                0.42,
                RoomSizeClass::Medium,
                ContentFit {
                    games: 1.0,
                    music: 0.0,
                    movies: 0.0,
                },
            ),
        ];
        let picked = pick_measurement(&estimate, Content::Music, &candidates).expect("a match");
        assert_eq!(picked.id, "b-exact");
    }

    /// With class and content equal, the nearer RT60 must win. The distance
    /// sabotage (prefer the farthest) reds this assertion.
    #[test]
    fn nearer_rt60_beats_farther_with_equal_class_and_content() {
        let estimate = room_estimate(0.4, RoomSizeClass::Medium);
        let candidates = vec![
            candidate("a-near", 0.42, RoomSizeClass::Medium, ContentFit::NEUTRAL),
            candidate("b-far", 0.8, RoomSizeClass::Medium, ContentFit::NEUTRAL),
        ];
        let picked = pick_measurement(&estimate, Content::Games, &candidates).expect("a match");
        assert!(
            picked.id == "a-near",
            "the nearer RT60 must win, picked `{}`",
            picked.id
        );
    }

    /// With the room terms tied, the content fit must order the candidates.
    /// The wrong content is deliberately the smallest id, so ignoring content
    /// (sabotage) leaves an id tie-break that picks it and reds this test.
    #[test]
    fn content_fit_orders_equal_room_candidates() {
        let estimate = room_estimate(0.4, RoomSizeClass::Medium);
        let candidates = vec![
            candidate(
                "a-games-fit",
                0.4,
                RoomSizeClass::Medium,
                ContentFit {
                    games: 1.0,
                    music: 0.0,
                    movies: 0.0,
                },
            ),
            candidate(
                "b-music-fit",
                0.4,
                RoomSizeClass::Medium,
                ContentFit {
                    games: 0.0,
                    music: 1.0,
                    movies: 0.0,
                },
            ),
        ];
        let picked = pick_measurement(&estimate, Content::Music, &candidates).expect("a match");
        assert!(
            picked.id == "b-music-fit",
            "content must break the room tie, picked `{}`",
            picked.id
        );
    }

    /// Exact score ties resolve to the smallest id, independent of list order.
    /// The tie-break sabotage (larger id) reds this assertion.
    #[test]
    fn score_ties_are_broken_by_the_smallest_id_in_any_order() {
        let estimate = room_estimate(0.4, RoomSizeClass::Medium);
        let candidates = vec![
            candidate("z-last", 0.4, RoomSizeClass::Medium, ContentFit::NEUTRAL),
            candidate("a-first", 0.4, RoomSizeClass::Medium, ContentFit::NEUTRAL),
        ];
        let picked = pick_measurement(&estimate, Content::Movies, &candidates).expect("a match");
        assert!(
            picked.id == "a-first",
            "equal scores must resolve to the smallest id, picked `{}`",
            picked.id
        );
        let mut reversed = candidates.clone();
        reversed.reverse();
        let again = pick_measurement(&estimate, Content::Movies, &reversed).expect("a match");
        assert_eq!(
            again.id, "a-first",
            "the tie-break must not depend on order"
        );
    }

    /// Empty lists, zero/NaN/negative/infinite room estimates, and invalid
    /// candidate fields are loud errors, never silent defaults.
    #[test]
    fn empty_nan_and_zero_inputs_are_errors() {
        let good = room_estimate(0.4, RoomSizeClass::Medium);
        let one = [candidate(
            "only",
            0.4,
            RoomSizeClass::Medium,
            ContentFit::NEUTRAL,
        )];
        let empty = pick_measurement(&good, Content::Music, &[]).unwrap_err();
        assert!(format!("{empty}").contains("empty"), "{empty}");

        for bad in [0.0, f64::NAN, -0.2, f64::INFINITY] {
            let estimate = room_estimate(bad, RoomSizeClass::Medium);
            let error = pick_measurement(&estimate, Content::Music, &one).unwrap_err();
            assert!(
                format!("{error}").contains("positive finite"),
                "RT60 {bad}: {error}"
            );
        }

        let mut nan_candidate = one.clone();
        nan_candidate[0].rt60_s = f64::NAN;
        let error = pick_measurement(&good, Content::Music, &nan_candidate).unwrap_err();
        assert!(format!("{error}").contains("candidate `only`"), "{error}");

        let mut bad_fit = one;
        bad_fit[0].content_fit.music = 1.5;
        let error = pick_measurement(&good, Content::Music, &bad_fit).unwrap_err();
        assert!(format!("{error}").contains("content_fit"), "{error}");
    }

    /// The numeric match threshold: exactly 2x is inside it, anything beyond
    /// 2x must fail loudly instead of being returned.
    #[test]
    fn distant_candidates_fail_the_match_threshold() {
        let estimate = room_estimate(0.25, RoomSizeClass::Small);
        let at_limit = [candidate(
            "at-limit",
            0.5,
            RoomSizeClass::Medium,
            ContentFit::NEUTRAL,
        )];
        let picked = pick_measurement(&estimate, Content::Music, &at_limit)
            .expect("exactly 2x is within the threshold");
        assert_eq!(picked.id, "at-limit");

        let just_over = [candidate(
            "just-over",
            0.5 * (1.0 + 1e-9),
            RoomSizeClass::Medium,
            ContentFit::NEUTRAL,
        )];
        let error = pick_measurement(&estimate, Content::Music, &just_over).unwrap_err();
        assert!(format!("{error}").contains("threshold"), "{error}");

        let far = [candidate(
            "far",
            0.8,
            RoomSizeClass::Large,
            ContentFit::NEUTRAL,
        )];
        let error = pick_measurement(&estimate, Content::Music, &far).unwrap_err();
        assert!(format!("{error}").contains("threshold"), "{error}");
    }

    /// A fresh temporary HUTUBS corpus directory holding the loader file of
    /// each subject in `subjects`. The files are empty: discovery only reads
    /// the directory listing, and no test bakes from them.
    fn hutubs_fixture(tag: &str, subjects: &[&str]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "abras-estimate-hutubs-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create HUTUBS fixture dir");
        for subject in subjects {
            std::fs::write(
                dir.join(format!(
                    "{subject}{}",
                    crate::easy_mode::HUTUBS_FIXTURE_SUFFIX
                )),
                b"",
            )
            .expect("write HUTUBS fixture file");
        }
        dir
    }

    /// The seeded list covers all three sources, and the documented no-scan
    /// default (HUTUBS pp52 + ControlRoom) wins an exact small-room match.
    #[test]
    fn builtin_candidates_cover_measured_presets_and_the_hutubs_default() {
        let dir = hutubs_fixture("default", &["pp52"]);
        let candidates = builtin_measurement_candidates_in(Some(&dir));
        assert_eq!(
            candidates.len(),
            13,
            "10 dEchorate rows + ControlRoom + TheaterStage + HUTUBS pp52"
        );
        for candidate in &candidates {
            eprintln!(
                "seed {} rt60 {:.3} s {:?} {:?} fit({:.1},{:.1},{:.1})",
                candidate.id,
                candidate.rt60_s,
                candidate.size_class,
                candidate.source,
                candidate.content_fit.games,
                candidate.content_fit.music,
                candidate.content_fit.movies
            );
            assert!(
                candidate.rt60_s.is_finite() && candidate.rt60_s > 0.0,
                "{} has RT60 {}",
                candidate.id,
                candidate.rt60_s
            );
            assert_eq!(
                candidate.size_class,
                RoomSizeClass::from_rt60(candidate.rt60_s),
                "{} size class disagrees with its RT60",
                candidate.id
            );
        }
        assert_eq!(
            candidates
                .iter()
                .filter(|c| c.source == MeasurementSource::Measured)
                .count(),
            10
        );
        assert!(
            candidates
                .iter()
                .any(|c| c.source == MeasurementSource::Hutubs && c.id == "hutubs/pp52")
        );
        for id in ["preset/control-room", "preset/theater-stage"] {
            assert!(
                candidates
                    .iter()
                    .any(|c| c.source == MeasurementSource::Default && c.id == id),
                "missing {id}"
            );
        }
        let picked = pick_measurement(
            &room_estimate(0.25, RoomSizeClass::Small),
            Content::Music,
            &candidates,
        )
        .expect("a match for a small room");
        assert_eq!(
            picked.id, "hutubs/pp52",
            "the documented no-scan default must win an exact small-room match"
        );
    }

    /// The installed-subject discovery that answers the operator report: the
    /// corpus here has `pp1`, not `pp52`, so before R8 no measured pick could
    /// select the head that is actually installed.
    #[test]
    fn installed_hutubs_subjects_join_the_candidate_list() {
        let dir = hutubs_fixture("discovery", &["pp52"]);
        // `pp1` in both corpus spellings the installed tree uses, plus the
        // simulated render of the same subject that must not become a
        // measured pick. Only the loader's measured-uncompressed file counts,
        // so the two pp1 spellings collapse onto one candidate.
        std::fs::write(dir.join("pp1_HRIRs_measured.sofa"), b"").expect("write");
        std::fs::write(dir.join("pp1_HRIRs_measured_uncompressed.sofa"), b"").expect("write");
        std::fs::write(dir.join("pp1_HRIRs_simulated_uncompressed.sofa"), b"").expect("write");
        // A directory wearing the loader suffix is not a file the preflight
        // would accept, and a subject token that names a path component must
        // never become a `hutubs/<subject>` candidate.
        std::fs::create_dir_all(
            dir.join(format!("pp9{}", crate::easy_mode::HUTUBS_FIXTURE_SUFFIX)),
        )
        .expect("create a directory with the loader suffix");
        std::fs::write(
            dir.join(format!("..{}", crate::easy_mode::HUTUBS_FIXTURE_SUFFIX)),
            b"",
        )
        .expect("write a traversal-shaped subject");
        let candidates = builtin_measurement_candidates_in(Some(&dir));
        assert_eq!(
            candidates.len(),
            14,
            "10 dEchorate rows + 2 presets + HUTUBS pp1 + pp52"
        );
        let hutubs: Vec<&MeasurementCandidate> = candidates
            .iter()
            .filter(|c| c.source == MeasurementSource::Hutubs)
            .collect();
        let ids: Vec<&str> = hutubs.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            ids,
            ["hutubs/pp1", "hutubs/pp52"],
            "every installed measured subject appears once, pp52 kept"
        );
        // The installed subject is scored on the same room reference as the
        // spec default, so it can actually win.
        let control = candidates
            .iter()
            .find(|c| c.id == "preset/control-room")
            .expect("ControlRoom seed");
        assert_eq!(hutubs[0].rt60_s, control.rt60_s);
        assert_eq!(hutubs[0].content_fit, control.content_fit);
        assert_eq!(
            hutubs[0].size_class,
            RoomSizeClass::from_rt60(control.rt60_s)
        );
    }

    /// A missing (or unconfigured) corpus directory is not an error: the pure
    /// seed keeps the spec default, a configured-but-absent corpus contributes
    /// nothing, and the default resolver's answer — whatever it is on this
    /// host — yields only bare, preflight-safe subject ids.
    #[test]
    fn a_missing_hutubs_dir_still_builds_the_catalog() {
        // No corpus offered: the pure in-tree seed, unchanged by R8.
        let pure = builtin_measurement_candidates();
        assert_eq!(pure.len(), 13, "10 dEchorate rows + 2 presets + pp52");
        assert!(
            pure.iter()
                .any(|c| c.source == MeasurementSource::Hutubs && c.id == "hutubs/pp52")
        );
        assert_eq!(pure, builtin_measurement_candidates_in(None));

        // A configured directory that is not there contributes no subject, and
        // the catalog still builds.
        let missing = std::env::temp_dir().join(format!(
            "abras-estimate-hutubs-missing-{}-dir",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&missing);
        let candidates = builtin_measurement_candidates_in(Some(missing.as_path()));
        assert_eq!(candidates.len(), 12, "10 dEchorate rows + 2 presets");
        assert!(
            candidates
                .iter()
                .all(|c| c.source != MeasurementSource::Hutubs)
        );

        // The resolver names the directory the Easy Mode loader would use; the
        // catalog builds from it whether or not it exists on this host.
        let resolved = crate::easy_mode::resolve_hutubs_dir();
        let candidates = builtin_measurement_candidates_in(resolved.as_deref());
        assert!(candidates.len() >= 12);
        for id in candidates
            .iter()
            .filter(|c| c.source == MeasurementSource::Hutubs)
            .map(|c| c.id.as_str())
        {
            let subject = id.strip_prefix("hutubs/").expect("HUTUBS id prefix");
            assert!(
                !subject.is_empty() && !subject.contains(['/', '\\']),
                "reported subject is not a bare token: {id}"
            );
        }
    }
}
