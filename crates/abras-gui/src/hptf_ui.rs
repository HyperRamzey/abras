//! Headphone-compensation personalization surface.
//!
//! Four sections, all fed by `abras-core::hptf`:
//!
//! 1. **Preset** — browse the AutoEq catalogue (every `results/` publisher, a
//!    lazily fetched per-source model index, search), download a model's
//!    `ParametricEQ.txt` and its `frequency,raw` `.csv` on a worker thread, or
//!    load a local file; parse it, list the filters, and plot the combined
//!    magnitude response. The panel shows AutoEq's attribution line, and every
//!    downloaded file gets a `<file>.source.json` sidecar with the source URL,
//!    the source tree `sha`, and the SHA-256 of the bytes.
//! 2. **Measurement ensemble** — import one or more measurement files (CSV with
//!    one dB column per measurement, or Squiglink measurement text such as
//!    `B27 L.txt` / `B27 R.txt`); each file accumulates into one ensemble and is
//!    grouped by its channel token (`L`/`R`, including reseatings `R1…`), so the
//!    panel shows both the combined `σ_r(f)` (robust MAD) and a per-channel
//!    `σ_r(f)` next to the collapsed curve. The collapse orders are `Average` /
//!    `Median` / `Rms` on a log grid; the database-source selector routes each
//!    format to the parser that accepts it; see
//!    `docs/handoffs/gui-eq-databases-2026-12-02.md`. The same plot draws a
//!    target and the applied EQ (`target − measured`, regularized to
//!    ±[`abras_core::sofa::KB5000_BRIDGE_CLAMP_DB`] dB): the `KB5000_7`
//!    recipe from the operator's `kb5000_7.csv` (typed path or discovery), or
//!    a bundled MIT `autoeq:*` curve selected in the target picker. The
//!    target is drawn **as head** by default: its level is anchored onto the
//!    measured response at the core HpTF reference (1 kHz), so the raw
//!    subject response and the target share one dB reference and the
//!    correction is a real deviation; the `As published` view keeps the
//!    recipe on its own fixture. A missing baseline is a typed notice naming
//!    every searched location, never a fabricated curve. A typed (or
//!    discovered) `kb5000_7.csv` path is persisted as the `hptf.target_curve`
//!    key, so the Regime-2 bake and the Easy-mode plan consume the same file
//!    the overlay draws; the as-head anchoring stays a view transform and is
//!    never fed to the bake, whose target is the diffuse-field curve itself.
//!    The picker's **token** is persisted independently as
//!    `hptf.target_selection` (default `kb5000_7`; a bundled `autoeq:*` key
//!    leaves the operator path untouched), so a bundled selection survives a
//!    config save/load restart; on startup or config load the panel adopts a
//!    changed key when it is one of the picker's own (`kb5000_7` or a bundled
//!    `autoeq:*` key, under its canonical spelling) and writes an in-tab edit
//!    back, exactly once.
//!    The bake consumes the picker's **selection**, exactly like the CLI's
//!    `--target-preset`: `kb5000_7` reads the operator file, while a bundled
//!    `autoeq:*` recipe bakes by key from the embedded bytes and reads no
//!    operator file, so the curve on screen is the curve that is baked.
//!
//!    Sabotage: `ABRAS_SABOTAGE_HPTF_TARGET_AS_HEAD=1|true` skips the as-head
//!    level anchor, so `target_as_head_references_the_target_to_the_measured_head`
//!    can be shown red; the switch never changes the published view.
//!    `ABRAS_SABOTAGE_HPTF_TARGET_UNPERSISTED=1|true` drops the
//!    `hptf.target_curve` write-through, so
//!    `the_target_field_persists_as_the_bake_target` goes red.
//!    `ABRAS_SABOTAGE_HPTF_SELECTION_UNPERSISTED=1|true` drops the
//!    `hptf.target_selection` write-through, so
//!    `the_target_selection_survives_restart_through_settings` goes red.
//!    `ABRAS_SABOTAGE_HPTF_BAKE_IGNORES_SELECTION=1|true` falls back to the
//!    file recipe, so `the_bake_honors_the_selected_bundled_target` goes red.
//! 3. **Canal tuner** — drive [`CanalPeakTuner`] through
//!    `Idle → Awaiting → Converged | Exhausted` and display the trial level, the
//!    trials left, and the final gain. A/B playback is a hook
//!    ([`AuditionPlayback`]): shipped builds hand it the daemon-backed
//!    [`crate::audition::DaemonAudition`], so the trial is heard through
//!    `abras-pipewire`; the default [`SilentPlayback`] keeps unit tests and
//!    headless construction silent. This process still opens no audio device.
//! 4. **Measured HRTF + Regime-2 bake** — match the head SOFA selected on the 3D
//!    page against the HUTUBS catalogue, download the measured subject when it
//!    is not resolvable locally, then bake the diffuse-field correction beside
//!    it with the target picker's current selection (the operator `kb5000_7`
//!    file or an embedded `autoeq:*` recipe). Unlike the view-only panels,
//!    this section deliberately writes
//!    `Settings`: a finished HUTUBS download sets `hptf.dataset_dir` and
//!    `hptf.chosen_subject`, and "Use as profile head" sets `settings.sofa` and
//!    `settings.use_sofa` (the normal profile Save persists them). The bake
//!    itself writes only `<stem>.hptf.sofa` and its sidecar beside the head.
//!
//! Every network request runs on a worker thread through [`net`]; the parsers,
//! index cache, URL builders and error paths are plain data and are unit-tested
//! without a network. The egui functions are thin renderers over those.

#[path = "net.rs"]
pub(crate) mod net;

#[path = "eq_status.rs"]
pub(crate) mod eq_status;

#[path = "eq_target_plot.rs"]
pub(crate) mod eq_target_plot;

use crate::settings::{
    HptfProcessing, HptfStandToEar, HptfStandToEarSource, HptfTargetPolicyCfg, Settings,
};
use abras_core::equal_loudness::TargetBasis;
use abras_core::hptf::autoeq::ParametricEq;
use abras_core::hptf::canal::{
    CanalPeakTuner, CanalTunerConfig, Judgment, Trial, TunerError, TunerState,
};
use abras_core::hptf::ensemble::{
    EnsembleChannel, EnsembleChannelStats, EnsembleMode, EnsembleStats, MeasurementEnsemble,
    MeasurementRig, MultiEnsemble, MultiEnsembleStats, UPPER_VARIANCE_DEFAULT_ALPHA,
    parse_measurement_ensemble_csv, parse_squiglink_tsv,
};
use abras_core::hptf::fec::{AcousticClass, FecPolicy, FecPrior, Iem711Params};
use abras_core::hptf::global_fit::RegularizeMode;
use abras_core::hptf::{AUTOEQ_SAMPLE_RATE, DEFAULT_CANAL_BAND_HZ, ProcessingChoices};
use abras_core::hrtf_dataset::{HutubsSubset, MeasuredSubject};
use abras_core::sofa::{Regime2Config, Regime2Report};
use abras_core::stand_to_ear::CaptureMode;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// A real AutoEq / Oratory1990 profile, embedded so the panel works headlessly.
///
/// Source: `results/oratory1990/over-ear/Sennheiser HD 600/Sennheiser HD 600
/// ParametricEQ.txt`, AutoEq commit `7ae0f56d53074872b028649617a22bbb4232feb7`.
pub const DEMO_PROFILE: &str = r#"Preamp: -6.3 dB
Filter 1: ON LSC Fc 105 Hz Gain 6.5 dB Q 0.70
Filter 2: ON PK Fc 125 Hz Gain -2.7 dB Q 0.55
Filter 3: ON PK Fc 8445 Hz Gain 3.3 dB Q 1.61
Filter 4: ON PK Fc 522 Hz Gain 0.7 dB Q 1.02
Filter 5: ON PK Fc 1298 Hz Gain -1.2 dB Q 2.14
Filter 6: ON HSC Fc 10000 Hz Gain -3.1 dB Q 0.70
Filter 7: ON PK Fc 3158 Hz Gain -1.8 dB Q 3.67
Filter 8: ON PK Fc 2166 Hz Gain 0.9 dB Q 3.32
Filter 9: ON PK Fc 6639 Hz Gain 2.2 dB Q 5.82
Filter 10: ON PK Fc 5433 Hz Gain -1.2 dB Q 5.70
"#;

pub const DEMO_SOURCE: &str = "built-in demo (AutoEq / Oratory1990 HD 600)";

/// Plot range: the full audio band, so the 2–14 kHz canal band is seen in context.
pub const PLOT_F_MIN_HZ: f64 = 20.0;
pub const PLOT_F_MAX_HZ: f64 = 20_000.0;
/// Log-spaced points in the plotted curve.
pub const PLOT_POINTS: usize = 320;
/// Log-spaced bins the ensemble is resampled onto before the statistics.
pub const ENSEMBLE_GRID_POINTS: usize = 480;
/// Fractional-octave smoothing applied to every curve before the statistics.
/// HyprEQ's CLI analyzes with `Some(1.0 / 6.0)` (`HyprEQ/src/main.rs:3100`);
/// the core parity fixtures use no smoothing so they isolate the mode
/// semantics, which is why this belongs to the import path, not the core API.
pub const ENSEMBLE_SMOOTH_OCT: f64 = 1.0 / 6.0;

pub const NO_AUDIO_NOTE: &str = "This process opens no audio device. A/B is synthesized here and \
     streamed to the running abras-pipewire daemon, which owns the sink: A is the compensated \
     canal peak at the trial gain and B is the fixed neutral reference. If no daemon is \
     reachable the panel says so and the state machine and its estimate keep working.";

/// Combined magnitude response of a profile, ready to draw.
#[derive(Clone, Debug, PartialEq)]
pub struct PlotCurve {
    pub freqs_hz: Vec<f64>,
    pub magnitude_db: Vec<f64>,
    /// Lower bound of the drawn dB axis (below every plotted value).
    pub db_min: f64,
    /// Upper bound of the drawn dB axis (above every plotted value).
    pub db_max: f64,
}

/// Log-spaced frequency grid from `f_min_hz` to `f_max_hz`, both inclusive.
pub fn log_grid(f_min_hz: f64, f_max_hz: f64, points: usize) -> Vec<f64> {
    if points == 0
        || !f_min_hz.is_finite()
        || !f_max_hz.is_finite()
        || f_min_hz <= 0.0
        || f_max_hz <= f_min_hz
    {
        return Vec::new();
    }
    if points == 1 {
        return vec![f_min_hz];
    }
    let log_span = (f_max_hz / f_min_hz).ln();
    (0..points)
        .map(|index| {
            let t = index as f64 / (points - 1) as f64;
            f_min_hz * (t * log_span).exp()
        })
        .collect()
}

/// The grid the ensemble statistics are computed on: the same 20 Hz–20 kHz band
/// as the plot, at [`ENSEMBLE_GRID_POINTS`] log-spaced bins.
pub fn ensemble_grid() -> Vec<f64> {
    log_grid(PLOT_F_MIN_HZ, PLOT_F_MAX_HZ, ENSEMBLE_GRID_POINTS)
}

/// Evaluate `profile` on a log grid from [`PLOT_F_MIN_HZ`] to [`PLOT_F_MAX_HZ`].
pub fn plot_curve(profile: &ParametricEq) -> Result<PlotCurve, String> {
    let freqs_hz = log_grid(PLOT_F_MIN_HZ, PLOT_F_MAX_HZ, PLOT_POINTS);
    let magnitude_db = profile
        .magnitude_db(&freqs_hz, AUTOEQ_SAMPLE_RATE)
        .map_err(|error| error.to_string())?;
    let data_min = magnitude_db.iter().copied().fold(f64::INFINITY, f64::min);
    let data_max = magnitude_db
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let (db_min, db_max) = db_bounds(data_min, data_max);
    Ok(PlotCurve {
        freqs_hz,
        magnitude_db,
        db_min,
        db_max,
    })
}

/// Axis bounds: at least a 12 dB window, 8 % headroom, never degenerate.
pub fn db_bounds(data_min: f64, data_max: f64) -> (f64, f64) {
    if !data_min.is_finite() || !data_max.is_finite() {
        return (-12.0, 6.0);
    }
    let span = (data_max - data_min).max(12.0);
    let pad = (span * 0.08).max(1.5);
    // Centre the guaranteed span on the data and add the headroom on each
    // side: padding the raw extremes alone collapses a flat profile to a
    // three-decibel sliver, which the axis contract above forbids.
    let centre = 0.5 * (data_min + data_max);
    let half = 0.5 * span + pad;
    (centre - half, centre + half)
}

/// Normalised horizontal position of `freq_hz` on the log axis: 0 = 20 Hz, 1 = 20 kHz.
pub fn freq_to_x_norm(freq_hz: f64) -> f64 {
    let ratio = (freq_hz / PLOT_F_MIN_HZ).ln() / (PLOT_F_MAX_HZ / PLOT_F_MIN_HZ).ln();
    ratio.clamp(0.0, 1.0)
}

/// Normalised vertical position of `db`: 0 = top (`db_max`), 1 = bottom (`db_min`).
pub fn db_to_y_norm(db: f64, db_min: f64, db_max: f64) -> f64 {
    if !db_min.is_finite() || !db_max.is_finite() || db_max <= db_min {
        return 0.5;
    }
    ((db_max - db) / (db_max - db_min)).clamp(0.0, 1.0)
}

/// One display row of the filter table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilterRow {
    pub index: usize,
    pub state: &'static str,
    pub kind: &'static str,
    pub freq: String,
    pub gain: String,
    pub q: String,
}

fn fmt_hz(freq_hz: f64) -> String {
    if (freq_hz - freq_hz.round()).abs() < 1e-9 {
        format!("{:.0} Hz", freq_hz)
    } else {
        format!("{freq_hz:.2} Hz")
    }
}

/// Presentation rows for every filter in file order.
pub fn filter_rows(profile: &ParametricEq) -> Vec<FilterRow> {
    profile
        .filters
        .iter()
        .enumerate()
        .map(|(index, filter)| FilterRow {
            index: index + 1,
            state: if filter.enabled { "ON" } else { "OFF" },
            kind: filter.kind.as_str(),
            freq: fmt_hz(filter.freq_hz),
            gain: format!("{:+.1} dB", filter.gain_db),
            q: format!("{:.2}", filter.q),
        })
        .collect()
}

/// Which parser accepts a selected database export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceParser {
    /// [`parse_measurement_ensemble_csv`]: a named frequency column plus dB
    /// columns, comma or semicolon separated.
    EnsembleCsv,
    /// [`parse_squiglink_tsv`]: headerless `frequency<TAB>magnitude` text.
    SquiglinkTsv,
    /// [`ParametricEq::parse`]: a `Preamp:` line plus `Filter N:` lines.
    ParametricEq,
}

/// A public headphone-measurement source together with the export format it
/// actually publishes.
///
/// Every entry was checked against the source itself on 2026-12-02. The URLs
/// and the reason `Fiik` is not listed live in
/// `docs/handoffs/gui-eq-databases-2026-12-02.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DatabaseSource {
    /// AutoEq measurement CSV (`frequency,raw`, comma separated).
    #[default]
    AutoEqCsv,
    /// Oratory1990 numeric measurements as redistributed by AutoEq.
    Oratory1990Csv,
    /// AutoEq / Oratory1990 / Squiglink parametric EQ export.
    ParametricEqTxt,
    /// Squiglink's "Export graph" text: tab separated and headerless.
    SquiglinkText,
}

impl DatabaseSource {
    /// Selector order: the CSV sources, the EQ export, then Squiglink's own
    /// tab-separated measurement text.
    pub const ALL: [Self; 4] = [
        Self::AutoEqCsv,
        Self::Oratory1990Csv,
        Self::ParametricEqTxt,
        Self::SquiglinkText,
    ];

    /// Short selector label.
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoEqCsv => "AutoEq — measurement CSV",
            Self::Oratory1990Csv => "Oratory1990 — measurement CSV (via AutoEq)",
            Self::ParametricEqTxt => "AutoEq / Oratory1990 / Squiglink — ParametricEQ.txt",
            Self::SquiglinkText => "Squiglink — measurement text (tab)",
        }
    }

    /// One line describing the published export and its layout.
    pub fn format_hint(self) -> &'static str {
        match self {
            Self::AutoEqCsv => {
                "Comma-separated CSV whose header names a frequency column (frequency,raw) and \
                 one further dB column per measurement — the layout of AutoEq's measurements/ tree."
            }
            Self::Oratory1990Csv => {
                "Oratory1990's numeric measurements as redistributed by AutoEq: the same \
                 frequency,raw CSV. Oratory's own published presets are PDFs, not CSV."
            }
            Self::ParametricEqTxt => {
                "Preamp: plus Filter N: lines. Routed to the Preset parser above: it is an EQ \
                 export, not an ensemble, so no cross-measurement statistics are computed."
            }
            Self::SquiglinkText => {
                "Squiglink measurement text: one file per channel, one frequency/level point per \
                 line (tab, space or comma separated). Real database exports — REW headers, \
                 `*` comments and saved/peak footers included — parse like the frontend's own \
                 tsvParse. Import the L and R files together; they accumulate into one ensemble."
            }
        }
    }

    /// The parser this export is routed to.
    pub fn parser(self) -> SourceParser {
        match self {
            Self::AutoEqCsv | Self::Oratory1990Csv => SourceParser::EnsembleCsv,
            Self::ParametricEqTxt => SourceParser::ParametricEq,
            Self::SquiglinkText => SourceParser::SquiglinkTsv,
        }
    }
}

/// The collapse orders the selector offers, in display order.
pub const ENSEMBLE_MODES: [EnsembleMode; 4] = [
    EnsembleMode::Average,
    EnsembleMode::Median,
    EnsembleMode::Rms,
    EnsembleMode::UpperVariance {
        alpha: UPPER_VARIANCE_DEFAULT_ALPHA,
    },
];

/// Selector label for a collapse mode.
pub fn mode_label(mode: EnsembleMode) -> &'static str {
    match mode {
        EnsembleMode::Average => "Average",
        EnsembleMode::Median => "Median",
        EnsembleMode::Rms => "RMS",
        EnsembleMode::UpperVariance { .. } => "Upper variance",
    }
}

fn mode_hint(mode: EnsembleMode) -> &'static str {
    match mode {
        EnsembleMode::Average => "Pointwise dB mean — only a baseline reference.",
        EnsembleMode::Median => "Pointwise median — survives one bad clamp or seal outlier.",
        EnsembleMode::Rms => {
            "Power-domain RMS average (Schärer & Lindau 2009; Lindau & Brinkmann 2012)."
        }
        EnsembleMode::UpperVariance { .. } => {
            "Median + α·1.4826·MAD — peak-safe upper envelope (Masiero & Fels 2011)."
        }
    }
}

/// Per-channel display summary (one entry per Left/Right/Unspecified group).
#[derive(Clone, Debug, PartialEq)]
pub struct EnsembleChannelSummary {
    pub channel: EnsembleChannel,
    pub files: usize,
    pub curves: usize,
    pub sigma_mean_db: f64,
    pub sigma_median_db: f64,
    pub sigma_max_db: f64,
}

/// Display summary of a parsed multi-file ensemble and its statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct EnsembleSummary {
    pub files: usize,
    pub curves: usize,
    pub rows: usize,
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub sigma_mean_db: f64,
    pub sigma_median_db: f64,
    pub sigma_max_db: f64,
    pub sigma_max_hz: f64,
    pub safe_min_db: f64,
    pub safe_max_db: f64,
    /// Per-channel groups, in `Left`, `Right`, `Unspecified` order.
    pub channels: Vec<EnsembleChannelSummary>,
}

fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        f64::NAN
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn channel_summary(group: &EnsembleChannelStats) -> EnsembleChannelSummary {
    let mut sigma_sorted = group.stats.sigma_r_db.clone();
    sigma_sorted.sort_by(|a, b| a.total_cmp(b));
    EnsembleChannelSummary {
        channel: group.channel,
        files: group.files,
        curves: group.curves,
        sigma_mean_db: mean_of(&group.stats.sigma_r_db),
        sigma_median_db: median_sorted(&sigma_sorted),
        sigma_max_db: group
            .stats
            .sigma_r_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max),
    }
}

/// Best-effort rig identity from a catalogue row label shaped
/// `model · source · [fixture] · [ear]` (`net::MeasurementRef::label`).
///
/// A plain file path names no rig. Catalogue callers that hold the row
/// metadata pass an explicit [`MeasurementRig`]; this fallback still stops two
/// label-only rows from different databases from silently mixing, because the
/// label always carries the publisher as its second segment.
fn rig_from_label(label: &str) -> MeasurementRig {
    let parts: Vec<&str> = label.split(" · ").collect();
    if parts.len() < 3 {
        return MeasurementRig::default();
    }
    let ear = EnsembleChannel::from_name(label);
    let body = if ear == EnsembleChannel::Unspecified {
        &parts[1..]
    } else {
        &parts[1..parts.len() - 1]
    };
    MeasurementRig {
        fixture: body[1..].join(" · "),
        setup: body[0].to_string(),
        ear,
        reseat: reseat_from_label(label, ear),
    }
}

/// The reseating number in a label's final ear token (`R2` -> 2).
fn reseat_from_label(label: &str, ear: EnsembleChannel) -> Option<u32> {
    if ear == EnsembleChannel::Unspecified {
        return None;
    }
    let tail = label.rsplit(" · ").next().unwrap_or(label);
    let digits: String = tail
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// Summarise the source span, the robust spread, and the collapsed range.
pub fn ensemble_summary(
    ensemble: &MultiEnsemble,
    stats: &EnsembleStats,
    channel_stats: &[EnsembleChannelStats],
) -> EnsembleSummary {
    let mut sigma_sorted = stats.sigma_r_db.clone();
    sigma_sorted.sort_by(|a, b| a.total_cmp(b));
    let mut sigma_max_db = f64::NEG_INFINITY;
    let mut sigma_max_hz = f64::NAN;
    for (&freq, &sigma) in stats.f_hz.iter().zip(stats.sigma_r_db.iter()) {
        if sigma > sigma_max_db {
            sigma_max_db = sigma;
            sigma_max_hz = freq;
        }
    }
    let f_min_hz = ensemble
        .members
        .iter()
        .filter_map(|member| member.ensemble.freq_hz.first().copied())
        .fold(f64::INFINITY, f64::min);
    let f_max_hz = ensemble
        .members
        .iter()
        .filter_map(|member| member.ensemble.freq_hz.last().copied())
        .fold(f64::NEG_INFINITY, f64::max);
    EnsembleSummary {
        files: ensemble.file_count(),
        curves: ensemble.count(),
        rows: ensemble.rows(),
        f_min_hz: if ensemble.is_empty() {
            f64::NAN
        } else {
            f_min_hz
        },
        f_max_hz: if ensemble.is_empty() {
            f64::NAN
        } else {
            f_max_hz
        },
        sigma_mean_db: mean_of(&stats.sigma_r_db),
        sigma_median_db: median_sorted(&sigma_sorted),
        sigma_max_db,
        sigma_max_hz,
        safe_min_db: stats.safe_db.iter().copied().fold(f64::INFINITY, f64::min),
        safe_max_db: stats
            .safe_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max),
        channels: channel_stats.iter().map(channel_summary).collect(),
    }
}

/// The processing settings the ensemble view hands to the render chain: the
/// collapse mode that produced the shown curve and the exact core choices a
/// bake must honour, plus the analyzed `σ_r(f)` knots. A bake that takes this
/// instead of hardcoding `Policy::auto` / an unconditional `σ_fec` makes the
/// panel's selectors effective: this plan is those selectors resolved
/// against the measurement.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcessingPlan {
    pub mode: EnsembleMode,
    /// Regularize + FEC gates, in the core's bake-facing form.
    pub choices: ProcessingChoices,
    /// `(f, σ_r(f))` from the current analysis, ready for the bake's
    /// `sigma_r_db`; `None` until an ensemble has been analyzed.
    pub sigma_r_db: Option<Vec<(f64, f64)>>,
    /// The same knots split by channel (L/R/reseatings). Diagnostic: the bake
    /// consumes the combined `sigma_r_db` above.
    pub per_channel_sigma_r_db: Vec<(EnsembleChannel, Vec<(f64, f64)>)>,
    /// Whether the FEC prior is applied after the Auto/Off gate.
    pub fec_enabled: bool,
    /// `σ_fec` at the 7 kHz envelope peak after the gate, in dB.
    pub fec_sigma_peak_db: f64,
}

impl ProcessingPlan {
    /// The Regime-2 config this plan names (the accepted H4 §3 mapping).
    ///
    /// `target` is the parsed `hptf.target_curve` knot list — caller data,
    /// never synthesized — and `canal_gain_db` is the persisted
    /// `hptf.canal_gain_db` preference. The core owns the preamp fold and the
    /// canal peaking stage; nothing here applies either.
    ///
    /// `mode`/`alpha` are deliberately absent: they produced the `σ_r` knots
    /// this plan carries, and the bake consumes the knots, not the selector.
    #[must_use]
    pub fn regime2_config(&self, target: Vec<(f64, f64)>, canal_gain_db: f64) -> Regime2Config {
        let mut cfg = Regime2Config::new(target);
        cfg.regularize = self.choices.regularize;
        cfg.fec = match self.choices.acoustic_class {
            AcousticClass::OpenBack => FecPrior::OpenBack,
            AcousticClass::ClosedBack => FecPrior::ClosedBack,
            AcousticClass::InEar => FecPrior::Iem711(Iem711Params::default()),
            // The documented conservative default (H4 §3): an unknown class is
            // treated as a sealed cup, and the panel states the prior it used.
            AcousticClass::Unknown => FecPrior::ClosedBack,
        };
        // `fec_enabled` is authoritative: `FecPolicy::Off` is false, and the
        // Auto gate already yields false for an unknown or open-back class.
        cfg.fec_uncertainty = self.fec_enabled;
        cfg.sigma_r_db = self.sigma_r_db.clone();
        cfg.canal_gain_db = canal_gain_db;
        // The action always bakes; `enabled = false` is the core bit-identity
        // test path, never a state this plan can request.
        cfg.enabled = true;
        cfg
    }
}

// ---------------------------------------------------------------------------
// Target-as-head reference view
// ---------------------------------------------------------------------------

/// Reference frequency the as-head view anchors at: the core HpTF
/// normalization point ([`abras_core::hptf::DEFAULT_REFERENCE_FREQ_HZ`]).
pub const TARGET_AS_HEAD_REFERENCE_HZ: f64 = abras_core::hptf::DEFAULT_REFERENCE_FREQ_HZ;

/// `ABRAS_SABOTAGE_HPTF_TARGET_AS_HEAD=1|true` skips the level anchor, so the
/// as-head panel test can be shown red without editing the source. GUI
/// test-only (`crate::ipc::gui_sabotage`), affirmative-only.
pub const SABOTAGE_TARGET_AS_HEAD: &str = "ABRAS_SABOTAGE_HPTF_TARGET_AS_HEAD";

/// `ABRAS_SABOTAGE_HPTF_TARGET_UNPERSISTED=1|true` stops the panel's
/// `hptf.target_curve` write-through, so the persistence test can be shown
/// red without editing the source. GUI test-only (`crate::ipc::gui_sabotage`),
/// affirmative-only.
pub const SABOTAGE_TARGET_UNPERSISTED: &str = "ABRAS_SABOTAGE_HPTF_TARGET_UNPERSISTED";

/// `ABRAS_SABOTAGE_HPTF_SELECTION_UNPERSISTED=1|true` stops the panel's
/// `hptf.target_selection` write-through, so the selection-restart test can be
/// shown red without editing the source. GUI test-only
/// (`crate::ipc::gui_sabotage`), affirmative-only.
pub const SABOTAGE_SELECTION_UNPERSISTED: &str = "ABRAS_SABOTAGE_HPTF_SELECTION_UNPERSISTED";

/// `ABRAS_SABOTAGE_HPTF_BAKE_IGNORES_SELECTION=1|true` makes the bake resolve
/// the `kb5000_7` file recipe whatever the target picker names, so the
/// bundled-target test can be shown red without editing the source. GUI
/// test-only (`crate::ipc::gui_sabotage`), affirmative-only.
pub const SABOTAGE_BAKE_IGNORES_SELECTION: &str = "ABRAS_SABOTAGE_HPTF_BAKE_IGNORES_SELECTION";

/// How the target trace's dB reference is chosen.
///
/// A published target curve carries the reference of the fixture it was
/// defined on; the panel's main trace is the raw subject response in the
/// measured head's own dB reference. Drawing the published curve over that
/// head makes `target − measured` depend on the two unrelated offsets, so the
/// correction saturates at its clamp. The as-head view re-references the
/// target onto the measured head at [`TARGET_AS_HEAD_REFERENCE_HZ`], which is
/// what makes the two traces and their correction share one dB reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetReference {
    /// The recipe exactly as published on its own measurement fixture.
    Published,
    /// The target level-anchored onto the measured head at the HpTF reference.
    AsHead,
}

impl TargetReference {
    /// Both views, in selector order (the shipped default first).
    pub const ALL: [Self; 2] = [Self::AsHead, Self::Published];

    /// The selector label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::AsHead => "Target as head (1 kHz)",
            Self::Published => "As published",
        }
    }
}

/// The target re-referenced onto the measured head.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetAsHead {
    /// `target_db + offset_db` on the plot's frequency grid, dB. A non-finite
    /// published point stays non-finite instead of being invented.
    pub target_db: Vec<f64>,
    /// `measured(ref) − target(ref)`, dB: the level shift that put the target
    /// on the head.
    pub offset_db: f64,
    /// The reference frequency the anchor used, Hz.
    pub reference_hz: f64,
}

/// Re-reference `target_db` onto the measured head at `reference_hz`.
///
/// Both curves are sampled at the reference with the crate PCHIP in
/// `log10(f)` — the same interpolator [`abras_core::hptf_target`] uses — and
/// the target is shifted by `measured(ref) − target(ref)`. The result is in
/// the measured curve's dB reference, so `target − measured` is the actual
/// deviation.
///
/// Returns `None` when the grids differ in length, hold fewer than two points,
/// name a non-positive/non-finite frequency, or the reference cannot be
/// sampled finitely; nothing is fabricated.
#[must_use]
pub fn target_as_head_db(
    freqs_hz: &[f64],
    target_db: &[f64],
    measured_db: &[f64],
    reference_hz: f64,
) -> Option<TargetAsHead> {
    if freqs_hz.len() != target_db.len()
        || freqs_hz.len() != measured_db.len()
        || freqs_hz.len() < 2
        || !reference_hz.is_finite()
        || reference_hz <= 0.0
        || freqs_hz.iter().any(|&hz| !hz.is_finite() || hz <= 0.0)
    {
        return None;
    }
    let target = abras_core::pchip::Pchip::new(freqs_hz, target_db);
    let measured = abras_core::pchip::Pchip::new(freqs_hz, measured_db);
    let target_ref = target.eval(reference_hz);
    let measured_ref = measured.eval(reference_hz);
    if !target_ref.is_finite() || !measured_ref.is_finite() {
        return None;
    }
    // SABOTAGE (env-gated, test-only): skip the anchor, so the target stays on
    // its published fixture and the as-head test goes red.
    let offset_db = if crate::ipc::gui_sabotage(SABOTAGE_TARGET_AS_HEAD) {
        0.0
    } else {
        measured_ref - target_ref
    };
    if !offset_db.is_finite() {
        return None;
    }
    let target_db = target_db
        .iter()
        .map(|&db| if db.is_finite() { db + offset_db } else { db })
        .collect();
    Some(TargetAsHead {
        target_db,
        offset_db,
        reference_hz,
    })
}

/// A frequency as the legend prints it: the 1 kHz anchor reads `1 kHz`.
fn reference_hz_label(hz: f64) -> String {
    if (hz - 1_000.0).abs() < 1e-9 {
        "1 kHz".to_string()
    } else if hz >= 1_000.0 {
        format!("{:.1} kHz", hz / 1_000.0)
    } else {
        format!("{hz:.0} Hz")
    }
}

/// Re-reference an overlay for `reference`, returning the plot to draw and the
/// anchor offset in dB when the target was put on the head.
///
/// `AsHead` shifts the target curve and recomputes the applied correction and
/// its maximum from the shifted curve; the labels name the reference and the
/// units (`dB re measured`). `Published` returns the plot unchanged. When the
/// anchor cannot be formed the published plot is returned with `None`, so the
/// caller keeps drawing a real curve and can say why the anchor was skipped.
#[must_use]
pub fn reference_target_plot(
    mut plot: eq_target_plot::TargetPlot,
    reference: TargetReference,
    measured_db: &[f64],
) -> (eq_target_plot::TargetPlot, Option<f64>) {
    if reference == TargetReference::Published {
        return (plot, None);
    }
    let Some(head) = target_as_head_db(
        &plot.freqs_hz,
        &plot.target_db,
        measured_db,
        TARGET_AS_HEAD_REFERENCE_HZ,
    ) else {
        return (plot, None);
    };
    let title = plot
        .target_label
        .strip_suffix(" target")
        .unwrap_or(&plot.target_label)
        .to_string();
    let reference_label = reference_hz_label(head.reference_hz);
    plot.applied_db = eq_target_plot::applied_eq_db(&head.target_db, measured_db);
    plot.max_abs_applied_db = plot
        .applied_db
        .iter()
        .copied()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    plot.target_db = head.target_db;
    plot.target_label = format!("{title} target as head @ {reference_label} (dB re measured)");
    plot.applied_label = format!("applied EQ ({title} target as head − measured)");
    (plot, Some(head.offset_db))
}

/// Ensemble import state: every accumulated file, the combined statistics, the
/// per-channel statistics, and the collapsed curve or typed error.
#[derive(Clone, Debug)]
pub struct EnsemblePanel {
    pub source: DatabaseSource,
    pub path_text: String,
    pub mode: EnsembleMode,
    /// Weight `α` used when `mode` is `UpperVariance`.
    pub upper_alpha: f64,
    pub regularize: RegularizeMode,
    pub fec: FecPolicy,
    pub acoustic_class: AcousticClass,
    /// Channel forced onto the next imports; `None` classifies each file name.
    pub channel_override: Option<EnsembleChannel>,
    /// Files imported into this ensemble; each new import accumulates.
    pub multi: MultiEnsemble,
    /// Combined statistics across every file.
    pub stats: Option<EnsembleStats>,
    /// Per-channel statistics (Left/Right/reseatings), in channel order.
    pub channel_stats: Vec<EnsembleChannelStats>,
    pub curve: Option<PlotCurve>,
    pub error: Option<String>,
    pub note: Option<String>,
    /// Operator path to the KB5000_7 baseline (`kb5000_7.csv`), editable.
    pub target_path_text: String,
    /// `KB5000_7` target plus the applied-EQ correction, when the baseline
    /// resolved. `None` when it is absent or unusable — never fabricated.
    pub target_plot: Option<eq_target_plot::TargetPlot>,
    /// Typed notice when no target/EQ overlay can be drawn; names
    /// `kb5000_7.csv` (and every searched location when discovery ran).
    pub target_notice: Option<String>,
    /// Selected target trace: the default `kb5000_7` operator baseline or a
    /// bundled `autoeq:*` catalogue curve.
    pub target_selection: String,
    /// How the target trace is referenced to the measured head.
    pub target_reference: TargetReference,
    /// The level offset the as-head view applied, dB; `None` in the published
    /// view or when the anchor could not be formed (the published target is
    /// then drawn).
    pub target_head_offset_db: Option<f64>,
    /// The operator edited the path, so the persisted default must not
    /// overwrite it.
    target_manual: bool,
    /// Discovery has already run once; the resolver must not be re-run on
    /// every frame while no baseline exists.
    target_discovery_attempted: bool,
    /// The overlay must be rebuilt for the current curve/path.
    target_dirty: bool,
    /// The operator edited the target field since the last persist, so the
    /// parent writes it through to `hptf.target_curve`.
    target_edit_pending: bool,
    /// The last `hptf.target_curve` value adopted from Settings: a profile
    /// load that changes it replaces the field even after an operator edit,
    /// while the same value is never re-adopted over one.
    last_adopted_target: Option<PathBuf>,
    /// The last `hptf.target_selection` value adopted from Settings: a
    /// startup or config load that changes it replaces the picker even after
    /// an in-tab edit, while the same key is never re-adopted over one.
    last_adopted_selection: Option<String>,
}

impl Default for EnsemblePanel {
    fn default() -> Self {
        Self {
            source: DatabaseSource::default(),
            path_text: String::new(),
            // Defaults: RMS collapse (HyprEQ's robust power average),
            // automatic regularization, and the FEC prior on Auto (which
            // applies only once the class is closed-back/IEM).
            mode: EnsembleMode::Rms,
            upper_alpha: UPPER_VARIANCE_DEFAULT_ALPHA,
            regularize: RegularizeMode::Auto,
            fec: FecPolicy::Auto,
            acoustic_class: AcousticClass::Unknown,
            channel_override: None,
            multi: MultiEnsemble::new(),
            stats: None,
            channel_stats: Vec::new(),
            curve: None,
            error: None,
            note: None,
            target_path_text: String::new(),
            target_plot: None,
            target_notice: None,
            target_selection: eq_target_plot::RECIPE.to_string(),
            target_reference: TargetReference::AsHead,
            target_head_offset_db: None,
            target_manual: false,
            target_discovery_attempted: false,
            target_dirty: true,
            target_edit_pending: false,
            last_adopted_target: None,
            last_adopted_selection: None,
        }
    }
}

impl EnsemblePanel {
    /// Parse `text` as a measurement CSV and add it to the ensemble. The rig is
    /// best-effort label metadata; catalogue callers pass one explicitly.
    pub fn load_text(&mut self, text: &str, source: &str) -> bool {
        self.load_text_with_rig(text, source, rig_from_label(source))
    }

    /// Parse `text` as a measurement CSV and add it under an explicit rig.
    pub fn load_text_with_rig(&mut self, text: &str, source: &str, rig: MeasurementRig) -> bool {
        match parse_measurement_ensemble_csv(text) {
            Ok(ensemble) => self.install_with_rig(ensemble, source, rig),
            Err(error) => self.fail(source, &error),
        }
    }

    /// Parse one file of Squiglink measurement text and add it to the ensemble.
    pub fn load_squiglink_text(&mut self, text: &str, source: &str) -> bool {
        self.load_squiglink_text_with_rig(text, source, rig_from_label(source))
    }

    /// Parse one file of Squiglink text and add it under an explicit rig. The
    /// catalogue flow builds the rig from the row metadata
    /// (`fixture`/`setup`/`ear`/`reseat`) and passes it here.
    pub fn load_squiglink_text_with_rig(
        &mut self,
        text: &str,
        source: &str,
        rig: MeasurementRig,
    ) -> bool {
        match parse_squiglink_tsv(text) {
            Ok(ensemble) => self.install_with_rig(ensemble, source, rig),
            Err(error) => self.fail(source, &error),
        }
    }

    /// Add one parsed file to the ensemble and reanalyze. A file measured on a
    /// different rig, or one whose curves cannot be resampled, is refused
    /// without discarding the files already imported; a `source` imported twice
    /// replaces its earlier member.
    fn install_with_rig(
        &mut self,
        ensemble: MeasurementEnsemble,
        source: &str,
        mut rig: MeasurementRig,
    ) -> bool {
        let channel = self
            .channel_override
            .unwrap_or_else(|| EnsembleChannel::from_name(source));
        rig.ear = channel;
        let mut candidate = self.multi.clone();
        if let Err(mismatch) = candidate.push_file_with_rig(source, channel, rig, ensemble) {
            return self.fail(source, mismatch);
        }
        let grid = ensemble_grid();
        match candidate.analyze(&grid, Some(ENSEMBLE_SMOOTH_OCT), self.effective_mode()) {
            Some(stats) => {
                self.multi = candidate;
                self.note = None;
                self.apply_stats(stats);
                true
            }
            None => {
                self.note = None;
                self.error = Some(format!(
                    "{source}: no measurement curve has at least two finite points on the \
                     analysis grid"
                ));
                false
            }
        }
    }

    /// Record a typed import error but keep any ensemble already accumulated:
    /// a typo in a second path must not wipe the first file.
    fn fail(&mut self, source: &str, error: impl std::fmt::Display) -> bool {
        self.note = None;
        self.error = Some(format!("{source}: {error}"));
        false
    }

    /// Install one analysis result: combined stats, per-channel stats and the
    /// drawn curve all come from the same resampled curves.
    fn apply_stats(&mut self, stats: MultiEnsembleStats) {
        let data_min = stats
            .overall
            .safe_db
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let data_max = stats
            .overall
            .safe_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let (db_min, db_max) = db_bounds(data_min, data_max);
        self.curve = Some(PlotCurve {
            freqs_hz: stats.overall.f_hz.clone(),
            magnitude_db: stats.overall.safe_db.clone(),
            db_min,
            db_max,
        });
        self.stats = Some(stats.overall);
        self.channel_stats = stats.per_channel;
        self.error = None;
        // A new measured curve invalidates the target/EQ overlay.
        self.target_dirty = true;
    }

    /// Change the collapse mode and recompute the statistics. Selecting
    /// `UpperVariance` carries the panel's current `α` rather than the
    /// selector constant's default.
    pub fn set_mode(&mut self, mode: EnsembleMode) {
        self.mode = match mode {
            EnsembleMode::UpperVariance { .. } => EnsembleMode::UpperVariance {
                alpha: self.upper_alpha,
            },
            other => other,
        };
        let _ = self.reanalyze();
    }

    /// Set the upper-variance weight (clamped to 0–10) and recompute.
    pub fn set_upper_alpha(&mut self, alpha: f64) {
        self.upper_alpha = if alpha.is_finite() {
            alpha.clamp(0.0, 10.0)
        } else {
            UPPER_VARIANCE_DEFAULT_ALPHA
        };
        if matches!(self.mode, EnsembleMode::UpperVariance { .. }) {
            self.mode = EnsembleMode::UpperVariance {
                alpha: self.upper_alpha,
            };
        }
        let _ = self.reanalyze();
    }

    /// The mode actually used. The sabotage switch forces `Average` behind the
    /// selector's back so the mode-selection test can be shown red without
    /// editing the source; like every GUI switch it enables only on an exact
    /// `1`/`true` (never `=0` or an empty value).
    fn effective_mode(&self) -> EnsembleMode {
        if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ENSEMBLE_MODE") {
            EnsembleMode::Average
        } else {
            match self.mode {
                EnsembleMode::UpperVariance { .. } => EnsembleMode::UpperVariance {
                    alpha: self.upper_alpha,
                },
                other => other,
            }
        }
    }

    /// The resolved processing choice for the current import settings.
    pub fn processing_plan(&self) -> ProcessingPlan {
        let choices = ProcessingChoices {
            regularize: self.regularize,
            fec: self.fec,
            acoustic_class: self.acoustic_class,
        };
        ProcessingPlan {
            mode: self.effective_mode(),
            choices,
            sigma_r_db: self
                .stats
                .as_ref()
                .map(EnsembleStats::sigma_r_knots)
                .filter(|knots| knots.len() >= 2),
            per_channel_sigma_r_db: self
                .channel_stats
                .iter()
                .map(|group| (group.channel, group.stats.sigma_r_knots()))
                .filter(|(_, knots)| knots.len() >= 2)
                .collect(),
            fec_enabled: choices.fec.applies(choices.acoustic_class),
            fec_sigma_peak_db: choices.fec_sigma_db(7_000.0),
        }
    }

    /// One line describing the resolved plan, including whether Auto turned
    /// the FEC prior on for the selected acoustic class.
    pub fn processing_line(&self) -> String {
        let plan = self.processing_plan();
        let mode = match plan.mode {
            EnsembleMode::UpperVariance { alpha } => format!("Upper variance (α {alpha:.2})"),
            other => mode_label(other).to_string(),
        };
        let fec = if plan.fec_enabled {
            format!(
                "FEC {} → on for {} (σ_fec {:.2} dB @ 7 kHz)",
                plan.choices.fec.label(),
                plan.choices.acoustic_class.label(),
                plan.fec_sigma_peak_db
            )
        } else {
            format!(
                "FEC {} → off for {} (σ_fec 0 dB)",
                plan.choices.fec.label(),
                plan.choices.acoustic_class.label()
            )
        };
        format!(
            "Processing plan: {mode} · regularize {} · {fec}",
            plan.choices.regularize.label()
        )
    }

    /// The persisted `hptf.processing` value these selectors currently name.
    #[must_use]
    pub fn processing(&self) -> HptfProcessing {
        HptfProcessing {
            mode: self.mode,
            alpha: self.upper_alpha,
            regularize: self.regularize,
            fec: self.fec,
            acoustic_class: self.acoustic_class,
        }
    }

    /// Replace the selectors from a loaded `hptf.processing` section.
    ///
    /// The collapse mode and α change the shown statistics, so they reanalyze
    /// an installed ensemble; the regularize/FEC/class selectors only feed the
    /// bake plan and cost nothing.
    pub fn set_processing(&mut self, processing: HptfProcessing) {
        let alpha = if processing.alpha.is_finite() {
            processing.alpha.clamp(0.0, 10.0)
        } else {
            UPPER_VARIANCE_DEFAULT_ALPHA
        };
        let collapse_changed = !self.mode.same_kind(processing.mode) || self.upper_alpha != alpha;
        self.upper_alpha = alpha;
        self.mode = match processing.mode {
            EnsembleMode::UpperVariance { .. } => EnsembleMode::UpperVariance {
                alpha: self.upper_alpha,
            },
            other => other,
        };
        self.regularize = processing.regularize;
        self.fec = processing.fec;
        self.acoustic_class = processing.acoustic_class;
        if collapse_changed {
            let _ = self.reanalyze();
        }
    }

    /// Resample every accumulated file onto [`ensemble_grid`] and rebuild the
    /// curve. Curves are smoothed before the statistics exactly as HyprEQ's
    /// CLI does (`Some(1.0 / 6.0)`, `HyprEQ/src/main.rs:3100`); the
    /// upper-variance envelope is defined over those smoothed curves.
    fn reanalyze(&mut self) -> bool {
        if self.multi.is_empty() {
            self.stats = None;
            self.channel_stats.clear();
            self.curve = None;
            return false;
        }
        let grid = ensemble_grid();
        match self
            .multi
            .analyze(&grid, Some(ENSEMBLE_SMOOTH_OCT), self.effective_mode())
        {
            Some(stats) => {
                self.apply_stats(stats);
                true
            }
            None => {
                self.stats = None;
                self.channel_stats.clear();
                self.curve = None;
                false
            }
        }
    }

    /// Display summary, when an ensemble and its statistics are both loaded.
    pub fn summary(&self) -> Option<EnsembleSummary> {
        let stats = self.stats.as_ref()?;
        if self.multi.is_empty() {
            return None;
        }
        Some(ensemble_summary(&self.multi, stats, &self.channel_stats))
    }

    fn clear_result(&mut self) {
        self.multi.clear();
        self.stats = None;
        self.channel_stats.clear();
        self.curve = None;
        self.target_plot = None;
        self.target_notice = None;
        self.target_head_offset_db = None;
        self.target_dirty = true;
    }

    /// Select the target reference view. Returns whether it changed; a change
    /// invalidates the drawn overlay, an unchanged selection does not.
    pub fn set_target_reference(&mut self, reference: TargetReference) -> bool {
        if self.target_reference == reference {
            return false;
        }
        self.target_reference = reference;
        self.target_dirty = true;
        true
    }

    /// One line describing the selected target reference and its units.
    fn target_reference_hint(&self) -> String {
        let clamp = abras_core::sofa::KB5000_BRIDGE_CLAMP_DB;
        let reference = reference_hz_label(TARGET_AS_HEAD_REFERENCE_HZ);
        match self.target_reference {
            TargetReference::AsHead => format!(
                "Target as head: the target is level-anchored to the measured response at \
                 {reference} (the core HpTF reference), so both traces share the head's dB \
                 reference and target − measured is a real deviation. As published keeps the \
                 recipe on its own fixture, where the correction can saturate at ±{clamp:.1} dB."
            ),
            TargetReference::Published => format!(
                "As published: the recipe keeps its own fixture's reference, so its absolute \
                 level is unrelated to this head and the drawn correction may sit at the \
                 ±{clamp:.1} dB clamp. Select \"Target as head\" to level-anchor it at \
                 {reference}."
            ),
        }
    }

    /// Adopt the persisted `hptf.target_curve` as the baseline path until the
    /// operator edits the field; the field owns the value afterwards. A load
    /// that changes the persisted key replaces the field even after an edit,
    /// while the same value is never re-adopted over one. When no persisted
    /// path exists, show the path the discovery resolver found (if any) so the
    /// operator can see which copy is in use.
    pub fn adopt_settings_target(&mut self, path: Option<&Path>) {
        let persisted = path.map(Path::to_path_buf);
        if persisted != self.last_adopted_target {
            self.last_adopted_target = persisted.clone();
            if let Some(path) = persisted {
                self.target_manual = false;
                self.target_path_text = path.display().to_string();
                self.target_dirty = true;
                return;
            }
            // The key was cleared by a load; keep whatever the operator typed.
        }
        if self.target_manual || !self.target_path_text.trim().is_empty() {
            return;
        }
        // Discovery touches the environment and up to four paths; run it once
        // per panel, not on every frame while no baseline exists.
        if !self.target_discovery_attempted {
            self.target_discovery_attempted = true;
            if let Some(path) = abras_core::hptf_target::resolve_kb5000_baseline(None) {
                self.target_path_text = path.display().to_string();
                self.target_dirty = true;
            }
        }
    }

    /// Adopt the persisted `hptf.target_selection` token when the key changes
    /// (a startup or a config load). The picker owns the value in between; an
    /// in-tab edit is written back by [`Self::persist_target_selection`], so
    /// the same key is never re-adopted over one.
    ///
    /// Only the picker's own keys are adoptable: [`eq_target_plot::RECIPE`]
    /// (`kb5000_7`, in any case) or one of
    /// [`eq_target_plot::bundled_preset_keys`]. A token that merely resolves
    /// through the catalogue — an alias (`unity`, `0db`), a non-bundled preset
    /// (`flat`, `harman-2018`), the normalized `kb5000-7` spelling, or an
    /// unknown key — is not offered by the combo box, so it falls back to the
    /// default [`eq_target_plot::RECIPE`] rather than leaving the picker on a
    /// value the operator cannot re-select. A bundled key is adopted under its
    /// canonical catalogue spelling, so a hand-edited config cannot change the
    /// token's case or spelling. `Settings::load_config` itself keeps any
    /// catalogue-resolving token as typed and falls back for an unknown one
    /// (see `hptf_target_selection_falls_back_when_missing_or_unknown`); this
    /// adoption narrows that to the picker's set, and an empty value in a
    /// hand-built Settings falls back the same way.
    pub fn adopt_settings_selection(&mut self, persisted: &str) {
        let key = persisted.trim();
        let key = if key.eq_ignore_ascii_case(eq_target_plot::RECIPE) {
            eq_target_plot::RECIPE
        } else {
            eq_target_plot::bundled_preset_keys()
                .into_iter()
                .find(|bundled| bundled.eq_ignore_ascii_case(key))
                .unwrap_or(eq_target_plot::RECIPE)
        };
        if self.last_adopted_selection.as_deref() == Some(key) {
            return;
        }
        self.last_adopted_selection = Some(key.to_string());
        if self.target_selection == key {
            return;
        }
        self.target_selection = key.to_string();
        self.target_dirty = true;
    }

    /// Write the picker's selection through to `hptf.target_selection`,
    /// independent of the `hptf.target_curve` path, so a bundled `autoeq:*`
    /// choice survives a config save/load. Returns whether Settings changed.
    ///
    /// The write is idempotent: once the key and the picker agree (the state
    /// [`Self::adopt_settings_selection`] establishes), a frame writes nothing
    /// and an in-tab edit is the only thing that changes the key again.
    pub fn persist_target_selection(&mut self, settings: &mut Settings) -> bool {
        if settings.hptf_target_selection == self.target_selection {
            return false;
        }
        if crate::ipc::gui_sabotage(SABOTAGE_SELECTION_UNPERSISTED) {
            // SABOTAGE (env-gated, test-only): drop the write, so
            // `the_target_selection_survives_restart_through_settings` goes red.
            return false;
        }
        settings.hptf_target_selection = self.target_selection.clone();
        true
    }

    /// Write the operator's target-field edit through to `hptf.target_curve`,
    /// so the Regime-2 bake and the Easy-mode plan consume the same file the
    /// overlay draws. Returns whether Settings changed.
    ///
    /// Only the file-based `kb5000_7` recipe has a persistable path; a bundled
    /// `autoeq:*` curve is drawn from the binary and leaves the key alone.
    /// Clearing the field clears the key: the field is the source of truth, so
    /// the bake refuses the same state the panel displays.
    pub fn persist_target_curve(&mut self, settings: &mut Settings) -> bool {
        if !self.target_edit_pending {
            return false;
        }
        self.target_edit_pending = false;
        if !self
            .target_selection
            .eq_ignore_ascii_case(eq_target_plot::RECIPE)
        {
            return false;
        }
        let text = self.target_path_text.trim();
        let path = (!text.is_empty()).then(|| PathBuf::from(text));
        if path.as_ref() == Some(&settings.hptf_target_curve)
            || (path.is_none() && settings.hptf_target_curve.as_os_str().is_empty())
        {
            return false;
        }
        if crate::ipc::gui_sabotage(SABOTAGE_TARGET_UNPERSISTED) {
            // SABOTAGE (env-gated, test-only): drop the write, so
            // `the_target_field_persists_as_the_bake_target` goes red.
            return false;
        }
        settings.hptf_target_curve = path.unwrap_or_default();
        true
    }

    /// Rebuild the KB5000_7 target and applied-EQ overlay for the current
    /// measured curve. A missing or unusable baseline stores the typed notice
    /// and leaves `target_plot` empty; no target is fabricated.
    fn rebuild_target_plot(&mut self) {
        self.target_dirty = false;
        let Some(curve) = self.curve.as_ref() else {
            self.target_plot = None;
            self.target_notice = None;
            self.target_head_offset_db = None;
            return;
        };
        // KB5000_7 resolves the operator's path or the documented discovery
        // roots; a bundled `autoeq:*` selection draws its embedded curve and
        // never reads a user file.
        let outcome = eq_target_plot::build_from_selection(
            &self.target_selection,
            &self.target_path_text,
            &curve.freqs_hz,
            &curve.magnitude_db,
        );
        // The as-head view needs the measured curve after the target is built,
        // so resolve both before touching `self` (the borrow of `curve` ends
        // here).
        let reference = self.target_reference;
        let referenced = match outcome {
            Ok(plot) => {
                let (plot, offset) = reference_target_plot(plot, reference, &curve.magnitude_db);
                Ok((plot, offset))
            }
            Err(error) => Err(error),
        };
        match referenced {
            Ok((plot, offset)) => {
                self.target_head_offset_db = offset;
                self.target_plot = Some(plot);
                self.target_notice = (reference == TargetReference::AsHead && offset.is_none())
                    .then(|| {
                        format!(
                            "target as head: the measured curve has no finite level at {}; \
                             drawing the target as published",
                            reference_hz_label(TARGET_AS_HEAD_REFERENCE_HZ)
                        )
                    });
            }
            Err(error) => {
                self.target_plot = None;
                self.target_head_offset_db = None;
                self.target_notice = Some(error.to_string());
            }
        }
    }

    /// One line for the section header: the measured summary, the routing note,
    /// or the typed error.
    pub fn status_line(&self) -> String {
        if let Some(error) = &self.error {
            return format!("Import failed: {error}");
        }
        if let Some(note) = &self.note {
            return note.clone();
        }
        match self.summary() {
            Some(summary) => {
                let mut line = format!(
                    "{} file(s) · {} curves × {} rows · {}–{} · σ_r mean {:.2} dB, median \
                     {:.2} dB, max {:.2} dB @ {} · {} collapse range {:+.1} to {:+.1} dB",
                    summary.files,
                    summary.curves,
                    summary.rows,
                    fmt_hz(summary.f_min_hz),
                    fmt_hz(summary.f_max_hz),
                    summary.sigma_mean_db,
                    summary.sigma_median_db,
                    summary.sigma_max_db,
                    fmt_hz(summary.sigma_max_hz),
                    mode_label(self.effective_mode()),
                    summary.safe_min_db,
                    summary.safe_max_db,
                );
                // A multi-file or channel-labelled import reports the
                // per-channel σ_r the combined value hides.
                if self.multi.file_count() > 1 || self.channel_stats.len() > 1 {
                    for channel in &summary.channels {
                        line.push_str(&format!(
                            " · {} σ_r mean {:.2} dB, max {:.2} dB ({} file(s))",
                            channel.channel.label(),
                            channel.sigma_mean_db,
                            channel.sigma_max_db,
                            channel.files,
                        ));
                    }
                }
                line
            }
            None => "No measurement ensemble loaded".to_string(),
        }
    }

    /// Draw the ensemble section. Returns whether Import was clicked; the parent
    /// owns file reading so a ParametricEQ export can be routed to the Preset panel.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> bool {
        ui.heading("Measurement ensemble");
        ui.label(
            "Import one or more measurement files — a CSV with one frequency column and one dB \
             column per placement, or Squiglink measurement text (one channel per file). Every \
             import accumulates into one ensemble; files named L/R (or R1… reseatings) are \
             grouped into per-channel σ_r(f). The curves are resampled onto a log grid; the \
             section shows the combined and per-channel spread and one collapsed curve. A \
             target and the applied EQ (target − measurement, regularized to ±3.5 dB) are \
             drawn over it; by default the target is re-referenced onto this head at 1 kHz \
             (the core HpTF reference), so both traces share one dB reference. The KB5000_7 \
             baseline is measurement data you supply as `kb5000_7.csv`; a bundled AutoEq \
             curve needs no file. The spread and the plot are a view; the selected target is \
             the one the Regime-2 bake section consumes.",
        );

        let mut source = self.source;
        egui::ComboBox::from_id_salt("hptf_ensemble_source")
            .selected_text(source.label())
            .width(380.0)
            .show_ui(ui, |ui| {
                for candidate in DatabaseSource::ALL {
                    ui.selectable_value(&mut source, candidate, candidate.label());
                }
            });
        self.source = source;
        ui.label(self.source.format_hint());
        let hint = match self.source.parser() {
            SourceParser::EnsembleCsv => "/path/to/measurements.csv — one path per line",
            SourceParser::SquiglinkTsv => {
                "/path/to/B27 L.txt and /path/to/B27 R.txt — one per line"
            }
            SourceParser::ParametricEq => "/path/to/ParametricEQ.txt",
        };

        let mut load = false;
        ui.horizontal(|ui| {
            ui.label("File(s):");
            ui.add(
                egui::TextEdit::multiline(&mut self.path_text)
                    .hint_text(hint)
                    .desired_width(360.0)
                    .desired_rows(2),
            );
            load = ui.button("Import").clicked();
            if ui.button("Clear").clicked() {
                self.clear_result();
                self.error = None;
                self.note = None;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Target:");
            let mut selection = self.target_selection.clone();
            egui::ComboBox::from_id_salt("hptf_target_selection")
                .selected_text(eq_target_plot::selection_label(&self.target_selection))
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut selection,
                        eq_target_plot::RECIPE.to_string(),
                        eq_target_plot::selection_label(eq_target_plot::RECIPE),
                    );
                    for key in eq_target_plot::bundled_preset_keys() {
                        ui.selectable_value(
                            &mut selection,
                            key.to_string(),
                            eq_target_plot::selection_label(key),
                        );
                    }
                });
            if selection != self.target_selection {
                self.target_selection = selection;
                self.target_dirty = true;
            }
            ui.separator();
            ui.label("Reference:");
            for candidate in TargetReference::ALL {
                if ui
                    .selectable_label(self.target_reference == candidate, candidate.label())
                    .clicked()
                {
                    self.set_target_reference(candidate);
                }
            }
        });
        if self
            .target_selection
            .eq_ignore_ascii_case(eq_target_plot::RECIPE)
        {
            ui.horizontal(|ui| {
                ui.label("KB5000_7 baseline:");
                let response = ui.add(
                    egui::TextEdit::singleline(&mut self.target_path_text)
                        .hint_text("/path/to/kb5000_7.csv")
                        .desired_width(360.0),
                );
                if response.changed() {
                    self.target_manual = true;
                    self.target_dirty = true;
                    self.target_edit_pending = true;
                }
                if ui.button("Load target").clicked() {
                    self.target_dirty = true;
                    self.target_edit_pending = true;
                }
            });
            ui.weak(
                "The published KB5000_7 baseline is measurement data and is not embedded. \
                 Leave the field empty to search $ABRAS_KB5000_CSV, the XDG data home and \
                 ~/.cache/abras, or supply your own AutoEq/REW/Squiglink CSV or text export. \
                 The target and the applied correction are drawn over the measured ensemble; \
                 the path entered here is saved as `hptf.target_curve`, which the Regime-2 \
                 bake and the Easy-mode plan read.",
            );
        } else {
            ui.weak(
                "Bundled AutoEq target (MIT, pinned by upstream commit and SHA-256); no \
                 operator file is read. The target and the applied correction are drawn over \
                 the measured ensemble, and the Regime-2 bake consumes this recipe by key.",
            );
        }
        ui.weak(self.target_reference_hint());
        ui.horizontal(|ui| {
            ui.label("Channel:");
            let mut choice = self.channel_override;
            egui::ComboBox::from_id_salt("hptf_ensemble_channel")
                .selected_text(choice.map_or("Auto (file name)", EnsembleChannel::label))
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(choice.is_none(), "Auto (file name)")
                        .clicked()
                    {
                        choice = None;
                    }
                    for channel in [
                        EnsembleChannel::Left,
                        EnsembleChannel::Right,
                        EnsembleChannel::Unspecified,
                    ] {
                        if ui
                            .selectable_label(choice == Some(channel), channel.label())
                            .clicked()
                        {
                            choice = Some(channel);
                        }
                    }
                });
            self.channel_override = choice;
        });

        ui.horizontal(|ui| {
            ui.label("Collapse:");
            for mode in ENSEMBLE_MODES {
                if ui
                    .selectable_label(self.mode.same_kind(mode), mode_label(mode))
                    .clicked()
                    && !self.mode.same_kind(mode)
                {
                    self.set_mode(mode);
                }
            }
        });
        ui.weak(mode_hint(self.mode));
        if matches!(self.mode, EnsembleMode::UpperVariance { .. }) {
            ui.horizontal(|ui| {
                ui.label("Upper-variance α:");
                let mut alpha = self.upper_alpha;
                if ui
                    .add(
                        egui::DragValue::new(&mut alpha)
                            .range(0.0..=10.0)
                            .speed(0.05),
                    )
                    .changed()
                {
                    self.set_upper_alpha(alpha);
                }
            });
        }

        ui.horizontal(|ui| {
            ui.label("Regularize:");
            let current = self.regularize;
            for candidate in RegularizeMode::ALL {
                if ui
                    .selectable_label(current == candidate, candidate.label())
                    .clicked()
                {
                    self.regularize = candidate;
                }
            }
        });

        ui.horizontal(|ui| {
            ui.label("FEC prior:");
            let current = self.fec;
            for candidate in FecPolicy::ALL {
                if ui
                    .selectable_label(current == candidate, candidate.label())
                    .clicked()
                {
                    self.fec = candidate;
                }
            }
            ui.separator();
            ui.label("Class:");
            let mut class = self.acoustic_class;
            egui::ComboBox::from_id_salt("hptf_acoustic_class")
                .selected_text(class.label())
                .show_ui(ui, |ui| {
                    for candidate in AcousticClass::ALL {
                        ui.selectable_value(&mut class, candidate, candidate.label());
                    }
                });
            self.acoustic_class = class;
        });
        ui.weak(self.processing_line());

        // Rebuild at most once per edit/import; the plot itself never reads
        // the baseline file.
        if self.target_dirty {
            self.rebuild_target_plot();
        }
        let status = self.status_line();
        if self.error.is_some() {
            ui.colored_label(ui.visuals().error_fg_color, status);
        } else {
            ui.label(status);
        }
        if let Some(curve) = &self.curve {
            draw_curve(ui, curve, self.target_plot.as_ref());
        }
        if let Some(plot) = &self.target_plot {
            let anchor = self
                .target_head_offset_db
                .map_or_else(String::new, |offset| {
                    format!(
                        " · target anchored {offset:+.2} dB at {}",
                        reference_hz_label(TARGET_AS_HEAD_REFERENCE_HZ)
                    )
                });
            ui.label(format!(
                "{} · {} points · max |correction| {:.2} dB (regularized to ±{:.1} dB){}",
                plot.applied_label,
                plot.applied_db.len(),
                plot.max_abs_applied_db,
                abras_core::sofa::KB5000_BRIDGE_CLAMP_DB,
                anchor,
            ));
        }
        if let Some(notice) = &self.target_notice {
            ui.colored_label(ui.visuals().warn_fg_color, notice);
        }
        load
    }
}

/// A background job slot for one network action: the job runs on a worker
/// thread, the panel polls the result each frame, and a panic becomes a typed
/// error instead of a silent stall. Clones share the slot, so the worker and
/// the panel never race on the result itself.
#[derive(Debug)]
pub struct NetJob<T> {
    slot: Arc<Mutex<NetJobSlot<T>>>,
}

#[derive(Debug)]
struct NetJobSlot<T> {
    running: bool,
    result: Option<Result<T, String>>,
}

impl<T> Default for NetJob<T> {
    fn default() -> Self {
        Self {
            slot: Arc::new(Mutex::new(NetJobSlot {
                running: false,
                result: None,
            })),
        }
    }
}

impl<T> Clone for NetJob<T> {
    fn clone(&self) -> Self {
        Self {
            slot: Arc::clone(&self.slot),
        }
    }
}

impl<T: Send + 'static> NetJob<T> {
    /// Start `job` unless one is already running. Clears the previous result
    /// so a stale outcome is never read as the new one.
    pub fn start<F>(&self, job: F)
    where
        F: FnOnce() -> Result<T, String> + Send + 'static,
    {
        {
            let mut guard = lock_slot(&self.slot);
            if guard.running {
                return;
            }
            guard.running = true;
            guard.result = None;
        }
        let slot = Arc::clone(&self.slot);
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            let mut guard = lock_slot(&slot);
            guard.running = false;
            guard.result = Some(match outcome {
                Ok(result) => result,
                Err(_) => Err("the network worker panicked".to_string()),
            });
        });
    }

    /// Whether the job is in flight.
    pub fn is_running(&self) -> bool {
        lock_slot(&self.slot).running
    }

    /// Take a finished result, if any.
    pub fn take_result(&self) -> Option<Result<T, String>> {
        lock_slot(&self.slot).result.take()
    }
}

fn lock_slot<T>(slot: &Mutex<NetJobSlot<T>>) -> std::sync::MutexGuard<'_, NetJobSlot<T>> {
    slot.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// The load state of one worker-backed listing, derived from the job and its
/// last result so the panel renders the same four states everywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadState {
    Idle,
    Loading,
    Ready,
    Failed,
}

/// Derive the display state from a job's running flag and last result.
pub fn load_state<T>(running: bool, result: Option<&Result<T, String>>) -> LoadState {
    if running {
        return LoadState::Loading;
    }
    match result {
        Some(Ok(_)) => LoadState::Ready,
        Some(Err(_)) => LoadState::Failed,
        None => LoadState::Idle,
    }
}

/// A finished catalogue download: every saved file, the per-file failures,
/// and the preset text to load into the Preset panel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CatalogDownload {
    pub records: Vec<net::DownloadRecord>,
    pub errors: Vec<String>,
    pub preset: Option<(String, PathBuf, String)>,
}

/// AutoEq's published catalogue: source selector, searchable model list,
/// per-source tree cache, and a download action that fetches both the
/// `ParametricEQ.txt` and the model's `.csv` for every checked entry.
#[derive(Clone, Debug, Default)]
pub struct AutoEqBrowser {
    /// Source names with their fetch timestamp, or the typed failure.
    pub sources: Option<Result<net::Listing<Vec<String>>, String>>,
    /// Selected `results/<source>` name.
    pub source: Option<String>,
    /// Per-source listing, success or failure, cached for the session.
    pub trees: std::collections::HashMap<String, Result<net::Listing<net::TreeListing>, String>>,
    /// Search text over the selected listing.
    pub filter: String,
    /// Selected model entry.
    pub selected: Option<net::ModelEntry>,
    /// Entries collected across sources for one model (the ensemble gather).
    pub checked: Vec<net::ModelEntry>,
    /// Per-source raw measurement listing (rig metadata), lazily fetched and
    /// cached for the session like the model trees.
    pub measurements:
        std::collections::HashMap<String, Result<net::Listing<net::MeasurementListing>, String>>,
    /// The Squiglink database origin typed by the operator.
    pub squiglink_url: String,
    /// The database catalogue, success or typed failure, cached for the session.
    pub squiglink: Option<Result<net::Listing<net::SquiglinkCatalogue>, String>>,
    /// Selected Squiglink model key.
    pub squiglink_selected: Option<String>,
    /// Bake-status rows for the current catalogue selection.
    pub statuses: Vec<eq_status::MeasurementStatus>,
    /// The last typed rig refusal, when an ensemble build was blocked.
    pub rig_refusal: Option<eq_status::RigRefusal>,
    /// Typed feedback from the last action.
    pub note: Option<String>,
    /// The `curl --version` line, or why it is unavailable.
    pub curl: Option<Result<String, String>>,
    probed: bool,
    sources_job: NetJob<net::Listing<Vec<String>>>,
    probe_job: NetJob<String>,
    tree_job: NetJob<net::Listing<net::TreeListing>>,
    tree_source: Option<String>,
    measurement_job: NetJob<net::Listing<net::MeasurementListing>>,
    measurement_source: Option<String>,
    squiglink_job: NetJob<net::Listing<net::SquiglinkCatalogue>>,
    ensemble_job: NetJob<eq_status::FetchedSelection>,
    download_job: NetJob<CatalogDownload>,
    filtered: Vec<usize>,
    filtered_key: Option<(String, String, u64)>,
    tree_rev: u64,
}

/// The checked catalogue entries resolved against their source's raw
/// measurement listings.
///
/// `fetchable` refs can be gated and fetched. An `unavailable` entry keeps a
/// placeholder ref plus the reason its listing could not name files, so the
/// status table renders it red/offline instead of dropping the checked model.
struct SelectionRefs {
    fetchable: Vec<net::MeasurementRef>,
    unavailable: Vec<(net::MeasurementRef, String)>,
}

impl SelectionRefs {
    /// Red/offline status rows for the unresolved entries. The detail follows
    /// the same `<format> · <reason>` shape as a failed fetch row.
    fn unavailable_statuses(&self) -> Vec<eq_status::MeasurementStatus> {
        self.unavailable
            .iter()
            .map(|(item, reason)| eq_status::MeasurementStatus {
                label: item.label(),
                included: true,
                online: false,
                detail: format!("{} · {reason}", item.kind.label()),
            })
            .collect()
    }
}

/// `ABRAS_SABOTAGE_EQ_UNRESOLVED_ROWS` — test-only, affirmative only.
/// Restores the pre-fix behavior (drop a checked entry whose raw-measurement
/// listing failed or named no file), so the kept-red-row test can be shown red
/// before it counts.
#[cfg(test)]
fn sabotage_drops_unresolved_rows() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_EQ_UNRESOLVED_ROWS").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn sabotage_drops_unresolved_rows() -> bool {
    false
}

impl AutoEqBrowser {
    /// Draw the browser. A finished batch is returned by
    /// [`Self::take_download`] so the Preset panel can load the preset text.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("AutoEq catalogue");
        ui.label(
            "Every publisher under AutoEq's results/ directory is enumerated from the GitHub \
             API; the selected source's model list is fetched lazily and cached with a \
             timestamp. Downloading fetches the ParametricEQ.txt and the model's frequency,raw \
             .csv into the app cache and records the URL, repository ref and SHA-256 beside \
             each file.",
        );
        if !self.probed {
            self.probed = true;
            self.probe();
        }
        self.poll();
        ui.horizontal(|ui| {
            if ui.button("Fetch sources").clicked() {
                self.fetch_sources();
            }
            if ui.button("Check curl").clicked() {
                self.probe();
            }
            if load_state(self.sources_job.is_running(), self.sources.as_ref())
                == LoadState::Loading
            {
                ui.spinner();
                ui.label("listing sources…");
            }
        });
        match &self.curl {
            Some(Ok(line)) => {
                ui.weak(format!("curl: {line}"));
            }
            Some(Err(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            None => {}
        }
        let sources = match self.sources.clone() {
            Some(Ok(listing)) => {
                if let Some(reason) = &listing.stale {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!(
                            "showing the cached source list from {} ago; refresh failed: \
                             {reason}",
                            net::human_age_s(listing.age_s(net::now_unix()))
                        ),
                    );
                }
                listing.value
            }
            Some(Err(error)) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("Source list failed: {error}"),
                );
                return;
            }
            None => {
                ui.weak("No source list yet; Fetch sources makes one GitHub API request.");
                return;
            }
        };
        let current = self.source.clone();
        egui::ComboBox::from_id_salt("hptf_autoeq_source")
            .selected_text(
                current
                    .clone()
                    .unwrap_or_else(|| "(choose a source)".to_string()),
            )
            .width(340.0)
            .show_ui(ui, |ui| {
                for name in &sources {
                    let selected = current.as_deref() == Some(name.as_str());
                    if ui.selectable_label(selected, name).clicked() && !selected {
                        self.source = Some(name.clone());
                        self.selected = None;
                        self.filter.clear();
                    }
                }
            });
        let Some(source) = self.source.clone() else {
            return;
        };
        let tree_state = load_state(self.tree_job.is_running(), self.trees.get(&source));
        ui.horizontal(|ui| {
            if ui.button("Refresh list").clicked() {
                self.trees.remove(&source);
                self.tree_rev += 1;
                self.start_tree(source.clone());
            }
            if tree_state == LoadState::Loading {
                ui.spinner();
                ui.label(format!("listing {source}…"));
            }
        });
        let listing = match self.trees.get(&source).cloned() {
            Some(Ok(listing)) => {
                if let Some(reason) = &listing.stale {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!(
                            "showing the cached `{source}` list from {} ago; refresh failed: \
                             {reason}",
                            net::human_age_s(listing.age_s(net::now_unix()))
                        ),
                    );
                }
                listing.value
            }
            Some(Err(error)) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("`{source}` listing failed: {error}"),
                );
                return;
            }
            None => {
                if tree_state != LoadState::Loading {
                    self.start_tree(source.clone());
                }
                ui.weak(format!(
                    "`{source}` has no cached listing yet; fetching it now."
                ));
                return;
            }
        };
        ui.horizontal(|ui| {
            ui.label("Search:");
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .hint_text("model, form factor or source")
                    .desired_width(280.0),
            );
            ui.weak(format!(
                "{} models · {} checked for the ensemble gather",
                listing.entries.len(),
                self.checked.len()
            ));
        });
        // The raw measurement index carries each model's rig identity; the
        // per-row "ensemble possible" label comes from it.
        self.start_measurements(source.clone());
        let measurement_listing = self.measurements.get(&source).cloned();
        match &measurement_listing {
            Some(Ok(measurements)) => {
                if let Some(reason) = &measurements.stale {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!(
                            "raw measurement index is cached ({}); refresh failed: {reason}",
                            net::human_age_s(measurements.age_s(net::now_unix()))
                        ),
                    );
                }
                if let Some(note) = &measurements.value.index_note {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!("rig metadata unavailable: {note}"),
                    );
                }
                ui.weak(format!(
                    "{} raw measurement file(s) with a published rig",
                    measurements.value.entries.len()
                ));
            }
            Some(Err(error)) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("raw measurement index failed: {error}"),
                );
            }
            None => {
                if self.measurement_job.is_running() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("listing raw measurements…");
                    });
                }
            }
        }
        let measurement_labels = match &measurement_listing {
            Some(Ok(measurements)) => measurement_labels(&measurements.value),
            _ => std::collections::HashMap::new(),
        };
        self.refresh_filter(&source, &listing);
        let filtered = self.filtered.clone();
        if filtered.is_empty() {
            ui.weak("No model matches the search.");
        } else {
            let row_height = ui.text_style_height(&egui::TextStyle::Body);
            let selected_key = self.selected.as_ref().map(net::ModelEntry::key);
            let checked_keys: std::collections::BTreeSet<String> =
                self.checked.iter().map(net::ModelEntry::key).collect();
            let mut clicked = None;
            let mut toggles: Vec<(net::ModelEntry, bool)> = Vec::new();
            egui::ScrollArea::vertical()
                .id_salt("hptf_autoeq_models")
                .max_height(240.0)
                .show_rows(ui, row_height, filtered.len(), |ui, range| {
                    for &index in &filtered[range] {
                        let entry = &listing.entries[index];
                        let key = entry.key();
                        ui.horizontal(|ui| {
                            let mut is_checked = checked_keys.contains(&key);
                            if ui.checkbox(&mut is_checked, "").changed() {
                                toggles.push((entry.clone(), is_checked));
                            }
                            if ui
                                .selectable_label(
                                    selected_key.as_deref() == Some(key.as_str()),
                                    entry.display(),
                                )
                                .on_hover_text(&entry.dir)
                                .clicked()
                            {
                                clicked = Some(entry.clone());
                            }
                            if let Some(label) = measurement_labels.get(&entry.model.to_lowercase())
                            {
                                ui.weak(label);
                            }
                        });
                    }
                });
            for (entry, checked) in toggles {
                if checked {
                    if !self.checked.iter().any(|known| known.key() == entry.key()) {
                        self.checked.push(entry);
                    }
                } else {
                    self.checked.retain(|known| known.key() != entry.key());
                }
            }
            if let Some(entry) = clicked {
                self.selected = Some(entry);
            }
        }
        let selected = self.selected.clone();
        ui.horizontal(|ui| {
            if let Some(entry) = &selected
                && ui
                    .button(format!("Download & load `{}`", entry.model))
                    .clicked()
            {
                self.start_download(vec![entry.clone()], Some(entry.clone()));
            }
            if !self.checked.is_empty() {
                let count = self.checked.len();
                if ui.button(format!("Download checked ({count})")).clicked() {
                    let entries = self.checked.clone();
                    let load = selected
                        .clone()
                        .filter(|chosen| entries.iter().any(|entry| entry.key() == chosen.key()))
                        .or_else(|| entries.first().cloned());
                    self.start_download(entries, load);
                }
                if ui.button("Clear checked").clicked() {
                    self.checked.clear();
                }
            }
            if self.download_job.is_running() {
                ui.spinner();
                ui.label("downloading…");
            }
        });
        ui.horizontal(|ui| {
            if let Some(entry) = &selected
                && ui
                    .button(format!("Build ensemble from `{}`", entry.model))
                    .clicked()
            {
                self.start_catalogue_ensemble(vec![entry.clone()]);
            }
            if !self.checked.is_empty() {
                let entries = self.checked.clone();
                if ui
                    .button(format!("Build ensemble from checked ({})", entries.len()))
                    .clicked()
                {
                    self.start_catalogue_ensemble(entries);
                }
            }
            if self.ensemble_job.is_running() {
                ui.spinner();
                ui.label("fetching measurement set…");
            }
        });
        if let Some(entry) = &selected {
            let url = entry
                .url(net::DownloadKind::Eq)
                .unwrap_or_else(|error| format!("<no url: {error}>"));
            ui.weak(format!("Download source: {} · {}", entry.source, url));
        }
        if let Some(note) = &self.note {
            ui.colored_label(ui.visuals().warn_fg_color, note);
        }
        ui.separator();
        ui.hyperlink_to("Data & credits", net::source_readme_url(&source));
        ui.weak(net::credits_line(&source));
        ui.separator();
        self.squiglink_section(ui);
        ui.separator();
        draw_bake_status(ui, &self.statuses, self.rig_refusal.as_ref());
    }

    /// The Squiglink catalogue: one database origin, its `phone_book.json`
    /// models, and the per-ear/per-reseating measurement set each model
    /// publishes. Selecting a model exposes the files and builds the ensemble
    /// through the same rig gate as the AutoEq selection.
    fn squiglink_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Squiglink database");
        ui.label(
            "A Squiglink frontend publishes its measurements under its own `data/` directory: a \
             `phone_book.json` model list and one text file per ear (`B27 L.txt`, `B27 R.txt`), \
             or one per reseating (`L1…`/`R1…`) when the site measures several seatings. The \
             database origin is the measurement setup; files from one database form the \
             ensemble, and a selection spanning databases is refused as a rig mismatch.",
        );
        ui.horizontal(|ui| {
            ui.label("Database:");
            ui.add(
                egui::TextEdit::singleline(&mut self.squiglink_url)
                    .hint_text("https://crinacle.squig.link")
                    .desired_width(320.0),
            );
            if ui.button("Fetch models").clicked() {
                self.fetch_squiglink();
            }
            if self.squiglink_job.is_running() {
                ui.spinner();
                ui.label("listing models…");
            }
        });
        let listing = match self.squiglink.clone() {
            Some(Ok(listing)) => {
                if let Some(reason) = &listing.stale {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!(
                            "showing the cached phone_book.json from {} ago; refresh failed: \
                             {reason}",
                            net::human_age_s(listing.age_s(net::now_unix()))
                        ),
                    );
                }
                listing.value
            }
            Some(Err(error)) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("Squiglink catalogue failed: {error}"),
                );
                return;
            }
            None => {
                ui.weak("No Squiglink database loaded yet.");
                return;
            }
        };
        ui.weak(format!(
            "{} models · data directory `{}` · {} sample(s) per channel",
            listing.models.len(),
            listing.config.dir,
            listing.config.num_samples.unwrap_or(1)
        ));
        let selected_key = self.squiglink_selected.clone();
        let mut picked: Option<net::SquiglinkModel> = None;
        egui::ScrollArea::vertical()
            .id_salt("hptf_squiglink_models")
            .max_height(200.0)
            .show(ui, |ui| {
                for model in &listing.models {
                    let key = model.key();
                    let selected = selected_key.as_deref() == Some(key.as_str());
                    ui.horizontal(|ui| {
                        if ui.selectable_label(selected, model.display()).clicked() {
                            picked = Some(model.clone());
                        }
                        let availability = eq_status::availability(&listing.refs_for(model));
                        if availability.possible {
                            ui.colored_label(
                                ui.visuals().hyperlink_color,
                                availability.label.as_str(),
                            );
                        } else {
                            ui.weak(availability.label.as_str());
                        }
                    });
                }
            });
        if let Some(model) = picked {
            self.squiglink_selected = Some(model.key());
        }
        let selected_model = self.squiglink_selected.as_ref().and_then(|key| {
            listing
                .models
                .iter()
                .find(|model| &model.key() == key)
                .cloned()
        });
        if let Some(model) = &selected_model {
            let refs = listing.refs_for(model);
            ui.weak(format!(
                "selected `{}` · {} published measurement file(s)",
                model.display(),
                refs.len()
            ));
            if ui
                .button("Fetch measurement set & build ensemble")
                .clicked()
            {
                self.start_ensemble(refs);
            }
        }
    }

    /// Take a finished batch: saved files, per-file failures, and the preset
    /// text of the entry the operator asked to load.
    pub fn take_download(&self) -> Option<Result<CatalogDownload, String>> {
        self.download_job.take_result()
    }

    /// Take a finished catalogue ensemble: the fetched measurement texts and
    /// their status rows, or the typed worker failure.
    pub fn take_ensemble(&self) -> Option<Result<eq_status::FetchedSelection, String>> {
        self.ensemble_job.take_result()
    }

    /// Build an ensemble from the raw measurement files published for these
    /// catalogue entries. The rig gate runs first and synchronously: a mixed
    /// rig is a typed refusal, nothing is fetched, and the status table turns
    /// red. A passing selection is fetched on the worker thread.
    fn start_catalogue_ensemble(&mut self, entries: Vec<net::ModelEntry>) {
        let selection = self.selection_refs(&entries);
        self.start_selection(selection);
    }

    /// The checked entries resolved into fetchable refs plus the entries whose
    /// raw-measurement listing failed or named no file for the model.
    ///
    /// Every unresolved entry keeps a placeholder ref, so the status table can
    /// render it red/offline instead of silently dropping the checked model.
    fn selection_refs(&self, entries: &[net::ModelEntry]) -> SelectionRefs {
        let mut fetchable = Vec::new();
        let mut unavailable = Vec::new();
        for entry in entries {
            let placeholder = net::MeasurementRef {
                source: entry.source.clone(),
                setup: entry.source.clone(),
                fixture: String::new(),
                model: entry.model.clone(),
                form: Some(entry.form_factor.clone()),
                ear: net::MeasurementEar::Unspecified,
                reseat: None,
                kind: net::MeasurementKind::AutoEqCsv,
                url: String::new(),
                cache_rel: String::new(),
                source_ref: entry.source_ref.clone(),
            };
            match self.measurements.get(&entry.source) {
                Some(Ok(listing)) => {
                    let refs = listing.value.refs_for_model(&entry.model);
                    if refs.is_empty() {
                        let note = listing
                            .value
                            .index_note
                            .as_deref()
                            .map(|note| format!(" ({note})"))
                            .unwrap_or_default();
                        unavailable.push((
                            placeholder,
                            format!(
                                "the raw measurement listing names no file for this model{note}"
                            ),
                        ));
                    } else {
                        fetchable.extend(refs);
                    }
                }
                Some(Err(error)) => unavailable.push((
                    placeholder,
                    format!("the raw measurement listing failed: {error}"),
                )),
                None => unavailable.push((
                    placeholder,
                    "the raw measurement listing has not loaded".to_string(),
                )),
            }
        }
        if sabotage_drops_unresolved_rows() {
            // Pre-fix behavior, preserved for the sabotage leg.
            unavailable.clear();
        }
        SelectionRefs {
            fetchable,
            unavailable,
        }
    }

    fn start_ensemble(&mut self, refs: Vec<net::MeasurementRef>) {
        self.start_selection(SelectionRefs {
            fetchable: refs,
            unavailable: Vec::new(),
        });
    }

    fn start_selection(&mut self, selection: SelectionRefs) {
        let unavailable = selection.unavailable_statuses();
        if selection.fetchable.is_empty() || self.ensemble_job.is_running() {
            self.rig_refusal = Some(eq_status::RigRefusal::NoMeasurements);
            // Keep the unresolved checked entries visible; the old code
            // cleared the table and the model vanished without a row.
            self.statuses = unavailable;
            return;
        }
        match eq_status::gate(&selection.fetchable) {
            Err(refusal) => {
                // The typed refusal names both sides of the mismatch; keep the
                // selection visible as red/online so the operator sees what
                // was rejected.
                self.rig_refusal = Some(refusal);
                let mut statuses = eq_status::listed_statuses(&selection.fetchable);
                for status in &mut statuses {
                    status.detail = "excluded: the selection was refused".to_string();
                }
                statuses.extend(unavailable);
                self.statuses = statuses;
            }
            Ok(_) => {
                self.rig_refusal = None;
                let mut statuses = eq_status::listed_statuses(&selection.fetchable);
                statuses.extend(unavailable.clone());
                self.statuses = statuses;
                let refs = selection.fetchable;
                let root = net::autoeq_cache_dir();
                // The worker's own rows replace the listed ones when it
                // finishes; append the unresolved red/offline rows to that
                // result so a failed listing never disappears from the table.
                self.ensemble_job.start(move || {
                    eq_status::fetch_selection_with(&net::CurlTransport, &refs, &root)
                        .map(|mut fetched| {
                            fetched.statuses.extend(unavailable);
                            fetched
                        })
                        .map_err(|refusal| refusal.to_string())
                });
            }
        }
    }

    fn poll(&mut self) {
        if let Some(result) = self.probe_job.take_result() {
            self.curl = Some(result);
        }
        if let Some(result) = self.sources_job.take_result() {
            match result {
                Ok(listing) => {
                    if self.source.is_none() {
                        self.source = listing.value.first().cloned();
                    }
                    self.sources = Some(Ok(listing));
                }
                Err(error) => self.sources = Some(Err(error)),
            }
        }
        if let Some(result) = self.tree_job.take_result()
            && let Some(source) = self.tree_source.take()
        {
            self.trees.insert(source, result);
            self.tree_rev += 1;
        }
        if let Some(result) = self.measurement_job.take_result()
            && let Some(source) = self.measurement_source.take()
        {
            self.measurements.insert(source, result);
        }
        if let Some(result) = self.squiglink_job.take_result() {
            self.squiglink = Some(result);
        }
    }

    fn fetch_sources(&mut self) {
        self.sources_job
            .start(|| net::load_sources(net::now_unix()).map_err(|error| error.to_string()));
    }

    fn probe(&mut self) {
        self.probe_job
            .start(|| net::probe_curl().map_err(|error| error.to_string()));
    }

    fn start_tree(&mut self, source: String) {
        if self.tree_job.is_running() {
            return;
        }
        self.tree_source = Some(source.clone());
        self.tree_job.start(move || {
            net::load_tree(&source, net::now_unix()).map_err(|error| error.to_string())
        });
    }

    /// Fetch one source's raw measurement index once per session.
    fn start_measurements(&mut self, source: String) {
        if self.measurements.contains_key(&source)
            || self.measurement_job.is_running()
            || self.measurement_source.as_deref() == Some(source.as_str())
        {
            return;
        }
        self.measurement_source = Some(source.clone());
        self.measurement_job.start(move || {
            net::load_measurements(&source, net::now_unix()).map_err(|error| error.to_string())
        });
    }

    fn fetch_squiglink(&mut self) {
        let base = self.squiglink_url.trim().to_string();
        if base.is_empty() || self.squiglink_job.is_running() {
            self.squiglink = Some(Err(
                "enter a Squiglink database origin such as https://crinacle.squig.link".to_string(),
            ));
            return;
        }
        self.squiglink_job.start(move || {
            net::load_squiglink_catalogue(&base, net::now_unix()).map_err(|error| error.to_string())
        });
    }

    /// Download every entry's `ParametricEQ.txt` and `.csv`; `load` names the
    /// entry whose preset text is read back for the Preset panel.
    fn start_download(&mut self, entries: Vec<net::ModelEntry>, load: Option<net::ModelEntry>) {
        if entries.is_empty() || self.download_job.is_running() {
            return;
        }
        self.note = None;
        let root = net::autoeq_cache_dir();
        self.download_job.start(move || {
            let batch = net::download_batch(&entries, &root);
            let preset = load.and_then(|entry| {
                let path = net::download_path(&root, &entry, net::DownloadKind::Eq).ok()?;
                let text = std::fs::read_to_string(&path).ok()?;
                Some((
                    format!("AutoEq · {} · {}", entry.source, entry.model),
                    path,
                    text,
                ))
            });
            Ok(CatalogDownload {
                records: batch.records,
                errors: batch.errors,
                preset,
            })
        });
    }

    fn refresh_filter(&mut self, source: &str, listing: &net::TreeListing) {
        let key = (self.filter.clone(), source.to_string(), self.tree_rev);
        if self.filtered_key.as_ref() != Some(&key) {
            self.filtered = net::search_models(&listing.entries, &self.filter);
            self.filtered_key = Some(key);
        }
    }
}

/// One "ensemble possible" label per model, derived from the published raw
/// measurement files and their rig metadata.
fn measurement_labels(
    listing: &net::MeasurementListing,
) -> std::collections::HashMap<String, String> {
    let mut labels = std::collections::HashMap::new();
    for entry in &listing.entries {
        let availability = eq_status::availability(&entry.refs());
        labels.insert(entry.name.trim().to_lowercase(), availability.label);
    }
    labels
}

/// The green/red + online/offline table for every catalogue measurement line
/// item, plus the typed rig refusal when a selection was blocked.
fn draw_bake_status(
    ui: &mut egui::Ui,
    statuses: &[eq_status::MeasurementStatus],
    refusal: Option<&eq_status::RigRefusal>,
) {
    ui.heading("Bake status");
    ui.label(
        "Every catalogue measurement line item that can enter the bake. green = included and \
         the source is available; red = excluded, missing or offline. The second word is the \
         source state itself, so a red row still says whether its file is online.",
    );
    if let Some(refusal) = refusal {
        ui.colored_label(ui.visuals().error_fg_color, refusal.to_string());
    }
    if statuses.is_empty() {
        ui.weak("No catalogue measurement selected.");
        return;
    }
    egui::Grid::new("hptf_eq_bake_status")
        .striped(true)
        .num_columns(3)
        .show(ui, |ui| {
            ui.strong("status");
            ui.strong("item");
            ui.strong("detail");
            ui.end_row();
            for row in statuses {
                let status = row.status();
                let (color_word, reach_word) = status.words();
                ui.colored_label(
                    status_color(status),
                    format!("● {color_word} · {reach_word}"),
                );
                ui.label(row.label.as_str());
                ui.weak(row.detail.as_str());
                ui.end_row();
            }
        });
}

/// The egui colour for one two-axis status.
fn status_color(status: eq_status::ItemStatus) -> egui::Color32 {
    match status.color {
        eq_status::StatusColor::Green => egui::Color32::from_rgb(70, 190, 100),
        eq_status::StatusColor::Red => egui::Color32::from_rgb(220, 70, 70),
    }
}

/// Preset import state: last loaded profile, its curve, or the typed error.
#[derive(Clone, Debug, Default)]
pub struct PresetPanel {
    pub path_text: String,
    pub profile: Option<ParametricEq>,
    pub curve: Option<PlotCurve>,
    pub error: Option<String>,
    pub source: Option<String>,
    pub ensemble: EnsemblePanel,
    /// AutoEq catalog browser (the primary import path).
    pub autoeq: AutoEqBrowser,
    /// The final built-EQ preview: response of the actually-applied IR chain.
    pub preview: Option<crate::eq_preview::EqPreview>,
    /// Why the IR preview could not be built, when the analytic plot still could.
    pub preview_error: Option<String>,
    /// Regime-2 bake FIR (`correction_ir`) from the last bake's sidecar.
    pub bake_ir: Option<Vec<f64>>,
    /// Sidecar path `bake_ir` was read from, so a frame loop never re-reads it.
    pub bake_source: PathBuf,
}

impl PresetPanel {
    /// Read and parse the file named in `path_text`.
    pub fn load_path(&mut self) {
        let path = self.path_text.trim().to_string();
        if path.is_empty() {
            self.clear_result();
            self.error = Some("enter a path to a ParametricEQ.txt file".to_string());
            return;
        }
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                self.load_text(&text, &path);
            }
            Err(error) => {
                self.clear_result();
                self.error = Some(format!("{path}: {error}"));
            }
        }
    }

    /// Parse `text` and rebuild the table and plot. Returns whether it loaded.
    pub fn load_text(&mut self, text: &str, source: &str) -> bool {
        match ParametricEq::parse(text) {
            Ok(profile) => match plot_curve(&profile) {
                Ok(curve) => {
                    // Assign the curve first: `rebuild_preview` widens its dB
                    // bounds to the applied-IR axis, so both lines share one
                    // scale the moment they are first drawn.
                    self.curve = Some(curve);
                    self.rebuild_preview(&profile);
                    self.profile = Some(profile);
                    self.error = None;
                    self.source = Some(source.to_string());
                    true
                }
                Err(message) => {
                    self.clear_result();
                    self.error = Some(format!("{source}: {message}"));
                    false
                }
            },
            Err(error) => {
                self.clear_result();
                self.error = Some(format!("{source}: {error}"));
                false
            }
        }
    }

    /// Load the embedded HD 600 profile (no filesystem access).
    pub fn load_demo(&mut self) -> bool {
        self.load_text(DEMO_PROFILE, DEMO_SOURCE)
    }

    /// Read the file(s) named in the ensemble section — one path per line — and
    /// route each by source. Every successful file accumulates into the same
    /// ensemble; failures are reported without discarding the files already
    /// imported. A missing path is reported as an I/O error naming that path;
    /// a wrong format is reported by the parser that rejected it.
    pub fn load_ensemble_path(&mut self) {
        let paths: Vec<String> = self
            .ensemble
            .path_text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect();
        if paths.is_empty() {
            self.ensemble.note = None;
            self.ensemble.error = Some("enter a path to a measurement export".to_string());
            return;
        }
        self.ensemble.note = None;
        self.ensemble.error = None;
        let mut failures: Vec<String> = Vec::new();
        for path in &paths {
            let loaded = match std::fs::read_to_string(path) {
                Ok(text) => self.load_ensemble_text(&text, path),
                Err(error) => {
                    failures.push(format!("{path}: {error}"));
                    false
                }
            };
            if !loaded && let Some(error) = self.ensemble.error.take() {
                failures.push(error);
            }
        }
        if let Some(first) = failures.first() {
            self.ensemble.error = Some(if failures.len() > 1 {
                format!("{first} (and {} more failed imports)", failures.len() - 1)
            } else {
                first.clone()
            });
        }
    }

    /// Route `text` by the selected source: CSV to the ensemble analysis,
    /// ParametricEQ.txt to the Preset parser (it is not an ensemble).
    pub fn load_ensemble_text(&mut self, text: &str, source: &str) -> bool {
        match self.ensemble.source.parser() {
            SourceParser::EnsembleCsv => self.ensemble.load_text(text, source),
            SourceParser::SquiglinkTsv => self.ensemble.load_squiglink_text(text, source),
            SourceParser::ParametricEq => {
                let loaded = self.load_text(text, source);
                if loaded {
                    // A routed preset is not an ensemble; drop any previous
                    // ensemble only once the preset actually parsed.
                    self.ensemble.clear_result();
                    let filters = self
                        .profile
                        .as_ref()
                        .map_or(0, |profile| profile.filters.len());
                    self.ensemble.error = None;
                    self.ensemble.note = Some(format!(
                        "{source}: loaded as a ParametricEQ.txt preset ({filters} filters) into \
                         the Preset section above; no ensemble statistics apply."
                    ));
                } else {
                    self.ensemble.note = None;
                    self.ensemble.error = self.error.clone();
                }
                loaded
            }
        }
    }

    fn clear_result(&mut self) {
        self.profile = None;
        self.curve = None;
        self.source = None;
        self.preview = None;
        self.preview_error = None;
    }

    /// Rebuild the IR preview from `profile` and the cached bake FIR. The
    /// analytic curve stays drawable if synthesis fails, so the failure is a
    /// note rather than a discarded profile.
    fn rebuild_preview(&mut self, profile: &ParametricEq) {
        match crate::eq_preview::build_preview(profile, self.bake_ir.as_deref(), AUTOEQ_SAMPLE_RATE)
        {
            Ok(preview) => {
                // One axis for both curves: widen the measurement plot to the
                // preview bounds so a bake or FIR residual is never clipped.
                if let Some(curve) = self.curve.as_mut() {
                    curve.db_min = preview.db_min;
                    curve.db_max = preview.db_max;
                }
                self.preview = Some(preview);
                self.preview_error = None;
            }
            Err(message) => {
                self.preview = None;
                self.preview_error = Some(format!("IR preview: {message}"));
            }
        }
    }

    /// Adopt the `correction_ir` from `hptf.last_bake` when the sidecar path
    /// changes, then rebuild the preview. An unreadable sidecar simply means a
    /// profile-only preview; it never fabricates a bake.
    pub fn set_bake_from_sidecar(&mut self, path: &Path) {
        if self.bake_source == path {
            return;
        }
        self.bake_source = path.to_path_buf();
        self.bake_ir = crate::eq_preview::bake_ir_from_sidecar(path);
        if let Some(profile) = self.profile.clone() {
            self.rebuild_preview(&profile);
        }
    }

    /// One line for the panel header: the loaded source, or the failure.
    pub fn status_line(&self) -> String {
        if let Some(error) = &self.error {
            return format!("Load failed: {error}");
        }
        match (&self.profile, &self.source) {
            (Some(profile), Some(source)) => format!(
                "{source}: preamp {:+.1} dB, {} filters",
                profile.preamp_db,
                profile.filters.len()
            ),
            _ => "No preset loaded".to_string(),
        }
    }

    /// Draw the preset panel. All decisions are made by the methods above.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Preset");
        ui.label(
            "AutoEq / Oratory1990 parametric EQ (ParametricEQ.txt). The catalog browser \
             fetches the published model list and the file; a local file can also be typed \
             below. The blue curve is the editable profile response; the amber curve is the \
             response of the minimum-phase IR chain that is actually applied (profile IR * \
             Regime-2 bake when one is loaded). Importing does not enable a render-path EQ.",
        );
        self.autoeq.ui(ui);
        if let Some(result) = self.autoeq.take_download() {
            match result {
                Ok(download) => {
                    let mut notes = Vec::new();
                    if let Some((label, path, text)) = download.preset
                        && self.load_text(&text, &label)
                    {
                        notes.push(format!("loaded {}", path.display()));
                    }
                    if !download.records.is_empty() {
                        notes.push(format!(
                            "saved {} file(s) with metadata under the AutoEq cache",
                            download.records.len()
                        ));
                    }
                    notes.extend(
                        download
                            .errors
                            .iter()
                            .map(|error| format!("failed: {error}")),
                    );
                    if !notes.is_empty() {
                        self.autoeq.note = Some(notes.join("; "));
                    }
                }
                Err(error) => {
                    self.autoeq.note = Some(format!("download worker failed: {error}"));
                }
            }
        }
        if let Some(result) = self.autoeq.take_ensemble() {
            match result {
                Ok(fetched) => {
                    // The gate already passed; feed the fetched texts through
                    // the ensemble panel's own parsers so one import path builds
                    // every ensemble. Offline files stay red in the status table
                    // and are simply absent from the ensemble.
                    let total = fetched.statuses.len();
                    let mut loaded = 0;
                    for text in &fetched.texts {
                        let accepted = match text.kind {
                            net::MeasurementKind::AutoEqCsv => {
                                self.ensemble.load_text(&text.text, &text.label)
                            }
                            net::MeasurementKind::SquiglinkText => {
                                self.ensemble.load_squiglink_text(&text.text, &text.label)
                            }
                        };
                        if accepted {
                            loaded += 1;
                        }
                    }
                    let offline = total.saturating_sub(loaded);
                    self.autoeq.statuses = fetched.statuses;
                    self.autoeq.rig_refusal = None;
                    self.autoeq.note = Some(format!(
                        "catalogue ensemble: {loaded}/{total} file(s) loaded on rig {}; \
                         {offline} offline",
                        fetched.rig.label()
                    ));
                }
                Err(error) => {
                    self.autoeq.note = Some(format!("ensemble fetch failed: {error}"));
                }
            }
        }
        ui.separator();
        let mut load = false;
        let mut demo = false;
        ui.horizontal(|ui| {
            ui.label("Local file:");
            ui.add(
                egui::TextEdit::singleline(&mut self.path_text)
                    .hint_text("/path/to/ParametricEQ.txt")
                    .desired_width(360.0),
            );
            load = ui.button("Load").clicked();
            demo = ui.button("Load demo (HD 600)").clicked();
        });
        if load {
            self.load_path();
        }
        if demo {
            self.load_demo();
        }

        let status = self.status_line();
        if self.error.is_some() {
            ui.colored_label(ui.visuals().error_fg_color, status);
        } else {
            ui.label(status);
        }

        if let Some(curve) = &self.curve {
            let plot = draw_curve(ui, curve, None);
            if let Some(preview) = &self.preview {
                crate::eq_preview::draw_applied(ui, plot, curve, preview);
            }
        }
        if let Some(preview) = &self.preview {
            // The operator's "final built EQ vs editable PEQ" number: the line
            // is built by the preview from the same max-|Δ| measurement it
            // draws, so the number on screen cannot drift from the curve.
            ui.colored_label(
                egui::Color32::from_rgb(240, 180, 90),
                preview.applied_vs_editable_line(),
            );
        }
        if let Some(error) = &self.preview_error {
            ui.colored_label(ui.visuals().warn_fg_color, error);
        }
        if let Some(profile) = &self.profile {
            ui.weak(
                "Every filter line that can enter the bake: green = enabled and the profile is \
                 loaded; red = disabled.",
            );
            egui::Grid::new("hptf_filter_table")
                .striped(true)
                .num_columns(7)
                .show(ui, |ui| {
                    for header in ["#", "state", "type", "Fc", "gain", "Q", "status"] {
                        ui.strong(header);
                    }
                    ui.end_row();
                    for row in filter_rows(profile) {
                        ui.label(row.index.to_string());
                        ui.label(row.state);
                        ui.label(row.kind);
                        ui.label(row.freq);
                        ui.label(row.gain);
                        ui.label(row.q);
                        let status = eq_status::ItemStatus::new(row.state == "ON", true);
                        let (color_word, reach_word) = status.words();
                        ui.colored_label(
                            status_color(status),
                            format!("{color_word} · {reach_word}"),
                        );
                        ui.end_row();
                    }
                });
        }

        ui.separator();
        if self.ensemble.ui(ui) {
            self.load_ensemble_path();
        }
    }
}

/// The playback hook and its request/refusal types live in [`crate::audition`],
/// shared with the Hear-to-Hear loop. Re-exported here because the tuner is
/// their oldest consumer. `AbSide`/`AuditionRefusal` are not used by this
/// module outside its tests, so they are imported where they are named.
pub use crate::audition::{AuditionPair, AuditionPlayback, SilentPlayback};

/// The three answers the wizard's buttons produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunerChoice {
    ALouder,
    BLouder,
    Equal,
}

/// Button semantics, in one place so the mapping can be tested.
///
/// A is the compensated canal peak at the trial gain. If A is louder the gain is
/// too high, so the preferred gain is at or below the trial: `FirstLouder`.
pub fn judgment_for(choice: TunerChoice) -> Judgment {
    match choice {
        TunerChoice::ALouder => Judgment::FirstLouder,
        TunerChoice::BLouder => Judgment::SecondLouder,
        TunerChoice::Equal => Judgment::Equal,
    }
}

/// The tuner wizard: a [`CanalPeakTuner`] plus the display state around it.
pub struct TunerWizard {
    config: CanalTunerConfig,
    tuner: CanalPeakTuner,
    playback: Box<dyn AuditionPlayback>,
    playback_note: Option<String>,
}

impl Default for TunerWizard {
    fn default() -> Self {
        Self::new(CanalTunerConfig::default()).expect("the default tuner config is valid")
    }
}

impl TunerWizard {
    pub fn new(config: CanalTunerConfig) -> Result<Self, TunerError> {
        Self::with_playback(config, Box::new(SilentPlayback))
    }

    pub fn with_playback(
        config: CanalTunerConfig,
        playback: Box<dyn AuditionPlayback>,
    ) -> Result<Self, TunerError> {
        Ok(Self {
            config,
            tuner: CanalPeakTuner::new(config)?,
            playback,
            playback_note: None,
        })
    }

    pub fn config(&self) -> CanalTunerConfig {
        self.config
    }

    pub fn state(&self) -> TunerState {
        self.tuner.state()
    }

    pub fn pending_trial(&self) -> Option<Trial> {
        match self.tuner.state() {
            TunerState::Awaiting(trial) => Some(trial),
            _ => None,
        }
    }

    /// Judgments still allowed by [`CanalTunerConfig::max_trials`].
    pub fn remaining_trials(&self) -> usize {
        self.config.max_trials.saturating_sub(self.tuner.trials())
    }

    /// Current best gain estimate, defined in every state.
    pub fn estimate_db(&self) -> f64 {
        self.tuner.estimate_db()
    }

    /// The finished gain, once converged or exhausted.
    pub fn result_db(&self) -> Option<f64> {
        self.tuner.result()
    }

    /// Start the pending trial (or return it again) and present A/B once.
    pub fn begin_trial(&mut self) -> Result<Trial, TunerError> {
        let was_idle = matches!(self.tuner.state(), TunerState::Idle);
        let trial = self.tuner.trial()?;
        if was_idle {
            self.playback_note = None;
            if let Err(error) = self.playback.present(AuditionPair::CanalPeak {
                gain_db: trial.gain_db,
            }) {
                self.playback_note = Some(format!("A/B playback: {error}"));
            }
        }
        Ok(trial)
    }

    /// Submit one judgment and, if the search continues, start the next trial.
    pub fn submit(&mut self, judgment: Judgment) -> Result<(), TunerError> {
        self.tuner.submit(judgment)?;
        if matches!(self.tuner.state(), TunerState::Idle) {
            let _ = self.begin_trial();
        }
        Ok(())
    }

    /// Submit the judgment selected by a UI button.
    pub fn submit_choice(&mut self, choice: TunerChoice) -> Result<(), TunerError> {
        self.submit(judgment_for(choice))
    }

    /// Start over with the same bounds.
    pub fn restart(&mut self) -> Result<(), TunerError> {
        self.tuner = CanalPeakTuner::new(self.config)?;
        self.playback_note = None;
        Ok(())
    }

    pub fn playback_note(&self) -> Option<&str> {
        self.playback_note.as_deref()
    }

    /// One line describing where the wizard is and what to do next.
    pub fn summary(&self) -> String {
        match self.state() {
            TunerState::Idle => format!(
                "Ready: {} of {} trials remaining",
                self.remaining_trials(),
                self.config.max_trials
            ),
            TunerState::Awaiting(trial) => format!(
                "Trial {}: A = {:+.2} dB compensation vs B = neutral reference · {} of {} trials remaining",
                trial.index,
                trial.gain_db,
                self.remaining_trials(),
                self.config.max_trials
            ),
            TunerState::Converged { gain_db, trials } => {
                format!("Converged after {trials} trials: apply {gain_db:+.2} dB at the canal peak")
            }
            TunerState::Exhausted { best_db, trials } => format!(
                "Stopped after {trials} trials (limit {}): best estimate {best_db:+.2} dB",
                self.config.max_trials
            ),
        }
    }

    pub fn state_label(&self) -> &'static str {
        match self.state() {
            TunerState::Idle => "idle",
            TunerState::Awaiting(_) => "awaiting judgment",
            TunerState::Converged { .. } => "converged",
            TunerState::Exhausted { .. } => "exhausted",
        }
    }

    /// Draw the wizard. A/B playback and judging are the caller's job; this panel
    /// only presents the state machine and collects the three answers.
    ///
    /// Returns the converged gain when the operator asks to persist it as
    /// `hptf.canal_gain_db`; the caller owns the write.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<f64> {
        ui.heading("Canal-peak tuner");
        ui.label(NO_AUDIO_NOTE);
        let config = self.config();
        ui.label(format!(
            "Allowed gain: {:+.1} to {:+.1} dB · tolerance {:.2} dB · {} trials max",
            config.min_gain_db, config.max_gain_db, config.tolerance_db, config.max_trials
        ));
        ui.label(format!("State: {}", self.state_label()));
        ui.label(self.summary());
        if let Some(trial) = self.pending_trial() {
            ui.label(format!(
                "Estimate so far: {:+.2} dB · trial gain {:+.2} dB",
                self.estimate_db(),
                trial.gain_db
            ));
        } else {
            ui.label(format!("Estimate: {:+.2} dB", self.estimate_db()));
        }
        let mut persist = None;
        if let Some(result) = self.result_db() {
            ui.horizontal(|ui| {
                ui.label(format!("Final compensation gain: {result:+.2} dB"));
                if ui.button("Use as hptf.canal_gain_db").clicked() {
                    persist = Some(result);
                }
            });
        }

        let mut start = false;
        let mut restart = false;
        let mut choice = None;
        match self.state() {
            TunerState::Idle => {
                start = ui.button("Start trial").clicked();
            }
            TunerState::Awaiting(_) => {
                ui.horizontal(|ui| {
                    if ui.button("A louder").clicked() {
                        choice = Some(TunerChoice::ALouder);
                    }
                    if ui.button("B louder").clicked() {
                        choice = Some(TunerChoice::BLouder);
                    }
                    if ui.button("Equal").clicked() {
                        choice = Some(TunerChoice::Equal);
                    }
                });
            }
            TunerState::Converged { .. } | TunerState::Exhausted { .. } => {
                restart = ui.button("Restart").clicked();
            }
        }
        if start {
            let _ = self.begin_trial();
        }
        if let Some(choice) = choice {
            let _ = self.submit_choice(choice);
        }
        if restart {
            let _ = self.restart();
        }
        if let Some(note) = self.playback_note() {
            ui.colored_label(ui.visuals().warn_fg_color, note);
        }
        persist
    }
}

// ---------------------------------------------------------------------------
// Wave I-3: the mic-free tuner wizard.
//
// Three flows over `abras_core::hptf::micfree`, all with the same no-audio
// contract as the canal tuner: the state machines are complete and testable
// with a simulated listener, and playback is an injected hook. Shipped builds
// inject `DaemonMicFreePlayback`, which synthesizes the band candidates and
// enqueues them through `crate::audition::DaemonAudition::present_program`, so
// the trial is heard through `abras-pipewire` and the wizard process still
// opens no audio device. `SilentMicFreePlayback` remains the default for unit
// tests and headless construction. The equal-loudness calibration and the
// Center-Lock sweep feed the same 1/3-octave band grid; the multi-seating flow
// takes the per-seating magnitude curves the Farina sweep produces (exported
// as `frequency,dB` CSV) and inverts their upper envelope.
// ---------------------------------------------------------------------------

use crate::audition::{AuditionRefusal, DaemonAudition, PcmProgram};
use abras_core::hptf::autoeq::{EqFilter, FilterKind};
use abras_core::hptf::micfree::{
    BANDS_HZ, BaldEqConfig, BaldEqSession, BaldEqTrial, BandTargetConfig, CenterLockConfig,
    CenterLockSweep, EqJudgment, LockJudgment, MultiSeatingConfig, MultiSeatingWizard,
    PeakHunterConfig, SeatingCurve, SeatingInversion, band_targets_db,
    peak_corrections_from_targets,
};

/// What one mic-free trial asks a player to present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MicFreePresentation {
    /// Side A is one 1/3-octave band at `gain_db`; side B is the reference
    /// band at 0 dB.
    BandVsReference {
        band: usize,
        freq_hz: f64,
        /// Centre of the fixed 0 dB reference band.
        reference_hz: f64,
        gain_db: f64,
    },
    /// One band diotically with a right-channel trim.
    CenterLock {
        band: usize,
        freq_hz: f64,
        right_trim_db: f64,
    },
}

/// Where a real build hands a mic-free stimulus to a player.
///
/// Same contract as [`crate::audition::AuditionPlayback`]: no device is opened
/// here, errors are shown and never fatal, and the state machine does not
/// depend on the backend. [`DaemonMicFreePlayback`] only synthesizes one finite
/// program and enqueues it on the shared daemon backend.
pub trait MicFreePlayback {
    fn present(&mut self, presentation: MicFreePresentation) -> Result<(), String>;

    /// Take a worker-side typed refusal for the status line. The silent and
    /// recording doubles have none.
    fn take_error(&self) -> Option<String> {
        None
    }

    /// Mirror the daemon endpoint's sample rate; a real backend must synthesize
    /// at it. The silent double ignores it.
    fn set_sample_rate(&mut self, _sample_rate: u32) {}
}

/// The silent implementation: the `Default` of [`MicFreeWizard`], so headless
/// construction and unit tests never touch the daemon.
#[derive(Debug, Default)]
pub struct SilentMicFreePlayback;

impl MicFreePlayback for SilentMicFreePlayback {
    fn present(&mut self, _presentation: MicFreePresentation) -> Result<(), String> {
        Ok(())
    }
}

/// Edge fade of one synthesized mic-free segment, seconds.
const MICFREE_FADE_SECONDS: f64 = 0.010;

fn micfree_frames(seconds: f64, rate: u32) -> usize {
    (seconds * f64::from(rate)).round().max(0.0) as usize
}

/// One band-centred probe segment, scaled by `gain_db`.
///
/// A gated sinusoid at the 1/3-octave centre: its level is exact, so the A/B
/// loudness ratio is exactly the trial gain, and its L/R phase is identical,
/// so a Center-Lock trim moves the image without changing the band.
fn micfree_probe(freq_hz: f64, gain_db: f64, rate: u32) -> Result<Vec<f64>, AuditionRefusal> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz >= f64::from(rate) / 2.0 {
        return Err(AuditionRefusal::InvalidProgram {
            detail: format!(
                "band frequency {freq_hz} Hz is outside 0..{} Hz (Nyquist)",
                f64::from(rate) / 2.0
            ),
        });
    }
    if !gain_db.is_finite() {
        return Err(AuditionRefusal::InvalidProgram {
            detail: format!("band gain {gain_db} dB is not finite"),
        });
    }
    let frames = micfree_frames(crate::audition::SEGMENT_SECONDS, rate);
    let gain = 10.0_f64.powf(gain_db / 20.0);
    let step = std::f64::consts::TAU * freq_hz / f64::from(rate);
    let mut probe: Vec<f64> = (0..frames)
        .map(|index| crate::audition::PROBE_PEAK * gain * (step * index as f64).sin())
        .collect();
    let fade = micfree_frames(MICFREE_FADE_SECONDS, rate).min(frames / 2);
    for index in 0..fade {
        let weight = 0.5 - 0.5 * (std::f64::consts::PI * index as f64 / fade as f64).cos();
        probe[index] *= weight;
        let tail = frames - 1 - index;
        probe[tail] *= weight;
    }
    Ok(probe)
}

/// Build the finite stereo program for one mic-free presentation.
///
/// `BandVsReference` follows the canal-trial convention: side A (the band at
/// `gain_db`), a gap, side B (the reference band at 0 dB), a tail.
/// `CenterLock` is one diotic band segment with `right_trim_db` on the right
/// channel only, so the left channel keeps the 0 dB reference level.
/// Pure and deterministic: the same presentation and rate produce identical
/// samples.
pub fn micfree_program(
    presentation: MicFreePresentation,
    sample_rate: u32,
) -> Result<PcmProgram, AuditionRefusal> {
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(AuditionRefusal::InvalidProgram {
            detail: format!("sample rate {sample_rate} Hz is outside 8..=192 kHz"),
        });
    }
    match presentation {
        MicFreePresentation::BandVsReference {
            freq_hz,
            reference_hz,
            gain_db,
            ..
        } => {
            let a = micfree_probe(freq_hz, gain_db, sample_rate)?;
            let b = micfree_probe(reference_hz, 0.0, sample_rate)?;
            let gap = micfree_frames(crate::audition::GAP_SECONDS, sample_rate);
            let tail = micfree_frames(crate::audition::TAIL_SECONDS, sample_rate);
            let mut samples = Vec::with_capacity((a.len() + b.len() + gap + tail) * 2);
            for sample in a {
                let value = sample as f32;
                samples.push(value);
                samples.push(value);
            }
            samples.resize(samples.len() + gap * 2, 0.0);
            for sample in b {
                let value = sample as f32;
                samples.push(value);
                samples.push(value);
            }
            samples.resize(samples.len() + tail * 2, 0.0);
            Ok(PcmProgram {
                samples,
                sample_rate,
            })
        }
        MicFreePresentation::CenterLock {
            freq_hz,
            right_trim_db,
            ..
        } => {
            let left = micfree_probe(freq_hz, 0.0, sample_rate)?;
            let right = micfree_probe(freq_hz, right_trim_db, sample_rate)?;
            let mut samples = Vec::with_capacity(left.len() * 2);
            for (left, right) in left.iter().zip(right.iter()) {
                samples.push(*left as f32);
                samples.push(*right as f32);
            }
            Ok(PcmProgram {
                samples,
                sample_rate,
            })
        }
    }
}

/// The one-program sink [`DaemonMicFreePlayback`] drives.
///
/// This is the public [`DaemonAudition::present_program`] seam behind a trait
/// object, so a unit test can record the exact program the wizard would send;
/// the shipped implementation is the daemon backend itself.
pub trait MicFreeProgramSink {
    fn present_program(&self, program: PcmProgram) -> Result<(), AuditionRefusal>;

    /// Take a worker-side typed refusal for the status line (default: none).
    fn take_error(&self) -> Option<String> {
        None
    }
}

impl MicFreeProgramSink for DaemonAudition {
    fn present_program(&self, program: PcmProgram) -> Result<(), AuditionRefusal> {
        DaemonAudition::present_program(self, program)
    }

    fn take_error(&self) -> Option<String> {
        DaemonAudition::take_error(self)
    }
}

/// The shipped mic-free backend: synthesize one candidate program at the
/// daemon endpoint's rate and enqueue it through
/// [`DaemonAudition::present_program`]. The daemon's worker owns playback and
/// starts the audio host on demand; this type never opens a device.
pub struct DaemonMicFreePlayback {
    sink: Box<dyn MicFreeProgramSink>,
    sample_rate: u32,
}

impl DaemonMicFreePlayback {
    /// Wrap the shared daemon backend at the endpoint's current rate.
    pub fn new(audition: DaemonAudition, sample_rate: u32) -> Self {
        Self {
            sink: Box::new(audition),
            sample_rate: sample_rate.max(8_000),
        }
    }

    /// Test-only injection point: record or refuse the exact program.
    #[cfg(test)]
    fn with_sink(sink: Box<dyn MicFreeProgramSink>, sample_rate: u32) -> Self {
        Self {
            sink,
            sample_rate: sample_rate.max(8_000),
        }
    }
}

impl MicFreePlayback for DaemonMicFreePlayback {
    fn present(&mut self, presentation: MicFreePresentation) -> Result<(), String> {
        if sabotage_micfree_silent() {
            // The pre-fix behavior, preserved for the sabotage leg: accept the
            // trial without ever presenting a program.
            return Ok(());
        }
        let program =
            micfree_program(presentation, self.sample_rate).map_err(|error| error.to_string())?;
        self.sink
            .present_program(program)
            .map_err(|error| error.to_string())
    }

    fn take_error(&self) -> Option<String> {
        self.sink.take_error()
    }

    fn set_sample_rate(&mut self, sample_rate: u32) {
        self.sample_rate = sample_rate.max(8_000);
    }
}

/// `ABRAS_SABOTAGE_MICFREE_SILENT` — test-only, affirmative only. Restores the
/// pre-fix silent hook so the routing test can be shown red before it counts.
#[cfg(test)]
fn sabotage_micfree_silent() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_MICFREE_SILENT").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn sabotage_micfree_silent() -> bool {
    false
}

/// The mic-free tuner panel: three core state machines plus display state.
pub struct MicFreeWizard {
    bald_config: BaldEqConfig,
    bald: Option<BaldEqSession>,
    bald_presented: usize,
    lock_config: CenterLockConfig,
    lock: Option<CenterLockSweep>,
    lock_presented: usize,
    seating_config: MultiSeatingConfig,
    seatings: MultiSeatingWizard,
    seating_path: String,
    seating_labels: Vec<String>,
    eq_text: Option<String>,
    playback: Box<dyn MicFreePlayback>,
    note: Option<String>,
}

impl Default for MicFreeWizard {
    fn default() -> Self {
        Self::new()
    }
}

impl MicFreeWizard {
    pub fn new() -> Self {
        Self {
            bald_config: BaldEqConfig::default(),
            bald: None,
            bald_presented: 0,
            lock_config: CenterLockConfig::default(),
            lock: None,
            lock_presented: 0,
            seating_config: MultiSeatingConfig::default(),
            seatings: MultiSeatingWizard::new(MultiSeatingConfig::default())
                .expect("the default seating config is valid"),
            seating_path: String::new(),
            seating_labels: Vec::new(),
            eq_text: None,
            playback: Box::new(SilentMicFreePlayback),
            note: None,
        }
    }

    /// Shipped construction: present every mic-free trial through the shared
    /// daemon audition backend.
    pub fn with_daemon(audition: DaemonAudition) -> Self {
        Self {
            playback: Box::new(DaemonMicFreePlayback::new(
                audition,
                crate::audition::FALLBACK_RATE_HZ,
            )),
            ..Self::new()
        }
    }

    /// Test-only injection point for a recording or refusing double.
    #[cfg(test)]
    pub fn with_playback(mut self, playback: Box<dyn MicFreePlayback>) -> Self {
        self.playback = playback;
        self
    }

    /// Mirror the daemon endpoint's sample rate into the synthesizer.
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        self.playback.set_sample_rate(sample_rate);
    }

    /// Fold a worker-side typed refusal into the status note. Called once per
    /// frame, because the daemon worker reports a rate mismatch or transport
    /// failure after the enqueue returned.
    pub fn poll_playback_error(&mut self) {
        if let Some(error) = self.playback.take_error() {
            self.note = Some(format!("band playback: {error}"));
        }
    }

    pub fn note(&self) -> Option<&str> {
        self.note.as_deref()
    }

    // ---- 1. Griesinger / BALD-EQ ------------------------------------

    /// Start (or restart) the equal-loudness band calibration.
    pub fn start_bald_eq(&mut self) -> Result<(), String> {
        self.bald =
            Some(BaldEqSession::new(self.bald_config.clone()).map_err(|error| error.to_string())?);
        self.bald_presented = 0;
        self.eq_text = None;
        self.note = None;
        Ok(())
    }

    /// The pending trial, presenting it to the playback hook once per trial.
    pub fn bald_trial(&mut self) -> Option<BaldEqTrial> {
        // Validated by `start_bald_eq`; the reference band is pinned at 0 dB.
        let reference_hz = self.bald_config.bands_hz[self.bald_config.reference_band];
        let session = self.bald.as_mut()?;
        let trial = session.trial().ok()?;
        if trial.index > self.bald_presented {
            self.bald_presented = trial.index;
            if let Err(error) = self.playback.present(MicFreePresentation::BandVsReference {
                band: trial.band,
                freq_hz: trial.freq_hz,
                reference_hz,
                gain_db: trial.gain_db,
            }) {
                self.note = Some(format!("band playback: {error}"));
            }
        }
        Some(trial)
    }

    /// Submit one band-vs-reference judgment and advance to the next trial.
    pub fn submit_bald(&mut self, judgment: EqJudgment) -> Result<(), String> {
        let session = self.bald.as_mut().ok_or("no calibration is running")?;
        session
            .submit(judgment)
            .map_err(|error| error.to_string())?;
        if !session.is_finished() {
            let _ = self.bald_trial();
        }
        Ok(())
    }

    /// Per-band targets, live from the posterior (available while running).
    pub fn bald_targets(&self) -> Option<Vec<f64>> {
        self.bald.as_ref().map(BaldEqSession::targets_db)
    }

    pub fn bald_finished(&self) -> bool {
        self.bald
            .as_ref()
            .map(BaldEqSession::is_finished)
            .unwrap_or(false)
    }

    // ---- 2. Per-band L/R Center-Lock --------------------------------

    /// Start (or restart) the eight-frequency balance sweep.
    pub fn start_center_lock(&mut self) -> Result<(), String> {
        self.lock = Some(
            CenterLockSweep::new(self.lock_config.clone()).map_err(|error| error.to_string())?,
        );
        self.lock_presented = 0;
        self.note = None;
        Ok(())
    }

    /// The pending band trial, presenting it once per trial.
    pub fn lock_trial(&mut self) -> Option<abras_core::hptf::micfree::LockTrial> {
        let sweep = self.lock.as_mut()?;
        let trial = sweep.trial().ok()?;
        if trial.index > self.lock_presented {
            self.lock_presented = trial.index;
            if let Err(error) = self.playback.present(MicFreePresentation::CenterLock {
                band: trial.band,
                freq_hz: trial.freq_hz,
                right_trim_db: trial.right_trim_db,
            }) {
                self.note = Some(format!("band playback: {error}"));
            }
        }
        Some(trial)
    }

    /// Submit one image-side judgment and advance to the next band trial.
    pub fn submit_lock(&mut self, judgment: LockJudgment) -> Result<(), String> {
        let sweep = self
            .lock
            .as_mut()
            .ok_or("no Center-Lock sweep is running")?;
        sweep.submit(judgment).map_err(|error| error.to_string())?;
        if !sweep.is_finished() {
            let _ = self.lock_trial();
        }
        Ok(())
    }

    /// Per-band right-channel trims, live (available while running).
    pub fn lock_trims(&self) -> Option<Vec<f64>> {
        self.lock.as_ref().map(CenterLockSweep::trims_db)
    }

    pub fn lock_finished(&self) -> bool {
        self.lock
            .as_ref()
            .map(CenterLockSweep::is_finished)
            .unwrap_or(false)
    }

    // ---- 3. Multi-seating capsule wizard ----------------------------

    /// Start a fresh seating run at the configured seating count.
    pub fn start_seatings(&mut self) -> Result<(), String> {
        self.seatings = MultiSeatingWizard::new(self.seating_config.clone())
            .map_err(|error| error.to_string())?;
        self.seating_labels.clear();
        self.eq_text = None;
        self.note = None;
        Ok(())
    }

    pub fn seating_wizard(&self) -> &MultiSeatingWizard {
        &self.seatings
    }

    /// Add one seating from a `frequency,dB` CSV export of the capsule sweep.
    pub fn add_seating_text(&mut self, label: &str, text: &str) -> Result<usize, String> {
        let ensemble = parse_measurement_ensemble_csv(text).map_err(|error| error.to_string())?;
        let curve = SeatingCurve {
            freq_hz: ensemble.freq_hz,
            magnitude_db: ensemble
                .curves_db
                .first()
                .cloned()
                .ok_or("the seating CSV has no level column")?,
        };
        let recorded = self
            .seatings
            .add_seating(&curve)
            .map_err(|error| error.to_string())?;
        self.seating_labels.push(label.to_string());
        Ok(recorded)
    }

    /// Add one seating from a CSV file path.
    pub fn add_seating_path(&mut self, label: &str, path: &str) -> Result<usize, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read `{path}`: {error}"))?;
        self.add_seating_text(label, &text)
    }

    pub fn seating_inversion(&self) -> Option<SeatingInversion> {
        self.seatings.inversion()
    }

    /// One line describing the seating run's stage.
    pub fn seating_summary(&self) -> String {
        if self.seatings.is_complete() {
            match self.seatings.inversion() {
                Some(inversion) => {
                    let deepest = inversion
                        .correction_db
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(bin, &cut)| (inversion.freq_hz[bin], cut));
                    match deepest {
                        Some((freq, cut)) => format!(
                            "Complete: upper envelope over {} seatings; deepest cut {cut:+.1} dB at {freq:.0} Hz; no band boosted",
                            inversion.seatings
                        ),
                        None => format!(
                            "Complete: upper envelope over {} seatings",
                            inversion.seatings
                        ),
                    }
                }
                None => "Complete".to_string(),
            }
        } else {
            format!(
                "Seating {} of {}: {} recorded",
                self.seating_wizard().recorded() + 1,
                self.seating_config.expected_seatings,
                self.seating_wizard().recorded()
            )
        }
    }

    // ---- shared: 3-peak EQ text -------------------------------------

    /// Build the AutoEq `ParametricEQ.txt` text for up to three band cuts.
    pub fn peak_eq_text(&self, targets: &[f64]) -> Result<String, String> {
        if targets.len() != BANDS_HZ.len() {
            return Err(format!(
                "expected {} band targets, got {}",
                BANDS_HZ.len(),
                targets.len()
            ));
        }
        let corrections =
            peak_corrections_from_targets(targets, &BANDS_HZ, &PeakHunterConfig::default())
                .map_err(|error| error.to_string())?;
        if corrections.is_empty() {
            return Err("no band exceeds the 2 dB hunt gate; no EQ was produced".to_string());
        }
        let profile = ParametricEq {
            preamp_db: 0.0,
            filters: corrections
                .iter()
                .map(|peak| EqFilter {
                    enabled: true,
                    kind: FilterKind::Peaking,
                    freq_hz: peak.freq_hz,
                    gain_db: peak.gain_db,
                    q: peak.q,
                })
                .collect(),
        };
        Ok(profile.to_text())
    }

    /// Draw the three flows. `stats` is the imported measurement ensemble, the
    /// "on top of AutoEq/Squiglink" curve the model-based band targets use.
    pub fn ui(&mut self, ui: &mut egui::Ui, stats: Option<&EnsembleStats>) {
        self.poll_playback_error();
        ui.heading("Mic-free tuner (Wave I-3)");
        ui.label(
            "Perceptual personalization with no microphone: equal-loudness band \
             calibration, a per-band L/R Center-Lock sweep, and the multi-seating \
             capsule inversion. Shipped builds present each stimulus through the \
             shared daemon audition backend; this process opens no audio device.",
        );

        // 1. Griesinger / BALD-EQ.
        ui.separator();
        ui.strong("Equal-loudness band calibration (Griesinger / BALD-EQ)");
        let mut start = false;
        let mut judgment = None;
        if self.bald.is_none() {
            start = ui.button("Start band calibration").clicked();
        } else {
            let session = self.bald.as_ref().expect("checked above");
            ui.label(format!(
                "Trial {} of {} · posterior entropy {:.2} bits · confidence {:.0}%",
                session.trials() + usize::from(!session.is_finished()),
                session.config().max_trials,
                session.entropy_bits(),
                100.0 * session.confidence()
            ));
            if !session.is_finished()
                && let Some(trial) = self.bald_trial()
            {
                ui.label(format!(
                    "Band {:.2} kHz at {:+.2} dB vs the reference band",
                    trial.freq_hz / 1000.0,
                    trial.gain_db
                ));
                ui.horizontal(|ui| {
                    if ui.button("Band louder").clicked() {
                        judgment = Some(EqJudgment::BandLouder);
                    }
                    if ui.button("Reference louder").clicked() {
                        judgment = Some(EqJudgment::ReferenceLouder);
                    }
                    if ui.button("Equal").clicked() {
                        judgment = Some(EqJudgment::Equal);
                    }
                });
            }
            if let Some(targets) = self.bald_targets() {
                ui.label(format!(
                    "Band targets: {}",
                    targets
                        .iter()
                        .zip(BANDS_HZ.iter())
                        .map(|(gain, freq)| format!("{:.2}k {gain:+.1}", freq / 1000.0))
                        .collect::<Vec<_>>()
                        .join(" · ")
                ));
                if self.bald_finished() && ui.button("Build 3-peak EQ from targets").clicked() {
                    match self.peak_eq_text(&targets) {
                        Ok(text) => {
                            self.eq_text = Some(text);
                            self.note = Some("3-peak EQ built from the converged targets".into());
                        }
                        Err(error) => self.note = Some(error),
                    }
                }
            }
            if ui.button("Restart calibration").clicked() {
                start = true;
            }
        }
        if start && let Err(error) = self.start_bald_eq() {
            self.note = Some(error);
        }
        if let Some(judgment) = judgment
            && let Err(error) = self.submit_bald(judgment)
        {
            self.note = Some(error);
        }
        if ui
            .button("Model band targets from the imported ensemble")
            .clicked()
        {
            match stats {
                Some(stats) => {
                    match band_targets_db(&stats.f_hz, &stats.safe_db, &BandTargetConfig::default())
                    {
                        Ok(targets) => match self.peak_eq_text(&targets) {
                            Ok(text) => {
                                self.eq_text = Some(text);
                                self.note = Some(
                                    "3-peak EQ built from the imported measurement curve".into(),
                                );
                            }
                            Err(error) => self.note = Some(error),
                        },
                        Err(error) => self.note = Some(error.to_string()),
                    }
                }
                None => {
                    self.note =
                        Some("import a measurement ensemble in the section above first".into())
                }
            }
        }

        // 2. Center-Lock.
        ui.separator();
        ui.strong("Per-band L/R Center-Lock");
        let mut lock_start = false;
        let mut lock_judgment = None;
        if self.lock.is_none() {
            lock_start = ui.button("Start Center-Lock sweep").clicked();
        } else {
            let sweep = self.lock.as_ref().expect("checked above");
            let lock_bands = sweep.config().bands_hz.clone();
            ui.label(format!(
                "Band {} of {} · {} trials",
                sweep.current_band() + 1,
                lock_bands.len(),
                sweep.trials()
            ));
            if !sweep.is_finished()
                && let Some(trial) = self.lock_trial()
            {
                ui.label(format!(
                    "Band {:.2} kHz with right trim {:+.2} dB",
                    trial.freq_hz / 1000.0,
                    trial.right_trim_db
                ));
                ui.horizontal(|ui| {
                    if ui.button("Image left").clicked() {
                        lock_judgment = Some(LockJudgment::LeftLouder);
                    }
                    if ui.button("Centered").clicked() {
                        lock_judgment = Some(LockJudgment::Centered);
                    }
                    if ui.button("Image right").clicked() {
                        lock_judgment = Some(LockJudgment::RightLouder);
                    }
                });
            }
            if let Some(trims) = self.lock_trims() {
                ui.label(format!(
                    "Right trims: {}",
                    trims
                        .iter()
                        .zip(lock_bands.iter())
                        .map(|(trim, freq)| format!("{:.2}k {trim:+.2}", freq / 1000.0))
                        .collect::<Vec<_>>()
                        .join(" · ")
                ));
            }
            if self.lock_finished() {
                ui.label("Center-Lock complete: the trims above are the per-band estimates");
            }
            if ui.button("Restart sweep").clicked() {
                lock_start = true;
            }
        }
        if lock_start && let Err(error) = self.start_center_lock() {
            self.note = Some(error);
        }
        if let Some(lock_judgment) = lock_judgment
            && let Err(error) = self.submit_lock(lock_judgment)
        {
            self.note = Some(error);
        }

        // 3. Multi-seating capsule wizard.
        ui.separator();
        ui.strong("Multi-seating capsule wizard (Masiero–Fels upper envelope)");
        ui.label(self.seating_summary());
        let mut add = false;
        ui.horizontal(|ui| {
            ui.label("Seating CSV:");
            ui.add(
                egui::TextEdit::singleline(&mut self.seating_path)
                    .hint_text("/path/to/seating.csv")
                    .desired_width(280.0),
            );
            add = ui.button("Add seating").clicked();
        });
        if !self.seating_labels.is_empty() {
            ui.label(format!("Recorded: {}", self.seating_labels.join(", ")));
        }
        if add {
            let label = format!("seating {}", self.seatings.recorded() + 1);
            let path = self.seating_path.clone();
            match self.add_seating_path(&label, &path) {
                Ok(_) => self.note = Some(format!("recorded {label}")),
                Err(error) => self.note = Some(error),
            }
        }
        if ui.button("Restart seating run").clicked()
            && let Err(error) = self.start_seatings()
        {
            self.note = Some(error);
        }
        if let Some(inversion) = self.seating_inversion() {
            let deepest = inversion
                .correction_db
                .iter()
                .copied()
                .fold(0.0_f64, f64::min);
            ui.label(format!(
                "Inversion: {} bins, {:.1}–{:.0} Hz, deepest cut {deepest:+.1} dB, boost limit {:.1} dB",
                inversion.freq_hz.len(),
                inversion.freq_hz.first().copied().unwrap_or(0.0),
                inversion.freq_hz.last().copied().unwrap_or(0.0),
                self.seating_config.boost_limit_db
            ));
        }

        if let Some(text) = &self.eq_text {
            ui.label("Generated AutoEq profile (paste into the preset panel):");
            let mut shown = text.clone();
            ui.add(
                egui::TextEdit::multiline(&mut shown)
                    .desired_rows(6)
                    .desired_width(f32::INFINITY),
            );
        }
        if let Some(note) = self.note() {
            ui.colored_label(ui.visuals().warn_fg_color, note);
        }
    }
}

// ---------------------------------------------------------------------------
// H4: the Regime-2 bake action.
//
// The action resolves `head.sofa.path` and `hptf.target_curve` from the
// session settings, bakes through `sofa::bake_regime2_headphone_correction`,
// and writes `<stem>.hptf.sofa` plus its `abras-hptf-bake/1` sidecar beside
// the measured head. The core owns the preamp fold and the canal peaking
// stage: nothing in this module scales the output or re-applies a gain.
// ---------------------------------------------------------------------------

/// The sidecar schema this action writes and the provenance row accepts.
pub const HPTF_BAKE_SCHEMA: &str = "abras-hptf-bake/1";

/// The target the Regime-2 bake consumes.
///
/// The panel's target picker is authoritative, matching the CLI's
/// `--target-preset`: the operator's `kb5000_7` baseline file, or an embedded
/// `autoeq:*` catalogue recipe resolved through
/// [`abras_core::hptf_target::TargetSpec`] on the bake's own grid.
#[derive(Clone, Debug, PartialEq)]
pub enum HptfBakeTarget {
    /// The operator's knot file, read from `hptf.target_curve`.
    File(PathBuf),
    /// An embedded catalogue recipe, baked by key; no operator file is read.
    Preset {
        /// Catalogue key (`autoeq:harman-over-ear-2018`).
        key: String,
        /// SHA-256 over the evaluated knot list, the sidecar fingerprint.
        sha256: String,
    },
    /// Sabotage-only (`ABRAS_SABOTAGE_HPTF_TARGET_FABRICATED`): a flat curve
    /// synthesized instead of refusing, so the refusal test goes red.
    Fabricated,
}

/// The resolved bake inputs: the measured head, the target identity, and the
/// parsed (or evaluated) target knots.
#[derive(Clone, Debug, PartialEq)]
pub struct HptfBakeInputs {
    pub head: PathBuf,
    pub target: HptfBakeTarget,
    pub knots: Vec<(f64, f64)>,
}

/// The files one successful bake produced.
#[derive(Clone, Debug, PartialEq)]
pub struct HptfBakeOutcome {
    /// The corrected set beside the input head (`<stem>.hptf.sofa`).
    pub sofa: PathBuf,
    /// The `abras-hptf-bake/1` sidecar beside it.
    pub sidecar: PathBuf,
    /// Directions in the written set (one corrected HRIR pair each).
    pub directions: usize,
    /// The core report: knee, preamp (already folded in), canal gain.
    pub report: Regime2Report,
}

/// The read-only provenance row, read only from the persisted
/// `hptf.last_bake` sidecar.
#[derive(Clone, Debug, PartialEq)]
pub struct BakeProvenance {
    pub dtf_mode: String,
    pub fec_prior: String,
    pub regularize: String,
    /// Embedded catalogue key when the bake used a bundled recipe; `None` for
    /// an operator file (and for sidecars written before this field).
    pub target_preset: Option<String>,
    pub target_sha256: String,
    pub preamp_db: f64,
    pub output_path: PathBuf,
    pub output_sha256: String,
}

/// Resolve the bake inputs from the session's `kb5000_7` file recipe.
///
/// The panel always resolves through [`resolve_hptf_bake_inputs_for`] (the
/// picker is authoritative); this wrapper is the file-recipe entry point the
/// tests pin, so it is compiled with the test harness only.
#[cfg(test)]
pub fn resolve_hptf_bake_inputs(settings: &Settings) -> Result<HptfBakeInputs, String> {
    resolve_hptf_bake_inputs_for(settings, eq_target_plot::RECIPE)
}

/// Resolve the bake inputs for the panel's target selection, or refuse typed.
///
/// `selection` is the target picker's key. [`eq_target_plot::RECIPE`]
/// (`kb5000_7`) reads the persisted `hptf.target_curve` file exactly as
/// before; any other key must be an embedded catalogue recipe and is resolved
/// with [`abras_core::hptf_target::TargetSpec`] on the bake's own QP grid —
/// the same route the CLI's `--target-preset` takes, so both front ends bake
/// the same target from the same key.
///
/// This is the one place a missing target is turned into an error. The
/// sabotage switch fabricates a flat 0 dB curve instead, so the refusal test
/// can be shown red without editing the source.
pub fn resolve_hptf_bake_inputs_for(
    settings: &Settings,
    selection: &str,
) -> Result<HptfBakeInputs, String> {
    let head = settings
        .hptf_head_sofa()
        .ok_or_else(|| {
            "HpTF bake refused: `head.sofa.path` is not set — select a measured head SOFA \
             first; no head is substituted"
                .to_string()
        })?
        .to_path_buf();
    if !head.is_file() {
        return Err(format!(
            "HpTF bake refused: `head.sofa.path` `{}` does not exist",
            head.display()
        ));
    }
    // SABOTAGE (env-gated, test-only): ignore the picker and resolve the file
    // recipe, so `the_bake_honors_the_selected_bundled_target` goes red on the
    // `hptf.target_curve` refusal.
    let selection = if crate::ipc::gui_sabotage(SABOTAGE_BAKE_IGNORES_SELECTION) {
        eq_target_plot::RECIPE
    } else {
        selection.trim()
    };
    if !selection.is_empty() && !selection.eq_ignore_ascii_case(eq_target_plot::RECIPE) {
        let preset = abras_core::hptf_target::target_preset(selection).ok_or_else(|| {
            format!(
                "HpTF bake refused: `{selection}` is not a target recipe (expected `{}` or \
                 one of: {})",
                eq_target_plot::RECIPE,
                eq_target_plot::bundled_preset_keys().join(", ")
            )
        })?;
        // The CLI evaluates a preset on the bake's QP grid
        // (`resolve_bake_target`, abras-cli/src/main.rs:3716-3749); mirror it
        // so both front ends hand the core the same knots.
        let probe = Regime2Config::new(Vec::new());
        let grid = abras_core::hptf_target::log_grid(
            probe.f_min_hz,
            probe.f_max_hz,
            probe.bins_per_octave,
        );
        let spec = abras_core::hptf_target::TargetSpec::from_preset(
            preset,
            None,
            abras_core::hptf_target::TargetOverrides::default(),
        )
        .map_err(|error| format!("HpTF bake refused: `{selection}`: {error}"))?;
        let knots = spec.evaluate_knots(&grid);
        let sha256 = knots_sha256(&knots)?;
        return Ok(HptfBakeInputs {
            head,
            target: HptfBakeTarget::Preset {
                key: preset.key.to_string(),
                sha256,
            },
            knots,
        });
    }
    let (target, knots) = match settings.hptf_target_curve_path() {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|e| {
                format!(
                    "HpTF bake refused: `hptf.target_curve` `{}` cannot be read: {e}",
                    path.display()
                )
            })?;
            let knots = abras_core::hptf_target::parse_target_curve(&text).map_err(|e| {
                format!(
                    "HpTF bake refused: `hptf.target_curve` `{}`: {e}",
                    path.display()
                )
            })?;
            (HptfBakeTarget::File(path.to_path_buf()), knots)
        }
        None if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_HPTF_TARGET_FABRICATED") => {
            // SABOTAGE (env-gated, test-only): synthesize a flat 0 dB curve
            // instead of refusing, so the typed-refusal test goes red.
            (
                HptfBakeTarget::Fabricated,
                vec![(20.0, 0.0), (20_000.0, 0.0)],
            )
        }
        None => {
            return Err(
                "HpTF bake refused: `hptf.target_curve` is absent or null — supply the \
                 diffuse-field knot file or select an embedded catalogue recipe; no target \
                 curve is ever fabricated"
                    .to_string(),
            );
        }
    };
    Ok(HptfBakeInputs {
        head,
        target,
        knots,
    })
}

/// SHA-256 over the evaluated knots, the sidecar's preset fingerprint. The
/// serialization is exact (serde/ryu round-trips every f64), so the same
/// recipe on the same grid always hashes the same.
fn knots_sha256(knots: &[(f64, f64)]) -> Result<String, String> {
    use sha2::Digest;
    let bytes = serde_json::to_vec(knots)
        .map_err(|error| format!("cannot encode the target knots: {error}"))?;
    let mut hasher = sha2::Sha256::new();
    hasher.update(&bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

/// One measured HUTUBS subject resolved from the persisted
/// `hptf.dataset_dir` / `hptf.chosen_subject` pair.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredSubjectPick {
    /// The loaded measured set; `subject.id` is the SOFA `ListenerShortName`.
    pub subject: MeasuredSubject,
    /// The `*_HRIRs_measured_uncompressed.sofa` file it was read from.
    pub path: PathBuf,
}

/// The `ppN` subject id a HUTUBS measured file name carries.
fn hutubs_subject_id(path: &Path) -> Option<&str> {
    path.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .and_then(|name| name.split('_').next())
        .filter(|id| !id.is_empty())
}

/// The HUTUBS subject a selected measured head SOFA identifies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadSubject {
    /// Normalized `ppNN` id inside `pp01..=pp96`.
    pub id: String,
    /// True when the SOFA `ListenerShortName` supplied or confirmed the id.
    pub from_listener: bool,
}

/// Match the selected measured head SOFA against the HUTUBS catalog.
///
/// The id comes from the SOFA's `ListenerShortName` and/or the `ppNN` file-name
/// prefix. When both are present they must agree; a disagreement, an id
/// outside `pp01..=pp96`, or a file carrying neither is a typed refusal.
/// Reading the SOFA is the expensive step, so callers cache the result by path.
pub fn match_head_subject(path: &Path) -> Result<HeadSubject, String> {
    let file_id = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .and_then(net::parse_pp_id);
    let sofa = abras_core::sofa::read_sofa_file(path)
        .map_err(|error| format!("head SOFA `{}` cannot be read: {error}", path.display()))?;
    let listener_raw = sofa.metadata.listener_short_name.trim();
    let listener_id = if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_HEAD_ID_IGNORE_LISTENER") {
        // SABOTAGE (env-gated, test-only): ignore the SOFA ListenerShortName,
        // so the disagreement and listener-only tests go red.
        None
    } else {
        net::parse_pp_id(listener_raw)
    };
    match (&file_id, &listener_id) {
        (Some(file), Some(listener)) if file != listener => Err(format!(
            "head SOFA `{}` carries `{file}` in its file name but its SOFA ListenerShortName \
             is `{listener_raw}`; refusing to guess which HUTUBS subject it is",
            path.display()
        )),
        (Some(id), _) => Ok(HeadSubject {
            id: id.clone(),
            from_listener: listener_id.is_some(),
        }),
        (None, Some(id)) => Ok(HeadSubject {
            id: id.clone(),
            from_listener: true,
        }),
        (None, None) => Err(format!(
            "head SOFA `{}` carries no HUTUBS `ppNN` id: the file name has no prefix and \
             its ListenerShortName is `{listener_raw}`; it is not a HUTUBS measured set",
            path.display()
        )),
    }
}

/// The HUTUBS measured-set file for `id` under `dir`, if present. Accepts both
/// the loader's `..._HRIRs_measured_uncompressed.sofa` spelling and the
/// published `..._HRIRs_measured.sofa` name (the bytes are the same measured
/// set; only the loader's name carries `_uncompressed`).
fn local_hutubs_file(dir: &Path, id: &str) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let name = path.file_name().and_then(std::ffi::OsStr::to_str)?;
            let measured = name.ends_with("_HRIRs_measured_uncompressed.sofa")
                || name.ends_with("_HRIRs_measured.sofa");
            (measured && net::parse_pp_id(name).as_deref() == Some(id)).then_some(path)
        })
        .collect();
    // Prefer the name the subset loader reads.
    found.sort_by_key(|path| !is_loader_name(path));
    found.into_iter().next()
}

/// Whether `path` carries the `_uncompressed` suffix `HutubsSubset` accepts.
fn is_loader_name(path: &Path) -> bool {
    path.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| name.ends_with("_HRIRs_measured_uncompressed.sofa"))
}

/// Copy a published-name measured set to the loader's `_uncompressed` name,
/// refusing to overwrite an existing file.
fn promote_hutubs_file(path: &Path, id: &str) -> Result<PathBuf, String> {
    let dir = path
        .parent()
        .ok_or_else(|| format!("`{}` has no parent directory", path.display()))?;
    let stem = net::hutubs_stem(id).ok_or_else(|| format!("`{id}` is not a HUTUBS subject id"))?;
    let dest = dir.join(format!("{stem}_HRIRs_measured_uncompressed.sofa"));
    if dest.exists() {
        return Err(format!(
            "`{}` already exists; refusing to overwrite",
            dest.display()
        ));
    }
    std::fs::copy(path, &dest)
        .map_err(|error| format!("copy {} -> {}: {error}", path.display(), dest.display()))?;
    Ok(dest)
}

/// Resolve the chosen measured HUTUBS subject through [`HutubsSubset`].
///
/// Every failure is a typed refusal naming the persisted key: an unset or
/// invalid `hptf.dataset_dir`, a subset with no measured files, an unset
/// `hptf.chosen_subject`, an id the subset does not contain, and a file whose
/// `ListenerShortName` disagrees with the id in its name. Nothing is
/// defaulted, skipped, or substituted. The sabotage switch loads the first
/// subject instead, so the selection and refusal tests can be shown red.
pub fn resolve_measured_subject(settings: &Settings) -> Result<MeasuredSubjectPick, String> {
    let dir = &settings.hptf_dataset_dir;
    if dir.as_os_str().is_empty() {
        return Err(
            "HUTUBS measured-subject load refused: `hptf.dataset_dir` is not set — choose \
             the downloaded HUTUBS measured subset directory; no directory is defaulted"
                .to_string(),
        );
    }
    if !dir.is_dir() {
        return Err(format!(
            "HUTUBS measured-subject load refused: `hptf.dataset_dir` `{}` is not a directory",
            dir.display()
        ));
    }
    let paths = HutubsSubset::sofa_paths(dir).map_err(|error| {
        format!(
            "HUTUBS measured-subject load refused: `hptf.dataset_dir` `{}`: {error}",
            dir.display()
        )
    })?;
    if paths.is_empty() {
        return Err(format!(
            "HUTUBS measured-subject load refused: `hptf.dataset_dir` `{}` has no \
             `*_HRIRs_measured_uncompressed.sofa` files",
            dir.display()
        ));
    }
    let chosen = settings.hptf_chosen_subject.trim();
    if chosen.is_empty() {
        return Err(
            "HUTUBS measured-subject load refused: `hptf.chosen_subject` is not set — \
             choose one of the subset's subject ids; no subject is substituted"
                .to_string(),
        );
    }
    let ignored = crate::ipc::gui_sabotage("ABRAS_SABOTAGE_HPTF_SUBJECT_IGNORED");
    let path = if ignored {
        // SABOTAGE (env-gated, test-only): ignore `hptf.chosen_subject` and
        // load the first subject, so the selection/refusal tests go red.
        paths[0].clone()
    } else {
        paths
            .iter()
            .find(|path| hutubs_subject_id(path.as_path()) == Some(chosen))
            .cloned()
            .ok_or_else(|| {
                let available = paths
                    .iter()
                    .filter_map(|path| hutubs_subject_id(path))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "HUTUBS measured-subject load refused: `hptf.chosen_subject` `{chosen}` \
                     is not in `hptf.dataset_dir` `{}` (available: {available})",
                    dir.display()
                )
            })?
    };
    let subject = HutubsSubset::read_subject(&path).map_err(|error| {
        format!(
            "HUTUBS measured-subject load refused: `{}` cannot be read: {error}",
            path.display()
        )
    })?;
    if !ignored && subject.id != chosen {
        return Err(format!(
            "HUTUBS measured-subject load refused: `hptf.chosen_subject` `{chosen}` names \
             `{}` whose SOFA ListenerShortName is `{}`; the id and the dataset disagree",
            path.display(),
            subject.id
        ));
    }
    Ok(MeasuredSubjectPick { subject, path })
}

/// Run the bake with the session's `kb5000_7` file recipe. The UI always
/// bakes through [`bake_hptf_for`] (the picker is authoritative); this wrapper
/// exists for the file-recipe tests, so it is compiled with the harness only.
#[cfg(test)]
pub fn bake_hptf(settings: &Settings, plan: &ProcessingPlan) -> Result<HptfBakeOutcome, String> {
    bake_hptf_for(settings, plan, eq_target_plot::RECIPE)
}

/// Run the bake for the panel's target selection and write the corrected set
/// plus its sidecar.
///
/// Both files are staged under temporary names and renamed only after both
/// writes succeed, so a failure cannot leave a SOFA with no sidecar.
pub fn bake_hptf_for(
    settings: &Settings,
    plan: &ProcessingPlan,
    selection: &str,
) -> Result<HptfBakeOutcome, String> {
    let inputs = resolve_hptf_bake_inputs_for(settings, selection)?;
    let stand_to_ear = settings
        .hptf_stand_to_ear
        .cfg()
        .map_err(|e| format!("HpTF bake refused: `hptf.stand_to_ear` {e}"))?;
    let mut set = abras_core::sofa::read_sofa_file(&inputs.head).map_err(|e| {
        format!(
            "HpTF bake refused: cannot read `head.sofa.path` `{}`: {e}",
            inputs.head.display()
        )
    })?;
    // H12: convert a blocked-canal or in-ear capture to the eardrum reference
    // before the Regime-2 fit. `off` skips the stage exactly (bit-identical).
    // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_STAND_TO_EAR=1`
    // skips the conversion, so `bake_hptf_applies_the_stand_to_ear_conversion`
    // writes the unconverted set and goes red on its byte-difference assertion.
    if stand_to_ear.is_active() && !crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_STAND_TO_EAR") {
        let n_fft = set.n.max(2).next_power_of_two();
        let conversion = abras_core::stand_to_ear::StandToEar::new(
            stand_to_ear.clone(),
            set.sampling_rate_hz,
            n_fft,
        )
        .map_err(|e| format!("HpTF bake refused: `hptf.stand_to_ear`: {e}"))?;
        conversion
            .convert_set(&mut set)
            .map_err(|e| format!("HpTF bake refused: `hptf.stand_to_ear`: {e}"))?;
    }
    let mut cfg = plan.regime2_config(
        inputs.knots.clone(),
        settings.hptf_canal_gain_db.unwrap_or(0.0),
    );
    // H13/N5: the persisted `hptf.target_policy` selector is the only writer
    // of `Regime2Config.target_policy`; `flat` leaves it `None`, the exact
    // pre-wiring bake path.
    cfg.target_policy = settings.hptf_target_policy()?;
    let (written, report) = abras_core::sofa::bake_regime2_headphone_correction(&set, &cfg)
        .map_err(|e| format!("Regime-2 bake failed: {e}"))?;
    let (sofa_path, sidecar_path) = hptf_bake_paths(&inputs.head);
    let stamp = std::process::id();
    let tmp_for = |path: &Path| -> PathBuf {
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("hptf");
        path.with_file_name(format!(".{name}.{stamp}.tmp"))
    };
    let sofa_tmp = tmp_for(&sofa_path);
    let json_tmp = tmp_for(&sidecar_path);
    let staged = (|| -> Result<(), String> {
        abras_core::sofa::write_sofa_file(&sofa_tmp, &written)
            .map_err(|e| format!("cannot write {}: {e}", sofa_tmp.display()))?;
        let sidecar = hptf_sidecar_value(
            &inputs,
            &sofa_tmp,
            &sofa_path,
            &report,
            &cfg,
            settings.hptf_stand_to_ear,
        )?;
        let json = serde_json::to_vec_pretty(&sidecar)
            .map_err(|e| format!("cannot encode the HpTF sidecar: {e}"))?;
        std::fs::write(&json_tmp, json)
            .map_err(|e| format!("cannot write {}: {e}", json_tmp.display()))?;
        Ok(())
    })();
    if let Err(error) = staged {
        let _ = std::fs::remove_file(&sofa_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        return Err(error);
    }
    std::fs::rename(&sofa_tmp, &sofa_path).map_err(|e| {
        let _ = std::fs::remove_file(&sofa_tmp);
        let _ = std::fs::remove_file(&json_tmp);
        format!(
            "cannot move the baked SOFA into place {}: {e}",
            sofa_path.display()
        )
    })?;
    std::fs::rename(&json_tmp, &sidecar_path).map_err(|e| {
        let _ = std::fs::remove_file(&json_tmp);
        format!(
            "cannot move the HpTF sidecar into place {}: {e}",
            sidecar_path.display()
        )
    })?;
    Ok(HptfBakeOutcome {
        sofa: sofa_path,
        sidecar: sidecar_path,
        directions: written.m,
        report,
    })
}

/// `<stem>.hptf.sofa` / `<stem>.hptf.json` beside the input set.
fn hptf_bake_paths(input: &Path) -> (PathBuf, PathBuf) {
    let dir = input.parent().unwrap_or_else(|| Path::new(""));
    let stem = input
        .file_stem()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("head");
    (
        dir.join(format!("{stem}.hptf.sofa")),
        dir.join(format!("{stem}.hptf.json")),
    )
}

/// Stable sidecar spelling of the knee policy (the `--regularize` vocabulary).
fn regularize_word(mode: RegularizeMode) -> &'static str {
    match mode {
        RegularizeMode::Auto => "auto",
        RegularizeMode::On => "on",
        RegularizeMode::Off => "off",
    }
}

/// SHA-256 of a file's bytes, lowercase hex (the profile bundle's spelling).
fn sha256_hex(path: &Path) -> Result<String, String> {
    use sha2::Digest;
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read `{}` for its sha256: {e}", path.display()))?;
    let mut hasher = sha2::Sha256::new();
    hasher.update(&bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

/// The hash a sidecar entry records. The sabotage switch records a digest of
/// different bytes, so the recompute test goes red.
fn sidecar_hash(path: &Path) -> Result<String, String> {
    if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_HPTF_SIDECAR_WRONG_HASH") {
        use sha2::Digest;
        let mut hasher = sha2::Sha256::new();
        hasher.update(b"not the file the sidecar names");
        return Ok(format!("{:x}", hasher.finalize()));
    }
    sha256_hex(path)
}

/// Anchor a directory at the CWD so [`sidecar_path`] compares like bases.
fn absolute_dir(dir: &Path) -> PathBuf {
    if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(dir))
            .unwrap_or_else(|_| dir.to_path_buf())
    }
}

/// A path as the sidecar records it: relative to the sidecar's own directory
/// when the asset lives underneath it, absolute otherwise (the bundle rule).
fn sidecar_path(dir: &Path, path: &Path) -> String {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    match absolute.strip_prefix(dir) {
        Ok(rel) if !rel.as_os_str().is_empty() => rel.to_string_lossy().into_owned(),
        _ => absolute.to_string_lossy().into_owned(),
    }
}

/// The `Regime2Report` as the sidecar records it (the H2 CLI field set, so a
/// reader of either sidecar sees the same report shape).
fn regime2_report_json(report: &Regime2Report) -> serde_json::Value {
    serde_json::json!({
        "enabled": report.enabled,
        "knee_db": if report.knee_db.is_finite() {
            serde_json::json!(report.knee_db)
        } else {
            serde_json::Value::Null
        },
        "fit_iterations": report.fit_iterations,
        "preamp_db": report.preamp_db,
        "preamp_folded_in_file": report.enabled,
        "canal_gain_db": report.canal_gain_db,
        "f_hz": &report.f_hz,
        "correction_db": &report.correction_db,
        "correction_ir": &report.correction_ir,
    })
}

/// The `abras-hptf-bake/1` sidecar value (the accepted H4 §5 field set).
fn hptf_sidecar_value(
    inputs: &HptfBakeInputs,
    staged_sofa: &Path,
    final_sofa: &Path,
    report: &Regime2Report,
    cfg: &Regime2Config,
    stand_to_ear: HptfStandToEar,
) -> Result<serde_json::Value, String> {
    let sidecar_dir = absolute_dir(
        final_sofa
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    );
    let target = match &inputs.target {
        HptfBakeTarget::File(path) => serde_json::json!({
            "kind": "file",
            "path": sidecar_path(&sidecar_dir, path),
            "sha256": sidecar_hash(path)?,
        }),
        HptfBakeTarget::Preset { key, sha256 } => serde_json::json!({
            "kind": "preset",
            "key": key,
            "sha256": sha256,
        }),
        HptfBakeTarget::Fabricated => serde_json::Value::Null,
    };
    let target_policy = match &cfg.target_policy {
        None => serde_json::json!({ "kind": "flat" }),
        Some(policy) => serde_json::json!({
            "kind": "iso226",
            "basis": match policy.basis() {
                TargetBasis::FlatDiffuseField => "flat-diffuse-field",
                TargetBasis::MissingSixDb => "missing-six-db",
            },
            "playback_phon": policy.compensation().playback_phon(),
            "reference_phon": policy.compensation().reference_phon(),
        }),
    };
    let stand_to_ear_json = if stand_to_ear.mode == CaptureMode::Off {
        serde_json::Value::Null
    } else {
        serde_json::json!({
            "mode": stand_to_ear.mode.as_str(),
            "canal_mm": stand_to_ear.canal_mm,
            "probe_depth_mm": stand_to_ear.probe_depth_mm,
            "source": stand_to_ear.source.as_str(),
        })
    };
    Ok(serde_json::json!({
        "schema": HPTF_BAKE_SCHEMA,
        "dtf_mode": abras_core::easy_mode::DtfMode::StandaloneBaked.label(),
        "fec_prior": abras_core::easy_mode::fec_prior_label(&cfg.fec),
        "regularize": regularize_word(cfg.regularize),
        "target_policy": target_policy,
        "stand_to_ear": stand_to_ear_json,
        "target": target,
        "input": {
            "path": sidecar_path(&sidecar_dir, &inputs.head),
            "sha256": sidecar_hash(&inputs.head)?,
        },
        "output": {
            "path": sidecar_path(&sidecar_dir, final_sofa),
            "sha256": sidecar_hash(staged_sofa)?,
        },
        "preamp_db": report.preamp_db,
        "report": regime2_report_json(report),
    }))
}

/// Read the provenance row from a persisted sidecar.
///
/// A missing file, a foreign schema, a missing field, or an output whose bytes
/// no longer match the recorded digest is a typed error — the row is never
/// fabricated from the in-memory bake.
pub fn read_bake_provenance(sidecar: &Path) -> Result<BakeProvenance, String> {
    let text = std::fs::read_to_string(sidecar).map_err(|e| {
        format!(
            "`hptf.last_bake` `{}` cannot be read: {e}",
            sidecar.display()
        )
    })?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        format!(
            "`hptf.last_bake` `{}` is not valid JSON: {e}",
            sidecar.display()
        )
    })?;
    let root = value.as_object().ok_or_else(|| {
        format!(
            "`hptf.last_bake` `{}` must be a JSON object",
            sidecar.display()
        )
    })?;
    let schema = root
        .get("schema")
        .and_then(|v| v.as_str())
        .unwrap_or("<missing>");
    if schema != HPTF_BAKE_SCHEMA {
        return Err(format!(
            "`hptf.last_bake` `{}` is schema `{schema}`, not {HPTF_BAKE_SCHEMA}",
            sidecar.display()
        ));
    }
    let field_str = |name: &str| -> Result<String, String> {
        root.get(name)
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                format!(
                    "`hptf.last_bake` `{}` is missing the string field `{name}`",
                    sidecar.display()
                )
            })
    };
    let dtf_mode = field_str("dtf_mode")?;
    let fec_prior = field_str("fec_prior")?;
    let regularize = field_str("regularize")?;
    let preamp_db = root
        .get("preamp_db")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| {
            format!(
                "`hptf.last_bake` `{}` is missing the number field `preamp_db`",
                sidecar.display()
            )
        })?;
    let target_preset = root
        .get("target")
        .and_then(|t| t.get("key"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let target_sha256 = root
        .get("target")
        .and_then(|t| t.get("sha256"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            format!(
                "`hptf.last_bake` `{}` records no `target.sha256`",
                sidecar.display()
            )
        })?
        .to_string();
    let output = root
        .get("output")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            format!(
                "`hptf.last_bake` `{}` records no `output` object",
                sidecar.display()
            )
        })?;
    let output_raw = output.get("path").and_then(|v| v.as_str()).ok_or_else(|| {
        format!(
            "`hptf.last_bake` `{}` records no `output.path`",
            sidecar.display()
        )
    })?;
    let output_sha256 = output
        .get("sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            format!(
                "`hptf.last_bake` `{}` records no `output.sha256`",
                sidecar.display()
            )
        })?
        .to_string();
    let dir = sidecar.parent().filter(|p| !p.as_os_str().is_empty());
    let output_path = match dir {
        Some(dir) => {
            let dir = absolute_dir(dir);
            let raw = Path::new(output_raw);
            if raw.is_absolute() {
                raw.to_path_buf()
            } else {
                dir.join(raw)
            }
        }
        None => PathBuf::from(output_raw),
    };
    if !output_path.is_file() {
        return Err(format!(
            "`hptf.last_bake` is stale: the recorded output `{}` is gone",
            output_path.display()
        ));
    }
    let actual = sha256_hex(&output_path)?;
    if actual != output_sha256 {
        return Err(format!(
            "`hptf.last_bake` is stale: `{}` hashes to {actual}, the sidecar records \
             {output_sha256}",
            output_path.display()
        ));
    }
    Ok(BakeProvenance {
        dtf_mode,
        fec_prior,
        regularize,
        target_preset,
        target_sha256,
        preamp_db,
        output_path,
        output_sha256,
    })
}

/// Background bake state (the HUD-probe pattern): the bake runs on a worker
/// thread, the tab polls the slot each frame, and a panic becomes a typed
/// error instead of a silent stall.
#[derive(Clone, Debug, Default)]
pub struct BakeSlot {
    pub running: bool,
    pub result: Option<Result<HptfBakeOutcome, String>>,
}

impl BakeSlot {
    /// Start `job` unless a bake is already running. Clears the previous
    /// result so a stale outcome is never read as the new one.
    pub fn start<F>(slot: &Arc<Mutex<Self>>, job: F)
    where
        F: FnOnce() -> Result<HptfBakeOutcome, String> + Send + 'static,
    {
        {
            let mut guard = match slot.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.running {
                return;
            }
            guard.running = true;
            guard.result = None;
        }
        let slot = Arc::clone(slot);
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            let mut guard = match slot.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.running = false;
            guard.result = Some(match outcome {
                Ok(result) => result,
                Err(_) => Err("the HpTF bake worker panicked".to_string()),
            });
        });
    }

    /// Whether a bake is in flight, without cloning the slot's result.
    pub fn is_running(slot: &Arc<Mutex<Self>>) -> bool {
        match slot.lock() {
            Ok(guard) => guard.running,
            Err(poisoned) => poisoned.into_inner().running,
        }
    }

    /// Take a finished outcome, if any.
    pub fn take_result(slot: &Arc<Mutex<Self>>) -> Option<Result<HptfBakeOutcome, String>> {
        match slot.lock() {
            Ok(mut guard) => guard.result.take(),
            Err(poisoned) => poisoned.into_inner().result.take(),
        }
    }
}

/// The destination check a HUTUBS download click performs.
#[derive(Clone, Debug, PartialEq, Eq)]
enum HutubsDownloadIntent {
    /// Nothing is there: the ordinary confirm-then-download flow applies.
    Fresh,
    /// The destination exists: nothing is written until the operator confirms
    /// the overwrite in the modal.
    Overwrite(HutubsOverwriteRequest),
}

/// A HUTUBS download whose destination already exists, awaiting the explicit
/// overwrite decision. No worker runs while one is pending.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HutubsOverwriteRequest {
    /// Normalized `ppNN` subject id.
    subject: String,
    /// Directory the operator selected (or the default).
    dir: PathBuf,
    /// The existing file an overwrite would replace.
    dest: PathBuf,
}

/// A settled download start. `overwrite` is true only after the operator
/// confirmed the overwrite modal.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HutubsDownloadRequest {
    subject: String,
    dir: PathBuf,
    overwrite: bool,
}

/// What a click on the HUTUBS download button does, given the destination
/// state. Pure so the non-destructive decision is unit-tested without egui:
/// an existing file becomes a pending overwrite request, a free destination
/// starts the ordinary download flow.
fn hutubs_download_intent(subject: &str, dir: &Path) -> Result<HutubsDownloadIntent, String> {
    let dest = net::hutubs_sofa_dest(subject, dir).map_err(|error| error.to_string())?;
    if !dest.exists() {
        return Ok(HutubsDownloadIntent::Fresh);
    }
    let id = net::parse_pp_id(subject)
        .ok_or_else(|| format!("`{subject}` is not a HUTUBS subject id"))?;
    Ok(HutubsDownloadIntent::Overwrite(HutubsOverwriteRequest {
        subject: id,
        dir: dir.to_path_buf(),
        dest,
    }))
}

/// The panels, hosted by the app's EQ tab under "Headphone compensation".
#[derive(Default)]
pub struct HpftUi {
    pub preset: PresetPanel,
    pub tuner: TunerWizard,
    pub micfree: MicFreeWizard,
    /// The background bake slot shared with its worker thread.
    bake: Arc<Mutex<BakeSlot>>,
    /// The last `hptf.processing` value applied to the panel (or read from
    /// it), so an in-tab edit and a config load each propagate exactly once.
    last_processing: Option<HptfProcessing>,
    /// The provenance row, cached with the sidecar it was read from.
    provenance: Option<(PathBuf, Result<BakeProvenance, String>)>,
    /// The measured-subject load, cached with the `(dataset_dir, subject)`
    /// pair it was resolved from.
    measured: Option<((PathBuf, String), Result<MeasuredSubjectPick, String>)>,
    /// The head-SOFA -> HUTUBS match, cached with the path it was read from.
    head_match: Option<(PathBuf, Result<HeadSubject, String>)>,
    /// The HUTUBS SOFA download in flight, its subject, and its target dir.
    hutubs_job: NetJob<PathBuf>,
    hutubs_subject: Option<String>,
    hutubs_dir: Option<PathBuf>,
    /// The subject and target awaiting the operator's explicit confirmation.
    hutubs_confirm: Option<(String, PathBuf)>,
    /// The existing destination awaiting the operator's explicit overwrite
    /// decision; nothing is downloaded while this is `Some`.
    hutubs_overwrite: Option<HutubsOverwriteRequest>,
    /// Typed feedback from the last HUTUBS download action.
    hutubs_note: Option<String>,
    /// One-line feedback from the last bake action.
    bake_note: Option<String>,
}

impl HpftUi {
    /// Build the panel with a real A/B backend but the silent mic-free hook.
    /// [`Default`] and this constructor keep headless construction and unit
    /// tests silent; the shipped app uses [`Self::with_daemon`].
    pub fn with_playback(playback: Box<dyn AuditionPlayback>) -> Self {
        Self {
            tuner: TunerWizard::with_playback(CanalTunerConfig::default(), playback)
                .expect("the default tuner config is valid"),
            ..Self::default()
        }
    }

    /// Build the shipped panel: both trial surfaces share one
    /// [`DaemonAudition`] (clones share the worker), so the canal tuner and the
    /// mic-free wizard never open two daemon sessions.
    pub fn with_daemon(audition: DaemonAudition) -> Self {
        Self {
            micfree: MicFreeWizard::with_daemon(audition.clone()),
            ..Self::with_playback(Box::new(audition))
        }
    }

    /// Mirror the daemon endpoint's sample rate into the mic-free synthesizer;
    /// called once per frame beside `DaemonAudition::set_endpoint`.
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        self.micfree.set_sample_rate(sample_rate);
    }

    /// Draw the tab. `settings` is the persistent home of the selectors, the
    /// target/canal keys and `hptf.last_bake`; the panels never keep a second
    /// copy of a persisted value.
    pub fn ui(&mut self, ui: &mut egui::Ui, settings: &mut Settings) {
        ui.heading("Headphone compensation");
        ui.label(
            "Measurement and personalization surface. The import and tuner sections are \
             views; the Regime-2 bake writes a corrected copy of the measured head beside it \
             and records its sidecar, nothing is applied to the render chain until \"Use as \
             profile head\" and the normal profile Save.",
        );
        // A config load replaces the persisted selectors; an in-tab edit writes
        // them back. First sync applies settings -> panel, the second picks up
        // this frame's edits.
        self.sync_processing(settings);
        ui.separator();
        self.preset.set_bake_from_sidecar(&settings.hptf_last_bake);
        // The persisted `hptf.target_curve` is the operator's usual copy of
        // the KB5000_7 baseline; adopt it until the ensemble field is edited.
        self.preset
            .ensemble
            .adopt_settings_target(settings.hptf_target_curve_path());
        // The picker's token is persisted independently as
        // `hptf.target_selection`; adopt a changed key, then write an in-tab
        // edit back below so a bundled `autoeq:*` choice survives a restart.
        self.preset
            .ensemble
            .adopt_settings_selection(&settings.hptf_target_selection);
        self.preset.ui(ui);
        // The panel's target field is the operator's diffuse-field choice;
        // persist an edit as `hptf.target_curve` so the bake and the
        // Easy-mode plan read the file the overlay draws.
        self.preset.ensemble.persist_target_curve(settings);
        self.preset.ensemble.persist_target_selection(settings);
        if let Some(gain) = self.tuner.ui(ui) {
            settings.hptf_canal_gain_db = Some(gain);
        }
        ui.separator();
        self.micfree.ui(ui, self.preset.ensemble.stats.as_ref());
        self.sync_processing(settings);
        ui.separator();
        self.measured_subject_section(ui, settings);
        let ctx = ui.ctx().clone();
        self.hutubs_overwrite_modal(&ctx);
        ui.separator();
        self.bake_section(ui, settings);
    }

    /// Propagate `hptf.processing` between the ensemble selectors and the
    /// settings, exactly once per change.
    fn sync_processing(&mut self, settings: &mut Settings) {
        let panel = self.preset.ensemble.processing();
        match self.last_processing {
            None => {
                self.preset
                    .ensemble
                    .set_processing(settings.hptf_processing);
                self.last_processing = Some(settings.hptf_processing);
            }
            Some(last) if panel != last => {
                // The operator edited a selector this frame.
                settings.hptf_processing = panel;
                self.last_processing = Some(panel);
            }
            Some(last) if settings.hptf_processing != last => {
                // A config load replaced the persisted selectors.
                self.preset
                    .ensemble
                    .set_processing(settings.hptf_processing);
                self.last_processing = Some(settings.hptf_processing);
            }
            Some(_) => {}
        }
    }

    /// Resolve the pending overwrite modal. `true` (Overwrite) hands back the
    /// download to start with `overwrite = true`; `false` (Cancel) drops the
    /// request and spawns nothing.
    fn decide_hutubs_overwrite(&mut self, overwrite: bool) -> Option<HutubsDownloadRequest> {
        let request = self.hutubs_overwrite.take()?;
        overwrite.then_some(HutubsDownloadRequest {
            subject: request.subject,
            dir: request.dir,
            overwrite: true,
        })
    }

    /// Start the HUTUBS SOFA worker. `overwrite` selects the net entry point
    /// that may replace the destination the operator confirmed; every other
    /// start keeps the non-destructive refusing path.
    fn start_hutubs_download(&mut self, request: HutubsDownloadRequest) {
        self.hutubs_subject = Some(request.subject.clone());
        self.hutubs_dir = Some(request.dir.clone());
        self.hutubs_note = None;
        let HutubsDownloadRequest {
            subject,
            dir,
            overwrite,
        } = request;
        self.hutubs_job.start(move || {
            if overwrite {
                net::download_hutubs_sofa_overwrite(&subject, &dir)
            } else {
                net::download_hutubs_sofa(&subject, &dir)
            }
            .map_err(|error| error.to_string())
        });
    }

    /// The explicit overwrite modal: the only path that may replace an
    /// existing measured SOFA. It names the exact file; Cancel leaves it
    /// untouched and spawns nothing.
    fn hutubs_overwrite_modal(&mut self, ctx: &egui::Context) {
        let Some(request) = self.hutubs_overwrite.clone() else {
            return;
        };
        let mut decision = None;
        // A true modal: the backdrop blocks the rest of the UI, so no second
        // download or a different subject can slip in while the decision is
        // pending.
        egui::Modal::new(egui::Id::new("abras-hutubs-overwrite")).show(ctx, |ui| {
            ui.heading("Overwrite measured SOFA?");
            ui.label(format!("`{}` already exists.", request.dest.display()));
            ui.label(format!(
                "Download {} from {} and replace the file and its `.source.json` \
                 sidecar? The existing files stay until the new SOFA parses and its \
                 ListenerShortName matches.",
                request.subject,
                net::hutubs_url(&request.subject)
            ));
            ui.horizontal(|ui| {
                if ui.button("Overwrite").clicked() {
                    decision = Some(true);
                }
                if ui.button("Cancel").clicked() {
                    decision = Some(false);
                }
            });
        });
        if let Some(overwrite) = decision
            && let Some(request) = self.decide_hutubs_overwrite(overwrite)
        {
            self.start_hutubs_download(request);
        }
    }

    /// The measured-subject section: match the selected head SOFA against the
    /// HUTUBS catalog, offer the measured-set download when the subject is not
    /// in `hptf.dataset_dir`, and keep the manual dataset/subject pair as an
    /// explicit fallback.
    fn measured_subject_section(&mut self, ui: &mut egui::Ui, settings: &mut Settings) {
        ui.heading("Measured HRTF personalization");
        ui.label(
            "The measured head SOFA selected on the 3D page is matched against the HUTUBS \
             catalog by its SOFA `ListenerShortName` and its `ppNN` file name. When the \
             subject is not in `hptf.dataset_dir`, the measured set can be downloaded \
             here; the bytes are parsed and the ListenerShortName checked before saving.",
        );
        // Apply a finished download before drawing, so the section resolves
        // and displays the saved subject in the same frame.
        if let Some(result) = self.hutubs_job.take_result() {
            match result {
                Ok(path) => {
                    if let Some(subject) = self.hutubs_subject.take() {
                        settings.hptf_chosen_subject = subject;
                        if let Some(dir) = self.hutubs_dir.take() {
                            settings.hptf_dataset_dir = dir;
                        }
                        self.measured = None;
                        self.hutubs_note = Some(format!("downloaded {}", path.display()));
                    }
                }
                Err(error) => {
                    self.hutubs_subject = None;
                    self.hutubs_dir = None;
                    self.hutubs_note = Some(format!("download refused: {error}"));
                }
            }
        }

        let head = settings.hptf_head_sofa().map(Path::to_path_buf);
        match &head {
            None => {
                ui.weak(
                    "No measured head SOFA is selected: choose one on the 3D page \
                     (Engine 3D, measured SOFA head) and this section matches it here.",
                );
            }
            Some(path) => {
                ui.label(format!("Head SOFA (`settings.sofa`): {}", path.display()));
                if self
                    .head_match
                    .as_ref()
                    .is_none_or(|(cached, _)| cached != path)
                {
                    self.head_match = Some((path.clone(), match_head_subject(path)));
                }
                let matched = self.head_match.as_ref().map(|(_, result)| result.clone());
                match matched {
                    Some(Err(error)) => {
                        ui.colored_label(ui.visuals().error_fg_color, error);
                    }
                    Some(Ok(subject)) => {
                        let source = if subject.from_listener {
                            "SOFA ListenerShortName"
                        } else {
                            "ppNN file name"
                        };
                        ui.label(format!(
                            "HUTUBS subject `{}` (from the {source})",
                            subject.id
                        ));
                        // A modal left over from another subject is stale.
                        if self
                            .hutubs_overwrite
                            .as_ref()
                            .is_some_and(|request| request.subject != subject.id)
                        {
                            self.hutubs_overwrite = None;
                        }
                        let dir = settings.hptf_dataset_dir.clone();
                        match local_hutubs_file(&dir, &subject.id) {
                            Some(file) if is_loader_name(&file) => {
                                ui.label(format!("Measured set: {}", file.display()));
                                if settings.hptf_chosen_subject.trim() != subject.id
                                    && ui
                                        .button(format!(
                                            "Set `hptf.chosen_subject` to {}",
                                            subject.id
                                        ))
                                        .clicked()
                                {
                                    settings.hptf_chosen_subject = subject.id.clone();
                                    self.measured = None;
                                }
                                if settings.hptf_chosen_subject.trim() == subject.id {
                                    self.loaded_subject(ui, settings, "hptf_measured_subject_head");
                                }
                            }
                            Some(file) => {
                                ui.label(format!("Measured set: {}", file.display()));
                                ui.colored_label(
                                    ui.visuals().warn_fg_color,
                                    "the loader accepts only the \
                                     `..._HRIRs_measured_uncompressed.sofa` spelling; the \
                                     published file is present but `HutubsSubset` ignores it",
                                );
                                let stem = net::hutubs_stem(&subject.id)
                                    .unwrap_or_else(|| subject.id.clone());
                                if ui
                                    .button(format!(
                                        "Copy to `{stem}_HRIRs_measured_uncompressed.sofa`"
                                    ))
                                    .clicked()
                                {
                                    match promote_hutubs_file(&file, &subject.id) {
                                        Ok(path) => {
                                            settings.hptf_chosen_subject = subject.id.clone();
                                            if !dir.as_os_str().is_empty() {
                                                settings.hptf_dataset_dir = dir.clone();
                                            }
                                            self.measured = None;
                                            self.hutubs_note =
                                                Some(format!("copied to {}", path.display()));
                                        }
                                        Err(error) => {
                                            self.hutubs_note =
                                                Some(format!("copy refused: {error}"));
                                        }
                                    }
                                }
                                if settings.hptf_chosen_subject.trim() == subject.id {
                                    self.loaded_subject(ui, settings, "hptf_measured_subject_head");
                                }
                            }
                            None => {
                                let dir_note = if dir.as_os_str().is_empty() {
                                    " (unset)".to_string()
                                } else {
                                    format!(" `{}`", dir.display())
                                };
                                ui.label(format!("Not found in `hptf.dataset_dir`{dir_note}."));
                                let target = if dir.as_os_str().is_empty() {
                                    net::default_hutubs_dir()
                                } else {
                                    dir.clone()
                                };
                                ui.label(format!("Download target: {}", target.display()));
                                if self.hutubs_job.is_running() {
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        ui.label("downloading the measured SOFA…");
                                    });
                                } else if self
                                    .hutubs_confirm
                                    .as_ref()
                                    .is_some_and(|(id, _)| id == &subject.id)
                                {
                                    let confirmed_target = self
                                        .hutubs_confirm
                                        .as_ref()
                                        .map(|(_, target)| target.clone())
                                        .unwrap_or_default();
                                    ui.label(format!(
                                        "Download `{}` from {} into `{}`?",
                                        subject.id,
                                        net::hutubs_url(&subject.id),
                                        confirmed_target.display()
                                    ));
                                    ui.horizontal(|ui| {
                                        if ui.button("Confirm download").clicked()
                                            && let Some((id, target)) = self.hutubs_confirm.take()
                                        {
                                            self.start_hutubs_download(HutubsDownloadRequest {
                                                subject: id,
                                                dir: target,
                                                overwrite: false,
                                            });
                                        }
                                        if ui.button("Cancel").clicked() {
                                            self.hutubs_confirm = None;
                                        }
                                    });
                                } else {
                                    if self.hutubs_confirm.is_some() {
                                        self.hutubs_confirm = None;
                                    }
                                    if ui
                                        .button(format!("Download {} measured SOFA", subject.id))
                                        .clicked()
                                    {
                                        match hutubs_download_intent(&subject.id, &target) {
                                            Ok(HutubsDownloadIntent::Fresh) => {
                                                self.hutubs_confirm =
                                                    Some((subject.id.clone(), target));
                                            }
                                            Ok(HutubsDownloadIntent::Overwrite(request)) => {
                                                // Nothing runs until the operator confirms
                                                // the overwrite modal.
                                                self.hutubs_confirm = None;
                                                self.hutubs_overwrite = Some(request);
                                            }
                                            Err(error) => {
                                                self.hutubs_note =
                                                    Some(format!("download refused: {error}"));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    None => {}
                }
            }
        }
        if let Some(note) = &self.hutubs_note {
            ui.colored_label(ui.visuals().warn_fg_color, note);
        }
        egui::CollapsingHeader::new("Manual dataset / subject")
            .default_open(false)
            .show(ui, |ui| self.manual_subject_controls(ui, settings));
    }

    /// Resolve and display the persisted dataset/subject pair through
    /// [`resolve_measured_subject`]; the result is cached with its key.
    fn loaded_subject(&mut self, ui: &mut egui::Ui, settings: &Settings, grid_id: &str) {
        let key = (
            settings.hptf_dataset_dir.clone(),
            settings.hptf_chosen_subject.clone(),
        );
        if self
            .measured
            .as_ref()
            .is_none_or(|(cached, _)| cached != &key)
        {
            self.measured = Some((key, resolve_measured_subject(settings)));
        }
        match &self.measured {
            Some((_, Ok(pick))) => {
                egui::Grid::new(grid_id)
                    .striped(true)
                    .num_columns(2)
                    .show(ui, |ui| {
                        let taps = pick
                            .subject
                            .left_hrirs
                            .first()
                            .map_or(0, std::vec::Vec::len);
                        for (name, value) in [
                            ("subject", pick.subject.id.clone()),
                            ("file", pick.path.display().to_string()),
                            ("directions", pick.subject.positions.len().to_string()),
                            ("taps per ear", taps.to_string()),
                            ("sample rate", format!("{} Hz", pick.subject.sample_rate)),
                        ] {
                            ui.strong(name);
                            ui.monospace(value);
                            ui.end_row();
                        }
                    });
            }
            Some((_, Err(error))) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            None => {}
        }
    }

    /// The manual fallback: the persisted `hptf.dataset_dir` /
    /// `hptf.chosen_subject` pair for a subset that is not the selected head.
    fn manual_subject_controls(&mut self, ui: &mut egui::Ui, settings: &mut Settings) {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label("Dataset (`hptf.dataset_dir`):");
            let mut text = settings.hptf_dataset_dir.display().to_string();
            if ui.text_edit_singleline(&mut text).changed() {
                settings.hptf_dataset_dir = PathBuf::from(text);
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Subject (`hptf.chosen_subject`):");
            changed |= ui
                .text_edit_singleline(&mut settings.hptf_chosen_subject)
                .changed();
            // Re-read the files after the operator fixes the dataset on disk.
            changed |= ui.button("Reload").clicked();
        });
        if changed {
            self.measured = None;
        }
        if settings.hptf_dataset_dir.as_os_str().is_empty()
            && settings.hptf_chosen_subject.trim().is_empty()
        {
            ui.weak(
                "Choose the HUTUBS measured subset directory and a subject id; the section \
                 loads nothing until both keys are set.",
            );
            return;
        }
        self.loaded_subject(ui, settings, "hptf_measured_subject");
    }

    /// The Regime-2 bake section: paths, the action, and the read-only
    /// provenance row from `hptf.last_bake`.
    fn bake_section(&mut self, ui: &mut egui::Ui, settings: &mut Settings) {
        ui.heading("Regime-2 bake");
        ui.label(
            "Bake the diffuse-field correction into `<stem>.hptf.sofa` beside the measured \
             head, using the target selected in the Measurement ensemble section above. The \
             core folds the preamp into the written set exactly once and applies \
             `hptf.canal_gain_db` on the correction grid; this panel never scales the output.",
        );
        let head = settings.hptf_head_sofa().map_or_else(
            || "(not set: choose a measured head SOFA on the 3D page)".to_string(),
            |p| p.display().to_string(),
        );
        ui.label(format!("Head (`head.sofa.path`): {head}"));
        let selection = self.preset.ensemble.target_selection.clone();
        let embedded = !selection.eq_ignore_ascii_case(eq_target_plot::RECIPE);
        if embedded {
            ui.label(format!(
                "Target (embedded recipe `{selection}`): {} — baked by key; \
                 `hptf.target_curve` is not read",
                eq_target_plot::selection_label(&selection)
            ));
        } else {
            let target = settings.hptf_target_curve_path().map_or_else(
                || "(not set: the bake refuses; no curve is fabricated)".to_string(),
                |p| p.display().to_string(),
            );
            ui.label(format!("Target (`hptf.target_curve`): {target}"));
        }
        let canal = settings.hptf_canal_gain_db.unwrap_or(0.0);
        ui.label(format!(
            "Canal gain (`hptf.canal_gain_db`): {canal:+.2} dB{}",
            if settings.hptf_canal_gain_db.is_some() {
                ""
            } else {
                " (null: no peaking stage, bit-identical)"
            }
        ));
        ui.horizontal(|ui| {
            ui.label("Target policy (`hptf.target_policy`):");
            egui::ComboBox::from_id_salt("hptf_target_policy")
                .selected_text(settings.hptf_target_policy.label())
                .show_ui(ui, |ui| {
                    for candidate in HptfTargetPolicyCfg::ALL {
                        ui.selectable_value(
                            &mut settings.hptf_target_policy,
                            candidate,
                            candidate.label(),
                        );
                    }
                });
        });
        if settings.hptf_target_policy == HptfTargetPolicyCfg::Iso226 {
            ui.horizontal(|ui| {
                ui.label("Playback (`hptf.iso226_playback_phon`):");
                ui.add(
                    egui::DragValue::new(&mut settings.hptf_iso226_playback_phon)
                        .range(20.0..=90.0)
                        .speed(0.25)
                        .suffix(" phon"),
                );
                ui.label("Reference (`hptf.iso226_reference_phon`):");
                ui.add(
                    egui::DragValue::new(&mut settings.hptf_iso226_reference_phon)
                        .range(20.0..=90.0)
                        .speed(0.25)
                        .suffix(" phon"),
                );
            });
            ui.weak(
                "ISO 226 level compensation on the flat diffuse-field basis; the \
                 reference is the mastering loudness level.",
            );
        }

        // H12: the capture reference of the measured set. `off` keeps the bake
        // bit-identical; `blocked`/`in-ear` convert to the eardrum reference
        // before the fit, so a probe or blocked-entrance measurement bakes the
        // same correction a free-field set would.
        ui.separator();
        ui.label("Stand → ear (`hptf.stand_to_ear`): the capture reference of the measured set");
        let mode_label = |mode: CaptureMode| match mode {
            CaptureMode::Off => "off",
            CaptureMode::BlockedCanal => "blocked canal",
            CaptureMode::InEar => "in-ear probe",
        };
        ui.horizontal(|ui| {
            ui.label("Capture:");
            egui::ComboBox::from_id_salt("hptf_stand_to_ear_mode")
                .selected_text(mode_label(settings.hptf_stand_to_ear.mode))
                .show_ui(ui, |ui| {
                    for candidate in CaptureMode::ALL {
                        ui.selectable_value(
                            &mut settings.hptf_stand_to_ear.mode,
                            candidate,
                            mode_label(candidate),
                        );
                    }
                });
        });
        if settings.hptf_stand_to_ear.mode != CaptureMode::Off {
            ui.horizontal(|ui| {
                ui.label("Canal (`canal_mm`):");
                ui.add(
                    egui::DragValue::new(&mut settings.hptf_stand_to_ear.canal_mm)
                        .range(
                            abras_core::stand_to_ear::CANAL_MIN_MM
                                ..=abras_core::stand_to_ear::CANAL_MAX_MM,
                        )
                        .speed(0.1)
                        .suffix(" mm"),
                );
                if settings.hptf_stand_to_ear.mode == CaptureMode::InEar {
                    ui.label("Probe (`probe_depth_mm`):");
                    ui.add(
                        egui::DragValue::new(&mut settings.hptf_stand_to_ear.probe_depth_mm)
                            .range(0.0..=abras_core::stand_to_ear::MAX_PROBE_DEPTH_MM)
                            .speed(0.1)
                            .suffix(" mm"),
                    );
                }
            });
            ui.horizontal(|ui| {
                ui.label("Source (`source`):");
                egui::ComboBox::from_id_salt("hptf_stand_to_ear_source")
                    .selected_text(settings.hptf_stand_to_ear.source.as_str())
                    .show_ui(ui, |ui| {
                        for candidate in HptfStandToEarSource::ALL {
                            ui.selectable_value(
                                &mut settings.hptf_stand_to_ear.source,
                                candidate,
                                candidate.as_str(),
                            );
                        }
                    });
            });
            match settings.hptf_stand_to_ear.cfg() {
                Ok(_) => {
                    ui.weak(
                        "The bake converts the set to the eardrum reference (Webster canal × \
                         Møller pressure division) before the Regime-2 fit.",
                    );
                }
                Err(error) => {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            }
        }

        let running = BakeSlot::is_running(&self.bake);
        let ready = settings.hptf_head_sofa().is_some_and(|p| p.is_file())
            && (embedded
                || settings
                    .hptf_target_curve_path()
                    .is_some_and(|p| p.is_file()));
        if ready && !running && ui.button("Bake correction…").clicked() {
            // Resolve typed on the UI thread first, so a refusal is immediate.
            match resolve_hptf_bake_inputs_for(settings, &selection) {
                Ok(_) => {
                    let plan = self.preset.ensemble.processing_plan();
                    let snapshot = settings.clone();
                    let selection = selection.clone();
                    self.bake_note = None;
                    BakeSlot::start(&self.bake, move || {
                        bake_hptf_for(&snapshot, &plan, &selection)
                    });
                }
                Err(error) => self.bake_note = Some(error),
            }
        } else if !ready {
            ui.weak(
                "The bake needs a measured head SOFA; the KB5000_7 recipe also needs an \
                 operator-supplied target curve.",
            );
        }
        if running {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("baking on a worker thread…");
            });
        }
        if let Some(result) = BakeSlot::take_result(&self.bake) {
            match result {
                Ok(outcome) => {
                    settings.hptf_last_bake = outcome.sidecar.clone();
                    self.provenance = Some((
                        outcome.sidecar.clone(),
                        read_bake_provenance(&outcome.sidecar),
                    ));
                    self.bake_note = Some(format!(
                        "baked {} ({} directions; preamp {:+.2} dB folded in; sidecar {})",
                        outcome.sofa.display(),
                        outcome.directions,
                        outcome.report.preamp_db,
                        outcome.sidecar.display()
                    ));
                }
                Err(error) => self.bake_note = Some(error),
            }
        }
        if let Some(note) = &self.bake_note {
            ui.colored_label(ui.visuals().warn_fg_color, note);
        }

        // The provenance row reads only the persisted key.
        let Some(path) = (!settings.hptf_last_bake.as_os_str().is_empty())
            .then(|| settings.hptf_last_bake.clone())
        else {
            return;
        };
        let stale = self
            .provenance
            .as_ref()
            .is_none_or(|(cached, _)| cached != &path);
        if stale {
            self.provenance = Some((path.clone(), read_bake_provenance(&path)));
        }
        match &self.provenance {
            Some((_, Ok(row))) => {
                ui.label(format!("Last bake (`hptf.last_bake`: {})", path.display()));
                egui::Grid::new("hptf_bake_provenance")
                    .striped(true)
                    .num_columns(2)
                    .show(ui, |ui| {
                        for (name, value) in [
                            ("mode", row.dtf_mode.clone()),
                            ("FEC prior", row.fec_prior.clone()),
                            ("regularize", row.regularize.clone()),
                            (
                                "target",
                                row.target_preset.as_ref().map_or_else(
                                    || "operator file (`hptf.target_curve`)".to_string(),
                                    |key| format!("embedded preset `{key}`"),
                                ),
                            ),
                            ("target sha256", row.target_sha256.clone()),
                            (
                                "preamp",
                                format!("{:+.2} dB (folded into the SOFA)", row.preamp_db),
                            ),
                            ("output sha256", row.output_sha256.clone()),
                        ] {
                            ui.strong(name);
                            ui.monospace(value);
                            ui.end_row();
                        }
                    });
                if ui.button("Use as profile head").clicked() {
                    let output = row.output_path.clone();
                    settings.sofa = output.clone();
                    settings.use_sofa = true;
                    self.bake_note = Some(if settings.engine.uses_personalization() {
                        format!(
                            "profile head set to {}; save the profile with the normal Save to \
                             persist it",
                            output.display()
                        )
                    } else {
                        format!(
                            "profile head set to {}; the measured head applies in the 3D engine, \
                             switch Engine to 3D before saving the profile",
                            output.display()
                        )
                    });
                }
            }
            Some((_, Err(error))) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("`hptf.last_bake` cannot render a provenance row: {error}"),
                );
            }
            None => {}
        }
    }
}

fn hz_label(freq_hz: f64) -> String {
    if freq_hz >= 1_000.0 {
        format!("{:.0}k", freq_hz / 1_000.0)
    } else {
        format!("{freq_hz:.0}")
    }
}

/// Draw the magnitude response, the 2–14 kHz canal band, and a log frequency
/// axis. When `target` is supplied, its target trace (dashed) and applied
/// correction (thin solid) share the same axis and dB bounds; the legend
/// entries come from the overlay, so the as-head view names its anchor and the
/// `dB re measured` units. Returns the plot rectangle so the applied-IR
/// preview can share its axis.
fn draw_curve(
    ui: &mut egui::Ui,
    curve: &PlotCurve,
    target: Option<&eq_target_plot::TargetPlot>,
) -> egui::Rect {
    let width = ui.available_width().max(320.0);
    let (rect, _response) = ui.allocate_exact_size(egui::vec2(width, 190.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let visuals = ui.visuals();
    painter.rect_filled(rect, 4.0, visuals.extreme_bg_color);

    let plot = rect.shrink2(egui::vec2(38.0, 16.0));
    let grid = egui::Stroke::new(1.0_f32, visuals.widgets.noninteractive.bg_stroke.color);

    let band_left = plot.left() + freq_to_x_norm(DEFAULT_CANAL_BAND_HZ.0) as f32 * plot.width();
    let band_right = plot.left() + freq_to_x_norm(DEFAULT_CANAL_BAND_HZ.1) as f32 * plot.width();
    painter.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(band_left, plot.top()),
            egui::pos2(band_right, plot.bottom()),
        ),
        0.0,
        egui::Color32::from_rgba_unmultiplied(90, 160, 255, 26),
    );

    for &freq in &[
        20.0, 50.0, 100.0, 200.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0, 20_000.0,
    ] {
        let x = plot.left() + freq_to_x_norm(freq) as f32 * plot.width();
        painter.line_segment(
            [egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
            grid,
        );
        painter.text(
            egui::pos2(x, plot.bottom() + 2.0),
            egui::Align2::CENTER_TOP,
            hz_label(freq),
            egui::FontId::proportional(9.0),
            visuals.text_color(),
        );
    }

    const DB_STEPS: usize = 5;
    for step in 0..=DB_STEPS {
        let t = step as f64 / DB_STEPS as f64;
        let db = curve.db_max - t * (curve.db_max - curve.db_min);
        let y = plot.top() + t as f32 * plot.height();
        painter.line_segment(
            [egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
            grid,
        );
        painter.text(
            egui::pos2(plot.left() - 3.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{db:+.0}"),
            egui::FontId::proportional(9.0),
            visuals.text_color(),
        );
    }

    painter.text(
        egui::pos2(plot.left() - 3.0, plot.top() - 4.0),
        egui::Align2::RIGHT_BOTTOM,
        "dB",
        egui::FontId::proportional(9.0),
        visuals.text_color(),
    );
    painter.text(
        egui::pos2(0.5 * (band_left + band_right), plot.top() + 2.0),
        egui::Align2::CENTER_TOP,
        "canal band 2–14 kHz",
        egui::FontId::proportional(9.0),
        visuals.text_color(),
    );

    let project = |freq: f64, db: f64| {
        egui::pos2(
            plot.left() + freq_to_x_norm(freq) as f32 * plot.width(),
            plot.top() + db_to_y_norm(db, curve.db_min, curve.db_max) as f32 * plot.height(),
        )
    };
    let target_color = egui::Color32::from_rgb(120, 200, 130);
    let applied_color = egui::Color32::from_rgb(240, 180, 90);

    if let Some(target) = target {
        let target_points: Vec<egui::Pos2> = target
            .freqs_hz
            .iter()
            .zip(target.target_db.iter())
            .map(|(&freq, &db)| project(freq, db))
            .collect();
        painter.extend(egui::Shape::dashed_line(
            &target_points,
            egui::Stroke::new(1.3_f32, target_color),
            5.0,
            3.0,
        ));
    }

    let points: Vec<egui::Pos2> = curve
        .freqs_hz
        .iter()
        .zip(curve.magnitude_db.iter())
        .map(|(&freq, &db)| project(freq, db))
        .collect();
    painter.add(egui::Shape::line(
        points,
        egui::Stroke::new(1.6_f32, visuals.selection.bg_fill),
    ));

    if let Some(target) = target {
        let applied_points: Vec<egui::Pos2> = target
            .freqs_hz
            .iter()
            .zip(target.applied_db.iter())
            .map(|(&freq, &db)| project(freq, db))
            .collect();
        painter.add(egui::Shape::line(
            applied_points,
            egui::Stroke::new(1.2_f32, applied_color),
        ));
        let legend = |y: f32, color: egui::Color32, text: &str| {
            painter.line_segment(
                [
                    egui::pos2(plot.left() + 6.0, y),
                    egui::pos2(plot.left() + 20.0, y),
                ],
                egui::Stroke::new(1.6_f32, color),
            );
            painter.text(
                egui::pos2(plot.left() + 24.0, y),
                egui::Align2::LEFT_CENTER,
                text,
                egui::FontId::proportional(9.0),
                visuals.text_color(),
            );
        };
        legend(
            plot.top() + 12.0,
            visuals.selection.bg_fill,
            "measured ensemble (dB)",
        );
        // The target and applied labels come from the overlay: the as-head
        // view names its 1 kHz anchor and `dB re measured`, the published view
        // names the recipe.

        legend(
            plot.top() + 24.0,
            target_color,
            target.target_label.as_str(),
        );
        legend(
            plot.top() + 36.0,
            applied_color,
            target.applied_label.as_str(),
        );
    }
    plot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audition::AuditionRefusal;
    use std::sync::{Arc, Mutex};

    /// Shared handle for the test playback hook to observe what was presented.
    type PlaybackLog = Arc<Mutex<Vec<AuditionPair>>>;

    const BAD_TYPE: &str = "Preamp: 0 dB\nFilter 1: ON LS Fc 100 Hz Gain 3 dB Q 0.7\n";

    struct SimulatedListener {
        preferred_db: f64,
        deadband_db: f64,
    }

    impl SimulatedListener {
        fn choice(&self, trial: Trial) -> TunerChoice {
            let delta = trial.gain_db - self.preferred_db;
            if delta > self.deadband_db {
                TunerChoice::ALouder
            } else if delta < -self.deadband_db {
                TunerChoice::BLouder
            } else {
                TunerChoice::Equal
            }
        }
    }

    struct RecordingPlayback(PlaybackLog);

    impl AuditionPlayback for RecordingPlayback {
        fn present(&self, pair: AuditionPair) -> Result<(), AuditionRefusal> {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(pair);
            Ok(())
        }
    }

    /// Shared handle for the mic-free playback hook.
    type MicFreeLog = Arc<Mutex<Vec<MicFreePresentation>>>;

    struct RecordingMicFreePlayback(MicFreeLog);

    impl MicFreePlayback for RecordingMicFreePlayback {
        fn present(&mut self, presentation: MicFreePresentation) -> Result<(), String> {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(presentation);
            Ok(())
        }
    }

    /// Shared handle for the daemon-path program recorder.
    type ProgramLog = Arc<Mutex<Vec<PcmProgram>>>;

    /// Records every program the daemon seam would stream, and can refuse the
    /// enqueue or leave a worker-side error for the next frame.
    #[derive(Clone, Default)]
    struct RecordingProgramSink {
        programs: ProgramLog,
        refusal: Arc<Mutex<Option<AuditionRefusal>>>,
        worker_error: Arc<Mutex<Option<String>>>,
    }

    impl MicFreeProgramSink for RecordingProgramSink {
        fn present_program(&self, program: PcmProgram) -> Result<(), AuditionRefusal> {
            self.programs
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(program);
            self.refusal
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
                .map_or(Ok(()), Err)
        }

        fn take_error(&self) -> Option<String> {
            self.worker_error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
        }
    }

    const MICFREE_TEST_RATE: u32 = 48_000;

    fn micfree_segment_frames() -> usize {
        micfree_frames(crate::audition::SEGMENT_SECONDS, MICFREE_TEST_RATE)
    }

    fn micfree_gap_frames() -> usize {
        micfree_frames(crate::audition::GAP_SECONDS, MICFREE_TEST_RATE)
    }

    /// RMS over one stereo segment, both channels.
    fn segment_rms(program: &PcmProgram, start_frame: usize, frames: usize) -> f64 {
        let mut power = 0.0;
        for frame in start_frame..start_frame + frames {
            for channel in 0..2 {
                let sample = f64::from(program.samples[2 * frame + channel]);
                power += sample * sample;
            }
        }
        (power / (frames * 2) as f64).sqrt()
    }

    /// RMS over one channel of a program, from `start_frame`.
    fn channel_rms(program: &PcmProgram, start_frame: usize, frames: usize, channel: usize) -> f64 {
        let mut power = 0.0;
        for frame in start_frame..start_frame + frames {
            let sample = f64::from(program.samples[2 * frame + channel]);
            power += sample * sample;
        }
        (power / frames as f64).sqrt()
    }

    /// Upward zero-crossing rate over a segment, in Hz (a sine's frequency).
    fn segment_freq(program: &PcmProgram, start_frame: usize, frames: usize) -> f64 {
        let mut previous = program.samples[2 * start_frame];
        let mut crossings = 0;
        for frame in start_frame + 1..start_frame + frames {
            let sample = program.samples[2 * frame];
            if previous <= 0.0 && sample > 0.0 {
                crossings += 1;
            }
            previous = sample;
        }
        crossings as f64 * f64::from(program.sample_rate) / frames as f64
    }

    fn recorded_programs(sink: &RecordingProgramSink) -> Vec<PcmProgram> {
        sink.programs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    #[test]
    fn preset_parse_failure_names_the_line_and_the_reason() {
        let mut panel = PresetPanel::default();
        assert!(!panel.load_text(BAD_TYPE, "unit-test"));
        let message = panel
            .error
            .clone()
            .expect("a rejected load must keep its typed error");
        assert!(message.contains("line 2"), "{message}");
        assert!(message.contains("unsupported filter type"), "{message}");
        assert!(message.contains("LS"), "{message}");
        assert!(panel.profile.is_none(), "a failed load keeps no profile");
        assert!(panel.curve.is_none(), "a failed load keeps no curve");
        assert!(panel.status_line().starts_with("Load failed:"));
    }

    #[test]
    fn preset_missing_preamp_is_reported_without_a_line_number() {
        let mut panel = PresetPanel::default();
        assert!(!panel.load_text("Filter 1: ON PK Fc 1000 Hz Gain 3 dB Q 0.7\n", "unit-test"));
        let message = panel.error.clone().expect("error");
        assert!(
            message.contains("missing mandatory `Preamp:` line"),
            "{message}"
        );
        assert!(!message.contains("line 0"), "{message}");
    }

    #[test]
    fn the_demo_profile_loads_and_lists_every_filter() {
        let mut panel = PresetPanel::default();
        assert!(panel.load_demo());
        let profile = panel.profile.as_ref().expect("demo profile");
        assert_eq!(profile.preamp_db, -6.3);
        assert_eq!(profile.filters.len(), 10);

        let rows = filter_rows(profile);
        assert_eq!(rows.len(), 10);
        assert_eq!(
            rows[0],
            FilterRow {
                index: 1,
                state: "ON",
                kind: "LSC",
                freq: "105 Hz".to_string(),
                gain: "+6.5 dB".to_string(),
                q: "0.70".to_string(),
            }
        );
        assert!(rows.iter().any(|row| row.kind == "HSC"));
        let status = panel.status_line();
        assert!(status.contains("10 filters"), "{status}");
        assert!(status.contains("-6.3 dB"), "{status}");
    }

    #[test]
    fn the_plot_covers_the_audio_band_and_the_canal_band() {
        let mut panel = PresetPanel::default();
        assert!(panel.load_demo());
        let curve = panel.curve.as_ref().expect("demo curve");

        assert_eq!(curve.freqs_hz.len(), PLOT_POINTS);
        assert!((curve.freqs_hz[0] - PLOT_F_MIN_HZ).abs() < 1e-9);
        assert!((curve.freqs_hz[PLOT_POINTS - 1] - PLOT_F_MAX_HZ).abs() < 1e-6);
        assert!(
            curve.freqs_hz.windows(2).all(|pair| pair[1] > pair[0]),
            "the log grid must be strictly increasing"
        );

        let data_min = curve
            .magnitude_db
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let data_max = curve
            .magnitude_db
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(curve.db_min <= data_min, "the axis clips the bottom");
        assert!(curve.db_max >= data_max, "the axis clips the top");
        assert!(
            curve.db_max - curve.db_min >= 12.0,
            "a flat profile still needs a readable window"
        );
        assert!(curve.db_min.is_finite() && curve.db_max.is_finite());
        assert!(curve.db_min >= -60.0 && curve.db_max <= 30.0);

        assert_eq!(DEFAULT_CANAL_BAND_HZ, (2_000.0, 14_000.0));
        let left = freq_to_x_norm(DEFAULT_CANAL_BAND_HZ.0);
        let right = freq_to_x_norm(DEFAULT_CANAL_BAND_HZ.1);
        assert!(left > 0.0 && right < 1.0 && left < right);
        assert!((freq_to_x_norm(PLOT_F_MIN_HZ) - 0.0).abs() < 1e-12);
        assert!((freq_to_x_norm(PLOT_F_MAX_HZ) - 1.0).abs() < 1e-12);
        assert!((db_to_y_norm(curve.db_max, curve.db_min, curve.db_max) - 0.0).abs() < 1e-12);
        assert!((db_to_y_norm(curve.db_min, curve.db_min, curve.db_max) - 1.0).abs() < 1e-12);
    }

    /// The documented axis contract is a window of at least 12 dB; a profile
    /// whose response barely moves must not collapse the plot to a few dB.
    #[test]
    fn a_flat_profile_still_gets_a_readable_window() {
        for (min, max) in [(0.0, 0.0), (-0.1, 0.1), (-3.0, 5.0), (0.0, 8.0)] {
            let (lo, hi) = db_bounds(min, max);
            assert!(
                lo <= min,
                "the axis clips the bottom of [{min}, {max}]: {lo}"
            );
            assert!(hi >= max, "the axis clips the top of [{min}, {max}]: {hi}");
            assert!(
                hi - lo >= 12.0,
                "[{min}, {max}] got a {} dB window",
                hi - lo
            );
        }
        // A wide-range profile keeps its padding and is not shrunk by the floor.
        let (lo, hi) = db_bounds(-20.0, 3.0);
        assert!(lo < -20.0 && hi > 3.0);
        assert!(hi - lo > 12.0);
    }

    #[test]
    fn the_canal_band_sits_where_the_ear_needs_it() {
        // 2 kHz is exactly two thirds of the way along a 20 Hz..20 kHz log axis
        // (ln 100 / ln 1000); 14 kHz is near the right edge.
        let two_k = freq_to_x_norm(2_000.0);
        let fourteen_k = freq_to_x_norm(14_000.0);
        assert!((two_k - 2.0 / 3.0).abs() < 1e-9, "2 kHz at {two_k}");
        assert!((0.94..0.96).contains(&fourteen_k), "14 kHz at {fourteen_k}");
    }

    #[test]
    fn judgment_buttons_map_to_the_documented_semantics() {
        assert_eq!(judgment_for(TunerChoice::ALouder), Judgment::FirstLouder);
        assert_eq!(judgment_for(TunerChoice::BLouder), Judgment::SecondLouder);
        assert_eq!(judgment_for(TunerChoice::Equal), Judgment::Equal);
    }

    #[test]
    fn the_wizard_reaches_the_simulated_listeners_estimate() {
        let listener = SimulatedListener {
            preferred_db: 5.3,
            deadband_db: 0.3,
        };
        let mut wizard = TunerWizard::default();
        let mut rounds = 0;
        loop {
            match wizard.state() {
                TunerState::Idle => {
                    wizard.begin_trial().expect("idle tuner can start");
                }
                TunerState::Awaiting(trial) => {
                    wizard
                        .submit_choice(listener.choice(trial))
                        .expect("awaiting tuner accepts a judgment");
                }
                TunerState::Converged { .. } | TunerState::Exhausted { .. } => break,
            }
            rounds += 1;
            assert!(rounds < 64, "the wizard must terminate");
        }
        let result = wizard.result_db().expect("a finished tuner has a result");
        assert!(
            (result - listener.preferred_db).abs() <= 0.15,
            "wizard returned {result} dB for a {} dB preference",
            listener.preferred_db
        );
        assert!(
            matches!(wizard.state(), TunerState::Converged { .. }),
            "state is {:?}",
            wizard.state()
        );
        let summary = wizard.summary();
        assert!(summary.contains("Converged"), "{summary}");
        assert!(summary.contains("+5.25 dB"), "{summary}");
    }

    #[test]
    fn the_wizard_shows_the_trial_and_remaining_count() {
        let config = CanalTunerConfig {
            max_trials: 6,
            ..CanalTunerConfig::default()
        };
        let mut wizard = TunerWizard::new(config).expect("valid config");
        assert_eq!(wizard.remaining_trials(), 6);
        let trial = wizard.begin_trial().expect("start");
        assert_eq!(trial.index, 1);
        assert_eq!(trial.gain_db, 0.0);
        assert_eq!(wizard.remaining_trials(), 6);

        // A is louder: the preferred gain is at or below 0, so the next trial is -6 dB.
        wizard
            .submit_choice(TunerChoice::ALouder)
            .expect("judgment");
        assert_eq!(wizard.remaining_trials(), 5);
        let next = wizard.pending_trial().expect("auto-advanced trial");
        assert_eq!(next.index, 2);
        assert_eq!(next.gain_db, -6.0);
        let summary = wizard.summary();
        assert!(summary.contains("Trial 2"), "{summary}");
        assert!(summary.contains("5 of 6 trials remaining"), "{summary}");
    }

    #[test]
    fn the_wizard_is_bounded_by_max_trials() {
        let config = CanalTunerConfig {
            max_trials: 5,
            ..CanalTunerConfig::default()
        };
        let mut wizard = TunerWizard::new(config).expect("valid config");
        let mut rounds = 0;
        loop {
            match wizard.state() {
                TunerState::Idle => {
                    wizard.begin_trial().expect("start");
                }
                TunerState::Awaiting(_) => {
                    wizard
                        .submit_choice(TunerChoice::ALouder)
                        .expect("judgment");
                }
                TunerState::Converged { .. } => panic!("a contradictory listener cannot converge"),
                TunerState::Exhausted { best_db, trials } => {
                    assert_eq!(trials, 5);
                    assert!(best_db.abs() <= 12.0);
                    break;
                }
            }
            rounds += 1;
            assert!(rounds <= 6, "max_trials was not enforced");
        }
        let summary = wizard.summary();
        assert!(summary.contains("Stopped after 5 trials"), "{summary}");
        assert_eq!(wizard.remaining_trials(), 0);
    }

    #[test]
    fn the_playback_hook_sees_each_new_trial_once() {
        let log: PlaybackLog = Arc::new(Mutex::new(Vec::new()));
        let mut wizard = TunerWizard::with_playback(
            CanalTunerConfig::default(),
            Box::new(RecordingPlayback(log.clone())),
        )
        .expect("valid config");

        wizard.begin_trial().expect("first trial");
        wizard.begin_trial().expect("same trial again");
        let first = log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(
            first,
            vec![AuditionPair::CanalPeak { gain_db: 0.0 }],
            "a repeated begin_trial must not re-present the same pair"
        );

        wizard
            .submit_choice(TunerChoice::ALouder)
            .expect("judgment");
        let all = log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(all.len(), 2, "second trial must present once more");
        assert_eq!(all[1], AuditionPair::CanalPeak { gain_db: -6.0 });
    }

    #[test]
    fn restart_returns_the_wizard_to_idle() {
        let listener = SimulatedListener {
            preferred_db: 5.3,
            deadband_db: 0.3,
        };
        let mut wizard = TunerWizard::default();
        let mut rounds = 0;
        loop {
            match wizard.state() {
                TunerState::Idle => {
                    wizard.begin_trial().expect("start");
                }
                TunerState::Awaiting(trial) => {
                    wizard
                        .submit_choice(listener.choice(trial))
                        .expect("judgment");
                }
                _ => break,
            }
            rounds += 1;
            assert!(rounds < 64, "the wizard must terminate");
        }
        assert!(wizard.result_db().is_some());
        wizard.restart().expect("restart");
        assert!(matches!(wizard.state(), TunerState::Idle));
        assert_eq!(wizard.remaining_trials(), wizard.config().max_trials);
        assert!(wizard.result_db().is_none());
    }

    #[test]
    fn an_invalid_tuner_config_is_refused() {
        let bad = CanalTunerConfig {
            tolerance_db: 0.0,
            ..CanalTunerConfig::default()
        };
        assert!(matches!(
            TunerWizard::new(bad),
            Err(TunerError::InvalidConfig(_))
        ));
    }

    // ---- mic-free tuner (Wave I-3) -------------------------------------------

    #[test]
    fn micfree_wizard_bald_flow_converges_through_the_panel() {
        // Deviations of the nine bands from the reference band, dB.
        let truth = [0.0, 3.0, 6.0, 4.0, 4.0, 5.0, 4.0, 4.0, 0.0];
        let log: MicFreeLog = Arc::new(Mutex::new(Vec::new()));
        let mut wizard =
            MicFreeWizard::new().with_playback(Box::new(RecordingMicFreePlayback(log.clone())));
        wizard.start_bald_eq().expect("start");

        let predict = |trial: BaldEqTrial| {
            let x = 1.8 * (trial.gain_db + truth[trial.band]);
            let threshold = 1.8 * 0.5;
            if x > threshold {
                EqJudgment::BandLouder
            } else if x < -threshold {
                EqJudgment::ReferenceLouder
            } else {
                EqJudgment::Equal
            }
        };
        let mut rounds = 0;
        while !wizard.bald_finished() {
            let trial = wizard.bald_trial().expect("a running session has a trial");
            wizard.submit_bald(predict(trial)).expect("judgment");
            rounds += 1;
            assert!(rounds <= 48, "the calibration must respect max_trials");
        }
        let targets = wizard.bald_targets().expect("targets");
        for (band, &target) in targets.iter().enumerate() {
            assert!(
                (target + truth[band]).abs() <= 0.75,
                "band {band}: target {target} dB for a {} dB deviation",
                truth[band]
            );
        }
        let presented = log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len();
        assert_eq!(
            presented, rounds,
            "each mic-free trial must be presented exactly once"
        );
    }

    #[test]
    fn micfree_wizard_center_lock_flow_recovers_the_trims() {
        let truth = [0.6, -1.2, 1.8, 2.4, -2.1, 3.2, -1.4, 0.9];
        let mut wizard = MicFreeWizard::new();
        wizard.start_center_lock().expect("start");
        let mut rounds = 0;
        while !wizard.lock_finished() {
            let trial = wizard.lock_trial().expect("a running sweep has a trial");
            let delta = trial.right_trim_db - truth[trial.band];
            let judgment = if delta < -0.1 {
                LockJudgment::LeftLouder
            } else if delta > 0.1 {
                LockJudgment::RightLouder
            } else {
                LockJudgment::Centered
            };
            wizard.submit_lock(judgment).expect("judgment");
            rounds += 1;
            assert!(rounds <= 8 * 10, "the sweep must respect its budget");
        }
        let trims = wizard.lock_trims().expect("trims");
        for (band, &trim) in trims.iter().enumerate() {
            assert!(
                (trim - truth[band]).abs() <= 0.25,
                "band {band}: trim {trim} dB for a {} dB truth",
                truth[band]
            );
        }
    }

    #[test]
    fn micfree_wizard_seating_flow_inverts_five_csv_curves() {
        let mut wizard = MicFreeWizard::new();
        wizard.start_seatings().expect("start");
        for (index, level) in [3.0, 1.0, 2.0, 0.0, 4.0].into_iter().enumerate() {
            let csv = format!("frequency,dB\n20,{level}\n20000,{level}\n");
            let recorded = wizard
                .add_seating_text(&format!("seating {}", index + 1), &csv)
                .expect("a valid seating CSV");
            assert_eq!(recorded, index + 1);
        }
        assert!(wizard.seating_wizard().is_complete());
        let inversion = wizard.seating_inversion().expect("inversion");
        assert_eq!(inversion.seatings, 5);
        for &envelope in &inversion.envelope_db {
            assert!(
                (envelope - 4.0).abs() < 1e-6,
                "the upper envelope must be the loudest seating, got {envelope}"
            );
        }
        for &correction in &inversion.correction_db {
            assert!(
                (correction + 4.0).abs() < 1e-6,
                "the correction must be cut-only, got {correction}"
            );
        }
        let summary = wizard.seating_summary();
        assert!(summary.contains("5 seatings"), "{summary}");
        assert!(summary.contains("no band boosted"), "{summary}");

        let extra = "frequency,dB\n20,0\n20000,0\n";
        assert!(wizard.add_seating_text("seating 6", extra).is_err());
        assert_eq!(wizard.seating_wizard().recorded(), 5);
    }

    #[test]
    fn micfree_wizard_peak_eq_is_cut_only_and_names_the_peaks() {
        let mut targets = vec![0.0; BANDS_HZ.len()];
        targets[2] = -6.3;
        targets[5] = -4.8;
        targets[7] = -3.4;
        let wizard = MicFreeWizard::new();
        let text = wizard.peak_eq_text(&targets).expect("three hunts");
        let profile = ParametricEq::parse(&text).expect("the generated profile parses");
        assert_eq!(profile.preamp_db, 0.0);
        assert_eq!(profile.filters.len(), 3);
        for (filter, band) in profile.filters.iter().zip([2usize, 5, 7]) {
            assert_eq!(filter.kind, FilterKind::Peaking);
            assert!((filter.freq_hz - BANDS_HZ[band]).abs() < 1e-9);
            assert!((filter.gain_db - targets[band]).abs() < 0.01);
            assert!(filter.gain_db <= 0.0, "the hunter must never boost");
            assert!((filter.q - 4.318_473_046_963_146).abs() < 1e-9);
        }

        // No band exceeds the 2 dB gate: nothing to build.
        let flat = vec![0.0; BANDS_HZ.len()];
        assert!(wizard.peak_eq_text(&flat).is_err());
        assert!(wizard.peak_eq_text(&flat[..8]).is_err());
    }

    // ---- mic-free audible playback (the present_program seam) -----------------

    #[test]
    fn micfree_program_maps_the_band_ab_pair_and_the_center_trim() {
        let band = micfree_program(
            MicFreePresentation::BandVsReference {
                band: 3,
                freq_hz: 4_000.0,
                reference_hz: 2_000.0,
                gain_db: 6.0,
            },
            MICFREE_TEST_RATE,
        )
        .expect("a valid band presentation synthesizes");
        let segment = micfree_segment_frames();
        let gap = micfree_gap_frames();
        let tail = micfree_frames(crate::audition::TAIL_SECONDS, MICFREE_TEST_RATE);

        assert_eq!(band.sample_rate, MICFREE_TEST_RATE);
        assert_eq!(band.samples.len(), (2 * segment + gap + tail) * 2);

        // Side A is the band at +6 dB, side B the 0 dB reference band.
        let a_rms = segment_rms(&band, 0, segment);
        let b_rms = segment_rms(&band, segment + gap, segment);
        let ratio = a_rms / b_rms;
        assert!(
            (ratio - 10.0_f64.powf(6.0 / 20.0)).abs() < 0.01,
            "side A must carry the trial gain over side B: ratio {ratio}"
        );
        let a_freq = segment_freq(&band, segment / 4, segment / 2);
        let b_freq = segment_freq(&band, segment + gap + segment / 4, segment / 2);
        assert!((a_freq - 4_000.0).abs() < 20.0, "side A frequency {a_freq}");
        assert!(
            (b_freq - 2_000.0).abs() < 10.0,
            "side B must be the reference band: frequency {b_freq}"
        );

        // Center-Lock: one diotic band, the trim on the right channel only.
        let lock = micfree_program(
            MicFreePresentation::CenterLock {
                band: 4,
                freq_hz: 5_000.0,
                right_trim_db: -3.0,
            },
            MICFREE_TEST_RATE,
        )
        .expect("a valid Center-Lock presentation synthesizes");
        assert_eq!(lock.samples.len(), 2 * segment);
        let left = channel_rms(&lock, 0, segment, 0);
        let right = channel_rms(&lock, 0, segment, 1);
        let trim = right / left;
        assert!(
            (trim - 10.0_f64.powf(-3.0 / 20.0)).abs() < 0.01,
            "the right channel must carry the -3 dB trim: ratio {trim}"
        );
    }

    /// The routing invariant: every wizard trial presents exactly one program
    /// through the daemon seam. `ABRAS_SABOTAGE_MICFREE_SILENT=1` restores the
    /// pre-fix silent hook and turns this red.
    #[test]
    fn micfree_daemon_playback_presents_each_candidate() {
        let sink = RecordingProgramSink::default();
        let playback = DaemonMicFreePlayback::with_sink(Box::new(sink.clone()), MICFREE_TEST_RATE);
        let mut wizard = MicFreeWizard::new().with_playback(Box::new(playback));

        wizard.start_bald_eq().expect("start");
        let trial = wizard.bald_trial().expect("a running session has a trial");
        let programs = recorded_programs(&sink);
        assert_eq!(
            programs.len(),
            1,
            "each mic-free trial must present exactly one program"
        );
        let expected = micfree_program(
            MicFreePresentation::BandVsReference {
                band: trial.band,
                freq_hz: trial.freq_hz,
                reference_hz: BANDS_HZ[0],
                gain_db: trial.gain_db,
            },
            MICFREE_TEST_RATE,
        )
        .expect("valid");
        assert_eq!(
            programs[0], expected,
            "the presented program must be the band-vs-reference candidate"
        );
        assert_eq!(
            wizard.note(),
            None,
            "an accepted presentation leaves no status note"
        );

        wizard.start_center_lock().expect("start");
        let lock_trial = wizard.lock_trial().expect("a running sweep has a trial");
        let programs = recorded_programs(&sink);
        assert_eq!(
            programs.len(),
            2,
            "the Center-Lock trial must present once more"
        );
        let expected = micfree_program(
            MicFreePresentation::CenterLock {
                band: lock_trial.band,
                freq_hz: lock_trial.freq_hz,
                right_trim_db: lock_trial.right_trim_db,
            },
            MICFREE_TEST_RATE,
        )
        .expect("valid");
        assert_eq!(
            programs[1], expected,
            "the presented program must be the Center-Lock candidate"
        );
    }

    #[test]
    fn micfree_daemon_playback_surfaces_the_typed_refusal() {
        let sink = RecordingProgramSink::default();
        *sink
            .refusal
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some(AuditionRefusal::HostStartFailed {
                detail: "the host did not open `/run/user/1000/abras/pcm.sock` within 2000 ms"
                    .to_string(),
            });
        let playback = DaemonMicFreePlayback::with_sink(Box::new(sink.clone()), MICFREE_TEST_RATE);
        let mut wizard = MicFreeWizard::new().with_playback(Box::new(playback));
        wizard.start_bald_eq().expect("start");
        let _ = wizard.bald_trial().expect("a running session has a trial");
        let note = wizard
            .note()
            .expect("a refused trial must leave a status line");
        assert!(note.starts_with("band playback:"), "{note}");
        assert!(
            note.contains("audio host could not be started"),
            "the typed refusal must name the host start: {note}"
        );
        assert!(note.contains("within 2000 ms"), "{note}");

        // Worker-side refusals arrive after the enqueue returned; the per-frame
        // poll folds them into the same status line.
        *sink
            .worker_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some("the A/B stream failed: the daemon closed the PCM socket".to_string());
        wizard.poll_playback_error();
        let note = wizard
            .note()
            .expect("the worker refusal must reach the status line");
        assert!(note.contains("the A/B stream failed"), "{note}");
    }

    /// The shipped constructor must be the daemon path, not the silent double:
    /// with no resolved control socket the very first trial is a typed refusal.
    #[test]
    fn the_shipped_micfree_wizard_uses_the_daemon_backend() {
        let mut wizard = MicFreeWizard::with_daemon(DaemonAudition::new());
        wizard.start_bald_eq().expect("start");
        let _ = wizard.bald_trial().expect("a running session has a trial");
        let note = wizard
            .note()
            .expect("a silent hook would accept and leave no note");
        assert!(
            note.contains("no abras-pipewire control socket is resolved"),
            "{note}"
        );
    }

    // ---- measurement ensemble -------------------------------------------------

    /// Three constant curves: 0, 0, 10 dB from 20 Hz to 20 kHz.
    const ENSEMBLE_THREE: &str = "frequency,first,second,third\n20,0,0,10\n20000,0,0,10\n";
    /// Four constant curves: 0, 0, 10, 10 dB — median 5, MAD 5.
    const ENSEMBLE_FOUR: &str = "frequency,a,b,c,d\n20,0,0,10,10\n20000,0,0,10,10\n";

    #[test]
    fn a_missing_kb5000_baseline_keeps_the_measured_curve_and_names_the_file() {
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text(ENSEMBLE_THREE, "unit-test"));
        panel.target_path_text = "/nonexistent/abras/kb5000_7.csv".to_string();
        panel.target_dirty = true;
        panel.rebuild_target_plot();
        assert!(panel.curve.is_some(), "the measured curve must still draw");
        assert!(panel.target_plot.is_none(), "no target may be fabricated");
        let notice = panel.target_notice.as_deref().expect("typed notice");
        assert!(notice.contains("kb5000_7.csv"), "{notice}");
    }

    #[test]
    fn target_discovery_runs_once_when_no_persisted_path_exists() {
        let mut panel = EnsemblePanel::default();
        assert!(!panel.target_discovery_attempted);
        panel.adopt_settings_target(None);
        assert!(
            panel.target_discovery_attempted,
            "the first adoption must run (or record) discovery"
        );
        // A second adoption must not resolve again while the field stays empty.
        panel.target_path_text.clear();
        panel.target_dirty = false;
        panel.adopt_settings_target(None);
        assert!(
            panel.target_path_text.is_empty(),
            "discovery must not run a second time: {}",
            panel.target_path_text
        );
        assert!(
            !panel.target_dirty,
            "a second discovery would mark the overlay dirty"
        );
    }

    #[test]
    fn a_supplied_kb5000_baseline_builds_the_target_and_applied_eq() {
        let dir = std::env::temp_dir().join(format!(
            "abras-eq-target-plot-{}-supplied",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("kb5000_7.csv");
        std::fs::write(&path, "20,0.0\n1000,0.0\n20000,0.0\n").expect("write baseline");
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text("frequency,raw\n20,0\n20000,0\n", "unit-test"));
        panel.target_path_text = path.display().to_string();
        panel.target_dirty = true;
        panel.rebuild_target_plot();
        let plot = panel.target_plot.as_ref().expect("target plot");
        assert_eq!(
            plot.freqs_hz.len(),
            panel.curve.as_ref().expect("measured curve").freqs_hz.len()
        );
        assert!(plot.target_db.iter().all(|&db| db == 0.0));
        // A 0 dB measurement under a 0 dB target needs no correction.
        assert_eq!(plot.max_abs_applied_db, 0.0);
        assert!(panel.target_notice.is_none(), "{:?}", panel.target_notice);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Widget-level check of the target-reference selection: the shipped
    /// default is the as-head view, the toggle dirties the overlay exactly
    /// once, and the drawn target is level-anchored onto the measured head at
    /// the 1 kHz HpTF reference.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_TARGET_AS_HEAD=1|true` skips the anchor,
    /// so the offset/target assertions go red without editing the source.
    #[test]
    fn target_as_head_references_the_target_to_the_measured_head() {
        let dir = std::env::temp_dir().join(format!(
            "abras-target-as-head-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("kb5000_7.csv");
        std::fs::write(&path, "20,0.0\n1000,0.0\n20000,0.0\n").expect("write baseline");

        let mut panel = EnsemblePanel::default();
        assert_eq!(
            panel.target_reference,
            TargetReference::AsHead,
            "the as-head view closes the raw-response limitation and is the default"
        );
        assert!(panel.load_text("frequency,raw\n20,6\n20000,6\n", "unit-test"));
        panel.target_path_text = path.display().to_string();
        panel.target_dirty = true;
        panel.rebuild_target_plot();

        // A constant 6 dB head under a flat target: the target is shifted by
        // +6 dB, so the drawn correction is exactly zero, not clamped.
        let plot = panel.target_plot.as_ref().expect("as-head plot");
        let offset = panel
            .target_head_offset_db
            .expect("the as-head view records its anchor");
        assert!(
            (offset - 6.0).abs() < 1e-9,
            "anchor offset {offset} != +6 dB"
        );
        assert_eq!(
            plot.target_db.len(),
            panel.curve.as_ref().expect("curve").magnitude_db.len()
        );
        assert!(
            plot.target_db.iter().all(|db| (db - 6.0).abs() < 1e-9),
            "the target must sit on the head: {:?}",
            plot.target_db
        );
        assert!(
            plot.applied_db.iter().all(|db| db.abs() < 1e-9),
            "a target on the head needs no correction: {:?}",
            plot.applied_db
        );
        let max_correction = plot.max_abs_applied_db;
        assert!(
            max_correction < 1e-9,
            "a target on the head needs no correction, got {max_correction}"
        );
        assert!(
            plot.target_label.contains("as head")
                && plot.target_label.contains("1 kHz")
                && plot.target_label.contains("dB re measured"),
            "the legend must name the anchor and units: {}",
            plot.target_label
        );
        let applied_label = &plot.applied_label;
        assert!(
            applied_label.contains("as head"),
            "applied label {applied_label}"
        );

        // The published view draws the recipe on its own fixture: the same
        // 6 dB offset now reads as a saturated correction.
        assert!(panel.set_target_reference(TargetReference::Published));
        assert!(
            !panel.set_target_reference(TargetReference::Published),
            "a no-op selection must not mark the overlay dirty"
        );
        assert!(panel.target_dirty);
        panel.rebuild_target_plot();
        let plot = panel.target_plot.as_ref().expect("published plot");
        assert!(panel.target_head_offset_db.is_none());
        assert!(
            plot.target_db.iter().all(|db| db.abs() < 1e-9),
            "{:?}",
            plot.target_db
        );
        assert!(
            plot.applied_db
                .iter()
                .all(|db| (db + abras_core::sofa::KB5000_BRIDGE_CLAMP_DB).abs() < 1e-12),
            "the unrelated reference saturates the correction: {:?}",
            plot.applied_db
        );
        assert_eq!(plot.target_label, eq_target_plot::TARGET_LABEL);
        assert!(panel.target_notice.is_none(), "{:?}", panel.target_notice);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn target_as_head_refuses_unusable_curves_instead_of_inventing_one() {
        let grid = [20.0, 200.0, 2_000.0, 20_000.0];
        assert!(target_as_head_db(&grid, &[0.0; 3], &[0.0; 4], 1_000.0).is_none());
        assert!(target_as_head_db(&grid, &[0.0; 4], &[0.0; 4], 0.0).is_none());
        assert!(target_as_head_db(&[20.0, 20_000.0], &[0.0; 2], &[0.0; 2], f64::NAN).is_none());
        assert!(target_as_head_db(&[0.0, 20_000.0], &[0.0; 2], &[0.0; 2], 1_000.0).is_none());

        let anchor = target_as_head_db(&grid, &[0.0; 4], &[-3.0; 4], 1_000.0).expect("anchor");
        let anchor_db = anchor.offset_db;
        assert!((anchor_db + 3.0).abs() < 1e-12, "offset {anchor_db}");
        assert!(anchor.target_db.iter().all(|db| (db + 3.0).abs() < 1e-12));

        // A non-finite published point stays visible, not invented into a level.
        let mut target = [0.0; 4];
        target[0] = f64::NAN;
        let anchor = target_as_head_db(&grid, &target, &[0.0; 4], 1_000.0).expect("anchor");
        assert!(anchor.target_db[0].is_nan(), "{:?}", anchor.target_db);
    }

    #[test]
    fn a_bundled_autoeq_target_draws_without_a_kb5000_file() {
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text("frequency,raw\n20,0\n20000,0\n", "unit-test"));
        panel.target_selection = "autoeq:harman-over-ear-2018".to_string();
        // The path field is not read for a bundled curve, even when it names
        // a file that does not exist.
        panel.target_path_text = "/nonexistent/abras/kb5000_7.csv".to_string();
        panel.target_dirty = true;
        panel.rebuild_target_plot();
        let plot = panel.target_plot.as_ref().expect("bundled target plot");
        assert!(
            plot.target_label.contains("AutoEq"),
            "the bundled curve must label itself: {}",
            plot.target_label
        );
        assert!(
            plot.target_db.iter().any(|db| db.abs() > 1.0),
            "a bundled target must not be flat"
        );
        assert!(panel.target_notice.is_none(), "{:?}", panel.target_notice);

        // Switching back to KB5000_7 reads the operator field again, and the
        // missing file is a typed notice rather than the bundled curve.
        panel.target_selection = eq_target_plot::RECIPE.to_string();
        panel.target_dirty = true;
        panel.rebuild_target_plot();
        assert!(panel.target_plot.is_none());
        assert!(
            panel
                .target_notice
                .as_deref()
                .is_some_and(|notice| notice.contains("kb5000_7.csv")),
            "{:?}",
            panel.target_notice
        );
    }

    #[test]
    fn the_persisted_target_is_adopted_until_the_field_is_edited() {
        let mut panel = EnsemblePanel::default();
        panel.adopt_settings_target(Some(Path::new("/x/kb5000_7.csv")));
        assert_eq!(panel.target_path_text, "/x/kb5000_7.csv");
        // Clearing the field is an operator decision the persisted default
        // must not undo on the next frame.
        panel.target_path_text.clear();
        panel.target_manual = true;
        panel.adopt_settings_target(Some(Path::new("/x/kb5000_7.csv")));
        assert!(panel.target_path_text.is_empty());
    }

    /// The panel's `KB5000_7` field is the operator's target choice; an edit
    /// is persisted as `hptf.target_curve`, and that key is exactly what
    /// `resolve_hptf_bake_inputs` reads (the same key the Easy-mode plan
    /// carries). A bundled `autoeq:*` selection writes nothing.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_TARGET_UNPERSISTED=1|true` drops the
    /// write-through, so the persistence and bake-input assertions go red.
    #[test]
    fn the_target_field_persists_as_the_bake_target() {
        let dir = TempDir::new("target-persist");
        let target = dir.file("kb5000_7.csv", b"20,0.0\n1000,0.0\n20000,0.0\n");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);

        let mut settings = Settings {
            sofa: head,
            ..Settings::default()
        };
        let mut panel = EnsemblePanel::default();
        assert!(
            settings.hptf_target_curve.as_os_str().is_empty(),
            "the default settings carry no target"
        );
        // A frame with no edit writes nothing.
        assert!(!panel.persist_target_curve(&mut settings));
        assert!(settings.hptf_target_curve.as_os_str().is_empty());
        // Before the edit the bake refuses typed for the missing key.
        let refusal = resolve_hptf_bake_inputs(&settings).expect_err("no target yet");
        assert!(refusal.contains("hptf.target_curve"), "{refusal}");

        // The operator types the path; the next frame persists it.
        panel.target_path_text = target.display().to_string();
        panel.target_manual = true;
        panel.target_edit_pending = true;
        assert!(
            panel.persist_target_curve(&mut settings),
            "the edit must reach hptf.target_curve"
        );
        assert_eq!(settings.hptf_target_curve, target);
        let inputs = resolve_hptf_bake_inputs(&settings).expect("the bake reads the persisted key");
        assert_eq!(inputs.target, HptfBakeTarget::File(target.clone()));
        assert_eq!(inputs.knots.len(), 3);

        // The write happens once; a later frame does not overwrite a key the
        // operator changed elsewhere.
        let other = dir.path().join("other.csv");
        settings.hptf_target_curve = other.clone();
        assert!(!panel.persist_target_curve(&mut settings));
        assert_eq!(settings.hptf_target_curve, other);

        // A bundled AutoEq selection draws a binary curve and has no path to
        // persist; an empty field never erases the key.
        panel.target_selection = eq_target_plot::bundled_preset_keys()[0].to_string();
        panel.target_path_text = target.display().to_string();
        panel.target_edit_pending = true;
        assert!(!panel.persist_target_curve(&mut settings));
        assert_eq!(settings.hptf_target_curve, other);
        panel.target_selection = eq_target_plot::RECIPE.to_string();
        panel.target_path_text.clear();
        panel.target_edit_pending = true;
        assert!(
            panel.persist_target_curve(&mut settings),
            "clearing the field clears the persisted key"
        );
        assert!(settings.hptf_target_curve.as_os_str().is_empty());
        let refusal = resolve_hptf_bake_inputs(&settings).expect_err("the key is cleared");
        assert!(refusal.contains("hptf.target_curve"), "{refusal}");
    }

    /// The picker's token is persisted independently of `hptf.target_curve`
    /// as `hptf.target_selection`, so a bundled `autoeq:*` choice survives a
    /// config save/load: a fresh panel adopts the saved key instead of the
    /// `kb5000_7` default, an in-tab edit is not clobbered by re-adopting the
    /// same key, and a load that changes the key replaces the picker. The
    /// restored key is exactly what the bake resolver consumes.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_SELECTION_UNPERSISTED=1|true` drops the
    /// write-through, so the round-trip assertion goes red.
    #[test]
    fn the_target_selection_survives_restart_through_settings() {
        let key = eq_target_plot::bundled_preset_keys()
            .first()
            .expect("the binary must carry a bundled preset; an empty catalogue is a build defect")
            .to_string();
        assert!(
            abras_core::hptf_target::target_preset(&key).is_some(),
            "`{key}` must resolve as a catalogue recipe"
        );
        let mut settings = Settings::default();
        assert_eq!(
            settings.hptf_target_selection,
            crate::settings::HPTF_DEFAULT_TARGET_SELECTION,
            "a default session starts on the file recipe"
        );

        // Startup adopts the persisted default; a frame with no edit writes
        // nothing.
        let mut panel = EnsemblePanel::default();
        panel.adopt_settings_selection(&settings.hptf_target_selection);
        assert_eq!(panel.target_selection, eq_target_plot::RECIPE);
        assert!(!panel.persist_target_selection(&mut settings));

        // The operator picks the bundled recipe; that frame writes the key.
        panel.target_selection = key.clone();
        assert!(
            panel.persist_target_selection(&mut settings),
            "the picker edit must reach hptf.target_selection"
        );
        assert_eq!(settings.hptf_target_selection, key);
        assert!(
            !panel.persist_target_selection(&mut settings),
            "the write is idempotent once the key and the picker agree"
        );

        // Restart: a fresh panel adopts the persisted key, not the default.
        let mut restarted = EnsemblePanel::default();
        restarted.adopt_settings_selection(&settings.hptf_target_selection);
        assert_eq!(
            restarted.target_selection, key,
            "a bundled selection must survive a config round-trip"
        );

        // An in-tab edit is not clobbered by re-adopting the same key.
        restarted.target_selection = eq_target_plot::RECIPE.to_string();
        restarted.adopt_settings_selection(&settings.hptf_target_selection);
        assert_eq!(restarted.target_selection, eq_target_plot::RECIPE);

        // A load that changes the key replaces the picker again.
        settings.hptf_target_selection = crate::settings::HPTF_DEFAULT_TARGET_SELECTION.to_string();
        restarted.adopt_settings_selection(&settings.hptf_target_selection);
        assert_eq!(restarted.target_selection, eq_target_plot::RECIPE);

        // An empty or stale token falls back to the default, exactly as the
        // settings loader does (hand-built Settings can bypass the loader).
        let mut stale = EnsemblePanel::default();
        stale.adopt_settings_selection(&key);
        assert_eq!(stale.target_selection, key);
        stale.adopt_settings_selection("   ");
        assert_eq!(stale.target_selection, eq_target_plot::RECIPE);
        stale.adopt_settings_selection(&key);
        assert_eq!(stale.target_selection, key);
        stale.adopt_settings_selection("autoeq:does-not-exist");
        assert_eq!(stale.target_selection, eq_target_plot::RECIPE);

        // The restored key is the one the bake resolver consumes.
        let dir = TempDir::new("selection-restart");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);
        settings.sofa = head;
        settings.hptf_target_selection = key.clone();
        let mut bake_panel = EnsemblePanel::default();
        bake_panel.adopt_settings_selection(&settings.hptf_target_selection);
        let inputs = resolve_hptf_bake_inputs_for(&settings, &bake_panel.target_selection)
            .expect("the restored bundled key must bake");
        match inputs.target {
            HptfBakeTarget::Preset { key: baked_key, .. } => assert_eq!(baked_key, key),
            other => panic!("expected a preset target for `{key}`, got {other:?}"),
        }
    }

    /// Adoption is restricted to the picker's own keys: the `kb5000_7` file
    /// recipe and the exact bundled `autoeq:*` catalogue keys, matched
    /// case-insensitively and adopted under the canonical catalogue spelling.
    /// Every other catalogue token — an alias (`unity`, `0db`,
    /// `harman over-ear 2018`), a non-bundled preset (`flat`, `harman-2018`,
    /// `beta-2024`), the normalized `kb5000-7` spelling, or an unknown key —
    /// is not an item the combo box offers, so it falls back to the default
    /// instead of leaving the picker displaying a selection the operator
    /// cannot re-select.
    ///
    /// This is the adoption-predicate guard: revert the predicate to
    /// `target_preset(key).is_some()` and the `flat`/`unity`/`kb5000-7` legs
    /// go red.
    #[test]
    fn the_picker_adopts_only_its_own_target_keys() {
        let keys = eq_target_plot::bundled_preset_keys();
        assert!(!keys.is_empty(), "the binary must carry a bundled preset");
        for key in &keys {
            let mut panel = EnsemblePanel::default();
            panel.adopt_settings_selection(key);
            assert_eq!(panel.target_selection, *key);
            // A hand-edited casing adopts the canonical catalogue spelling.
            let mut cased = EnsemblePanel::default();
            cased.adopt_settings_selection(&key.to_ascii_uppercase());
            assert_eq!(
                cased.target_selection, *key,
                "`{key}` must be adopted under its canonical spelling"
            );
        }
        // The file recipe is accepted in any case.
        let mut recipe = EnsemblePanel {
            target_selection: keys[0].to_string(),
            ..EnsemblePanel::default()
        };
        recipe.adopt_settings_selection("KB5000_7");
        assert_eq!(recipe.target_selection, eq_target_plot::RECIPE);

        // Catalogue tokens outside the picker's set fall back to the default;
        // the panel starts on a bundled key so the change is observable.
        for token in [
            "",
            "   ",
            "flat",
            "harman-2018",
            "beta-2024",
            "kb5000-7",
            "unity",
            "0db",
            "zero",
            "harman over-ear 2018",
            "autoeq:harman_over_ear_2018",
            "autoeq:not-a-curve",
        ] {
            let mut panel = EnsemblePanel {
                target_selection: keys[0].to_string(),
                ..EnsemblePanel::default()
            };
            panel.adopt_settings_selection(token);
            assert_eq!(
                panel.target_selection,
                eq_target_plot::RECIPE,
                "`{token}` is not a picker key and must not be adopted"
            );
        }
    }

    /// The bake consumes the target picker exactly as the CLI's
    /// `--target-preset` does: a bundled `autoeq:*` recipe resolves to the same
    /// knots the CLI would evaluate on the bake grid, bakes by key without
    /// reading `hptf.target_curve`, records its key and evaluated-knot hash in
    /// the sidecar, and the provenance row reads the key back. The file recipe
    /// is unchanged and still refuses typed when its key holds no usable file.
    ///
    /// Fail-not-skip: `hptf.target_curve` points at a path that does not
    /// exist, so a resolver that reads the file instead of the picker cannot
    /// pass by accident; the file-recipe refusal itself is asserted.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_HPTF_BAKE_IGNORES_SELECTION=1|true` falls
    /// back to the file recipe, so the preset assertions go red on that same
    /// `hptf.target_curve` refusal.
    #[test]
    fn the_bake_honors_the_selected_bundled_target() {
        let dir = TempDir::new("bake-preset");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);
        let missing_file = dir.path().join("absent-kb5000_7.csv");
        assert!(!missing_file.exists());
        let settings = Settings {
            sofa: head.clone(),
            use_sofa: true,
            hptf_target_curve: missing_file,
            ..Settings::default()
        };
        let key = eq_target_plot::bundled_preset_keys()[0];

        // The bundled recipe resolves without an operator file, to the same
        // knots the CLI evaluates for `--target-preset` on the bake grid.
        let inputs = resolve_hptf_bake_inputs_for(&settings, key)
            .expect("a bundled recipe must bake without an operator file");
        assert_eq!(inputs.head, head);
        assert!(
            inputs.knots.len() >= 2,
            "the evaluated target must carry at least two knots, got {}",
            inputs.knots.len()
        );
        let preset = abras_core::hptf_target::target_preset(key).expect("catalogue key");
        let probe = Regime2Config::new(Vec::new());
        let grid = abras_core::hptf_target::log_grid(
            probe.f_min_hz,
            probe.f_max_hz,
            probe.bins_per_octave,
        );
        let want = abras_core::hptf_target::TargetSpec::from_preset(
            preset,
            None,
            abras_core::hptf_target::TargetOverrides::default(),
        )
        .expect("the vendored preset must embed its baseline")
        .evaluate_knots(&grid);
        assert_eq!(inputs.knots, want, "the preset must bake the CLI's knots");
        let HptfBakeTarget::Preset {
            key: recorded,
            sha256,
        } = &inputs.target
        else {
            panic!(
                "a bundled recipe must resolve as a preset, got {:?}",
                inputs.target
            );
        };
        assert_eq!(recorded.as_str(), key);
        assert_eq!(sha256.len(), 64, "a lowercase hex sha256: {sha256}");

        // The file recipe is unchanged: the same session still refuses typed
        // for the absent `kb5000_7` file instead of skipping or fabricating.
        let refusal = resolve_hptf_bake_inputs(&settings)
            .expect_err("the file recipe must refuse when its key holds no usable file");
        assert!(refusal.contains("hptf.target_curve"), "{refusal}");

        // An unknown key refuses typed and names the catalogue.
        let unknown = resolve_hptf_bake_inputs_for(&settings, "autoeq:not-a-real-curve")
            .expect_err("an unknown selection must refuse");
        assert!(unknown.contains("autoeq:not-a-real-curve"), "{unknown}");
        assert!(unknown.contains(eq_target_plot::RECIPE), "{unknown}");

        // The bake records the preset provenance and the row reads it back.
        let plan = EnsemblePanel::default().processing_plan();
        let outcome = bake_hptf_for(&settings, &plan, key).expect("the preset bake succeeds");
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&outcome.sidecar).expect("read the sidecar"))
                .expect("parse the sidecar");
        assert_eq!(doc["target"]["kind"], "preset");
        assert_eq!(doc["target"]["key"], key);
        assert_eq!(doc["target"]["sha256"].as_str(), Some(sha256.as_str()));
        assert!(
            doc["target"].get("path").is_none(),
            "a preset bake records no operator path"
        );
        let row = read_bake_provenance(&outcome.sidecar).expect("the provenance row reads");
        assert_eq!(row.target_preset.as_deref(), Some(key));
        assert_eq!(&row.target_sha256, sha256);
    }

    /// A profile load that changes `hptf.target_curve` replaces the panel's
    /// field even after an operator edit; re-adopting the same value never
    /// undoes one, and a load that clears the key keeps the operator's field.
    #[test]
    fn a_profile_load_replaces_the_target_field_even_after_an_edit() {
        let mut panel = EnsemblePanel::default();
        panel.adopt_settings_target(Some(Path::new("/profile/kb5000_7.csv")));
        assert_eq!(panel.target_path_text, "/profile/kb5000_7.csv");
        // The operator points the field at another file.
        panel.target_path_text = "/operator/other.csv".to_string();
        panel.target_manual = true;
        // The same persisted value never undoes the edit.
        panel.adopt_settings_target(Some(Path::new("/profile/kb5000_7.csv")));
        assert_eq!(panel.target_path_text, "/operator/other.csv");
        // A loaded profile with a different target wins.
        panel.adopt_settings_target(Some(Path::new("/profile2/kb5000_7.csv")));
        assert_eq!(panel.target_path_text, "/profile2/kb5000_7.csv");
        assert!(!panel.target_manual, "a load re-adopts the field");
        assert!(panel.target_dirty);
        // A load that clears the key keeps the operator's field.
        panel.target_path_text = "/operator/other.csv".to_string();
        panel.target_manual = true;
        panel.adopt_settings_target(None);
        assert_eq!(panel.target_path_text, "/operator/other.csv");
    }

    #[test]
    fn the_importer_accepts_the_documented_csv_layouts() {
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text(ENSEMBLE_THREE, "unit-test"));
        let stats = panel.stats.as_ref().expect("stats");
        assert_eq!(stats.count, 3);
        assert_eq!(
            panel.curve.as_ref().unwrap().freqs_hz.len(),
            ENSEMBLE_GRID_POINTS
        );

        // Semicolon separator and a quoted header are both documented as accepted.
        let mut semicolon = EnsemblePanel::default();
        assert!(semicolon.load_text(
            "\"frequency\";\"left\";\"right\"\n20;0;10\n20000;0;10\n",
            "unit-test"
        ));
        assert_eq!(semicolon.summary().expect("summary").curves, 2);

        // A frequency column that is not first is still found by name.
        let mut freq_second = EnsemblePanel::default();
        assert!(freq_second.load_text("level,frequency\n0,20\n10,20000\n", "unit-test"));
        assert_eq!(freq_second.summary().expect("summary").rows, 2);

        // `#` comments and blank lines are skipped before the header.
        let mut comments = EnsemblePanel::default();
        assert!(comments.load_text(
            "# exported by hand\n\nfrequency,raw\n20,0\n20000,1\n",
            "unit-test"
        ));
        assert!(comments.stats.is_some());
    }

    #[test]
    fn ensemble_import_rejections_are_typed_and_leave_no_state() {
        let cases: &[(&str, &str)] = &[
            ("frequency,raw\n20,0\n", "at least two data rows"),
            ("frequency,raw\n20,zero\n20000,1\n", "non-numeric cell"),
            ("frequency,raw\n0,0\n20000,1\n", "invalid frequency"),
            (
                "onlyone\n1\n2\n",
                "needs a frequency column and at least one level column",
            ),
            ("frequency,raw\n20,0,1\n20000,1\n", "does not match"),
        ];
        for (text, expected) in cases {
            let mut panel = EnsemblePanel::default();
            assert!(!panel.load_text(text, "unit-test"), "{text}");
            let error = panel.error.clone().expect("typed error");
            assert!(error.contains(expected), "{expected:?} not in {error:?}");
            assert!(error.starts_with("unit-test:"), "{error}");
            assert!(
                panel.multi.is_empty() && panel.stats.is_none() && panel.curve.is_none(),
                "a rejected import keeps no state: {text}"
            );
            assert!(panel.status_line().starts_with("Import failed:"));
        }
    }

    /// Sabotage leg: `ABRAS_SABOTAGE_GUI_ENSEMBLE_MODE=1` forces `Average` behind
    /// the selector's back, so the median/RMS assertions below fail while the
    /// Average one still passes. Restore by unsetting the switch.
    #[test]
    fn ensemble_modes_collapse_curves_differently() {
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text(ENSEMBLE_THREE, "unit-test"));
        let mean_db = 10.0 / 3.0;
        let rms_db = 10.0 * 4.0_f64.log10();
        let bins = [0, ENSEMBLE_GRID_POINTS / 2, ENSEMBLE_GRID_POINTS - 1];

        // RMS is the default collapse.
        assert_eq!(panel.mode, EnsembleMode::Rms);
        for bin in bins {
            let value = panel.stats.as_ref().unwrap().safe_db[bin];
            assert!((value - rms_db).abs() < 1e-9, "rms bin {bin} = {value}");
        }

        panel.set_mode(EnsembleMode::Average);
        for bin in bins {
            let value = panel.stats.as_ref().unwrap().safe_db[bin];
            assert!(
                (value - mean_db).abs() < 1e-9,
                "average bin {bin} = {value}"
            );
        }

        panel.set_mode(EnsembleMode::Median);
        for bin in bins {
            let value = panel.stats.as_ref().unwrap().safe_db[bin];
            assert!((value - 0.0).abs() < 1e-9, "median bin {bin} = {value}");
        }

        panel.set_upper_alpha(1.5);
        panel.set_mode(EnsembleMode::UpperVariance { alpha: 1.5 });
        let stats = panel.stats.as_ref().unwrap();
        for bin in bins {
            let expected = stats.median_db[bin] + 1.5 * stats.sigma_r_db[bin];
            assert!(
                (stats.safe_db[bin] - expected).abs() < 1e-9,
                "upper-variance bin {bin}"
            );
        }
        assert_eq!(
            panel.curve.as_ref().unwrap().freqs_hz.len(),
            ENSEMBLE_GRID_POINTS
        );
    }

    #[test]
    fn ensemble_summary_reports_the_span_the_sigma_and_the_collapsed_range() {
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text(ENSEMBLE_FOUR, "unit-test"));
        // Median keeps this fixture's collapsed range at its documented 5 dB.
        panel.set_mode(EnsembleMode::Median);
        let summary = panel.summary().expect("summary");
        assert_eq!(summary.curves, 4);
        assert_eq!(summary.rows, 2);
        assert!((summary.f_min_hz - 20.0).abs() < 1e-12);
        assert!((summary.f_max_hz - 20_000.0).abs() < 1e-9);
        // [0, 0, 10, 10]: median 5, every deviation 5, sigma = 1.4826 * 5.
        let sigma = 1.4826 * 5.0;
        assert!((summary.sigma_mean_db - sigma).abs() < 1e-9);
        assert!((summary.sigma_median_db - sigma).abs() < 1e-9);
        assert!((summary.sigma_max_db - sigma).abs() < 1e-9);
        assert!((20.0..=20_000.0).contains(&summary.sigma_max_hz));
        assert!((summary.safe_min_db - 5.0).abs() < 1e-9);
        assert!((summary.safe_max_db - 5.0).abs() < 1e-9);

        let status = panel.status_line();
        assert!(status.contains("4 curves"), "{status}");
        assert!(status.contains("σ_r"), "{status}");
        assert!(status.contains("Median"), "{status}");
    }

    #[test]
    fn the_ensemble_panel_defaults_to_rms_and_auto_processing() {
        let panel = EnsemblePanel::default();
        assert_eq!(panel.mode, EnsembleMode::Rms);
        assert_eq!(panel.upper_alpha, 1.0, "HyprEQ's resolved CLI default");
        assert_eq!(panel.regularize, RegularizeMode::Auto);
        assert_eq!(panel.fec, FecPolicy::Auto);
        assert_eq!(panel.acoustic_class, AcousticClass::Unknown);
        assert_eq!(ENSEMBLE_MODES.len(), 4);
        assert!(
            ENSEMBLE_MODES
                .iter()
                .any(|mode| matches!(mode, EnsembleMode::UpperVariance { .. }))
        );

        let plan = panel.processing_plan();
        assert_eq!(plan.mode, EnsembleMode::Rms);
        assert_eq!(plan.choices.regularize, RegularizeMode::Auto);
        assert_eq!(plan.choices.fec, FecPolicy::Auto);
        assert_eq!(plan.choices.acoustic_class, AcousticClass::Unknown);
        assert!(
            plan.sigma_r_db.is_none(),
            "no ensemble yet: no σ_r knots to hand the bake"
        );
        assert!(
            !plan.fec_enabled,
            "unknown class must keep the FEC prior off"
        );
        assert_eq!(plan.fec_sigma_peak_db, 0.0);
        assert!(panel.processing_line().contains("FEC Auto → off"));
    }

    /// The import path smooths exactly like HyprEQ's CLI: the panel's stats
    /// are the core's `analyze_ensemble_with(..., Some(1/6), mode)` result,
    /// and the unsmoothed analysis differs on this notch fixture — so the test
    /// goes red if `reanalyze` falls back to `analyze_ensemble`.
    #[test]
    fn the_ensemble_panel_smooths_like_the_hypr_eq_cli() {
        let grid = ensemble_grid();
        let depths = [-10.0, -2.0, -5.0, -8.0, -3.0];
        let curves: Vec<Vec<(f64, f64)>> = depths
            .iter()
            .map(|&d| {
                grid.iter()
                    .map(|&f| {
                        // A ~0.2-octave notch at 4 kHz: wider than HyprEQ's
                        // 1/6-octave kernel, so smoothing visibly lifts it.
                        let z = (f / 4000.0).log2() / 0.2;
                        (f, d * (-0.5 * z * z).exp())
                    })
                    .collect()
            })
            .collect();
        let ensemble = MeasurementEnsemble {
            freq_hz: grid.clone(),
            curves_db: curves
                .iter()
                .map(|curve| curve.iter().map(|&(_, db)| db).collect())
                .collect(),
        };
        let mut multi = MultiEnsemble::new();
        multi.push_file("fixture", EnsembleChannel::Unspecified, ensemble);
        let mut panel = EnsemblePanel {
            multi,
            ..Default::default()
        };
        assert!(panel.reanalyze());

        let want = abras_core::hptf::ensemble::analyze_ensemble_with(
            &curves,
            &grid,
            Some(ENSEMBLE_SMOOTH_OCT),
            EnsembleMode::Rms,
        )
        .expect("smoothed reference");
        let raw = abras_core::hptf::ensemble::analyze_ensemble(&curves, &grid, EnsembleMode::Rms)
            .expect("raw reference");
        let stats = panel.stats.as_ref().expect("panel stats");
        assert_eq!(
            stats, &want,
            "reanalyze must smooth before the statistics, like HyprEQ's CLI"
        );
        assert!(
            stats
                .safe_db
                .iter()
                .zip(&raw.safe_db)
                .any(|(smoothed, unsmoothed)| (smoothed - unsmoothed).abs() > 0.1),
            "the fixture does not exercise smoothing"
        );
    }

    #[test]
    fn the_fec_controls_resolve_auto_and_off_with_the_acoustic_class() {
        let mut panel = EnsemblePanel {
            acoustic_class: AcousticClass::ClosedBack,
            ..Default::default()
        };
        let plan = panel.processing_plan();
        assert!(plan.fec_enabled);
        assert!((plan.fec_sigma_peak_db - 1.5).abs() < 1e-12);
        assert!(panel.processing_line().contains("σ_fec 1.50 dB"));

        panel.acoustic_class = AcousticClass::InEar;
        assert!((panel.processing_plan().fec_sigma_peak_db - 2.5).abs() < 1e-12);

        panel.acoustic_class = AcousticClass::OpenBack;
        assert!(!panel.processing_plan().fec_enabled);
        // HyprEQ has no forced-on state; Auto and Off are the only choices.
        assert_eq!(FecPolicy::ALL, [FecPolicy::Auto, FecPolicy::Off]);
        assert_eq!(FecPolicy::parse("on"), None);

        panel.acoustic_class = AcousticClass::InEar;
        panel.fec = FecPolicy::Off;
        assert!(!panel.processing_plan().fec_enabled);
        assert_eq!(panel.processing_plan().fec_sigma_peak_db, 0.0);
        assert!(panel.processing_line().contains("FEC Off → off"));
    }

    #[test]
    fn the_regularize_selector_resolves_auto_on_off() {
        assert_eq!(RegularizeMode::ALL.len(), 3);
        for mode in RegularizeMode::ALL {
            assert_eq!(
                RegularizeMode::parse(mode.label()).map(RegularizeMode::label),
                Some(mode.label())
            );
        }
        let f = [100.0, 200.0, 400.0, 800.0, 1600.0];
        let g = [0.0, 0.0, 6.0, 0.0, 0.0];
        assert!(RegularizeMode::Auto.policy(&f, &g).lambda_db >= 3.0);
        assert_eq!(RegularizeMode::On.policy(&f, &g).lambda_db, 3.0);
        assert!(RegularizeMode::Off.policy(&f, &g).lambda_db.is_infinite());
    }

    #[test]
    fn the_upper_variance_mode_carries_the_edited_alpha() {
        let mut panel = EnsemblePanel::default();
        assert!(panel.load_text(ENSEMBLE_THREE, "unit-test"));
        panel.set_upper_alpha(2.5);
        panel.set_mode(EnsembleMode::UpperVariance { alpha: 1.5 });
        assert_eq!(
            panel.mode,
            EnsembleMode::UpperVariance { alpha: 2.5 },
            "the selector's default α must be replaced by the panel's value"
        );
        assert_eq!(panel.effective_mode(), panel.mode);
        assert!(panel.stats.is_some());
        assert_eq!(mode_label(panel.mode), "Upper variance");
    }

    #[test]
    fn database_sources_route_to_the_parser_that_accepts_their_export() {
        assert_eq!(DatabaseSource::ALL.len(), 4);
        let mut labels = Vec::new();
        for source in DatabaseSource::ALL {
            assert!(!source.label().is_empty());
            assert!(!source.format_hint().is_empty());
            assert!(!labels.contains(&source.label()), "duplicate {source:?}");
            labels.push(source.label());
        }
        assert_eq!(DatabaseSource::default(), DatabaseSource::AutoEqCsv);
        assert_eq!(
            DatabaseSource::AutoEqCsv.parser(),
            SourceParser::EnsembleCsv
        );
        assert_eq!(
            DatabaseSource::Oratory1990Csv.parser(),
            SourceParser::EnsembleCsv
        );
        assert_eq!(
            DatabaseSource::ParametricEqTxt.parser(),
            SourceParser::ParametricEq
        );
        assert_eq!(
            DatabaseSource::SquiglinkText.parser(),
            SourceParser::SquiglinkTsv
        );

        // CSV: routed to the ensemble parser, leaving the preset untouched.
        let mut csv = PresetPanel::default();
        csv.ensemble.source = DatabaseSource::AutoEqCsv;
        assert!(csv.load_ensemble_text(ENSEMBLE_THREE, "unit-test"));
        assert!(csv.profile.is_none());
        assert!(csv.ensemble.stats.is_some());

        // ParametricEQ.txt: routed to the Preset parser, not to the ensemble.
        let mut peq = PresetPanel::default();
        peq.ensemble.source = DatabaseSource::ParametricEqTxt;
        assert!(peq.load_ensemble_text(DEMO_PROFILE, "unit-test"));
        assert_eq!(peq.profile.as_ref().expect("preset").filters.len(), 10);
        assert!(peq.ensemble.stats.is_none());
        let note = peq.ensemble.status_line();
        assert!(note.contains("10 filters"), "{note}");
        assert!(note.contains("Preset section"), "{note}");

        // A missing file is still reported by path after routing.
        let mut missing = PresetPanel::default();
        missing.ensemble.source = DatabaseSource::SquiglinkText;
        missing.ensemble.path_text = "/nonexistent/abras-unit-test-measurement.txt".to_string();
        missing.load_ensemble_path();
        let error = missing.ensemble.error.clone().expect("typed error");
        assert!(error.contains("No such file"), "{error}");
        assert!(missing.ensemble.stats.is_none());
    }

    /// The checked-in sample has the frontend "Export graph" shape: headerless
    /// lines of `frequency<TAB>magnitude`, exactly what the frontend writes with
    /// `Object.values(point).join('\t')`.
    const SQUIGLINK_EXPORT: &str = include_str!("../tests/fixtures/squiglink-export-sample.txt");

    /// Two real files checked in byte-exact from `squiglink/lab`'s `data/` tree
    /// (BSD Zero Clause License), fetched 2026-12-03:
    /// `data/B27 L.txt` sha256 `02643ca9…c8422abf`, `data/B27 R.txt`
    /// sha256 `b701032c…d64d3cb`. Each has 480 measured rows from 19.5 Hz to
    /// 20 kHz plus the REW header and `saved`/`peak` footers the strict legacy
    /// parser refused.
    const SQUIGLINK_B27_L: &str = include_str!("../tests/fixtures/squiglink-b27-l.txt");
    const SQUIGLINK_B27_R: &str = include_str!("../tests/fixtures/squiglink-b27-r.txt");

    /// Sabotage legs: `ABRAS_SABOTAGE_HPTF_SQUIGLINK_DELIMITER=1` restores the
    /// strict two-tab-column parser (the real header/footer fixtures turn red),
    /// and `ABRAS_SABOTAGE_MULTI_ENSEMBLE=1` makes the second import replace the
    /// first (the accumulation test turns red). Restore by unsetting them.
    #[test]
    fn the_squiglink_export_fixture_loads_through_the_selector() {
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        assert!(panel.load_ensemble_text(SQUIGLINK_EXPORT, "fixture"));
        let summary = panel.ensemble.summary().expect("summary");
        assert_eq!(summary.curves, 1, "one Squiglink file is one channel");
        assert_eq!(summary.rows, 11);
        assert!((summary.f_min_hz - 20.0).abs() < 1e-9);
        assert!((summary.f_max_hz - 20_000.0).abs() < 1e-9);
        assert!(
            panel.profile.is_none(),
            "the preset section stays untouched"
        );

        // A truly empty text is the typed refusal, not a comma export: the real
        // frontend tsvParse accepts whitespace and commas alike.
        let mut wrong = PresetPanel::default();
        wrong.ensemble.source = DatabaseSource::SquiglinkText;
        assert!(!wrong.load_ensemble_text("Frequency\tdB\nsaved\t--/--\n", "unit-test"));
        let error = wrong.ensemble.error.clone().expect("typed error");
        assert!(error.contains("at least two data rows"), "{error}");
        assert!(wrong.ensemble.stats.is_none());
        assert!(wrong.ensemble.status_line().starts_with("Import failed:"));
    }

    /// One import = N files: the real B27 L/R pair is read as one ensemble and
    /// the per-channel σ_r reaches the processing plan.
    #[test]
    fn the_real_squiglink_pair_accumulates_with_per_channel_stats() {
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_L, "B27 L.txt"));
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_R, "B27 R.txt"));
        let summary = panel.ensemble.summary().expect("summary");
        assert_eq!(summary.files, 2, "L + R accumulate into one ensemble");
        assert_eq!(summary.curves, 2);
        assert_eq!(summary.rows, 480, "B27 has 480 measured rows");
        assert!((summary.f_min_hz - 19.5).abs() < 1e-9);
        assert!((summary.f_max_hz - 20_000.0).abs() < 1e-9);
        assert_eq!(panel.ensemble.channel_stats.len(), 2);
        assert_eq!(
            panel.ensemble.channel_stats[0].channel,
            EnsembleChannel::Left
        );
        assert_eq!(panel.ensemble.channel_stats[0].files, 1);
        assert_eq!(
            panel.ensemble.channel_stats[1].channel,
            EnsembleChannel::Right
        );
        assert_eq!(panel.ensemble.channel_stats[1].files, 1);
        assert_eq!(
            panel
                .ensemble
                .processing_plan()
                .per_channel_sigma_r_db
                .len(),
            2,
            "both channels reach the bake plan"
        );
        let status = panel.ensemble.status_line();
        assert!(status.contains("2 file(s)"), "{status}");
        assert!(status.contains("Left σ_r"), "{status}");
        assert!(status.contains("Right σ_r"), "{status}");
    }

    /// The same pair read through the real filesystem path: `load_ensemble_path`
    /// takes one path per line, reads both files, and parses the REW headers and
    /// footers exactly as the frontend does.
    #[test]
    fn the_real_squiglink_pair_imports_from_disk_end_to_end() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        panel.ensemble.path_text = format!(
            "{}\n{}",
            fixtures.join("squiglink-b27-l.txt").display(),
            fixtures.join("squiglink-b27-r.txt").display()
        );
        panel.load_ensemble_path();
        assert!(
            panel.ensemble.error.is_none(),
            "end-to-end import failed: {:?}",
            panel.ensemble.error
        );
        let summary = panel.ensemble.summary().expect("summary");
        assert_eq!(summary.files, 2);
        assert_eq!(summary.curves, 2);
        assert_eq!(summary.rows, 480);
        // One file per channel: each channel has no cross-file spread yet, and
        // the combined σ_r spans the L/R level difference.
        for group in &panel.ensemble.channel_stats {
            assert_eq!(group.stats.count, 1);
            assert!(group.stats.sigma_r_db.iter().all(|sigma| *sigma == 0.0));
        }
        assert!(
            panel
                .ensemble
                .stats
                .as_ref()
                .expect("combined stats")
                .sigma_r_db
                .iter()
                .any(|sigma| *sigma > 0.0),
            "L and R must differ, so the combined spread is non-zero"
        );
    }

    /// A failed second import keeps the ensemble already accumulated: the
    /// first file, its channel group and its σ_r stay live while the error
    /// names the second source.
    #[test]
    fn a_failed_second_import_preserves_the_first_ensemble() {
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_L, "B27 L.txt"));
        let before = panel.ensemble.summary().expect("first import");
        assert!(!panel.load_ensemble_text("frequency,raw\n20,zero\n", "broken.txt"));
        let error = panel.ensemble.error.clone().expect("typed error");
        assert!(error.starts_with("broken.txt:"), "{error}");
        let after = panel.ensemble.summary().expect("first import survives");
        assert_eq!(after.files, before.files);
        assert_eq!(after.curves, before.curves);
        assert_eq!(panel.ensemble.channel_stats.len(), 1);
        assert_eq!(
            panel.ensemble.channel_stats[0].channel,
            EnsembleChannel::Left
        );
        assert!(panel.ensemble.stats.is_some());
    }

    /// The manual channel selector overrides the file-name label: an export
    /// whose name carries no L/R token lands in the chosen group, and an
    /// override that contradicts the label still wins.
    #[test]
    fn the_channel_override_assigns_an_unlabelled_export() {
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        panel.ensemble.channel_override = Some(EnsembleChannel::Right);
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_L, "measurement-1.txt"));
        assert_eq!(panel.ensemble.channel_stats.len(), 1);
        assert_eq!(
            panel.ensemble.channel_stats[0].channel,
            EnsembleChannel::Right
        );
        assert_eq!(panel.ensemble.channel_stats[0].files, 1);

        panel.ensemble.channel_override = Some(EnsembleChannel::Left);
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_R, "B27 R2.txt"));
        let group = |channel: EnsembleChannel| {
            panel
                .ensemble
                .channel_stats
                .iter()
                .find(|group| group.channel == channel)
                .unwrap_or_else(|| panic!("no {channel:?} group"))
        };
        assert_eq!(group(EnsembleChannel::Left).files, 1);
        assert_eq!(group(EnsembleChannel::Right).files, 1);
        assert_eq!(panel.ensemble.multi.file_count(), 2);
    }

    /// A catalogue row from another database is refused as a mixed-rig
    /// ensemble: the first file stays, and the typed error names both rigs.
    #[test]
    fn a_catalogue_row_from_another_rig_is_refused() {
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_L, "B27 · crinacle.squig.link · L"));
        let before = panel.ensemble.summary().expect("first import");
        assert!(!panel.load_ensemble_text(SQUIGLINK_B27_R, "B27 · oratory1990.squig.link · R"));
        let error = panel.ensemble.error.clone().expect("typed error");
        assert!(error.contains("different rigs cannot be mixed"), "{error}");
        assert!(error.contains("crinacle.squig.link"), "{error}");
        assert!(error.contains("oratory1990.squig.link"), "{error}");
        let after = panel.ensemble.summary().expect("first import survives");
        assert_eq!(after.files, before.files);
        assert_eq!(after.curves, before.curves);
        // The same database's other ear still joins the ensemble.
        assert!(panel.load_ensemble_text(SQUIGLINK_B27_R, "B27 · crinacle.squig.link · R"));
        assert_eq!(panel.ensemble.summary().expect("both").files, 2);
    }

    /// The explicit-rig entry point is authoritative: the caller's
    /// [`MeasurementRig`] is stored as given, and a second rig from another
    /// fixture is refused even when the label text matches.
    #[test]
    fn the_explicit_rig_entry_point_is_authoritative() {
        let mut panel = PresetPanel::default();
        panel.ensemble.source = DatabaseSource::SquiglinkText;
        let first = MeasurementRig::new(
            "GRAS 45BC-10",
            "crinacle.squig.link",
            EnsembleChannel::Left,
            None,
        );
        assert!(
            panel
                .ensemble
                .load_squiglink_text_with_rig(SQUIGLINK_B27_L, "row 1", first)
        );
        assert_eq!(
            panel.ensemble.multi.rig.as_ref().expect("rig").fixture,
            "GRAS 45BC-10"
        );
        let second = MeasurementRig::new("711", "oratory1990", EnsembleChannel::Right, None);
        assert!(
            !panel
                .ensemble
                .load_squiglink_text_with_rig(SQUIGLINK_B27_R, "row 2", second)
        );
        assert!(
            panel
                .ensemble
                .error
                .as_deref()
                .unwrap_or("")
                .contains("different rigs cannot be mixed")
        );
        assert_eq!(panel.ensemble.multi.file_count(), 1);
    }

    #[test]
    fn the_ensemble_grid_matches_the_plot_band() {
        let grid = ensemble_grid();
        assert_eq!(grid.len(), ENSEMBLE_GRID_POINTS);
        assert!((grid[0] - PLOT_F_MIN_HZ).abs() < 1e-9);
        assert!((grid[grid.len() - 1] - PLOT_F_MAX_HZ).abs() < 1e-6);
        assert!(grid.windows(2).all(|pair| pair[1] > pair[0]));
        assert!(log_grid(20.0, 20.0, 8).is_empty());
        assert!(log_grid(0.0, 20.0, 8).is_empty());
        assert_eq!(log_grid(20.0, 20_000.0, 1), vec![20.0]);

        // plot_curve now builds its axis from the same helper.
        let mut panel = PresetPanel::default();
        assert!(panel.load_demo());
        assert_eq!(
            panel.curve.as_ref().unwrap().freqs_hz,
            log_grid(PLOT_F_MIN_HZ, PLOT_F_MAX_HZ, PLOT_POINTS)
        );
    }

    /// One scratch directory per test, unique per process, removed on drop.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "abras-hptf-ui-{tag}-{}-{}",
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

    /// A tiny but valid measured set the Regime-2 bake accepts: two
    /// directions, a left/right receiver pair, and finite IRs.
    fn write_hptf_sofa(path: &Path) {
        write_measured_sofa(path, "pp52");
    }

    /// The same measured set under a chosen SOFA `ListenerShortName`.
    fn write_measured_sofa(path: &Path, listener_id: &str) {
        use abras_core::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata};
        let (m, r, n) = (2usize, 2usize, 3usize);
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
                listener_short_name: listener_id.to_string(),
                ..SofaMetadata::default()
            },
            m,
            r,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![1.0; m * r],
            source_position: vec![[10.0, 20.0, 1.0], [30.0, -40.0, 1.0]],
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
        abras_core::sofa::write_sofa_file(path, &sofa).expect("write the SOFA fixture");
    }

    /// H4 item 6: a config whose `hptf.target_curve` is absent or `null`
    /// refuses the bake typed, naming the key; nothing is written and no
    /// curve is fabricated. `ABRAS_SABOTAGE_HPTF_TARGET_FABRICATED=1`
    /// fabricates a flat curve, so this test goes red.
    #[test]
    fn config_without_hptf_target_refuses_the_bake_typed() {
        let dir = TempDir::new("no-target");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);
        let config = dir.path().join("saved.json");
        Settings::default()
            .save_config(&config)
            .expect("the default session saves");
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config).expect("read the saved config"))
                .expect("parse the saved config");
        assert!(
            doc["hptf"]["target_curve"].is_null(),
            "an unset target is written as null"
        );

        for spelling in ["null", "absent"] {
            let path = dir.path().join(format!("config-{spelling}.json"));
            let mut variant = doc.clone();
            if spelling == "absent" {
                variant["hptf"]
                    .as_object_mut()
                    .expect("hptf object")
                    .remove("target_curve");
            }
            std::fs::write(
                &path,
                serde_json::to_vec_pretty(&variant).expect("encode the config"),
            )
            .expect("write the config variant");
            let mut loaded = Settings::load_config(&path, dir.path()).expect("the config loads");
            assert_eq!(
                loaded.hptf_target_curve_path(),
                None,
                "{spelling}: the key must load as unset"
            );
            loaded.sofa = head.clone();
            loaded.use_sofa = true;

            let error = resolve_hptf_bake_inputs(&loaded)
                .expect_err("a config without a target must refuse");
            assert!(
                error.contains("hptf.target_curve"),
                "{spelling}: the refusal must name the key: {error}"
            );
            assert!(
                error.contains("ever fabricated"),
                "{spelling}: the refusal must say no curve is fabricated: {error}"
            );

            let plan = EnsemblePanel::default().processing_plan();
            let error = bake_hptf(&loaded, &plan)
                .expect_err("the bake action must refuse before reading the head");
            assert!(
                error.contains("hptf.target_curve"),
                "{spelling}: the bake must refuse on the missing key: {error}"
            );
            let sofa_out = dir.path().join("head.hptf.sofa");
            let sidecar_out = dir.path().join("head.hptf.json");
            assert!(
                !sofa_out.exists(),
                "{spelling}: a refused bake must write no SOFA"
            );
            assert!(
                !sidecar_out.exists(),
                "{spelling}: a refused bake must write no sidecar"
            );
        }
    }

    /// H4 item 8: every `sha256` the `abras-hptf-bake/1` sidecar records
    /// matches the file it names, recomputed here from the bytes.
    /// `ABRAS_SABOTAGE_HPTF_SIDECAR_WRONG_HASH=1` records a digest of other
    /// bytes, so this test goes red.
    #[test]
    fn sidecar_hashes_match_the_files() {
        fn sha256(path: &Path) -> String {
            use sha2::Digest;
            let mut hasher = sha2::Sha256::new();
            hasher.update(std::fs::read(path).expect("read the file for hashing"));
            format!("{:x}", hasher.finalize())
        }

        let dir = TempDir::new("sidecar");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);
        let target = dir.file("df-target.csv", b"20,-6.0\n1000,0.0\n20000,-4.5\n");
        let settings = Settings {
            sofa: head.clone(),
            use_sofa: true,
            hptf_target_curve: target.clone(),
            ..Settings::default()
        };
        let plan = EnsemblePanel::default().processing_plan();
        let outcome = bake_hptf(&settings, &plan).expect("the bake succeeds");
        assert_eq!(outcome.sofa, dir.path().join("head.hptf.sofa"));
        assert_eq!(outcome.sidecar, dir.path().join("head.hptf.json"));

        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&outcome.sidecar).expect("read the sidecar"))
                .expect("parse the sidecar");
        assert_eq!(doc["schema"], HPTF_BAKE_SCHEMA);
        assert_eq!(
            doc["dtf_mode"],
            abras_core::easy_mode::DtfMode::StandaloneBaked.label()
        );
        assert_eq!(doc["regularize"], "auto");
        assert_eq!(doc["fec_prior"], "closed-back");
        assert_eq!(doc["preamp_db"].as_f64(), Some(outcome.report.preamp_db));
        assert_eq!(doc["report"]["preamp_folded_in_file"], true);
        assert_eq!(doc["report"]["canal_gain_db"].as_f64(), Some(0.0));

        let sidecar_dir = outcome.sidecar.parent().expect("sidecar parent");
        for (section, file) in [
            ("input", head.as_path()),
            ("target", target.as_path()),
            ("output", outcome.sofa.as_path()),
        ] {
            let recorded = doc[section]["path"]
                .as_str()
                .unwrap_or_else(|| panic!("{section}.path must be a string"));
            assert!(
                !Path::new(recorded).is_absolute(),
                "{section}.path must be bundle-relative when under the sidecar dir: {recorded}"
            );
            assert_eq!(sidecar_dir.join(recorded), file, "{section}.path");
            assert_eq!(
                doc[section]["sha256"].as_str(),
                Some(sha256(file).as_str()),
                "{section}.sha256 must match the file's bytes"
            );
        }

        let provenance = read_bake_provenance(&outcome.sidecar).expect("the provenance row reads");
        assert_eq!(
            provenance.dtf_mode,
            abras_core::easy_mode::DtfMode::StandaloneBaked.label()
        );
        assert_eq!(provenance.output_path, outcome.sofa);
        assert_eq!(provenance.output_sha256, sha256(&outcome.sofa));
        assert_eq!(
            provenance.target_sha256,
            doc["target"]["sha256"]
                .as_str()
                .expect("recorded target hash")
        );
    }

    /// H13/N5: the HP TF tab's `hptf.target_policy` selector is the writer of
    /// `Regime2Config.target_policy`. The default (`flat`) must produce the
    /// same SOFA and sidecar kind as a session that never set the key;
    /// `iso226` must change the baked correction and be recorded for
    /// provenance.
    ///
    /// `ABRAS_SABOTAGE_ISO226_BYPASS=1` makes the core fit the raw knots, so
    /// the iso226 bake collapses onto flat and the difference assertion goes
    /// red.
    #[test]
    fn bake_hptf_applies_the_iso226_target_policy() {
        let dir = TempDir::new("iso226-policy");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);
        let target = dir.file("df-target.csv", b"20,0\n20000,0\n");
        let base = Settings {
            sofa: head.clone(),
            use_sofa: true,
            hptf_target_curve: target,
            ..Settings::default()
        };
        let plan = EnsemblePanel::default().processing_plan();

        // Default session: flat, exactly the pre-wiring path.
        assert_eq!(base.hptf_target_policy, HptfTargetPolicyCfg::Flat);
        let default_outcome = bake_hptf(&base, &plan).expect("the default bake succeeds");
        let default_bytes = std::fs::read(&default_outcome.sofa).expect("read the default SOFA");
        let default_doc: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&default_outcome.sidecar).expect("read the default sidecar"),
        )
        .expect("parse the default sidecar");
        assert_eq!(default_doc["target_policy"]["kind"], "flat");

        // Explicit `flat` is the same bake, byte for byte.
        let mut flat = base.clone();
        flat.hptf_target_policy = HptfTargetPolicyCfg::Flat;
        let flat_outcome = bake_hptf(&flat, &plan).expect("the flat bake succeeds");
        assert_eq!(
            std::fs::read(&flat_outcome.sofa).expect("read the flat SOFA"),
            default_bytes,
            "flat must stay bit-identical to the pre-selector session"
        );

        // `iso226` reaches `Regime2Config.target_policy` and the bake: 60 vs
        // 83 phon moves the low-frequency target by several dB.
        let mut iso = base.clone();
        iso.hptf_target_policy = HptfTargetPolicyCfg::Iso226;
        let iso_outcome = bake_hptf(&iso, &plan).expect("the iso226 bake succeeds");
        assert_ne!(
            std::fs::read(&iso_outcome.sofa).expect("read the iso226 SOFA"),
            default_bytes,
            "iso226 must change the written SOFA"
        );
        let (mut worst, mut worst_f) = (0.0_f64, 0.0_f64);
        for (&f, (&a, &b)) in iso_outcome.report.f_hz.iter().zip(
            iso_outcome
                .report
                .correction_db
                .iter()
                .zip(&default_outcome.report.correction_db),
        ) {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
                worst_f = f;
            }
        }
        eprintln!("gui iso226 policy: correction differs by {worst:.3} dB at {worst_f:.0} Hz");
        assert!(
            worst > 0.1,
            "iso226 must change the baked correction; largest difference {worst:.6} dB"
        );
        let iso_doc: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&iso_outcome.sidecar).expect("read the iso226 sidecar"),
        )
        .expect("parse the iso226 sidecar");
        assert_eq!(iso_doc["target_policy"]["kind"], "iso226");
        assert_eq!(iso_doc["target_policy"]["basis"], "flat-diffuse-field");
        assert_eq!(
            iso_doc["target_policy"]["playback_phon"].as_f64(),
            Some(60.0)
        );
        assert_eq!(
            iso_doc["target_policy"]["reference_phon"].as_f64(),
            Some(83.0)
        );
    }

    /// H12: `hptf.stand_to_ear` is a writer of the bake input conversion.
    /// `off` (default and explicit) keeps the written set byte-identical to the
    /// pre-H12 path; `blocked` changes the set and records the conversion in
    /// the sidecar.
    ///
    /// `ABRAS_SABOTAGE_GUI_STAND_TO_EAR=1` skips the conversion, so the blocked
    /// bake is byte-identical to `off` and this test goes red.
    #[test]
    fn bake_hptf_applies_the_stand_to_ear_conversion() {
        let dir = TempDir::new("stand-to-ear");
        let head = dir.path().join("head.sofa");
        write_hptf_sofa(&head);
        let target = dir.file("df-target.csv", b"20,0\n20000,0\n");
        let base = Settings {
            sofa: head.clone(),
            use_sofa: true,
            hptf_target_curve: target,
            ..Settings::default()
        };
        let plan = EnsemblePanel::default().processing_plan();

        // Default: off, and the sidecar records null.
        let off = bake_hptf(&base, &plan).expect("the default bake succeeds");
        let off_bytes = std::fs::read(&off.sofa).expect("read the off SOFA");
        let off_doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&off.sidecar).expect("read the off sidecar"))
                .expect("parse the off sidecar");
        assert!(
            off_doc["stand_to_ear"].is_null(),
            "off records no conversion"
        );

        // Explicit `off` is the same bake, byte for byte.
        let mut explicit_off = base.clone();
        explicit_off.hptf_stand_to_ear = HptfStandToEar {
            mode: CaptureMode::Off,
            ..HptfStandToEar::default()
        };
        let again = bake_hptf(&explicit_off, &plan).expect("the explicit-off bake succeeds");
        assert_eq!(
            std::fs::read(&again.sofa).expect("read the explicit-off SOFA"),
            off_bytes,
            "off must stay bit-identical to the pre-wiring session"
        );

        // `blocked` converts the set before the fit and says so.
        let mut blocked = base.clone();
        blocked.hptf_stand_to_ear = HptfStandToEar {
            mode: CaptureMode::BlockedCanal,
            canal_mm: 27.0,
            probe_depth_mm: 0.0,
            source: HptfStandToEarSource::FreeField,
        };
        let blocked_outcome = bake_hptf(&blocked, &plan).expect("the blocked bake succeeds");
        assert_ne!(
            std::fs::read(&blocked_outcome.sofa).expect("read the blocked SOFA"),
            off_bytes,
            "the stand->ear conversion must reach the written bake"
        );
        let blocked_doc: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&blocked_outcome.sidecar).expect("read the blocked sidecar"),
        )
        .expect("parse the blocked sidecar");
        assert_eq!(blocked_doc["stand_to_ear"]["mode"], "blocked");
        assert_eq!(blocked_doc["stand_to_ear"]["canal_mm"].as_f64(), Some(27.0));
    }

    // -- H5b: measured HUTUBS subject -------------------------------------

    /// Write one synthetic measured subject under its HUTUBS file name.
    fn write_hutubs_subject(dir: &Path, id: &str) -> PathBuf {
        let path = dir.join(format!("{id}_HRIRs_measured_uncompressed.sofa"));
        write_measured_sofa(&path, id);
        path
    }

    fn measured_settings(dir: &Path, subject: &str) -> Settings {
        Settings {
            hptf_dataset_dir: dir.to_path_buf(),
            hptf_chosen_subject: subject.to_string(),
            ..Settings::default()
        }
    }

    /// Resolution order: `ABRAS_HUTUBS_SUBSET_DIR`, then the shared paper
    /// cache. A missing fixture is a hard failure: this test never skips.
    fn hutubs_subset_dir() -> PathBuf {
        if let Some(value) = std::env::var_os("ABRAS_HUTUBS_SUBSET_DIR") {
            let dir = PathBuf::from(value);
            assert!(
                dir.is_dir(),
                "ABRAS_HUTUBS_SUBSET_DIR={} is not a directory; the HUTUBS fixture is \
                 required and this test fails rather than skips",
                dir.display()
            );
            return dir;
        }
        let home = std::env::var_os("HOME").unwrap_or_else(|| {
            panic!(
                "HUTUBS real-data test needs HOME or ABRAS_HUTUBS_SUBSET_DIR; \
                 fixture-gated tests fail, never skip"
            )
        });
        let dir = PathBuf::from(home).join(".cache/abras-papers/validation/hutubs");
        assert!(
            dir.is_dir(),
            "HUTUBS measured subset not found at {} (ABRAS_HUTUBS_SUBSET_DIR unset); \
             download the subset — this test fails rather than skips",
            dir.display()
        );
        dir
    }

    /// H5b: the chosen id selects that subject's own file. The sabotage leg
    /// `ABRAS_SABOTAGE_HPTF_SUBJECT_IGNORED=1` loads the first subject
    /// instead, so this test goes red.
    #[test]
    fn the_chosen_hutubs_subject_is_the_one_loaded() {
        let dir = TempDir::new("hutubs-pick");
        write_hutubs_subject(dir.path(), "pp52");
        write_hutubs_subject(dir.path(), "pp61");
        let settings = measured_settings(dir.path(), "pp61");
        let pick = resolve_measured_subject(&settings).expect("pp61 resolves");
        assert_eq!(pick.subject.id, "pp61");
        assert!(
            pick.path
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|name| name.starts_with("pp61_")),
            "loaded {}",
            pick.path.display()
        );
        assert_eq!(pick.subject.positions.len(), 2);
        assert_eq!(pick.subject.left_hrirs.len(), 2);
        assert_eq!(pick.subject.left_hrirs[0].len(), 3);
        assert_eq!(pick.subject.sample_rate, 48_000);
    }

    /// H5b: an unset or unusable dataset directory refuses typed, naming
    /// `hptf.dataset_dir`; nothing is defaulted.
    #[test]
    fn a_missing_hutubs_dataset_is_refused_typed() {
        let error =
            resolve_measured_subject(&measured_settings(Path::new(""), "pp52")).unwrap_err();
        assert!(error.contains("hptf.dataset_dir"), "{error}");

        let missing = Path::new("/nonexistent/abras-hutubs-ui-test");
        let error = resolve_measured_subject(&measured_settings(missing, "pp52")).unwrap_err();
        assert!(error.contains("hptf.dataset_dir"), "{error}");
        assert!(error.contains("abras-hutubs-ui-test"), "{error}");

        let empty = TempDir::new("hutubs-empty");
        let error = resolve_measured_subject(&measured_settings(empty.path(), "pp52")).unwrap_err();
        assert!(error.contains("hptf.dataset_dir"), "{error}");
        assert!(error.contains("HRIRs_measured_uncompressed"), "{error}");
    }

    /// H5b: an unset or unknown subject refuses typed, naming
    /// `hptf.chosen_subject`; no substitute subject is loaded. The sabotage
    /// leg returns the first subject, so this test goes red.
    #[test]
    fn an_unknown_hutubs_subject_is_refused_typed() {
        let dir = TempDir::new("hutubs-unknown");
        write_hutubs_subject(dir.path(), "pp52");
        let error = resolve_measured_subject(&measured_settings(dir.path(), "")).unwrap_err();
        assert!(error.contains("hptf.chosen_subject"), "{error}");

        let error = resolve_measured_subject(&measured_settings(dir.path(), "pp99")).unwrap_err();
        assert!(error.contains("hptf.chosen_subject"), "{error}");
        assert!(error.contains("pp99"), "{error}");
        assert!(
            error.contains("pp52"),
            "the refusal lists what exists: {error}"
        );
    }

    /// H5b: a file whose SOFA `ListenerShortName` disagrees with the id in
    /// its name is refused, never silently accepted under the other id.
    #[test]
    fn a_hutubs_file_with_the_wrong_listener_id_is_refused() {
        let dir = TempDir::new("hutubs-mismatch");
        write_measured_sofa(
            &dir.path().join("pp52_HRIRs_measured_uncompressed.sofa"),
            "sofa-S1",
        );
        let error = resolve_measured_subject(&measured_settings(dir.path(), "pp52")).unwrap_err();
        assert!(error.contains("pp52"), "{error}");
        assert!(error.contains("sofa-S1"), "{error}");
    }

    /// H5b: a corrupt measured file refuses typed instead of panicking.
    #[test]
    fn a_corrupt_hutubs_file_is_refused_typed() {
        let dir = TempDir::new("hutubs-corrupt");
        dir.file("pp52_HRIRs_measured_uncompressed.sofa", b"not a SOFA file");
        let error = resolve_measured_subject(&measured_settings(dir.path(), "pp52")).unwrap_err();
        assert!(error.contains("cannot be read"), "{error}");
    }

    /// H5b: the download click is non-destructive. A free destination starts
    /// the ordinary flow; an existing one becomes a pending overwrite request.
    /// Cancel drops it and spawns nothing, Overwrite hands the worker the
    /// explicit `overwrite = true` start.
    #[test]
    fn an_existing_hutubs_destination_asks_before_overwriting() {
        let dir = TempDir::new("hutubs-overwrite-intent");
        assert_eq!(
            hutubs_download_intent("pp52", dir.path()),
            Ok(HutubsDownloadIntent::Fresh),
            "a free destination downloads without an overwrite decision"
        );
        let existing = write_hutubs_subject(dir.path(), "pp52");
        let intent = hutubs_download_intent("pp52", dir.path()).expect("pp52 is a catalog id");
        let request = match &intent {
            HutubsDownloadIntent::Overwrite(request) => request.clone(),
            HutubsDownloadIntent::Fresh => {
                panic!("an existing destination must become a pending overwrite")
            }
        };
        assert_eq!(request.subject, "pp52");
        assert_eq!(request.dir, dir.path());
        assert_eq!(request.dest, existing);

        let mut panel = HpftUi {
            hutubs_overwrite: Some(request.clone()),
            ..HpftUi::default()
        };
        assert_eq!(
            panel.decide_hutubs_overwrite(false),
            None,
            "Cancel spawns nothing"
        );
        assert!(panel.hutubs_overwrite.is_none());
        assert!(!panel.hutubs_job.is_running());

        panel.hutubs_overwrite = Some(request);
        let start = panel
            .decide_hutubs_overwrite(true)
            .expect("Overwrite confirms the pending request");
        assert!(
            start.overwrite,
            "the normalized start must be the overwrite path"
        );
        assert_eq!(start.subject, "pp52");
        assert_eq!(start.dir, dir.path());
        assert!(panel.hutubs_overwrite.is_none());
    }

    /// H5b fixture gate: the real HUTUBS subset loads through the setting.
    /// Missing fixture => this test fails (panic), never skips.
    #[test]
    fn a_real_hutubs_subset_subject_loads_through_the_setting() {
        let dir = hutubs_subset_dir();
        let paths = HutubsSubset::sofa_paths(&dir).expect("enumerate the HUTUBS subset");
        assert!(
            !paths.is_empty(),
            "{} holds no measured SOFA files",
            dir.display()
        );
        let first = paths[0].clone();
        let id = hutubs_subject_id(&first)
            .expect("a HUTUBS measured file name carries a subject id")
            .to_string();
        let pick = resolve_measured_subject(&measured_settings(&dir, &id))
            .expect("the chosen subject loads");
        assert_eq!(pick.subject.id, id);
        assert_eq!(pick.path, first);
        assert_eq!(
            pick.subject,
            HutubsSubset::read_subject(&first).expect("read the subject directly"),
            "the pick must be the file's own measured set"
        );
    }

    // -- H5c: head SOFA -> HUTUBS match -----------------------------------

    /// The head SOFA is matched by its `ListenerShortName` and its `ppNN`
    /// file name; an unpadded number normalizes to the catalog's two digits.
    #[test]
    fn a_head_sofa_is_matched_by_listener_name_and_file_prefix() {
        let dir = TempDir::new("head-match");
        let good = dir.path().join("pp52_HRIRs_measured.sofa");
        write_measured_sofa(&good, "pp52");
        let matched = match_head_subject(&good).expect("pp52 matches");
        assert_eq!(matched.id, "pp52");
        assert!(matched.from_listener);

        let unpadded = dir.path().join("pp8_HRIRs_measured.sofa");
        write_measured_sofa(&unpadded, "pp08");
        assert_eq!(
            match_head_subject(&unpadded).expect("pp8 normalizes").id,
            "pp08"
        );

        let listener_only = dir.path().join("operator_head.sofa");
        write_measured_sofa(&listener_only, "pp36");
        let matched = match_head_subject(&listener_only).expect("listener name matches");
        assert_eq!(matched.id, "pp36");
        assert!(matched.from_listener);

        // The published HUTUBS files spell subjects 1–9 without the pad
        // (`pp8_HRIRs_measured.sofa` has ListenerShortName `pp8`); the match
        // normalizes both sides to `pp08`.
        let unpadded = dir.path().join("operator_pp8_head.sofa");
        write_measured_sofa(&unpadded, "pp8");
        let matched = match_head_subject(&unpadded).expect("an unpadded listener name normalizes");
        assert_eq!(matched.id, "pp08");
        assert!(matched.from_listener);
    }

    /// A file name id and a ListenerShortName that disagree are refused with
    /// both ids named. The sabotage leg
    /// `ABRAS_SABOTAGE_HEAD_ID_IGNORE_LISTENER=1` ignores the listener name,
    /// so this test goes red.
    #[test]
    fn a_head_sofa_whose_name_and_listener_id_disagree_is_refused() {
        let dir = TempDir::new("head-mismatch");
        let path = dir.path().join("pp52_HRIRs_measured.sofa");
        write_measured_sofa(&path, "pp61");
        let error = match_head_subject(&path).unwrap_err();
        assert!(error.contains("pp52"), "{error}");
        assert!(error.contains("pp61"), "{error}");
        assert!(error.contains("refusing"), "{error}");
    }

    /// A SOFA with no `ppNN` id anywhere, or one that cannot be read, is a
    /// typed refusal; nothing is offered for download.
    #[test]
    fn a_head_sofa_without_a_hutubs_id_is_refused_typed() {
        let dir = TempDir::new("head-no-id");
        let custom = dir.path().join("custom_head.sofa");
        write_measured_sofa(&custom, "sofa-S1");
        let error = match_head_subject(&custom).unwrap_err();
        assert!(error.contains("no HUTUBS"), "{error}");
        assert!(error.contains("sofa-S1"), "{error}");

        let corrupt = dir.path().join("pp52_HRIRs_measured.sofa");
        std::fs::write(&corrupt, b"not a SOFA file").expect("write the corrupt file");
        let error = match_head_subject(&corrupt).unwrap_err();
        assert!(error.contains("cannot be read"), "{error}");
    }

    /// The listing state machine is derived, not stored: a running job always
    /// reads Loading, and a finished result reads Ready or Failed.
    #[test]
    fn the_listing_state_machine_is_idle_loading_ready_or_failed() {
        let ready: Result<(), String> = Ok(());
        let failed: Result<(), String> = Err("offline".to_string());
        assert_eq!(load_state::<()>(false, None), LoadState::Idle);
        assert_eq!(load_state::<()>(true, None), LoadState::Loading);
        assert_eq!(load_state(true, Some(&ready)), LoadState::Loading);
        assert_eq!(load_state(false, Some(&ready)), LoadState::Ready);
        assert_eq!(load_state(false, Some(&failed)), LoadState::Failed);
    }

    /// The operator's published-name measured sets are found even though the
    /// subset loader wants the `_uncompressed` spelling, and promoting one
    /// copies the bytes without ever overwriting an existing file.
    #[test]
    fn a_local_hutubs_set_is_found_under_both_names_and_promoted_safely() {
        let dir = TempDir::new("hutubs-local");
        let published = dir.file("pp52_HRIRs_measured.sofa", b"measured");
        let found = local_hutubs_file(dir.path(), "pp52").expect("the published name is found");
        assert_eq!(found, published);
        assert!(!is_loader_name(&found));

        let promoted = promote_hutubs_file(&found, "pp52").expect("copy to the loader name");
        assert_eq!(
            promoted.file_name().and_then(std::ffi::OsStr::to_str),
            Some("pp52_HRIRs_measured_uncompressed.sofa")
        );
        assert_eq!(std::fs::read(&promoted).expect("read"), b"measured");
        assert!(
            local_hutubs_file(dir.path(), "pp52").is_some_and(|path| is_loader_name(&path)),
            "the loader spelling must win once it exists"
        );
        let error = promote_hutubs_file(&found, "pp52").unwrap_err();
        assert!(error.contains("refusing to overwrite"), "{error}");

        let published8 = dir.file("pp8_HRIRs_measured.sofa", b"measured8");
        let promoted8 = promote_hutubs_file(&published8, "pp08").expect("pp08 normalizes");
        assert_eq!(
            promoted8.file_name().and_then(std::ffi::OsStr::to_str),
            Some("pp8_HRIRs_measured_uncompressed.sofa"),
            "the published stem is unpadded"
        );
    }

    /// The browser starts with no catalog data: the UI never invents a source
    /// list or a downloaded result before a worker reports one.
    #[test]
    fn the_autoeq_browser_starts_empty_and_never_fabricates_a_listing() {
        let browser = AutoEqBrowser::default();
        assert!(browser.sources.is_none());
        assert!(browser.trees.is_empty());
        assert!(browser.selected.is_none());
        assert!(browser.checked.is_empty());
        assert!(browser.curl.is_none());
        assert!(browser.take_download().is_none());
        assert!(!browser.download_job.is_running());
    }

    fn autoeq_model_entry(model: &str, source: &str) -> net::ModelEntry {
        net::ModelEntry {
            source: source.to_string(),
            form_factor: "over-ear".to_string(),
            model: model.to_string(),
            dir: format!("over-ear/{model}"),
            eq_path: format!("over-ear/{model}/{model} ParametricEQ.txt"),
            csv_path: Some(format!("over-ear/{model}/{model}.csv")),
            source_ref: "fixture-tree-sha".to_string(),
        }
    }

    /// A checked model whose raw-measurement listing failed or named no file
    /// must keep a red/offline status row. The pre-fix `selection_refs` dropped
    /// it at `if let Some(Ok(listing))`, so the checked model vanished from the
    /// bake-status table without a row.
    #[test]
    fn a_checked_model_with_a_failed_or_empty_raw_listing_keeps_its_red_row() {
        let mut browser = AutoEqBrowser::default();
        let failed = autoeq_model_entry("Sennheiser HD 600", "oratory1990");
        let empty = autoeq_model_entry("Sennheiser HD 650", "crinacle");
        browser.measurements.insert(
            failed.source.clone(),
            Err("HTTP 500 from the raw measurement index".to_string()),
        );
        browser.measurements.insert(
            empty.source.clone(),
            Ok(net::Listing {
                value: net::MeasurementListing {
                    entries: Vec::new(),
                    source_ref: "fixture-tree-sha".to_string(),
                    truncated: false,
                    index_note: None,
                },
                fetched_at_unix: 0,
                stale: None,
            }),
        );

        browser.start_catalogue_ensemble(vec![failed.clone(), empty.clone()]);

        assert!(matches!(
            browser.rig_refusal,
            Some(eq_status::RigRefusal::NoMeasurements)
        ));
        assert_eq!(
            browser.statuses.len(),
            2,
            "neither checked model may vanish when its listing cannot name a file"
        );
        for (row, entry) in browser.statuses.iter().zip([&failed, &empty]) {
            assert_eq!(row.label, format!("{} · {}", entry.model, entry.source));
            assert!(row.included, "a checked model stays included");
            assert!(!row.online, "a missing listing is offline");
            assert_eq!(row.status().color, eq_status::StatusColor::Red);
            assert_eq!(row.status().reach, eq_status::Reach::Offline);
            assert!(
                row.detail.contains("AutoEq measurement CSV"),
                "the row names the format it needs: {}",
                row.detail
            );
        }
        assert!(
            browser.statuses[0].detail.contains("HTTP 500"),
            "the failed listing's reason is shown: {}",
            browser.statuses[0].detail
        );
        assert!(
            browser.statuses[1].detail.contains("names no file"),
            "an empty listing is named, not treated as no selection: {}",
            browser.statuses[1].detail
        );
    }
}
