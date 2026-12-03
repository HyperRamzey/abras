//! HUD telemetry: only values the running program can actually produce.
//!
//! Every row carries its provenance and the freshness of the value, both shown
//! next to the number:
//!
//! * [`Source::Report`] — measured by the render that just finished, out of its
//!   [`abras_core::pipeline::Report`].
//! * [`Source::Settings`] — the current configuration, not a measurement.
//! * [`Source::Cuda`] — a live device query or the SASS audit state.
//! * [`Source::Stage`] — a `abras_core::cuda_report` stage record: whether the
//!   stage ran on the GPU or on the CPU fallback, accumulated since process start.
//! * [`Source::Probe`] — a model self-test taken in-process by a core API: the
//!   BEZ2018a cochlea `zbc::rate_neurogram` run on the defined 1 kHz / 65 dB SPL /
//!   100 ms probe. It is not programme-audio analysis; that is
//!   `abras-verify --audit-cochlea <wav>`.
//! * [`Source::Ab`] — the last LUFS-matched A/B run in this window.
//! * [`Source::Session`] — live session state: the BALD personalizer posterior.
//! * [`Source::Unavailable`] — the value does not exist on this path. The row
//!   says why; it never prints a zero, a placeholder, or a number from nowhere.
//!
//! Three metrics stay deliberately in the last category, with the reason on the
//! row: the externalization score (needs an HRIR/BRIR pair, which the render
//! report does not carry), the localization error (needs features from a loaded
//! HRTF set), and the head-mesh remesh budget (only `abras-scan` Stage 4b produces
//! a `RemeshBudgetReport`; the GUI render path builds the BEM solver from the
//! repaired mesh without running the adaptive remesher).

use std::sync::{Arc, Mutex};
use std::time::Instant;

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::cochlea::{Neurogram, PersonalizationSession, compute_neurogram};
use abras_core::cuda_report::Summary as CudaStageSummary;
use abras_core::limiter::Report as LimiterReport;
use abras_core::loudness::LoudnessReport;
use abras_core::mask::{Speaker, format_layout, format_mask_hex};
use abras_core::pipeline::Report;
use abras_core::tp::Ratio;
use abras_core::transducer::TransducerAssessment;

use crate::ab::{AbReport, MATCH_UNAVAILABLE};

/// Where a row's value came from. `Unavailable` is a value in its own right:
/// the metric does not exist here, and the row says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Measured by the render and carried in its report.
    Report,
    /// The current configuration, not a measurement.
    Settings,
    /// A live device query or audit state.
    Cuda,
    /// A `cuda_report` stage record accumulated since process start.
    Stage,
    /// A core-API measurement taken in-process (the cochlea probe).
    Probe,
    /// The last LUFS-matched A/B run in this window.
    Ab,
    /// Live session state (the BALD personalizer posterior).
    Session,
    /// Does not exist on this path.
    Unavailable,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::Report => "render report",
            Source::Settings => "config",
            Source::Cuda => "live device",
            Source::Stage => "cuda_report stage",
            Source::Probe => "zbc probe",
            Source::Ab => "A/B render",
            Source::Session => "live session",
            Source::Unavailable => "not available",
        }
    }

    /// How old a value with this provenance is, in words. Unavailable rows carry
    /// no freshness: there is no measurement to date.
    fn freshness(self) -> &'static str {
        match self {
            Source::Report => "this render",
            Source::Settings => "current configuration",
            Source::Cuda => "this session",
            Source::Stage => "since process start",
            Source::Probe => "this session",
            Source::Ab => "last A/B run this window",
            Source::Session => "live session",
            Source::Unavailable => "",
        }
    }

    pub fn is_unavailable(self) -> bool {
        matches!(self, Source::Unavailable)
    }
}

/// One telemetry line.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub label: &'static str,
    pub value: String,
    pub source: Source,
    /// When the value was measured, in words. Empty for unavailable rows.
    pub freshness: String,
}

/// A HUD entry: a section heading, or a row under one.
#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    Section(&'static str),
    Row(Row),
}

/// What the compute rows need. Assembled in `main.rs` from the existing
/// `CudaDeviceDetail`/audit state so this module stays testable without a GPU.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CudaInfo {
    pub compiled_in: bool,
    pub device: Option<DeviceInfo>,
    /// `CudaTensorPrecision::as_str()` of the requested precision.
    pub precision: String,
    pub sass_running: bool,
    pub sass_ok: Option<bool>,
    pub sass_lines: usize,
    /// The audit output contains the `0 FMA` contract line for a passing run.
    /// `None` when the audit has not run.
    pub sass_zero_fma: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub sm_arch: String,
    pub cc: (i32, i32),
}

/// The report fields the HUD reads, lifted out of `pipeline::Report` so the
/// formatting can be tested without constructing a whole render.
#[derive(Clone, Copy, Debug)]
pub struct ReportView<'a> {
    pub renderer: &'a str,
    /// The full 18-position order actually rendered; unlike `Report::order`,
    /// heights are not projected away.
    pub order_speakers: &'a [Speaker],
    pub mask: u32,
    pub frames: u64,
    pub true_peak_dbtp: f64,
    pub true_peak_ratio: Ratio,
    pub sample_peak_dbfs: Option<f64>,
    pub rms_dbfs: Option<f64>,
    pub loudness: Option<LoudnessReport>,
    pub limiter: Option<LimiterReport>,
    pub transducer: Option<&'a TransducerAssessment>,
}

impl<'a> ReportView<'a> {
    pub fn from_report(r: &'a Report) -> Self {
        Self {
            renderer: &r.renderer,
            order_speakers: &r.order_speakers,
            mask: r.mask,
            frames: r.frames,
            true_peak_dbtp: r.true_peak_dbtp,
            true_peak_ratio: r.true_peak_ratio,
            sample_peak_dbfs: max_of(&r.sample_peak_dbfs),
            rms_dbfs: max_of(&r.rms_dbfs),
            loudness: r.loudness,
            limiter: r.limiter,
            transducer: r.transducer.as_ref(),
        }
    }
}

/// The loudest channel, or `None` when the report has no channels. `f64::max`
/// propagates the non-NaN operand, so a single NaN cannot poison the row.
fn max_of(v: &[f64]) -> Option<f64> {
    v.iter().copied().reduce(f64::max)
}

// ============================================================================
// CUDA stage accounting
// ============================================================================

/// Stage names every render in this workspace can record, with display labels.
///
/// The order is the order they appear in the HUD. A stage that did not run in
/// this process is reported as unavailable rather than omitted: the row exists
/// so its absence is visible.
pub const KNOWN_STAGES: [(&str, &str); 12] = [
    ("bem-head-mesh", "Head-mesh BEM"),
    ("bem-solid-angle", "BEM solid angle"),
    ("bem-matvec", "BEM mat-vec"),
    ("ntt", "Number-theoretic transform"),
    ("fft", "FFT"),
    ("fdtd", "FDTD room"),
    ("raytrace-hoa", "Ray-traced HOA"),
    ("raytrace-hoa-bands", "Ray-traced HOA (bands)"),
    ("ozaki2", "Ozaki-II"),
    ("ozaki2-optq", "Ozaki-II optimal-Q"),
    ("ozaki2-optq-fp8", "Ozaki-II optimal-Q FP8"),
    ("ozaki2-optq-fp4", "Ozaki-II optimal-Q FP4"),
];

/// Which processor a stage's calls ran on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageDevice {
    Gpu,
    CpuFallback,
    Mixed,
}

/// One parsed `cuda_report` stage line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageRow {
    pub stage: String,
    pub gpu_calls: usize,
    pub cpu_calls: usize,
    /// First non-empty detail the recorder kept: a GPU precision tag or the
    /// first fallback reason.
    pub detail: String,
}

impl StageRow {
    /// `None` only if a parsed line recorded neither kind of call, which the
    /// recorder does not emit.
    pub fn device(&self) -> Option<StageDevice> {
        match (self.gpu_calls, self.cpu_calls) {
            (0, 0) => None,
            (_, 0) => Some(StageDevice::Gpu),
            (0, _) => Some(StageDevice::CpuFallback),
            _ => Some(StageDevice::Mixed),
        }
    }
}

/// Snapshot of the process-wide stage report, parsed into rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageReport {
    pub stages: Vec<StageRow>,
    /// Lines the parser did not recognize, kept verbatim.
    pub unparsed: Vec<String>,
    pub gpu_stages: usize,
    pub cpu_fallback_stages: usize,
    pub init_error: Option<String>,
}

impl StageReport {
    pub fn from_summary(s: &CudaStageSummary) -> Self {
        let mut out = Self {
            gpu_stages: s.gpu_stages,
            cpu_fallback_stages: s.cpu_fallback_stages,
            init_error: s.init_error.clone(),
            ..Self::default()
        };
        for line in &s.lines {
            match parse_stage_line(line) {
                Some(row) => out.stages.push(row),
                None => out.unparsed.push(line.clone()),
            }
        }
        out
    }

    pub fn find(&self, stage: &str) -> Option<&StageRow> {
        self.stages.iter().find(|r| r.stage == stage)
    }
}

/// Parse one line of the format `cuda_report::summary()` produces:
///
/// * `stage {name}: GPU ({n} call(s); {detail})`
/// * `stage {name}: CPU fallback ({n} call(s); {detail})`
/// * `stage {name}: GPU ({n} call(s)) + CPU fallback ({m} call(s); {detail})`
///
/// The detail is free text and may itself contain `)`; the closing parenthesis
/// the recorder appends is stripped from the end, not the first one found.
pub fn parse_stage_line(line: &str) -> Option<StageRow> {
    let rest = line.strip_prefix("stage ")?;
    let (stage, body) = rest.split_once(": ")?;
    let mut row = StageRow {
        stage: stage.to_string(),
        gpu_calls: 0,
        cpu_calls: 0,
        detail: String::new(),
    };
    if let Some(after) = body.strip_prefix("GPU (") {
        if let Some((gpu, cpu_part)) = after.split_once(") + CPU fallback (") {
            let (g, _) = parse_call(gpu)?;
            let (c, detail) = parse_call(cpu_part.strip_suffix(')')?)?;
            row.gpu_calls = g;
            row.cpu_calls = c;
            row.detail = detail;
            return Some(row);
        }
        let (g, detail) = parse_call(after.strip_suffix(')')?)?;
        row.gpu_calls = g;
        row.detail = detail;
        return Some(row);
    }
    if let Some(after) = body.strip_prefix("CPU fallback (") {
        let (c, detail) = parse_call(after.strip_suffix(')')?)?;
        row.cpu_calls = c;
        row.detail = detail;
        return Some(row);
    }
    None
}

/// Parse `N call(s)` optionally followed by `; detail`.
fn parse_call(inner: &str) -> Option<(usize, String)> {
    let (count, rest) = inner.split_once(" call(s)")?;
    let count: usize = count.trim().parse().ok()?;
    let detail = rest.strip_prefix("; ").unwrap_or(rest).to_string();
    Some((count, detail))
}

fn stage_value(s: &StageRow) -> String {
    let detail = if s.detail.is_empty() {
        String::new()
    } else {
        format!(" · {}", s.detail)
    };
    match s.device() {
        Some(StageDevice::Gpu) => format!("GPU · {} call(s){detail}", s.gpu_calls),
        Some(StageDevice::CpuFallback) => {
            format!("CPU fallback · {} call(s){detail}", s.cpu_calls)
        }
        Some(StageDevice::Mixed) => format!(
            "GPU {} call(s) + CPU fallback {} call(s){detail}",
            s.gpu_calls, s.cpu_calls
        ),
        None => "not available — no calls recorded".to_string(),
    }
}

// ============================================================================
// BEZ2018a cochlea probe
// ============================================================================

/// Sample rate the probe signal is synthesized at.
pub const PROBE_SAMPLE_RATE: u32 = 48_000;
/// Probe duration. 100 ms matches the signal `abras-verify`'s cochlea check uses.
pub const PROBE_DURATION_MS: f64 = 100.0;
/// Probe tone frequency.
pub const PROBE_TONE_HZ: f64 = 1_000.0;
/// Probe level in dB SPL (RMS), the level the ZBC model is calibrated around.
pub const PROBE_SPL_DB: f64 = 65.0;
/// Cochlear channels, matching `abras-verify`'s 24-CF neurogram.
pub const PROBE_CHANNELS: usize = 24;

/// Reduction of one neurogram, in the units the core API returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CochleaProbe {
    /// Mean instantaneous discharge rate over every channel and frame, sp/s.
    pub mean_rate_sp_s: f64,
    /// Largest single channel/frame rate, sp/s.
    pub peak_rate_sp_s: f64,
    /// Expected spike count over the analysed window: `Σ rate · frame_s`.
    pub spike_count: u64,
    pub channels: usize,
    pub frames: usize,
    pub frame_ms: f64,
}

/// A 1 kHz tone at [`PROBE_SPL_DB`] dB SPL, returned in Pa (the unit
/// `zbc::rate_neurogram` documents: one unit = 1 Pa). The amplitude is the
/// peak of a sine whose RMS is the stated SPL.
pub fn probe_signal() -> Vec<f64> {
    let n = (PROBE_SAMPLE_RATE as f64 * PROBE_DURATION_MS / 1_000.0).round() as usize;
    let rms_pa = 20e-6 * 10.0_f64.powf(PROBE_SPL_DB / 20.0);
    let peak_pa = rms_pa * std::f64::consts::SQRT_2;
    let w = 2.0 * std::f64::consts::PI * PROBE_TONE_HZ;
    (0..n)
        .map(|i| {
            let t = i as f64 / PROBE_SAMPLE_RATE as f64;
            peak_pa * (w * t).sin()
        })
        .collect()
}

/// Reduce a [`Neurogram`] to the HUD's numbers. `None` when the API returned no
/// usable rate: an empty matrix or a non-finite entry is not turned into zero.
pub fn summarize_neurogram(ng: &Neurogram) -> Option<CochleaProbe> {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    let mut peak = f64::NEG_INFINITY;
    for row in &ng.rates {
        for &rate in row {
            if rate.is_finite() {
                sum += rate;
                count += 1;
                peak = peak.max(rate);
            }
        }
    }
    if count == 0 || !peak.is_finite() || !sum.is_finite() {
        return None;
    }
    let frame_s = ng.frame_ms * 1e-3;
    let spike_count = (sum * frame_s).round().max(0.0) as u64;
    Some(CochleaProbe {
        mean_rate_sp_s: sum / count as f64,
        peak_rate_sp_s: peak,
        spike_count,
        channels: ng.rates.len(),
        frames: ng.rates.first().map_or(0, |r| r.len()),
        frame_ms: ng.frame_ms,
    })
}

/// Run the core model on the defined probe and reduce it. `None` when the model
/// returned nothing usable.
pub fn run_cochlea_probe() -> Option<CochleaProbe> {
    let x = probe_signal();
    let ng = compute_neurogram(&x, PROBE_SAMPLE_RATE, PROBE_CHANNELS);
    summarize_neurogram(&ng)
}

/// Background probe state. The model takes long enough that running it on the
/// UI thread would stall the first frame, so it runs once on a worker thread,
/// the way the CUDA hardware probe does. The HUD shows no number until the
/// result lands.
#[derive(Clone, Debug, Default)]
pub struct ProbeSlot {
    pub running: bool,
    pub result: Option<CochleaProbe>,
    pub error: Option<String>,
    pub completed_at: Option<Instant>,
}

impl ProbeSlot {
    pub fn shared() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self::default()))
    }

    /// Start the probe if it has not run and is not running. Idempotent.
    pub fn start(slot: &Arc<Mutex<Self>>) {
        {
            let mut guard = match slot.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.running || guard.result.is_some() {
                return;
            }
            guard.running = true;
        }
        let slot = Arc::clone(slot);
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_cochlea_probe));
            let mut guard = match slot.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.running = false;
            match outcome {
                Ok(Some(probe)) => {
                    guard.result = Some(probe);
                    guard.completed_at = Some(Instant::now());
                }
                Ok(None) => {
                    guard.error =
                        Some("the model returned an empty or non-finite neurogram".to_string())
                }
                Err(_) => guard.error = Some("the model panicked".to_string()),
            }
        });
    }

    /// Read the slot without blocking the caller on a poisoned lock.
    pub fn snapshot(slot: &Arc<Mutex<Self>>) -> Self {
        match slot.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

// ============================================================================
// A/B and personalization
// ============================================================================

/// The measured numbers of the last A/B run, lifted out of [`AbReport`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbSummary {
    pub processed_lufs: Option<f64>,
    pub bypass_lufs: Option<f64>,
    pub match_gain_db: Option<f64>,
    pub residual_db: Option<f64>,
}

impl AbSummary {
    pub fn from_report(r: &AbReport) -> Self {
        Self {
            processed_lufs: r.processed.lufs,
            bypass_lufs: r.bypass.lufs,
            match_gain_db: r.match_gain_db,
            residual_db: r.residual_db,
        }
    }
}

/// The live BALD personalizer posterior, copied out of the session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonalizerSummary {
    pub trial: usize,
    pub confidence: f64,
    pub entropy_bits: f64,
    pub head_radius_m: f64,
    pub torso_height_m: f64,
    pub pinna_shelf_db: f64,
}

impl PersonalizerSummary {
    pub fn from_session(s: &PersonalizationSession) -> Self {
        let mean = s.posterior_mean();
        Self {
            trial: s.trial,
            confidence: s.confidence(),
            entropy_bits: s.entropy_bits(),
            head_radius_m: mean.head_radius_m,
            torso_height_m: mean.torso_height_m,
            pinna_shelf_db: mean.pinna_shelf_db,
        }
    }
}

/// Everything the HUD reads that is not the render report, the atmosphere or
/// the CUDA device info. Defaults are "nothing has run yet", which every row
/// reports honestly.
#[derive(Clone, Debug, Default)]
pub struct Live {
    pub stages: StageReport,
    pub probe: ProbeSlot,
    /// `None` = no A/B run in this window; `Some(Err)` = the last run failed.
    pub ab: Option<Result<AbSummary, String>>,
    pub personalizer: Option<PersonalizerSummary>,
    /// The last telemetry snapshot from a connected `abras-pipewire` daemon.
    /// `None` = no live daemon; the GUI then shows no live numbers at all.
    pub daemon: Option<crate::ipc::DaemonState>,
}

// ============================================================================
// Row builders
// ============================================================================

pub const NO_REPORT: &str = "not available — no render has completed in this window";
pub const NO_LOUDNESS: &str = "not available — this render produced no loudness report";
pub const NO_AB: &str = "not available — no A/B render has completed in this window";
pub const EXTERNALIZATION_UNAVAILABLE: &str = "not available — the Baumgartner–Majdak model needs a stereo HRIR/BRIR pair; the GUI \
     render report carries no IR samples. Run `abras-verify --audit-cochlea <wav>` or load a \
     SOFA file to supply them";
pub const LOCALIZATION_UNAVAILABLE: &str = "not available — localization.rs scores feature vectors extracted from a measured HRTF set; \
     this session has no HRTF dataset loaded. Run `abras-verify --group localization`";
pub const REMESH_UNAVAILABLE: &str = "not available — the GUI render path builds the FmmBemSolver from the repaired head mesh \
     without the adaptive remesher; RemeshBudgetReport is produced only by abras-scan Stage 4b";

fn row_with(label: &'static str, value: String, source: Source, freshness: String) -> Entry {
    Entry::Row(Row {
        label,
        value,
        source,
        freshness,
    })
}

fn row(label: &'static str, value: String, source: Source) -> Entry {
    row_with(label, value, source, source.freshness().to_string())
}

fn unavailable(label: &'static str) -> Entry {
    row(label, NO_LOUDNESS.to_string(), Source::Unavailable)
}

fn lufs(label: &'static str, v: Option<f64>) -> Entry {
    match v {
        Some(x) => row(label, format!("{x:+.1} LUFS"), Source::Report),
        None => unavailable(label),
    }
}

fn lu(label: &'static str, v: Option<f64>) -> Entry {
    match v {
        Some(x) => row(label, format!("{x:.1} LU"), Source::Report),
        None => unavailable(label),
    }
}

fn db(label: &'static str, v: Option<f64>) -> Entry {
    match v {
        Some(x) => row(label, format!("{x:+.1} dB"), Source::Report),
        None => unavailable(label),
    }
}

fn db_max(label: &'static str, v: Option<f64>) -> Entry {
    match v {
        Some(x) => row(label, format!("{x:+.2} dB"), Source::Report),
        None => row(
            label,
            "not available — the report has no channels".to_string(),
            Source::Unavailable,
        ),
    }
}

/// The two stage reductions a limiter report measured, as (label, value).
///
/// `transient_reduction_db` is the fast stage's own largest reduction and
/// `release_reduction_db` the slow stage's, both on delivered frames; crossing
/// them would report the slow stage's work under the fast stage's name.
/// Test-only `ABRAS_SABOTAGE_HUD_LIMITER_STAGE_SWAP=1` crosses the two values,
/// so a test pinning each reduction to its own stage goes red.
fn limiter_stage_rows(l: &LimiterReport) -> [(&'static str, String); 2] {
    fn swap_sabotage() -> bool {
        #[cfg(test)]
        {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                matches!(
                    std::env::var("ABRAS_SABOTAGE_HUD_LIMITER_STAGE_SWAP")
                        .ok()
                        .as_deref(),
                    Some("1") | Some("true")
                )
            })
        }
        #[cfg(not(test))]
        {
            false
        }
    }
    let (transient, release) = if swap_sabotage() {
        (l.release_reduction_db, l.transient_reduction_db)
    } else {
        (l.transient_reduction_db, l.release_reduction_db)
    };
    [
        ("Transient stage", format!("{transient:.2} dB")),
        ("Release stage", format!("{release:.2} dB")),
    ]
}

/// One LUFS row with an explicit provenance, for the A/B sides.
fn lufs_from(label: &'static str, v: Option<f64>, source: Source) -> Entry {
    match v {
        Some(x) if x.is_finite() => row(label, format!("{x:+.1} LUFS"), source),
        _ => row(
            label,
            "not available — this side has no integrated loudness".to_string(),
            Source::Unavailable,
        ),
    }
}

fn push_probe_rows(out: &mut Vec<Entry>, slot: &ProbeSlot) {
    let freshness = match slot.completed_at {
        Some(t) => format!("computed {:.0} s ago", t.elapsed().as_secs_f64()),
        None => "this session".to_string(),
    };
    match slot.result {
        Some(p) if p.mean_rate_sp_s.is_finite() && p.peak_rate_sp_s.is_finite() => {
            out.push(row_with(
                "Cochlea model probe: spike rate",
                format!("{:.1} sp/s mean", p.mean_rate_sp_s),
                Source::Probe,
                freshness.clone(),
            ));
            out.push(row_with(
                "Cochlea model probe: (peak)",
                format!("{:.1} sp/s", p.peak_rate_sp_s),
                Source::Probe,
                freshness.clone(),
            ));
            out.push(row_with(
                "Cochlea model probe: count",
                format!(
                    "{} spikes · {} ch × {} frames @ {:.0} ms",
                    p.spike_count, p.channels, p.frames, p.frame_ms
                ),
                Source::Probe,
                freshness,
            ));
        }
        Some(_) => push_probe_reason(
            out,
            "not available — the probe reduction was not finite".to_string(),
        ),
        None if slot.running => out.push(row(
            "Cochlea model probe: spike rate",
            "computing… (background probe)".to_string(),
            Source::Probe,
        )),
        None => match &slot.error {
            Some(e) => push_probe_reason(out, format!("not available — the probe failed: {e}")),
            None => push_probe_reason(out, "not available — the probe has not run".to_string()),
        },
    }
}

fn push_probe_reason(out: &mut Vec<Entry>, reason: String) {
    for label in [
        "Cochlea model probe: spike rate",
        "Cochlea model probe: (peak)",
        "Cochlea model probe: count",
    ] {
        out.push(row(label, reason.clone(), Source::Unavailable));
    }
}

fn push_ab_rows(out: &mut Vec<Entry>, ab: &Option<Result<AbSummary, String>>) {
    out.push(Entry::Section("A/B loudness match"));
    match ab {
        None => out.push(row("A/B residual", NO_AB.to_string(), Source::Unavailable)),
        Some(Err(e)) => out.push(row(
            "A/B residual",
            format!("not available — the last A/B run failed: {e}"),
            Source::Unavailable,
        )),
        Some(Ok(s)) => {
            out.push(lufs_from("A (processed)", s.processed_lufs, Source::Ab));
            out.push(lufs_from("B (bypass)", s.bypass_lufs, Source::Ab));
            match s.match_gain_db {
                Some(g) if g.is_finite() => {
                    out.push(row("Match gain", format!("{g:+.3} dB"), Source::Ab))
                }
                _ => out.push(row(
                    "Match gain",
                    MATCH_UNAVAILABLE.to_string(),
                    Source::Unavailable,
                )),
            }
            match s.residual_db {
                Some(r) if r.is_finite() => {
                    out.push(row("Residual", format!("{r:+.3} dB"), Source::Ab))
                }
                _ => out.push(row(
                    "Residual",
                    MATCH_UNAVAILABLE.to_string(),
                    Source::Unavailable,
                )),
            }
        }
    }
}

/// A sample count with its duration when the graph rate is known. A zero rate
/// means the daemon has not negotiated a graph yet, so only the count is real.
fn samples_ms(samples: u64, rate: u32) -> String {
    if rate == 0 {
        format!("{samples} samples")
    } else {
        format!(
            "{samples} samples ({:.3} ms)",
            1000.0 * samples as f64 / f64::from(rate)
        )
    }
}

/// Live daemon telemetry. Every value comes from the IPC snapshot; a missing
/// daemon produces one explicit "not connected" row, never zeros.
fn push_daemon_rows(out: &mut Vec<Entry>, daemon: &Option<crate::ipc::DaemonState>) {
    use crate::ab::peak_dbfs;
    out.push(Entry::Section("Live daemon (IPC)"));
    let Some(state) = daemon else {
        out.push(row(
            "Control socket",
            "not available — no live daemon; start `abras-pipewire --connect`".to_string(),
            Source::Unavailable,
        ));
        return;
    };
    out.push(row(
        "A/B side",
        match state.ab_side {
            crate::ipc::AbSide::A => "A (binaural render, unity)".to_string(),
            crate::ipc::AbSide::B => {
                // The gain B actually runs at is the automatic match (0 until
                // measured) plus the manual trim, clamped exactly like the
                // daemon's total gain in `abras-pipewire/src/run.rs`; the trim
                // applies even before the match fills.
                let auto = state.level_match_db.filter(|db| db.is_finite());
                let applied = (auto.unwrap_or(0.0) + state.match_gain_db)
                    .clamp(-crate::ipc::MAX_GAIN_DB, crate::ipc::MAX_GAIN_DB);
                match (auto, state.match_gain_db) {
                    (Some(_), _) => format!("B (dry bypass, {applied:+.2} dB match)"),
                    (None, trim) if trim != 0.0 => {
                        format!("B (dry bypass, trim {trim:+.2} dB, auto pending)")
                    }
                    _ => "B (dry bypass, match pending)".to_string(),
                }
            }
        },
        Source::Session,
    ));
    out.push(row(
        "Bypass delay",
        samples_ms(state.bypass_delay_samples, state.sample_rate),
        Source::Session,
    ));
    out.push(row(
        "Switch crossfade",
        samples_ms(state.crossfade_samples, state.sample_rate),
        Source::Session,
    ));
    out.push(row(
        "Renderer latency",
        samples_ms(state.latency_samples as u64, state.sample_rate),
        Source::Session,
    ));
    out.push(match state.level_match_db {
        Some(db) if db.is_finite() => {
            let total = db + state.match_gain_db;
            let applied = total.clamp(-crate::ipc::MAX_GAIN_DB, crate::ipc::MAX_GAIN_DB);
            let clamped = if applied == total { "" } else { ", clamped" };
            row(
                "Level match (B)",
                format!(
                    "{applied:+.2} dB applied (auto {db:+.2} + trim {:+.2} dB{clamped}, LUFS A − dry B)",
                    state.match_gain_db
                ),
                Source::Session,
            )
        }
        _ if state.match_gain_db != 0.0 => row(
            "Level match (B)",
            format!(
                "auto pending (needs 25 blocks of A) · trim {:+.2} dB applies",
                state.match_gain_db
            ),
            Source::Session,
        ),
        _ => row(
            "Level match (B)",
            "not measured yet — needs 25 blocks of A".to_string(),
            Source::Unavailable,
        ),
    });
    out.push(row(
        "Rendered blocks",
        format!(
            "{} of {} processed{}",
            state.rendered_blocks,
            state.blocks,
            if state.ab_side == crate::ipc::AbSide::B {
                " (renderer skipped on steady B)"
            } else {
                ""
            }
        ),
        Source::Session,
    ));
    out.push(row(
        "Render",
        format!(
            "{} ({}) · NUPOLA {}",
            state.renderer,
            state.profile,
            if state.nupola_active { "on" } else { "off" }
        ),
        Source::Session,
    ));
    out.push(row(
        "Format errors",
        state.format_errors.to_string(),
        Source::Session,
    ));
    if !crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_TRACKING_HUD") {
        match state.tracking.as_ref() {
            Some(tracking) => {
                // The daemon reports its configured startup freshness window
                // even while unbound (default 250 ms); quote it only when a
                // source is actually bound.
                let window = if tracking.addr.is_empty() {
                    String::new()
                } else {
                    format!(" · stale window {} ms", tracking.stale_ms)
                };
                out.push(row(
                    "Tracking",
                    format!(
                        "{} · {}{} · {} accepted / {} rejected · {} changed · {} stale clears",
                        tracking.source,
                        if tracking.addr.is_empty() {
                            "(not bound)"
                        } else {
                            tracking.addr.as_str()
                        },
                        window,
                        tracking.accepted,
                        tracking.rejected,
                        tracking.changed,
                        tracking.stale_clears,
                    ),
                    Source::Session,
                ));
                let confidence = tracking
                    .confidence
                    .map_or_else(|| "n/a".to_string(), |value| format!("{value:.2}"));
                let mut ready = Vec::new();
                if tracking.ready.bound {
                    ready.push("bound");
                }
                if tracking.ready.plus_renderer {
                    ready.push("plus");
                }
                if tracking.ready.room {
                    ready.push("room");
                }
                if tracking.ready.rate_48k {
                    ready.push("48k");
                }
                out.push(row(
                    "Tracking health",
                    format!(
                        "stage {} · {} {} · confidence {} · {} outliers / {} speed / {} low-conf / {} submit · ready {}",
                        tracking.stage,
                        tracking.transport.as_deref().unwrap_or("unbound"),
                        if tracking.connected { "up" } else { "down" },
                        confidence,
                        tracking.outliers,
                        tracking.speed_rejected,
                        tracking.low_confidence,
                        tracking.submit_errors,
                        if ready.is_empty() {
                            "none".to_string()
                        } else {
                            ready.join("+")
                        },
                    ),
                    Source::Session,
                ))
            }
            None => out.push(row(
                "Tracking",
                "not reported by this daemon".to_string(),
                Source::Unavailable,
            )),
        }
        out.push(row(
            "Pose (rendering)",
            format!(
                "yaw {:+.1}° · pitch {:+.1}° · roll {:+.1}° · x/y/z {:.1}/{:.1}/{:.1} cm",
                state.pose.yaw_deg,
                state.pose.pitch_deg,
                state.pose.roll_deg,
                state.pose.x_cm,
                state.pose.y_cm,
                state.pose.z_cm,
            ),
            Source::Session,
        ));
    }
    out.push(row(
        "Graph",
        format!(
            "{} Hz · quantum {} frames",
            state.sample_rate, state.quantum
        ),
        Source::Session,
    ));
    out.push(row(
        "Blocks",
        format!(
            "{} processed · {} in / {} out frames",
            state.blocks, state.input_frames, state.output_frames
        ),
        Source::Session,
    ));
    out.push(row(
        "Ring loss",
        format!(
            "{} overrun / {} underrun frames",
            state.overrun_frames, state.underrun_frames
        ),
        Source::Session,
    ));
    let level = |peak: f64| match peak_dbfs(peak) {
        Some(db) => format!("{db:+.2} dBFS"),
        None => "silence (peak 0)".to_string(),
    };
    out.push(row(
        "Peak L / R",
        format!("{} / {}", level(state.peak_l), level(state.peak_r)),
        Source::Session,
    ));
    out.push(match state.integrated_lufs {
        Some(lufs) if lufs.is_finite() => row(
            "Integrated A (live)",
            format!("{lufs:+.1} LUFS"),
            Source::Session,
        ),
        _ => row(
            "Integrated A (live)",
            "not measured yet — the BS.1770 gate has not filled".to_string(),
            Source::Unavailable,
        ),
    });
    out.push(row(
        "Streams",
        format!(
            "capture {} · playback {}",
            state.capture_state, state.playback_state
        ),
        Source::Session,
    ));
}

fn push_personalizer_rows(out: &mut Vec<Entry>, p: &Option<PersonalizerSummary>) {
    out.push(Entry::Section("Personalization (live session)"));
    match p {
        None => out.push(row(
            "BALD trials",
            "not available — no personalization session is open".to_string(),
            Source::Unavailable,
        )),
        Some(p)
            if p.confidence.is_finite()
                && p.entropy_bits.is_finite()
                && p.head_radius_m.is_finite()
                && p.torso_height_m.is_finite()
                && p.pinna_shelf_db.is_finite() =>
        {
            out.push(row("BALD trials", format!("{}", p.trial), Source::Session));
            out.push(row(
                "Posterior confidence",
                format!("{:.1} %", p.confidence * 100.0),
                Source::Session,
            ));
            out.push(row(
                "Posterior entropy",
                format!("{:.3} bits", p.entropy_bits),
                Source::Session,
            ));
            out.push(row(
                "Posterior mean anatomy",
                format!(
                    "head {:.2} cm · torso {:.2} cm · pinna shelf {:+.2} dB",
                    p.head_radius_m * 100.0,
                    p.torso_height_m * 100.0,
                    p.pinna_shelf_db
                ),
                Source::Session,
            ));
        }
        Some(_) => out.push(row(
            "BALD trials",
            "not available — the posterior returned a non-finite value".to_string(),
            Source::Unavailable,
        )),
    }
}

fn push_stage_rows(out: &mut Vec<Entry>, report: &StageReport) {
    let recorded = report.gpu_stages + report.cpu_fallback_stages;
    if recorded == 0 {
        out.push(row(
            "CUDA stages",
            "not available — no CUDA stage has run in this process".to_string(),
            Source::Unavailable,
        ));
    } else {
        out.push(row(
            "CUDA stages",
            format!(
                "{} GPU · {} CPU fallback (stage names, this process)",
                report.gpu_stages, report.cpu_fallback_stages
            ),
            Source::Stage,
        ));
    }
    for (stage, label) in KNOWN_STAGES {
        match report.find(stage) {
            Some(s) => out.push(row(label, stage_value(s), Source::Stage)),
            None => out.push(row(
                label,
                "not available — this stage did not run in this process".to_string(),
                Source::Unavailable,
            )),
        }
    }
    // A stage the workspace starts recording later must not be hidden.
    for s in &report.stages {
        if !KNOWN_STAGES.iter().any(|(name, _)| *name == s.stage) {
            out.push(row_with(
                "Unlisted CUDA stage",
                format!("{} — {}", s.stage, stage_value(s)),
                Source::Stage,
                Source::Stage.freshness().to_string(),
            ));
        }
    }
    for line in &report.unparsed {
        out.push(row(
            "CUDA report line",
            format!("unparsed — {line}"),
            Source::Stage,
        ));
    }
}

// ============================================================================
// The HUD
// ============================================================================

/// Build the HUD. `last` is the most recent render in this window, `None` until
/// one finishes; `atm` is the configured room air, `cuda` the live device state;
/// `live` carries the stage records, cochlea probe, A/B result and personalizer
/// posterior, all read from the current session.
pub fn rows(
    last: Option<&ReportView<'_>>,
    atm: &AtmosphereCfg,
    cuda: &CudaInfo,
    live: &Live,
) -> Vec<Entry> {
    let mut out = Vec::new();

    out.push(Entry::Section("Loudness & peak"));
    match last {
        None => out.push(row(
            "Render report",
            NO_REPORT.to_string(),
            Source::Unavailable,
        )),
        Some(v) => {
            out.push(row("Renderer", v.renderer.to_string(), Source::Report));
            out.push(row(
                "Output layout",
                format!(
                    "{} · {}",
                    format_layout(v.order_speakers),
                    format_mask_hex(v.mask)
                ),
                Source::Report,
            ));
            out.push(row(
                "True peak",
                format!(
                    "{:+.2} dBTP · {}",
                    v.true_peak_dbtp,
                    v.true_peak_ratio.label()
                ),
                Source::Report,
            ));
            out.push(db_max("Sample peak (max ch)", v.sample_peak_dbfs));
            out.push(db_max("RMS (max ch)", v.rms_dbfs));
            let l = v.loudness;
            out.push(lufs("Integrated", l.and_then(|l| l.integrated_lufs)));
            out.push(lufs("Momentary max", l.and_then(|l| l.momentary_max_lufs)));
            out.push(lufs(
                "Short-term max",
                l.and_then(|l| l.short_term_max_lufs),
            ));
            out.push(lu("LRA", l.and_then(|l| l.lra_lu)));
            out.push(db("PLR", l.and_then(|l| l.plr_db)));
            out.push(match l {
                Some(l) => row(
                    "Correlation",
                    format!("{:+.3}", l.correlation),
                    Source::Report,
                ),
                None => unavailable("Correlation"),
            });
        }
    }

    out.push(Entry::Section("Limiter"));
    match last {
        None => out.push(row("Limiter", NO_REPORT.to_string(), Source::Unavailable)),
        Some(v) => match v.limiter {
            None => out.push(row(
                "Limiter",
                "off — no limiter pass in this render".to_string(),
                Source::Report,
            )),
            Some(l) => {
                let pct = if v.frames > 0 {
                    100.0 * l.engaged_frames as f64 / v.frames as f64
                } else {
                    0.0
                };
                out.push(row(
                    "Engaged",
                    format!("{} / {} frames ({:.1} %)", l.engaged_frames, v.frames, pct),
                    Source::Report,
                ));
                out.push(row(
                    "Max gain reduction",
                    format!("{:.2} dB", l.max_gain_reduction_db),
                    Source::Report,
                ));
                for (label, value) in limiter_stage_rows(&l) {
                    out.push(row(label, value, Source::Report));
                }
                out.push(row(
                    "True peak in → out",
                    format!("{:+.2} → {:+.2} dBTP", l.pre_dbtp, l.post_dbtp),
                    Source::Report,
                ));
                out.push(row(
                    "Ceiling",
                    format!("{:+.2} dBTP", l.ceiling_db),
                    Source::Report,
                ));
                out.push(row(
                    "Guard band",
                    format!("{:.2} dB", l.guard_db),
                    Source::Report,
                ));
                out.push(row(
                    "Lookahead",
                    format!(
                        "{:.1} ms (requested {:.1})",
                        l.effective_lookahead_ms, l.requested_lookahead_ms
                    ),
                    Source::Report,
                ));
                out.push(row(
                    "Latency",
                    format!("{:.3} ms / {} samples", l.latency_ms, l.latency_samples),
                    Source::Report,
                ));
                out.push(row(
                    "Attack / release",
                    format!("{:.1} / {:.1} ms", l.attack_ms, l.release_ms),
                    Source::Report,
                ));
                out.push(row("Style", l.style.label().to_string(), Source::Report));
                out.push(row(
                    "Clip drive",
                    format!("{:+.2} dB", l.clip_drive_db),
                    Source::Report,
                ));
                if l.band_caveat_db != 0.0 {
                    out.push(row(
                        "Band caveat",
                        format!("+{:.2} dB allowed above 0.45 fs", l.band_caveat_db),
                        Source::Report,
                    ));
                }
            }
        },
    }

    out.push(Entry::Section("Transducer (voice coil)"));
    match last {
        None => out.push(row(
            "Assessment",
            NO_REPORT.to_string(),
            Source::Unavailable,
        )),
        Some(v) => match v.transducer {
            None => out.push(row(
                "Assessment",
                "off — no transducer model in this render".to_string(),
                Source::Report,
            )),
            Some(t) => {
                out.push(row("Profile", t.profile.clone(), Source::Report));
                out.push(row(
                    "Peak excursion",
                    format!(
                        "{:.3} mm ({:.1} % Xmax)",
                        t.peak_excursion_mm, t.peak_excursion_pct_xmax
                    ),
                    Source::Report,
                ));
                out.push(row(
                    "Excursion headroom",
                    format!("{:+.1} dB", t.excursion_headroom_db),
                    Source::Report,
                ));
                out.push(row(
                    "Thermal rise",
                    format!("+{:.2} C", t.thermal_rise_c),
                    Source::Report,
                ));
                out.push(row(
                    "Peak power",
                    format!("{:.3} W", t.peak_power_w),
                    Source::Report,
                ));
                out.push(row(
                    "Min Bl/Bl0",
                    format!("{:.3}", t.min_bl_ratio),
                    Source::Report,
                ));
                out.push(row(
                    "Est. nonlinear distortion",
                    format!("{:.2} %", t.est_thd_pct),
                    Source::Report,
                ));
            }
        },
    }

    out.push(Entry::Section("Perceptual"));
    push_probe_rows(&mut out, &live.probe);
    out.push(row(
        "Externalization score",
        EXTERNALIZATION_UNAVAILABLE.to_string(),
        Source::Unavailable,
    ));
    out.push(row(
        "Localization error",
        LOCALIZATION_UNAVAILABLE.to_string(),
        Source::Unavailable,
    ));

    push_ab_rows(&mut out, &live.ab);
    push_daemon_rows(&mut out, &live.daemon);
    push_personalizer_rows(&mut out, &live.personalizer);

    out.push(Entry::Section("Atmosphere (configured, not measured)"));
    out.push(row(
        "Temperature",
        format!("{:.1} C", atm.temp_c),
        Source::Settings,
    ));
    out.push(row(
        "Relative humidity",
        format!("{:.0} %", atm.rh_pct),
        Source::Settings,
    ));
    out.push(row(
        "CO2",
        format!("{:.0} ppm", atm.co2_ppm),
        Source::Settings,
    ));
    out.push(row(
        "Pressure",
        format!("{:.3} kPa", atm.pressure_kpa),
        Source::Settings,
    ));
    out.push(row(
        "Speed of sound",
        format!("{:.2} m/s", atm.speed_of_sound_m_s()),
        Source::Settings,
    ));

    out.push(Entry::Section("Compute"));
    out.push(row(
        "CUDA build",
        if cuda.compiled_in {
            "compiled in".to_string()
        } else {
            "not compiled in (CPU build)".to_string()
        },
        Source::Cuda,
    ));
    out.push(match &cuda.device {
        Some(d) => row(
            "CUDA device",
            format!("{} · {} · cc {}.{}", d.name, d.sm_arch, d.cc.0, d.cc.1),
            Source::Cuda,
        ),
        None => row(
            "CUDA device",
            "none — no active NVIDIA device".to_string(),
            Source::Cuda,
        ),
    });
    out.push(row(
        "Tensor precision (requested)",
        cuda.precision.clone(),
        Source::Settings,
    ));
    let sass = if cuda.sass_running {
        "running…".to_string()
    } else {
        match cuda.sass_ok {
            Some(true) => format!("pass ({} report lines)", cuda.sass_lines),
            Some(false) => format!("FAIL ({} report lines)", cuda.sass_lines),
            None => "not run — start it from the top panel".to_string(),
        }
    };
    out.push(row("SASS audit", sass, Source::Cuda));
    out.push(row(
        "0-FMA contract",
        match cuda.sass_zero_fma {
            Some(true) => "confirmed — the audit output carries a 0 FMA line".to_string(),
            Some(false) => "not confirmed — the audit output has no 0 FMA line".to_string(),
            None => "not run — start it from the top panel".to_string(),
        },
        Source::Cuda,
    ));
    if let Some(e) = &live.stages.init_error {
        out.push(row(
            "CUDA runtime init",
            format!("failed — {e}"),
            Source::Cuda,
        ));
    }
    push_stage_rows(&mut out, &live.stages);
    out.push(row(
        "Head-mesh remesh budget",
        REMESH_UNAVAILABLE.to_string(),
        Source::Unavailable,
    ));

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::cochlea::compute_neurogram;
    use abras_core::limiter::{LimiterStyle, Report as LimiterReport};

    fn find<'a>(entries: &'a [Entry], label: &str) -> &'a Row {
        entries
            .iter()
            .find_map(|e| match e {
                Entry::Row(r) if r.label == label => Some(r),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no row named {label}"))
    }

    fn flat_rows(entries: &[Entry]) -> Vec<&Row> {
        entries
            .iter()
            .filter_map(|e| match e {
                Entry::Row(r) => Some(r),
                Entry::Section(_) => None,
            })
            .collect()
    }

    fn base_rows(last: Option<&ReportView<'_>>) -> Vec<Entry> {
        rows(
            last,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &Live::default(),
        )
    }

    fn gpu_line(stage: &str, calls: usize, detail: &str) -> String {
        if detail.is_empty() {
            format!("stage {stage}: GPU ({calls} call(s))")
        } else {
            format!("stage {stage}: GPU ({calls} call(s); {detail})")
        }
    }

    fn summary_from(lines: &[impl AsRef<str>]) -> CudaStageSummary {
        let mut s = CudaStageSummary::default();
        for line in lines {
            s.lines.push(line.as_ref().to_string());
        }
        for line in lines {
            let line = line.as_ref();
            if line.contains("GPU (") {
                s.gpu_stages += 1;
            }
            if line.contains("CPU fallback (") {
                s.cpu_fallback_stages += 1;
            }
        }
        s
    }

    #[test]
    fn with_no_render_nothing_is_measured_and_the_hud_says_so() {
        let entries = base_rows(None);
        assert!(
            flat_rows(&entries)
                .iter()
                .all(|r| r.source != Source::Report),
            "a HUD with no render must not claim a measurement"
        );
        let r = find(&entries, "Render report");
        assert_eq!(r.source, Source::Unavailable);
        assert!(r.value.starts_with("not available —"), "{}", r.value);
        assert_eq!(find(&entries, "Limiter").source, Source::Unavailable);
        assert_eq!(find(&entries, "Assessment").source, Source::Unavailable);
    }

    #[test]
    fn rows_carry_the_reports_own_numbers() {
        let loud = LoudnessReport {
            integrated_lufs: Some(-23.4),
            momentary_max_lufs: Some(-21.0),
            short_term_max_lufs: Some(-22.0),
            lra_lu: Some(7.5),
            plr_db: Some(18.2),
            correlation: 0.375,
        };
        let lim = LimiterReport {
            engaged_frames: 1234,
            max_gain_reduction_db: 2.75,
            transient_reduction_db: 1.25,
            release_reduction_db: 3.5,
            pre_dbtp: 1.5,
            post_dbtp: -1.2,
            ceiling_db: -1.0,
            guard_db: 0.72,
            effective_lookahead_ms: 5.0,
            requested_lookahead_ms: 10.0,
            latency_ms: 5.0,
            latency_samples: 240,
            attack_ms: 2.0,
            release_ms: 80.0,
            style: LimiterStyle::Punchy,
            clip_drive_db: 0.5,
            band_caveat_db: 0.25,
            ..Default::default()
        };
        let t = TransducerAssessment {
            profile: "studio-monitor-5in".to_string(),
            peak_excursion_mm: 3.21,
            peak_excursion_pct_xmax: 64.2,
            thermal_rise_c: 1.5,
            peak_power_w: 12.5,
            min_bl_ratio: 0.82,
            est_thd_pct: 0.35,
            excursion_headroom_db: 2.5,
        };
        let order = [Speaker::Fl, Speaker::Fr];
        let v = ReportView {
            renderer: "plus",
            order_speakers: &order,
            mask: 0x3,
            frames: 16000,
            true_peak_dbtp: 1.37,
            true_peak_ratio: Ratio::X8,
            sample_peak_dbfs: Some(-0.5),
            rms_dbfs: Some(-18.0),
            loudness: Some(loud),
            limiter: Some(lim),
            transducer: Some(&t),
        };
        let e = base_rows(Some(&v));

        assert_eq!(find(&e, "Renderer").value, "plus");
        assert_eq!(find(&e, "Output layout").value, "FL FR · 0x3");
        assert_eq!(find(&e, "True peak").value, "+1.37 dBTP · x8");
        assert_eq!(find(&e, "Sample peak (max ch)").value, "-0.50 dB");
        assert_eq!(find(&e, "RMS (max ch)").value, "-18.00 dB");
        assert_eq!(find(&e, "Integrated").value, "-23.4 LUFS");
        assert_eq!(find(&e, "Momentary max").value, "-21.0 LUFS");
        assert_eq!(find(&e, "LRA").value, "7.5 LU");
        assert_eq!(find(&e, "PLR").value, "+18.2 dB");
        assert_eq!(find(&e, "Correlation").value, "+0.375");

        assert_eq!(find(&e, "Engaged").value, "1234 / 16000 frames (7.7 %)");
        assert_eq!(find(&e, "Max gain reduction").value, "2.75 dB");
        assert_eq!(find(&e, "Transient stage").value, "1.25 dB");
        assert_eq!(find(&e, "Release stage").value, "3.50 dB");
        assert_eq!(find(&e, "True peak in → out").value, "+1.50 → -1.20 dBTP");
        assert_eq!(find(&e, "Lookahead").value, "5.0 ms (requested 10.0)");
        assert_eq!(find(&e, "Style").value, "punchy");
        assert_eq!(
            find(&e, "Band caveat").value,
            "+0.25 dB allowed above 0.45 fs"
        );

        assert_eq!(find(&e, "Profile").value, "studio-monitor-5in");
        assert_eq!(find(&e, "Peak excursion").value, "3.210 mm (64.2 % Xmax)");
        assert_eq!(find(&e, "Excursion headroom").value, "+2.5 dB");
        assert_eq!(find(&e, "Min Bl/Bl0").value, "0.820");
        assert_eq!(find(&e, "Est. nonlinear distortion").value, "0.35 %");

        let report_rows = flat_rows(&e)
            .into_iter()
            .filter(|r| r.source == Source::Report)
            .count();
        assert!(report_rows >= 20, "the report must populate the HUD");
    }

    /// The HUD prints the full render order, not the legacy projection that
    /// drops above-horizon channels.
    #[test]
    fn a_height_render_keeps_its_top_channels_in_the_output_layout_row() {
        let order = [
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
            Speaker::Sl,
            Speaker::Sr,
            Speaker::Tfl,
            Speaker::Tfr,
            Speaker::Tbl,
            Speaker::Tbr,
        ];
        let v = ReportView {
            renderer: "plus",
            order_speakers: &order,
            mask: 0x2d63f,
            frames: 1,
            true_peak_dbtp: 0.0,
            true_peak_ratio: Ratio::X4,
            sample_peak_dbfs: None,
            rms_dbfs: None,
            loudness: None,
            limiter: None,
            transducer: None,
        };
        let e = base_rows(Some(&v));
        assert_eq!(
            find(&e, "Output layout").value,
            "FL FR FC LFE BL BR SL SR TFL TFR TBL TBR · 0x2d63f"
        );
    }

    #[test]
    fn a_render_without_loudness_limiter_or_transducer_invents_nothing() {
        let order: [Speaker; 0] = [];
        let v = ReportView {
            renderer: "plus",
            order_speakers: &order,
            mask: 0,
            frames: 0,
            true_peak_dbtp: -0.0,
            true_peak_ratio: Ratio::X4,
            sample_peak_dbfs: None,
            rms_dbfs: None,
            loudness: None,
            limiter: None,
            transducer: None,
        };
        let e = base_rows(Some(&v));
        for label in ["Integrated", "Momentary max", "PLR", "Correlation"] {
            let r = find(&e, label);
            assert_eq!(r.source, Source::Unavailable, "{label}");
            assert!(r.value.starts_with("not available —"), "{}", r.value);
        }
        assert_eq!(find(&e, "Sample peak (max ch)").source, Source::Unavailable);
        assert_eq!(
            find(&e, "Limiter").value,
            "off — no limiter pass in this render"
        );
        assert_eq!(
            find(&e, "Assessment").value,
            "off — no transducer model in this render"
        );
    }

    #[test]
    fn unavailable_rows_name_a_reason_and_never_a_number() {
        let e = base_rows(None);
        for label in [
            "Cochlea model probe: spike rate",
            "Cochlea model probe: (peak)",
            "Cochlea model probe: count",
            "Externalization score",
            "Localization error",
            "Head-mesh remesh budget",
        ] {
            let r = find(&e, label);
            assert_eq!(r.source, Source::Unavailable, "{label}");
            assert!(r.value.starts_with("not available —"), "{}", r.value);
        }
        for r in flat_rows(&e) {
            if r.source.is_unavailable() {
                assert!(
                    r.value.starts_with("not available"),
                    "{}: an unavailable row must say so, got {:?}",
                    r.label,
                    r.value
                );
            }
        }
    }

    #[test]
    fn atmosphere_rows_are_the_configured_state_and_the_derived_speed() {
        let atm = AtmosphereCfg::default();
        let e = rows(None, &atm, &CudaInfo::default(), &Live::default());
        assert_eq!(find(&e, "Temperature").value, "21.5 C");
        assert_eq!(find(&e, "Relative humidity").value, "45 %");
        assert_eq!(find(&e, "CO2").value, "420 ppm");
        assert_eq!(find(&e, "Pressure").value, "101.325 kPa");
        let v = find(&e, "Speed of sound");
        assert_eq!(v.source, Source::Settings);
        let s: f64 = v
            .value
            .strip_suffix(" m/s")
            .expect("speed row keeps its unit")
            .parse()
            .expect("speed row is a number");
        assert!(
            (s - atm.speed_of_sound_m_s()).abs() < 0.005,
            "row {s} must be the core's own derivation {}",
            atm.speed_of_sound_m_s()
        );
    }

    #[test]
    fn compute_rows_show_the_live_device_or_its_absence() {
        let offline = base_rows(None);
        assert_eq!(
            find(&offline, "CUDA build").value,
            "not compiled in (CPU build)"
        );
        assert!(find(&offline, "CUDA device").value.starts_with("none"));
        assert_eq!(
            find(&offline, "SASS audit").value,
            "not run — start it from the top panel"
        );
        assert_eq!(
            find(&offline, "0-FMA contract").value,
            "not run — start it from the top panel"
        );

        let info = CudaInfo {
            compiled_in: true,
            device: Some(DeviceInfo {
                name: "NVIDIA RTX 5090".to_string(),
                sm_arch: "sm_120a".to_string(),
                cc: (12, 0),
            }),
            precision: "nvfp4".to_string(),
            sass_running: false,
            sass_ok: Some(true),
            sass_lines: 42,
            sass_zero_fma: Some(true),
        };
        let e = rows(None, &AtmosphereCfg::default(), &info, &Live::default());
        assert_eq!(find(&e, "CUDA build").value, "compiled in");
        assert_eq!(
            find(&e, "CUDA device").value,
            "NVIDIA RTX 5090 · sm_120a · cc 12.0"
        );
        assert_eq!(find(&e, "Tensor precision (requested)").value, "nvfp4");
        assert_eq!(find(&e, "SASS audit").value, "pass (42 report lines)");
        assert_eq!(
            find(&e, "0-FMA contract").value,
            "confirmed — the audit output carries a 0 FMA line"
        );

        let unconfirmed = CudaInfo {
            sass_zero_fma: Some(false),
            ..info
        };
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &unconfirmed,
            &Live::default(),
        );
        assert_eq!(
            find(&e, "0-FMA contract").value,
            "not confirmed — the audit output has no 0 FMA line"
        );
    }

    #[test]
    fn per_channel_max_ignores_no_channels_and_survives_a_nan() {
        assert_eq!(max_of(&[]), None);
        assert_eq!(max_of(&[-3.5, -1.25, -9.0]), Some(-1.25));
        assert_eq!(max_of(&[f64::NAN, -2.0]), Some(-2.0));
    }

    // ---- CUDA stage accounting -------------------------------------------

    #[test]
    fn stage_lines_parse_all_three_producer_forms() {
        let gpu = parse_stage_line("stage unit-test-stage: GPU (1 call(s); precision int8)")
            .expect("GPU form parses");
        assert_eq!(gpu.stage, "unit-test-stage");
        assert_eq!(gpu.gpu_calls, 1);
        assert_eq!(gpu.cpu_calls, 0);
        assert_eq!(gpu.detail, "precision int8");
        assert_eq!(gpu.device(), Some(StageDevice::Gpu));

        let cpu = parse_stage_line(
            "stage unit-test-fallback: CPU fallback (1 call(s); runtime unavailable)",
        )
        .expect("CPU form parses");
        assert_eq!(cpu.gpu_calls, 0);
        assert_eq!(cpu.cpu_calls, 1);
        assert_eq!(cpu.detail, "runtime unavailable");
        assert_eq!(cpu.device(), Some(StageDevice::CpuFallback));

        let mixed = parse_stage_line(
            "stage bem-head-mesh: GPU (2 call(s)) + CPU fallback (1 call(s); rejected (bad))",
        )
        .expect("mixed form parses");
        assert_eq!(mixed.gpu_calls, 2);
        assert_eq!(mixed.cpu_calls, 1);
        assert_eq!(mixed.detail, "rejected (bad)");
        assert_eq!(mixed.device(), Some(StageDevice::Mixed));

        assert!(parse_stage_line("not a stage line").is_none());
        assert!(parse_stage_line("stage x: something else").is_none());
    }

    #[test]
    fn gpu_stage_renders_as_gpu() {
        let lines = [gpu_line("bem-head-mesh", 2, "n=18234 elements")];
        let live = Live {
            stages: StageReport::from_summary(&summary_from(&lines)),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        let r = find(&e, "Head-mesh BEM");
        assert_eq!(r.source, Source::Stage);
        assert!(
            r.value.starts_with("GPU · 2 call(s) · n=18234 elements"),
            "{}",
            r.value
        );
        assert_eq!(r.freshness, "since process start");
        assert_eq!(
            find(&e, "CUDA stages").value,
            "1 GPU · 0 CPU fallback (stage names, this process)"
        );
    }

    #[test]
    fn cpu_fallback_stage_renders_as_fallback() {
        let lines = [concat!(
            "stage bem-head-mesh: CPU fallback (1 call(s); ",
            "BEM solid-angle assembly ran on the CPU)"
        )
        .to_string()];
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let live = Live {
            stages: StageReport::from_summary(&summary_from(&refs)),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        let r = find(&e, "Head-mesh BEM");
        assert_eq!(r.source, Source::Stage);
        assert!(
            r.value.starts_with("CPU fallback · 1 call(s)"),
            "a fallback must never read as a GPU success: {}",
            r.value
        );
        assert!(r.value.contains("ran on the CPU"), "{}", r.value);
        assert_eq!(
            find(&e, "CUDA stages").value,
            "0 GPU · 1 CPU fallback (stage names, this process)"
        );
    }

    #[test]
    fn absent_stage_renders_not_available() {
        let lines = [gpu_line("ntt", 3, "")];
        let live = Live {
            stages: StageReport::from_summary(&summary_from(&lines)),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert!(
            find(&e, "Number-theoretic transform")
                .value
                .starts_with("GPU")
        );
        let absent = find(&e, "Head-mesh BEM");
        assert_eq!(absent.source, Source::Unavailable);
        assert_eq!(
            absent.value,
            "not available — this stage did not run in this process"
        );
    }

    #[test]
    fn empty_stage_summary_says_no_stage_ran() {
        let e = base_rows(None);
        let r = find(&e, "CUDA stages");
        assert_eq!(r.source, Source::Unavailable);
        assert!(
            r.value.starts_with("not available — no CUDA stage"),
            "{}",
            r.value
        );
        assert_eq!(
            find(&e, "Head-mesh BEM").value,
            "not available — this stage did not run in this process"
        );
    }

    #[test]
    fn explicit_gpu_and_fallback_calls_render_as_mixed() {
        let lines = [concat!(
            "stage ntt: GPU (4 call(s)) + CPU fallback (2 call(s); ",
            "CUDA runtime unavailable)"
        )];
        let live = Live {
            stages: StageReport::from_summary(&summary_from(&lines)),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        let r = find(&e, "Number-theoretic transform");
        assert_eq!(
            r.value,
            "GPU 4 call(s) + CPU fallback 2 call(s) · CUDA runtime unavailable"
        );
    }

    #[test]
    fn init_error_and_unparsed_lines_are_shown_verbatim() {
        let s = CudaStageSummary {
            init_error: Some("driver 570 too old".to_string()),
            lines: vec!["some future format".to_string()],
            ..CudaStageSummary::default()
        };
        let live = Live {
            stages: StageReport::from_summary(&s),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert_eq!(
            find(&e, "CUDA runtime init").value,
            "failed — driver 570 too old"
        );
        assert_eq!(
            find(&e, "CUDA report line").value,
            "unparsed — some future format"
        );
    }

    // ---- BEZ2018a cochlea probe ------------------------------------------

    #[test]
    fn probe_signal_is_a_65_db_spl_tone() {
        let x = probe_signal();
        let n = (PROBE_SAMPLE_RATE as f64 * PROBE_DURATION_MS / 1000.0) as usize;
        assert_eq!(x.len(), n);
        let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
        let want = 20e-6 * 10.0_f64.powf(PROBE_SPL_DB / 20.0);
        assert!(
            (rms - want).abs() < 1e-9,
            "probe RMS {rms:.9} Pa must be {want:.9} Pa (65 dB SPL)"
        );
        assert!(x.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn spike_rate_rows_match_the_cochlea_api_on_a_known_signal() {
        let x = probe_signal();
        let ng = compute_neurogram(&x, PROBE_SAMPLE_RATE, PROBE_CHANNELS);
        let probe = summarize_neurogram(&ng).expect("a 65 dB SPL tone yields a neurogram");

        // Independent reduction of the API's own returned matrix.
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        let mut peak = f64::NEG_INFINITY;
        for row in &ng.rates {
            for &r in row {
                sum += r;
                count += 1;
                peak = peak.max(r);
            }
        }
        let mean = sum / count as f64;
        assert!(mean > 0.0, "the probe tone must drive spikes, got {mean}");
        assert_eq!(probe.mean_rate_sp_s, mean);
        assert_eq!(probe.peak_rate_sp_s, peak);
        assert_eq!(probe.channels, PROBE_CHANNELS);
        assert_eq!(probe.frames, ng.rates[0].len());
        assert_eq!(probe.spike_count, (sum * ng.frame_ms * 1e-3).round() as u64);

        let live = Live {
            probe: ProbeSlot {
                result: Some(probe),
                completed_at: Some(Instant::now()),
                ..ProbeSlot::default()
            },
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        let rate = find(&e, "Cochlea model probe: spike rate");
        assert_eq!(rate.source, Source::Probe);
        assert_eq!(rate.value, format!("{mean:.1} sp/s mean"));
        assert!(
            rate.freshness.starts_with("computed "),
            "{}",
            rate.freshness
        );
        assert_eq!(
            find(&e, "Cochlea model probe: (peak)").value,
            format!("{peak:.1} sp/s")
        );
        assert_eq!(
            find(&e, "Cochlea model probe: count").value,
            format!(
                "{} spikes · {} ch × {} frames @ {:.0} ms",
                probe.spike_count, probe.channels, probe.frames, probe.frame_ms
            )
        );
    }

    #[test]
    fn a_running_probe_shows_no_number_and_an_empty_one_is_unavailable() {
        let running = Live {
            probe: ProbeSlot {
                running: true,
                ..ProbeSlot::default()
            },
            ..Live::default()
        };
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &running,
        );
        let r = find(&e, "Cochlea model probe: spike rate");
        assert_eq!(r.source, Source::Probe);
        assert_eq!(r.value, "computing… (background probe)");
        assert!(r.value.chars().all(|c| !c.is_ascii_digit()));

        let empty = Neurogram {
            cfs_hz: vec![1_000.0],
            frame_ms: 5.0,
            rates: vec![Vec::new()],
        };
        assert_eq!(summarize_neurogram(&empty), None);
        let nan = Neurogram {
            cfs_hz: vec![1_000.0],
            frame_ms: 5.0,
            rates: vec![vec![f64::NAN]],
        };
        assert_eq!(summarize_neurogram(&nan), None);
    }

    // ---- A/B and personalizer --------------------------------------------

    #[test]
    fn ab_rows_use_the_measured_report() {
        let live = Live {
            ab: Some(Ok(AbSummary {
                processed_lufs: Some(-23.4),
                bypass_lufs: Some(-21.0),
                match_gain_db: Some(-2.4),
                residual_db: Some(0.002),
            })),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert_eq!(find(&e, "A (processed)").value, "-23.4 LUFS");
        assert_eq!(find(&e, "B (bypass)").value, "-21.0 LUFS");
        assert_eq!(find(&e, "Match gain").value, "-2.400 dB");
        assert_eq!(find(&e, "Residual").value, "+0.002 dB");
        assert_eq!(find(&e, "Residual").source, Source::Ab);
        assert_eq!(find(&e, "Residual").freshness, "last A/B run this window");
    }

    #[test]
    fn absent_failed_or_undefined_ab_never_fabricates_a_number() {
        let none = base_rows(None);
        let r = find(&none, "A/B residual");
        assert_eq!(r.source, Source::Unavailable);
        assert_eq!(r.value, NO_AB);

        let failed = Live {
            ab: Some(Err("ffmpeg exited 1".to_string())),
            ..Live::default()
        };
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &failed,
        );
        let r = find(&e, "A/B residual");
        assert_eq!(r.source, Source::Unavailable);
        assert!(
            r.value
                .starts_with("not available — the last A/B run failed"),
            "{}",
            r.value
        );

        let undefined = Live {
            ab: Some(Ok(AbSummary {
                processed_lufs: Some(-23.4),
                bypass_lufs: None,
                match_gain_db: None,
                residual_db: None,
            })),
            ..Live::default()
        };
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &undefined,
        );
        for label in ["B (bypass)", "Match gain", "Residual"] {
            let r = find(&e, label);
            assert_eq!(r.source, Source::Unavailable, "{label}");
            assert!(
                r.value.starts_with("not available —"),
                "{label}: {}",
                r.value
            );
        }
    }

    #[test]
    fn personalizer_rows_come_from_the_live_posterior() {
        let session = PersonalizationSession::new();
        let summary = PersonalizerSummary::from_session(&session);
        let live = Live {
            personalizer: Some(summary),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert_eq!(find(&e, "BALD trials").value, "0");
        assert_eq!(find(&e, "BALD trials").source, Source::Session);
        let confidence = find(&e, "Posterior confidence").value.clone();
        assert_eq!(confidence, format!("{:.1} %", session.confidence() * 100.0));
        assert_eq!(
            find(&e, "Posterior entropy").value,
            format!("{:.3} bits", session.entropy_bits())
        );
        let anatomy = find(&e, "Posterior mean anatomy").value.clone();
        let m = session.posterior_mean();
        assert!(anatomy.contains(&format!("head {:.2} cm", m.head_radius_m * 100.0)));
        assert!(anatomy.contains(&format!("torso {:.2} cm", m.torso_height_m * 100.0)));
        assert!(anatomy.contains(&format!("pinna shelf {:+.2} dB", m.pinna_shelf_db)));
    }

    #[test]
    fn no_personalizer_session_is_unavailable() {
        let e = base_rows(None);
        let r = find(&e, "BALD trials");
        assert_eq!(r.source, Source::Unavailable);
        assert!(
            r.value
                .starts_with("not available — no personalization session"),
            "{}",
            r.value
        );
    }

    fn has_row(entries: &[Entry], label: &str) -> bool {
        flat_rows(entries).iter().any(|row| row.label == label)
    }

    #[test]
    fn an_absent_live_daemon_shows_no_live_numbers() {
        let e = base_rows(None);
        let r = find(&e, "Control socket");
        assert_eq!(r.source, Source::Unavailable);
        assert!(r.value.contains("no live daemon"), "{}", r.value);
        for label in [
            "Blocks",
            "Ring loss",
            "Peak L / R",
            "Integrated A (live)",
            "A/B side",
            "Bypass delay",
            "Switch crossfade",
            "Renderer latency",
            "Format errors",
            "Level match (B)",
            "Rendered blocks",
        ] {
            assert!(!has_row(&e, label), "absent daemon fabricated row {label}");
        }
    }

    #[test]
    fn a_live_daemon_snapshot_renders_its_real_counters() {
        let live = Live {
            daemon: Some(crate::ipc::DaemonState {
                ab_side: crate::ipc::AbSide::B,
                match_gain_db: -6.0,
                blocks: 9,
                input_frames: 7168,
                output_frames: 7168,
                overrun_frames: 1,
                underrun_frames: 2,
                peak_l: 0.5,
                peak_r: 0.0,
                integrated_lufs: Some(-18.5),
                level_match_db: Some(2.5),
                bypass_delay_samples: 48,
                rendered_blocks: 7,
                crossfade_samples: 240,
                latency_samples: 48,
                sample_rate: 48_000,
                quantum: 1024,
                renderer: "plus".to_string(),
                profile: "studio".to_string(),
                nupola_active: true,
                capture_state: "streaming".to_string(),
                playback_state: "streaming".to_string(),
                ..crate::ipc::DaemonState::default()
            }),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert_eq!(find(&e, "A/B side").value, "B (dry bypass, -3.50 dB match)");
        assert_eq!(find(&e, "Bypass delay").value, "48 samples (1.000 ms)");
        assert_eq!(find(&e, "Switch crossfade").value, "240 samples (5.000 ms)");
        assert_eq!(find(&e, "Renderer latency").value, "48 samples (1.000 ms)");
        assert_eq!(
            find(&e, "Level match (B)").value,
            "-3.50 dB applied (auto +2.50 + trim -6.00 dB, LUFS A − dry B)"
        );
        assert_eq!(
            find(&e, "Rendered blocks").value,
            "7 of 9 processed (renderer skipped on steady B)"
        );
        assert_eq!(
            find(&e, "Blocks").value,
            "9 processed · 7168 in / 7168 out frames"
        );
        assert_eq!(find(&e, "Ring loss").value, "1 overrun / 2 underrun frames");
        assert_eq!(find(&e, "Format errors").value, "0");
        assert_eq!(find(&e, "Format errors").source, Source::Session);
        assert_eq!(
            find(&e, "Peak L / R").value,
            "-6.02 dBFS / silence (peak 0)"
        );
        assert_eq!(find(&e, "Integrated A (live)").value, "-18.5 LUFS");
        assert_eq!(find(&e, "Integrated A (live)").source, Source::Session);
        assert_eq!(
            find(&e, "Streams").value,
            "capture streaming · playback streaming"
        );
    }

    #[test]
    fn a_tracking_block_renders_tracking_and_rendering_pose_rows() {
        let live = Live {
            daemon: Some(crate::ipc::DaemonState {
                pose: crate::ipc::PoseState {
                    x_cm: 1.0,
                    y_cm: 2.0,
                    z_cm: 3.0,
                    yaw_deg: 12.0,
                    pitch_deg: -3.0,
                    roll_deg: 0.5,
                },
                tracking: Some(crate::ipc::DaemonTracking {
                    enabled: true,
                    source: "opentrack".to_string(),
                    addr: "127.0.0.1:4242".to_string(),
                    stale_ms: 250,
                    stage: "hold".to_string(),
                    confidence: Some(0.8125),
                    accepted: 1204,
                    rejected: 3,
                    io_errors: 0,
                    outliers: 5,
                    speed_rejected: 6,
                    low_confidence: 7,
                    changed: 233,
                    unchanged: 971,
                    dropped_stale: 0,
                    stale_clears: 1,
                    submit_errors: 2,
                    connected: true,
                    transport: Some("tcp".to_string()),
                    ready: crate::ipc::TrackingReady {
                        bound: true,
                        plus_renderer: true,
                        room: false,
                        rate_48k: true,
                    },
                    last_error: None,
                }),
                ..crate::ipc::DaemonState::default()
            }),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert_eq!(
            find(&e, "Tracking").value,
            "opentrack · 127.0.0.1:4242 · stale window 250 ms · 1204 accepted / 3 rejected · 233 changed · 1 stale clears"
        );
        assert_eq!(
            find(&e, "Tracking health").value,
            "stage hold · tcp up · confidence 0.81 · 5 outliers / 6 speed / 7 low-conf / 2 submit · ready bound+plus+48k"
        );
        assert_eq!(
            find(&e, "Pose (rendering)").value,
            "yaw +12.0° · pitch -3.0° · roll +0.5° · x/y/z 1.0/2.0/3.0 cm"
        );

        // An unbound tracker still reports the configured startup window, but
        // the number carries no meaning until a source is bound (the
        // `DaemonTracking::stale_ms` doc in `ipc.rs`), so the row must not
        // present it as a window in force.
        let live = Live {
            daemon: Some(crate::ipc::DaemonState {
                tracking: Some(crate::ipc::DaemonTracking {
                    enabled: true,
                    source: "opentrack".to_string(),
                    addr: String::new(),
                    stale_ms: 250,
                    accepted: 0,
                    rejected: 0,
                    io_errors: 0,
                    changed: 0,
                    unchanged: 0,
                    dropped_stale: 0,
                    stale_clears: 0,
                    last_error: None,
                    ..crate::ipc::DaemonTracking::default()
                }),
                ..crate::ipc::DaemonState::default()
            }),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        let tracking = find(&e, "Tracking");
        assert!(tracking.value.contains("(not bound)"), "{}", tracking.value);
        assert!(
            !tracking.value.contains("stale window"),
            "{}",
            tracking.value
        );

        let live = Live {
            daemon: Some(crate::ipc::DaemonState::default()),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        assert_eq!(find(&e, "Tracking").value, "not reported by this daemon");
        assert_eq!(find(&e, "Tracking").source, Source::Unavailable);
    }

    #[test]
    fn an_unmeasured_live_loudness_is_unavailable_not_zero() {
        let live = Live {
            daemon: Some(crate::ipc::DaemonState {
                integrated_lufs: None,
                ..crate::ipc::DaemonState::default()
            }),
            ..Live::default()
        };
        let e = rows(None, &AtmosphereCfg::default(), &CudaInfo::default(), &live);
        let r = find(&e, "Integrated A (live)");
        assert_eq!(r.source, Source::Unavailable);
        assert!(r.value.contains("not measured yet"), "{}", r.value);
    }

    /// The applied B gain is the automatic match plus the manual trim, clamped
    /// to the daemon's ±60 dB bound (`abras-pipewire/src/run.rs`): the HUD must
    /// report the number the daemon applied, not just the automatic component.
    #[test]
    fn the_applied_b_gain_adds_the_manual_trim_and_clamps() {
        let live = |auto: Option<f64>, trim: f64| Live {
            daemon: Some(crate::ipc::DaemonState {
                ab_side: crate::ipc::AbSide::B,
                level_match_db: auto,
                match_gain_db: trim,
                ..crate::ipc::DaemonState::default()
            }),
            ..Live::default()
        };
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &live(Some(2.5), -6.0),
        );
        assert_eq!(
            find(&e, "Level match (B)").value,
            "-3.50 dB applied (auto +2.50 + trim -6.00 dB, LUFS A − dry B)"
        );
        assert_eq!(find(&e, "A/B side").value, "B (dry bypass, -3.50 dB match)");

        // 59.5 + 1.0 would be 60.5 dB; the daemon clamps at 60, and the row
        // must not claim a gain that was never applied.
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &live(Some(59.5), 1.0),
        );
        let value = &find(&e, "Level match (B)").value;
        assert_eq!(
            value,
            "+60.00 dB applied (auto +59.50 + trim +1.00 dB, clamped, LUFS A − dry B)"
        );
        assert_eq!(
            find(&e, "A/B side").value,
            "B (dry bypass, +60.00 dB match)"
        );

        // The automatic match is still filling; the trim is already applied.
        let e = rows(
            None,
            &AtmosphereCfg::default(),
            &CudaInfo::default(),
            &live(None, -6.0),
        );
        assert_eq!(
            find(&e, "Level match (B)").value,
            "auto pending (needs 25 blocks of A) · trim -6.00 dB applies"
        );
        assert_eq!(
            find(&e, "A/B side").value,
            "B (dry bypass, trim -6.00 dB, auto pending)"
        );
    }
}
