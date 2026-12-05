//! ABRAS — desktop front end.
//!
//! Everything here is presentation. The queue, the render, the filters, the
//! meters' release curve all live in `abras-core`, which is the same library the CLI
//! drives, so a setting that behaves one way in the CLI behaves that way here. Two
//! things in particular are worth stating because they are the reasons this window
//! exists:
//!
//! * **the levels are the render's own.** Each file that starts rendering gets a
//!   meter, and the render feeds it the block it handed the encoder. There is no
//!   second "just measure it" path to drift out of agreement with the real one.
//! * **this window opens no audio device.** It writes files and it measures them.
//!   The only sound it can cause is an explicit A/B audition in the canal tuner or
//!   the Hear-to-Hear loop: those probes are synthesized here and streamed to a
//!   running `abras-pipewire` daemon over its PCM socket, which owns the sink. The
//!   test suite uses a silent playback double, so it stays silent by construction
//!   rather than by convention.
//!
//! The layout is deliberately fixed — queue left, controls centre, meters and
//! progress along the bottom — because a mixer's muscle memory is the point.

// A released Windows GUI must not drag a console window along with it. Debug builds
// keep the console, because a panic that prints nowhere is a worse trade than one
// extra window while developing.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod ab;
mod abx_ui;
mod audition;
mod channels;
mod easy_ui;
mod eq_preview;
mod export_ui;
mod hptf_ui;
mod hud;
mod ipc;
mod playback;
mod runner;
mod settings;
mod theme;
mod widgets;
mod xtc_ui;

use crate::audition::{AuditionPair, AuditionPlayback as _};
use crate::runner::{Event, Level, PickTarget, Runner, Summary};
use crate::settings::{
    AtmosRouting, BLOCK_MAX, BLOCK_MIN, EAR_GRID_MAX, EAR_GRID_MIN, EAR_HEAD_DEPTH_MAX_MM,
    EAR_HEAD_DEPTH_MIN_MM, EAR_HEAD_HEIGHT_MAX_MM, EAR_HEAD_HEIGHT_MIN_MM, EAR_HEAD_WIDTH_MAX_MM,
    EAR_HEAD_WIDTH_MIN_MM, EngineMode, Format, IR_MIX_MAX, MasteringPreset, QUEUE_MAX, QUEUE_MIN,
    RoomChoice, SCAN_TOP_K_MAX, SCAN_TOP_K_MIN, SOFA_RADIUS_MAX_MM, SOFA_RADIUS_MIN_MM, ScanAnchor,
    Settings, TORSO_DEFAULT_MM, TORSO_MAX_MM, TORSO_MIN_MM, UPMIX_TILT_MAX_DB_OCT,
    UPMIX_TILT_MIN_DB_OCT, UPMIX_TOP_HPF_MAX_HZ, UPMIX_TOP_HPF_MIN_HZ, UPMIX_TOP_LPF_MAX_HZ,
    UPMIX_TOP_LPF_MIN_HZ, UPMIX_WIDE_PAN_MAX, UPMIX_WIDE_PAN_MIN, describe, describe_batch,
};
use crate::theme::Palette;
use crate::widgets::{
    Browser, Mode, PlotSeries, limiter_bed_rack, limiter_rack, linear_plot, log_frequencies,
    log_frequency_plot, tone,
};
use abras_core::anthropometry::{AnthropometryTable, HUTUBS_DUMMY_IDS, MatchProfile, MatchTerm};
use abras_core::batch::{self, BatchCfg, Phase};
use abras_core::blackwell::{
    ALL_CUDA_ARCH_CAPABILITIES, CudaDeviceDetail, CudaTensorPrecision, cuda_compiled_in,
    cuda_hardware_detail,
};
use abras_core::cochlea::PersonalizationSession;
use abras_core::hoa::HOA_CH;
use abras_core::loudness::{Compliance, DeliveryTarget, LoudnessReport};
use abras_core::mask;
use abras_core::meter::{
    MeterHold, MeterOptions, MeterScale, MeterTap, Meters, OUT_CHANNELS, PpmFollower, PpmType,
};
use abras_core::pcm::{BitDepth, Dither};
use abras_core::pipeline;
use abras_core::pipeline::Report;
use abras_core::plus::{PhysicsEngine, PlusCfg, PlusProfile, woodworth_itd_s};
use abras_core::probe::{Caps, Tools, probe_caps};
use abras_core::room::{RoomGeometry, RoomQuality};
use abras_core::scan::EAR_LANDMARK_NAMES;
use abras_core::stages::Gtype;
use abras_core::transducer::TransducerProfile;
use abras_core::upmix::{UpmixLayout, UpmixMode};
use abras_core::util;
use eframe::CreationContext;
use std::collections::HashMap;
use std::io::Read as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Filter for the queue list in the left sidebar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum QueueFilter {
    #[default]
    All,
    Queued,
    Done,
    Failed,
    Skipped,
}

impl QueueFilter {
    const ALL: [Self; 5] = [
        Self::All,
        Self::Queued,
        Self::Done,
        Self::Failed,
        Self::Skipped,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Queued => "queued",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }

    fn matches(self, phase: Phase) -> bool {
        match self {
            Self::All => true,
            Self::Queued => matches!(phase, Phase::Queued | Phase::Running),
            Self::Done => phase == Phase::Done,
            Self::Failed => phase == Phase::Failed,
            Self::Skipped => phase == Phase::Skipped,
        }
    }
}

fn row_matches_filter(row: &Row, filter: QueueFilter, query: &str) -> bool {
    if !filter.matches(row.phase) {
        return false;
    }
    let q = query.trim();
    if q.is_empty() {
        return true;
    }
    let q_low = q.to_lowercase();
    let name = row
        .src
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| row.src.display().to_string().to_lowercase());
    name.contains(&q_low) || row.shout().to_lowercase().contains(&q_low)
}

/// Which settings page is showing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    /// The selected engine's own page, labelled with the engine: Normal
    /// (universal, non-personalized soundfield/body cues and the room presets),
    /// or 3D (measured SOFA/BEM head, room, Bake, Live Test).
    Engine,
    /// The abras-scan capture lane. Top-level, not a 3D sub-page: a scan
    /// produces a head mesh for either engine, so the lane may not be gated on
    /// the engine that consumes its output.
    Scan,
    Mastering,
    Output,
    TruePeak,
    Resample,
    /// IR calibration and the headphone compensation panel in one EQ page.
    Eq,
    Advanced,
    /// Transaural crosstalk cancellation for two desk speakers: the CLI's
    /// `--xtc`/`--xtc-stereo` modes with their geometry and filters.
    Xtc,
}

impl Tab {
    const ALL: [Tab; 9] = [
        Tab::Engine,
        Tab::Scan,
        Tab::Mastering,
        Tab::Output,
        Tab::TruePeak,
        Tab::Resample,
        Tab::Eq,
        Tab::Advanced,
        Tab::Xtc,
    ];

    /// The engine page carries the active engine's name, so the tab bar states
    /// which engine owns the page instead of a generic "Renderer" label that
    /// hid the Normal/3D split.
    fn label(self, engine: EngineMode) -> &'static str {
        match self {
            Tab::Engine => engine.label(),
            Tab::Scan => "Scan",
            Tab::Mastering => "Mastering",
            Tab::Output => "Output",
            Tab::TruePeak => "True peak",
            Tab::Resample => "Resample",
            Tab::Eq => "EQ",
            Tab::Advanced => "Advanced",
            Tab::Xtc => "XTC",
        }
    }
}

/// Sub-pages of the 3D engine tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ThreeDSection {
    #[default]
    HeadEars,
    Room,
    /// The Normal spatial/mix cues that stay live with a measured head.
    Spatial,
    Bake,
    /// Manage the baked sidecars: list, load, and delete. Writing stays on Bake.
    Profiles,
    LiveTest,
}

impl ThreeDSection {
    const ALL: [Self; 6] = [
        Self::HeadEars,
        Self::Room,
        Self::Spatial,
        Self::Bake,
        Self::Profiles,
        Self::LiveTest,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::HeadEars => "Head & Ears",
            Self::Room => "Room",
            Self::Spatial => "Spatial",
            Self::Bake => "Bake",
            Self::Profiles => "Profiles",
            Self::LiveTest => "Live Test",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Self::HeadEars => {
                "Measured SOFA head, BEM head mesh, lab tape-measurements, and the HUTUBS \
                 anthropometric best match."
            }
            Self::Room => {
                "All eleven shoebox presets or a custom room JSON, with published metadata."
            }
            Self::Spatial => {
                "The Normal spatial and mix cues that stay live with a measured head: stage \
                 width, center/surround balance, bass management, LFE, and speaker distance. \
                 The synthesized-head controls remain on the Normal page."
            }
            Self::Bake => "Build one named profile: head + room metadata + optional SOFA artifact.",
            Self::Profiles => {
                "Every baked sidecar in the profiles folder: load one back into the panel, \
                 or delete it from disk. Writing stays on Bake."
            }
            Self::LiveTest => "Load a baked profile and audition it by rendering a file.",
        }
    }
}

/// One meter per file that is rendering, in the order the workers picked them up.
///
/// Per file rather than one for the app: four files sharing a meter would show the
/// loudest of four different pieces of music, which is a level that belongs to none
/// of them.
#[derive(Clone, Default)]
struct Cards(std::sync::Arc<std::sync::Mutex<Vec<CardState>>>);

struct CardState {
    index: usize,
    display: CardDisplay,
    finished: bool,
}

/// What a card and its tap share: the meters, and the slot list the render
/// actually carries. The tap rewrites `slots` from the resolved order before the
/// first block, so a bed render keeps today's eight input rows and a render with
/// heights switches to the core's full slot table (18 WFX positions, 22 when
/// the order carries a BS.2051 extension).
#[derive(Clone)]
struct CardDisplay {
    meters: std::sync::Arc<Meters>,
    slots: std::sync::Arc<std::sync::Mutex<Vec<mask::Slot>>>,
    /// Ballistic display state for the limiter rack: PPM Type II driven by
    /// wall-clock frame time, not by the render's block rate.
    limiter: std::sync::Arc<std::sync::Mutex<abras_core::meter::LimiterDisplay>>,
    /// Per-slot ballistic followers for the card's own meters: instant True
    /// Peak attack, the selected PPM fall rate, independent hold latch. Slot
    /// index for the input rows, then the two output meters. They live exactly
    /// as long as the card, so a finished render or a new batch cannot wipe a
    /// peak; a meter-selector change rebuilds them from the same value.
    levels: std::sync::Arc<std::sync::Mutex<Vec<PpmFollower>>>,
}

impl CardDisplay {
    /// A card whose ballistic followers take the meter selectors
    /// ([`MeterOptions`]): PPM type, hold and scale come from one value, so the
    /// Options selectors configure every follower of a new card the same way.
    fn new(options: MeterOptions) -> Self {
        Self {
            meters: std::sync::Arc::new(Meters::new()),
            // No render has resolved an order yet: the legacy eight VST inputs.
            slots: std::sync::Arc::new(std::sync::Mutex::new(channels::display_slots(&[]))),
            limiter: std::sync::Arc::new(std::sync::Mutex::new(
                abras_core::meter::LimiterDisplay::default(),
            )),
            levels: std::sync::Arc::new(std::sync::Mutex::new(vec![
                PpmFollower::with_options(
                    options
                );
                abras_core::dsp::SLOTS
                    + OUT_CHANNELS
            ])),
        }
    }

    /// The limiter rack's display state, locked for the length of one frame.
    fn limiter_display(&self) -> std::sync::MutexGuard<'_, abras_core::meter::LimiterDisplay> {
        self.limiter.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The card's ballistic level followers, locked for the length of one frame.
    fn levels(&self) -> std::sync::MutexGuard<'_, Vec<PpmFollower>> {
        self.levels.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The rows this card draws, cloned out of the lock so a repaint never holds
    /// it while painting.
    fn slots(&self) -> Vec<mask::Slot> {
        self.slots.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn set_slots(&self, next: Vec<mask::Slot>) {
        *self.slots.lock().unwrap_or_else(|p| p.into_inner()) = next;
    }
}

impl Cards {
    /// The display for file `index`, creating it the first time that file starts.
    /// A new card takes the meter selectors current at that moment; an existing
    /// card keeps its own followers (rebuilt only by [`Self::reconfigure`]).
    fn open(&self, index: usize, options: MeterOptions) -> CardDisplay {
        let mut v = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(c) = v.iter_mut().find(|c| c.index == index) {
            c.finished = false;
            return c.display.clone();
        }
        let d = CardDisplay::new(options);
        v.push(CardState {
            index,
            display: d.clone(),
            finished: false,
        });
        d
    }

    /// Apply the meter selectors to every card that already exists, so a
    /// ballistic/hold/scale change is visible on the next frame instead of
    /// only on the next file. Each follower restarts at the new scale's floor:
    /// a bar drawn against the previous scale is not a level on the new one,
    /// and pretending it is would show -36 dBFS as mid-scale on -60..+6.
    fn reconfigure(&self, options: MeterOptions) {
        // Sabotage (`ABRAS_SABOTAGE_GUI_METER_OPTIONS_IGNORE=1`): keep the old
        // followers, so `the_meter_selectors_reach_every_card_follower` reds.
        if crate::ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_METER_OPTIONS_IGNORE") {
            return;
        }
        let v = self.0.lock().unwrap_or_else(|p| p.into_inner());
        for card in v.iter() {
            for level in card.display.levels().iter_mut() {
                *level = PpmFollower::with_options(options);
            }
        }
    }

    fn finish(&self, index: usize) {
        if let Some(c) = self
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter_mut()
            .find(|c| c.index == index)
        {
            c.finished = true;
        }
    }

    fn list(&self) -> Vec<(usize, CardDisplay, bool)> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|c| (c.index, c.display.clone(), c.finished))
            .collect()
    }

    fn clear(&self) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// A new batch begins on the same registry. The cards are deliberately not
    /// cleared: each one's ballistic and hold state is keyed by queue index and
    /// outlives the run that produced it, so starting another batch cannot wipe
    /// a peak that is still on screen. A file that renders again reopens its
    /// card through [`Self::open`], which keeps the same display.
    fn begin_batch(&self) {}

    /// The queue row at `index` was removed: drop its card and renumber the
    /// cards below it, exactly as the queue and the finished list renumber.
    fn remove_row(&self, index: usize) {
        let mut v = self.0.lock().unwrap_or_else(|p| p.into_inner());
        v.retain(|c| c.index != index);
        for c in v.iter_mut() {
            if c.index > index {
                c.index -= 1;
            }
        }
    }

    fn live(&self) -> usize {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|c| !c.finished)
            .count()
    }
}

/// The slots a level display shows for the render's resolved layout.
///
/// A render with heights shows its own bed lanes, taken from the resolved
/// mask (7.1.4 is 12 lanes, not the 18-row display table; a slot the layout
/// does not carry must rest at the floor rather than be drawn as a lane). The
/// filter runs over all 22 slots, so a BS.2051 bed keeps `FWL/FWR/TSL/TSR`
/// instead of silently losing them to the 18-slot WFX table. A bed-only order
/// keeps the legacy eight input rows exactly as before.
fn rack_slots(order: &[mask::Speaker]) -> Vec<mask::Slot> {
    let layout = mask::mask_of_speakers(order);
    // A position outside the WFX eighteen: the four BS.2051 extensions.
    let beyond_wfx = layout & !mask::mask_of(&mask::Slot::ALL_18);
    // Sabotage (`ABRAS_SABOTAGE_RACK_WFX_ONLY=1`): filter through the WFX
    // eighteen, the pre-BS.2051 table, so the extension lanes disappear and
    // `the_rack_shows_the_resolved_bed_lanes` reds. Production reads `false`.
    let wfx_only = crate::ipc::gui_sabotage("ABRAS_SABOTAGE_RACK_WFX_ONLY");
    if order.iter().any(|s| s.is_height()) || beyond_wfx != 0 {
        let table: &[mask::Slot] = if wfx_only {
            &mask::Slot::ALL_18
        } else {
            &mask::Slot::ALL_22
        };
        table
            .iter()
            .copied()
            .filter(|s| layout & s.bit() != 0)
            .collect()
    } else {
        channels::display_slots(order)
    }
}

/// The render's tap: the core [`MeterTap`] plus the resolved order's slot list,
/// so the card can draw the core's full slot table when a render carries
/// heights or BS.2051 positions without the GUI guessing the layout from
/// settings.
struct DisplayTap {
    inner: MeterTap,
    display: CardDisplay,
}

impl abras_core::pipeline::SampleTap for DisplayTap {
    fn tap(
        &self,
        planar: &[Option<&[f64]>; abras_core::dsp::SLOTS],
        l: &[f64],
        r: &[f64],
        n: usize,
    ) {
        self.inner.tap(planar, l, r, n);
    }

    fn will_render(&self, sample_rate: u32) {
        self.inner.will_render(sample_rate);
    }

    fn will_render_order(&self, order: &[mask::Speaker]) {
        self.display.set_slots(rack_slots(order));
    }

    fn limiter_block(&self, pre_tp_lin: &[f32], gr_db: &[f32], post_tp_lin: &[f32]) {
        self.inner.limiter_block(pre_tp_lin, gr_db, post_tp_lin);
    }
}

/// The queue row's head line: phase, file name, and the Atmos tag once a probe
/// has confirmed a TrueHD stream.
fn row_head(r: &Row) -> String {
    let name = r
        .src
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| r.src.display().to_string());
    match r.atmos {
        AtmosMark::TrueHd => format!("{}  {}  · Atmos (TrueHD)", r.phase.label(), name),
        AtmosMark::Pending => format!("{}  {}  · probing Atmos…", r.phase.label(), name),
        AtmosMark::NotAtmos => format!("{}  {}", r.phase.label(), name),
    }
}

/// What the queue knows about a container's audio stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum AtmosMark {
    /// Not a TrueHD/MLP-capable container; nothing was probed.
    #[default]
    NotAtmos,
    /// A candidate extension, waiting for the background ffprobe verdict.
    Pending,
    /// Probed: the container carries a TrueHD or MLP object-capable stream.
    TrueHd,
}

/// Extensions whose container can carry a TrueHD object stream: Matroska
/// audio/video only. Raw elementary files are the ffmpeg demux's own artifact,
/// not a user format (operator decision: raw MLP/THD is out of scope), so they
/// are never candidates. The extension alone is not proof — a `.mkv` can carry
/// FLAC — so the probe still has to see `codec_name=truehd`.
fn atmos_candidate(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "mka" | "mkv"))
        .unwrap_or(false)
}

/// A file with a candidate extension starts `Pending`; anything else is
/// already settled without touching a process.
fn initial_atmos_mark(path: &std::path::Path) -> AtmosMark {
    if atmos_candidate(path) {
        AtmosMark::Pending
    } else {
        AtmosMark::NotAtmos
    }
}

/// TrueHD is the supported object stream inside containers; raw MLP/THD is
/// out of scope per the operator, so `mlp` never confirms a candidate. ffprobe
/// prints one codec name per audio stream; anything else (`flac`, `eac3`, …)
/// never makes a container object-capable — the pinned case is a `.mkv` whose
/// TrueHD stream sits next to a FLAC one.
fn is_truehd_codec(codec: Option<&str>) -> bool {
    codec
        .map(|c| c.trim().eq_ignore_ascii_case("truehd"))
        .unwrap_or(false)
}

/// Parse `ffprobe -select_streams a -show_entries stream=codec_name -of
/// default=nw=1:nk=1` output: one codec name per audio stream.
fn truehd_in_ffprobe_output(stdout: &str) -> bool {
    stdout.lines().any(|line| is_truehd_codec(Some(line)))
}

/// Probe one file's audio codecs. Runs on a worker thread with a hard 10 s
/// deadline: a file that cannot be read or stalls is `NotAtmos`, never an
/// Atmos claim, and the GUI thread never waits on it.
///
/// stdout is drained on a reader thread while the deadline polls. Without it,
/// a pathological container with thousands of audio streams could fill the
/// 64 KiB pipe buffer, block ffprobe, and turn into a spurious timeout; the
/// drain makes the deadline measure ffprobe, not the pipe.
fn probe_truehd(ffprobe: &std::path::Path, path: &std::path::Path) -> AtmosMark {
    let child = std::process::Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn();
    let Ok(mut child) = child else {
        return AtmosMark::NotAtmos;
    };
    let stdout = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut out) = stdout {
            let _ = out.read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let stdout = reader.join().unwrap_or_default();
    match status {
        Some(status) if status.success() => {
            if truehd_in_ffprobe_output(&String::from_utf8_lossy(&stdout)) {
                AtmosMark::TrueHd
            } else {
                AtmosMark::NotAtmos
            }
        }
        _ => AtmosMark::NotAtmos,
    }
}

/// What a probe verdict is keyed on: replacing a file at the same path changes
/// its length or mtime, which must invalidate the cached verdict instead of
/// keeping a stale negative for the session (the safe direction is
/// under-reporting, but a file swap is not the same file).
#[derive(Clone, PartialEq, Eq, Debug)]
struct AtmosStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

fn atmos_stamp(path: &std::path::Path) -> Option<AtmosStamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some(AtmosStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

/// Probe verdicts keyed by path: `(stamp the file had when probed, verdict)`.
type AtmosProbeMap = HashMap<PathBuf, (Option<AtmosStamp>, AtmosMark)>;

/// A cached verdict is valid only while the file still carries the stamp it
/// was probed with. `None` means "probe it again", never "not Atmos".
fn atmos_cached_mark(cache: &AtmosProbeMap, path: &std::path::Path) -> Option<AtmosMark> {
    let (stamp, mark) = cache.get(path)?;
    (*stamp == atmos_stamp(path)).then_some(*mark)
}

/// Resets the "a probe pass is in flight" latch on every exit path, including
/// a panic inside the worker: without it one bad file leaves every later
/// candidate stuck at "probing Atmos…" with no worker running.
struct AtmosProbeGuard(Arc<AtomicBool>);

impl Drop for AtmosProbeGuard {
    fn drop(&mut self) {
        // SABOTAGE (env-gated, test-only): leave the latch set. The
        // panic-safety test must fail under this.
        if ipc::gui_sabotage("ABRAS_SABOTAGE_ATMOS_PROBE_STICK") {
            return;
        }
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Queue-level render mode. `Bed` is the shared ffmpeg decode; the object mode
/// is the lossless pre-HRTF order-7 bus decoded once by the core.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum AtmosMode {
    #[default]
    Bed,
    ObjectsHoa7,
}

/// Which path a render takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AtmosRoute {
    /// The shared ffmpeg decode to a 7.1 bed (today's path; no objects).
    Bed,
    /// In-process object decode → HOA7 binaural, lossless.
    ObjectsHoa7,
}

/// The Atmos object seam is present: the CLI writes the pre-HRTF order-7
/// `hoa7-bus` WAV and the core's `input_ambisonic` stage decodes it exactly
/// once with the configured head. The end-to-end fixture test
/// (`the_object_bus_renders_through_the_ambisonic_input_exactly_once`) pins
/// that path before this switch was enabled. The runtime still needs the
/// `abras` binary and the bridge plugin directory; `start_atmos_bus` refuses
/// with its own typed reason when either is missing.
const ATMOS_OBJECTS_LIBRARY: bool = true;

/// The operator's split of the object path: the bridge/Omniphony decode is the
/// neutral stage that only builds the order-7 bus, and every coloring step —
/// the selected RT room, the measured-head HRTF and the limiter — is ours and
/// runs after it. The decoder is the part that must stay transparent; our
/// chain is where the render is made.
const ATMOS_LOSSLESS_NOTE: &str = "the bridge decode only builds the order-7 bus — unity \
                                    gains, no normalization, no HRTF, limiter or resample; \
                                    our chain then applies the selected RT room, the \
                                    measured-head HRTF and the shared trim/DC/limiter chain";

/// Why the object mode cannot run, or `None` while the seam is compiled in.
fn atmos_objects_unavailable_reason() -> Option<&'static str> {
    // SABOTAGE (env-gated, test-only): pretend the seam is compiled out, so
    // the enabled-selector test must fail.
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_DISABLED") {
        return Some("the order-7 object seam is disabled by a test flag");
    }
    (!ATMOS_OBJECTS_LIBRARY).then_some(
        "the order-7 object seam is compiled out of this build; the ffmpeg 7.1 bed is not a \
         substitute and stays off for this mode",
    )
}

/// Decide the render path. Selecting objects never falls back to the bed:
/// without the library the selection is a refusal, not a downgrade.
fn atmos_route(mode: AtmosMode, objects_available: bool) -> Result<AtmosRoute, &'static str> {
    match (mode, objects_available) {
        (AtmosMode::Bed, _) => Ok(AtmosRoute::Bed),
        (AtmosMode::ObjectsHoa7, true) => Ok(AtmosRoute::ObjectsHoa7),
        (AtmosMode::ObjectsHoa7, false) => {
            // SABOTAGE (env-gated, test-only): downgrade the object mode to the
            // ffmpeg bed. The no-fallback test must fail under this, which is
            // exactly the behavior the test exists to catch.
            if ipc::gui_sabotage("ABRAS_SABOTAGE_ATMOS_FALLBACK") {
                return Ok(AtmosRoute::Bed);
            }
            Err(
                "Atmos objects → HOA7 needs the order-7 bus seam; refusing the render rather \
                 than silently falling back to the ffmpeg 7.1 bed",
            )
        }
    }
}

/// The queue's render-mode button toggles: objects is opt-in, and the same
/// control must return to the ffmpeg bed. A one-way switch would strand the
/// session in the object path with no way back short of restarting the app.
fn toggle_atmos_mode(mode: AtmosMode) -> AtmosMode {
    // SABOTAGE (env-gated, test-only): keep the pre-fix one-way selection,
    // which could only ever set the object mode. The toggle test must fail.
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_ONE_WAY") {
        return AtmosMode::ObjectsHoa7;
    }
    match mode {
        AtmosMode::Bed => AtmosMode::ObjectsHoa7,
        AtmosMode::ObjectsHoa7 => AtmosMode::Bed,
    }
}

// ---------------------------------------------------------------------------
// Atmos object bus (Phase B): the pre-HRTF order-7 bus the CLI writes
// ---------------------------------------------------------------------------

/// The `hoa7-bus` bridge mode's output pair, written by the `abras` child into
/// the output directory. One pair of constants: a CLI contract change edits
/// these two lines. The bus is the 64-channel ACN/N3D order-7 signal
/// (`abras_core::hoa::HOA_CH`) at the stream's own rate, f32, no
/// HRTF/room/limiter — the GUI's chain does every coloring step. The GUI reads
/// this WAV through its own file path and never links the Atmos crate.
///
/// The binaural `--bridge-mode hoa7` output (2 ch, already HRTF'd) must never
/// be read here: it colors before our chain.
const ATMOS_BUS_MODE: &str = "hoa7-bus";
const ATMOS_BUS_WAV_SUFFIX: &str = ".bridge.hoa7-bus.wav";
const ATMOS_BUS_SIDECAR_SUFFIX: &str = ".bridge.hoa7-bus.oamd.json";

/// The plugin directory the CLI's bridge host loads. The GUI never links the
/// loader; it only passes this through as `--bridge-path` (same default the
/// CLI ships).
const ATMOS_BRIDGE_DIR: &str = "/usr/lib/orender";

/// Why a bus run could not start or finish. `Refused` carries the child's own
/// typed stderr line; nothing here ever turns a refusal into the ffmpeg bed.
#[derive(Debug, PartialEq, Eq)]
enum BusRunError {
    /// A bus run is already in flight: one at a time.
    Busy,
    /// The `abras` child could not be spawned.
    Spawn(String),
    /// The child exited nonzero and named the reason on stderr.
    Refused(String),
    /// The operator cancelled; the child was killed and reaped.
    Cancelled,
    /// The child succeeded but its bus WAV is unusable.
    Bus(String),
}

impl BusRunError {
    fn message(&self) -> String {
        match self {
            Self::Busy => "an Atmos bus run is already in flight".to_string(),
            Self::Spawn(e) => format!("cannot start the abras bus child: {e}"),
            Self::Refused(line) => line.clone(),
            Self::Cancelled => "Atmos bus run cancelled".to_string(),
            Self::Bus(e) => format!("the bus WAV is unusable: {e}"),
        }
    }
}

/// One validated bus WAV waiting for the shared chain, plus the media file it
/// came from so the queue keeps naming the source and not the temp bus.
struct BusReady {
    item: batch::Item,
    origin: PathBuf,
}

/// A bus run's latch and completion slot, shared with its worker thread. The
/// UI thread reads it; the worker owns it while `running`.
#[derive(Default)]
struct AtmosBusRun {
    running: bool,
    /// The child's typed refusal (or the bus/read error), for the log.
    error: Option<String>,
    /// Bus WAVs ready for the shared chain: one item per input, pointing at
    /// the 64-channel pre-HRTF bus the core's `input_ambisonic` stage decodes
    /// exactly once. The UI thread drains this into the ambisonic batch, so no
    /// worker ever touches the runner.
    ready: Vec<BusReady>,
}

/// Cap on a bus WAV read: 4 GiB of f32 is ~5.8 min of 64-ch at 48 kHz, well past
/// any program this GUI renders, and it keeps a corrupt header from asking for
/// an unbounded allocation.
const ATMOS_BUS_MAX_BYTES: u64 = 4 << 30;

/// Validate the CLI's order-7 bus WAV without copying its samples.
///
/// The bus is the 64-channel ACN/N3D order-7 signal, 32-bit float, at a
/// nonzero rate, with a whole number of frames and within the read cap. The
/// decode itself belongs to the core's `input_ambisonic` stage, which applies
/// the configured measured/BEM/snowman head exactly once; decoding here as
/// well (which this helper used to do) binauralized twice, because the stereo
/// intermediate then went through the SOFA renderer a second time.
fn validate_atmos_bus_wav(path: &std::path::Path) -> Result<(), BusRunError> {
    let (info, _data_off) = abras_core::wav::read_info(path)
        .map_err(|e| BusRunError::Bus(format!("{}: {e}", path.display())))?;
    if !info.float || info.bits != 32 {
        return Err(BusRunError::Bus(format!(
            "{}: expected 32-bit float samples, got {}-bit {}",
            path.display(),
            info.bits,
            if info.float { "float" } else { "integer" }
        )));
    }
    if info.channels as usize != HOA_CH {
        return Err(BusRunError::Bus(format!(
            "{}: expected the {HOA_CH}-channel order-7 bus, got {} channels",
            path.display(),
            info.channels
        )));
    }
    if info.rate == 0 {
        return Err(BusRunError::Bus(format!(
            "{}: zero sample rate",
            path.display()
        )));
    }
    if info.data_len > ATMOS_BUS_MAX_BYTES {
        return Err(BusRunError::Bus(format!(
            "{}: {} bytes exceeds the {} byte bus cap",
            path.display(),
            info.data_len,
            ATMOS_BUS_MAX_BYTES
        )));
    }
    if !info.data_len.is_multiple_of((HOA_CH * 4) as u64) {
        return Err(BusRunError::Bus(format!(
            "{}: {} data bytes is not a whole number of {HOA_CH}-channel f32 frames",
            path.display(),
            info.data_len
        )));
    }
    Ok(())
}

/// Resolve the `abras` executable for the bus child.
///
/// An explicit `ABRAS_BIN` wins over the PATH search — the refusal text has
/// always told the operator to set it, so ignoring it was a broken promise —
/// and an empty value counts as unset. `probe::which` only searches PATH.
fn atmos_abras_bin(env: Option<std::ffi::OsString>) -> Option<PathBuf> {
    // SABOTAGE (env-gated, test-only): ignore ABRAS_BIN, restoring the old
    // PATH-only lookup. The ABRAS_BIN test must go red under this.
    if !ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_BIN_IGNORE")
        && let Some(value) = env
    {
        let path = PathBuf::from(value);
        if !path.as_os_str().is_empty() {
            return Some(path);
        }
    }
    abras_core::probe::which("abras")
}

fn atmos_abras_bin_from_env() -> Option<PathBuf> {
    atmos_abras_bin(std::env::var_os("ABRAS_BIN"))
}

/// A unique per-process scratch directory for one bus decode run. The caller
/// creates it and [`remove_atmos_work_dir`] removes it once the shared chain
/// has consumed the bus WAVs (or the run is refused).
fn atmos_work_dir() -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "abras-atmos-bus-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}

/// Remove a bus work directory. SABOTAGE (env-gated, test-only) leaves it
/// behind so the cleanup test goes red.
fn remove_atmos_work_dir(dir: &std::path::Path) {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ATMOS_KEEP_TEMP") {
        return;
    }
    let _ = std::fs::remove_dir_all(dir);
}

/// The `abras` command line for one bus render: the CLI detects/demuxes the
/// container, decodes the objects, and writes the pre-HRTF order-7 bus WAV
/// plus its OAMD sidecar. `--bridge-mode hoa7-bus` is the only mode that may
/// appear; the binaural `hoa7` output is never requested here.
fn atmos_bus_args(
    abras: &std::path::Path,
    bridge_dir: &std::path::Path,
    input: &std::path::Path,
    out_dir: &std::path::Path,
) -> Vec<std::ffi::OsString> {
    vec![
        abras.as_os_str().to_owned(),
        "-f".into(),
        "wav".into(),
        "--bridge-render".into(),
        "--bridge-mode".into(),
        ATMOS_BUS_MODE.into(),
        "--json".into(),
        "--bridge-path".into(),
        bridge_dir.as_os_str().to_owned(),
        "-o".into(),
        out_dir.as_os_str().to_owned(),
        input.as_os_str().to_owned(),
    ]
}

/// `--bridge-probe`: the measured plugin/codec table, as JSON on stdout. The
/// probe answers what is installed, not whether a render can run.
fn bridge_probe_args(
    abras: &std::path::Path,
    bridge_dir: &std::path::Path,
) -> Vec<std::ffi::OsString> {
    let mut argv = vec![
        abras.as_os_str().to_owned(),
        "--bridge-probe".into(),
        "--bridge-path".into(),
        bridge_dir.as_os_str().to_owned(),
        "--json".into(),
    ];
    // SABOTAGE (env-gated, test-only): restore the old 3-of-6 hostile subset
    // (render/mode/path only) by dropping the probe verb. The argv test
    // `the_bridge_panel_exposes_probe_decode_and_layout` must go red.
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_BRIDGE_FLAGS") {
        argv.remove(1);
    }
    argv
}

/// `--bridge-decode`: decode one container through an installed plugin into
/// `<stem>.bridge.wav` plus its OAMD sidecar under `out_dir`.
fn bridge_decode_args(
    abras: &std::path::Path,
    bridge_dir: &std::path::Path,
    input: &std::path::Path,
    out_dir: &std::path::Path,
) -> Vec<std::ffi::OsString> {
    let mut argv = vec![
        abras.as_os_str().to_owned(),
        "--bridge-decode".into(),
        "--bridge-path".into(),
        bridge_dir.as_os_str().to_owned(),
        "--json".into(),
        "-o".into(),
        out_dir.as_os_str().to_owned(),
        input.as_os_str().to_owned(),
    ];
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_BRIDGE_FLAGS") {
        argv.remove(1);
    }
    argv
}

/// `--bridge-render --bridge-mode bed --bridge-layout`: pan the decoded OAMD
/// objects onto the named speaker bed and write `<stem>.bridge.<tag>.wav`.
fn bridge_bed_args(
    abras: &std::path::Path,
    bridge_dir: &std::path::Path,
    layout: &str,
    input: &std::path::Path,
    out_dir: &std::path::Path,
) -> Vec<std::ffi::OsString> {
    let layout = if layout == "9.1.6" { "9.1.6" } else { "7.1.4" };
    let mut argv = vec![
        abras.as_os_str().to_owned(),
        "--bridge-render".into(),
        "--bridge-mode".into(),
        "bed".into(),
        "--bridge-layout".into(),
        layout.into(),
        "--bridge-path".into(),
        bridge_dir.as_os_str().to_owned(),
        "--json".into(),
        "-o".into(),
        out_dir.as_os_str().to_owned(),
        input.as_os_str().to_owned(),
    ];
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_BRIDGE_FLAGS") {
        // Drop `--bridge-layout <bed>`: the old subset had no layout control.
        argv.remove(5);
        argv.remove(4);
    }
    argv
}

/// File-name tag the CLI uses for a bed layout (`<name>.bridge.<tag>.wav`).
/// The two 16-channel beds must not share a tag: the exact BS.2051 `9.1.6` set
/// is `916bs2051`, and `916` is the WFX set the upmixer produces (the CLI's
/// `layout_tag`, `abras-cli/src/main.rs`, is the declaration this mirrors).
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_BRIDGE_TAG=1` restores
/// the old wrong mapping (the exact set tagged `916`), so the bed-output
/// assertion `the_bridge_panel_exposes_probe_decode_and_layout` goes red.
fn bridge_layout_tag(layout: &str) -> &'static str {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_BRIDGE_TAG") {
        return if layout == "9.1.6" { "916" } else { "714" };
    }
    match layout {
        "9.1.6" => "916bs2051",
        "9.1.6-wfx" => "916",
        _ => "714",
    }
}

/// Where `--bridge-decode -o <out_dir>` puts one file's decoded WAV.
fn bridge_decode_output(input: &std::path::Path, out_dir: &std::path::Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "bridge".to_string());
    out_dir.join(format!("{stem}.bridge.wav"))
}

/// Where `--bridge-render --bridge-layout` puts one file's bed WAV.
fn bridge_bed_output(input: &std::path::Path, out_dir: &std::path::Path, layout: &str) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "bridge".to_string());
    out_dir.join(format!("{stem}.bridge.{}.wav", bridge_layout_tag(layout)))
}

/// Where the CLI puts this input's bus WAV and sidecar, so the reader does not
/// have to list the directory.
fn atmos_bus_outputs(input: &std::path::Path, out_dir: &std::path::Path) -> (PathBuf, PathBuf) {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "atmos".to_string());
    (
        out_dir.join(format!("{stem}{ATMOS_BUS_WAV_SUFFIX}")),
        out_dir.join(format!("{stem}{ATMOS_BUS_SIDECAR_SUFFIX}")),
    )
}

/// Run the bus child once. One run at a time (the latch), kill on cancel, and
/// a nonzero exit surfaces the child's own typed stderr line — never a generic
/// failure, and the caller never falls back to the ffmpeg bed.
fn run_atmos_bus_child(
    mut command: std::process::Command,
    busy: &Arc<AtomicBool>,
    cancel: &Arc<AtomicBool>,
    stdout_path: &std::path::Path,
    stderr_path: &std::path::Path,
) -> Result<(), BusRunError> {
    {
        // SABOTAGE (env-gated, test-only): drop the latch. The one-run-at-a-
        // time test must fail under this.
        let admitted = if ipc::gui_sabotage("ABRAS_SABOTAGE_ATMOS_MULTI_RUN") {
            busy.store(true, Ordering::SeqCst);
            false
        } else {
            busy.swap(true, Ordering::SeqCst)
        };
        if admitted {
            return Err(BusRunError::Busy);
        }
    }
    let result = (|| {
        let stdout = std::fs::File::create(stdout_path)
            .map_err(|e| BusRunError::Spawn(format!("{}: {e}", stdout_path.display())))?;
        let stderr = std::fs::File::create(stderr_path)
            .map_err(|e| BusRunError::Spawn(format!("{}: {e}", stderr_path.display())))?;
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(stdout))
            .stderr(std::process::Stdio::from(stderr));
        let mut child = command
            .spawn()
            .map_err(|e| BusRunError::Spawn(e.to_string()))?;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    if status.success() {
                        return Ok(());
                    }
                    let text = std::fs::read_to_string(stderr_path).unwrap_or_default();
                    let line = text
                        .lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty())
                        .unwrap_or("the abras bus child exited nonzero without a reason")
                        .to_string();
                    return Err(BusRunError::Refused(line));
                }
                Ok(None) => {
                    if cancel.load(Ordering::SeqCst) {
                        // SABOTAGE (env-gated, test-only): leave the child
                        // running. The cancel test must fail (time out) under
                        // this.
                        if !ipc::gui_sabotage("ABRAS_SABOTAGE_ATMOS_NO_KILL") {
                            let _ = child.kill();
                        }
                        let _ = child.wait();
                        return Err(BusRunError::Cancelled);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(BusRunError::Spawn(e.to_string()));
                }
            }
        }
    })();
    busy.store(false, Ordering::SeqCst);
    result
}

/// Worker half of an Atmos bus batch: per input, run the child into its own
/// scratch directory and validate the 64-channel bus WAV it wrote. No decode
/// happens here: the bus itself becomes the render item, so the core's
/// `input_ambisonic` stage applies the configured head exactly once. A refusal
/// stops the batch with its typed text; it never queues the ffmpeg bed.
#[allow(clippy::too_many_arguments)]
fn run_atmos_bus_batch(
    items: &[batch::Item],
    abras: &std::path::Path,
    bridge_dir: &std::path::Path,
    busy: &Arc<AtomicBool>,
    cancel: &Arc<AtomicBool>,
    work_dir: &std::path::Path,
) -> Result<Vec<BusReady>, BusRunError> {
    let mut ready = Vec::with_capacity(items.len());
    for (n, item) in items.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            return Err(BusRunError::Cancelled);
        }
        // One directory per input: two sources with the same stem must not
        // overwrite each other's bus, and everything is removed with the run.
        let out_dir = work_dir.join(format!("item-{n}"));
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| BusRunError::Spawn(format!("{}: {e}", out_dir.display())))?;
        let (bus_wav, _sidecar) = atmos_bus_outputs(&item.src, &out_dir);
        let mut argv = atmos_bus_args(abras, bridge_dir, &item.src, &out_dir);
        let program = argv.remove(0);
        let mut command = std::process::Command::new(program);
        command.args(argv);
        let stdout_path = work_dir.join(format!("bus-{n}.json"));
        let stderr_path = work_dir.join(format!("bus-{n}.stderr"));
        run_atmos_bus_child(command, busy, cancel, &stdout_path, &stderr_path)?;
        validate_atmos_bus_wav(&bus_wav)?;
        let mut next = batch::Item::new(bus_wav, item.dst.clone());
        let from = format!("Atmos objects bus from {}", item.src.display());
        next.note = Some(match item.note.as_deref() {
            Some(n) if !n.is_empty() => format!("{n}; {from}"),
            _ => from,
        });
        ready.push(BusReady {
            item: next,
            origin: item.src.clone(),
        });
    }
    Ok(ready)
}

// ---------------------------------------------------------------------------
// Startup mode chooser and dependency health scan
// ---------------------------------------------------------------------------

/// Which shell the app opens into. `App::mode_chosen == None` means the
/// first-frame chooser is still up and no Advanced control exists yet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StartMode {
    Easy,
    Advanced,
}

/// One action on the chooser. Live playback enters the Advanced shell with the
/// daemon Playback window already open — the Easy-mode entry the operator
/// asked for; the wizard is never duplicated here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StartPick {
    Easy,
    Advanced,
    LivePlayback,
}

/// Apply a chooser pick: the transition itself, kept free of `App` so the test
/// calls it with three locals instead of reading the source text. Only
/// `App::mode_pick` mutates the shell with it.
fn mode_pick(
    pick: StartPick,
    mode_chosen: &mut Option<StartMode>,
    easy_open: &mut bool,
    player_open: &mut bool,
) {
    match pick {
        StartPick::Easy => {
            *mode_chosen = Some(StartMode::Easy);
            *easy_open = true;
        }
        StartPick::Advanced => *mode_chosen = Some(StartMode::Advanced),
        StartPick::LivePlayback => {
            *mode_chosen = Some(StartMode::Advanced);
            *player_open = true;
        }
    }
}

/// The first-frame "Choose mode" window. Returns the operator's pick, if any.
/// Drawn before any Advanced panel exists, so nothing behind it is clickable.
/// Choosing Easy only sets `easy_ui.open`; if the wizard itself cannot run it
/// reports that in its own window, and this chooser never panics over it.
fn mode_chooser(ctx: &egui::Context) -> Option<StartPick> {
    let mut picked = None;
    egui::Window::new("Choose mode")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .default_width(380.0)
        .show(ctx, |ui| {
            ui.heading("ABRAS");
            ui.label("How do you want to start?");
            ui.add_space(6.0);
            if ui
                .add(
                    egui::Button::new("Easy mode — guided profile")
                        .min_size(egui::vec2(340.0, 36.0)),
                )
                .on_hover_text("Step-by-step: measure or pick a head, bake a profile, render.")
                .clicked()
            {
                picked = Some(StartPick::Easy);
            }
            if ui
                .add(
                    egui::Button::new("Advanced — the full window")
                        .min_size(egui::vec2(340.0, 36.0)),
                )
                .on_hover_text("Queue, tabs, meters and every render setting.")
                .clicked()
            {
                picked = Some(StartPick::Advanced);
            }
            ui.separator();
            if ui
                .add(egui::Button::new("Live playback… (daemon)"))
                .on_hover_text(
                    "Open the Advanced window with the daemon Playback panel: live playback \
                     driven from the start, not only from the Advanced tab.",
                )
                .clicked()
            {
                picked = Some(StartPick::LivePlayback);
            }
            ui.weak("Live playback needs the abras-pipewire daemon running.");
        });
    picked
}

/// What the startup scan's slot holds.
///
/// Three states, not two: `Unavailable` is a scan that could not run at all,
/// kept apart from `Report` so a failed probe is never mistaken for the
/// all-clear an empty report means.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum HealthSlot {
    #[default]
    Pending,
    Report(Vec<DepCheck>),
    Unavailable(String),
}

/// What the startup notice must show for a slot, as data the test can assert.
#[derive(Clone, Debug, PartialEq, Eq)]
enum HealthNotice {
    Pending,
    Unavailable(String),
    Missing(Vec<DepCheck>),
}

fn health_notice(slot: &HealthSlot) -> HealthNotice {
    match slot {
        HealthSlot::Pending => HealthNotice::Pending,
        HealthSlot::Unavailable(why) => HealthNotice::Unavailable(why.clone()),
        HealthSlot::Report(report) => {
            HealthNotice::Missing(report.iter().filter(|d| !d.present).cloned().collect())
        }
    }
}

/// One dependency the startup scan reports on.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DepCheck {
    name: &'static str,
    present: bool,
    /// What breaks without it, in the operator's terms.
    affects: &'static str,
    /// Official download page (https), or the project's own handoff doc.
    url: &'static str,
}

/// The probes' answers, injected so the mapping is testable without a host.
#[derive(Clone, Debug, Default)]
struct DepFacts {
    ffmpeg: bool,
    ffprobe: bool,
    abras: bool,
    bridge_dir: bool,
    daemon: bool,
    out_dir_writable: bool,
    profile_dir_writable: bool,
}

/// Map the facts to the operator-facing report. Missing items carry what will
/// break and where to get the piece; nothing here blocks the window.
fn dependency_report(facts: &DepFacts) -> Vec<DepCheck> {
    let report = vec![
        DepCheck {
            name: "ffmpeg",
            present: facts.ffmpeg,
            affects: "every render: demux, decode and encode; batch ingest",
            url: "https://ffmpeg.org/download.html",
        },
        DepCheck {
            name: "ffprobe",
            present: facts.ffprobe,
            affects: "source probe, plan/dry run, TrueHD/Atmos detection",
            url: "https://ffmpeg.org/download.html",
        },
        DepCheck {
            name: "abras binary",
            present: facts.abras,
            affects: "Atmos objects → HOA7 bus (child seam) and bridge capability probes",
            // The release ships README.md next to the binary's docs
            // (`scripts/release.sh`), not the development handoffs, so the
            // link must name a file that exists in both trees.
            url: "README.md",
        },
        DepCheck {
            name: "/usr/lib/orender plugins",
            present: facts.bridge_dir,
            affects: "Atmos/TrueHD object decode through the bridge host",
            url: "README.md",
        },
        DepCheck {
            name: "abras-pipewire daemon",
            present: facts.daemon,
            affects: "live playback: Playback window and the chooser's live entry",
            url: "https://pipewire.org",
        },
        DepCheck {
            name: "output folder writable",
            present: facts.out_dir_writable,
            affects: "renders cannot write their files",
            url: "",
        },
        DepCheck {
            name: "profile folder writable",
            present: facts.profile_dir_writable,
            affects: "profiles, config save/load and baked datasets cannot be written",
            url: "",
        },
    ];
    // SABOTAGE (env-gated, test-only): hide every missing item. The mapping
    // test must fail under this.
    if ipc::gui_sabotage("ABRAS_SABOTAGE_HEALTH_HIDE") {
        return report.into_iter().filter(|d| d.present).collect();
    }
    report
}

/// Can this directory take a new file? Creates it first (the app does the same
/// before a render); the probe file is removed immediately.
fn dir_writable(dir: &std::path::Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".abras-write-probe-{}", std::process::id()));
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// A resolved tool program is present. A bare name (the default) is a PATH
/// lookup; a named path must exist, the same reading `ToolPaths` and the
/// daemon resolver apply to the environment pins.
fn tool_present(program: &std::path::Path) -> bool {
    if program.is_absolute() || program.components().count() > 1 {
        program.is_file()
    } else {
        program
            .to_str()
            .is_some_and(|name| abras_core::probe::which(name).is_some())
    }
}

/// Project docs are files in this repo, not web pages; a `file://` URL makes
/// them clickable in the startup notice the same way an https link is.
///
/// Release builds resolve the installed docs next to the binary, not the
/// build-time checkout: `env!` expands to a string literal, which
/// `--remap-path-prefix` cannot rewrite, so a release binary must not carry
/// the manifest path at all.
fn project_doc_url(rel: &str) -> String {
    // env! expands to a string literal; --remap-path-prefix cannot rewrite it.
    #[cfg(debug_assertions)]
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    #[cfg(not(debug_assertions))]
    let root = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("../share/doc/abras")))
        .unwrap_or_else(|| std::path::PathBuf::from("docs"));
    let path = root.join(rel).to_string_lossy().replace('\\', "/");
    if path.starts_with('/') {
        format!("file://{path}")
    } else {
        format!("file:///{path}")
    }
}

/// Probe the host once, on a worker thread. `Tools::discover` runs
/// `ffmpeg -version`; the tool and daemon lookups honor the same environment
/// pins the render and IPC paths honor (`ABRAS_BIN`, `ABRAS_PIPEWIRE_BIN`); the
/// two write probes touch the configured folders. Bounded by process launch
/// behaviour, never the UI.
fn scan_dependencies(out_dir: &std::path::Path, profile_dir: &std::path::Path) -> DepFacts {
    let tools = abras_core::probe::Tools::discover();
    DepFacts {
        ffmpeg: tools.ffmpeg.is_file(),
        ffprobe: tools.ffprobe.is_file(),
        abras: tool_present(&easy_ui::ToolPaths::resolve().render),
        bridge_dir: std::path::Path::new(ATMOS_BRIDGE_DIR).is_dir(),
        daemon: matches!(
            abras_core::easy_mode::resolve_pipewire_bin(None),
            abras_core::easy_mode::DaemonTarget::Daemon(_)
        ),
        out_dir_writable: dir_writable(out_dir),
        profile_dir_writable: dir_writable(profile_dir),
    }
}

/// One row of the queue table.
struct Row {
    src: PathBuf,
    dst: PathBuf,
    phase: Phase,
    note: String,
    /// Why this file's destination is not the obvious one, from discovery.
    ///
    /// Kept apart from `note` on purpose: `note` is overwritten by the runner the moment
    /// the file starts, and a file that had to be written somewhere other than where its
    /// name pointed is worth knowing before it runs, not just after.
    collision: String,
    /// TrueHD/Atmos detection for this container (App-local; never persisted).
    atmos: AtmosMark,
}

impl Row {
    /// The one line to show beside the file name: the result if the file has run, and
    /// otherwise the reason its output path moved.
    fn shout(&self) -> &str {
        if self.note.is_empty() {
            &self.collision
        } else {
            &self.note
        }
    }

    fn tooltip(&self) -> String {
        let mut s = format!("\u{2192} {}", self.dst.display());
        if !self.collision.is_empty() {
            s.push('\n');
            s.push_str(&self.collision);
        }
        if !self.note.is_empty() {
            s.push('\n');
            s.push_str(&self.note);
        }
        s
    }
}

/// A profile Bake runs on a worker thread and reports through this slot.
///
/// The bake reads and writes files (and may rewrite a SOFA's ITD), so it never runs
/// on the UI thread; the panel polls the slot and renders the log lines.
#[derive(Default)]
struct BakeState {
    running: bool,
    ok: Option<bool>,
    lines: Vec<String>,
}

/// Result of one background queue discovery pass, tagged with its generation.
struct QueueScanOut {
    generation: u64,
    rows: Vec<Row>,
    skipped: usize,
}

pub struct App {
    settings: Settings,
    /// The egui context, kept so worker threads can ask for a repaint without
    /// borrowing the frame's context.
    egui_ctx: egui::Context,
    /// Selected 3D sub-page.
    three_d_section: ThreeDSection,
    /// Last HUTUBS ranking: top subjects with their weighted distance.
    hutubs_rank: Option<Result<Vec<(u32, f64)>, String>>,
    /// Result of the last ear-landmark seed import check (left/right text).
    ear_landmark_status: Option<String>,
    /// The HUTUBS subject a Bake should export, when the user picked one.
    hutubs_match: Option<(u32, f64)>,
    /// Bake worker slot.
    bake: Arc<Mutex<BakeState>>,
    /// Baked profiles found under `settings.profile_dir`, newest name order.
    profile_list: Vec<PathBuf>,
    profiles_dirty: bool,
    /// The sidecar whose Delete button is armed, waiting for the confirming
    /// second click. Cleared by any other profile action and by refresh.
    profile_delete_arm: Option<PathBuf>,
    /// Background queue discovery: worker slot and generation counter.
    queue_scan: Arc<Mutex<Option<QueueScanOut>>>,
    queue_generation: u64,
    /// True while a dry-run plan is being built on its worker.
    dry_run_busy: Arc<AtomicBool>,
    tools: Tools,
    /// Filled in by a background probe: `probe_caps` runs ffmpeg several times and
    /// a window that appears a second later is better than one that appears frozen.
    caps: Mutex<Option<Caps>>,
    runner: Runner,
    /// The XTC tab's background `abras` children, when a batch was started
    /// through the canceller. Kept after it finishes so the log stays visible.
    xtc_job: Option<xtc_ui::XtcRenderJob>,
    /// The XTC design preview, keyed by the config it was computed from.
    xtc_panel: xtc_ui::XtcPanelState,
    /// True once the finished XTC job has been folded into the log/status, so
    /// the poll cannot report it twice.
    xtc_reported: bool,
    cards: Cards,
    /// The meter selectors the existing cards were built with. When the
    /// settings' selectors differ, the next frame rebuilds every card's
    /// followers ([`Cards::reconfigure`]) and updates this.
    applied_meter_options: MeterOptions,
    palette: Palette,
    /// What is installed in the context right now, so the palette is rewritten on a
    /// change rather than sixty times a second.
    installed: Option<Palette>,
    tab: Tab,
    queue: Vec<Row>,
    queue_filter: QueueFilter,
    queue_search: String,
    pick: Option<PickTarget>,
    browser: Browser,
    /// Editable/pasteable path buffers kept synced with `settings.out_dir` / `settings.ir_file` / `settings.room_json`.
    out_dir_text: String,
    ir_file_text: String,
    room_json_text: String,
    head_mesh_text: String,
    /// Interactive Hear-to-Hear Bayesian Active Personalization A/B loop state.
    personalizer: PersonalizationSession,
    /// One-line result of the last Hear-to-Hear audition request (played, or why not).
    personalizer_note: Option<String>,
    /// The Hear-to-Hear trial whose pair was last handed to the daemon, so a
    /// new trial plays once and a repaint never restarts it.
    personalizer_presented: Option<usize>,
    log: Vec<(Level, String)>,
    summary: Option<Summary>,
    /// Every file that has finished this session, with the levels it was measured at.
    ///
    /// This is the reason the report carries true peak, sample peak and RMS at all. The
    /// live bars fall to rest in a third of a second, which is what a bar should do and
    /// the opposite of what a record needs: after a render the user asks "did that one
    /// come in over the ceiling", and the answer has to still be on the screen. Kept
    /// across runs, cleared by hand, newest first.
    history: Vec<MeterRow>,
    /// Delivery loudness/true-peak target used to grade finished files in `history`.
    delivery_target: DeliveryTarget,
    /// The file the queue, the meter cards, and the finished list are all pointing
    /// at, as a queue index rather than a list position: the three views filter and
    /// order their rows differently, and the queue index is the only name they share.
    selected_queue: Option<usize>,
    /// A click selected a file after the panels above the clicked one had already
    /// drawn this frame; the next frame scrolls every sibling list to it.
    scroll_selected_next: bool,
    /// True on the frame that consumes `scroll_selected_next`.
    scroll_selected: bool,
    /// Finished rows already on screen, and the finished list's pixel offset. The
    /// list is newest first, so a new row is inserted at the top: when the user has
    /// scrolled away from the top, the offset is advanced by the inserted height so
    /// the rows under the cursor do not slide.
    history_seen: usize,
    history_offset: f32,
    /// Average height of one finished row, measured from the scroll area's own
    /// content so the prepend compensation uses the height that was laid out.
    history_row_h: f32,
    status: String,
    show_caps: bool,
    dry_run: Arc<Mutex<Option<DryRun>>>,
    log_scroll: bool,
    last_repaint: std::time::Instant,
    /// Cached NVIDIA CUDA hardware probe (probed once at startup; never stalls the UI loop).
    cuda_hw: Option<CudaDeviceDetail>,
    /// Non-blocking background multi-arch `nvcc --fmad=false` + `cuobjdump --dump-sass` audit state.
    cuda_audit: Arc<Mutex<CudaAuditUiState>>,
    /// The most recent finished render, kept whole so the HUD can show its own numbers.
    last_report: Option<Report>,
    /// BEZ2018a cochlea probe, computed once on a worker thread for the HUD.
    cochlea_probe: Arc<Mutex<hud::ProbeSlot>>,
    show_hud: bool,
    /// Set by the HUD viewport when its OS window is closed; the next frame
    /// clears `show_hud` so the toggle and the window agree.
    hud_close: Arc<AtomicBool>,
    /// LUFS-matched A/B: the last result and, while one runs, the background job.
    ab: AbUi,
    /// Client half of the abras-pipewire control socket. Never opens audio.
    ipc: ipc::Client,
    /// Latest real telemetry snapshot; `None` while no daemon has answered.
    live_state: Option<ipc::DaemonState>,
    /// Whether this session asked the daemon for telemetry pushes.
    live_subscribed: bool,
    /// Local slider values, seeded once from the daemon snapshot.
    live_gain_db: Option<f32>,
    live_pose: Option<ipc::PoseState>,
    /// Set the instant the user enables tracking. Until a snapshot reflects it
    /// (or two seconds pass), the pose sliders stay gated; a refused toggle
    /// therefore cannot lock them forever.
    tracking_requested_at: Option<std::time::Instant>,
    /// Daemon-streamed playback: the open track and the window that drives it.
    /// `None` until a FLAC is opened; dropping it shuts the sender thread down.
    player: Option<playback::Playback>,
    player_open: bool,
    player_track: Option<PathBuf>,
    player_path_text: String,
    player_error: Option<String>,
    /// A `Playback::open` in flight on its own worker: the connect, handshake
    /// and container probe never run on the egui thread. The Playback window
    /// draws a pending line and [`poll_player_loading`] folds the result in,
    /// bounded by [`PLAYER_OPEN_DEADLINE`].
    player_loading: Option<PlayerLoading>,
    player_seek_secs: f32,
    /// A GUI-triggered "Stop audio host" running off the egui thread.
    /// `DaemonAudition::stop_host` blocks for up to `HOST_STOP_WAIT` plus the
    /// shutdown deadline, so the worker reports through this channel and the
    /// Playback window drains it once per frame.
    host_stop: Option<std::sync::mpsc::Receiver<Result<(), String>>>,
    /// The last host-stop line, shown beside the lease in the Playback window.
    host_stop_note: Option<String>,
    /// Live chain controls in the Playback window: the selected source ids,
    /// the output trim, and the renderer the operator wants applied. Every
    /// Apply sends a typed v1 command; the daemon refuses what it cannot
    /// rebuild live instead of silently ignoring it.
    live_room: String,
    live_head: String,
    live_renderer: String,
    live_output_gain_db: f32,
    /// One `list_sources` per connection: reset when the link drops.
    live_sources_requested: bool,
    /// The Scan page's in-app `abras-scan` run: the previewed `scan_args()`
    /// (or `ear_graft_args()`) executed through the Easy-Mode tool runner,
    /// with its stderr streamed into the panel.
    scan_job: Option<easy_ui::ToolJob>,
    /// Whether the finished job's outcome has been pushed to the log once.
    scan_job_reported: bool,
    /// The control socket this app connected to; the PCM socket is its sibling.
    daemon_path: Option<PathBuf>,
    /// Guided Easy-mode wizard (closure-fix's `easy_ui`): owns its window
    /// visibility; `show` is the only draw entry point.
    easy_ui: easy_ui::EasyUi,
    /// Export window (HeSuVi WAV, APO config, BEM SOFA); the module owns its
    /// own controls and window title.
    export_ui: export_ui::ExportUi,
    /// Headphone compensation: AutoEq preset import and canal-peak tuner.
    hptf: hptf_ui::HpftUi,
    /// Blind ABX harness: randomizes the A/B identity per trial and keeps a
    /// signed, hash-chained p-value log.
    abx: abx_ui::AbxPanel,
    /// Shared audible A/B backend: the canal tuner and the Hear-to-Hear loop
    /// both stream through this one daemon session.
    audition: audition::DaemonAudition,
    /// MCP config window: open flag, the PATH lookup result, whether it has
    /// been run this session, the repo path shown, and the opt-in write flag
    /// (read-only is the default).
    mcp_open: bool,
    mcp_bin: Option<PathBuf>,
    mcp_bin_checked: bool,
    mcp_repo_text: String,
    mcp_enable_writes: bool,
    /// `--install-prefix` for the copied MCP command; empty = CLI default.
    mcp_install_prefix: String,
    /// Queue-level Atmos mode (App-local; the CLI decides its own) and the
    /// TrueHD probe verdicts keyed by path. One background pass at a time.
    atmos_mode: AtmosMode,
    atmos_probes: Arc<Mutex<AtmosProbeMap>>,
    atmos_probing: Arc<AtomicBool>,
    /// Phase B object bus: one batch at a time, its cancel flag, and the bus
    /// WAVs its worker leaves for the UI thread to hand to the chain. The work
    /// directory is owned by the app and removed when the render finishes (or
    /// the run is refused), never left in the temp dir.
    atmos_bus_run: Arc<Mutex<AtmosBusRun>>,
    atmos_bus_cancel: Arc<AtomicBool>,
    atmos_bus_work: Option<PathBuf>,
    /// The CLI bridge surface beyond the bus render: one probe/decode/bed
    /// child at a time, its captured stdout/stderr, and the scratch dir the
    /// decode/bed outputs land in. `--bridge-layout` is the speaker bed the
    /// bed render pans onto.
    bridge_job: Option<easy_ui::ToolJob>,
    bridge_job_reported: bool,
    bridge_layout: String,
    bridge_work: Option<PathBuf>,
    /// The file a finished bridge tool must have written (`None` for the
    /// probe, which reports on stdout).
    bridge_expect: Option<PathBuf>,
    /// First-frame mode chooser: `None` until the operator picks Easy or
    /// Advanced, and nothing else draws while it is up.
    mode_chosen: Option<StartMode>,
    /// Startup dependency scan: one-shot latch, report slot, dismissal.
    health_started: bool,
    health: Arc<Mutex<HealthSlot>>,
    health_open: bool,
    health_dismissed: bool,
    /// The Easy wizard's audition control socket currently in force, if any.
    /// `None` means the daemon controls use the default socket.
    playback_socket: Option<PathBuf>,
}

/// A/B window state.
#[derive(Default)]
struct AbUi {
    open: bool,
    /// Which rendered side the window highlights. This build has no audio device,
    /// so the switch selects the file the operator listens to elsewhere; it is not
    /// a live crossfade.
    listening_to_bypass: bool,
    job: Option<Arc<Mutex<AbJob>>>,
    result: Option<Result<ab::AbReport, String>>,
}

#[derive(Default)]
struct AbJob {
    running: bool,
    result: Option<Result<ab::AbReport, String>>,
}

#[derive(Clone, Default)]
struct CudaAuditUiState {
    running: bool,
    ok: Option<bool>,
    lines: Vec<String>,
}

/// A planned render, shown without writing anything.
#[derive(Clone)]
struct DryRun {
    src: PathBuf,
    lines: Vec<String>,
    error: Option<String>,
}

/// Sentinel for a finished row whose queue entry no longer exists (removed by hand
/// or the queue cleared). No real queue index can collide with it, so an unlinked
/// row never lights up as selected by accident.
const QUEUE_ROW_GONE: usize = usize::MAX;

/// One finished file, as the meters remembered it.
///
/// The strings are built once, when the file finishes, rather than formatted every frame:
/// a queue of two thousand files redraws sixty times a second and should not be asked to
/// re-render two thousand float formats to do it.
struct MeterRow {
    /// Output filename (basename), for structured CSV/JSON export.
    filename: String,
    /// Compact levels for the list row.
    levels: String,
    /// The same measurement in full, for copying.
    text: String,
    /// Measured true peak, detector ratio, sample peak, RMS, and BS.1770-5 loudness.
    true_peak_dbtp: f64,
    true_peak_ratio: String,
    sample_peak_dbfs: Vec<f64>,
    rms_dbfs: Vec<f64>,
    loudness: Option<LoudnessReport>,
    /// Which queue row produced this row; [`QUEUE_ROW_GONE`] once that row has
    /// been removed or the queue cleared. The history outlives the queue and is
    /// drawn newest first, so the queue index is the only stable name the three
    /// views share.
    queue_index: usize,
    /// Came in at or over 0 dBTP, or failed to render.
    hot: bool,
    ok: bool,
}

/// A dB figure the user can read, including the one value that has no logarithm.
fn db(v: f64) -> String {
    if v == f64::NEG_INFINITY {
        "−inf".to_string()
    } else if !v.is_finite() {
        "n/a".to_string()
    } else {
        format!("{v:+.2}")
    }
}

/// RFC 4180 CSV field escaping.
fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn fmt_csv_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.3}"),
        _ => String::new(),
    }
}

/// Export session history as RFC 4180 CSV, newest first, graded against `target`.
fn history_csv(rows: &[MeterRow], target: DeliveryTarget) -> String {
    let mut out = String::from(
        "file,true_peak_dbtp,tp_ratio,sample_peak_l_dbfs,sample_peak_r_dbfs,\
         rms_l_dbfs,rms_r_dbfs,integrated_lufs,momentary_max_lufs,\
         short_term_max_lufs,lra_lu,plr_db,correlation,compliance\n",
    );
    for row in rows.iter().rev() {
        let comp = target.evaluate(row.true_peak_dbtp, row.loudness).badge();
        let l = row.loudness;
        let fields = [
            csv_escape(&row.filename),
            fmt_csv_f64(row.true_peak_dbtp.is_finite().then_some(row.true_peak_dbtp)),
            csv_escape(&row.true_peak_ratio),
            fmt_csv_f64(row.sample_peak_dbfs.first().copied()),
            fmt_csv_f64(row.sample_peak_dbfs.get(1).copied()),
            fmt_csv_f64(row.rms_dbfs.first().copied()),
            fmt_csv_f64(row.rms_dbfs.get(1).copied()),
            fmt_csv_f64(l.and_then(|x| x.integrated_lufs)),
            fmt_csv_f64(l.and_then(|x| x.momentary_max_lufs)),
            fmt_csv_f64(l.and_then(|x| x.short_term_max_lufs)),
            fmt_csv_f64(l.and_then(|x| x.lra_lu)),
            fmt_csv_f64(l.and_then(|x| x.plr_db)),
            fmt_csv_f64(l.map(|x| x.correlation)),
            csv_escape(&comp),
        ];
        out.push_str(&fields.join(","));
        out.push('\n');
    }
    out
}

/// Export session history as pretty-printed JSON, newest first, graded against `target`.
fn history_json(rows: &[MeterRow], target: DeliveryTarget) -> String {
    let finite_or_null = |v: Option<f64>| match v {
        Some(x) if x.is_finite() => serde_json::json!(x),
        _ => serde_json::Value::Null,
    };
    let arr: Vec<serde_json::Value> = rows
        .iter()
        .rev()
        .map(|row| {
            let comp = target.evaluate(row.true_peak_dbtp, row.loudness).badge();
            serde_json::json!({
                "file": row.filename,
                "true_peak_dbtp": finite_or_null(Some(row.true_peak_dbtp)),
                "true_peak_ratio": row.true_peak_ratio,
                "sample_peak_dbfs": row.sample_peak_dbfs.iter().map(|&x| finite_or_null(Some(x))).collect::<Vec<_>>(),
                "rms_dbfs": row.rms_dbfs.iter().map(|&x| finite_or_null(Some(x))).collect::<Vec<_>>(),
                "loudness": row.loudness,
                "delivery_target": target.label(),
                "compliance": comp,
            })
        })
        .collect();
    serde_json::to_string_pretty(&arr).unwrap_or_else(|_| "[]".to_string())
}

impl MeterRow {
    fn from_report(r: &Report, queue_index: usize) -> Self {
        let name = r
            .output
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let list = |v: &[f64]| {
            if v.is_empty() {
                "—".to_string()
            } else {
                v.iter().map(|x| db(*x)).collect::<Vec<_>>().join("/")
            }
        };
        let mut levels = format!(
            "{} — tp {} dBTP @{} · peak {} dBFS · rms {} dBFS",
            name,
            db(r.true_peak_dbtp),
            r.true_peak_ratio.label(),
            list(&r.sample_peak_dbfs),
            list(&r.rms_dbfs)
        );
        if let Some(l) = r.loudness
            && let Some(short) = l.short_line()
        {
            levels.push_str(" · ");
            levels.push_str(&short);
            levels.push_str(&format!(" · ρ {:+.2}", l.correlation));
        }
        // DC follows the rule the CLI headline uses: measured on every file, printed in the
        // full copy text on every file, and on the row a person scans only when some channel
        // is over the threshold where an offset is a finding instead of a floor.
        if let Some(n) = Report::dc_notice(&r.dc_offset) {
            levels.push_str(" · ");
            levels.push_str(&n);
        }
        let hot = r.true_peak_dbtp > -0.05
            || r.limiter.as_ref().is_some_and(|l| !l.within_ceiling())
            // A file whose own decoded measurement disagrees with the stream is as urgent
            // as one that overhangs the ceiling: the headline number is not the number on
            // disk, and the row that says "-3.61 dBTP" about a file that clamped to zero is
            // the row nobody should have to read closely to distrust.
            || r.delivered_note.is_some();
        Self {
            filename: name.clone(),
            queue_index,
            levels,
            text: format!("{}\n{}", name, r.peak_line()),
            true_peak_dbtp: r.true_peak_dbtp,
            true_peak_ratio: r.true_peak_ratio.label().to_string(),
            sample_peak_dbfs: r.sample_peak_dbfs.clone(),
            rms_dbfs: r.rms_dbfs.clone(),
            loudness: r.loudness,
            hot,
            ok: true,
        }
    }
}

/// How long the Playback window's pending state waits for the `Playback::open`
/// worker before it reports a typed timeout. The worker keeps the playback
/// client's 2 s handshake budget; a bound-but-unserved PCM reservation (a
/// preset-room build) can take minutes, so this deadline exists to give the
/// operator a way out of the wait, not as a daemon budget. The worker is
/// abandoned, never joined: it may be blocked in a connect with no timeout.
const PLAYER_OPEN_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);

/// A `Playback::open` running on its own worker. The connect, handshake and
/// container probe are blocking calls, so they are off the egui thread; the
/// window draws a pending line until the result lands or the deadline expires.
struct PlayerLoading {
    path: PathBuf,
    started: std::time::Instant,
    rx: std::sync::mpsc::Receiver<Result<playback::Playback, String>>,
}

/// One poll of a worker result channel. Pure, so the pending/expired/ready
/// transitions are unit-testable without a socket or an egui context.
#[derive(Debug, PartialEq)]
enum LoadPoll<T> {
    /// Nothing yet, and the deadline has not passed.
    Pending,
    /// The deadline passed with nothing on the channel.
    Expired,
    /// The worker sent its result.
    Done(T),
    /// The worker exited without sending (its sender was dropped).
    Lost,
}

fn poll_load<T>(
    rx: &std::sync::mpsc::Receiver<T>,
    started: std::time::Instant,
    now: std::time::Instant,
    deadline: std::time::Duration,
) -> LoadPoll<T> {
    match rx.try_recv() {
        Ok(value) => LoadPoll::Done(value),
        Err(std::sync::mpsc::TryRecvError::Disconnected) => LoadPoll::Lost,
        Err(std::sync::mpsc::TryRecvError::Empty) => {
            if now.saturating_duration_since(started) >= deadline {
                LoadPoll::Expired
            } else {
                LoadPoll::Pending
            }
        }
    }
}

/// Stop the audio host this window owns, off the egui thread.
///
/// `DaemonAudition::stop_host` blocks for up to `HOST_STOP_WAIT` (2 s) plus the
/// shutdown reply deadline; the Playback window must never wait on it (design
/// §1.4). The returned receiver yields at most one report; a worker that could
/// not be spawned drops its sender, which the drain reads as a lost worker.
fn spawn_host_stop(
    audition: &audition::DaemonAudition,
) -> std::sync::mpsc::Receiver<Result<(), String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    let audition = audition.clone();
    let _ = std::thread::Builder::new()
        .name("abras-host-stop".to_string())
        .spawn(move || {
            let _ = tx.send(audition.stop_host().map_err(|error| error.to_string()));
        });
    rx
}

/// Collect a finished host-stop report, if any, into `note`.
fn drain_host_stop(
    slot: &mut Option<std::sync::mpsc::Receiver<Result<(), String>>>,
    note: &mut Option<String>,
) {
    let outcome = slot.as_ref().map(|rx| rx.try_recv());
    match outcome {
        Some(Ok(Ok(()))) => {
            *slot = None;
            *note = Some("audio host stopped".to_string());
        }
        Some(Ok(Err(error))) => {
            *slot = None;
            *note = Some(format!("host stop refused: {error}"));
        }
        Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
            *slot = None;
            *note = Some("the host-stop worker stopped without a result".to_string());
        }
        Some(Err(std::sync::mpsc::TryRecvError::Empty)) | None => {}
    }
}

impl App {
    fn new(cc: &CreationContext<'_>) -> Self {
        let settings = Settings::default();
        let out_dir_text = settings.out_dir.display().to_string();
        let ir_file_text = settings.ir_file.display().to_string();
        // One backend for both audible A/B paths; the tuner gets a clone that
        // shares the same worker and PCM session.
        let audition = audition::DaemonAudition::new();
        let mut app = Self {
            settings,
            egui_ctx: cc.egui_ctx.clone(),
            three_d_section: ThreeDSection::default(),
            hutubs_rank: None,
            hutubs_match: None,
            ear_landmark_status: None,
            bake: Arc::new(Mutex::new(BakeState::default())),
            profile_list: Vec::new(),
            profiles_dirty: true,
            profile_delete_arm: None,
            queue_scan: Arc::new(Mutex::new(None)),
            queue_generation: 0,
            dry_run_busy: Arc::new(AtomicBool::new(false)),
            tools: Tools::discover(),
            caps: Mutex::new(None),
            runner: Runner::new(),
            xtc_job: None,
            xtc_panel: xtc_ui::XtcPanelState::default(),
            xtc_reported: true,
            cards: Cards::default(),
            applied_meter_options: MeterOptions::DEFAULT,
            palette: Palette::default(),
            installed: None,
            tab: Tab::Engine,
            queue: Vec::new(),
            queue_filter: QueueFilter::All,
            queue_search: String::new(),
            pick: None,
            browser: Browser::default(),
            out_dir_text,
            ir_file_text,
            room_json_text: String::new(),
            head_mesh_text: String::new(),
            personalizer: PersonalizationSession::new(),
            personalizer_note: None,
            personalizer_presented: None,
            log: Vec::new(),
            summary: None,
            history: Vec::new(),
            delivery_target: DeliveryTarget::default(),
            selected_queue: None,
            scroll_selected_next: false,
            scroll_selected: false,
            history_seen: 0,
            history_offset: 0.0,
            history_row_h: 17.0,
            status: "idle".to_string(),
            show_caps: false,
            dry_run: Arc::new(Mutex::new(None)),
            log_scroll: true,
            last_repaint: std::time::Instant::now(),
            cuda_hw: cuda_hardware_detail(),
            cuda_audit: Arc::new(Mutex::new(CudaAuditUiState::default())),
            last_report: None,
            cochlea_probe: hud::ProbeSlot::shared(),
            show_hud: false,
            hud_close: Arc::new(AtomicBool::new(false)),
            ab: AbUi::default(),
            ipc: ipc::Client::connect_default(),
            live_state: None,
            live_subscribed: false,
            live_gain_db: None,
            live_pose: None,
            tracking_requested_at: None,
            player: None,
            scan_job: None,
            scan_job_reported: false,
            player_open: false,
            player_track: None,
            player_path_text: String::new(),
            player_error: None,
            player_loading: None,
            player_seek_secs: 0.0,
            host_stop: None,
            host_stop_note: None,
            live_room: String::new(),
            live_head: String::new(),
            live_renderer: "plus".to_string(),
            live_output_gain_db: 0.0,
            live_sources_requested: false,
            daemon_path: ipc::resolve_socket_path(
                std::env::args_os().skip(1),
                std::env::var_os(ipc::SOCKET_ENV),
            ),
            playback_socket: None,
            easy_ui: easy_ui::EasyUi::with_audition(audition.clone()),
            export_ui: export_ui::ExportUi::default(),
            hptf: hptf_ui::HpftUi::with_daemon(audition.clone()),
            abx: abx_ui::AbxPanel::with_playback(Box::new(abx_ui::DaemonAbxPlayback::new(
                audition.clone(),
            ))),
            audition,
            mcp_open: false,
            mcp_bin: None,
            mcp_bin_checked: false,
            mcp_repo_text: std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| ".".to_string()),
            mcp_enable_writes: false,
            mcp_install_prefix: String::new(),
            atmos_mode: AtmosMode::default(),
            atmos_probes: Arc::new(Mutex::new(HashMap::new())),
            atmos_probing: Arc::new(AtomicBool::new(false)),
            atmos_bus_run: Arc::new(Mutex::new(AtmosBusRun::default())),
            atmos_bus_cancel: Arc::new(AtomicBool::new(false)),
            atmos_bus_work: None,
            bridge_job: None,
            bridge_job_reported: false,
            bridge_layout: "7.1.4".to_string(),
            bridge_work: None,
            bridge_expect: None,
            mode_chosen: None,
            health_started: false,
            health: Arc::new(Mutex::new(HealthSlot::default())),
            health_open: false,
            health_dismissed: false,
        };
        app.runner.set_context(cc.egui_ctx.clone());
        // The BEZ2018a probe runs once on a worker thread: the HUD shows no number
        // until the model has actually returned one.
        hud::ProbeSlot::start(&app.cochlea_probe);
        // Palette before the first frame: the window should not flash dark while a
        // light-mode desktop asks for light.
        app.palette.apply(&cc.egui_ctx);
        app.installed = Some(app.palette);
        app.push_log(
            Level::Info,
            format!(
                "ABRAS — {} cores, up to {} files at once",
                util::cpu_count(),
                Settings::max_threads()
            ),
        );
        // Probe capabilities off the UI thread, reporting through the same channel the
        // batch uses. Until it lands, Start stays disabled: offering "24-bit FLAC" on a
        // machine with no reference encoder is exactly the mistake this project already
        // made once and had to unwind.
        let tools = app.tools.clone();
        let tx = app.runner.sender();
        let ctx = cc.egui_ctx.clone();
        std::thread::spawn(move || {
            let caps = probe_caps(&tools);
            let note = caps.summary();
            let _ = tx.send(Event::Caps(caps, note));
            ctx.request_repaint();
        });
        app
    }

    fn caps(&self) -> Option<Caps> {
        self.caps.lock().ok().and_then(|c| c.clone())
    }

    fn push_log(&mut self, level: Level, msg: impl Into<String>) {
        let msg = msg.into();
        if msg.trim().is_empty() {
            return;
        }
        // A batch can emit hundreds of lines; keep the tail and say so.
        const KEEP: usize = 400;
        self.log.push((level, msg));
        if self.log.len() > KEEP {
            let dropped = self.log.len() - KEEP;
            self.log.drain(..dropped);
            self.log.insert(
                0,
                (Level::Info, format!("… {dropped} earlier line(s) dropped")),
            );
        }
    }

    // ---- panels ------------------------------------------------------------

    fn top_panel(&mut self, ctx: &egui::Context) {
        let caps = self.caps();
        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("ABRAS");
                ui.separator();
                match &caps {
                    None => {
                        ui.weak("probing ffmpeg…");
                    }
                    Some(c) => {
                        let flag = |b: bool| if b { "yes" } else { "NO" };
                        ui.label(format!(
                            "ffmpeg {} · soxr {} · afir {} · flac {} · 24-bit {}",
                            c.ffmpeg_version,
                            flag(c.soxr),
                            flag(c.afir),
                            flag(c.flac),
                            flag(c.flac24),
                        ));
                        if ui.link("details").clicked() {
                            self.show_caps = !self.show_caps;
                        }
                    }
                }
            });
            ui.horizontal(|ui| {
                let xtc_running = self.xtc_job.as_ref().is_some_and(|job| job.is_running());
                let running = self.runner.is_running() || xtc_running;
                let ready = caps.is_some() && !self.queue.is_empty();
                let start = ui
                    .add_enabled(!running && ready, egui::Button::new("▶ Start"))
                    .on_hover_text("Start rendering the queued files (Ctrl+Enter).");
                if start.clicked() {
                    self.start_run();
                }
                if ui
                    .add_enabled(running, egui::Button::new("■ Cancel"))
                    .on_hover_text(
                        "Stops after the current block and removes partial outputs, so a \
                         cancelled run leaves nothing half-written (Esc).",
                    )
                    .clicked()
                {
                    self.runner.cancel();
                    if let Some(job) = &self.xtc_job {
                        job.cancel();
                    }
                    self.status = "cancelling…".to_string();
                }
                ui.separator();
                if ui
                    .button("A/B")
                    .on_hover_text(
                        "Processed vs bypassed at matched loudness. Both sides are rendered and \
                         measured; this build has no audio device to switch live.",
                    )
                    .clicked()
                {
                    self.ab.open = true;
                }
                if ui
                    .button("Playback")
                    .on_hover_text(
                        "Stream a FLAC through the running abras-pipewire daemon: play, pause, \
                         stop, seek, and A/B at matched loudness. No audio device is opened here.",
                    )
                    .clicked()
                {
                    self.player_open = true;
                }
                if ui
                    .selectable_label(self.easy_ui.open, "Easy mode…")
                    .on_hover_text(
                        "Guided setup: answer six questions, review the plan, build the profile.",
                    )
                    .clicked()
                {
                    self.easy_ui.open = !self.easy_ui.open;
                }
                if ui
                    .selectable_label(self.export_ui.open, "Export…")
                    .on_hover_text(
                        "HeSuVi WAV, Equalizer APO config and BEM SOFA export. The window no \
                         longer opens by itself; this button shows it.",
                    )
                    .clicked()
                {
                    self.export_ui.open = !self.export_ui.open;
                }
                if ui
                    .selectable_label(self.abx.open, "Blind ABX…")
                    .on_hover_text(
                        "Random A/B/X trials with an exact one-tailed p-value and a signed, \
                         hash-chained trial log. The identity of X is hidden until answered.",
                    )
                    .clicked()
                {
                    self.abx.open = !self.abx.open;
                }
                if ui
                    .selectable_label(self.mcp_open, "MCP…")
                    .on_hover_text(
                        "abras-mcp is a separate stdio server that your MCP client launches. \
                         This panel shows the exact command and client config to copy, and \
                         whether the binary is on PATH.",
                    )
                    .clicked()
                {
                    self.mcp_open = !self.mcp_open;
                    if self.mcp_open && !self.mcp_bin_checked {
                        self.mcp_refresh();
                    }
                }
                if ui
                    .selectable_label(self.show_hud, "HUD")
                    .on_hover_text(
                        "Live telemetry: the last render's own numbers, the configured room air, \
                         and the CUDA device. Values that do not exist say so.",
                    )
                    .clicked()
                {
                    self.show_hud = !self.show_hud;
                }
                ui.separator();
                let mut t = self.settings.threads as u32;
                // The ceiling is the shared one from `util`, so the slider cannot offer
                // a number the CLI would reject.
                let max = Settings::max_threads() as u32;
                ui.add_enabled(
                    !running,
                    egui::Slider::new(&mut t, 1..=max.max(1)).text("files at once"),
                );
                self.settings.threads = util::clamp_threads(t as usize);
                ui.separator();
                ui.monospace(describe(&self.settings));
                ui.separator();
                // Here rather than in a tab: it is a window property, like the title
                // bar, not a rendering setting, and hunting for it in a page is the
                // worst place to look once the screen is bright enough to hurt.
                // "system" is not a colour, so the button says what it currently means.
                let cur = match self.palette {
                    Palette::Auto => format!(
                        "system ({})",
                        match self.palette.resolved(ctx) {
                            egui::Theme::Dark => "dark",
                            egui::Theme::Light => "light",
                        }
                    ),
                    p => p.label().to_string(),
                };
                egui::ComboBox::from_id_salt("palette")
                    .selected_text(format!("theme: {cur}"))
                    .show_ui(ui, |ui| {
                        for p in Palette::ALL {
                            ui.selectable_value(&mut self.palette, p, p.label());
                        }
                    })
                    .response
                    .on_hover_text(
                        "system follows the desktop's light/dark setting. pure black sets every \
                         large surface to #000 for OLED panels; widgets keep a faint fill so \
                         they stay visible.",
                    );
            });
            ui.add_space(3.0);
        });
    }

    fn bottom_panel(&mut self, ctx: &egui::Context) {
        let counters = self.runner.counters();
        egui::TopBottomPanel::bottom("bottom").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if let Some(c) = &counters {
                    let bar = egui::ProgressBar::new(c.fraction()).text(format!(
                        "{}/{} files · {} running",
                        c.done + c.failed + c.skipped,
                        c.total,
                        c.running
                    ));
                    ui.add(bar);
                    ui.separator();
                    ui.label(format!(
                        "{} · {} of audio rendered",
                        util::human_bytes(c.bytes),
                        util::human_time(c.seconds_done)
                    ));
                    // ETA from the observed throughput so far, using the average
                    // duration of a completed file for the ones still queued.
                    let per_item = if c.done > 0 {
                        c.seconds_done / c.done as f64
                    } else {
                        0.0
                    };
                    if let Some(eta) = self.runner.elapsed().and_then(|e| c.eta(e, per_item)) {
                        ui.weak(format!(
                            "about {} left",
                            util::human_time(eta.as_secs_f64())
                        ));
                    }
                    // A single long file makes the file-count bar sit at 0/1 for its
                    // whole duration. The DSP reports progress per file, not per stage,
                    // so there is no honest percentage to invent here; name what is
                    // running and let the live meters carry the evidence of progress.
                    if c.running > 0 {
                        let active: Vec<String> = self
                            .cards
                            .list()
                            .into_iter()
                            .filter(|(_, _, finished)| !finished)
                            .map(|(idx, _, _)| {
                                self.queue
                                    .get(idx)
                                    .and_then(|r| r.src.file_name())
                                    .map(|n| n.to_string_lossy().to_string())
                                    .unwrap_or_else(|| format!("file #{idx}"))
                            })
                            .collect();
                        ui.separator();
                        ui.spinner();
                        ui.weak(match active.len() {
                            1 => format!("rendering {}", active[0]),
                            n => format!("rendering {n} files"),
                        });
                    }
                } else {
                    ui.weak("nothing has run yet");
                }
                if let Some(s) = &self.summary {
                    let col = if s.failed > 0 {
                        egui::Color32::from_rgb(226, 140, 90)
                    } else {
                        egui::Color32::from_rgb(120, 190, 120)
                    };
                    ui.colored_label(col, s.one_line());
                }
            });
            ui.separator();
            self.meters_panel(ui, ctx);
        });
    }

    /// One bordered card per file that is rendering, in a scrollable list.
    ///
    /// The strip takes a fixed slice of the window height and every card keeps one
    /// fixed height; the list scrolls when it outgrows the strip. Growing the batch
    /// must never re-lay out the queue and the settings under the pointer, which is
    /// what "one file gets a tall card, eight get eight shorter ones" used to do on
    /// every worker start.
    fn meters_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // Meter options: ballistic, peak hold and scale, persisted in the
        // config bundle under `meters`. A change rebuilds every existing card's
        // followers on this frame, so the switch is visible without waiting for
        // the next file.
        ui.horizontal_wrapped(|ui| {
            ui.label("meters");
            egui::ComboBox::from_id_salt("meter-ppm-type")
                .selected_text(self.settings.meter_ppm_type.label())
                .show_ui(ui, |ui| {
                    for ppm in [PpmType::I, PpmType::Ii, PpmType::Fast] {
                        ui.selectable_value(&mut self.settings.meter_ppm_type, ppm, ppm.label());
                    }
                })
                .response
                .on_hover_text("PPM fall rate of the bars and the hold tick.");
            egui::ComboBox::from_id_salt("meter-hold")
                .selected_text(match self.settings.meter_hold {
                    MeterHold::OnePointFiveSeconds => "hold 1.5 s",
                    MeterHold::Infinite => "hold ∞",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.settings.meter_hold,
                        MeterHold::OnePointFiveSeconds,
                        "hold 1.5 s",
                    );
                    ui.selectable_value(
                        &mut self.settings.meter_hold,
                        MeterHold::Infinite,
                        "hold ∞",
                    );
                })
                .response
                .on_hover_text("How long the floating peak tick stays at its peak.");
            egui::ComboBox::from_id_salt("meter-scale")
                .selected_text(meter_scale_label(self.settings.meter_scale))
                .show_ui(ui, |ui| {
                    for scale in [MeterScale::RACK, MeterScale::FULL, MeterScale::LEGACY] {
                        ui.selectable_value(
                            &mut self.settings.meter_scale,
                            scale,
                            meter_scale_label(scale),
                        );
                    }
                })
                .response
                .on_hover_text("dB window of the bars; the floor is also the resting level.");
        });
        let requested = self.settings.meter_options();
        if requested != self.applied_meter_options {
            self.cards.reconfigure(requested);
            self.applied_meter_options = requested;
        }
        let cards = self.cards.list();
        // Measured from the window, not the screen. `screen_rect` was the bug: on a
        // 4 K display it hands the meter strip 420 px whether the window is 1 400 px
        // tall or 500, and in a short window that is the entire UI.
        let win_h = ctx
            .input(|i| i.raw.viewport().inner_rect)
            .map(|r| r.height())
            .filter(|h| *h > 0.0)
            .unwrap_or(800.0);
        // A third of the window, but always leaving 300 px for the top bar, the queue
        // and the settings page, and never less than one readable card.
        let area = (win_h * 0.34)
            .clamp(96.0, 520.0)
            .min((win_h - 300.0).max(96.0));
        if cards.is_empty() {
            ui.vertical(|ui| {
                ui.set_height(area.min(48.0));
                ui.weak(
                    "no file is rendering — each file gets its own card with ten levels the \
                     moment it starts",
                );
            });
        } else {
            // One height for every card at every batch size: the 2x meter face
            // gives each track 28 LED segments plus the floating hold, and a
            // fixed height keeps the strip from resizing as workers come and go.
            const CARD_HEIGHT: f32 = 240.0;
            let selected = self.selected_queue;
            let scroll_now = self.scroll_selected;
            let mut pick: Option<usize> = None;
            egui::ScrollArea::vertical()
                .id_salt("meters_cards_scroll")
                .max_height(area)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for (idx, display, finished) in cards {
                        let (title, status) = self.card_label(idx, finished);
                        let card = widgets::Card {
                            title: &title,
                            status: &status,
                            finished,
                            selected: selected == Some(idx),
                        };
                        let slots = display.slots();
                        // A card is per file, so clicking it clears that file's holds
                        // and nobody else's; the click also points the queue and the
                        // finished list at the same file.
                        let levels = display.levels();
                        let resp = widgets::meter_card(
                            ui,
                            &display.meters,
                            levels.as_slice(),
                            &slots,
                            &card,
                            CARD_HEIGHT,
                        );
                        drop(levels);
                        if resp.clicked() {
                            display.meters.reset();
                            display.limiter_display().reset();
                            for f in display.levels().iter_mut() {
                                f.reset();
                            }
                            pick = Some(idx);
                        }
                        if selected == Some(idx) && scroll_now {
                            ui.scroll_to_rect(resp.rect, Some(egui::Align::Center));
                        }
                        ui.add_space(5.0);
                    }
                });
            if let Some(idx) = pick {
                self.select_queue_row(idx);
            }
        }
        self.history_panel(ui, ctx);
        ui.horizontal(|ui| {
            ui.weak(widgets::caption(self.cards.live()));
            // The worker keeps retrying a daemon restart on its own thread;
            // this line is the measured attempt/backoff, never a live number.
            if let Some(line) = self.ipc.connection_status().status_line() {
                ui.separator();
                ui.colored_label(ui.visuals().warn_fg_color, line);
            }
            // What this window owns on the audio-host side. Stop lives in the
            // Playback window; this line is the lease's own label, shown only
            // while the lease is held.
            if self.audition.owns_host()
                && let Some(lease) = self.audition.host_lease_description()
            {
                ui.separator();
                ui.weak(format!("audio host: {lease}"));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak(self.status.clone());
            });
        });
    }

    /// The retained numbers, one line per finished file.
    ///
    /// Text rather than bars, deliberately: a bar is a memory of a moment and cannot be
    /// read off a screen two seconds later, copied into a delivery note, or compared
    /// between two runs. Every figure is what was measured on the bytes that were
    /// written, so this is a record of the output, not of the rendering.
    fn history_panel(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // The strip holds its height for the whole batch. It used to appear with the
        // first finished file and grow a row at a time, from 0 to 12 rows, which
        // resized the queue and the settings under the pointer on every finish. Idle
        // with nothing finished there is nothing to show, so it is not drawn.
        if self.history.is_empty() && !self.runner.is_running() {
            return;
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.weak(format!("finished files — {}", self.history.len()));
            egui::ComboBox::from_id_salt("delivery-target")
                .selected_text(self.delivery_target.label())
                .show_ui(ui, |ui| {
                    for t in DeliveryTarget::ALL {
                        ui.selectable_value(&mut self.delivery_target, t, t.label());
                    }
                })
                .response
                .on_hover_text(
                    "Delivery loudness & true-peak standard used to grade finished files \
                     (ITU-R BS.1770-5 / EBU R128 / ATSC A/85).",
                );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button("copy JSON")
                    .on_hover_text(
                        "Copy finished-file measurements and compliance as JSON, newest first.",
                    )
                    .clicked()
                {
                    ctx.copy_text(history_json(&self.history, self.delivery_target));
                    self.status = format!("copied {} row(s) as JSON", self.history.len());
                }
                if ui
                    .small_button("copy CSV")
                    .on_hover_text(
                        "Copy finished-file measurements and compliance as CSV, newest first.",
                    )
                    .clicked()
                {
                    ctx.copy_text(history_csv(&self.history, self.delivery_target));
                    self.status = format!("copied {} row(s) as CSV", self.history.len());
                }
                if ui
                    .small_button("copy all")
                    .on_hover_text("Copy every line as plain text, newest first.")
                    .clicked()
                {
                    let text = self.history_text();
                    ctx.copy_text(text);
                    self.status = format!("copied {} row(s) as text", self.history.len());
                }
                if ui
                    .small_button("clear")
                    .on_hover_text("Forget this session's history.")
                    .clicked()
                {
                    self.history.clear();
                    self.history_seen = 0;
                    self.history_offset = 0.0;
                }
            });
        });
        // A fixed slice of height for the whole session: row 12 scrolls inside the
        // same box as row 1, so a finish never resizes the panels around it.
        const HISTORY_HEIGHT: f32 = 140.0;
        let new_rows = self.history.len().saturating_sub(self.history_seen);
        // Newest first: a new row is inserted at the top. If the user has scrolled
        // down to read an older file, advance the offset by exactly the height that
        // was inserted so the rows under the cursor do not move. A selection scroll
        // (a click in another panel) wins over the compensation.
        let selected = self.selected_queue;
        let follow_selection = self.scroll_selected
            && selected.is_some_and(|sel| self.history.iter().any(|row| row.queue_index == sel));
        let compensate = new_rows > 0 && self.history_offset > 1.0 && !follow_selection;
        self.history_seen = self.history.len();
        let mut area = egui::ScrollArea::vertical()
            .id_salt("finished_history_scroll")
            .max_height(HISTORY_HEIGHT)
            .auto_shrink([false, false]);
        if compensate {
            area = area.vertical_scroll_offset(
                self.history_offset + new_rows as f32 * self.history_row_h.max(1.0),
            );
        }
        let mut pick: Option<usize> = None;
        let out = area.show(ui, |ui| {
            if self.history.is_empty() {
                ui.weak("no file has finished yet in this session");
                return;
            }
            // Drawn newest first: the file that just finished is the one being asked
            // about, and a list that grows downwards pushes it off screen.
            for row in self.history.iter().rev() {
                let comp = self
                    .delivery_target
                    .evaluate(row.true_peak_dbtp, row.loudness);
                let badge_col = match comp {
                    Compliance::Pass => widgets::tone(
                        ui,
                        egui::Color32::from_rgb(96, 176, 92),
                        egui::Color32::from_rgb(30, 122, 60),
                    ),
                    Compliance::OverCeiling => widgets::tone(
                        ui,
                        egui::Color32::from_rgb(240, 110, 96),
                        egui::Color32::from_rgb(176, 26, 16),
                    ),
                    Compliance::TooLoud(_) | Compliance::Quiet(_) => widgets::tone(
                        ui,
                        egui::Color32::from_rgb(216, 178, 58),
                        egui::Color32::from_rgb(168, 128, 14),
                    ),
                    Compliance::Unmeasured => ui.visuals().weak_text_color(),
                };
                let is_sel = selected == Some(row.queue_index);
                let line = ui
                    .horizontal(|ui| {
                        ui.colored_label(widgets::status_dot(ui, row.hot, row.ok), "●");
                        ui.label(
                            egui::RichText::new(format!("[{}]", comp.badge()))
                                .monospace()
                                .size(10.0)
                                .color(badge_col),
                        )
                        .on_hover_text(format!("Graded against {}", self.delivery_target.label()));
                        // The row itself is the selection target: one click points the
                        // queue, the meter cards, and this list at the same file. A row
                        // whose queue entry is gone keeps its numbers but is not
                        // addressable from the other lists any more.
                        let label = ui.selectable_label(is_sel, &row.levels);
                        if ui
                            .small_button("⧉")
                            .on_hover_text("Copy this file's full measurement as text.")
                            .clicked()
                        {
                            ctx.copy_text(row.text.clone());
                        }
                        label
                    })
                    .inner;
                if line.clicked() && row.queue_index != QUEUE_ROW_GONE {
                    pick = Some(row.queue_index);
                }
                if is_sel && follow_selection {
                    ui.scroll_to_rect(line.rect, Some(egui::Align::Center));
                }
            }
        });
        self.history_offset = out.state.offset.y;
        if !self.history.is_empty() {
            // Measured, not assumed: the compensation above uses the average height
            // the scroll area actually laid out, so it does not drift from the font.
            let avg = out.content_size.y / self.history.len() as f32;
            if avg > 1.0 {
                self.history_row_h = avg;
            }
        }
        if let Some(idx) = pick {
            self.select_queue_row(idx);
        }
    }

    /// The whole history as plain text, newest first, for a log or a delivery note.
    fn history_text(&self) -> String {
        let mut out = String::new();
        for row in self.history.iter().rev() {
            out.push_str(&row.text);
            out.push('\n');
        }
        out
    }

    /// Title and status for a card, read from the queue row: a card must never
    /// claim to be a different file than the table says it is.
    fn card_label(&self, index: usize, finished: bool) -> (String, String) {
        let Some(row) = self.queue.get(index) else {
            return (format!("file #{index}"), String::new());
        };
        let title = row
            .src
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| row.src.display().to_string());
        let status = if finished {
            truncate(row.shout(), 44)
        } else {
            "rendering · progress from live meters".to_string()
        };
        (title, status)
    }

    /// Point every list at queue row `index` and scroll the sibling lists to it on
    /// the next frame — a click in the queue is drawn after the meter strip, so the
    /// strip can only follow on the frame that consumes the flag.
    fn select_queue_row(&mut self, index: usize) {
        self.selected_queue = Some(index);
        self.scroll_selected_next = true;
    }

    fn queue_panel(&mut self, ctx: &egui::Context) {
        let running = self.runner.is_running();
        let failed_count = self
            .queue
            .iter()
            .filter(|r| r.phase == Phase::Failed)
            .count();
        egui::SidePanel::left("queue")
            .default_width(360.0)
            .min_width(260.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Queue ({})", self.queue.len()));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(!running, egui::Button::new("clear"))
                            .clicked()
                        {
                            self.queue.clear();
                            self.settings.inputs.clear();
                            // An explicit clear removes the cards too: there is no
                            // queue index left for them to hang on, and ghost cards
                            // for files the operator just deleted are not a record,
                            // they are litter. Ordinary runs never clear them.
                            self.cards.clear();
                            // The lists are keyed by queue index: with no queue there
                            // is nothing to point at, and every finished row loses its
                            // link rather than keeping one the next batch would
                            // silently reuse.
                            self.selected_queue = None;
                            for row in &mut self.history {
                                row.queue_index = QUEUE_ROW_GONE;
                            }
                        }
                        if failed_count > 0
                            && ui
                                .add_enabled(
                                    !running,
                                    egui::Button::new(format!("retry failed ({failed_count})")),
                                )
                                .on_hover_text("Re-run only the files that failed in the last batch.")
                                .clicked()
                        {
                            self.retry_failed();
                        }
                    });
                });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!running, egui::Button::new("add audio files…"))
                        .on_hover_text("Open system file picker (or drag & drop files onto the window)")
                        .clicked()
                    {
                        self.open_picker(ctx, PickTarget::Queue, Mode::AudioFile);
                    }
                    if ui
                        .add_enabled(!running, egui::Button::new("add folder…"))
                        .on_hover_text("Open system folder picker (or drag & drop folders onto the window)")
                        .clicked()
                    {
                        self.open_picker(ctx, PickTarget::Queue, Mode::Dir);
                    }
                    #[cfg(feature = "native-dialogs")]
                    if ui
                        .add_enabled(!running, egui::Button::new("in-app…"))
                        .on_hover_text("Open built-in cross-platform browser (for minimal sessions without a portal)")
                        .clicked()
                    {
                        self.open_in_app_picker(PickTarget::Queue, Mode::AudioFile);
                    }
                });
                let mut rescan = false;
                if ui
                    .checkbox(&mut self.settings.recursive, "scan folders recursively")
                    .changed()
                {
                    rescan = true;
                }
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut self.settings.use_out_dir, "write outputs to")
                        .changed()
                    {
                        rescan = true;
                    }
                    if ui
                        .add_enabled(!running, egui::Button::new("…"))
                        .on_hover_text("choose an output folder")
                        .clicked()
                    {
                        self.open_picker(ctx, PickTarget::OutDir, Mode::Dir);
                    }
                    if ui
                        .small_button("open folder")
                        .on_hover_text("Open the current output folder in the system file manager.")
                        .clicked()
                    {
                        self.open_output_folder();
                    }
                });
                if self.settings.use_out_dir {
                    ui.horizontal(|ui| {
                        let resp = ui.add_enabled(
                            !running,
                            egui::TextEdit::singleline(&mut self.out_dir_text)
                                .desired_width(ui.available_width())
                                .font(egui::FontId::monospace(11.0))
                                .hint_text("paste an output folder path…"),
                        );
                        if resp.changed() {
                            self.settings.out_dir = widgets::clean_pasted_path(&self.out_dir_text);
                            rescan = true;
                        }
                    });
                } else {
                    ui.weak("outputs go next to each input");
                }
                if rescan && !running {
                    self.rebuild_queue();
                }
                if !self.queue.is_empty() {
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.queue_search)
                                .desired_width((ui.available_width() - 26.0).max(80.0))
                                .hint_text("filter queue by filename…"),
                        );
                        if !self.queue_search.is_empty() && ui.small_button("✕").clicked() {
                            self.queue_search.clear();
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        for f in QueueFilter::ALL {
                            let n = self
                                .queue
                                .iter()
                                .filter(|r| f.matches(r.phase))
                                .count();
                            let label = if f == QueueFilter::All || n > 0 {
                                format!("{} ({n})", f.label())
                            } else {
                                f.label().to_string()
                            };
                            ui.selectable_value(&mut self.queue_filter, f, label);
                        }
                    });
                }
                ui.separator();
                // Queue-level Atmos mode. The object path hands the 64-channel
                // pre-HRTF bus to the core's single decode; it is never
                // silently replaced by the ffmpeg 7.1 bed.
                ui.horizontal_wrapped(|ui| {
                    ui.label("render mode");
                    let unavailable = atmos_objects_unavailable_reason();
                    let resp = ui
                        .add_enabled(
                            !running && unavailable.is_none(),
                            egui::Button::new("Atmos objects → HOA7 → RT room + measured head")
                                .selected(self.atmos_mode == AtmosMode::ObjectsHoa7),
                        )
                        .on_hover_text(match unavailable {
                            Some(reason) => reason,
                            None => ATMOS_LOSSLESS_NOTE,
                        });
                    if resp.clicked() {
                        self.atmos_mode = toggle_atmos_mode(self.atmos_mode);
                    }
                    if self.atmos_mode == AtmosMode::ObjectsHoa7 {
                        ui.separator();
                        ui.label("bus routing");
                        for routing in AtmosRouting::ALL {
                            ui.selectable_value(
                                &mut self.settings.atmos_routing,
                                routing,
                                routing.short_label(),
                            )
                            .on_hover_text(format!("{}\n{}", routing.label(), routing.hint()));
                        }
                    }
                    match unavailable {
                        Some(reason) => {
                            ui.weak(reason);
                        }
                        None => {
                            ui.weak(ATMOS_LOSSLESS_NOTE);
                        }
                    }
                    // A bus decode in flight is cancellable: the worker kills
                    // and reaps its child before it reports.
                    if self
                        .atmos_bus_run
                        .lock()
                        .map(|s| s.running)
                        .unwrap_or(false)
                    {
                        ui.separator();
                        if ui.button("Cancel Atmos decode").clicked() {
                            self.atmos_bus_cancel.store(true, Ordering::SeqCst);
                            self.status = "cancelling the Atmos decode…".to_string();
                        }
                    }
                });
                egui::CollapsingHeader::new(
                    "Bridge decoder (--bridge-probe / --bridge-decode / --bridge-layout)",
                )
                .default_open(false)
                .show(ui, |ui| {
                    ui.weak(
                        "The CLI's decoder-bridge surface on the selected queue file. Probe \
                         prints the installed plugin/codec table; Decode writes \
                         <stem>.bridge.wav plus its OAMD sidecar; Render bed pans the \
                         objects onto the chosen speaker bed. Outputs go to a scratch \
                         directory this app removes on the next run.",
                    );
                    let bridge_snapshot =
                        self.bridge_job.as_ref().map(easy_ui::ToolJob::snapshot);
                    let bridge_running =
                        bridge_snapshot.as_ref().is_some_and(|snap| snap.running);
                    let has_selected = self.bridge_selected_input().is_some();
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add_enabled(!bridge_running, egui::Button::new("Probe bridge"))
                            .on_hover_text(
                                "`abras --bridge-probe --json`: what each installed plugin \
                                 declares, and which inputs it cannot open.",
                            )
                            .clicked()
                        {
                            self.start_bridge_probe();
                        }
                        if ui
                            .add_enabled(
                                !bridge_running && has_selected,
                                egui::Button::new("Decode selected"),
                            )
                            .on_hover_text(
                                "`abras --bridge-decode` on the selected queue file, through \
                                 an installed bridge plugin. Unsupported inputs are a typed \
                                 failure, never a silent ffmpeg fallback.",
                            )
                            .clicked()
                        {
                            self.start_bridge_decode();
                        }
                        ui.label("bed layout");
                        ui.selectable_value(
                            &mut self.bridge_layout,
                            "7.1.4".to_string(),
                            "7.1.4 (12 speakers)",
                        );
                        ui.selectable_value(
                            &mut self.bridge_layout,
                            "9.1.6".to_string(),
                            "9.1.6 (16 speakers)",
                        );
                        if ui
                            .add_enabled(
                                !bridge_running && has_selected,
                                egui::Button::new("Render bed"),
                            )
                            .on_hover_text(
                                "`abras --bridge-render --bridge-mode bed \
                                 --bridge-layout <bed>`: pan every OAMD object onto the bed \
                                 and write <stem>.bridge.<tag>.wav.",
                            )
                            .clicked()
                        {
                            self.start_bridge_bed();
                        }
                        if ui
                            .add_enabled(bridge_running, egui::Button::new("Cancel"))
                            .clicked()
                            && let Some(job) = self.bridge_job.as_ref()
                        {
                            job.cancel();
                        }
                    });
                    if let Some(snapshot) = &bridge_snapshot {
                        if !snapshot.stdout_tail.is_empty() {
                            egui::ScrollArea::vertical()
                                .id_salt("bridge_stdout_scroll")
                                .max_height(140.0)
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    ui.monospace(&snapshot.stdout_tail);
                                });
                        }
                        if !snapshot.tail.is_empty() {
                            egui::ScrollArea::vertical()
                                .id_salt("bridge_stderr_scroll")
                                .max_height(100.0)
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    ui.colored_label(
                                        ui.visuals().warn_fg_color,
                                        &snapshot.tail,
                                    );
                                });
                        }
                    }
                });
                ui.separator();
                let selected = self.selected_queue;
                let scroll_now = self.scroll_selected;
                let mut pick: Option<usize> = None;
                egui::ScrollArea::vertical()
                    .id_salt("queue_list_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.queue.is_empty() {
                            ui.weak(
                                "Nothing queued.\n\nDrag and drop audio files or folders onto \
                                 this window, or add them above — anything ffmpeg can decode \
                                 works (.mka TrueHD/Atmos, .wav, .flac, .mkv, .m4a…).",
                            );
                            return;
                        }
                        let mut remove: Option<usize> = None;
                        let mut shown = 0usize;
                        for (i, r) in self.queue.iter().enumerate() {
                            if !row_matches_filter(r, self.queue_filter, &self.queue_search) {
                                continue;
                            }
                            shown += 1;
                            let col = match r.phase {
                                Phase::Queued => egui::Color32::GRAY,
                                Phase::Running => egui::Color32::from_rgb(120, 170, 220),
                                Phase::Done => egui::Color32::from_rgb(120, 190, 120),
                                Phase::Failed => egui::Color32::from_rgb(226, 110, 90),
                                Phase::Skipped => egui::Color32::from_rgb(200, 170, 90),
                            };
                            let head = row_head(r);
                            let is_sel = selected == Some(i);
                            let line = ui.horizontal(|ui| {
                                ui.colored_label(col, "●");
                                // The head is the row's selection target: clicking it
                                // points the meter cards and the finished list at the
                                // same file.
                                let label = ui.selectable_label(
                                    is_sel,
                                    egui::RichText::new(&head).color(col),
                                );
                                if !r.shout().is_empty() {
                                    ui.weak(truncate(r.shout(), 40));
                                }
                                if !running && ui.small_button("✕").clicked() {
                                    remove = Some(i);
                                }
                                label
                            });
                            line.response.on_hover_text(r.tooltip());
                            if line.inner.clicked() {
                                pick = Some(i);
                            }
                            if is_sel && scroll_now {
                                ui.scroll_to_rect(line.inner.rect, Some(egui::Align::Center));
                            }
                        }
                        if shown == 0 {
                            ui.weak("No queued files match the current filter.");
                        }
                        // Removed after the loop: the table is borrowed while it is
                        // being drawn.
                        if let Some(i) = remove {
                            let row = self.queue.remove(i);
                            self.settings.inputs.retain(|p| {
                                // A folder entry stays: dropping one file out of a
                                // scanned tree is not the same as un-queuing it.
                                *p != row.src || p.is_dir()
                            });
                            // The lists are keyed by queue index; removing a row
                            // renumbers every row below it, and the removed file's
                            // finished row (if any) loses its link.
                            self.selected_queue = match self.selected_queue {
                                Some(sel) if sel == i => None,
                                Some(sel) if sel > i => Some(sel - 1),
                                other => other,
                            };
                            for row in &mut self.history {
                                if row.queue_index == i {
                                    row.queue_index = QUEUE_ROW_GONE;
                                } else if row.queue_index != QUEUE_ROW_GONE
                                    && row.queue_index > i
                                {
                                    row.queue_index -= 1;
                                }
                            }
                            // The cards are keyed by queue index too; renumber
                            // them with the queue so a surviving card keeps
                            // pointing at its own file.
                            self.cards.remove_row(i);
                        }
                    });
                if let Some(i) = pick {
                    self.select_queue_row(i);
                }
            });
    }

    fn central_panel(&mut self, ctx: &egui::Context) {
        let caps = self.caps();
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                for t in Tab::ALL {
                    ui.selectable_value(&mut self.tab, t, t.label(self.settings.engine))
                        .on_hover_text(match (t, self.settings.engine) {
                            (Tab::Engine, EngineMode::Plus) => {
                                "Normal universal, non-personalized renderer: papers-based \
                                 soundfield, body & physics, and the room presets."
                            }
                            (Tab::Engine, EngineMode::ThreeD) => {
                                "Scan-based personalization: Head & Ears, Room, Spatial, \
                                 Bake, Live Test. The full Normal universal panel stays on the \
                                 Normal page; Spatial edits only the cues a measured head keeps."
                            }
                            (Tab::Scan, _) => {
                                "The abras-scan capture lane: DNG or RAW10 burst inputs, metric \
                                 anchor, TSDF reconstruction and remesh, and the output mesh. \
                                 Top-level, so it runs in Normal and 3D alike."
                            }
                            (Tab::Eq, _) => {
                                "Headphone EQ in one page: the IR calibration chain and the \
                                 headphone compensation panel, each in its own section."
                            }
                            (Tab::Xtc, _) => {
                                "Crosstalk cancellation for two desk speakers: the CLI's --xtc \
                                 and --xtc-stereo modes, the speaker geometry, bass bypass, \
                                 HRIR source, and the design report."
                            }
                            _ => "",
                        });
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let busy = self.dry_run_busy.load(Ordering::SeqCst);
                    if busy {
                        ui.spinner();
                    }
                    if ui
                        .add_enabled(!busy, egui::Button::new("dry run"))
                        .on_hover_text(
                            "Plan the first queued file: show the filter chain and the exact \
                             commands, write nothing (Ctrl+D). The plan runs on a worker so the \
                             window keeps painting while ffmpeg probes the source.",
                        )
                        .clicked()
                    {
                        self.run_dry_run();
                    }
                    // Settings persistence: `Settings::save_config` /
                    // `Settings::load_config` own the format; this top bar only
                    // names the file and keeps the session fields on load.
                    let config_path = self.config_path();
                    let running = self.runner.is_running();
                    if ui
                        .add_enabled(!running, egui::Button::new("Save config…"))
                        .on_hover_text(format!(
                            "Write every persisted setting to `{}` (atomic; queued files, \
                             output folder and worker count stay session-only).",
                            config_path.display()
                        ))
                        .clicked()
                    {
                        match self.settings.save_config(&config_path) {
                            Ok(()) => {
                                self.push_log(
                                    Level::Info,
                                    format!("saved config `{}`", config_path.display()),
                                );
                                self.status = format!("saved config {}", config_path.display());
                            }
                            Err(e) => {
                                self.push_log(Level::Error, format!("config save failed: {e}"));
                                self.status = "config save failed".to_string();
                            }
                        }
                    }
                    if ui
                        .add_enabled(!running, egui::Button::new("Load config…"))
                        .on_hover_text(format!(
                            "Replace the persisted settings from `{}`; the queue and output \
                             folder stay as they are.",
                            config_path.display()
                        ))
                        .clicked()
                    {
                        self.load_config_file();
                    }
                });
            });
            ui.separator();
            // The log gets a fixed slice of the height and the settings scroll inside
            // what is left. Leaving this to `auto_shrink([false, false])` let the
            // settings area claim every pixel and pushed the log out of the window.
            const LOG_BUDGET: f32 = 168.0;
            let settings_h = (ui.available_height() - LOG_BUDGET).max(120.0);
            egui::ScrollArea::vertical()
                .id_salt("central_tab_scroll")
                .max_height(settings_h)
                .auto_shrink([false, false])
                .show(ui, |ui| match self.tab {
                    Tab::Engine => self.tab_engine(ui),
                    Tab::Scan => self.tab_scan(ui),
                    Tab::Mastering => self.tab_mastering(ui),
                    Tab::Output => self.tab_output(ui, caps.as_ref()),
                    Tab::TruePeak => self.tab_true_peak(ui),
                    Tab::Resample => self.tab_resample(ui, caps.as_ref()),
                    Tab::Eq => self.tab_eq(ui, caps.as_ref()),
                    Tab::Advanced => self.tab_advanced(ui),
                    Tab::Xtc => self.tab_xtc(ui),
                });
            ui.separator();
            self.log_panel(ui);
        });
    }

    /// The CUDA device line: what the render will offload to, or why it will
    /// not. Shared by the Normal page's full panel and the 3D page's machine
    /// strip, so both name the same device.
    fn cuda_device_status(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("CUDA GPU & Multi-Arch Tensor Core Offload");
            if !cuda_compiled_in() {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "• not compiled in (rebuild with --features cuda)",
                );
            } else if let Some(ref d) = self.cuda_hw {
                ui.colored_label(
                    egui::Color32::from_rgb(80, 200, 120),
                    format!(
                        "• {} ({}, {}, CC {}.{})",
                        d.name,
                        d.sm_arch,
                        d.capability.arch_name,
                        d.compute_capability.0,
                        d.compute_capability.1
                    ),
                );
            } else {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "• compiled in, no NVIDIA GPU detected (deterministic CPU f64 fallback)",
                );
            }
        });
    }

    /// The render's CUDA offload switch and Ozaki-II Tensor Core precision,
    /// with the honest per-architecture resolution note. These edit
    /// `settings.plus` — the cfg the 3D engine consumes as well as Plus — so
    /// the controls appear on both pages; the scan lane's own `scan_cuda`
    /// switch stays on the Scan page. Returns whether a field changed.
    fn cuda_offload_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        let hw_clone = self.cuda_hw.clone();
        let p = &mut self.settings.plus;
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            let gpu_ready = cuda_compiled_in() && hw_clone.is_some();
            let chk_label = if gpu_ready {
                "CUDA GPU offload (active GPU detected)"
            } else if cuda_compiled_in() {
                "CUDA GPU offload (CPU fallback — no GPU)"
            } else {
                "CUDA GPU offload (requires --features cuda)"
            };
            let cuda_tip = match &hw_clone {
                Some(d) => format!(
                    "Offloads zero-FMA 3D FDTD, stochastic PCG32 ray tracing, \
                     Helmholtz BEM matvec, Stockham FFT, Goldilocks NTT, and \
                     Ozaki-II CRT Tensor Core GEMM to {} ({}).",
                    d.name, d.sm_arch
                ),
                None => "Opt-in zero-FMA CUDA GPU offload (--cuda). Offloads all 6 \
                         compute kernels when built with --features cuda on an NVIDIA GPU; \
                         falls back deterministically to bit-exact CPU f64 otherwise."
                    .to_string(),
            };
            if ui
                .checkbox(&mut p.use_cuda, chk_label)
                .on_hover_text(cuda_tip)
                .changed()
            {
                changed = true;
            }

            ui.separator();
            ui.label("Ozaki-II Tensor Core:");
            let prev_prec = p.cuda_tensor_precision;
            egui::ComboBox::from_id_salt("cuda_tensor_precision_combo")
                .selected_text(p.cuda_tensor_precision.short_tag())
                .show_ui(ui, |ui| {
                    for prec in CudaTensorPrecision::ALL {
                        ui.selectable_value(
                            &mut p.cuda_tensor_precision,
                            prec,
                            format!("{} — {}", prec.short_tag(), prec.label()),
                        );
                    }
                });
            if p.cuda_tensor_precision != prev_prec {
                changed = true;
            }
        });

        // Honest per-architecture precision resolution readout.
        if let Some(ref d) = hw_clone {
            let resolved = p
                .cuda_tensor_precision
                .resolve_for_cc(d.compute_capability.0, d.compute_capability.1);
            let note = if p.cuda_tensor_precision != CudaTensorPrecision::Auto
                && resolved != p.cuda_tensor_precision
            {
                format!(
                    "Requested {} unsupported on {} → auto-resolved to {} ({})",
                    p.cuda_tensor_precision.short_tag(),
                    d.sm_arch,
                    resolved.short_tag(),
                    resolved.label()
                )
            } else {
                format!(
                    "Active path on {}: {} ({}) | Non-GEMM: {}",
                    d.sm_arch,
                    resolved.short_tag(),
                    resolved.label(),
                    d.capability.non_gemm_summary
                )
            };
            ui.small(note);
        } else {
            ui.small(
                "Auto picks 1-limb INT8→S32→u128 CRT→FP64 (highest effective FP64 TOPS on desktop Blackwell/Ada/Ampere/Turing IMMA; Turing sm_75 is the supported floor); NVFP4 OMMA.SF / FP8 QMMA / FP16 HMMA selectable where supported. GPU offloads 3D FDTD, RayTrace HOA, Helmholtz BEM, Ozaki-II Schur BA, and BinauralPlus FFT/NTT; serial stereo mastering IIR/STFT stages run on CPU f64.",
            );
        }
        changed
    }

    /// The selected engine's own page, switched by the engine row at the top.
    ///
    /// The two engines are two pages, not two filters over one panel: Normal
    /// is the universal (non-personalized) renderer with its soundfield/body
    /// cues and the room presets, and 3D is the personalization surface
    /// (measured SOFA/BEM head, room, Bake, Live Test). Normal and 3D
    /// share one DSP path, so the 3D engine still consumes the `PlusCfg` cues,
    /// and the Body & physics panel is rendered on both pages; a 3D profile
    /// carries that same snapshot in `engine.plus_cfg`.
    fn tab_engine(&mut self, ui: &mut egui::Ui) {
        let running = self.runner.is_running();
        ui.horizontal_wrapped(|ui| {
            ui.label("engine");
            ui.add_enabled_ui(!running, |ui| {
                for mode in EngineMode::ALL {
                    ui.selectable_value(&mut self.settings.engine, mode, mode.label())
                        .on_hover_text(mode.description());
                }
            });
            ui.separator();
            ui.weak(match self.settings.engine {
                EngineMode::Plus => "papers-based, non-personalized",
                EngineMode::ThreeD => "scan-based head + 3D room",
            });
        });
        ui.add_space(6.0);

        // 3D owns the personalization page and nothing else: the Normal universal
        // panel is the Normal engine's page, never a subsection of this one.
        if self.settings.engine.shows_personalization_panel() {
            self.tab_three_d(ui);
            return;
        }
        // Only the universal page remains below. The guard keeps the page
        // predicates paired: a sabotage merge flips both, and an engine that
        // presents neither page renders nothing rather than the wrong one.
        if !self.settings.engine.shows_universal_panel() {
            return;
        }

        // Live levels come from the resolved render's own slot meters. When no
        // render is live, the configured override still decides whether the six
        // height nodes are drawn.
        let live = self
            .cards
            .list()
            .into_iter()
            .find(|(_, _, finished)| !finished)
            .map(|(_, display, _)| {
                let slots = display.slots();
                let shows = slots.len() > abras_core::meter::IN_CHANNELS;
                let levels: [f32; abras_core::dsp::SLOTS] =
                    std::array::from_fn(|i| display.meters.slot_param(i));
                (levels, shows)
            });
        let configured_heights = self
            .settings
            .order
            .as_deref()
            .is_some_and(|o| o.iter().any(|s| s.speaker().is_height()));
        let (live_slots, show_heights) = match live {
            Some((levels, shows)) => (Some(levels), shows),
            None => (None, configured_heights),
        };

        ui.horizontal_top(|ui| {
            widgets::soundfield_radar(
                ui,
                &self.settings.plus,
                live_slots,
                show_heights,
                228.0,
            );
            ui.add_space(12.0);
            ui.vertical(|ui| {
                // Normal mode: presets + real-time tweakable soundfield sliders.
                egui::CollapsingHeader::new("Normal profile & soundfield")
                    .default_open(true)
                    .show(ui, |ui| {
                if self.plus_profile_controls(ui, running) {
                    self.settings.plus.sync_profile();
                }
                ui.add_space(6.0);

                let mut changed = false;
                ui.add_enabled_ui(!running, |ui| {
                    changed |= self.plus_spatial_controls(ui);
                });
                if changed {
                    self.settings.plus.sync_profile();
                }

                ui.add_space(6.0);
                plus_spatial_readout(ui, &self.settings.plus);
                ui.weak(
                    "Universal non-personalized cues (no ear scan or SOFA needed). Direct-path \
                     1-ERB DFEQ + Bauer LF balance preserve tonality across stereo & 7.1.",
                );
                ui.weak(
                    "These cues are shared with the 3D engine: a 3D profile carries this \
                     same `engine.plus_cfg` snapshot, and the 3D render consumes it unchanged.",
                );
                    });

                ui.add_space(8.0);
                egui::CollapsingHeader::new("Body & physics (Normal)")
                    .default_open(true)
                    .show(ui, |ui| {
                let mut phys_changed = self.plus_body_physics_controls(ui, running);

                // Dedicated GPU & Multi-Architecture Tensor Core Acceleration panel
                ui.add_space(6.0);
                ui.add_enabled_ui(!running, |ui| {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        self.cuda_device_status(ui);
                        if self.cuda_offload_controls(ui) {
                            phys_changed = true;
                        }

                        ui.add_space(4.0);
                        let hw_clone = self.cuda_hw.clone();
                        egui::CollapsingHeader::new(
                            "Architecture Capability Matrix & Multi-Arch SASS Audit",
                        )
                        .default_open(false)
                        .show(ui, |ui| {
                            egui::Grid::new("cuda_arch_cap_matrix")
                                .striped(true)
                                .spacing([10.0, 4.0])
                                .show(ui, |ui| {
                                    ui.strong("Architecture");
                                    ui.strong("Target");
                                    ui.strong("NVFP4");
                                    ui.strong("FP8");
                                    ui.strong("INT8 / FP16");
                                    ui.strong("Auto Path");
                                    ui.strong("Hardware IMMA / HMMA Pipeline");
                                    ui.end_row();

                                    for cap in &ALL_CUDA_ARCH_CAPABILITIES {
                                        let is_active = hw_clone
                                            .as_ref()
                                            .is_some_and(|d| d.capability.sm_target == cap.sm_target);
                                        let arch_lbl = if is_active {
                                            format!("▶ {}", cap.arch_name)
                                        } else {
                                            cap.arch_name.to_string()
                                        };
                                        if is_active {
                                            ui.colored_label(
                                                egui::Color32::from_rgb(80, 200, 120),
                                                arch_lbl,
                                            );
                                        } else {
                                            ui.label(arch_lbl);
                                        }
                                        ui.monospace(cap.sm_target);
                                        ui.label(if cap.supports_nvfp4 { "✓" } else { "—" });
                                        ui.label(if cap.supports_fp8 { "✓" } else { "—" });
                                        ui.label(if cap.supports_int8 && cap.supports_fp16 {
                                            "✓ / ✓"
                                        } else {
                                            "—"
                                        });
                                        ui.monospace(cap.default_precision.short_tag());
                                        ui.small(cap.mma_summary);
                                        ui.end_row();
                                    }
                                });

                            ui.add_space(6.0);
                            let audit_state = self
                                .cuda_audit
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            ui.horizontal(|ui| {
                                let btn = ui.add_enabled(
                                    !audit_state.running,
                                    egui::Button::new(if audit_state.running {
                                        "Running nvcc --fmad=false + cuobjdump SASS audit…"
                                    } else {
                                        "Run Multi-Arch SASS & Zero-FMA Audit"
                                    }),
                                );
                                if btn.clicked() {
                                    let slot = Arc::clone(&self.cuda_audit);
                                    let ctx = ui.ctx().clone();
                                    {
                                        let mut st = slot.lock().unwrap_or_else(|e| e.into_inner());
                                        st.running = true;
                                        st.ok = None;
                                        st.lines = vec![
                                            "Compiling embedded CUDA kernels via nvcc --fmad=false and disassembling with cuobjdump --dump-sass…".to_string(),
                                        ];
                                    }
                                    std::thread::spawn(move || {
                                        let (ok, lines) = run_cuda_sass_audit_report();
                                        let mut st = slot.lock().unwrap_or_else(|e| e.into_inner());
                                        st.running = false;
                                        st.ok = Some(ok);
                                        st.lines = lines;
                                        ctx.request_repaint();
                                    });
                                }
                                if let Some(ok) = audit_state.ok {
                                    if ok {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(80, 200, 120),
                                            "PASS (0 FMA verified)",
                                        );
                                    } else {
                                        ui.colored_label(
                                            ui.visuals().error_fg_color,
                                            "AUDIT NOTICE / FAILED",
                                        );
                                    }
                                }
                            });

                            if !audit_state.lines.is_empty() {
                                ui.add_space(4.0);
                                egui::ScrollArea::vertical()
                                    .id_salt("cuda_sass_audit_scroll")
                                    .max_height(150.0)
                                    .show(ui, |ui| {
                                        for line in &audit_state.lines {
                                            ui.monospace(line);
                                        }
                                    });
                            }
                        });
                    });

                    {
                    let p = &mut self.settings.plus;
                    egui::CollapsingHeader::new("Atmosphere (Cramer 1993 + ISO 9613-1 O2/N2)")
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("temp");
                                ui.add(
                                    egui::Slider::new(&mut p.atmosphere.temp_c, -20.0..=50.0)
                                        .step_by(0.5)
                                        .fixed_decimals(1)
                                        .suffix(" °C"),
                                )
                                .on_hover_text(
                                    "Ambient air temperature (-20 to +50 °C). Updates Cramer \
                                     speed of sound c(T, RH, P, CO2) and thermal relaxation.",
                                );
                                ui.label("RH");
                                ui.add(
                                    egui::Slider::new(&mut p.atmosphere.rh_pct, 0.0..=100.0)
                                        .step_by(1.0)
                                        .fixed_decimals(0)
                                        .suffix(" %"),
                                )
                                .on_hover_text(
                                    "Relative humidity (0–100%). Dry air strongly increases \
                                     high-frequency molecular O2/N2 attenuation over distance.",
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.label("CO₂");
                                ui.add(
                                    egui::Slider::new(&mut p.atmosphere.co2_ppm, 0.0..=10_000.0)
                                        .step_by(10.0)
                                        .fixed_decimals(0)
                                        .suffix(" ppm"),
                                )
                                .on_hover_text(
                                    "Ambient CO2 concentration in ppm (typical indoor room: \
                                     420–1000 ppm).",
                                );
                                ui.label("pressure");
                                ui.add(
                                    egui::Slider::new(&mut p.atmosphere.pressure_kpa, 50.0..=120.0)
                                        .step_by(0.1)
                                        .fixed_decimals(2)
                                        .suffix(" kPa"),
                                )
                                .on_hover_text(
                                    "Barometric pressure in kPa (sea level standard: 101.325 kPa).",
                                );
                            });
                            let c_air = p.atmosphere.speed_of_sound_m_s();
                            let a20 = p.atmosphere.alpha_db_per_m(20_000.0);
                            ui.monospace(format!(
                                "c = {c_air:.3} m/s · α(20 kHz) = {a20:.4} dB/m ({:.3} dB @ {:.2} m)",
                                a20 * p.distance_m,
                                p.distance_m
                            ));
                            let alpha: Vec<(f32, f32)> = log_frequencies(96)
                                .into_iter()
                                .map(|f| (f, p.atmosphere.alpha_db_per_m(f as f64) as f32))
                                .collect();
                            let a_max = alpha
                                .iter()
                                .map(|&(_, v)| v)
                                .fold(0.0_f32, f32::max)
                                .max(0.01);
                            log_frequency_plot(
                                ui,
                                0.0,
                                (a_max * 1.08).max(0.02),
                                "dB/m",
                                &[PlotSeries {
                                    label: "ISO 9613-1 air absorption α(f) at this T/RH/P/CO₂",
                                    color: egui::Color32::from_rgb(96, 190, 230),
                                    points: alpha,
                                    fill: true,
                                }],
                                100.0,
                            );
                            ui.weak(
                                "The curve is the same α(f) the renderer subtracts per metre; \
                                 the meter readout above is this curve at 20 kHz times the \
                                 listening distance.",
                            );
                        });
                    }
                });
                if phys_changed {
                    self.settings.plus.sync_profile();
                }

                // Rooms are papers-based and live in Normal as well as 3D. Both
                // engines can carry one, so this always renders where a room exists.
                // `room_controls` titles itself with the active engine, so this
                // page never advertises a control the selected engine cannot use.
                if self.settings.engine.uses_rooms() {
                    ui.add_space(8.0);
                    ui.separator();
                    self.room_controls(ui, running);
                }

                ui.add_space(6.0);
                let mut prefer: Option<bool> = None;
                let mut reset_loop = false;
                let mut request_present = false;
                let panel = egui::CollapsingHeader::new(format!(
                    "Hear-to-Hear Bayesian Active Personalization (trial {} · confidence {:.0}%)",
                    self.personalizer.trial,
                    self.personalizer.confidence() * 100.0
                ))
                .default_open(false)
                .show(ui, |ui| {
                    let (cand_a, cand_b) = self.personalizer.pair_params();
                    let est = self.personalizer.posterior_mean();
                    ui.weak(
                        "BALD mutual-information A/B loop optimizing (head radius, torso spacing, pinna shelf) in 10–15 clicks. Opening this panel auditions the pair; Prefer advances and plays the next one.",
                    );
                    ui.monospace(format!(
                        "Candidate A: head {:.1} mm · torso {:.0} mm · pinna {:+.2} dB",
                        cand_a.head_radius_m * 1e3,
                        cand_a.torso_height_m * 1e3,
                        cand_a.pinna_shelf_db
                    ));
                    ui.monospace(format!(
                        "Candidate B: head {:.1} mm · torso {:.0} mm · pinna {:+.2} dB",
                        cand_b.head_radius_m * 1e3,
                        cand_b.torso_height_m * 1e3,
                        cand_b.pinna_shelf_db
                    ));
                    ui.horizontal(|ui| {
                        if ui
                            .button("Prefer A")
                            .on_hover_text("Update Bayesian posterior favoring Candidate A.")
                            .clicked()
                        {
                            prefer = Some(true);
                        }
                        if ui
                            .button("Prefer B")
                            .on_hover_text("Update Bayesian posterior favoring Candidate B.")
                            .clicked()
                        {
                            prefer = Some(false);
                        }
                        if ui
                            .button("Audition A/B")
                            .on_hover_text(
                                "Play Candidate A then Candidate B through the abras-pipewire \
                                 daemon, with the dry reference held at equal loudness.",
                            )
                            .clicked()
                        {
                            request_present = true;
                        }
                        if ui
                            .add_enabled(!running, egui::Button::new("Apply Posterior to Normal"))
                            .on_hover_text(
                                "Copies the MMSE head radius, torso spacing, and pinna shelf into \
                                 the Normal sliders above and activates the Hankel+Snowman solver.",
                            )
                            .clicked()
                        {
                            self.settings.plus.head_radius_m = est.head_radius_m;
                            self.settings.plus.torso_height_m = est.torso_height_m;
                            self.settings.plus.pinna_shelf_db = est.pinna_shelf_db;
                            self.settings.plus.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
                            self.settings.plus.sync_profile();
                        }
                        if ui
                            .button("Reset Loop")
                            .on_hover_text("Restart the Bayesian A/B personalization prior.")
                            .clicked()
                        {
                            reset_loop = true;
                        }
                    });
                    if let Some(note) = &self.personalizer_note {
                        ui.colored_label(egui::Color32::from_rgb(226, 110, 90), note);
                    }
                    ui.monospace(format!(
                        "Posterior MMSE: head {:.1} mm · torso {:.0} mm · pinna {:+.2} dB · H = {:.2} bits",
                        est.head_radius_m * 1e3,
                        est.torso_height_m * 1e3,
                        est.pinna_shelf_db,
                        self.personalizer.entropy_bits()
                    ));
                });
                if reset_loop {
                    self.personalizer = PersonalizationSession::new();
                    self.personalizer_presented = None;
                    self.personalizer_note = None;
                }
                if let Some(prefer_a) = prefer {
                    self.personalizer.record_choice(prefer_a);
                    self.personalizer_presented = None;
                }
                // A click on Prefer advances the trial, so the freshly chosen
                // pair is played at once; opening the panel does the same for
                // the trial already on screen. A repaint never replays a pair.
                if request_present
                    || (panel.fully_open()
                        && self.personalizer_presented != Some(self.personalizer.trial))
                {
                    self.present_personalizer_pair();
                }
                if let Err(e) = self.settings.plus.validate() {
                    ui.colored_label(egui::Color32::from_rgb(226, 110, 90), e);
                }
                    });
            });
        });
    }

    /// One rendering of the shared Body & physics controls.
    ///
    /// The Normal page and 3D → Spatial both call this, so the panel, its
    /// `!running` gate, and its `settings.plus` binding are one code path. The
    /// caller runs `sync_profile()` when this returns true.
    fn plus_body_physics_controls(&mut self, ui: &mut egui::Ui, running: bool) -> bool {
        body_physics_controls(ui, &mut self.settings.plus, running)
    }

    /// One rendering of the profile presets (Pure / Studio / Cinema).
    ///
    /// The Normal page and 3D → Spatial both call this, so the preset row,
    /// its `!running` gate, the Custom indicator, the description line and the
    /// shared `settings.plus` binding are one code path. A preset click has
    /// already assigned `PlusCfg::from_profile`; the caller runs
    /// `sync_profile()` when this returns true.
    fn plus_profile_controls(&mut self, ui: &mut egui::Ui, running: bool) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label("profile");
            ui.add_enabled_ui(!running, |ui| {
                for p in [PlusProfile::Pure, PlusProfile::Studio, PlusProfile::Cinema] {
                    let active = self.settings.plus.profile == p;
                    let tip = match p {
                        PlusProfile::Pure => {
                            "Pure anechoic speaker sphere: zero room reflections, strict \
                             0 dB LF balance, and no de-comb. Sounds maximally direct/dry, \
                             though close stereo mixes can feel closer to the head and warmer in bass."
                        }
                        PlusProfile::Studio => {
                            "Balanced nearfield control room: subtle lateral space (+9 dB DRR), \
                             -1.5 dB LF balance to clear stereo bass buildup, and 55% phantom \
                             de-comb for natural, unboxed vocals."
                        }
                        PlusProfile::Cinema => {
                            "Wide theatrical stage (±35°), richer surrounds (1.20x), deeper \
                             room cues, -2.1 dB LF balance, and 75% de-comb. Big spatial scale \
                             without boomy low-end."
                        }
                        PlusProfile::Custom => "",
                    };
                    if ui
                        .selectable_label(active, p.display_name())
                        .on_hover_text(tip)
                        .clicked()
                    {
                        self.settings.plus = PlusCfg::from_profile(p);
                        changed = true;
                    }
                }
            });
            if self.settings.plus.profile == PlusProfile::Custom {
                ui.colored_label(egui::Color32::from_rgb(76, 194, 232), "• Custom");
            }
        });
        ui.weak(self.settings.plus.profile.description());
        changed
    }

    /// The Normal universal spatial and mix cues, shared by the Normal page and the
    /// 3D Spatial sub-page.
    ///
    /// A measured head replaces the synthesized direct path and the room HRTF
    /// decoder (`plus.rs` `measured_direct` / `room_binaural_decoder`), but the
    /// render still applies these channel-level and near-field cues on top of the
    /// measured decoder, so both engines must present them.
    fn plus_spatial_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        let p = &mut self.settings.plus;
        let fl_deg = (30.0 * p.width).clamp(15.0, 65.0);
        ui.horizontal(|ui| {
            ui.label("stage width");
            if ui
                .add(
                    egui::Slider::new(&mut p.width, 0.50..=1.50)
                        .step_by(0.01)
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Spreads or narrows the front L/R speakers (±15° to ±45°; 1.00 = ±30°). \
                     Higher makes guitars, pads, and panning feel wider around your head; \
                     lower pulls lead focus and punch tighter inward.",
                )
                .changed()
            {
                changed = true;
            }
            ui.weak(format!("±{fl_deg:.0}°"));
        });
        ui.horizontal(|ui| {
            ui.label("center focus");
            if ui
                .add(
                    egui::Slider::new(&mut p.center_focus, 0.00..=1.00)
                        .step_by(0.01)
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Locks center dialogue crisp and forward by drying early reflections on FC. \
                     Higher sounds closer, clearer, and better anchored; lower blends speech \
                     more softly into the room.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("surround depth");
            if ui
                .add(
                    egui::Slider::new(&mut p.surround_depth, 0.50..=1.50)
                        .step_by(0.01)
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Scales side and rear channel level (SL/SR/BL/BR) relative to the front. \
                     Raise for deeper 360° movie envelopment and Atmos height immersion; \
                     lower if ambient surrounds sit too loud.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("externalize");
            if ui
                .add(
                    egui::Slider::new(&mut p.externalize, 0.00..=1.00)
                        .step_by(0.01)
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Blends smooth, comb-free lateral studio reflections (>= 8.8 ms). \
                     Higher moves the soundstage out in front of your face like room speakers; \
                     0.00 gives dry, close in-head monitors.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("bass mono");
            if ui
                .add(
                    egui::Slider::new(&mut p.bass_mono_hz, 0.0..=250.0)
                        .step_by(5.0)
                        .fixed_decimals(0)
                        .suffix(" Hz"),
                )
                .on_hover_text(
                    "Sums sub-bass below this cutoff cleanly to center mono (4th-order LR4; 0 = off). \
                     Firms up kick impact and eliminates phase-hollow bass across headphones; \
                     0 keeps raw stereo/surround bass phase.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("LF balance");
            if ui
                .add(
                    egui::Slider::new(&mut p.bass_trim_db, -6.0..=3.0)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .suffix(" dB"),
                )
                .on_hover_text(
                    "Bauer / Linkwitz 340 Hz shelf trimming coherent in-phase bass buildup on \
                     full-range channels. Negative dB (-1.5 to -2.5) clears boxy warmth and \
                     boominess vs a flat LF balance; positive dB thickens low-end weight.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("phantom de-comb");
            if ui
                .add(
                    egui::Slider::new(&mut p.phantom_decomb, 0.00..=1.00)
                        .step_by(0.01)
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Shirley–Kendrick adaptive 1-ERB fill for the 1.6–2.0 kHz comb notch when \
                     centered L/R signals overlap. Higher restores open vocal presence and snare \
                     snap without adding harsh cymbal treble.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label("LFE level");
            if ui
                .add(
                    egui::Slider::new(&mut p.lfe_gain_db, -12.0..=12.0)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .suffix(" dB"),
                )
                .on_hover_text(
                    "Discrete `.1` LFE gain offset (-12 to +12 dB). 0.0 dB preserves discrete \
                     LFE unity (when no bass is routed as objects into LFE); boost \
                     (+6 to +10 dB) for theatrical `.1` rumble or cut if LFE overpowers.",
                )
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            if ui
                .checkbox(
                    &mut p.lfe_lpf,
                    "LFE 120 Hz LPF",
                )
                .on_hover_text(
                    "Rolls off discrete `.1` LFE above 120 Hz (phase-aligned 4th-order Butterworth). \
                     Keeps LFE strictly sub-bass rumble and prevents upper-bass bleed from muddying vocals.",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(
                    &mut p.lfe_lf_trim,
                    "apply LF balance to LFE",
                )
                .on_hover_text(
                    "Off (default): discrete `.1` LFE ignores the LF balance shelf and stays at your \
                     exact LFE level (0.0 dB at unity). On: applies the same 340 Hz LF balance \
                     shelf to `.1` so sub-bass tracks the main bed.",
                )
                .changed()
            {
                changed = true;
            }
        });
        changed
    }

    /// The 3D engine: Head & Ears, Room, Spatial, Bake, and Live Test. The scan
    /// lane is its own top-level tab, because it produces a mesh for either
    /// engine.
    ///
    /// Every control maps onto an existing core API — the measured SOFA reader and
    /// ITD customizer, the HUTUBS ranking table, the eleven shoebox presets, and the
    /// profile sidecar this page writes. What the daemon cannot do yet (load a
    /// profile live) is stated on the page instead of faked.
    fn tab_three_d(&mut self, ui: &mut egui::Ui) {
        let running = self.runner.is_running();
        ui.horizontal_wrapped(|ui| {
            ui.strong("3D");
            ui.weak("scan-based head + 3D room");
            ui.separator();
            for s in ThreeDSection::ALL {
                ui.selectable_value(&mut self.three_d_section, s, s.label())
                    .on_hover_text(s.hint());
            }
        });
        ui.separator();
        match self.three_d_section {
            ThreeDSection::HeadEars => self.tab_3d_head_ears(ui, running),
            ThreeDSection::Room => self.tab_3d_room(ui, running),
            ThreeDSection::Spatial => self.tab_3d_spatial(ui, running),
            ThreeDSection::Bake => self.tab_3d_bake(ui, running),
            ThreeDSection::Profiles => self.tab_3d_profiles(ui, running),
            ThreeDSection::LiveTest => self.tab_3d_live_test(ui, running),
        }
    }

    fn tab_3d_head_ears(&mut self, ui: &mut egui::Ui, running: bool) {
        ui.weak(
            "This is the only engine that uses a measured or scanned head. Pick one head \
             source — a measured SOFA, a scanned .obj/.ply mesh, or lab measurements alone — \
             then rank the HUTUBS listener whose anthropometry matches those measurements.",
        );
        ui.add_space(6.0);
        let mut changed = false;
        ui.add_enabled_ui(!running, |ui| {
            changed |= ui
                .checkbox(&mut self.settings.use_sofa, "measured SOFA head (--sofa)")
                .on_hover_text(
                    "WHAT: render through a measured AES69 SimpleFreeFieldHRIR set instead of \
                     the analytical head model. WHY: a measured set carries the listener's own \
                     pinna, ear-canal and torso cues, which no closed-form model reproduces; \
                     the trade is that it only exists at the measured directions. 3D only, and \
                     mutually exclusive with a BEM head mesh — both define the head.",
                )
                .changed();
            if self.settings.use_sofa {
                let mut buf = self.settings.sofa.display().to_string();
                let act = path_row(
                    ui,
                    "SOFA file",
                    &mut buf,
                    &mut self.settings.sofa,
                    "path/to/measured.sofa",
                    "AES69 SimpleFreeFieldHRIR file with two receivers ordered left, right. \
                     The pipeline reads it, derives the source head radius from its own ITD, \
                     and maps it onto the render directions.",
                    Some(PickTarget::Sofa),
                );
                changed |= act.changed;
                if act.browse {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::Sofa, Mode::AnyFile);
                }
                #[cfg(feature = "native-dialogs")]
                if act.in_app {
                    self.open_in_app_picker(PickTarget::Sofa, Mode::AnyFile);
                }
                ui.horizontal_wrapped(|ui| {
                    changed |= ui
                        .checkbox(
                            &mut self.settings.use_sofa_itd_radius,
                            "rescale ITD to this head radius",
                        )
                        .on_hover_text(
                            "WHAT: scale the measured interaural time differences to a target \
                             effective head radius. WHY: a dataset measured on a larger head \
                             over-separates low frequencies for a smaller listener; matching the \
                             radius keeps the ITD consistent with the head the physics model \
                             uses for the rest of the spectrum. 30–150 mm covers adult heads.",
                        )
                        .changed();
                    if self.settings.use_sofa_itd_radius {
                        changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.settings.sofa_itd_radius_mm,
                                    SOFA_RADIUS_MIN_MM..=SOFA_RADIUS_MAX_MM,
                                )
                                .step_by(0.5)
                                .fixed_decimals(1)
                                .suffix(" mm"),
                            )
                            .on_hover_text(
                                "Effective head radius the measured ITDs are rescaled to, in \
                                 millimetres. The CLI accepts 30–150 mm here.",
                            )
                            .changed();
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    changed |= ui
                        .checkbox(
                            &mut self.settings.use_sofa_source_radius,
                            "override the source radius",
                        )
                        .on_hover_text(
                            "WHAT: state the head radius the dataset was measured on instead of \
                             deriving it from the data. WHY: the derivation needs a lateral \
                             measurement; when the set has none, the CLI's explicit radius is \
                             the only way to compute the ITD scale factor.",
                        )
                        .changed();
                    if self.settings.use_sofa_source_radius {
                        changed |= ui
                            .add(
                                egui::Slider::new(
                                    &mut self.settings.sofa_source_radius_mm,
                                    SOFA_RADIUS_MIN_MM..=SOFA_RADIUS_MAX_MM,
                                )
                                .step_by(0.5)
                                .fixed_decimals(1)
                                .suffix(" mm"),
                            )
                            .on_hover_text(
                                "Source effective head radius of the measured set, in \
                                 millimetres (30–150 mm).",
                            )
                            .changed();
                    }
                });
                changed |= ui
                    .checkbox(
                        &mut self.settings.masked_magls,
                        "masked MagLS above the measured range",
                    )
                    .on_hover_text(
                        "WHAT: above the dataset's reliable frequency, decode with a magnitude \
                         least-squares HRTF extrapolation instead of the raw measured phase. \
                         WHY: measured phase is noisy where the set has little energy; MagLS \
                         keeps the correct magnitude and avoids the bright, scooped timbre \
                         that raw extrapolation produces. Requires a SOFA.",
                    )
                    .changed();
            }
            ui.add_space(4.0);
            changed |= ui
                .checkbox(
                    &mut self.settings.use_head_mesh,
                    "scanned head mesh (--head-mesh, .obj or .ply)",
                )
                .on_hover_text(
                    "WHAT: solve exact personalized HRTFs from a scanned head/pinna mesh via \
                     reciprocal Helmholtz FMM-BEM (auto-repaired if non-watertight). WHY: the \
                     mesh is the listener's actual geometry, so pinna notches and shoulder \
                     reflections are computed rather than approximated. Accepts Wavefront .obj \
                     directly, or .ply (ASCII / binary little-endian), which the pipeline \
                     validates and stages as OBJ — the same two formats the CLI accepts.",
                )
                .changed();
            if self.settings.use_head_mesh {
                let act = path_row(
                    ui,
                    "mesh file",
                    &mut self.head_mesh_text,
                    &mut self.settings.head_mesh,
                    "path/to/myhead.obj or .ply (FMM-BEM)",
                    "Wavefront .obj, or .ply (ASCII / binary little-endian). Cannot be combined \
                     with a measured SOFA.",
                    Some(PickTarget::HeadMesh),
                );
                changed |= act.changed;
                if act.browse {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::HeadMesh, Mode::AnyFile);
                }
                #[cfg(feature = "native-dialogs")]
                if act.in_app {
                    self.open_in_app_picker(PickTarget::HeadMesh, Mode::AnyFile);
                }
            }
            if self.settings.use_sofa && self.settings.use_head_mesh {
                ui.colored_label(
                    egui::Color32::from_rgb(226, 120, 100),
                    "SOFA and a BEM head mesh are mutually exclusive: both define the head.",
                );
            }

            ui.add_space(8.0);
            ui.separator();
            ui.strong("Lab measurements (tape measure, centimetres)");
            ui.weak(
                "Circumference and width carry the acoustic weight and drive the HUTUBS \
                 ranking; all four are recorded in a baked profile as provenance.",
            );
            changed |= measure_row(
                ui,
                "head circumference",
                &mut self.settings.use_head_circ,
                &mut self.settings.head_circ_cm,
                45.0..=70.0,
                "WHAT: the widest tape loop around the head above the ears. WHY: it sets the \
                 overall head size and is the strongest single predictor in the HUTUBS \
                 anthropometric table (weight 3.0, column x16; plausible 30–80 cm).",
            );
            changed |= measure_row(
                ui,
                "head width",
                &mut self.settings.use_head_width,
                &mut self.settings.head_width_cm,
                12.0..=20.0,
                "WHAT: the distance between the two ears across the skull. WHY: it sets the \
                 interaural distance, and therefore ITD; HUTUBS column x1, weight 2.5, \
                 plausible 8–30 cm.",
            );
            changed |= measure_row(
                ui,
                "head height",
                &mut self.settings.use_head_height,
                &mut self.settings.head_height_cm,
                18.0..=26.0,
                "WHAT: chin-to-crown height. WHY: it scales the torso/head vertical offset that \
                 colours elevation cues; recorded in the profile, not used by the HUTUBS \
                 ranking (the table has no matching column).",
            );
            changed |= measure_row(
                ui,
                "head depth",
                &mut self.settings.use_head_depth,
                &mut self.settings.head_depth_cm,
                15.0..=25.0,
                "WHAT: front-to-back head depth. WHY: it sets the pinna-to-shoulder distance \
                 that produces the rear-quarter reflections; recorded in the profile as \
                 provenance.",
            );

            ui.add_space(8.0);
            ui.separator();
            ui.strong("HUTUBS anthropometric best match");
            ui.weak(
                "Ranks the 96 HUTUBS listeners by weighted z-score distance on the measurements \
                 above, excluding the two dummy heads and the all-NaN rows. The winner's \
                 measured set can supply the head and its SOFA can be exported with the ITD \
                 rescaled to the matched head width.",
            );
            let mut csv_buf = self.settings.hutubs_csv.display().to_string();
            let act = path_row(
                ui,
                "HUTUBS CSV",
                &mut csv_buf,
                &mut self.settings.hutubs_csv,
                "path/to/AntrhopometricMeasures.csv",
                "The HUTUBS anthropometric table. Also settable with ABRAS_HUTUBS_CSV.",
                Some(PickTarget::HutubsCsv),
            );
            changed |= act.changed;
            if act.browse {
                let ctx = ui.ctx().clone();
                self.open_picker(&ctx, PickTarget::HutubsCsv, Mode::AnyFile);
            }
            #[cfg(feature = "native-dialogs")]
            if act.in_app {
                self.open_in_app_picker(PickTarget::HutubsCsv, Mode::AnyFile);
            }
            ui.horizontal(|ui| {
                if ui
                    .button("Rank HUTUBS")
                    .on_hover_text(
                        "Score every HUTUBS listener against the enabled measurements and show \
                         the six closest. Needs at least head circumference or head width.",
                    )
                    .clicked()
                {
                    self.rank_hutubs();
                }
                if let Some((id, distance)) = self.hutubs_match {
                    ui.separator();
                    ui.monospace(format!("match pp{id:02} · distance {distance:.3}"));
                    if ui
                        .button("clear match")
                        .on_hover_text("Forget the selected HUTUBS subject.")
                        .clicked()
                    {
                        self.hutubs_match = None;
                    }
                }
            });
            match &self.hutubs_rank {
                None => {}
                Some(Err(e)) => {
                    ui.colored_label(egui::Color32::from_rgb(226, 120, 100), e);
                }
                Some(Ok(hits)) => {
                    if hits.is_empty() {
                        ui.weak("no listener had a usable measurement for this profile");
                    }
                    for (id, distance) in hits {
                        ui.horizontal(|ui| {
                            ui.monospace(format!("pp{id:02} · distance {distance:.3}"));
                            if ui
                                .button("use")
                                .on_hover_text(format!(
                                    "Bake pp{id:02}'s measured SOFA with the ITD rescaled to \
                                     this profile's head width."
                                ))
                                .clicked()
                            {
                                self.hutubs_match = Some((*id, *distance));
                            }
                        });
                    }
                }
            }
        });
        if changed {
            self.settings.plus.sync_profile();
        }
        if let Err(e) = self.settings.plus.validate() {
            ui.colored_label(egui::Color32::from_rgb(226, 110, 90), e);
        }
    }

    fn tab_scan(&mut self, ui: &mut egui::Ui) {
        let running = self.runner.is_running();
        ui.weak(
            "The scan lane is abras-scan. This page builds the exact command from the options \
             below and runs it in-app through the same Easy-Mode tool runner (ABRAS_SCAN_BIN \
             overrides the binary); the command preview stays copyable for a terminal. \
             Top-level, so the scan runs in Normal and 3D alike; the same settings feed the \
             Bake page when a scanned mesh is the head source.",
        );
        ui.add_space(6.0);
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut self.settings.use_ear_graft,
                    "ear-graft mode (one burst per ear)",
                )
                .on_hover_text(
                    "WHAT: reconstruct each pinna from its own verified v7.0 RAW10 burst and \
                     fuse both onto an anthropometric HUTUBS skull, instead of one multi-view \
                     capture of the whole head. WHY: the pinna's fine ridges need a close-up \
                     macro capture; the skull only needs three tape-measure dimensions. The \
                     graft runs the same in-app `abras-scan --left-burst/--right-burst` path \
                     as a normal scan, with its stderr streamed below.",
                );
                ui.weak("one capture per ear — the default single-capture path is unchanged");
            });
            if self.settings.use_ear_graft {
                self.ear_graft_controls(ui);
            } else {
                ui.strong("Capture inputs");
                ui.label("DNG frames (one path per line)");
                ui.add(
                    egui::TextEdit::multiline(&mut self.settings.scan_dng_text)
                        .desired_rows(3)
                        .desired_width(ui.available_width())
                        .font(egui::FontId::monospace(11.0))
                        .hint_text("/captures/frame_0.dng\n/captures/frame_1.dng"),
                )
                .on_hover_text(
                    "WHAT: factory or RAW10 DNG frames of the head and the metric anchor. WHY: \
                 each frame is demosaiced with the lens opcodes and fed to the ring SfM; the \
                 scan needs at least one DNG or a v7.0 burst.",
                );
                let mut burst_buf = self.settings.scan_burst.display().to_string();
                let act = path_row(
                    ui,
                    "v7.0 burst folder",
                    &mut burst_buf,
                    &mut self.settings.scan_burst,
                    "path/to/burst (meta.json + frame_0..5.raw10)",
                    "A v7.0 zero-copy 50 MP RAW10 + OIS/IMU burst directory. Alternative to DNG \
                 frames; the two are separate capture paths.",
                    Some(PickTarget::ScanBurst),
                );
                if act.browse {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::ScanBurst, Mode::Dir);
                }
                #[cfg(feature = "native-dialogs")]
                if act.in_app {
                    self.open_in_app_picker(PickTarget::ScanBurst, Mode::Dir);
                }
                let mut ref_buf = self.settings.scan_ref_opcodes.display().to_string();
                let act = path_row(
                    ui,
                    "optical calibration DNG",
                    &mut ref_buf,
                    &mut self.settings.scan_ref_opcodes,
                    "reference_lens56_opcodes.dng",
                    "Factory optical calibration DNG supplying OpcodeList3 \
                 WarpRectilinear/FixVignetteRadial for v7.0 RAW10 bursts.",
                    Some(PickTarget::ScanRefOpcodes),
                );
                if act.browse {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::ScanRefOpcodes, Mode::AnyFile);
                }
                #[cfg(feature = "native-dialogs")]
                if act.in_app {
                    self.open_in_app_picker(PickTarget::ScanRefOpcodes, Mode::AnyFile);
                }
            }

            ui.add_space(6.0);
            ui.strong("Metric anchor");
            ui.horizontal_wrapped(|ui| {
                ui.label("anchor");
                for a in ScanAnchor::ALL {
                    ui.selectable_value(&mut self.settings.scan_anchor, a, a.label())
                        .on_hover_text(match a {
                            ScanAnchor::RussianCard => {
                                "A standard 85.60 × 53.98 mm bank card held next to the ear. \
                                 WHY: a known-size rectangle fixes the metric scale of the \
                                 reconstruction without a fiducial printer."
                            }
                            ScanAnchor::RussianCardVertical => {
                                "The same card held vertically. WHY: the vertical orientation \
                                 keeps the card's long edge in the frame when the ear fills a \
                                 portrait capture."
                            }
                            ScanAnchor::UsCard => {
                                "A US payment card (CR80, ISO/IEC 7810 ID-1, 85.60 × 53.98 mm) \
                                 held horizontally. WHY: the same known-size rectangle as the \
                                 Russian card, for captures whose reference card is a US CR80."
                            }
                            ScanAnchor::UsCardVertical => {
                                "A US payment card held vertically. WHY: same metric anchor as \
                                 the horizontal CR80, with the long edge in a portrait frame."
                            }
                            ScanAnchor::EuCard => {
                                "An EU payment card (ISO/IEC 7810 ID-1, 85.60 × 53.98 mm) held \
                                 horizontally. WHY: the same ID-1 body and ISO/IEC 7816-2 chip \
                                 landmark, labeled for EU captures."
                            }
                            ScanAnchor::EuCardVertical => {
                                "An EU payment card held vertically. WHY: same ID-1 metric \
                                 anchor as the horizontal card, oriented for a portrait frame."
                            }
                            ScanAnchor::Apriltag3 => {
                                "An AprilTag3-style square fiducial. WHY: the coded tag \
                                 identifies itself and gives sub-pixel corners for a more \
                                 stable scale than a plain rectangle."
                            }
                            ScanAnchor::Charuco => {
                                "A ChArUco board. WHY: chessboard corners plus ArUco ids give \
                                 dense, unambiguous correspondences for the ring SfM."
                            }
                        });
                }
            });
            ui.horizontal_wrapped(|ui| {
                if self.settings.scan_anchor.uses_anchor_mm() {
                    ui.label("anchor size");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.scan_anchor_mm)
                            .speed(0.5)
                            .range(1.0..=500.0)
                            .suffix(" mm"),
                    )
                    .on_hover_text(
                        "Physical edge length of the printed fiducial in millimetres. WHY: this \
                         is the only absolute length in a monocular capture; an error here \
                         scales the whole head.",
                    );
                }
                ui.label("card corners");
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.scan_card_corners)
                        .desired_width(260.0)
                        .font(egui::FontId::monospace(11.0))
                        .hint_text("u0,v0;u1,v1;u2,v2;u3,v3 (optional)"),
                )
                .on_hover_text(
                    "Optional manual card-corner pixel coordinates for a frame the detector \
                     missed. Leave empty to let the card detector find it.",
                );
            });

            if !self.settings.use_ear_graft {
                ui.add_space(6.0);
                ui.strong("Reconstruction & remesh");
                ui.horizontal_wrapped(|ui| {
                    ui.label("max edge");
                    ui.add(
                        egui::Slider::new(&mut self.settings.scan_max_edge_mm, 1.0..=100.0)
                            .step_by(0.5)
                            .fixed_decimals(1)
                            .suffix(" mm"),
                    )
                    .on_hover_text(
                        "Target maximum acoustic BEM triangle edge. WHY: the FMM-BEM solve is \
                         accurate while an edge stays below about a sixth of the wavelength; \
                         25 mm is a quick CPU preview, 2.5 mm is full-band to 20 kHz.",
                    );
                    ui.label("grid res");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.scan_grid_res)
                            .range(10..=192)
                            .speed(1),
                    )
                    .on_hover_text(
                        "TSDF and generalized-winding voxel grid resolution per axis (10–192). \
                         WHY: finer voxels preserve the pinna's fine ridges; the cube budget may \
                         lower a request and report it.",
                    );
                    ui.label("remesh face cap");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.scan_remesh_max_faces)
                            .range(1_000..=5_000_000)
                            .speed(1_000),
                    )
                    .on_hover_text(
                        "Conforming-subdivision face ceiling for the Stage 4b acoustic remesh. \
                         WHY: a round that would exceed the ceiling is refused and reported \
                         rather than silently shipping a mesh that violates the edge length.",
                    );
                });
            }

            ui.add_space(6.0);
            egui::CollapsingHeader::new("Scan-room atmosphere (Cramer 1993)")
                .default_open(false)
                .show(ui, |ui| {
                    ui.weak(
                        "The FMM-BEM solve uses this air state; the four flags reach \
                         abras-scan only when they differ from the 21.5 °C / 45 % RH / \
                         420 ppm / 101.325 kPa core defaults, so an untouched scan is \
                         unchanged.",
                    );
                    let atmosphere = &mut self.settings.scan_atmosphere;
                    ui.horizontal_wrapped(|ui| {
                        ui.label("temp");
                        ui.add(
                            egui::Slider::new(&mut atmosphere.temp_c, -20.0..=50.0)
                                .step_by(0.5)
                                .fixed_decimals(1)
                                .suffix(" °C"),
                        );
                        ui.label("RH");
                        ui.add(
                            egui::Slider::new(&mut atmosphere.rh_pct, 0.0..=100.0)
                                .step_by(1.0)
                                .fixed_decimals(0)
                                .suffix(" %"),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("CO₂");
                        ui.add(
                            egui::Slider::new(&mut atmosphere.co2_ppm, 0.0..=10_000.0)
                                .step_by(10.0)
                                .fixed_decimals(0)
                                .suffix(" ppm"),
                        );
                        ui.label("pressure");
                        ui.add(
                            egui::Slider::new(&mut atmosphere.pressure_kpa, 50.0..=120.0)
                                .step_by(0.1)
                                .fixed_decimals(2)
                                .suffix(" kPa"),
                        );
                    });
                    ui.monospace(format!("c = {:.3} m/s", atmosphere.speed_of_sound_m_s()));
                });

            ui.add_space(6.0);
            ui.strong("Output");
            let mut out_buf = self.settings.scan_out.display().to_string();
            let act = path_row(
                ui,
                "head mesh .obj",
                &mut out_buf,
                &mut self.settings.scan_out,
                "path/to/head.obj",
                "Where the conditioned watertight Wavefront .obj head/pinna mesh is written.",
                Some(PickTarget::ScanOut),
            );
            if act.browse {
                let ctx = ui.ctx().clone();
                self.open_picker(&ctx, PickTarget::ScanOut, Mode::AnyFile);
            }
            #[cfg(feature = "native-dialogs")]
            if act.in_app {
                self.open_in_app_picker(PickTarget::ScanOut, Mode::AnyFile);
            }
            ui.horizontal_wrapped(|ui| {
                if !self.settings.use_ear_graft {
                    ui.checkbox(
                        &mut self.settings.scan_match_hutubs,
                        "match HUTUBS and export SOFA",
                    )
                    .on_hover_text(
                        "Rank the HUTUBS table from the head measurements and, with an output \
                         path below, write that subject's measured set with the ITD rescaled to \
                         the matched head width.",
                    );
                }
                ui.checkbox(&mut self.settings.scan_cuda, "CUDA offload")
                    .on_hover_text(
                        "Opt-in zero-FMA CUDA Schur bundle adjustment and FMM-BEM verification. \
                         WHY: the deterministic CPU path stays available; the GPU only changes \
                         throughput.",
                    );
                if self.settings.scan_cuda {
                    egui::ComboBox::from_id_salt("scan_cuda_precision")
                        .selected_text(self.settings.scan_cuda_precision.short_tag())
                        .show_ui(ui, |ui| {
                            for p in CudaTensorPrecision::ALL {
                                ui.selectable_value(
                                    &mut self.settings.scan_cuda_precision,
                                    p,
                                    p.short_tag(),
                                );
                            }
                        });
                }
            });
            if !self.settings.use_ear_graft && self.settings.scan_match_hutubs {
                let mut sofa_buf = self.settings.scan_sofa_out.display().to_string();
                let act = path_row(
                    ui,
                    "matched SOFA out",
                    &mut sofa_buf,
                    &mut self.settings.scan_sofa_out,
                    "path/to/ppNN_custom.sofa",
                    "Output path for the matched subject's ITD-customized SOFA. Requires the \
                     HUTUBS match.",
                    Some(PickTarget::ScanSofaOut),
                );
                if act.browse {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::ScanSofaOut, Mode::AnyFile);
                }
                #[cfg(feature = "native-dialogs")]
                if act.in_app {
                    self.open_in_app_picker(PickTarget::ScanSofaOut, Mode::AnyFile);
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("ranked SOFA export");
                    ui.add(
                        egui::DragValue::new(&mut self.settings.scan_top_k)
                            .speed(1)
                            .range(SCAN_TOP_K_MIN..=SCAN_TOP_K_MAX),
                    )
                    .on_hover_text(
                        "How many ranked HUTUBS listeners `--sofa-out-dir` exports (1..=96): an \
                         A/B set for the Live Test. `--sofa-out` always writes the top-1 match.",
                    );
                });
                let mut ranked_buf = self.settings.scan_sofa_out_dir.display().to_string();
                let act = path_row(
                    ui,
                    "ranked SOFA folder",
                    &mut ranked_buf,
                    &mut self.settings.scan_sofa_out_dir,
                    "path/to/ranked-sofas",
                    "Directory for the top-k ranked subjects' ITD-customized SOFAs. Empty \
                     leaves the ranked export off. Requires the HUTUBS match; the CLI creates \
                     the directory when missing.",
                    Some(PickTarget::ScanSofaOutDir),
                );
                if act.browse {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::ScanSofaOutDir, Mode::Dir);
                }
                #[cfg(feature = "native-dialogs")]
                if act.in_app {
                    self.open_in_app_picker(PickTarget::ScanSofaOutDir, Mode::Dir);
                }
            }
            ui.add_space(6.0);
            if self.settings.use_ear_graft {
                ui.weak(
                    "Run scan below executes this graft in-app through `abras-scan \
                     --left-burst/--right-burst` (same Easy-Mode tool runner as a normal \
                     scan) and streams its stderr underneath. There is no click-seeding \
                     canvas — the 11 per-ear landmarks are manual frame-0 UV clicks in the \
                     JSON files above.",
                );
            } else {
                ui.weak(
                    "Ear-graft mode above pairs two per-ear bursts from one head capture; it \
                     needs one verified v7.0 burst and one landmark seed file per ear.",
                );
            }
        });
        ui.add_space(8.0);
        ui.separator();
        ui.strong("Run");
        let preview = self.settings.scan_command_preview();
        let snapshot = self.scan_job.as_ref().map(easy_ui::ToolJob::snapshot);
        let running = snapshot.as_ref().is_some_and(|snap| snap.running);
        ui.horizontal_wrapped(|ui| {
            let run = ui
                .add_enabled(preview.is_ok() && !running, egui::Button::new("Run scan"))
                .on_hover_text(
                    "Run the previewed `abras-scan` argv in-app through the Easy-Mode tool \
                     runner. ABRAS_SCAN_BIN overrides which binary is executed.",
                );
            if run.clicked() {
                self.start_scan();
            }
            let cancel = ui
                .add_enabled(running, egui::Button::new("Cancel"))
                .on_hover_text("Kill the running abras-scan process; partial output stays below.");
            if cancel.clicked()
                && let Some(job) = self.scan_job.as_ref()
            {
                job.cancel();
            }
            match (&snapshot, running) {
                (Some(snap), true) => {
                    ui.weak(format!(
                        "running: {} ({} argv tokens)",
                        snap.argv.first().cloned().unwrap_or_default(),
                        snap.argv.len()
                    ));
                }
                (Some(snap), false) => match &snap.outcome {
                    Some(Ok(out)) => {
                        match out.code {
                            Some(0) => ui.weak("finished: exit 0"),
                            Some(code) => {
                                ui.weak(format!("finished: exit {code} (see stderr below)"))
                            }
                            None => ui.weak("finished: terminated by signal"),
                        };
                    }
                    Some(Err(err)) => {
                        ui.weak(format!("could not run abras-scan: {err}"));
                    }
                    None => {
                        ui.weak("finished");
                    }
                },
                _ => {
                    ui.weak("idle");
                }
            }
        });
        if let Some(snap) = &snapshot
            && !snap.tail.is_empty()
        {
            egui::ScrollArea::vertical()
                .id_salt("scan_tail_scroll")
                .max_height(150.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    ui.monospace(&snap.tail);
                });
        }
        ui.add_space(6.0);
        ui.strong("Command preview");
        match preview {
            Ok(cmd) => {
                ui.horizontal(|ui| {
                    if ui
                        .button("Copy command")
                        .on_hover_text(
                            "Copy the exact abras-scan invocation the in-app runner executes.",
                        )
                        .clicked()
                    {
                        ui.ctx().copy_text(cmd.clone());
                    }
                    ui.weak("the same argv Run scan executes");
                });
                egui::ScrollArea::horizontal()
                    .id_salt("scan_cmd_scroll")
                    .show(ui, |ui| {
                        ui.monospace(cmd);
                    });
            }
            Err(e) => {
                ui.weak(format!("command incomplete: {e}"));
            }
        }
    }

    /// The ear-graft half of the Scan page: one verified burst per ear, 11 manual
    /// landmark seeds per ear, and the three HUTUBS Table 2 skull dimensions.
    fn ear_graft_controls(&mut self, ui: &mut egui::Ui) {
        ui.strong("Per-ear captures");
        ui.weak(
            "One v7.0 50 MP RAW10 + OIS/IMU burst directory per ear. Each burst is verified \
             and triangulated on its own; the two pinnae are then fused onto the HUTUBS skull.",
        );
        self.ear_side_rows(ui, "left");
        self.ear_side_rows(ui, "right");
        ui.add_space(4.0);
        ui.checkbox(
            &mut self.settings.ear_auto_landmarks,
            "detect the pinna landmarks automatically (no seed files)",
        )
        .on_hover_text(
            "`--auto-landmarks`: proposes the 11 frame-0 pinna UVs from each ear's burst with \
             the geometric template detector. It refuses a frame with no confident pinna, so a \
             capture where detection fails still needs the manual seed JSONs above. The seed \
             rows are ignored while this is on, and the CLI refuses the seed flags beside the \
             flag.",
        );

        ui.add_space(6.0);
        ui.strong("Head dimensions (HUTUBS Table 2, millimetres)");
        ui.horizontal_wrapped(|ui| {
            ui.label("x1 width");
            ui.add(
                egui::DragValue::new(&mut self.settings.ear_head_width_mm)
                    .speed(0.5)
                    .range(EAR_HEAD_WIDTH_MIN_MM..=EAR_HEAD_WIDTH_MAX_MM)
                    .suffix(" mm"),
            )
            .on_hover_text(
                "HUTUBS Table 2 x1 head width in MILLIMETRES (100–250 mm here; the 96-subject \
                 fixture spans 134.6–169.8 mm). WHY: the skull ellipsoid's lateral semi-axis is \
                 x1/2. Entering centimetres here would build a 10x skull.",
            );
            ui.label("x2 height");
            ui.add(
                egui::DragValue::new(&mut self.settings.ear_head_height_mm)
                    .speed(0.5)
                    .range(EAR_HEAD_HEIGHT_MIN_MM..=EAR_HEAD_HEIGHT_MAX_MM)
                    .suffix(" mm"),
            )
            .on_hover_text(
                "HUTUBS Table 2 x2 head height in MILLIMETRES (150–280 mm here; fixture \
                 182.7–233.6 mm). WHY: the vertical semi-axis is x2/2.",
            );
            ui.label("x3 depth");
            ui.add(
                egui::DragValue::new(&mut self.settings.ear_head_depth_mm)
                    .speed(0.5)
                    .range(EAR_HEAD_DEPTH_MIN_MM..=EAR_HEAD_DEPTH_MAX_MM)
                    .suffix(" mm"),
            )
            .on_hover_text(
                "HUTUBS Table 2 x3 head depth in MILLIMETRES (150–280 mm here; fixture \
                 179.4–220.8 mm). WHY: the anterior-posterior semi-axis is x3/2.",
            );
            ui.label("per-ear grid");
            ui.add(
                egui::DragValue::new(&mut self.settings.ear_grid_res)
                    .speed(1)
                    .range(EAR_GRID_MIN..=EAR_GRID_MAX),
            )
            .on_hover_text(
                "TSDF/winding voxel resolution per ear (8–96). WHY: the macro pinna capture \
                 needs a finer grid than a whole-head scan; the CLI raises anything below 64 \
                 to its pinna minimum and reports it.",
            );
        });
        ui.weak(
            "The 100–250 / 150–280 / 150–280 mm envelope is this panel's and the abras-scan \
             CLI parser's bound; core itself only enforces positive finite centimetres today, \
             so the numbers above are a planned guarantee, not yet a core-validated one.",
        );
        if let Some(status) = &self.ear_landmark_status {
            ui.add_space(2.0);
            ui.weak(status);
        }
    }

    /// One ear's burst directory and landmark-seed row, with validate/export actions.
    fn ear_side_rows(&mut self, ui: &mut egui::Ui, side: &str) {
        let left = side == "left";
        ui.add_space(4.0);
        ui.strong(format!("{side} ear"));
        let burst_target = if left {
            PickTarget::EarLeftBurst
        } else {
            PickTarget::EarRightBurst
        };
        let mut burst_buf = if left {
            self.settings.ear_left_burst.display().to_string()
        } else {
            self.settings.ear_right_burst.display().to_string()
        };
        let burst_path = if left {
            &mut self.settings.ear_left_burst
        } else {
            &mut self.settings.ear_right_burst
        };
        let act = path_row(
            ui,
            "burst folder",
            &mut burst_buf,
            burst_path,
            "path/to/burst (meta.json + frame_0..5.raw10)",
            "The ear's own verified v7.0 burst. WHY: each pinna is triangulated from its own \
             capture's parallax; the left and right directories must differ, or one pinna \
             would be grafted onto both sides.",
            Some(burst_target),
        );
        if act.browse {
            let ctx = ui.ctx().clone();
            self.open_picker(&ctx, burst_target, Mode::Dir);
        }
        #[cfg(feature = "native-dialogs")]
        if act.in_app {
            self.open_in_app_picker(burst_target, Mode::Dir);
        }
        let lm_target = if left {
            PickTarget::EarLeftLandmarks
        } else {
            PickTarget::EarRightLandmarks
        };
        let mut lm_buf = if left {
            self.settings.ear_left_landmarks.display().to_string()
        } else {
            self.settings.ear_right_landmarks.display().to_string()
        };
        let lm_path = if left {
            &mut self.settings.ear_left_landmarks
        } else {
            &mut self.settings.ear_right_landmarks
        };
        let act = path_row(
            ui,
            "landmark seeds",
            &mut lm_buf,
            lm_path,
            "path/to/left-ear-landmarks.json",
            "Manual frame-0 UV seeds: {\"ear\":\"left\",\"landmarks_uv\":[[u,v] x 11]} with \
             each pair normalized 0..=1 in EAR_LANDMARK_NAMES order. There is no detector — \
             these are clicks, and the ear field must match the side.",
            Some(lm_target),
        );
        if act.browse {
            let ctx = ui.ctx().clone();
            self.open_picker(&ctx, lm_target, Mode::AnyFile);
        }
        #[cfg(feature = "native-dialogs")]
        if act.in_app {
            self.open_in_app_picker(lm_target, Mode::AnyFile);
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Validate seeds")
                .on_hover_text(
                    "Re-read the JSON and check all 11 pairs parse, are normalized 0..=1, and \
                     declare this ear. The GUI cannot detect landmarks; this check is the only \
                     guard between a typo and a wrong graft input.",
                )
                .clicked()
            {
                self.check_landmark_seed(side);
            }
            if ui
                .button("Export template")
                .on_hover_text(
                    "Write an 11-pair placeholder template to the profiles folder for this ear, \
                     ready to replace with the frame-0 clicks.",
                )
                .clicked()
            {
                self.export_landmark_template(side);
            }
        });
    }

    /// The room selector, shared by the Normal engine page and the 3D Room page.
    ///
    /// `settings.room` is the single authoritative choice; `render_cfg` derives the
    /// legacy `plus.room_preset` and the `abras-preset://` room spec from it. The old
    /// panel bound to `plus.room_preset` directly, which `render_cfg` then
    /// overwrote — a dead control. The title names the active engine because the
    /// same non-personalized room presets are live in Normal and 3D.
    fn room_controls(&mut self, ui: &mut egui::Ui, running: bool) {
        ui.strong(format!("Room ({})", self.settings.engine.label()));
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("room");
                for choice in RoomChoice::all() {
                    let tip = room_choice_tip(choice);
                    if ui
                        .selectable_label(self.settings.room == choice, choice.label())
                        .on_hover_text(tip)
                        .clicked()
                    {
                        select_room(&mut self.settings, &mut self.room_json_text, choice);
                    }
                }
            });
            if room_quality_visible(&self.settings) {
                ui.horizontal_wrapped(|ui| {
                    ui.label("quality");
                    for q in RoomQuality::ALL {
                        let tip = match q {
                            RoomQuality::Preview => {
                                "Fast interactive tier: 65k-voxel 6-PPW 3D FDTD + 2,048 parallel \
                                 rays / 48 bounces. WHY: audition the room's character in a \
                                 fraction of the archival time."
                            }
                            RoomQuality::Production => {
                                "Archival mastering tier: 260k-voxel 6-PPW 3D FDTD + 50,000 \
                                 parallel rays / 72 bounces, cached by SHA-256 across tracks. \
                                 WHY: the bass modal density and late-ray statistics converge; \
                                 this is the tier a delivered master should use."
                            }
                        };
                        ui.selectable_value(&mut self.settings.plus.room_quality, q, q.label())
                            .on_hover_text(tip);
                    }
                });
            }
            if let Some(p) = self.settings.room.shoebox() {
                ui.monospace(format!("preset id: {}", p.as_str()));
                room_plan(ui, &RoomGeometry::from_shoebox_preset(p));
            }
            ui.add_space(4.0);
            let act = path_row(
                ui,
                "custom room JSON",
                &mut self.room_json_text,
                &mut self.settings.room_json,
                "path/to/room.json",
                "Custom 3D shoebox geometry, 6-band octave wall materials, bass-trap \
                 admittance, and BTM diffraction edges. Overrides the preset while enabled.",
                Some(PickTarget::RoomJson),
            );
            if act.changed {
                self.settings.use_room_json = true;
            }
            if act.browse {
                self.settings.use_room_json = true;
                let ctx = ui.ctx().clone();
                self.open_picker(&ctx, PickTarget::RoomJson, Mode::AnyFile);
            }
            #[cfg(feature = "native-dialogs")]
            if act.in_app {
                self.settings.use_room_json = true;
                self.open_in_app_picker(PickTarget::RoomJson, Mode::AnyFile);
            }
            ui.checkbox(&mut self.settings.use_room_json, "use the custom room JSON")
                .on_hover_text(
                    "WHAT: ignore the preset and build the room from the JSON. WHY: measured \
                     or designed rooms rarely match a shoebox preset; the JSON carries the \
                     actual dimensions and materials.",
                );
        });
    }

    fn tab_3d_room(&mut self, ui: &mut egui::Ui, running: bool) {
        ui.weak(
            "The room is part of the 3D render. Control Room and Theater Stage are the two \
             legacy RoomPreset values carried in PlusCfg; the other nine travel as \
             abras-preset://<name> in the room-spec channel, exactly as the CLI routes them. \
             An explicit room JSON wins over the preset.",
        );
        ui.add_space(6.0);
        self.room_controls(ui, running);
        ui.add_space(8.0);
        ui.separator();
        ui.strong("Room metadata (what the bake records)");
        match self.settings.room_metadata() {
            None => {
                ui.weak("Anechoic: no room, no metadata. Pick a shoebox preset to see its published numbers.");
            }
            Some(md) => {
                let dims = md["dims_m"].as_array().cloned().unwrap_or_default();
                let dim = |i: usize| dims.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0);
                ui.monospace(format!(
                    "{} — {:.2} × {:.2} × {:.2} m · V {} m³ · published mid RT60 {} s",
                    md["name"].as_str().unwrap_or("?"),
                    dim(0),
                    dim(1),
                    dim(2),
                    md["volume_m3"]
                        .as_f64()
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or_else(|| "?".into()),
                    md["mid_rt60_s"]
                        .as_f64()
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "?".into()),
                ));
                ui.monospace(format!("model: {}", md["model"].as_str().unwrap_or("?")));
                let opt = |key: &str, unit: &str| {
                    md[key]
                        .as_f64()
                        .map(|v| format!("{v:+.2} {unit}"))
                        .unwrap_or_else(|| "—".into())
                };
                ui.monospace(format!(
                    "G {} · C80 {} · LF {} · 1-IACC {} · ITDG {}",
                    opt("strength_g_db", "dB"),
                    opt("clarity_c80_db", "dB"),
                    opt("bass_lf", ""),
                    opt("one_minus_iacc", ""),
                    opt("itdg_ms", "ms"),
                ));
                ui.weak(format!(
                    "quality {} · source: {}",
                    md["quality"].as_str().unwrap_or("?"),
                    md["source"].as_str().unwrap_or("—")
                ));
                ui.weak(
                    "G, C80, LF and 1-IACC are the room's published TVr predictors; the bake \
                     stores them with the profile so a later audit can tell which room a file \
                     was rendered in.",
                );
            }
        }
    }

    /// The Normal spatial/mix cues and the shared Body & physics panel.
    ///
    /// The 3D render runs the same Plus DSP path as the Normal engine. A measured SOFA or BEM
    /// mesh replaces the synthesized direct HRTF layer, so the wave-solver head
    /// geometry, head radius, and torso spacing shape only the no-measured-head
    /// case; the pinna shelf, ear-canal compensation, tail taper, rear all-pass,
    /// FDN/velvet layer and exact-NTT convolution still act on the final bank.
    /// Every control here edits the same `PlusCfg` the 3D profile saves as
    /// `engine.plus_cfg`.
    fn tab_3d_spatial(&mut self, ui: &mut egui::Ui, running: bool) {
        ui.weak(
            "The Pure / Studio / Cinema presets, the Normal cues below and the Body & physics \
             panel are the same `settings.plus` snapshot the Normal page renders — all three \
             edit this profile's shared state. The SOFA replaces the synthesized direct head; \
             the other body/filter controls still apply to the final bank, and their tooltips \
             say which case each one covers.",
        );
        ui.add_space(6.0);
        let mut changed = false;
        ui.add_enabled_ui(!running, |ui| {
            changed |= self.plus_profile_controls(ui, running);
            changed |= self.plus_spatial_controls(ui);
        });
        if changed {
            self.settings.plus.sync_profile();
        }
        ui.add_space(6.0);
        plus_spatial_readout(ui, &self.settings.plus);
        ui.add_space(8.0);
        egui::CollapsingHeader::new("Body & physics (Normal)")
            .default_open(true)
            .show(ui, |ui| {
                if self.plus_body_physics_controls(ui, running) {
                    self.settings.plus.sync_profile();
                }
            });
        if let Err(e) = self.settings.plus.validate() {
            ui.colored_label(egui::Color32::from_rgb(226, 110, 90), e);
        }
        // The render's CUDA offload and Tensor Core precision are the same
        // `settings.plus` fields the Plus page edits; surface them here too, so
        // the 3D page never sends the user to another page to switch the GPU on.
        ui.add_space(6.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            self.cuda_device_status(ui);
            if self.cuda_offload_controls(ui) {
                self.settings.plus.sync_profile();
            }
        });
        ui.add_space(6.0);
        ui.weak(
            "Saved with the 3D profile as `engine.plus_cfg`, so the same cues come back \
             unchanged when the profile is reloaded.",
        );
    }

    fn tab_3d_bake(&mut self, ui: &mut egui::Ui, running: bool) {
        let bake_running = self.bake.lock().map(|b| b.running).unwrap_or(false);
        ui.weak(
            "Bake writes one named profile: a JSON sidecar (schema abras-profile/2) with the \
             engine mode, the shared Plus cue snapshot (engine.plus_cfg), head source and asset \
             hashes, measurements, HUTUBS match, room and its metadata, plus an optional SOFA \
             artifact next to it. The sidecar never embeds audio.",
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("profile name");
            ui.add(
                egui::TextEdit::singleline(&mut self.settings.profile_name)
                    .desired_width(260.0)
                    .hint_text("studio-2016"),
            )
            .on_hover_text(
                "Name of the profile. It becomes <name>.json and, when exported, <name>.sofa \
                 in the profiles folder.",
            );
        });
        let mut dir_buf = self.settings.profile_dir.display().to_string();
        let act = path_row(
            ui,
            "profiles folder",
            &mut dir_buf,
            &mut self.settings.profile_dir,
            "~/.local/share/abras/profiles",
            "Where baked profiles are written and where Live Test reads them from.",
            None,
        );
        if act.changed {
            // The Live Test list belongs to the folder it was read from: refresh
            // it so the header (this folder) and the rows cannot disagree.
            self.profiles_dirty = true;
        }
        let dir_ready = !self.settings.profile_dir.as_os_str().is_empty();
        ui.checkbox(
            &mut self.settings.bake_export_sofa,
            "export the HUTUBS-matched SOFA with the profile",
        )
        .on_hover_text(
            "WHAT: when a HUTUBS match is selected, write its measured set with the ITD \
             rescaled to the matched head width as <name>.sofa. WHY: the profile then carries \
             both the room metadata and the exact head that was auditioned, so it can be \
             replayed on another machine.",
        );
        ui.add_space(4.0);
        ui.monospace(format!(
            "head source: {}",
            if self.settings.sofa_path().is_some() {
                "measured SOFA"
            } else if self.settings.use_head_mesh && !self.settings.head_mesh.as_os_str().is_empty()
            {
                "BEM mesh"
            } else {
                "lab measurements only"
            }
        ));
        if let Some((id, distance)) = self.hutubs_match {
            ui.monospace(format!("HUTUBS match: pp{id:02} (distance {distance:.3})"));
        } else {
            ui.weak("No HUTUBS match selected; rank one on Head & Ears to export a measured SOFA.");
        }
        ui.monospace(format!("room: {}", self.settings.room.label()));
        ui.add_space(6.0);
        let name = self.settings.profile_name.trim().to_string();
        if ui
            .add_enabled(
                !running && !bake_running && !name.is_empty() && dir_ready,
                egui::Button::new(if bake_running {
                    "Baking…"
                } else {
                    "Bake profile"
                }),
            )
            .on_hover_text(
                "Write the sidecar (and the optional SOFA) on a worker thread. The render \
                 itself still uses the live settings; baking records them.",
            )
            .clicked()
        {
            self.start_bake();
        }
        if name.is_empty() {
            ui.weak("Give the profile a name first.");
        }
        if !dir_ready {
            ui.weak("Choose a profiles folder first.");
        }
        let state = self
            .bake
            .lock()
            .map(|b| (b.running, b.ok, b.lines.clone()))
            .unwrap_or((false, None, Vec::new()));
        if state.0 {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak("baking…");
            });
        }
        if let Some(ok) = state.1 {
            ui.colored_label(
                if ok {
                    egui::Color32::from_rgb(80, 200, 120)
                } else {
                    egui::Color32::from_rgb(226, 120, 100)
                },
                if ok { "bake complete" } else { "bake failed" },
            );
        }
        if !state.2.is_empty() {
            egui::ScrollArea::vertical()
                .id_salt("bake_log")
                .max_height(140.0)
                .show(ui, |ui| {
                    for line in &state.2 {
                        ui.monospace(line);
                    }
                });
        }
    }

    /// Baked-profile management: every sidecar in the profiles folder, with
    /// the same load path Live Test uses, plus an armed two-step delete.
    /// Writing stays on Bake — this page never creates or edits a sidecar.
    fn tab_3d_profiles(&mut self, ui: &mut egui::Ui, running: bool) {
        ui.weak(
            "Every baked profile sidecar in the profiles folder. Load restores the full \
             panel (engine, head, measurements, room and Normal cues); Delete removes the \
             sidecar from disk after a second confirming click. Baking and editing stay on \
             the Bake page.",
        );
        ui.add_space(6.0);
        ui.strong("Any sidecar path (abras-profile/2)");
        ui.weak(
            "Load or save one profile anywhere on disk, not only the profiles folder. A load \
             verifies every recorded asset hash before anything is applied; a save writes the \
             same document a Bake writes, assets recorded with their sha256.",
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("path");
            ui.add(
                egui::TextEdit::singleline(&mut self.settings.profile_sidecar_path)
                    .desired_width(360.0)
                    .hint_text("/path/to/profile.json"),
            );
            #[cfg(feature = "native-dialogs")]
            if ui
                .button("Browse…")
                .on_hover_text("Pick an existing abras-profile/2 sidecar.")
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("abras profile", &["json"])
                    .set_title("Open an abras-profile/2 sidecar")
                    .pick_file()
            {
                self.settings.profile_sidecar_path = path.display().to_string();
            }
            if ui
                .button("Load file")
                .on_hover_text(
                    "Read this sidecar and verify every asset hash before applying it. A \
                     mismatch or a missing asset changes nothing and says why in the log.",
                )
                .clicked()
            {
                let path = PathBuf::from(self.settings.profile_sidecar_path.trim());
                self.profile_delete_arm = None;
                self.load_profile_path(&path);
            }
            #[cfg(feature = "native-dialogs")]
            if ui
                .button("Save as…")
                .on_hover_text("Pick where to write the current panel as a sidecar.")
                .clicked()
            {
                let suggested = if self.settings.profile_name.trim().is_empty() {
                    "profile.json".to_string()
                } else {
                    format!("{}.json", slugify(self.settings.profile_name.trim()))
                };
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("abras profile", &["json"])
                    .set_file_name(suggested)
                    .set_title("Save an abras-profile/2 sidecar")
                    .save_file()
                {
                    self.settings.profile_sidecar_path = path.display().to_string();
                    self.save_profile_path(&path);
                }
            }
            if ui
                .button("Save file")
                .on_hover_text(
                    "Write the current panel as an abras-profile/2 sidecar at this path. The \
                     same writer a Bake uses; a panel the schema cannot express is refused.",
                )
                .clicked()
            {
                let path = PathBuf::from(self.settings.profile_sidecar_path.trim());
                self.save_profile_path(&path);
            }
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.strong(format!("Baked profiles ({})", self.profile_list.len()));
            if ui
                .button("refresh")
                .on_hover_text("Re-read the profiles folder.")
                .clicked()
            {
                self.profiles_dirty = true;
                self.profile_delete_arm = None;
                ui.ctx().request_repaint();
            }
            ui.weak(self.settings.profile_dir.display().to_string());
        });
        ui.add_space(4.0);
        if self.profile_list.is_empty() {
            ui.weak("No profiles yet. Bake one on the Bake page.");
            return;
        }
        let profiles = self.profile_list.clone();
        for path in profiles {
            let name = path
                .file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| path.display().to_string());
            let armed = self.profile_delete_arm.as_deref() == Some(path.as_path());
            ui.horizontal(|ui| {
                ui.monospace(&name);
                if ui
                    .button("Load")
                    .on_hover_text(
                        "Read the sidecar and restore its engine, head, measurements, room \
                         and Normal cues into the panel.",
                    )
                    .clicked()
                {
                    self.profile_delete_arm = None;
                    self.load_profile(&path);
                }
                if ui
                    .add_enabled(!running, egui::Button::new("Render queue"))
                    .on_hover_text(
                        "Load the profile and render the current queue with it, without \
                         leaving this page.",
                    )
                    .clicked()
                {
                    self.profile_delete_arm = None;
                    // Only render with the profile that actually loaded; a
                    // refused sidecar must not start a batch against the
                    // panel's previous settings.
                    if self.load_profile(&path) {
                        if self.queue.is_empty() {
                            self.status = "queue something first".to_string();
                        } else {
                            self.start_run();
                        }
                    }
                }
                let delete = if armed {
                    ui.button(
                        egui::RichText::new("confirm delete")
                            .color(egui::Color32::from_rgb(226, 110, 90)),
                    )
                    .on_hover_text("Delete this sidecar from disk. This cannot be undone.")
                    .clicked()
                } else {
                    ui.button("Delete")
                        .on_hover_text(
                            "Arm deletion of this sidecar. The file is removed only by the \
                             second, confirming click.",
                        )
                        .clicked()
                };
                if delete && delete_arm_click(&mut self.profile_delete_arm, &path) {
                    match std::fs::remove_file(&path) {
                        Ok(()) => self
                            .push_log(Level::Info, format!("deleted profile `{}`", path.display())),
                        Err(e) => self.push_log(
                            Level::Error,
                            format!("cannot delete `{}`: {e}", path.display()),
                        ),
                    }
                    self.profiles_dirty = true;
                }
                if armed
                    && ui
                        .button("cancel")
                        .on_hover_text("Leave the profile on disk.")
                        .clicked()
                {
                    self.profile_delete_arm = None;
                }
            });
        }
    }

    fn tab_3d_live_test(&mut self, ui: &mut egui::Ui, running: bool) {
        ui.weak(
            "Load a baked profile and audition it. The control daemon cannot load a profile \
             yet — the GUI IPC client exposes state, gain, pose and A/B only — so Live Test \
             applies the profile to this panel and auditions it by rendering a file. It does \
             not switch a running daemon's room.",
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.strong(format!("Baked profiles ({})", self.profile_list.len()));
            if ui
                .button("refresh")
                .on_hover_text("Re-read the profiles folder.")
                .clicked()
            {
                self.profiles_dirty = true;
                ui.ctx().request_repaint();
            }
            ui.weak(self.settings.profile_dir.display().to_string());
        });
        ui.add_space(4.0);
        if self.profile_list.is_empty() {
            ui.weak("No profiles yet. Bake one on the Bake page.");
            return;
        }
        let profiles = self.profile_list.clone();
        for path in profiles {
            let name = path
                .file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| path.display().to_string());
            ui.horizontal(|ui| {
                ui.monospace(&name);
                if ui
                    .button("Load")
                    .on_hover_text(
                        "Read the sidecar, select the 3D engine, and restore its head, \
                         measurements and room into the panel.",
                    )
                    .clicked()
                {
                    self.load_profile(&path);
                }
                if ui
                    .add_enabled(!running, egui::Button::new("Render queue"))
                    .on_hover_text(
                        "Load the profile and render the current queue with it. This is the \
                         audition path until the daemon can load profiles live.",
                    )
                    .clicked()
                {
                    // Only render with the profile that actually loaded: a
                    // refused sidecar must not start a batch against the panel's
                    // previous settings.
                    if self.load_profile(&path) {
                        if self.queue.is_empty() {
                            self.status = "queue something first".to_string();
                        } else {
                            self.start_run();
                        }
                    }
                }
                if ui
                    .button("details")
                    .on_hover_text("Show the sidecar's head and room provenance.")
                    .clicked()
                    && self.load_profile(&path)
                {
                    self.three_d_section = ThreeDSection::Bake;
                }
            });
        }
        ui.add_space(6.0);
        ui.weak(
            "Daemon Phase 2 (room-research's config slice + live-pose-impl's decode/pose \
             wiring) is what makes live room switching possible; until it lands this page \
             deliberately falls back to rendering a file rather than pretending to switch.",
        );
    }

    fn tab_output(&mut self, ui: &mut egui::Ui, caps: Option<&Caps>) {
        ui.horizontal(|ui| {
            ui.label("container");
            let prev_fmt = self.settings.format;
            for f in Format::ALL {
                let tip = match f {
                    Format::Flac => {
                        "Lossless compressed audio: bit-for-bit identical sound to WAV at smaller file size."
                    }
                    Format::Wav => {
                        "Uncompressed PCM/float audio: bit-for-bit identical sound at 16/24-bit, plus \
                         supports 32-bit float to preserve overs above 0 dBFS without clipping."
                    }
                };
                ui.selectable_value(&mut self.settings.format, f, f.label())
                    .on_hover_text(tip);
            }
            if self.settings.format != prev_fmt && !self.runner.is_running() {
                self.rebuild_queue();
            }
            if self.settings.format == Format::Flac {
                ui.separator();
                ui.label("level");
                let mut l = self.settings.flac_level;
                // ffmpeg's FLAC encoder counts 0..=12 and refuses 13; the reference
                // flac CLI's -0..-8 presets are a different scale and not in use.
                if ui
                    .add(egui::DragValue::new(&mut l).range(0..=12))
                    .on_hover_text(
                        "Lossless compression effort only: zero sonic difference across 0..12.",
                    )
                    .changed()
                {
                    self.settings.flac_level = l.min(12);
                }
                ui.weak("(0 fast … 12 smallest)");
            }
        });
        ui.horizontal(|ui| {
            ui.label("bit depth");
            egui::ComboBox::from_id_salt("depth")
                .selected_text(self.settings.depth.label())
                .show_ui(ui, |ui| {
                    for d in BitDepth::ALL {
                        let why = depth_note(d, self.settings.format, caps);
                        let label = match why {
                            Some(w) => format!("{} — {}", d.label(), w),
                            None => d.label().to_string(),
                        };
                        ui.selectable_value(&mut self.settings.depth, d, label);
                    }
                })
                .response
                .on_hover_text(
                    "Sets output quantization floor: 24-bit (-144 dB) is transparent; 16-bit raises \
                     background hiss slightly on quiet tails; 32-bit float keeps peaks above 0 dBFS intact.",
                );
            if self.settings.depth == BitDepth::S24 && self.settings.format == Format::Flac {
                // Not a claim about a version string: the probe encodes a known
                // 24-bit block with this ffmpeg and checks the bytes come back.
                let ok = caps.map(|c| c.flac24).unwrap_or(true);
                ui.colored_label(
                    if ok {
                        egui::Color32::from_rgb(120, 190, 120)
                    } else {
                        egui::Color32::from_rgb(226, 110, 90)
                    },
                    if ok {
                        "24-bit FLAC verified lossless on this ffmpeg"
                    } else {
                        "this ffmpeg failed the 24-bit FLAC check — see capabilities"
                    },
                );
            }
        });
        if self.settings.format == Format::Flac {
            ui.weak(
                "FLAC carries 16- or 24-bit integers only: ffmpeg writes a genuine bps=24 \
                   stream, but it cannot carry 32-bit PCM or float — WAV does both.",
            );
        }
        ui.horizontal(|ui| {
            ui.label("output dither");
            egui::ComboBox::from_id_salt("out-dither")
                .selected_text(self.settings.dither.label())
                .show_ui(ui, |ui| {
                    for d in Dither::ALL {
                        let invalid_24 = self.settings.depth == BitDepth::S24
                            && !abras_core::pcm::Grid24::supports(d);
                        let label = if invalid_24 {
                            format!("{} — 16-bit only", d.label())
                        } else {
                            d.label().to_string()
                        };
                        ui.selectable_value(&mut self.settings.dither, d, label);
                    }
                })
                .response
                .on_hover_text(
                    "Applied when quantizing down to the output bit depth. `wannamaker (psychoacoustic)` \
                     runs abras's in-app 9-tap Wannamaker (1992) / Levinson–Durbin ISO-226 error-feedback \
                     noise shaper at BOTH 16-bit and 24-bit across 44.1–384 kHz. Legacy ffmpeg shapers \
                     (Lipshitz, Shibata, E/F-weighted) are 16-bit only.",
                );
            if self.settings.dither != Dither::None {
                if self.settings.depth == BitDepth::S24
                    && !abras_core::pcm::Grid24::supports(self.settings.dither)
                {
                    ui.colored_label(
                        egui::Color32::from_rgb(226, 110, 90),
                        "24-bit supports rectangular / triangular / triangular_hp / wannamaker",
                    );
                } else {
                    ui.weak("deterministic: the same input gives the same output every run");
                }
            }
        });
        ui.checkbox(&mut self.settings.copy_metadata, "copy source metadata")
            .on_hover_text(
                "Carries the source's tags, cover art and track/disc numbers into the output. \
                 Off gives a clean container when the source metadata is wrong or a downstream \
                 tool would re-read it; it changes no audio sample.",
            );
        ui.checkbox(
            &mut self.settings.overwrite,
            "overwrite existing outputs (otherwise they are skipped)",
        )
        .on_hover_text(
            "Off is the safe default: an existing destination is reported as skipped and left \
             untouched, so a second run cannot destroy a file you already delivered. On \
             replaces it — only enable when re-rendering the same queue is the intent.",
        );
        ui.checkbox(
            &mut self.settings.sha256,
            "hash each output (the sample stream, and the file as sha256sum sees it)",
        )
        .on_hover_text(
            "Adds a SHA-256 of the rendered sample stream and of the finished file to the \
             report, so a delivery can be verified later or compared across machines. Costs \
             one extra read of the output; never changes a byte.",
        );
        ui.separator();
        ui.weak(
            "The internal maths is 64-bit float in both the downmixer and the convolver, and \
             that is not a choice: it is what makes the output reproducible build for build. \
             Bit depth here only decides how the result is written.",
        );
    }

    /// Patent-clean mastering & spatial enhancement suite:
    /// 2.0 → 7.1 PAE Upmixer, Zero-IMD Virtual Bass, STN Micro-Detail, and Moore 2016 Unmasking EQ.
    fn tab_mastering(&mut self, ui: &mut egui::Ui) {
        let running = self.runner.is_running();
        let st = &mut self.settings;
        ui.add_enabled_ui(!running, |ui| {
            ui.weak(
                "All stages below are opt-in (off by default) and run in pure deterministic f64. \
                 Signal order: 2.0→7.1 PAE Upmix → Normal Downmix → Shared-STN (Virtual Bass + \
                 Micro-Detail) → Moore 2016 Perceptual Unmasking EQ → VBE (RBass) → \
                 True-Peak Limiter.",
            );
            plugin_chain(ui, st);
            ui.add_space(6.0);

            // 1. PAE / exact-ITU / immersive-3D upmixer
            ui.checkbox(
                &mut st.upmix.enable,
                "2.0 → 7.1 / 7.1.4 / 9.1.6 / HOA7 Upmixer (PAE + APES + Kraft–Zölzer decorrelators)",
            )
            .on_hover_text(
                "Phase-coherent stereo-to-surround extraction before the Normal downmix. \
                 Multichannel inputs bypass this stage automatically. The engine selector \
                 below chooses between the legacy 7.1 bed and the height-aware 3D modes.",
            );
            if st.upmix.enable {
                ui.indent("upmix-indent", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("engine");
                        egui::ComboBox::from_id_salt("upmix-mode")
                            .selected_text(upmix_mode_label(st.upmix.mode))
                            .show_ui(ui, |ui| {
                                for mode in [
                                    UpmixMode::Legacy,
                                    UpmixMode::ExactItu,
                                    UpmixMode::Immersive3d,
                                ] {
                                    ui.selectable_value(
                                        &mut st.upmix.mode,
                                        mode,
                                        upmix_mode_label(mode),
                                    )
                                    .on_hover_text(match mode {
                                        UpmixMode::Legacy => {
                                            "The original PAE + APES 2.0→7.1 path, bit-exact with \
                                             previous releases: no height beds and no exact \
                                             downmix-null claim. Use it for plain 7.1 monitoring."
                                        }
                                        UpmixMode::ExactItu => {
                                            "BS.775-exact 2.0→7.1.4/9.1.6: the ambient split is \
                                             smooth and undecorrelated, so folding the upmixed bed \
                                             back to stereo reconstructs the input to machine \
                                             precision. Choose it when downstream fold-down must \
                                             not change the mix."
                                        }
                                        UpmixMode::Immersive3d => {
                                            "abras quadrature ambient plus the Kraft–Zölzer \
                                             decorrelation tree \
                                             on surround and height beds. Less phase-coherent than \
                                             exact-ITU by design, but the widest, most immersive \
                                             height field; no exact-null claim."
                                        }
                                    });
                                }
                            });
                        ui.add_enabled_ui(st.upmix.mode != UpmixMode::Legacy, |ui| {
                            ui.label("layout");
                            egui::ComboBox::from_id_salt("upmix-layout")
                                .selected_text(upmix_layout_label(st.upmix.layout))
                                .show_ui(ui, |ui| {
                                    for layout in [
                                        UpmixLayout::Surround714,
                                        UpmixLayout::Surround916,
                                        UpmixLayout::Hoa7,
                                    ] {
                                        ui.selectable_value(
                                            &mut st.upmix.layout,
                                            layout,
                                            upmix_layout_label(layout),
                                        )
                                        .on_hover_text(match layout {
                                            UpmixLayout::Surround714 => {
                                                "11 non-LFE beds: FL FR FC BL BR SL SR + four \
                                                 heights. The smallest height bed, and the one \
                                                 the Normal renderer synthesizes cheaply."
                                            }
                                            UpmixLayout::Surround916 => {
                                                "15 non-LFE beds, adding front-wide FLC/FRC and \
                                                 top-centre TFC/TBC. More precise overhead imaging \
                                                 for Atmos-style mixes at more DSP cost."
                                            }
                                            UpmixLayout::Hoa7 => {
                                                "Order-7 HOA encoded and decoded straight to \
                                                 binaural L/R: bypasses the speaker bed and the \
                                                 Normal room renderer, so it is anechoic-only. Pick \
                                                 7.1.4/9.1.6 if a room is selected."
                                            }
                                        });
                                    }
                                });
                            if st.upmix.mode == UpmixMode::Legacy {
                                ui.weak("(layout applies to the non-legacy engines)");
                            }
                        });
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("center lock");
                        ui.add(egui::Slider::new(&mut st.upmix.center_extract, 0.0..=1.0))
                            .on_hover_text(
                                "Strength of center-channel extraction from correlated L/R vocals \
                                 and dialogue (0.0 = stereo phantom, 1.0 = tight FC lock). A dry, \
                                 forward FC keeps speech intelligible under surround effects.",
                            );
                        ui.label("side");
                        ui.add(egui::Slider::new(&mut st.upmix.surround_level, 0.0..=1.5))
                            .on_hover_text(
                                "Ambient energy routed to side surround channels SL/SR. Raising it \
                                 widens the envelopment around the head; too much pulls the mix \
                                 apart and hollows the front image.",
                            );
                        ui.label("rear");
                        ui.add(egui::Slider::new(&mut st.upmix.rear_level, 0.0..=1.5))
                            .on_hover_text(
                                "Decorrelated ambient energy routed to rear surround channels BL/BR. \
                                 It supplies the behind-you cue that makes headphones feel \
                                 out-of-head; excessive level makes the mix sound cavernous.",
                            );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut st.upmix.lfe_extract, "LR4 LFE")
                            .on_hover_text(
                                "Derives a phase-coherent sub-bass `.1` LFE feed below the cutoff. \
                                 Without it, stereo bass stays in the mains and can cancel when \
                                 folded to binaural; the derived LFE keeps the sub energy mono.",
                            );
                        if st.upmix.lfe_extract {
                            ui.add(
                                egui::DragValue::new(&mut st.upmix.lfe_cutoff_hz)
                                    .range(60.0..=160.0)
                                    .speed(1.0)
                                    .suffix(" Hz"),
                            )
                            .on_hover_text(
                                "4th-order Linkwitz–Riley crossover for the derived LFE. Low \
                                 cutoffs keep directional upper bass out of the sub; high cutoffs \
                                 add weight but can make the .1 localizable.",
                            );
                        }
                        ui.label("decorrelation");
                        ui.add(egui::Slider::new(&mut st.upmix.decorrelate, 0.0..=1.0))
                            .on_hover_text(
                                "Kraft–Zölzer all-pass surround decorrelation blend. Higher values \
                                 widen envelopment without the phasiness of a plain delay; 0 keeps \
                                 the surround channels coherent with the front.",
                            );
                    });
                    ui.add_enabled_ui(st.upmix.mode != UpmixMode::Legacy, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("top HPF");
                            ui.add(
                                egui::Slider::new(
                                    &mut st.upmix.top_hpf_hz,
                                    UPMIX_TOP_HPF_MIN_HZ..=UPMIX_TOP_HPF_MAX_HZ,
                                )
                                .suffix(" Hz"),
                            )
                            .on_hover_text(
                                "High-pass on the height sends (180–220 Hz). Heights carry mostly \
                                 diffuse, decorrelated energy; keeping bass out of them prevents \
                                 the overhead image from collapsing into the head.",
                            );
                            let mut lpf_on = st.upmix.top_lpf_hz.is_some();
                            if ui
                                .checkbox(&mut lpf_on, "ceiling LPF")
                                .on_hover_text(
                                    "Optional low-pass on the height sends (1000–20000 Hz). \
                                     Trimming the top octave makes height cues blend with the \
                                     room's air absorption instead of sounding like a separate \
                                     tweeter above the listener.",
                                )
                                .changed()
                            {
                                st.upmix.top_lpf_hz = lpf_on.then_some(10_000.0);
                            }
                            if let Some(f) = st.upmix.top_lpf_hz.as_mut() {
                                ui.add(
                                    egui::DragValue::new(f)
                                        .range(UPMIX_TOP_LPF_MIN_HZ..=UPMIX_TOP_LPF_MAX_HZ)
                                        .speed(50.0)
                                        .suffix(" Hz"),
                                )
                                .on_hover_text(
                                    "Low-pass corner for the height sends; it must stay above \
                                     the top HPF (the core validates both).",
                                );
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("height tilt");
                            ui.add(
                                egui::Slider::new(
                                    &mut st.upmix.tilt_db_per_oct,
                                    UPMIX_TILT_MIN_DB_OCT..=UPMIX_TILT_MAX_DB_OCT,
                                )
                                .suffix(" dB/oct"),
                            )
                            .on_hover_text(
                                "Spectral tilt on the height sends relative to 1 kHz (−6…+6 dB/oct). \
                                 Negative makes the ceiling darker and more distant; positive makes \
                                 it brighter and closer. It is the height-domain counterpart of \
                                 toe-in, not an EQ on the main bed.",
                            );
                            ui.label("wide pan");
                            ui.add(egui::Slider::new(
                                &mut st.upmix.wide_pan,
                                UPMIX_WIDE_PAN_MIN..=UPMIX_WIDE_PAN_MAX,
                            ))
                            .on_hover_text(
                                "Primary share sent to the side beds for wide-panned content \
                                 (0…1). A hard-panned guitar can be partly decorrelated into SL/SR \
                                 so it wraps around the head instead of staying a point source.",
                            );
                            ui.checkbox(&mut st.upmix.stn_assist, "STN assist")
                                .on_hover_text(
                                    "Uses the STN decomposer to lock dialogue and protect \
                                     transients in the non-legacy engines. Off is useful for \
                                     measurements, where any content-adaptive gain would obscure \
                                     the upmixer's own behaviour.",
                                );
                        });
                        ui.weak(
                            "exact-itu affects stereo sources only; a non-stereo input bypasses \
                             the upmixer entirely. hoa7 is anechoic-only and cannot run a room.",
                        );
                        if st.upmix.mode != UpmixMode::Legacy {
                            let partition = abras_core::upmix::AmbientPartition::default();
                            let freqs = log_frequencies(96);
                            let share = |index: usize,
                                         label: &'static str,
                                         color: egui::Color32| {
                                PlotSeries {
                                    label,
                                    color,
                                    points: freqs
                                        .iter()
                                        .map(|&f| {
                                            let w = partition.weights_ceiling(
                                                f as f64,
                                                st.upmix.tilt_db_per_oct,
                                                st.upmix.top_hpf_hz,
                                                st.upmix.top_lpf_hz,
                                                0.0,
                                            );
                                            (f, w[index] as f32)
                                        })
                                        .collect(),
                                    fill: false,
                                }
                            };
                            log_frequency_plot(
                                ui,
                                0.0,
                                1.0,
                                "share",
                                &[
                                    share(
                                        0,
                                        "SL side",
                                        egui::Color32::from_rgb(96, 190, 230),
                                    ),
                                    share(
                                        1,
                                        "BL rear",
                                        egui::Color32::from_rgb(122, 136, 236),
                                    ),
                                    share(
                                        2,
                                        "TFL top-front",
                                        egui::Color32::from_rgb(112, 210, 160),
                                    ),
                                    share(
                                        3,
                                        "TBL top-back",
                                        egui::Color32::from_rgb(206, 150, 240),
                                    ),
                                ],
                                110.0,
                            );
                            ui.weak(
                                "Ambient share per bed from the upmixer's own \
                                 weights_ceiling(): the ceiling high-pass rolls the height \
                                 beds off below the cutoff and the removed share is redirected \
                                 to SL/BL, so the four shares sum to 1 at every frequency. \
                                 Drawn with no transient content (STN transients bypass the \
                                 ceiling by design).",
                            );
                        }
                    });
                });
            }
            ui.separator();

            // 2. Zero-IMD Psychoacoustic Virtual Bass
            ui.checkbox(
                &mut st.enhance.vbass.enable,
                "Zero-IMD Psychoacoustic Virtual Bass (STN phase-vocoder tones + FEXP1 transients)",
            )
            .on_hover_text(
                "Splits Sines, Transients, and Noise first: synthesizes missing upper bass harmonics \
                 on tones with zero two-tone IMD and adds FEXP1 punch on kick transients only.",
            );
            if st.enhance.vbass.enable {
                ui.indent("vbass-indent", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("cutoff");
                        ui.add(
                            egui::DragValue::new(&mut st.enhance.vbass.cutoff_hz)
                                .range(40.0..=180.0)
                                .speed(1.0)
                                .suffix(" Hz"),
                        )
                        .on_hover_text(
                            "Sub-bass upper boundary (Hz) below which missing-fundamental \
                             upper harmonics are synthesized.",
                        );
                        ui.label("amount");
                        ui.add(egui::Slider::new(&mut st.enhance.vbass.amount, 0.0..=1.0))
                            .on_hover_text(
                                "Wet mix of synthesized upper bass harmonics (0.0 = null bypass).",
                            );
                        ui.label("gain");
                        ui.add(
                            egui::DragValue::new(&mut st.enhance.vbass.gain_db)
                                .range(-12.0..=12.0)
                                .speed(0.1)
                                .suffix(" dB"),
                        )
                        .on_hover_text("Trim applied to the synthesized virtual-bass harmonic bus.");
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("harmonic decay");
                        ui.add(egui::Slider::new(
                            &mut st.enhance.vbass.harmonic_decay,
                            0.2..=1.5,
                        ))
                        .on_hover_text(
                            "Spectral tilt across 2nd/3rd/4th harmonics: higher sounds warmer and \
                             darker; lower adds brighter upper-bass articulation.",
                        );
                        ui.label("transient punch");
                        ui.add(egui::Slider::new(
                            &mut st.enhance.vbass.transient_punch,
                            0.0..=1.5,
                        ))
                        .on_hover_text(
                            "FEXP1 nonlinear harmonic punch applied strictly to isolated kick/drum \
                             transients (tonal chords remain IMD-free).",
                        );
                    });
                    // Harmonic weights the tonal synth projects onto h2/h3/h4.
                    ui.horizontal_wrapped(|ui| {
                        ui.label("harmonic weights");
                        for h in 2..=4u32 {
                            let w = (-st.enhance.vbass.harmonic_decay * (h as f64 - 2.0)).exp();
                            ui.add(
                                egui::ProgressBar::new(w as f32)
                                    .desired_width(86.0)
                                    .text(format!("h{h}")),
                            )
                            .on_hover_text(
                                "Amplitude of this synthesized harmonic: w_h = \
                                 exp(−decay·(h−2)), normalized to h2 = 1. Higher decay = \
                                 darker, more fundamental-weighted bass.",
                            );
                        }
                    });
                    // The exact FEXP1 transfer the transient path applies: input scaled
                    // ×3, drive fixed at 2.5, output scaled back ÷3 (enhance.rs).
                    let transfer: Vec<(f32, f32)> = (0..=48)
                        .map(|i| {
                            let x = -1.0 + i as f32 / 24.0;
                            (
                                x,
                                (abras_core::enhance::fexp1_nld((x * 3.0) as f64, 2.5) / 3.0)
                                    as f32,
                            )
                        })
                        .collect();
                    linear_plot(
                        ui,
                        -1.0,
                        1.0,
                        "transient in",
                        -0.4,
                        0.4,
                        "out (÷3)",
                        &[PlotSeries {
                            label: "FEXP1 transient shaper (drive 2.5) — the curve behind \
                                    'transient punch'",
                            color: egui::Color32::from_rgb(240, 182, 92),
                            points: transfer,
                            fill: false,
                        }],
                        94.0,
                    );
                });
            }
            ui.separator();

            // 3. STN Micro-Detail & Presence Enhancer
            ui.checkbox(
                &mut st.enhance.detail.enable,
                "STN Micro-Detail & Presence Enhancer (upward soft-knee on Sines + Transients; Noise untouched)",
            )
            .on_hover_text(
                "Shares the exact same Fierro–Välimäki Fuzzy STN front-end with Virtual Bass. \
                 Lifts quiet tonal and transient micro-detail without dragging up hiss.",
            );
            if st.enhance.detail.enable {
                ui.indent("detail-indent", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("intensity");
                        ui.add(egui::Slider::new(&mut st.enhance.detail.intensity, 0.0..=1.0))
                            .on_hover_text(
                                "Upward soft-knee lift on quiet tonal and transient micro-details \
                                 (0.0 = exact null bypass; background noise stays untouched).",
                            );
                        ui.label("bias");
                        ui.add(egui::Slider::new(&mut st.enhance.detail.bias, 0.0..=1.0))
                            .on_hover_text(
                                "Knee threshold bias: higher focuses lift deeper into quiet tails \
                                 and micro-textures.",
                            );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("transients");
                        ui.add(egui::Slider::new(
                            &mut st.enhance.detail.transient_weight,
                            0.0..=1.5,
                        ))
                        .on_hover_text(
                            "Relative micro-detail emphasis on plucked/percussive attacks vs \
                             sustained harmonic overtones.",
                        );
                        ui.label("presence tilt");
                        ui.add(
                            egui::DragValue::new(&mut st.enhance.detail.presence_tilt_db)
                                .range(-3.0..=6.0)
                                .speed(0.1)
                                .suffix(" dB"),
                        )
                        .on_hover_text(
                            "High-shelf presence contour applied only to the lifted detail delta.",
                        );
                    });
                });
            }
            ui.separator();

            // 4. Moore 2016 / ISO 532-2 Perceptual Unmasking Dynamic EQ
            ui.checkbox(
                &mut st.unmask.enable,
                "Moore 2016 / ISO 532-2 Perceptual Unmasking Dynamic EQ (minimum-phase FIR)",
            )
            .on_hover_text(
                "75-band ERB auditory excitation + binaural inhibition comparing specific loudness \
                 against an equal-information reference, applied via strictly causal minimum-phase FIR.",
            );
            if st.unmask.enable {
                ui.indent("unmask-indent", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("recover");
                        ui.add(egui::Slider::new(&mut st.unmask.recover, 0.0..=1.0))
                            .on_hover_text(
                                "Lifts masked quiet spectral bands where adjacent louder bands \
                                 suppress auditory excitation.",
                            );
                        ui.label("tame");
                        ui.add(egui::Slider::new(&mut st.unmask.tame, 0.0..=1.0))
                            .on_hover_text(
                                "Gently attenuates overly dominant masking resonances (harsh \
                                 upper mids or muddy low-mid peaks).",
                            );
                        ui.label("max ±dB");
                        ui.add(
                            egui::DragValue::new(&mut st.unmask.max_gain_db)
                                .range(0.5..=12.0)
                                .speed(0.1)
                                .suffix(" dB"),
                        )
                        .on_hover_text(
                            "Hard cap on per-band dynamic EQ boost/cut (0.5–12 dB). It bounds \
                             how far the perceptual model may move any band: a low cap keeps \
                             the EQ inaudible as an effect and only removes masking, while a \
                             high cap lets it act as a visible tone shaper.",
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("bias");
                        ui.add(egui::Slider::new(&mut st.unmask.bias, -1.0..=1.0))
                            .on_hover_text(
                                "Sets the balance between taming and recovery: positive tames \
                                 dominant bands harder while lifting masked ones, negative does \
                                 the reverse. It does not tilt the spectrum — use brighten for \
                                 the target curve's spectral tilt.",
                            );
                        ui.label("brighten");
                        ui.add(egui::Slider::new(&mut st.unmask.brighten, -1.0..=1.0))
                            .on_hover_text(
                                "Spectral tilt of the unmasking target curve (-1.0 warm to +1.0 airy).",
                            );
                    });
                    let ome: Vec<(f32, f32)> = log_frequencies(96)
                        .into_iter()
                        .map(|f| (f, abras_core::unmask::outer_middle_ear_db(f as f64) as f32))
                        .collect();
                    log_frequency_plot(
                        ui,
                        -42.0,
                        6.0,
                        "dB",
                        &[PlotSeries {
                            label: "ISO 532-2 outer-ear gain − middle-ear attenuation (the \
                                    model's fixed reference shape)",
                            color: egui::Color32::from_rgb(150, 146, 245),
                            points: ome,
                            fill: true,
                        }],
                        100.0,
                    );
                    ui.weak(format!(
                        "The dynamic EQ moves each ERB band by at most ±{:.1} dB around this \
                         fixed transfer; recover {:.2} lifts masked bands, tame {:.2} ducks \
                         dominant ones, bias {:+.2} and brighten {:+.2} shift the reference.",
                        st.unmask.max_gain_db, st.unmask.recover, st.unmask.tame,
                        st.unmask.bias, st.unmask.brighten
                    ));
                });
            }
            ui.separator();

            // 5. RBass-class time-domain Virtual Bass Enhancement
            ui.checkbox(
                &mut st.vbe.enable,
                "Virtual Bass Enhancement (RBass-class, zero latency)",
            )
            .on_hover_text(
                "LR4 crossover at Freq; the low band drives a level-invariant Chebyshev \
                 harmonic generator whose series decays 3–6 dB/octave, band-passed 1–2.5 \
                 octaves above the crossover and shaped by a soft-knee compressor/limiter. \
                 Causal IIR throughout: no FFT, no added latency, no PDC change.",
            );
            // Provenance line: off / exact-bypass / active, derived from the
            // same VbeCfg the render consumes (`settings::vbe_status`).
            ui.weak(crate::settings::vbe_status(&st.vbe));
            if st.vbe.enable {
                ui.indent("vbe-indent", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("freq");
                        ui.add(
                            egui::DragValue::new(&mut st.vbe.cutoff_hz)
                                .range(20.0..=300.0)
                                .speed(1.0)
                                .suffix(" Hz"),
                        )
                        .on_hover_text(
                            "Crossover between the bass band and the dry upper band.",
                        );
                        ui.label("amount");
                        ui.add(egui::Slider::new(&mut st.vbe.amount, 0.0..=1.0))
                            .on_hover_text("Wet harmonic send.");
                        ui.label("original bass");
                        ui.add(egui::Slider::new(&mut st.vbe.original_bass, 0.0..=1.0))
                            .on_hover_text(
                                "1.0 keeps the original low band (Original Bass In); 0.0 \
                                 removes it (Original Bass Out) so only the generated \
                                 harmonics remain.",
                            );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("drive");
                        ui.add(
                            egui::DragValue::new(&mut st.vbe.drive_db)
                                .range(-24.0..=24.0)
                                .speed(0.1)
                                .suffix(" dB"),
                        )
                        .on_hover_text("Harmonic-generator drive.");
                        ui.label("decay");
                        ui.add(
                            egui::DragValue::new(&mut st.vbe.decay_db_oct)
                                .range(3.0..=6.0)
                                .speed(0.1)
                                .suffix(" dB/oct"),
                        )
                        .on_hover_text("Spectral decay of the generated harmonic series.");
                    });
                    ui.collapsing("advanced: band, envelope & dynamics", |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("harmonics");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.harmonics).range(4..=8),
                            )
                            .on_hover_text(
                                "Highest harmonic generated, inclusive (2nd..N).",
                            );
                            ui.label("band");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.band_lo_oct)
                                    .range(0.5..=2.0)
                                    .speed(0.05)
                                    .suffix(" oct"),
                            );
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.band_hi_oct)
                                    .range(1.5..=4.0)
                                    .speed(0.05)
                                    .suffix(" oct"),
                            );
                            ui.label("env");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.env_ms)
                                    .range(5.0..=500.0)
                                    .speed(1.0)
                                    .suffix(" ms"),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("threshold");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.comp_threshold_db)
                                    .range(-60.0..=12.0)
                                    .speed(0.1)
                                    .suffix(" dBFS"),
                            );
                            ui.label("ratio");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.comp_ratio)
                                    .range(1.0..=20.0)
                                    .speed(0.1)
                                    .suffix(":1"),
                            );
                            ui.label("knee");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.comp_knee_db)
                                    .range(0.0..=24.0)
                                    .speed(0.1)
                                    .suffix(" dB"),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label("attack");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.comp_attack_ms)
                                    .range(0.1..=100.0)
                                    .speed(0.1)
                                    .suffix(" ms"),
                            );
                            ui.label("release");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.comp_release_ms)
                                    .range(1.0..=1000.0)
                                    .speed(1.0)
                                    .suffix(" ms"),
                            );
                            ui.label("limit");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.limit_db)
                                    .range(-12.0..=6.0)
                                    .speed(0.1)
                                    .suffix(" dBFS"),
                            );
                            ui.label("output");
                            ui.add(
                                egui::DragValue::new(&mut st.vbe.output_db)
                                    .range(-24.0..=24.0)
                                    .speed(0.1)
                                    .suffix(" dB"),
                            );
                        });
                    });
                });
            }
            ui.separator();

            // 6. Multi-scale Retinex micro-detail enhancer (last coloration stage)
            ui.checkbox(
                &mut st.retinex.enable,
                "Retinex micro-detail (multi-scale, 1-sample latency)",
            )
            .on_hover_text(
                "INTENSITY-style detail enhancer: 24 ERB bands, three MSR envelope surrounds \
                 (15/80, 60/400, 150/1500 ms) against a 0.2/1.5 ms current-intensity \
                 follower, a per-band BIAS curve and a 300 ms long-term gain-mean removal. \
                 Sample-by-sample IIR; engaged it adds one sample of latency (the output \
                 clipper), which is flushed into the limiter. Off is a bit-exact bypass.",
            );
            let retinex_status = if !st.retinex.is_active() {
                if st.retinex.enable {
                    "Retinex on: exact bypass (intensity 0)".to_string()
                } else {
                    "Retinex off: bit-exact passthrough".to_string()
                }
            } else {
                format!("Retinex on: {}", st.retinex.summary())
            };
            ui.weak(retinex_status);
            if st.retinex.enable {
                ui.indent("retinex-indent", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("intensity");
                        ui.add(egui::Slider::new(&mut st.retinex.intensity, 0.0..=1.0))
                            .on_hover_text(
                                "Scales the signed log-reflectance. 0.0 is an exact bypass; \
                                 the effect grows monotonically for positive detail.",
                            );
                        ui.label("bias");
                        ui.add(egui::Slider::new(&mut st.retinex.bias, -1.0..=1.0))
                            .on_hover_text(
                                "Per-band BIAS curve: negative weights the lows, positive \
                                 weights the 1-6 kHz presence region.",
                            );
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("max boost");
                        ui.add(
                            egui::DragValue::new(&mut st.retinex.max_boost_db)
                                .range(0.0..=15.0)
                                .speed(0.1)
                                .suffix(" dB"),
                        )
                        .on_hover_text("Per-band boost cap and absolute gain clamp.");
                        ui.label("detail range");
                        ui.add(
                            egui::DragValue::new(&mut st.retinex.detail_range_db)
                                .range(3.0..=24.0)
                                .speed(0.5)
                                .suffix(" dB"),
                        )
                        .on_hover_text(
                            "Knee of the tanh log-reflectance-to-gain curve; r_b is \
                             winsorized to ±4x this value.",
                        );
                        ui.label("gate");
                        ui.add(
                            egui::DragValue::new(&mut st.retinex.silence_gate_db)
                                .range(-100.0..=-40.0)
                                .speed(1.0)
                                .suffix(" dBFS"),
                        )
                        .on_hover_text(
                            "Below this broadband level the gain is exactly unity; the gate \
                             opens over the following 10 dB.",
                        );
                    });
                });
            }
        });
    }

    /// True-peak metering and limiting.
    ///
    /// The consequences shown here — guard band, latency, the lookahead actually used —
    /// are computed by the core from the same functions the render uses, not restated,
    /// because a panel that recalculates them is a panel that will quietly disagree with
    /// the file it produced.
    fn tab_true_peak(&mut self, ui: &mut egui::Ui) {
        use abras_core::limiter::{Cfg as LCfg, LimiterStyle, MAX_CLIP_DRIVE_DB};
        use abras_core::tp::Ratio;

        let running = self.runner.is_running();
        // The rack reads whichever card the other lists point at, else the newest:
        // during a batch that is the limiter being watched.
        let display = {
            let cards = self.cards.list();
            cards
                .iter()
                .find(|(idx, _, _)| Some(*idx) == self.selected_queue)
                .or_else(|| cards.last())
                .map(|(_, d, _)| d.clone())
        };
        // While a track is auditioning, the rack shows that live stream's
        // limiter readings. They come from a telemetry-only preview chain run
        // on a copy of each chunk, so they describe the level path a file
        // render would carry — the samples on the wire stay uncolored.
        let preview = self
            .player
            .as_ref()
            .filter(|p| live_preview_active(p.state()))
            .map(|p| (p.limiter_display(), p.meters()));
        // Top toolbar: the controls that change what the rack is showing, above
        // the rack itself.
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.settings.limiter, "limiter")
                .on_hover_text(
                    "Bypass. Off: files are only measured; DC block and gain trim still apply.",
                );
            if ui
                .button("reset meters")
                .on_hover_text("Clear every floating peak-hold tick and the max-GR latch.")
                .clicked()
            {
                if let Some((d, m)) = &preview {
                    d.lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .reset();
                    m.reset();
                } else if let Some(d) = &display {
                    d.limiter_display().reset();
                    d.meters.reset();
                }
            }
            ui.separator();
            ui.label("presets");
            ui.add_enabled_ui(!running, |ui| {
                for preset in MasteringPreset::ALL {
                    if ui
                        .small_button(preset.label())
                        .on_hover_text(preset.description())
                        .clicked()
                    {
                        self.settings.apply_mastering_preset(preset);
                    }
                }
            });
        });
        ui.separator();

        // The rate the DSP runs at: the resampler's target when resampling is on, and
        // otherwise whatever the source is. Lookahead in ms and latency in samples trade
        // on that number, so it is stated rather than assumed.
        let rate = if self.settings.resample {
            self.settings.rate
        } else {
            48_000
        };
        ui.weak(format!(
            "measure at {} ({} MAC/sample); the detector control lives under Options below.",
            self.settings.tp_ratio.chain(),
            self.settings.tp_ratio.mac_per_sample()
        ));
        ui.weak(format!(
            "Every render reports the true peak of what it wrote, in dBTP. The ratio is the \
             detector's over-sampling factor: a lower one cannot see a crest that falls \
             between its grid points, so it under-reads — x2 by up to {} dB. Metering changes \
             no output bytes.",
            Ratio::X2.worst_underread_db()
        ));
        ui.add_space(6.0);
        // Above the limiter, and above its early return, because DC does not care whether
        // limiting is on: an offset ships in the file either way. It earns its keep under a
        // limiter too, since a limiter reads an offset as level and will hold gain down for
        // a signal that never clips. Every render reports the file's own `dc_offset`, so the
        // box gets ticked from a measurement rather than from a hunch.
        ui.checkbox(&mut self.settings.dc_block, "block DC (5 Hz high-pass)")
            .on_hover_text(
                "Removes DC offset below 5 Hz without altering audible bass, mids, or treble. \
                 Prevents silent DC bias from prematurely triggering the limiter or clicking at edits.",
            );
        ui.horizontal_wrapped(|ui| {
            ui.label("transducer assessment");
            egui::ComboBox::from_id_salt("transducer-profile")
                .selected_text(self.settings.transducer.label())
                .show_ui(ui, |ui| {
                    for prof in TransducerProfile::ALL {
                        ui.selectable_value(&mut self.settings.transducer, prof, prof.label());
                    }
                })
                .response
                .on_hover_text(
                    "Non-intrusive Klippel (2006) + King–Agerkvist (JAES 2018) electro-mechanical-thermal \
                     transducer simulator (--assess). Reports peak excursion (% Xmax), voice-coil ΔT (°C), \
                     and nonlinear THD% in the finished-file summary without modifying a single output sample.",
                );
        });
        // The operator's own ohm/sensitivity scaling for the excursion model:
        // one row under the profile combo, applied to the selected profile's
        // electrical parameters for this render.
        {
            let mut cal = self.settings.transducer_calibration;
            if widgets::transducer_calibration(ui, &mut cal) {
                self.settings.transducer_calibration = cal;
            }
        }
        ui.add_space(6.0);
        // The rack: input, gain reduction, and output as segmented LED banks on
        // one dBTP scale, with the true-peak ceiling as a drag handle. It reads
        // the card the lists point at, and sits idle (dim banks, zero latch)
        // until a render produces telemetry.
        let ceiling_db = self
            .settings
            .setpoint_db
            .unwrap_or(self.settings.ceiling_db);
        let guard_db = LCfg {
            enable: true,
            ceiling_db,
            ratio: self.settings.limiter_ratio(),
            lookahead_ms: self.settings.lookahead_ms,
            attack_ms: self.settings.attack_ms,
            release_ms: self.settings.release_ms,
            link_transient: self.settings.link_transient_pct / 100.0,
            link_release: self.settings.link_release_pct / 100.0,
            style: self.settings.limit_style,
            clip_drive_db: self.settings.limit_clip_db,
        }
        .guard_db();
        let detector_line = format!(
            "{} detector · PPM Type II 8.57 dB/s · {} ms lookahead",
            self.settings.tp_ratio.chain(),
            self.settings.lookahead_ms
        );
        let idle;
        let live;
        let preview_live;
        let view: &abras_core::meter::LimiterDisplay = match (&preview, &display) {
            (Some((d, _)), _) => {
                preview_live = d.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                &preview_live
            }
            (None, Some(d)) => {
                live = d.limiter_display();
                &live
            }
            (None, None) => {
                idle = abras_core::meter::LimiterDisplay::default();
                &idle
            }
        };
        let rack_frame = egui::Frame::group(ui.style())
            .fill(tone(
                ui,
                egui::Color32::from_rgb(17, 18, 21),
                egui::Color32::from_rgb(242, 242, 246),
            ))
            .inner_margin(egui::Margin::symmetric(10, 8));
        let reply = rack_frame
            .show(ui, |ui| {
                // A multichannel render's input bank is the bed itself: one lane
                // per resolved slot, fed from the card's own followers. The
                // stereo rack stays for previews and for a 2.0 render, where the
                // card's slot list has nothing beyond the master pair to show.
                let reply = if let (Some(d), None) = (&display, &preview) {
                    let slots = d.slots();
                    if slots.len() > 2 {
                        let levels = d.levels();
                        limiter_bed_rack(
                            ui,
                            view,
                            levels.as_slice(),
                            &slots,
                            ceiling_db,
                            guard_db,
                            176.0,
                        )
                    } else {
                        limiter_rack(ui, view, ceiling_db, guard_db, 176.0)
                    }
                } else {
                    limiter_rack(ui, view, ceiling_db, guard_db, 176.0)
                };
                ui.add_space(2.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        egui::RichText::new("ABRAS | TRUE PEAK LIMITER")
                            .size(11.0)
                            .strong(),
                    );
                    ui.weak(detector_line.as_str());
                    if preview.is_some() {
                        ui.weak(
                            "live preview · telemetry only — the daemon owns gain, limiting \
                             and the spatial render",
                        );
                    }
                });
                reply
            })
            .inner;
        if let Some(c) = reply.ceiling_db {
            // The rack's scale is wider than the setting's; store the clamped
            // value so the rest of the tab keeps one range.
            let c = c.clamp(-24.0, 0.0) as f64;
            self.settings.ceiling_db = c;
            if self.settings.setpoint_db.is_some() {
                self.settings.setpoint_db = Some(c);
            }
        }
        if reply.reset {
            if let Some((d, m)) = &preview {
                d.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .reset();
                m.reset();
            } else if let Some(d) = &display {
                d.limiter_display().reset();
            }
        }
        if !self.settings.limiter {
            ui.horizontal(|ui| {
                ui.label("gain trim");
                let mut g = self.settings.gain_db;
                if ui
                    .add(
                        egui::DragValue::new(&mut g)
                            .range(-24.0..=0.0)
                            .speed(0.05)
                            .suffix(" dB"),
                    )
                    .on_hover_text("Constant gain staging applied to every sample before encoding (0 dB = untouched).")
                    .changed()
                {
                    self.settings.gain_db = g.clamp(-24.0, 0.0);
                }
                if self.settings.gain_db == 0.0 && !self.settings.dc_block {
                    ui.weak("Off: files are measured, never changed.");
                } else {
                    ui.weak("Limiter off: only DC block / gain trim above apply.");
                }
            });
            return;
        }
        // The parameter strip: one framed face under the meters, so the hardware
        // readout and the numbers that set it read as one unit.
        let strip = egui::Frame::group(ui.style()).inner_margin(egui::Margin::symmetric(8, 6));
        let _ = strip.show(ui, |ui| {
            let st = &mut self.settings;
        // One field, two effects: the trim and the ceiling. It is the first control here
        // because it is the one that decides what the others are for — with a setpoint in
        // play the limiter is only ever catching peaks, since the level came down as a
        // constant gain on the way in.
        ui.horizontal(|ui| {
            ui.label("setpoint");
            let mut sp = st.setpoint_db.unwrap_or(st.ceiling_db);
            if ui
                .add(
                    egui::DragValue::new(&mut sp)
                        .range(-24.0..=0.0)
                        .speed(0.05)
                        .suffix(" dBTP"),
                )
                .on_hover_text(
                    "Lowers overall level cleanly by this dB and caps peaks there too. \
                     Keeps dynamic punch natural by padding headroom so the limiter only catches stray crests.",
                )
                .changed()
            {
                st.setpoint_db = Some(sp.clamp(-24.0, 0.0));
            }
            if let Some(sp) = st.setpoint_db {
                ui.label(format!(
                    "({sp:+.2} dB trim & {sp:+.2} dBTP ceiling; click separate to decouple)"
                ));
                if ui
                    .button("separate")
                    .on_hover_text("Decouples pre-gain trim from peak ceiling so you can preserve raw loudness.")
                    .clicked()
                {
                    st.setpoint_db = None;
                }
            } else {
                ui.label("gain trim");
                let mut g = st.gain_db;
                if ui
                    .add(
                        egui::DragValue::new(&mut g)
                            .range(-24.0..=0.0)
                            .speed(0.05)
                            .suffix(" dB"),
                    )
                    .on_hover_text("Constant gain applied before the limiter (0 dB = unity).")
                    .changed()
                {
                    st.gain_db = g.clamp(-24.0, 0.0);
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("ceiling");
            let mut c = st.setpoint_db.unwrap_or(st.ceiling_db);
            if ui
                .add_enabled(
                    st.setpoint_db.is_none(),
                    egui::DragValue::new(&mut c)
                        .range(-24.0..=0.0)
                        .speed(0.05)
                        .suffix(" dBTP"),
                )
                .on_hover_text(
                    "Maximum peak level allowed cleanly out of the limiter (-1.0 to -0.3 dBTP avoids DAC \
                     reconstruction clipping while keeping full transient snap).",
                )
                .changed()
            {
                st.ceiling_db = c.clamp(-24.0, 0.0);
            }
            ui.label("lookahead");
            let mut la = st.lookahead_ms;
            if ui
                .add(
                    egui::DragValue::new(&mut la)
                        .range(
                            abras_core::limiter::MIN_LOOKAHEAD_MS
                                ..=abras_core::limiter::MAX_LOOKAHEAD_MS,
                        )
                        .speed(0.02)
                        .suffix(" ms"),
                )
                .on_hover_text(
                    "Pre-reads upcoming transients so gain ducks smoothly right before peaks arrive, \
                     avoiding harsh clicky clipping distortion.",
                )
                .changed()
            {
                st.lookahead_ms = la;
            }
        });
        // The slow stage's shape and how much of it the channels share. Both linking
        // controls live here rather than behind a menu, because the damage they prevent
        // (a stereo image that pumps) is only noticed after a render, and the fix is two
        // numbers.
        ui.horizontal(|ui| {
            ui.label("attack");
            let mut a = st.attack_ms;
            if ui
                .add(
                    egui::DragValue::new(&mut a)
                        .range(
                            abras_core::limiter::MIN_ATTACK_MS..=abras_core::limiter::MAX_ATTACK_MS,
                        )
                        .speed(0.5)
                        .suffix(" ms"),
                )
                .on_hover_text(
                    "How fast the slow leveling stage ducks sustained loud bursts: slower preserves \
                     drum punch; faster softens continuous loudness earlier.",
                )
                .changed()
            {
                st.attack_ms = a;
            }
            ui.label("release");
            let mut r = st.release_ms;
            if ui
                .add(
                    egui::DragValue::new(&mut r)
                        .range(
                            abras_core::limiter::MIN_RELEASE_MS..=abras_core::limiter::MAX_RELEASE_MS,
                        )
                        .speed(2.0)
                        .suffix(" ms"),
                )
                .on_hover_text(
                    "How fast level recovers after a loud peak: too short sounds pumped/gritty on bass; \
                     longer feels transparent and smooth.",
                )
                .changed()
            {
                st.release_ms = r;
            }
            ui.label("link");
            let mut lt = st.link_transient_pct;
            if ui
                .add(
                    egui::DragValue::new(&mut lt)
                        .range(0.0..=100.0)
                        .speed(1.0)
                        .suffix("% transient"),
                )
                .on_hover_text(
                    "How much L and R duck fast peaks together: high linking keeps centered kicks/snares \
                     dead-center without pulling sideways.",
                )
                .changed()
            {
                st.link_transient_pct = lt;
            }
            let mut lr = st.link_release_pct;
            if ui
                .add(
                    egui::DragValue::new(&mut lr)
                        .range(0.0..=100.0)
                        .speed(1.0)
                        .suffix("% release"),
                )
                .on_hover_text(
                    "How much L and R share slow recovery: keeping this moderate prevents loud hits on \
                     one side from dipping the quiet opposite ear.",
                )
                .changed()
            {
                st.link_release_pct = lr;
            }
        });
        ui.horizontal(|ui| {
            ui.label("character");
            ui.selectable_value(
                &mut st.limit_style,
                LimiterStyle::Transparent,
                "Transparent (linear ramp)",
            )
            .on_hover_text("Bit-exact default brickwall limiter with linear lookahead ramp.");
            ui.selectable_value(
                &mut st.limit_style,
                LimiterStyle::Punchy,
                "Punchy (Luff + ADAA2)",
            )
            .on_hover_text(
                "Luff (2022) C^1 2-stage boxcar lookahead + Giannoulis log-domain slow stage + \
                 optional Residual ADAA2 C^2 soft-knee pre-clipper.",
            );
            if st.limit_style == LimiterStyle::Punchy {
                ui.label("clip drive");
                ui.add(
                    egui::DragValue::new(&mut st.limit_clip_db)
                        .range(0.0..=MAX_CLIP_DRIVE_DB)
                        .speed(0.1)
                        .suffix(" dB"),
                )
                .on_hover_text(
                    "Residual ADAA2 C^2 soft-clipper drive before lookahead true-peak limiting \
                     (0 dB = bypass clipper, 1.5–3.0 dB = punchy transient shave).",
                );
            }
        });
            // Options: the detector ratios and the steady-state transfer curve,
            // which used to sit full-width under the controls and clutter the
            // face. The curve is the limiter's law, not a live reading; it
            // belongs with the other reference material.
            ui.horizontal_wrapped(|ui| {
                ui.menu_button("Options", |ui| {
                    ui.set_min_width(300.0);
                    ui.label("meter detector (reporting only)");
                    egui::ComboBox::from_id_salt("tp-ratio-options")
                        .selected_text(st.tp_ratio.label())
                        .show_ui(ui, |ui| {
                            for r in Ratio::ALL {
                                ui.selectable_value(
                                    &mut st.tp_ratio,
                                    r,
                                    format!(
                                        "{} — {} MAC/sample, ≤{} dB under-read",
                                        r.label(),
                                        r.mac_per_sample(),
                                        r.worst_underread_db()
                                    ),
                                );
                            }
                        })
                        .response
                        .on_hover_text(
                            "Changes no sound or output bytes; higher ratios catch inter-sample \
                             peaks more accurately.",
                        );
                    ui.label("limiter detector");
                    let default_label =
                        format!("default ({})", abras_core::limiter::DEFAULT_RATIO.label());
                    egui::ComboBox::from_id_salt("limit-ratio-options")
                        .selected_text(match st.limit_ratio {
                            None => default_label.clone(),
                            Some(r) => r.label().to_string(),
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut st.limit_ratio, None, default_label.as_str());
                            for r in Ratio::ALL {
                                ui.selectable_value(&mut st.limit_ratio, Some(r), r.label());
                            }
                        })
                        .response
                        .on_hover_text(
                            "Oversampling precision inside the limiter detector: higher catches \
                             sharp inter-sample overs cleanly so crisp highs never saturate.",
                        );
                    ui.separator();
                    // Steady-state gain computer: unity below the ceiling,
                    // hard-limited above it, plus the guard line the limiter
                    // aims below so the meter's own underread cannot leave the
                    // file over the ceiling. The attack and release shape how
                    // fast it gets there; this is where it lands.
                    let pcfg = LCfg {
                        enable: true,
                        ceiling_db: st.setpoint_db.unwrap_or(st.ceiling_db),
                        ratio: st.limiter_ratio(),
                        lookahead_ms: st.lookahead_ms,
                        attack_ms: st.attack_ms,
                        release_ms: st.release_ms,
                        link_transient: st.link_transient_pct / 100.0,
                        link_release: st.link_release_pct / 100.0,
                        style: st.limit_style,
                        clip_drive_db: st.limit_clip_db,
                    };
                    limiter_law_plot(ui, pcfg.ceiling_db as f32, pcfg.guard_db() as f32);
                });
            });
        });
        let st = &self.settings;
        let cfg = LCfg {
            enable: true,
            ceiling_db: st.setpoint_db.unwrap_or(st.ceiling_db),
            ratio: st.limiter_ratio(),
            lookahead_ms: st.lookahead_ms,
            attack_ms: st.attack_ms,
            release_ms: st.release_ms,
            link_transient: st.link_transient_pct / 100.0,
            link_release: st.link_release_pct / 100.0,
            style: st.limit_style,
            clip_drive_db: st.limit_clip_db,
        };
        let lat = cfg.latency_samples(rate);
        let asked = cfg.lookahead_ms;
        let used = cfg.effective_lookahead_ms(rate);
        ui.weak(format!(
            "two stages: the lookahead one catches peaks, then a level one with a {:.0} ms \
             attack and {:.0} ms release rides under it. Peaks are ducked in both channels \
             {:.0}% together, level {:.0}%.",
            cfg.attack_ms, cfg.release_ms, st.link_transient_pct, st.link_release_pct
        ));
        // The ceiling named in this sentence has to be the one the box is set to. It used to
        // print a literal "-1.00 dBTP" beside a number calculated from the actual ceiling, so
        // at the default -3.00 it read "a -1.00 dBTP ceiling lands near -3.62 dBTP" — one
        // claim, two ceilings, and a shortfall that belonged to the meter's 4x rather than to
        // the 8x on offer. Everything here is now read off the config the render will use.
        ui.weak(format!(
            "aims {:.2} dB below the ceiling ({:.2} dB the meter cannot see + {:.2} dB of \
             gain slew), so the {:.2} dBTP ceiling set above lands near {:.2} dBTP.",
            cfg.guard_db(),
            cfg.ratio.worst_underread_db(),
            cfg.guard_db() - cfg.ratio.worst_underread_db(),
            cfg.ceiling_db,
            cfg.ceiling_db - cfg.guard_db()
        ));
        ui.weak(format!(
            "latency {} samples ({:.3} ms) at {} Hz, prepended at the start of the file. {}",
            lat,
            lat as f64 / rate as f64 * 1000.0,
            rate,
            if used > asked + 1e-6 {
                format!(
                    "{} ms lookahead asked for is shallower than the {} filter's own memory \
                     ({} samples), so {:.2} ms is used.",
                    asked,
                    cfg.ratio.label(),
                    cfg.ratio.group_delay().ceil() as usize,
                    used
                )
            } else {
                format!("{:.2} ms of lookahead is honoured as asked.", used)
            }
        ));
        if cfg.ratio != st.tp_ratio {
            ui.weak(format!(
                "Meter and limiter are running different ratios, so each measures once \
                 more than they would agree: the report's dBTP is the {} reading, the \
                 ceiling is held by the {} one.",
                st.tp_ratio.label(),
                cfg.ratio.label()
            ));
        }
        if let Err(e) = cfg.validate() {
            ui.colored_label(egui::Color32::from_rgb(226, 110, 90), e);
        }
    }

    fn tab_resample(&mut self, ui: &mut egui::Ui, caps: Option<&Caps>) {
        let soxr = caps.map(|c| c.soxr).unwrap_or(true);
        if !soxr {
            ui.colored_label(
                egui::Color32::from_rgb(226, 140, 90),
                "This ffmpeg has no libsoxr, so resampling is unavailable. Everything else \
                 still works, and the default path is resampleless anyway.",
            );
            ui.add_enabled_ui(false, |ui| {
                self.resample_controls(ui);
            });
        } else {
            self.resample_controls(ui);
        }
    }

    fn resample_controls(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(
            &mut self.settings.resample,
            "resample the input before the downmix (libsoxr)",
        )
        .on_hover_text(
            "Converts source sample rate before binaural filtering so crossfeed, phase, and \
             DFEQ timbre stay true on 44.1 / 96 / 192 kHz files.",
        );
        ui.weak(
            "Rate conversion happens before the downmix, never after: the filter coefficients \
             model the hardware at its own rate, so resampling the stereo result would be a \
             different curve.",
        );
        ui.add_enabled_ui(self.settings.resample, |ui| {
            ui.horizontal(|ui| {
                ui.label("target rate");
                let mut r = self.settings.rate;
                if ui
                    .add(
                        egui::DragValue::new(&mut r)
                            .speed(100)
                            .range(8_000..=384_000),
                    )
                    .on_hover_text(
                        "48000 Hz is the renderer's native rate and matches Dolby Atmos content \
                         cleanly; higher rates extend ultrasonic bandwidth.",
                    )
                    .changed()
                {
                    self.settings.rate = r;
                }
                ui.label("Hz");
                for preset in [44_100u32, 48_000, 88_200, 96_000, 192_000] {
                    if ui
                        .selectable_label(self.settings.rate == preset, format!("{preset}"))
                        .clicked()
                    {
                        self.settings.rate = preset;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.settings.use_resample_depth, "quantize to")
                    .on_hover_text(
                        "Truncates resampled audio to 16 or 32 bits before downmixing. Keep off (32-bit \
                         float internal) for cleanest headroom and lowest noise.",
                    );
                egui::ComboBox::from_id_salt("rsdepth")
                    .selected_text(self.settings.resample_depth.label())
                    .show_ui(ui, |ui| {
                        for d in [BitDepth::S16, BitDepth::S32] {
                            ui.selectable_value(&mut self.settings.resample_depth, d, d.label());
                        }
                    });
                ui.weak(abras_core::pcm::BitDepth::quantize_note());
            });
            ui.horizontal(|ui| {
                ui.label("soxr precision");
                let mut p = self.settings.precision;
                if ui
                    .add(
                        egui::Slider::new(&mut p, 15.0..=33.0)
                            .text("bits")
                            .step_by(1.0),
                    )
                    .on_hover_text(
                        "Controls anti-aliasing steepness and stopband depth: 33 bits virtually \
                         eliminates treble foldback/aliasing glare.",
                    )
                    .changed()
                {
                    self.settings.precision = p;
                }
                ui.checkbox(&mut self.settings.cheby, "Chebyshev passband")
                    .on_hover_text(
                        "Trades tiny passband ripple for a steeper top-octave cutoff. Leave off for \
                         flattest frequency and phase linearity.",
                    );
            });
            ui.horizontal(|ui| {
                ui.label("resample dither");
                egui::ComboBox::from_id_salt("resample-dither")
                    .selected_text(self.settings.resample_dither.label())
                    .show_ui(ui, |ui| {
                        for d in Dither::ALL {
                            if d.is_in_app_only() {
                                continue;
                            }
                            ui.selectable_value(&mut self.settings.resample_dither, d, d.label());
                        }
                    })
                    .response
                    .on_hover_text(
                        "Dither applied inside the input resampler when quantizing before the downmix \
                         (separate from output dither on the Output tab; Wannamaker is output-only).",
                    );
                if self.settings.resample_dither != Dither::None {
                    ui.weak("deterministic: the same input gives the same output every run");
                }
            });
        });
    }

    /// EQ page: IR calibration and the headphone compensation panel in one
    /// place. Both bodies are the original implementations, hosted under their
    /// own collapsing headers; the page adds no processing of its own.
    fn tab_eq(&mut self, ui: &mut egui::Ui, caps: Option<&Caps>) {
        egui::CollapsingHeader::new("IR calibration")
            .default_open(true)
            .show(ui, |ui| {
                ui.weak(
                    "Convolve every input channel with a headphone/room correction impulse \
                     response before the downmix.",
                );
                self.tab_ir(ui, caps);
            });
        ui.add_space(6.0);
        egui::CollapsingHeader::new("Headphone compensation")
            .default_open(true)
            .show(ui, |ui| {
                ui.weak(
                    "Reads the loaded profile and estimates a correction gain; it never edits \
                     Settings or the render chain.",
                );
                self.tab_hpft(ui);
            });
    }

    fn tab_ir(&mut self, ui: &mut egui::Ui, caps: Option<&Caps>) {
        let afir = caps.map(|c| c.afir).unwrap_or(true);
        if !afir {
            ui.colored_label(
                egui::Color32::from_rgb(226, 140, 90),
                "This ffmpeg has no afir filter, so IR calibration is unavailable.",
            );
        }
        ui.checkbox(
            &mut self.settings.ir,
            "convolve every input channel with a headphone correction IR",
        )
        .on_hover_text(
            "Applies your headphone/room correction EQ impulse response (e.g. AutoEQ / HyprEQ) to \
             every speaker before binaural downmixing.",
        );
        ui.weak(
            "Same shape mpv uses: mono IR, applied to all input channels before the downmix, \
             with no normalisation by default so a measured curve keeps its measured level.",
        );
        ui.add_enabled_ui(self.settings.ir, |ui| {
            ui.horizontal(|ui| {
                ui.label("IR file");
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.ir_file_text)
                        .desired_width((ui.available_width() - 96.0).max(160.0))
                        .font(egui::FontId::monospace(11.0))
                        .hint_text("paste an IR .wav path or click …"),
                );
                if resp.changed() {
                    self.settings.ir_file = widgets::clean_pasted_path(&self.ir_file_text);
                }
                if ui
                    .button("…")
                    .on_hover_text("Choose impulse response file")
                    .clicked()
                {
                    let ctx = ui.ctx().clone();
                    self.open_picker(&ctx, PickTarget::Ir, Mode::AnyFile);
                }
                #[cfg(feature = "native-dialogs")]
                if ui
                    .button("in-app")
                    .on_hover_text("Open built-in file browser")
                    .clicked()
                {
                    self.open_in_app_picker(PickTarget::Ir, Mode::AnyFile);
                }
            });
            ui.horizontal(|ui| {
                ui.label("irnorm");
                let mut n = self.settings.ir_norm;
                if ui
                    .add(egui::DragValue::new(&mut n).speed(0.05).range(-1.0..=2.0))
                    .on_hover_text(
                        "Rescales the IR's loudness before convolving. Leave at -1 for measured EQ \
                         curves so target bass/treble gain stays calibrated.",
                    )
                    .changed()
                {
                    self.settings.ir_norm = n;
                }
                if ui
                    .selectable_label(self.settings.ir_norm == -1.0, "none (-1)")
                    .on_hover_text("Disables IR loudness rescaling so exact filter gain is preserved.")
                    .clicked()
                {
                    self.settings.ir_norm = -1.0;
                }
                ui.weak("(-1 = raw level, what a measured filter needs)");
            });
            ui.horizontal(|ui| {
                ui.label("wet");
                let mut w = self.settings.ir_wet;
                if ui
                    .add(egui::Slider::new(&mut w, 0.0..=IR_MIX_MAX).step_by(0.05))
                    .on_hover_text(
                        "Wet (convolved) gain mixed with the dry signal, 0..=10. 1.00 is the \
                         measured filter at unity; higher values are for deliberately \
                         over-applying a correction, and 0 gives the untouched dry path.",
                    )
                    .changed()
                {
                    self.settings.ir_wet = w;
                }
                ui.checkbox(&mut self.settings.use_ir_dry, "dry")
                    .on_hover_text(
                        "Blends unprocessed direct signal back in to tame extreme headphone EQ or reverb.",
                    );
                if self.settings.use_ir_dry {
                    let mut d = self.settings.ir_dry;
                    ui.add(egui::Slider::new(&mut d, 0.0..=IR_MIX_MAX).step_by(0.05))
                        .on_hover_text(
                            "Unprocessed-signal gain mixed alongside the convolved wet signal, \
                             0..=10 (0 = fully wet). Raise it to tame an extreme headphone EQ or \
                             reverb without giving up the correction entirely.",
                        );
                    self.settings.ir_dry = d;
                }
            });
            ui.horizontal(|ui| {
                ui.label("graph type");
                let mut cur = self.settings.ir_gtype;
                egui::ComboBox::from_id_salt("gtype")
                    .selected_text(match cur {
                        None => "default".to_string(),
                        Some(g) => g.ffmpeg_name().to_string(),
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut cur, None, "default");
                        for g in [
                            Gtype::Peak,
                            Gtype::Dc,
                            Gtype::Gn,
                            Gtype::Ac,
                            Gtype::Rms,
                            Gtype::None,
                        ] {
                            ui.selectable_value(&mut cur, Some(g), g.ffmpeg_name());
                        }
                    })
                    .response
                    .on_hover_text(
                        "Selects how ffmpeg normalizes overall IR gain (dc/rms/peak/none) when irnorm >= 0.",
                    );
                self.settings.ir_gtype = cur;
                ui.label("partition");
                let mut mn = self.settings.ir_minp;
                let mut mx = self.settings.ir_maxp;
                if ui
                    .add(egui::DragValue::new(&mut mn).range(64..=65536))
                    .on_hover_text("FFT block partition size in ffmpeg afir (speed only; sonically identical).")
                    .changed()
                {
                    self.settings.ir_minp = mn;
                }
                ui.label("…");
                if ui
                    .add(egui::DragValue::new(&mut mx).range(64..=65536))
                    .on_hover_text("Maximum FFT partition size in ffmpeg afir (speed only; sonically identical).")
                    .changed()
                {
                    self.settings.ir_maxp = mx;
                }
            });
            ui.horizontal(|ui| {
                ui.label("convolution length");
                let mut l = self.settings.ir_length;
                // A fraction, because that is the unit FFmpeg's afir defines. The old
                // 0..8 "seconds" control happily produced values afir refuses outright
                // ("out of range [0 - 1]", exit 222), which surfaced as a failed render
                // with a filter-graph message that never mentioned this control.
                ui.add(
                    egui::DragValue::new(&mut l)
                        .speed(0.02)
                        .range(0.0..=1.0)
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Fraction of the IR tail used (0 or 1 = whole IR). Shortening truncates low-bass \
                     resolution and room decay.",
                );
                self.settings.ir_length = l;
                ui.weak("(fraction of the IR; 0 or 1 = whole)");
            });
            ui.weak(
                "Convolution runs in double precision, fixed — the mpv equivalent of \
                 precision=double.",
            );
        });
    }

    /// Headphone compensation: AutoEq preset import, canal-peak tuning, and
    /// the Regime-2 bake action.
    ///
    /// The tab edits only the persisted `hptf.*` keys (`processing`,
    /// `canal_gain_db`, `last_bake`) and, on "Use as profile head", the
    /// measured-head path; the render chain changes only through the normal
    /// profile save. The bake itself runs on its own worker thread.
    fn tab_hpft(&mut self, ui: &mut egui::Ui) {
        self.hptf.ui(ui, &mut self.settings);
    }

    fn tab_advanced(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("channel order");
            let before = self.settings.order_text.clone();
            ui.add_sized(
                [ui.available_width() - 90.0, 0.0],
                egui::TextEdit::singleline(&mut self.settings.order_text)
                    .font(egui::FontId::monospace(11.0))
                    .hint_text("leave empty to trust the decoder"),
            );
            if before != self.settings.order_text
                && let Err(e) = self.settings.apply_order_text()
            {
                self.status = e;
            }
        });
        ui.weak(format!(
            "known names: {}",
            mask::format_order(&mask::Slot::ALL_22)
        ));
        if let Some(o) = &self.settings.order {
            ui.label(format!(
                "override in effect: {} → mask {}",
                mask::format_order(o),
                mask::format_mask_hex(mask::mask_of(o))
            ));
        }
        ui.separator();
        ui.label(egui::RichText::new("input map — the core's 22 slots").strong());
        egui::Grid::new("channel_map")
            .num_columns(4)
            .striped(true)
            .show(ui, |ui| {
                ui.strong("slot");
                ui.strong("index");
                ui.strong("mask bit");
                ui.strong("kind");
                ui.end_row();
                for row in channels::rows()
                    .into_iter()
                    .chain(channels::height_rows())
                    .chain(channels::extension_rows())
                {
                    ui.monospace(row.name);
                    ui.monospace(row.index.to_string());
                    ui.monospace(format!("0x{:04x}", row.mask));
                    if row.height {
                        ui.colored_label(egui::Color32::from_rgb(120, 190, 120), "height");
                    } else {
                        ui.weak("bed");
                    }
                    ui.end_row();
                }
            });
        ui.weak(channels::HEIGHT_NOTE);
        ui.weak(format!(
            "effective order: {}",
            channels::order_summary(self.settings.order.as_deref())
        ));
        ui.separator();
        ui.horizontal(|ui| {
            ui.label("block");
            let mut b = self.settings.block;
            if ui
                .add(egui::DragValue::new(&mut b).range(BLOCK_MIN..=BLOCK_MAX))
                .on_hover_text(format!(
                    "Frames per DSP/encode block ({BLOCK_MIN}..={BLOCK_MAX}, the CLI's own \
                     --block range). Larger blocks amortize per-block overhead and memory \
                     traffic; smaller blocks shorten the pipe latency and the size of a \
                     partial write at cancel."
                ))
                .changed()
            {
                self.settings.block = b;
            }
            ui.label("frames · queue");
            let mut q = self.settings.queue_blocks;
            if ui
                .add(egui::DragValue::new(&mut q).range(QUEUE_MIN..=QUEUE_MAX))
                .on_hover_text(format!(
                    "Blocks buffered between decode, downmix and encode ({QUEUE_MIN}..={QUEUE_MAX}, \
                     the CLI's --queue range). Deeper queues absorb scheduling jitter on a busy \
                     machine at the cost of memory: the label below is the real bound."
                ))
                .changed()
            {
                self.settings.queue_blocks = q;
            }
            ui.label("blocks");
            if ui
                .selectable_label(
                    self.settings.block == 4096 && self.settings.queue_blocks == 16,
                    "default",
                )
                .clicked()
            {
                self.settings.block = 4096;
                self.settings.queue_blocks = 16;
            }
        });
        ui.weak(format!(
            "peak memory ≈ {} per file (decode and encode overlap the downmixer; the \
             downmixer itself stays single-threaded)",
            util::human_bytes(self.settings.peak_bytes_per_file())
        ));
        ui.horizontal(|ui| {
            ui.label("audio stream");
            let mut s = self.settings.stream;
            ui.add(egui::DragValue::new(&mut s).range(0..=31));
            self.settings.stream = s;
            ui.weak("(0 = first audio stream)");
        });
        ui.separator();
        let running = self.runner.is_running();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!running, egui::Button::new("reset settings to defaults"))
                .on_hover_text(
                    "Restores the engine page, Output, True peak, Resample, IR, and Advanced \
                     controls to defaults while keeping your queued files and output folder.",
                )
                .clicked()
            {
                self.settings.reset_preserving_queue();
                sync_asset_texts(
                    &self.settings,
                    &mut self.out_dir_text,
                    &mut self.ir_file_text,
                    &mut self.room_json_text,
                    &mut self.head_mesh_text,
                );
                self.personalizer = PersonalizationSession::new();
                self.rebuild_queue();
                self.push_log(Level::Info, "reset settings to defaults (queue preserved)");
            }
            ui.weak("shortcuts: Ctrl+Enter start · Esc cancel · Ctrl+D dry run");
        });
        ui.separator();
        ui.weak(
            "Decode, downmix and encode run as three concurrent stages per file. Filter \
             threads inside ffmpeg are pinned to one when more than one file runs at once, \
             because N files × M ffmpeg threads is how a batch ends up slower than one thread.",
        );
    }

    fn log_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Log");
            if ui.small_button("clear").clicked() {
                self.log.clear();
            }
            ui.checkbox(&mut self.log_scroll, "follow");
        });
        egui::ScrollArea::vertical()
            .id_salt("log")
            .max_height(140.0)
            .stick_to_bottom(self.log_scroll)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for (lvl, msg) in &self.log {
                    let col = match lvl {
                        Level::Info => egui::Color32::from_gray(180),
                        Level::Warn => egui::Color32::from_rgb(226, 180, 90),
                        Level::Error => egui::Color32::from_rgb(226, 120, 100),
                    };
                    ui.label(egui::RichText::new(msg).color(col).monospace().size(11.0));
                }
                if self.log.is_empty() {
                    ui.weak("(nothing logged yet)");
                }
            });
    }

    fn windows(&mut self, ctx: &egui::Context) {
        // Built-in browser window: always available as fallback (or via "in-app…") for
        // minimal Wayland/X11 sessions without an XDG desktop portal.
        let pick = self.pick.take();
        if let Some(p) = pick {
            let title = match p {
                PickTarget::Queue => "Add to queue",
                PickTarget::OutDir => "Choose output folder",
                PickTarget::Ir => "Choose impulse response",
                PickTarget::RoomJson => "Choose custom room JSON",
                PickTarget::HeadMesh => "Choose 3D head mesh (.obj or .ply)",
                PickTarget::Sofa => "Choose measured SOFA head",
                PickTarget::HutubsCsv => "Choose HUTUBS anthropometric CSV",
                PickTarget::ScanBurst => "Choose v7.0 RAW10 burst folder",
                PickTarget::ScanRefOpcodes => "Choose optical calibration DNG",
                PickTarget::ScanOut => "Choose scan output mesh",
                PickTarget::ScanSofaOut => "Choose scan SOFA output",
                PickTarget::ScanSofaOutDir => "Choose ranked SOFA output folder",
                PickTarget::EarLeftBurst => "Choose left-ear v7.0 burst folder",
                PickTarget::EarRightBurst => "Choose right-ear v7.0 burst folder",
                PickTarget::EarLeftLandmarks => "Choose left-ear landmark seeds",
                PickTarget::EarRightLandmarks => "Choose right-ear landmark seeds",
            };
            let mut open = true;
            let mut done: Option<Vec<PathBuf>> = None;
            egui::Window::new(title)
                .open(&mut open)
                .default_pos([220.0, 160.0])
                .default_size([520.0, 420.0])
                .show(ctx, |ui| {
                    self.browser.ui(ui, |paths| done = Some(paths));
                });
            self.pick = if open { Some(p) } else { None };
            if let Some(paths) = done {
                self.apply_picked(p, paths, "added");
            }
        }

        if self.show_caps {
            let caps = self.caps();
            let mut open = self.show_caps;
            egui::Window::new("Capabilities")
                .open(&mut open)
                .show(ctx, |ui| match &caps {
                    None => {
                        ui.weak("still probing…");
                    }
                    Some(c) => {
                        ui.label(format!("ffmpeg {}", c.ffmpeg_version));
                        for (k, v) in [
                            ("libsoxr resampler", c.soxr),
                            ("afir convolution", c.afir),
                            ("FLAC encode", c.flac),
                            ("lavfi synthetic sources", c.lavfi),
                            ("24-bit FLAC round-trip", c.flac24),
                        ] {
                            let (mark, col) = if v {
                                ("available", egui::Color32::from_rgb(120, 190, 120))
                            } else {
                                ("missing", egui::Color32::from_rgb(226, 120, 100))
                            };
                            ui.horizontal(|ui| {
                                ui.label(k);
                                ui.colored_label(col, mark);
                            });
                        }

                        for n in &c.notes {
                            ui.weak(n.clone());
                        }
                    }
                });
            self.show_caps = open;
        }

        let dr = self.dry_run.lock().ok().and_then(|d| d.clone());
        if let Some(dr) = dr {
            let mut open = true;
            egui::Window::new(format!("Dry run — {}", widgets::short_path(&dr.src, 40)))
                .open(&mut open)
                .default_pos([260.0, 200.0])
                .default_size([680.0, 420.0])
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if let Some(e) = &dr.error {
                                ui.colored_label(egui::Color32::from_rgb(226, 120, 100), e.clone());
                            }
                            for l in &dr.lines {
                                ui.label(egui::RichText::new(l).monospace().size(11.0));
                            }
                        });
                });
            if !open && let Ok(mut d) = self.dry_run.lock() {
                *d = None;
            }
        }

        self.ab_window(ctx);
        self.playback_window(ctx);
        self.hud_window(ctx);
        self.mcp_window(ctx);
        self.health_window(ctx);
        // The wizard stays readable during a render or bake; its build action
        // is disabled and refused while either is in flight.
        let easy_running =
            self.runner.is_running() || self.bake.lock().map(|b| b.running).unwrap_or(false);
        self.easy_ui.running = easy_running;
        self.easy_ui.show(ctx, &mut self.settings, &self.ipc);
        // A finished Easy run clears room/head paths and installs the baked
        // SOFA; the Engine page's editable buffers follow it.
        if self.easy_ui.take_settings_applied() {
            sync_asset_texts(
                &self.settings,
                &mut self.out_dir_text,
                &mut self.ir_file_text,
                &mut self.room_json_text,
                &mut self.head_mesh_text,
            );
        }
        self.export_ui.show(ctx);
        self.abx.show(ctx);
    }

    // ---- MCP server panel --------------------------------------------------

    /// The MCP config window. `abras-mcp` is a newline-delimited JSON-RPC
    /// server on stdio whose client owns the child's stdin/stdout, so this app
    /// shows the command and a sample client config instead of spawning it.
    /// Interactive controls are inert while a render is running.
    fn mcp_window(&mut self, ctx: &egui::Context) {
        if !self.mcp_open {
            return;
        }
        let running = self.runner.is_running();
        let mut open = self.mcp_open;
        egui::Window::new("MCP server — abras-mcp")
            .open(&mut open)
            .default_pos([260.0, 140.0])
            .default_size([520.0, 380.0])
            .show(ctx, |ui| {
                match &self.mcp_bin {
                    Some(path) => {
                        ui.label(format!("Status: found {}", path.display()));
                    }
                    None => {
                        ui.colored_label(
                            egui::Color32::from_rgb(226, 140, 90),
                            "abras-mcp is not on PATH — install it with scripts/master-setup.sh, \
                             or build it with `cargo build -p abras-cli --bin abras-mcp`",
                        );
                    }
                }
                ui.add_enabled_ui(!running, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("repo");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.mcp_repo_text)
                                .desired_width((ui.available_width() - 90.0).max(160.0))
                                .font(egui::FontId::monospace(11.0)),
                        );
                        if ui
                            .button("Recheck")
                            .on_hover_text(
                                "Look up abras-mcp on PATH again. This is a PATH walk, not a \
                                 child process.",
                            )
                            .clicked()
                        {
                            self.mcp_refresh();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("install prefix");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.mcp_install_prefix)
                                .desired_width((ui.available_width() - 90.0).max(160.0))
                                .font(egui::FontId::monospace(11.0)),
                        )
                        .on_hover_text(
                            "`--install-prefix`: where setup_run installs the binaries. Empty \
                             uses the CLI default (~/.local/bin).",
                        );
                    });
                    ui.checkbox(&mut self.mcp_enable_writes, "--enable-writes")
                        .on_hover_text(
                            "Allow the mutating tools (setup_run, daemon_start, daemon_stop, \
                             profile_create). Read-only is the default.",
                        );
                    let bin = self
                        .mcp_bin
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "abras-mcp".to_string());
                    let command = mcp_command_line(
                        &bin,
                        &self.mcp_repo_text,
                        self.mcp_enable_writes,
                        &self.mcp_install_prefix,
                    );
                    let config = mcp_client_config(
                        &bin,
                        &self.mcp_repo_text,
                        self.mcp_enable_writes,
                        &self.mcp_install_prefix,
                    );
                    ui.separator();
                    ui.label("Command (read-only, the default):");
                    ui.horizontal(|ui| {
                        ui.monospace(&command);
                        if ui.button("Copy").clicked() {
                            ui.ctx().copy_text(command.clone());
                        }
                    });
                    ui.separator();
                    ui.label("Client config (claude_desktop_config.json or any MCP host):");
                    ui.monospace(&config);
                    if ui.button("Copy config").clicked() {
                        ui.ctx().copy_text(config.clone());
                    }
                });
                ui.add_space(4.0);
                ui.weak(
                    "stdio transport, one JSON message per line. Your MCP client launches this \
                     process; the GUI cannot serve external clients.",
                );
            });
        self.mcp_open = open;
    }

    /// PATH-only presence check for `abras-mcp`; no child process is started.
    fn mcp_refresh(&mut self) {
        self.mcp_bin = abras_core::probe::which("abras-mcp");
        self.mcp_bin_checked = true;
    }

    // ---- A/B and HUD -------------------------------------------------------

    /// Poll the A/B worker. Every state transition happens here, on the UI
    /// thread; the worker only fills its slot and asks for a repaint.
    fn poll_ab(&mut self, ctx: &egui::Context) {
        let finished = match &self.ab.job {
            None => None,
            Some(job) => match job.lock() {
                Ok(mut j) if !j.running => j.result.take(),
                _ => None,
            },
        };
        let Some(result) = finished else {
            return;
        };
        self.ab.job = None;
        match &result {
            Ok(r) => {
                let line = match (r.match_gain_db, r.residual_db) {
                    (Some(g), Some(res)) => {
                        format!("A/B ready — measured match {g:+.2} dB, residual {res:+.3} dB")
                    }
                    _ => "A/B ready — loudness match not available; see the A/B window".to_string(),
                };
                self.push_log(Level::Info, line);
                self.status = "A/B ready".to_string();
            }
            Err(e) => {
                self.push_log(Level::Error, format!("A/B failed: {e}"));
                self.status = "A/B failed".to_string();
            }
        }
        self.ab.result = Some(result);
        ctx.request_repaint();
    }

    /// The file the A/B acts on: the last one rendered, else the first queued.
    fn ab_source(&self) -> Option<PathBuf> {
        self.last_report
            .as_ref()
            .map(|r| r.source.clone())
            .or_else(|| self.queue.first().map(|r| r.src.clone()))
    }

    fn ab_running(&self) -> bool {
        self.ab
            .job
            .as_ref()
            .is_some_and(|j| j.lock().map(|j| j.running).unwrap_or(false))
    }

    fn start_ab(&mut self, ctx: &egui::Context) {
        if self.ab_running() {
            return;
        }
        let Some(caps) = self.caps() else {
            self.status = "A/B: ffmpeg capabilities are still being probed".to_string();
            return;
        };
        let Some(src) = self.ab_source() else {
            self.status = "A/B: queue or render a file first".to_string();
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let work_dir =
            std::env::temp_dir().join(format!("abras-ab-{}-{stamp}", std::process::id()));
        let processed = self.settings.render_cfg();
        let bypass = self.settings.ab_bypass_cfg();
        let tools = self.tools.clone();
        let job = Arc::new(Mutex::new(AbJob {
            running: true,
            result: None,
        }));
        self.ab.job = Some(job.clone());
        self.ab.result = None;
        self.status = format!("A/B rendering → {}", work_dir.display());
        self.push_log(
            Level::Info,
            format!(
                "A/B: rendering {} (work dir {})",
                src.display(),
                work_dir.display()
            ),
        );
        let ctx = ctx.clone();
        let work = work_dir.clone();
        std::thread::spawn(move || {
            let result = ab::run(&src, &processed, &bypass, &tools, &caps, &work);
            if let Ok(mut j) = job.lock() {
                j.result = Some(result);
                j.running = false;
            }
            ctx.request_repaint();
        });
    }

    // ---- daemon playback ---------------------------------------------------

    /// Open or replace the track streamed to the daemon, on its own worker.
    /// The connect, the PCM handshake and the container probe are blocking
    /// calls (the connect has no timeout at all), so none of them may run on
    /// the egui thread: the window draws a pending line and
    /// [`Self::poll_player_loading`] folds the result in.
    fn open_track(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.player = None;
        self.player_error = None;
        // A second Open supersedes the first: the old worker's send fails on
        // the dropped receiver and the thread exits on its own.
        self.player_loading = None;
        self.player_seek_secs = 0.0;
        let Some(control) = self.daemon_path.clone() else {
            self.player_error = Some(
                "no daemon socket resolved — start abras-pipewire or pass --socket".to_string(),
            );
            return;
        };
        let rate = self
            .live_state
            .as_ref()
            .map_or(48_000, |state| state.sample_rate);
        // The stream is uncolored: the daemon owns gain, limiting and the
        // spatial render (a single processing point, and dry B hears the
        // track itself). The config still reaches the player because its
        // telemetry-only preview chain computes the limiter readings the
        // TruePeak tab shows.
        //
        // Protocol gap (not faked here): the control socket has no command to
        // push output gain, limiter, room or head to a running daemon, so a
        // live edit of those settings does not reach the daemon's chain; it
        // keeps the values it was started with.
        let preview_cfg = self.settings.render_cfg();
        let pcm = playback::pcm_socket_path(&control);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_path = path.clone();
        let repaint = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("abras-player-open".to_string())
            .spawn(move || {
                let result = playback::Playback::open(&worker_path, &pcm, rate, &preview_cfg)
                    .map_err(|error| error.to_string());
                let _ = tx.send(result);
                repaint.request_repaint();
            });
        let loading_path = path.clone();
        self.player_track = Some(path);
        match spawned {
            Ok(_) => {
                self.player_loading = Some(PlayerLoading {
                    path: loading_path,
                    started: std::time::Instant::now(),
                    rx,
                });
            }
            Err(error) => {
                self.player_error =
                    Some(format!("could not start the player-open worker: {error}"));
            }
        }
    }

    /// Fold the `Playback::open` worker's result into the window state, or
    /// report the deadline. Runs every frame; a pending load asks for a 100 ms
    /// repaint so the result lands without user input, and an expired one is
    /// abandoned rather than joined.
    fn poll_player_loading(&mut self, ctx: &egui::Context) {
        let Some(load) = self.player_loading.take() else {
            return;
        };
        match poll_load(
            &load.rx,
            load.started,
            std::time::Instant::now(),
            PLAYER_OPEN_DEADLINE,
        ) {
            LoadPoll::Pending => {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
                self.player_loading = Some(load);
            }
            LoadPoll::Done(Ok(player)) => self.player = Some(player),
            LoadPoll::Done(Err(error)) => self.player_error = Some(error),
            LoadPoll::Lost => {
                self.player_error = Some(format!(
                    "opening `{}`: the player-open worker exited without a result",
                    load.path.display()
                ));
            }
            LoadPoll::Expired => {
                self.player_error = Some(format!(
                    "opening `{}` timed out after {} s: the daemon PCM socket did not answer its \
                     handshake; the worker is abandoned",
                    load.path.display(),
                    PLAYER_OPEN_DEADLINE.as_secs()
                ));
            }
        }
    }

    /// The transport window: open a FLAC, drive play/pause/stop/seek, and flip
    /// the daemon's level-matched A/B. Nothing here opens an audio device; the
    /// daemon renders on the target sink's clock.
    fn playback_window(&mut self, ctx: &egui::Context) {
        drain_host_stop(&mut self.host_stop, &mut self.host_stop_note);
        if self.host_stop.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if !self.player_open {
            return;
        }
        let mut open = self.player_open;
        let mut stop_host_clicked = false;
        egui::Window::new("Playback — daemon stream")
            .open(&mut open)
            .default_pos([300.0, 240.0])
            .default_size([620.0, 300.0])
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(
                        "Decodes in-process and streams over the daemon's PCM socket; the \
                         daemon paces the audio on the target sink's clock. This window never \
                         opens an audio device.",
                    )
                    .small(),
                );
                ui.separator();
                // The host lease: what this window started and may stop. A host
                // that was already serving is not ours, and the disabled button
                // says whose call stopping it is (design §1.4).
                ui.horizontal_wrapped(|ui| {
                    match self.audition.host_lease_description() {
                        Some(lease) => ui.weak(format!("audio host: {lease}")),
                        None => ui.weak(audition::AuditionRefusal::NotOwned.to_string()),
                    };
                    let stopping = self.host_stop.is_some();
                    if ui
                        .add_enabled(
                            self.audition.owns_host() && !stopping,
                            egui::Button::new("Stop audio host"),
                        )
                        .on_hover_text(
                            "Stops exactly the host this window started: the user service for a \
                             unit lease, the daemon's shutdown verb for a spawned child. Runs on \
                             a worker thread; the waits never block this window.",
                        )
                        .clicked()
                    {
                        stop_host_clicked = true;
                    }
                    if stopping {
                        ui.weak("stopping…");
                    }
                    if let Some(note) = &self.host_stop_note {
                        ui.weak(note);
                    }
                });
                let connected = self.ipc.is_connected();
                // One source enumeration per connection. A reconnecting client
                // asks again, so a restarted daemon with different assets is
                // never represented by the previous socket's list.
                if connected && !self.live_sources_requested {
                    self.ipc.list_sources();
                    self.live_sources_requested = true;
                } else if !connected {
                    self.live_sources_requested = false;
                }
                if !connected {
                    ui.weak(ab::LIVE_DAEMON_ABSENT);
                }
                ui.horizontal(|ui| {
                    // An open in flight disables both Open controls: the
                    // worker owns the connect/handshake and a second request
                    // would supersede it.
                    let idle = connected && self.player_loading.is_none();
                    #[cfg(feature = "native-dialogs")]
                    if ui
                        .add_enabled(idle, egui::Button::new("Open FLAC/WAV…"))
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("FLAC or WAV", &["flac", "wav"])
                            .set_title("Open a FLAC or WAV track")
                            .pick_file()
                    {
                        self.player_path_text = path.display().to_string();
                        self.open_track(path, ui.ctx());
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.player_path_text)
                            .desired_width(320.0)
                            .hint_text("/path/to/track.flac or track.wav"),
                    );
                    if ui.add_enabled(idle, egui::Button::new("Open")).clicked() {
                        let path = PathBuf::from(self.player_path_text.trim());
                        if path.is_file() {
                            self.open_track(path, ui.ctx());
                        } else {
                            self.player_error = Some(format!("`{}` is not a file", path.display()));
                        }
                    }
                });
                if let Some(error) = &self.player_error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                if let Some(load) = &self.player_loading {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.weak(format!(
                            "opening {} … (connect, handshake and probe run off this thread)",
                            widgets::short_path(&load.path, 56)
                        ));
                    });
                }
                let Some(player) = self.player.as_ref() else {
                    if self.player_loading.is_none() {
                        ui.weak("no track open");
                    }
                    return;
                };
                let track = self
                    .player_track
                    .as_ref()
                    .map(|path| widgets::short_path(path, 56))
                    .unwrap_or_default();
                let state = player.state();
                let state_text = match state {
                    playback::PlaybackState::Idle => "idle",
                    playback::PlaybackState::Playing => "playing",
                    playback::PlaybackState::Paused => "paused",
                    playback::PlaybackState::Stopped => "stopped",
                    playback::PlaybackState::Ended => "ended",
                    playback::PlaybackState::Failed => "failed",
                };
                let info = player.info();
                ui.horizontal(|ui| {
                    ui.monospace(track);
                    ui.weak(format!(
                        "· {state_text} · {} Hz · {} ch",
                        info.sample_rate, info.channels
                    ));
                });
                let duration = player.duration_seconds().unwrap_or(0.0);
                let playing = state == playback::PlaybackState::Playing;
                let usable = state != playback::PlaybackState::Failed;
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(usable && !playing, egui::Button::new("Play"))
                        .clicked()
                    {
                        player.play();
                    }
                    if ui
                        .add_enabled(playing, egui::Button::new("Pause"))
                        .clicked()
                    {
                        player.pause();
                    }
                    if ui.add_enabled(usable, egui::Button::new("Stop")).clicked() {
                        player.stop();
                    }
                    ui.monospace(format!(
                        "{:.1} / {:.1} s",
                        player.position_seconds(),
                        duration
                    ));
                });
                ui.horizontal(|ui| {
                    ui.label("seek (s)");
                    ui.add(
                        egui::DragValue::new(&mut self.player_seek_secs)
                            .speed(0.1)
                            .range(0.0..=(duration.max(1.0)) as f32),
                    );
                    if ui.button("Seek").clicked() {
                        player.seek(f64::from(self.player_seek_secs));
                    }
                    ui.weak("seek flushes the daemon's queue and re-bases the timeline");
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button("A/B")
                        .on_hover_text(
                            "Flip the daemon between A (binaural render) and B (dry, delayed, \
                             level-matched bypass). The automatic match refreshes every ~0.5 s; \
                             the manual trim is the slider in the A/B window.",
                        )
                        .clicked()
                    {
                        let side = playback::toggle_ab(&self.ipc);
                        self.status = format!("A/B → {}", side.label());
                    }
                    match self.live_state.as_ref() {
                        Some(state) => {
                            ui.weak(format!(
                                "A/B now {} · auto match {} · capture {} · playback {}",
                                state.ab_side.label(),
                                state.level_match_db.map_or_else(
                                    || "pending".to_string(),
                                    |db| format!("{db:+.2} dB")
                                ),
                                state.capture_state,
                                state.playback_state,
                            ));
                        }
                        None => {
                            ui.weak("daemon telemetry not received yet");
                        }
                    }
                });
                ui.separator();
                ui.strong("Live chain (applies while this track plays)");
                let sources = self.ipc.sources();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(connected, egui::Button::new("Refresh sources"))
                        .on_hover_text(
                            "Ask the daemon for its selectable rooms and heads \
                             (`list_sources`). The PCM session is not interrupted.",
                        )
                        .clicked()
                    {
                        self.ipc.list_sources();
                        self.live_sources_requested = true;
                    }
                    if let Some(active) = self.ipc.active_chain() {
                        ui.weak(format!(
                            "applied {} `{}` · generation {} · {} samples",
                            active.kind, active.id, active.generation, active.latency_samples
                        ));
                    } else if let Some(state) = &self.live_state {
                        ui.weak(format!(
                            "chain: {} · profile {} · output trim {:+.1} dB",
                            state.renderer, state.profile, state.output_gain_db
                        ));
                    } else {
                        ui.weak("no source list yet");
                    }
                });
                let rooms = sources
                    .as_ref()
                    .map(|sources| sources.rooms.clone())
                    .unwrap_or_default();
                let heads = sources
                    .as_ref()
                    .map(|sources| sources.heads.clone())
                    .unwrap_or_default();
                ui.horizontal_wrapped(|ui| {
                    ui.label("room");
                    egui::ComboBox::from_id_salt("live_room_combo")
                        .selected_text(if self.live_room.is_empty() {
                            "select a room".to_string()
                        } else {
                            self.live_room.clone()
                        })
                        .show_ui(ui, |ui| {
                            for room in &rooms {
                                ui.selectable_value(
                                    &mut self.live_room,
                                    room.id.clone(),
                                    format!("{} ({})", room.label, room.id),
                                );
                            }
                        });
                    let apply_room = ui
                        .add_enabled(
                            connected && !self.live_room.is_empty(),
                            egui::Button::new("Apply room"),
                        )
                        .on_hover_text(
                            "Rebuild the chain on this room while the track plays. The daemon \
                             rebuilds the renderer under its render mutex and the next block \
                             crossfades; a rebuild that would change latency is refused typed.",
                        );
                    if apply_room.clicked() {
                        self.ipc.set_room(&self.live_room);
                        self.status = format!("room → {} requested", self.live_room);
                    }
                    ui.label("head");
                    egui::ComboBox::from_id_salt("live_head_combo")
                        .selected_text(if self.live_head.is_empty() {
                            "select a head".to_string()
                        } else {
                            self.live_head.clone()
                        })
                        .show_ui(ui, |ui| {
                            for head in &heads {
                                ui.selectable_value(
                                    &mut self.live_head,
                                    head.id.clone(),
                                    format!("{} [{}]", head.id, head.kind),
                                );
                            }
                        });
                    let apply_head = ui
                        .add_enabled(
                            connected && !self.live_head.is_empty(),
                            egui::Button::new("Apply head"),
                        )
                        .on_hover_text(
                            "Rebuild the chain on this head while the track plays. Refused when \
                             the XTC canceller is paired to the current head or when the rebuild \
                             would change latency.",
                        );
                    if apply_head.clicked() {
                        self.ipc.set_head(&self.live_head);
                        self.status = format!("head → {} requested", self.live_head);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("output trim");
                    ui.add(
                        egui::Slider::new(&mut self.live_output_gain_db, -24.0..=24.0)
                            .step_by(0.5)
                            .fixed_decimals(1)
                            .suffix(" dB"),
                    )
                    .on_hover_text(
                        "Post-limiter programme trim. The daemon applies it on the next block, \
                         ramped across that block so it cannot click.",
                    );
                    if ui
                        .add_enabled(connected, egui::Button::new("Apply trim"))
                        .clicked()
                    {
                        let db = f64::from(self.live_output_gain_db);
                        self.ipc.set_output_gain_db(db);
                        self.status = format!("output trim → {db:+.1} dB requested");
                    }
                    if let Some(state) = &self.live_state {
                        ui.weak(format!("applied {:+.1} dB", state.output_gain_db));
                    }
                    ui.label("renderer");
                    egui::ComboBox::from_id_salt("live_renderer_combo")
                        .selected_text(self.live_renderer.clone())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.live_renderer,
                                "plus".to_string(),
                                "plus (Binaural)",
                            );
                        });
                    if ui
                        .add_enabled(connected, egui::Button::new("Apply renderer"))
                        .on_hover_text(
                            "Plus is the only renderer this build has; the daemon refuses any \
                             other id by name rather than pretending to rebuild.",
                        )
                        .clicked()
                    {
                        self.ipc.set_renderer(&self.live_renderer);
                        self.status = format!("renderer → {} requested", self.live_renderer);
                    }
                });
                // A refused live command belongs in the chrome, not only in
                // the log: the typed name and reason stay visible until the
                // next successful reply clears the latch.
                if let Some(line) = live_refusal_line(self.ipc.command_refusal().as_ref()) {
                    ui.colored_label(ui.visuals().error_fg_color, line);
                }
                if let Some(error) = player.error() {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
            });
        self.player_open = open;
        if stop_host_clicked {
            // A host stop ends the stream; stop the local sender first so the
            // player does not report a socket error against a host that is
            // already going down.
            if let Some(player) = self.player.as_ref() {
                player.stop();
            }
            self.host_stop_note = Some("stopping the audio host…".to_string());
            self.host_stop = Some(spawn_host_stop(&self.audition));
        }
        if self
            .player
            .as_ref()
            .is_some_and(|player| player.state() == playback::PlaybackState::Playing)
        {
            // The sender thread advances the position; repaint at ~10 Hz so the
            // clock and the Ended transition stay visible without busy-waiting.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn ab_window(&mut self, ctx: &egui::Context) {
        if !self.ab.open {
            return;
        }
        let mut open = self.ab.open;
        let mut start = false;
        let source = self.ab_source();
        let running = self.ab_running();
        let ready =
            self.caps().is_some() && source.is_some() && !running && !self.runner.is_running();
        let bad = egui::Color32::from_rgb(226, 120, 100);
        egui::Window::new("A/B — processed vs bypass")
            .open(&mut open)
            .default_pos([240.0, 180.0])
            .default_size([640.0, 480.0])
            .show(ctx, |ui| {
                ui.label(egui::RichText::new(ab::NO_PLAYBACK_NOTE).small());
                ui.separator();
                ui.strong("Live daemon (IPC)");
                if let Some(error) = self.ipc.command_error() {
                    // A refused command (e.g. `set_pose` while the tracker owns
                    // the pose) is latched until a later command succeeds.
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                if !self.ipc.is_connected() {
                    ui.weak(ab::LIVE_DAEMON_ABSENT);
                } else if let Some(state) = self.live_state.clone() {
                    let live = ab::LiveAb::find(Some(&state))
                        .expect("this branch already proved a snapshot exists");
                    let mut requested_side: Option<ipc::AbSide> = None;
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(
                                live.ab_side == ipc::AbSide::A,
                                "A  processed",
                            )
                            .clicked()
                        {
                            requested_side = Some(ipc::AbSide::A);
                        }
                        if ui
                            .selectable_label(
                                live.ab_side == ipc::AbSide::B,
                                "B  bypass (dry)",
                            )
                            .clicked()
                        {
                            requested_side = Some(ipc::AbSide::B);
                        }
                        ui.weak(live.ab_side.label());
                        ui.weak(format!(
                            "{} blocks · {} overruns · {} underruns",
                            live.blocks, live.overrun_frames, live.underrun_frames
                        ));
                    });
                    if let Some(side) = requested_side {
                        self.ipc.set_ab_side(side);
                    }

                    let max_gain = ipc::MAX_GAIN_DB as f32;
                    let mut gain = self.live_gain_db.unwrap_or(live.match_gain_db as f32);
                    if ui
                        .add(
                            egui::Slider::new(&mut gain, -max_gain..=max_gain)
                                .text("match trim (dB, added to the automatic match)"),
                        )
                        .changed()
                    {
                        self.live_gain_db = Some(gain);
                        if let Err(error) =
                            playback::set_match_gain_db(&self.ipc, f64::from(gain))
                        {
                            self.status = error;
                        }
                    }
                    ui.weak(match state.level_match_db {
                        Some(db) => format!(
                            "auto level match {db:+.2} dB · dry delay {} samples",
                            state.bypass_delay_samples
                        ),
                        None => format!(
                            "auto level match pending (needs 25 blocks of A) · dry delay {} samples",
                            state.bypass_delay_samples
                        ),
                    });

                    ui.separator();
                    match state.tracking.as_ref() {
                        Some(tracking) => {
                            let available = ipc::tracking_toggle_available(
                                Some(tracking),
                                self.ipc.is_connected(),
                            );
                            let mut enabled = tracking.enabled;
                            let toggle = ui.add_enabled(
                                available,
                                egui::Checkbox::new(&mut enabled, "OpenTrack tracking"),
                            );
                            if toggle.changed() {
                                // Gate at once: the daemon clears its staged pose
                                // mailbox on every toggle, so a manual pose must
                                // not race the tracker.
                                self.tracking_requested_at =
                                    enabled.then(std::time::Instant::now);
                                self.live_pose = None;
                                self.ipc
                                    .set_tracking(enabled, &tracking.addr, tracking.stale_ms);
                            }
                            toggle.on_hover_text(if available {
                                "Toggle the daemon's OpenTrack pump; the endpoint and stale \
                                 window are fixed at startup."
                            } else if !self.ipc.is_connected() {
                                "The control socket is not connected - check the daemon \
                                 before toggling tracking."
                            } else {
                                "No OpenTrack pump was bound at startup - restart \
                                 abras-pipewire with --tracking."
                            });
                            ui.weak(ipc::tracking_summary(tracking));
                            if let Some(error) = tracking.last_error.as_deref() {
                                ui.colored_label(
                                    ui.visuals().error_fg_color,
                                    format!("tracker: {error}"),
                                );
                            }
                        }
                        None => {
                            ui.weak("this daemon reports no tracking block");
                        }
                    }

                    let requested_on = self
                        .tracking_requested_at
                        .is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(2));
                    if ipc::tracking_owns_pose(state.tracking.as_ref(), requested_on) {
                        // The daemon refuses `set_pose` while its tracking flag
                        // is set; a manual pose and a tracked pose must never
                        // both be applied, so the sliders are not rendered.
                        self.live_pose = None;
                        ui.horizontal(|ui| {
                            ui.label("head pose");
                            ui.weak("the tracker owns the pose");
                        });
                    } else {
                        let mut pose = self.live_pose.unwrap_or(state.pose);
                        let mut pose_changed = false;
                        egui::Grid::new("live_head_pose")
                            .num_columns(2)
                            .show(ui, |ui| {
                                ui.label("head pose");
                                ui.horizontal(|ui| {
                                    pose_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut pose.yaw_deg, -180.0..=180.0)
                                                .text("yaw"),
                                        )
                                        .changed();
                                    pose_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut pose.pitch_deg, -90.0..=90.0)
                                                .text("pitch"),
                                        )
                                        .changed();
                                    pose_changed |= ui
                                        .add(
                                            egui::Slider::new(&mut pose.roll_deg, -180.0..=180.0)
                                                .text("roll"),
                                        )
                                        .changed();
                                });
                                ui.end_row();
                            });
                        if pose_changed {
                            self.live_pose = Some(pose);
                            self.ipc.set_pose(pose);
                        }
                    }

                    let level = |value: f64| match ab::peak_dbfs(value) {
                        Some(db) => format!("{db:+.1} dBFS"),
                        None => "silence".to_string(),
                    };
                    ui.horizontal(|ui| {
                        ui.monospace(format!(
                            "peak L {} / R {}",
                            level(live.peak_l),
                            level(live.peak_r)
                        ));
                        match live.integrated_lufs {
                            Some(lufs) => {
                                ui.monospace(format!("{lufs:+.1} LUFS"));
                            }
                            None => {
                                ui.weak("LUFS: not measured yet");
                            }
                        }
                        ui.monospace(format!(
                            "capture {} · playback {}",
                            state.capture_state, state.playback_state
                        ));
                    });
                } else {
                    ui.weak("connected — waiting for the first telemetry snapshot");
                }
                // A payload that fails to parse arrives while the socket is
                // still up, so this diagnostic is not gated on the connection:
                // the last good numbers above stay readable, labelled.
                if let Some(error) = self.ipc.error() {
                    ui.weak(error);
                }
                ui.separator();
                ui.horizontal(|ui| {
                    match &source {
                        Some(s) => {
                            ui.label("source:");
                            ui.monospace(widgets::short_path(s, 48));
                        }
                        None => {
                            ui.weak("no file — queue or render one first");
                        }
                    }
                    if ui
                        .add_enabled(ready, egui::Button::new("Render A/B"))
                        .on_hover_text(
                            "Renders A (current settings), B (mastering chain bypassed) and B at \
                             the measured match gain, then reports the residual.",
                        )
                        .clicked()
                    {
                        start = true;
                    }
                });
                if running {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("rendering both sides…");
                    });
                }
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [130.0, 44.0],
                            egui::SelectableLabel::new(
                                !self.ab.listening_to_bypass,
                                "A  processed",
                            ),
                        )
                        .clicked()
                    {
                        self.ab.listening_to_bypass = false;
                    }
                    if ui
                        .add_sized(
                            [130.0, 44.0],
                            egui::SelectableLabel::new(self.ab.listening_to_bypass, "B  bypass"),
                        )
                        .clicked()
                    {
                        self.ab.listening_to_bypass = true;
                    }
                    ui.weak("selects which rendered file to listen to");
                });
                match &self.ab.result {
                    None => {
                        ui.separator();
                        ui.weak("no A/B render yet");
                    }
                    Some(Err(e)) => {
                        ui.separator();
                        ui.colored_label(bad, e);
                    }
                    Some(Ok(r)) => {
                        ui.separator();
                        egui::Grid::new("ab_sides")
                            .num_columns(4)
                            .striped(true)
                            .show(ui, |ui| {
                                ui.strong("side");
                                ui.strong("integrated");
                                ui.strong("true peak");
                                ui.strong("file");
                                ui.end_row();
                                for (name, side) in
                                    [("A processed", &r.processed), ("B bypass", &r.bypass)]
                                {
                                    ui.label(name);
                                    ui.monospace(match side.lufs {
                                        Some(v) => format!("{v:+.2} LUFS"),
                                        None => "not available".to_string(),
                                    });
                                    ui.monospace(format!("{:+.2} dBTP", side.true_peak_dbtp));
                                    ui.monospace(widgets::short_path(&side.path, 36));
                                    ui.end_row();
                                }
                                if let Some(m) = &r.matched {
                                    ui.label("B matched");
                                    ui.monospace(match m.lufs {
                                        Some(v) => format!("{v:+.2} LUFS"),
                                        None => "not available".to_string(),
                                    });
                                    ui.monospace(format!("{:+.2} dBTP", m.true_peak_dbtp));
                                    ui.monospace(widgets::short_path(&m.path, 36));
                                    ui.end_row();
                                }
                            });
                        if ab::true_peak_warning(r.matched.as_ref()) {
                            let peak = r.matched.as_ref().map_or(f64::NAN, |m| m.true_peak_dbtp);
                            ui.colored_label(
                                bad,
                                format!(
                                    "warning: B (matched) true peak {peak:+.2} dBTP is above \
                                     0 dBTP — the F32 file does not clip, but playback through \
                                     an OS mixer can"
                                ),
                            );
                        }
                        ui.add_space(6.0);
                        match r.match_gain_db {
                            Some(g) => {
                                ui.label(format!(
                                    "measured match: {g:+.2} dB (A.integrated − B.integrated)"
                                ));
                            }
                            None => {
                                ui.weak(ab::MATCH_UNAVAILABLE);
                            }
                        }
                        match r.residual_db {
                            Some(res) => {
                                ui.label(format!(
                                    "residual after match: {res:+.3} dB (B matched − A)"
                                ));
                            }
                            None => {
                                ui.weak("residual: not available");
                            }
                        }
                        let listening = if self.ab.listening_to_bypass {
                            r.matched.as_ref().unwrap_or(&r.bypass)
                        } else {
                            &r.processed
                        };
                        ui.separator();
                        ui.label(if self.ab.listening_to_bypass {
                            "B (bypass, matched) — listen to:"
                        } else {
                            "A (processed) — listen to:"
                        });
                        ui.horizontal(|ui| {
                            ui.monospace(listening.path.display().to_string());
                            if ui.button("copy path").clicked() {
                                ui.ctx().copy_text(listening.path.display().to_string());
                            }
                        });
                    }
                }
            });
        self.ab.open = open;
        if start {
            self.start_ab(ctx);
        }
    }

    fn cuda_info(&self) -> hud::CudaInfo {
        let audit = self.cuda_audit.lock().ok();
        hud::CudaInfo {
            compiled_in: cuda_compiled_in(),
            device: self.cuda_hw.as_ref().map(|d| hud::DeviceInfo {
                name: d.name.clone(),
                sm_arch: d.sm_arch.clone(),
                cc: d.compute_capability,
            }),
            precision: self
                .settings
                .plus
                .cuda_tensor_precision
                .as_str()
                .to_string(),
            sass_running: audit.as_ref().is_some_and(|a| a.running),
            sass_ok: audit.as_ref().and_then(|a| a.ok),
            sass_lines: audit.as_ref().map(|a| a.lines.len()).unwrap_or(0),
            sass_zero_fma: audit
                .as_ref()
                .map(|a| a.ok == Some(true) && a.lines.iter().any(|l| l.contains("0 FMA"))),
        }
    }

    /// The live, non-render HUD inputs: stage records, the cochlea probe, the last
    /// A/B result and the personalizer posterior, all read from this session.
    /// Drain the IPC worker and ask for telemetry once the daemon answers.
    /// Every number kept here came from a snapshot; nothing is synthesised.
    fn poll_live(&mut self, ctx: &egui::Context) {
        let state = self.ipc.state();
        // A dropped socket clears the enable latch at once, even when a stale
        // snapshot is still cached: the 2 s expiry is a backstop, not the only
        // way out of a latch the daemon can no longer honor.
        self.tracking_requested_at = latch_after_poll(
            self.ipc.is_connected(),
            state.as_ref().and_then(|state| state.tracking.as_ref()),
            self.tracking_requested_at,
        );
        if let Some(state) = state {
            self.live_state = Some(state);
        }
        if self.ipc.is_connected() {
            if !self.live_subscribed {
                self.ipc.subscribe(20);
                self.ipc.request_state();
                self.live_subscribed = true;
            }
            // 10 fps is enough to read the live meters without waking the UI
            // for every telemetry push.
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        } else {
            self.live_subscribed = false;
        }
        // The audition backend follows whatever daemon this window is talking
        // to. This is a lock-and-compare on the UI thread; synthesis and the
        // PCM session stay on its worker.
        let rate = self
            .live_state
            .as_ref()
            .map_or(48_000, |state| state.sample_rate);
        self.audition
            .set_endpoint(self.daemon_path.clone(), self.ipc.is_connected(), rate);
        // ABX and the mic-free wizard synthesize their programs at this rate,
        // so a daemon at 44.1 kHz is not handed a 48 kHz program.
        self.abx.set_sample_rate(rate);
        self.hptf.set_sample_rate(rate);
        if let Some(error) = self.audition.take_error() {
            self.status = format!("A/B playback: {error}");
        }
    }

    /// Hand the current Hear-to-Hear candidate pair to the shared audition
    /// backend and remember which trial was played.
    ///
    /// The posterior update never depends on this succeeding: a refusal is
    /// stored as a one-line note under the panel and the loop keeps working.
    fn present_personalizer_pair(&mut self) {
        let (a, b) = self.personalizer.pair_params();
        let result = self.audition.present(AuditionPair::Anatomy { a, b });
        self.personalizer_presented = Some(self.personalizer.trial);
        self.personalizer_note = result.err().map(|refusal| refusal.to_string());
    }

    fn hud_live(&self) -> hud::Live {
        hud::Live {
            stages: hud::StageReport::from_summary(&abras_core::cuda_report::summary()),
            probe: hud::ProbeSlot::snapshot(&self.cochlea_probe),
            ab: self.ab.result.as_ref().map(|r| match r {
                Ok(report) => Ok(hud::AbSummary::from_report(report)),
                Err(e) => Err(e.clone()),
            }),
            personalizer: Some(hud::PersonalizerSummary::from_session(&self.personalizer)),
            daemon: live_daemon_for_hud(self.ipc.is_connected(), self.live_state.clone()),
        }
    }

    /// The telemetry HUD as its own OS window — a deferred egui viewport, so it
    /// can be moved to a second screen instead of covering the app. The viewport
    /// closure cannot touch `self`, so a close request is reported through
    /// `hud_close` and clears the toggle on the next frame.
    fn hud_window(&mut self, ctx: &egui::Context) {
        self.show_hud = hud_after_close_request(self.show_hud, &self.hud_close);
        if !self.show_hud {
            return;
        }
        let cuda = self.cuda_info();
        let live = self.hud_live();
        let view = self.last_report.as_ref().map(hud::ReportView::from_report);
        let entries = hud::rows(view.as_ref(), &self.settings.plus.atmosphere, &cuda, &live);
        let closed = self.hud_close.clone();
        let bad = egui::Color32::from_rgb(226, 120, 100);
        ctx.show_viewport_deferred(
            egui::ViewportId::from_hash_of("abras-hud"),
            egui::ViewportBuilder::default()
                .with_title("HUD — telemetry")
                .with_inner_size([660.0, 580.0])
                .with_min_inner_size([420.0, 260.0]),
            move |ctx, _class| {
                if ctx.input(|i| i.viewport().close_requested()) {
                    closed.store(true, Ordering::SeqCst);
                }
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.weak(
                        "Each value says where it came from. A metric that does not exist on \
                         this path says so instead of showing a number.",
                    );
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for entry in &entries {
                                match entry {
                                    hud::Entry::Section(name) => {
                                        ui.add_space(6.0);
                                        ui.label(egui::RichText::new(*name).strong());
                                    }
                                    hud::Entry::Row(row) => {
                                        ui.horizontal(|ui| {
                                            ui.add_sized(
                                                [190.0, 16.0],
                                                egui::Label::new(row.label).truncate(),
                                            );
                                            if row.source.is_unavailable() {
                                                ui.colored_label(bad, row.value.as_str());
                                            } else {
                                                ui.monospace(row.value.as_str());
                                            }
                                            if row.freshness.is_empty() {
                                                ui.weak(format!("· {}", row.source.label()));
                                            } else {
                                                ui.weak(format!(
                                                    "· {} · {}",
                                                    row.source.label(),
                                                    row.freshness
                                                ));
                                            }
                                        });
                                    }
                                }
                            }
                        });
                });
            },
        );
    }

    // ---- actions -----------------------------------------------------------

    /// Open a native Windows/Linux/macOS OS file/folder dialog on a background
    /// thread so the UI never blocks; falls back to the in-app browser when built
    /// with `--no-default-features`.
    fn open_picker(&mut self, ctx: &egui::Context, target: PickTarget, mode: Mode) {
        #[cfg(feature = "native-dialogs")]
        {
            let tx = self.runner.sender();
            let ctx = ctx.clone();
            let start_dir: Option<PathBuf> = match target {
                PickTarget::OutDir if self.settings.out_dir.is_dir() => {
                    Some(self.settings.out_dir.clone())
                }
                PickTarget::Ir => self
                    .settings
                    .ir_file
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::RoomJson => self
                    .settings
                    .room_json
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::HeadMesh => self
                    .settings
                    .head_mesh
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::Sofa => self
                    .settings
                    .sofa
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::HutubsCsv => self
                    .settings
                    .hutubs_csv
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::ScanBurst => self
                    .settings
                    .scan_burst
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::ScanRefOpcodes => self
                    .settings
                    .scan_ref_opcodes
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::ScanOut | PickTarget::ScanSofaOut => self
                    .settings
                    .scan_out
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::ScanSofaOutDir => self
                    .settings
                    .scan_sofa_out_dir
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::EarLeftBurst => self
                    .settings
                    .ear_left_burst
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::EarRightBurst => self
                    .settings
                    .ear_right_burst
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                PickTarget::EarLeftLandmarks | PickTarget::EarRightLandmarks => self
                    .settings
                    .ear_left_landmarks
                    .parent()
                    .filter(|p| p.is_dir())
                    .map(PathBuf::from),
                _ => None,
            };
            std::thread::spawn(move || {
                let mut dlg = rfd::FileDialog::new();
                if let Some(dir) = start_dir {
                    dlg = dlg.set_directory(dir);
                }
                let paths: Vec<PathBuf> = match (target, mode) {
                    (PickTarget::Queue, Mode::AudioFile) => dlg
                        .set_title("Add audio files to queue")
                        .add_filter(
                            "Audio / Media",
                            &[
                                "mka", "mkv", "wav", "flac", "ac3", "eac3", "dts", "m4a", "mp4",
                                "ogg", "opus", "wv", "aiff", "aif", "caf",
                            ],
                        )
                        .add_filter("All files", &["*"])
                        .pick_files()
                        .unwrap_or_default(),
                    (_, Mode::Dir) => dlg
                        .set_title(match target {
                            PickTarget::OutDir => "Choose output folder",
                            PickTarget::ScanBurst => "Choose v7.0 RAW10 burst folder",
                            PickTarget::EarLeftBurst => "Choose left-ear v7.0 burst folder",
                            PickTarget::EarRightBurst => "Choose right-ear v7.0 burst folder",
                            _ => "Add folder to queue",
                        })
                        .pick_folder()
                        .into_iter()
                        .collect(),
                    (PickTarget::Ir, _) => dlg
                        .set_title("Choose impulse response")
                        .add_filter("Impulse Response / Audio", &["wav", "flac", "aiff", "aif"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::RoomJson, _) => dlg
                        .set_title("Choose custom 3D room JSON")
                        .add_filter("Room Geometry JSON", &["json"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::HeadMesh, _) => dlg
                        .set_title("Choose 3D head/pinna mesh (.obj or .ply)")
                        .add_filter("Head Mesh (OBJ / PLY)", &["obj", "ply"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::Sofa, _) => dlg
                        .set_title("Choose measured SOFA head (AES69 SimpleFreeFieldHRIR)")
                        .add_filter("SOFA HRIR", &["sofa"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::HutubsCsv, _) => dlg
                        .set_title("Choose HUTUBS AntrhopometricMeasures.csv")
                        .add_filter("CSV", &["csv"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::ScanRefOpcodes, _) => dlg
                        .set_title("Choose factory optical calibration DNG")
                        .add_filter("DNG", &["dng"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::ScanOut, _) => dlg
                        .set_title("Save scan output mesh as")
                        .add_filter("Wavefront OBJ", &["obj"])
                        .set_file_name("head.obj")
                        .save_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::ScanSofaOut, _) => dlg
                        .set_title("Save matched-subject SOFA as")
                        .add_filter("SOFA HRIR", &["sofa"])
                        .set_file_name("head.sofa")
                        .save_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::ScanSofaOutDir, _) => dlg
                        .set_title("Choose the ranked-sofa export folder")
                        .pick_folder()
                        .into_iter()
                        .collect(),
                    (PickTarget::EarLeftLandmarks, _) => dlg
                        .set_title("Choose the left-ear landmark seed JSON")
                        .add_filter("Ear landmark seeds", &["json"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    (PickTarget::EarRightLandmarks, _) => dlg
                        .set_title("Choose the right-ear landmark seed JSON")
                        .add_filter("Ear landmark seeds", &["json"])
                        .add_filter("All files", &["*"])
                        .pick_file()
                        .into_iter()
                        .collect(),
                    _ => dlg.pick_files().unwrap_or_default(),
                };
                if !paths.is_empty() {
                    let _ = tx.send(Event::Picked { target, paths });
                    ctx.request_repaint();
                }
            });
        }
        #[cfg(not(feature = "native-dialogs"))]
        {
            let _ = ctx;
            self.open_in_app_picker(target, mode);
        }
    }

    fn open_in_app_picker(&mut self, target: PickTarget, mode: Mode) {
        self.pick = Some(target);
        self.browser.mode = mode;
        match target {
            PickTarget::Queue => self.browser.set_single(None),
            PickTarget::Ir => self.browser.set_single(Some(self.settings.ir_file.clone())),
            PickTarget::RoomJson => self
                .browser
                .set_single(Some(self.settings.room_json.clone())),
            PickTarget::HeadMesh => self
                .browser
                .set_single(Some(self.settings.head_mesh.clone())),
            PickTarget::Sofa => self.browser.set_single(Some(self.settings.sofa.clone())),
            PickTarget::HutubsCsv => self
                .browser
                .set_single(Some(self.settings.hutubs_csv.clone())),
            PickTarget::ScanBurst => self
                .browser
                .set_single(Some(self.settings.scan_burst.clone())),
            PickTarget::ScanRefOpcodes => self
                .browser
                .set_single(Some(self.settings.scan_ref_opcodes.clone())),
            PickTarget::ScanOut => self
                .browser
                .set_single(Some(self.settings.scan_out.clone())),
            PickTarget::ScanSofaOut => self
                .browser
                .set_single(Some(self.settings.scan_sofa_out.clone())),
            PickTarget::ScanSofaOutDir => self
                .browser
                .set_single(Some(self.settings.scan_sofa_out_dir.clone())),
            PickTarget::EarLeftBurst => self
                .browser
                .set_single(Some(self.settings.ear_left_burst.clone())),
            PickTarget::EarRightBurst => self
                .browser
                .set_single(Some(self.settings.ear_right_burst.clone())),
            PickTarget::EarLeftLandmarks => self
                .browser
                .set_single(Some(self.settings.ear_left_landmarks.clone())),
            PickTarget::EarRightLandmarks => self
                .browser
                .set_single(Some(self.settings.ear_right_landmarks.clone())),
            PickTarget::OutDir => {}
        }
    }

    fn apply_picked(&mut self, target: PickTarget, paths: Vec<PathBuf>, verb: &str) {
        // A running render owns `self.queue`: its worker reports row state by
        // index, so replacing the list mid-run would land those updates on rows
        // it never rendered. The drag-and-drop path already refuses with a
        // message; the picker paths must fail the same way instead of silently
        // discarding the result or clobbering the live rows.
        if !picked_change_may_replace_the_queue(self.runner.is_running(), target) {
            self.push_log(
                Level::Warn,
                match target {
                    PickTarget::OutDir => {
                        "ignored the output folder change while a render is already running"
                    }
                    _ => "ignored the picked files while a render is already running",
                },
            );
            return;
        }
        match target {
            PickTarget::Queue => {
                let mut added = 0usize;
                for path in paths {
                    if !self.settings.inputs.contains(&path) {
                        self.settings.inputs.push(path);
                        added += 1;
                    }
                }
                if added > 0 {
                    self.push_log(
                        Level::Info,
                        format!(
                            "{verb} {added} {} to the queue",
                            if added == 1 { "item" } else { "items" }
                        ),
                    );
                }
            }
            PickTarget::OutDir => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.use_out_dir = true;
                    self.out_dir_text = path.display().to_string();
                    self.settings.out_dir = path;
                }
            }
            PickTarget::Ir => {
                if let Some(path) = paths.into_iter().next() {
                    self.ir_file_text = path.display().to_string();
                    self.settings.ir_file = path;
                }
            }
            PickTarget::RoomJson => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.use_room_json = true;
                    self.room_json_text = path.display().to_string();
                    self.settings.room_json = path;
                }
            }
            PickTarget::HeadMesh => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.use_head_mesh = true;
                    self.head_mesh_text = path.display().to_string();
                    self.settings.head_mesh = path;
                }
            }
            PickTarget::Sofa => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.use_sofa = true;
                    self.settings.sofa = path;
                }
            }
            PickTarget::HutubsCsv => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.hutubs_csv = path;
                }
            }
            PickTarget::ScanBurst => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.scan_burst = path;
                }
            }
            PickTarget::ScanRefOpcodes => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.scan_ref_opcodes = path;
                }
            }
            PickTarget::ScanOut => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.scan_out = path;
                }
            }
            PickTarget::ScanSofaOut => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.scan_sofa_out = path;
                }
            }
            PickTarget::ScanSofaOutDir => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.scan_sofa_out_dir = path;
                }
            }
            PickTarget::EarLeftBurst => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.ear_left_burst = path;
                    self.settings.use_ear_graft = true;
                }
            }
            PickTarget::EarRightBurst => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.ear_right_burst = path;
                    self.settings.use_ear_graft = true;
                }
            }
            PickTarget::EarLeftLandmarks => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.ear_left_landmarks = path;
                    self.settings.use_ear_graft = true;
                    self.check_landmark_seed("left");
                }
            }
            PickTarget::EarRightLandmarks => {
                if let Some(path) = paths.into_iter().next() {
                    self.settings.ear_right_landmarks = path;
                    self.settings.use_ear_graft = true;
                    self.check_landmark_seed("right");
                }
            }
        }
        if matches!(target, PickTarget::Queue | PickTarget::OutDir) {
            self.rebuild_queue();
        }
    }

    /// Handle OS drag-and-drop of audio files or folders onto the window.
    fn handle_drops(&mut self, ctx: &egui::Context) {
        let running = self.runner.is_running();
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovering {
            let rect = ctx.screen_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop-overlay"),
            ));
            painter.rect_filled(
                rect,
                0.0,
                egui::Color32::from_rgba_unmultiplied(12, 18, 28, 190),
            );
            let inner = rect.shrink(28.0);
            let accent = if running {
                egui::Color32::from_rgb(226, 140, 90)
            } else {
                egui::Color32::from_rgb(76, 194, 232)
            };
            painter.rect_stroke(
                inner,
                12.0,
                egui::Stroke::new(2.0_f32, accent),
                egui::StrokeKind::Inside,
            );
            let msg = if running {
                "Render in progress — wait or cancel before dropping files"
            } else {
                "Drop audio files or folders to add to queue"
            };
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(20.0),
                egui::Color32::WHITE,
            );
        }

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            if running {
                self.push_log(
                    Level::Warn,
                    "ignored dropped files while a render is already running",
                );
            } else {
                self.apply_picked(PickTarget::Queue, dropped, "dropped");
            }
        }
    }

    /// Discover the queue on a worker thread.
    ///
    /// `batch::discover` walks folders and stats every candidate output; on a large
    /// library that is long enough to freeze a frame, so the walk happens off the UI
    /// thread and the result is applied by `poll_queue_scan`. A newer call bumps the
    /// generation, and a stale result is discarded rather than overwriting it.
    fn rebuild_queue(&mut self) {
        let cfg = self.settings.batch_cfg();
        let ext = cfg.render.out.format.extension().to_string();
        self.queue_generation += 1;
        let generation = self.queue_generation;
        let slot = Arc::clone(&self.queue_scan);
        let ctx = self.egui_ctx.clone();
        self.status = "scanning inputs…".to_string();
        std::thread::spawn(move || {
            let items = batch::discover(&cfg.inputs, cfg.out_dir.as_deref(), &ext, cfg.recursive);
            let rows: Vec<Row> = items
                .iter()
                .map(|i| Row {
                    src: i.src.clone(),
                    dst: i.dst.clone(),
                    phase: i.phase,
                    note: String::new(),
                    collision: i.note.clone().unwrap_or_default(),
                    atmos: initial_atmos_mark(&i.src),
                })
                .collect();
            let skipped = rows.iter().filter(|r| r.phase == Phase::Skipped).count();
            if let Ok(mut s) = slot.lock() {
                *s = Some(QueueScanOut {
                    generation,
                    rows,
                    skipped,
                });
            }
            ctx.request_repaint();
        });
    }

    /// Apply a finished background queue discovery pass, if it is still current
    /// and no render owns the queue.
    fn poll_queue_scan(&mut self) {
        let out = self.queue_scan.lock().ok().and_then(|mut s| s.take());
        let Some(out) = out else { return };
        if !a_scan_result_may_replace_the_queue(
            self.runner.is_running(),
            out.generation == self.queue_generation,
        ) {
            return;
        }
        self.queue = out.rows;
        self.status = format!(
            "{} file(s) queued{}",
            self.queue.len(),
            if out.skipped > 0 {
                format!(", {} already have output", out.skipped)
            } else {
                String::new()
            }
        );
    }

    /// Copy finished TrueHD probe verdicts onto the queue rows.
    fn apply_atmos_marks(&mut self) {
        if self.queue.is_empty() {
            return;
        }
        let Ok(map) = self.atmos_probes.lock() else {
            return;
        };
        for row in &mut self.queue {
            if row.atmos == AtmosMark::Pending
                && let Some(mark) = atmos_cached_mark(&map, &row.src)
            {
                row.atmos = mark;
            }
        }
    }

    /// Probe every not-yet-answered TrueHD/MLP candidate once, on a single
    /// background thread. Never on the UI thread and never per frame: the
    /// result map dedupes paths, `atmos_probing` admits one pass at a time,
    /// and a verdict is only reused while the file's stamp is unchanged.
    fn kick_atmos_probe(&mut self) {
        let mut wanted: Vec<(PathBuf, Option<AtmosStamp>)> = Vec::new();
        {
            let Ok(map) = self.atmos_probes.lock() else {
                return;
            };
            for row in &self.queue {
                if row.atmos == AtmosMark::Pending && atmos_cached_mark(&map, &row.src).is_none() {
                    wanted.push((row.src.clone(), atmos_stamp(&row.src)));
                }
            }
        }
        if wanted.is_empty() || self.atmos_probing.swap(true, Ordering::SeqCst) {
            return;
        }
        let probes = Arc::clone(&self.atmos_probes);
        let probing = Arc::clone(&self.atmos_probing);
        let ctx = self.egui_ctx.clone();
        let ffprobe = self.tools.ffprobe.clone();
        let spawned = std::thread::Builder::new()
            .name("atmos-probe".to_string())
            .spawn(move || {
                let _guard = AtmosProbeGuard(probing);
                for (path, stamp) in wanted {
                    let mark = probe_truehd(&ffprobe, &path);
                    if let Ok(mut map) = probes.lock() {
                        map.insert(path, (stamp, mark));
                    }
                    ctx.request_repaint();
                }
            });
        // A thread the OS refuses to create must not leave the latch set:
        // every later candidate would wait on a worker that never started.
        if spawned.is_err() {
            self.atmos_probing.store(false, Ordering::SeqCst);
        }
    }

    /// Rank the HUTUBS anthropometric table from the measured head values.
    ///
    /// Mirrors the CLI: column `x16` (circumference) at weight 3.0 and column `x1`
    /// (width) at weight 2.5, with the two dummy heads excluded. The table is a
    /// local CSV of ~100 rows, so the read runs inline; there is no file dialog or
    /// subprocess to stall a frame.
    fn rank_hutubs(&mut self) {
        let csv = self.settings.hutubs_csv.clone();
        let mut terms: Vec<MatchTerm> = Vec::new();
        let result = (|| -> Result<Vec<(u32, f64)>, String> {
            if csv.as_os_str().is_empty() {
                return Err("choose the HUTUBS AntrhopometricMeasures.csv first".to_string());
            }
            if self.settings.use_head_circ {
                let v = self.settings.head_circ_cm;
                if !(30.0..=80.0).contains(&v) {
                    return Err(format!(
                        "head circumference {v} cm is outside the plausible adult range \
                         30–80 cm; if the tape read millimetres, divide by 10"
                    ));
                }
                terms.push(MatchTerm {
                    column: "x16",
                    target: v,
                    weight: 3.0,
                });
            }
            if self.settings.use_head_width {
                let v = self.settings.head_width_cm;
                if !(8.0..=30.0).contains(&v) {
                    return Err(format!(
                        "head width {v} cm is outside the plausible adult range 8–30 cm; if \
                         the tape read millimetres, divide by 10"
                    ));
                }
                terms.push(MatchTerm {
                    column: "x1",
                    target: v,
                    weight: 2.5,
                });
            }
            if terms.is_empty() {
                return Err(
                    "the HUTUBS match needs at least head circumference or head width".to_string(),
                );
            }
            let profile = MatchProfile::new(terms).map_err(|e| e.to_string())?;
            let table = AnthropometryTable::from_path(&csv)
                .map_err(|e| format!("cannot parse `{}`: {e}", csv.display()))?;
            let hits = table
                .rank(&profile, &HUTUBS_DUMMY_IDS, 6)
                .map_err(|e| e.to_string())?;
            Ok(hits
                .into_iter()
                .map(|h| (h.subject_id, h.distance))
                .collect())
        })();
        self.hutubs_rank = Some(result);
    }

    /// Validate one imported landmark seed file and report the result.
    ///
    /// The seeds are manual UV clicks; there is no detector, so this check is the
    /// only thing standing between a typo and a 10x-wrong graft input.
    fn check_landmark_seed(&mut self, side: &str) {
        let path = if side == "left" {
            self.settings.ear_left_landmarks.clone()
        } else {
            self.settings.ear_right_landmarks.clone()
        };
        match Settings::validate_landmark_seeds(&path, side) {
            Ok(seeds) => {
                let msg = format!(
                    "{side} ear: {}/11 normalized landmark seeds validated from `{}`",
                    seeds.len(),
                    path.display()
                );
                self.ear_landmark_status = Some(msg.clone());
                self.push_log(Level::Info, msg);
            }
            Err(e) => {
                self.ear_landmark_status = Some(e.clone());
                self.push_log(Level::Error, e);
            }
        }
    }

    /// Write an editable landmark seed template for one ear.
    fn export_landmark_template(&mut self, side: &str) {
        let path = self
            .settings
            .profile_dir
            .join(format!("{side}-ear-landmarks.json"));
        match write_landmark_template(&path, side) {
            Ok(()) => {
                let msg = format!(
                    "wrote the {side}-ear landmark template to `{}` — replace each [0.5,0.5] \
                     with the frame-0 pixel pair in EAR_LANDMARK_NAMES order",
                    path.display()
                );
                self.ear_landmark_status = Some(msg.clone());
                self.push_log(Level::Info, msg);
            }
            Err(e) => {
                self.ear_landmark_status = Some(e.clone());
                self.push_log(Level::Error, e);
            }
        }
    }

    /// Start a profile bake on a worker thread.
    fn start_bake(&mut self) {
        let settings = self.settings.clone();
        let name = self.settings.profile_name.trim().to_string();
        let hutubs = self.hutubs_match;
        let slot = Arc::clone(&self.bake);
        let ctx = self.egui_ctx.clone();
        if let Ok(mut b) = slot.lock() {
            b.running = true;
            b.ok = None;
            b.lines = vec![format!(
                "baking `{name}` into {}",
                settings.profile_dir.display()
            )];
        }
        std::thread::spawn(move || {
            let (ok, lines) = bake_profile(&settings, &name, hutubs);
            if let Ok(mut b) = slot.lock() {
                b.running = false;
                b.ok = Some(ok);
                b.lines = lines;
            }
            ctx.request_repaint();
        });
        self.profiles_dirty = true;
    }

    /// Apply the chooser's pick. Easy opens the wizard module (which owns its
    /// own window and its own failure reporting); live playback enters the
    /// Advanced shell with the daemon Playback window open. Navigation only:
    /// no second wizard and no second playback UI live here.
    fn mode_pick(&mut self, pick: StartPick) {
        mode_pick(
            pick,
            &mut self.mode_chosen,
            &mut self.easy_ui.open,
            &mut self.player_open,
        );
    }

    /// Draw the first-frame chooser instead of the Advanced shell.
    fn mode_chooser_frame(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.centered_and_justified(|ui| {
                ui.weak("Choose a mode to start.");
            });
        });
        if let Some(pick) = mode_chooser(ctx) {
            self.mode_pick(pick);
        }
    }

    /// Make the daemon controls follow the Easy wizard's audition daemon while
    /// it has a ready socket, and return to the default socket when it stops.
    /// The client reconnects on its own worker thread; the *old* client is
    /// detached rather than joined, because its worker can be blocked in a
    /// connect with no timeout and this runs on the egui thread. The player is
    /// dropped on a change because an open stream still points at the old
    /// daemon's PCM socket.
    fn sync_playback_socket(&mut self) {
        let slot = self.easy_ui.audition_socket();
        match playback_socket_decision(self.playback_socket.as_deref(), slot.as_deref()) {
            PlaybackSocketDecision::Keep => {}
            PlaybackSocketDecision::Audition(path) => {
                let old = std::mem::replace(&mut self.ipc, ipc::Client::connect(&path));
                old.detach();
                self.daemon_path = Some(path.clone());
                self.playback_socket = Some(path);
                self.forget_live_state();
                self.player = None;
            }
            PlaybackSocketDecision::Default => {
                let old = std::mem::replace(&mut self.ipc, ipc::Client::connect_default());
                old.detach();
                self.daemon_path = ipc::resolve_socket_path(
                    std::env::args_os().skip(1),
                    std::env::var_os(ipc::SOCKET_ENV),
                );
                self.playback_socket = None;
                self.forget_live_state();
                self.player = None;
            }
        }
    }

    /// Drop the live snapshot/subscription state: a new client must subscribe
    /// afresh, and the old daemon's counters are not a reading of the new one.
    fn forget_live_state(&mut self) {
        self.live_subscribed = false;
        self.live_state = None;
        self.live_gain_db = None;
        self.live_pose = None;
    }

    /// Kick the one-shot startup dependency scan. The latch admits exactly one
    /// worker for the session; the probes run off the UI thread and the report
    /// lands in a slot the window reads without blocking.
    fn kick_health_scan(&mut self, ctx: &egui::Context) {
        if self.health_started {
            return;
        }
        self.health_started = true;
        let slot = Arc::clone(&self.health);
        let out = self.settings.out_dir.clone();
        let profile = self.settings.profile_dir.clone();
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("dep-health".to_string())
            .spawn(move || {
                let facts = scan_dependencies(&out, &profile);
                if let Ok(mut slot) = slot.lock() {
                    *slot = HealthSlot::Report(dependency_report(&facts));
                }
                ctx.request_repaint();
            });
        if spawned.is_err() {
            // No worker: say so. An empty report would be indistinguishable
            // from a host where every check passed.
            if let Ok(mut slot) = self.health.lock() {
                *slot = HealthSlot::Unavailable(
                    "the startup scanner could not start a worker thread".to_string(),
                );
            }
        }
    }

    /// The startup scan's summary: a small dismissible notice plus a detail
    /// window per missing piece. Never a blocking modal, and nothing here
    /// spawns anything (the scan already ran once).
    fn health_window(&mut self, ctx: &egui::Context) {
        if self.health_dismissed {
            return;
        }
        let notice = {
            let Ok(slot) = self.health.lock() else {
                return;
            };
            health_notice(&slot)
        };
        let missing = match notice {
            HealthNotice::Pending => return,
            HealthNotice::Missing(missing) => missing,
            HealthNotice::Unavailable(why) => {
                egui::Area::new(egui::Id::new("health-notice"))
                    .anchor(egui::Align2::LEFT_TOP, egui::vec2(8.0, 8.0))
                    .show(ctx, |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| {
                            if ui
                                .button("⚠ startup checks unavailable — details")
                                .clicked()
                            {
                                self.health_open = true;
                            }
                        });
                    });
                if self.health_open {
                    let mut open = true;
                    egui::Window::new("Startup checks — unavailable")
                        .open(&mut open)
                        .default_size([480.0, 160.0])
                        .show(ctx, |ui| {
                            ui.label(&why);
                            ui.label(
                                "The app is fully usable; only the one-shot startup check is \
                                 missing.",
                            );
                            if ui.button("Dismiss").clicked() {
                                self.health_dismissed = true;
                                self.health_open = false;
                            }
                        });
                    if !open {
                        self.health_open = false;
                    }
                }
                return;
            }
        };
        if missing.is_empty() {
            return;
        }
        egui::Area::new(egui::Id::new("health-notice"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(8.0, 8.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    if ui
                        .button(format!(
                            "⚠ {} startup check(s) failed — details",
                            missing.len()
                        ))
                        .clicked()
                    {
                        self.health_open = true;
                    }
                });
            });
        if !self.health_open {
            return;
        }
        let mut open = true;
        egui::Window::new("Startup checks — missing dependencies")
            .open(&mut open)
            .default_size([560.0, 320.0])
            .show(ctx, |ui| {
                for d in &missing {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong(d.name);
                        ui.label(format!("— {}", d.affects));
                    });
                    if d.url.starts_with("https://") {
                        ui.hyperlink_to(d.url, d.url);
                    } else if !d.url.is_empty() {
                        ui.hyperlink_to(d.url, project_doc_url(d.url));
                    }
                    ui.separator();
                }
                if ui.button("Dismiss").clicked() {
                    self.health_dismissed = true;
                    self.health_open = false;
                }
            });
        if !open {
            self.health_open = false;
        }
    }

    /// The config file the top-bar buttons read and write: next to the baked
    /// profiles, so a session's settings travel with its profile store.
    fn config_path(&self) -> PathBuf {
        self.settings.profile_dir.join("abras-config.json")
    }

    /// Load the persisted config. `Settings::load_config` starts from defaults,
    /// so the fields the format deliberately does not carry — the queue's
    /// source list, its destination mode and folder, recursion, and the worker
    /// count — are restored from the live session. The rendered rows are
    /// derived from `settings.inputs`, so the queue survives the load instead
    /// of being emptied by the next discovery pass.
    fn load_config_file(&mut self) {
        let path = self.config_path();
        let base_dir = path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .to_path_buf();
        match Settings::load_config(&path, &base_dir) {
            Ok(mut loaded) => {
                restore_session_settings(&mut loaded, &self.settings);
                self.settings = loaded;
                sync_asset_texts(
                    &self.settings,
                    &mut self.out_dir_text,
                    &mut self.ir_file_text,
                    &mut self.room_json_text,
                    &mut self.head_mesh_text,
                );
                self.tab = Tab::Engine;
                self.push_log(Level::Info, format!("loaded config `{}`", path.display()));
                self.status = format!("loaded config {}", path.display());
            }
            Err(e) => {
                self.push_log(Level::Error, format!("config load failed: {e}"));
                self.status = "config load failed".to_string();
            }
        }
    }

    /// Read and apply a baked profile sidecar. `false` means nothing changed:
    /// the reason is in the log, and callers that chain an action (render the
    /// queue, show details) must not run it against the previous profile.
    fn load_profile(&mut self, path: &std::path::Path) -> bool {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                self.push_log(
                    Level::Error,
                    format!("cannot read profile `{}`: {e}", path.display()),
                );
                return false;
            }
        };
        let value: serde_json::Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                self.push_log(
                    Level::Error,
                    format!("`{}` is not valid JSON: {e}", path.display()),
                );
                return false;
            }
        };
        let base_dir = path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .to_path_buf();
        match self.settings.apply_profile_json(&value, &base_dir) {
            Ok(note) => {
                // The sidecar is authoritative about its own name: the panel's
                // previous text is not the name of the file just loaded.
                let name = profile_display_name(&value, path);
                self.settings.profile_name = name.clone();
                // The sidecar replaces room/head/IR paths wholesale; the
                // Engine page must not keep showing the previous session's.
                sync_asset_texts(
                    &self.settings,
                    &mut self.out_dir_text,
                    &mut self.ir_file_text,
                    &mut self.room_json_text,
                    &mut self.head_mesh_text,
                );
                // The sidecar's engine.mode is authoritative: never force 3D.
                // The engine page follows the mode it just loaded, so the
                // operator lands on the page that owns the loaded settings
                // (Normal, or the 3D personalization page).
                self.tab = Tab::Engine;
                let line = format!(
                    "loaded profile `{name}`: engine {}, room {}{}",
                    self.settings.engine.label(),
                    self.settings.room.label(),
                    if note.is_empty() {
                        String::new()
                    } else {
                        format!(" · {note}")
                    }
                );
                self.push_log(Level::Info, line);
                true
            }
            Err(e) => {
                self.push_log(Level::Error, format!("`{}`: {e}", path.display()));
                false
            }
        }
    }

    /// Load an `abras-profile/2` sidecar from an arbitrary path (G5).
    ///
    /// This is the folder list's own [`App::load_profile`] — same reader, same
    /// hash-verified `apply_profile_json`, same all-or-nothing refusal. The only
    /// difference is where the path came from.
    fn load_profile_path(&mut self, path: &std::path::Path) -> bool {
        if path.as_os_str().is_empty() {
            self.status = "choose a profile sidecar first".to_string();
            return false;
        }
        if !path.is_file() {
            let message = format!("`{}` is not a profile sidecar", path.display());
            self.push_log(Level::Error, message.clone());
            self.status = "profile load failed".to_string();
            return false;
        }
        self.load_profile(path)
    }

    /// Write the panel as an `abras-profile/2` sidecar at an arbitrary path
    /// (G5), through the same `profile_json` writer a Bake uses.
    fn save_profile_path(&mut self, path: &std::path::Path) {
        if path.as_os_str().is_empty() {
            self.status = "choose a sidecar path first".to_string();
            return;
        }
        match save_profile_to(&self.settings, path) {
            Ok(()) => {
                self.push_log(
                    Level::Info,
                    format!("wrote abras-profile/2 sidecar `{}`", path.display()),
                );
                self.status = format!("profile → {}", path.display());
            }
            Err(error) => {
                self.push_log(Level::Error, format!("profile not written: {error}"));
                self.status = "profile save failed".to_string();
            }
        }
    }

    /// Re-read the profiles folder. Called on the UI thread only when marked dirty.
    fn refresh_profiles(&mut self) {
        let dir = self.settings.profile_dir.clone();
        let mut list: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        list.sort();
        self.profile_list = list;
        self.profiles_dirty = false;
    }

    fn start_run(&mut self) {
        let explicit_items: Vec<batch::Item> = self
            .queue
            .iter()
            .map(|r| {
                let mut it = batch::Item::new(r.src.clone(), r.dst.clone());
                if !r.collision.is_empty() {
                    it.note = Some(r.collision.clone());
                }
                it
            })
            .collect();
        self.start_with_items(explicit_items, "start");
    }

    fn retry_failed(&mut self) {
        let failed_items: Vec<batch::Item> = self
            .queue
            .iter()
            .filter(|r| r.phase == Phase::Failed)
            .map(|r| {
                let mut it = batch::Item::new(r.src.clone(), r.dst.clone());
                if !r.collision.is_empty() {
                    it.note = Some(r.collision.clone());
                }
                it
            })
            .collect();
        if failed_items.is_empty() {
            self.status = "no failed files to retry".to_string();
            return;
        }
        self.start_with_items(failed_items, "retry failed");
    }

    fn start_with_items(&mut self, explicit_items: Vec<batch::Item>, verb: &str) {
        // The top bar and the keyboard shortcut both ask the runner; the XTC
        // path is a second job kind, so it needs the same one-at-a-time rule.
        if self.xtc_job.as_ref().is_some_and(|job| job.is_running()) {
            self.status = "an XTC render is already running".to_string();
            return;
        }
        let caps = match self.caps() {
            Some(c) => c,
            None => {
                self.status = "still probing ffmpeg — one moment".to_string();
                return;
            }
        };
        let problems = self.settings.problems(&caps);
        if !problems.is_empty() {
            for p in &problems {
                self.push_log(Level::Error, p.clone());
            }
            self.summary = Some(Summary {
                error: Some(problems.join("; ")),
                ..Default::default()
            });
            self.status = "not started — fix the problems above".to_string();
            return;
        }
        // A selected object mode must never silently run the ffmpeg bed: the
        // route either refuses (typed) or takes the object bus, never the bed.
        match atmos_route(self.atmos_mode, ATMOS_OBJECTS_LIBRARY) {
            Err(reason) => {
                self.push_log(Level::Error, reason.to_string());
                self.status = reason.to_string();
            }
            Ok(AtmosRoute::ObjectsHoa7) => {
                // The object-bus export is its own render path and carries no
                // canceller; refuse instead of silently dropping an enabled XTC.
                if self.settings.xtc.is_active() {
                    let reason = "XTC renders through the stereo path; the object-audio \
                                  export has no canceller stage. Switch the Atmos mode off \
                                  (or the canceller off), then start again";
                    self.push_log(Level::Error, reason.to_string());
                    self.status = reason.to_string();
                } else {
                    self.start_atmos_bus(explicit_items);
                }
            }
            Ok(AtmosRoute::Bed) => {
                // An enabled canceller always takes effect: the in-process
                // pipeline has no XTC stage, so the queue goes through the CLI
                // that owns it instead of quietly rendering without it.
                if self.settings.xtc.is_active() {
                    self.launch_xtc(explicit_items, verb);
                } else {
                    self.launch_batch(explicit_items, verb, caps);
                }
            }
        }
    }

    /// The shared chain's launch half: build the batch config from the live
    /// settings and hand the items to the runner.
    fn launch_batch(&mut self, explicit_items: Vec<batch::Item>, verb: &str, caps: Caps) {
        let cfg = self.settings.batch_cfg();
        self.launch_batch_with_config(explicit_items, verb, caps, cfg, HashMap::new());
    }

    /// Start an XTC batch: one `abras` child per file, on a worker thread.
    ///
    /// The in-process `RenderCfg` has no canceller stage, so the queue runs
    /// through the CLI that owns the shipped one. The queue is rebuilt from the
    /// accepted items exactly like [`Self::launch_batch_with_config`], so a
    /// job result's index names the same row the runner would have updated.
    fn launch_xtc(&mut self, items: Vec<batch::Item>, verb: &str) {
        let program = easy_ui::ToolPaths::resolve().render;
        if !tool_present(&program) {
            let message = format!(
                "the `abras` binary was not found ({}); set ABRAS_BIN to its path — the XTC \
                 stage runs in that CLI",
                program.display()
            );
            self.push_log(Level::Error, message.clone());
            self.summary = Some(Summary {
                error: Some(message),
                ..Default::default()
            });
            self.status = "not started — the XTC renderer binary is missing".to_string();
            return;
        }
        let total = items.len();
        self.queue = items
            .iter()
            .map(|item| Row {
                src: item.src.clone(),
                dst: item.dst.clone(),
                phase: Phase::Queued,
                note: String::new(),
                collision: item.note.clone().unwrap_or_default(),
                atmos: initial_atmos_mark(&item.src),
            })
            .collect();
        self.selected_queue = None;
        self.summary = None;
        self.xtc_reported = false;
        let mode = self.settings.xtc.mode.label();
        self.xtc_job = Some(xtc_ui::XtcRenderJob::start(
            self.settings.clone(),
            items,
            program,
        ));
        self.status = format!("rendering {total} file(s) through XTC");
        self.push_log(
            Level::Info,
            format!("{verb} · XTC {mode} · {total} file(s) via `abras`"),
        );
    }

    /// Fold the XTC job's finished rows and its final line into the UI state.
    fn poll_xtc(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.xtc_job else {
            return;
        };
        let snapshot = job.snapshot();
        for result in job.take_results() {
            if let Some(row) = self.queue.get_mut(result.index) {
                row.phase = if result.ok {
                    Phase::Done
                } else {
                    Phase::Failed
                };
                row.note = result.note.clone();
            }
            if !result.ok {
                self.push_log(Level::Error, result.note);
            }
        }
        if snapshot.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        } else if snapshot.finished && !self.xtc_reported {
            self.xtc_reported = true;
            let summary = format!(
                "XTC finished: {} done, {} failed{}",
                snapshot.done,
                snapshot.failed,
                if snapshot.cancelled {
                    " (cancelled)"
                } else {
                    ""
                }
            );
            self.push_log(
                if snapshot.failed > 0 || snapshot.cancelled {
                    Level::Warn
                } else {
                    Level::Info
                },
                summary,
            );
            self.status = if snapshot.cancelled {
                "cancelled".to_string()
            } else {
                "idle".to_string()
            };
        }
    }

    /// Start the previewed `abras-scan` command through the Easy-Mode runner.
    /// `scan_args()` already dispatches to `ear_graft_args()` in graft mode, so
    /// both scan shapes share this one execution path.
    fn start_scan(&mut self) {
        if self
            .scan_job
            .as_ref()
            .is_some_and(|job| job.snapshot().running)
        {
            return;
        }
        let args = match self.settings.scan_args() {
            Ok(args) => args,
            Err(error) => {
                self.push_log(Level::Error, format!("scan not started: {error}"));
                self.status = "scan not started — the command is incomplete".to_string();
                return;
            }
        };
        let program = easy_ui::ToolPaths::resolve().scan;
        if !tool_present(&program) {
            let message = format!(
                "the `abras-scan` binary was not found ({}); set ABRAS_SCAN_BIN to its path",
                program.display()
            );
            self.push_log(Level::Error, message.clone());
            self.status = "scan not started — abras-scan is missing".to_string();
            return;
        }
        self.scan_job = Some(easy_ui::ToolJob::start(program, args, "scan"));
        self.scan_job_reported = false;
        self.status = "scan started".to_string();
        self.push_log(
            Level::Info,
            "scan: running the previewed abras-scan command in-app".to_string(),
        );
    }

    /// Fold a running scan job into the status line and log. The panel itself
    /// reads [`easy_ui::ToolJob::snapshot`] for the live stderr tail.
    fn poll_scan_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.scan_job.as_ref() else {
            return;
        };
        let snapshot = job.snapshot();
        if snapshot.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            return;
        }
        if self.scan_job_reported {
            return;
        }
        self.scan_job_reported = true;
        match &snapshot.outcome {
            Some(Ok(output)) if output.success() => {
                let tail = snapshot.tail.lines().last().unwrap_or_default().to_string();
                self.push_log(
                    Level::Info,
                    if tail.is_empty() {
                        "scan finished".to_string()
                    } else {
                        format!("scan finished: {tail}")
                    },
                );
                self.status = "scan finished".to_string();
            }
            Some(Ok(output)) => {
                let message = format!(
                    "scan failed ({}): {}",
                    output.exit_text(),
                    output.stderr_tail.trim()
                );
                self.push_log(Level::Error, message.clone());
                self.status = format!("scan failed ({})", output.exit_text());
            }
            Some(Err(error)) => {
                self.push_log(Level::Error, format!("scan failed: {error}"));
                self.status = "scan failed".to_string();
            }
            None => {}
        }
    }

    fn tab_xtc(&mut self, ui: &mut egui::Ui) {
        let program = easy_ui::ToolPaths::resolve().render;
        let program_ready = tool_present(&program);
        let queue_running = self.runner.is_running();
        match xtc_ui::panel(
            ui,
            &mut self.settings,
            &mut self.xtc_panel,
            &xtc_ui::XtcPanelContext {
                job: self.xtc_job.as_ref(),
                queue_len: self.queue.len(),
                queue_running,
                program_ready,
                ipc: Some(&self.ipc),
            },
        ) {
            Some(xtc_ui::XtcAction::Start) => self.start_run(),
            Some(xtc_ui::XtcAction::Cancel) => {
                if let Some(job) = &self.xtc_job {
                    job.cancel();
                }
                self.status = "cancelling…".to_string();
            }
            None => {}
        }
    }

    /// The launch half with an explicit config and an optional display remap.
    ///
    /// The Atmos bus supplies an `input_ambisonic` config and maps each render
    /// item's scratch bus WAV back to the media file it came from, so the
    /// queue names the movie rather than a temp `.bridge.hoa7-bus.wav`.
    /// Returns whether the runner accepted the batch.
    fn launch_batch_with_config(
        &mut self,
        explicit_items: Vec<batch::Item>,
        verb: &str,
        caps: Caps,
        mut cfg: BatchCfg,
        origins: HashMap<PathBuf, PathBuf>,
    ) -> bool {
        // Meters for the render itself: a card per file, made as a worker picks the
        // file up, fed every block that goes to the encoder.
        cfg.taps = self.meter_factory();
        // Cards survive the batch that made them: their holds are the record of
        // what the file peaked at, and a new run must not wipe it.
        self.cards.begin_batch();
        // A new batch is a new set of queue indices; the old selection would
        // point at a different file.
        self.selected_queue = None;
        self.summary = None;
        match self
            .runner
            .start_items(explicit_items, &cfg, self.tools.clone(), caps)
        {
            Ok(items) => {
                self.queue = items
                    .iter()
                    .map(|i| {
                        let src = origins
                            .get(&i.src)
                            .cloned()
                            .unwrap_or_else(|| i.src.clone());
                        Row {
                            src: src.clone(),
                            dst: i.dst.clone(),
                            phase: i.phase,
                            note: String::new(),
                            collision: i.note.clone().unwrap_or_default(),
                            atmos: initial_atmos_mark(&src),
                        }
                    })
                    .collect();
                self.status = format!("rendering {} file(s)", items.len());
                self.push_log(
                    Level::Info,
                    format!(
                        "{verb} · {} · {} file(s)",
                        // The batch size decides the applied worker count
                        // (`min(threads, 64, files)`), so the recipe gets it.
                        describe_batch(&self.settings, Some(items.len())),
                        items.len()
                    ),
                );
                true
            }
            Err(e) => {
                self.push_log(Level::Error, e.clone());
                self.summary = Some(Summary {
                    error: Some(e),
                    ..Default::default()
                });
                self.status = "not started".to_string();
                false
            }
        }
    }

    /// Start the Atmos object bus batch: one `abras` child run at a time, on a
    /// worker thread (the CLI demuxes and decodes; the GUI never blocks). The
    /// worker validates each 64-channel bus WAV and leaves it in the run slot;
    /// [`Self::drain_atmos_bus`] hands those to the shared chain with the
    /// core's `input_ambisonic` config, which decodes the bus once with the
    /// configured head. A typed child refusal stops the batch; it never
    /// becomes the ffmpeg bed.
    fn start_atmos_bus(&mut self, items: Vec<batch::Item>) {
        // The core's ambisonic-input path refuses these settings. Name them
        // before spawning a child that would only fail later.
        let conflicts = self.settings.ambisonic_input_conflicts();
        if !conflicts.is_empty() {
            let reason = format!(
                "the Atmos object bus cannot use this recipe: {}",
                conflicts.join("; ")
            );
            self.push_log(Level::Error, reason.clone());
            self.status = reason;
            return;
        }
        let Some(abras) = atmos_abras_bin_from_env() else {
            let reason = "the abras binary is not on PATH and ABRAS_BIN is unset; the Atmos \
                          object bus needs it (set ABRAS_BIN or install abras)";
            self.push_log(Level::Error, reason.to_string());
            self.status = reason.to_string();
            return;
        };
        {
            let Ok(mut slot) = self.atmos_bus_run.lock() else {
                self.status = "the Atmos bus slot is poisoned".to_string();
                return;
            };
            if slot.running {
                self.status = "an Atmos bus run is already in flight".to_string();
                return;
            }
            slot.running = true;
            slot.error = None;
            slot.ready.clear();
        }
        let work_dir = atmos_work_dir();
        if let Err(e) = std::fs::create_dir_all(&work_dir) {
            if let Ok(mut slot) = self.atmos_bus_run.lock() {
                slot.running = false;
            }
            let reason = format!("cannot create the Atmos work directory: {e}");
            self.push_log(Level::Error, reason.clone());
            self.status = reason;
            return;
        }
        // Any leftovers from a previous run are gone before the new one starts.
        self.cleanup_atmos_bus_work();
        self.atmos_bus_work = Some(work_dir.clone());
        self.atmos_bus_cancel.store(false, Ordering::SeqCst);
        let slot = Arc::clone(&self.atmos_bus_run);
        let cancel = Arc::clone(&self.atmos_bus_cancel);
        let ctx = self.egui_ctx.clone();
        let bridge_dir = PathBuf::from(ATMOS_BRIDGE_DIR);
        let count = items.len();
        self.status = format!("decoding {count} Atmos file(s)…");
        std::thread::spawn(move || {
            let busy = Arc::new(AtomicBool::new(false));
            let result =
                run_atmos_bus_batch(&items, &abras, &bridge_dir, &busy, &cancel, &work_dir);
            if let Ok(mut slot) = slot.lock() {
                slot.running = false;
                match result {
                    Ok(ready) => slot.ready = ready,
                    Err(e) => slot.error = Some(e.message()),
                }
            }
            ctx.request_repaint();
        });
    }

    /// Remove this run's scratch directory. The bus WAVs live there and the
    /// runner reads them lazily, so this is called only after the batch has
    /// finished or been refused — never while a render may still open them.
    fn cleanup_atmos_bus_work(&mut self) {
        if let Some(dir) = self.atmos_bus_work.take() {
            remove_atmos_work_dir(&dir);
        }
    }

    /// The selected queue file, the input every bridge tool beyond the probe
    /// operates on.
    fn bridge_selected_input(&self) -> Option<PathBuf> {
        self.selected_queue
            .and_then(|index| self.queue.get(index))
            .map(|row| row.src.clone())
    }

    /// Resolve the `abras` binary for a bridge tool, naming the fix when it is
    /// absent instead of spawning nothing.
    fn bridge_abras(&mut self) -> Option<PathBuf> {
        match atmos_abras_bin_from_env() {
            Some(abras) => Some(abras),
            None => {
                let reason = "the abras binary is not on PATH and ABRAS_BIN is unset; the \
                              bridge tools need it";
                self.push_log(Level::Error, reason.to_string());
                self.status = reason.to_string();
                None
            }
        }
    }

    /// Run one CLI bridge tool on the [`easy_ui::ToolJob`] worker: the same
    /// spawn/cancel/stderr-file loop as the scan runner, with stdout captured
    /// too (`--bridge-probe --json` reports there). `work` is the CLI's `-o`
    /// directory; `expect` is the file the finished tool must have written.
    fn start_bridge_job(
        &mut self,
        args: Vec<std::ffi::OsString>,
        tag: &str,
        work: Option<PathBuf>,
        expect: Option<PathBuf>,
    ) {
        if self
            .bridge_job
            .as_ref()
            .is_some_and(|job| job.snapshot().running)
        {
            self.status = "a bridge tool is already running".to_string();
            return;
        }
        let Some(program) = args.first().map(|arg| PathBuf::from(arg.clone())) else {
            return;
        };
        let rest: Vec<String> = args
            .iter()
            .skip(1)
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        if let Some(old) = self.bridge_work.take() {
            remove_atmos_work_dir(&old);
        }
        self.bridge_work = work;
        self.bridge_expect = expect;
        self.bridge_job = Some(easy_ui::ToolJob::start(program, rest, tag));
        self.bridge_job_reported = false;
    }

    /// `--bridge-probe`: the installed plugin/codec table, as JSON on stdout.
    fn start_bridge_probe(&mut self) {
        let Some(abras) = self.bridge_abras() else {
            return;
        };
        let bridge_dir = PathBuf::from(ATMOS_BRIDGE_DIR);
        let args = bridge_probe_args(&abras, &bridge_dir);
        self.start_bridge_job(args, "bridge-probe", None, None);
        self.status = "probing the decoder bridges…".to_string();
    }

    /// `--bridge-decode` on the selected queue file, into a scratch directory
    /// this app owns.
    fn start_bridge_decode(&mut self) {
        let Some(input) = self.bridge_selected_input() else {
            self.status = "select a queue file first".to_string();
            return;
        };
        let Some(abras) = self.bridge_abras() else {
            return;
        };
        let work = atmos_work_dir();
        if let Err(error) = std::fs::create_dir_all(&work) {
            let reason = format!("cannot create the bridge work directory: {error}");
            self.push_log(Level::Error, reason.clone());
            self.status = reason;
            return;
        }
        let bridge_dir = PathBuf::from(ATMOS_BRIDGE_DIR);
        let args = bridge_decode_args(&abras, &bridge_dir, &input, &work);
        let expect = bridge_decode_output(&input, &work);
        self.start_bridge_job(args, "bridge-decode", Some(work), Some(expect));
        self.status = format!("decoding {} through the bridge…", input.display());
    }

    /// `--bridge-render --bridge-mode bed --bridge-layout`: pan the selected
    /// file's objects onto the chosen speaker bed and verify the WAV landed.
    fn start_bridge_bed(&mut self) {
        let Some(input) = self.bridge_selected_input() else {
            self.status = "select a queue file first".to_string();
            return;
        };
        let Some(abras) = self.bridge_abras() else {
            return;
        };
        let work = atmos_work_dir();
        if let Err(error) = std::fs::create_dir_all(&work) {
            let reason = format!("cannot create the bridge work directory: {error}");
            self.push_log(Level::Error, reason.clone());
            self.status = reason;
            return;
        }
        let bridge_dir = PathBuf::from(ATMOS_BRIDGE_DIR);
        let layout = self.bridge_layout.clone();
        let args = bridge_bed_args(&abras, &bridge_dir, &layout, &input, &work);
        let expect = bridge_bed_output(&input, &work, &layout);
        self.start_bridge_job(args, "bridge-bed", Some(work), Some(expect));
        self.status = format!("rendering {} onto the {layout} bed…", input.display());
    }

    /// Fold the bridge tool into the status line and log once; the panel reads
    /// the streaming stdout/stderr tails from the job snapshot itself.
    fn poll_bridge_job(&mut self, ctx: &egui::Context) {
        let Some(job) = self.bridge_job.as_ref() else {
            return;
        };
        let snapshot = job.snapshot();
        if snapshot.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            return;
        }
        if self.bridge_job_reported {
            return;
        }
        self.bridge_job_reported = true;
        match &snapshot.outcome {
            Some(Ok(output)) if output.code == Some(0) => match self.bridge_expect.clone() {
                Some(path) if !path.is_file() => {
                    let reason =
                        format!("the bridge tool exited 0 but wrote no {}", path.display());
                    self.push_log(Level::Error, reason.clone());
                    self.status = reason;
                }
                Some(path) => {
                    self.push_log(Level::Info, format!("bridge: wrote {}", path.display()));
                    self.status = format!("bridge → {}", path.display());
                }
                None => {
                    let last = snapshot
                        .stdout_tail
                        .lines()
                        .last()
                        .unwrap_or_default()
                        .to_string();
                    self.push_log(
                        Level::Info,
                        if last.is_empty() {
                            "bridge: finished".to_string()
                        } else {
                            format!("bridge: {last}")
                        },
                    );
                    self.status = "bridge: finished".to_string();
                }
            },
            Some(Ok(output)) => {
                let note = if output.stderr_tail.is_empty() {
                    output.exit_text()
                } else {
                    format!(
                        "{}: {}",
                        output.exit_text(),
                        snapshot.tail.lines().last().unwrap_or_default()
                    )
                };
                self.push_log(Level::Error, format!("bridge tool failed: {note}"));
                self.status = "bridge tool failed".to_string();
            }
            Some(Err(error)) => {
                self.push_log(Level::Error, format!("bridge tool did not run: {error}"));
                self.status = "bridge tool did not run".to_string();
            }
            None => {}
        }
    }

    /// UI-thread drain for the object bus. Reports the worker's typed error
    /// exactly once; when bus WAVs are ready and the render settings allow the
    /// ambisonic-input path, launches the shared chain on them with that
    /// config, so the bus is decoded exactly once with the configured head.
    fn drain_atmos_bus(&mut self) {
        let (error, ready) = {
            let Ok(mut slot) = self.atmos_bus_run.lock() else {
                return;
            };
            if slot.running {
                return;
            }
            let error = slot.error.take();
            let ready = if error.is_none() && !slot.ready.is_empty() {
                Some(std::mem::take(&mut slot.ready))
            } else {
                None
            };
            (error, ready)
        };
        if let Some(e) = error {
            self.cleanup_atmos_bus_work();
            self.push_log(Level::Error, e.clone());
            self.status = e;
            return;
        }
        let Some(ready) = ready else {
            return;
        };
        let Some(caps) = self.caps() else {
            // Put the work back; the next frame retries once ffmpeg answers.
            if let Ok(mut slot) = self.atmos_bus_run.lock() {
                slot.ready = ready;
            }
            self.status = "still probing ffmpeg — one moment".to_string();
            return;
        };
        // The recipe may have changed while the child decoded; the bus can
        // still be on disk, so re-check before the render rather than after.
        let conflicts = self.settings.ambisonic_input_conflicts();
        if !conflicts.is_empty() {
            self.cleanup_atmos_bus_work();
            let reason = format!(
                "the Atmos object bus cannot use this recipe: {}",
                conflicts.join("; ")
            );
            for c in &conflicts {
                self.push_log(Level::Error, c.clone());
            }
            self.summary = Some(Summary {
                error: Some(reason.clone()),
                ..Default::default()
            });
            self.status = reason;
            return;
        }
        let problems = self.settings.problems(&caps);
        if !problems.is_empty() {
            self.cleanup_atmos_bus_work();
            for p in &problems {
                self.push_log(Level::Error, p.clone());
            }
            self.summary = Some(Summary {
                error: Some(problems.join("; ")),
                ..Default::default()
            });
            self.status = "not started — fix the problems above".to_string();
            return;
        }
        let cfg = self.settings.batch_cfg_ambisonic_input();
        let origins: HashMap<PathBuf, PathBuf> = ready
            .iter()
            .map(|r| (r.item.src.clone(), r.origin.clone()))
            .collect();
        let items: Vec<batch::Item> = ready.into_iter().map(|r| r.item).collect();
        let started =
            self.launch_batch_with_config(items, "atmos objects → HOA7", caps, cfg, origins);
        if !started {
            // The runner refused the batch; the bus WAVs have no consumer.
            self.cleanup_atmos_bus_work();
        }
    }

    /// Open the active output folder (or the first queued destination's parent) in the OS
    /// file manager on a detached thread so the UI never blocks.
    fn open_output_folder(&mut self) {
        let dir = if self.settings.use_out_dir {
            Some(self.settings.out_dir.clone())
        } else {
            self.queue
                .first()
                .and_then(|r| r.dst.parent().map(PathBuf::from))
        };
        let Some(dir) = dir.filter(|d| d.is_dir()) else {
            self.push_log(
                Level::Warn,
                "no existing output folder to open — queue a file or pick an output folder first",
            );
            return;
        };
        std::thread::spawn(move || {
            #[cfg(target_os = "linux")]
            let _ = std::process::Command::new("xdg-open").arg(&dir).spawn();
            #[cfg(target_os = "macos")]
            let _ = std::process::Command::new("open").arg(&dir).spawn();
            #[cfg(target_os = "windows")]
            let _ = std::process::Command::new("explorer").arg(&dir).spawn();
        });
    }

    /// Plan the first queued file on a worker thread.
    ///
    /// `pipeline::plan_file` probes the source with ffmpeg and resolves the whole
    /// filter chain; that is a process launch, not a computation, and running it on
    /// the UI thread froze the window. The result lands in the same slot the window
    /// already reads, and `dry_run_busy` drives the spinner.
    fn run_dry_run(&mut self) {
        if self.dry_run_busy.load(Ordering::SeqCst) {
            self.status = "dry run is already planning".to_string();
            return;
        }
        let Some(first) = self.queue.first() else {
            self.status = "queue something first".to_string();
            return;
        };
        let Some(caps) = self.caps() else {
            self.status = "still probing ffmpeg".to_string();
            return;
        };
        let cfg = self.settings.render_cfg();
        let src = first.src.clone();
        let dst = first.dst.clone();
        let tools = self.tools.clone();
        let slot = Arc::clone(&self.dry_run);
        let busy = Arc::clone(&self.dry_run_busy);
        let ctx = self.egui_ctx.clone();
        busy.store(true, Ordering::SeqCst);
        self.status = "dry run: planning…".to_string();
        std::thread::spawn(move || {
            let out = plan_dry_run(src, dst, &cfg, &tools, &caps);
            if let Ok(mut d) = slot.lock() {
                *d = Some(out);
            }
            busy.store(false, Ordering::SeqCst);
            ctx.request_repaint();
        });
    }

    /// One meter per file, handed to the batch as it starts each one.
    ///
    /// This is the whole reason the app can show levels without making a sound: the
    /// render thread passes each block to the meter on its way to the encoder, so the
    /// picture is the same arithmetic that is being written to disk — not a parallel
    /// "just measure it" path that can drift away from it.
    fn meter_factory(&self) -> abras_core::batch::MeterFactory {
        let cards = self.cards.clone();
        let options = self.settings.meter_options();
        abras_core::batch::MeterFactory(Some(std::sync::Arc::new(move |index: usize| {
            // No redraw hook here on purpose: the window already runs a 20 fps repaint
            // clock while a batch is live (see `update`), and asking for a repaint on
            // every block — a file goes through ~400 of them a second at speed — would
            // only spin the UI faster than the eye can read.
            let display = cards.open(index, options);
            let tap: std::sync::Arc<dyn abras_core::pipeline::SampleTap> =
                std::sync::Arc::new(DisplayTap {
                    inner: MeterTap::new(display.meters.clone()),
                    display,
                });
            Some(tap)
        })))
    }

    fn drain_events(&mut self) {
        for e in self.runner.drain() {
            match e {
                Event::ItemState {
                    index,
                    phase,
                    note,
                    report,
                } => {
                    if let Some(r) = self.queue.get_mut(index) {
                        r.phase = phase;
                        r.note = note.clone();
                    }
                    if let Some(r) = report {
                        self.history.push(MeterRow::from_report(&r, index));
                        // A library is thousands of files; the list is a record of the
                        // session, not a database. Oldest rows go first.
                        const HISTORY_CAP: usize = 4000;
                        if self.history.len() > HISTORY_CAP {
                            self.history.remove(0);
                        }
                        // The HUD shows this render's own numbers, so the whole report
                        // is kept, not just the strings the list row pre-formats.
                        self.last_report = Some(*r);
                    }
                    if phase == Phase::Failed {
                        self.push_log(Level::Error, note);
                    }
                    // A finished file's card stays on screen, dimmed, with its last
                    // peaks on it: the clipping you missed while it ran is still worth
                    // seeing after it stopped. It goes when the next run starts.
                    if matches!(phase, Phase::Done | Phase::Failed | Phase::Skipped) {
                        self.cards.finish(index);
                    }
                }
                Event::Finished(s) => {
                    // The render read every bus WAV lazily; once the batch is
                    // finished (or refused) the scratch directory has no
                    // consumer. This is the only point where removal is safe.
                    self.cleanup_atmos_bus_work();
                    self.push_log(
                        if s.failed > 0 {
                            Level::Warn
                        } else {
                            Level::Info
                        },
                        s.one_line(),
                    );
                    self.status = "idle".to_string();
                    self.summary = Some(s);
                }
                Event::Caps(caps, note) => {
                    // Handling the probe here rather than in a callback keeps every UI
                    // state change on the UI thread.
                    self.status = note.clone();
                    if let Ok(mut c) = self.caps.lock() {
                        *c = Some(caps);
                    }
                    // Now that the caps are known, the queue can be scanned: which
                    // files already have an output depends on the chosen extension.
                    self.rebuild_queue();
                }
                Event::Picked { target, paths } => {
                    // `apply_picked` refuses a queue-rebuilding pick while a
                    // render is running and says so in the log.
                    self.apply_picked(target, paths, "added");
                }
            }
        }
    }
}

/// Put back the fields an `abras-config/1` load does not carry: the queue's
/// source list, its destination mode, recursion, and the worker count. The
/// format deliberately omits them (`Settings::config_json` documents them as
/// per-session), so a load must keep the live values; cloning the loaded panel
/// over the session would otherwise empty the queue (the next discovery pass
/// replaces the visible rows), flip the output destination back to per-file
/// names, and reset recursive scanning.
fn restore_session_settings(loaded: &mut Settings, live: &Settings) {
    loaded.out_dir = live.out_dir.clone();
    loaded.threads = live.threads;
    // SABOTAGE (env-gated, test-only): restore the pre-fix copy-back, which
    // kept the folder and worker count but dropped the queue list, its
    // destination mode and recursion. The config-load test must go red.
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_CONFIG_DROP_SESSION") {
        return;
    }
    loaded.inputs = live.inputs.clone();
    loaded.use_out_dir = live.use_out_dir;
    loaded.recursive = live.recursive;
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}…")
}

/// The one-line numeric readout under the Normal spatial controls, shared by the
/// Normal page and the 3D Spatial sub-page so the same cues read back identically.
fn plus_spatial_readout(ui: &mut egui::Ui, plus: &PlusCfg) {
    let fl_az = (30.0 * plus.width).clamp(15.0, 65.0);
    let fl_itd_us = woodworth_itd_s(fl_az) * 1e6;
    let drr = match plus.estimated_center_drr_db() {
        Some(d) => format!("{d:+.1} dB"),
        None => "∞ (dry)".to_string(),
    };
    ui.monospace(format!(
        "FL ITD {fl_itd_us:.0} µs · FC DRR {drr} · LF {:+.1} dB{} · LFE {:+.1} dB · decomb {:.0}% · DFEQ ±0.20 dB",
        plus.bass_trim_db,
        if plus.lfe_lf_trim { "+LFE" } else { "" },
        plus.lfe_gain_db,
        plus.phantom_decomb * 100.0,
    ));
}

/// The Body & physics controls, bound to whichever `PlusCfg` the caller owns.
///
/// The Normal page and 3D → Spatial both reach this through
/// `App::plus_body_physics_controls`, so the two pages cannot drift. A measured
/// SOFA/BEM head replaces the synthesized direct path; the tooltips state which
/// controls still act on the final filter bank in that case.
fn body_physics_controls(ui: &mut egui::Ui, p: &mut PlusCfg, running: bool) -> bool {
    let mut changed = false;
    ui.weak(
        "First-principles body and convolution controls, shared by the Normal and 3D \
         pages: both edit this same `settings.plus` snapshot. A measured SOFA or BEM mesh \
         replaces the synthesized direct head; the pinna shelf, ear-canal compensation, \
         tail taper, rear all-pass, FDN/velvet layer and exact-NTT arithmetic still apply \
         to the final bank. Each tooltip states which case it covers.",
    );
    ui.add_space(4.0);
    ui.add_enabled_ui(!running, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("wave solver");
            for eng in PhysicsEngine::ALL {
                let tip = match eng {
                    PhysicsEngine::BrownDuda => {
                        "Classic fast analytical Brown–Duda spherical head shadow + Kulkarni \
                         excess Woodworth ITD (lowest CPU cost, universal timbre). With a \
                         measured SOFA/BEM head the direct path stays measured; this choice \
                         still selects the rear all-pass flavour (Hankel forces the \
                         Bark-warped one)."
                    }
                    PhysicsEngine::HankelSnowmanMagLs => {
                        "Exact Rayleigh spherical-Hankel head diffraction + coupled two-sphere \
                         Snowman torso (single-scattering approximation) + Order-7 HOA MagLS \
                         decoding (true near-field ILD/ITD and shoulder bounce). With a \
                         measured SOFA/BEM head this shapes only the no-measured-head case, \
                         and it forces the Bark-warped rear all-pass."
                    }
                };
                if ui
                    .selectable_value(&mut p.physics_engine, eng, eng.label())
                    .on_hover_text(tip)
                    .changed()
                {
                    changed = true;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            if plus_distance_control(ui, p) {
                changed = true;
            }
            ui.label("ear canal");
            let response = ui
                .add(
                    egui::Slider::new(&mut p.ear_canal_mm, 0.0..=38.0)
                        .step_by(0.5)
                        .fixed_decimals(1)
                        .suffix(" mm"),
                )
                .on_hover_text(
                    "1D Webster Horn ear-canal length personalization (default 25.0 mm = \
                     neutral bypass). Shifts quarter-wave canal resonance compensation \
                     for deeper/shallower IEM or headphone coupling. 0 mm disables the \
                     compensation stage entirely (the documented bypass; the core treats \
                     a non-positive length as off). The core accepts 0 or 15–38 mm, so a \
                     drag through 0–15 mm snaps to the nearer legal endpoint instead of \
                     producing a configuration the renderer must refuse. Applied to the \
                     final filter bank after either a measured or a synthesized head.",
                );
            if response.changed() {
                if p.ear_canal_mm > 0.0 && p.ear_canal_mm < 15.0 {
                    p.ear_canal_mm = if p.ear_canal_mm < 7.5 { 0.0 } else { 15.0 };
                }
                changed = true;
            }
        });

        // Direct Anatomical Geometry Sliders (synced with Hear-to-Hear Bayesian personalizer)
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label("head radius");
            let mut head_mm = p.head_radius_m * 1_000.0;
            if ui
                .add(
                    egui::Slider::new(&mut head_mm, 65.0..=115.0)
                        .step_by(0.5)
                        .fixed_decimals(1)
                        .suffix(" mm"),
                )
                .on_hover_text(
                    "Anthropometric head radius (default 87.5 mm = KEMAR average). \
                     Directly scales Woodworth/Rayleigh ITD delay and head-shadow \
                     diffraction cutoff frequency. Synthesized head only: a loaded SOFA \
                     or BEM mesh replaces this geometry, so with a measured head in 3D \
                     the slider does not change the render.",
                )
                .changed()
            {
                p.head_radius_m = (head_mm * 1e-3).clamp(0.065, 0.115);
                changed = true;
            }
            ui.label("torso spacing");
            let mut torso_mm = p.torso_height_m * 1_000.0;
            if ui
                .add(
                    egui::Slider::new(&mut torso_mm, TORSO_MIN_MM..=TORSO_MAX_MM)
                        .step_by(5.0)
                        .fixed_decimals(0)
                        .suffix(" mm"),
                )
                .on_hover_text(format!(
                    "Head-center to torso-center vertical spacing for the coupled \
                     Snowman torso solver (default {TORSO_DEFAULT_MM:.0} mm, range \
                     {TORSO_MIN_MM:.0}–{TORSO_MAX_MM:.0} mm). Governs the 700 Hz–2.5 kHz \
                     shoulder reflection elevation cue; the bounds are the core's own, \
                     so the panel cannot ask for a torso the renderer refuses. Snowman \
                     solver only: a measured SOFA or BEM head replaces the synthesized \
                     torso as well."
                ))
                .changed()
            {
                p.torso_height_m =
                    (torso_mm * 1e-3).clamp(TORSO_MIN_MM / 1_000.0, TORSO_MAX_MM / 1_000.0);
                changed = true;
            }
            ui.label("pinna shelf");
            if ui
                .add(
                    egui::Slider::new(&mut p.pinna_shelf_db, -4.0..=4.0)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .suffix(" dB"),
                )
                .on_hover_text(
                    "High-frequency pinna brightness offset (-4 to +4 dB; 0 dB = \
                     neutral universal pinna contour). Tune to match your own ear \
                     front/back coloration or apply from the Bayesian A/B loop below. \
                     Applied to the final bank for measured and synthesized heads alike.",
                )
                .changed()
            {
                changed = true;
            }
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(&mut p.use_slepian_tail, "Slepian DPSS tail")
                .on_hover_text(
                    "Replaces Half-Kaiser FIR tail taper with an exact Slepian DPSS \
                     prolate eigenvector for Heisenberg-optimal stopband sidelobes. \
                     Applied to the final bank in both Normal and 3D.",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(&mut p.use_fdn_velvet, "Paraunitary FDN + Velvet")
                .on_hover_text(
                    "Engages Schlecht–Habets lossless paraunitary scattering FDN + \
                     ternary {-1,0,+1} Velvet Noise late diffuse tail. Engaged by the \
                     3D room's late field and by the dry externalization path.",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(&mut p.use_warped_decorr, "Bark-warped AP")
                .on_hover_text(
                    "Engages Kermit-Canfield & Abel Bark-warped 4-stage all-pass rear \
                     decorrelator (0.000 dB magnitude ripple, prevents Atmos height comb). \
                     Used by the 3D rear bed as well; the Hankel wave solver forces it on.",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(&mut p.exact_ntt, "Goldilocks NTT (0 ULP)")
                .on_hover_text(
                    "Executes binaural FIR / UPOLA convolution strictly inside the \
                     64-bit Goldilocks prime field Z/(2^64-2^32+1)Z via radix-2 NTT \
                     (--exact-ntt): bit-identical across x86, ARM, and RISC-V. Runs the \
                     final FIR/UPOLA convolution in Normal and 3D.",
                )
                .changed()
            {
                changed = true;
            }
        });
    });
    changed
}

/// Virtual speaker-ring distance. Live in both engines: Normal uses it for near-field
/// parallax and air absorption, and 3D feeds it to the room speaker coordinates
/// (`plus.rs` `room_speaker_coords`), so the 3D Spatial page must expose it too.
fn plus_distance_control(ui: &mut egui::Ui, p: &mut PlusCfg) -> bool {
    ui.label("speaker distance");
    ui.add(
        egui::Slider::new(&mut p.distance_m, 0.25..=10.0)
            .step_by(0.05)
            .fixed_decimals(2)
            .suffix(" m"),
    )
    .on_hover_text(
        "Distance from listener head center to the virtual speaker ring \
         (0.25–10.0 m). Controls near-field acoustic parallax ILD, parallax \
         ITD, and ISO 9613-1 air absorption; in 3D it also sets the radius \
         of the room's speaker ring around the listener. A measured SOFA or \
         BEM head replaces the synthesized near-field direct cues; the room \
         ring and its per-path air absorption still use this distance.",
    )
    .changed()
}

/// Note shown next to a bit-depth choice, or `None` when there is nothing to warn
/// about.
fn depth_note(d: BitDepth, f: Format, caps: Option<&Caps>) -> Option<&'static str> {
    if f != Format::Flac {
        return None;
    }
    // FLAC is an integer container and ffmpeg's encoder stops at 24 bits, so these
    // combinations are refused by the validator rather than quietly downgraded.
    if d.is_float() {
        return Some("not available in FLAC — use WAV");
    }
    if d == BitDepth::S32 {
        return Some("not available in FLAC — use WAV");
    }
    if d == BitDepth::S24 && caps.map(|c| !c.flac24).unwrap_or(false) {
        return Some("unverified on this ffmpeg");
    }
    None
}

/// What a path row's widgets reported this frame.
#[derive(Default)]
struct PathRow {
    changed: bool,
    browse: bool,
    in_app: bool,
}

/// One labelled path field with optional browse buttons.
///
/// Kept as a free function so the caller can pass two disjoint fields of `self`
/// (`settings.sofa` and a text buffer) without borrowing all of `App`.
fn path_row(
    ui: &mut egui::Ui,
    label: &str,
    buffer: &mut String,
    path: &mut PathBuf,
    hint: &str,
    tip: &str,
    picker: Option<PickTarget>,
) -> PathRow {
    let mut act = PathRow::default();
    ui.horizontal(|ui| {
        ui.label(label);
        let width = if picker.is_some() {
            (ui.available_width() - 70.0).max(160.0)
        } else {
            ui.available_width()
        };
        let resp = ui
            .add(
                egui::TextEdit::singleline(buffer)
                    .desired_width(width)
                    .font(egui::FontId::monospace(11.0))
                    .hint_text(hint),
            )
            .on_hover_text(tip);
        if resp.changed() {
            *path = widgets::clean_pasted_path(buffer);
            act.changed = true;
        }
        if picker.is_some() {
            if ui
                .button("…")
                .on_hover_text("Browse for this file or folder")
                .clicked()
            {
                act.browse = true;
            }
            #[cfg(feature = "native-dialogs")]
            if ui
                .button("in-app")
                .on_hover_text("Open the built-in file browser")
                .clicked()
            {
                act.in_app = true;
            }
        }
    });
    act
}

/// A checkbox plus a centimetre slider, the shape every tape-measure row uses.
fn measure_row(
    ui: &mut egui::Ui,
    label: &str,
    on: &mut bool,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    tip: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        changed |= ui.checkbox(on, label).on_hover_text(tip).changed();
        if *on {
            changed |= ui
                .add(
                    egui::Slider::new(value, range)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .suffix(" cm"),
                )
                .on_hover_text(tip)
                .changed();
        }
    });
    changed
}

/// The mastering chain as a rack strip: one chip per stage, lit when enabled.
///
/// The order is the renderer's own pipeline order, so the strip cannot claim a
/// routing the audio does not take. The downmix is always on — it is the product.
fn plugin_chain(ui: &mut egui::Ui, s: &Settings) {
    let dark = ui.visuals().dark_mode;
    let on_text = if dark {
        egui::Color32::from_rgb(150, 226, 178)
    } else {
        egui::Color32::from_rgb(24, 110, 62)
    };
    let on_fill = if dark {
        egui::Color32::from_rgb(26, 54, 42)
    } else {
        egui::Color32::from_rgb(216, 242, 226)
    };
    let off_text = if dark {
        egui::Color32::from_rgb(120, 132, 150)
    } else {
        egui::Color32::from_rgb(110, 122, 138)
    };
    let off_fill = if dark {
        egui::Color32::from_rgb(24, 28, 35)
    } else {
        egui::Color32::from_rgb(232, 236, 242)
    };
    let stages: [(&str, bool); 8] = [
        ("Upmix", s.upmix.enable),
        ("Downmix", true),
        ("Virtual bass", s.enhance.vbass.enable),
        ("Detail", s.enhance.detail.enable),
        ("Unmask", s.unmask.enable),
        ("VBE", s.vbe.enable),
        ("Retinex", s.retinex.is_active()),
        ("Limiter", s.limiter),
    ];
    ui.horizontal_wrapped(|ui| {
        for (i, (name, on)) in stages.into_iter().enumerate() {
            if i > 0 {
                ui.weak("→");
            }
            let (text, fill) = if on {
                (on_text, on_fill)
            } else {
                (off_text, off_fill)
            };
            ui.label(
                egui::RichText::new(format!(" {name} "))
                    .color(text)
                    .background_color(fill)
                    .monospace(),
            );
        }
    });
    ui.weak(
        "Lit stages are enabled; dark ones are bypassed. The chain order is the renderer's, \
         not a routing suggestion.",
    );
}

/// Plan view of a shoebox room: walls to scale, the listener, and the published
/// dimensions. Everything drawn comes from the same `RoomGeometry` the renderer
/// builds, so the picture cannot disagree with the room.
fn room_plan(ui: &mut egui::Ui, geom: &RoomGeometry) {
    let (rect, _response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 132.0),
        egui::Sense::hover(),
    );
    if rect.width() < 80.0 {
        return;
    }
    let dims = geom.dims_m;
    let (depth, width, height) = (dims[0] as f32, dims[1] as f32, dims[2] as f32);
    if !(depth.is_finite() && width.is_finite() && depth > 0.0 && width > 0.0) {
        return;
    }
    let dark = ui.visuals().dark_mode;
    let bg = if dark {
        egui::Color32::from_rgb(13, 16, 22)
    } else {
        egui::Color32::from_rgb(241, 244, 248)
    };
    let wall = if dark {
        egui::Color32::from_rgb(120, 145, 180)
    } else {
        egui::Color32::from_rgb(70, 90, 120)
    };
    let text = if dark {
        egui::Color32::from_rgb(198, 210, 226)
    } else {
        egui::Color32::from_rgb(38, 48, 62)
    };
    let muted = if dark {
        egui::Color32::from_rgb(122, 136, 156)
    } else {
        egui::Color32::from_rgb(104, 118, 136)
    };
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 5.0, bg);
    let avail = rect.shrink2(egui::vec2(26.0, 18.0));
    let scale = (avail.width() / width).min(avail.height() / depth);
    let room =
        egui::Rect::from_center_size(avail.center(), egui::vec2(width * scale, depth * scale));
    p.rect_filled(room, 2.0, bg);
    p.rect_stroke(
        room,
        2.0,
        egui::Stroke::new(1.2_f32, wall),
        egui::StrokeKind::Inside,
    );
    // +x is the front wall (the renderer's convention), drawn at the top.
    p.text(
        egui::Pos2::new(room.center().x, room.top() - 2.0),
        egui::Align2::CENTER_BOTTOM,
        "front",
        egui::FontId::proportional(9.0),
        muted,
    );
    p.text(
        egui::Pos2::new(room.center().x, room.bottom() + 2.0),
        egui::Align2::CENTER_TOP,
        format!("{depth:.1} × {width:.1} × {height:.1} m (D × W × H)"),
        egui::FontId::proportional(9.0),
        text,
    );
    let to_screen = |x_m: f64, y_m: f64| {
        egui::Pos2::new(
            room.left() + y_m as f32 * scale,
            room.bottom() - x_m as f32 * scale,
        )
    };
    let head = to_screen(geom.listener_m[0], geom.listener_m[1]);
    p.circle_stroke(head, 5.0, egui::Stroke::new(1.2_f32, text));
    // Nose marker: the listener faces +x, i.e. the top of the plan.
    p.add(egui::Shape::convex_polygon(
        vec![
            egui::Pos2::new(head.x, head.y - 11.0),
            egui::Pos2::new(head.x - 3.0, head.y - 5.0),
            egui::Pos2::new(head.x + 3.0, head.y - 5.0),
        ],
        text,
        egui::Stroke::NONE,
    ));
    p.text(
        egui::Pos2::new(head.x + 8.0, head.y),
        egui::Align2::LEFT_CENTER,
        "listener",
        egui::FontId::proportional(9.0),
        muted,
    );
}

/// One-line geometry summary for a room choice, from the same
/// `RoomGeometry::from_shoebox_preset` the renderer builds.
fn room_choice_tip(choice: RoomChoice) -> String {
    match choice.shoebox() {
        None => "Free field: no room modes, reflections, or desk diffraction. WHY: isolates \
                 the head/HRTF chain, which is the reference for judging personalization."
            .to_string(),
        Some(preset) => {
            let geom = RoomGeometry::from_shoebox_preset(preset);
            let d = geom.dims_m;
            let rt60 = geom
                .targets
                .as_ref()
                .map(|t| t.mid_rt60_s)
                .unwrap_or(geom.target_rt60_s);
            format!(
                "{:.2} × {:.2} × {:.2} m · published mid RT60 {:.2} s · {}. WHY: the preset's \
                 published volume and absorption set the modal density; the RT60 is an acoustic \
                 target, not a measured match — only the Control Room is contract-calibrated.",
                d[0],
                d[1],
                d[2],
                rt60,
                preset.label()
            )
        }
    }
}

/// The room-quality row belongs to whichever room will actually render: a
/// custom room JSON uses `plus.room_quality` too, so hiding the row behind a
/// shoebox preset silently locked JSON users to the last quality.
fn room_quality_visible(settings: &Settings) -> bool {
    // SABOTAGE (env-gated, test-only): hide it for a custom JSON again.
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ROOM_QUALITY_HIDDEN") {
        return settings.room.shoebox().is_some();
    }
    settings.use_room_json || settings.room.shoebox().is_some()
}

/// Apply a room-choice click. A preset (or anechoic) must win over a custom
/// room JSON; otherwise `render_cfg` keeps giving the JSON precedence and the
/// click is silently ignored. SABOTAGE (env-gated, test-only) leaves the JSON
/// selected, so the precedence test goes red.
fn select_room(settings: &mut Settings, room_json_text: &mut String, choice: RoomChoice) {
    settings.room = choice;
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_ROOM_JSON_PRECEDENCE") {
        return;
    }
    settings.use_room_json = false;
    settings.room_json = PathBuf::new();
    room_json_text.clear();
}

/// Keep one editable path buffer in step with the settings field it edits.
/// Every wholesale replacement of `Settings` (profile, config, reset, Easy
/// apply) routes through this, so no path field can be left showing a stale
/// value. SABOTAGE (env-gated, test-only) skips the write, leaving the buffer
/// stale for the R2-6 regression tests.
fn sync_path_text(path: &std::path::Path, text: &mut String) {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_SKIP_PATH_SYNC") {
        return;
    }
    *text = path.display().to_string();
}

/// Re-sync every editable path buffer after something replaced `settings`
/// wholesale (profile load, config load, reset, Easy mode). One helper so a
/// new path field cannot be left stale by only one of the call sites.
fn sync_asset_texts(
    settings: &Settings,
    out_dir_text: &mut String,
    ir_file_text: &mut String,
    room_json_text: &mut String,
    head_mesh_text: &mut String,
) {
    sync_path_text(&settings.out_dir, out_dir_text);
    sync_path_text(&settings.ir_file, ir_file_text);
    sync_path_text(&settings.room_json, room_json_text);
    sync_path_text(&settings.head_mesh, head_mesh_text);
}

/// The limiter law's plot range, in dBFS: low enough to show the quiet part of
/// the curve, high enough that a source hotter than 0 dBFS stays visible.
const LIMITER_LAW_MIN_DB: f32 = -24.0;
const LIMITER_LAW_MAX_DB: f32 = 12.0;

/// The three series on the limiter-law plot: the steady-state transfer
/// (`min(input, ceiling)`), the unity diagonal, and the guard aim point. One
/// point per half dB across the whole range, so overdrive past 0 dBFS is
/// sampled exactly like the legal range.
/// The three plotted series, each a list of (input dBFS, output dB) points.
type LimiterLawSeries = (Vec<(f32, f32)>, Vec<(f32, f32)>, Vec<(f32, f32)>);

fn limiter_law_points(ceiling_db: f32, guard_db: f32) -> LimiterLawSeries {
    let guard_line = ceiling_db - guard_db;
    let steps = ((LIMITER_LAW_MAX_DB - LIMITER_LAW_MIN_DB) / 0.5).round() as i32;
    let limited = (0..=steps)
        .map(|i| {
            let x = LIMITER_LAW_MIN_DB + i as f32 * 0.5;
            (x, x.min(ceiling_db))
        })
        .collect();
    let unity = vec![
        (LIMITER_LAW_MIN_DB, LIMITER_LAW_MIN_DB),
        (LIMITER_LAW_MAX_DB, LIMITER_LAW_MAX_DB),
    ];
    let guard = vec![
        (LIMITER_LAW_MIN_DB, guard_line),
        (LIMITER_LAW_MAX_DB, guard_line),
    ];
    (limited, unity, guard)
}

/// Draw the limiter-law plot on the Mastering page.
fn limiter_law_plot(ui: &mut egui::Ui, ceiling_db: f32, guard_db: f32) {
    let (limited, unity, guard) = limiter_law_points(ceiling_db, guard_db);
    linear_plot(
        ui,
        LIMITER_LAW_MIN_DB,
        LIMITER_LAW_MAX_DB,
        "input dBFS",
        LIMITER_LAW_MIN_DB,
        LIMITER_LAW_MAX_DB,
        "output dB",
        &[
            PlotSeries {
                label: "unity (no limiting)",
                color: egui::Color32::from_rgb(122, 136, 156),
                points: unity,
                fill: false,
            },
            PlotSeries {
                label: "ceiling law: y = min(x, ceiling)",
                color: egui::Color32::from_rgb(96, 190, 230),
                points: limited,
                fill: false,
            },
            PlotSeries {
                label: "guard aim point (ceiling − guard)",
                color: egui::Color32::from_rgb(240, 182, 92),
                points: guard,
                fill: false,
            },
        ],
        90.0,
    );
}

/// Quote one word for the MCP command preview, mirroring
/// `settings::shell_quote` (private to that module, which this lane must not
/// edit): safe words stay bare, anything else is single-quoted, and an
/// embedded `'` becomes `'\''`.
fn mcp_quote(arg: &str) -> String {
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

/// The command the MCP panel shows and copies: the binary PATH resolved, or
/// `abras-mcp` when none did, with `--repo` and the opt-in write flag.
fn mcp_command_line(bin: &str, repo: &str, writes: bool, install_prefix: &str) -> String {
    let mut s = mcp_quote(bin);
    s.push_str(" --repo ");
    s.push_str(&mcp_quote(repo));
    if !install_prefix.is_empty() && !mcp_prefix_sabotage() {
        s.push_str(" --install-prefix ");
        s.push_str(&mcp_quote(install_prefix));
    }
    if writes {
        s.push_str(" --enable-writes");
    }
    s
}

/// SABOTAGE (env-gated, test-only): omit `--install-prefix` from the copied
/// command and the client config, so the MCP panel test reds.
fn mcp_prefix_sabotage() -> bool {
    std::env::var_os("ABRAS_SABOTAGE_GUI_MCP_PREFIX").is_some()
}

/// The sample MCP client config, in the `claude_desktop_config.json` shape
/// `scripts/master-setup.sh --mcp-hint` prints.
fn mcp_client_config(bin: &str, repo: &str, writes: bool, install_prefix: &str) -> String {
    let mut args = vec![
        serde_json::Value::from("--repo"),
        serde_json::Value::from(repo),
    ];
    if !install_prefix.is_empty() && !mcp_prefix_sabotage() {
        args.push(serde_json::Value::from("--install-prefix"));
        args.push(serde_json::Value::from(install_prefix));
    }
    if writes {
        args.push(serde_json::Value::from("--enable-writes"));
    }
    let cfg = serde_json::json!({
        "mcpServers": {
            "abras": {
                "command": bin,
                "args": args,
            }
        }
    });
    serde_json::to_string_pretty(&cfg).unwrap_or_else(|_| cfg.to_string())
}

/// Plan one file, with no UI: the body `run_dry_run` hands to its worker.
fn plan_dry_run(
    src: PathBuf,
    dst: PathBuf,
    cfg: &abras_core::stages::RenderCfg,
    tools: &Tools,
    caps: &Caps,
) -> DryRun {
    match pipeline::plan_file(&src, &dst, cfg, tools, caps) {
        Ok(p) => {
            let mut lines = vec![
                format!(
                    "source   {}{}  [{} ch, {} Hz, {}, {}]",
                    p.info.codec_name,
                    p.info
                        .profile
                        .as_deref()
                        .map(|x| format!(" ({x})"))
                        .unwrap_or_default(),
                    p.info.channels,
                    p.info.sample_rate,
                    p.info.layout.clone().unwrap_or_else(|| "?".into()),
                    p.info
                        .bits
                        .map(|b| format!("{b}-bit"))
                        .unwrap_or_else(|| "? bit".into()),
                ),
                format!(
                    "order    {}  mask {}  stage {}",
                    mask::format_order(&p.order),
                    mask::format_mask_hex(p.mask),
                    p.stage.label()
                ),
                format!("rate     {} Hz working", p.working_rate),
                String::new(),
                "chain".to_string(),
            ];
            for step in &p.chain {
                lines.push(format!("  {step}"));
            }
            lines.push(String::new());
            lines.push("decode".to_string());
            lines.push(format!("  {}", p.input_args.join(" ")));
            lines.push(String::new());
            lines.push("encode".to_string());
            lines.push(format!("  {}", p.encode_cmd.join(" ")));
            for w in &p.warnings {
                lines.push(format!("warning: {w}"));
            }
            DryRun {
                src,
                lines,
                error: None,
            }
        }
        Err(e) => DryRun {
            src,
            lines: vec![
                "This file cannot be rendered with the current settings.".to_string(),
                String::new(),
                format!("  {e}"),
            ],
            error: Some(e.to_string()),
        },
    }
}

/// What the daemon controls must do with their socket this frame.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PlaybackSocketDecision {
    /// The client already points at the right socket.
    Keep,
    /// The Easy wizard's audition daemon proved ready with a completed PCM
    /// handshake; stream through it.
    Audition(PathBuf),
    /// The audition daemon is gone; go back to the default socket.
    Default,
}

/// Follow the Easy wizard's audition slot: while it holds a socket, the
/// Playback window's control path (and the PCM path derived from it by
/// `playback::pcm_socket_path`) is the audition daemon's; when the slot
/// empties, the default socket comes back. Pure so the transition is testable.
fn playback_socket_decision(
    current: Option<&std::path::Path>,
    slot: Option<&std::path::Path>,
) -> PlaybackSocketDecision {
    match (slot, current) {
        (Some(slot), Some(current)) if slot == current => PlaybackSocketDecision::Keep,
        (Some(slot), _) => PlaybackSocketDecision::Audition(slot.to_path_buf()),
        (None, Some(_)) => PlaybackSocketDecision::Default,
        (None, None) => PlaybackSocketDecision::Keep,
    }
}

/// The one-line chrome text for a refused live command, or `None` when the
/// daemon has not refused anything since its last successful reply.
///
/// The Live-chain controls (room, head, output trim, renderer) send their
/// command and show a local "requested" status. The daemon's typed `ok:false`
/// refusal is latched in the IPC client; this is the single formatting point
/// the Playback window draws, so `unknown_room` or
/// `latency_change_requires_reactivate` is visible where the control was
/// pressed instead of only in the A/B window.
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_REFUSAL_CHROME=1`
/// restores the old silent chrome, so `a_live_refusal_is_named_in_the_chrome`
/// goes red.
fn live_refusal_line(refusal: Option<&ipc::CommandRefusal>) -> Option<String> {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_REFUSAL_CHROME") {
        return None;
    }
    refusal.map(ToString::to_string)
}

/// The daemon snapshot the HUD may present as live. `live_state` keeps the last
/// snapshot after the socket drops, but the HUD must not report it as live: with
/// no connection the explicit "no live daemon" row is the truth, and stale
/// counters with no freshness marker would read as current.
///
/// Sabotage (test-only, `1`): `ABRAS_SABOTAGE_GUI_STALE_HUD_DAEMON` presents the
/// cached snapshot even when disconnected.
fn live_daemon_for_hud(
    connected: bool,
    state: Option<ipc::DaemonState>,
) -> Option<ipc::DaemonState> {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_STALE_HUD_DAEMON") {
        return state;
    }
    if connected { state } else { None }
}

/// Whether a picker result may be applied now. A running render reports its
/// queue row states by index into `self.queue`, so a result whose apply path
/// rebuilds that list (the queue add and the output-folder change) must wait
/// for the run to end; every other target only edits settings for the next
/// render and is safe to apply immediately.
///
/// Sabotage (test-only, `1`): `ABRAS_SABOTAGE_GUI_PICK_MID_RUN` lets a pick
/// rebuild the queue mid-render, so its test can be shown red without editing
/// the tree.
fn picked_change_may_replace_the_queue(running: bool, target: PickTarget) -> bool {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_PICK_MID_RUN") {
        return true;
    }
    !running || !matches!(target, PickTarget::Queue | PickTarget::OutDir)
}

/// Whether a finished queue-discovery pass may replace `self.queue`. Scans are
/// spawned while the window is idle, but one can finish after a render has
/// started; that render reports its rows by index into the queue it started
/// with, so a scan landing mid-run would relabel every row (and the meter
/// cards, which read their titles through the same indices). The scan result
/// is dropped rather than deferred: the queue already names exactly what is
/// rendering, and the discovery belongs to the pre-run settings.
///
/// Sabotage (test-only, `1`): `ABRAS_SABOTAGE_GUI_SCAN_MID_RUN` applies the
/// scan even while a render is running, so its test can be shown red without
/// editing the tree.
fn a_scan_result_may_replace_the_queue(running: bool, generation_matches: bool) -> bool {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_SCAN_MID_RUN") {
        return generation_matches;
    }
    !running && generation_matches
}

/// The tracking enable latch after one poll. A dropped socket clears it at
/// once, even with a stale snapshot cached; a snapshot whose tracker is on
/// clears it too (the snapshot then gates the pose sliders by itself). The
/// panel's 2 s expiry is a backstop, not the only way out.
///
/// Sabotage (test-only, `1`): `ABRAS_SABOTAGE_GUI_KEEP_STALE_LATCH` keeps the
/// latch regardless, so its test can be shown red without editing the tree.
fn latch_after_poll(
    connected: bool,
    tracking: Option<&ipc::DaemonTracking>,
    requested_at: Option<std::time::Instant>,
) -> Option<std::time::Instant> {
    if ipc::gui_sabotage("ABRAS_SABOTAGE_GUI_KEEP_STALE_LATCH") {
        return requested_at;
    }
    if !connected || tracking.is_some_and(|tracking| tracking.enabled) {
        None
    } else {
        requested_at
    }
}

/// The display name a loaded `abras-profile/2` sidecar should carry: its own
/// `name` field when stated, else the file stem. Never the panel's previous
/// name — that belongs to a different profile.
fn profile_display_name(value: &serde_json::Value, path: &std::path::Path) -> String {
    value
        .get("name")
        .and_then(|n| n.as_str())
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            path.file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default()
        })
}

/// Arm-or-confirm state machine behind the Profiles page's two-step delete.
///
/// The first click on a sidecar arms it and returns `false`; only a second
/// click on the *same* sidecar returns `true` (the caller then removes the
/// file). Clicking a different sidecar re-arms against that one instead of
/// deleting anything, so an armed delete can never fall through to the row the
/// pointer happened to land on next.
fn delete_arm_click(arm: &mut Option<PathBuf>, path: &std::path::Path) -> bool {
    if arm.as_deref() == Some(path) {
        *arm = None;
        true
    } else {
        *arm = Some(path.to_path_buf());
        false
    }
}

/// Whether a loaded audition is the rack's source: only a session that is
/// producing (or holding) audio may take the display from a render. Idle,
/// stopped, ended and failed sessions leave the last render's numbers up.
fn live_preview_active(state: playback::PlaybackState) -> bool {
    matches!(
        state,
        playback::PlaybackState::Playing | playback::PlaybackState::Paused
    )
}

/// Consume a close request from the HUD viewport. The viewport closure cannot
/// touch the app, so it stores the request in `close`; this returns the new
/// `show_hud` and clears the latch. A close request always wins: the toggle
/// must agree with a window the operator has already dismissed.
fn hud_after_close_request(show_hud: bool, close: &AtomicBool) -> bool {
    if close.swap(false, Ordering::SeqCst) {
        false
    } else {
        show_hud
    }
}

/// Filesystem-safe stem for a profile name.
fn slugify(name: &str) -> String {
    let mut s = String::new();
    let mut pending_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
            pending_dash = false;
        } else if !pending_dash && !s.is_empty() {
            s.push('-');
            pending_dash = true;
        }
    }
    s.trim_end_matches('-').to_string()
}

/// Write an editable per-ear landmark seed template in the scan CLI's interchange schema:
/// `{"ear":"left"|"right","landmarks_uv":[[u,v], ...]}` with exactly 11 pairs normalized to
/// `0..=1` in [`EAR_LANDMARK_NAMES`] order.
///
/// Every placeholder pair is the frame centre `[0.5, 0.5]`: the file parses, but an unedited
/// template is visibly unclicked. There is no detector — these are manual frame-0 UV seeds —
/// so the template is the input, not a guess.
fn write_landmark_template(path: &std::path::Path, side: &str) -> Result<(), String> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create `{}`: {e}", dir.display()))?;
    }
    let pairs: Vec<[f64; 2]> = (0..EAR_LANDMARK_NAMES.len()).map(|_| [0.5, 0.5]).collect();
    let value = serde_json::json!({
        "ear": side,
        "landmarks_uv": pairs,
        "note": format!(
            "manual frame-0 UV seeds, normalized 0..=1, in EAR_LANDMARK_NAMES order: {}",
            EAR_LANDMARK_NAMES.join(", ")
        ),
    });
    let text = serde_json::to_string_pretty(&value)
        .map_err(|e| format!("cannot serialise the {side} landmark template: {e}"))?;
    std::fs::write(path, text + "\n").map_err(|e| format!("cannot write `{}`: {e}", path.display()))
}

/// Resolve the measured SOFA for a HUTUBS subject, exactly as the scan CLI does:
/// `$ABRAS_HUTUBS_SOFA_DIR`, else the CSV's own directory.
fn resolve_hutubs_sofa(csv: &std::path::Path, subject_id: u32) -> Result<PathBuf, String> {
    let dir = std::env::var_os("ABRAS_HUTUBS_SOFA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            csv.parent()
                .unwrap_or_else(|| std::path::Path::new("."))
                .to_path_buf()
        });
    let entries = std::fs::read_dir(&dir)
        .map_err(|e| format!("cannot read HUTUBS SOFA directory `{}`: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                return false;
            };
            if !name.ends_with("_HRIRs_measured_uncompressed.sofa") {
                return false;
            }
            name.strip_prefix("pp")
                .and_then(|rest| rest.split('_').next())
                .and_then(|number| number.parse::<u32>().ok())
                == Some(subject_id)
        })
        .collect();
    paths.sort();
    paths.into_iter().next().ok_or_else(|| {
        format!(
            "matched HUTUBS subject pp{subject_id} has no measured SOFA \
             (`pp{subject_id}_HRIRs_measured_uncompressed.sofa`) in `{}`; set \
             ABRAS_HUTUBS_SOFA_DIR to the directory holding the HUTUBS measured sets",
            dir.display()
        )
    })
}

/// Write the matched subject's measured HRIRs with the ITD rescaled to its head
/// width. Same arithmetic as the scan CLI: target radius = x1 cm / 200.
fn export_hutubs_sofa(
    settings: &Settings,
    subject_id: u32,
    out: &std::path::Path,
) -> Result<String, String> {
    let csv = &settings.hutubs_csv;
    if csv.as_os_str().is_empty() {
        return Err("the HUTUBS CSV path is empty".to_string());
    }
    let table = AnthropometryTable::from_path(csv)
        .map_err(|e| format!("cannot parse `{}`: {e}", csv.display()))?;
    let row = table.subject(subject_id).ok_or_else(|| {
        format!("matched HUTUBS subject pp{subject_id} is missing from the table")
    })?;
    let head_width_cm = row.value("x1").map_err(|e| {
        format!("matched HUTUBS subject pp{subject_id} has no usable x1 (head width): {e}")
    })?;
    let target_radius_m = head_width_cm / 200.0;
    let source_path = resolve_hutubs_sofa(csv, subject_id)?;
    let mut sofa = abras_core::sofa::read_sofa_file(&source_path)
        .map_err(|e| format!("cannot read measured SOFA `{}`: {e}", source_path.display()))?;
    let source_radius_m = abras_core::plus::derive_effective_radius_m(&sofa).map_err(|e| {
        format!(
            "`{}`: cannot derive the source head radius: {e}",
            source_path.display()
        )
    })?;
    abras_core::sofa::customize_sofa_itd(&mut sofa, target_radius_m, source_radius_m)
        .map_err(|e| format!("ITD customization failed: {e}"))?;
    abras_core::sofa::write_sofa_file(out, &sofa)
        .map_err(|e| format!("cannot write `{}`: {e}", out.display()))?;
    Ok(format!(
        "SOFA pp{subject_id:02}: {} directions, {} taps/ear, {:.0} Hz · head width \
         {head_width_cm:.2} cm -> ITD target {target_radius_m:.4} m (source \
         {source_radius_m:.4} m) · wrote {}",
        sofa.m,
        sofa.n,
        sofa.sampling_rate_hz,
        out.display()
    ))
}

/// Write the panel as an `abras-profile/2` sidecar at an arbitrary path (G5).
///
/// The document is exactly what a Bake writes — [`Settings::profile_json`], so
/// every asset is recorded with its sha256 and a later load can prove the
/// bytes. The display name is the panel's name, or the file stem when the panel
/// has none. A missing parent directory is created; a profile the schema cannot
/// express (a 3D panel with no loadable head, for one) is refused with the
/// writer's own message rather than written.
fn save_profile_to(settings: &Settings, path: &std::path::Path) -> Result<(), String> {
    let name = if settings.profile_name.trim().is_empty() {
        path.file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "profile".to_string())
    } else {
        settings.profile_name.trim().to_string()
    };
    let profile = settings.profile_json(&name, None, None, None)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create `{}`: {error}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(&profile)
        .map_err(|error| format!("cannot serialize the profile: {error}"))?;
    std::fs::write(path, text + "\n")
        .map_err(|error| format!("cannot write `{}`: {error}", path.display()))
}

/// Build and write one profile. Runs on the Bake worker, never on the UI thread.
fn bake_profile(
    settings: &Settings,
    name: &str,
    hutubs: Option<(u32, f64)>,
) -> (bool, Vec<String>) {
    let slug = slugify(name);
    if slug.is_empty() {
        return (
            false,
            vec!["profile name must contain at least one letter or digit".to_string()],
        );
    }
    let dir = &settings.profile_dir;
    if dir.as_os_str().is_empty() {
        // An empty folder would silently resolve `{slug}.json` against whatever
        // directory the GUI was launched from.
        return (
            false,
            vec!["choose a profiles folder before baking".to_string()],
        );
    }
    if let Err(e) = std::fs::create_dir_all(dir) {
        return (
            false,
            vec![format!("cannot create `{}`: {e}", dir.display())],
        );
    }
    let json_path = dir.join(format!("{slug}.json"));
    let mut lines = Vec::new();
    let mut ok = true;

    // Materialise the head SOFA next to the sidecar first: its path and hash are
    // what the profile records, so the asset must exist before the JSON is built.
    let mut sofa_asset: Option<PathBuf> = None;
    if settings.bake_export_sofa {
        if let Some((id, _)) = hutubs {
            let sofa_path = dir.join(format!("{slug}.sofa"));
            match export_hutubs_sofa(settings, id, &sofa_path) {
                Ok(line) => {
                    lines.push(line);
                    sofa_asset = Some(sofa_path);
                }
                Err(e) => {
                    ok = false;
                    lines.push(format!("SOFA export failed: {e}"));
                }
            }
        } else if let Some(src) = settings.sofa_path() {
            let dst = dir.join(format!("{slug}.sofa"));
            if src == dst {
                lines.push(format!("measured SOFA already at `{}`", dst.display()));
                sofa_asset = Some(dst);
            } else {
                match std::fs::copy(&src, &dst) {
                    Ok(_) => {
                        lines.push(format!(
                            "copied measured SOFA `{}` -> `{}`",
                            src.display(),
                            dst.display()
                        ));
                        sofa_asset = Some(dst);
                    }
                    Err(e) => {
                        ok = false;
                        lines.push(format!(
                            "cannot copy SOFA `{}` -> `{}`: {e}",
                            src.display(),
                            dst.display()
                        ));
                    }
                }
            }
        }
    }
    match settings.profile_json(name, hutubs, sofa_asset.as_deref(), None) {
        Ok(profile) => match serde_json::to_string_pretty(&profile) {
            Ok(text) => match std::fs::write(&json_path, text + "\n") {
                Ok(()) => lines.push(format!(
                    "wrote abras-profile/2 sidecar `{}`",
                    json_path.display()
                )),
                Err(e) => {
                    ok = false;
                    lines.push(format!("cannot write `{}`: {e}", json_path.display()));
                }
            },
            Err(e) => {
                ok = false;
                lines.push(format!("cannot serialize the profile: {e}"));
            }
        },
        Err(e) => {
            ok = false;
            lines.push(format!("profile not written: {e}"));
        }
    }
    (ok, lines)
}

/// The dB window a meter scale draws, named with its endpoints so the selector
/// says what changes instead of only `rack`/`full`/`legacy`.
fn meter_scale_label(scale: MeterScale) -> &'static str {
    if scale == MeterScale::RACK {
        "rack -36..+6 dB"
    } else if scale == MeterScale::LEGACY {
        "legacy -60..0 dB"
    } else {
        "full -60..+6 dB"
    }
}

fn upmix_mode_label(mode: UpmixMode) -> &'static str {
    match mode {
        UpmixMode::Legacy => "legacy PAE+APES 2.0→7.1",
        UpmixMode::ExactItu => "exact-ITU 2.0→7.1.4/9.1.6",
        UpmixMode::Immersive3d => "immersive-3D decorrelated",
    }
}

fn upmix_layout_label(layout: UpmixLayout) -> &'static str {
    match layout {
        UpmixLayout::Surround714 => "7.1.4",
        UpmixLayout::Surround916 => "9.1.6",
        UpmixLayout::Hoa7 => "hoa7 (binaural, anechoic)",
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        // The dependency scan runs once, off the UI thread, from the first
        // frame; the latch makes every later frame a no-op.
        self.kick_health_scan(ctx);
        // The app opens on the mode chooser. While it is up nothing else
        // draws, so no Advanced control is reachable behind the window.
        if self.mode_chosen.is_none() {
            self.mode_chooser_frame(ctx);
            return;
        }
        // The Easy wizard's audition daemon, when one is ready, is the live
        // target for the Playback window; otherwise the default socket stays.
        self.sync_playback_socket();
        // Meter ballistics run on wall-clock time, not audio time. An offline batch
        // renders many times faster than real time, so a fall driven by block count
        // collapses between two frames; the limiter's atomics hold the maxima of
        // every block since the last frame, and this is where they are consumed.
        // `stable_dt` is clamped so a stalled frame cannot empty a meter in one step.
        let meter_dt = ctx.input(|i| i.stable_dt).clamp(1.0 / 120.0, 0.1) as f64;
        for (_, display, _) in self.cards.list() {
            let reading = display.meters.limiter().take();
            display.limiter_display().consume(&reading, meter_dt);
            // The card's own meters get the same wall-clock law on the block
            // maxima the meter tap left behind: instant attack, PPM Type II
            // fall, and a hold latch that outlives the render.
            let slot_peaks = display.meters.slot_peaks();
            let out_peaks = display.meters.peaks();
            let mut levels = display.levels();
            for (f, lin) in levels.iter_mut().zip(slot_peaks.iter()) {
                f.update_linear(*lin, meter_dt);
            }
            let out_from = abras_core::dsp::SLOTS;
            for (j, f) in levels[out_from..].iter_mut().enumerate() {
                f.update_linear(out_peaks[abras_core::meter::IN_CHANNELS + j], meter_dt);
            }
        }
        // A live preview session publishes the same readings from its own
        // limiter. Its telemetry is switched on only while the TruePeak tab is
        // visible; hidden, the sender pays one relaxed atomic load per chunk.
        if let Some(player) = self.player.as_ref() {
            player.set_meter_watched(self.tab == Tab::TruePeak);
            let reading = player.meters().limiter().take();
            player
                .limiter_display()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .consume(&reading, meter_dt);
        }
        self.poll_queue_scan();
        self.apply_atmos_marks();
        self.kick_atmos_probe();
        self.drain_atmos_bus();
        self.poll_player_loading(ctx);
        self.poll_xtc(ctx);
        self.poll_scan_job(ctx);
        self.poll_bridge_job(ctx);
        if self.profiles_dirty && !self.bake.lock().map(|b| b.running).unwrap_or(false) {
            self.refresh_profiles();
        }
        self.poll_ab(ctx);
        self.poll_live(ctx);
        // Global keyboard shortcuts when no text input has focus.
        if !ctx.wants_keyboard_input() {
            let (start_key, dry_key, esc_key) = ctx.input(|i| {
                let cmd = i.modifiers.command || i.modifiers.ctrl;
                (
                    cmd && i.key_pressed(egui::Key::Enter),
                    cmd && i.key_pressed(egui::Key::D),
                    i.key_pressed(egui::Key::Escape),
                )
            });
            let running = self.runner.is_running()
                || self.xtc_job.as_ref().is_some_and(|job| job.is_running());
            if esc_key && running {
                self.runner.cancel();
                if let Some(job) = &self.xtc_job {
                    job.cancel();
                }
                self.status = "cancelling…".to_string();
            } else if start_key && !running && self.caps().is_some() && !self.queue.is_empty() {
                self.start_run();
            } else if dry_key && !running && !self.queue.is_empty() {
                self.run_dry_run();
            }
        }
        // The palette is installed on a change, not every frame: `apply` rewrites
        // egui's stored styles, and doing that sixty times a second would throw away
        // the caching it keeps them for.
        if self.installed != Some(self.palette) {
            self.palette.apply(ctx);
            self.installed = Some(self.palette);
        }
        // A click selects a file after the panels above it have already drawn, so
        // the scroll-to-selection pass belongs to the next frame, when every
        // sibling list sees the same selection.
        self.scroll_selected = std::mem::take(&mut self.scroll_selected_next);
        self.top_panel(ctx);
        self.bottom_panel(ctx);
        self.queue_panel(ctx);
        self.central_panel(ctx);
        self.windows(ctx);
        self.handle_drops(ctx);
        // The meters decay on the render thread, so a live meter needs a redraw
        // clock. PPM Type II fall is read at 60 fps while work is live — EBU
        // Tech 3341 asks for at least 10 Hz, and 16 ms keeps the ballistic law
        // wall-clock exact instead of quantised to a coarse frame. When nothing
        // is active the window goes quiet.
        let playing = self
            .player
            .as_ref()
            .is_some_and(|p| p.state() == playback::PlaybackState::Playing);
        if self.runner.is_running() || playing {
            self.last_repaint = std::time::Instant::now();
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.last_repaint.elapsed() < std::time::Duration::from_millis(400) {
            ctx.request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
}

/// One detailed multi-arch audit as report lines.
///
/// The first line is the library's own coverage summary: the audited targets by
/// name plus every target the installed `nvcc` rejected, with its reason. The
/// rest are the accepted targets' instruction counts and Tensor Core opcodes.
/// The GUI used the `audit_multi_arch_ozaki2_sass` compatibility wrapper, which
/// returns only `reports`; a report built from it could not name a skipped
/// target, so the coverage line was unverifiable.
#[cfg(feature = "cuda")]
fn multi_arch_audit_lines(kernel: &str, audit: &abras_cuda::MultiArchSassAudit) -> Vec<String> {
    let mut lines = vec![format!("  {kernel}: {}", audit.coverage_summary())];
    for r in &audit.reports {
        let mma = if r.mma_opcodes.is_empty() {
            String::new()
        } else {
            format!(" · MMA: {}", r.mma_opcodes.join(", "))
        };
        lines.push(format!(
            "    ✓ {:<8} {:>5} SASS instrs (0 FMA){}",
            r.arch, r.sass_instructions, mma
        ));
    }
    lines
}

/// One compact line for a module audit: the module, every audited target and
/// every skipped target with its reason. The module auditors cover kernels that
/// have no hand-written per-arch row (FDTD, raytrace, FFT, NTT, BEM, pose bus),
/// so the line must still answer "audited on what, skipped on what" — the same
/// question the detailed rows answer per arch.
#[cfg(feature = "cuda")]
fn module_audit_line(module: &str, audit: &abras_cuda::MultiArchSassAudit) -> String {
    format!("  ✓ {module}: {}", audit.coverage_summary())
}

/// Multi-arch SASS audit entry point shared by the detailed and module matrices.
#[cfg(feature = "cuda")]
type MultiArchAuditFn = fn() -> Result<abras_cuda::MultiArchSassAudit, String>;

fn run_cuda_sass_audit_report() -> (bool, Vec<String>) {
    #[cfg(feature = "cuda")]
    {
        let mut lines = Vec::new();
        if !abras_cuda::nvcc_toolchain_available() {
            lines.push(
                "nvcc / cuobjdump not found in PATH — install the NVIDIA CUDA Toolkit (12.8+ for sm_120a Blackwell) to run SASS verification."
                    .to_string(),
            );
            return (false, lines);
        }
        let mut all_ok = true;
        match abras_cuda::audit_all_cuda_kernels_sass(None) {
            Ok(audits) => {
                let arch = audits.first().map(|a| a.arch.as_str()).unwrap_or("unknown");
                lines.push(format!(
                    "[1/4] All {} embedded CUDA kernels audited at {arch} (0 PTX/SASS FMA):",
                    audits.len()
                ));
                for a in &audits {
                    let mma = if a.mma_opcodes.is_empty() {
                        String::new()
                    } else {
                        format!(" · MMA: {}", a.mma_opcodes.join(", "))
                    };
                    lines.push(format!(
                        "  ✓ {:<22} {} SASS instrs (0 FMA){}",
                        a.name, a.sass_instructions, mma
                    ));
                }
            }
            Err(e) => {
                all_ok = false;
                lines.push(format!("[1/4] FAILED kernel SASS audit: {e}"));
            }
        }
        // Every detailed multi-arch auditor, not the `audit_multi_arch_ozaki2_sass`
        // compatibility wrapper: the wrapper returns only the accepted reports,
        // so a GUI line built from it cannot say what `nvcc` skipped. Each audit
        // prints its own coverage summary, which names both lists.
        let detailed: [(&str, MultiArchAuditFn); 5] = [
            (
                "ozaki2_blackwell_mma",
                abras_cuda::audit_multi_arch_ozaki2_sass_detailed,
            ),
            (
                "ozaki2_optimal_q",
                abras_cuda::audit_multi_arch_optimal_q_sass,
            ),
            ("fdn_bins", abras_cuda::audit_multi_arch_fdn_bins_sass),
            ("nupola_mac", abras_cuda::audit_multi_arch_nupola_mac_sass),
            ("room_tail", abras_cuda::audit_multi_arch_room_tail_sass),
        ];
        lines.push(format!(
            "[2/4] Detailed multi-arch SASS audits ({} kernels; audited and skipped targets named):",
            detailed.len()
        ));
        for (kernel, audit) in detailed {
            match audit() {
                Ok(audit) => lines.extend(multi_arch_audit_lines(kernel, &audit)),
                Err(e) => {
                    all_ok = false;
                    lines.push(format!(
                        "  ✗ {kernel}: FAILED detailed multi-arch SASS audit: {e}"
                    ));
                }
            }
        }
        // The module auditors: every remaining CUDA module the engine offloads,
        // one compact row each (module, audited targets, skipped-or-passed).
        // Without these the report covered 5 of the 13 multi-arch audits and
        // could not name a skipped target for FDTD, raytrace, FFT, NTT, BEM or
        // the pose bus.
        let modules: [(&str, MultiArchAuditFn); 8] = [
            ("fdtd_3d", abras_cuda::audit_multi_arch_fdtd_3d_sass),
            ("fdtd_rlc", abras_cuda::audit_multi_arch_fdtd_rlc_sass),
            (
                "raytrace_hoa",
                abras_cuda::audit_multi_arch_raytrace_hoa_sass,
            ),
            (
                "stockham_fft_f64",
                abras_cuda::audit_multi_arch_stockham_fft_f64_sass,
            ),
            (
                "goldilocks_ntt",
                abras_cuda::audit_multi_arch_goldilocks_ntt_sass,
            ),
            ("bem_matvec", abras_cuda::audit_multi_arch_bem_matvec_sass),
            ("bem_aca", abras_cuda::audit_multi_arch_bem_aca_sass),
            ("pose_bus", abras_cuda::audit_multi_arch_pose_bus_sass),
        ];
        lines.push(format!(
            "[3/4] Module multi-arch SASS audits ({} modules; target, arch list, skipped-or-passed):",
            modules.len()
        ));
        for (module, audit) in modules {
            match audit() {
                Ok(audit) => lines.push(module_audit_line(module, &audit)),
                Err(e) => {
                    all_ok = false;
                    lines.push(format!("  ✗ {module}: FAILED multi-arch SASS audit: {e}"));
                }
            }
        }
        match abras_cuda::verify_sass_auditor_catches_fmad_sabotage(None) {
            Ok(hits) => {
                lines.push(format!(
                    "[4/4] Sabotage negative control (--fmad=true): caught {hits} DFMA/FFMA contraction(s) ✓"
                ));
            }
            Err(e) => {
                all_ok = false;
                lines.push(format!("[4/4] FAILED sabotage control: {e}"));
            }
        }
        (all_ok, lines)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut lines = Vec::new();
        match abras_core::blackwell::compile_and_audit_cuda_sass("sm_75") {
            abras_core::blackwell::CudaAuditStatus::VerifiedSass {
                arch,
                sass_instructions,
            } => {
                lines.push(format!(
                    "✓ Verified core reference CUDA kernels at {arch}: {sass_instructions} SASS instructions, 0 FMA."
                ));
                lines.push(
                    "Note: rebuild abras-gui with `--features cuda` to enable full 6-kernel GPU offload and ten-target Tensor Core SASS auditing."
                        .to_string(),
                );
                (true, lines)
            }
            abras_core::blackwell::CudaAuditStatus::ToolchainUnavailable {
                ptx_reference_instructions,
            } => {
                lines.push(format!(
                    "nvcc/cuobjdump unavailable in PATH; embedded PTX reference verified ({ptx_reference_instructions} instructions, 0 FMA)."
                ));
                lines.push(
                    "Rebuild with `--features cuda` on a CUDA Toolkit host for full 6-kernel + ten-target SASS verification."
                        .to_string(),
                );
                (false, lines)
            }
            abras_core::blackwell::CudaAuditStatus::Failed(msg) => {
                lines.push(format!("CUDA SASS audit failed: {msg}"));
                (false, lines)
            }
        }
    }
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 820.0])
            .with_min_inner_size([900.0, 620.0])
            .with_title("ABRAS"),
        // Glow, not Wgpu: this has to come up on an old Windows GPU driver and on a
        // Wayland compositor with no hardware acceleration, and it does so on GL.
        ..Default::default()
    };
    eframe::run_native("ABRAS", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::room::{RoomPreset, ShoeboxPreset};

    /// One method's source text, from `fn <name>(` to the next method at the
    /// same indentation.
    ///
    /// `App` owns worker threads, the audio runner and the IPC client, so a
    /// headless egui frame cannot construct the tab bodies. The tab routing and
    /// the panel's field wiring are pinned here; the behavioural half — every
    /// field reaching the 3D render config — is
    /// `settings::tests::physics_anatomy_and_external_assets_forward_to_render_cfg`.
    fn method_source(name: &str) -> &'static str {
        let src = include_str!("main.rs");
        let method = format!("    fn {name}(");
        let free = format!("\nfn {name}(");
        let start = if let Some(i) = src.find(&method) {
            i
        } else if let Some(i) = src.find(&free) {
            i + 1
        } else {
            panic!("method `{name}` is gone from main.rs");
        };
        let after = &src[start..];
        let len = after
            .find("\nfn ")
            .into_iter()
            .chain(after.find("\n    fn "))
            .min()
            .unwrap_or(after.len());
        &src[start..start + len]
    }

    /// The player-open poll: a result wins as soon as it is queued (even past
    /// the deadline — the worker finished, only the frame was late), an empty
    /// channel is Pending until the deadline and Expired after it, and a
    /// dropped worker is Lost, never a silent Pending that hides the failure.
    #[test]
    fn player_open_poll_separates_pending_expiry_done_and_loss() {
        use std::time::Duration;
        let started = std::time::Instant::now();
        let deadline = Duration::from_secs(10);
        let midway = started + Duration::from_secs(1);
        let past = started + deadline + Duration::from_secs(1);

        let (tx, rx) = std::sync::mpsc::channel::<Result<i32, String>>();
        assert_eq!(poll_load(&rx, started, midway, deadline), LoadPoll::Pending);
        tx.send(Ok(7)).expect("the test receiver is alive");
        assert_eq!(
            poll_load(&rx, started, past, deadline),
            LoadPoll::Done(Ok(7)),
            "a queued result wins even when the deadline has passed"
        );

        let (tx, rx) = std::sync::mpsc::channel::<Result<i32, String>>();
        assert_eq!(
            poll_load(&rx, started, past, deadline),
            LoadPoll::Expired,
            "an empty channel past the deadline must expire"
        );
        drop(tx);
        assert_eq!(
            poll_load(&rx, started, midway, deadline),
            LoadPoll::Lost,
            "a dropped worker must be a loss, not an endless pending"
        );
    }

    /// The operator report: the Body & physics panel was reachable only from
    /// the Normal page. 3D → Spatial must render the same shared panel, and
    /// that panel must still be bound to every `settings.plus` body field.
    #[test]
    fn the_3d_spatial_page_renders_the_shared_body_physics_panel() {
        let spatial = method_source("tab_3d_spatial");
        assert!(
            spatial.contains("self.plus_body_physics_controls(ui, running)"),
            "the 3D Spatial page no longer renders the shared Body & physics panel"
        );
        assert!(
            !spatial.contains("plus_distance_control"),
            "the 3D Spatial page duplicates the speaker distance outside the shared panel"
        );

        let method = method_source("plus_body_physics_controls");
        assert!(
            method.contains("body_physics_controls(ui, &mut self.settings.plus, running)"),
            "the shared panel method no longer binds to settings.plus"
        );

        let panel = method_source("body_physics_controls");
        assert!(
            panel.contains("plus_distance_control(ui, p)"),
            "the shared panel lost the speaker distance row"
        );
        assert!(
            method_source("plus_distance_control").contains("distance_m"),
            "the speaker distance control is no longer wired to PlusCfg::distance_m"
        );
        for field in [
            "physics_engine",
            "ear_canal_mm",
            "head_radius_m",
            "torso_height_m",
            "pinna_shelf_db",
            "use_slepian_tail",
            "use_fdn_velvet",
            "use_warped_decorr",
            "exact_ntt",
        ] {
            assert!(
                panel.contains(field),
                "Body & physics control `{field}` is no longer wired to the 3D render snapshot"
            );
        }
        for label in [
            "wave solver",
            "ear canal",
            "head radius",
            "torso spacing",
            "pinna shelf",
            "Slepian DPSS tail",
            "Paraunitary FDN + Velvet",
            "Bark-warped AP",
            "Goldilocks NTT",
        ] {
            assert!(
                panel.contains(label),
                "the Body & physics panel lost the `{label}` control"
            );
        }
    }

    /// The operator report: 3D → Spatial showed the sliders but no Normal
    /// profile presets. Both the Normal page and the 3D Spatial page must
    /// render the one shared preset row, bound to the same `settings.plus`
    /// snapshot, with the Custom indicator and the description line.
    #[test]
    fn the_3d_spatial_page_renders_the_plus_profile_presets() {
        let spatial = method_source("tab_3d_spatial");
        let presets_at = spatial.find("self.plus_profile_controls(ui, running)");
        let sliders_at = spatial.find("self.plus_spatial_controls(ui)");
        assert!(
            matches!((presets_at, sliders_at), (Some(p), Some(s)) if p < s),
            "the 3D Spatial page must render the shared presets before the Normal sliders"
        );
        assert!(
            spatial[presets_at.unwrap()..].contains("sync_profile()"),
            "a 3D preset click no longer resyncs the profile name"
        );
        assert!(
            !spatial.contains("Pure anechoic speaker sphere"),
            "the 3D Spatial page duplicates the preset hover text instead of sharing the control"
        );

        let plus = method_source("tab_engine");
        let plus_at = plus.find("self.plus_profile_controls(ui, running)");
        assert!(
            plus_at.is_some(),
            "the Normal page no longer renders the shared preset row"
        );
        assert!(
            plus.contains("Normal profile & soundfield"),
            "the preset row left the Normal profile & soundfield header"
        );
        assert!(
            plus[plus_at.unwrap()..].contains("sync_profile()"),
            "a Normal-page preset click no longer resyncs the profile name"
        );
        assert!(
            !plus.contains("Pure anechoic speaker sphere"),
            "the Normal page duplicates the preset hover text instead of sharing the control"
        );

        let method = method_source("plus_profile_controls");
        for needle in [
            "PlusCfg::from_profile",
            "PlusProfile::Pure",
            "PlusProfile::Studio",
            "PlusProfile::Cinema",
            "• Custom",
            "add_enabled_ui(!running",
            "description()",
        ] {
            assert!(
                method.contains(needle),
                "the shared preset row lost `{needle}`"
            );
        }
        assert!(
            method.contains("ui.label(\"profile\")"),
            "the shared preset row lost its `profile` label"
        );
    }

    /// The release report must run all thirteen multi-arch SASS auditors — five
    /// detailed (per-arch rows) and eight module (one compact row each) — and
    /// print the library's coverage summary for every one, so an
    /// audited-or-skipped target is named in the GUI. The
    /// `audit_multi_arch_ozaki2_sass` wrapper returns only the accepted reports;
    /// pinning its absence keeps that information from being dropped again.
    #[test]
    fn the_gui_report_runs_all_thirteen_multi_arch_sass_auditors() {
        let report = method_source("run_cuda_sass_audit_report");
        for auditor in [
            // Detailed: per-target instruction rows.
            "audit_multi_arch_ozaki2_sass_detailed",
            "audit_multi_arch_optimal_q_sass",
            "audit_multi_arch_fdn_bins_sass",
            "audit_multi_arch_nupola_mac_sass",
            "audit_multi_arch_room_tail_sass",
            // Modules: one compact coverage row each.
            "audit_multi_arch_fdtd_3d_sass",
            "audit_multi_arch_fdtd_rlc_sass",
            "audit_multi_arch_raytrace_hoa_sass",
            "audit_multi_arch_stockham_fft_f64_sass",
            "audit_multi_arch_goldilocks_ntt_sass",
            "audit_multi_arch_bem_matvec_sass",
            "audit_multi_arch_bem_aca_sass",
            "audit_multi_arch_pose_bus_sass",
        ] {
            assert!(
                report.contains(auditor),
                "the GUI report no longer runs `{auditor}`"
            );
        }
        assert_eq!(
            report.matches("abras_cuda::audit_multi_arch_").count(),
            13,
            "the GUI report must name thirteen auditors, no more and no fewer"
        );
        assert!(
            !report.contains("audit_multi_arch_ozaki2_sass()"),
            "the GUI fell back to the wrapper that drops the skipped-target list"
        );
        assert!(
            report.contains("multi_arch_audit_lines(") && report.contains("module_audit_line("),
            "the GUI report no longer formats both audit families"
        );
        for helper in ["multi_arch_audit_lines", "module_audit_line"] {
            assert!(
                method_source(helper).contains("coverage_summary()"),
                "`{helper}` does not name the audited and skipped targets"
            );
        }
        assert!(
            report.contains("[2/4] Detailed multi-arch SASS audits")
                && report.contains("[3/4] Module multi-arch SASS audits")
                && report.contains("[4/4] Sabotage negative control"),
            "the report sections no longer account for the two audit families"
        );
        assert!(
            report.contains("verify_sass_auditor_catches_fmad_sabotage(None)"),
            "the --fmad=true negative control left the GUI report"
        );
        // The auditors attempt `MULTI_ARCH_TARGETS.len() == 10` targets; the
        // build-without-cuda note must not regress to the retired 5-arch count.
        assert!(
            report.contains("ten-target"),
            "the no-CUDA note no longer states the ten-target audit coverage"
        );
    }

    /// The formatter keeps both halves of a detailed audit: the coverage
    /// summary (audited targets plus every rejection with its reason) and one
    /// line per accepted target. Deleting the summary from
    /// `multi_arch_audit_lines` makes the SKIPPED assertion fail.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_detailed_audit_line_names_audited_and_skipped_arches() {
        let audit = abras_cuda::MultiArchSassAudit {
            reports: vec![abras_cuda::KernelSassAudit {
                name: "ozaki2_optq_multi".to_string(),
                arch: "sm_120a".to_string(),
                sass_instructions: 42,
                mma_opcodes: vec!["IMMA".to_string()],
            }],
            skipped: vec![abras_cuda::SkippedArch {
                arch: "sm_75".to_string(),
                reason: "nvcc: Unsupported gpu architecture 'compute_75'".to_string(),
            }],
        };
        let lines = multi_arch_audit_lines("ozaki2_optimal_q", &audit);
        assert!(
            lines[0].contains("audited 1 target(s): sm_120a"),
            "the coverage line lost the audited targets: {}",
            lines[0]
        );
        assert!(
            lines[0].contains("SKIPPED 1 target(s): sm_75"),
            "the coverage line dropped the skipped target: {}",
            lines[0]
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("sm_120a") && l.contains("42") && l.contains("IMMA")),
            "the accepted target's report line is missing: {lines:?}"
        );
        assert!(
            !lines[0].contains("every requested target was audited"),
            "a skipped target must never be reported as full coverage: {}",
            lines[0]
        );
    }

    /// A module audit that skipped a target must show the module, the skipped
    /// target and nvcc's own reason — never "every requested target was
    /// audited". Replacing the coverage summary in `module_audit_line` with a
    /// pass-only line makes this test red.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_skipped_module_audit_names_the_module_and_reason() {
        let audit = abras_cuda::MultiArchSassAudit {
            reports: vec![abras_cuda::KernelSassAudit {
                name: "fdtd_rlc_multi".to_string(),
                arch: "sm_120a".to_string(),
                sass_instructions: 64,
                mma_opcodes: Vec::new(),
            }],
            skipped: vec![abras_cuda::SkippedArch {
                arch: "sm_75".to_string(),
                reason: "nvcc: Unsupported gpu architecture 'compute_75'".to_string(),
            }],
        };
        let line = module_audit_line("fdtd_rlc", &audit);
        for needle in [
            "fdtd_rlc",
            "audited 1 target(s): sm_120a",
            "SKIPPED 1 target(s): sm_75",
            "Unsupported gpu architecture 'compute_75'",
        ] {
            assert!(
                line.contains(needle),
                "the module line lost `{needle}`: {line}"
            );
        }
        assert!(
            !line.contains("every requested target was audited"),
            "a skipped module must not be reported as full coverage: {line}"
        );
    }

    /// Live evidence run, opt-in because it compiles every CUDA module for
    /// every target with nvcc:
    /// `cargo test -p abras-gui --features cuda --bin abras-gui
    /// report_lists_all_thirteen_multi_arch_audits_live -- --ignored --nocapture`.
    /// A missing nvcc/cuobjdump fails this test rather than skipping it.
    #[cfg(feature = "cuda")]
    #[ignore = "compiles every CUDA module for every target; needs nvcc + cuobjdump"]
    #[test]
    fn report_lists_all_thirteen_multi_arch_audits_live() {
        let (ok, lines) = run_cuda_sass_audit_report();
        for line in &lines {
            println!("{line}");
        }
        for header in [
            "[2/4] Detailed multi-arch SASS audits",
            "[3/4] Module multi-arch SASS audits",
            "[4/4] Sabotage negative control",
        ] {
            assert!(
                lines.iter().any(|l| l.contains(header)),
                "the live report lost `{header}`"
            );
        }
        let coverage_rows = lines
            .iter()
            .filter(|l| l.starts_with("  ") && l.contains(": audited "))
            .count();
        assert_eq!(
            coverage_rows, 13,
            "the live report must list thirteen audit rows: {lines:?}"
        );
        assert!(
            ok || lines.iter().any(|l| l.contains("FAILED")),
            "a failed audit must be reported, not silent"
        );
    }

    /// Operator request: IR calibration and the Headphone panel were two strip
    /// entries. They are one EQ page now — both bodies still reachable, each
    /// under its own section — and neither retired tab name survives in the
    /// strip, the labels, or the dispatch.
    #[test]
    fn the_eq_tab_hosts_ir_and_headphone_in_one_page() {
        let src = include_str!("main.rs");

        // The strip: one EQ entry, no Ir/Hpft entries.
        let all_at = src.find("const ALL: [Tab;").expect("Tab::ALL is gone");
        let all = &src[all_at..];
        let all = &all[..all.find("];").expect("Tab::ALL has no end")];
        assert!(all.contains("Tab::Eq,"), "Tab::ALL lost the EQ tab");
        assert!(
            !all.contains("Tab::Ir"),
            "the retired IR calibration tab is still in the strip"
        );
        assert!(
            !all.contains("Tab::Hpft"),
            "the retired Headphone tab is still in the strip"
        );
        assert_eq!(
            all.matches("Tab::Eq").count(),
            1,
            "EQ appears more than once in the strip"
        );

        // `fn label` also exists on two other enums earlier in the file, so the
        // Tab implementation is sliced by its full signature.
        let label_at = src
            .find("fn label(self, engine: EngineMode)")
            .expect("the Tab label method is gone");
        let label = &src[label_at..];
        let label = &label[..label.find("\n    fn ").unwrap_or(label.len())];
        assert!(
            label.contains("Tab::Eq => \"EQ\""),
            "the EQ tab is not labelled EQ"
        );
        assert!(
            !label.contains("Tab::Ir") && !label.contains("Tab::Hpft"),
            "a retired tab name still has a label"
        );

        let panel = method_source("central_panel");
        assert!(
            panel.contains("Tab::Eq => self.tab_eq(ui, caps.as_ref())"),
            "the strip's EQ entry is not routed to tab_eq"
        );
        assert!(
            !panel.contains("Tab::Ir") && !panel.contains("Tab::Hpft"),
            "a retired tab is still dispatched"
        );
        assert!(
            panel.contains("(Tab::Eq, _)"),
            "the EQ tab lost its hover description"
        );

        // The page hosts both bodies, each under its own header and intro.
        let eq = method_source("tab_eq");
        assert!(
            eq.contains("CollapsingHeader::new(\"IR calibration\")"),
            "the EQ page lost the IR calibration section"
        );
        assert!(
            eq.contains("CollapsingHeader::new(\"Headphone compensation\")"),
            "the EQ page lost the Headphone compensation section"
        );
        assert!(
            eq.contains("self.tab_ir(ui, caps)"),
            "the EQ page no longer hosts the IR calibration body"
        );
        assert!(
            eq.contains("self.tab_hpft(ui)"),
            "the EQ page no longer hosts the Headphone body"
        );
        let ir_at = eq.find("self.tab_ir(ui, caps)").unwrap();
        let hp_at = eq.find("self.tab_hpft(ui)").unwrap();
        assert!(
            ir_at < hp_at,
            "the EQ sections are out of order: IR calibration, then Headphone"
        );

        // Retiring the tabs must not delete their bodies.
        assert!(
            method_source("tab_ir").contains("convolve every input channel with a headphone"),
            "the IR calibration body was deleted instead of folded into EQ"
        );
        assert!(
            method_source("tab_hpft").contains("self.hptf.ui(ui, &mut self.settings)"),
            "the Headphone body was deleted instead of folded into EQ"
        );
    }

    /// Operator request: the scan lane is a top-level tab, not a 3D sub-tab.
    /// A scan produces a head mesh that either engine bakes, so the page may
    /// not be nested under 3D or consult the selected engine.
    #[test]
    fn the_scan_lane_is_a_top_level_tab_in_both_engines() {
        assert_eq!(
            Tab::ALL.len(),
            9,
            "the strip is Engine + Scan + six pages + XTC"
        );
        assert!(
            Tab::ALL.contains(&Tab::Scan),
            "Scan left the top-level strip"
        );
        let mut labels: Vec<&str> = Tab::ALL.iter().map(|t| t.label(EngineMode::Plus)).collect();
        let total = labels.len();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), total, "two top-level tabs share a label");

        // 3D no longer nests the lane: the section enum and its dispatch both
        // dropped it, while the remaining six sections stay reachable.
        assert_eq!(ThreeDSection::ALL.len(), 6);
        assert!(
            !ThreeDSection::ALL.iter().any(|s| s.label() == "Scan"),
            "3D still nests the Scan section"
        );
        assert!(
            !method_source("tab_three_d").contains("tab_scan"),
            "the 3D page still dispatches the scan body"
        );

        let panel = method_source("central_panel");
        assert!(
            panel.contains("Tab::Scan => self.tab_scan(ui)"),
            "the strip's Scan entry is not routed to tab_scan"
        );
        assert!(
            panel.contains("(Tab::Scan, _)"),
            "the Scan tab lost its hover description"
        );

        // The page itself must run in Normal: no engine gate, and the same
        // command builder the old 3D section used.
        let scan = method_source("tab_scan");
        assert!(
            !scan.contains("settings.engine") && !scan.contains("uses_personalization"),
            "the scan page is gated on the 3D engine"
        );
        assert!(scan.contains("self.runner.is_running()"));
        for needle in ["abras-scan", "Metric anchor", "scan_command_preview()"] {
            assert!(scan.contains(needle), "the scan page lost `{needle}`");
        }
    }

    /// Gap 2/3 (archive 4288) and G-5 (4296): the Scan page must run the
    /// previewed `scan_args()` in-app, not hand the operator a terminal line.
    /// Both scan shapes share the one path because `scan_args()` dispatches to
    /// `ear_graft_args()` in graft mode, so the ear-graft runner is the same
    /// runner; the old "CLI-only"/"does not execute scans yet" text must be
    /// gone by the time the path is real.
    #[test]
    fn the_scan_page_executes_its_preview_in_app() {
        let scan = method_source("tab_scan");
        assert!(
            scan.contains("self.start_scan()"),
            "the Scan page no longer offers the in-app Run scan button"
        );
        assert!(
            scan.contains("self.scan_job.as_ref().map(easy_ui::ToolJob::snapshot)"),
            "the Scan page no longer streams the job's status/tail from its snapshot"
        );
        assert!(
            scan.contains("job.cancel()"),
            "the Scan page lost the Cancel control for a running scan"
        );
        for stale in [
            "does not execute scans yet",
            "CLI-only in this build",
            "run it in a terminal",
        ] {
            assert!(
                !scan.contains(stale),
                "the Scan page still says `{stale}` after the execution path landed"
            );
        }
        // The four atmosphere fields the previewed argv reads are on the page,
        // not only in the settings struct: an editor that cannot set them
        // cannot produce the command the page shows.
        for field in [
            "Scan-room atmosphere (Cramer 1993)",
            "&mut atmosphere.temp_c",
            "&mut atmosphere.rh_pct",
            "&mut atmosphere.co2_ppm",
            "&mut atmosphere.pressure_kpa",
        ] {
            assert!(
                scan.contains(field),
                "the Scan page lost the atmosphere field `{field}`"
            );
        }
        let start = method_source("start_scan");
        assert!(
            start.contains("self.settings.scan_args()"),
            "the in-app run no longer executes the previewed argv"
        );
        assert!(
            start.contains("easy_ui::ToolJob::start"),
            "the in-app run bypasses the Easy-Mode tool runner"
        );
        assert!(
            include_str!("main.rs").contains("already dispatches to `ear_graft_args()`"),
            "the ear-graft runner is no longer documented as the same `scan_args()` path"
        );
        let poll = method_source("poll_scan_job");
        assert!(
            poll.contains("snapshot.tail"),
            "the finished-scan log line no longer reads the streamed stderr tail"
        );
    }

    /// Gap 1 (archive 4520a): the Playback window drives the daemon's live
    /// control plane while a track streams — source enumeration, room/head
    /// selection, output trim and the typed renderer command. Every control is
    /// an Apply button sending one named command, never a local-only value.
    #[test]
    fn the_playback_window_sends_the_live_control_commands() {
        let window = method_source("playback_window");
        for needle in [
            "self.ipc.list_sources()",
            "self.ipc.sources()",
            "self.ipc.active_chain()",
            "self.ipc.set_room(",
            "self.ipc.set_head(",
            "self.ipc.set_output_gain_db(",
            "self.ipc.set_renderer(",
        ] {
            assert!(
                window.contains(needle),
                "the Playback window lost the live control `{needle}`"
            );
        }
        assert!(
            window.contains("while this track plays"),
            "the live chain section no longer says it applies during playback"
        );
    }

    /// HIGH (wave 2): a refused live command is visible where the control was
    /// pressed, with the refused command's name and the daemon's typed code,
    /// not only in the A/B window or the log.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_REFUSAL_CHROME=1` hides the line, so the
    /// first assertion goes red.
    #[test]
    fn a_live_refusal_is_named_in_the_chrome() {
        let refusal = ipc::CommandRefusal {
            command: Some("set_room".to_string()),
            code: Some("unknown_room".to_string()),
            message: "no room with id `nope`".to_string(),
        };
        let line = live_refusal_line(Some(&refusal)).expect("a refusal must render");
        assert!(
            line.contains("set_room"),
            "the refused command must be named: {line}"
        );
        assert!(
            line.contains("unknown_room"),
            "the daemon's code must survive: {line}"
        );
        assert!(
            line.contains("no room with id"),
            "the reason must be shown: {line}"
        );
        assert_eq!(live_refusal_line(None), None, "no refusal renders nothing");

        // The Playback window's Live-chain section must actually draw the
        // typed refusal; reading the latch only in the A/B window is the gap
        // this test pins.
        let window = method_source("playback_window");
        assert!(
            window.contains("self.ipc.command_refusal()"),
            "the Live-chain controls no longer read the typed refusal latch"
        );
        assert!(
            window.contains("live_refusal_line("),
            "the Playback window no longer draws the refusal line"
        );
    }

    /// Row 4 / R1: the Playback window must expose the host lease and route
    /// Stop through the off-thread worker, never through the egui thread.
    #[test]
    fn the_playback_window_exposes_the_owned_host_stop() {
        let window = method_source("playback_window");
        for needle in [
            "self.audition.host_lease_description()",
            "self.audition.owns_host()",
            "spawn_host_stop(&self.audition)",
            "Stop audio host",
        ] {
            assert!(
                window.contains(needle),
                "the Playback window lost `{needle}`"
            );
        }
        let worker = method_source("spawn_host_stop");
        assert!(
            worker.contains("audition.stop_host()"),
            "the worker must call stop_host"
        );
        assert!(
            worker.contains("thread::Builder::new()"),
            "stop_host blocks up to 2 s and must run off the egui thread"
        );
    }

    /// A host launcher the GUI's Stop worker can drive without touching
    /// `systemctl` or spawning the real daemon. `launch` binds the PCM sibling
    /// socket the readiness probe connects to and returns a `Spawned` lease
    /// around a harmless stand-in process; `stop` records the lease kind.
    #[cfg(unix)]
    struct MockHostLauncher {
        stops: Mutex<Vec<(PathBuf, bool)>>,
        children: Mutex<Vec<Arc<Mutex<std::process::Child>>>>,
        _listener: Mutex<Option<std::os::unix::net::UnixListener>>,
    }

    #[cfg(unix)]
    impl MockHostLauncher {
        fn new() -> Self {
            Self {
                stops: Mutex::new(Vec::new()),
                children: Mutex::new(Vec::new()),
                _listener: Mutex::new(None),
            }
        }
    }

    #[cfg(unix)]
    impl audition::HostLauncher for MockHostLauncher {
        fn launch(
            &self,
            control: &std::path::Path,
            _bundle: Option<&std::path::Path>,
        ) -> Result<audition::HostLease, audition::AuditionRefusal> {
            let pcm = playback::pcm_socket_path(control);
            let listener =
                std::os::unix::net::UnixListener::bind(&pcm).expect("bind the mock PCM plane");
            *self._listener.lock().expect("listener slot") = Some(listener);
            let child = std::process::Command::new("sleep")
                .arg("30")
                .spawn()
                .expect("spawn the stand-in host process");
            let child = Arc::new(Mutex::new(child));
            self.children
                .lock()
                .expect("child list")
                .push(child.clone());
            Ok(audition::HostLease::Spawned { child })
        }

        fn stop(
            &self,
            control: &std::path::Path,
            lease: &audition::HostLease,
        ) -> Result<(), audition::AuditionRefusal> {
            self.stops.lock().expect("stop log").push((
                control.to_path_buf(),
                matches!(lease, audition::HostLease::Spawned { .. }),
            ));
            Ok(())
        }
    }

    #[cfg(unix)]
    impl Drop for MockHostLauncher {
        fn drop(&mut self) {
            for child in self.children.lock().expect("child list").iter() {
                let mut child = child.lock().expect("stand-in child");
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    /// A fresh directory for the mock control socket.
    #[cfg(unix)]
    fn host_stop_scratch(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "abras-gui-host-stop-{}-{tag}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("host-stop scratch dir");
        dir
    }

    /// Row 4 / R1: Stop on a spawned lease reaches the launcher with that
    /// lease and the control socket it was launched for, and clears the lease.
    /// SABOTAGE `ABRAS_SABOTAGE_AUDIBLE_STOP_SKIP=1` returns before the
    /// launcher, so the stop count goes red.
    #[cfg(unix)]
    #[test]
    fn the_audio_host_stop_sends_the_spawned_lease_to_the_launcher() {
        let dir = host_stop_scratch("spawned");
        let control = dir.join("abras-pipewire.sock");
        let launcher = Arc::new(MockHostLauncher::new());
        let audition = audition::DaemonAudition::with_launcher(launcher.clone());
        audition.set_endpoint(Some(control.clone()), false, 48_000);
        audition
            .ensure_host_with_bundle(None)
            .expect("the mock host starts");
        assert!(audition.owns_host(), "a launched host is owned");

        let rx = spawn_host_stop(&audition);
        let report = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the worker sends exactly one report");
        assert_eq!(report, Ok(()), "the owned host stops");
        assert!(
            !audition.owns_host(),
            "a successful stop releases the lease"
        );
        let stops = launcher.stops.lock().expect("stop log");
        assert_eq!(stops.len(), 1, "exactly one stop for one lease");
        assert_eq!(
            stops[0],
            (control.clone(), true),
            "the spawned lease must reach the launcher with its control socket"
        );
        drop(stops);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Row 4 / R1: with no lease the host was started outside this window, so
    /// the GUI worker reports `NotOwned` and touches nothing. SABOTAGE
    /// `ABRAS_SABOTAGE_AUDIBLE_STOP_FOREIGN=1` lets the stop succeed, so the
    /// refusal assertion goes red.
    #[cfg(unix)]
    #[test]
    fn the_audio_host_stop_leaves_a_foreign_host_alone() {
        let launcher = Arc::new(MockHostLauncher::new());
        let audition = audition::DaemonAudition::with_launcher(launcher.clone());
        assert!(!audition.owns_host(), "nothing has been started");
        let rx = spawn_host_stop(&audition);
        let report = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the worker sends exactly one report");
        let error = report.expect_err("no lease is NotOwned");
        assert!(
            error.contains("started outside this window"),
            "the refusal must name the foreign host: {error}"
        );
        assert!(
            launcher.stops.lock().expect("stop log").is_empty(),
            "a foreign host must not receive a stop"
        );
    }

    /// G-3 (4296): 0 mm is the documented ear-canal bypass, so the GUI slider
    /// must offer it and say what it does; the CLI keeps its own range.
    #[test]
    fn ear_canal_zero_is_offered_as_the_documented_bypass() {
        let panel = method_source("body_physics_controls");
        assert!(
            panel.contains("egui::Slider::new(&mut p.ear_canal_mm, 0.0..=38.0)"),
            "the ear-canal slider no longer admits 0 mm"
        );
        assert!(
            panel.contains("0 mm disables the"),
            "the ear-canal hover text no longer labels 0 mm as the bypass"
        );
        assert!(
            panel.contains("p.ear_canal_mm > 0.0 && p.ear_canal_mm < 15.0")
                && panel.contains("p.ear_canal_mm = if p.ear_canal_mm < 7.5"),
            "the slider can still land on 0 < length < 15 mm, which the core refuses"
        );
    }

    /// Operator rename: every page string a user reads names the universal
    /// engine "Normal". The `PlusCfg`/`plus` identifiers are internal and stay.
    #[test]
    fn the_engine_pages_are_labelled_normal() {
        assert_eq!(EngineMode::Plus.label(), "Normal");
        let engine = method_source("tab_engine");
        for needle in [
            "Normal profile & soundfield",
            "Apply Posterior to Normal",
            "mode.label()",
        ] {
            assert!(engine.contains(needle), "the Normal page lost `{needle}`");
        }
        let spatial = method_source("tab_3d_spatial");
        for needle in ["Normal cues below", "Body & physics (Normal)"] {
            assert!(spatial.contains(needle), "3D → Spatial lost `{needle}`");
        }
        let panel = method_source("central_panel");
        assert!(
            panel.contains("Normal universal, non-personalized renderer")
                && panel.contains("full Normal universal panel stays on the")
                && panel.contains("Normal page; Spatial edits only the cues"),
            "the strip's engine hover still names the old engine"
        );
        assert!(
            !panel.contains("Plus universal"),
            "the top-level hover texts still say Plus"
        );
        assert!(
            method_source("tab_mastering").contains("Normal Downmix")
                && method_source("tab_mastering")
                    .contains("the Normal renderer synthesizes cheaply"),
            "the mastering hovers still say Plus"
        );
        assert!(
            method_source("body_physics_controls").contains("shared by the Normal and 3D"),
            "the shared body panel still says Plus"
        );
    }

    /// Operator request: a source hotter than 0 dBFS must be visible on the
    /// limiter-law plot. The law stays `min(x, ceiling)`, the guard line stays
    /// `ceiling − guard`, and every axis now spans −24..+12 dB.
    #[test]
    fn the_limiter_law_plot_reaches_past_zero_dbfs() {
        let (limited, unity, guard) = limiter_law_points(-1.0, 0.7);
        assert!(
            limited.first().is_some_and(|(x, _)| *x < 0.0) && limited.iter().any(|(x, _)| *x > 0.0),
            "the plot range must cross 0 dBFS"
        );
        assert_eq!(limited.len(), 73, "one sample per 0.5 dB from -24 to +12");
        assert_eq!(
            limited.first().copied(),
            Some((-24.0, -24.0)),
            "the law no longer starts at unity"
        );
        assert_eq!(
            limited.last().copied(),
            Some((12.0, -1.0)),
            "a +12 dBFS source must come out at the ceiling"
        );
        let at_zero = limited
            .iter()
            .find(|(x, _)| *x == 0.0)
            .expect("the plot has no 0 dBFS sample");
        assert_eq!(at_zero.1, -1.0, "0 dBFS must already be limited");
        assert!(
            limited.iter().all(|(x, y)| *y == x.min(-1.0)),
            "the ceiling law is no longer y = min(x, ceiling)"
        );
        assert!(
            limited.windows(2).all(|w| w[0].1 <= w[1].1),
            "the limiter law must be monotone"
        );
        assert_eq!(
            unity,
            vec![(-24.0, -24.0), (12.0, 12.0)],
            "the unity line must span the same range as the law"
        );
        let want_guard = -1.0 - 0.7;
        assert_eq!(
            guard,
            vec![(-24.0, want_guard), (12.0, want_guard)],
            "the guard line must span the same range at ceiling - guard"
        );

        let plot = method_source("limiter_law_plot");
        for needle in [
            "LIMITER_LAW_MIN_DB",
            "LIMITER_LAW_MAX_DB",
            "\"input dBFS\"",
            "\"output dB\"",
            "limiter_law_points",
        ] {
            assert!(
                plot.contains(needle),
                "the limiter-law plot lost `{needle}`"
            );
        }
        assert!(
            plot.matches("LIMITER_LAW_MIN_DB").count() >= 2
                && plot.matches("LIMITER_LAW_MAX_DB").count() >= 2,
            "one axis still uses the old -24..0 range"
        );

        let page = method_source("tab_true_peak");
        assert!(
            page.contains("limiter_law_plot(ui, pcfg.ceiling_db as f32, pcfg.guard_db() as f32)"),
            "the true-peak page no longer draws the shared limiter law from the render config"
        );
        assert!(
            !page.contains("-24.0 + i as f32 * 0.5"),
            "the true-peak page still builds the old -24..0 series inline"
        );
    }

    /// The MCP panel per `docs/design/gui-easy-mcp-buttons-2026-12-02.md`:
    /// a config panel, never a spawned server. The command and the client
    /// config must be copy-pasteable, so the path is shell-quoted and the JSON
    /// round-trips; the status line is a PATH walk, not a child process.
    #[test]
    fn the_mcp_panel_shows_a_copyable_launch_command_and_client_config() {
        let bin = "/home/u/.local/bin/abras-mcp";
        let repo = "/mnt/aosp/Projects/abras";
        assert_eq!(
            mcp_command_line(bin, repo, false, ""),
            "/home/u/.local/bin/abras-mcp --repo /mnt/aosp/Projects/abras"
        );
        assert_eq!(
            mcp_command_line(bin, repo, true, ""),
            "/home/u/.local/bin/abras-mcp --repo /mnt/aosp/Projects/abras --enable-writes"
        );
        // `--install-prefix` is the panel's own install target; without it the
        // copied command installs into the CLI default (`~/.local/bin`). The
        // directory is shell data like any other path.
        assert_eq!(
            mcp_command_line(bin, repo, false, "/opt/abras"),
            "/home/u/.local/bin/abras-mcp --repo /mnt/aosp/Projects/abras \
             --install-prefix /opt/abras"
        );
        assert!(
            mcp_command_line(bin, "/tmp/a b", false, "/opt/a b").contains("'/opt/a b'"),
            "an install prefix with a space must be quoted"
        );

        // A path with a space or a quote is data for the shell, never syntax.
        assert_eq!(mcp_quote("a b"), "'a b'");
        assert_eq!(mcp_quote("it's"), r#"'it'\''s'"#);
        assert_eq!(mcp_quote(""), "''");
        assert_eq!(mcp_quote("safe/path-1.0"), "safe/path-1.0");
        assert!(
            mcp_command_line(bin, "/tmp/a b", false, "").contains("'/tmp/a b'"),
            "a repo path with a space must be quoted in the copied command"
        );

        let cfg: serde_json::Value =
            serde_json::from_str(&mcp_client_config(bin, repo, false, "")).expect("config is JSON");
        assert_eq!(cfg["mcpServers"]["abras"]["command"], bin);
        assert_eq!(
            cfg["mcpServers"]["abras"]["args"],
            serde_json::json!(["--repo", repo])
        );
        let cfg: serde_json::Value =
            serde_json::from_str(&mcp_client_config(bin, repo, true, "")).expect("config is JSON");
        assert_eq!(
            cfg["mcpServers"]["abras"]["args"],
            serde_json::json!(["--repo", repo, "--enable-writes"]),
            "the write flag must reach the client config too"
        );
        let cfg: serde_json::Value =
            serde_json::from_str(&mcp_client_config(bin, repo, false, "/opt/abras"))
                .expect("config is JSON");
        assert_eq!(
            cfg["mcpServers"]["abras"]["args"],
            serde_json::json!(["--repo", repo, "--install-prefix", "/opt/abras"]),
            "the install prefix must reach the client config too"
        );

        let window = method_source("mcp_window");
        for needle in [
            "\"MCP server — abras-mcp\"",
            "mcp_command_line",
            "mcp_client_config",
            "mcp_install_prefix",
            "copy_text",
            "add_enabled_ui(!running",
            "abras-mcp is not on PATH",
            "stdio transport, one JSON message per line",
        ] {
            assert!(window.contains(needle), "the MCP window lost `{needle}`");
        }
        assert!(
            method_source("mcp_refresh").contains("abras_core::probe::which(\"abras-mcp\")"),
            "the presence check is no longer a PATH walk for abras-mcp"
        );
        assert!(
            method_source("top_panel").contains("\"MCP…\""),
            "the top bar lost the MCP button"
        );
        assert!(
            method_source("windows").contains("self.mcp_window(ctx)"),
            "windows() no longer draws the MCP panel"
        );
    }

    /// The persistence API landed: the top-bar buttons must use it, name the
    /// file, stay inert during a render, and keep the session-only fields
    /// (output folder, worker count) across a load.
    #[test]
    fn the_config_buttons_use_the_persistence_api() {
        let panel = method_source("central_panel");
        for needle in [
            "Save config…",
            "Load config…",
            "self.settings.save_config(&config_path)",
            "self.load_config_file()",
            "self.config_path()",
        ] {
            assert!(panel.contains(needle), "the top bar lost `{needle}`");
        }
        assert!(
            !panel.contains("persistence API pending"),
            "the buttons still claim the persistence API is pending"
        );
        assert!(
            panel.contains("add_enabled(!running, egui::Button::new(\"Save config…\"))")
                && panel.contains("add_enabled(!running, egui::Button::new(\"Load config…\"))"),
            "the config buttons must be inert while a render is running"
        );

        assert!(
            method_source("config_path").contains("join(\"abras-config.json\")"),
            "the config file name moved or became implicit"
        );
        let load = method_source("load_config_file");
        for needle in [
            "Settings::load_config(&path, &base_dir)",
            "restore_session_settings(&mut loaded, &self.settings)",
            // R2-6: the editable path buffers are re-synced through the single
            // helper, never by per-site assignments that a new field can miss.
            "sync_asset_texts(",
        ] {
            assert!(load.contains(needle), "load_config_file lost `{needle}`");
        }
        let restore = method_source("restore_session_settings");
        for needle in [
            "loaded.inputs = live.inputs.clone()",
            "loaded.use_out_dir = live.use_out_dir",
            "loaded.out_dir = live.out_dir.clone()",
            "loaded.recursive = live.recursive",
            "loaded.threads = live.threads",
        ] {
            assert!(
                restore.contains(needle),
                "restore_session_settings lost `{needle}`"
            );
        }
    }

    /// A config load must keep the session fields the format deliberately
    /// omits, or the next queue discovery replaces the visible rows with an
    /// empty list and the output destination flips back to per-file names.
    /// `ABRAS_SABOTAGE_GUI_CONFIG_DROP_SESSION=1` restores the pre-fix
    /// copy-back and this test goes red.
    #[test]
    fn a_config_load_keeps_the_sessions_queue_and_output_choice() {
        let live = Settings {
            inputs: vec![
                PathBuf::from("/music/a.flac"),
                PathBuf::from("/music/b.flac"),
            ],
            use_out_dir: true,
            out_dir: PathBuf::from("/renders"),
            recursive: true,
            threads: 3,
            ..Settings::default()
        };
        // `Settings::load_config` starts from defaults: every session field
        // comes back at its default before the copy-back runs.
        let mut loaded = Settings::default();
        assert!(!loaded.use_out_dir);
        restore_session_settings(&mut loaded, &live);
        assert_eq!(
            loaded.inputs, live.inputs,
            "the config load dropped the queue's source list"
        );
        assert!(loaded.use_out_dir, "the output destination mode was reset");
        assert_eq!(loaded.out_dir, live.out_dir);
        assert!(loaded.recursive, "recursive discovery was reset");
        assert_eq!(loaded.threads, live.threads);
    }

    /// The Easy-mode wizard is closure-fix's `easy_ui` module. main.rs only
    /// declares it, opens its window from the top bar, and draws it once per
    /// frame; no second wizard lives here. The module compiling is the check
    /// that the `EasyUi` surface this wiring uses still exists.
    #[test]
    fn the_easy_mode_button_opens_the_wizard_module() {
        assert!(
            include_str!("main.rs").contains("\nmod easy_ui;"),
            "the easy_ui module declaration was removed"
        );
        // Split with `concat!` so neither needle appears contiguously in this
        // test's own source; a spelled-out literal would satisfy its own scan.
        assert!(
            include_str!("main.rs").contains(concat!(
                "easy_ui: easy_ui::EasyUi::with_audition(",
                "audition.clone())"
            )),
            "App must hand Easy Mode the window's shared audition backend"
        );
        assert!(
            !include_str!("main.rs").contains(concat!("EasyUi::", "default()")),
            "Easy Mode must not build a private audition backend: its hosts would be NotOwned"
        );
        let top = method_source("top_panel");
        assert!(
            top.contains("\"Easy mode…\""),
            "the top bar lost the Easy mode button"
        );
        assert!(
            top.contains("self.easy_ui.open"),
            "the Easy mode button no longer drives the wizard's own visibility"
        );
        assert!(
            !top.contains("\"Easy mode — guided"),
            "main.rs is drawing a second Easy-mode window instead of the module's"
        );
        let windows = method_source("windows");
        let gate_at = windows
            .find("self.easy_ui.running = ")
            .expect("the wizard's running gate is gone");
        let show_at = windows
            .find("self.easy_ui.show(ctx, &mut self.settings, &self.ipc)")
            .expect("windows() no longer draws the Easy mode wizard");
        assert!(
            gate_at < show_at,
            "the running gate must be set before the wizard draws"
        );
        let gate_start = windows
            .find("let easy_running")
            .expect("the wizard's running gate variable is gone");
        assert!(
            gate_start < gate_at,
            "the gate must be computed before it is handed to the wizard"
        );
        let gate = &windows[gate_start..gate_at];
        assert!(
            gate.contains("self.runner.is_running()") && gate.contains("self.bake.lock()"),
            "the wizard's running gate must cover a render and a profile bake"
        );
    }

    /// Operator requirement: mark TrueHD/Atmos containers without trusting the
    /// extension, and never call a FLAC-in-MKV an Atmos file. The extension is
    /// only the candidate gate; the ffprobe codec is the verdict.
    #[test]
    fn atmos_detection_needs_a_truehd_stream_not_just_an_extension() {
        for ext in ["mka", "mkv", "MKA", "Mkv"] {
            assert!(
                atmos_candidate(std::path::Path::new(&format!("x.{ext}"))),
                "{ext} must be a TrueHD candidate"
            );
        }
        // Raw elementary MLP/THD is the demux's own artifact, not a user
        // format (operator decision): it is never probed or claimed.
        for ext in ["flac", "wav", "mp4", "m4a", "ac3", "mlp", "thd"] {
            assert!(
                !atmos_candidate(std::path::Path::new(&format!("x.{ext}"))),
                "{ext} must never be probed for Atmos"
            );
        }
        assert!(!atmos_candidate(std::path::Path::new("no_extension")));

        assert!(truehd_in_ffprobe_output("truehd\n"));
        assert!(truehd_in_ffprobe_output("TrueHD\n"));
        assert!(truehd_in_ffprobe_output("flac\ntruehd\n"));
        // Raw MLP is out of scope (operator decision): a container whose only
        // audio codec is mlp must stay unmarked, even next to a TrueHD stream
        // it may not confirm anything on its own.
        assert!(!truehd_in_ffprobe_output("mlp\n"));
        assert!(!truehd_in_ffprobe_output("MLP\n"));
        assert!(truehd_in_ffprobe_output("truehd\nmlp\n"));
        // The pinned case: Charles_DV7.mkv carries TrueHD on audio index 1 and
        // a FLAC stream on index 2. ffprobe lists one codec per audio stream;
        // the container is Atmos-capable because of the TrueHD stream, and the
        // order of the streams must not change the verdict either way.
        assert!(truehd_in_ffprobe_output("truehd\nflac\n"));
        assert!(truehd_in_ffprobe_output("flac\ntruehd\n"));
        // A different MKV carrying only FLAC must stay unmarked.
        assert!(!truehd_in_ffprobe_output("flac\n"));
        assert!(!truehd_in_ffprobe_output("pcm_s16le\nac3\n"));
        assert!(!truehd_in_ffprobe_output(""));
        assert!(!truehd_in_ffprobe_output("truehd_commentary\n"));
        assert!(!truehd_in_ffprobe_output("pcm_bluray\n"));
        assert!(is_truehd_codec(Some("truehd")));
        assert!(!is_truehd_codec(Some("mlp")));
        assert!(!is_truehd_codec(Some("flac")));
        assert!(!is_truehd_codec(None));

        assert_eq!(
            initial_atmos_mark(std::path::Path::new("a.mkv")),
            AtmosMark::Pending,
            "a candidate must wait for the probe"
        );
        assert_eq!(
            initial_atmos_mark(std::path::Path::new("a.flac")),
            AtmosMark::NotAtmos,
            "a non-candidate must settle without a process"
        );
        assert_eq!(
            initial_atmos_mark(std::path::Path::new("a.mlp")),
            AtmosMark::NotAtmos,
            "raw MLP is not a user format and must settle without a process"
        );
        assert_eq!(
            initial_atmos_mark(std::path::Path::new("a.thd")),
            AtmosMark::NotAtmos,
            "raw THD is the demux's artifact, not a user format"
        );

        let probe = method_source("probe_truehd");
        for needle in [
            "-select_streams",
            "stream=codec_name",
            "Stdio::null",
            "truehd_in_ffprobe_output",
            "try_wait",
            "Duration::from_secs(10)",
            "child.kill()",
        ] {
            assert!(probe.contains(needle), "probe_truehd lost `{needle}`");
        }
    }

    /// The queue row must say "Atmos (TrueHD)" only after the probe confirms
    /// it, and say so while the probe is still running.
    #[test]
    fn an_atmos_row_says_atmos_truehd() {
        let mut row = Row {
            src: PathBuf::from("/music/Atmos_Track_01.mka"),
            dst: PathBuf::from("/out/Atmos_Track_01.flac"),
            phase: Phase::Queued,
            note: String::new(),
            collision: String::new(),
            atmos: AtmosMark::Pending,
        };
        assert!(
            row_head(&row).contains("probing Atmos"),
            "a pending candidate must not claim Atmos yet"
        );
        row.atmos = AtmosMark::TrueHd;
        assert!(
            row_head(&row).contains("Atmos (TrueHD)"),
            "a confirmed TrueHD stream lost its tag"
        );
        row.atmos = AtmosMark::NotAtmos;
        let head = row_head(&row);
        assert!(
            !head.contains("Atmos (TrueHD)") && !head.contains("probing Atmos"),
            "a probed non-TrueHD file kept an Atmos tag: {head}"
        );
    }

    /// The probe latch is panic-safe: a worker that panics must still clear
    /// `atmos_probing`, or every later candidate hangs at "probing Atmos…".
    #[test]
    fn the_atmos_probe_latch_clears_after_a_panicking_worker() {
        let probing = Arc::new(AtomicBool::new(true));
        let latch = Arc::clone(&probing);
        let result = std::panic::catch_unwind(move || {
            let _guard = AtmosProbeGuard(latch);
            panic!("worker panic");
        });
        assert!(result.is_err(), "the closure must have panicked");
        assert!(
            !probing.load(Ordering::SeqCst),
            "the probe latch stayed set after a panicking worker"
        );
        // The spawn-failure path resets it too: kick_atmos_probe stores false
        // when Builder::spawn returns Err, before any worker exists.
        assert!(
            method_source("kick_atmos_probe").contains("Builder::new()")
                && method_source("kick_atmos_probe").contains("spawned.is_err()"),
            "kick_atmos_probe no longer handles a failed thread spawn"
        );
    }

    /// A probe verdict is keyed on (path, len, mtime): replacing the file at
    /// the same path must invalidate the cached negative, not keep it for the
    /// session.
    #[test]
    fn a_replaced_atmos_file_invalidates_its_cached_verdict() {
        let dir = bus_scratch("atmos-stamp");
        let path = dir.join("movie.mka");
        std::fs::write(&path, b"first").expect("write the first file");
        let mut cache: HashMap<PathBuf, (Option<AtmosStamp>, AtmosMark)> = HashMap::new();
        let stamp = atmos_stamp(&path);
        assert!(stamp.is_some(), "the fresh file must have a stamp");
        cache.insert(path.clone(), (stamp, AtmosMark::NotAtmos));
        assert_eq!(
            atmos_cached_mark(&cache, &path),
            Some(AtmosMark::NotAtmos),
            "an unchanged file must reuse its verdict"
        );
        std::fs::write(&path, b"second, longer contents").expect("replace the file");
        assert_eq!(
            atmos_cached_mark(&cache, &path),
            None,
            "a changed file must invalidate the cached verdict"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The object mode is compiled in and selected only when its seam exists;
    /// it states the operator's split — the bridge decode is neutral and our
    /// chain applies the RT room, the measured-head HRTF and the limiter — and
    /// a selected object mode refuses the render instead of running the bed.
    #[test]
    fn the_atmos_object_mode_is_enabled_and_never_falls_back() {
        assert!(
            atmos_objects_unavailable_reason().is_none(),
            "the order-7 object bus is compiled in: the e2e bus test gates it"
        );
        // `ATMOS_OBJECTS_LIBRARY` is a compile-time const; its being true is
        // what makes the reason above `None`. The pair is the invariant.
        for needle in [
            "bridge decode",
            "unity gains",
            "no normalization",
            "HRTF",
            "limiter",
            "resample",
            "selected RT room",
            "measured-head",
            "shared",
        ] {
            assert!(
                ATMOS_LOSSLESS_NOTE.contains(needle),
                "the stage note lost `{needle}`"
            );
        }
        assert!(
            !ATMOS_LOSSLESS_NOTE.contains("lossless"),
            "the note still calls our chain lossless: the decoder is the neutral stage, \
             the room/head/limiter are ours"
        );

        assert_eq!(atmos_route(AtmosMode::Bed, false), Ok(AtmosRoute::Bed));
        assert_eq!(atmos_route(AtmosMode::Bed, true), Ok(AtmosRoute::Bed));
        assert_eq!(
            atmos_route(AtmosMode::ObjectsHoa7, true),
            Ok(AtmosRoute::ObjectsHoa7)
        );
        let refused =
            atmos_route(AtmosMode::ObjectsHoa7, false).expect_err("must refuse, not downgrade");
        for needle in ["refusing", "ffmpeg 7.1 bed", "order-7"] {
            assert!(refused.contains(needle), "the refusal lost `{needle}`");
        }

        let panel = method_source("queue_panel");
        for needle in [
            "Atmos objects → HOA7 → RT room + measured head",
            "atmos_objects_unavailable_reason()",
            "ATMOS_LOSSLESS_NOTE",
            "row_head(r)",
        ] {
            assert!(panel.contains(needle), "the queue panel lost `{needle}`");
        }
        assert!(
            !panel.contains("(lossless)"),
            "the render-mode button still calls the object path lossless"
        );
        assert!(
            method_source("start_with_items")
                .contains("atmos_route(self.atmos_mode, ATMOS_OBJECTS_LIBRARY)"),
            "the render start no longer enforces the no-fallback rule"
        );
        let update = method_source("update");
        assert!(
            update.contains("self.apply_atmos_marks()")
                && update.contains("self.kick_atmos_probe()")
                && update.contains("self.drain_atmos_bus()"),
            "the frame no longer applies finished probes, starts the single worker, \
             or drains the object bus"
        );
        // The audit moved the worker to `thread::Builder` so a failed spawn can
        // clear the latch; the pin follows the mechanism that actually runs it.
        assert!(
            method_source("kick_atmos_probe").contains("Builder::new()")
                && method_source("kick_atmos_probe").contains(".spawn("),
            "the probe must run off the UI thread"
        );
    }

    /// Roadmap row 4 (G5): the Profiles tab loads and saves an
    /// `abras-profile/2` sidecar at an arbitrary path, not only the profiles
    /// folder. The load is the folder list's own hash-verified
    /// `apply_profile_json`; the save is the Bake writer. The chosen path is a
    /// persisted setting (`profile.sidecar_path`), and a bundle that does not
    /// parse as a profile is refused typed. The hash-mismatch leg goes red
    /// under `ABRAS_SABOTAGE_PROFILE_SKIP_HASH=1`, the core loader's existing
    /// red switch; the persistence leg goes red under
    /// `ABRAS_SABOTAGE_SETTINGS_IGNORE_PROFILE_SIDECAR_PATH=1`.
    #[test]
    fn a_profile_sidecar_loads_and_saves_at_an_arbitrary_path() {
        let dir = bus_scratch("profile-picker");
        let sofa = dir.join("pp61.sofa");
        std::fs::write(&sofa, b"measured-sofa-bytes").expect("write the SOFA fixture");
        let panel = Settings {
            engine: EngineMode::ThreeD,
            use_sofa: true,
            sofa: sofa.clone(),
            profile_name: "Arbitrary sidecar".to_string(),
            ..Settings::default()
        };

        // Save under a directory unrelated to `profile_dir`; the parent does
        // not exist yet and the writer creates it.
        let sidecar = dir.join("elsewhere/deep/session.json");
        save_profile_to(&panel, &sidecar).expect("a 3D panel with a head saves anywhere");

        let text = std::fs::read_to_string(&sidecar).expect("read the sidecar back");
        let value: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
        assert_eq!(value["schema"], "abras-profile/2");
        assert_eq!(value["name"], "Arbitrary sidecar");
        assert_eq!(
            value["head"]["sofa"]["sha256"].as_str().map(str::len),
            Some(64),
            "the save must record the asset hash a later load verifies"
        );

        // A valid bundle loads from the arbitrary directory through the very
        // function `load_profile` calls after reading the file.
        let base = sidecar.parent().expect("sidecar parent");
        let mut loaded = Settings::default();
        loaded
            .apply_profile_json(&value, base)
            .expect("a sidecar we saved must load from its own directory");
        assert_eq!(loaded.engine, EngineMode::ThreeD);
        assert_eq!(loaded.sofa, sofa);
        assert!(loaded.use_sofa);

        // The chosen path is persisted in the config bundle, not a session-only
        // buffer: the tab's row binds straight to `settings.profile_sidecar_path`
        // and Save config… / Load config… repopulates it.
        let mut session = panel.clone();
        session.profile_sidecar_path = sidecar.display().to_string();
        let config_path = dir.join("abras-config.json");
        session
            .save_config(&config_path)
            .expect("the session saves");
        let reloaded = Settings::load_config(&config_path, &dir).expect("the config reloads");
        assert_eq!(
            reloaded.profile_sidecar_path,
            sidecar.display().to_string(),
            "the config round-trip dropped the chosen sidecar path"
        );

        // A bundle that does not parse as a profile is refused typed, and the
        // refusal names why: wrong top-level type, missing schema, wrong schema.
        for (bad, needle) in [
            (
                serde_json::json!("not a bundle"),
                "top level must be a JSON object",
            ),
            (serde_json::json!({}), "schema `<missing>`"),
            (
                serde_json::json!({"schema": "abras-profile/9"}),
                "abras-profile/9",
            ),
        ] {
            let error = Settings::default()
                .apply_profile_json(&bad, base)
                .expect_err("a malformed bundle must be refused");
            assert!(error.contains(needle), "expected `{needle}` in: {error}");
        }

        // Tamper with the asset: the recorded hash no longer matches, so the
        // load refuses typed and applies nothing.
        std::fs::write(&sofa, b"tampered-bytes").expect("tamper");
        let error = Settings::default()
            .apply_profile_json(&value, base)
            .expect_err("a tampered asset must be refused");
        assert!(
            error.contains("sha256 mismatch"),
            "the refusal must name the hash, got: {error}"
        );

        // A panel the schema cannot express is refused by the writer, never
        // written as a sidecar no load could accept.
        let headless = Settings {
            engine: EngineMode::ThreeD,
            ..Settings::default()
        };
        let refused_path = dir.join("headless.json");
        let error = save_profile_to(&headless, &refused_path)
            .expect_err("a 3D panel with no head must not be written");
        assert!(error.contains("loadable head"), "{error}");
        assert!(
            !refused_path.exists(),
            "the refused save still wrote a sidecar"
        );

        // The tab wires the arbitrary-path row to the two methods above.
        let tab = method_source("tab_3d_profiles");
        for needle in [
            "&mut self.settings.profile_sidecar_path",
            "self.load_profile_path(",
            "self.save_profile_path(",
        ] {
            assert!(
                tab.contains(needle),
                "the Profiles tab lost the arbitrary-path control `{needle}`"
            );
        }
        assert!(
            method_source("load_profile_path").contains("self.load_profile("),
            "the arbitrary-path load bypasses the hash-verified loader"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every engine key the Profiles tab can state is written to the sidecar
    /// and restored on load: `mode`, `plus_cfg`, `sample_rate_hz`, `layout`,
    /// `xtc`, `vbe`, `retinex` and `ambisonic_routing` all reach the same
    /// `RenderCfg` (XTC is not a RenderCfg field; it is asserted on the panel),
    /// and the loader must report exactly the two stated `plus_cfg` machine
    /// knobs as ignored — no other key this writer emits may be reported
    /// unknown. A stated routing token no render path can run is refused by
    /// name, as is an `engine.layout` the schema cannot express, instead of
    /// falling back silently.
    ///
    /// SABOTAGE: one switch per written key drops that key from the loader's
    /// known-key list
    /// (`ABRAS_SABOTAGE_GUI_ENGINE_{MODE,PLUS_CFG,RATE,LAYOUT,XTC,VBE,RETINEX,ROUTING}_UNKNOWN`),
    /// so the note assertion reds naming the dropped key;
    /// `ABRAS_SABOTAGE_GUI_MACHINE_KNOB_NOT_IGNORED=1` drops the two machine
    /// knobs from the note, so the exact-note assertion reds;
    /// `ABRAS_SABOTAGE_RETINEX_GUI_ROUNDTRIP=1` writes the default block over
    /// the live one (the writer then omits the key), so the stated-block
    /// assertion reds first.
    #[test]
    fn a_gui_written_sidecar_round_trips_every_engine_key() {
        use crate::settings::{XtcHrirSource, XtcMode, XtcSettings};

        let dir = bus_scratch("profile-engine-keys");
        let panel = Settings {
            engine: EngineMode::Plus,
            // The resample toggle is what makes the writer state
            // `engine.sample_rate_hz` at all.
            resample: true,
            rate: 96_000,
            xtc: XtcSettings {
                mode: XtcMode::Binaural,
                span_deg: 14.5,
                dist_m: 0.75,
                reg_beta: 0.035,
                bass_bypass: true,
                bass_hz: 90.0,
                osd: false,
                hrir: XtcHrirSource::Sphere,
            },
            vbe: abras_core::vbe::VbeCfg {
                enable: true,
                cutoff_hz: 110.0,
                amount: 0.8,
                ..abras_core::vbe::VbeCfg::default()
            },
            retinex: abras_core::retinex::RetinexCfg {
                enable: true,
                intensity: 0.65,
                bias: 0.4,
                max_boost_db: 6.5,
                detail_range_db: 12.0,
                silence_gate_db: -70.0,
            },
            atmos_routing: AtmosRouting::BedAuto,
            ..Settings::default()
        };

        // Save through the Profiles tab's own writer, then read the document
        // back: the engine statement must carry every non-default key.
        let sidecar = dir.join("engine-keys.json");
        save_profile_to(&panel, &sidecar).expect("a Plus panel with engine keys saves");
        let value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
        assert_eq!(value["engine"]["mode"], "plus");
        assert!(
            value["engine"]["plus_cfg"]
                .as_object()
                .is_some_and(|plus| !plus.is_empty()),
            "engine.plus_cfg must be written as a full snapshot"
        );
        assert_eq!(value["engine"]["sample_rate_hz"].as_u64(), Some(96_000));
        assert_eq!(value["engine"]["layout"], "stereo");
        assert_eq!(value["engine"]["xtc"]["mode"], "binaural");
        assert_eq!(value["engine"]["xtc"]["span_deg"].as_f64(), Some(14.5));
        assert_eq!(value["engine"]["vbe"]["enable"], true);
        assert_eq!(value["engine"]["vbe"]["amount"].as_f64(), Some(0.8));
        assert_eq!(value["engine"]["retinex"]["intensity"].as_f64(), Some(0.65));
        assert_eq!(value["engine"]["ambisonic_routing"], "bed-auto");

        // Load through the same all-or-nothing reader the Profiles tab uses.
        let mut loaded = Settings::default();
        let note = loaded
            .apply_profile_json(&value, dir.as_path())
            .expect("a sidecar we wrote must load");
        // The writer states the two `plus_cfg` machine knobs (`use_cuda`,
        // `cuda_tensor_precision`): they describe the host that wrote the
        // bundle, not the render. The core loader counts them as ignored host
        // facts and applies neither, so the GUI note names exactly those two —
        // the same note the CLI prints for the same bundle.
        assert_eq!(
            note,
            "ignored 2 unknown profile key(s): engine.plus_cfg.use_cuda, \
             engine.plus_cfg.cuda_tensor_precision",
            "the loader reported a key this writer emits as unknown"
        );
        assert_eq!(
            loaded.render_cfg(),
            panel.render_cfg(),
            "a GUI-written bundle must reload to the same RenderCfg"
        );
        assert!(
            loaded.resample && loaded.rate == 96_000,
            "engine.sample_rate_hz must round-trip as an active resample"
        );
        assert_eq!(loaded.xtc, panel.xtc, "engine.xtc must round-trip");
        assert_eq!(
            loaded.atmos_routing, panel.atmos_routing,
            "engine.ambisonic_routing must round-trip"
        );

        // A stated routing token no render path can run is a typed refusal
        // naming the key, never a silent fallback to `auto`.
        let mut bad = value.clone();
        bad["engine"]["ambisonic_routing"] = serde_json::json!("quadraphonic");
        let error = Settings::default()
            .apply_profile_json(&bad, dir.as_path())
            .expect_err("an unknown routing token must be refused");
        assert!(
            error.contains("engine.ambisonic_routing") && error.contains("quadraphonic"),
            "the refusal must name the key and the token: {error}"
        );

        // An engine layout the schema cannot express is refused the same way.
        let mut bad = value.clone();
        bad["engine"]["layout"] = serde_json::json!("7.1.4");
        let error = Settings::default()
            .apply_profile_json(&bad, dir.as_path())
            .expect_err("an unsupported engine.layout must be refused");
        assert!(
            error.contains("unsupported engine.layout") && error.contains("7.1.4"),
            "the refusal must name the key and the value: {error}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The queue's render-mode button must be reversible: selecting the object
    /// path and clicking the selected button again returns to the ffmpeg bed.
    /// A one-way switch would strand the session in the object path with no
    /// control to undo it. `ABRAS_SABOTAGE_GUI_ATMOS_ONE_WAY=1` restores the
    /// pre-fix one-way selection and this test goes red.
    #[test]
    fn the_atmos_mode_button_returns_to_the_ffmpeg_bed() {
        assert_eq!(toggle_atmos_mode(AtmosMode::Bed), AtmosMode::ObjectsHoa7);
        assert_eq!(
            toggle_atmos_mode(AtmosMode::ObjectsHoa7),
            AtmosMode::Bed,
            "a one-way switch strands the session in the object path"
        );
        assert!(
            method_source("queue_panel")
                .contains("self.atmos_mode = toggle_atmos_mode(self.atmos_mode)"),
            "the queue panel no longer routes its mode button through the toggle"
        );
    }

    /// Gap 6 (archive 4288): the Atmos panel exposes the CLI's remaining
    /// bridge surface, not just render/mode/path. `ABRAS_SABOTAGE_GUI_BRIDGE_FLAGS=1`
    /// drops each verb/flag from the argv, restoring the old 3-of-6 subset and
    /// turning this test red.
    #[test]
    fn the_bridge_panel_exposes_probe_decode_and_layout() {
        let abras = PathBuf::from("/usr/bin/abras");
        let bridge_dir = PathBuf::from("/plugins");
        let input = PathBuf::from("/media/movie.mka");
        let out = PathBuf::from("/tmp/out");
        let text = |argv: Vec<std::ffi::OsString>| -> Vec<String> {
            argv.iter()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect()
        };

        let probe = text(bridge_probe_args(&abras, &bridge_dir));
        assert!(
            probe.iter().any(|arg| arg == "--bridge-probe"),
            "the probe argv lost its verb: {probe:?}"
        );
        assert!(
            probe.iter().any(|arg| arg == "--json"),
            "the probe report must be machine-readable: {probe:?}"
        );

        let decode = text(bridge_decode_args(&abras, &bridge_dir, &input, &out));
        assert!(
            decode.iter().any(|arg| arg == "--bridge-decode"),
            "the decode argv lost its verb: {decode:?}"
        );
        assert_eq!(
            decode
                .iter()
                .position(|arg| arg == "-o")
                .map(|i| decode[i + 1].as_str()),
            Some("/tmp/out")
        );
        assert_eq!(
            decode.last().map(String::as_str),
            Some("/media/movie.mka"),
            "the selected file must be the last positional argument"
        );
        assert_eq!(
            bridge_decode_output(&input, &out),
            out.join("movie.bridge.wav"),
            "the decode existence check must name the file the CLI writes"
        );

        for layout in ["7.1.4", "9.1.6"] {
            let bed = text(bridge_bed_args(&abras, &bridge_dir, layout, &input, &out));
            let at = bed
                .iter()
                .position(|arg| arg == "--bridge-layout")
                .unwrap_or_else(|| panic!("the bed argv lost --bridge-layout: {bed:?}"));
            assert_eq!(bed[at + 1], layout, "the chosen bed must reach the CLI");
            assert!(
                bed.iter().any(|arg| arg == "--bridge-mode") && bed.iter().any(|arg| arg == "bed"),
                "the bed render must name its mode: {bed:?}"
            );
            let expected = bridge_bed_output(&input, &out, layout);
            assert_eq!(
                expected,
                out.join(format!("movie.bridge.{}.wav", bridge_layout_tag(layout)))
            );
        }
        assert_eq!(bridge_layout_tag("7.1.4"), "714");
        assert_eq!(bridge_layout_tag("9.1.6"), "916bs2051");
        assert_eq!(bridge_layout_tag("9.1.6-wfx"), "916");
        // The exact BS.2051 set and the WFX set must not share a file name:
        // this is the tag the CLI's writer actually appends.
        assert_eq!(
            bridge_bed_output(&input, &out, "9.1.6"),
            out.join("movie.bridge.916bs2051.wav"),
            "the GUI must expect the tag the CLI's `layout_tag` writes"
        );

        let panel = method_source("queue_panel");
        for needle in [
            "self.start_bridge_probe()",
            "self.start_bridge_decode()",
            "self.start_bridge_bed()",
            "&mut self.bridge_layout",
            "Bridge decoder (--bridge-probe",
        ] {
            assert!(panel.contains(needle), "the Atmos panel lost `{needle}`");
        }
    }

    /// A unique scratch directory per test, removed by the test itself.
    fn bus_scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "abras-gui-bus-{}-{}-{name}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// The bus validator accepts only the 64-channel float bus: the 9.1.6 bed
    /// is named as such, and integer PCM is refused instead of being decoded
    /// as if it were the pre-HRTF signal.
    #[test]
    fn the_bus_validator_accepts_only_the_64_channel_float_bus() {
        assert_eq!(HOA_CH, 64, "the order-7 bus is 64 ACN/N3D channels");
        let dir = bus_scratch("bus-validate");
        let path = dir.join("bus.wav");
        abras_core::wav::write_f32_fact(&path, 48_000, HOA_CH as u16, &vec![0.25f32; HOA_CH * 8])
            .expect("write the fixture");
        validate_atmos_bus_wav(&path).expect("the 64-channel float bus must validate");

        // A 16-channel file is the 9.1.6 bed, not the order-7 bus.
        let bed = dir.join("bed.wav");
        abras_core::wav::write_f32_fact(&bed, 48_000, 16, &vec![0.0f32; 16 * 4]).unwrap();
        let err = validate_atmos_bus_wav(&bed).expect_err("a 16-channel bed is not the bus");
        let text = err.message();
        assert!(
            text.contains("64-channel order-7 bus") && text.contains("got 16"),
            "the wrong-channel refusal lost its reason: {text}"
        );

        // Integer samples are a different signal, not a wider bus.
        let pcm = dir.join("pcm.wav");
        let mut writer =
            abras_core::wav::WavWriter::create(&pcm, 48_000, HOA_CH as u16, 16, false, None)
                .expect("create integer bus");
        writer.write(&vec![0u8; HOA_CH * 2 * 4]).unwrap();
        writer.finish().unwrap();
        let err = validate_atmos_bus_wav(&pcm).expect_err("integer PCM is not the f32 bus");
        assert!(
            err.message().contains("32-bit float"),
            "the sample-format refusal lost its reason: {}",
            err.message()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `ABRAS_BIN` wins over the PATH search (the refusal text has always told
    /// the operator to set it), and an empty value counts as unset.
    #[test]
    fn abras_bin_points_the_bus_child_at_the_binary() {
        let fake = PathBuf::from("/nonexistent/abras-from-abras-bin");
        assert_eq!(
            atmos_abras_bin(Some(fake.clone().into_os_string())),
            Some(fake),
            "ABRAS_BIN must be honoured"
        );
        assert_eq!(
            atmos_abras_bin(Some(std::ffi::OsString::new())),
            abras_core::probe::which("abras"),
            "an empty ABRAS_BIN is the same as unset"
        );
    }

    /// The scratch directory that holds the bus WAVs is removed once the
    /// render has finished with them; leaving it behind leaks a whole
    /// 64-channel decode per run.
    #[test]
    fn the_atmos_work_directory_is_removed_after_the_run() {
        let dir = bus_scratch("bus-cleanup");
        let work = dir.join("work");
        std::fs::create_dir_all(work.join("item-0")).unwrap();
        std::fs::write(work.join("item-0/bus.wav"), b"bus").unwrap();
        remove_atmos_work_dir(&work);
        assert!(
            !work.exists(),
            "the Atmos bus scratch directory was left behind"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A fake `abras` shows what the worker hands the renderer: the 64-channel
    /// bus WAV itself, in its own scratch directory, paired with the source
    /// media file — never a `.atmos-stereo.wav` intermediate, and never a file
    /// written next to the user's output.
    #[cfg(unix)]
    #[test]
    fn the_bus_worker_hands_over_the_bus_and_writes_no_stereo_intermediate() {
        use std::os::unix::fs::PermissionsExt;

        let dir = bus_scratch("bus-worker");
        let fixture = dir.join("fixture-bus.wav");
        abras_core::wav::write_f32_fact(
            &fixture,
            48_000,
            HOA_CH as u16,
            &vec![0.125f32; HOA_CH * 16],
        )
        .expect("write the bus fixture");

        let script = dir.join("fake-abras");
        let text = format!(
            "#!/bin/sh\n\
             out=\"\"\n\
             last=\"\"\n\
             while [ $# -gt 0 ]; do\n\
               case \"$1\" in\n\
                 -o) shift; out=\"$1\" ;;\n\
                 *) last=\"$1\" ;;\n\
               esac\n\
               shift\n\
             done\n\
             stem=$(basename \"$last\")\n\
             stem=${{stem%.*}}\n\
             cp '{}' \"$out/$stem.bridge.hoa7-bus.wav\" || exit 9\n\
             printf '{{}}' > \"$out/$stem.bridge.hoa7-bus.oamd.json\"\n",
            fixture.display()
        );
        std::fs::write(&script, text).expect("write fake abras");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("make the fake executable");

        let source = dir.join("movie.mkv");
        std::fs::write(&source, b"the fake ignores the container").unwrap();
        let dst = dir.join("out/movie.wav");
        let items = vec![batch::Item::new(source.clone(), dst.clone())];
        let busy = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let work = dir.join("work");
        let ready = run_atmos_bus_batch(&items, &script, &dir, &busy, &cancel, &work)
            .expect("the fake bus run must succeed");
        assert_eq!(ready.len(), 1);
        let bus = &ready[0];
        assert_eq!(
            bus.origin, source,
            "the queue must keep naming the media file"
        );
        assert_eq!(bus.item.dst, dst, "the render destination is unchanged");
        assert_eq!(
            bus.item.src.file_name().unwrap(),
            "movie.bridge.hoa7-bus.wav",
            "the render item must be the order-7 bus, not a stereo decode"
        );
        assert!(
            bus.item.src.starts_with(&work),
            "the bus must live in the run's scratch directory"
        );
        let (info, _) = abras_core::wav::read_info(&bus.item.src).expect("read the bus header");
        assert_eq!(info.channels as usize, HOA_CH);
        assert!(info.float && info.bits == 32);
        for stale in [
            dst.with_file_name("movie.atmos-stereo.wav"),
            work.join("item-0/movie.atmos-stereo.wav"),
        ] {
            assert!(
                !stale.exists(),
                "a stereo intermediate was written: {}",
                stale.display()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Default)]
    struct BusCapture {
        l: Mutex<Vec<f64>>,
        r: Mutex<Vec<f64>>,
    }

    impl pipeline::SampleTap for BusCapture {
        fn tap(
            &self,
            _planar: &[Option<&[f64]>; abras_core::dsp::SLOTS],
            l: &[f64],
            r: &[f64],
            n: usize,
        ) {
            self.l.lock().unwrap().extend_from_slice(&l[..n]);
            self.r.lock().unwrap().extend_from_slice(&r[..n]);
        }
    }

    /// The object route end to end: a 64-channel bus rendered through the same
    /// config `drain_atmos_bus` builds is planned on the ambisonic path, names
    /// exactly one MagLS decode, and produces `frames + STFT latency` finite
    /// samples — the bus reached the decoder once and was not binauralized
    /// before it.
    #[test]
    fn the_object_bus_renders_through_the_ambisonic_input_exactly_once() {
        assert_eq!(HOA_CH, 64);
        let dir = bus_scratch("bus-e2e");
        let frames = 4096usize;
        let mut bus = Vec::with_capacity(frames * HOA_CH);
        for i in 0..frames {
            for c in 0..HOA_CH {
                bus.push(((i + c) as f32 / frames as f32) - 0.5);
            }
        }
        let src = dir.join("movie.bridge.hoa7-bus.wav");
        abras_core::wav::write_f32_fact(&src, 48_000, HOA_CH as u16, &bus).unwrap();
        let dst = dir.join("movie.wav");

        // The plan still resolves the output encoder; WAV never depends on a
        // verified 24-bit FLAC encoder, which this host may not have.
        let settings = Settings {
            format: Format::Wav,
            ..Settings::default()
        };
        let cfg = settings.batch_cfg_ambisonic_input();
        assert!(cfg.render.input_ambisonic);
        let tools = Tools::discover();
        let caps = Caps::default();
        let plan = pipeline::plan_file(&src, &dst, &cfg.render, &tools, &caps)
            .expect("the bus must plan on the ambisonic path");
        assert_eq!(
            plan.stage,
            abras_core::stages::InputStage::Ambisonic,
            "the bus must not take the speaker-bed path"
        );
        let decodes = plan
            .chain
            .iter()
            .filter(|line| line.contains("MagLS binaural decode"))
            .count();
        assert_eq!(
            decodes, 1,
            "the bus must be binauralized exactly once: {:?}",
            plan.chain
        );

        let tap = Arc::new(BusCapture::default());
        let mut opts = pipeline::RenderOpts::new(&tools, &caps);
        opts.tap = Some(tap.clone());
        let mut render = cfg.render;
        render.out.format = abras_core::stages::OutFormat::Null;
        render.limiter.enable = false;
        let report = pipeline::render_file(&src, &dst, &render, &opts).expect("render the bus");
        // The render length is the input plus the bus decoder's whole latency,
        // and that latency is the STFT OLA plus the MagLS table's baked bulk
        // delay (`HoaBinauralRenderer::latency_samples`: 1,536 + 128 = 1,664
        // at 48 kHz with the STN assist off). Build the same table core builds
        // when the render names neither a head mesh nor a SOFA set, so a change
        // in the decoder's delay moves this expectation with it instead of
        // leaving a stale constant behind.
        let freqs = abras_core::upmix::HoaBinauralRenderer::bin_frequencies(48_000);
        let decoder = abras_core::hoa::MagLsDecoder::build(
            &freqs,
            abras_core::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        let latency = abras_core::upmix::HoaBinauralRenderer::n_fft(48_000)
            - abras_core::upmix::HoaBinauralRenderer::hop(48_000)
            + decoder.latency_samples();
        assert_eq!(
            report.frames as usize,
            frames + latency,
            "the render must be input + the bus decoder's full latency"
        );
        let l = tap.l.lock().unwrap();
        let r = tap.r.lock().unwrap();
        assert_eq!(l.len(), report.frames as usize);
        assert_eq!(r.len(), report.frames as usize);
        assert!(l.iter().chain(r.iter()).all(|s| s.is_finite()));
        assert!(
            l.iter().chain(r.iter()).any(|s| s.abs() > 1e-6),
            "the decoded bus is silent"
        );
        drop(l);
        drop(r);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The child's typed refusal is surfaced verbatim, and it never becomes a
    /// bed render: the route stays a refusal for the object mode.
    #[test]
    fn a_typed_child_refusal_surfaces_and_never_runs_the_bed() {
        let dir = bus_scratch("refusal");
        let busy = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut cmd = std::process::Command::new("sh");
        cmd.args([
            "-c",
            "echo 'movie.mkv carries no TrueHD/MLP object stream; audio streams: flac' >&2; \
             exit 3",
        ]);
        let err = run_atmos_bus_child(
            cmd,
            &busy,
            &cancel,
            &dir.join("report.json"),
            &dir.join("stderr.txt"),
        )
        .expect_err("a nonzero child must refuse, not succeed");
        assert_eq!(
            err,
            BusRunError::Refused(
                "movie.mkv carries no TrueHD/MLP object stream; audio streams: flac".to_string()
            ),
            "the typed stderr line must be the refusal text"
        );
        assert!(
            !busy.load(Ordering::SeqCst),
            "the running latch must clear after a refusal"
        );
        assert!(
            atmos_route(AtmosMode::ObjectsHoa7, false).is_err(),
            "a child refusal must never turn into the ffmpeg bed"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Cancel kills and reaps the child: the runner returns `Cancelled` long
    /// before the child's own 30 s would elapse, and the latch clears.
    #[test]
    fn cancelling_the_bus_kills_the_child() {
        let dir = bus_scratch("cancel");
        let busy = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "sleep 30"]);
        let out = dir.join("report.json");
        let errp = dir.join("stderr.txt");
        let (tx, rx) = std::sync::mpsc::channel();
        let b = Arc::clone(&busy);
        let c = Arc::clone(&cancel);
        let handle = std::thread::spawn(move || {
            let result = run_atmos_bus_child(cmd, &b, &c, &out, &errp);
            let _ = tx.send(result);
        });
        std::thread::sleep(std::time::Duration::from_millis(150));
        cancel.store(true, Ordering::SeqCst);
        let result = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("cancel must kill the child, not leave it running");
        assert_eq!(result, Err(BusRunError::Cancelled));
        assert!(
            !busy.load(Ordering::SeqCst),
            "the latch must clear on cancel"
        );
        handle.join().expect("the runner thread must exit");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One run at a time: a second start is refused and must not clear the
    /// latch the first run owns.
    #[test]
    fn the_bus_child_admits_one_run_at_a_time() {
        let dir = bus_scratch("latch");
        let busy = Arc::new(AtomicBool::new(true));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut cmd = std::process::Command::new("sh");
        cmd.args(["-c", "exit 0"]);
        let err = run_atmos_bus_child(
            cmd,
            &busy,
            &cancel,
            &dir.join("report.json"),
            &dir.join("stderr.txt"),
        )
        .expect_err("a second concurrent run must be refused");
        assert_eq!(err, BusRunError::Busy);
        assert!(
            busy.load(Ordering::SeqCst),
            "a refused second run must not clear the running latch"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The argv asks for the pre-HRTF bus and never for the binaural render;
    /// the output names are the contract the reader consumes.
    #[test]
    fn the_atmos_bus_asks_for_the_pre_hrtf_bus_not_the_binaural_render() {
        assert_eq!(ATMOS_BUS_MODE, "hoa7-bus");
        let argv = atmos_bus_args(
            std::path::Path::new("/usr/bin/abras"),
            std::path::Path::new("/usr/lib/orender"),
            std::path::Path::new("Charles_DV7.mkv"),
            std::path::Path::new("/out"),
        );
        let argv: Vec<String> = argv
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            argv,
            vec![
                "/usr/bin/abras",
                "-f",
                "wav",
                "--bridge-render",
                "--bridge-mode",
                "hoa7-bus",
                "--json",
                "--bridge-path",
                "/usr/lib/orender",
                "-o",
                "/out",
                "Charles_DV7.mkv",
            ]
        );
        assert!(
            !argv
                .windows(2)
                .any(|w| w[0] == "--bridge-mode" && w[1] == "hoa7"),
            "the binaural `--bridge-mode hoa7` output must never be requested"
        );
        let (wav, sidecar) = atmos_bus_outputs(
            std::path::Path::new("/in/Charles_DV7.mkv"),
            std::path::Path::new("/out"),
        );
        assert_eq!(wav, PathBuf::from("/out/Charles_DV7.bridge.hoa7-bus.wav"));
        assert_eq!(
            sidecar,
            PathBuf::from("/out/Charles_DV7.bridge.hoa7-bus.oamd.json")
        );
        // The production arm feeds the 64-channel bus into the shared chain
        // with the ambisonic-input config; nothing decodes it in the GUI.
        assert!(
            method_source("start_with_items").contains("self.start_atmos_bus(explicit_items)"),
            "the object route no longer takes the bus"
        );
        // An active canceller must never be silently dropped on the object
        // route: that path has no XTC stage, so it has to refuse by name.
        assert!(
            method_source("start_with_items").contains("self.settings.xtc.is_active()"),
            "the object route would silently drop an enabled XTC"
        );
        let drain = method_source("drain_atmos_bus");
        assert!(
            drain.contains("batch_cfg_ambisonic_input()")
                && drain.contains("launch_batch_with_config(items"),
            "the bus no longer joins the shared chain on the ambisonic path"
        );
        let worker = method_source("run_atmos_bus_batch");
        assert!(
            worker.contains("validate_atmos_bus_wav(&bus_wav)?"),
            "the worker no longer validates the bus it hands over"
        );
        assert!(
            !worker.contains("decode_atmos_bus") && !worker.contains("atmos-stereo.wav"),
            "the worker must not decode or write a stereo intermediate"
        );
    }

    /// The app opens on the mode chooser: the window draws with no pick
    /// untouched, the gate precedes the Advanced panels, and each pick does
    /// exactly the navigation it promises.
    #[test]
    fn the_app_opens_on_the_mode_chooser() {
        egui::__run_test_ctx(|ctx| {
            assert!(
                mode_chooser(ctx).is_none(),
                "an untouched chooser must not pick a mode"
            );
        });
        let chooser = method_source("mode_chooser");
        for needle in ["Choose mode", "Easy mode", "Advanced", "Live playback"] {
            assert!(chooser.contains(needle), "the chooser lost `{needle}`");
        }
        let update = method_source("update");
        let gate_at = update
            .find("if self.mode_chosen.is_none()")
            .expect("update no longer gates on the mode chooser");
        let advanced_at = update
            .find("self.top_panel(ctx)")
            .expect("update no longer draws the Advanced shell");
        assert!(
            gate_at < advanced_at,
            "the chooser must draw before the Advanced panels"
        );
        assert!(
            update[gate_at..advanced_at].contains("return;"),
            "the chooser branch must stop the Advanced shell from drawing behind it"
        );
        // The transitions themselves, not their source text: each pick does
        // exactly the navigation it promises and nothing else.
        let (mut chosen, mut easy_open, mut player_open) = (None, false, false);
        mode_pick(
            StartPick::Easy,
            &mut chosen,
            &mut easy_open,
            &mut player_open,
        );
        assert_eq!(chosen, Some(StartMode::Easy));
        assert!(easy_open, "choosing Easy must open the wizard it owns");
        assert!(
            !player_open,
            "Easy must not open the daemon Playback window"
        );
        chosen = None;
        easy_open = false;
        mode_pick(
            StartPick::Advanced,
            &mut chosen,
            &mut easy_open,
            &mut player_open,
        );
        assert_eq!(chosen, Some(StartMode::Advanced));
        assert!(!easy_open, "Advanced must not open the Easy wizard");
        assert!(!player_open, "Advanced must not open the Playback window");
        chosen = None;
        mode_pick(
            StartPick::LivePlayback,
            &mut chosen,
            &mut easy_open,
            &mut player_open,
        );
        assert_eq!(chosen, Some(StartMode::Advanced));
        assert!(!easy_open);
        assert!(
            player_open,
            "the chooser's live-playback entry must open the daemon Playback window"
        );
        // And the shell really uses that transition.
        assert!(
            method_source("mode_pick").contains("&mut self.easy_ui.open"),
            "App::mode_pick no longer applies the Easy wizard transition"
        );
    }

    /// The startup dependency report maps every probe to what breaks and where
    /// to get it, and a complete host reports nothing missing. The facts are
    /// injected, so the test never touches the host.
    #[test]
    fn the_dependency_report_names_what_breaks_and_where_to_get_it() {
        let all = DepFacts {
            ffmpeg: true,
            ffprobe: true,
            abras: true,
            bridge_dir: true,
            daemon: true,
            out_dir_writable: true,
            profile_dir_writable: true,
        };
        let complete = dependency_report(&all);
        assert_eq!(complete.len(), 7);
        assert!(
            complete.iter().all(|d| d.present),
            "a complete host must report nothing missing"
        );
        let missing_none: Vec<&DepCheck> = complete.iter().filter(|d| !d.present).collect();
        assert!(missing_none.is_empty(), "the no-missing path must be empty");

        let report = dependency_report(&DepFacts::default());
        let missing = report.iter().filter(|d| !d.present).count();
        assert_eq!(
            missing, 7,
            "every dependency must be reported when none is present"
        );
        let find = |name: &str| {
            report
                .iter()
                .find(|d| d.name == name)
                .unwrap_or_else(|| panic!("the report lost `{name}`"))
        };
        let ffmpeg = find("ffmpeg");
        assert!(
            ffmpeg.affects.contains("render"),
            "ffmpeg must name the renders it breaks"
        );
        assert!(
            ffmpeg.url.starts_with("https://ffmpeg.org"),
            "ffmpeg must link its official download page"
        );
        assert!(find("ffprobe").affects.contains("Atmos"));
        let daemon = find("abras-pipewire daemon");
        assert!(daemon.affects.contains("live playback"));
        assert!(daemon.url.contains("pipewire.org"));
        let abras = find("abras binary");
        assert!(
            abras.affects.contains("Atmos"),
            "the abras child seam must name Atmos"
        );
        assert_eq!(
            abras.url, "README.md",
            "the abras seam must link the README the release ships"
        );
        assert_eq!(find("/usr/lib/orender plugins").url, "README.md");
        // A project link is a path under the docs root, rendered with
        // `project_doc_url`; it must name a file that exists there. The
        // development root mirrors the release's `share/doc/abras`, where
        // `scripts/release.sh` installs README.md, so both layouts resolve.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for check in &report {
            if !check.url.starts_with("https://") && !check.url.is_empty() {
                assert!(
                    root.join(check.url).is_file(),
                    "{} links to a project doc that is not in the tree: `{}`",
                    check.name,
                    check.url
                );
            }
        }
        for name in ["output folder writable", "profile folder writable"] {
            let item = find(name);
            assert!(item.url.is_empty(), "{name} has no download link");
            assert!(!item.affects.is_empty(), "{name} must say what breaks");
        }

        // The scan runs once from update, and the report is drawn from windows.
        let update = method_source("update");
        assert!(update.contains("self.kick_health_scan(ctx)"));
        assert!(
            method_source("kick_health_scan").contains("if self.health_started"),
            "the scan latch is gone: the probes would spawn every frame"
        );
        assert!(method_source("windows").contains("self.health_window(ctx)"));
        assert!(
            method_source("health_window").contains("self.health_dismissed"),
            "the startup report must stay dismissible"
        );
    }

    /// A scan that could not run is its own state, never the all-clear that an
    /// empty missing list means, and project docs are clickable file links.
    #[test]
    fn a_failed_health_scan_is_not_an_all_clear() {
        assert_eq!(health_notice(&HealthSlot::Pending), HealthNotice::Pending);
        assert_eq!(
            health_notice(&HealthSlot::Unavailable("no worker".to_string())),
            HealthNotice::Unavailable("no worker".to_string())
        );
        let all = DepFacts {
            ffmpeg: true,
            ffprobe: true,
            abras: true,
            bridge_dir: true,
            daemon: true,
            out_dir_writable: true,
            profile_dir_writable: true,
        };
        assert_eq!(
            health_notice(&HealthSlot::Report(dependency_report(&all))),
            HealthNotice::Missing(Vec::new()),
            "an empty missing list must only come from a real report"
        );
        assert!(method_source("kick_health_scan").contains("HealthSlot::Unavailable"));
        let window = method_source("health_window");
        assert!(
            window.contains("HealthNotice::Unavailable")
                && window.contains("startup checks unavailable"),
            "the unavailable state must be shown, not confusable with all-clear"
        );
        assert!(
            window.contains("project_doc_url"),
            "project docs must render as links, not weak text"
        );
        let url = project_doc_url("docs/design/gui-atmos-hoa7-2026-12-02.md");
        assert!(
            url.starts_with("file://"),
            "a project doc must be a link: {url}"
        );
        assert!(
            url.ends_with("docs/design/gui-atmos-hoa7-2026-12-02.md"),
            "{url}"
        );

        // An environment-pinned program is present without a PATH hit, and a
        // pinned path that does not exist never counts as present.
        let pinned = std::env::temp_dir().join(format!("abras-health-bin-{}", std::process::id()));
        std::fs::write(&pinned, b"#!/bin/sh\n").expect("scratch tool");
        assert!(
            tool_present(&pinned),
            "an absolute pinned program must count as present"
        );
        let _ = std::fs::remove_file(&pinned);
        assert!(
            !tool_present(std::path::Path::new("/nonexistent/abras")),
            "a missing pinned path must not count"
        );
        assert!(
            !tool_present(std::path::Path::new("abras-not-installed-for-this-test")),
            "an absent bare name must not count"
        );
        let scan = method_source("scan_dependencies");
        assert!(
            scan.contains("easy_ui::ToolPaths::resolve()")
                && scan.contains("resolve_pipewire_bin(None)"),
            "the health scan must honor ABRAS_BIN and ABRAS_PIPEWIRE_BIN"
        );
    }

    /// The daemon controls follow the Easy wizard's audition socket while it is
    /// ready and return to the default socket when the slot empties.
    #[test]
    fn the_playback_socket_follows_the_easy_audition_slot() {
        use std::path::Path;
        let audition = Path::new("/work/audition/abras-pipewire.sock");
        let other = Path::new("/work/other/abras-pipewire.sock");
        assert_eq!(
            playback_socket_decision(None, None),
            PlaybackSocketDecision::Keep,
            "no swap in force and no slot: the default client stays untouched"
        );
        assert_eq!(
            playback_socket_decision(Some(audition), Some(other)),
            PlaybackSocketDecision::Audition(other.to_path_buf()),
            "a replacement audition socket must take over"
        );
        assert_eq!(
            playback_socket_decision(None, Some(audition)),
            PlaybackSocketDecision::Audition(audition.to_path_buf())
        );
        assert_eq!(
            playback_socket_decision(Some(other), Some(audition)),
            PlaybackSocketDecision::Audition(audition.to_path_buf()),
            "a ready audition daemon must take over the controls"
        );
        assert_eq!(
            playback_socket_decision(Some(audition), Some(audition)),
            PlaybackSocketDecision::Keep,
            "an unchanged slot must not rebuild the client every frame"
        );
        assert_eq!(
            playback_socket_decision(Some(audition), None),
            PlaybackSocketDecision::Default,
            "a stopped audition daemon must restore the default socket"
        );

        let update = method_source("update");
        let gate = update
            .find("if self.mode_chosen.is_none()")
            .expect("the chooser gate is gone");
        let sync = update
            .find("self.sync_playback_socket()")
            .expect("the daemon controls no longer follow the audition slot");
        assert!(sync > gate, "the socket poll must run in the shell");
        let swap = method_source("sync_playback_socket");
        for needle in [
            "self.easy_ui.audition_socket()",
            "ipc::Client::connect(&path)",
            "ipc::Client::connect_default()",
            "self.daemon_path = Some(path.clone())",
            "self.player = None",
        ] {
            assert!(swap.contains(needle), "the socket swap lost `{needle}`");
        }
        assert!(
            swap.contains("old.detach()"),
            "the replaced client must be detached, never joined on the egui thread"
        );
        let open = method_source("open_track");
        assert!(
            open.contains("playback::pcm_socket_path(&control)"),
            "the PCM socket must stay derived from the swapped control path"
        );
        // The connect, handshake and container probe belong to the worker: the
        // `Playback::open` call must come after the thread is spawned, and the
        // update loop must fold the result in through `poll_player_loading`.
        let spawn = open
            .find("abras-player-open")
            .expect("Playback::open must run on its own worker thread");
        let call = open
            .find("playback::Playback::open")
            .expect("the worker must open the player");
        assert!(
            call > spawn,
            "Playback::open must be inside the spawned worker, not on the egui thread"
        );
        assert!(
            method_source("update").contains("self.poll_player_loading(ctx)"),
            "the update loop must poll the player-open worker"
        );
    }

    /// The rack's input bank is the resolved bed: 12 lanes for 7.1.4 (not the
    /// 18-row display table), the four BS.2051 extensions kept for the exact
    /// 9.1.6 bed (not dropped by the WFX 18-slot table), and the legacy eight
    /// input rows for 2.0.
    #[test]
    fn the_rack_shows_the_resolved_bed_lanes() {
        let layout_order = |layout: u32| -> Vec<mask::Speaker> {
            mask::Speaker::ALL
                .iter()
                .copied()
                .filter(|s| layout & s.bit() != 0)
                .collect()
        };
        let order_714 = layout_order(0x2d63f);
        assert_eq!(
            order_714.len(),
            12,
            "the 7.1.4 fixture must resolve twelve speakers"
        );
        let lanes = rack_slots(&order_714);
        assert_eq!(
            lanes.len(),
            12,
            "7.1.4 must draw twelve bed lanes, not the 18-row display table"
        );
        let names: Vec<&str> = lanes.iter().map(|s| s.name()).collect();
        for present in ["FL", "FR", "FC", "LFE", "TFL", "TFR", "TBL", "TBR"] {
            assert!(
                names.contains(&present),
                "the 7.1.4 lane list lost {present}"
            );
        }
        for absent in ["TFC", "TBC"] {
            assert!(
                !names.contains(&absent),
                "the 7.1.4 lane list invented the absent slot {absent}"
            );
        }
        for slot in &lanes {
            assert_ne!(
                slot.bit() & 0x2d63f,
                0,
                "lane {} is not in the resolved layout",
                slot.name()
            );
        }

        let order_20 = layout_order(0x3);
        assert_eq!(order_20.len(), 2);
        assert_eq!(
            rack_slots(&order_20).len(),
            8,
            "a 2.0 render must keep the legacy eight input rows"
        );

        // The exact BS.2051 9.1.6 bed: its four extension positions live past
        // the WFX eighteen, and the rack must draw them rather than lose them.
        let order_bs = mask::LAYOUT_9_1_6_BS2051.to_vec();
        assert_eq!(order_bs.len(), 16);
        let lanes = rack_slots(&order_bs);
        assert_eq!(
            lanes.len(),
            16,
            "the BS.2051 bed must draw sixteen lanes, extensions included"
        );
        let names: Vec<&str> = lanes.iter().map(|s| s.name()).collect();
        for present in ["FWL", "FWR", "TSL", "TSR"] {
            assert!(
                names.contains(&present),
                "the BS.2051 lane list lost {present}"
            );
        }
        for absent in ["FLC", "FRC", "TFC", "TBC"] {
            assert!(
                !names.contains(&absent),
                "the BS.2051 lane list invented the WFX substitute {absent}"
            );
        }
        let mask_bs = mask::mask_of_speakers(&order_bs);
        assert_eq!(mask_bs, abras_core::dsp::MASK_9_1_6_BS2051);
        for slot in &lanes {
            assert_ne!(
                slot.bit() & mask_bs,
                0,
                "lane {} is not in the resolved BS.2051 layout",
                slot.name()
            );
        }

        // The WFX 9.1.6 set stays on the 18-slot table and names FLC/FRC.
        let order_wfx = mask::speakers_from_mask(abras_core::dsp::MASK_9_1_6)
            .expect("the WFX 9.1.6 set decodes");
        let wfx_lanes = rack_slots(&order_wfx);
        assert_eq!(wfx_lanes.len(), 16);
        let wfx_names: Vec<&str> = wfx_lanes.iter().map(|s| s.name()).collect();
        assert!(wfx_names.contains(&"FLC") && wfx_names.contains(&"TFC"));
        assert!(!wfx_names.contains(&"FWL"));
    }

    /// The export module is wired exactly once: its declaration, its App field
    /// and its `show` call; main.rs duplicates none of its controls.
    #[test]
    fn the_export_window_is_wired_from_main() {
        let src = include_str!("main.rs");
        assert!(
            src.contains("\nmod export_ui;"),
            "main.rs no longer declares the export module"
        );
        assert!(
            src.contains("export_ui: export_ui::ExportUi,"),
            "the App field is gone"
        );
        assert!(
            src.contains("export_ui: export_ui::ExportUi::default(),"),
            "the App field is no longer initialised"
        );
        let windows = method_source("windows");
        assert!(
            windows.contains("self.export_ui.show(ctx)"),
            "windows() no longer draws the export window"
        );
        assert!(
            !windows.contains("HeSuVi") && !windows.contains("Equalizer APO"),
            "main.rs is duplicating the export module's controls"
        );
        // R2-7: the window no longer opens itself, so the top bar must own the
        // only opener.
        let top = method_source("top_panel");
        assert!(
            top.contains("selectable_label(self.export_ui.open, \"Export…\")"),
            "the top bar lost the Export… opener; the closed window would be unreachable"
        );
    }

    /// The shared panel renders headlessly against a stock `PlusCfg`; with a
    /// render running its controls are disabled and the snapshot must come back
    /// untouched.
    #[test]
    fn the_body_physics_panel_renders_headlessly_and_is_inert_while_running() {
        let mut p = PlusCfg::default();
        let before = p.clone();
        egui::__run_test_ctx(|ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                assert!(
                    !body_physics_controls(ui, &mut p, true),
                    "a disabled Body & physics panel reported a settings change"
                );
            });
        });
        assert_eq!(p, before, "the disabled panel changed the PlusCfg snapshot");
    }

    /// A real report from a real render, decoded back.
    ///
    /// A fixture rather than a literal, for two reasons: `Report` has thirty fields and a
    /// hand-written one would be all noise, and this way a field that stops reaching the
    /// panel — a rename that drops DC, or the decoded-back pass going unreported — fails a
    /// test instead of quietly vanishing from the copy text.
    fn rendered() -> Report {
        let raw = include_str!("../testdata/clamped.json");
        match serde_json::from_str::<Report>(raw) {
            Ok(r) => r,
            Err(e) => panic!("the fixture no longer matches Report: {e}"),
        }
    }

    /// The meters decay to rest inside a third of a second. What a finished file is
    /// remembered by has to be the numbers, not the memory of a bar.
    #[test]
    fn a_finished_file_keeps_its_numbers_after_the_render() {
        let r = rendered();
        assert!(r.delivered.is_some(), "fixture must carry the decode-back");
        let row = MeterRow::from_report(&r, 0);
        for want in ["tp ", "dBTP", "peak ", "rms "] {
            assert!(
                row.levels.contains(want),
                "the row lost {want}: {}",
                row.levels
            );
        }
        assert!(
            row.levels.contains(".wav"),
            "a row with no file: {}",
            row.levels
        );
        // The full text is what "copy all" hands to a log or a delivery note, so it carries
        // the parts that make a number checkable: the detector ratio, the DC, and the file's
        // own measurement next to the stream's.
        for want in ["@x4", "dc:", "file on disk", "WARNING"] {
            assert!(row.text.contains(want), "the copy text lost {want}");
        }
        // …and the compact row stays quiet about an offset this file does not have: 1.9e-4
        // is measured, reported in the text above, and not a finding.
        assert!(
            !row.levels.contains("dc "),
            "an immaterial offset took the compact row: {}",
            row.levels
        );
    }

    /// A row that reads calm about a file whose own decoded measurement disagrees with its
    /// report is a row that will be trusted anyway.
    #[test]
    fn a_file_disagreeing_with_its_own_report_shows_as_hot() {
        let r = rendered();
        assert!(r.delivered_note.is_some(), "fixture must disagree");
        assert!(
            MeterRow::from_report(&r, 0).hot,
            "a clamped file is listed as calm"
        );

        let mut calm = r.clone();
        calm.delivered_note = None;
        calm.true_peak_dbtp = -20.0;
        calm.limiter = None;
        assert!(
            !MeterRow::from_report(&calm, 0).hot,
            "a cold file is flagged hot, which trains the colour to be ignored"
        );
    }

    /// The dB figure with no logarithm still has to print as itself.
    #[test]
    fn db_prints_the_value_that_has_no_logarithm() {
        assert_eq!(db(f64::NEG_INFINITY), "\u{2212}inf");
        assert_eq!(db(f64::NAN), "n/a");
        assert_eq!(db(-3.0), "-3.00");
    }

    #[test]
    fn meter_row_includes_loudness_metrics_and_exports_csv_and_json() {
        let mut r1 = rendered();
        r1.output = PathBuf::from("/out/track, \"1\".flac");
        r1.true_peak_dbtp = -1.2;
        r1.delivered_note = None;
        r1.loudness = Some(LoudnessReport {
            integrated_lufs: Some(-14.3),
            momentary_max_lufs: Some(-10.1),
            short_term_max_lufs: Some(-12.0),
            lra_lu: Some(6.4),
            plr_db: Some(13.1),
            correlation: 0.87,
        });
        let row1 = MeterRow::from_report(&r1, 0);
        for want in ["I -14.3 LUFS", "LRA 6.4 LU", "PLR 13.1 dB", "ρ +0.87"] {
            assert!(
                row1.levels.contains(want),
                "missing {want} in levels: {}",
                row1.levels
            );
        }
        assert!(row1.text.contains("loudness (BS.1770-5)"));

        let mut r2 = rendered();
        r2.output = PathBuf::from("/out/newer.flac");
        r2.true_peak_dbtp = -0.2;
        r2.loudness = Some(LoudnessReport {
            integrated_lufs: Some(-11.0),
            ..Default::default()
        });
        let row2 = MeterRow::from_report(&r2, 1);
        let history = vec![row1, row2];

        let csv = history_csv(&history, DeliveryTarget::Streaming);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 3, "header + 2 rows: {csv}");
        assert!(lines[0].starts_with("file,true_peak_dbtp,"));
        // Newest first (row2 before row1), with RFC 4180 quoting on row1's filename.
        assert!(lines[1].starts_with("newer.flac,"));
        assert!(lines[1].ends_with(",OVER TP"));
        assert!(lines[2].starts_with("\"track, \"\"1\"\".flac\","));
        assert!(lines[2].ends_with(",PASS"));

        let json_str = history_json(&history, DeliveryTarget::Streaming);
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
        let arr = parsed.as_array().expect("JSON array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["file"], "newer.flac");
        assert_eq!(arr[0]["compliance"], "OVER TP");
        assert_eq!(arr[1]["file"], "track, \"1\".flac");
        assert_eq!(arr[1]["compliance"], "PASS");
    }

    /// A loaded profile is named by the sidecar, not by whatever the panel's
    /// name box happened to hold before the load.
    #[test]
    fn a_loaded_profile_takes_its_name_from_the_sidecar() {
        let path = PathBuf::from("/profiles/file-stem.json");
        // The sidecar's own `name` wins, trimmed.
        let v = serde_json::json!({ "name": "  Living room  " });
        assert_eq!(profile_display_name(&v, &path), "Living room");
        // Absent, empty or non-string `name` falls back to the file stem.
        for v in [
            serde_json::json!({}),
            serde_json::json!({ "name": null }),
            serde_json::json!({ "name": "   " }),
            serde_json::json!({ "name": 7 }),
        ] {
            assert_eq!(profile_display_name(&v, &path), "file-stem", "{v}");
        }
        // A path with no stem has no name to fall back to, but must not panic.
        assert_eq!(
            profile_display_name(&serde_json::json!({}), std::path::Path::new("/")),
            ""
        );
    }

    /// The tracking enable latch: a dropped socket or an enabled snapshot
    /// clears it; a pending toggle survives the poll otherwise.
    #[test]
    fn the_tracking_latch_is_cleared_by_a_disconnect_or_an_enabled_snapshot() {
        let at = Some(std::time::Instant::now());
        let enabled = ipc::DaemonTracking {
            enabled: true,
            ..ipc::DaemonTracking::default()
        };
        let disabled = ipc::DaemonTracking {
            enabled: false,
            ..ipc::DaemonTracking::default()
        };
        assert_eq!(latch_after_poll(false, None, at), None);
        assert_eq!(latch_after_poll(false, Some(&enabled), at), None);
        assert_eq!(latch_after_poll(true, Some(&enabled), at), None);
        assert_eq!(latch_after_poll(true, Some(&disabled), at), at);
        assert_eq!(latch_after_poll(true, None, at), at);
        assert_eq!(latch_after_poll(true, Some(&disabled), None), None);
    }

    /// A dropped socket must not leave the HUD presenting the last snapshot as
    /// live; the daemon rows go back to the explicit "no live daemon" row.
    #[test]
    fn a_dropped_socket_does_not_present_the_last_snapshot_as_live() {
        let state = ipc::DaemonState {
            blocks: 7,
            ..ipc::DaemonState::default()
        };
        assert_eq!(
            live_daemon_for_hud(true, Some(state.clone())),
            Some(state.clone())
        );
        assert_eq!(live_daemon_for_hud(false, Some(state)), None);
        assert_eq!(live_daemon_for_hud(true, None), None);
        assert_eq!(live_daemon_for_hud(false, None), None);
    }

    /// A pick whose apply path rebuilds the queue must wait for a running
    /// render to end; a settings-only pick is safe at any time.
    #[test]
    fn a_pick_that_rebuilds_the_queue_waits_for_a_running_render() {
        assert!(picked_change_may_replace_the_queue(
            false,
            PickTarget::Queue
        ));
        assert!(picked_change_may_replace_the_queue(
            false,
            PickTarget::OutDir
        ));
        assert!(picked_change_may_replace_the_queue(true, PickTarget::Ir));
        assert!(picked_change_may_replace_the_queue(true, PickTarget::Sofa));
        assert!(!picked_change_may_replace_the_queue(
            true,
            PickTarget::Queue
        ));
        assert!(!picked_change_may_replace_the_queue(
            true,
            PickTarget::OutDir
        ));
    }

    /// A scan that finishes after a render started must not replace the queue
    /// that render reports into; a current scan while idle still applies.
    #[test]
    fn a_scan_landing_after_a_render_started_does_not_replace_the_queue() {
        assert!(a_scan_result_may_replace_the_queue(false, true));
        assert!(!a_scan_result_may_replace_the_queue(false, false));
        assert!(!a_scan_result_may_replace_the_queue(true, true));
        assert!(!a_scan_result_may_replace_the_queue(true, false));
    }

    #[test]
    fn queue_filter_and_search_match_expected_rows() {
        let rows = [
            Row {
                src: PathBuf::from("/music/Atmos_Track_01.mka"),
                dst: PathBuf::from("/out/Atmos_Track_01.flac"),
                phase: Phase::Done,
                note: "100 frames".into(),
                collision: String::new(),
                atmos: AtmosMark::TrueHd,
            },
            Row {
                src: PathBuf::from("/music/Concert_Live.wav"),
                dst: PathBuf::from("/out/Concert_Live.flac"),
                phase: Phase::Failed,
                note: "decode error".into(),
                collision: String::new(),
                atmos: AtmosMark::NotAtmos,
            },
            Row {
                src: PathBuf::from("/music/Pending_Mix.flac"),
                dst: PathBuf::from("/out/Pending_Mix.flac"),
                phase: Phase::Running,
                note: String::new(),
                collision: String::new(),
                atmos: AtmosMark::NotAtmos,
            },
        ];
        assert!(row_matches_filter(&rows[0], QueueFilter::Done, "atmos"));
        assert!(!row_matches_filter(&rows[0], QueueFilter::Failed, "atmos"));
        assert!(row_matches_filter(&rows[1], QueueFilter::Failed, "DECODE"));
        assert!(row_matches_filter(&rows[2], QueueFilter::Queued, ""));
        assert!(!row_matches_filter(&rows[2], QueueFilter::Skipped, ""));
    }

    /// Card state is keyed by queue index and must survive the batch that made
    /// it: a new run reopens the same display, so the hold ticks and the
    /// ballistic state are still there instead of a blank card.
    #[test]
    fn cards_keep_their_display_and_peak_state_across_batches() {
        let cards = Cards::default();
        let first = cards.open(2, MeterOptions::DEFAULT);
        {
            let mut levels = first.levels();
            levels[0].update_linear(1.0, 0.1);
        }
        let held = first.levels()[0].hold_db();
        assert!(held > -1.0, "the test needs a peak to hold, got {held}");
        cards.finish(2);
        cards.begin_batch();
        let again = cards.open(2, MeterOptions::DEFAULT);
        assert!(
            std::sync::Arc::ptr_eq(&first.levels, &again.levels),
            "the card was rebuilt instead of reopened"
        );
        assert!(
            (again.levels()[0].hold_db() - held).abs() < 1e-9,
            "the hold was wiped by the new batch"
        );
    }

    /// Removing a queue row renumbers the cards with the queue, so a surviving
    /// card keeps pointing at its own file instead of at a neighbour.
    #[test]
    fn removing_a_queue_row_renumbers_cards_with_it() {
        let cards = Cards::default();
        let two = cards.open(2, MeterOptions::DEFAULT);
        cards.open(4, MeterOptions::DEFAULT);
        cards.remove_row(1);
        let idxs: Vec<usize> = cards.list().iter().map(|(i, _, _)| *i).collect();
        assert_eq!(idxs, vec![1, 3]);
        assert!(
            std::sync::Arc::ptr_eq(&two.levels, &cards.open(1, MeterOptions::DEFAULT).levels),
            "card 2 did not follow its file down to row 1"
        );
    }

    /// Row 9 (meter API): the three meter selectors reach the card followers
    /// through `PpmFollower::with_options`, and changing them rebuilds the
    /// cards already on screen. `ABRAS_SABOTAGE_METER_PPM_TYPE_IGNORE=1` makes
    /// the core ignore the selected ballistic, so the fall-rate leg goes red.
    #[test]
    fn the_meter_selectors_reach_every_card_follower() {
        let selected = MeterOptions {
            ppm_type: PpmType::I,
            hold: MeterHold::Infinite,
            scale: MeterScale::RACK,
        };
        let cards = Cards::default();
        let before = cards.open(0, MeterOptions::DEFAULT);
        assert!(
            (before.levels()[0].fall_db_per_s() - PpmType::Ii.db_per_s()).abs() < 1e-12,
            "a card opened with the default options must use Type II"
        );

        cards.reconfigure(selected);
        let levels = before.levels();
        for level in levels.iter() {
            assert!(
                (level.fall_db_per_s() - PpmType::I.db_per_s()).abs() < 1e-12,
                "the selected PPM type did not reach the follower"
            );
            assert_eq!(
                level.hold_seconds(),
                None,
                "infinite hold did not reach the follower"
            );
            assert!(
                (level.floor_db() - MeterScale::RACK.min_db).abs() < 1e-12,
                "the selected scale's floor did not reach the follower"
            );
        }
        drop(levels);

        // A card opened after the change takes the same options.
        let after = cards.open(1, selected);
        assert!(
            (after.levels()[0].fall_db_per_s() - PpmType::I.db_per_s()).abs() < 1e-12,
            "a new card ignored the meter selectors"
        );

        // The panel binds its selectors to the settings fields and rebuilds the
        // cards from the resolved value; nothing here is a local-only copy.
        let panel = method_source("meters_panel");
        for needle in [
            "&mut self.settings.meter_ppm_type",
            "&mut self.settings.meter_hold",
            "&mut self.settings.meter_scale",
            "self.cards.reconfigure(requested)",
        ] {
            assert!(panel.contains(needle), "the meters panel lost `{needle}`");
        }
    }

    /// Deleting a sidecar is irreversible, so it takes two clicks on the same
    /// row: the first arms, the second confirms. A stray click on a different
    /// row must re-arm there rather than delete anything.
    #[test]
    fn profile_delete_needs_two_clicks_on_the_same_sidecar() {
        let a = std::path::Path::new("/profiles/a.json");
        let b = std::path::Path::new("/profiles/b.json");
        let mut arm = None;
        assert!(!delete_arm_click(&mut arm, a), "one click deleted");
        assert_eq!(arm.as_deref(), Some(a), "the first click did not arm");
        assert!(!delete_arm_click(&mut arm, b), "a different row deleted");
        assert_eq!(
            arm.as_deref(),
            Some(b),
            "the arm did not move to the new row"
        );
        assert!(
            delete_arm_click(&mut arm, b),
            "the confirming click did not fire"
        );
        assert_eq!(arm, None, "the arm was not cleared after confirming");
    }

    /// A close request from the HUD window always wins over the toggle: the
    /// toolbar switch must not stay on for a window the operator dismissed.
    #[test]
    fn hud_close_request_clears_the_toggle_and_its_latch() {
        let close = AtomicBool::new(true);
        assert!(
            !hud_after_close_request(true, &close),
            "the toggle stayed on"
        );
        assert!(!close.load(Ordering::SeqCst), "the latch was not cleared");
        assert!(
            hud_after_close_request(true, &close),
            "no close request must leave the HUD on"
        );
        assert!(
            !hud_after_close_request(false, &close),
            "a hidden HUD must not be turned on by the latch"
        );
    }

    /// A stopped or finished audition must not take the rack from the last
    /// render: only a session that is producing or holding audio is live.
    #[test]
    fn only_a_running_audition_takes_the_rack_from_a_render() {
        use playback::PlaybackState;
        assert!(live_preview_active(PlaybackState::Playing));
        assert!(live_preview_active(PlaybackState::Paused));
        for state in [
            PlaybackState::Idle,
            PlaybackState::Stopped,
            PlaybackState::Ended,
            PlaybackState::Failed,
        ] {
            assert!(!live_preview_active(state), "{state:?} took the rack");
        }
    }

    /// The Profiles page must be reachable: its section is in the tab bar and
    /// no two sections share a label.
    #[test]
    fn profiles_section_is_in_the_tab_bar() {
        assert!(
            ThreeDSection::ALL.contains(&ThreeDSection::Profiles),
            "the Profiles section is not in the tab bar"
        );
        let mut labels: Vec<&str> = ThreeDSection::ALL.iter().map(|s| s.label()).collect();
        let total = labels.len();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), total, "two sections share a label");
    }

    /// R2-5: `render_cfg` gives the custom room JSON precedence, so a preset
    /// click that leaves `use_room_json` set is silently ignored.
    #[test]
    fn a_room_preset_click_overrides_the_custom_room_json() {
        let mut settings = Settings {
            use_room_json: true,
            room_json: PathBuf::from("/rooms/musikverein.json"),
            ..Settings::default()
        };
        let mut text = settings.room_json.display().to_string();
        let choice = RoomChoice::Shoebox(ShoeboxPreset::ControlRoom);
        select_room(&mut settings, &mut text, choice);

        assert_eq!(settings.room, choice, "the click must set the room choice");
        let cfg = settings.render_cfg();
        assert_eq!(
            cfg.plus.room_preset,
            RoomPreset::ControlRoom,
            "the clicked preset must reach the plus config"
        );
        assert_eq!(
            cfg.room_json, None,
            "the preset click was ignored: the custom room JSON still wins"
        );
        assert!(!settings.use_room_json, "the checkbox must be cleared");
        assert!(text.is_empty(), "the path text must be synced to empty");
    }

    /// R2-5: the quality row is inside `if let Some(p) = room.shoebox()`, but a
    /// custom room JSON renders with `plus.room_quality` too — hiding the row
    /// left JSON users unable to change it.
    #[test]
    fn room_quality_is_visible_for_a_custom_room_json() {
        let mut settings = Settings::default();
        assert_eq!(settings.room, RoomChoice::Anechoic);
        assert!(
            !room_quality_visible(&settings),
            "anechoic with no JSON must hide the quality row"
        );

        settings.use_room_json = true;
        settings.room_json = PathBuf::from("/rooms/room.json");
        assert!(
            room_quality_visible(&settings),
            "a custom room JSON renders with plus.room_quality, so the row must stay visible"
        );

        settings.use_room_json = false;
        settings.room = RoomChoice::Shoebox(ShoeboxPreset::Musikverein);
        assert!(
            room_quality_visible(&settings),
            "a shoebox preset must show the quality row"
        );
        settings.room = RoomChoice::Anechoic;
        assert!(
            !room_quality_visible(&settings),
            "anechoic must hide the quality row"
        );
    }

    /// The panel wiring itself: the click must route through `select_room`
    /// (which clears the JSON override) and the quality row through the shared
    /// predicate, not the old shoebox-only branch.
    #[test]
    fn the_room_panel_routes_clicks_through_the_precedence_helper() {
        let panel = method_source("room_controls");
        assert!(
            panel.contains("select_room(&mut self.settings, &mut self.room_json_text, choice)"),
            "the room buttons no longer route through select_room"
        );
        assert!(
            !panel.contains("selectable_value(&mut self.settings.room"),
            "the room buttons bind settings.room directly, leaving use_room_json set"
        );
        assert!(
            panel.contains("if room_quality_visible(&self.settings)"),
            "the quality row is not gated on the shared visibility predicate"
        );
    }

    /// R2-6: a profile, config or Easy apply replaces the settings paths
    /// wholesale. The Engine page edits raw text buffers, so unless they are
    /// re-synced they keep showing the previous session's paths.
    #[test]
    fn replacing_the_settings_paths_resyncs_every_buffer() {
        let mut settings = Settings {
            out_dir: PathBuf::from("/out"),
            ir_file: PathBuf::from("/ir/studio.wav"),
            room_json: PathBuf::from("/profiles/room.json"),
            head_mesh: PathBuf::from("/profiles/head.ply"),
            ..Settings::default()
        };
        let (mut out, mut ir) = (String::from("/stale"), String::from("/stale"));
        let (mut room, mut head) = (String::from("/stale"), String::from("/stale"));

        sync_asset_texts(&settings, &mut out, &mut ir, &mut room, &mut head);
        assert_eq!(out, "/out", "the output-folder buffer is stale");
        assert_eq!(ir, "/ir/studio.wav", "the IR buffer is stale");
        assert_eq!(room, "/profiles/room.json", "the room JSON buffer is stale");
        assert_eq!(head, "/profiles/head.ply", "the head mesh buffer is stale");

        // Easy mode clears room/head and installs the baked SOFA; the two
        // buffers must clear with the settings.
        settings.room_json = PathBuf::new();
        settings.head_mesh = PathBuf::new();
        sync_asset_texts(&settings, &mut out, &mut ir, &mut room, &mut head);
        assert!(room.is_empty(), "a cleared room JSON left its old text");
        assert!(head.is_empty(), "a cleared head mesh left its old text");
        assert_eq!(out, "/out", "unrelated buffers must keep their value");
    }

    /// Every wholesale `settings` replacement must route through the sync
    /// helper; a new call site that forgets it reintroduces R2-6.
    #[test]
    fn every_settings_replacement_resyncs_the_path_buffers() {
        for name in [
            "load_profile",
            "load_config_file",
            "tab_advanced",
            "windows",
        ] {
            assert!(
                method_source(name).contains("sync_asset_texts("),
                "`{name}` replaces settings without syncing the editable path buffers"
            );
        }
        assert!(
            method_source("windows").contains("if self.easy_ui.take_settings_applied() {"),
            "the Easy-mode apply result no longer triggers the path sync"
        );
    }

    /// The VBE panel is part of the Mastering tab, every `VbeCfg` field is
    /// bound to the live settings the render consumes, the panel shows the
    /// off/on provenance line, and the stage strip keeps its own VBE entry.
    #[test]
    fn vbe_panel_is_wired_to_every_field_and_states_off_and_on() {
        let panel = method_source("tab_mastering");
        assert!(
            panel.contains("&mut st.vbe.enable"),
            "the VBE enable checkbox is gone from the Mastering tab"
        );
        for field in [
            "cutoff_hz",
            "amount",
            "original_bass",
            "drive_db",
            "decay_db_oct",
            "harmonics",
            "band_lo_oct",
            "band_hi_oct",
            "env_ms",
            "comp_threshold_db",
            "comp_ratio",
            "comp_knee_db",
            "comp_attack_ms",
            "comp_release_ms",
            "limit_db",
            "output_db",
        ] {
            assert!(
                panel.contains(&format!("st.vbe.{field}")),
                "VBE knob `{field}` is no longer wired to the render settings"
            );
        }
        assert!(
            panel.contains("crate::settings::vbe_status(&st.vbe)"),
            "the panel lost its off/on provenance line"
        );
        assert!(
            method_source("plugin_chain").contains("(\"VBE\", s.vbe.enable)"),
            "the stage strip lost its VBE entry"
        );
    }
}
