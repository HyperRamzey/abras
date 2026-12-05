//! One file, end to end: probe → decode child → f64 → render → encode child.
//!
//! The two ffmpeg children are independent processes and we are the pipe between
//! them, which is what makes the whole thing stream: peak memory is one block, so
//! a 3-hour object-audio concert costs the same as a 3-second clip. The renderer is
//! driven on one thread per file, so its recursive filter state is a straight-line
//! sequence — no chunk stitching, no crossfade, nothing that could drift phase
//! (see [`crate::plus`]).
//!
//! Optional stages (resample, IR convolution, dither, bit-depth) are ffmpeg
//! filters rather than Rust code, so each one is visible in the emitted command
//! line and independently checkable with `--dry-run`.

use crate::bem::{FmmBemSolver, TriangleMesh};
use crate::child::Proc;
use crate::dsp::{MASK_7_1, MASK_7_1_4, MASK_9_1_6, MASK_STEREO, SLOTS};
use crate::enhance::EnhanceProcessor;
use crate::error::{Error, Result};
use crate::fft::{Complex, FftPlan};
use crate::hoa::{HOA_CH, HoaBedDecoder, MagLsDecoder};
use crate::limiter::{Limiter, Report as LimiterReport};
use crate::loudness::{LoudnessMeter, LoudnessReport};
use crate::mask::{Slot, Speaker, format_order, mask_of, mask_of_speakers, resolve_layout};
use crate::pcm::{PcmQuantizer, Sha256};
use crate::plus::{MeasuredHead, Renderer};
use crate::probe::{AudioInfo, Caps, Tools, probe_audio};
use crate::retinex::RetinexProcessor;
use crate::room::RoomPreset;
use crate::stages::{
    AmbisonicRouting, InputStage, RenderCfg, effective_input_rate, input_args, input_stage,
    loss_chain, output_args,
};
use crate::tp::{Ratio, TruePeak, db_from_peak};
use crate::transducer::{TransducerAssessment, TransducerMonitor};
use crate::unmask::UnmaskEq;
use crate::upmix::{HoaBinauralRenderer, HoaUpmixCfg, UpmixLayout, UpmixMode, Upmixer};
use crate::vbe::VbeStereo;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// Progress callback, called from the worker thread: must be cheap and must not
/// block (the GUI bumps a counter).
pub trait Sink: Send + Sync {
    fn update(&self, frames: u64, bytes_out: u64);
}

/// A tap on the rendered blocks, used by live monitoring.
///
/// It sees exactly what the encoder would: the same filters, the same downmixer
/// state, the same block sequence. A tap that blocks slows the pump down, which
/// is how playing a file to a device stays in step with the device instead of
/// running ahead into an ever-growing buffer.
pub trait SampleTap: Send + Sync {
    /// One processed block. `planar` is indexed by [`crate::dsp::SLOTS`] and
    /// carries the *input* side, `l`/`r` the stereo output — together the ten
    /// levels the VST insert reported.
    fn tap(&self, planar: &[Option<&[f64]>; SLOTS], l: &[f64], r: &[f64], n: usize);

    /// Called once per file before its first block, with the rate the render will
    /// actually run at. A meter needs it because its release is
    /// `exp(-n / (0.30 * sample_rate))`: quote the wrong rate and a 44.1 kHz file
    /// falls 8 % slower than the plugin it is supposed to resemble.
    fn will_render(&self, _sample_rate: u32) {}

    /// Called once per file after the interleaved order is resolved and before
    /// the first block, so a display tap knows which slots this render actually
    /// carries (heights included). Display only: an implementation must not
    /// change a sample or the render's behaviour.
    fn will_render_order(&self, _order: &[Speaker]) {}

    /// The limiter's readings for the block just processed, per channel: linear
    /// true peak before and after the limiter, and positive gain reduction in dB.
    /// Called from the render thread before [`SampleTap::tap`] for the same block,
    /// and only when the render runs a limiter. Default: ignore.
    fn limiter_block(&self, _pre_tp_lin: &[f32], _gr_db: &[f32], _post_tp_lin: &[f32]) {}
}

pub struct RenderOpts<'a> {
    pub tools: &'a Tools,
    pub caps: &'a Caps,
    /// Cooperative cancellation, shared with every stage of the render.
    ///
    /// Owned (`Arc`, not `&`) because the decode and encode stages run on their
    /// own threads and each has to poll it independently of the others.
    pub cancel: Option<Arc<AtomicBool>>,
    pub progress: Option<Arc<dyn Sink>>,
    pub tap: Option<Arc<dyn SampleTap>>,
    /// Fixed listener pose for the binaural HOA path (`--upmix-layout hoa7`),
    /// in OpenTrack units (degrees). The renderer folds it into the MagLS
    /// decode weights once, before the first hop; `None` is the identity pose.
    /// A live host that receives tracking updates calls
    /// [`HoaBinauralRenderer::set_pose`] once per accepted packet — the same
    /// one-fold-per-update rule, with the file path having exactly one update.
    pub pose: Option<crate::tracking::Pose>,
}

impl<'a> RenderOpts<'a> {
    pub fn new(tools: &'a Tools, caps: &'a Caps) -> Self {
        Self {
            tools,
            caps,
            cancel: None,
            progress: None,
            tap: None,
            pose: None,
        }
    }
}

/// Wall-clock seconds spent in each stage of one render, measured on the render thread.
///
/// The buckets are disjoint: each interval is charged to exactly one bucket, and only
/// work on the render's own thread is counted. Decode and encode run on their own
/// threads, so their share is charged where the render thread waits on them: `decode`
/// is the time blocked receiving a decoded block (input probe and ffmpeg child start-up
/// included), `write` the time blocked handing a block to the encoder thread plus the
/// final join that waits for the encoder child to finish the file. These are therefore
/// **critical-path wall seconds**, not thread CPU time.
///
/// For one file the sum is at most that file's wall time. A batch summary sums this
/// per-file wall time across the rendered files, so with `-j N` (N files in flight) the
/// stage sums can exceed the batch's own wall-clock `seconds` field.
///
/// Room and BEM/HRTF are the one approximate split: the Plus renderer builds its room
/// IRs and its head HRTF kernels in one cached synthesis call
/// (`Renderer::new_with_assets_and_measured`). When a room is selected that call is
/// charged to `room` (it includes the bundled head synthesis); otherwise it is charged
/// to `bem`. Head assets loaded outside that call (`--sofa`, `--head-mesh`, HOA/BEM
/// decoder construction) are always charged to `bem`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StageSeconds {
    /// Input probe plus time blocked waiting for decoded blocks (the ffmpeg input child,
    /// or the `--input-ambisonic` bus reader).
    #[serde(default)]
    pub decode: f64,
    /// Room geometry resolution and room IR synthesis through the renderer's cached
    /// kernel bank.
    #[serde(default)]
    pub room: f64,
    /// `--sofa` load, `--head-mesh` parse, FMM-BEM/MagLS decoder construction, and the
    /// renderer's kernel-bank synthesis when no room is selected.
    #[serde(default)]
    pub bem: f64,
    /// Speaker/HOA/bed render and convolution inside the DSP loop, plus its flush tails.
    #[serde(default)]
    pub render: f64,
    /// Mastering chain and true-peak limiter: enhance, unmask, VBE, Retinex, peak and
    /// limiter processing, including their constructors.
    #[serde(default)]
    pub master: f64,
    /// Encoder: time blocked handing blocks to the encoder thread, the dither/interleave
    /// that feeds it, the final join, and the staged-file rename.
    #[serde(default)]
    pub write: f64,
}

impl StageSeconds {
    /// Add another file's stage seconds into this accumulator (batch summaries).
    pub fn accumulate(&mut self, other: &StageSeconds) {
        self.decode += other.decode;
        self.room += other.room;
        self.bem += other.bem;
        self.render += other.render;
        self.master += other.master;
        self.write += other.write;
    }

    /// Sum of the six stage buckets. For one file this is at most its wall time; see
    /// the type documentation for why a multi-worker batch can exceed `seconds`.
    pub fn total(&self) -> f64 {
        self.decode + self.room + self.bem + self.render + self.master + self.write
    }
}

/// `ABRAS_SABOTAGE_STAGE_TIMER_ZERO` zeroes stage buckets so the report's nonzero-stage
/// test can be shown red. Only an explicit `1`/`true` (all buckets) or a comma-separated
/// list of `decode|room|bem|render|master|write|all` enables a bucket.
///
/// Form C (policy §1.3): the stage-timing contract is exercised through the `abras`
/// binary from `crates/abras-cli/tests`, which links this crate without `cfg(test)`, so
/// that run must build the CLI with `--features test-support` (it forwards the feature
/// to this crate). The shipped twin is a no-op. One `getenv` per file, never on the
/// per-block path.
#[cfg(any(test, feature = "test-support"))]
fn zero_stage_timers(stages: &mut StageSeconds) {
    let Ok(value) = std::env::var("ABRAS_SABOTAGE_STAGE_TIMER_ZERO") else {
        return;
    };
    let value = value.trim();
    if value.is_empty() {
        return;
    }
    if value == "1" || value == "true" {
        *stages = StageSeconds::default();
        return;
    }
    for name in value.split(',') {
        match name.trim() {
            "decode" => stages.decode = 0.0,
            "room" => stages.room = 0.0,
            "bem" => stages.bem = 0.0,
            "render" => stages.render = 0.0,
            "master" => stages.master = 0.0,
            "write" => stages.write = 0.0,
            "all" => *stages = StageSeconds::default(),
            // Anything else is not a bucket: a gate exporting the flag as `0` or an
            // unknown name must not perturb a render.
            _ => {}
        }
    }
}

/// Release twin: a gate build never zeroes a stage bucket.
#[cfg(not(any(test, feature = "test-support")))]
fn zero_stage_timers(stages: &mut StageSeconds) {
    let _ = stages;
}

/// What happened to one file, for the report, the log and the GUI.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub source: PathBuf,
    pub output: PathBuf,
    pub source_info: AudioInfo,
    /// Legacy 12-position projection of the order (bed channels only).
    pub order: Vec<Slot>,
    /// Full speaker order actually rendered, heights included (up to 22
    /// positions: the 18 WFX names plus the four BS.2051 slots).
    #[serde(default)]
    pub order_speakers: Vec<Speaker>,
    pub mask: u32,
    #[serde(default)]
    pub renderer: String,
    pub input_stage: String,
    pub ir: Option<String>,
    pub working_rate: u32,
    pub output_rate: u32,
    pub frames: u64,
    pub seconds: f64,
    /// Where this file's render-thread wall time went, in disjoint buckets.
    ///
    /// See [`StageSeconds`]: the buckets are critical-path wall seconds, so their sum is
    /// at most the file's wall time and can be less (post-render verification, hashing
    /// and report assembly run outside every bucket).
    #[serde(default)]
    pub stage_seconds: StageSeconds,
    pub wall_ms: u128,
    pub realtime_factor: f64,
    pub pipe_bytes_in: u64,
    pub output_bytes: u64,
    pub encoder: String,
    pub sha256: Option<String>,
    /// SHA-256 of the finished file, which is the number `sha256sum` prints.
    ///
    /// Both hashes are reported because they answer different questions, and confusing
    /// them has a cost: `sha256` covers the samples handed to the encoder, so two runs
    /// compare equal even when the container differs (a WAV and a FLAC of one render
    /// share it), while `file_sha256` covers the bytes on disk and is what an evidence
    /// log or a dedupe pass needs. Only the second is reproducible with an external tool.
    pub file_sha256: Option<String>,
    /// What the finished file contains, measured by decoding it back.
    ///
    /// The numbers above are taken from the stream the pipeline handed the encoder, which is
    /// the file whenever nothing stands between them — but a resampler can run *after* the
    /// limiter, and an encoder can clamp, and dither can move a crest. A ceiling claim about
    /// a stream is not a ceiling claim about a file, so both sets are printed and a note
    /// appears when they disagree.
    pub delivered: Option<Delivered>,
    /// Why the delivered file and the metered stream disagree, when they do.
    pub delivered_note: Option<String>,
    pub warnings: Vec<String>,
    pub input_cmd: Vec<String>,
    pub encode_cmd: Vec<String>,
    pub chain: Vec<String>,
    /// True peak of the samples handed to the encoder, dBTP. This is the file's true
    /// peak, not an estimate taken before the last gain stage.
    pub true_peak_dbtp: f64,
    /// The same measurement per channel, in output channel order.
    pub per_channel_true_peak_dbtp: Vec<f64>,
    /// Which detector produced the two numbers above, because a dBTP without its ratio
    /// is not a comparable number.
    pub true_peak_ratio: Ratio,
    /// Per-channel DC offset of the samples handed to the encoder, in full-scale units
    /// (`1.0` is 0 dBFS), not dB: an offset carries a sign and is compared against a
    /// quantisation step, both of which are linear.
    ///
    /// Measured always. What this is here to catch is DC that came in from outside
    /// and left through the matrix at up to +5.179 on the left.
    pub dc_offset: Vec<f64>,
    /// Output gain staging applied to every sample, in dB. 0.0 means the render added no
    /// level change of its own.
    #[serde(default)]
    pub output_gain_db: f64,
    /// What the limiter did, when it was asked to do anything.
    pub limiter: Option<LimiterReport>,
    /// Sample peak per channel of the delivered output, dBFS. Distinguished from the
    /// true peak on purpose: a file can sit at -1 dBFS in samples and +0.8 dBTP between
    /// them, and only one of those two numbers is what a sample-rate converter clips on.
    pub sample_peak_dbfs: Vec<f64>,
    /// RMS per channel of the delivered output, dBFS: `sqrt(mean(x^2))` over the whole
    /// file, which is the mean-square figure the source meter showed next to its peak.
    /// Silence reports `f64::NEG_INFINITY`, not a lie.
    pub rms_dbfs: Vec<f64>,
    /// ITU-R BS.1770-5 / EBU R128 integrated loudness, momentary/short-term max,
    /// EBU Tech 3342 LRA, AES TD1008 PLR, and EBU Tech 3205-E stereo phase correlation.
    #[serde(default)]
    pub loudness: Option<LoudnessReport>,
    /// Optional Klippel + King–Agerkvist electro-mechanical-thermal transducer assessment.
    #[serde(default)]
    pub transducer: Option<TransducerAssessment>,
}

impl Report {
    pub fn one_line(&self) -> String {
        let mut s = format!(
            "{} -> {}  [{}] {} frames  {:.1}s  {:.1}x realtime  {}",
            self.source
                .file_name()
                .unwrap_or_default()
                .to_string_lossy(),
            self.output
                .file_name()
                .unwrap_or_default()
                .to_string_lossy(),
            format_order(&self.order),
            self.frames,
            self.seconds,
            self.realtime_factor,
            crate::util::human_bytes(self.output_bytes)
        );
        // The true peak belongs on the headline line: it is the only number there that
        // describes the audio rather than the job, and it is quoted with its ratio
        // because a x2 reading and a x32 reading of one file differ by a third of a dB —
        // more than most delivery specs are graded on.
        s.push_str(&format!(
            "  tp {:+.2} dBTP @{}",
            self.true_peak_dbtp,
            self.true_peak_ratio.label()
        ));
        if let Some(short) = self.loudness.as_ref().and_then(LoudnessReport::short_line) {
            s.push_str("  ");
            s.push_str(&short);
        }
        if let Some(l) = &self.limiter {
            if l.within_ceiling() {
                s.push_str(&format!(
                    "  limited to {:+.2} dBTP (peak reduction {:.2} dB)",
                    l.ceiling_db, l.max_gain_reduction_db
                ));
            } else {
                s.push_str(&format!(
                    "  limiter ceiling {:+.2} dBTP NOT held (post {:+.2} dBTP)",
                    l.ceiling_db, l.post_dbtp
                ));
            }
        }
        // The file's own number, on the line people actually scan and paste into issue
        // threads — but only when it differs from the metered stream by more than the
        // tolerance. Printing it on every render would say "the same" a thousand times and
        // train the eye past the one time it says "different".
        if self.delivered_note.is_some()
            && let Some(d) = &self.delivered
        {
            s.push_str(&format!("  file {:+.2} dBTP", d.true_peak_dbtp));
        }
        // Same argument as the file's dBTP above: a number on every line is a number no
        // one reads. DC is measured on every render and printed in the full report on
        // every render; it joins the headline only when it is large enough to be the
        // finding rather than the noise floor.
        if let Some(n) = Self::dc_notice(&self.dc_offset) {
            s.push_str("  ");
            s.push_str(&n);
        }
        s
    }

    /// A DC offset big enough to belong on a line a person scans.
    ///
    /// 0.001 of full scale is about -60 dBFS: still far too small to eat a decibel of
    /// headroom, but far above the rounding-level offset a numerically clean render
    /// leaves behind, and the point where a recording has a real offset rather than a
    /// rounding one. `810.mka`, at
    /// 1.9e-4, is under it and stays off the headline: that offset is real, measured, and
    /// immaterial, and it is in the full report either way.
    pub const DC_NOTICE_FS: f64 = 1e-3;

    /// The per-channel DC figures, formatted, when some channel is over
    /// [`Self::DC_NOTICE_FS`] — and nothing when they are all under it.
    ///
    /// Every channel is printed once one of them crosses, because "the left is off by
    /// 0.02 and the right is not" is the finding, and printing only the offender hides the
    /// half of it that is fine.
    #[must_use]
    pub fn dc_notice(dc: &[f64]) -> Option<String> {
        if !dc.iter().any(|d| d.abs() >= Self::DC_NOTICE_FS) {
            return None;
        }
        let v: Vec<String> = dc.iter().map(|d| format!("{d:+.2e}")).collect();
        Some(format!("dc {}", v.join(" ")))
    }

    /// The whole true-peak story for one file, as text, for the log and for the GUI's
    /// meter history.
    ///
    /// This exists because the numbers are worthless after a render unless they stay
    /// next to the file they describe: what the ceiling was asked to be, what the
    /// detector could actually see, what the limiter really did, and what came out.
    /// Every figure here is a measurement of the delivered stream.
    #[must_use]
    pub fn peak_line(&self) -> String {
        let chans = self
            .per_channel_true_peak_dbtp
            .iter()
            .map(|v| format!("{v:+.2}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut s = format!(
            "true peak {:+.2} dBTP @{}  per channel: {}",
            self.true_peak_dbtp,
            self.true_peak_ratio.label(),
            chans
        );
        // Printed whether or not a blocker is in use: the number is the reason to ask for
        // the blocker, and an offset that is never shown is an offset that is never found.
        let join = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:+.2e}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        s.push_str(&format!("  dc: {}", join(&self.dc_offset)));
        if self.output_gain_db != 0.0 {
            // Undoing a constant gain is exact, so the reading from before the trim is not
            // a second measurement — it is this one with the trim taken back off.
            let after = self.limiter.map_or(self.true_peak_dbtp, |l| l.pre_dbtp);
            s.push_str(&format!(
                "  | gain staging {:+.2} dB, so {:+.2} dBTP before it",
                self.output_gain_db,
                after - self.output_gain_db
            ));
        }
        if let Some(l) = &self.limiter {
            s.push_str(&format!(
                "\nlimiter: ceiling {:+.2} dBTP @{}; aims {:.2} dB low ({:.2} dB meter + {:.2} dB gain slew)",
                l.ceiling_db,
                l.ratio.label(),
                l.guard_db,
                l.ratio.worst_underread_db(),
                l.guard_db - l.ratio.worst_underread_db()
            ));
            s.push_str(&format!(
                "; lookahead {:.2} ms asked, {:.2} ms used; latency {} samples ({:.3} ms), gain ramp {} frames",
                l.requested_lookahead_ms,
                l.effective_lookahead_ms,
                l.latency_samples,
                l.latency_ms,
                l.ramp_frames
            ));
            s.push_str(&format!(
                "; pre {:+.2} dBTP -> post {:+.2} dBTP ({} the ceiling); peak reduction {:.2} dB over {} engaged frames",
                l.pre_dbtp,
                l.post_dbtp,
                if l.within_ceiling() {
                    "measured within"
                } else {
                    "OVER"
                },
                l.max_gain_reduction_db,
                l.engaged_frames
            ));
            // `within_ceiling` is the limiter's own detector grading itself, and even a
            // true reading says nothing about content above the meter's band edge. The
            // report already carries that allowance; print it rather than let "measured
            // within the ceiling" imply the whole file is bounded by the number.
            if l.band_caveat_db != 0.0 && !sabotage_peak_line_band_caveat() {
                s.push_str(&format!(
                    "; band caveat +{:.2} dB allowed above 0.45 fs for full-band content",
                    l.band_caveat_db
                ));
            }
        }
        // The number that describes the file, printed next to the one that describes the
        // stream, so a reader never has to know which of the two a clause was measured on.
        if let Some(d) = &self.delivered {
            let mut peak = f64::NEG_INFINITY;
            for &p in &d.sample_peak_dbfs {
                peak = peak.max(p);
            }
            let mut level = f64::NEG_INFINITY;
            for &v in &d.rms_dbfs {
                level = level.max(v);
            }
            s.push_str(&format!(
                "\nfile on disk, decoded back: true peak {:+.2} dBTP, sample peak {:+.2} dBFS, \
                 level {:+.2} dBFS",
                d.true_peak_dbtp, peak, level
            ));
            // The file reading is compared with the ceiling by whoever reads this line, so
            // the ceiling's own allowance for full-band content belongs on the same line.
            if let Some(l) = &self.limiter
                && l.band_caveat_db != 0.0
                && !sabotage_peak_line_band_caveat()
            {
                s.push_str(&format!(
                    "  (band caveat +{:.2} dB allowed above 0.45 fs)",
                    l.band_caveat_db
                ));
            }
        }
        if let Some(l) = &self.loudness {
            s.push('\n');
            s.push_str(&l.detail_line());
        }
        if let Some(t) = &self.transducer {
            s.push('\n');
            s.push_str(&t.detail_line());
        }
        if let Some(n) = &self.delivered_note {
            s.push_str(&format!("\nWARNING: {n}"));
        }
        s
    }
}

/// Decide the interleaved channel order for a stream.
///
/// Priority: an explicit user order (the only way to handle a container that lies
/// about its layout), then the layout name ffprobe reported, then the conventions
/// containers actually follow. If none of those work we refuse instead of guessing
/// — guessing is how a surround channel ends up in the front slot and the rear
/// information in the wrong ear.
pub fn resolve_order(cfg: &RenderCfg, info: &AudioInfo) -> Result<Vec<Speaker>> {
    let order: Vec<Speaker> = if let Some(v2) = &cfg.order_v2 {
        // Versioned 22-position path: the only form that can name heights and
        // the BS.2051 extension slots.
        if !v2.is_supported() {
            return Err(Error::msg(format!(
                "unsupported channel-order version {} (this build understands version {})",
                v2.version,
                crate::stages::OrderV2::VERSION
            )));
        }
        if v2.channels.len() != info.channels {
            return Err(Error::OrderMismatch {
                channels: info.channels,
                given: v2.channels.len(),
            });
        }
        if v2.mask().count_ones() as usize != v2.channels.len() {
            return Err(Error::msg("channel order contains a duplicate channel"));
        }
        v2.channels.clone()
    } else if let Some(o) = &cfg.order {
        // Legacy 12-slot override, unchanged: the same slots, the same checks.
        if o.len() != info.channels {
            return Err(Error::OrderMismatch {
                channels: info.channels,
                given: o.len(),
            });
        }
        if mask_of(o).count_ones() as usize != o.len() {
            return Err(Error::msg("channel order contains a duplicate channel"));
        }
        o.iter().map(|s| s.speaker()).collect()
    } else if let Some(layout) = resolve_layout(info.layout.as_deref(), info.channels) {
        // `Layout` carries the full WFX speaker set, so a 7.1.4 tag resolves to
        // its twelve real channels instead of being refused for having heights.
        layout.channels
    } else {
        return Err(Error::MaskUnknown {
            layout: info.layout.clone(),
            channels: info.channels,
        });
    };
    let mask = mask_of_speakers(&order);
    // One geometry cannot place both vocabularies: the WFX table puts `FLC/FRC`
    // at +/-15 and `TFC/TBC` at 0/180 while BS.2051 puts `FWL/FWR` at
    // +/-63.43494882292201 and `TSL/TSR` at +/-90/45. Refuse rather than pick
    // one table and silently misplace the other pair.
    let mixed: [(Speaker, Speaker); 4] = [
        (Speaker::Flc, Speaker::Fwl),
        (Speaker::Frc, Speaker::Fwr),
        (Speaker::Tfc, Speaker::Tsl),
        (Speaker::Tbc, Speaker::Tsr),
    ];
    for (wfx, bs2051) in mixed {
        if order.contains(&wfx) && order.contains(&bs2051) {
            return Err(Error::msg(format!(
                "channel order mixes the WFX and BS.2051 vocabularies: {} and {} are \
                 different positions; use one geometry per render",
                wfx.name(),
                bs2051.name()
            )));
        }
    }
    // `ABRAS_SABOTAGE_FRONT_PAIR` disables this refusal so the mono-source test
    // below can be shown red: without the guard a mono stream reaches the matrix.
    if !sabotage_front_pair()
        && mask & (crate::dsp::CH_FL | crate::dsp::CH_FR) != (crate::dsp::CH_FL | crate::dsp::CH_FR)
    {
        return Err(Error::NoFrontPair(mask));
    }
    Ok(order)
}

/// Streaming decoder for the pre-HRTF order-7 ACN/N3D bus (`--input-ambisonic`).
///
/// The bus already carries the 64 ACN/N3D channels, so there is nothing to encode and
/// nothing to pan: each hop analyses the 64 channels on the same STFT grid the
/// `--upmix-layout hoa7` engine uses (`n_fft = 2048 * sr_scale`, hop `n_fft/4`,
/// [`crate::stn::sqrt_hann_cola_window`]), sums every channel's spectrum into one HOA
/// bin vector, and decodes it with the [`MagLsDecoder`] [`hoa_binaural_decoder`] built
/// from the selected head. No gain, normalization, upmix or speaker renderer exists in
/// between: the samples enter as `f32 -> f64` exact widening and the decoder is the
/// first thing that touches them.
///
/// Framing matches [`ObjectHoaRenderer`] and [`HoaBinauralRenderer`]: the output is
/// `fed + (n_fft - hop)` samples plus the decoder's baked bulk delay (the zero-fed
/// tail hops are the OLA flush), emitted hop by hop, so a file render never holds
/// more than one hop of state.
struct HoaBusDecoder {
    n_fft: usize,
    hop: usize,
    nb: usize,
    win: Vec<f64>,
    plan: FftPlan,
    /// Identity-pose decoder; every pose fold starts from these weights.
    decoder: MagLsDecoder,
    /// Pose-folded left-ear weights `[bin][acn]`.
    dec_l: Vec<[Complex; HOA_CH]>,
    /// Pose-folded right-ear weights `[bin][acn]`.
    dec_r: Vec<[Complex; HOA_CH]>,
    /// One `n_fft` ring per ACN channel; the bus is already in SH order.
    rings: Vec<Vec<f64>>,
    /// Summed order-7 HOA spectrum, `[bin][acn]`, cleared each hop.
    hoa: Vec<[Complex; HOA_CH]>,
    fft_scratch: Vec<Complex>,
    frame_buf: Vec<f64>,
    spec: Vec<Complex>,
    dec_spec_l: Vec<Complex>,
    dec_spec_r: Vec<Complex>,
    out_frame: Vec<f64>,
    ola_l: Vec<f64>,
    ola_r: Vec<f64>,
    fill: usize,
    fed: usize,
    emitted: usize,
}

impl HoaBusDecoder {
    /// Build the decoder at `sample_rate`.
    ///
    /// `decoder` must be built on [`HoaBinauralRenderer::bin_frequencies`] at the same
    /// rate; `pose` is folded into the ear weights once, exactly as
    /// [`HoaBinauralRenderer::set_pose`] folds it for the stereo HOA path.
    fn new(sample_rate: u32, decoder: MagLsDecoder, pose: Option<crate::tracking::Pose>) -> Self {
        let n_fft = HoaBinauralRenderer::n_fft(sample_rate);
        let hop = HoaBinauralRenderer::hop(sample_rate);
        let nb = n_fft / 2 + 1;
        assert_eq!(
            decoder.dec_l.len(),
            nb,
            "MagLS decoder has {} bins but the bus decoder needs {nb}; build it on \
             HoaBinauralRenderer::bin_frequencies(sample_rate)",
            decoder.dec_l.len()
        );
        let mut me = Self {
            n_fft,
            hop,
            nb,
            win: crate::stn::sqrt_hann_cola_window(n_fft),
            plan: FftPlan::new(n_fft),
            dec_l: decoder.dec_l.clone(),
            dec_r: decoder.dec_r.clone(),
            decoder,
            rings: vec![vec![0.0; n_fft]; HOA_CH],
            hoa: vec![[Complex::ZERO; HOA_CH]; nb],
            fft_scratch: vec![Complex::ZERO; n_fft],
            frame_buf: vec![0.0; n_fft],
            spec: vec![Complex::ZERO; nb],
            dec_spec_l: vec![Complex::ZERO; nb],
            dec_spec_r: vec![Complex::ZERO; nb],
            out_frame: vec![0.0; n_fft],
            ola_l: vec![0.0; n_fft],
            ola_r: vec![0.0; n_fft],
            fill: 0,
            fed: 0,
            emitted: 0,
        };
        if let Some(p) = pose {
            let rot = crate::hoa::HoARotation::from_yaw_pitch_roll(
                p.yaw_deg.to_radians(),
                p.pitch_deg.to_radians(),
                p.roll_deg.to_radians(),
            );
            me.fold_pose(&rot);
        }
        me
    }

    /// Identical to `HoaBinauralWeights::fold` (upmix.rs): decoding a rotated field
    /// `R c` is `sum_i dec[i] * (R c)[i] == sum_j (sum_i R[i][j] dec[i]) * c[j]`, and
    /// `R` is block-diagonal per SH order, so the refold costs `sum_l (2l+1)^2 = 204`
    /// real-times-complex MACs per bin per ear.
    fn fold_pose(&mut self, rot: &crate::hoa::HoARotation) {
        let m = rot.matrix();
        for k in 0..self.dec_l.len() {
            let base_l = self.decoder.dec_l[k];
            let base_r = self.decoder.dec_r[k];
            for n in 0..=crate::hoa::HOA_ORDER {
                let base = n * n;
                let dim = 2 * n + 1;
                for j in base..base + dim {
                    let mut l = Complex::ZERO;
                    let mut r = Complex::ZERO;
                    for i in base..base + dim {
                        let w = m[i][j];
                        l = l.add(base_l[i].scale(w));
                        r = r.add(base_r[i].scale(w));
                    }
                    self.dec_l[k][j] = l;
                    self.dec_r[k][j] = r;
                }
            }
        }
    }

    /// Total algorithmic latency in samples: the STFT OLA (`n_fft - hop`) plus
    /// the MagLS decoder's baked bulk delay; the rendered output is
    /// `fed_samples + latency_samples`.
    fn latency_samples(&self) -> usize {
        self.n_fft - self.hop + self.decoder.latency_samples()
    }

    /// Decode one block of interleaved 64-channel bus frames, appending binaural hop
    /// blocks to `out_l`/`out_r`. `inter.len()` must be `frames * HOA_CH`.
    fn process(
        &mut self,
        inter: &[f64],
        frames: usize,
        out_l: &mut Vec<f64>,
        out_r: &mut Vec<f64>,
    ) {
        assert_eq!(inter.len(), frames * HOA_CH);
        self.fed += frames;
        let write_start = self.n_fft - self.hop;
        let mut idx = 0;
        while idx < frames {
            let take = (self.hop - self.fill).min(frames - idx);
            let dst = write_start + self.fill;
            for c in 0..HOA_CH {
                for t in 0..take {
                    self.rings[c][dst + t] = inter[(idx + t) * HOA_CH + c];
                }
            }
            self.fill += take;
            idx += take;
            if self.fill == self.hop {
                self.process_hop(out_l, out_r);
                for ring in &mut self.rings {
                    ring.copy_within(self.hop.., 0);
                    ring[self.n_fft - self.hop..].fill(0.0);
                }
                self.fill = 0;
            }
        }
    }

    /// Flush the buffered STFT tail so the output is `fed + latency`, analysing the
    /// zero-fed hops and trimming the overshoot.
    fn flush(&mut self, out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        let target = self.fed + self.latency_samples();
        if self.emitted >= target {
            return;
        }
        let saved_fed = self.fed;
        let need = self.latency_samples() + self.hop;
        let write_start = self.n_fft - self.hop;
        let mut idx = 0;
        while idx < need {
            let take = (self.hop - self.fill).min(need - idx);
            let dst = write_start + self.fill;
            for ring in &mut self.rings {
                ring[dst..dst + take].fill(0.0);
            }
            self.fill += take;
            idx += take;
            if self.fill == self.hop {
                self.process_hop(out_l, out_r);
                for ring in &mut self.rings {
                    ring.copy_within(self.hop.., 0);
                    ring[self.n_fft - self.hop..].fill(0.0);
                }
                self.fill = 0;
            }
        }
        self.fed = saved_fed;
        let over = self.emitted.saturating_sub(target);
        if over > 0 {
            out_l.truncate(out_l.len() - over);
            out_r.truncate(out_r.len() - over);
            self.emitted = target;
        }
    }

    /// Analyse one hop of all 64 ACN channels into the summed HOA spectrum, decode it,
    /// and overlap-add the binaural output.
    fn process_hop(&mut self, out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        self.hoa.fill([Complex::ZERO; HOA_CH]);
        for c in 0..HOA_CH {
            for i in 0..self.n_fft {
                self.frame_buf[i] = self.rings[c][i] * self.win[i];
            }
            self.plan
                .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec);
            for k in 0..self.nb {
                let v = self.spec[k];
                if v != Complex::ZERO {
                    self.hoa[k][c] = self.hoa[k][c].add(v);
                }
            }
        }
        for k in 0..self.nb {
            let mut l = Complex::ZERO;
            let mut r = Complex::ZERO;
            let bin = &self.hoa[k];
            for c in 0..HOA_CH {
                let v = bin[c];
                if v != Complex::ZERO {
                    l = l.add(self.dec_l[k][c].mul(v));
                    r = r.add(self.dec_r[k][c].mul(v));
                }
            }
            self.dec_spec_l[k] = l;
            self.dec_spec_r[k] = r;
        }
        self.plan
            .irfft(&self.dec_spec_l, &mut self.fft_scratch, &mut self.out_frame);
        for i in 0..self.n_fft {
            self.ola_l[i] += self.out_frame[i] * self.win[i];
        }
        self.plan
            .irfft(&self.dec_spec_r, &mut self.fft_scratch, &mut self.out_frame);
        for i in 0..self.n_fft {
            self.ola_r[i] += self.out_frame[i] * self.win[i];
        }
        out_l.extend_from_slice(&self.ola_l[..self.hop]);
        out_r.extend_from_slice(&self.ola_r[..self.hop]);
        self.emitted += self.hop;
        for ola in [&mut self.ola_l, &mut self.ola_r] {
            ola.copy_within(self.hop.., 0);
            ola[self.n_fft - self.hop..].fill(0.0);
        }
    }
}

/// max-rE blend for the HOA7 -> bed decode: the same production taper
/// (`MagLsConfig::production(0.35)`) the anechoic MagLS decoder uses, so the two
/// render modes color the bus identically and differ only in where the room and
/// the head are applied.
const AMBISONIC_BED_TAPER: f64 = 0.35;

/// HOA7 -> speaker-bed decode feeding the Plus renderer when the bus routing
/// selects a bed (`auto` with a room, or `bed-auto` always).
///
/// Feeds are the directional slots of the selected bed in ascending mask-bit
/// order; the LFE slot is not a direction and stays silent (a pure HOA bus
/// carries no discrete `.1`, and the renderer synthesizes the LFE path from its
/// own slot input). Directions come from [`crate::plus::slot_direction_deg`] —
/// the same table the renderer places the speakers on — so the decode and the
/// room fold cannot disagree about where a speaker is. The decode is a plain
/// real matrix multiply: unity gain, sample aligned, no STFT, no HRTF, no
/// normalization. A fixed listener pose folds into the weights once at
/// construction.
struct AmbisonicBedDecoder {
    dec: HoaBedDecoder,
    /// `feed -> dsp slot`.
    slots: Vec<usize>,
}

impl AmbisonicBedDecoder {
    fn new(cfg: &RenderCfg, mask: u32, pose: Option<crate::tracking::Pose>) -> Result<Self> {
        let lfe = crate::dsp::slot_of(crate::dsp::CH_LFE);
        let slots: Vec<usize> = (0..SLOTS)
            .filter(|&slot| mask & (1 << slot) != 0 && slot != lfe)
            .collect();
        if slots.len() < 4 {
            return Err(Error::msg(format!(
                "HOA bed decode needs at least four directional speakers; mask {mask:#x} \
                 leaves {}",
                slots.len()
            )));
        }
        let geometry = crate::plus::SlotGeometry::for_mask(mask);
        let dirs: Vec<(f64, f64)> = slots
            .iter()
            .map(|&slot| crate::plus::slot_direction_deg_in(geometry, slot, cfg.plus.width))
            .collect();
        // SABOTAGE (env-gated, test-only): a flat taper no longer matches the
        // existing `HoaBedDecoder` for this layout, so the bit-exact test reds.
        let taper = if sabotage_ambisonic_bed_wiring() {
            0.0
        } else {
            AMBISONIC_BED_TAPER
        };
        let mut dec =
            HoaBedDecoder::mode_matching(&dirs, taper).map_err(|e| Error::msg(e.to_string()))?;
        if let Some(p) = pose {
            dec.fold_pose(&crate::hoa::HoARotation::from_yaw_pitch_roll(
                p.yaw_deg.to_radians(),
                p.pitch_deg.to_radians(),
                p.roll_deg.to_radians(),
            ));
        }
        Ok(Self { dec, slots })
    }

    /// Decode one interleaved 64-channel bus block into `bed` (one buffer per
    /// feed, same order as [`Self::slots`]).
    fn decode(&mut self, inter: &[f64], frames: usize, bed: &mut [Vec<f64>]) {
        self.dec.decode_interleaved(inter, frames, bed);
    }

    /// The renderer's 18-slot input array for the block just decoded: active
    /// bed slots carry their feed, every other slot (LFE included) is absent.
    fn refs<'a>(&self, bed: &'a [Vec<f64>], frames: usize) -> [Option<&'a [f64]>; SLOTS] {
        std::array::from_fn(|slot| {
            self.slots
                .iter()
                .position(|&s| s == slot)
                .map(|feed| &bed[feed][..frames])
        })
    }
}

/// Stage 1 for `--input-ambisonic`: read the order-7 bus WAV and hand the DSP stage
/// interleaved `f64le` blocks, exactly as [`decode_stage`] does for the ffmpeg child.
///
/// The header was validated by [`plan_ambisonic_file`]; it is re-read here so the
/// reader owns its own file position. Samples are `f32 -> f64` exact widening and
/// then `f64le` bytes: no filter, no resampler, no gain.
fn bus_stage(
    path: &Path,
    tx: &crate::stage::Tx<Decoded>,
    channels: usize,
    block: usize,
    cancel: Option<Arc<AtomicBool>>,
) -> DecodeDone {
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => return DecodeDone::failed(Error::Io(e)),
    };
    let (info, data_off) = match crate::wav::read_info_file(&mut f) {
        Ok(v) => v,
        Err(e) => return DecodeDone::failed(e),
    };
    if usize::from(info.channels) != channels || !info.float || info.bits != 32 {
        return DecodeDone::failed(Error::msg(format!(
            "the order-7 bus must be a {channels}-channel 32-bit float WAV; this file is \
             {} ch, {} bit, {}",
            info.channels,
            info.bits,
            if info.float { "float" } else { "integer" }
        )));
    }
    if let Err(e) = std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(data_off)) {
        return DecodeDone::failed(Error::Io(e));
    }
    // RIFF permits chunks after `data` (LIST, ID3, bext, ...). Reading to EOF would
    // render those chunk bytes as 64-channel samples: a trailing 256-byte LIST chunk
    // on a 64-channel bus is exactly one extra frame, and any other size trips the
    // partial-frame refusal below. Stop at the declared data length instead. A zero
    // length is a streaming writer that left the size unset; keep the EOF read there.
    let mut remaining = if info.data_len == 0 || sabotage_bus_ignore_data_len() {
        u64::MAX
    } else {
        info.data_len
    };
    let stride = channels * 4;
    let mut raw = vec![0u8; block * stride];
    loop {
        if let Some(c) = &cancel
            && c.load(Ordering::Relaxed)
        {
            return DecodeDone::failed(Error::Cancelled);
        }
        if remaining == 0 {
            break;
        }
        raw.resize(block * stride, 0);
        let want = (raw.len() as u64).min(remaining) as usize;
        let n = match read_fill_file(&mut f, &mut raw[..want]) {
            Ok(n) => n,
            Err(e) => return DecodeDone::failed(e),
        };
        if n == 0 {
            break;
        }
        remaining = remaining.saturating_sub(n as u64);
        if n % stride != 0 {
            return DecodeDone::failed(Error::msg(format!(
                "the bus produced a partial frame ({n} bytes, not a multiple of {stride})"
            )));
        }
        let frames = n / stride;
        let mut bytes = Vec::with_capacity(frames * channels * 8);
        for i in 0..frames * channels {
            let at = i * 4;
            let v = f64::from(f32::from_le_bytes([
                raw[at],
                raw[at + 1],
                raw[at + 2],
                raw[at + 3],
            ]));
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if !tx.send(Decoded { bytes, frames }) {
            break;
        }
    }
    DecodeDone {
        result: Ok(()),
        stderr: String::new(),
    }
}

/// Read exactly `buf.len()` bytes (fewer only at EOF), like [`read_fill`] but for a
/// plain file: the bus input has no child process and no pipe.
fn read_fill_file(f: &mut std::fs::File, buf: &mut [u8]) -> Result<usize> {
    use std::io::Read;
    let mut off = 0;
    while off < buf.len() {
        match f.read(&mut buf[off..]) {
            Ok(0) => break,
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(off)
}

/// Render `src` to `dst`.
/// What [`PeakStage`] measured about the delivered stream.
struct PeakSummary {
    true_peak_dbtp: f64,
    per_channel_true_peak_dbtp: Vec<f64>,
    sample_peak_dbfs: Vec<f64>,
    rms_dbfs: Vec<f64>,
    dc_offset: Vec<f64>,
    limiter: Option<LimiterReport>,
    loudness: LoudnessReport,
    transducer: Option<TransducerAssessment>,
}

/// Channels the binaural renderer delivers: the Plus engine writes one L/R
/// pair. The file render, the GUI preview and the XTC mastering tail all
/// process this width. No shipped renderer emits more; a future planar
/// renderer would pass its own count to [`PreviewChain::with_channels`]
/// instead of this constant.
pub const BINAURAL_CHANNELS: usize = 2;

/// The mastering pre-chain in the order a file render applies it: optional
/// 5 Hz DC blocker, constant output gain trim, then the limiter.
///
/// [`PeakStage`] runs one internally, and the GUI's realtime preview runs the
/// same type over the PCM it streams, so an audition hears exactly the level
/// path the file will carry instead of a second implementation of it.
///
/// The chain is N-channel: the blocker bank, the limiter delay lines and the
/// limiter's per-channel meter state are all one slot per planar channel. The
/// width is a constructor parameter, not a constant; every shipped path (file
/// render, GUI preview, XTC tail) builds it for the binaural pair, and the
/// twelve-channel unit test is what exercises the wider form.
pub struct PreviewChain {
    limiter: Option<Limiter>,
    /// Output gain staging in force: applied to every sample, before the limiter, as one
    /// constant multiplier.
    gain: f64,
    /// One DC blocker per channel, when asked for. `None` is the default and the
    /// untouched path.
    dc: Option<Vec<DcBlocker>>,
    /// Planar width the chain was built for. The limiter's channel count is this
    /// value, so `channels()` and the telemetry lane count cannot disagree.
    channels: usize,
}

impl PreviewChain {
    /// Build the stereo chain a binaural render at `rate` would use.
    /// `telemetry` turns on only the per-block limiter readings, and costs
    /// nothing when off. This is [`Self::with_channels`] at
    /// [`BINAURAL_CHANNELS`].
    pub fn new(cfg: &RenderCfg, rate: u32, telemetry: bool) -> Self {
        Self::with_channels(cfg, rate, telemetry, BINAURAL_CHANNELS)
    }

    /// Build the chain for a render of `channels` planar channels.
    ///
    /// `channels` is the number of channels the caller will hand
    /// [`Self::process_planar`], not the input bed's mask width: a binaural
    /// render of a 7.1 source still processes two channels, while a future
    /// speaker-bed render would pass its own count.
    ///
    /// # Panics
    ///
    /// Panics when `channels` is 0 or exceeds
    /// [`MAX_LIMITER_CHANNELS`](crate::meter::MAX_LIMITER_CHANNELS): the meter
    /// rack has exactly that many atomic lanes, so a wider chain would lose its
    /// tail lanes in telemetry without saying so.
    pub fn with_channels(cfg: &RenderCfg, rate: u32, telemetry: bool, channels: usize) -> Self {
        assert!(
            (1..=crate::meter::MAX_LIMITER_CHANNELS).contains(&channels),
            "PreviewChain width {channels} is outside 1..={}",
            crate::meter::MAX_LIMITER_CHANNELS
        );
        // A render can ask for its width, but the sabotage leg forces the old
        // stereo construction so the N-channel test can be shown red.
        let channels = if sabotage_preview_stereo_only() {
            BINAURAL_CHANNELS.min(channels)
        } else {
            channels
        };
        let limiter = cfg.limiter.enable.then(|| {
            let mut limiter = Limiter::enabled(cfg.limiter, rate, channels);
            limiter.set_telemetry(telemetry);
            limiter
        });
        let dc = cfg
            .dc_block
            .then(|| (0..channels).map(|_| DcBlocker::new(rate)).collect());
        Self {
            limiter,
            gain: 10f64.powf(cfg.output_gain_db / 20.0),
            dc,
            channels,
        }
    }

    /// Planar width the chain (and its limiter) was built for.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Block DC, stage the level, limit, in that order. Stereo convenience for
    /// the binaural paths; [`Self::process_planar`] is the N-channel form.
    ///
    /// # Panics
    ///
    /// Panics if the chain was built wider than two channels: this form hands
    /// the planar contract exactly two slices.
    pub fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        let mut planar: [&mut [f64]; 2] = [left, right];
        self.process_planar(&mut planar);
    }

    /// Block DC, stage the level, limit, in that order, one slice per channel.
    ///
    /// The trim goes after the blocker and before the limiter so that both see the level
    /// the file will carry: a ceiling applied before the gain that follows it is not a
    /// ceiling, and a meter reading taken before it is not a measurement of the output.
    /// The blocker goes first because its whole job is to keep an offset out of the other
    /// two — a limiter that reads DC as level will spend gain reduction on a signal that
    /// never clips, and a dBTP that includes an offset is not a peak.
    ///
    /// The planar width must equal [`Self::channels`]. Feeding more would leave
    /// the extra channels with the output trim but no DC blocking and no
    /// limiting; feeding fewer would make `Limiter::flush` return one tail per
    /// constructed channel, most of them silent. Both are caller bugs, so they
    /// panic here rather than deliver a half-processed render.
    pub fn process_planar(&mut self, planar: &mut [&mut [f64]]) {
        assert_eq!(
            planar.len(),
            self.channels,
            "the chain was built for {} channels but handed {}",
            self.channels,
            planar.len()
        );
        if let Some(dc) = self.dc.as_mut() {
            for (blocker, buf) in dc.iter_mut().zip(planar.iter_mut()) {
                blocker.process(buf);
            }
        }
        if self.gain != 1.0 {
            // One multiply per sample, and nothing else: a constant gain is the one DSP
            // step that is exactly reproducible, since there is no accumulation order to
            // disagree about. The limiter is fed the scaled values, so its own pre/post
            // readings are in the units the file is in.
            for buf in planar.iter_mut() {
                for x in buf.iter_mut() {
                    *x *= self.gain;
                }
            }
        }
        if let Some(l) = self.limiter.as_mut() {
            l.process(planar);
        }
    }

    #[must_use]
    pub fn limiter(&self) -> Option<&Limiter> {
        self.limiter.as_ref()
    }

    pub fn limiter_mut(&mut self) -> Option<&mut Limiter> {
        self.limiter.as_mut()
    }
}

/// The last thing to touch a sample, and the pair of numbers that describe it.
///
/// Its own type because the two jobs belong together and neither reads well inline: the
/// limiter is the reason a ceiling claim is worth making, the meter is the reason it can
/// be checked. Keeping them in one place also makes the interesting part explicit rather
/// than implicit — when both want the same ratio, one measurement serves both.
struct PeakStage {
    tp: TruePeak,
    /// DC block, gain trim and limiter, in the file's order. Shared with the
    /// realtime preview so an audition hears the level path the file will carry.
    preview: PreviewChain,
    /// The limiter's own post-limiter measurement is the file's measurement.
    shared: bool,
    /// Per channel: held sample peak, running sum of squares, mean, frames seen.
    accum: [Accum; 2],
    /// ITU-R BS.1770-5 / EBU R128 loudness + LRA + stereo phase correlation meter.
    loudness: LoudnessMeter,
    /// Optional non-invasive Klippel + King–Agerkvist transducer assessment monitor.
    transducer: Option<TransducerMonitor>,
}

/// Peak and mean-square, held per channel for the whole file.
///
/// The live meter bars decay to rest within a third of a second, which is right for a
/// bar and useless as a record: once a file is finished the numbers that describe it have
/// to exist somewhere other than the screen.
#[derive(Clone, Copy, Default)]
struct Accum {
    peak: f64,
    sum_sq: f64,
    sum: f64,
    frames: u64,
}

impl Accum {
    fn push(&mut self, buf: &[f64]) {
        let mut p = self.peak;
        let mut ss = self.sum_sq;
        let mut s = self.sum;
        // Written as an explicit loop, in this order, because the sum is a reduction:
        // it must not be reassociated or contracted into an FMA any more than the
        // filters are. It is a meter, but a meter that moves between runs is a meter
        // nobody trusts.
        for &x in buf {
            let a = x.abs();
            if a > p {
                p = a;
            }
            ss += x * x;
            s += x;
        }
        self.peak = p;
        self.sum_sq = ss;
        self.sum = s;
        self.frames += buf.len() as u64;
    }

    fn peak_db(&self) -> f64 {
        db_from_peak(self.peak)
    }

    fn rms_db(&self) -> f64 {
        if self.frames == 0 {
            return f64::NEG_INFINITY;
        }
        db_from_peak((self.sum_sq / self.frames as f64).sqrt())
    }

    /// Arithmetic mean: the DC offset, in full-scale units, not in dB.
    ///
    /// Linear on purpose. DC is compared against a quantisation step and against a
    /// limiter's idea of level, both of which are linear quantities, and a dB figure for a
    /// mean that is free to change sign is a figure that cannot be averaged or compared.
    /// The mean is also the one DC measurement that survives a long file: a one-pole's
    /// charge-up and a cold-start boundary term both wash out over a whole file, while a
    /// real offset stays exactly where it was.
    fn dc(&self) -> f64 {
        if self.frames == 0 {
            return 0.0;
        }
        self.sum / self.frames as f64
    }
}

/// A first-order DC blocker: `H(z) = g (1 - z^-1) / (1 - R z^-1)`, `g = (1 + R) / 2`.
///
/// Exactly zero at DC and exactly unity at Nyquist, so it removes the offset and leaves
/// the top octave alone: at 48 kHz the corner is 5 Hz and the droop at 20 Hz is 0.26 dB,
/// which is why this shape rather than a `y = x - x1` difference, which would halve the
/// bass and cost 6 dB at 20 Hz on the way to the same DC null.
///
/// It is opt-in because it exists for DC that arrived from outside: the source, or
/// an IR that was not mean-free. The 7.1 matrix sums eight channels into two, so it
/// carries input DC at +5.179 on the left and −0.351 on the right — a quarter of DC
/// in arrives as 1.29 on the left, which the limiter downstream cannot tell apart
/// from level, and which spends headroom and moves a dBTP before one transient has
/// been limited.
#[derive(Clone, Copy, Debug, Default)]
struct DcBlocker {
    r: f64,
    g: f64,
    x1: f64,
    y1: f64,
}

impl DcBlocker {
    /// Corner at 5 Hz: below the lowest note any delivery format carries, above nothing.
    fn new(rate: u32) -> Self {
        let r = (-2.0 * std::f64::consts::PI * 5.0 / f64::from(rate.max(1))).exp();
        Self {
            r,
            g: 0.5 * (1.0 + r),
            x1: 0.0,
            y1: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, buf: &mut [f64]) {
        let (r, g) = (self.r, self.g);
        let (mut x1, mut y1) = (self.x1, self.y1);
        for x in buf.iter_mut() {
            let inp = *x;
            // Parenthesised as written, not folded: the recurrence is the definition, and
            // a contracted `g * (inp - x1) + r * y1` is a different number.
            let y = g * (inp - x1) + r * y1;
            x1 = inp;
            y1 = y;
            *x = y;
        }
        self.x1 = x1;
        self.y1 = y1;
    }
}

impl PeakStage {
    /// The stage for the binaural file render. The measurement pair (`tp`,
    /// `accum`, `loudness`) and the limiter are both built for
    /// [`BINAURAL_CHANNELS`] because [`Self::process`] feeds exactly that
    /// pair; an N-channel render needs a planar stage, not this one widened.
    fn new(cfg: &RenderCfg, rate: u32, telemetry: bool) -> Result<Self> {
        Ok(Self {
            tp: TruePeak::new(cfg.true_peak, BINAURAL_CHANNELS),
            shared: cfg.limiter.enable
                && cfg.limiter.ratio == cfg.true_peak
                && cfg.true_peak.floors_sample(),
            // Only a render with a display tap pays for the live block readings.
            preview: PreviewChain::new(cfg, rate, telemetry),
            accum: std::array::from_fn(|_| Accum::default()),
            loudness: LoudnessMeter::new(rate),
            // The calibration is opt-in (`enabled`): with the default off, the
            // profile's own electrical parameters are used, so this is the
            // legacy assessment bit for bit; with it on, the operator's
            // resistance and sensitivity drive the same ODE.
            transducer: TransducerMonitor::new_calibrated(
                cfg.transducer,
                &cfg.transducer_calibration,
                rate,
            )
            .map_err(|e| Error::msg(format!("transducer calibration: {e}")))?,
        })
    }

    /// Block DC, stage the level, limit, then measure, in that order. Stereo, in place.
    fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        self.preview.process(left, right);
        if !self.shared {
            self.tp.push_ch(0, left);
            self.tp.push_ch(1, right);
        }
        self.loudness.push(left, right);
        if let Some(t) = self.transducer.as_mut() {
            t.push(left, right);
        }
        // Sample peak and mean-square are always accumulated, shared meter or not: two
        // passes over a block that is already in cache, and they are the numbers the
        // history panel is built from.
        for (acc, buf) in self.accum.iter_mut().zip([left, right]) {
            acc.push(buf);
        }
    }

    /// Frames the limiter was still holding when input ended. Programme, not debris.
    /// Hand over the frames the limiter was still holding, and measure them.
    ///
    /// They are programme: the delay line lets in as much silence at the head as it holds
    /// back at the tail, so a tail that is emitted without being metered leaves the report
    /// describing a file with its last `latency` frames cut off — the peak, the RMS and the
    /// true peak all quietly missing the part of the file the limiter wrote last. With the
    /// limiter running at 8x and the meter at 4x the meter is not shared, so nothing else
    /// would ever see them.
    fn finish_input(&mut self) -> Vec<Vec<f64>> {
        let tail = self
            .preview
            .limiter_mut()
            .map(Limiter::flush)
            .unwrap_or_default();
        // The stage and its limiter are both built for the binaural pair, so
        // the tail is that pair; with the limiter off there is no tail at all.
        if let [left, right, ..] = tail.as_slice() {
            if !self.shared {
                self.tp.push_ch(0, left);
                self.tp.push_ch(1, right);
            }
            self.loudness.push(left, right);
            if let Some(t) = self.transducer.as_mut() {
                t.push(left, right);
            }
            for (acc, buf) in self
                .accum
                .iter_mut()
                .zip([left.as_slice(), right.as_slice()])
            {
                acc.push(buf);
            }
        }
        // Outside the `if let`, because it has nothing to do with the tail: this is the
        // meter's own filter memory, and a render with the limiter off has no tail at all
        // while having exactly the same memory to run out. Inside the guard it silently
        // applied to one of three modes and not the other two.
        self.tp.drain();
        tail
    }

    /// Hand the limiter's last block to the tap, when a display asked for it.
    fn publish_limiter(&self, tap: &dyn SampleTap) {
        if let Some(limiter) = self.preview.limiter()
            && limiter.telemetry_enabled()
        {
            tap.limiter_block(
                limiter.block_pre_tp_lin(),
                limiter.block_gr_db(),
                limiter.block_post_tp_lin(),
            );
        }
    }

    /// The report's true-peak numbers, and what the limiter did if it ran.
    fn summarize(&self) -> PeakSummary {
        let report = self.preview.limiter().map(Limiter::report);
        let (true_peak_dbtp, per_channel_true_peak_dbtp) = match (&report, self.shared) {
            (Some(r), true) => (
                r.post_dbtp,
                self.preview
                    .limiter()
                    .map(Limiter::per_channel_post_dbtp)
                    .unwrap_or_default(),
            ),
            _ => (self.tp.dbtp(), self.tp.per_channel_dbtp()),
        };
        let loudness = self.loudness.summarize(true_peak_dbtp);
        PeakSummary {
            true_peak_dbtp,
            per_channel_true_peak_dbtp,
            sample_peak_dbfs: self.accum.iter().map(Accum::peak_db).collect(),
            rms_dbfs: self.accum.iter().map(Accum::rms_db).collect(),
            dc_offset: self.accum.iter().map(Accum::dc).collect(),
            limiter: report,
            loudness,
            transducer: self.transducer.as_ref().map(TransducerMonitor::summarize),
        }
    }
}

/// Prefix for the sibling a render is written to before it is renamed into place. Named as
/// a constant because [`crate::batch`] has to recognise it too: a file carrying it is an
/// unfinished render, never somebody's input.
pub const STAGING_PREFIX: &str = ".abras-";

/// A sibling of `dst` that nobody asked for and nothing else will open.
///
/// Unique per worker (pid plus a counter, so two threads staging the same name cannot
/// collide), hidden by the leading dot, and in the same directory as the destination so
/// publishing it at the end is a rename rather than a copy that can run out of filesystem
/// halfway through.
fn staging_path(dst: &Path) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = dst
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    let mut s = std::ffi::OsString::from(STAGING_PREFIX);
    s.push(std::process::id().to_string());
    s.push("-");
    s.push(
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .to_string(),
    );
    // Most filesystems cap a name at 255 bytes, and a destination near the cap is legal
    // while the prefixed staging name is not; drop the stem then, keep the extension.
    if s.len() + 1 + name.len() <= 255 {
        s.push("-");
        s.push(name);
    } else if let Some(ext) = dst.extension() {
        s.push(".");
        s.push(ext);
    }
    dst.parent().unwrap_or(Path::new("")).join(s)
}

/// Delete a staging file, letting go of the handle before letting go of the name.
///
/// Windows reports a sharing violation for a file whose writer has been reaped but not yet
/// finished releasing, so one unlink attempt on the abort path fails routinely rather than
/// fatally. Retrying for about a tenth of a second costs nothing on a render that has already
/// failed, and the alternative is the silence that used to follow `let _ = remove_file(...)`,
/// which is how a cancelled batch littered an album directory and only showed up on the
/// platform that told the truth about it.
fn discard_staged(path: &Path) {
    // A window, not a count, because the lock has no fixed length: whatever is holding the
    // file on a Windows runner -- Defender, the search indexer, the child's own handle being
    // released late -- can take longer than any number of fast retries would cover, and this
    // is a render that has already been cancelled, so a couple of seconds here is free.
    let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        match std::fs::remove_file(path) {
            Ok(()) => return,
            // Already gone is the outcome we wanted, not an error to report.
            Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) => {
                if std::time::Instant::now() >= until {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }
    }
}

/// Pure predicate shared by this file's test-only sabotage legs: only the exact strings `1`
/// and `true` enable a leg. `0`, empty, padded or any other value is disabled, so a gate or
/// profiling matrix that exports every sabotage flag as `0` cannot perturb the production
/// production paths.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Define one `ABRAS_SABOTAGE_*` leg: a cached test-only predicate plus a production stub.
///
/// A test that pins an invariant must be shown red before it counts. Each leg is read once
/// per process into its own `OnceLock`, so the render hot paths (per-hop, per-object) pay no
/// `getenv` after the first call. The leg is compiled out of the shipped library — the
/// non-test function is a `false` constant.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
            })
        }

        $(#[$doc])*
        #[cfg(not(test))]
        #[inline]
        fn $name() -> bool {
            false
        }
    };
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_FRONT_PAIR=1`: disable the mono-source front-pair refusal in
    /// `resolve_order`, so a lone centre channel reaches the downmix matrix.
    sabotage_front_pair,
    "ABRAS_SABOTAGE_FRONT_PAIR"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_NONFINITE=1`: disable the NaN/Inf guards on the decoded samples and the
    /// downmix sum.
    sabotage_nonfinite,
    "ABRAS_SABOTAGE_NONFINITE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_HOA7_SILENCE=1`: add `1e-5` to every HOA7 output sample, so the silence
    /// contract fails.
    sabotage_hoa7_silence,
    "ABRAS_SABOTAGE_HOA7_SILENCE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_BUS_IGNORE_DATA_LEN=1`: read the `--input-ambisonic` bus to
    /// EOF instead of the declared `data` length, so a trailing RIFF chunk is
    /// rendered as audio and the bus-length test fails.
    sabotage_bus_ignore_data_len,
    "ABRAS_SABOTAGE_BUS_IGNORE_DATA_LEN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_BUS_SMALL_CHANNEL=1`: keep the old capacity-8 channel in
    /// `bus_reader_stops_at_the_declared_data_length`. `bus_stage` sends all 16
    /// blocks before returning, so `Tx::send` blocks at block 9 and the test
    /// deadlocks; a bounded run shows EXIT=124.
    sabotage_bus_small_channel,
    "ABRAS_SABOTAGE_BUS_SMALL_CHANNEL"
);

// The reader is only called from the `#[cfg(test)]` bus-length test, so the
// macro's non-test `false` stub would otherwise be dead code under the
// workspace clippy gate (`-D warnings`). The reference has no runtime effect.
const _: fn() -> bool = sabotage_bus_small_channel;

sabotage_leg!(
    /// `ABRAS_SABOTAGE_AMBISONIC_ROOM=1`: force the `--input-ambisonic` + room
    /// combination back onto the direct anechoic MagLS decode, the exact silent
    /// downgrade this path exists to prevent; the room-tail e2e must fail.
    sabotage_ambisonic_room,
    "ABRAS_SABOTAGE_AMBISONIC_ROOM"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_ROOM_STEREO_WARN=1`: drop the 2.0-room warning, restoring
    /// the pre-fix silent acceptance of an inert `--room` on a stereo source;
    /// `room_needs_bed_warning_is_the_stereo_room_without_the_upmix` and the
    /// `plan_file` surfacing assertion go red.
    sabotage_room_stereo_warn,
    "ABRAS_SABOTAGE_ROOM_STEREO_WARN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_ROOM_HOA_WARN=1`: restore the pre-fix "pass --upmix"
    /// room warning on the `hoa7` path, the advice that walks the operator
    /// into `check_upmix_mode`'s room refusal;
    /// `room_warning_names_the_hoa_conflict_instead_of_the_upmix_advice` and
    /// the `plan_file` surfacing assertion go red.
    sabotage_room_hoa_warn,
    "ABRAS_SABOTAGE_ROOM_HOA_WARN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_UPMIX_HOA_WITHOUT_ENABLE_WARN=1`: drop the inert-`hoa7`
    /// warning, restoring the pre-fix silent acceptance of an `--upmix-layout
    /// hoa7` without `--upmix`; `hoa_layout_without_the_upmix_is_warned` and the
    /// `plan_file` surfacing assertion go red.
    sabotage_upmix_hoa_without_enable_warn,
    "ABRAS_SABOTAGE_UPMIX_HOA_WITHOUT_ENABLE_WARN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_UPMIX_NONSTEREO_WARN=1`: drop the skipped-upmixer
    /// warning, restoring the pre-fix silent acceptance of `--upmix` on a
    /// source that already has a bed; `the_bed_upmixer_warns_when_it_cannot_run`
    /// and the `plan_file` surfacing assertion go red.
    sabotage_upmix_nonstereo_warn,
    "ABRAS_SABOTAGE_UPMIX_NONSTEREO_WARN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PEAK_LINE_BAND_CAVEAT=1`: drop the `band_caveat_db` clause
    /// from both `peak_line` lines, restoring the pre-fix text in which "measured
    /// within the ceiling" and the decoded file reading carried no hint that
    /// full-band content may land further past it;
    /// `the_cli_peak_lines_state_the_band_caveat` goes red.
    sabotage_peak_line_band_caveat,
    "ABRAS_SABOTAGE_PEAK_LINE_BAND_CAVEAT"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_UPMIX_CHECK_LATE=1`: the pre-fix order — `plan_file`
    /// never runs `check_upmix_mode`, and `render_file` runs it only after the
    /// encoder sink is spawned. The plan/render parity test and the room×hoa7
    /// spawn-order test must fail under it.
    sabotage_upmix_check_late,
    "ABRAS_SABOTAGE_UPMIX_CHECK_LATE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PLAN_SOURCE_ORDER=1`: the pre-fix plan, where the reported
    /// DSP mask/order were the decoded input's (stereo) instead of the bed the
    /// renderer runs. The plan-versus-tap test must fail under it.
    sabotage_plan_source_order,
    "ABRAS_SABOTAGE_PLAN_SOURCE_ORDER"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PLAN_BED_DISPLAY=1`: omit `dsp_mask`/`dsp_order` from
    /// [`Plan::json`], restoring the pre-fix dry-run object that named only the
    /// decoded input. `the_dry_run_json_carries_the_bed_beside_the_input_order`
    /// must fail on the missing keys.
    sabotage_plan_bed_display,
    "ABRAS_SABOTAGE_PLAN_BED_DISPLAY"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DELIVERED_OVER_CEILING=1`: add the limiter's guard plus
    /// 0.4 dB of gain after the limiter, so the delivered file lands 0.4 dB over
    /// the ceiling while the limiter's own meter (read before the trim) still
    /// reads within it. `the_finished_file_respects_the_ceiling` must fail on its
    /// independent X8 measurement of the decoded file.
    sabotage_delivered_over_ceiling,
    "ABRAS_SABOTAGE_DELIVERED_OVER_CEILING"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_AMBISONIC_ROUTING=1`: ignore the explicit bus routing
    /// and fall back to [`AmbisonicRouting::Auto`]. The routing validation and
    /// bed-selection tests must fail under it.
    sabotage_ambisonic_routing,
    "ABRAS_SABOTAGE_AMBISONIC_ROUTING"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_AMBISONIC_BED_WIRING=1`: build the room bed decoder with
    /// a flat (no max-rE) taper instead of [`AMBISONIC_BED_TAPER`], so it no
    /// longer matches the existing `HoaBedDecoder` for that layout. The
    /// bit-exact bed-decode test must fail under it.
    sabotage_ambisonic_bed_wiring,
    "ABRAS_SABOTAGE_AMBISONIC_BED_WIRING"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_OBJECT_HOA_SIGN=1`: flip the SH encoding sign in the OAMD object
    /// renderer, so the single-object direct-SH reference test fails.
    sabotage_object_hoa_sign,
    "ABRAS_SABOTAGE_OBJECT_HOA_SIGN"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_OBJECT_HOA_TAIL_DROP=1`: encode only the channels present in
    /// the current block again, dropping a stopped object's partial-hop tail.
    sabotage_object_hoa_tail_drop,
    "ABRAS_SABOTAGE_OBJECT_HOA_TAIL_DROP"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_HOA_RING_UNBOUNDED=1`: restore the pre-fix unbounded
    /// `rings.resize_with(channel + 1)`, so an object id above
    /// [`MAX_OBJECT_CHANNEL`] allocates instead of being refused.
    sabotage_hoa_ring_unbounded,
    "ABRAS_SABOTAGE_HOA_RING_UNBOUNDED"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_HOA_INPUT_DOUBLE_HRTF=1`: run the decoded order-7-bus stereo
    /// through a second `HoaBinauralRenderer` pass before mastering — the old
    /// fixed-Snowman-then-render double color. The bus commutation test
    /// (`render(bus) == decode(bus)`) must fail under it.
    sabotage_hoa_input_double_hrtf,
    "ABRAS_SABOTAGE_HOA_INPUT_DOUBLE_HRTF"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_UNMASK_TAP_REFS=1`: hand the unmask branch `empty_refs`
    /// again, so every per-slot input tap starves whenever unmasking is active
    /// and the tap-identity test goes red.
    sabotage_unmask_tap_refs,
    "ABRAS_SABOTAGE_UNMASK_TAP_REFS"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PIPELINE_ZERO_BLOCK=1`: restore the old silent clamp of a
    /// zero block/queue to one, so the zero-geometry refusal test goes red and a
    /// zero geometry renders one frame per block again.
    sabotage_zero_geometry,
    "ABRAS_SABOTAGE_PIPELINE_ZERO_BLOCK"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PREVIEW_STEREO_ONLY=1`: force [`PreviewChain`] back to the
    /// old two-channel limiter construction regardless of the requested planar
    /// width, so `preview_chain_limits_every_channel_of_a_twelve_channel_render`
    /// reds on every lane past the second.
    sabotage_preview_stereo_only,
    "ABRAS_SABOTAGE_PREVIEW_STEREO_ONLY"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_VBE_WIRING=1`: drop the VBE stage from the shared
    /// [`MasteringTail`] even when `vbe` is active, so
    /// `vbe_stage_off_is_bit_exact_and_on_changes_the_low_band`
    /// sees the "on" render unchanged and goes red on the fundamental assertion.
    sabotage_vbe_wiring,
    "ABRAS_SABOTAGE_VBE_WIRING"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_RETINEX_WIRING=1`: drop the Retinex stage from the
    /// shared [`MasteringTail`] even when `retinex` is active, so the "on"
    /// render is byte-identical to the off
    /// render and `retinex_stage_off_is_bit_exact_and_on_changes_the_spectrum`
    /// goes red on its spectral-difference assertion.
    sabotage_retinex_wiring,
    "ABRAS_SABOTAGE_RETINEX_WIRING"
);

#[cfg(test)]
thread_local! {
    /// Mask `render_file` handed to the renderer, for the planar-upmix render
    /// test. `render_file`'s DSP loop runs on the caller's thread, so the test
    /// that called it reads its own value back without racing other tests.
    static LAST_DSP_MASK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// Encoder children spawned on this thread. A render that refuses its
    /// configuration must do so before this becomes non-zero, or the encoder's
    /// staged file can outlive the refusal.
    static ENCODERS_SPAWNED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Where each upmix engine output channel lands in the renderer's slot table,
/// and the bed mask those channels form.
///
/// The channel order is the engine's emission order, not WFX order: the legacy
/// engine emits 7.1, the planar engines emit 7.1.4 or 9.1.6 with LFE at index 3
/// and the top-centre pair last (silent in exact-itu).
struct UpmixRoute {
    mask: u32,
    slots: Vec<usize>,
}

fn upmix_route(cfg: &RenderCfg) -> UpmixRoute {
    match cfg.upmix.mode {
        UpmixMode::Legacy => UpmixRoute {
            mask: MASK_7_1,
            slots: vec![
                Slot::Fl.index(),
                Slot::Fr.index(),
                Slot::Fc.index(),
                Slot::Lfe.index(),
                Slot::Bl.index(),
                Slot::Br.index(),
                Slot::Sl.index(),
                Slot::Sr.index(),
            ],
        },
        UpmixMode::ExactItu | UpmixMode::Immersive3d => {
            let mut slots = vec![
                Slot::Fl.index(),
                Slot::Fr.index(),
                Slot::Fc.index(),
                Slot::Lfe.index(),
                Slot::Bl.index(),
                Slot::Br.index(),
            ];
            let mask = match cfg.upmix.layout {
                UpmixLayout::Surround714 => {
                    slots.extend([
                        Slot::Sl.index(),
                        Slot::Sr.index(),
                        Slot::Tfl.index(),
                        Slot::Tfr.index(),
                        Slot::Tbl.index(),
                        Slot::Tbr.index(),
                    ]);
                    MASK_7_1_4
                }
                UpmixLayout::Surround916 => {
                    slots.extend([
                        Slot::Flc.index(),
                        Slot::Frc.index(),
                        Slot::Sl.index(),
                        Slot::Sr.index(),
                        Slot::Tfl.index(),
                        Slot::Tfr.index(),
                        Slot::Tbl.index(),
                        Slot::Tbr.index(),
                        Slot::Tfc.index(),
                        Slot::Tbc.index(),
                    ]);
                    MASK_9_1_6
                }
                // `hoa7` has no speaker bed: `render_file` decodes L/R inside
                // the hop through `HoaBinauralRenderer` and never asks for a
                // route. Reaching here is a wiring bug, not a user error.
                UpmixLayout::Hoa7 => unreachable!("hoa7 decodes binaural; it has no bed route"),
            };
            UpmixRoute { mask, slots }
        }
    }
}

/// The mask the DSP actually runs on, given the decoded input's mask: the bed
/// upmixer's target when it runs, the input's own mask otherwise.
///
/// The bed upmixer runs only for `--upmix` on a 2.0 source, and the `hoa7`
/// engine is not a bed upmix (it decodes L/R and bypasses the speaker
/// renderer), so it keeps the source mask. Both [`plan_file`] and
/// [`render_file`] call this, which is what keeps the plan's reported bed and
/// the tap's order equal to the renderer's mask.
fn effective_dsp_mask(cfg: &RenderCfg, mask: u32) -> u32 {
    if cfg.upmix.enable && mask == MASK_STEREO && !is_hoa_path(cfg, mask) {
        upmix_route(cfg).mask
    } else {
        mask
    }
}

/// Build the renderer input array for one block of upmixed beds. Every bed
/// must claim a distinct slot; a duplicate would silently drop a channel.
fn upmix_bed_refs<'a>(
    route: &UpmixRoute,
    beds: &'a [Vec<f64>],
    frames: usize,
) -> [Option<&'a [f64]>; SLOTS] {
    debug_assert_eq!(route.slots.len(), beds.len());
    let mut refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
    for (ch, &slot) in route.slots.iter().enumerate() {
        debug_assert!(refs[slot].is_none(), "two upmix beds claim slot {slot}");
        refs[slot] = Some(&beds[ch][..frames]);
    }
    refs
}

/// Scheme that carries a `--room` preset selection through
/// [`RenderCfg::room_json`] without a file on disk. The CLI writes
/// `abras-preset://<name>` when the selected Tier-A shoebox preset has no
/// [`RoomPreset`] counterpart; a path that exists on disk is always read as a
/// `--room-json` file first, so a real file always wins.
pub const PRESET_ROOM_SCHEME: &str = "abras-preset://";

/// Encode a Tier-A shoebox preset as the room spec the CLI stores in
/// [`RenderCfg::room_json`].
///
/// Presets with no [`RoomPreset`] counterpart travel only here: the CLI leaves
/// `PlusCfg::room_preset` at `Anechoic` for them, and a present spec (or
/// `--room-json` file) takes precedence over `room_preset` when the renderer
/// picks its geometry.
pub fn preset_room_spec(preset: crate::room::ShoeboxPreset) -> PathBuf {
    PathBuf::from(format!("{PRESET_ROOM_SCHEME}{}", preset.as_str()))
}

/// Resolve a room spec: `abras-preset://<name>` builds that Tier-A shoebox
/// preset's geometry via [`crate::room::RoomGeometry::from_shoebox_preset`];
/// every other path is a `--room-json` file loaded exactly as before. An
/// existing file takes precedence over the preset scheme.
pub fn resolve_room_spec(path: &Path) -> std::result::Result<crate::room::RoomGeometry, String> {
    if path.exists() {
        return crate::room::RoomGeometry::from_json_file(path);
    }
    if let Some(name) = path
        .to_str()
        .and_then(|s| s.strip_prefix(PRESET_ROOM_SCHEME))
    {
        let preset = crate::room::ShoeboxPreset::parse(name)?;
        return Ok(crate::room::RoomGeometry::from_shoebox_preset(preset));
    }
    crate::room::RoomGeometry::from_json_file(path)
}

/// SHA-256 of a file's bytes, streamed in 64 KiB blocks.
///
/// A `abras-profile/2` bundle records the digest of every asset it loads
/// (`head.sofa`, `head.head_mesh`, `room.json`), so the loader has to hash
/// exactly the bytes it will later read — no canonicalization, no metadata,
/// no trailing-newline normalisation. Streaming keeps a 200 MB SOFA from
/// costing 200 MB of resident memory.
pub fn file_sha256(path: &Path) -> Result<[u8; 32]> {
    use sha2::Digest as _;
    use std::io::Read as _;

    let mut file = std::fs::File::open(path)
        .map_err(|e| Error::msg(format!("cannot open {} for hashing: {e}", path.display())))?;
    let mut hasher = sha2::Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buf).map_err(|e| {
            Error::msg(format!("cannot read {} while hashing: {e}", path.display()))
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher.finalize().into())
}

/// The `--upmix-layout hoa7` path: stereo in, order-7 HOA decoded straight to
/// binaural L/R, the speaker bed and its renderer bypassed.
fn is_hoa_path(cfg: &RenderCfg, mask: u32) -> bool {
    cfg.upmix.enable && mask == MASK_STEREO && cfg.upmix.layout == UpmixLayout::Hoa7
}

/// The routing actually used: the explicit selection, or `Auto` under the
/// test-only sabotage leg.
fn effective_ambisonic_routing(cfg: &RenderCfg) -> AmbisonicRouting {
    if sabotage_ambisonic_routing() {
        AmbisonicRouting::Auto
    } else {
        cfg.ambisonic_routing
    }
}

/// True when the render selects a room: a `--room-json` file, or any preset
/// other than anechoic.
fn ambisonic_room_selected(cfg: &RenderCfg) -> bool {
    cfg.room_json.is_some() || cfg.plus.room_preset != RoomPreset::Anechoic
}

/// The warning a selected room requires on a 2.0 input with the bed upmixer off.
///
/// Plus passes a `MASK_STEREO` input through untouched (`plus.rs`
/// `Renderer::process`), and the render builds the bed upmixer only when
/// `--upmix` is on for a stereo mask, so a non-anechoic `--room` /
/// `--room-json` selection is inert on the most common source unless the
/// 2.0 -> bed upmixer runs first. Say so on the plan's shared warnings channel
/// instead of accepting the flag silently.
///
/// `--upmix-layout hoa7` is a different conflict: it is the anechoic order-7
/// binaural engine, it never runs the Plus room renderer, and
/// `check_upmix_mode` refuses the pair at render time on the 2.0 source where
/// the engine would run. The "pass --upmix" advice would walk the operator
/// straight into that refusal, so the HOA layout gets its own text naming the
/// real conflict (whether or not `--upmix` is on).
///
/// The HOA engine is 2.0-only, so the advice has to be mask-aware: on a
/// multi-channel source the layout is inert (the room renders from the input's
/// own bed) and there is no refusal, so telling the operator to add `--upmix`
/// would be advice the render cannot follow. `None` for a multi-channel source
/// without the HOA layout (it renders its room), an anechoic plan, and the
/// planar layouts with `--upmix` on.
fn room_needs_bed_warning(cfg: &RenderCfg, mask: u32, channels: usize) -> Option<String> {
    if sabotage_room_stereo_warn() {
        // Wrong pick: accept the inert room silently, the pre-fix behavior.
        return None;
    }
    if !ambisonic_room_selected(cfg) {
        return None;
    }
    // The sabotage leg falls through to the pre-fix "pass --upmix" text below.
    if cfg.upmix.layout == UpmixLayout::Hoa7 && !sabotage_room_hoa_warn() {
        if mask == MASK_STEREO {
            return Some(
                "a room is selected with --upmix-layout hoa7: hoa7 is the anechoic order-7 \
                 binaural path and does not run the Plus room renderer, so the render refuses \
                 this pair; choose --upmix-layout 7.1.4 (or 9.1.6) with --upmix to render the \
                 room, or drop the room"
                    .to_string(),
            );
        }
        return Some(format!(
            "a room is selected with --upmix-layout hoa7 on a {channels}-channel source: \
             hoa7 is the anechoic order-7 binaural path and runs only on a 2.0 source with \
             --upmix, so it never runs here and the room renders from the input's own bed; \
             name that bed with --upmix-layout 7.1.4 (or 9.1.6), or drop --upmix-layout hoa7"
        ));
    }
    if mask != MASK_STEREO || cfg.upmix.enable {
        return None;
    }
    Some(
        "a room is selected but the input is 2.0 and --upmix is off: Plus passes a stereo \
         input through untouched, so the room never renders; pass --upmix to render it \
         (the default legacy mode builds the 7.1 bed)"
            .to_string(),
    )
}

/// The warning an inert `--upmix-layout hoa7` requires.
///
/// `hoa7` names the order-7 binaural engine, and [`is_hoa_path`] selects it
/// only on a 2.0 source with `--upmix` on. Without the enable flag the layout
/// is parsed and ignored and the speaker bed renders; say so instead of
/// dropping the selection silently. The planar layouts are deliberately not
/// warned about: they are recorded on every Easy Mode plan with the upmixer
/// off by design, and the plan reason already states that they are inert.
///
/// The advice must be mask-aware for the same reason: on a multi-channel
/// source `--upmix` never runs, so "pass --upmix" is advice the render cannot
/// follow. Say that the HOA path needs a 2.0 source instead.
fn hoa_layout_without_upmix_warning(cfg: &RenderCfg, mask: u32, channels: usize) -> Option<String> {
    if sabotage_upmix_hoa_without_enable_warn() {
        // Wrong pick: accept the inert HOA layout silently, the pre-fix behavior.
        return None;
    }
    if cfg.upmix.enable || cfg.upmix.layout != UpmixLayout::Hoa7 {
        return None;
    }
    if mask != MASK_STEREO {
        return Some(format!(
            "--upmix-layout hoa7 selects the order-7 binaural engine, which runs only on a \
             2.0 source with --upmix; this {channels}-channel source keeps its own bed and \
             the layout never runs — drop --upmix-layout hoa7"
        ));
    }
    Some(
        "--upmix-layout hoa7 selects the order-7 binaural engine, but --upmix is off, so the \
         layout never runs and the speaker bed is rendered; pass --upmix (with an anechoic \
         room) for the HOA path"
            .to_string(),
    )
}

/// The warning a requested bed upmix requires on a source that already has a bed.
///
/// The render gates the upmixer on `upmix_enable && mask == MASK_STEREO`
/// (`pipeline.rs`, `upmix_active`); on a multi-channel source the upmixer never
/// runs and the input's own channels are rendered, so `--upmix` is inert. Say
/// so on the plan's warnings channel instead of dropping the request silently.
/// `None` for a 2.0 source (the upmixer runs) and with `--upmix` off; the
/// `--input-ambisonic` path never reaches this helper (`plan_ambisonic_file`
/// refuses `--upmix` itself).
fn upmix_needs_stereo_warning(cfg: &RenderCfg, mask: u32, channels: usize) -> Option<String> {
    if sabotage_upmix_nonstereo_warn() {
        // Wrong pick: accept the skipped upmixer silently, the pre-fix behavior.
        return None;
    }
    if !cfg.upmix.enable || mask == MASK_STEREO {
        return None;
    }
    Some(format!(
        "the input is {channels} channels: --upmix builds its bed only from a 2.0 stereo input, \
         so the upmixer is skipped and the input's own bed is rendered; drop --upmix (or supply \
         a 2.0 source)"
    ))
}

/// True when a `--input-ambisonic` render decodes the bus to a speaker bed and
/// runs the Plus renderer instead of the direct anechoic MagLS decode.
///
/// [`AmbisonicRouting::Auto`] keeps the historical rule (a room selects the
/// bed); [`AmbisonicRouting::Hoa7Binaural`] never builds a bed;
/// [`AmbisonicRouting::BedAuto`] always builds one, room or not.
/// `ABRAS_SABOTAGE_AMBISONIC_ROOM` forces the old anechoic decode so the room
/// end-to-end test can be shown red.
fn ambisonic_bed_active(cfg: &RenderCfg) -> bool {
    cfg.input_ambisonic
        && !sabotage_ambisonic_room()
        && match effective_ambisonic_routing(cfg) {
            AmbisonicRouting::Auto => ambisonic_room_selected(cfg),
            AmbisonicRouting::Hoa7Binaural => false,
            AmbisonicRouting::BedAuto => true,
        }
}

/// Refuse a routing/room pair the render cannot honour. The one rule: the
/// anechoic binaural routing has no bed and no Plus renderer, so selecting a
/// room with it must fail instead of silently dropping the room.
fn check_ambisonic_routing(cfg: &RenderCfg) -> Result<()> {
    if !cfg.input_ambisonic {
        return Ok(());
    }
    if effective_ambisonic_routing(cfg) == AmbisonicRouting::Hoa7Binaural
        && ambisonic_room_selected(cfg)
    {
        return Err(Error::msg(
            "--ambisonic-routing hoa7 is the anechoic order-7 binaural decode and does not \
             run the Plus room renderer; drop --room/--room-json, or choose \
             --ambisonic-routing bed-auto for a room render",
        ));
    }
    Ok(())
}

/// The speaker bed a bed-routed `--input-ambisonic` render decodes into: the
/// `--upmix-layout` target (`7.1.4` by default, `9.1.6` optional). `hoa7`
/// names no bed at all, so that combination is refused here rather than
/// silently rendered anechoic, which is the one thing this path must not do.
fn ambisonic_bed_mask(cfg: &RenderCfg) -> Result<u32> {
    match cfg.upmix.layout {
        UpmixLayout::Surround714 => Ok(crate::dsp::MASK_7_1_4),
        UpmixLayout::Surround916 => Ok(crate::dsp::MASK_9_1_6),
        UpmixLayout::Hoa7 => Err(Error::msg(
            "--input-ambisonic on the bed routing needs a speaker bed to render into; \
             --upmix-layout hoa7 names no bed (it is the anechoic binaural decode) — \
             pass --upmix-layout 7.1.4 or 9.1.6, or choose --ambisonic-routing hoa7 \
             for the anechoic render",
        )),
    }
}

/// The planar upmix beds carry height channels; this is where the `hoa7` path's
/// own preconditions are checked before any child process exists.
fn check_upmix_mode(cfg: &RenderCfg, mask: u32) -> Result<()> {
    // `hoa7` is its own binaural engine: it emits no speaker bed. It is
    // anechoic only — a room render keeps the bed upmix + LateHoaBus path, and
    // the two renderers never run together. A `--head-mesh` is consumed: it
    // supplies the BEM head for the HOA MagLS decoder (see
    // `hoa_binaural_decoder`).
    if is_hoa_path(cfg, mask) {
        if cfg.upmix.mode == UpmixMode::Legacy {
            return Err(Error::msg(
                "--upmix-layout hoa7 is the non-legacy order-7 binaural path; the legacy \
                 engine emits a 7.1 bed and ignores the layout — pass --upmix-mode exact-itu",
            ));
        }
        if cfg.plus.room_preset != RoomPreset::Anechoic || cfg.room_json.is_some() {
            return Err(Error::msg(
                "upmix layout hoa7 is the anechoic binaural path and does not run the Plus \
                 room renderer (the --room path is the bed upmix + LateHoaBus); drop --room/\
                 --room-json, or choose --upmix-layout 7.1.4/9.1.6 for a room render",
            ));
        }
        return Ok(());
    }
    Ok(())
}

/// Build the MagLS decoder for the `hoa7` binaural path.
///
/// Without `--head-mesh` it is the Snowman model, exactly as before. With a
/// mesh, the FMM-BEM solver is built once from the scanned head and the decoder
/// is sampled from its reciprocal HRTFs at the order-7 quadrature nodes
/// ([`crate::plus::magls_decoder_from_bem_head`]). The mesh is the
/// personalization the user asked for, so a mesh the solver rejects is an
/// error, not a silent Snowman fallback. `new_with_cuda` already falls back to
/// the CPU solid-angle assembly (and records `bem-solid-angle`) when the GPU
/// assembly fails, so a `--cuda` request changes only where the BEM solves run.
fn hoa_binaural_decoder(
    freqs: &[f64],
    head_mesh: Option<&TriangleMesh>,
    measured: Option<&MeasuredHead>,
    use_cuda: bool,
) -> Result<MagLsDecoder> {
    // A measured SOFA set (`--sofa`) wins over every synthesized head; it is
    // pre-validated in `MeasuredHead::load`, so this only re-reports the error.
    if let Some(head) = measured {
        return head
            .decoder(freqs)
            .map_err(|e| Error::msg(format!("--sofa: {e}")));
    }
    let Some(mesh) = head_mesh else {
        return Ok(MagLsDecoder::build(
            freqs,
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        ));
    };
    let solver = FmmBemSolver::new_with_cuda(mesh, use_cuda).map_err(|err| {
        Error::msg(format!(
            "--head-mesh: the FMM-BEM solver rejected the head mesh ({err}); the hoa7 \
             decoder cannot be personalized — fix the mesh or drop --head-mesh"
        ))
    })?;
    crate::plus::magls_decoder_from_bem_head(&solver, freqs, 2.0, 343.0, use_cuda).map_err(
        |refusal| {
            Error::msg(format!(
                "--head-mesh: {refusal}; the hoa7 decoder cannot personalize this mesh — \
                 remesh or drop --head-mesh"
            ))
        },
    )
}

/// Highest plugin-reported OAMD object id [`ObjectHoaRenderer`] will key a
/// ring on.
///
/// The ring index is the object id from the bridge, and each ring costs one
/// `n_fft` block of f64 (16 KiB at 48 kHz, 32 KiB at 96 kHz). Dolby Atmos
/// carries at most 118 objects, so 1024 leaves ~8x headroom while capping the
/// worst-case ring memory at 16 MiB (48 kHz) or 32 MiB (96 kHz). Anything
/// above is refused before allocation: the pre-fix
/// `rings.resize_with(channel + 1)` on an unvalidated id such as
/// `0xFFFF_FFFF` would ask for billions of rings, a multi-gigabyte allocation
/// driven by a single malformed metadata field.
pub const MAX_OBJECT_CHANNEL: usize = 1024;

/// One OAMD object for [`ObjectHoaRenderer::process`].
#[derive(Clone, Copy, Debug)]
pub struct ObjectHoaSource<'a> {
    /// Decoder channel carrying this object's audio.
    pub channel: usize,
    /// Mono object audio at the renderer's sample rate, `[-1, 1]`.
    pub samples: &'a [f64],
    /// Internal direction (0 = front, `+` = left), as `abras-pan` reports it.
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    /// OAMD gain in dB, applied as exactly `10^(dB/20)` (the `pan_object` law).
    pub gain_db: f64,
}

/// Anechoic object renderer: OAMD object → order-7 HOA → MagLS binaural.
///
/// Each object's mono signal is analysed on the same STFT grid as
/// [`HoaBinauralRenderer`] (`n_fft = 2048 * sr_scale`, hop `n_fft/4`,
/// sqrt-Hann COLA window). Per hop every object's spectrum is SH-encoded at
/// its own direction ([`crate::hoa::eval_sh_order7`], ACN/N3D) and scaled by
/// its OAMD gain; the 64 HOA channels are summed and decoded to L/R with the
/// same [`MagLsDecoder`] the `--upmix-layout hoa7` path uses. No speaker bed
/// and no panner is involved, so no 12/16-speaker quantization.
///
/// Bounded v1: anechoic only; object spread (`size != 0`) is the caller's
/// refusal; positions apply at the next hop; the output carries the STFT
/// latency (see [`Self::latency_samples`]) and is longer than the input by
/// exactly that latency.
pub struct ObjectHoaRenderer {
    n_fft: usize,
    hop: usize,
    nb: usize,
    sample_rate: u32,
    win: Vec<f64>,
    plan: FftPlan,
    decoder: MagLsDecoder,
    /// Per decoder-channel input ring, `n_fft` samples; grown on first use.
    rings: Vec<Vec<f64>>,
    /// Last `(azimuth_deg, elevation_deg, gain_db)` fed on each ring, so
    /// [`Self::flush`] analyses the buffered tail with the right direction.
    dirs: Vec<(f64, f64, f64)>,
    /// Summed order-7 HOA spectrum, `[bin][acn]`, cleared each hop.
    hoa: Vec<[Complex; HOA_CH]>,
    fft_scratch: Vec<Complex>,
    frame_buf: Vec<f64>,
    spec: Vec<Complex>,
    dec_spec_l: Vec<Complex>,
    dec_spec_r: Vec<Complex>,
    out_frame: Vec<f64>,
    ola_l: Vec<f64>,
    ola_r: Vec<f64>,
    fill: usize,
    fed: usize,
    emitted: usize,
}

impl ObjectHoaRenderer {
    /// Build the renderer at `sample_rate`. `head_mesh` and `measured` feed the
    /// same [`hoa_binaural_decoder`] as the `--upmix-layout hoa7` path; the
    /// decoder is built on [`HoaBinauralRenderer::bin_frequencies`].
    pub fn new(
        sample_rate: u32,
        head_mesh: Option<&TriangleMesh>,
        measured: Option<&MeasuredHead>,
        use_cuda: bool,
    ) -> Result<Self> {
        let n_fft = HoaBinauralRenderer::n_fft(sample_rate);
        let hop = HoaBinauralRenderer::hop(sample_rate);
        let freqs = HoaBinauralRenderer::bin_frequencies(sample_rate);
        let decoder = hoa_binaural_decoder(&freqs, head_mesh, measured, use_cuda)?;
        let nb = freqs.len();
        Ok(Self {
            n_fft,
            hop,
            nb,
            sample_rate,
            win: crate::stn::sqrt_hann_cola_window(n_fft),
            plan: FftPlan::new(n_fft),
            decoder,
            rings: Vec::new(),
            dirs: Vec::new(),
            hoa: vec![[Complex::ZERO; HOA_CH]; nb],
            fft_scratch: vec![Complex::ZERO; n_fft],
            frame_buf: vec![0.0; n_fft],
            spec: vec![Complex::ZERO; nb],
            dec_spec_l: vec![Complex::ZERO; nb],
            dec_spec_r: vec![Complex::ZERO; nb],
            out_frame: vec![0.0; n_fft],
            ola_l: vec![0.0; n_fft],
            ola_r: vec![0.0; n_fft],
            fill: 0,
            fed: 0,
            emitted: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Total algorithmic latency in samples: the STFT OLA (`n_fft - hop`) plus
    /// the MagLS decoder's baked bulk delay (128 on the hoa7 grid); the
    /// rendered output is `fed_samples + latency_samples`.
    pub fn latency_samples(&self) -> usize {
        self.n_fft - self.hop + self.decoder.latency_samples()
    }

    /// The identity-pose MagLS decoder the HOA stream is decoded with.
    pub fn decoder(&self) -> &MagLsDecoder {
        &self.decoder
    }

    /// Render one block of objects, appending binaural hop blocks to `out_l`
    /// and `out_r`. Every source's `samples` slice must have the same length;
    /// object state (direction, gain) applies from the next hop boundary.
    pub fn process(
        &mut self,
        sources: &[ObjectHoaSource<'_>],
        out_l: &mut Vec<f64>,
        out_r: &mut Vec<f64>,
    ) -> Result<()> {
        if sources.is_empty() {
            return Ok(());
        }
        let len = sources[0].samples.len();
        if let Some(bad) = sources.iter().find(|s| s.samples.len() != len) {
            return Err(Error::msg(format!(
                "object channel {} carries {} samples, but channel {} carries {len}; \
                 one block must cover the same span on every object",
                bad.channel,
                bad.samples.len(),
                sources[0].channel
            )));
        }
        // The ring key is a plugin-reported OAMD object id, not an index this
        // crate controls. Refuse any id above the documented bound before
        // touching `rings` — a malformed id must not become an allocation.
        if !sabotage_hoa_ring_unbounded()
            && let Some(bad) = sources.iter().find(|s| s.channel > MAX_OBJECT_CHANNEL)
        {
            return Err(Error::ObjectChannelOutOfRange {
                channel: bad.channel,
                max: MAX_OBJECT_CHANNEL,
            });
        }
        let mut channels: Vec<usize> = Vec::with_capacity(sources.len());
        for source in sources {
            if source.channel >= self.rings.len() {
                self.rings
                    .resize_with(source.channel + 1, || vec![0.0; self.n_fft]);
                self.dirs.resize(source.channel + 1, (0.0, 0.0, 0.0));
            }
            self.dirs[source.channel] = (source.azimuth_deg, source.elevation_deg, source.gain_db);
            if !channels.contains(&source.channel) {
                channels.push(source.channel);
            }
        }
        channels.sort_unstable();
        self.fed += len;
        let write_start = self.n_fft - self.hop;
        let mut idx = 0;
        while idx < len {
            let take = (self.hop - self.fill).min(len - idx);
            let dst = write_start + self.fill;
            for source in sources {
                self.rings[source.channel][dst..dst + take]
                    .copy_from_slice(&source.samples[idx..idx + take]);
            }
            self.fill += take;
            idx += take;
            if self.fill == self.hop {
                // A channel can own audio in this hop without appearing in the
                // block that completes it: a source that stops mid-hop leaves
                // its samples in the ring. Encode every ring that carries any
                // non-zero content, not only the channels named by this call.
                let encode: Vec<usize> = if sabotage_object_hoa_tail_drop() {
                    channels.clone()
                } else {
                    (0..self.rings.len())
                        .filter(|&c| self.rings[c].iter().any(|&v| v != 0.0))
                        .collect()
                };
                self.process_hop(&encode, out_l, out_r);
                for ring in &mut self.rings {
                    ring.copy_within(self.hop.., 0);
                    ring[self.n_fft - self.hop..].fill(0.0);
                }
                self.fill = 0;
            }
        }
        Ok(())
    }

    /// Flush the buffered STFT tail so the output is `fed_samples + latency`,
    /// analysing the last ring content with each object's last direction.
    pub fn flush(&mut self, out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        let target = self.fed + self.latency_samples();
        if self.emitted >= target {
            return;
        }
        let channels: Vec<usize> = (0..self.rings.len()).collect();
        let saved_fed = self.fed;
        let need = self.latency_samples() + self.hop;
        let write_start = self.n_fft - self.hop;
        let mut idx = 0;
        while idx < need {
            let take = (self.hop - self.fill).min(need - idx);
            let dst = write_start + self.fill;
            for ring in &mut self.rings {
                ring[dst..dst + take].fill(0.0);
            }
            self.fill += take;
            idx += take;
            if self.fill == self.hop {
                self.process_hop(&channels, out_l, out_r);
                for ring in &mut self.rings {
                    ring.copy_within(self.hop.., 0);
                    ring[self.n_fft - self.hop..].fill(0.0);
                }
                self.fill = 0;
            }
        }
        self.fed = saved_fed;
        let over = self.emitted.saturating_sub(target);
        if over > 0 {
            out_l.truncate(out_l.len() - over);
            out_r.truncate(out_r.len() - over);
            self.emitted = target;
        }
    }

    /// Analyse one hop of every active channel into the summed order-7 HOA
    /// spectrum, decode it, and overlap-add the binaural output.
    fn process_hop(&mut self, channels: &[usize], out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        self.hoa.fill([Complex::ZERO; HOA_CH]);
        for &channel in channels {
            let (azimuth_deg, elevation_deg, gain_db) = self.dirs[channel];
            let gain = 10f64.powf(gain_db / 20.0);
            if !gain.is_finite() {
                continue;
            }
            let mut y =
                crate::hoa::eval_sh_order7(azimuth_deg.to_radians(), elevation_deg.to_radians());
            // SABOTAGE (env-gated, test-only): flip the SH encoding sign. The
            // single-object reference test must fail under this, proving it
            // discriminates the encode-and-sum HOA construction.
            if sabotage_object_hoa_sign() {
                for c in y.iter_mut() {
                    *c = -*c;
                }
            }
            for i in 0..self.n_fft {
                self.frame_buf[i] = self.rings[channel][i] * self.win[i];
            }
            self.plan
                .rfft(&self.frame_buf, &mut self.fft_scratch, &mut self.spec);
            for k in 0..self.nb {
                let x = self.spec[k].scale(gain);
                let bin = &mut self.hoa[k];
                for c in 0..HOA_CH {
                    let yc = y[c];
                    if yc != 0.0 {
                        bin[c] = bin[c].add(x.scale(yc));
                    }
                }
            }
        }
        for k in 0..self.nb {
            let mut l = Complex::ZERO;
            let mut r = Complex::ZERO;
            let bin = &self.hoa[k];
            for c in 0..HOA_CH {
                let v = bin[c];
                if v != Complex::ZERO {
                    l = l.add(self.decoder.dec_l[k][c].mul(v));
                    r = r.add(self.decoder.dec_r[k][c].mul(v));
                }
            }
            self.dec_spec_l[k] = l;
            self.dec_spec_r[k] = r;
        }
        self.plan
            .irfft(&self.dec_spec_l, &mut self.fft_scratch, &mut self.out_frame);
        for i in 0..self.n_fft {
            self.ola_l[i] += self.out_frame[i] * self.win[i];
        }
        self.plan
            .irfft(&self.dec_spec_r, &mut self.fft_scratch, &mut self.out_frame);
        for i in 0..self.n_fft {
            self.ola_r[i] += self.out_frame[i] * self.win[i];
        }
        out_l.extend_from_slice(&self.ola_l[..self.hop]);
        out_r.extend_from_slice(&self.ola_r[..self.hop]);
        self.emitted += self.hop;
        for ola in [&mut self.ola_l, &mut self.ola_r] {
            ola.copy_within(self.hop.., 0);
            ola[self.n_fft - self.hop..].fill(0.0);
        }
    }
}

/// The decode/DSP/encode geometry for one file.
///
/// A zero block is a configuration error, not a request for the smallest block.
/// The old code clamped it to one frame and the pipeline paid its per-block cost
/// once per sample: a one-second 44.1 kHz file became 44,100 blocks. Only the
/// upper bounds are clamped, and those bound memory, not the schedule.
fn stage_geometry(block: usize, queue_blocks: usize) -> Result<(usize, usize)> {
    // SABOTAGE (env-gated, test-only): restore the silent clamp so the refusal
    // test can be shown red and the one-frame-per-block pathology reproduced.
    if sabotage_zero_geometry() {
        return Ok((block.clamp(1, 1 << 20), queue_blocks.clamp(1, 4096)));
    }
    if block == 0 {
        return Err(Error::msg(
            "render block must be at least one frame (got 0); zero is not a \
             request for a one-frame block",
        ));
    }
    if queue_blocks == 0 {
        return Err(Error::msg(
            "render queue_blocks must be at least one block (got 0)",
        ));
    }
    Ok((block.min(1 << 20), queue_blocks.min(4096)))
}

/// The mastering tail shared by the file render and the live daemon.
///
/// The file render's chain is `enhance -> unmask -> VBE -> Retinex -> limiter`;
/// the daemon (`abras-pipewire::run`) runs the same two last coloration stages
/// between its unmasker and its limiter. Constructing them here is what keeps
/// the live chain and the file on the same predicates, the same order and the
/// same latency accounting; the daemon's `Processors` holds one of these
/// instead of calling `VbeStereo::new`/`RetinexProcessor::new` itself.
///
/// An inactive block is a bit-exact bypass: no stage exists, `process` is a
/// no-op, `flush` is empty and `latency_samples` is zero.
#[derive(Default)]
pub struct MasteringTail {
    vbe: Option<VbeStereo>,
    retinex: Option<RetinexProcessor>,
}

impl MasteringTail {
    /// Build the tail from the same [`RenderCfg`] the file render uses.
    /// Callers validate the config first (`RenderCfg::vbe.validate`,
    /// `RenderCfg::retinex.validate`); construction itself cannot fail except
    /// through [`VbeStereo::new`]'s own validation.
    pub fn from_config(cfg: &RenderCfg, sample_rate: u32) -> Result<Self> {
        Self::from_parts(
            cfg.vbe.is_active().then_some(cfg.vbe),
            cfg.retinex.is_active().then_some(cfg.retinex),
            sample_rate,
        )
    }

    /// Build from already-selected blocks (the daemon's retained profile
    /// bundle); `None` is a bypass.
    pub fn from_parts(
        vbe: Option<crate::vbe::VbeCfg>,
        retinex: Option<crate::retinex::RetinexCfg>,
        sample_rate: u32,
    ) -> Result<Self> {
        let vbe = match vbe {
            Some(cfg) => Some(
                VbeStereo::new(cfg, sample_rate).map_err(|e| Error::msg(format!("vbe: {e}")))?,
            ),
            None => None,
        };
        Ok(Self {
            vbe,
            retinex: retinex.map(|cfg| RetinexProcessor::new(sample_rate, cfg)),
        })
    }

    /// True when at least one stage exists (the off path is then a bit-exact
    /// bypass of the whole tail).
    pub fn is_engaged(&self) -> bool {
        self.vbe.is_some() || self.retinex.is_some()
    }

    /// Latency the tail adds to the published capture-to-output total: VBE is
    /// causal and memoryless; Retinex adds exactly one sample when engaged.
    pub fn latency_samples(&self) -> usize {
        self.retinex
            .as_ref()
            .map_or(0, RetinexProcessor::latency_samples)
    }

    /// Process one stereo block in place: VBE first, then Retinex.
    pub fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        if let Some(v) = self.vbe.as_mut() {
            v.process(left, right);
        }
        if let Some(rx) = self.retinex.as_mut() {
            rx.process(left, right);
        }
    }

    /// Drain the Retinex output stage's one-sample tail at end of stream
    /// (empty when the stage is off).
    pub fn flush(&mut self) -> (Vec<f64>, Vec<f64>) {
        match self.retinex.as_mut() {
            Some(rx) => rx.flush(),
            None => (Vec::new(), Vec::new()),
        }
    }

    /// `vbe <lat> samples (.. ms); retinex <lat> samples (.. ms)` for the run
    /// report, in application order.
    pub fn summary(&self, sample_rate: u32) -> String {
        let ms = |samples: usize| 1000.0 * samples as f64 / f64::from(sample_rate);
        let mut parts = Vec::new();
        if let Some(v) = self.vbe.as_ref() {
            let latency = v.latency_samples();
            parts.push(format!("vbe {latency} samples ({:.3} ms)", ms(latency)));
        }
        if let Some(rx) = self.retinex.as_ref() {
            let latency = rx.latency_samples();
            parts.push(format!("retinex {latency} samples ({:.3} ms)", ms(latency)));
        }
        parts.join("; ")
    }

    /// Test seam for `ABRAS_SABOTAGE_VBE_WIRING`/`ABRAS_SABOTAGE_RETINEX_WIRING`.
    /// The readers return false outside `cfg(test)`, so the calls are a no-op.
    pub(crate) fn drop_vbe(&mut self) {
        self.vbe = None;
    }

    pub(crate) fn drop_retinex(&mut self) {
        self.retinex = None;
    }
}

pub fn render_file(src: &Path, dst: &Path, cfg: &RenderCfg, opts: &RenderOpts) -> Result<Report> {
    let started = Instant::now();
    let mut warnings = Vec::new();
    // Disjoint wall-clock buckets for this render's thread; see [`StageSeconds`]. Every
    // `timed!` site measures a real pipeline step, never an estimate: the input probe and
    // decode-thread waits, asset construction, the renderer calls in the DSP loop, the
    // mastering/limiter chain, and the encoder hand-off and join.
    let mut stages = StageSeconds::default();
    macro_rules! timed {
        ($field:ident, $e:expr) => {{
            let __stage_started = Instant::now();
            let __stage_value = $e;
            stages.$field += __stage_started.elapsed().as_secs_f64();
            __stage_value
        }};
    }

    let to_disk = !cfg.out.format.is_null();
    if to_disk {
        // Checked first and unconditionally: `--force` must never be able to
        // truncate the input while its own output is being written.
        if crate::util::same_file(src, dst) {
            return Err(Error::SameFile(src.to_path_buf()));
        }
        if dst.exists() && !cfg.out.overwrite {
            return Err(Error::Exists(dst.to_path_buf()));
        }
        if let Some(parent) = dst.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Everything below writes to a staging sibling and the destination appears only at the
    // end, once. Writing the destination directly meant a cancelled or failed render had to
    // be *undone* by deleting it, and that delete races the operating system: on Windows a
    // cancelled batch left a 46-byte FLAC in the output directory -- `fLaC`, one STREAMINFO,
    // no audio -- where the identical code looked clean on Linux, because an unlink that
    // arrives while the killed child's file is still being released does not do what it says.
    // A path that was never created cannot be left behind, and pressing stop returns the
    // directory to exactly the state it was in.
    let staged = if to_disk {
        staging_path(dst)
    } else {
        dst.to_path_buf()
    };
    // Probing the input (`ffprobe`) is the first half of the decode stage.
    let plan = timed!(decode, plan_file(src, &staged, cfg, opts.tools, opts.caps)?);
    cfg.out.validate(opts.caps)?;
    if let Some(t) = &opts.tap {
        t.will_render(plan.working_rate);
    }
    let Plan {
        info,
        order,
        order_speakers,
        dsp_order,
        mask,
        channels,
        working_rate: work_rate,
        stage,
        chain,
        ir_info,
        warnings: plan_warnings,
        ..
    } = plan;
    warnings.extend(plan_warnings);

    // Tell a display tap which slots this render carries before the first block.
    // Meters only: nothing in the sample path reads this. The order is the bed
    // the DSP runs on, not the decoded input's order: a 2.0 source through the
    // 7.1.4 upmixer carries twelve slots, and that is what the display must draw.
    if let Some(t) = &opts.tap {
        t.will_render_order(&dsp_order);
    }

    // Rebuild raw OsString argument vectors so non-UTF-8 paths reach ffmpeg lossless.
    // The ambisonic bus has no input child at all: it is read from the file directly
    // and handed to the bus decoder as f64 samples.
    let in_args = if cfg.input_ambisonic {
        Vec::new()
    } else {
        input_args(cfg, &info, mask, src, ir_info.as_ref())?.0
    };
    let enc_args = output_args(cfg, work_rate, &staged, src, opts.caps)?;

    cfg.limiter
        .validate()
        .map_err(|e| Error::msg(format!("true-peak limiter: {e}")))?;
    cfg.plus
        .validate()
        .map_err(|e| Error::msg(format!("plus renderer: {e}")))?;
    cfg.upmix
        .validate()
        .map_err(|e| Error::msg(format!("upmix: {e}")))?;
    cfg.enhance
        .validate()
        .map_err(|e| Error::msg(format!("enhance: {e}")))?;
    // Refused with the other configuration checks, before any child process
    // exists: a zero block used to be clamped to one frame per block, which is
    // how a 1 s file cost 44,100 blocks.
    let (block, qblocks) = stage_geometry(cfg.block, cfg.queue_blocks)?;
    cfg.unmask
        .validate()
        .map_err(|e| Error::msg(format!("unmask: {e}")))?;
    cfg.vbe
        .validate(work_rate)
        .map_err(|e| Error::msg(format!("vbe: {e}")))?;
    cfg.retinex
        .validate()
        .map_err(|e| Error::msg(format!("retinex: {e}")))?;
    cfg.transducer_calibration
        .validate()
        .map_err(|e| Error::msg(format!("transducer calibration: {e}")))?;
    // Refuse an unwired mode before any child process exists: a refusal after
    // the encoder spawn would leave its staged file behind. `plan_file` runs
    // the same pure check, so a dry run already reports it.
    if !sabotage_upmix_check_late() {
        check_upmix_mode(cfg, mask)?;
    }
    // A fixed pose is folded into the hoa7 (or ambisonic-bus) MagLS weights once;
    // no other renderer reads it. Refuse a pose on any other path instead of
    // rendering as if it had been applied — the same stance as the `--sofa`
    // refusal below.
    if opts.pose.is_some() && !is_hoa_path(cfg, mask) && !cfg.input_ambisonic {
        return Err(Error::msg(
            "a fixed listener pose is only read by the order-7 HOA binaural path \
             (`--upmix-layout hoa7`); this render would ignore it — drop the pose, or \
             render with --upmix-layout hoa7",
        ));
    }

    // ---- measured SOFA head (`--sofa`) -------------------------------------------
    // Load before any child process exists: a bad or missing SOFA file must fail
    // the render without leaving a staged encoder file behind.
    if let (Some(sofa), Some(mesh)) = (&cfg.plus.sofa, &cfg.head_mesh) {
        return Err(Error::msg(format!(
            "--sofa ({}) and --head-mesh ({}) are mutually exclusive head models; drop one",
            sofa.display(),
            mesh.display()
        )));
    }
    let measured_head = match &cfg.plus.sofa {
        Some(path) => {
            let head = timed!(
                bem,
                MeasuredHead::load(
                    path,
                    work_rate,
                    cfg.plus.sofa_itd_radius_m,
                    cfg.plus.sofa_source_radius_m,
                    cfg.plus.masked_magls,
                )
                .map_err(|e| Error::msg(format!("--sofa {}: {e}", path.display())))?
            );
            eprintln!(
                "abras: measured SOFA head {} ({} Hz, max nearest-measurement spacing {:.1} deg)",
                path.display(),
                head.sample_rate(),
                head.max_nearest_spacing_deg()
            );
            Some(head)
        }
        None => None,
    };

    // ---- true peak, and the limiter that owns it -----------------------------------
    //
    // This sits after every stage that can move a sample and before the encoder, so the
    // reported dBTP is a property of the file on disk. Metering the input, or the
    // downmixer's output before the limiter touched it, would report a number the
    // delivered file does not have.
    // The render's mastering width, not the input bed's mask: the Plus renderer
    // delivers a binaural L/R pair, so that is what the limiter is sized for.
    let mut peak = timed!(master, PeakStage::new(cfg, work_rate, opts.tap.is_some())?);

    // ---- assets first, children second -----------------------------------
    //
    // Every constructor below can refuse the render (room JSON, head mesh, HOA
    // decoder). Build them before any child process exists or the encoder sink is
    // opened, so a bad asset fails without leaving a decoder, an encoder, or a
    // staged file behind.
    // Stage 2 — optional 2.0 -> 7.1 PAE upmixer, downmixer, and optional mastering stages
    // (shared-STN virtual bass + micro-detail, Moore-2016 ERB perceptual unmasking EQ).
    let upmix_active = cfg.upmix.enable && mask == MASK_STEREO;
    // `--upmix-layout hoa7`: the order-7 HOA encoder decodes L/R inside the hop
    // and the speaker renderer is bypassed entirely. `check_upmix_mode` refuses
    // a room on this path, so the only asset built here is the head mesh, which
    // supplies the BEM head for the HOA decoder.
    let hoa_active = is_hoa_path(cfg, mask);
    let bed_upmix_active = upmix_active && !hoa_active;
    let up_route = bed_upmix_active.then(|| upmix_route(cfg));
    // The same helper `plan_file` uses, so the plan's reported bed and the
    // renderer's mask cannot drift; the plan-versus-tap test pins the equality.
    let dsp_mask = effective_dsp_mask(cfg, mask);
    #[cfg(test)]
    LAST_DSP_MASK.with(|m| m.set(dsp_mask));
    let mut upmixer =
        bed_upmix_active.then(|| timed!(render, Upmixer::new(cfg.upmix.clone(), work_rate)));
    let custom_room = match &cfg.room_json {
        Some(path) => Some(timed!(room, resolve_room_spec(path).map_err(Error::msg)?)),
        None => None,
    };
    let custom_head_mesh = match &cfg.head_mesh {
        Some(path) => Some(timed!(bem, TriangleMesh::from_obj_file(path)?)),
        None => None,
    };
    let mut hoa = if hoa_active {
        let decoder = timed!(
            bem,
            hoa_binaural_decoder(
                &HoaBinauralRenderer::bin_frequencies(work_rate),
                custom_head_mesh.as_ref(),
                measured_head.as_ref(),
                cfg.plus.use_cuda,
            )?
        );
        Some(timed!(
            render,
            HoaBinauralRenderer::new(
                HoaUpmixCfg {
                    center_extract: cfg.upmix.center_extract,
                    stn_assist: cfg.upmix.stn_assist,
                },
                work_rate,
                decoder,
            )
        ))
    } else {
        None
    };
    if let (Some(h), Some(p)) = (hoa.as_mut(), opts.pose) {
        // One fold per pose update: a file render has exactly one update, so
        // this is the only `set_pose` call on the file path.
        h.set_pose(
            p.yaw_deg.to_radians(),
            p.pitch_deg.to_radians(),
            p.roll_deg.to_radians(),
        );
    }
    // ---- ambisonic bus input (`--input-ambisonic`) -----------------------------
    //
    // The bus is the pre-HRTF order-7 ACN/N3D signal: 64 channels at the stream's own
    // rate, unity, no head. Without a room it goes through the same
    // `hoa_binaural_decoder` head selection as `--upmix-layout hoa7` (measured SOFA >
    // BEM mesh > snowman) and straight into the mastering chain; the speaker
    // renderer, bed upmixer and room are not built at all. With a room the bus is
    // instead decoded to the selected speaker bed (mode matching + max-rE) and the
    // Plus renderer applies the room and the selected head once, in the render
    // pass. No gain or normalization runs before either decode — the samples enter
    // as `f32 -> f64` widening and nothing else.
    let ambisonic = cfg.input_ambisonic;
    // `plan_ambisonic_file` already picked this mode and populated `mask` /
    // `order_speakers` with the bed; `ambisonic_bed_mask` is re-derived here so a
    // plan/render disagreement is impossible.
    let bed_active = ambisonic_bed_active(cfg);
    let mut bed = if bed_active {
        Some(timed!(
            render,
            AmbisonicBedDecoder::new(cfg, mask, opts.pose)?
        ))
    } else {
        None
    };
    let mut bus = if ambisonic && !bed_active {
        let decoder = timed!(
            bem,
            hoa_binaural_decoder(
                &HoaBinauralRenderer::bin_frequencies(work_rate),
                custom_head_mesh.as_ref(),
                measured_head.as_ref(),
                cfg.plus.use_cuda,
            )?
        );
        Some(timed!(
            render,
            HoaBusDecoder::new(work_rate, decoder, opts.pose)
        ))
    } else {
        None
    };
    // SABOTAGE (env-gated, test-only): reproduce the old double-color chain — decode
    // the bus to stereo, then run that stereo through a second HOA binaural renderer.
    // The `render(bus) == decode(bus)` test must fail under it.
    let mut double_hrtf = if ambisonic && !bed_active && sabotage_hoa_input_double_hrtf() {
        let decoder = timed!(
            bem,
            hoa_binaural_decoder(
                &HoaBinauralRenderer::bin_frequencies(work_rate),
                custom_head_mesh.as_ref(),
                measured_head.as_ref(),
                cfg.plus.use_cuda,
            )?
        );
        Some(timed!(
            render,
            HoaBinauralRenderer::new(
                HoaUpmixCfg {
                    // A pure second HRTF pass: no center lock, no STN assist, so the
                    // sabotage differs from the correct path only by the extra decode.
                    center_extract: 0.0,
                    stn_assist: false,
                },
                work_rate,
                decoder,
            )
        ))
    } else {
        None
    };
    let room_selected = ambisonic_room_selected(cfg);
    let mut dsp = (!hoa_active && (!ambisonic || bed_active)).then(|| {
        // The kernel bank behind this call synthesizes the room IRs and the head HRTF
        // kernels in one cached step. Charge it to the room stage when a room is
        // selected, otherwise to the head/BEM stage; see [`StageSeconds`].
        let stage_started = Instant::now();
        let renderer = Renderer::new_with_assets_and_measured(
            cfg.renderer,
            cfg.plus.clone(),
            dsp_mask,
            work_rate,
            custom_room.as_ref(),
            custom_head_mesh.as_ref(),
            measured_head.as_ref(),
        );
        let secs = stage_started.elapsed().as_secs_f64();
        if room_selected {
            stages.room += secs;
        } else {
            stages.bem += secs;
        }
        renderer
    });
    let mut enhancer = cfg
        .enhance
        .is_enabled()
        .then(|| timed!(master, EnhanceProcessor::new(work_rate, cfg.enhance)));
    let mut unmasker = cfg
        .unmask
        .enable
        .then(|| timed!(master, UnmaskEq::new(cfg.unmask.clone(), work_rate)));
    // RBass-class virtual bass enhancement, after unmask and before the limiter,
    // then the multi-scale Retinex detail enhancer, last in the coloration chain:
    // its ADAA2 soft clipper is the output stage, so it sees everything enhance,
    // unmask and VBE produced and hands the result to the true-peak limiter.
    // Both stages are built through the shared [`MasteringTail`], the same type
    // the live daemon holds, so file and live construct identical stages from an
    // identical config. VBE's filters are causal with no delay line (latency
    // zero); Retinex engaged adds exactly one sample, which `flush()` drains.
    // The off path is a bit-exact bypass: no stage, no flush, zero latency.
    let mut mastering = timed!(master, MasteringTail::from_config(cfg, work_rate))?;
    // `ABRAS_SABOTAGE_VBE_WIRING=1` / `ABRAS_SABOTAGE_RETINEX_WIRING=1` drop
    // the corresponding stage even when the config engages it, so the "on"
    // render is byte-identical to the off render in the wiring tests. Both
    // readers return false outside `cfg(test)`.
    if sabotage_vbe_wiring() {
        mastering.drop_vbe();
    }
    if sabotage_retinex_wiring() {
        mastering.drop_retinex();
    }

    // The input child exists only for the ffmpeg paths; the ambisonic bus is read
    // from the file by `bus_stage`, so no decoder process is spawned at all.
    let mut producer = if cfg.input_ambisonic {
        None
    } else {
        Some(timed!(
            decode,
            Proc::spawn_reader("decode", &opts.tools.ffmpeg, &in_args)?
        ))
    };
    let mut consumer = timed!(write, EncoderSink::new(cfg, opts, &enc_args)?);
    // SABOTAGE (test-only): the pre-fix order, in which the upmix-mode refusal
    // ran only after the encoder sink (and, above, the decoder child) existed.
    // The room×hoa7 spawn-order test must find this refusal late.
    if sabotage_upmix_check_late() {
        check_upmix_mode(cfg, mask)?;
    }

    // ---- three concurrent stages, one file -------------------------------
    //
    // Decode, DSP and encode run at the same time; the file costs the *slowest*
    // stage rather than the sum of all three. The DSP is still exactly one thread
    // walking one contiguous block sequence, so the recursive filter state is
    // unchanged and the output is what a single-threaded render would produce.
    let (dec_tx, dec_rx) = crate::stage::stage::<Decoded>(qblocks);
    let (enc_tx, enc_rx) = crate::stage::stage::<Encoded>(qblocks);
    let bytes_out = Arc::new(AtomicU64::new(0));
    let aborted = Arc::new(AtomicBool::new(false));

    let reader = if cfg.input_ambisonic {
        let src_path = src.to_path_buf();
        std::thread::Builder::new()
            .name("abras-decode".into())
            .spawn({
                let cancel = opts.cancel.clone();
                move || bus_stage(&src_path, &dec_tx, channels, block, cancel)
            })
            .map_err(Error::Io)?
    } else {
        let mut producer = producer
            .take()
            .expect("the ffmpeg producer exists off the ambisonic path");
        std::thread::Builder::new()
            .name("abras-decode".into())
            .spawn({
                let cancel = opts.cancel.clone();
                move || decode_stage(&mut producer, &dec_tx, channels, block, cancel)
            })
            .map_err(Error::Io)?
    };
    let writer = std::thread::Builder::new()
        .name("abras-encode".into())
        .spawn({
            let cancel = opts.cancel.clone();
            let abort = aborted.clone();
            let bytes = bytes_out.clone();
            let hasher = cfg.sha256.then(Sha256::new);
            move || encode_stage(&mut consumer, &enc_rx, hasher, &bytes, abort, cancel)
        })
        .map_err(Error::Io)?;

    // Reused across the whole file: one allocation, no per-block allocator churn
    // on a path that is supposed to stay ahead of a live device.
    let mut inter = vec![0f64; block * channels];
    let mut planar: [Vec<f64>; SLOTS] = std::array::from_fn(|_| Vec::with_capacity(block));
    let n_feeds = bed.as_ref().map_or(0, |b| b.slots.len());
    let mut bed_planar: Vec<Vec<f64>> = (0..n_feeds).map(|_| Vec::with_capacity(block)).collect();
    let n_up = upmixer.as_ref().map_or(0, |u| u.out_channels());
    let mut up_planar: Vec<Vec<f64>> = (0..n_up).map(|_| Vec::new()).collect();
    let mut hoa_planar: Vec<Vec<f64>> = (0..if hoa_active { 2 } else { 0 })
        .map(|_| Vec::new())
        .collect();
    // SABOTAGE (test-only) second-HRTF pass buffers; empty unless the leg is armed.
    let mut dbl_planar: Vec<Vec<f64>> = (0..if double_hrtf.is_some() { 2 } else { 0 })
        .map(|_| Vec::new())
        .collect();
    let mut out_l = vec![0f64; block];
    let mut out_r = vec![0f64; block];
    let mut unm_l = Vec::new();
    let mut unm_r = Vec::new();
    let mut frames: u64 = 0;
    let mut decoded_in: u64 = 0;
    let mut pipe_bytes_in: u64 = 0;
    // Rounds/dithers onto the 24-bit grid (or 16-bit grid for Wannamaker psychoacoustic
    // noise shaping) after the meter, where ffmpeg would otherwise truncate (`OutCfg::in_app_quantize`).
    let mut grid = if cfg.out.in_app_quantize(work_rate) {
        PcmQuantizer::new(cfg.out.depth, cfg.out.dither, work_rate)
    } else {
        None
    };
    // Which slot each interleaved column belongs to. Heights map to slots
    // 12..17 by their WFX bit position, exactly like the bed channels.
    let slots: Vec<usize> = order_speakers
        .iter()
        .map(|s| crate::dsp::slot_of(s.bit()))
        .collect();
    // Stop everything, join the peers, then report. Every exit from this loop
    // goes through here, so no path can leave a child process or a thread behind.
    macro_rules! bail {
        ($err:expr) => {{
            aborted.store(true, Ordering::Relaxed);
            // Unblocks the decoder (its next send fails, so it kills ffmpeg) and
            // the encoder (which aborts instead of finalising a partial file).
            dec_rx.close();
            enc_tx.close();
            let (rd, wr) = join_stages(reader, writer);
            let _ = rd.result;
            let _ = wr.result;
            if to_disk {
                // Retried, not trusted: the child was killed and waited on, which is the
                // precondition, and the operating system still needs its moment on Windows.
                discard_staged(&staged);
            }
            return Err($err);
        }};
    }

    // Helper: route a finished stereo block through peak -> tap -> grid -> encode.
    // Returns `Ok(true)` if sent, `Ok(false)` if encoder closed, or `Err(NonFinite)`.
    macro_rules! ship_stereo {
        ($l:expr, $r:expr, $tap_refs:expr) => {{
            let ls: &mut [f64] = $l;
            let rs: &mut [f64] = $r;
            let m = ls.len();
            if m > 0 {
                // `ABRAS_SABOTAGE_NONFINITE` disables the guard so the NaN tests
                // can be shown red on both the bypass and the filtered path.
                if !sabotage_nonfinite() && !ls.iter().chain(rs.iter()).all(|v| v.is_finite()) {
                    bail!(Error::NonFinite { frames });
                }
                // Limiter and meter are the mastering stage's output; dither,
                // interleave and the queue hand-off are the write stage's input.
                let master_started = Instant::now();
                peak.process(ls, rs);
                // SABOTAGE (test-only): the delivered stream 0.4 dB over the
                // ceiling — the guard the limiter aims with, plus 0.4 dB of
                // post-limiter gain. The limiter's own meter is read before this
                // trim and still says "within", so only an independent
                // measurement of the decoded file can see the overshoot.
                if sabotage_delivered_over_ceiling() {
                    let gain = 10f64.powf((cfg.limiter.guard_db() + 0.4) / 20.0);
                    for v in ls.iter_mut().chain(rs.iter_mut()) {
                        *v *= gain;
                    }
                }
                if let Some(t) = &opts.tap {
                    peak.publish_limiter(t.as_ref());
                    t.tap($tap_refs, ls, rs, m);
                }
                stages.master += master_started.elapsed().as_secs_f64();
                let write_started = Instant::now();
                if let Some(g) = grid.as_mut() {
                    g.process(ls, rs);
                }
                let mut out_buf = Vec::with_capacity(m * 16);
                interleave_f64(ls, rs, &mut out_buf);
                let sent = enc_tx.send(Encoded { bytes: out_buf });
                stages.write += write_started.elapsed().as_secs_f64();
                if !sent {
                    let wr = {
                        aborted.store(true, Ordering::Relaxed);
                        dec_rx.close();
                        join_stages(reader, writer).1
                    };
                    if to_disk {
                        discard_staged(&staged);
                    }
                    return Err(wr
                        .result
                        .err()
                        .unwrap_or_else(|| Error::msg("encode stage stopped unexpectedly")));
                }
                frames += m as u64;
                if let Some(p) = &opts.progress {
                    p.update(frames, bytes_out.load(Ordering::Relaxed));
                }
            }
        }};
    }

    // Helper: push stereo output of `dsp` through the optional mastering
    // coloration chain — enhance -> unmask -> VBE -> Retinex -> ship_stereo
    // (peak/limiter and encoder). Order is deliberate: Retinex is last because
    // its soft clipper is the chain's output stage.
    macro_rules! post_dsp_stereo {
        ($l:expr, $r:expr, $tap_refs:expr) => {{
            let ls: &mut [f64] = $l;
            let rs: &mut [f64] = $r;
            if let Some(enh) = enhancer.as_mut() {
                let started = Instant::now();
                enh.process(ls, rs);
                stages.master += started.elapsed().as_secs_f64();
            }
            if let Some(unm) = unmasker.as_mut() {
                unm_l.clear();
                unm_r.clear();
                let started = Instant::now();
                unm.process(ls, rs, &mut unm_l, &mut unm_r);
                // The per-slot bed rack taps the *input* samples, which do not depend
                // on the unmask EQ being in circuit. This branch used to pass
                // `empty_refs`, so every tap starved whenever unmasking was active.
                // `ABRAS_SABOTAGE_UNMASK_TAP_REFS=1` restores that starvation.
                let empty_refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                let refs: &[Option<&[f64]>; SLOTS] = if sabotage_unmask_tap_refs() {
                    &empty_refs
                } else {
                    $tap_refs
                };
                mastering.process(&mut unm_l, &mut unm_r);
                stages.master += started.elapsed().as_secs_f64();
                ship_stereo!(&mut unm_l, &mut unm_r, refs);
            } else {
                let started = Instant::now();
                mastering.process(ls, rs);
                stages.master += started.elapsed().as_secs_f64();
                ship_stereo!(ls, rs, $tap_refs);
            }
        }};
    }

    loop {
        if let Some(c) = &opts.cancel
            && c.load(Ordering::Relaxed)
        {
            bail!(Error::Cancelled);
        }
        // Blocked time here is the decode stage on the critical path: the ffmpeg child
        // (or the bus reader) has not produced the next block yet.
        let decode_started = Instant::now();
        let next = dec_rx.recv();
        stages.decode += decode_started.elapsed().as_secs_f64();
        let Some(dec) = next else { break };
        let n = dec.frames;
        decoded_in += n as u64;
        if cfg.input_ambisonic {
            // `Decoded` carries f64 samples for the bus; the file itself is f32, so
            // report the bytes read from the file, not the widened staging size.
            pipe_bytes_in += (n * channels * 4) as u64;
        } else {
            pipe_bytes_in += dec.bytes.len() as u64;
        }
        let render_started = Instant::now();
        bytes_to_f64_into(&dec.bytes, &mut inter[..n * channels]);

        // A short tail happens only at EOF, and is fine: the state simply runs
        // out mid-block, because the block sequence is contiguous.
        // The bed decode reads the 64 ACN channels directly; the interleaved
        // columns are not a speaker order and must not be deinterleaved as one.
        if bed.is_none() {
            deinterleave(&inter[..n * channels], n, channels, &slots, &mut planar);
        }
        stages.render += render_started.elapsed().as_secs_f64();

        if let Some(bd) = bed.as_mut() {
            // HOA7 -> 7.1.4/9.1.6 feeds (unity, sample aligned), then the Plus
            // renderer: room + measured/BEM head color the bed exactly once.
            let render_started = Instant::now();
            bd.decode(&inter[..n * channels], n, &mut bed_planar);
            let bed_refs = bd.refs(&bed_planar, n);
            let d = dsp
                .as_mut()
                .expect("speaker renderer is built for the ambisonic bed path");
            d.process(&bed_refs, &mut out_l[..n], &mut out_r[..n], n);
            stages.render += render_started.elapsed().as_secs_f64();
            if !sabotage_nonfinite() && !d.is_finite() {
                bail!(Error::NonFinite { frames });
            }
            post_dsp_stereo!(&mut out_l[..n], &mut out_r[..n], &bed_refs);
        } else if let Some(b) = bus.as_mut() {
            // The pre-HRTF bus decodes L/R inside the hop: no speaker renderer, no
            // bed, no gain before the decoder. The stereo result goes straight to
            // mastering/limiting/encoding, exactly like the hoa7 path.
            out_l.clear();
            out_r.clear();
            let render_started = Instant::now();
            b.process(&inter[..n * channels], n, &mut out_l, &mut out_r);
            let mut m = out_l.len();
            if let Some(d) = double_hrtf.as_mut()
                && m > 0
            {
                for v in &mut dbl_planar {
                    v.clear();
                }
                d.process_planar(&out_l[..m], &out_r[..m], &mut dbl_planar);
                let dm = dbl_planar[0].len();
                out_l.clear();
                out_r.clear();
                out_l.extend_from_slice(&dbl_planar[0][..dm]);
                out_r.extend_from_slice(&dbl_planar[1][..dm]);
                m = dm;
            }
            stages.render += render_started.elapsed().as_secs_f64();
            if m > 0 {
                let empty_refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                post_dsp_stereo!(&mut out_l[..m], &mut out_r[..m], &empty_refs);
            }
        } else if let Some(h) = hoa.as_mut() {
            // The HOA encoder decodes L/R inside the hop: the speaker renderer
            // is not in this path at all, so the two output channels go straight
            // to mastering/limiting/encoding.
            for v in &mut hoa_planar {
                v.clear();
            }
            let fl_in = &planar[Slot::Fl.index()][..n];
            let fr_in = &planar[Slot::Fr.index()][..n];
            let render_started = Instant::now();
            h.process_planar(fl_in, fr_in, &mut hoa_planar);
            stages.render += render_started.elapsed().as_secs_f64();
            let m = hoa_planar[0].len();
            if m > 0 {
                if out_l.len() < m {
                    out_l.resize(m, 0.0);
                    out_r.resize(m, 0.0);
                }
                out_l[..m].copy_from_slice(&hoa_planar[0]);
                out_r[..m].copy_from_slice(&hoa_planar[1]);
                // `ABRAS_SABOTAGE_HOA7_SILENCE` adds a level the HOA path must not
                // add; the silence test is red under it (above the 24-bit step).
                if sabotage_hoa7_silence() {
                    for v in out_l[..m].iter_mut().chain(out_r[..m].iter_mut()) {
                        *v += 1e-5;
                    }
                }
                let empty_refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                post_dsp_stereo!(&mut out_l[..m], &mut out_r[..m], &empty_refs);
            }
        } else if let Some(up) = upmixer.as_mut() {
            for v in &mut up_planar {
                v.clear();
            }
            let fl_in = &planar[Slot::Fl.index()][..n];
            let fr_in = &planar[Slot::Fr.index()][..n];
            let render_started = Instant::now();
            up.process_planar(fl_in, fr_in, &mut up_planar);
            let m = up_planar[0].len();
            if m > 0 {
                let route = up_route.as_ref().expect("upmixer implies a route");
                let up_refs = upmix_bed_refs(route, &up_planar, m);
                if out_l.len() < m {
                    out_l.resize(m, 0.0);
                    out_r.resize(m, 0.0);
                }
                let d = dsp
                    .as_mut()
                    .expect("speaker renderer is built for the bed path");
                d.process(&up_refs, &mut out_l[..m], &mut out_r[..m], m);
                stages.render += render_started.elapsed().as_secs_f64();
                if !sabotage_nonfinite() && !d.is_finite() {
                    bail!(Error::NonFinite { frames });
                }
                post_dsp_stereo!(&mut out_l[..m], &mut out_r[..m], &up_refs);
            }
        } else {
            let refs: [Option<&[f64]>; SLOTS] = std::array::from_fn(|i| {
                if planar[i].is_empty() {
                    None
                } else {
                    Some(&planar[i][..n])
                }
            });

            // Always hand the block to the renderer, including the two-channel case:
            // the renderer implements the stereo path itself, and a second copy of
            // that logic here would be one more place for a channel to go wrong.
            let d = dsp
                .as_mut()
                .expect("speaker renderer is built for the stereo path");
            let render_started = Instant::now();
            d.process(&refs, &mut out_l[..n], &mut out_r[..n], n);
            stages.render += render_started.elapsed().as_secs_f64();
            if !sabotage_nonfinite() && !d.is_finite() {
                bail!(Error::NonFinite { frames });
            }
            post_dsp_stereo!(&mut out_l[..n], &mut out_r[..n], &refs);
        }
    }

    // Strict causal end-of-stream flush order:
    //   upmix.flush -> dsp.process -> dsp.flush -> enhancer.flush -> unmasker.flush
    //   -> vbe (tail-less) -> retinex.flush -> peak.finish_input
    let decoded = decoded_in;
    if decoded > 0 {
        let empty_refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];

        // 1. Flush the binaural tail (bus decode, HOA encode, or bed upmixer) into
        //    post_dsp_stereo.
        if let Some(b) = bus.as_mut() {
            out_l.clear();
            out_r.clear();
            timed!(render, b.flush(&mut out_l, &mut out_r));
            let mut m = out_l.len();
            if let Some(d) = double_hrtf.as_mut()
                && m > 0
            {
                for v in &mut dbl_planar {
                    v.clear();
                }
                let started = Instant::now();
                d.process_planar(&out_l[..m], &out_r[..m], &mut dbl_planar);
                d.flush_planar(&mut dbl_planar);
                stages.render += started.elapsed().as_secs_f64();
                let dm = dbl_planar[0].len();
                out_l.clear();
                out_r.clear();
                out_l.extend_from_slice(&dbl_planar[0][..dm]);
                out_r.extend_from_slice(&dbl_planar[1][..dm]);
                m = dm;
            }
            if m > 0 {
                post_dsp_stereo!(&mut out_l[..m], &mut out_r[..m], &empty_refs);
            }
        } else if let Some(h) = hoa.as_mut() {
            for v in &mut hoa_planar {
                v.clear();
            }
            timed!(render, h.flush_planar(&mut hoa_planar));
            let m = hoa_planar[0].len();
            if m > 0 {
                if out_l.len() < m {
                    out_l.resize(m, 0.0);
                    out_r.resize(m, 0.0);
                }
                out_l[..m].copy_from_slice(&hoa_planar[0]);
                out_r[..m].copy_from_slice(&hoa_planar[1]);
                post_dsp_stereo!(&mut out_l[..m], &mut out_r[..m], &empty_refs);
            }
        } else if let Some(up) = upmixer.as_mut() {
            for v in &mut up_planar {
                v.clear();
            }
            timed!(render, up.flush_planar(&mut up_planar));
            let m = up_planar[0].len();
            if m > 0 {
                let route = up_route.as_ref().expect("upmixer implies a route");
                let up_refs = upmix_bed_refs(route, &up_planar, m);
                if out_l.len() < m {
                    out_l.resize(m, 0.0);
                    out_r.resize(m, 0.0);
                }
                let d = dsp
                    .as_mut()
                    .expect("speaker renderer is built for the bed path");
                timed!(
                    render,
                    d.process(&up_refs, &mut out_l[..m], &mut out_r[..m], m)
                );
                if !sabotage_nonfinite() && !d.is_finite() {
                    bail!(Error::NonFinite { frames });
                }
                post_dsp_stereo!(&mut out_l[..m], &mut out_r[..m], &empty_refs);
            }
        }

        // 2. Drain any causal FIR / overlap-add impulse tail held by the renderer (e.g. Plus).
        if let Some(d) = dsp.as_mut() {
            let (mut rl, mut rr) = timed!(render, d.flush());
            if !rl.is_empty() {
                post_dsp_stereo!(&mut rl, &mut rr, &empty_refs);
            }
        }

        // 3. Flush shared-STN enhancer tail into unmasker (if active) -> peak.
        if let Some(enh) = enhancer.as_mut() {
            let (mut el, mut er) = timed!(master, enh.flush());
            if !el.is_empty() {
                let started = Instant::now();
                if let Some(unm) = unmasker.as_mut() {
                    unm_l.clear();
                    unm_r.clear();
                    unm.process(&el, &er, &mut unm_l, &mut unm_r);
                    mastering.process(&mut unm_l, &mut unm_r);
                    stages.master += started.elapsed().as_secs_f64();
                    ship_stereo!(&mut unm_l, &mut unm_r, &empty_refs);
                } else {
                    mastering.process(&mut el, &mut er);
                    stages.master += started.elapsed().as_secs_f64();
                    ship_stereo!(&mut el, &mut er, &empty_refs);
                }
            }
        }

        // 4. Flush Moore-2016 ERB unmasker tail into peak. VBE has no tail of its
        // own (causal IIRs, zero delay), but its state still processes these
        // samples so the flush order matches the block order.
        if let Some(unm) = unmasker.as_mut() {
            unm_l.clear();
            unm_r.clear();
            let started = Instant::now();
            unm.flush(&mut unm_l, &mut unm_r);
            if !unm_l.is_empty() {
                mastering.process(&mut unm_l, &mut unm_r);
                stages.master += started.elapsed().as_secs_f64();
                ship_stereo!(&mut unm_l, &mut unm_r, &empty_refs);
            } else {
                stages.master += started.elapsed().as_secs_f64();
            }
        }

        // 5. Flush the Retinex output stage's one-sample tail (empty when the
        // stage is off). It must reach the limiter, or the last sample would
        // escape the ceiling.
        let (mut rl, mut rr) = timed!(master, mastering.flush());
        if !rl.is_empty() {
            ship_stereo!(&mut rl, &mut rr, &empty_refs);
        }
    }

    // 6. Drain the limiter's delay line last so every trailing sample is ceiling-protected.
    let mut tail = timed!(master, peak.finish_input());
    if decoded > 0
        && let [tl, tr, ..] = tail.as_mut_slice()
        && !tl.is_empty()
    {
        let master_started = Instant::now();
        if let Some(t) = &opts.tap {
            // The flush is a block too: its pre/post/GR readings belong to
            // the tail frames the tap is about to see.
            peak.publish_limiter(t.as_ref());
            let empty_refs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            t.tap(&empty_refs, tl, tr, tl.len());
        }
        if let Some(g) = grid.as_mut() {
            g.process(tl, tr);
        }
        stages.master += master_started.elapsed().as_secs_f64();
        frames += tl.len() as u64;
        let mut tb = Vec::with_capacity(tl.len() * 16);
        interleave_f64(tl, tr, &mut tb);
        let write_started = Instant::now();
        let _ = enc_tx.send(Encoded { bytes: tb });
        stages.write += write_started.elapsed().as_secs_f64();
        if let Some(p) = &opts.progress {
            p.update(frames, bytes_out.load(Ordering::Relaxed));
        }
    }

    // Normal end of the decode stream: close the DSP's ends and let both peers
    // finish their children properly (encode finalises the file). Waiting for the
    // encoder child to seal the container is the last of the write stage.
    drop(dec_rx);
    enc_tx.close();
    let (rd, wr) = timed!(write, join_stages(reader, writer));

    if decoded == 0 {
        // An empty result nearly always means the decode child died and printed
        // why; surface its message instead of shipping a silent file.
        let why = match (rd.result.err(), wr.result.err()) {
            (Some(e), _) => e.to_string(),
            (None, Some(e)) => e.to_string(),
            (None, None) => "no audio samples were produced".to_string(),
        };
        if to_disk {
            discard_staged(&staged);
        }
        return Err(Error::ChildFailed {
            stage: "decode",
            code: -1,
            msg: if why.trim().is_empty() {
                "no audio samples were produced".to_string()
            } else {
                why
            },
        });
    }
    // The DSP stage has no error of its own left to report; the children do.
    if let Some(e) = wr.result.err() {
        if to_disk {
            discard_staged(&staged);
        }
        return Err(e);
    }
    if let Some(e) = rd.result.err() {
        if to_disk {
            discard_staged(&staged);
        }
        return Err(e);
    }
    warnings.extend(decode_warnings(
        &rd.stderr,
        decoded as f64 / work_rate as f64,
        info.duration,
    ));

    let output_bytes = if to_disk {
        std::fs::metadata(&staged).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };
    let encoder_name = wr.encoder;
    let sha256 = wr.sha256;
    // Hashed here, after the encoder child has been waited on and its file closed,
    // because a hash of a half-written file is worse than no hash: it looks like evidence.
    let file_sha256 = if cfg.sha256 && to_disk {
        hash_file(&staged).ok()
    } else {
        None
    };
    // Summarised here, before the second pass, because the comparison below is between the
    // metered stream and the file, and the meter has to have finished first.
    let peak_summary = peak.summarize();

    // Decode the file that was actually written and measure it, because every number above
    // was taken from the stream handed to the encoder. With `--resample` that resampler runs
    // *after* the limiter, so the stream and the file are different signals by construction;
    // an encoder clamping to the sample format does it without being asked.
    let delivered = if to_disk {
        measure_delivered(
            opts.tools,
            &staged,
            cfg.true_peak,
            peak_summary.sample_peak_dbfs.len(),
        )
    } else {
        None
    };
    let delivered_note = delivered.as_ref().and_then(|d| {
        let mut why: Vec<String> = Vec::new();
        let moved = delivered_gap_db(peak_summary.true_peak_dbtp, d.true_peak_dbtp);
        if moved.abs() > DELIVERED_TOLERANCE_DB {
            why.push(format!(
                "true peak moved {moved:+.3} dB: {:+.3} dBTP in the metered stream, {:+.3} dBTP \
                 in the file",
                peak_summary.true_peak_dbtp, d.true_peak_dbtp
            ));
        }
        let level = d
            .rms_dbfs
            .iter()
            .zip(peak_summary.rms_dbfs.iter())
            .fold(0.0f64, |m, (&a, &b)| m.max(delivered_gap_db(b, a).abs()));
        if level > DELIVERED_TOLERANCE_DB {
            why.push(format!(
                "level moved by up to {level:.3} dB between the two"
            ));
        }
        (!why.is_empty()).then(|| {
            format!(
                "the delivered file is not the signal that was metered ({}). Something after \
                 the meter changed it: a resampler, the sample format's own ceiling, or dither.",
                why.join("; ")
            )
        })
    });
    // Same channel as every other caveat, deliberately: the CLI prints `warnings`, the GUI
    // shows them, and `--json` carries them. A report that buries its one bad number behind
    // a field name a reader has to know about is how a false reading survives review.
    if let Some(n) = &delivered_note {
        warnings.push(n.clone());
    }

    // Every measurement above is of these exact bytes, so publish now and nothing can move
    // under the report. The no-clobber promise is re-checked here rather than trusted from
    // the check at the top of this function, because between those two points a whole render
    // happened and someone else may have written the name in the meantime.
    if to_disk {
        if dst.exists() && !cfg.out.overwrite {
            discard_staged(&staged);
            return Err(Error::Exists(dst.to_path_buf()));
        }
        timed!(
            write,
            std::fs::rename(&staged, dst).map_err(|e| {
                discard_staged(&staged);
                Error::msg(format!(
                    "rendered {} but could not put it in place as {}: {e}",
                    staged.display(),
                    dst.display()
                ))
            })?
        );
    }

    // A successful render is the only one that publishes stage times. The sabotage switch
    // exists so the shipped-binary test can prove its nonzero-stage assertion
    // discriminates; see [`zero_stage_timers`].
    zero_stage_timers(&mut stages);
    let wall = started.elapsed();
    let seconds = frames as f64 / work_rate as f64;
    Ok(Report {
        source: src.to_path_buf(),
        output: if to_disk {
            dst.to_path_buf()
        } else {
            PathBuf::new()
        },
        source_info: info,
        order,
        order_speakers,
        mask,
        renderer: if cfg.input_ambisonic {
            let head = if cfg.plus.sofa.is_some() {
                "measured SOFA"
            } else if cfg.head_mesh.is_some() {
                "FMM-BEM"
            } else {
                "snowman"
            };
            if bed_active {
                // The report must name the path that actually ran: the bed
                // decode feeds the Plus renderer, so "speaker renderer
                // bypassed" would be a false measurement of this render.
                format!(
                    "order-7 bus -> {} bed decode (mode matching + max-rE); {} (Plus renderer)",
                    if mask == crate::dsp::MASK_9_1_6_BS2051 {
                        "9.1.6 (BS.2051)"
                    } else if mask == crate::dsp::MASK_9_1_6 {
                        "9.1.6"
                    } else {
                        "7.1.4"
                    },
                    cfg.plus.summary()
                )
            } else {
                format!("binaural order-7 bus decode ({head}; speaker renderer bypassed)")
            }
        } else {
            cfg.plus.summary()
        },
        input_stage: stage.label().to_string(),
        ir: cfg.ir.enable.then(|| {
            format!(
                "{} ({} Hz, {} ch)",
                cfg.ir
                    .file
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                ir_info.as_ref().map(|i| i.sample_rate).unwrap_or(0),
                ir_info.as_ref().map(|i| i.channels).unwrap_or(0)
            )
        }),
        working_rate: work_rate,
        output_rate: cfg.out.resample.unwrap_or(work_rate),
        frames,
        seconds,
        stage_seconds: stages,
        wall_ms: wall.as_millis(),
        realtime_factor: if wall.as_secs_f64() > 0.0 {
            seconds / wall.as_secs_f64()
        } else {
            0.0
        },
        pipe_bytes_in,
        output_bytes,
        encoder: encoder_name,
        sha256,
        file_sha256,
        delivered,
        delivered_note,
        warnings,
        input_cmd: crate::util::args_preview(&in_args),
        encode_cmd: crate::util::args_preview(&enc_args),
        chain,
        true_peak_dbtp: peak_summary.true_peak_dbtp,
        per_channel_true_peak_dbtp: peak_summary.per_channel_true_peak_dbtp,
        true_peak_ratio: cfg.true_peak,
        output_gain_db: cfg.output_gain_db,
        limiter: peak_summary.limiter,
        sample_peak_dbfs: peak_summary.sample_peak_dbfs,
        rms_dbfs: peak_summary.rms_dbfs,
        dc_offset: peak_summary.dc_offset,
        loudness: Some(peak_summary.loudness),
        transducer: peak_summary.transducer,
    })
}

/// What a render *would* do, worked out before any sample moves.
///
/// This is the single place that turns a [`RenderCfg`] into ffmpeg command lines,
/// and [`render_file`] consumes it rather than recomputing anything — so `--dry-run`
/// shows exactly the command line that will run, not an approximation of it.
#[derive(Clone, Debug)]
pub struct Plan {
    pub info: AudioInfo,
    /// Legacy 12-position projection of the order (bed channels only); kept for
    /// the existing GUI/CLI display path, which cannot name heights.
    pub order: Vec<Slot>,
    /// Full 22-position order of the decoded input, heights and BS.2051
    /// extension slots included: the slots the input args relabel and the
    /// channel order the DSP reads from them.
    pub order_speakers: Vec<Speaker>,
    /// Mask the DSP and the speaker renderer actually run on: the bed
    /// upmixer's target when it runs (2.0 source, `--upmix`, planar layout),
    /// otherwise [`Plan::mask`]. [`Plan::dsp_order`] is its speaker set, and
    /// the display tap receives that order.
    pub dsp_mask: u32,
    /// Speaker order the DSP and the speaker renderer run on: the bed when
    /// the upmixer runs, the decoded input's order otherwise. Equal to
    /// [`Plan::order_speakers`] outside the bed-upmix path.
    pub dsp_order: Vec<Speaker>,
    /// Placement table the render will use, inferred from `dsp_order`
    /// (the extension names `FWL/FWR/TSL/TSR` select the BS.2051 table).
    pub geometry: crate::plus::GeometryId,
    /// Mask of the decoded input, the one the input args relabel. The
    /// renderer runs on [`Plan::dsp_mask`].
    pub mask: u32,
    pub channels: usize,
    pub working_rate: u32,
    pub stage: InputStage,
    /// Plain-language description of every operation on the samples, in order.
    pub chain: Vec<String>,
    pub input_args: Vec<String>,
    pub encode_cmd: Vec<String>,
    pub ir_info: Option<AudioInfo>,
    pub warnings: Vec<String>,
}

impl Plan {
    /// The `--dry-run --json` object: this plan as the CLI prints it, key for
    /// key. Kept here rather than assembled at the print site so a unit test
    /// can assert the shape without capturing stdout; the CLI prints this
    /// value verbatim.
    ///
    /// `mask`/`order_speakers` describe the decoded input. `dsp_mask`/
    /// `dsp_order` are the bed the DSP and the speaker renderer actually run
    /// on, so an operator can see the upmix result before rendering. The two
    /// differ only on the bed-upmix path.
    pub fn json(&self) -> serde_json::Value {
        let mut obj = serde_json::json!({
            "source": self.info,
            // Legacy bed projection, kept for existing consumers.
            "order": self.order.iter().map(|s| s.name()).collect::<Vec<_>>(),
            // Full order of the decoded input, heights included.
            "order_speakers": self.order_speakers.iter().map(|s| s.name()).collect::<Vec<_>>(),
            "mask": format!("0x{:04x}", self.mask),
            "working_rate": self.working_rate,
            "input_stage": self.stage.label(),
            "chain": self.chain,
            "decode_cmd": self.input_args,
            "encode_cmd": self.encode_cmd,
            "warnings": self.warnings,
        });
        if !sabotage_plan_bed_display() {
            let map = obj.as_object_mut().expect("json! built an object");
            map.insert(
                "dsp_mask".into(),
                serde_json::json!(format!("0x{:04x}", self.dsp_mask)),
            );
            map.insert(
                "dsp_order".into(),
                serde_json::json!(self.dsp_order.iter().map(|s| s.name()).collect::<Vec<_>>()),
            );
        }
        obj
    }
}

/// Plan the `--input-ambisonic` path: the pre-HRTF order-7 ACN/N3D bus.
///
/// There is no ffprobe call, no speaker layout and no ffmpeg input child: the bus is
/// read directly as `f32` and decoded to binaural L/R with the selected head. Settings
/// that belong to the speaker-bed path (resampler, IR, upmix, room, channel order) are
/// refused rather than parsed and ignored, and a 16-channel file is named as the 9.1.6
/// bed instead of being mistaken for the bus.
fn plan_ambisonic_file(src: &Path, dst: &Path, cfg: &RenderCfg, caps: &Caps) -> Result<Plan> {
    let (wav, _) = crate::wav::read_info(src)?;
    if wav.channels != 64 {
        return Err(Error::msg(format!(
            "--input-ambisonic expects the 64-channel order-7 ACN/N3D bus (the \
             `--bridge-mode hoa7-bus` output); {} has {} channels{}",
            src.display(),
            wav.channels,
            if wav.channels == 16 {
                " — 16 channels is the 9.1.6 speaker bed, not the order-7 bus"
            } else {
                ""
            }
        )));
    }
    if !wav.float || wav.bits != 32 {
        return Err(Error::msg(format!(
            "--input-ambisonic expects the 32-bit float bus; {} is {} bit {}",
            src.display(),
            wav.bits,
            if wav.float { "float" } else { "integer" }
        )));
    }
    if cfg.resample.enable {
        return Err(Error::msg(
            "--input-ambisonic decodes the bus at its own rate; the input resampler is \
             not in this path — resample the bus before the render, or drop --resample",
        ));
    }
    if cfg.ir.enable {
        return Err(Error::msg(
            "--input-ambisonic is the pre-HRTF bus decoded with the selected head; an \
             input IR convolution would color it before the decode — drop --ir",
        ));
    }
    if cfg.upmix.enable {
        return Err(Error::msg(
            "--input-ambisonic is already the order-7 ACN/N3D bus; the 2.0 -> bed PAE \
             upmixer has nothing to do — drop --upmix",
        ));
    }
    if cfg.order.is_some() || cfg.order_v2.is_some() {
        return Err(Error::msg(
            "--input-ambisonic has no speaker bed to order; a channel order names WFX \
             speaker slots, not ACN ambisonic channels — drop --order/--order-v2",
        ));
    }
    // The routing decides the decode target: the bed routing decodes the bus to
    // the selected speaker bed (mode matching + max-rE, unity, time domain) and
    // the Plus renderer colors that bed with the room and head the user picked;
    // the binaural routing decodes straight to L/R. `check_ambisonic_routing`
    // refuses an anechoic-binaural routing with a room, and `ambisonic_bed_mask`
    // refuses `--upmix-layout hoa7` when a bed is required — neither combination
    // may fall back silently.
    check_ambisonic_routing(cfg)?;
    let bed_mask = if ambisonic_bed_active(cfg) {
        Some(ambisonic_bed_mask(cfg)?)
    } else {
        None
    };
    let audio = AudioInfo {
        stream_index: 0,
        codec_name: "pcm_f32le".into(),
        profile: None,
        sample_rate: wav.rate,
        channels: usize::from(wav.channels),
        layout: Some("order-7 ACN/N3D (64 ch)".into()),
        bits: Some(32),
        duration: wav.frames() as f64 / f64::from(wav.rate.max(1)),
    };
    let head = if cfg.plus.sofa.is_some() {
        "measured SOFA head (--sofa)"
    } else if cfg.head_mesh.is_some() {
        "FMM-BEM head (--head-mesh)"
    } else {
        "snowman head (default; no --sofa/--head-mesh)"
    };
    let read_step = format!(
        "1. read {} ({:.3} s, 64 ch, 32-bit float, {} Hz) as f32 -> f64 exact widening",
        src.display(),
        wav.frames() as f64 / f64::from(wav.rate.max(1)),
        wav.rate
    );
    let (order_speakers, mask, chain) = match bed_mask {
        Some(bed) => {
            let speakers = crate::mask::speakers_from_mask(bed).ok_or_else(|| {
                Error::msg(format!(
                    "internal: bed mask {bed:#x} names no speaker set this build models"
                ))
            })?;
            let bed_name = if bed == crate::dsp::MASK_9_1_6_BS2051 {
                "9.1.6 (BS.2051)"
            } else if bed == crate::dsp::MASK_9_1_6 {
                "9.1.6"
            } else {
                "7.1.4"
            };
            let room = match (&cfg.room_json, cfg.plus.room_preset) {
                (Some(path), _) => path.display().to_string(),
                (None, preset) => preset.as_str().to_string(),
            };
            (
                speakers.clone(),
                bed,
                vec![
                    read_step,
                    format!(
                        "2. order-7 bed decode: mode-matching + max-rE 0.35 -> {bed_name} \
                         ({} directional feeds, LFE silent), unity, time domain \
                         (no STFT, no HRTF, no limiter)",
                        speakers.len() - 1
                    ),
                    format!(
                        "3. Plus room render of the {bed_name} bed: {room} + {head} -> \
                         binaural L/R (all room/head coloring happens here, once)"
                    ),
                    "4. mastering: optional enhance -> unmask -> VBE -> Retinex -> \
                     DC block/gain/limiter -> quantizer -> encoder"
                        .into(),
                ],
            )
        }
        None => (
            Vec::new(),
            0,
            vec![
                read_step,
                format!(
                    "2. MagLS binaural decode with the {head} on the hoa7 STFT grid \
                     (no bed, no upmix, no speaker renderer)"
                ),
                "3. mastering: optional enhance -> unmask -> VBE -> Retinex -> \
                 DC block/gain/limiter -> quantizer -> encoder"
                    .into(),
            ],
        ),
    };
    // Preview only: `render_file` rebuilds the same arguments for the real encoder.
    let encode_cmd = crate::util::args_preview(&output_args(cfg, wav.rate, dst, src, caps)?);
    Ok(Plan {
        info: audio,
        order: Vec::new(),
        order_speakers: order_speakers.clone(),
        // The bed decode already sets `mask`/`order_speakers` to the renderer's
        // bed; the anechoic decode runs on no speaker bed at all.
        dsp_mask: mask,
        dsp_order: order_speakers.clone(),
        geometry: crate::plus::SlotGeometry::for_speakers(&order_speakers).id(),
        mask,
        channels: 64,
        working_rate: wav.rate,
        stage: InputStage::Ambisonic,
        chain,
        input_args: Vec::new(),
        encode_cmd,
        ir_info: None,
        warnings: Vec::new(),
    })
}

/// Work out the whole chain for `src` without rendering anything.
///
/// Every check that could make a render fail later (unknown layout, missing soxr,
/// IR file absent, 24-bit FLAC without the reference encoder) happens here, so a
/// dry run or a queue scan reports the real problem up front.
pub fn plan_file(
    src: &Path,
    dst: &Path,
    cfg: &RenderCfg,
    tools: &Tools,
    caps: &Caps,
) -> Result<Plan> {
    if cfg.input_ambisonic {
        return plan_ambisonic_file(src, dst, cfg, caps);
    }
    let mut warnings = Vec::new();
    let info = probe_audio(tools, src, cfg.stream)?;
    if info.channels == 0 {
        return Err(Error::MaskUnknown {
            layout: info.layout.clone(),
            channels: 0,
        });
    }
    let order_speakers = resolve_order(cfg, &info)?;
    let mask = mask_of_speakers(&order_speakers);
    let channels = order_speakers.len();
    // The bed the DSP will actually run on. The tap and the renderer must agree
    // on this: the pre-fix plan reported only the input order, so a display tap
    // drew the stereo pair under a 7.1.4 render.
    let dsp_mask = if sabotage_plan_source_order() {
        mask
    } else {
        effective_dsp_mask(cfg, mask)
    };
    let dsp_order = if dsp_mask == mask {
        order_speakers.clone()
    } else {
        crate::mask::speakers_from_mask(dsp_mask).ok_or_else(|| {
            Error::msg(format!(
                "internal: bed mask {dsp_mask:#x} names no speaker set this build models"
            ))
        })?
    };
    // `check_upmix_mode` is pure, and `render_file` must refuse an unwired mode
    // before it builds anything. Running it here too means a dry run or a queue
    // scan reports the same refusal the render would, instead of a plan that
    // looks renderable and fails only when the operator starts it.
    if !sabotage_upmix_check_late() {
        check_upmix_mode(cfg, mask)?;
    }
    // A room is renderer state, not an input flag: Plus passes a 2.0 input
    // through `MASK_STEREO` untouched, so a selected room renders only when the
    // bed upmixer runs. Say so instead of accepting an inert `--room` silently.
    warnings.extend(room_needs_bed_warning(cfg, mask, channels));
    // The upmixer and the HOA engine both run only on a stereo input with
    // `--upmix` on; a flag that selects one of them anywhere else is inert.
    warnings.extend(hoa_layout_without_upmix_warning(cfg, mask, channels));
    warnings.extend(upmix_needs_stereo_warning(cfg, mask, channels));
    // The legacy projection exists only for display: it drops above-horizon
    // channels that `order_speakers` retains, and the render uses the latter.
    let order: Vec<Slot> = order_speakers
        .iter()
        .filter_map(|s| s.legacy_slot())
        .collect();
    let work_rate = effective_input_rate(cfg, &info);
    let (stage, _) = input_stage(cfg, &info, mask);
    let chain = loss_chain(cfg, &info, mask);

    if !caps.soxr && (stage == InputStage::Soxr || stage == InputStage::SoxrAndDepth) {
        return Err(Error::NoSoxr);
    }
    if cfg.ir.enable && !caps.afir {
        return Err(Error::NoAfir);
    }

    // IR metadata: needed to decide whether the IR needs a rate hop, and to say
    // out loud what a long linear-phase IR does to timing.
    let ir_info = if cfg.ir.enable {
        let p = cfg
            .ir
            .file
            .as_ref()
            .ok_or_else(|| Error::msg("IR calibration is enabled but no IR file is set"))?;
        if !p.is_file() {
            return Err(Error::IrMissing(p.to_path_buf()));
        }
        let i = probe_audio(tools, p, 0)?;
        if i.channels != 1 {
            warnings.push(format!(
                "IR is {} channels; the graph folds it to mono before convolution",
                i.channels
            ));
        }
        if i.sample_rate != work_rate {
            if !caps.soxr {
                return Err(Error::NoSoxr);
            }
            warnings.push(format!(
                "IR is {} Hz but the working rate is {} Hz, so the IR is resampled to match",
                i.sample_rate, work_rate
            ));
        }
        if i.duration > 0.05 {
            warnings.push(format!(
                "IR is {:.1} ms long: linear-phase convolution adds ~{:.0} ms of group delay \
                 and advances transients; use output latency (~half the IR length) if that matters",
                i.duration * 1000.0,
                i.duration * 500.0
            ));
        }
        Some(i)
    } else {
        None
    };

    if !caps.soxr && cfg.out.resample.is_some_and(|r| r != work_rate) {
        return Err(Error::NoSoxr);
    }
    let (input_args, _, _) = input_args(cfg, &info, mask, src, ir_info.as_ref())?;
    let encode_cmd = output_args(cfg, work_rate, dst, src, caps)?;
    // Both are the *preview* copies. The render paths build their own argument vectors
    // through the same builders and hand the raw OsStrings straight to the process, so
    // shrinking these to lossy strings for a `--dry-run` line or a JSON blob cannot
    // change which file is opened.
    let input_args = crate::util::args_preview(&input_args);
    let encode_cmd = crate::util::args_preview(&encode_cmd);
    Ok(Plan {
        info,
        order,
        geometry: crate::plus::SlotGeometry::for_speakers(&dsp_order).id(),
        order_speakers,
        dsp_mask,
        dsp_order,
        mask,
        channels,
        working_rate: work_rate,
        stage,
        chain,
        input_args,
        encode_cmd,
        ir_info,
        warnings,
    })
}

/// One decoded block: interleaved `pcm_f64le`, an exact whole number of frames.
struct Decoded {
    bytes: Vec<u8>,
    frames: usize,
}

/// One rendered block: interleaved stereo `pcm_f64le`, what the encoder receives.
///
/// Just the bytes: the frame count is the DSP stage's business (it reports it),
/// and re-shipping it here would be a second number that can disagree with the first.
struct Encoded {
    bytes: Vec<u8>,
}

/// Result of the decode stage.
struct DecodeDone {
    result: Result<()>,
    /// Tail of the decoder's stderr (`-v error`), empty for a clean decode.
    stderr: String,
}

impl DecodeDone {
    fn failed(e: Error) -> Self {
        Self {
            result: Err(e),
            stderr: String::new(),
        }
    }
}

/// Result of the encode stage, including the things only it knows: which encoder
/// ran and the hash of the samples it was handed.
struct EncoderDone {
    result: Result<()>,
    encoder: String,
    sha256: Option<String>,
}

/// Stage 1: drain the decoder's stdout into blocks, as fast as it produces them.
///
/// Running this on its own thread is what keeps the ffmpeg child busy while the
/// DSP is working, instead of letting its stdout pipe fill and stall it.
/// What decoding a finished file measures.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Delivered {
    pub true_peak_dbtp: f64,
    pub per_channel_true_peak_dbtp: Vec<f64>,
    pub sample_peak_dbfs: Vec<f64>,
    pub rms_dbfs: Vec<f64>,
    /// Per-channel DC offset of the finished file, decoded back, in full-scale units.
    ///
    /// Quantisation is what makes this worth its own measurement on a lossy or truncated
    /// path: noise shaping and dither can leave a small residual mean in the file that the
    /// stream never had.
    pub dc_offset: Vec<f64>,
}

/// How far the file may sit from the metered stream before the report says so.
///
/// 0.05 dB is four orders of magnitude above what 24-bit quantization can do to a crest, and
/// far below what a clamp, a resampler after the limiter, or a dither can do to one, so it
/// separates "the encoder rounded" from "the encoder changed the answer".
pub const DELIVERED_TOLERANCE_DB: f64 = 0.05;

/// Below this both readings are silence as far as any delivery format can tell: an
/// all-zero channel meters at -inf on both sides, where the comparison would produce
/// NaN rather than no change.
const DELIVERED_FLOOR_DB: f64 = -120.0;

fn delivered_gap_db(stream: f64, file: f64) -> f64 {
    if stream < DELIVERED_FLOOR_DB && file < DELIVERED_FLOOR_DB {
        0.0
    } else {
        file - stream
    }
}

/// A decode that ffmpeg finishes with exit status 0 can still have skipped a damaged
/// stretch or stopped at a truncation. Its stderr and the decoded length against the
/// container's duration are the only evidence, so both become warnings.
fn decode_warnings(stderr: &str, decoded_s: f64, probed_s: f64) -> Vec<String> {
    let mut w = Vec::new();
    let msg = stderr
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>();
    if let Some(last) = msg.last() {
        w.push(format!(
            "the decoder reported {} error line(s) and carried on, so part of the source \
             may be missing from the output; last: {last}",
            msg.len()
        ));
    }
    // Container durations are rounded and include codec padding; a quarter second plus
    // half a percent is well outside that and well inside any real truncation.
    if probed_s > 0.0 && decoded_s + 0.25 + probed_s * 0.005 < probed_s {
        w.push(format!(
            "decoded {decoded_s:.2} s of a source the container says is {probed_s:.2} s long; \
             the source looks truncated"
        ));
    }
    w
}

/// Move up to `max` whole frames out of `carry` into the meter.
///
/// Streaming, because the alternative is holding a decoded file in RAM: a 90-minute 7.1 render
/// decoded to f64 is 14 GB, and a measurement that needs more memory than the render is not a
/// measurement anybody can run.
fn drain_frames(
    carry: &mut Vec<u8>,
    cols: &mut [Vec<f64>],
    tp: &mut TruePeak,
    acc: &mut [Accum],
    max: usize,
) -> usize {
    let stride = cols.len();
    let bytes = stride * 8;
    let n = (carry.len() / bytes).min(max);
    if n == 0 {
        return 0;
    }
    for c in cols.iter_mut() {
        c.clear();
    }
    for f in 0..n {
        // Ascending channel order, same deinterleave the indexed form did.
        for (c, col) in cols.iter_mut().enumerate() {
            let at = (f * stride + c) * 8;
            let mut a = [0u8; 8];
            a.copy_from_slice(&carry[at..at + 8]);
            col.push(f64::from_le_bytes(a));
        }
    }
    carry.drain(..n * bytes);
    for (c, (col, a)) in cols.iter().zip(acc.iter_mut()).enumerate() {
        tp.push_ch(c, col);
        a.push(col);
    }
    n
}

/// Decode a finished file and meter it, so a report can describe what was written.
///
/// `None` if the second pass cannot be run or read: a failed measurement is reported as
/// absent, never as a zero, and it must never fail a render that already succeeded.
fn measure_delivered(
    tools: &Tools,
    path: &Path,
    ratio: Ratio,
    channels: usize,
) -> Option<Delivered> {
    let stride = channels.max(1);
    // OsString because this is the file we just wrote, whose name may be anything the
    // user asked for: a lossy `display()` here would look up a name that does not exist,
    // the measurement would come back `None`, and the report would say the delivered file
    // was never checked when the real cause is a colon in a file name.
    let mut args: Vec<OsString> = vec![
        "-v".into(),
        "error".into(),
        "-nostdin".into(),
        "-i".into(),
        crate::util::ffmpeg_path_arg(path),
    ];
    args.extend(
        [
            "-map",
            "0:a:0",
            "-vn",
            "-f",
            "f64le",
            "-c:a",
            "pcm_f64le",
            "-",
        ]
        .iter()
        .map(|s| OsString::from(*s)),
    );
    let mut p = Proc::spawn_reader("delivered", &tools.ffmpeg, &args).ok()?;
    let block = 8192usize;
    let mut carry: Vec<u8> = Vec::new();
    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(block); stride];
    let mut tp = TruePeak::new(ratio, stride);
    let mut acc: Vec<Accum> = (0..stride).map(|_| Accum::default()).collect();
    let mut buf = vec![0u8; 1 << 16];
    let mut total = 0usize;
    let mut ok = true;
    loop {
        match p.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => carry.extend_from_slice(&buf[..n]),
            Err(_) => {
                ok = false;
                break;
            }
        }
        loop {
            let n = drain_frames(&mut carry, &mut cols, &mut tp, &mut acc, block);
            if n == 0 {
                break;
            }
            total += n;
        }
    }
    if p.finish().is_err() {
        ok = false;
    }
    loop {
        let n = drain_frames(&mut carry, &mut cols, &mut tp, &mut acc, usize::MAX);
        if n == 0 {
            break;
        }
        total += n;
    }
    if !ok {
        return None;
    }
    // Whatever could not be split into whole frames is padding, not audio; the meter still
    // has to be told input has stopped, or its last crest stays in the filter.
    tp.drain();
    if total == 0 {
        // Nothing decoded is not silence, it is a failed measurement: absent, not zero.
        return None;
    }
    Some(Delivered {
        true_peak_dbtp: tp.dbtp(),
        per_channel_true_peak_dbtp: tp.per_channel_dbtp(),
        sample_peak_dbfs: acc.iter().map(Accum::peak_db).collect(),
        rms_dbfs: acc.iter().map(Accum::rms_db).collect(),
        dc_offset: acc.iter().map(Accum::dc).collect(),
    })
}

fn decode_stage(
    producer: &mut Proc,
    tx: &crate::stage::Tx<Decoded>,
    channels: usize,
    block: usize,
    cancel: Option<Arc<AtomicBool>>,
) -> DecodeDone {
    let stride = channels * 8;
    let size = block * stride;
    let mut raw = vec![0u8; size];
    loop {
        if let Some(c) = &cancel
            && c.load(Ordering::Relaxed)
        {
            producer.kill();
            return DecodeDone::failed(Error::Cancelled);
        }
        raw.resize(size, 0);
        let raw_bytes = match read_fill(producer, &mut raw) {
            Ok(n) => n,
            Err(e) => {
                producer.kill();
                return DecodeDone::failed(e);
            }
        };
        if raw_bytes == 0 {
            break;
        }
        if raw_bytes % stride != 0 {
            producer.kill();
            return DecodeDone::failed(Error::msg(format!(
                "decode produced a partial frame ({raw_bytes} bytes, not a multiple of {stride})"
            )));
        }
        raw.truncate(raw_bytes);
        if !tx.send(Decoded {
            bytes: raw,
            frames: raw_bytes / stride,
        }) {
            // Downstream gave up; stop reading and take the child with us.
            producer.kill();
            return DecodeDone::failed(Error::Cancelled);
        }
        // `send` moved the buffer; allocate the next one. The queue is bounded, so
        // at most `queue_blocks + 1` of these exist at any moment. `.clear()` is
        // not usable here: `raw` was moved into `Decoded` above, so calling a
        // method on it would be a use-after-move.
        #[allow(clippy::new_instead_of_clear)]
        {
            raw = Vec::new();
        };
    }
    let result = producer.finish();
    DecodeDone {
        result,
        // Kept on success too: ffmpeg exits 0 after skipping a corrupt or truncated
        // stretch, and this is the only trace of it.
        stderr: producer.err_tail(),
    }
}

/// Stage 3: feed the encoder, hash what it was given, and finish (or abort) it.
///
/// This thread owns the output file's lifecycle: on an abort it kills the child
/// and leaves the file un-finalised for the caller to delete, so a cancelled run
/// never leaves a playable-but-truncated file behind.
fn encode_stage(
    consumer: &mut EncoderSink,
    rx: &crate::stage::Rx<Encoded>,
    mut hasher: Option<Sha256>,
    bytes: &Arc<AtomicU64>,
    abort: Arc<AtomicBool>,
    cancel: Option<Arc<AtomicBool>>,
) -> EncoderDone {
    let mut fail: Option<Error> = None;
    loop {
        if let Some(c) = &cancel
            && c.load(Ordering::Relaxed)
        {
            abort.store(true, Ordering::Relaxed);
            break;
        }
        let Some(enc) = rx.recv() else { break };
        if let Err(e) = consumer.write(&enc.bytes, hasher.as_mut()) {
            fail = Some(e);
            abort.store(true, Ordering::Relaxed);
            break;
        }
        bytes.store(consumer.bytes_written(), Ordering::Relaxed);
    }
    if abort.load(Ordering::Relaxed) {
        rx.drain_discard();
        consumer.abort();
        return EncoderDone {
            result: Err(fail.unwrap_or(Error::Cancelled)),
            encoder: String::new(),
            sha256: None,
        };
    }
    let (encoder, res) = match consumer.finish() {
        Ok(n) => (n, Ok(())),
        Err(e) => (String::new(), Err(e)),
    };
    // A write that failed earlier is the more specific message than a child
    // exiting nonzero because its stdin was cut short.
    EncoderDone {
        result: if let Some(e) = fail { Err(e) } else { res },
        encoder,
        sha256: hasher.map(|h| h.finish_hex()),
    }
}

/// SHA-256 of a file, streamed, so a 3-hour render costs the same memory as a clip.
fn hash_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)
        .map_err(|e| Error::msg(format!("cannot open {} to hash it: {e}", path.display())))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| Error::msg(format!("cannot read {} to hash it: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finish_hex())
}

/// Wait for both peer stages, never leaking a thread even if one panicked.
fn join_stages(
    reader: std::thread::JoinHandle<DecodeDone>,
    writer: std::thread::JoinHandle<EncoderDone>,
) -> (DecodeDone, EncoderDone) {
    let rd = reader
        .join()
        .unwrap_or_else(|_| DecodeDone::failed(Error::msg("decode stage panicked")));
    let wr = writer.join().unwrap_or_else(|_| EncoderDone {
        result: Err(Error::msg("encode stage panicked")),
        encoder: String::new(),
        sha256: None,
    });
    (rd, wr)
}

/// Read exactly `buf.len()` bytes, or fewer only at EOF.
fn read_fill(p: &mut Proc, buf: &mut [u8]) -> Result<usize> {
    let mut off = 0;
    while off < buf.len() {
        match p.read(&mut buf[off..]) {
            Ok(0) => break,
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(off)
}

/// Decode little-endian `f64` samples into `dst`.
///
/// The decoder was asked for `pcm_f64le`, so this is the whole conversion: no
/// scaling, no rounding, no quantization — every integer the decoder produced is
/// exactly representable in `f64`, which is why the f64 path costs nothing.
fn bytes_to_f64_into(src: &[u8], dst: &mut [f64]) {
    debug_assert_eq!(src.len() % 8, 0);
    let (words, _) = src.as_chunks::<8>();
    for (o, c) in dst.iter_mut().zip(words) {
        *o = f64::from_le_bytes(*c);
    }
}

/// Spread interleaved frames into one buffer per [`crate::dsp::SLOTS`] slot.
///
/// The reference indexes its channel table by WAVEFORMATEXTENSIBLE bit position,
/// so this is where the stream's declared order becomes the module's slot order.
/// Slots the stream does not carry stay empty and are read as silence.
fn deinterleave(
    inter: &[f64],
    n: usize,
    channels: usize,
    slots: &[usize],
    planar: &mut [Vec<f64>],
) {
    for v in planar.iter_mut() {
        v.clear();
    }
    for &s in slots {
        planar[s].resize(n, 0.0);
    }
    for i in 0..n {
        let frame = &inter[i * channels..i * channels + channels];
        for (k, &s) in slots.iter().enumerate() {
            planar[s][i] = frame[k];
        }
    }
}

fn interleave_f64(l: &[f64], r: &[f64], out: &mut Vec<u8>) {
    out.reserve(l.len() * 16);
    for (a, b) in l.iter().zip(r) {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
    }
}

/// The consuming end: one ffmpeg encode child per file.
///
/// There used to be a second shape here — ffmpeg writing raw 24-bit PCM into the
/// reference `flac` binary — because ffmpeg's FLAC encoder was believed to write
/// only 16 or 32 bits. It does not: fed 24-bit samples it emits a genuine
/// bps=24 stream, and decoding it gives back the same samples the reference
/// encoder's output gives (`scripts/check-flac-depth.sh` proves it). The extra
/// child and its pump thread existed only for a limitation that is not there, and
/// they were the source of the worst bug this project ever shipped, so the
/// encode side is one process again.
enum EncoderSink {
    /// Monitoring: samples are dropped after the tap, because a device is the
    /// only destination.
    Null {
        bytes: u64,
    },
    Plain {
        p: Proc,
        name: String,
        bytes: u64,
    },
}

impl EncoderSink {
    fn new(cfg: &RenderCfg, opts: &RenderOpts, enc_args: &[std::ffi::OsString]) -> Result<Self> {
        if cfg.out.format.is_null() {
            return Ok(Self::Null { bytes: 0 });
        }
        #[cfg(test)]
        ENCODERS_SPAWNED.with(|n| n.set(n.get() + 1));
        Ok(Self::Plain {
            p: Proc::spawn_writer("encode", &opts.tools.ffmpeg, enc_args)?,
            name: format!("ffmpeg {}", cfg.out.format.label()),
            bytes: 0,
        })
    }

    fn write(&mut self, buf: &[u8], hash: Option<&mut Sha256>) -> Result<()> {
        // The hash covers the samples handed to the encoder, which is what makes
        // two runs comparable regardless of how the container was written.
        if let Some(h) = hash {
            h.update(buf);
        }
        match self {
            Self::Null { bytes } => *bytes += buf.len() as u64,
            Self::Plain { p, name, bytes } => {
                if let Err(e) = p.write(buf) {
                    // The child's own stderr is the actual reason; a bare EPIPE
                    // tells the user nothing.
                    let tail = p.err_tail();
                    return Err(encoder_pipe_err(name, &tail, e));
                }
                *bytes += buf.len() as u64;
            }
        }
        Ok(())
    }

    fn bytes_written(&self) -> u64 {
        match self {
            Self::Null { bytes } => *bytes,
            Self::Plain { bytes, .. } => *bytes,
        }
    }

    fn finish(&mut self) -> Result<String> {
        match self {
            Self::Null { .. } => Ok("none (monitor only)".to_string()),
            Self::Plain { p, name, .. } => {
                p.finish()?;
                Ok(std::mem::take(name))
            }
        }
    }

    fn abort(&mut self) {
        match self {
            Self::Null { .. } => {}
            Self::Plain { p, .. } => p.kill(),
        }
    }
}

/// A closed pipe on the write side means the consumer died early; its stderr is
/// the real reason.
fn encoder_pipe_err(what: &str, err: &str, e: std::io::Error) -> Error {
    let said = err.trim();
    if said.is_empty() {
        Error::msg(format!(
            "the {what} encoder closed its input ({e}); it wrote no file"
        ))
    } else {
        Error::msg(format!("the {what} encoder died: {said}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::MASK_5_1;
    use crate::plus::RendererMode;

    /// The limiter's live readings reach the tap on the block that produced them,
    /// and only when the stage was built for a display.
    #[test]
    fn limiter_block_readings_reach_the_tap_when_telemetry_is_asked_for() {
        use std::sync::Mutex;
        const RATE: u32 = 48_000;

        /// One `limiter_block` reading: pre-gain, gain reduction, post-gain.
        type LimiterReading = (Vec<f32>, Vec<f32>, Vec<f32>);

        #[derive(Default)]
        struct Recorder {
            seen: Mutex<Option<LimiterReading>>,
        }
        impl SampleTap for Recorder {
            fn tap(&self, _planar: &[Option<&[f64]>; SLOTS], _l: &[f64], _r: &[f64], _n: usize) {}
            fn limiter_block(&self, pre: &[f32], gr: &[f32], post: &[f32]) {
                *self.seen.lock().unwrap() = Some((pre.to_vec(), gr.to_vec(), post.to_vec()));
            }
        }

        let loud = |n: usize| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    1.6 * (2.0 * std::f64::consts::PI * 997.0 * i as f64 / f64::from(RATE)).sin()
                })
                .collect()
        };
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -2.0;

        let (mut l, mut r) = (loud(2048), loud(2048));
        let tap = Recorder::default();
        let mut stage = PeakStage::new(&cfg, RATE, true).expect("valid render config");
        stage.process(&mut l, &mut r);
        stage.publish_limiter(&tap);
        let (pre, gr, post) = tap
            .seen
            .lock()
            .unwrap()
            .clone()
            .expect("the tap saw no limiter block");
        assert!(pre[0] > 1.0, "pre true peak: {pre:?}");
        assert!(gr[0] > 0.0, "gain reduction: {gr:?}");
        assert!(post[0] <= 1.0, "post true peak: {post:?}");

        // Without a display tap the stage must not pay for the readings.
        let (mut l, mut r) = (loud(2048), loud(2048));
        let quiet_tap = Recorder::default();
        let mut stage = PeakStage::new(&cfg, RATE, false).expect("valid render config");
        stage.process(&mut l, &mut r);
        stage.publish_limiter(&quiet_tap);
        assert!(
            quiet_tap.seen.lock().unwrap().is_none(),
            "telemetry ran unasked"
        );
    }

    /// The mastering tail is N-channel: a 12-channel render must limit every
    /// channel, not only the first pair, and the meter rack must publish one
    /// lane per channel.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_PREVIEW_STEREO_ONLY=1` forces the old
    /// `Limiter::enabled(..., 2)` construction, so the width assertions red
    /// first (left 2, right 12) before any sample is processed; were they
    /// bypassed, channels 3, 7 and 11 would also come out over the ceiling.
    #[test]
    fn preview_chain_limits_every_channel_of_a_twelve_channel_render() {
        use crate::meter::LimiterMeters;
        const RATE: u32 = 48_000;
        const CHANNELS: usize = 12;
        const FRAMES: usize = 6_144;
        const BLOCK: usize = 512;
        const CEILING: f64 = -1.0;

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = CEILING;
        // Independent gains so each channel's reduction is its own. Linked gain
        // (the production default) deliberately pulls the bed down with a loud
        // neighbour; that is the stereo image the product wants, but it would
        // hide a limiter that never processed the lane at all.
        cfg.limiter.link_transient = 0.0;
        cfg.limiter.link_release = 0.0;
        cfg.dc_block = false;
        cfg.output_gain_db = 0.0;

        let over = [0usize, 3, 7, 11];
        let tone = |channel: usize, n: usize| -> Vec<f64> {
            let amp = if over.contains(&channel) { 1.2 } else { 0.05 };
            let hz = 500.0 + 37.0 * channel as f64;
            (0..n)
                .map(|i| amp * (2.0 * std::f64::consts::PI * hz * i as f64 / f64::from(RATE)).sin())
                .collect()
        };
        let mut chans: Vec<Vec<f64>> = (0..CHANNELS).map(|c| tone(c, FRAMES)).collect();
        let dry = chans.clone();

        let mut chain = PreviewChain::with_channels(&cfg, RATE, true, CHANNELS);
        assert_eq!(chain.channels(), CHANNELS);
        assert_eq!(
            chain.limiter().expect("the limiter is on").channels(),
            CHANNELS,
            "the limiter was constructed for fewer channels than the render carries"
        );
        let meters = LimiterMeters::default();
        let mut gr = vec![0.0f64; CHANNELS];
        let mut i = 0;
        while i < FRAMES {
            let end = (i + BLOCK).min(FRAMES);
            {
                let mut planar: Vec<&mut [f64]> =
                    chans.iter_mut().map(|c| &mut c[i..end]).collect();
                chain.process_planar(&mut planar);
            }
            let limiter = chain.limiter().expect("the limiter is on");
            for (c, db) in limiter.block_gr_db().iter().enumerate() {
                gr[c] = gr[c].max(f64::from(*db));
            }
            meters.observe(
                limiter.block_pre_tp_lin(),
                limiter.block_gr_db(),
                limiter.block_post_tp_lin(),
            );
            i = end;
        }
        let tail = chain.limiter_mut().expect("the limiter is on").flush();
        assert_eq!(tail.len(), CHANNELS, "the flush tail lost channels");
        for (c, t) in tail.iter().enumerate() {
            chans[c].extend_from_slice(t);
        }

        // Every over-ceiling lane was reduced and every quiet lane was not:
        // each channel's gain state is its own.
        for &c in &over {
            assert!(
                gr[c] > 0.5,
                "channel {c} took only {:.3} dB of reduction",
                gr[c]
            );
        }
        for (c, db) in gr.iter().enumerate() {
            if !over.contains(&c) {
                assert!(
                    *db < 1e-9,
                    "quiet channel {c} was reduced by {db:.3} dB: gain leaked across channels"
                );
            }
        }

        // The per-channel ceiling holds as measured by the limiter's own post
        // meter — a second detector over the delivered samples, not the gain
        // arithmetic that produced them.
        let post = chain
            .limiter()
            .expect("the limiter is on")
            .per_channel_post_dbtp();
        assert_eq!(post.len(), CHANNELS, "per-channel report lost channels");
        for (c, db) in post.iter().enumerate() {
            assert!(
                *db <= CEILING + 1e-9,
                "channel {c} measures {db:+.3} dBTP over a {CEILING:+.1} dBTP ceiling"
            );
        }
        // ...and the loud lanes really came down rather than having been quiet
        // enough to pass: each is at least 1 dB below its dry true peak.
        for &c in &over {
            let mut dry_tp = TruePeak::new(Ratio::X8, 1);
            dry_tp.push_ch(0, &dry[c]);
            dry_tp.drain();
            assert!(
                post[c] < dry_tp.dbtp() - 1.0,
                "channel {c}: post {:+.3} dBTP vs dry {:+.3} dBTP",
                post[c],
                dry_tp.dbtp()
            );
        }

        // The meter rack grew past the legacy two lanes, and the loud lanes are
        // the ones carrying reduction.
        let reading = meters.take();
        assert_eq!(reading.channels.len(), CHANNELS, "meter rack lane count");
        for &c in &over {
            assert!(
                reading.channels[c].gr_db > 0.0,
                "meter lane {c} saw no reduction: {:?}",
                reading.channels[c]
            );
        }

        let round =
            |v: &[f64]| -> Vec<f64> { v.iter().map(|x| (x * 1000.0).round() / 1000.0).collect() };
        println!("per-channel GR (dB): {:?}", round(&gr));
        println!("per-channel post (dBTP): {:?}", round(&post));
    }

    /// The stereo path is the pre-refactor code, sample for sample.
    ///
    /// The reference spells out what `PreviewChain::process` does on the
    /// two-channel path: one `DcBlocker` per side, the `[left, right]` gain
    /// multiply, and `Limiter::enabled(..., 2)`. Bit equality pins composition,
    /// channel order and the per-sample arithmetic. The constructed width is
    /// pinned separately by the `channels()` assertion: `Limiter::process`
    /// limits `min(built, fed)` channels, so a wider limiter fed the same pair
    /// would still compare equal.
    #[test]
    fn stereo_preview_chain_is_bit_identical_to_the_direct_two_channel_chain() {
        const RATE: u32 = 48_000;
        const N: usize = 4_096;

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -4.0;
        cfg.dc_block = true;
        cfg.output_gain_db = -3.0;

        let mut seed = 0x0BAD_5EED_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let input_l: Vec<f64> = (0..N)
            .map(|i| {
                0.7 * next()
                    + 0.2 * (2.0 * std::f64::consts::PI * 441.0 * i as f64 / f64::from(RATE)).sin()
            })
            .collect();
        let input_r: Vec<f64> = (0..N)
            .map(|i| {
                0.7 * next()
                    - 0.2 * (2.0 * std::f64::consts::PI * 660.0 * i as f64 / f64::from(RATE)).sin()
            })
            .collect();

        // Reference: the old two-channel implementation, operation for operation.
        let mut ref_l = input_l.clone();
        let mut ref_r = input_r.clone();
        let mut dl = DcBlocker::new(RATE);
        let mut dr = DcBlocker::new(RATE);
        dl.process(&mut ref_l);
        dr.process(&mut ref_r);
        let gain = 10f64.powf(cfg.output_gain_db / 20.0);
        for buf in [&mut ref_l, &mut ref_r] {
            for x in buf.iter_mut() {
                *x *= gain;
            }
        }
        let mut ref_limiter = Limiter::enabled(cfg.limiter, RATE, BINAURAL_CHANNELS);
        ref_limiter.process(&mut [&mut ref_l[..], &mut ref_r[..]]);

        let mut chain = PreviewChain::with_channels(&cfg, RATE, false, BINAURAL_CHANNELS);
        assert_eq!(chain.channels(), BINAURAL_CHANNELS);
        let mut got_l = input_l;
        let mut got_r = input_r;
        chain.process(&mut got_l, &mut got_r);

        let bits = |v: &[f64]| -> Vec<u64> { v.iter().map(|x| x.to_bits()).collect() };
        assert_eq!(
            bits(&got_l),
            bits(&ref_l),
            "left differs from the direct chain"
        );
        assert_eq!(
            bits(&got_r),
            bits(&ref_r),
            "right differs from the direct chain"
        );

        let got_tail = chain.limiter_mut().expect("the limiter is on").flush();
        let ref_tail = ref_limiter.flush();
        assert_eq!(got_tail.len(), BINAURAL_CHANNELS);
        assert_eq!(ref_tail.len(), BINAURAL_CHANNELS);
        for c in 0..BINAURAL_CHANNELS {
            assert_eq!(bits(&got_tail[c]), bits(&ref_tail[c]), "tail channel {c}");
        }
    }

    /// A selected room on a 2.0 input needs the bed upmixer: Plus passes
    /// `MASK_STEREO` through untouched. The plan must warn instead of accepting
    /// an inert `--room` silently.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_ROOM_STEREO_WARN=1` drops the warning, so this
    /// test goes red.
    #[test]
    fn room_needs_bed_warning_is_the_stereo_room_without_the_upmix() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.upmix.enable = false;
        let warning = room_needs_bed_warning(&cfg, MASK_STEREO, 2)
            .expect("a selected room on 2.0 must warn when --upmix is off");
        assert!(warning.contains("--upmix"), "{warning}");
        assert!(warning.contains("2.0"), "{warning}");

        // Anechoic: nothing to render, nothing to warn about.
        cfg.plus.room_preset = RoomPreset::Anechoic;
        assert_eq!(room_needs_bed_warning(&cfg, MASK_STEREO, 2), None);

        // The upmixer is on: the bed renders the room.
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.upmix.enable = true;
        assert_eq!(room_needs_bed_warning(&cfg, MASK_STEREO, 2), None);

        // A multi-channel source renders its room without the upmixer.
        cfg.upmix.enable = false;
        assert_eq!(room_needs_bed_warning(&cfg, MASK_7_1, 8), None);

        // `--room-json` selects a room the same way as a preset.
        cfg.room_json = Some(PathBuf::from("room.json"));
        assert!(room_needs_bed_warning(&cfg, MASK_STEREO, 2).is_some());
    }

    /// `--upmix-layout hoa7` never runs the Plus room renderer, so a room with
    /// the HOA layout on a 2.0 source is a render-time refusal; the room warning
    /// must name that conflict instead of advising `--upmix`, which would only
    /// reach the refusal. On a multi-channel source the HOA engine cannot run at
    /// all, so the same warning must say that instead of offering an `--upmix`
    /// the render will not follow.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_ROOM_HOA_WARN=1` restores the pre-fix behavior
    /// (no warning on a multi-channel source, "pass --upmix" on stereo), so
    /// this test goes red.
    #[test]
    fn room_warning_names_the_hoa_conflict_instead_of_the_upmix_advice() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.upmix.enable = false;
        cfg.upmix.layout = UpmixLayout::Hoa7;
        let warning = room_needs_bed_warning(&cfg, MASK_STEREO, 2)
            .expect("a room with the hoa7 layout must warn about the conflict");
        assert!(warning.contains("hoa7"), "{warning}");
        assert!(
            warning.contains("does not run the Plus room renderer"),
            "{warning}"
        );
        assert!(warning.contains("7.1.4"), "{warning}");

        // The conflict is independent of the enable flag: with --upmix on the
        // render refuses the same pair.
        cfg.upmix.enable = true;
        assert!(room_needs_bed_warning(&cfg, MASK_STEREO, 2).is_some());

        // The HOA engine needs a 2.0 source. On a bed the layout is inert and
        // the room renders from the input's own channels, so the advice must
        // name that (no refusal, no --upmix) instead of going silent.
        cfg.upmix.enable = false;
        let bed = room_needs_bed_warning(&cfg, MASK_7_1, 8)
            .expect("hoa7 with a room on a bed source must say the layout is inert");
        assert!(bed.contains("8-channel"), "{bed}");
        assert!(bed.contains("2.0 source"), "{bed}");
        assert!(bed.contains("input's own bed"), "{bed}");
        assert!(bed.contains("7.1.4"), "{bed}");
        assert!(
            !bed.contains("refuses this pair"),
            "a bed source is not refused; the warning must not claim it is: {bed}"
        );

        // An anechoic plan has no room to conflict with the layout.
        cfg.plus.room_preset = RoomPreset::Anechoic;
        assert_eq!(room_needs_bed_warning(&cfg, MASK_STEREO, 2), None);
        assert_eq!(room_needs_bed_warning(&cfg, MASK_7_1, 8), None);
    }

    /// `--upmix-layout hoa7` names a binaural engine that only runs with
    /// `--upmix`; without it the layout is inert and the speaker bed renders.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_UPMIX_HOA_WITHOUT_ENABLE_WARN=1` drops the
    /// warning, so this test goes red.
    #[test]
    fn hoa_layout_without_the_upmix_is_warned() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.upmix.enable = false;
        cfg.upmix.layout = UpmixLayout::Hoa7;
        let warning = hoa_layout_without_upmix_warning(&cfg, MASK_STEREO, 2)
            .expect("hoa7 without --upmix must warn that the layout never runs");
        assert!(warning.contains("--upmix"), "{warning}");
        assert!(warning.contains("hoa7"), "{warning}");

        // On a source that already has a bed, `--upmix` never runs, so the
        // "pass --upmix" advice is unreachable; the warning must say the HOA
        // path needs a 2.0 source instead.
        let bed = hoa_layout_without_upmix_warning(&cfg, MASK_7_1, 8)
            .expect("hoa7 on a bed source must say the engine cannot run there");
        assert!(bed.contains("8-channel"), "{bed}");
        assert!(bed.contains("2.0 source"), "{bed}");
        assert!(bed.contains("drop --upmix-layout hoa7"), "{bed}");
        assert!(
            !bed.contains("pass --upmix"),
            "a bed source cannot follow 'pass --upmix': {bed}"
        );

        // With the upmixer on the HOA engine runs; its anechoic-room
        // precondition is checked at render time, not here.
        cfg.upmix.enable = true;
        assert_eq!(hoa_layout_without_upmix_warning(&cfg, MASK_STEREO, 2), None);

        // The planar beds are recorded inert by design on an Easy Mode plan,
        // so they are not warned about.
        cfg.upmix.enable = false;
        cfg.upmix.layout = UpmixLayout::Surround714;
        assert_eq!(hoa_layout_without_upmix_warning(&cfg, MASK_STEREO, 2), None);
    }

    /// `--upmix` builds its bed only from a 2.0 input; on a source that already
    /// has a bed the upmixer never runs and the flag is inert.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_UPMIX_NONSTEREO_WARN=1` drops the warning, so
    /// this test goes red.
    #[test]
    fn the_bed_upmixer_warns_when_it_cannot_run() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.upmix.enable = true;
        let warning = upmix_needs_stereo_warning(&cfg, MASK_5_1, 6)
            .expect("--upmix on a 5.1 source must warn that the upmixer is skipped");
        assert!(warning.contains("--upmix"), "{warning}");
        assert!(warning.contains("6 channels"), "{warning}");

        // A 2.0 source is the input the upmixer builds from.
        assert_eq!(upmix_needs_stereo_warning(&cfg, MASK_STEREO, 2), None);

        // The upmixer is off: nothing was requested.
        cfg.upmix.enable = false;
        assert_eq!(upmix_needs_stereo_warning(&cfg, MASK_5_1, 6), None);
    }

    /// The planar beds carry heights and the Plus renderer synthesizes 18-slot
    /// height kernels, so every bed layout is accepted.
    #[test]
    fn planar_upmix_beds_are_accepted_by_the_plus_renderer() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;

        check_upmix_mode(&cfg, MASK_STEREO).unwrap();

        // 9.1.6 carries heights too, and is accepted the same way.
        cfg.upmix.layout = UpmixLayout::Surround916;
        check_upmix_mode(&cfg, MASK_STEREO).unwrap();
        cfg.upmix.layout = UpmixLayout::Surround714;
        check_upmix_mode(&cfg, MASK_STEREO).unwrap();

        // Legacy keeps the 8-channel path.
        cfg.upmix.mode = UpmixMode::Legacy;
        check_upmix_mode(&cfg, MASK_STEREO).unwrap();

        // A non-stereo source never activates the upmixer, so its mode is moot.
        cfg.upmix.mode = UpmixMode::ExactItu;
        check_upmix_mode(&cfg, MASK_7_1).unwrap();
    }

    /// A zero block was clamped to one frame per block, so the pipeline paid its
    /// per-block cost once per sample and a 1 s 44.1 kHz file became 44,100
    /// blocks. Zero is refused; only the upper memory bounds are clamped.
    #[test]
    fn zero_pipeline_geometry_is_refused_not_clamped_to_one_sample() {
        let err = stage_geometry(0, 16).unwrap_err().to_string();
        assert!(
            err.contains("block must be at least one frame"),
            "the error must name the block: {err}"
        );
        let err = stage_geometry(4096, 0).unwrap_err().to_string();
        assert!(
            err.contains("queue_blocks must be at least one block"),
            "the error must name the queue: {err}"
        );
        assert_eq!(stage_geometry(4096, 16).unwrap(), (4096, 16));
        assert_eq!(stage_geometry(1 << 30, 1 << 20).unwrap(), (1 << 20, 4096));
    }

    /// The profile loader trusts this digest, so it must be the plain SHA-256 of
    /// the file's bytes (known-answer test) and a missing file must name the
    /// path instead of surfacing a bare errno.
    #[test]
    fn file_sha256_matches_the_known_digest_and_names_missing_files() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "abras-file-sha-test-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("abc.bin");
        std::fs::write(&path, b"abc").unwrap();

        let digest = file_sha256(&path).unwrap();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "SHA-256 of b\"abc\" must match the published digest"
        );

        let missing = dir.join("missing.bin");
        let err = file_sha256(&missing).unwrap_err().to_string();
        assert!(
            err.contains("missing.bin"),
            "the error must name the path: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// hoa7 is the anechoic binaural path: it needs no speaker height path,
    /// refuses the legacy engine (which would silently ignore the layout), and
    /// refuses a room — that keeps the bed upmix + LateHoaBus path, and the two
    /// renderers never run together. A `--head-mesh` is consumed by the HOA
    /// MagLS decoder, so it is accepted here.
    #[test]
    fn hoa7_anechoic_path_refuses_legacy_and_room_but_accepts_bem_head() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Hoa7;

        // hoa7 emits no speaker bed, so the bed layout is moot here.
        check_upmix_mode(&cfg, MASK_STEREO).unwrap();

        // The legacy engine emits a 7.1 bed and ignores the layout.
        cfg.upmix.mode = UpmixMode::Legacy;
        let err = check_upmix_mode(&cfg, MASK_STEREO).unwrap_err();
        assert!(err.to_string().contains("non-legacy"), "{err}");

        // A room render stays on the bed upmix + LateHoaBus.
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        let err = check_upmix_mode(&cfg, MASK_STEREO).unwrap_err();
        assert!(err.to_string().contains("LateHoaBus"), "{err}");

        // A custom room JSON is the same room path.
        cfg.plus.room_preset = RoomPreset::Anechoic;
        cfg.room_json = Some(PathBuf::from("room.json"));
        let err = check_upmix_mode(&cfg, MASK_STEREO).unwrap_err();
        assert!(err.to_string().contains("LateHoaBus"), "{err}");
        cfg.room_json = None;

        // The BEM head feeds the HOA MagLS decoder, so it is accepted here; the
        // mesh itself is validated when render_file builds the solver.
        cfg.head_mesh = Some(PathBuf::from("head.obj"));
        check_upmix_mode(&cfg, MASK_STEREO).unwrap();
        cfg.head_mesh = None;

        // A non-stereo source never activates the upmixer, so hoa7 is moot.
        cfg.upmix.mode = UpmixMode::Legacy;
        check_upmix_mode(&cfg, MASK_7_1).unwrap();
    }

    /// F4: an invalid room JSON must be refused before the decoder or encoder child
    /// exists and before anything is staged. On the pre-fix order the sink was opened
    /// first, so `ENCODERS_SPAWNED` was already 1 when the room parse failed.
    #[test]
    fn a_bad_room_json_is_refused_before_any_child_or_output() {
        let dir = workdir("bad-room-order");
        let room = dir.join("bad_room.json");
        std::fs::write(&room, "{ this is not json").unwrap();
        let mut cfg = RenderCfg::with_defaults();
        cfg.room_json = Some(room);
        assert_refused_before_any_child(&cfg, "bad-room-order", "invalid room json");
    }

    /// F4: an unparsable head mesh must be refused before the decoder or encoder child
    /// exists and before anything is staged.
    #[test]
    fn a_bad_head_mesh_is_refused_before_any_child_or_output() {
        let dir = workdir("bad-head-order");
        let mesh = dir.join("bad_head.obj");
        std::fs::write(&mesh, "this is not a wavefront obj\n").unwrap();
        let mut cfg = RenderCfg::with_defaults();
        cfg.head_mesh = Some(mesh);
        assert_refused_before_any_child(&cfg, "bad-head-order", "OBJ");
    }

    /// F4: a room with `--upmix-layout hoa7` is refused on a 2.0 source, and the
    /// refusal must happen before the decoder/encoder children exist and before
    /// anything is staged, like the other asset refusals. Under
    /// `ABRAS_SABOTAGE_UPMIX_CHECK_LATE=1` (the pre-fix order) the check runs only
    /// after the encoder sink is spawned, so the shared discriminator goes red.
    #[test]
    fn a_room_with_hoa7_is_refused_before_any_child_or_output() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::Immersive3d;
        cfg.upmix.layout = UpmixLayout::Hoa7;
        assert_refused_before_any_child(&cfg, "room-hoa-order", "Plus room renderer");
    }

    /// Shared F4 discriminator: the render must fail with `expected` in the message,
    /// with no encoder child spawned, no destination written and no staged sibling left.
    fn assert_refused_before_any_child(cfg: &RenderCfg, tag: &str, expected: &str) {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir(tag);
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 0.2);
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let out = out_dir.join("refused.wav");
        let opts = RenderOpts::new(&tools, &caps);

        ENCODERS_SPAWNED.with(|n| n.set(0));
        let err = render_file(&w, &out, cfg, &opts).unwrap_err();
        assert!(
            err.to_string().contains(expected),
            "unexpected error: {err}"
        );
        ENCODERS_SPAWNED.with(|n| {
            assert_eq!(
                n.get(),
                0,
                "the refusal happened after the encoder child was spawned"
            )
        });
        assert!(!out.exists(), "refused render wrote the destination");
        let leftovers: Vec<String> = std::fs::read_dir(&out_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".abras-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "refused render left staged files behind: {leftovers:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The engine emits beds in its own order; each must land on the speaker
    /// slot that names it, and the mask must be the bit-OR of those slots.
    #[test]
    fn upmix_route_names_every_bed_slot_exactly_once() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.upmix.enable = true;

        let legacy = upmix_route(&cfg);
        assert_eq!(legacy.mask, MASK_7_1);
        assert_eq!(legacy.slots, vec![0, 1, 2, 3, 4, 5, 9, 10]);

        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Surround714;
        let r714 = upmix_route(&cfg);
        assert_eq!(r714.mask, MASK_7_1_4);
        assert_eq!(r714.slots, vec![0, 1, 2, 3, 4, 5, 9, 10, 12, 14, 15, 17]);
        assert_eq!(r714.slots.len(), 12);

        cfg.upmix.layout = UpmixLayout::Surround916;
        let r916 = upmix_route(&cfg);
        assert_eq!(r916.mask, MASK_9_1_6);
        assert_eq!(
            r916.slots,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 13, 16]
        );
        assert_eq!(r916.slots.len(), 16);

        for route in [&legacy, &r714, &r916] {
            let mut seen = [false; SLOTS];
            let mut bits = 0u32;
            for &slot in &route.slots {
                assert!(!seen[slot], "slot {slot} claimed twice");
                seen[slot] = true;
                bits |= 1 << slot;
            }
            assert_eq!(
                bits, route.mask,
                "mask is not the bit-OR of the routed slots"
            );
        }
    }

    /// One block of beds must reach the renderer with each channel on its own
    /// slot; the failure this guards is a swapped height pair or a silent drop.
    #[test]
    fn upmix_bed_refs_put_each_channel_on_its_own_slot() {
        let mut cfg = RenderCfg::with_defaults();
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Surround916;
        let route = upmix_route(&cfg);
        let beds: Vec<Vec<f64>> = (0..16).map(|ch| vec![ch as f64; 4]).collect();
        let refs = upmix_bed_refs(&route, &beds, 4);
        for (ch, &slot) in route.slots.iter().enumerate() {
            let got = refs[slot].expect("slot must be filled");
            assert!(
                got.iter().all(|&v| v == ch as f64),
                "bed {ch} on slot {slot}"
            );
        }
        // 9.1.6 emission: FLC/FRC 6/7, SL/SR 8/9, TFL/TFR 10/11,
        // TBL/TBR 12/13, TFC/TBC 14/15.
        assert_eq!(refs[Slot::Tfl.index()].unwrap()[0], 10.0);
        assert_eq!(refs[Slot::Tfr.index()].unwrap()[0], 11.0);
        assert_eq!(refs[Slot::Tbl.index()].unwrap()[0], 12.0);
        assert_eq!(refs[Slot::Tbr.index()].unwrap()[0], 13.0);
        assert_eq!(refs[Slot::Tfc.index()].unwrap()[0], 14.0);
        assert_eq!(refs[Slot::Tbc.index()].unwrap()[0], 15.0);
        assert_eq!(refs[Slot::Flc.index()].unwrap()[0], 6.0);
        assert_eq!(refs[Slot::Frc.index()].unwrap()[0], 7.0);
        // Slots the layout does not carry stay empty.
        assert!(refs[Slot::Bc.index()].is_none());
        assert!(refs[Slot::Tc.index()].is_none());
    }

    /// The legacy engine now runs through `process_planar` and the route table;
    /// its render must stay bit-identical to the old `process()` + fixed 8-slot
    /// sequence it replaced.
    #[test]
    fn legacy_upmix_render_path_is_bit_identical_to_the_old_8ch_sequence() {
        let sr = 48_000;
        let n = 20_000;
        let left: Vec<f64> = (0..n)
            .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin())
            .collect();
        let right: Vec<f64> = (0..n)
            .map(|i| 0.4 * (2.0 * std::f64::consts::PI * 997.0 * i as f64 / sr as f64).sin())
            .collect();

        let mut rcfg = RenderCfg::with_defaults();
        rcfg.upmix.enable = true;
        rcfg.upmix.mode = UpmixMode::Legacy;
        let route = upmix_route(&rcfg);
        let old_slots: [usize; 8] = [
            Slot::Fl.index(),
            Slot::Fr.index(),
            Slot::Fc.index(),
            Slot::Lfe.index(),
            Slot::Bl.index(),
            Slot::Br.index(),
            Slot::Sl.index(),
            Slot::Sr.index(),
        ];
        assert_eq!(route.mask, MASK_7_1);
        assert_eq!(route.slots, old_slots.to_vec());

        let plus = rcfg.plus;
        let mut old_up = Upmixer::new(rcfg.upmix.clone(), sr);
        let mut new_up = Upmixer::new(rcfg.upmix.clone(), sr);
        let mut old_ren = Renderer::new(RendererMode::Plus, plus.clone(), MASK_7_1, sr);
        let mut new_ren = Renderer::new(RendererMode::Plus, plus, MASK_7_1, sr);

        let mut old_beds: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        let mut new_beds: Vec<Vec<f64>> = (0..8).map(|_| Vec::new()).collect();
        let mut old_l: Vec<f64> = Vec::new();
        let mut old_r: Vec<f64> = Vec::new();
        let mut new_l: Vec<f64> = Vec::new();
        let mut new_r: Vec<f64> = Vec::new();

        let chunks = [13usize, 1, 256, 997, 7, 1024];
        let mut pos = 0;
        let mut ci = 0;
        while pos < n {
            let step = chunks[ci % chunks.len()].min(n - pos);
            for v in &mut old_beds {
                v.clear();
            }
            for v in &mut new_beds {
                v.clear();
            }
            old_up.process(
                &left[pos..pos + step],
                &right[pos..pos + step],
                &mut old_beds,
            );
            new_up.process_planar(
                &left[pos..pos + step],
                &right[pos..pos + step],
                &mut new_beds,
            );
            let m = old_beds[0].len();
            assert_eq!(m, new_beds[0].len(), "engine latency diverged");
            if m > 0 {
                let mut refs_old: [Option<&[f64]>; SLOTS] = [None; SLOTS];
                for (ch, &slot) in old_slots.iter().enumerate() {
                    refs_old[slot] = Some(&old_beds[ch][..m]);
                }
                let refs_new = upmix_bed_refs(&route, &new_beds, m);
                let mut bl = vec![0.0; m];
                let mut br = vec![0.0; m];
                old_ren.process(&refs_old, &mut bl, &mut br, m);
                old_l.extend_from_slice(&bl);
                old_r.extend_from_slice(&br);
                let mut cl = vec![0.0; m];
                let mut cr = vec![0.0; m];
                new_ren.process(&refs_new, &mut cl, &mut cr, m);
                new_l.extend_from_slice(&cl);
                new_r.extend_from_slice(&cr);
            }
            pos += step;
            ci += 1;
        }

        for v in &mut old_beds {
            v.clear();
        }
        for v in &mut new_beds {
            v.clear();
        }
        old_up.flush(&mut old_beds);
        new_up.flush_planar(&mut new_beds);
        let m = old_beds[0].len();
        assert_eq!(m, new_beds[0].len());
        if m > 0 {
            let mut refs_old: [Option<&[f64]>; SLOTS] = [None; SLOTS];
            for (ch, &slot) in old_slots.iter().enumerate() {
                refs_old[slot] = Some(&old_beds[ch][..m]);
            }
            let refs_new = upmix_bed_refs(&route, &new_beds, m);
            let mut bl = vec![0.0; m];
            let mut br = vec![0.0; m];
            old_ren.process(&refs_old, &mut bl, &mut br, m);
            old_l.extend_from_slice(&bl);
            old_r.extend_from_slice(&br);
            let mut cl = vec![0.0; m];
            let mut cr = vec![0.0; m];
            new_ren.process(&refs_new, &mut cl, &mut cr, m);
            new_l.extend_from_slice(&cl);
            new_r.extend_from_slice(&cr);
        }

        assert_eq!(old_l.len(), new_l.len());
        for i in 0..old_l.len() {
            assert_eq!(
                old_l[i].to_bits(),
                new_l[i].to_bits(),
                "legacy left sample {i} moved"
            );
            assert_eq!(
                old_r[i].to_bits(),
                new_r[i].to_bits(),
                "legacy right sample {i} moved"
            );
        }
        assert!(
            old_l.iter().any(|&v| v != 0.0),
            "the equivalence check rendered silence"
        );
    }

    /// A real chunked 2.0 render through the planar engines and the Plus
    /// renderer: 7.1.4 and 9.1.6 must produce audible, finite stereo. This is
    /// the path the pipeline used to refuse outright.
    #[test]
    fn planar_upmix_renders_end_to_end_through_the_plus_renderer() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("upmix3d");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 1.0);
        let opts = RenderOpts::new(&tools, &caps);
        let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let diff = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max)
        };

        let planar = |name: &str, mode: UpmixMode, layout: UpmixLayout| {
            let mut cfg = RenderCfg::with_defaults();
            cfg.renderer = RendererMode::Plus;
            cfg.limiter.enable = false;
            cfg.upmix.enable = true;
            cfg.upmix.mode = mode;
            cfg.upmix.layout = layout;
            let out = dir.join(format!("{name}.flac"));
            let r = render_file(&w, &out, &cfg, &opts).unwrap();
            let want = match layout {
                UpmixLayout::Surround714 => MASK_7_1_4,
                UpmixLayout::Surround916 => MASK_9_1_6,
                UpmixLayout::Hoa7 => unreachable!("the bed test never renders hoa7"),
            };
            LAST_DSP_MASK.with(|m| {
                assert_eq!(
                    m.get(),
                    want,
                    "{name}: renderer was built with the wrong bed mask"
                )
            });
            let pcm = ffmpeg_to_f64(&tools, &out);
            assert!(
                r.frames >= 48_000,
                "{name}: only {} frames written",
                r.frames
            );
            assert!(peak(&pcm) > 1e-6, "{name}: render is silent");
            assert!(
                pcm.iter().all(|v| v.is_finite()),
                "{name}: non-finite samples"
            );
            pcm
        };

        let exact = planar("exact714", UpmixMode::ExactItu, UpmixLayout::Surround714);
        let immersive = planar("imm714", UpmixMode::Immersive3d, UpmixLayout::Surround714);
        let wide = planar("exact916", UpmixMode::ExactItu, UpmixLayout::Surround916);
        assert!(
            diff(&exact, &immersive) > 1e-4,
            "immersive-3d rendered exactly like exact-itu"
        );

        // 9.1.6 adds FLC/FRC and the top-centre pair; with wide_pan = 0 the
        // wide beds are silent, so the difference check is made with the
        // wide-pan send active, which only the 16-bed router has.
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.limiter.enable = false;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Surround916;
        cfg.upmix.wide_pan = 0.6;
        let out = dir.join("exact916wide.flac");
        render_file(&w, &out, &cfg, &opts).unwrap();
        LAST_DSP_MASK.with(|m| assert_eq!(m.get(), MASK_9_1_6, "9.1.6 wide-pan mask"));
        let wide_pan = ffmpeg_to_f64(&tools, &out);
        assert!(peak(&wide_pan) > 1e-6, "9.1.6 wide-pan render is silent");
        assert!(
            diff(&wide, &wide_pan) > 1e-4,
            "wide_pan changed nothing, so FLC/FRC never reached the renderer"
        );

        // The legacy engine keeps the 8-channel reference path.
        let mut legacy = RenderCfg::with_defaults();
        legacy.limiter.enable = false;
        legacy.upmix.enable = true;
        legacy.upmix.mode = UpmixMode::Legacy;
        let out = dir.join("legacy.flac");
        let r = render_file(&w, &out, &legacy, &opts).unwrap();
        LAST_DSP_MASK.with(|m| assert_eq!(m.get(), MASK_7_1, "legacy mask moved"));
        assert!(r.frames >= 48_000);
        let leg = ffmpeg_to_f64(&tools, &out);
        assert!(peak(&leg) > 1e-6, "legacy upmix render is silent");
        assert!(
            diff(&leg, &exact) > 1e-4,
            "legacy and exact-itu rendered identically"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// hoa7 end to end: the order-7 HOA encoder decodes L/R inside the hop and
    /// the speaker renderer is bypassed. The rendered file must match
    /// `HoaBinauralRenderer` driven directly on the same samples, including the
    /// fixed pose from `RenderOpts::pose`, and must carry the full causal tail
    /// (`n + latency_samples()`), not a trimmed one.
    #[test]
    fn hoa7_anechoic_render_matches_the_binaural_hoa_renderer() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("hoa7-e2e");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 1.0);

        let sr = 48_000u32;
        let pose = crate::tracking::Pose {
            yaw_deg: 30.0,
            ..crate::tracking::Pose::ZERO
        };
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Hoa7;

        let mut opts = RenderOpts::new(&tools, &caps);
        opts.pose = Some(pose);
        let out = dir.join("hoa7.flac");
        let report = render_file(&w, &out, &cfg, &opts).unwrap();
        LAST_DSP_MASK.with(|m| {
            assert_eq!(
                m.get(),
                MASK_STEREO,
                "hoa7 must not build a speaker bed (the renderer is bypassed)"
            )
        });

        // Direct reference over the same samples the pipeline decoded.
        let pcm = ffmpeg_to_f64(&tools, &w);
        let n = pcm.len() / 2;
        let left: Vec<f64> = (0..n).map(|i| pcm[2 * i]).collect();
        let right: Vec<f64> = (0..n).map(|i| pcm[2 * i + 1]).collect();
        let mut hoa = HoaBinauralRenderer::new(
            HoaUpmixCfg {
                center_extract: cfg.upmix.center_extract,
                stn_assist: cfg.upmix.stn_assist,
            },
            sr,
            MagLsDecoder::build(
                &HoaBinauralRenderer::bin_frequencies(sr),
                crate::scattering::SnowmanGeom::default(),
                2.0,
                343.0,
                true,
                0.35,
            ),
        );
        hoa.set_pose(
            pose.yaw_deg.to_radians(),
            pose.pitch_deg.to_radians(),
            pose.roll_deg.to_radians(),
        );
        let mut want: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
        let chunk = 4096usize;
        let mut i = 0;
        while i < n {
            let j = (i + chunk).min(n);
            hoa.process_planar(&left[i..j], &right[i..j], &mut want);
            i = j;
        }
        hoa.flush_planar(&mut want);

        let got = ffmpeg_to_f64(&tools, &out);
        assert_eq!(
            got.len() / 2,
            want[0].len(),
            "rendered length is not n + latency ({} vs {})",
            got.len() / 2,
            want[0].len()
        );
        let m = want[0].len();
        let mut max_diff = 0.0_f64;
        for i in 0..m {
            max_diff = max_diff.max((got[2 * i] - want[0][i]).abs());
            max_diff = max_diff.max((got[2 * i + 1] - want[1][i]).abs());
        }
        eprintln!(
            "hoa7 e2e: {m} frames ({n} in + {} latency), max |render - direct| {max_diff:.3e}",
            hoa.latency_samples()
        );
        assert!(
            max_diff < 1e-4,
            "hoa7 render differs from the direct HOA renderer by {max_diff:.3e}"
        );
        assert!(report.frames >= 48_000, "only {} frames", report.frames);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Silence through the order-7 HOA binaural path stays exact silence, and
    /// the full causal tail (`n + latency`) is still emitted.
    ///
    /// Two contracts meet here. The HOA path bypasses the speaker renderer, so a
    /// sample-exact zero is the observable that says the path really bypassed
    /// the bed. And a flush that trimmed the overlap-add tail would leave
    /// every file's last `latency` frames missing while all its samples are
    /// still zero; the length assertion is what catches that.
    /// `ABRAS_SABOTAGE_HOA7_SILENCE` injects a level above the 24-bit step and
    /// turns the zero check red.
    #[test]
    fn hoa7_silence_renders_exactly_zero_with_the_full_causal_tail() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("hoa7-silence");
        let sr = 48_000u32;
        let n = 24_000usize;
        let w = dir.join("silence.wav");
        crate::wav::write_pcm_s32(&w, sr, 2, &vec![0u8; n * 2 * 4]).unwrap();

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Hoa7;

        let opts = RenderOpts::new(&tools, &caps);
        let out = dir.join("silence.flac");
        let report = render_file(&w, &out, &cfg, &opts).unwrap();

        let pcm = ffmpeg_to_f64(&tools, &out);
        assert_eq!(pcm.len() % 2, 0);
        let frames = pcm.len() / 2;
        let latency = HoaBinauralRenderer::new(
            HoaUpmixCfg {
                center_extract: cfg.upmix.center_extract,
                stn_assist: cfg.upmix.stn_assist,
            },
            sr,
            MagLsDecoder::build(
                &HoaBinauralRenderer::bin_frequencies(sr),
                crate::scattering::SnowmanGeom::default(),
                2.0,
                343.0,
                true,
                0.35,
            ),
        )
        .latency_samples();
        assert_eq!(
            frames,
            n + latency,
            "the HOA tail was trimmed: {frames} frames for {n} in + {latency} latency"
        );
        if let Some((i, v)) = pcm.iter().enumerate().find(|(_, v)| **v != 0.0) {
            panic!("sample {i} is {v:e}, not silence");
        }
        assert!(
            report
                .sample_peak_dbfs
                .iter()
                .all(|v| *v == f64::NEG_INFINITY),
            "silence metered a peak: {:?}",
            report.sample_peak_dbfs
        );
        assert!(
            report.rms_dbfs.iter().all(|v| *v == f64::NEG_INFINITY),
            "silence metered an RMS: {:?}",
            report.rms_dbfs
        );
        assert!(
            report.dc_offset.iter().all(|v| *v == 0.0),
            "silence metered DC: {:?}",
            report.dc_offset
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A fixed pose is folded into the hoa7 decoder's MagLS weights once; no
    /// other renderer reads it. A pose on any other path would be silently
    /// ignored — the same silent-lie shape the `--sofa`/reference refusal
    /// exists for — so the render must refuse it before it writes anything.
    #[test]
    fn a_fixed_pose_outside_the_hoa7_path_is_refused() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("pose-refusal");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 1.0);

        // The plain path: no upmix at all, so nothing would read the pose.
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        cfg.out.format = OutFormat::Wav;
        let mut opts = RenderOpts::new(&tools, &caps);
        opts.pose = Some(crate::tracking::Pose {
            yaw_deg: 30.0,
            ..crate::tracking::Pose::ZERO
        });

        let out = dir.join("posed.wav");
        let err = render_file(&w, &out, &cfg, &opts)
            .expect_err("a pose outside the hoa7 path must be refused, not ignored");
        assert!(err.to_string().contains("hoa7"), "unhelpful refusal: {err}");
        assert!(
            !out.exists(),
            "the refusal must happen before anything is written"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `--head-mesh` must reach the hoa7 MagLS decoder. The BEM head and the
    /// Snowman head decode the same HOA stream differently, so rendering the
    /// same input with and without a mesh must differ measurably on the signal
    /// hops — a silent Snowman fallback renders the two files bit-identically
    /// and turns this red.
    ///
    /// The 8 kHz fixture keeps the BEM decoder build on the 1,025-bin grid's
    /// ~33 anchors below 4 kHz; a 48 kHz render runs the same path with ~60
    /// anchors below 24 kHz. Subdivision 3 (32.6 mm max edge) satisfies the
    /// measured-head `k*h <= 3` gate at the 4 kHz decoder top (k*h = 2.4);
    /// subdivision 2 (62.9 mm) is refused there (k*h = 4.6).
    #[test]
    fn hoa7_head_mesh_changes_the_binaural_render() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("hoa7-bem-head");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 8_000, 0.25);

        let mesh = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let obj = dir.join("head.obj");
        std::fs::write(&obj, mesh.to_obj_string()).unwrap();

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.upmix.layout = UpmixLayout::Hoa7;
        let opts = RenderOpts::new(&tools, &caps);

        let out_snow = dir.join("snow.wav");
        render_file(&w, &out_snow, &cfg, &opts).unwrap();
        cfg.head_mesh = Some(obj);
        let out_bem = dir.join("bem.wav");
        render_file(&w, &out_bem, &cfg, &opts).unwrap();

        let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let snow = ffmpeg_to_f64(&tools, &out_snow);
        let bem = ffmpeg_to_f64(&tools, &out_bem);
        assert_eq!(
            snow.len(),
            bem.len(),
            "the mesh must not change the hoa7 latency ({} vs {} samples)",
            snow.len(),
            bem.len()
        );
        assert!(peak(&snow) > 1e-6, "the Snowman render is silent");
        assert!(peak(&bem) > 1e-6, "the BEM render is silent");
        assert!(
            snow.iter().chain(bem.iter()).all(|v| v.is_finite()),
            "a hoa7 render carries a non-finite sample"
        );

        let hop = HoaBinauralRenderer::hop(8_000);
        let frames = snow.len() / 2;
        let mut hop_max = vec![0.0_f64; frames.div_ceil(hop)];
        let mut max_diff = 0.0_f64;
        for i in 0..frames {
            let d = (snow[2 * i] - bem[2 * i])
                .abs()
                .max((snow[2 * i + 1] - bem[2 * i + 1]).abs());
            max_diff = max_diff.max(d);
            let h = i / hop;
            if d > hop_max[h] {
                hop_max[h] = d;
            }
        }
        let worst_hop = hop_max
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        eprintln!(
            "hoa7 --head-mesh: {frames} frames, hop {hop}, max |BEM - Snowman| {max_diff:.3e} \
             at hop {worst_hop} (hop max {:.3e})",
            hop_max[worst_hop]
        );
        assert!(
            max_diff > 1e-3,
            "the BEM head and the Snowman head rendered identically (max |Δ| = {max_diff:.3e}); \
             --head-mesh did not reach the hoa7 decoder"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A mesh the BEM solver cannot use is a named refusal, not a Snowman
    /// fallback: the user asked for personalization, so silently rendering the
    /// Snowman head would hide the failure.
    #[test]
    fn hoa7_head_mesh_rejected_by_the_solver_is_an_error() {
        let freqs = HoaBinauralRenderer::bin_frequencies(8_000);
        // Four collinear vertices: every face is zero-area, so the solver has
        // no valid element and must reject the mesh.
        let flat = "v 0 0 0\nv 0.1 0 0\nv 0.2 0 0\nv 0.3 0 0\n\
                    f 1 2 3\nf 1 2 4\nf 2 3 4\nf 1 3 4\n";
        let mesh = TriangleMesh::from_obj_str(flat).unwrap();
        let err = hoa_binaural_decoder(&freqs, Some(&mesh), None, false).unwrap_err();
        assert!(err.to_string().contains("--head-mesh"), "{err}");
        assert!(err.to_string().contains("rejected"), "{err}");
    }

    /// The production 48 kHz grid (1,025 bins, ~60 anchors) requires max edge
    /// <= 6.82 mm for the measured-head `k*h <= 3` gate. The procedural fixture
    /// is 32.6 mm even at subdivision 3, so this probe asserts the typed refusal
    /// instead of a build time: at 48 kHz there is no build to time with a
    /// practical mesh. (Formerly `hoa7_bem_decoder_full_grid_build_time`, whose
    /// `.unwrap()` now panics on the refusal.) Run it with
    /// `cargo test -p abras-core --lib hoa7_bem_decoder_full_grid -- --ignored --nocapture`.
    #[test]
    #[ignore = "production 48 kHz BEM decoder grid; run with --ignored --nocapture"]
    fn hoa7_bem_decoder_full_grid_refused_by_kh_gate() {
        let mesh = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let freqs = HoaBinauralRenderer::bin_frequencies(48_000);
        let started = Instant::now();
        let err = hoa_binaural_decoder(&freqs, Some(&mesh), None, false)
            .expect_err("the k*h gate must refuse a 32.6 mm mesh at the 24 kHz decoder top");
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let msg = err.to_string();
        eprintln!("hoa7 48 kHz BEM decoder: refused after {ms:.1} ms: {msg}");
        assert!(msg.contains("under-resolved"), "{msg}");
        assert!(msg.contains("k*h"), "{msg}");
        assert!(
            msg.contains("6.8"),
            "the refusal must name the required max edge: {msg}"
        );
    }
    use crate::pcm::BitDepth;
    use crate::probe::probe_caps;
    use crate::stages::OutFormat;

    /// The repo-wide `ABRAS_REQUIRE_*` rule (`abras-gui/src/ab.rs::require_ffmpeg`):
    /// ffmpeg is a host tool, so a missing binary skips loudly by default and
    /// fails hard when the switch is set.
    fn require_ffmpeg_tests() -> bool {
        matches!(
            std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
            Ok("1") | Ok("true")
        )
    }

    /// Locate ffmpeg and probe it once per test. A machine without ffmpeg
    /// skips every render test loudly; `ABRAS_REQUIRE_FFMPEG_TESTS=1` turns
    /// that skip into a failure, so a gate cannot go green without exercising
    /// a single render.
    fn tools_ok() -> Option<(Tools, Caps)> {
        let t = Tools::discover();
        if !t.is_usable() {
            if require_ffmpeg_tests() {
                panic!(
                    "ffmpeg is required but Tools::discover found none ({}); \
                     ABRAS_REQUIRE_FFMPEG_TESTS=1",
                    t.describe()
                );
            }
            eprintln!(
                "skipping: no ffmpeg on PATH ({}); set ABRAS_REQUIRE_FFMPEG_TESTS=1 to make this a failure",
                t.describe()
            );
            return None;
        }
        let caps = probe_caps(&t);
        Some((t, caps))
    }

    /// Run `f` on a helper thread and fail if it has not finished in `budget`.
    ///
    /// A stalled pipe is the failure mode this crate has actually hit, and a
    /// stalled test hangs CI instead of reporting anything. So the stall itself is
    /// what these tests assert on.
    ///
    /// `budget` is the release-build deadline. The suite is unoptimised, and it
    /// runs several media renders in parallel, so a correct render can take an
    /// order of magnitude longer than its release timing. Scaling the deadline in
    /// debug builds keeps this a stall detector rather than a throughput test: a
    /// real stall never finishes at any scale, a slow machine does.
    fn with_watchdog<T, F>(mut budget: std::time::Duration, what: &str, f: F) -> T
    where
        T: std::fmt::Debug + Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        if cfg!(debug_assertions) {
            budget *= 8;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let label = what.to_string();
        std::thread::Builder::new()
            .name("abras-watchdog-subject".into())
            .spawn(move || {
                let _ = tx.send(f());
            })
            .unwrap();
        match rx.recv_timeout(budget) {
            Ok(v) => v,
            Err(_) => panic!(
                "{label} did not finish in {}s — it is stalled",
                budget.as_secs()
            ),
        }
    }

    fn workdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("abras-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// 8-channel WAV with an impulse at a distinct frame in each channel.
    fn impulse_wav(path: &Path, channels: u16, rate: u32) {
        let n = (rate / 4) as usize;
        let mut pcm = vec![0u8; n * channels as usize * 4];
        for c in 0..channels as usize {
            let frame = c * 97 + 13;
            let off = (frame * channels as usize + c) * 4;
            pcm[off..off + 4].copy_from_slice(&1_073_741_823i32.to_le_bytes());
        }
        crate::wav::write_pcm_s32(path, rate, channels, &pcm).unwrap();
    }

    /// The stage that could reorder channels is the *input* stage (decode plus
    /// whatever filters it runs), so that is where identity is asserted: an
    /// impulse in each of the 8 slots must arrive in the matching interleaved
    /// column and at the matching frame.
    #[test]
    fn input_stage_keeps_every_channel_in_its_own_slot() {
        let Some((tools, _caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("ident");
        let w = dir.join("imp8.wav");
        impulse_wav(&w, 8, 48000);

        let info = probe_audio(&tools, &w, 0).unwrap();
        let order = resolve_order(&RenderCfg::with_defaults(), &info).unwrap();
        assert_eq!(order.len(), 8);
        let mask = mask_of_speakers(&order);

        let (args, rate, ch) =
            input_args(&RenderCfg::with_defaults(), &info, mask, &w, None).unwrap();
        assert_eq!((rate, ch), (48000, 8));
        let samples = spawn_f64(&tools, &args);
        assert_eq!(samples.len(), 12000 * 8);

        let mut got = Vec::new();
        for c in 0..8usize {
            let mut best = (0usize, 0.0f64);
            for (frame, f) in samples.as_chunks::<8>().0.iter().enumerate() {
                if f[c].abs() > best.1 {
                    best = (frame, f[c].abs());
                }
            }
            assert!(best.1 > 0.49, "channel {c} lost its impulse");
            got.push(best.0);
        }
        let want: Vec<usize> = (0..8).map(|c| c * 97 + 13).collect();
        assert_eq!(got, want, "no channel may be reordered, folded or delayed");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn info_for(channels: usize, layout: Option<&str>) -> AudioInfo {
        AudioInfo {
            stream_index: 0,
            codec_name: "pcm_s24le".into(),
            profile: None,
            sample_rate: 48_000,
            channels,
            layout: layout.map(str::to_string),
            bits: Some(24),
            duration: 1.0,
        }
    }

    /// One impulse, in one channel, at frame 13.
    fn single_impulse_wav(path: &Path, channels: u16, rate: u32, channel: usize) {
        let n = (rate / 4) as usize;
        let mut pcm = vec![0u8; n * channels as usize * 4];
        let off = (13 * channels as usize + channel) * 4;
        pcm[off..off + 4].copy_from_slice(&1_073_741_823i32.to_le_bytes());
        crate::wav::write_pcm_s32(path, rate, channels, &pcm).unwrap();
    }

    /// The order is a sequence, not a set: the slot each interleaved column
    /// lands in must follow the stored position, heights included.
    #[test]
    fn eighteen_position_order_round_trips_in_planar_slot_order() {
        // `Speaker::ALL` is the 22-position vocabulary now; this test is the
        // 18-position WFX order, which is `ALL_18` verbatim.
        let all = Speaker::ALL_18.to_vec();
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(all.clone()));
        let info = info_for(18, None);

        let order = resolve_order(&cfg, &info).unwrap();
        assert_eq!(order, all, "the stored order is the order, not a set");
        assert_eq!(mask_of_speakers(&order), 0x3ffff);
        let slots: Vec<usize> = order.iter().map(|s| crate::dsp::slot_of(s.bit())).collect();
        assert_eq!(slots, (0..18).collect::<Vec<_>>());

        // Swapping FL and TFL must move the samples with them.
        let mut swapped = all.clone();
        swapped.swap(0, 12);
        cfg.order_v2 = Some(crate::stages::OrderV2::new(swapped.clone()));
        let order = resolve_order(&cfg, &info).unwrap();
        let slots: Vec<usize> = order.iter().map(|s| crate::dsp::slot_of(s.bit())).collect();
        assert_eq!(order, swapped);
        assert_eq!(
            (slots[0], slots[12]),
            (crate::dsp::slot_of(crate::dsp::CH_TFL), 0)
        );
    }

    /// A 7.1.4 tag is a real 12-channel layout with heights, and the Plus
    /// renderer takes it as-is.
    #[test]
    fn height_layouts_resolve_by_name() {
        let info = info_for(12, Some("7.1.4"));
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        let order = resolve_order(&cfg, &info).unwrap();
        assert_eq!(order, crate::mask::LAYOUT_7_1_4.to_vec());
        assert_eq!(mask_of_speakers(&order), 0x2d63f);

        // The default configuration is Plus too: heights are accepted.
        let order = resolve_order(&RenderCfg::with_defaults(), &info).unwrap();
        assert_eq!(order, crate::mask::LAYOUT_7_1_4.to_vec());
    }

    #[test]
    fn a_future_order_version_or_a_duplicate_channel_is_refused() {
        let info = info_for(12, Some("7.1.4"));
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.order_v2 = Some(crate::stages::OrderV2 {
            version: 3,
            channels: crate::mask::LAYOUT_7_1_4.to_vec(),
        });
        let err = resolve_order(&cfg, &info).unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported channel-order version 3"),
            "{err}"
        );

        let mut duplicate = crate::mask::LAYOUT_7_1_4.to_vec();
        duplicate[0] = Speaker::Fr;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(duplicate));
        let err = resolve_order(&cfg, &info).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");
    }

    /// `plan_file` is what `--dry-run` prints and the queue scan reads, and it
    /// is where the render merges its warnings from: an inert `--room` on a 2.0
    /// file must surface there. `ABRAS_SABOTAGE_ROOM_STEREO_WARN=1` drops it.
    #[test]
    fn plan_file_surfaces_the_stereo_room_warning() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("plan-room-warn");
        let w = dir.join("stereo.wav");
        impulse_wav(&w, 2, 48_000);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.upmix.enable = false;
        let plan = plan_file(&w, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            plan.warnings.iter().any(|w| w.contains("--upmix")),
            "a 2.0 render with a room and no --upmix must say the room is inert: {:?}",
            plan.warnings
        );

        // With the bed upmixer on the room renders, so the plan is silent.
        cfg.upmix.enable = true;
        let plan = plan_file(&w, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            !plan.warnings.iter().any(|w| w.contains("--upmix")),
            "the upmixed render must not warn: {:?}",
            plan.warnings
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A room with `--upmix-layout hoa7` is refused at render time by
    /// `check_upmix_mode`; the plan `--dry-run` prints must name that conflict
    /// instead of advising `--upmix`.
    /// `ABRAS_SABOTAGE_ROOM_HOA_WARN=1` restores the pre-fix text.
    #[test]
    fn plan_file_surfaces_the_room_hoa_conflict() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("plan-room-hoa");
        let w = dir.join("stereo.wav");
        impulse_wav(&w, 2, 48_000);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.upmix.enable = false;
        cfg.upmix.layout = UpmixLayout::Hoa7;
        let plan = plan_file(&w, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            plan.warnings
                .iter()
                .any(|w| w.contains("does not run the Plus room renderer")),
            "a room with the hoa7 layout must name the render-time refusal: {:?}",
            plan.warnings
        );

        // The planar layout keeps the ordinary "pass --upmix" advice.
        cfg.upmix.layout = UpmixLayout::Surround714;
        let plan = plan_file(&w, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            plan.warnings.iter().any(|w| w.contains("--upmix is off")),
            "a 7.1.4 room plan on 2.0 must still ask for --upmix: {:?}",
            plan.warnings
        );

        // On a source that already has a bed, the HOA engine cannot run and the
        // room renders from the input's own channels: the same plan warning must
        // say that rather than offer an `--upmix` the render will not follow.
        let bed = dir.join("bed5_1.wav");
        impulse_wav(&bed, 6, 48_000);
        cfg.upmix.layout = UpmixLayout::Hoa7;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(vec![
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
        ]));
        let plan = plan_file(&bed, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            plan.warnings
                .iter()
                .any(|w| w.contains("6-channel") && w.contains("input's own bed")),
            "a room with hoa7 on a 5.1 source must say the engine is inert there: {:?}",
            plan.warnings
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The two inert upmix selections surface on the plan `--dry-run` prints and
    /// the queue scan reads: an `hoa7` layout with the upmixer off, and
    /// `--upmix` on a source that already has a bed.
    /// `ABRAS_SABOTAGE_UPMIX_HOA_WITHOUT_ENABLE_WARN=1` and
    /// `ABRAS_SABOTAGE_UPMIX_NONSTEREO_WARN=1` drop them.
    #[test]
    fn plan_file_surfaces_the_upmix_skip_warnings() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("plan-upmix-warn");
        let stereo = dir.join("stereo.wav");
        impulse_wav(&stereo, 2, 48_000);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.upmix.enable = false;
        cfg.upmix.layout = UpmixLayout::Hoa7;
        let plan = plan_file(&stereo, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            plan.warnings.iter().any(|w| w.contains("hoa7")),
            "an hoa7 layout without --upmix must say the engine never runs: {:?}",
            plan.warnings
        );

        // `--upmix` on a 5.1 source: the bed already exists, so the upmixer is
        // skipped. The order is pinned so the mask does not depend on the
        // container's layout tag.
        let bed = dir.join("bed5_1.wav");
        impulse_wav(&bed, 6, 48_000);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::ExactItu;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(vec![
            Speaker::Fl,
            Speaker::Fr,
            Speaker::Fc,
            Speaker::Lfe,
            Speaker::Bl,
            Speaker::Br,
        ]));
        let plan = plan_file(&bed, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, MASK_5_1);
        assert!(
            plan.warnings.iter().any(|w| w.contains("6 channels")),
            "--upmix on a 5.1 source must say the upmixer is skipped: {:?}",
            plan.warnings
        );

        // The same 5.1 plan with the upmixer off is silent.
        cfg.upmix.enable = false;
        let plan = plan_file(&bed, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert!(
            !plan.warnings.iter().any(|w| w.contains("6 channels")),
            "a 5.1 render without --upmix must not warn: {:?}",
            plan.warnings
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// F1: `plan_file` and `render_file` must agree on every `check_upmix_mode`
    /// refusal. `--dry-run` and the queue scan read the plan, so a plan that
    /// looks renderable and fails only when the operator starts it is the bug;
    /// the pure check now runs in both. The valid anechoic `hoa7` pair is
    /// accepted by both.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_UPMIX_CHECK_LATE=1` removes the plan-time check
    /// (the pre-fix order), so the parity assertions go red.
    #[test]
    fn plan_and_render_agree_on_the_upmix_mode_refusals() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("upmix-parity");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 0.2);
        let opts = RenderOpts::new(&tools, &caps);

        let base = || {
            let mut cfg = RenderCfg::with_defaults();
            cfg.renderer = RendererMode::Plus;
            cfg.upmix.enable = true;
            cfg.upmix.layout = UpmixLayout::Hoa7;
            cfg
        };
        let mut legacy = base();
        legacy.upmix.mode = UpmixMode::Legacy;
        let mut room = base();
        room.upmix.mode = UpmixMode::ExactItu;
        room.plus.room_preset = RoomPreset::ControlRoom;
        let mut room_json = base();
        room_json.upmix.mode = UpmixMode::ExactItu;
        room_json.room_json = Some(dir.join("does-not-exist.json"));
        let mut anechoic = base();
        anechoic.upmix.mode = UpmixMode::ExactItu;

        for (tag, cfg) in [("legacy", legacy), ("room", room), ("room-json", room_json)] {
            let out = dir.join(format!("{tag}.wav"));
            let planned = plan_file(&w, &out, &cfg, &tools, &caps)
                .err()
                .map(|e| e.to_string());
            let rendered = render_file(&w, &out, &cfg, &opts)
                .err()
                .map(|e| e.to_string());
            assert_eq!(
                planned, rendered,
                "case {tag}: the plan and the render disagree on the refusal"
            );
            assert!(
                planned.is_some(),
                "case {tag}: the plan accepted a pair the render refuses"
            );
        }

        let out = dir.join("anechoic.wav");
        assert!(
            plan_file(&w, &out, &anechoic, &tools, &caps).is_ok(),
            "an anechoic hoa7 plan must be accepted"
        );
        assert!(
            render_file(&w, &out, &anechoic, &opts).is_ok(),
            "the render must accept the pair its plan accepted"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// F2: the plan must report the bed the DSP runs on, and the display tap must
    /// receive that same order. A 2.0 source through the 7.1.4 bed upmixer
    /// carries twelve lanes, not the two decoded input columns; the pre-fix plan
    /// reported the input order, so a display drew the stereo pair.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_PLAN_SOURCE_ORDER=1` restores the pre-fix plan,
    /// so the bed assertions go red.
    #[test]
    fn the_plan_reports_the_bed_the_tap_and_renderer_use() {
        use std::sync::Mutex;

        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("plan-bed");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 0.2);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::Immersive3d;
        cfg.upmix.layout = UpmixLayout::Surround714;

        let plan = plan_file(&w, &dir.join("o.wav"), &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, MASK_STEREO, "the decoded input stays 2.0");
        assert_eq!(plan.order_speakers, vec![Speaker::Fl, Speaker::Fr]);
        assert_eq!(plan.dsp_mask, MASK_7_1_4, "the DSP runs the upmix bed");
        let bed = crate::mask::speakers_from_mask(MASK_7_1_4).unwrap();
        assert_eq!(plan.dsp_order, bed, "the plan's bed order is the 7.1.4 set");
        assert_eq!(
            plan.geometry,
            crate::plus::SlotGeometry::for_speakers(&bed).id(),
            "the geometry must name the bed's table"
        );

        #[derive(Default)]
        struct OrderTap {
            order: Mutex<Vec<Speaker>>,
        }
        impl SampleTap for OrderTap {
            fn tap(&self, _planar: &[Option<&[f64]>; SLOTS], _l: &[f64], _r: &[f64], _n: usize) {}
            fn will_render_order(&self, order: &[Speaker]) {
                *self.order.lock().unwrap() = order.to_vec();
            }
        }
        let tap = Arc::new(OrderTap::default());
        let mut opts = RenderOpts::new(&tools, &caps);
        opts.tap = Some(tap.clone());
        render_file(&w, &dir.join("bed.wav"), &cfg, &opts).unwrap();
        assert_eq!(
            tap.order.lock().unwrap().clone(),
            plan.dsp_order,
            "the tap must receive the bed order the plan reports"
        );
        LAST_DSP_MASK.with(|m| {
            assert_eq!(
                m.get(),
                plan.dsp_mask,
                "the renderer's mask must be the plan's dsp mask"
            )
        });
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The `--dry-run --json` object must carry the bed the render will
    /// actually run beside the decoded input order, so an operator can see the
    /// upmix result before rendering. [`Plan::json`] is the object the CLI
    /// prints, so this pins the exact key names, hex shape and speaker-name
    /// list the dry run emits.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_PLAN_BED_DISPLAY=1` omits the two bed keys,
    /// restoring the pre-fix object, so the `dsp_mask`/`dsp_order` assertions
    /// go red. `ABRAS_SABOTAGE_PLAN_SOURCE_ORDER=1` instead reports the input
    /// as the bed, so the value assertions go red.
    #[test]
    fn the_dry_run_json_carries_the_bed_beside_the_input_order() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("plan-bed-json");
        let w = dir.join("stereo.wav");
        tone_wav(&w, 2, 48_000, 0.2);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.upmix.enable = true;
        cfg.upmix.mode = UpmixMode::Immersive3d;
        cfg.upmix.layout = UpmixLayout::Surround714;
        let plan = plan_file(&w, &dir.join("o.wav"), &cfg, &tools, &caps).unwrap();

        // The object `println_plan` prints for `--dry-run --json`.
        let json = plan.json();
        assert_eq!(json["mask"], "0x0003", "the input mask keeps its pad");
        assert_eq!(json["order_speakers"], serde_json::json!(["FL", "FR"]));
        assert_eq!(
            json["dsp_mask"], "0x2d63f",
            "the bed mask is the one the DSP runs"
        );
        assert_eq!(
            json["dsp_order"],
            serde_json::json!([
                "FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR"
            ]),
            "the bed order names the twelve speakers the renderer runs"
        );
        // The text dry run prints the same bed as one `bed:` line after the
        // input `layout:` line, formatted with `format_layout`.
        assert_eq!(
            crate::mask::format_layout(&plan.dsp_order),
            "FL FR FC LFE BL BR SL SR TFL TFR TBL TBR"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The plan is what `--dry-run` prints: an 18-position order must reach the
    /// ffmpeg relabel and keep the legacy projection for the display path.
    #[test]
    fn plan_for_eighteen_channels_names_the_full_order() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("plan18");
        let w = dir.join("imp18.wav");
        impulse_wav(&w, 18, 48_000);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(Speaker::ALL_18.to_vec()));
        let plan = plan_file(&w, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.channels, 18);
        assert_eq!(plan.mask, 0x3ffff);
        assert_eq!(plan.order_speakers, Speaker::ALL_18.to_vec());
        assert_eq!(
            plan.geometry,
            crate::plus::GeometryId::Wfx22,
            "an 18-position WFX order must not claim the BS.2051 table"
        );
        assert_eq!(
            plan.order,
            Slot::ALL.to_vec(),
            "the legacy projection keeps the 12 addressable positions"
        );
        assert!(
            plan.input_args
                .iter()
                .any(|a| a.contains("channelmap=channel_layout=0x3ffff")),
            "{:?}",
            plan.input_args
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The exact BS.2051 9.1.6 bed resolves to its own geometry, by explicit
    /// order and by its registered name.
    #[test]
    fn bs2051_order_resolves_to_the_bs2051_geometry() {
        let bed = crate::mask::LAYOUT_9_1_6_BS2051.to_vec();
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(bed.clone()));
        let info = info_for(16, None);
        let resolved = resolve_order(&cfg, &info).unwrap();
        assert_eq!(resolved, bed);
        assert_eq!(mask_of_speakers(&resolved), crate::dsp::MASK_9_1_6_BS2051);
        assert_eq!(
            crate::plus::SlotGeometry::for_speakers(&resolved).id(),
            crate::plus::GeometryId::Bs2051_916
        );

        // The name must resolve the same set without an explicit order.
        let info = info_for(16, Some("9.1.6(bs2051)"));
        let resolved = resolve_order(&RenderCfg::with_defaults(), &info).unwrap();
        assert_eq!(resolved, crate::mask::LAYOUT_9_1_6_BS2051.to_vec());
        assert_eq!(
            crate::plus::SlotGeometry::for_speakers(&resolved).id(),
            crate::plus::GeometryId::Bs2051_916
        );
    }

    /// The plan records the geometry (so the bank cache cannot hand a WFX bank
    /// to this layout) and relabels the stream with ffmpeg's composite names:
    /// the extension bits are ABRAS-internal, so a compact hex mask decodes as
    /// `unknown`.
    #[test]
    fn plan_for_bs2051_916_names_its_geometry() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let bed = crate::mask::LAYOUT_9_1_6_BS2051.to_vec();
        let dir = workdir("plan-bs2051");
        let w = dir.join("imp16.wav");
        impulse_wav(&w, 16, 48_000);
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(bed.clone()));
        let plan = plan_file(&w, &dir.join("o.flac"), &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.channels, 16);
        assert_eq!(plan.mask, crate::dsp::MASK_9_1_6_BS2051);
        assert_eq!(plan.order_speakers, bed);
        assert_eq!(plan.geometry, crate::plus::GeometryId::Bs2051_916);
        assert!(
            plan.input_args.iter().any(|a| a.contains(
                "channelmap=channel_layout=FL+FR+FC+LFE+WL+WR+SL+SR+BL+BR+TFL+TFR+TSL+TSR+TBL+TBR"
            )),
            "{:?}",
            plan.input_args
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `FLC` and `FWL` are different physical positions in the two tables, so
    /// an order naming both is refused instead of silently using one table.
    #[test]
    fn a_mixed_wfx_bs2051_order_is_refused() {
        let base = crate::mask::LAYOUT_9_1_6_BS2051;
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        let info = info_for(16, None);

        // WFX FLC alongside BS.2051 FWL.
        let mut order = base.to_vec();
        order[13] = Speaker::Flc; // replaces TSR
        cfg.order_v2 = Some(crate::stages::OrderV2::new(order));
        let err = resolve_order(&cfg, &info).unwrap_err();
        assert!(
            err.to_string()
                .contains("mixes the WFX and BS.2051 vocabularies"),
            "{err}"
        );
        assert!(
            err.to_string().contains("FLC") && err.to_string().contains("FWL"),
            "{err}"
        );

        // The top pair is covered by the same rule: TFC and TSL cannot coexist.
        let mut order = base.to_vec();
        order[13] = Speaker::Tfc; // replaces TSR
        cfg.order_v2 = Some(crate::stages::OrderV2::new(order));
        let err = resolve_order(&cfg, &info).unwrap_err();
        assert!(
            err.to_string().contains("TFC") && err.to_string().contains("TSL"),
            "{err}"
        );
    }

    /// A height impulse must arrive at the renderer, and must not produce the
    /// same output as the bed speaker it would have been folded into.
    #[test]
    fn height_channels_reach_the_render_instead_of_being_folded() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("h18");
        let mut cfg = RenderCfg::with_defaults();
        cfg.renderer = RendererMode::Plus;
        // Frame numbers are the measurement here; the limiter is late by design.
        cfg.limiter.enable = false;
        cfg.order_v2 = Some(crate::stages::OrderV2::new(Speaker::ALL_18.to_vec()));
        let opts = RenderOpts::new(&tools, &caps);
        let render = |name: &str, channel: usize| {
            let w = dir.join(format!("{name}.wav"));
            single_impulse_wav(&w, 18, 48_000, channel);
            let out = dir.join(format!("{name}.flac"));
            render_file(&w, &out, &cfg, &opts).unwrap();
            ffmpeg_to_f64(&tools, &out)
        };
        // Speaker::ALL_18 is ascending WFX bit order: FL is column 0, TFL is 12.
        let fl = render("fl", 0);
        let tfl = render("tfl", 12);
        let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(peak(&fl) > 1e-6, "the bed reference render is silent");
        assert!(peak(&tfl) > 1e-6, "TFL was dropped: the render is silent");
        let diff = fl
            .iter()
            .zip(&tfl)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            diff > 1e-3,
            "TFL rendered like FL, so it was folded: max|d|={diff:e}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[derive(serde::Deserialize)]
    struct LegacyGolden {
        order: Vec<Slot>,
        sha256: String,
    }

    /// A config written before heights existed has no `order_v2`, and its
    /// 12-slot `order` must still name the same slots and produce the same
    /// samples. The golden is the sample hash of the legacy path; the versioned
    /// form with the same speakers must agree with it byte for byte.
    #[test]
    fn stored_legacy_order_renders_byte_identically_to_the_versioned_form() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/legacy_order_7_1.json");
        let golden: LegacyGolden =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            golden.order.len(),
            12,
            "the fixture is a full 12-slot order"
        );

        let dir = workdir("legacy12");
        let w = dir.join("imp12.wav");
        impulse_wav(&w, 12, 48_000);

        let mut legacy = RenderCfg::with_defaults();
        legacy.renderer = RendererMode::Plus;
        legacy.limiter.enable = false;
        legacy.sha256 = true;
        legacy.order = Some(golden.order.clone());
        let mut versioned = legacy.clone();
        versioned.order = None;
        versioned.order_v2 = Some(crate::stages::OrderV2::new(
            golden.order.iter().map(|s| s.speaker()).collect(),
        ));

        // The old serialized shape must not grow a key it never had.
        let json = serde_json::to_value(&legacy).unwrap();
        assert!(
            json.get("order_v2").is_none(),
            "unused order_v2 leaked into the config"
        );
        assert_eq!(json["order"].as_array().unwrap().len(), 12);

        let a = dir.join("legacy.flac");
        let b = dir.join("versioned.flac");
        let ra = render_file(&w, &a, &legacy, &RenderOpts::new(&tools, &caps)).unwrap();
        let rb = render_file(&w, &b, &versioned, &RenderOpts::new(&tools, &caps)).unwrap();
        assert_eq!(
            ra.sha256.as_deref(),
            Some(golden.sha256.as_str()),
            "the legacy order no longer renders the golden samples"
        );
        assert_eq!(
            rb.sha256, ra.sha256,
            "the versioned form must render the same samples"
        );
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "the two files must be byte-identical"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// End to end, front left must stay front left and must not swap with the
    /// right ear — the failure mode that matters for a binaural downmixer.
    #[test]
    fn stereo_left_and_right_never_swap() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("swap");
        // Distinct impulse frames per channel: 13 in FL, 110 in FR.
        let rate = 48000u32;
        let n = (rate / 4) as usize;
        let mut pcm = vec![0u8; n * 2 * 4];
        for (c, frame) in [(0usize, 13usize), (1, 110)] {
            let off = (frame * 2 + c) * 4;
            pcm[off..off + 4].copy_from_slice(&1_073_741_823i32.to_le_bytes());
        }
        let w = dir.join("swap.wav");
        crate::wav::write_pcm_s32(&w, rate, 2, &pcm).unwrap();

        let out = dir.join("swap.flac");
        let opts = RenderOpts::new(&tools, &caps);
        // This one is about which port a source lands on, so the limiter is off: it is
        // late by design, and a test that read the impulse's frame number with it on
        // would be measuring latency rather than routing.
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        render_file(&w, &out, &cfg, &opts).unwrap();

        let back = ffmpeg_to_f64(&tools, &out);
        let peak_frame = |c: usize| {
            back.as_chunks::<2>()
                .0
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a[c].abs().total_cmp(&b[c].abs()))
                .map(|(i, _)| i)
                .unwrap()
        };
        assert_eq!(peak_frame(0), 13, "FL stayed in the left output");
        assert_eq!(peak_frame(1), 110, "FR stayed in the right output");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Run a produced command line and collect its f64 stream.
    fn spawn_f64<S: AsRef<std::ffi::OsStr>>(tools: &Tools, args: &[S]) -> Vec<f64> {
        let mut p = Proc::spawn_reader("decode", &tools.ffmpeg, args).unwrap();
        let mut raw = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let n = p.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
        }
        p.finish().unwrap();
        assert_eq!(raw.len() % 8, 0);
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    }

    /// A file that cannot hold what it was given says so, instead of borrowing the stream's
    /// true peak.
    ///
    /// The meter reads the signal before the encoder, and an s16 encoder cannot write a sample
    /// above full scale: it clamps. Without the second pass the report claims a crest the file
    /// does not contain, which is the worst kind of wrong number — it looks like evidence and
    /// agrees with itself. Measured on real material: a hot 7.1 render metered +0.233 dBTP
    /// arrived as an s16 WAV at +0.084 dBTP with sample peaks parked at -0.0003 dBFS.
    #[test]
    fn a_file_that_clamps_says_so_instead_of_borrowing_the_streams_number() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("delivered");
        let w = dir.join("hot.wav");
        impulse_wav(&w, 2, 48000);
        let opts = RenderOpts::new(&tools, &caps);
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        cfg.output_gain_db = 12.0; // overhang full scale on purpose
        cfg.out.format = OutFormat::Wav;
        cfg.out.depth = BitDepth::S16;
        let r = render_file(&w, &dir.join("hot16.wav"), &cfg, &opts).unwrap();
        assert!(
            r.true_peak_dbtp > 0.0,
            "the fixture must overhang full scale, metered {:+.2} dBTP",
            r.true_peak_dbtp
        );
        let d = r
            .delivered
            .as_ref()
            .expect("the file was written, so it can be measured");
        let over = d
            .sample_peak_dbfs
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        assert!(
            over <= 0.001,
            "s16 cannot hold a sample above full scale, measured {over:+.3} dBFS"
        );
        assert!(
            r.true_peak_dbtp - d.true_peak_dbtp > DELIVERED_TOLERANCE_DB,
            "the clamp is {:.3} dB deep and nothing noticed",
            r.true_peak_dbtp - d.true_peak_dbtp
        );
        let note = r
            .delivered_note
            .as_ref()
            .expect("a clamped file must be reported, not implied");
        assert!(
            note.contains("true peak moved"),
            "the note names the wrong thing: {note}"
        );
        // And both reach a human, not just the JSON: the headline line carries the file's own
        // number, and the note rides the shared warnings channel the CLI prints and the GUI
        // shows. A caveat nobody reads is a caveat nobody acts on.
        let line = r.one_line();
        assert!(
            line.contains("file "),
            "the headline hides the file's number: {line}"
        );
        assert!(
            r.warnings.iter().any(|w| w.contains("true peak moved")),
            "the note is missing from the shared warnings channel: {:?}",
            r.warnings
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The blocker's own shape, measured at the two ends that define it.
    ///
    /// A DC blocker is allowed exactly two behaviours: nothing at DC, everything at
    /// Nyquist. Anything else is a lowpass with a DC blocker's label on it, quietly
    /// spending the top octave of every file it is pointed at.
    /// Which DC offsets are worth a human's attention on a scanned line.
    #[test]
    fn a_dc_worth_reading_is_the_one_that_shouts() {
        assert!(
            Report::dc_notice(&[]).is_none(),
            "no channels is not a zero"
        );
        assert!(
            Report::dc_notice(&[1.9e-4, -1.8e-4]).is_none(),
            "810.mka's immaterial offset took the headline line"
        );
        assert!(Report::dc_notice(&[0.0, 0.0]).is_none());
        // The boundary is inclusive: 0.001 is the definition of the finding, not below it.
        assert!(
            Report::dc_notice(&[-Report::DC_NOTICE_FS]).is_some(),
            "the threshold itself was treated as below itself"
        );
        let big = Report::dc_notice(&[1.9e-4, -2.0e-2]).expect("a real offset stayed off");
        assert!(big.contains("-2.00e-2"), "{big}");
        assert!(
            big.contains("+1.90e-4"),
            "the channel beside the offender vanished: {big}"
        );
    }

    #[test]
    fn staging_files_are_siblings_and_never_share_a_name() {
        let d = std::path::Path::new("/music/album/track.flac");
        let a = staging_path(d);
        let b = staging_path(d);
        assert_eq!(
            a.parent(),
            d.parent(),
            "a staging file in another directory makes the publish a copy across filesystems"
        );
        assert_ne!(
            a, b,
            "two workers staging one name would overwrite each other"
        );
        for p in [&a, &b] {
            let n = p.file_name().unwrap().to_string_lossy().into_owned();
            assert!(n.starts_with(STAGING_PREFIX), "{n} is not hidden");
            assert!(
                n.ends_with(".flac"),
                "{n} dropped the extension ffmpeg chooses the muxer from"
            );
        }
    }

    #[test]
    fn the_dc_blocker_kills_dc_and_leaves_nyquist_alone() {
        // Long enough that the blocker's own settling is gone by the measurement window:
        // r^n at 5 Hz over half of 2^18 samples is e^-86, far below any tolerance below.
        const N: usize = 1 << 18;
        const HALF: usize = N / 2;

        let mut y = vec![0.25; N];
        let mut b = DcBlocker::new(48_000);
        b.process(&mut y);
        let standing = y[HALF..].iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        assert!(
            standing < 1e-12,
            "DC still standing at {standing:.3e} after {N} samples"
        );

        let mut s: Vec<f64> = (0..N)
            .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut b = DcBlocker::new(48_000);
        b.process(&mut s);
        let gain = s[HALF..].iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        assert!(
            (gain - 1.0).abs() < 1e-9,
            "Nyquist comes out at {gain} — the blocker is eating the top of the band"
        );
    }

    /// DC is metered on every render, and the opt-in blocker keeps an offset out of the
    /// limiter.
    ///
    /// The case worth building a control for is an offset arriving from a source or an
    /// IR — not anything the port itself produces, which has no residual-offset
    /// mechanism left. A limiter cannot tell an offset from level: it will spend gain
    /// reduction holding a DC value that never clips, and the dBTP it reports will
    /// include a peak that is not a transient.
    #[test]
    fn dc_is_metered_by_default_and_the_blocker_keeps_it_out_of_the_limiter() {
        const RATE: u32 = 48_000;
        const N: usize = 1 << 16;
        const SETTLE: usize = 1 << 15;
        // 750 Hz: a 64-sample period, which divides both windows exactly, so the tone
        // contributes nothing at all to a mean and every figure below is the offset's.
        const W: f64 = 2.0 * std::f64::consts::PI / 64.0;
        let pair = || {
            (
                (0..N)
                    .map(|k| 0.5 * (W * k as f64).sin() + 0.25)
                    .collect::<Vec<f64>>(),
                (0..N)
                    .map(|k| 0.5 * (W * k as f64).cos() - 0.125)
                    .collect::<Vec<f64>>(),
            )
        };

        // Metered, limiter out of the way, blocker off: the number has to be right before
        // anything is allowed to act on it.
        let (mut l, mut r) = pair();
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        let mut stage = PeakStage::new(&cfg, RATE, false).expect("valid render config");
        stage.process(&mut l, &mut r);
        let s = stage.summarize();
        assert!(
            (s.dc_offset[0] - 0.25).abs() < 1e-12,
            "left offset read {:?}",
            s.dc_offset
        );
        assert!(
            (s.dc_offset[1] + 0.125).abs() < 1e-12,
            "right offset read {:?}",
            s.dc_offset
        );

        // The same signal under a -4 dBTP ceiling, unblocked. The tone alone peaks at
        // -6.02 dBFS and would never be touched; the offset lifts it to -2.5 dBFS and the
        // limiter works for it.
        let (mut l, mut r) = pair();
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -4.0;
        let mut stage = PeakStage::new(&cfg, RATE, false).expect("valid render config");
        stage.process(&mut l, &mut r);
        let gr = stage
            .summarize()
            .limiter
            .expect("a ceiling was set")
            .max_gain_reduction_db;
        assert!(
            gr > 0.2,
            "+0.25 of DC put the peak under a -4 dBTP ceiling and the limiter took only {gr:.3} dB"
        );

        // Blocked over the whole file, then metered only from where the blocker has
        // settled: tau is 1528 samples, so 32768 is 21 of them. The window is what is
        // shortened, not the filtering — a mean taken over a span that includes a
        // filter's own settling measures the settling rather than the file, and would
        // report this working or broken either way.
        let (mut l, mut r) = pair();
        let mut dcs = [DcBlocker::new(RATE), DcBlocker::new(RATE)];
        dcs[0].process(&mut l);
        dcs[1].process(&mut r);
        let mut tail_l = l[SETTLE..].to_vec();
        let mut tail_r = r[SETTLE..].to_vec();
        // Drain the lookahead, which is what a render does at end of file and a bare
        // `process` call does not. Without this the mean is taken with 122 samples — 96 of
        // lookahead, 26 of detector delay — still sitting in the delay line, and 122 % 64
        // = 58 of them are an unfinished period out of a sum over 512. On this tone that
        // is worth +2.3e-5 on the left and +8.7e-5 on the right: two and three orders of
        // magnitude above the offset under test, and it fails looking exactly like the bug
        // the test was written to catch. A DC measurement that has not drained the pipeline
        // is measuring the pipeline's plumbing.
        //
        // The same cold-start lesson applies to the meter, not just the mean: a true-peak
        // FIR started fresh on a block that begins at a crest sees a step, and reports it
        // at +13.9 % (x8) — -4.89 dBTP for a tone whose sample peak is -6.02 dBFS. That is
        // the filter being correct about a discontinuity, and a reason to read a file's
        // numbers from its settled body rather than its first block.
        let mut drain_l = [0.0f64; 256];
        let mut drain_r = [0.0f64; 256];
        let mut stage = PeakStage::new(&cfg, RATE, false).expect("valid render config");
        stage.process(&mut tail_l, &mut tail_r);
        stage.process(&mut drain_l, &mut drain_r);
        let s = stage.summarize();
        let standing = s.dc_offset.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        assert!(
            standing < 1e-11,
            "the blocked tail still carries {standing:.3e} of offset"
        );
        let gr = s.limiter.expect("a ceiling was set").max_gain_reduction_db;
        assert_eq!(
            gr, 0.0,
            "the limiter is still holding down an offset it was never given: {gr} dB"
        );

        // Wiring, not arithmetic: the stage has to be the thing doing it. Measured over a
        // whole file from frame 0, which includes the blocker's settling — an honest
        // rendering starts with the blocker at rest, and its first 1528 samples still
        // carry some of what they were given. Ten times down is the claim being made.
        let (mut l, mut r) = pair();
        cfg.dc_block = true;
        let mut stage = PeakStage::new(&cfg, RATE, false).expect("valid render config");
        stage.process(&mut l, &mut r);
        let blocked = stage.summarize().dc_offset[0].abs();
        assert!(
            blocked < 0.025,
            "dc_block is on and the left channel still reports {blocked:.3e}"
        );
    }

    fn ffmpeg_to_f64(tools: &Tools, path: &Path) -> Vec<f64> {
        let mut args = vec![
            "-v".to_string(),
            "error".into(),
            "-nostdin".into(),
            "-i".into(),
        ];
        args.push(path.display().to_string());
        args.extend(
            ["-f", "f64le", "-c:a", "pcm_f64le", "-"]
                .iter()
                .map(|s| s.to_string()),
        );
        let mut p = Proc::spawn_reader("decode", &tools.ffmpeg, &args).unwrap();
        let mut raw = Vec::new();
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let n = p.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
        }
        p.finish().unwrap();
        assert_eq!(raw.len() % 8, 0);
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn refuses_to_overwrite_the_input() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("same");
        let w = dir.join("x.wav");
        impulse_wav(&w, 2, 48000);
        let cfg = RenderCfg::with_defaults();
        let opts = RenderOpts::new(&tools, &caps);
        assert!(matches!(
            render_file(&w, &w, &cfg, &opts),
            Err(Error::SameFile(_))
        ));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn existing_output_is_protected() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("exists");
        let w = dir.join("y.wav");
        impulse_wav(&w, 2, 48000);
        let out = dir.join("y.flac");
        std::fs::write(&out, b"keep me").unwrap();
        let opts = RenderOpts::new(&tools, &caps);
        assert!(matches!(
            render_file(&w, &out, &RenderCfg::with_defaults(), &opts),
            Err(Error::Exists(_))
        ));
        assert_eq!(std::fs::read(&out).unwrap(), b"keep me");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn stereo_input_passes_through_bit_exact() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("bypass");
        // 2-channel input reaches the bypass branch (mask == FL|FR).
        let w = dir.join("st.wav");
        impulse_wav(&w, 2, 48000);
        let out = dir.join("st.flac");
        let mut cfg = RenderCfg::with_defaults();
        cfg.sha256 = true;
        let opts = RenderOpts::new(&tools, &caps);
        let r = render_file(&w, &out, &cfg, &opts).unwrap();
        assert_eq!(r.mask, crate::dsp::MASK_STEREO);
        let a = r.sha256.clone().unwrap();
        // The two hashes answer different questions, and a reader who assumes they are
        // the same number will chase a phantom: `sha256` covers the sample stream, so it
        // is deliberately *not* what `sha256sum` prints for the file.
        let on_disk = {
            use crate::pcm::Sha256;
            let mut h = Sha256::new();
            h.update(&std::fs::read(&out).unwrap());
            h.finish_hex()
        };
        assert_eq!(
            r.file_sha256.as_deref(),
            Some(on_disk.as_str()),
            "file_sha256 must be the hash of the bytes on disk"
        );
        assert_ne!(
            a, on_disk,
            "the stream hash and the file hash are different scopes; if this ever flips, \
             one of them stopped meaning what it says"
        );
        // Same input, same config, same hash: rendering is deterministic.
        let out2 = dir.join("st2.flac");
        let mut cfg2 = cfg.clone();
        cfg2.out.overwrite = true;
        let r2 = render_file(&w, &out2, &cfg2, &opts).unwrap();
        assert_eq!(
            a,
            r2.sha256.unwrap(),
            "FLAC is deterministic, so hashes must match"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The per-file stage timers describe real, disjoint work: every bucket is a
    /// non-negative wall duration, their sum cannot exceed the render's own wall time,
    /// and the render bucket advanced on a real ffmpeg render.
    ///
    /// `ABRAS_SABOTAGE_STAGE_TIMER_ZERO=render` (un-gated on purpose, so the CLI's
    /// shipped-binary test can use the same switch) zeroes the render bucket and makes
    /// the `render > 0` assertion below red.
    #[test]
    fn stage_seconds_are_real_disjoint_and_bounded_by_wall_time() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("stage-timers");
        let src = dir.join("stage.wav");
        impulse_wav(&src, 2, 48_000);
        let out = dir.join("stage.flac");
        let opts = RenderOpts::new(&tools, &caps);
        let report = render_file(&src, &out, &RenderCfg::with_defaults(), &opts).unwrap();
        let stages = report.stage_seconds;

        for (name, value) in [
            ("decode", stages.decode),
            ("room", stages.room),
            ("bem", stages.bem),
            ("render", stages.render),
            ("master", stages.master),
            ("write", stages.write),
        ] {
            assert!(
                value.is_finite() && value >= 0.0,
                "{name} is not a wall-clock duration: {value}"
            );
        }
        // `wall_ms` truncates to whole milliseconds, so allow the sub-millisecond slop
        // that truncation can hide.
        let wall = report.wall_ms as f64 / 1000.0 + 0.002;
        assert!(
            stages.total() <= wall,
            "stage sum {:.6}s exceeds the file's wall time {:.6}s: {stages:?}",
            stages.total(),
            wall
        );
        assert!(
            stages.render > 0.0,
            "the render/convolution bucket never advanced: {stages:?}"
        );
        assert!(
            stages.write > 0.0,
            "the encoder/write bucket never advanced: {stages:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Real object-audio media is external and never checked in: set
    /// `ABRAS_SPATIAL_SAMPLE` to a `.mka` file to run the end-to-end tests.
    fn spatial_sample() -> Option<PathBuf> {
        let raw = std::env::var_os("ABRAS_SPATIAL_SAMPLE")?;
        let path = PathBuf::from(raw);
        // Unset is an explicit opt-out (the sample is a large external file); set
        // to a path that is not there is a typo, and silently skipping would turn
        // the only real object-audio end-to-end test green without rendering anything.
        assert!(
            path.is_file(),
            "ABRAS_SPATIAL_SAMPLE is set to {} but no such file exists; unset it to skip \
             the sample-media tests, or point it at a readable .mka",
            path.display()
        );
        Some(path)
    }

    #[test]
    fn renders_the_real_spatial_sample_end_to_end() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let Some(src) = spatial_sample() else {
            eprintln!("skipping: no sample media");
            return;
        };
        let dir = workdir("e2e");
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Flac { level: 8 };
        cfg.out.depth = BitDepth::S24;
        cfg.sha256 = true;
        let out = dir.join("e2e.flac");
        let opts = RenderOpts::new(&tools, &caps);
        let r = render_file(&src, &out, &cfg, &opts).unwrap();
        eprintln!("{}", r.one_line());
        eprintln!("chain:\n  {}", r.chain.join("\n  "));
        assert!(r.frames > 100_000);
        assert!(r.output_bytes > 1_000_000);
        // Throughput is a property of the optimised binary, not of the routing this
        // test is about. An unoptimised DSP runs many times slower and the suite runs
        // other media renders in parallel, so a realtime floor here would fail on a
        // loaded machine while the file was perfectly correct. The floor stays for
        // release runs, where it means what it says; the correctness assertions above
        // are the contract at every profile.
        if !cfg!(debug_assertions) {
            assert!(
                r.realtime_factor > 0.5,
                "render should keep ahead of realtime, got {}",
                r.realtime_factor
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn truehd_24bit_input_arrives_unchanged() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let Some(src) = spatial_sample() else {
            eprintln!("skipping: no sample media");
            return;
        };
        // The default config must not resample: the report says "decode only".
        let dir = workdir("exact");
        let opts = RenderOpts::new(&tools, &caps);
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Wav;
        cfg.out.depth = BitDepth::S32;
        let out = dir.join("t.wav");
        let r = render_file(&src, &out, &cfg, &opts).unwrap();
        assert_eq!(r.input_stage, InputStage::Passthrough.label());
        assert_eq!(r.working_rate, 48000);
        assert_eq!(r.output_rate, 48000, "no resample happened");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The default output: 24-bit FLAC written by ffmpeg. This route used to run
    /// as two children (`ffmpeg | flac`) and hung twice — once on `flac` options it
    /// rejected, once on a consumer that died without closing its channel. The
    /// second failure mode belongs to the pipe, not to the number of children, so
    /// the test stays: it asserts the file is really bps=24 *and* that the render
    /// finished inside a watchdog.
    #[test]
    fn flac24_encodes_a_long_file_without_stalling() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        if !caps.flac24 {
            eprintln!("skipping: this ffmpeg failed the 24-bit FLAC round-trip probe");
            return;
        }
        let dir = workdir("flac24");
        let w = dir.join("in.wav");
        // 30 s of 8-channel audio: long enough that flac would have written
        // megabytes of statistics had its stderr not been drained while it ran.
        let frames = 30 * 48000usize;
        let mut pcm = Vec::with_capacity(frames * 8 * 4);
        for i in 0..frames {
            let v: i32 = ((i as i32).wrapping_mul(7) & 0xffff) << 8;
            for c in 0..8i32 {
                pcm.extend_from_slice(&(v.wrapping_mul(c + 1)).to_le_bytes());
            }
        }
        crate::wav::write_pcm_s32(&w, 48000, 8, &pcm).unwrap();

        let out = dir.join("out.flac");
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Flac { level: 5 };
        cfg.out.depth = BitDepth::S24;
        // The watchdog thread cannot borrow, so owned copies go in and the
        // originals stay behind for the assertions.
        let (t2, c2, cfg2, w2, out2) = (
            tools.clone(),
            caps.clone(),
            cfg.clone(),
            w.clone(),
            out.clone(),
        );
        let r = with_watchdog(
            std::time::Duration::from_secs(120),
            "the 24-bit FLAC render",
            move || {
                let opts = RenderOpts::new(&t2, &c2);
                render_file(&w2, &out2, &cfg2, &opts)
            },
        )
        .unwrap();
        assert!(
            r.encoder.to_lowercase().contains("flac"),
            "encoder: {}",
            r.encoder
        );
        let (rate, ch, bps) = crate::probe::flac_streaminfo(&out).expect("FLAC stream info");
        assert_eq!((rate, ch, bps), (48000, 2, 24), "a true 24-bit FLAC file");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The live monitor on a real device clock, through the shared pipeline.
    ///
    /// Samples go to a sink that throws them away (`Monitor::open_quiet`), so this
    /// exercises cpal, the tap, the pacing and the meters **without making a sound**.
    /// On a machine with no discard device (CI) it skips; it never falls back to a
    /// device anybody could hear.
    #[cfg(feature = "monitor")]
    #[test]
    fn monitor_plays_a_render_to_a_discard_device() {
        let Some((_, info)) = crate::monitor::quiet_device() else {
            eprintln!("skipping: no sample-swallowing output device here");
            return;
        };
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("monitor");
        let w = dir.join("in.wav");
        // 4 s of tone in 8 channels, loud enough for the meters to see.
        let frames = 4 * 48000usize;
        let mut pcm = Vec::with_capacity(frames * 8 * 4);
        for i in 0..frames {
            let v = (1_500_000_000i32).wrapping_mul(((i % 97) as i32 - 48) / 48);
            for _ in 0..8 {
                pcm.extend_from_slice(&v.to_le_bytes());
            }
        }
        crate::wav::write_pcm_s32(&w, 48000, 8, &pcm).unwrap();

        let meters = Arc::new(crate::meter::Meters::new());
        let mon = Arc::new(
            crate::monitor::Monitor::open_quiet(2048, meters.clone())
                .expect("a discard device must open"),
        );
        assert!(
            is_discard_sink(mon.device()),
            "not a sink: {:?}",
            mon.device().name
        );
        mon.start().expect("the clock must start");

        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Null;
        // Follow the sink's clock, exactly as the CLI does when they disagree.
        cfg.out.resample = (info.sample_rate != 48000).then_some(info.sample_rate);
        let (tools, caps, cfg, w) = (tools.clone(), caps.clone(), cfg.clone(), w);
        let out = dir.join("must-not-exist.flac");
        let mon2 = mon.clone();
        let out2 = out.clone();
        let r = with_watchdog(
            std::time::Duration::from_secs(90),
            "the monitored render",
            move || {
                let mut opts = RenderOpts::new(&tools, &caps);
                opts.tap = Some(mon2.tap());
                render_file(&w, &out2, &cfg, &opts)
            },
        )
        .expect("a monitored render must finish");
        mon.stop();

        assert_eq!(r.output_bytes, 0, "monitoring writes no file");
        assert!(!out.exists(), "OutFormat::Null must not create an output");
        let s = mon.stats();
        assert!(s.played_frames > 0, "the device clock ran: {s:?}");
        assert!(
            mon.meters().peaks().iter().any(|&p| p > 0.0),
            "the meters saw the signal"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "monitor")]
    fn is_discard_sink(d: &crate::monitor::DeviceInfo) -> bool {
        crate::monitor::is_discard(d)
    }

    /// Steady-state RMS of each output channel, relative to `ref_rms`.
    fn render_gains(src: &Path, cfg: &RenderCfg, tools: &Tools, caps: &Caps) -> (f64, f64) {
        let out = src.with_extension("out.wav");
        let mut cfg = cfg.clone();
        cfg.out.format = OutFormat::Wav;
        cfg.out.depth = BitDepth::F64;
        cfg.out.overwrite = true;
        cfg.out.copy_metadata = false;
        cfg.limiter.enable = false;
        render_file(src, &out, &cfg, &RenderOpts::new(tools, caps)).expect("render");
        let o = std::process::Command::new(&tools.ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(&out)
            .args(["-f", "f64le", "-c:a", "pcm_f64le", "-"])
            .output()
            .unwrap();
        let v: Vec<f64> = o
            .stdout
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect();
        let half = v.len() / 4; // skip the first half of the frames: all-pass settling
        let rms = |c: usize| {
            let s: Vec<f64> = v[half * 2..].iter().skip(c).step_by(2).copied().collect();
            (s.iter().map(|x| x * x).sum::<f64>() / s.len() as f64).sqrt()
        };
        let reference = 0.25 / 2f64.sqrt();
        (rms(0) / reference, rms(1) / reference)
    }

    /// One speaker carries a tone, through the real ffmpeg decode, and the matrix gains it
    /// arrives with identify which slot it was routed to. A decode chain that converts
    /// between layouts instead of relabelling, or a layout table that reads a name as the
    /// wrong speakers, moves the tone to another slot and changes the gains.
    #[test]
    fn channels_reach_the_matrix_slot_they_are_labelled_with() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("chanid");
        let make = |name: &str, pan: &str| {
            let p = dir.join(name);
            let st = std::process::Command::new(&tools.ffmpeg)
                .args(["-v", "error", "-y", "-f", "lavfi", "-i"])
                .arg("sine=f=440:d=1:r=48000")
                .args(["-af", &format!("volume=2,{pan}"), "-c:a", "pcm_s24le"])
                .arg(&p)
                .status()
                .unwrap();
            assert!(st.success());
            p
        };
        let close = |got: (f64, f64), want: (f64, f64), what: &str| {
            assert!(
                (got.0 - want.0).abs() < 0.01 && (got.1 - want.1).abs() < 0.01,
                "{what}: gains {got:?}, expected {want:?}"
            );
        };
        let cfg = RenderCfg::with_defaults();

        // ffmpeg's 6.1 is FL FR FC LFE BC SL SR: a side-left tone arrives through
        // the side-left kernels, not the back pair's.
        let sl61 = make("sl61.wav", "pan=6.1|SL=c0");
        close(
            render_gains(&sl61, &cfg, &tools, &caps),
            (0.653, 0.515),
            "6.1 SL",
        );

        // An explicit order relabels the planes in place. The seventh plane of a file
        // labelled 7.1 (SL there), declared BC, arrives as BC (symmetric to both
        // ears); a layout conversion would have remixed it to wherever 7.1's SL maps
        // instead.
        let sl71 = make("sl71.wav", "pan=7.1|SL=c0");
        let mut forced = cfg.clone();
        forced.order = Some(vec![
            Slot::Fl,
            Slot::Fr,
            Slot::Fc,
            Slot::Lfe,
            Slot::Bl,
            Slot::Br,
            Slot::Bc,
            Slot::Tc,
        ]);
        close(
            render_gains(&sl71, &forced, &tools, &caps),
            (0.583, 0.621),
            "forced BC",
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An encoder child that dies at once must **abort** the render, not strand the
    /// DSP on a stdin pipe nothing will ever read again.
    #[test]
    fn a_dead_encoder_aborts_instead_of_hanging() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };

        let dir = workdir("deadenc");
        let w = dir.join("in.wav");
        impulse_wav(&w, 8, 48000);
        // An output path that cannot be opened makes ffmpeg exit at init while the
        // decoder is still feeding us — the encoder-is-gone case, with a working
        // ffmpeg on the decode side so the decode cannot mask it. Its parent is a
        // regular file: the pre-flight checks pass (the parent "exists", the output
        // does not), and only the encoder's open fails, even when run as root.
        let blocker = dir.join("not-a-dir");
        std::fs::write(&blocker, b"x").unwrap();
        let out = blocker.join("out.flac");
        let mut cfg = RenderCfg::with_defaults();
        cfg.out.format = OutFormat::Flac { level: 5 };
        cfg.out.depth = BitDepth::S24;
        let (t2, c2, cfg2, w2, out2) = (
            tools.clone(),
            caps.clone(),
            cfg.clone(),
            w.clone(),
            out.clone(),
        );
        let e = with_watchdog(
            std::time::Duration::from_secs(60),
            "the render against a dead encoder",
            move || {
                let opts = RenderOpts::new(&t2, &c2);
                render_file(&w2, &out2, &cfg2, &opts)
            },
        )
        .expect_err("an encoder that exits immediately cannot succeed");
        // The pre-flight refusals are SameFile and Exists on the destination. An
        // encoder that dies at open comes back as the Msg encoder_pipe_err builds from
        // its stderr — that is the informative one — so the discrimination here is a
        // negative one, and the message assertions below pin the rest of it down.
        assert!(
            !matches!(e, Error::SameFile(_) | Error::Exists(_)),
            "the encoder's own failure, not a pre-flight refusal: {e:?}"
        );
        let msg = e.to_string().to_lowercase();
        assert!(
            msg.contains("flac"),
            "the error must name the encoder that died: {msg}"
        );
        assert!(
            !msg.trim().ends_with(':') && !msg.trim().ends_with("aborted"),
            "the error must carry a reason, not trail off: {msg}"
        );
        assert!(
            !out.exists(),
            "a failed encode leaves no file behind: {msg}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A near-full-scale impulse is the cleanest true-peak fixture available: the
    /// inter-sample peak of an isolated impulse *is* its sample value, so a detector that
    /// reads materially above it is reporting its own ringing.
    fn impulse_dbfs() -> f64 {
        crate::tp::db_from_peak(1_073_741_823.0 / (1u32 << 31) as f64)
    }

    fn tone_wav(path: &Path, channels: u16, rate: u32, seconds: f64) {
        let n = (rate as f64 * seconds) as usize;
        let amp = 0.99f64;
        let mut pcm = vec![0u8; n * channels as usize * 4];
        for i in 0..n {
            // 440 Hz on one channel, 997 Hz on the other: two crest factors, and a beat
            // between them that puts inter-sample peaks well above either sample peak.
            for c in 0..channels as usize {
                let f = if c == 0 { 440.0 } else { 997.0 };
                let v = amp * (2.0 * std::f64::consts::PI * f * i as f64 / rate as f64).sin();
                let q = (v * (1i64 << 31) as f64).clamp(-2147483648.0, 2147483647.0) as i32;
                let off = (i * channels as usize + c) * 4;
                pcm[off..off + 4].copy_from_slice(&q.to_le_bytes());
            }
        }
        crate::wav::write_pcm_s32(path, rate, channels, &pcm).unwrap();
    }

    #[test]
    fn a_render_reports_the_true_peak_of_what_it_wrote() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("tp-meter");
        let w = dir.join("imp.wav");
        impulse_wav(&w, 2, 48000);
        let opts = RenderOpts::new(&tools, &caps);
        // Asked for no limiter on purpose: the point below is that the reported true peak
        // is the impulse's own level, which is only true of a render nothing limited.
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        let r = render_file(&w, &dir.join("imp.flac"), &cfg, &opts).unwrap();
        // The default meter is strict ITU-R BS.1770-5 Annex 2 Ratio::X4 without sample floor:
        // its 48-tap FIR response to an isolated impulse peaks at its largest coefficient (0.972),
        // which evaluates to impulse_dbfs() - 0.247 dB (-6.27 dBTP).
        let itu_x4_impulse_dbtp = impulse_dbfs() + 20.0 * 0.972f64.log10();
        assert!(
            (r.true_peak_dbtp - itu_x4_impulse_dbtp).abs() < 0.05,
            "reported {:+.2} dBTP, expected ITU Annex 2 impulse peak at {:+.2} dBTP (impulse sample at {:+.2} dBFS)",
            r.true_peak_dbtp,
            itu_x4_impulse_dbtp,
            impulse_dbfs()
        );
        assert_eq!(r.per_channel_true_peak_dbtp.len(), 2);
        assert_eq!(r.true_peak_ratio, Ratio::X4);
        assert!(r.limiter.is_none(), "this render asked for no limiter");
        assert!(r.one_line().contains("tp "), "{}", r.one_line());

        // With a floored meter (Ratio::X8), the centre-tap floor catches the sample peak exactly:
        cfg.true_peak = Ratio::X8;
        let r8 = render_file(&w, &dir.join("imp8.flac"), &cfg, &opts).unwrap();
        assert!(
            (r8.true_peak_dbtp - impulse_dbfs()).abs() < 0.05,
            "reported {:+.2} dBTP with X8, impulse sits at {:+.2} dBFS",
            r8.true_peak_dbtp,
            impulse_dbfs()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A crest in the last samples of a file is measured — with the limiter off.
    ///
    /// The meter is a polyphase bank with a group delay of several samples, so the
    /// interpolated output describing a peak in the final frames has not been produced when
    /// input stops. Running the memory out with silence is the difference between "the
    /// true peak of this file" and "the true peak of everything except its last few
    /// samples". The case that needs it most is the render with no limiter: it has no flush
    /// tail to lean on, and it is the path whose numbers get quoted as the untouched one.
    #[test]
    fn a_crest_in_the_final_samples_is_measured_with_the_limiter_off() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("tp-tail");
        let w = dir.join("tail.wav");
        // Four samples of a 12 kHz tone at 45° — [+0.707, +0.707, -0.707, -0.707] — and
        // nothing else in the file. The sample peak is -3.01 dBFS; the band-limited peak is
        // the tone's own 0 dBFS, and it sits between those samples, in the last few frames.
        // A longer burst would not test this: a sustained tone has crests throughout, so
        // losing the interpolated outputs of the final group delay costs the reading
        // nothing, which is exactly how this fixture first failed to fail.
        let n = 1024usize;
        let mut pcm = vec![0u8; n * 2 * 4];
        let pat = [
            1_518_500_350i32,
            1_518_500_350,
            -1_518_500_350,
            -1_518_500_350,
        ];
        for (k, &v) in pat.iter().enumerate() {
            let base = (n - pat.len() + k) * 2 * 4;
            for c in 0..2usize {
                pcm[base + c * 4..base + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        crate::wav::write_pcm_s32(&w, 48000, 2, &pcm).unwrap();
        let opts = RenderOpts::new(&tools, &caps);
        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = false;
        let r = render_file(&w, &dir.join("t.flac"), &cfg, &opts).unwrap();
        let samp = r
            .sample_peak_dbfs
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        assert!(
            samp > -3.10 && samp < -2.95,
            "sample peak {samp:+.3} is not the pattern's -3.01: the tail was not accumulated"
        );
        assert!(
            r.true_peak_dbtp > samp + 1.0,
            "true peak {:+.2} dBTP is barely off a sample peak of {samp:+.2}: the interpolated \
             crest in the file's last frames was never measured, because nothing ran the \
             meter's filter memory out at end of input",
            r.true_peak_dbtp,
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Metering is a measurement. Choosing a different ratio may not move a byte, which
    /// is what lets the GUI offer x32 without invalidating a previously published hash.
    #[test]
    fn the_meter_ratio_changes_no_output_bytes() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("tp-ratio");
        let w = dir.join("tone.wav");
        tone_wav(&w, 2, 48000, 0.05);
        let opts = RenderOpts::new(&tools, &caps);
        let ratios = [Ratio::X2, Ratio::X4, Ratio::X32];
        let mut bytes: Vec<Vec<u8>> = Vec::new();
        let mut read: Vec<f64> = Vec::new();
        for &ratio in &ratios {
            let mut cfg = RenderCfg::with_defaults();
            cfg.true_peak = ratio;
            let out = dir.join(format!("x{}.flac", ratio.n()));
            let r = render_file(&w, &out, &cfg, &opts).unwrap();
            bytes.push(std::fs::read(&out).unwrap());
            read.push(r.true_peak_dbtp);
        }
        assert_eq!(bytes[0], bytes[1], "x2 and x4 wrote different files");
        assert_eq!(bytes[1], bytes[2], "x4 and x32 wrote different files");
        // The gap this test used to assert — x2 reading below x32 — was coarse-grid
        // error, and peak refinement removes it, so the ratios now agree instead of
        // disagreeing in a known direction. What still separates them is the guard band
        // and the latency, which is the honest difference. Checked against the deepest
        // reading on the same bytes, within the error both ratios claim.
        let best = read[2];
        let best_err = Ratio::X32.worst_underread_db() + Ratio::X32.worst_overread_db();
        for (&ratio, &got) in ratios.iter().zip(&read) {
            let budget = ratio.worst_underread_db() + ratio.worst_overread_db() + best_err;
            assert!(
                (got - best).abs() <= budget + 1e-9,
                "{ratio} read {got:+.4} dBTP against x32's {best:+.4}, more than the \
                 {budget:.2} dB the two ratios together allow"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The finished-file ceiling grader: a fixed x8 true-peak meter over the
    /// delivered samples, the same measurement `abras-verify`'s mastering
    /// check applies. `limiter.rs`'s test module has the same helper
    /// (`delivered_dbtp`), but it is private to that module, so the equivalent
    /// lives here for the pipeline's file-level tests.
    fn delivered_dbtp(pcm: &[f64], channels: usize) -> f64 {
        let mut meter = TruePeak::new(Ratio::X8, channels.max(1));
        meter.push_interleaved(pcm);
        meter.dbtp()
    }

    /// The claim a user actually cares about, checked on the file rather than inside the
    /// limiter: decode what was written, measure it independently, stay under the ceiling.
    #[test]
    fn the_finished_file_respects_the_ceiling() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("tp-limit");
        let w = dir.join("tone.wav");
        tone_wav(&w, 2, 48000, 0.4);
        // The delivered-file bound below is the reason this test can be perturbed: with
        // `ABRAS_SABOTAGE_DELIVERED_OVER_CEILING=1` the file lands 0.4 dB over the
        // ceiling while the limiter's own X4 `post_dbtp` (read before that trim) still
        // reads within it, so only this independent X8 measurement of the decoded file
        // sees the overshoot.
        let opts = RenderOpts::new(&tools, &caps);

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter = crate::limiter::Cfg {
            enable: true,
            ceiling_db: -6.0,
            ratio: Ratio::X4,
            lookahead_ms: 1.0,
            ..crate::limiter::Cfg::default()
        };
        let out = dir.join("limited.wav");
        let r = render_file(&w, &out, &cfg, &opts).unwrap();

        let l = r.limiter.expect("a limited render must report the limiter");
        assert!(
            l.post_dbtp <= -6.0 + 0.01,
            "limiter reported post {:+.2} dBTP against a -6.00 dBTP ceiling",
            l.post_dbtp
        );
        assert!(l.pre_dbtp > -6.0, "the input was never over the ceiling");
        assert!(l.max_gain_reduction_db > 0.0, "the limiter never engaged");

        // Independent measurement of the bytes on disk, with a detector that shares no
        // state with the one that made the gain decisions, at the ratio the verifier
        // grades delivered files with (`abras-verify`'s mastering check uses `X8`). Its
        // documented worst under-read at or below 0.45 fs is the only allowance this
        // bound needs; the old +0.05 dB was hand-tuned slack around a meter (`X4`,
        // 0.60 dB under-read) too weak to see an overshoot the verifier would catch.
        let pcm = ffmpeg_to_f64(&tools, &out);
        let bound = -6.0 + Ratio::X8.worst_underread_db();
        let delivered = delivered_dbtp(&pcm, 2);
        assert!(
            delivered <= bound,
            "the file measures {delivered:+.2} dBTP, past the {bound:+.2} dBTP a -6.00 dBTP \
             ceiling leaves after the x8 meter's {:.2} dB worst under-read",
            Ratio::X8.worst_underread_db()
        );

        // Delayed output is longer output, and the report has to say so.
        // The comparison has to be against a render with nothing added, and "nothing
        // added" is no longer what the defaults mean.
        let mut plain = RenderCfg::with_defaults();
        plain.true_peak = Ratio::X4;
        plain.limiter.enable = false;
        let r0 = render_file(&w, &dir.join("plain.wav"), &plain, &opts).unwrap();
        assert_eq!(
            r.frames,
            r0.frames + l.latency_samples as u64,
            "the limiter's tail did not reach the file"
        );
        assert!(r.peak_line().contains("limiter: ceiling -6.00 dBTP"));
        assert!(
            r.peak_line().contains("measured within"),
            "{}",
            r.peak_line()
        );

        // The headline claims the ceiling only while the limiter's own reading holds it.
        assert!(
            r.one_line().contains("limited to -6.00 dBTP"),
            "{}",
            r.one_line()
        );
        let mut over = r.clone();
        if let Some(l) = over.limiter.as_mut() {
            l.post_dbtp = -5.5;
        }
        let line = over.one_line();
        assert!(!line.contains("limited to"), "{line}");
        assert!(
            line.contains("limiter ceiling -6.00 dBTP NOT held (post -5.50 dBTP)"),
            "{line}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// R5: the pre-fix finished-file grading was the printed ITU 4-phase meter
    /// with a hand-tuned +0.05 dB grace. Its documented worst under-read is
    /// 0.60 dB, so a file up to ~0.65 dB over the ceiling could still grade
    /// green. This fixture puts its crests at 0.45 x the sample rate, where the
    /// 4-phase bank reads 0.436 dB low (Annex 2 Attachment 1 allows 0.554):
    /// the old grader passes the overshoot and the fixed x8 grader rejects it.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_DELIVERED_OVER_CEILING=1` is the end-to-end
    /// partner: it lands the delivered file over the ceiling while the
    /// limiter's own meter reads within it, so
    /// `the_finished_file_respects_the_ceiling` goes red on the fixed grader.
    #[test]
    fn the_old_x4_grading_passes_an_overshoot_the_fixed_x8_grading_rejects() {
        const CEILING_DBTP: f64 = -6.0;
        // Inside the old grader's budget (0.05 grace + the 0.436 dB this bank
        // actually under-reads a 0.45 fs crest by; Annex 2 Attachment 1 allows
        // up to 0.554 there), outside the fixed x8 allowance.
        const TRUE_OVER_DB: f64 = 0.45;
        let rate = 48_000u32;
        let n = 24_000usize; // 0.5 s: both meters reach the steady-state crest
        let f = 0.45 * f64::from(rate);
        let amp = 10f64.powf((CEILING_DBTP + TRUE_OVER_DB) / 20.0);
        let mut pcm = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = amp * (2.0 * std::f64::consts::PI * f * i as f64 / f64::from(rate)).sin();
            pcm.push(v);
            pcm.push(v);
        }

        let mut old = TruePeak::new(Ratio::X4, 2);
        old.push_interleaved(&pcm);
        let old_bound = CEILING_DBTP + 0.05;
        let delivered = delivered_dbtp(&pcm, 2);
        let fixed_bound = CEILING_DBTP + Ratio::X8.worst_underread_db();
        let mut x32 = TruePeak::new(Ratio::X32, 2);
        x32.push_interleaved(&pcm);
        let sample_peak = pcm.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        eprintln!(
            "sample {:.3} dBFS; x4 {:.3} (old bound {:.3}); x8 {:.3} (fixed bound {:.3}); \
             x32 {:.3} dBTP",
            20.0 * sample_peak.log10(),
            old.dbtp(),
            old_bound,
            delivered,
            fixed_bound,
            x32.dbtp()
        );
        assert!(
            old.dbtp() <= old_bound,
            "the pre-fix x4+0.05 grader must pass this {TRUE_OVER_DB:.2} dB overshoot, but \
             it reads {:+.3} dBTP against its {:+.3} dBTP bound: the fixture no longer \
             demonstrates the blind spot",
            old.dbtp(),
            old_bound
        );

        let delivered = delivered_dbtp(&pcm, 2);
        let fixed_bound = CEILING_DBTP + Ratio::X8.worst_underread_db();
        assert!(
            delivered > fixed_bound,
            "the fixed x8 grader must reject the same fixture, but it reads {:+.3} dBTP \
             against its {:+.3} dBTP bound",
            delivered,
            fixed_bound
        );
    }

    /// Both CLI true-peak lines must state the ceiling's full-band allowance: the limiter
    /// clause, whose "measured within" is the limiter's own detector grading itself, and
    /// the decoded-file clause, where a reader compares the delivered number to the
    /// ceiling. The GUI has shown this row all along (`hud.rs` "Band caveat"); the CLI
    /// text did not.
    #[test]
    fn the_cli_peak_lines_state_the_band_caveat() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("peak-caveat");
        let w = dir.join("tone.wav");
        tone_wav(&w, 2, 48000, 0.25);
        let opts = RenderOpts::new(&tools, &caps);

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter = crate::limiter::Cfg {
            enable: true,
            ceiling_db: -6.0,
            ratio: Ratio::X4,
            lookahead_ms: 1.0,
            ..crate::limiter::Cfg::default()
        };
        let r = render_file(&w, &dir.join("caveat.wav"), &cfg, &opts).unwrap();

        let l = r.limiter.expect("a limited render must report the limiter");
        assert!(
            l.band_caveat_db > 0.0,
            "an x4 side chain must carry a full-band caveat, got {:.2} dB",
            l.band_caveat_db
        );
        let caveat = format!(
            "band caveat +{:.2} dB allowed above 0.45 fs",
            l.band_caveat_db
        );
        let line = r.peak_line();
        let limiter_clause = line
            .lines()
            .find(|s| s.starts_with("limiter: "))
            .unwrap_or_else(|| panic!("no limiter clause in: {line}"));
        assert!(
            limiter_clause.contains(&caveat),
            "the limiter clause hides the caveat: {limiter_clause}"
        );
        let delivered_clause = line
            .lines()
            .find(|s| s.starts_with("file on disk, decoded back:"))
            .unwrap_or_else(|| panic!("no decoded-file clause in: {line}"));
        assert!(
            delivered_clause.contains(&caveat),
            "the decoded-file clause hides the caveat: {delivered_clause}"
        );

        // No caveat, no clause: a ratio without a full-band penalty must not print an
        // allowance it does not have.
        let mut no_caveat = r.clone();
        no_caveat.limiter.as_mut().unwrap().band_caveat_db = 0.0;
        assert!(
            !no_caveat.peak_line().contains("band caveat"),
            "a zero caveat still printed: {}",
            no_caveat.peak_line()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The stereo bypass passes the source through untouched, so a NaN or Inf sample never
    /// reaches the filter state the downmix check reads. It must still fail the render
    /// instead of reaching the limiter, whose gain it would wreck, and then the file.
    #[test]
    fn a_non_finite_stereo_sample_fails_the_render() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("non-finite");
        let opts = RenderOpts::new(&tools, &caps);
        for (tag, bad) in [("inf", f32::INFINITY), ("nan", f32::NAN)] {
            let w = dir.join(format!("{tag}.wav"));
            let n = 12_000usize;
            let mut pcm = Vec::with_capacity(n * 2 * 4);
            for i in 0..n {
                let v =
                    (0.1 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin()) as f32;
                let l = if i == 5_000 { bad } else { v };
                pcm.extend_from_slice(&l.to_le_bytes());
                pcm.extend_from_slice(&v.to_le_bytes());
            }
            let mut wr = crate::wav::WavWriter::create(&w, 48_000, 2, 32, true, None).unwrap();
            wr.write(&pcm).unwrap();
            wr.finish().unwrap();
            let out = dir.join(format!("{tag}.wav.out.wav"));
            let r = render_file(&w, &out, &RenderCfg::with_defaults(), &opts);
            match r {
                Err(Error::NonFinite { .. }) => {}
                Err(e) => panic!("{tag}: failed for the wrong reason: {e}"),
                Ok(r) => panic!("{tag}: the render succeeded: {}", r.one_line()),
            }
            assert!(!out.exists(), "{tag}: a failed render left a file behind");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A mono source is WFX `mono` = FC with no front pair. The renderer is a
    /// downmixer and must refuse it instead of guessing a side or silently
    /// folding it; the refusal comes from `resolve_order`, before any staging
    /// file or encoder child exists.
    ///
    /// Two refusals are pinned because the metadata decides which one: an
    /// explicit `mono` layout reaches the front-pair check, while the bare
    /// 44-byte header this crate's writer emits carries no channel mask and is
    /// refused earlier as an unknown layout. Both are honest; a render is what
    /// must not happen. `ABRAS_SABOTAGE_FRONT_PAIR` disables the front-pair guard
    /// and the first assertion goes red on `Ok([Fc])`.
    #[test]
    fn a_mono_source_is_refused_before_a_destination_or_staging_file_exists() {
        let info = info_for(1, Some("mono"));
        let err = resolve_order(&RenderCfg::with_defaults(), &info)
            .expect_err("mono is a lone centre channel with no front pair");
        assert!(matches!(err, Error::NoFrontPair(_)), "{err}");

        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("mono-refusal");
        let w = dir.join("mono.wav");
        crate::wav::write_pcm_s32(&w, 48_000, 1, &vec![0u8; 4_800 * 4]).unwrap();
        let out = dir.join("mono.flac");
        let opts = RenderOpts::new(&tools, &caps);
        match render_file(&w, &out, &RenderCfg::with_defaults(), &opts) {
            Err(Error::MaskUnknown { .. }) | Err(Error::NoFrontPair(_)) => {}
            Err(e) => panic!("refused for the wrong reason: {e}"),
            Ok(r) => panic!("a mono render succeeded: {}", r.one_line()),
        }
        assert!(!out.exists(), "the refusal wrote a destination");
        let leftovers: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(STAGING_PREFIX))
            .collect();
        assert!(
            leftovers.is_empty(),
            "the refusal left staged files behind: {leftovers:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The filtered matrix path, not just the stereo bypass, must fail on a
    /// non-finite sample. The all-pass recursion carries the NaN into its state
    /// and the render must stop before the limiter and the encoder see it.
    /// `ABRAS_SABOTAGE_NONFINITE` disables the guard and this test then succeeds
    /// (or fails for a different reason), which is the red run.
    #[test]
    fn a_non_finite_sample_in_a_7_1_bed_fails_the_render() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("non-finite-7-1");
        let n = 12_000usize;
        let mut pcm = Vec::with_capacity(n * 8 * 4);
        for i in 0..n {
            for c in 0..8usize {
                let mut v = (0.1
                    * (2.0 * std::f64::consts::PI * (220.0 + 55.0 * c as f64) * i as f64
                        / 48_000.0)
                        .sin()) as f32;
                if i == 5_000 && c == 0 {
                    v = f32::NAN;
                }
                pcm.extend_from_slice(&v.to_le_bytes());
            }
        }
        let w = dir.join("nan71.wav");
        let mut wr = crate::wav::WavWriter::create(&w, 48_000, 8, 32, true, None).unwrap();
        wr.write(&pcm).unwrap();
        wr.finish().unwrap();
        let out = dir.join("nan71.flac");
        let opts = RenderOpts::new(&tools, &caps);
        match render_file(&w, &out, &RenderCfg::with_defaults(), &opts) {
            Err(Error::NonFinite { .. }) => {}
            Err(e) => panic!("failed for the wrong reason: {e}"),
            Ok(r) => panic!("the render succeeded: {}", r.one_line()),
        }
        assert!(!out.exists(), "a failed render left a file behind");
        std::fs::remove_dir_all(&dir).ok();
    }

    // ------------------------------------------------------------------
    // Measured SOFA head (`--sofa`) pipeline wiring
    // ------------------------------------------------------------------

    /// Write a synthetic 12-direction measured set at 48 kHz, 64 taps/ear.
    fn synthetic_sofa_file(path: &Path) {
        use crate::sofa::{PositionMetadata, SimpleFreeFieldHrir, SofaMetadata, write_sofa_file};
        let m = 12usize;
        let n = 64usize;
        let mut ir = Vec::with_capacity(m * 2 * n);
        for _measurement in 0..m {
            for ear in 0..2usize {
                let onset = 12 + 3 * ear;
                for i in 0..n {
                    let v = if i < onset {
                        0.0
                    } else {
                        0.5 * 0.92_f64.powi((i - onset) as i32)
                    };
                    ir.push(v);
                }
            }
        }
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r: 2,
            n,
            sampling_rate_hz: 48_000.0,
            ir,
            delay_samples: vec![0.0; m * 2],
            source_position: (0..m).map(|i| [i as f64 * 30.0, 0.0, 1.0]).collect(),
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
        write_sofa_file(path, &sofa).expect("write synthetic SOFA");
    }

    /// `--sofa` alone renders through the measured direct path (output differs
    /// from the same config without the measured head); `--sofa` + `--head-mesh`
    /// is refused before the encoder spawns, naming both flags; a missing SOFA
    /// file fails without leaving an output behind.
    #[test]
    fn sofa_render_smoke_and_flag_conflicts() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("sofa-wiring");
        let w = dir.join("surround.wav");
        // 5.1, not stereo: the Plus renderer's stereo path is an exact wire
        // bypass that never touches the kernels, so it cannot show the head.
        tone_wav(&w, 6, 48_000, 0.5);
        let opts = RenderOpts::new(&tools, &caps);
        let sofa_path = dir.join("measured.sofa");
        synthetic_sofa_file(&sofa_path);

        let mut plain = RenderCfg::with_defaults();
        plain.renderer = RendererMode::Plus;
        plain.limiter.enable = false;
        let mut with_sofa = plain.clone();
        with_sofa.plus.sofa = Some(sofa_path.clone());

        let plain_out = dir.join("plain.flac");
        let sofa_out_path = dir.join("sofa.flac");
        render_file(&w, &plain_out, &plain, &opts).expect("plain render");
        let report = render_file(&w, &sofa_out_path, &with_sofa, &opts).expect("measured render");
        assert!(
            report.true_peak_dbtp.is_finite(),
            "measured render peak is not finite"
        );
        let plain_bytes = std::fs::read(&plain_out).expect("plain output");
        let sofa_bytes = std::fs::read(&sofa_out_path).expect("sofa output");
        assert!(!plain_bytes.is_empty() && !sofa_bytes.is_empty());
        assert_ne!(
            plain_bytes, sofa_bytes,
            "--sofa render is byte-identical to the synthesized-head render"
        );

        // Both explicit head models: hard error naming both flags, no output.
        let mut conflict = plain.clone();
        conflict.plus.sofa = Some(sofa_path.clone());
        conflict.head_mesh = Some(dir.join("scan.obj"));
        let conflict_out = dir.join("conflict.flac");
        let err = render_file(&w, &conflict_out, &conflict, &opts)
            .expect_err("--sofa + --head-mesh must be refused")
            .to_string();
        assert!(
            err.contains("--sofa") && err.contains("--head-mesh") && err.contains("drop one"),
            "conflict error must name both flags and say drop one: {err}"
        );
        assert!(
            !conflict_out.exists(),
            "a refused render left a file behind"
        );

        // Missing measured file: load fails with the path, no output.
        let mut missing = plain;
        missing.plus.sofa = Some(dir.join("does-not-exist.sofa"));
        let missing_out = dir.join("missing.flac");
        let err = render_file(&w, &missing_out, &missing, &opts)
            .expect_err("a missing --sofa file must fail")
            .to_string();
        assert!(
            err.contains("does-not-exist.sofa"),
            "missing-SOFA error must name the path: {err}"
        );
        assert!(!missing_out.exists(), "a refused render left a file behind");
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---- direct OAMD object -> order-7 HOA -> binaural ------------------------

    /// Deterministic test signal: a decaying impulse train, `len` samples.
    fn object_hoa_signal(len: usize, seed: u64) -> Vec<f64> {
        let mut x = vec![0.0_f64; len];
        let mut state = seed | 1;
        for i in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 97 == 0 {
                x[i] = 0.8 * ((state >> 33) as f64 / (1u64 << 31) as f64 - 1.0);
            } else if i > 0 {
                x[i] = 0.6 * x[i - 1];
            }
        }
        x
    }

    /// Direct SH-encode reference for one object: the same STFT grid and
    /// sqrt-Hann COLA window as [`ObjectHoaRenderer`], but the binaural
    /// spectrum is `H_L/R(k, az, el) * g * X(k)` from
    /// [`MagLsDecoder::decode_direction`] (which SH-encodes internally) with
    /// no explicit 64-channel HOA sum. The last output sample count and the
    /// flush convention match the renderer.
    fn object_hoa_reference(
        decoder: &MagLsDecoder,
        sample_rate: u32,
        input: &[f64],
        azimuth_deg: f64,
        elevation_deg: f64,
        gain_db: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let n_fft = HoaBinauralRenderer::n_fft(sample_rate);
        let hop = HoaBinauralRenderer::hop(sample_rate);
        let nb = n_fft / 2 + 1;
        let latency = n_fft - hop + decoder.latency_samples();
        let win = crate::stn::sqrt_hann_cola_window(n_fft);
        let plan = FftPlan::new(n_fft);
        let (hl, hr) = decoder.decode_direction(azimuth_deg, elevation_deg);
        let gain = 10f64.powf(gain_db / 20.0);
        let mut ring = vec![0.0; n_fft];
        let mut frame = vec![0.0; n_fft];
        let mut spec = vec![Complex::ZERO; nb];
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut out_frame = vec![0.0; n_fft];
        let mut ola_l = vec![0.0; n_fft];
        let mut ola_r = vec![0.0; n_fft];
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        let mut padded = input.to_vec();
        padded.resize(input.len() + latency + hop, 0.0);
        let write_start = n_fft - hop;
        let mut fill = 0usize;
        let mut idx = 0usize;
        while idx < padded.len() {
            let take = (hop - fill).min(padded.len() - idx);
            ring[write_start + fill..write_start + fill + take]
                .copy_from_slice(&padded[idx..idx + take]);
            fill += take;
            idx += take;
            if fill == hop {
                for i in 0..n_fft {
                    frame[i] = ring[i] * win[i];
                }
                plan.rfft(&frame, &mut scratch, &mut spec);
                let mut sl = vec![Complex::ZERO; nb];
                let mut sr = vec![Complex::ZERO; nb];
                for k in 0..nb {
                    let x = spec[k].scale(gain);
                    sl[k] = hl[k].mul(x);
                    sr[k] = hr[k].mul(x);
                }
                plan.irfft(&sl, &mut scratch, &mut out_frame);
                for i in 0..n_fft {
                    ola_l[i] += out_frame[i] * win[i];
                }
                plan.irfft(&sr, &mut scratch, &mut out_frame);
                for i in 0..n_fft {
                    ola_r[i] += out_frame[i] * win[i];
                }
                out_l.extend_from_slice(&ola_l[..hop]);
                out_r.extend_from_slice(&ola_r[..hop]);
                for ola in [&mut ola_l, &mut ola_r] {
                    ola.copy_within(hop.., 0);
                    ola[n_fft - hop..].fill(0.0);
                }
                ring.copy_within(hop.., 0);
                ring[n_fft - hop..].fill(0.0);
                fill = 0;
            }
        }
        out_l.truncate(input.len() + latency);
        out_r.truncate(input.len() + latency);
        (out_l, out_r)
    }

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(
            a.len(),
            b.len(),
            "length mismatch {} vs {}",
            a.len(),
            b.len()
        );
        a.iter()
            .zip(b)
            .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
    }

    /// One OAMD object at a stated direction renders through an explicit
    /// order-7 HOA encode-and-sum and must equal the direct SH-encode
    /// reference (`MagLsDecoder::decode_direction`) bit-for-bit within float
    /// rounding. `ABRAS_SABOTAGE_OBJECT_HOA_SIGN` flips the encoder's SH sign,
    /// turning this test red (the rendered field is the negated reference).
    #[test]
    fn object_hoa_single_object_matches_the_direct_sh_reference() {
        let sr = 8_000u32;
        let input = object_hoa_signal(2_000, 7);
        let (az, el, gain_db) = (30.0, 10.0, -3.0);
        let mut renderer = ObjectHoaRenderer::new(sr, None, None, false).expect("renderer");
        let (reference_l, reference_r) =
            object_hoa_reference(renderer.decoder(), sr, &input, az, el, gain_db);
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        let source = ObjectHoaSource {
            channel: 0,
            samples: &input,
            azimuth_deg: az,
            elevation_deg: el,
            gain_db,
        };
        renderer.process(&[source], &mut out_l, &mut out_r).unwrap();
        renderer.flush(&mut out_l, &mut out_r);
        assert_eq!(
            out_l.len(),
            input.len() + renderer.latency_samples(),
            "output must be input + STFT latency"
        );
        let dl = max_abs_diff(&out_l, &reference_l);
        let dr = max_abs_diff(&out_r, &reference_r);
        assert!(
            dl < 1e-9 && dr < 1e-9,
            "object HOA render differs from the direct SH reference: L {dl:.3e}, R {dr:.3e}"
        );
        let peak = out_l
            .iter()
            .chain(&out_r)
            .fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            peak > 0.01,
            "test signal must not render to silence (peak {peak:.3e})"
        );
        println!("object HOA vs direct SH: max |d| L {dl:.3e} R {dr:.3e}, peak {peak:.3e}");
    }

    /// Two objects at different directions and gains sum linearly: rendering
    /// them together equals the per-object renders added.
    #[test]
    fn object_hoa_multiple_objects_are_linear() {
        let sr = 8_000u32;
        let input_a = object_hoa_signal(1_500, 11);
        let input_b = object_hoa_signal(1_500, 23);
        let (az_a, el_a, gain_a) = (-40.0, 0.0, -6.0);
        let (az_b, el_b, gain_b) = (120.0, 25.0, 0.0);
        let render = |sources: &[ObjectHoaSource<'_>]| {
            let mut r = ObjectHoaRenderer::new(sr, None, None, false).expect("renderer");
            let mut l = Vec::new();
            let mut r_out = Vec::new();
            r.process(sources, &mut l, &mut r_out).unwrap();
            r.flush(&mut l, &mut r_out);
            (l, r_out)
        };
        let (a_l, a_r) = render(&[ObjectHoaSource {
            channel: 0,
            samples: &input_a,
            azimuth_deg: az_a,
            elevation_deg: el_a,
            gain_db: gain_a,
        }]);
        let (b_l, b_r) = render(&[ObjectHoaSource {
            channel: 1,
            samples: &input_b,
            azimuth_deg: az_b,
            elevation_deg: el_b,
            gain_db: gain_b,
        }]);
        let (ab_l, ab_r) = render(&[
            ObjectHoaSource {
                channel: 0,
                samples: &input_a,
                azimuth_deg: az_a,
                elevation_deg: el_a,
                gain_db: gain_a,
            },
            ObjectHoaSource {
                channel: 1,
                samples: &input_b,
                azimuth_deg: az_b,
                elevation_deg: el_b,
                gain_db: gain_b,
            },
        ]);
        let diff_l = max_abs_diff(
            &ab_l,
            &a_l.iter().zip(&b_l).map(|(x, y)| x + y).collect::<Vec<_>>(),
        );
        let diff_r = max_abs_diff(
            &ab_r,
            &a_r.iter().zip(&b_r).map(|(x, y)| x + y).collect::<Vec<_>>(),
        );
        assert!(
            diff_l < 1e-9 && diff_r < 1e-9,
            "object HOA is not linear: L {diff_l:.3e}, R {diff_r:.3e}"
        );
        println!("object HOA linearity: max |d| L {diff_l:.3e} R {diff_r:.3e}");
    }

    /// The ring key is a plugin-reported OAMD id, so it must be bounded: an id
    /// above [`MAX_OBJECT_CHANNEL`] is refused with a typed error before any
    /// ring is allocated. The test ids are far above the bound but the first is
    /// still only ~1k rings, so `ABRAS_SABOTAGE_HOA_RING_UNBOUNDED=1` can
    /// restore the old `resize_with(channel + 1)` without exhausting memory —
    /// the render then returns `Ok` and this test fails red on the missing
    /// refusal before the `0xFFFF_FFFF` case runs. The real malformed id is
    /// rejected by the same `>` check with no allocation.
    #[test]
    fn object_channel_above_the_bound_is_refused_not_allocated() {
        let mut renderer = ObjectHoaRenderer::new(8_000, None, None, false).expect("renderer");
        let input = vec![0.25_f64; 64];
        let source = ObjectHoaSource {
            channel: MAX_OBJECT_CHANNEL + 1,
            samples: &input,
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            gain_db: 0.0,
        };
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        let err = renderer
            .process(&[source], &mut out_l, &mut out_r)
            .expect_err("an object id above the bound must be refused");
        match &err {
            Error::ObjectChannelOutOfRange { channel, max } => {
                assert_eq!(*channel, MAX_OBJECT_CHANNEL + 1);
                assert_eq!(*max, MAX_OBJECT_CHANNEL);
            }
            other => panic!("expected the typed ring-bound refusal, got: {other}"),
        }
        assert!(
            renderer.rings.is_empty(),
            "the refusal must happen before any ring allocation ({} rings)",
            renderer.rings.len()
        );
        assert!(
            out_l.is_empty() && out_r.is_empty(),
            "a refused block must not emit"
        );
        // The motivating malformed id `0xFFFF_FFFF`: refused by the same bound
        // check, with no allocation attempted. (Under sabotage the earlier
        // `expect_err` already failed the test, so this never allocates.)
        let far = ObjectHoaSource {
            channel: u32::MAX as usize,
            ..source
        };
        match renderer.process(&[far], &mut out_l, &mut out_r) {
            Err(Error::ObjectChannelOutOfRange { channel, .. }) => assert_eq!(
                channel,
                u32::MAX as usize,
                "the error must name the offending id"
            ),
            Err(other) => panic!("unexpected error for 0xFFFF_FFFF: {other}"),
            Ok(()) => panic!("0xFFFF_FFFF must not be accepted"),
        }
        assert!(renderer.rings.is_empty(), "a huge id must not allocate");
        // The renderer is untouched by the refusals: a legal object id still
        // starts at sample zero and allocates exactly its own ring.
        renderer
            .process(
                &[ObjectHoaSource {
                    channel: 0,
                    ..source
                }],
                &mut out_l,
                &mut out_r,
            )
            .expect("a legal object id still renders");
        assert_eq!(renderer.rings.len(), 1, "one legal channel, one ring");
    }

    /// A source that stops mid-hop leaves its samples in the ring. The block
    /// that completes the hop may name only a different channel, so encoding
    /// only the current block's channels dropped the stopped tail. The split
    /// render must equal the single-block render. Sabotage
    /// `ABRAS_SABOTAGE_OBJECT_HOA_TAIL_DROP=1` restores the drop and reds this.
    #[test]
    fn object_hoa_keeps_a_partial_hop_tail_when_the_source_stops() {
        let sr = 8_000u32;
        let probe = ObjectHoaRenderer::new(sr, None, None, false).expect("renderer");
        let hop = probe.latency_samples() / 3;
        let half = hop / 2;
        let a = object_hoa_signal(half, 7);
        let b = object_hoa_signal(hop, 11);
        let (az_a, el_a, gain_a) = (35.0, 0.0, 0.0);
        let (az_b, el_b, gain_b) = (-70.0, 15.0, -3.0);

        let mut ch0 = vec![0.0; half + hop];
        ch0[..half].copy_from_slice(&a);
        let mut ch1 = vec![0.0; half + hop];
        ch1[half..].copy_from_slice(&b);

        let mut whole = ObjectHoaRenderer::new(sr, None, None, false).expect("renderer");
        let (mut whole_l, mut whole_r) = (Vec::new(), Vec::new());
        whole
            .process(
                &[
                    ObjectHoaSource {
                        channel: 0,
                        samples: &ch0,
                        azimuth_deg: az_a,
                        elevation_deg: el_a,
                        gain_db: gain_a,
                    },
                    ObjectHoaSource {
                        channel: 1,
                        samples: &ch1,
                        azimuth_deg: az_b,
                        elevation_deg: el_b,
                        gain_db: gain_b,
                    },
                ],
                &mut whole_l,
                &mut whole_r,
            )
            .unwrap();
        whole.flush(&mut whole_l, &mut whole_r);

        let mut split = ObjectHoaRenderer::new(sr, None, None, false).expect("renderer");
        let (mut split_l, mut split_r) = (Vec::new(), Vec::new());
        split
            .process(
                &[ObjectHoaSource {
                    channel: 0,
                    samples: &a,
                    azimuth_deg: az_a,
                    elevation_deg: el_a,
                    gain_db: gain_a,
                }],
                &mut split_l,
                &mut split_r,
            )
            .unwrap();
        split
            .process(
                &[ObjectHoaSource {
                    channel: 1,
                    samples: &b,
                    azimuth_deg: az_b,
                    elevation_deg: el_b,
                    gain_db: gain_b,
                }],
                &mut split_l,
                &mut split_r,
            )
            .unwrap();
        split.flush(&mut split_l, &mut split_r);

        let dl = max_abs_diff(&whole_l, &split_l);
        let dr = max_abs_diff(&whole_r, &split_r);
        assert!(
            dl < 1e-9 && dr < 1e-9,
            "split render dropped the partial-hop tail: L {dl:.3e}, R {dr:.3e}"
        );
    }

    /// A linear gain of zero (OAMD `-inf` dB) is exact silence; 0 dB is unity
    /// and must not be silent, so the test discriminates a dropped gain.
    #[test]
    fn object_hoa_zero_linear_gain_is_exact_silence() {
        let sr = 8_000u32;
        let input = object_hoa_signal(1_200, 5);
        let render = |gain_db: f64| {
            let mut renderer = ObjectHoaRenderer::new(sr, None, None, false).expect("renderer");
            let mut out_l = Vec::new();
            let mut out_r = Vec::new();
            renderer
                .process(
                    &[ObjectHoaSource {
                        channel: 0,
                        samples: &input,
                        azimuth_deg: 15.0,
                        elevation_deg: 0.0,
                        gain_db,
                    }],
                    &mut out_l,
                    &mut out_r,
                )
                .unwrap();
            renderer.flush(&mut out_l, &mut out_r);
            out_l.into_iter().chain(out_r).collect::<Vec<_>>()
        };
        let silent = render(f64::NEG_INFINITY);
        assert!(
            silent.iter().all(|v| *v == 0.0),
            "linear gain 0 (-inf dB) must render exact zeros"
        );
        let unity = render(0.0);
        let peak = unity.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        assert!(
            peak > 0.01,
            "0 dB is unity and must not be silent (peak {peak:.3e})"
        );
        println!("object HOA gain: -inf dB exact silence, 0 dB peak {peak:.3e}");
    }

    /// The GUI's multichannel limiter bed rack reads the per-slot *input* taps,
    /// so those samples cannot depend on the unmask EQ being in circuit. The
    /// unmask branch of `post_dsp_stereo!` used to ship `empty_refs`, starving
    /// every bed bar whenever `--unmask` was active. Rendering the same file
    /// with unmask off and on must feed the tap identical per-slot streams.
    /// `ABRAS_SABOTAGE_UNMASK_TAP_REFS=1` restores the starvation and this test
    /// goes red on the first non-empty slot.
    #[test]
    fn unmask_keeps_the_per_slot_input_taps() {
        use std::sync::Mutex;

        #[derive(Default)]
        struct BedCapture {
            /// One snapshot per tap call: the per-slot refs as the tap sees them.
            blocks: Mutex<Vec<[Option<Vec<f64>>; SLOTS]>>,
        }
        impl SampleTap for BedCapture {
            fn tap(&self, planar: &[Option<&[f64]>; SLOTS], _l: &[f64], _r: &[f64], n: usize) {
                let seen: [Option<Vec<f64>>; SLOTS] =
                    std::array::from_fn(|i| planar[i].map(|s| s.iter().copied().take(n).collect()));
                self.blocks.lock().unwrap().push(seen);
            }
        }

        /// Concatenated per-slot ref samples, skipping the all-`None` tail blocks
        /// the flush order feeds to the tap.
        fn slot_streams(blocks: &[[Option<Vec<f64>>; SLOTS]]) -> Vec<Vec<f64>> {
            let mut out = vec![Vec::new(); SLOTS];
            for block in blocks {
                for (slot, samples) in block.iter().enumerate() {
                    if let Some(s) = samples {
                        out[slot].extend_from_slice(s);
                    }
                }
            }
            out
        }

        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("unmask-tap");
        // Six full 4096-frame decode blocks: a multiple of the unmask hop, so
        // every input sample is emitted (and tapped) in the main loop.
        let n = 24_576usize;
        let w = dir.join("in.wav");
        let mut pcm = Vec::with_capacity(n * 2 * 4);
        for i in 0..n {
            let v = (0.1 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin()) as f32;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut wr = crate::wav::WavWriter::create(&w, 48_000, 2, 32, true, None).unwrap();
        wr.write(&pcm).unwrap();
        wr.finish().unwrap();

        let run = |tag: &str, unmask: bool| {
            let tap = std::sync::Arc::new(BedCapture::default());
            let mut cfg = RenderCfg::with_defaults();
            cfg.unmask.enable = unmask;
            let mut opts = RenderOpts::new(&tools, &caps);
            opts.tap = Some(tap.clone());
            render_file(&w, &dir.join(format!("{tag}.wav")), &cfg, &opts).unwrap();
            tap.blocks.lock().unwrap().clone()
        };
        let off = run("off", false);
        let on = run("on", true);

        let tapped: usize = on
            .iter()
            .filter(|block| block.iter().any(|slot| slot.is_some()))
            .count();
        assert!(
            tapped > 0,
            "the unmask render tapped no per-slot input at all"
        );
        let want = slot_streams(&off);
        let got = slot_streams(&on);
        for slot in 0..SLOTS {
            assert_eq!(
                got[slot].len(),
                want[slot].len(),
                "slot {slot} tap length differs with unmask on"
            );
            for (i, (a, b)) in got[slot].iter().zip(want[slot].iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "slot {slot} sample {i} differs with unmask on"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The RBass-class VBE is wired into the mastering tail after the unmasker
    /// and before the true-peak limiter. Three renders of the same 60 Hz tone:
    /// the default config and an explicit `enable = false` must be byte-identical
    /// (the stage is inert when off), and `enable = true` with the dry bass out
    /// must remove the 60 Hz fundamental by the crossover's rejection and leave
    /// the generated harmonics inside the 1..2.5-octave band (240..678 Hz).
    /// `ABRAS_SABOTAGE_VBE_WIRING=1` builds no stage even when enabled, and the
    /// fundamental assertion goes red on the unchanged render.
    #[test]
    fn vbe_stage_off_is_bit_exact_and_on_changes_the_low_band() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("vbe-wiring");
        let rate = 48_000u32;
        let n = rate as usize; // exactly 1 s: 60 Hz is 60 whole cycles
        let w = dir.join("in.wav");
        let mut pcm = Vec::with_capacity(n * 2 * 4);
        let amp = 0.1; // -20 dBFS
        for i in 0..n {
            let v =
                (amp * (2.0 * std::f64::consts::PI * 60.0 * i as f64 / rate as f64).sin()) as f32;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut wr = crate::wav::WavWriter::create(&w, rate, 2, 32, true, None).unwrap();
        wr.write(&pcm).unwrap();
        wr.finish().unwrap();

        let run = |tag: &str, vbe: Option<crate::vbe::VbeCfg>| -> std::path::PathBuf {
            let mut cfg = RenderCfg::with_defaults();
            cfg.out.format = crate::stages::OutFormat::Wav;
            cfg.out.depth = crate::pcm::BitDepth::F32;
            if let Some(v) = vbe {
                cfg.vbe = v;
            }
            let opts = RenderOpts::new(&tools, &caps);
            let dst = dir.join(format!("{tag}.wav"));
            render_file(&w, &dst, &cfg, &opts).unwrap();
            dst
        };

        let off_default = run("off-default", None);
        let off_explicit = run(
            "off-explicit",
            Some(crate::vbe::VbeCfg {
                enable: false,
                ..Default::default()
            }),
        );
        assert_eq!(
            std::fs::read(&off_default).unwrap(),
            std::fs::read(&off_explicit).unwrap(),
            "VBE disabled must be a bit-exact passthrough of the whole render"
        );

        let on = run(
            "on",
            Some(crate::vbe::VbeCfg {
                enable: true,
                amount: 1.0,
                original_bass: 0.0,
                ..Default::default()
            }),
        );

        // Read the WAV data chunk directly (ffmpeg may place LIST/fact chunks
        // around it); the render is `pcm_f32le`, stereo.
        fn read_wav_f32(path: &std::path::Path) -> Vec<f64> {
            let bytes = std::fs::read(path).unwrap();
            assert!(bytes.starts_with(b"RIFF"));
            let mut pos = 12usize;
            while pos + 8 <= bytes.len() {
                let id = &bytes[pos..pos + 4];
                let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
                let body = pos + 8;
                if id == &b"data"[..] {
                    let end = (body + size).min(bytes.len());
                    return bytes[body..end]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(c[0..4].try_into().unwrap()) as f64)
                        .collect();
                }
                pos = body + size + (size & 1);
            }
            panic!("no data chunk in {}", path.display());
        }

        let off_s = read_wav_f32(&off_default);
        let on_s = read_wav_f32(&on);
        assert!(off_s.len() > rate as usize / 2, "render came back short");

        // Single-bin DFT over 0.6 s of steady state (0.2..0.8 s): 60 Hz spans 36
        // whole cycles and 300 Hz spans 180, so no window is needed.
        let measure = |samples: &[f64], hz: f64| -> f64 {
            let a = (0.2 * rate as f64) as usize;
            let b = (0.8 * rate as f64) as usize;
            let mut re = 0.0;
            let mut im = 0.0;
            for (i, v) in samples[a..b].iter().enumerate() {
                let t = i as f64 / rate as f64;
                let w = 2.0 * std::f64::consts::PI * hz * t;
                re += v * w.cos();
                im -= v * w.sin();
            }
            let m = (re * re + im * im).sqrt() * 2.0 / (b - a) as f64;
            20.0 * m.max(1e-12).log10()
        };
        let fundamental_off = measure(&off_s, 60.0);
        let fundamental_on = measure(&on_s, 60.0);
        let fifth_off = measure(&off_s, 300.0);
        let fifth_on = measure(&on_s, 300.0);
        println!(
            "vbe wiring: 60 Hz off {fundamental_off:.2} dB on {fundamental_on:.2} dB; \
             300 Hz off {fifth_off:.2} dB on {fifth_on:.2} dB"
        );
        assert!(
            fundamental_on < fundamental_off - 15.0,
            "original_bass = 0 must remove the fundamental: \
             off {fundamental_off:.2} dB, on {fundamental_on:.2} dB"
        );
        assert!(
            fifth_on > fifth_off + 20.0 && fifth_on > -60.0,
            "the 5th harmonic (300 Hz) must appear in the 1..2.5-octave band: \
             off {fifth_off:.2} dB, on {fifth_on:.2} dB"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The multi-scale Retinex stage is wired into the mastering tail after the
    /// VBE and before the true-peak limiter. Three renders of the same
    /// AM-modulated 1 kHz tone: the default config and an explicit
    /// `enable = false` must be byte-identical (off is a bit-exact bypass, and
    /// the 1-sample output-stage latency exists only when engaged), while
    /// `enable = true` must raise the 20 Hz modulation sidebands relative to
    /// the carrier — that is the measured spectral signature of a detail
    /// enhancer, not a level change.
    ///
    /// `ABRAS_SABOTAGE_RETINEX_WIRING=1` builds no stage even when active, so
    /// the "on" render is byte-identical to "off" and the sideband assertion
    /// (and the max-difference assertion) goes red.
    #[test]
    fn retinex_stage_off_is_bit_exact_and_on_changes_the_spectrum() {
        let Some((tools, caps)) = tools_ok() else {
            return;
        };
        let dir = workdir("retinex-wiring");
        let rate = 48_000u32;
        let n = (1.5 * rate as f64) as usize;
        let w = dir.join("in.wav");
        let mut pcm = Vec::with_capacity(n * 2 * 4);
        let amp = 0.2; // -14 dBFS carrier
        for i in 0..n {
            let t = i as f64 / rate as f64;
            let env = 1.0 - 0.5 * (2.0 * std::f64::consts::PI * 20.0 * t).cos();
            let v = (amp * env * (2.0 * std::f64::consts::PI * 1_000.0 * t).sin()) as f32;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let mut wr = crate::wav::WavWriter::create(&w, rate, 2, 32, true, None).unwrap();
        wr.write(&pcm).unwrap();
        wr.finish().unwrap();

        let run = |tag: &str, retinex: Option<crate::retinex::RetinexCfg>| -> std::path::PathBuf {
            let mut cfg = RenderCfg::with_defaults();
            cfg.out.format = crate::stages::OutFormat::Wav;
            cfg.out.depth = crate::pcm::BitDepth::F32;
            if let Some(r) = retinex {
                cfg.retinex = r;
            }
            let opts = RenderOpts::new(&tools, &caps);
            let dst = dir.join(format!("{tag}.wav"));
            render_file(&w, &dst, &cfg, &opts).unwrap();
            dst
        };

        let off_default = run("off-default", None);
        let off_explicit = run(
            "off-explicit",
            Some(crate::retinex::RetinexCfg {
                enable: false,
                intensity: 1.0,
                ..Default::default()
            }),
        );
        assert_eq!(
            std::fs::read(&off_default).unwrap(),
            std::fs::read(&off_explicit).unwrap(),
            "Retinex disabled must be a bit-exact passthrough of the whole render"
        );

        let on = run(
            "on",
            Some(crate::retinex::RetinexCfg {
                enable: true,
                intensity: 1.0,
                ..Default::default()
            }),
        );

        // Read the WAV data chunk directly (ffmpeg may surround it with
        // LIST/fact chunks); the render is `pcm_f32le`, stereo.
        fn read_wav_f32(path: &std::path::Path) -> Vec<f64> {
            let bytes = std::fs::read(path).unwrap();
            assert!(bytes.starts_with(b"RIFF"));
            let mut pos = 12usize;
            while pos + 8 <= bytes.len() {
                let id = &bytes[pos..pos + 4];
                let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
                let body = pos + 8;
                if id == &b"data"[..] {
                    let end = (body + size).min(bytes.len());
                    return bytes[body..end]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(c[0..4].try_into().unwrap()) as f64)
                        .collect();
                }
                pos = body + size + (size & 1);
            }
            panic!("no data chunk in {}", path.display());
        }

        let off_s = read_wav_f32(&off_default);
        let on_s = read_wav_f32(&on);
        assert!(off_s.len() > rate as usize, "render came back short");

        // The engaged path carries one extra sample (the Retinex output stage's
        // delay); compare the samples both renders share.
        let shared = off_s.len().min(on_s.len());
        let max_diff = off_s[..shared]
            .iter()
            .zip(&on_s[..shared])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-4,
            "Retinex enabled must change the samples: max |on - off| = {max_diff:e}"
        );

        // Single-bin DFT over 0.9 s of steady state (0.5..1.4 s): 1000 Hz spans
        // 900 whole cycles, and 980/1020 Hz span 882/918, so no window is needed.
        let measure = |samples: &[f64], hz: f64| -> f64 {
            let a = (0.5 * rate as f64) as usize;
            let b = (1.4 * rate as f64) as usize;
            let mut re = 0.0;
            let mut im = 0.0;
            for (i, v) in samples[a..b].iter().enumerate() {
                let t = i as f64 / rate as f64;
                let w = 2.0 * std::f64::consts::PI * hz * t;
                re += v * w.cos();
                im -= v * w.sin();
            }
            let m = (re * re + im * im).sqrt() * 2.0 / (b - a) as f64;
            20.0 * m.max(1e-12).log10()
        };
        // `read_wav_f32` consumes one 8-byte L/R f32 frame at a time and keeps
        // the first value, so its vector is already the deinterleaved left
        // channel (L and R are identical here).
        let off_l = &off_s;
        let on_l = &on_s;
        let side_ratio = |samples: &[f64]| -> f64 {
            let carrier = measure(samples, 1_000.0);
            let lower = measure(samples, 980.0);
            let upper = measure(samples, 1_020.0);
            let side = 10.0 * ((10f64.powf(lower / 10.0) + 10f64.powf(upper / 10.0)) / 2.0).log10();
            side - carrier
        };
        let ratio_off = side_ratio(off_l);
        let ratio_on = side_ratio(on_l);
        println!(
            "retinex wiring: sideband/carrier off {ratio_off:.2} dB on {ratio_on:.2} dB; \
             max |on-off| {max_diff:e}"
        );
        assert!(
            ratio_on > ratio_off + 1.0,
            "Retinex must raise the 20 Hz modulation sidebands relative to the carrier: \
             off {ratio_off:.2} dB, on {ratio_on:.2} dB"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `--input-ambisonic`: the pre-HRTF order-7 ACN/N3D bus enters the pipeline and is
/// decoded with the selected head, with no bed, upmixer, speaker renderer, gain or
/// normalization in between.
#[cfg(test)]
mod ambisonic_input_tests {
    use super::*;
    use crate::stages::OutFormat;
    use std::sync::Mutex;

    const RATE: u32 = 48_000;

    /// One refusal case: the operator-facing name of the setting, plus the mutation
    /// that turns it on.
    type RefusalCase = (&'static str, Box<dyn Fn(&mut RenderCfg)>);

    fn bus_workdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("abras-bus-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Deterministic 64-channel bus: a distinct tone on every ACN channel plus a
    /// rotating impulse train that visits every channel. Values are exactly
    /// representable as f32, so `f32 -> f64` widening is exact on both sides.
    fn write_bus(path: &Path, frames: usize) -> Vec<f32> {
        let mut s = vec![0f32; frames * HOA_CH];
        for i in 0..frames {
            let t = i as f64 / f64::from(RATE);
            for c in 0..HOA_CH {
                let tone = ((2.0 * std::f64::consts::PI * (100.0 + 37.0 * c as f64) * t).sin()
                    * 0.01) as f32;
                s[i * HOA_CH + c] = tone;
            }
            s[i * HOA_CH + (i % HOA_CH)] += 0.5;
        }
        crate::wav::write_f32_fact(path, RATE, 64, &s).unwrap();
        s
    }

    fn read_bus(path: &Path) -> (u32, usize, Vec<f32>) {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(path).unwrap();
        let (info, off) = crate::wav::read_info_file(&mut f).unwrap();
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        let samples = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<_>>();
        (info.rate, samples.len() / HOA_CH, samples)
    }

    /// RIFF lets writers put chunks after `data` (`LIST`, `ID3`, `bext`, ...). The
    /// bus reader must stop at the declared `data` length: a trailing 256-byte LIST
    /// chunk is exactly one 64-channel `f32` frame, so an EOF reader renders it as
    /// audio. Other trailing sizes instead trip the partial-frame refusal.
    ///
    /// Sabotage `ABRAS_SABOTAGE_BUS_IGNORE_DATA_LEN=1` reads to EOF again and this
    /// test sees `frames + 1`.
    #[test]
    fn bus_reader_stops_at_the_declared_data_length() {
        let dir = bus_workdir("data-len");
        let path = dir.join("bus.wav");
        let frames = 4_096usize;
        write_bus(&path, frames);
        // 8-byte chunk header + 248-byte payload = 256 bytes = one 64-channel frame.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(b"LIST");
        bytes.extend_from_slice(&248u32.to_le_bytes());
        bytes.extend_from_slice(&[0x5au8; 248]);
        let riff = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&riff.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();

        // `bus_stage` sends the whole 16-block stream (4096 frames / 256)
        // before it returns, so this channel must hold all of it: the old
        // capacity of 8 blocks blocked on `Tx::send` at block 9 and deadlocked
        // (0 % CPU, both threads in futex_wait). Production never hits this:
        // `bus_stage` runs on the reader thread while the render loop drains
        // concurrently. `ABRAS_SABOTAGE_BUS_SMALL_CHANNEL=1` restores the
        // capacity-8 channel, so a bounded run reproduces the hang.
        let capacity = if sabotage_bus_small_channel() { 8 } else { 64 };
        let (tx, rx) = crate::stage::stage::<Decoded>(capacity);
        let done = bus_stage(&path, &tx, HOA_CH, 256, None);
        done.result.expect("the bus must decode");
        tx.close();
        let mut got = 0usize;
        while let Some(block) = rx.recv() {
            got += block.frames;
        }
        assert_eq!(
            got, frames,
            "the trailing LIST chunk was rendered as audio: {got} frames, data declares {frames}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The bus-decode contract, written independently of `HoaBusDecoder`: the same
    /// STFT grid `ObjectHoaRenderer`/`HoaBinauralRenderer` use (hop `n_fft/4`,
    /// sqrt-Hann COLA window, `n_fft - hop` latency), one rfft per ACN channel
    /// summed into the HOA bin vector, then MagLS decode and weighted OLA.
    ///
    /// Output hop `k` covers input `[k*hop - latency, k*hop - latency + n_fft)`,
    /// which is the ring-buffer framing of the shipped HOA renderers; the total
    /// length is `frames + latency`, where `latency` is the STFT OLA plus the
    /// bulk delay the decoder table itself carries.
    fn reference_decode(bus: &[f32], frames: usize, rate: u32) -> (Vec<f64>, Vec<f64>) {
        let n_fft = HoaBinauralRenderer::n_fft(rate);
        let hop = HoaBinauralRenderer::hop(rate);
        let nb = n_fft / 2 + 1;
        let win = crate::stn::sqrt_hann_cola_window(n_fft);
        let plan = FftPlan::new(n_fft);
        let decoder = MagLsDecoder::build(
            &HoaBinauralRenderer::bin_frequencies(rate),
            crate::scattering::SnowmanGeom::default(),
            2.0,
            343.0,
            true,
            0.35,
        );
        // Ring framing stays `n_fft - hop`: the decoder's bulk delay is already
        // baked into `dec_l`/`dec_r`, so adding it here would shift the read
        // window twice. It only lengthens the causal tail.
        let latency = n_fft - hop;
        let total = frames + latency + decoder.latency_samples();
        let hops = total.div_ceil(hop);
        let mut out_l = Vec::with_capacity(hops * hop);
        let mut out_r = Vec::with_capacity(hops * hop);
        let mut ola_l = vec![0.0; n_fft];
        let mut ola_r = vec![0.0; n_fft];
        let mut hoa = vec![[Complex::ZERO; HOA_CH]; nb];
        let mut frame = vec![0.0; n_fft];
        let mut spec = vec![Complex::ZERO; nb];
        let mut dec_l = vec![Complex::ZERO; nb];
        let mut dec_r = vec![Complex::ZERO; nb];
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut ifft = vec![0.0; n_fft];
        for k in 0..hops {
            hoa.fill([Complex::ZERO; HOA_CH]);
            for c in 0..HOA_CH {
                for i in 0..n_fft {
                    let at = k * hop + i;
                    let v = match at.checked_sub(latency) {
                        Some(j) if j < frames => f64::from(bus[j * HOA_CH + c]),
                        _ => 0.0,
                    };
                    frame[i] = v * win[i];
                }
                plan.rfft(&frame, &mut scratch, &mut spec);
                for b in 0..nb {
                    let v = spec[b];
                    if v != Complex::ZERO {
                        hoa[b][c] = hoa[b][c].add(v);
                    }
                }
            }
            for b in 0..nb {
                let mut l = Complex::ZERO;
                let mut r = Complex::ZERO;
                let bin = &hoa[b];
                for c in 0..HOA_CH {
                    let v = bin[c];
                    if v != Complex::ZERO {
                        l = l.add(decoder.dec_l[b][c].mul(v));
                        r = r.add(decoder.dec_r[b][c].mul(v));
                    }
                }
                dec_l[b] = l;
                dec_r[b] = r;
            }
            plan.irfft(&dec_l, &mut scratch, &mut ifft);
            for i in 0..n_fft {
                ola_l[i] += ifft[i] * win[i];
            }
            plan.irfft(&dec_r, &mut scratch, &mut ifft);
            for i in 0..n_fft {
                ola_r[i] += ifft[i] * win[i];
            }
            out_l.extend_from_slice(&ola_l[..hop]);
            out_r.extend_from_slice(&ola_r[..hop]);
            for ola in [&mut ola_l, &mut ola_r] {
                ola.copy_within(hop.., 0);
                ola[n_fft - hop..].fill(0.0);
            }
        }
        out_l.truncate(total);
        out_r.truncate(total);
        (out_l, out_r)
    }

    #[derive(Default)]
    struct Capture {
        l: Mutex<Vec<f64>>,
        r: Mutex<Vec<f64>>,
    }

    impl SampleTap for Capture {
        fn tap(&self, _planar: &[Option<&[f64]>; SLOTS], l: &[f64], r: &[f64], n: usize) {
            self.l.lock().unwrap().extend_from_slice(&l[..n]);
            self.r.lock().unwrap().extend_from_slice(&r[..n]);
        }
    }

    fn bus_cfg() -> RenderCfg {
        let mut cfg = RenderCfg::with_defaults();
        cfg.input_ambisonic = true;
        cfg.limiter.enable = false;
        cfg.out.format = OutFormat::Null;
        cfg.out.copy_metadata = false;
        cfg
    }

    /// The whole contract in one measurement: the bus WAV reaches the decoder
    /// untouched (`f32 -> f64` exact widening, no gain, no normalization, no bed
    /// decode, no second HRTF), and the output is bit-for-bit the reference
    /// decode at the same (default snowman) head, including the STFT tail.
    #[test]
    fn the_bus_reaches_the_selected_decoder_bit_exactly() {
        let dir = bus_workdir("bit-exact");
        let frames = 8192usize;
        let bus_wav = dir.join("bus.wav");
        let written = write_bus(&bus_wav, frames);

        let tools = Tools::discover();
        let caps = Caps::default();
        let tap = Arc::new(Capture::default());
        let mut opts = RenderOpts::new(&tools, &caps);
        opts.tap = Some(tap.clone());
        let report = render_file(&bus_wav, &dir.join("unused.wav"), &bus_cfg(), &opts).unwrap();

        let (rate, got_frames, bus) = read_bus(&bus_wav);
        assert_eq!(rate, RATE);
        assert_eq!(got_frames, frames);
        assert_eq!(bus, written, "the bus WAV did not round-trip bit-exactly");

        let (want_l, want_r) = reference_decode(&bus, frames, rate);
        let got_l = tap.l.lock().unwrap().clone();
        let got_r = tap.r.lock().unwrap().clone();
        assert_eq!(
            report.frames as usize,
            want_l.len(),
            "rendered frames are not input + (n_fft - hop)"
        );
        assert_eq!(got_l.len(), want_l.len(), "tap length moved");
        for i in 0..want_l.len() {
            assert_eq!(
                got_l[i].to_bits(),
                want_l[i].to_bits(),
                "left sample {i} is not the reference decode"
            );
            assert_eq!(
                got_r[i].to_bits(),
                want_r[i].to_bits(),
                "right sample {i} is not the reference decode"
            );
        }
        let peak = want_l.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            peak > 1e-3,
            "the reference decode is silent (peak {peak:.3e})"
        );
        eprintln!(
            "ambisonic bus e2e: {frames} in + {} latency = {} frames, peak {peak:.3e}",
            HoaBinauralRenderer::n_fft(rate) - HoaBinauralRenderer::hop(rate),
            want_l.len()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A 16-channel file is the 9.1.6 speaker bed, not the order-7 bus; the refusal
    /// must say so instead of failing later as an unknown layout.
    #[test]
    fn a_16_channel_file_is_refused_as_the_916_bed_not_the_bus() {
        let dir = bus_workdir("bed16");
        let p = dir.join("bed.wav");
        crate::wav::write_f32_fact(&p, RATE, 16, &vec![0f32; 16 * 256]).unwrap();
        let mut cfg = RenderCfg::with_defaults();
        cfg.input_ambisonic = true;
        cfg.out.format = OutFormat::Null;
        let tools = Tools::discover();
        let caps = Caps::default();
        let err = render_file(
            &p,
            &dir.join("out.wav"),
            &cfg,
            &RenderOpts::new(&tools, &caps),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("64-channel"), "{err}");
        assert!(err.contains("16 channels"), "{err}");
        assert!(err.contains("9.1.6"), "{err}");
        assert!(err.contains("order-7"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Bed-path settings are refused by the plan, not parsed and silently ignored.
    #[test]
    fn the_bus_plan_refuses_settings_it_cannot_honor() {
        let dir = bus_workdir("refuse");
        let bus_wav = dir.join("bus.wav");
        write_bus(&bus_wav, 512);
        let tools = Tools::discover();
        let caps = Caps::default();
        let out = dir.join("out.wav");

        let cases: Vec<RefusalCase> = vec![
            (
                "--resample",
                Box::new(|c: &mut RenderCfg| c.resample.enable = true),
            ),
            ("--ir", Box::new(|c: &mut RenderCfg| c.ir.enable = true)),
            (
                "--upmix",
                Box::new(|c: &mut RenderCfg| c.upmix.enable = true),
            ),
            (
                "--upmix-layout hoa7",
                Box::new(|c: &mut RenderCfg| {
                    c.plus.room_preset = RoomPreset::ControlRoom;
                    c.upmix.layout = UpmixLayout::Hoa7;
                }),
            ),
            (
                "--order",
                Box::new(|c: &mut RenderCfg| c.order = Some(vec![Slot::Fl, Slot::Fr])),
            ),
        ];
        for (name, mutate) in cases {
            let mut cfg = RenderCfg::with_defaults();
            cfg.input_ambisonic = true;
            mutate(&mut cfg);
            let err = plan_file(&bus_wav, &out, &cfg, &tools, &caps)
                .unwrap_err()
                .to_string();
            assert!(err.contains(name), "{name}: wrong refusal: {err}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A room selection on the bus is accepted only through the bed decode:
    /// the plan names the selected 7.1.4/9.1.6 bed and its directional feeds,
    /// and `--upmix-layout hoa7` (which names no bed) is refused rather than
    /// silently falling back to the anechoic decode.
    #[test]
    fn the_bus_plan_accepts_a_room_through_the_bed_decode() {
        let dir = bus_workdir("room-plan");
        let bus_wav = dir.join("bus.wav");
        write_bus(&bus_wav, 512);
        let tools = Tools::discover();
        let caps = Caps::default();
        let out = dir.join("out.wav");

        let mut cfg = RenderCfg::with_defaults();
        cfg.input_ambisonic = true;
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        // No encoder is verified in this environment; the plan itself is what
        // this test reads, so a null sink keeps the caps check out of the way.
        cfg.out.format = OutFormat::Null;
        let plan = plan_file(&bus_wav, &out, &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.channels, 64, "the bus stays 64 channels");
        assert_eq!(plan.mask, crate::dsp::MASK_7_1_4);
        assert_eq!(plan.order_speakers.len(), 12);
        let chain = plan.chain.join("\n");
        assert!(chain.contains("7.1.4"), "{chain}");
        assert!(chain.contains("11 directional feeds"), "{chain}");
        assert!(chain.contains("Plus room render"), "{chain}");
        assert!(chain.contains("control-room"), "{chain}");

        cfg.upmix.layout = UpmixLayout::Surround916;
        let plan = plan_file(&bus_wav, &out, &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, crate::dsp::MASK_9_1_6);
        assert_eq!(plan.order_speakers.len(), 16);
        assert!(
            plan.chain.join("\n").contains("15 directional feeds"),
            "9.1.6 must name its 15 directional feeds"
        );

        cfg.upmix.layout = UpmixLayout::Hoa7;
        let err = plan_file(&bus_wav, &out, &cfg, &tools, &caps)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--upmix-layout hoa7"), "{err}");
        assert!(err.contains("anechoic"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The routing tokens are the user-facing vocabulary shared by the CLI
    /// flag, `abras-profile/2` and `abras-config/1`; an absent key keeps the
    /// historical `auto`.
    #[test]
    fn the_bus_routing_tokens_round_trip() {
        assert_eq!(AmbisonicRouting::default(), AmbisonicRouting::Auto);
        for (routing, token) in [
            (AmbisonicRouting::Auto, "auto"),
            (AmbisonicRouting::Hoa7Binaural, "hoa7"),
            (AmbisonicRouting::BedAuto, "bed-auto"),
        ] {
            assert_eq!(routing.as_str(), token);
            assert_eq!(AmbisonicRouting::parse(token), Some(routing));
            let json = serde_json::to_value(routing).unwrap();
            assert_eq!(json, serde_json::Value::String(token.to_string()));
            let back: AmbisonicRouting = serde_json::from_value(json).unwrap();
            assert_eq!(back, routing);
        }
        assert!(AmbisonicRouting::parse("bogus").is_none());
    }

    /// The user-facing routing is what picks the decode target: `auto` follows
    /// the room, `hoa7` is the anechoic binaural decode that refuses a room
    /// instead of silently dropping it, and `bed-auto` builds the bit-exact
    /// bed even with an anechoic room.
    ///
    /// `ABRAS_SABOTAGE_AMBISONIC_ROUTING=1` forces `auto`, so the explicit
    /// routing assertions and the room refusal below must fail;
    /// `ABRAS_SABOTAGE_AMBISONIC_ROOM=1` forces the anechoic decode, so the
    /// bed plans below must fail.
    #[test]
    fn the_routing_selects_the_bed_and_refuses_a_room_on_the_binaural_decode() {
        let dir = bus_workdir("routing-plan");
        let bus_wav = dir.join("bus.wav");
        write_bus(&bus_wav, 512);
        let tools = Tools::discover();
        let caps = Caps::default();
        let out = dir.join("out.wav");

        let mut cfg = bus_cfg();

        // `auto` with an anechoic room is the direct binaural decode: no bed.
        assert_eq!(effective_ambisonic_routing(&cfg), AmbisonicRouting::Auto);
        assert!(!ambisonic_bed_active(&cfg));
        let plan = plan_file(&bus_wav, &out, &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, 0, "the binaural decode builds no speaker bed");
        assert!(plan.order_speakers.is_empty());
        assert!(
            plan.chain.join("\n").contains("MagLS binaural decode"),
            "the plan lost the binaural decode: {:?}",
            plan.chain
        );

        // `auto` with a room is the bed decode + Plus renderer.
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        assert!(ambisonic_bed_active(&cfg));
        let plan = plan_file(&bus_wav, &out, &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, crate::dsp::MASK_7_1_4);

        // `hoa7` names the anechoic decode: a room is refused, not dropped.
        cfg.ambisonic_routing = AmbisonicRouting::Hoa7Binaural;
        assert_eq!(
            effective_ambisonic_routing(&cfg),
            AmbisonicRouting::Hoa7Binaural
        );
        assert!(!ambisonic_bed_active(&cfg));
        let err = plan_file(&bus_wav, &out, &cfg, &tools, &caps)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--ambisonic-routing hoa7"), "{err}");
        assert!(err.contains("anechoic"), "{err}");
        assert!(err.contains("bed-auto"), "{err}");
        // The same routing with an anechoic room is accepted.
        cfg.plus.room_preset = RoomPreset::Anechoic;
        let plan = plan_file(&bus_wav, &out, &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, 0);

        // `bed-auto` builds the bit-exact bed even with an anechoic room.
        cfg.ambisonic_routing = AmbisonicRouting::BedAuto;
        assert!(ambisonic_bed_active(&cfg));
        let plan = plan_file(&bus_wav, &out, &cfg, &tools, &caps).unwrap();
        assert_eq!(plan.mask, crate::dsp::MASK_7_1_4);
        assert!(
            plan.chain.join("\n").contains("Plus room render"),
            "the bed routing must name the Plus renderer: {:?}",
            plan.chain
        );

        // `bed-auto` still needs a bed: `hoa7` names none.
        cfg.upmix.layout = UpmixLayout::Hoa7;
        let err = plan_file(&bus_wav, &out, &cfg, &tools, &caps)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--upmix-layout hoa7"), "{err}");
        assert!(err.contains("speaker bed"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// One hot plane-wave sample from the front on the order-7 bus, then
    /// silence: a sharp field impulse whose 2.0 amplitude puts the room render
    /// over the -6 dBTP test ceiling. The only thing that can put energy past
    /// the input is a causal tail.
    fn write_burst(path: &Path, frames: usize) -> Vec<f32> {
        let mut s = vec![0f32; frames * HOA_CH];
        let front = crate::hoa::eval_sh_order7(0.0, 0.0);
        for (dst, &f) in s.iter_mut().zip(front.iter()) {
            *dst = (2.0 * f) as f32;
        }
        crate::wav::write_f32_fact(path, RATE, 64, &s).unwrap();
        s
    }

    /// Write a valid `SimpleFreeFieldHRIR` SOFA file: 256 Fibonacci directions
    /// with 64-tap ITD-only HRIRs. Enough for `MeasuredHead::load` to validate
    /// and build its decoders; the room e2e only needs the measured path to be
    /// selected and finite, not that these HRIRs sound like a person.
    fn write_synthetic_sofa(path: &Path, rate: u32) {
        use crate::sofa::{
            PositionMetadata, SimpleFreeFieldHrir, SofaMetadata, bem_sofa_direction_grid,
            write_sofa_file,
        };
        let dirs = bem_sofa_direction_grid(256, 1.0).expect("direction grid");
        let (r, n) = (2usize, 64usize);
        let ear_y = 0.0875_f64;
        let fs = f64::from(rate);
        let mut ir = Vec::with_capacity(dirs.len() * r * n);
        let mut source_position = Vec::with_capacity(dirs.len());
        let mut delay_samples = Vec::with_capacity(dirs.len() * r);
        for p in &dirs {
            let az = p[1].atan2(p[0]).to_degrees();
            let el = p[2].clamp(-1.0, 1.0).asin().to_degrees();
            source_position.push([az, el, 1.0]);
            for sign in [1.0_f64, -1.0] {
                let d = (p[0] * p[0] + (p[1] - sign * ear_y).powi(2) + p[2] * p[2]).sqrt();
                let at = (32.0 + (d - 1.0) / 343.0 * fs).round() as usize;
                let at = at.clamp(1, n - 2);
                let mut taps = [0.0_f64; 64];
                taps[at] = 1.0 / (1.0 + d);
                taps[at + 1] = 0.5 / (1.0 + d);
                ir.extend_from_slice(&taps);
                delay_samples.push(0.0);
            }
        }
        let sofa = SimpleFreeFieldHrir {
            metadata: SofaMetadata {
                title: "synthetic ITD head".to_string(),
                database_name: "abras-tests".to_string(),
                organization: "ABRAS".to_string(),
                ..SofaMetadata::default()
            },
            m: dirs.len(),
            r,
            n,
            sampling_rate_hz: fs,
            ir,
            delay_samples,
            source_position,
            receiver_position: vec![[0.0, ear_y, 0.0], [0.0, -ear_y, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        };
        write_sofa_file(path, &sofa).expect("write synthetic SOFA");
    }

    /// The operator feature end to end: a synthetic order-7 bus through the
    /// selected room preset and a measured SOFA head. The decode stays unity
    /// and sample aligned, the Plus renderer produces a measurable room tail,
    /// the limiter engages, and no sample is non-finite.
    ///
    /// `ABRAS_SABOTAGE_AMBISONIC_ROOM=1` forces the old anechoic bus decode, so
    /// the tail length and tail energy assertions below must fail.
    #[test]
    fn the_bus_renders_through_the_room_and_the_measured_head() {
        let dir = bus_workdir("room-e2e");
        let frames = 4_096usize;
        let bus_wav = dir.join("burst.wav");
        write_burst(&bus_wav, frames);
        let sofa = dir.join("head.sofa");
        write_synthetic_sofa(&sofa, RATE);

        let tools = Tools::discover();
        let caps = Caps::default();
        let tap = Arc::new(Capture::default());
        let mut cfg = bus_cfg();
        cfg.plus.room_preset = RoomPreset::ControlRoom;
        cfg.plus.sofa = Some(sofa.clone());
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -6.0;
        let mut opts = RenderOpts::new(&tools, &caps);
        opts.tap = Some(tap.clone());
        let report = render_file(&bus_wav, &dir.join("room.wav"), &cfg, &opts).unwrap();
        assert!(
            report.renderer.contains("7.1.4 bed decode")
                && report.renderer.contains("Plus renderer"),
            "the report must name the bed decode that ran: {}",
            report.renderer
        );
        assert!(
            !report.renderer.contains("speaker renderer bypassed"),
            "the bed path ran the Plus renderer, so the report must not claim it was bypassed: {}",
            report.renderer
        );

        let out_l = tap.l.lock().unwrap().clone();
        let out_r = tap.r.lock().unwrap().clone();
        assert_eq!(out_l.len(), out_r.len(), "the tap saw ragged channels");
        assert!(
            out_l.iter().chain(out_r.iter()).all(|v| v.is_finite()),
            "the room render produced a non-finite sample"
        );
        let e_all: f64 = out_l.iter().chain(out_r.iter()).map(|v| v * v).sum();
        // The shortest causal tail this path can have is the renderer's pre-delay
        // plus its 16k-tap room IR; the anechoic bus decode ends at input + 1,664.
        assert!(
            report.frames as usize > frames + 4_096,
            "the room render stopped at {} frames: no room tail",
            report.frames
        );
        let tail_start = frames + 512;
        assert!(
            out_l.len() > tail_start,
            "the tap is shorter than the input"
        );
        let e_tail: f64 = out_l[tail_start..]
            .iter()
            .chain(out_r[tail_start..].iter())
            .map(|v| v * v)
            .sum();
        // Measured on this burst: 4.1e-8 after the input (the direct impulse holds
        // 6.7e-2), while the anechoic path emits nothing past input + 1,664. The
        // floor is an absolute energy, not a fraction of the direct peak, because
        // a room tail is supposed to be quiet.
        assert!(
            e_tail > 1e-9,
            "the room tail is silent ({e_tail:.3e} of {e_all:.3e})"
        );
        // EDC-style decay: two ~85 ms windows after the input must differ by more
        // than 10 dB. A constant numerical floor cannot pass; the measured
        // ControlRoom tail falls ~22 dB across the two windows.
        let w1_end = (tail_start + 4_096).min(out_l.len());
        let w2_end = (w1_end + 4_096).min(out_l.len());
        assert!(w2_end > w1_end, "the render ends before the EDC window");
        let window = |lo: usize, hi: usize| -> f64 {
            out_l[lo..hi]
                .iter()
                .chain(out_r[lo..hi].iter())
                .map(|v| v * v)
                .sum()
        };
        let e1 = window(tail_start, w1_end);
        let e2 = window(w1_end, w2_end);
        assert!(
            e1 > 0.0 && e1 > 10.0 * e2,
            "the room tail does not decay: {e1:.3e} then {e2:.3e}"
        );

        let l = report
            .limiter
            .expect("a limited render must report the limiter");
        assert!(
            l.pre_dbtp > -6.0,
            "the bus never reached the ceiling: pre {:+.2} dBTP",
            l.pre_dbtp
        );
        assert!(
            l.max_gain_reduction_db > 0.0,
            "the limiter never engaged (pre {:+.2} dBTP)",
            l.pre_dbtp
        );
        assert!(
            l.post_dbtp <= -6.0 + 0.01,
            "post {:+.2} dBTP against a -6.00 ceiling",
            l.post_dbtp
        );
        eprintln!(
            "ambisonic room e2e: {frames} in -> {} frames, tail {e_tail:.3e} of {e_all:.3e}, \
             limiter GR {:.2} dB (pre {:+.2}, post {:+.2} dBTP)",
            report.frames, l.max_gain_reduction_db, l.pre_dbtp, l.post_dbtp
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Captures the speaker-bed feeds the Plus renderer receives, slot-indexed
    /// so the test can check that each directional slot carries the feed the
    /// fixed decoder produced and the LFE slot stays absent.
    #[derive(Default)]
    struct BedCapture {
        feeds: Mutex<Vec<Vec<f64>>>,
    }

    impl SampleTap for BedCapture {
        fn tap(&self, planar: &[Option<&[f64]>; SLOTS], _l: &[f64], _r: &[f64], n: usize) {
            let mut feeds = self.feeds.lock().unwrap();
            if feeds.is_empty() {
                *feeds = vec![Vec::new(); SLOTS];
            }
            for (slot, feed) in planar.iter().enumerate() {
                if let Some(f) = feed {
                    feeds[slot].extend_from_slice(&f[..n]);
                }
            }
        }
    }

    /// The room bed path is a fixed matrix, not a resampled or re-derived
    /// decode: every directional feed reaching the Plus renderer is, sample
    /// for sample, `HoaBedDecoder::mode_matching(dirs, 0.35)` on the same bus,
    /// at the input length (no STFT grid, no latency), and the LFE slot is
    /// absent. The routing is `bed-auto`, so this also proves the bed path
    /// runs with an anechoic room.
    ///
    /// `ABRAS_SABOTAGE_AMBISONIC_BED_WIRING=1` builds the renderer with a flat
    /// taper, so every feed comparison below must fail.
    #[test]
    fn the_bus_to_bed_decode_is_the_fixed_mode_matching_matrix() {
        let dir = bus_workdir("bed-bit-exact");
        let frames = 4_096usize;
        let bus_wav = dir.join("bus.wav");
        let written = write_bus(&bus_wav, frames);
        // `f32 -> f64` widening is exact, so the reference sees the same input.
        let inter: Vec<f64> = written.iter().map(|&v| f64::from(v)).collect();
        let tools = Tools::discover();
        let caps = Caps::default();

        let layouts = [
            (UpmixLayout::Surround714, crate::dsp::MASK_7_1_4, 11usize),
            (UpmixLayout::Surround916, crate::dsp::MASK_9_1_6, 15usize),
        ];
        for (layout, mask, directional) in layouts {
            let mut cfg = bus_cfg();
            cfg.ambisonic_routing = AmbisonicRouting::BedAuto;
            cfg.upmix.layout = layout;
            // The default anechoic preset: this measures the decode, not the
            // room coloring, and proves `bed-auto` needs no room selector.
            let tap = Arc::new(BedCapture::default());
            let mut opts = RenderOpts::new(&tools, &caps);
            opts.tap = Some(tap.clone());
            let report = render_file(&bus_wav, &dir.join("unused.wav"), &cfg, &opts).unwrap();
            assert!(
                report.renderer.contains("Plus renderer"),
                "the bed path must report the Plus renderer: {}",
                report.renderer
            );

            let lfe = crate::dsp::slot_of(crate::dsp::CH_LFE);
            let slots: Vec<usize> = (0..SLOTS)
                .filter(|&slot| mask & (1 << slot) != 0 && slot != lfe)
                .collect();
            assert_eq!(slots.len(), directional, "directional feeds for {layout:?}");
            let dirs: Vec<(f64, f64)> = slots
                .iter()
                .map(|&slot| crate::plus::slot_direction_deg(slot, cfg.plus.width))
                .collect();
            let reference = crate::hoa::HoaBedDecoder::mode_matching(&dirs, 0.35)
                .expect("reference bed decoder");
            let mut want = vec![vec![0.0; frames]; slots.len()];
            reference.decode_interleaved(&inter, frames, &mut want);

            let got = tap.feeds.lock().unwrap().clone();
            assert_eq!(got.len(), SLOTS);
            assert!(
                got[lfe].is_empty(),
                "the LFE slot must stay absent on a pure HOA bed"
            );
            for (feed, &slot) in slots.iter().enumerate() {
                assert_eq!(
                    got[slot].len(),
                    frames,
                    "{layout:?} slot {slot} feed length moved off the input"
                );
                for i in 0..frames {
                    assert_eq!(
                        got[slot][i].to_bits(),
                        want[feed][i].to_bits(),
                        "{layout:?} slot {slot} sample {i} is not the fixed mode-matching decode"
                    );
                }
            }
            for (slot, buf) in got.iter().enumerate() {
                if mask & (1 << slot) == 0 {
                    assert!(
                        buf.is_empty(),
                        "slot {slot} is not in the bed but got a feed"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
