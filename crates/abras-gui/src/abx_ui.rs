//! Blind ABX panel: random A/B identity per trial, exact p-value, signed log.
//!
//! The panel is presentation and playback only. The blind draw, the exact
//! one-tailed binomial (`abras_core::abx::one_tailed_p`), the early-stopping
//! guard and the hash-chained log all live in [`abras_core::abx`].
//!
//! Each trial plays exactly one of the two renderings, chosen at random and
//! shown only as "X". The truth returned by
//! [`AbxSession::begin_trial`](abras_core::abx::AbxSession::begin_trial) is
//! used to choose the side to play and is not rendered until the answer has
//! been recorded; the display table shows it afterwards, as a trial log
//! should.
//!
//! # The playback seam
//!
//! [`AbxPlayback`] is handed the exact interleaved stereo [`PcmProgram`] for
//! the side to present, so a backend cannot substitute a different stimulus and
//! the tests can pin the bytes per side.
//!
//! The shipped backend is [`DaemonAbxPlayback`], a thin adapter over
//! `audition::DaemonAudition::present_program`: it plays exactly the program it
//! was handed (one side, never an A/gap/B pair) on the same worker, with the
//! same refusal and host-start policy as the canal tuner. The first press on a
//! cold host pays that policy's bounded wait (at most two seconds) before the
//! worker is enqueued; every later press only enqueues. [`SilentAbxPlayback`]
//! remains the refusing test double and the `Default`, so a panel built without
//! a playback backend can never report a silent success: its Play buttons show
//! the refusal in the status line.
//!
//! [`AbxStimulus::CanalPeak`] is the first stimulus: side A is the
//! one-third-octave probe at `+gain_db`, side B the same probe at `0 dB`. X is
//! one of those two probes, so the trial asks a question with an audible
//! ground truth, and the handed program is pinned by the seam test.
//!
//! # The log
//!
//! The saved log is TSV with a SHA-256 chain (see `abras_core::abx::TrialLog`)
//! under `$XDG_DATA_HOME/abras/abx/` (or `~/.local/share/abras/abx/`), named
//! `abx-<unix-seconds>.tsv`. The plan row carries the seed/trials commitment
//! and the chain head hashes it.
//!
//! That is tamper-evidence, not proof: the file shows it was not edited after
//! the fact and that the seed was fixed before the trials, but without a
//! trusted timestamp or an external signature it cannot establish to a third
//! party that a listening run happened when or where it claims. The "signed"
//! labels name the hash chain, not a key-based signature.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use abras_core::abx::{
    AbxConfig, AbxSession, AbxSummary, EarlyStop, Response, Variant, commitment_hex,
};

use crate::audition::{
    AbSide, AuditionRefusal, DaemonAudition, PcmProgram, SEGMENT_SECONDS, canal_program,
};

/// Export text: what the log's chain and commitment do and do not establish.
///
/// Shown beside the save action. It is deliberately not "proof": the file is
/// tamper-evident, but without a trusted timestamp or an external signature a
/// third party cannot know it came from a real listening run.
const LOG_TRUST_NOTE: &str = "Tamper-evidence, not third-party proof: the chain and the plan-row commitment show the \
     file was not edited and the seed was fixed before the trials, but without a trusted \
     timestamp or an external signature they cannot establish that a listening run happened \
     when or where it claims.";

/// The one-side playback hook ABX needs.
///
/// `present` is handed the exact program to play. A backend must not queue a
/// backlog: the daemon adapter validates the endpoint, takes the shared
/// worker's bounded one-time host-start wait only on a cold host, and then
/// enqueues this program as the newest job.
pub trait AbxPlayback: Send + Sync {
    /// Play only `side`, from exactly `program`, labelled "X" to the subject.
    fn present(&self, side: AbSide, program: PcmProgram) -> Result<(), AuditionRefusal>;
}

/// The no-audio default: **refuses** rather than silently succeeding.
///
/// A silent `Ok(())` is exactly the dead control the w10 review flagged: the
/// operator presses Play, hears nothing, and the harness reports a trial. The
/// refusal is visible in the panel's status line.
#[derive(Clone, Copy, Debug, Default)]
pub struct SilentAbxPlayback;

impl AbxPlayback for SilentAbxPlayback {
    fn present(&self, _side: AbSide, _program: PcmProgram) -> Result<(), AuditionRefusal> {
        Err(AuditionRefusal::Unsupported {
            detail: "no audible ABX backend is wired (SilentAbxPlayback); \
                     pass DaemonAbxPlayback via AbxPanel::with_playback",
        })
    }
}

/// The shipped ABX backend: exactly one caller-built program per present,
/// played by the same `DaemonAudition` worker (and under the same refusal and
/// host-start policy) the tuner and the Hear-to-Hear loop use.
pub struct DaemonAbxPlayback {
    audition: DaemonAudition,
}

impl DaemonAbxPlayback {
    pub fn new(audition: DaemonAudition) -> Self {
        Self { audition }
    }
}

impl AbxPlayback for DaemonAbxPlayback {
    fn present(&self, _side: AbSide, program: PcmProgram) -> Result<(), AuditionRefusal> {
        // The side is already baked into `program`; the worker must play it
        // exactly as handed, never an A/B pair.
        self.audition.present_program(program)
    }
}

/// The stimulus pair an ABX run compares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AbxStimulus {
    /// One-third-octave canal probe: side A is `gain_db` above side B (0 dB).
    CanalPeak { gain_db: f64 },
}

impl AbxStimulus {
    /// The program for exactly one side: the first segment of a canal program
    /// whose side A is that side's level. Side B is synthesized as a 0 dB
    /// program's side A, so no pair-layout slicing is needed beyond the
    /// documented first-segment length.
    pub fn side_program(
        self,
        side: AbSide,
        sample_rate: u32,
    ) -> Result<PcmProgram, AuditionRefusal> {
        let AbxStimulus::CanalPeak { gain_db } = self;
        let gain = match side {
            AbSide::A => gain_db,
            AbSide::B => 0.0,
        };
        let full = canal_program(gain, sample_rate)?;
        Ok(first_segment(&full, sample_rate))
    }
}

/// The first `SEGMENT_SECONDS` of a program: one complete side.
fn first_segment(program: &PcmProgram, sample_rate: u32) -> PcmProgram {
    let frames = (SEGMENT_SECONDS * f64::from(sample_rate)).round().max(0.0) as usize;
    let end = (frames * 2).min(program.samples.len());
    PcmProgram {
        samples: program.samples[..end].to_vec(),
        sample_rate,
    }
}

/// Peak sample level in dBFS (`-inf` for silence).
pub fn peak_dbfs(samples: &[f32]) -> f64 {
    let peak = samples.iter().fold(0.0_f32, |m, s| m.max(s.abs()));
    if peak > 0.0 {
        20.0 * f64::from(peak).log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// What the last successful present handed to the seam, for the status line
/// and the tests. The side stays private until the trial is answered.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PlayedSide {
    side: AbSide,
    frames: usize,
    peak_dbfs: f64,
}

/// Panel state, including the blind trial state and the playback hook.
pub struct AbxPanel {
    /// Whether the window is shown; the top bar toggles it.
    pub open: bool,
    /// Playback seam. `main.rs` supplies [`DaemonAbxPlayback`]; the `Default`
    /// is the refusing [`SilentAbxPlayback`].
    playback: Box<dyn AbxPlayback>,
    session: Option<AbxSession>,
    planned: usize,
    early_stop: bool,
    alpha: f32,
    min_trials: usize,
    seed: u64,
    /// Side-A boost of the canal probe.
    gain_db: f32,
    /// Synthesis rate. The daemon refuses a mismatched rate visibly.
    sample_rate: u32,
    status: String,
    last_played: Option<PlayedSide>,
    saved: Option<PathBuf>,
}

impl Default for AbxPanel {
    fn default() -> Self {
        Self::with_playback(Box::new(SilentAbxPlayback))
    }
}

impl AbxPanel {
    /// Build a panel that presents X through `playback`.
    pub fn with_playback(playback: Box<dyn AbxPlayback>) -> Self {
        Self {
            open: false,
            playback,
            session: None,
            planned: 12,
            early_stop: false,
            alpha: 0.05,
            min_trials: 6,
            seed: fresh_seed(),
            gain_db: 3.0,
            sample_rate: 48_000,
            status: "no session yet".to_string(),
            last_played: None,
            saved: None,
        }
    }

    /// The daemon's sample rate, so synthesis matches what the daemon will
    /// accept. `sync_playback_socket` calls this with the live snapshot.
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        if sample_rate >= 8_000 {
            self.sample_rate = sample_rate;
        }
    }

    /// Draw the window. The panel owns its open flag so the top bar and the
    /// window close button stay in agreement.
    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        let mut open = self.open;
        egui::Window::new("Blind ABX — signed p-value log")
            .open(&mut open)
            .default_pos([300.0, 160.0])
            .default_size([560.0, 480.0])
            .show(ctx, |ui| self.ui(ui));
        self.open = open;
    }

    /// The panel body, also callable from a tab if the window is not wanted.
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Blind ABX");
        ui.label(
            "Each trial plays one of two renderings, A or B, chosen at random and shown only \
             as X. Answer whether X was the A or the B. The exact one-tailed binomial \
             p-value and the signed trial log are produced by abras-core.",
        );

        ui.separator();
        ui.horizontal(|ui| {
            ui.add(
                egui::Slider::new(&mut self.gain_db, 1.0..=6.0)
                    .text("A boost dB")
                    .clamping(egui::SliderClamping::Always),
            )
            .on_hover_text(
                "Side A is the one-third-octave canal probe at this boost; side B is the same \
                 probe at 0 dB. X is one of the two.",
            );
            ui.weak(format!("{} Hz", self.sample_rate));
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::Slider::new(&mut self.planned, 4..=64)
                    .text("planned trials")
                    .clamping(egui::SliderClamping::Always),
            );
            ui.add(
                egui::Slider::new(&mut self.alpha, 0.01..=0.2)
                    .text("alpha")
                    .clamping(egui::SliderClamping::Always),
            );
            ui.checkbox(&mut self.early_stop, "early-stop guard")
                .on_hover_text(
                    "Pre-scheduled interim looks. Each look multiplies the reported p by the \
                     number of analyses so far, so stopping early cannot claim the uncorrected p.",
                );
        });
        if self.early_stop {
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut self.min_trials)
                        .range(1..=self.planned)
                        .prefix("first look "),
                );
                ui.weak("subsequent looks every `first look` trials");
            });
        }

        ui.horizontal(|ui| {
            if ui
                .button("New session")
                .on_hover_text(
                    "Draw a fresh per-trial coin from the clock and restart the trial count.",
                )
                .clicked()
            {
                self.start_session();
            }
            let can_save = self
                .session
                .as_ref()
                .is_some_and(|session| session.completed() > 0);
            if ui
                .add_enabled(can_save, egui::Button::new("Save signed log"))
                .on_hover_text(format!(
                    "Write the hash-chained TSV under the XDG data directory. The plan row \
                     carries the seed/trials commitment; a later edit to any trial, p-value, \
                     plan or seed makes the file refuse to load.\n\n{LOG_TRUST_NOTE}"
                ))
                .clicked()
            {
                self.save_default();
            }
        });
        ui.weak(LOG_TRUST_NOTE);

        let Some(view) = self.session.as_ref().map(session_view) else {
            ui.separator();
            self.status_line(ui);
            return;
        };
        ui.separator();
        if let Some(prompt) = self.prompt() {
            ui.monospace(prompt);
        }
        ui.monospace(format!(
            "Trial {} of {} · correct {}/{} · p = {:.6} · adjusted p = {:.6}",
            view.shown, view.planned, view.correct, view.completed, view.p, view.adjusted
        ));
        ui.horizontal(|ui| {
            let play_label = if view.awaiting {
                "Play X again"
            } else {
                "Play X"
            };
            if ui
                .add_enabled(!view.finished, egui::Button::new(play_label))
                .on_hover_text("Play the hidden side. The identity is not shown.")
                .clicked()
            {
                self.play_x();
            }
            if ui
                .add_enabled(view.awaiting, egui::Button::new("X is A"))
                .clicked()
            {
                self.answer(Response::A);
            }
            if ui
                .add_enabled(view.awaiting, egui::Button::new("X is B"))
                .clicked()
            {
                self.answer(Response::B);
            }
        });
        ui.horizontal(|ui| {
            if ui
                .button("Rehearse A")
                .on_hover_text("Play the A side labelled, before the blind trials.")
                .clicked()
            {
                self.play_side(AbSide::A);
            }
            if ui
                .button("Rehearse B")
                .on_hover_text("Play the B side labelled, before the blind trials.")
                .clicked()
            {
                self.play_side(AbSide::B);
            }
        });

        if let Some((summary, analyses)) = self
            .session
            .as_ref()
            .filter(|session| session.is_finished())
            .map(|session| (session.summary(), session.analyses()))
        {
            let colour = if summary.significant(self.alpha as f64) {
                egui::Color32::from_rgb(120, 200, 140)
            } else {
                egui::Color32::from_rgb(210, 170, 110)
            };
            ui.colored_label(
                colour,
                format!(
                    "{} — p = {:.6}, adjusted p = {:.6} ({analyses} analyses{})",
                    verdict(&summary, self.alpha as f64),
                    summary.p_value,
                    summary.adjusted_p_value,
                    if summary.early_stopped {
                        ", stopped early"
                    } else {
                        ""
                    }
                ),
            );
        }

        self.status_line(ui);
        if let Some(path) = &self.saved {
            ui.monospace(format!("saved: {}", path.display()));
        }

        let trials = self
            .session
            .as_ref()
            .map(|session| session.trials().to_vec())
            .unwrap_or_default();
        egui::CollapsingHeader::new(format!("Signed trial log ({})", trials.len()))
            .default_open(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(150.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        egui::Grid::new("abx_signed_log")
                            .striped(true)
                            .num_columns(5)
                            .show(ui, |ui| {
                                ui.strong("trial");
                                ui.strong("X was");
                                ui.strong("answer");
                                ui.strong("correct");
                                ui.strong("p (running)");
                                ui.end_row();
                                for trial in &trials {
                                    ui.monospace(trial.index.to_string());
                                    ui.monospace(trial.x_is.label());
                                    ui.monospace(trial.response.label());
                                    ui.monospace(if trial.correct { "yes" } else { "no" });
                                    ui.monospace(format!("{:.6}", trial.p_value));
                                    ui.end_row();
                                }
                            });
                    });
            });
    }

    /// Status and the last measured playback level. Observable success: the
    /// line names the frames and peak actually handed to the seam; a refusal
    /// is shown in the error colour rather than swallowed.
    fn status_line(&self, ui: &mut egui::Ui) {
        let refused = self.status.starts_with("playback refused");
        let colour = if refused {
            egui::Color32::from_rgb(226, 120, 100)
        } else {
            ui.visuals().text_color()
        };
        ui.colored_label(colour, self.status.as_str());
        if let Some(played) = self.last_played {
            ui.monospace(format!(
                "last present: {} frames, peak {:.1} dBFS",
                played.frames, played.peak_dbfs
            ));
        }
    }

    /// The text the subject sees for the next trial, or `None` when the run
    /// is finished. It is a function of the counter only: the hidden identity
    /// is not an input, so it cannot leak into the prompt.
    pub fn prompt(&self) -> Option<String> {
        let session = self.session.as_ref()?;
        if session.is_finished() {
            return None;
        }
        Some(format!(
            "Trial {} of {}: X is playing. Is X the A or the B?",
            session.completed() + 1,
            session.config().trials
        ))
    }

    /// Configure and start a fresh session from the panel controls.
    ///
    /// The seed is redrawn for every session: a completed run reveals its
    /// seed, so reusing it would let the next run's coins be replayed before
    /// it starts and would make the published commitment pointless.
    fn start_session(&mut self) {
        self.seed = fresh_seed();
        let config = AbxConfig {
            trials: self.planned,
            seed: self.seed,
            early_stop: self.early_stop.then(|| EarlyStop {
                min_trials: self.min_trials.clamp(1, self.planned),
                checkpoint_every: self.min_trials.clamp(1, self.planned),
                alpha: self.alpha as f64,
            }),
        };
        match AbxSession::new(config) {
            Ok(session) => {
                self.session = Some(session);
                self.saved = None;
                // The seed fixes every blind coin, so publishing it before the
                // run would let the subject replay (and forge) the whole log
                // without listening. Publish the commitment now; `answer`
                // reveals the seed once the session is finished.
                self.status = format!(
                    "new session: {} trials — commitment {} (seed revealed after the final trial)",
                    config.trials,
                    commitment_hex(config.seed, config.trials)
                );
            }
            Err(error) => self.status = error.to_string(),
        }
    }

    /// Play the pending X, or begin a trial and play the side it drew.
    fn play_x(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.is_finished() {
            return;
        }
        let hidden = match session.pending_variant() {
            Some(hidden) => hidden,
            None => match session.begin_trial() {
                Ok(hidden) => hidden,
                Err(error) => {
                    self.status = error.to_string();
                    return;
                }
            },
        };
        // The status line is blind: it must not name the side.
        self.present(side_of(hidden), None);
    }

    /// Record the answer to the pending trial.
    fn answer(&mut self, response: Response) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        match session.answer(response) {
            Ok(trial) => {
                let index = trial.index;
                let x_is = trial.x_is;
                let finished = session.is_finished();
                // Reveal the seed only now: with the run over, it lets the
                // subject recompute the commitment and check that the flips
                // were fixed in advance.
                let config = session.config();
                self.status = if finished {
                    format!(
                        "session complete — seed {:#018x} revealed; commitment {} — save the signed log",
                        config.seed,
                        commitment_hex(config.seed, config.trials)
                    )
                } else {
                    format!("trial {index}: X was {} — answer recorded", x_is.label())
                };
            }
            Err(error) => self.status = error.to_string(),
        }
    }

    /// Hand one labelled side to the playback hook (rehearsal).
    fn play_side(&mut self, side: AbSide) {
        self.present(side, Some(side));
    }

    /// Build the side's exact program, hand it to the seam, and make the
    /// outcome observable. `announce` is the side name for a labelled rehearsal;
    /// `None` keeps the blind X wording.
    fn present(&mut self, side: AbSide, announce: Option<AbSide>) {
        let stimulus = AbxStimulus::CanalPeak {
            gain_db: f64::from(self.gain_db),
        };
        let program = match stimulus.side_program(side, self.sample_rate) {
            Ok(program) => program,
            Err(error) => {
                self.last_played = None;
                self.status = format!("playback refused: {error}");
                return;
            }
        };
        let frames = program.samples.len() / 2;
        let peak = peak_dbfs(&program.samples);
        match self.playback.present(side, program) {
            Ok(()) => {
                self.last_played = Some(PlayedSide {
                    side,
                    frames,
                    peak_dbfs: peak,
                });
                self.status = match announce {
                    Some(side) => format!(
                        "played {} side: {frames} frames, peak {peak:.1} dBFS",
                        side_name(side)
                    ),
                    None => format!("playing X: {frames} frames, peak {peak:.1} dBFS"),
                };
            }
            Err(error) => {
                self.last_played = None;
                self.status = format!("playback refused: {error}");
            }
        }
    }

    /// Save to the XDG path for this run.
    fn save_default(&mut self) {
        let Some(path) = default_log_path() else {
            self.status = "no XDG_DATA_HOME or HOME to save the log under".to_string();
            return;
        };
        match self.save_to(&path) {
            Ok(()) => {
                self.status =
                    "hash-chained log written and verified — tamper-evidence, not third-party proof"
                        .to_string();
                self.saved = Some(path);
            }
            Err(error) => self.status = error,
        }
    }

    /// Save to an explicit path (the tests use this; the button uses
    /// [`save_default`](Self::save_default)).
    fn save_to(&mut self, path: &Path) -> Result<(), String> {
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| "no session to save".to_string())?;
        session.log().write(path).map_err(|error| error.to_string())
    }
}

/// The snapshot the body renders. Built from the session before any control
/// can mutate it, so a frame cannot hold a borrow across a click.
struct SessionView {
    shown: usize,
    planned: usize,
    completed: usize,
    correct: usize,
    p: f64,
    adjusted: f64,
    awaiting: bool,
    finished: bool,
}

fn session_view(session: &AbxSession) -> SessionView {
    let finished = session.is_finished();
    SessionView {
        shown: if finished {
            session.completed()
        } else {
            session.completed() + 1
        },
        planned: session.config().trials,
        completed: session.completed(),
        correct: session.correct(),
        p: session.p_value(),
        adjusted: session.adjusted_p_value(),
        awaiting: session.pending_variant().is_some(),
        finished,
    }
}

/// Map a hidden core variant onto the playback hook's side.
pub fn side_of(variant: Variant) -> AbSide {
    match variant {
        Variant::A => AbSide::A,
        Variant::B => AbSide::B,
    }
}

fn side_name(side: AbSide) -> &'static str {
    match side {
        AbSide::A => "A",
        AbSide::B => "B",
    }
}

/// One-line reading of a finished run at `alpha`.
pub fn verdict(summary: &AbxSummary, alpha: f64) -> &'static str {
    if summary.significant(alpha) {
        "discrimination supported"
    } else {
        "no significant discrimination at this alpha"
    }
}

/// The XDG data directory for ABX logs:
/// `$XDG_DATA_HOME/abras/abx`, else `$HOME/.local/share/abras/abx`.
/// A relative `XDG_DATA_HOME` is invalid under the XDG spec and is ignored.
pub fn log_dir(xdg_data_home: Option<&OsStr>, home: Option<&OsStr>) -> Option<PathBuf> {
    let base = xdg_data_home
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| home.map(|home| PathBuf::from(home).join(".local").join("share")))?;
    Some(base.join("abras").join("abx"))
}

/// `.../abx-<unix-seconds>.tsv` under [`log_dir`] for the current environment.
pub fn default_log_path() -> Option<PathBuf> {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    log_dir(
        std::env::var_os("XDG_DATA_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
    .map(|dir| dir.join(format!("abx-{seconds}.tsv")))
}

/// A clock- and process-derived seed. The run is reproducible from the seed
/// revealed at completion and recorded in the log; until then only its
/// [`commitment_hex`] digest is shown.
fn fresh_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ (u64::from(std::process::id())).rotate_left(32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::abx::TrialLog;
    use std::sync::{Arc, Mutex};

    /// Test-only sabotage: forcing the shipped seam back to
    /// [`SilentAbxPlayback`] must turn the audibility assertion red.
    const SABOTAGE_ABX_SILENT: &str = "ABRAS_SABOTAGE_ABX_SILENT";

    /// Programs presented through the recording seam, shared with the test body.
    type PlayedPrograms = Arc<Mutex<Vec<(AbSide, PcmProgram)>>>;

    #[derive(Clone, Default)]
    struct RecordingPlayback(PlayedPrograms);

    impl AbxPlayback for RecordingPlayback {
        fn present(&self, side: AbSide, program: PcmProgram) -> Result<(), AuditionRefusal> {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((side, program));
            Ok(())
        }
    }

    fn recording() -> (RecordingPlayback, PlayedPrograms) {
        let played = Arc::new(Mutex::new(Vec::new()));
        (RecordingPlayback(played.clone()), played)
    }

    /// The shipped seam unless the sabotage switch restores the silent one.
    fn shipped_seam(rec: RecordingPlayback) -> Box<dyn AbxPlayback> {
        let silent = matches!(
            std::env::var(SABOTAGE_ABX_SILENT).ok().as_deref(),
            Some("1") | Some("true")
        );
        if silent {
            Box::new(SilentAbxPlayback)
        } else {
            Box::new(rec)
        }
    }

    fn panel(playback: Box<dyn AbxPlayback>, planned: usize) -> AbxPanel {
        let mut panel = AbxPanel::with_playback(playback);
        panel.planned = planned;
        panel.early_stop = false;
        panel
    }

    fn answer_truth(panel: &mut AbxPanel) {
        let hidden = panel
            .session
            .as_ref()
            .and_then(|session| session.pending_variant())
            .expect("a trial is pending");
        panel.answer(match hidden {
            Variant::A => Response::A,
            Variant::B => Response::B,
        });
    }

    fn hidden_sign(hidden: Variant) -> i8 {
        match hidden {
            Variant::A => 1,
            Variant::B => -1,
        }
    }

    /// Audibility leg: the seam receives a non-silent program and the panel
    /// reports the measured level. Sabotage (`ABRAS_SABOTAGE_ABX_SILENT=1`)
    /// restores `SilentAbxPlayback`, so no program is handed over and this
    /// test fails.
    #[test]
    fn playback_is_audible_and_observable_unless_sabotaged() {
        let (rec, seen) = recording();
        let mut panel = panel(shipped_seam(rec), 4);
        panel.play_side(AbSide::A);

        let seen = seen.lock().unwrap();
        assert_eq!(
            seen.len(),
            1,
            "the play button handed nothing to the playback seam: {seen:?}"
        );
        let (side, program) = &seen[0];
        assert_eq!(*side, AbSide::A);
        assert!(!program.samples.is_empty(), "the handed program is empty");
        let peak = peak_dbfs(&program.samples);
        assert!(
            peak > -30.0 && peak.is_finite(),
            "the handed program is effectively silent (peak {peak} dBFS)"
        );
        assert!(
            panel.status.starts_with("played A side"),
            "a successful present must be observable, got {:?}",
            panel.status
        );
        let played = panel.last_played.expect("the level readout is missing");
        assert_eq!(played.frames, program.samples.len() / 2);
        assert_eq!(played.peak_dbfs, peak);
    }

    /// The exact PCM handed per side is pinned: A is the boosted probe, B the
    /// 0 dB probe, and the two are not interchangeable.
    #[test]
    fn the_seam_receives_the_exact_program_for_each_side() {
        let (rec, seen) = recording();
        let mut panel = panel(Box::new(rec), 4);
        panel.gain_db = 3.0;
        panel.sample_rate = 48_000;
        panel.play_side(AbSide::A);
        panel.play_side(AbSide::B);

        let stimulus = AbxStimulus::CanalPeak { gain_db: 3.0 };
        let want_a = stimulus.side_program(AbSide::A, 48_000).unwrap();
        let want_b = stimulus.side_program(AbSide::B, 48_000).unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], (AbSide::A, want_a.clone()));
        assert_eq!(seen[1], (AbSide::B, want_b.clone()));
        assert_ne!(want_a.samples, want_b.samples, "A and B must differ");
        let gain_db = peak_dbfs(&want_a.samples) - peak_dbfs(&want_b.samples);
        assert!(
            (gain_db - 3.0).abs() < 0.1,
            "A should be 3 dB above B, measured {gain_db} dB"
        );
    }

    /// The w10 requirement in one place: Rehearse A, Rehearse B, Play X and a
    /// Play X replay each hand the recorder exactly one finite program, never
    /// an A/gap/B pair and never a silent success.
    #[test]
    fn each_control_streams_exactly_one_program() {
        let (rec, seen) = recording();
        let mut panel = panel(Box::new(rec), 4);
        panel.start_session();

        panel.play_side(AbSide::A);
        assert_eq!(
            seen.lock().unwrap().len(),
            1,
            "Rehearse A must stream exactly one program"
        );
        panel.play_side(AbSide::B);
        assert_eq!(
            seen.lock().unwrap().len(),
            2,
            "Rehearse B must stream exactly one program"
        );
        panel.play_x();
        assert_eq!(
            seen.lock().unwrap().len(),
            3,
            "Play X must stream exactly one program"
        );
        panel.play_x();
        assert_eq!(
            seen.lock().unwrap().len(),
            4,
            "Play X again must stream exactly one program"
        );

        let seen = seen.lock().unwrap();
        for (side, program) in seen.iter() {
            assert!(
                !program.samples.is_empty(),
                "the program for {side:?} is empty"
            );
            assert_eq!(program.sample_rate, panel.sample_rate);
        }
        assert!(
            panel.last_played.is_some(),
            "the last present must be observable"
        );
    }

    /// A silent backend must surface as a visible refusal, never as an Ok, and
    /// the status line must carry the backend's typed message rather than a
    /// generic failure.
    #[test]
    fn a_silent_backend_is_a_visible_refusal() {
        let mut panel = panel(Box::new(SilentAbxPlayback), 4);
        panel.play_side(AbSide::A);
        assert!(
            panel.status.starts_with("playback refused"),
            "silent playback must refuse visibly, got {:?}",
            panel.status
        );
        assert!(
            panel.status.contains("no audible ABX backend is wired"),
            "the typed Unsupported message must reach the status line, got {:?}",
            panel.status
        );
        assert!(panel.last_played.is_none());
    }

    /// The shipped adapter's typed refusal is what the panel shows: with no
    /// resolved daemon socket, `DaemonAbxPlayback` refuses with
    /// `NoDaemonSocket` and the panel copies that exact message into the
    /// status line instead of reporting a silent success.
    #[test]
    fn the_daemon_adapter_refusal_is_visible_in_the_status_line() {
        let mut panel = panel(Box::new(DaemonAbxPlayback::new(DaemonAudition::new())), 4);
        panel.play_side(AbSide::A);
        assert!(
            panel.status.starts_with("playback refused"),
            "the daemon adapter must refuse visibly, got {:?}",
            panel.status
        );
        assert!(
            panel
                .status
                .contains("no abras-pipewire control socket is resolved"),
            "the typed NoDaemonSocket message must reach the status line, got {:?}",
            panel.status
        );
        assert!(panel.last_played.is_none());
    }

    /// The shipped adapter is over the real daemon worker, not a stub: with no
    /// endpoint resolved it refuses before queueing anything.
    #[test]
    fn the_daemon_adapter_refuses_when_no_host_is_configured() {
        let backend = DaemonAbxPlayback::new(DaemonAudition::new());
        let program = AbxStimulus::CanalPeak { gain_db: 3.0 }
            .side_program(AbSide::A, 48_000)
            .expect("the canal probe synthesizes");
        match backend.present(AbSide::A, program) {
            Err(AuditionRefusal::NoDaemonSocket) => {}
            other => panic!("expected NoDaemonSocket, got {other:?}"),
        }
    }

    /// The blind prompt is a function of the trial counter only; it cannot
    /// leak the hidden identity because it does not receive it.
    #[test]
    fn the_prompt_never_names_the_hidden_side() {
        let (rec, _) = recording();
        let mut panel = panel(Box::new(rec), 8);
        panel.start_session();
        assert_eq!(
            panel.session.as_ref().unwrap().pending_variant(),
            None,
            "a session starts with no trial pending"
        );
        assert_eq!(
            panel.prompt(),
            Some("Trial 1 of 8: X is playing. Is X the A or the B?".to_string())
        );
        panel.play_x();
        assert!(panel.session.as_ref().unwrap().pending_variant().is_some());
        assert_eq!(
            panel.prompt(),
            Some("Trial 1 of 8: X is playing. Is X the A or the B?".to_string())
        );
    }

    /// X is handed to the seam as the hidden draw, replayed identically, and
    /// the status never names the side.
    #[test]
    fn x_is_the_hidden_side_and_the_status_stays_blind() {
        let (rec, seen) = recording();
        let mut panel = panel(Box::new(rec), 8);
        panel.start_session();
        panel.play_x();
        panel.play_x();
        let hidden = panel
            .session
            .as_ref()
            .unwrap()
            .pending_variant()
            .expect("pending");
        assert!(
            panel.status.starts_with("playing X"),
            "blind status must not name the side: {:?}",
            panel.status
        );
        assert!(
            !panel.status.contains(" side"),
            "blind status leaked a side label: {:?}",
            panel.status
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].0, side_of(hidden));
        assert_eq!(seen[1].0, side_of(hidden));
        assert_eq!(seen[0].1, seen[1].1, "replay must hand identical PCM");
    }

    /// A full all-correct session reaches a hand-computed p-value, and the
    /// saved log reads back with the same score and a verified chain.
    #[test]
    fn a_perfect_session_saves_a_verifiable_signed_log() {
        let (rec, _) = recording();
        let mut panel = panel(Box::new(rec), 6);
        panel.start_session();
        for _ in 0..6 {
            panel.play_x();
            answer_truth(&mut panel);
        }
        let session = panel.session.as_ref().expect("session");
        assert!(session.is_finished());
        assert_eq!(session.correct(), 6);
        assert_eq!(session.p_value(), 1.0 / 64.0);

        let dir =
            std::env::temp_dir().join(format!("abras-abx-ui-{}-{}", std::process::id(), line!()));
        let path = dir.join("log.tsv");
        panel.save_to(&path).expect("log saves");
        let back = TrialLog::read(&path).expect("log reads and verifies");
        assert_eq!(back.completed(), 6);
        assert_eq!(back.correct(), 6);
        assert_eq!(back.p_value(), 1.0 / 64.0);
        assert!(!back.early_stopped());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The answer buttons record the chosen side, and the truth is revealed
    /// only in the answered-trial record.
    #[test]
    fn answering_records_the_choice_and_reveals_the_truth() {
        let (rec, _) = recording();
        let mut panel = panel(Box::new(rec), 4);
        panel.start_session();
        panel.play_x();
        let hidden = panel.session.as_ref().unwrap().pending_variant().unwrap();
        // Answer the opposite of the truth.
        panel.answer(match hidden {
            Variant::A => Response::B,
            Variant::B => Response::A,
        });
        let trial = &panel.session.as_ref().unwrap().trials()[0];
        assert_eq!(trial.x_is, hidden);
        assert!(!trial.correct);
        assert_eq!(trial.sign, -hidden_sign(hidden));
        assert_eq!(panel.session.as_ref().unwrap().correct(), 0);
    }

    /// The status commits to the blind draw before the run and reveals the
    /// seed only after the final answer. Anyone who could read the seed during
    /// the run could replay `CoinRng` and forge a perfect chained log without
    /// listening; the commitment gives the completed run the same
    /// advance-fixed guarantee without that leak.
    #[test]
    fn the_status_commits_before_the_run_and_reveals_the_seed_only_at_the_end() {
        let (rec, _) = recording();
        let mut panel = panel(Box::new(rec), 4);
        panel.start_session();
        let seed = panel.session.as_ref().expect("session").config().seed;
        let seed_text = format!("{seed:#018x}");
        let commitment = commitment_hex(seed, 4);

        assert!(
            panel.status.contains(&commitment),
            "the pre-session status must publish the commitment: {:?}",
            panel.status
        );
        assert!(
            !panel.status.contains(&seed_text),
            "the pre-session status leaked the seed: {:?}",
            panel.status
        );

        for _ in 0..3 {
            panel.play_x();
            answer_truth(&mut panel);
        }
        assert!(
            !panel.status.contains(&seed_text),
            "the seed leaked before the final trial: {:?}",
            panel.status
        );

        panel.play_x();
        answer_truth(&mut panel);
        assert!(panel.session.as_ref().expect("session").is_finished());
        assert!(
            panel.status.contains(&seed_text),
            "the completed status must reveal the seed: {:?}",
            panel.status
        );
        assert!(
            panel.status.contains(&commitment),
            "the completed status must repeat the commitment: {:?}",
            panel.status
        );
        let revealed = panel
            .status
            .split_whitespace()
            .find(|token| token.starts_with("0x"))
            .expect("a revealed seed token");
        let revealed = u64::from_str_radix(revealed.trim_start_matches("0x"), 16)
            .expect("the revealed seed is hex");
        assert_eq!(revealed, seed);
        assert_eq!(
            commitment_hex(revealed, 4),
            commitment,
            "the commitment must verify against the revealed seed"
        );
    }

    #[test]
    fn xdg_log_dir_prefers_an_absolute_data_home_and_falls_back_to_home() {
        assert_eq!(
            log_dir(Some(OsStr::new("/xdg")), Some(OsStr::new("/home/u"))),
            Some(PathBuf::from("/xdg/abras/abx"))
        );
        assert_eq!(
            log_dir(
                Some(OsStr::new("relative-is-invalid")),
                Some(OsStr::new("/home/u"))
            ),
            Some(PathBuf::from("/home/u/.local/share/abras/abx"))
        );
        assert_eq!(
            log_dir(None, Some(OsStr::new("/home/u"))),
            Some(PathBuf::from("/home/u/.local/share/abras/abx"))
        );
        assert_eq!(log_dir(None, None), None);
    }

    #[test]
    fn verdict_reads_the_adjusted_p_value() {
        let summary = AbxSummary {
            planned: 10,
            completed: 10,
            correct: 9,
            p_value: 0.010_742_187_5,
            adjusted_p_value: 0.010_742_187_5,
            early_stopped: false,
        };
        assert!(summary.significant(0.05));
        assert!(verdict(&summary, 0.05).starts_with("discrimination"));
        assert!(!summary.significant(0.01));
        assert!(verdict(&summary, 0.01).starts_with("no significant"));
    }
}
