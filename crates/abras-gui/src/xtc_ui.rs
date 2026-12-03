//! The XTC tab: transaural crosstalk cancellation for two desk speakers.
//!
//! The engine has no XTC stage — `RenderCfg` and the batch pipeline are the
//! in-process render contract, and adding a canceller there is a core change.
//! The CLI already owns the shipped stage (`--xtc` / `--xtc-stereo` with its
//! four knobs), so this tab writes the same settings into an `abras-profile/2`
//! bundle and runs the CLI once per queued file, exactly like the Atmos object
//! bus runs its own child. The panel shows the exact command line before it is
//! used, and the job kills the child on cancel.
//!
//! What the bundle cannot carry (the CLI's profile schema is engine/head/room/
//! bake/scan) is passed as explicit flags: the output container, the level
//! management, the XTC mode and knobs, and — for a Normal session, whose
//! profile deliberately normalizes the SOFA away — `--sofa`. The mastering and
//! spatial stages the engine block cannot state ride the same way
//! (`--upmix*`, `--vbass*`, `--detail*`, `--unmask*`, `--ir*`, the limiter's
//! shaping knobs, `--true-peak`, the resampler's own knobs and `--sha256`),
//! because the CLI builds the same `RenderCfg` from them that the panel builds
//! in-process. The advanced block/queue/stream and channel-order overrides
//! still run at the CLI's defaults, which is why the panel prints the exact
//! command rather than claiming a bit-identical in-process match.

use crate::ipc::{self, LiveXtcSpec};
use crate::settings::{Format, Settings, XtcHrirSource, XtcMode, XtcSettings};
use abras_core::batch;
use abras_core::pcm::BitDepth;
use abras_core::upmix::{UpmixLayout, UpmixMode};
use abras_core::xtc::{XtcConfig, XtcProcessor, XtcReport};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The panel's own state: the design preview, keyed by the config it was built
/// from so a slider drag recomputes it and an idle frame does not.
#[derive(Default)]
pub struct XtcPanelState {
    preview: Option<(XtcConfig, Result<XtcReport, String>)>,
    /// How many times a design was actually built; the test uses it to prove
    /// an idle frame reuses the previous one.
    designs: u32,
    /// The last live-apply result: the staged document, or the local bounds
    /// refusal. The daemon's own `ok:false` is latched in the IPC client and
    /// drawn from there, so it is never lost to a frame boundary.
    live_note: Option<String>,
}

impl XtcPanelState {
    /// The design report for `cfg`, recomputed only when the config changed.
    ///
    /// This is the real core [`XtcProcessor`]'s own report — the same numbers
    /// the CLI prints — so the OSD switch is a real switch here even though the
    /// shipped render stage pins OSD on.
    pub fn report_for(&mut self, cfg: XtcConfig) -> &Result<XtcReport, String> {
        let stale = !matches!(&self.preview, Some((cached, _)) if *cached == cfg);
        if stale {
            let report = XtcProcessor::from_sphere(&cfg)
                .map(|processor| processor.report().clone())
                .map_err(|error| error.to_string());
            self.preview = Some((cfg, report));
            self.designs += 1;
        }
        &self
            .preview
            .as_ref()
            .expect("the preview was just filled")
            .1
    }
}

/// One finished file, addressed by its index in the job's item list (which the
/// caller mirrors into the queue).
#[derive(Clone, Debug)]
pub struct XtcItemResult {
    pub index: usize,
    pub ok: bool,
    pub note: String,
}

/// What the panel draws while a job runs.
#[derive(Clone, Debug, Default)]
pub struct XtcSnapshot {
    pub running: bool,
    pub cancelled: bool,
    pub finished: bool,
    pub total: usize,
    pub done: usize,
    pub failed: usize,
    pub current: Option<PathBuf>,
    /// The exact argv of the file in flight (or the last one).
    pub argv: Vec<String>,
    /// The job's most recent output lines, oldest first.
    pub lines: Vec<String>,
}

#[derive(Default)]
struct JobState {
    running: bool,
    cancelled: bool,
    finished: bool,
    total: usize,
    done: usize,
    failed: usize,
    current: Option<PathBuf>,
    argv: Vec<String>,
    lines: Vec<String>,
    results: Vec<XtcItemResult>,
}

/// A running (or last-finished) XTC batch of `abras` children.
pub struct XtcRenderJob {
    cancel: Arc<AtomicBool>,
    state: Arc<Mutex<JobState>>,
}

const LOG_CAP: usize = 80;

impl XtcRenderJob {
    /// Run the queue through the CLI, one child at a time, on a worker thread.
    ///
    /// The profile bundle is written on that thread (a 3D bundle hashes the
    /// SOFA head, which must not block the UI), into the system temp directory
    /// with a unique name, and removed when the job ends. Asset paths are made
    /// absolute first: the bundle is read from the temp directory, so a
    /// relative SOFA path would resolve against the wrong base.
    pub fn start(settings: Settings, items: Vec<batch::Item>, program: PathBuf) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(JobState {
            total: items.len(),
            ..JobState::default()
        }));
        let thread_state = Arc::clone(&state);
        let thread_cancel = Arc::clone(&cancel);
        std::thread::Builder::new()
            .name("abras-xtc".to_string())
            .spawn(move || {
                run_job(settings, items, program, thread_state, thread_cancel);
            })
            .expect("the XTC worker thread must spawn");
        Self { cancel, state }
    }

    pub fn is_running(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.running)
            .unwrap_or(false)
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn snapshot(&self) -> XtcSnapshot {
        match self.state.lock() {
            Ok(state) => XtcSnapshot {
                running: state.running,
                cancelled: state.cancelled,
                finished: state.finished,
                total: state.total,
                done: state.done,
                failed: state.failed,
                current: state.current.clone(),
                argv: state.argv.clone(),
                lines: state.lines.clone(),
            },
            Err(_) => XtcSnapshot::default(),
        }
    }

    /// Move the finished rows out; later calls return empty.
    pub fn take_results(&self) -> Vec<XtcItemResult> {
        match self.state.lock() {
            Ok(mut state) => std::mem::take(&mut state.results),
            Err(_) => Vec::new(),
        }
    }
}

fn run_job(
    settings: Settings,
    items: Vec<batch::Item>,
    program: PathBuf,
    state: Arc<Mutex<JobState>>,
    cancel: Arc<AtomicBool>,
) {
    {
        let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
        state.running = true;
    }
    // A panic in the worker must not leave the panel spinning forever.
    let _guard = JobGuard(Arc::clone(&state));
    let mut settings = settings;
    absolutize_asset_paths(&mut settings);
    let profile = temp_path("json");
    let log = temp_path("log");
    let bundle = settings
        .profile_json(&settings.profile_name, None, None, None)
        .and_then(|value| {
            serde_json::to_string_pretty(&value)
                .map_err(|error| format!("cannot serialize the render profile: {error}"))
        });
    let bundle = match bundle {
        Ok(text) => match std::fs::write(&profile, text) {
            Ok(()) => Ok(()),
            Err(error) => Err(format!(
                "cannot write the render profile `{}`: {error}",
                profile.display()
            )),
        },
        Err(error) => Err(error),
    };
    if let Err(error) = bundle {
        let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
        push_line(&mut state, format!("error: {error}"));
        for index in 0..items.len() {
            state.results.push(XtcItemResult {
                index,
                ok: false,
                note: error.clone(),
            });
            state.failed += 1;
        }
        state.done = items.len();
        state.finished = true;
        state.running = false;
        let _ = std::fs::remove_file(&profile);
        return;
    }

    let log_file = std::fs::File::create(&log).ok();
    let mut log_offset: u64 = 0;
    for (index, item) in items.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
            state.cancelled = true;
            break;
        }
        let argv = render_argv(&settings, item, &program, &profile);
        {
            let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
            state.current = Some(item.src.clone());
            state.argv = argv.clone();
            push_line(&mut state, format!("$ {}", shell_join(&argv)));
        }
        let outcome = run_child(
            &argv,
            &log,
            log_file.as_ref(),
            &mut log_offset,
            &state,
            &cancel,
        );
        let (ok, note) = match outcome {
            ChildOutcome::Cancelled => {
                let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
                state.cancelled = true;
                state.results.push(XtcItemResult {
                    index,
                    ok: false,
                    note: "cancelled".to_string(),
                });
                state.failed += 1;
                break;
            }
            ChildOutcome::Spawn(error) => (
                false,
                format!("cannot run `{}`: {error}", program.display()),
            ),
            ChildOutcome::Exited(status) => {
                if status.success() {
                    if item.dst.is_file() {
                        (true, format!("wrote {}", item.dst.display()))
                    } else {
                        (
                            false,
                            format!(
                                "the child exited 0 but {} was not written",
                                item.dst.display()
                            ),
                        )
                    }
                } else {
                    let tail = last_nonempty_line(&log);
                    let note = match tail {
                        Some(line) => line,
                        None => format!("the child exited with {status}"),
                    };
                    (false, note)
                }
            }
        };
        let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
        state.results.push(XtcItemResult {
            index,
            ok,
            note: note.clone(),
        });
        if ok {
            state.done += 1;
        } else {
            state.failed += 1;
        }
        push_line(&mut state, note);
    }
    {
        let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
        state.running = false;
        state.finished = true;
        state.current = None;
    }
    let _ = std::fs::remove_file(&profile);
    let _ = std::fs::remove_file(&log);
}

enum ChildOutcome {
    Cancelled,
    Spawn(std::io::Error),
    Exited(std::process::ExitStatus),
}

struct JobGuard(Arc<Mutex<JobState>>);

impl Drop for JobGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = self.0.lock() {
            state.running = false;
            state.finished = true;
            state.current = None;
        }
    }
}

fn run_child(
    argv: &[String],
    log: &Path,
    log_file: Option<&std::fs::File>,
    log_offset: &mut u64,
    state: &Arc<Mutex<JobState>>,
    cancel: &Arc<AtomicBool>,
) -> ChildOutcome {
    use std::process::{Command, Stdio};
    let mut command = Command::new(&argv[0]);
    command.args(&argv[1..]);
    if let Some(file) = log_file
        && let (Ok(out), Ok(err)) = (file.try_clone(), file.try_clone())
    {
        command.stdout(Stdio::from(out)).stderr(Stdio::from(err));
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => return ChildOutcome::Spawn(error),
    };
    loop {
        if cancel.load(Ordering::SeqCst) {
            let _ = child.kill();
            let _ = child.wait();
            drain_log(log, log_offset, state);
            return ChildOutcome::Cancelled;
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                drain_log(log, log_offset, state);
                return ChildOutcome::Exited(status);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return ChildOutcome::Spawn(error);
            }
        }
    }
}

/// Move any complete lines the child appended to the job log into the panel.
///
/// The offset only advances to the last newline: a partial last line is read
/// again after the next append instead of being split in two.
fn drain_log(log: &Path, offset: &mut u64, state: &Arc<Mutex<JobState>>) {
    let Ok(bytes) = std::fs::read(log) else {
        return;
    };
    let text = String::from_utf8_lossy(&bytes);
    let start = *offset as usize;
    if start >= text.len() {
        return;
    }
    let fresh = &text[start..];
    let Some(end) = fresh.rfind('\n') else {
        return;
    };
    let complete = end + 1;
    *offset = (start + complete) as u64;
    let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
    for line in fresh[..complete].lines() {
        let line = line.trim_end();
        if !line.is_empty() {
            push_line(&mut state, line.to_string());
        }
    }
}

fn last_nonempty_line(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_string)
}

fn push_line(state: &mut JobState, line: String) {
    state.lines.push(line);
    if state.lines.len() > LOG_CAP {
        state.lines.remove(0);
    }
}

fn temp_path(extension: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "abras-xtc-{}-{nanos}.{extension}",
        std::process::id()
    ))
}

/// Make every asset path the profile will reference absolute.
///
/// `profile_json` records paths as the panel holds them; the bundle is read
/// from the temp directory, so a relative path would resolve there instead of
/// against the session's working directory.
fn absolutize_asset_paths(settings: &mut Settings) {
    let cwd = std::env::current_dir().unwrap_or_default();
    let fix = |path: &mut PathBuf| {
        if !path.as_os_str().is_empty() && path.is_relative() {
            *path = cwd.join(&*path);
        }
    };
    fix(&mut settings.sofa);
    fix(&mut settings.head_mesh);
    fix(&mut settings.room_json);
    if let Some(sofa) = settings.plus.sofa.as_mut() {
        fix(sofa);
    }
}

/// The full CLI argv for one item. `program` is argv[0] so the panel can show
/// the exact command without guessing the binary.
pub fn render_argv(
    settings: &Settings,
    item: &batch::Item,
    program: &Path,
    profile: &Path,
) -> Vec<String> {
    let mut argv = vec![
        program.display().to_string(),
        item.src.display().to_string(),
    ];
    let out_dir = item
        .dst
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    argv.push("-o".to_string());
    argv.push(out_dir.display().to_string());
    argv.push("-f".to_string());
    argv.push(
        match settings.format {
            Format::Flac => "flac",
            Format::Wav => "wav",
        }
        .to_string(),
    );
    if settings.format == Format::Flac {
        argv.push("--level".to_string());
        argv.push(settings.flac_level.to_string());
    }
    argv.push("--depth".to_string());
    argv.push(depth_name(settings.depth).to_string());
    argv.push("--dither".to_string());
    argv.push(settings.dither.ffmpeg_name().to_string());
    if !settings.copy_metadata {
        argv.push("--no-metadata".to_string());
    }
    if settings.overwrite {
        argv.push("--force".to_string());
    }
    // The level-management half the profile cannot carry. The mapping mirrors
    // `Settings::render_cfg`: a setpoint stands in for both the trim and the
    // ceiling, so the CLI's conflict rule is honoured by never sending all
    // three.
    if !settings.limiter {
        argv.push("--no-limit".to_string());
    } else if let Some(setpoint) = settings.setpoint_db {
        argv.push("--setpoint".to_string());
        argv.push(format!("{setpoint}"));
    } else {
        argv.push("--gain".to_string());
        argv.push(format!("{}", settings.gain_db));
        argv.push("--ceiling".to_string());
        argv.push(format!("{}", settings.ceiling_db));
    }
    if settings.dc_block {
        argv.push("--dc-block".to_string());
    }
    argv.push("--profile-load".to_string());
    argv.push(profile.display().to_string());
    argv.extend(plus_head_flags(settings));
    argv.extend(settings.xtc.cli_flags());
    // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_GUI_XTC_MASTERING`
    // drops the mastering block, restoring the old argv that ran at the CLI's
    // own defaults, so `xtc_argv_forwards_the_mastering_settings_the_panel_shows`
    // reds.
    if !mastering_sabotage() {
        argv.extend(mastering_flags(settings));
    }
    argv
}

/// The render settings the `abras-profile/2` schema cannot carry but the
/// CLI's binaural `--xtc` path honors. The CLI builds the same `RenderCfg`
/// from these flags that the panel builds in-process, so this block is what
/// makes the delivered file the one the panel describes: without it every
/// stage here runs at the CLI's own defaults.
///
/// Only enabled stages are stated, because the CLI refuses knobs whose stage
/// is off (`--vbe-*`, `--retinex-*`) or whose limiter is off
/// (`--no-limit`).
fn mastering_flags(settings: &Settings) -> Vec<String> {
    fn pair<T: std::fmt::Display>(argv: &mut Vec<String>, flag: &str, value: T) {
        argv.push(flag.to_string());
        argv.push(value.to_string());
    }

    let mut argv = Vec::new();
    let up = &settings.upmix;
    if up.enable {
        argv.push("--upmix".to_string());
        pair(&mut argv, "--upmix-center", up.center_extract);
        pair(&mut argv, "--upmix-surround", up.surround_level);
        pair(&mut argv, "--upmix-rear", up.rear_level);
        if !up.lfe_extract {
            argv.push("--upmix-no-lfe".to_string());
        }
        pair(&mut argv, "--upmix-lfe-hz", up.lfe_cutoff_hz);
        pair(&mut argv, "--upmix-decorr", up.decorrelate);
        pair(&mut argv, "--upmix-mode", upmix_mode_token(up.mode));
        pair(&mut argv, "--upmix-layout", upmix_layout_token(up.layout));
        pair(&mut argv, "--upmix-top-hpf", up.top_hpf_hz);
        if let Some(lpf) = up.top_lpf_hz {
            pair(&mut argv, "--upmix-top-lpf", lpf);
        }
        pair(&mut argv, "--upmix-tilt", up.tilt_db_per_oct);
        pair(&mut argv, "--upmix-wide-pan", up.wide_pan);
        if !up.stn_assist {
            argv.push("--upmix-no-stn-assist".to_string());
        }
    }
    let vbass = &settings.enhance.vbass;
    if vbass.enable {
        argv.push("--vbass".to_string());
        pair(&mut argv, "--vbass-cutoff", vbass.cutoff_hz);
        pair(&mut argv, "--vbass-amount", vbass.amount);
        pair(&mut argv, "--vbass-gain", vbass.gain_db);
        pair(&mut argv, "--vbass-decay", vbass.harmonic_decay);
        pair(&mut argv, "--vbass-punch", vbass.transient_punch);
    }
    let detail = &settings.enhance.detail;
    if detail.enable {
        argv.push("--detail".to_string());
        pair(&mut argv, "--detail-intensity", detail.intensity);
        pair(&mut argv, "--detail-bias", detail.bias);
        pair(&mut argv, "--detail-transients", detail.transient_weight);
        pair(&mut argv, "--detail-tilt", detail.presence_tilt_db);
    }
    let unmask = &settings.unmask;
    if unmask.enable {
        argv.push("--unmask".to_string());
        pair(&mut argv, "--unmask-recover", unmask.recover);
        pair(&mut argv, "--unmask-tame", unmask.tame);
        pair(&mut argv, "--unmask-max-db", unmask.max_gain_db);
        pair(&mut argv, "--unmask-bias", unmask.bias);
        pair(&mut argv, "--unmask-brighten", unmask.brighten);
    }
    if settings.ir && !settings.ir_file.as_os_str().is_empty() {
        pair(&mut argv, "--ir", settings.ir_file.display());
        pair(&mut argv, "--ir-norm", settings.ir_norm);
        pair(&mut argv, "--ir-wet", settings.ir_wet);
        if settings.use_ir_dry {
            pair(&mut argv, "--ir-dry", settings.ir_dry);
        }
        if settings.ir_length > 0.0 {
            pair(&mut argv, "--ir-length", settings.ir_length);
        }
        if let Some(gtype) = settings.ir_gtype {
            pair(&mut argv, "--ir-gtype", gtype.ffmpeg_name());
        }
        pair(&mut argv, "--ir-minp", settings.ir_minp);
        pair(&mut argv, "--ir-maxp", settings.ir_maxp);
    }
    // The CLI refuses the limiter's shaping knobs beside `--no-limit`.
    if settings.limiter {
        pair(&mut argv, "--lookahead", settings.lookahead_ms);
        pair(&mut argv, "--attack", settings.attack_ms);
        pair(&mut argv, "--release", settings.release_ms);
        pair(&mut argv, "--link-transient", settings.link_transient_pct);
        pair(&mut argv, "--link-release", settings.link_release_pct);
        if let Some(ratio) = settings.limit_ratio {
            pair(&mut argv, "--limit-ratio", ratio.n());
        }
        pair(&mut argv, "--limit-style", settings.limit_style.label());
        pair(&mut argv, "--limit-clip-db", settings.limit_clip_db);
    }
    // The true-peak ratio is a meter setting and stays legal with the limiter
    // off; every XTC render reports its dBTP at this ratio.
    pair(&mut argv, "--true-peak", settings.tp_ratio.n());
    pair(&mut argv, "--precision", settings.precision);
    // The rate itself rides in the profile (`engine.sample_rate_hz`), which the
    // CLI applies to `--rate`; these are the resampler knobs it cannot state.
    if settings.resample {
        pair(
            &mut argv,
            "--resample-dither",
            settings.resample_dither.ffmpeg_name(),
        );
        if settings.use_resample_depth {
            pair(
                &mut argv,
                "--resample-depth",
                depth_name(settings.resample_depth),
            );
        }
        if settings.cheby {
            argv.push("--cheby".to_string());
        }
    }
    if settings.sha256 {
        argv.push("--sha256".to_string());
    }
    argv
}

/// SABOTAGE (env-gated, test-only): drop the mastering block from
/// `render_argv`, restoring the old argv that ran those stages at the CLI's
/// own defaults.
fn mastering_sabotage() -> bool {
    std::env::var_os("ABRAS_SABOTAGE_GUI_XTC_MASTERING").is_some()
}

/// The CLI's `--upmix-mode` vocabulary (`parse_upmix_mode`); the core
/// `label()` is the panel's word, not the flag's.
fn upmix_mode_token(mode: UpmixMode) -> &'static str {
    match mode {
        UpmixMode::Legacy => "legacy",
        UpmixMode::ExactItu => "exact-itu",
        UpmixMode::Immersive3d => "immersive-3d",
    }
}

/// The CLI's `--upmix-layout` vocabulary (`parse_upmix_layout`).
fn upmix_layout_token(layout: UpmixLayout) -> &'static str {
    match layout {
        UpmixLayout::Surround714 => "7.1.4",
        UpmixLayout::Surround916 => "9.1.6",
        UpmixLayout::Hoa7 => "hoa7",
    }
}

/// A Normal-session profile normalizes `plus_cfg.sofa` (and its radii and the
/// masked-MagLS flag) to neutral, because personalization has one home in
/// `head.*` — which a Normal profile does not carry. The render therefore
/// passes them explicitly, matching what the in-process Plus render would use.
fn plus_head_flags(settings: &Settings) -> Vec<String> {
    if settings.engine.uses_personalization() {
        return Vec::new();
    }
    let Some(sofa) = settings
        .plus
        .sofa
        .clone()
        .filter(|path| !path.as_os_str().is_empty())
    else {
        return Vec::new();
    };
    let mut argv = vec!["--sofa".to_string(), sofa.display().to_string()];
    if let Some(radius_m) = settings.plus.sofa_itd_radius_m {
        argv.push("--sofa-itd-radius-mm".to_string());
        argv.push(format!("{}", radius_m * 1000.0));
    }
    if let Some(radius_m) = settings.plus.sofa_source_radius_m {
        argv.push("--sofa-source-radius-mm".to_string());
        argv.push(format!("{}", radius_m * 1000.0));
    }
    // `--xtc-stereo` refuses the flag by name; `problems()` blocks that pair,
    // so this only fires on the binaural path where the mask is honored.
    if settings.plus.masked_magls && settings.xtc.mode == XtcMode::Binaural {
        argv.push("--masked-magls".to_string());
    }
    argv
}

fn depth_name(depth: BitDepth) -> &'static str {
    match depth {
        BitDepth::S16 => "s16",
        BitDepth::S24 => "s24",
        BitDepth::S32 => "s32",
        BitDepth::F32 => "f32",
        BitDepth::F64 => "f64",
    }
}

/// Quote argv as a POSIX shell would read it, for the panel's log.
fn shell_join(argv: &[String]) -> String {
    argv.iter()
        .map(|word| {
            if !word.is_empty()
                && word
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./:=@%+,<>".contains(c))
            {
                word.clone()
            } else {
                format!("'{}'", word.replace('\'', "'\\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The command the first queued file would run, with placeholders where the
/// job generates names. `None` when nothing is queued.
#[must_use]
pub fn preview_argv(settings: &Settings, program: &Path) -> Option<Vec<String>> {
    let src = settings.inputs.first()?.clone();
    let dst = settings.out_dir.join("<output>");
    let item = batch::Item::new(src, dst);
    Some(render_argv(
        settings,
        &item,
        program,
        Path::new("<profile.json>"),
    ))
}

/// What the panel asks the app to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XtcAction {
    /// Start the queue through the XTC path (`App::start_run`).
    Start,
    /// Kill the child and stop the job.
    Cancel,
}

/// The live `set_xtc` document for a session's XTC settings. The single
/// settings-to-document mapping: the bass checkbox off sends `0`, exactly like
/// the CLI's `--xtc-bass-hz 0`, and the panel and the Easy wizard both build
/// their document through here.
pub(crate) fn live_spec(xtc: &XtcSettings) -> LiveXtcSpec {
    LiveXtcSpec {
        span_deg: xtc.span_deg,
        dist_m: xtc.dist_m,
        reg_beta: xtc.reg_beta,
        bass_hz: xtc.bass_hz_flag(),
    }
}

/// Everything the panel needs about the app it is drawn in: the running (or
/// last) job, the queue gates, whether the `abras` binary was found, and the
/// control client the window follows. Grouped so the panel's own signature
/// stays small and the live client travels with the queue state it belongs to.
pub struct XtcPanelContext<'a> {
    /// The live (or last) render job.
    pub job: Option<&'a XtcRenderJob>,
    /// Files waiting in the queue; gates Start with `program_ready`.
    pub queue_len: usize,
    /// True while the app's render queue is running.
    pub queue_running: bool,
    /// True when the `abras` binary was found.
    pub program_ready: bool,
    /// The control client the window follows: `Some` in the app, `None` in
    /// headless callers; the live section is drawn only when it is present.
    pub ipc: Option<&'a ipc::Client>,
}

/// Draw the tab. The context carries the job, the queue gates and the control
/// client; `settings` and `state` are the panel's own editable inputs.
pub fn panel(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    state: &mut XtcPanelState,
    ctx: &XtcPanelContext<'_>,
) -> Option<XtcAction> {
    let mut action = None;
    ui.heading("XTC — crosstalk cancellation for two speakers");
    ui.label(
        egui::RichText::new(
            "A transaural canceller computes the anti-signal that makes each speaker's sound \
             cancel at the opposite ear, so a binaural or plain stereo mix images over two \
             desk speakers instead of collapsing into the nearest one. The stage costs one \
             modeling delay and needs the geometry below to be truthful.",
        )
        .weak(),
    );
    ui.add_space(4.0);

    if let Some(client) = ctx.ipc {
        ui.separator();
        ui.label(egui::RichText::new("Live daemon").strong());
        let connected = client.is_connected();
        let armed = settings.xtc.is_active();
        ui.label(
            egui::RichText::new(if !connected {
                "No live daemon on this socket: nothing can be staged until the control \
                 connection is up."
            } else if !armed {
                "This session renders with the canceller off; the daemon can only apply a \
                 document when it was armed at startup (`--xtc` or a bundle whose \
                 `engine.xtc.mode` is `binaural`)."
            } else {
                "Stages the four knobs below on the running daemon for its next render block. \
                 The mode and the sample rate stay startup choices; a refused change names its \
                 typed code here."
            })
            .weak(),
        );
        ui.add_enabled_ui(connected && armed, |ui| {
            if ui
                .button("Apply canceller to live daemon")
                .on_hover_text(
                    "Sends one `set_xtc` document (half-span, distance, regularization, bass \
                     crossover). The daemon refuses a change that would move its modeling delay, \
                     or one that disagrees with a typed `--xtc-*` flag.",
                )
                .clicked()
            {
                state.live_note = Some(ipc::stage_live_xtc(client, &live_spec(&settings.xtc)));
            }
        });
        if let Some(note) = &state.live_note {
            ui.label(note);
        }
        if let Some(line) = client.xtc_refusal_line() {
            ui.colored_label(ui.visuals().error_fg_color, line);
        }
        ui.add_space(4.0);
    }

    let running = ctx.queue_running || ctx.job.map(|job| job.is_running()).unwrap_or(false);
    ui.add_enabled_ui(!running, |ui| {
        ui.horizontal_wrapped(|ui| {
            for mode in XtcMode::ALL {
                ui.radio_value(&mut settings.xtc.mode, mode, mode.label());
            }
        });
        match settings.xtc.mode {
            XtcMode::Off => {
                ui.label(
                    egui::RichText::new(
                        "Off: the queue renders in-process with no canceller, exactly as the \
                         Start button does from every other tab.",
                    )
                    .weak(),
                );
            }
            XtcMode::Binaural => {
                ui.label(
                    egui::RichText::new(
                        "The full render (engine, head, room — everything the profile carries) \
                         is the canceller's input; two speakers reproduce that binaural image.",
                    )
                    .weak(),
                );
            }
            XtcMode::Stereo => {
                ui.label(
                    egui::RichText::new(
                        "Plain 2.0 in, 2x2 canceller out: no renderer, no room, no upmix. Each \
                         input must be two-channel.",
                    )
                    .weak(),
                );
            }
        }

        ui.separator();
        ui.label(egui::RichText::new("Speaker geometry").strong());
        egui::Grid::new("xtc_geometry")
            .num_columns(2)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.label("Half-span");
                ui.add(
                    egui::Slider::new(&mut settings.xtc.span_deg, 1.0..=60.0)
                        .suffix("°")
                        .fixed_decimals(1),
                )
                .on_hover_text(
                    "Speakers sit at ±span around straight ahead: 20° is a 40° total stage. \
                     Narrower spans keep the clean-separation band higher.",
                );
                ui.end_row();
                ui.label("Distance");
                ui.add(
                    egui::Slider::new(&mut settings.xtc.dist_m, 0.2..=4.0)
                        .suffix(" m")
                        .fixed_decimals(2),
                )
                .on_hover_text(
                    "Head centre to each speaker, metres. It sets the propagation delays.",
                );
                ui.end_row();
                ui.label("Regularization");
                ui.add(egui::Slider::new(&mut settings.xtc.reg_beta, 0.0..=0.5).fixed_decimals(3))
                    .on_hover_text(
                        "Tikhonov β relative to the largest singular value (CLI default 0.02). \
                     Larger trades separation for robustness at off-centre poses.",
                    );
                ui.end_row();
            });

        ui.separator();
        ui.label(egui::RichText::new("Low end").strong());
        ui.checkbox(
            &mut settings.xtc.bass_bypass,
            "LR4 bass bypass (leave the bass uncancelled)",
        )
        .on_hover_text(
            "A 4th-order Linkwitz-Riley crossover keeps the canceller out of the bass, where \
             small position errors would otherwise wreck it. Unchecked sends `--xtc-bass-hz 0`.",
        );
        ui.add_enabled(
            settings.xtc.bass_bypass,
            egui::Slider::new(&mut settings.xtc.bass_hz, 20.0..=300.0)
                .suffix(" Hz")
                .text("crossover"),
        );
        ui.checkbox(&mut settings.xtc.osd, "OSD σ_min limiting (design preview)")
            .on_hover_text(
                "Optimal spectral division: the inverse of a singular value below the floor is \
             ramped instead of exploding (Takeuchi & Nelson). The shipped `abras --xtc` stage \
             always runs it at the core floor 0.03 — there is no CLI flag to change it — so this \
             switch governs the design preview below, which is computed by the same core \
             processor.",
            );

        ui.separator();
        ui.label(egui::RichText::new("Head-related filters").strong());
        ui.horizontal_wrapped(|ui| {
            for source in XtcHrirSource::ALL {
                ui.radio_value(&mut settings.xtc.hrir, source, source.label());
            }
        });
        let measured = settings.xtc.measured_sofa(settings);
        if settings.xtc.hrir == XtcHrirSource::Measured {
            match &measured {
                Some(path) => {
                    ui.label(
                        egui::RichText::new(format!(
                            "Nearest measured HRIRs from {}",
                            path.display()
                        ))
                        .weak(),
                    );
                }
                None => {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        "No measured SOFA is selected — pick one on the Head page, or use the \
                         sphere model.",
                    );
                }
            }
        } else {
            ui.label(
                egui::RichText::new(
                    "Closed-form rigid-sphere model: no data file, the CLI's default. A measured \
                     set carries the listener's own pinna cues.",
                )
                .weak(),
            );
        }
    });

    ui.separator();
    ui.label(egui::RichText::new("Latency").strong());
    let cfg = settings.xtc.config(settings.rate);
    egui::Grid::new("xtc_latency")
        .num_columns(2)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            ui.label("Modeling delay");
            ui.label(format!(
                "{} samples · {:.2} ms at {} Hz",
                settings.xtc.latency_samples(settings.rate),
                settings.xtc.latency_ms(settings.rate),
                settings.rate
            ));
            ui.end_row();
            ui.label("Working band");
            ui.label(format!(
                "OSD floor {:.2} · bass bypass {}",
                settings.xtc.sigma_floor(),
                if settings.xtc.bass_bypass {
                    format!("{:.0} Hz", settings.xtc.bass_hz)
                } else {
                    "off (full band)".to_string()
                }
            ));
            ui.end_row();
        });

    let problems = settings.xtc.problems(settings);
    if !problems.is_empty() {
        ui.add_space(4.0);
        for problem in &problems {
            ui.colored_label(ui.visuals().error_fg_color, problem);
        }
    }

    ui.separator();
    ui.label(egui::RichText::new("Design preview").strong());
    ui.label(
        egui::RichText::new(
            "Computed by the core `XtcProcessor` at the geometry above — the same design the \
             CLI's stage builds.",
        )
        .weak(),
    );
    let report = state.report_for(cfg);
    match report {
        Ok(report) => {
            egui::Grid::new("xtc_report")
                .num_columns(2)
                .spacing([12.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Predicted separation");
                    ui.label(format!(
                        "{:.1} dB over {:.0}–{:.0} Hz",
                        report.predicted_separation_db,
                        report.working_band_hz[0],
                        report.working_band_hz[1]
                    ));
                    ui.end_row();
                    ui.label("Predicted flatness");
                    ui.label(format!("±{:.2} dB", report.predicted_flatness_db));
                    ui.end_row();
                    ui.label("First OSD ring");
                    ui.label(format!("{:.0} Hz", report.first_ring_hz));
                    ui.end_row();
                    ui.label("Max filter gain");
                    ui.label(format!("{:.1} dB", report.max_filter_gain_db));
                    ui.end_row();
                });
        }
        Err(error) => {
            ui.colored_label(
                ui.visuals().error_fg_color,
                format!("the design refuses this geometry: {error}"),
            );
        }
    }

    ui.separator();
    ui.label(egui::RichText::new("Render").strong());
    let program = crate::easy_ui::ToolPaths::resolve().render;
    if settings.xtc.is_active() {
        if let Some(argv) = preview_argv(settings, &program) {
            ui.label(
                egui::RichText::new(
                    "The XTC stage runs the `abras` CLI (one child per file) with the session \
                     profile and these flags. The exact command for the first file:",
                )
                .weak(),
            );
            ui.horizontal(|ui| {
                if ui.button("Copy command").clicked() {
                    ui.ctx().copy_text(shell_join(&argv));
                }
            });
            egui::ScrollArea::horizontal()
                .max_height(54.0)
                .show(ui, |ui| {
                    ui.monospace(shell_join(&argv));
                });
        } else {
            ui.label(egui::RichText::new("Queue a file to see the command line.").weak());
        }
        if !ctx.program_ready {
            ui.colored_label(
                ui.visuals().error_fg_color,
                format!(
                    "The `abras` binary was not found ({}); set ABRAS_BIN to its path.",
                    program.display()
                ),
            );
        }
    } else {
        ui.label(
            egui::RichText::new(
                "Off: Start runs the in-process render from any tab. Choose a mode above to \
                 route the queue through the XTC stage.",
            )
            .weak(),
        );
    }

    ui.horizontal(|ui| {
        let start_ready = settings.xtc.is_active()
            && !running
            && ctx.queue_len > 0
            && ctx.program_ready
            && problems.is_empty();
        if ui
            .add_enabled(start_ready, egui::Button::new("Render queue with XTC"))
            .clicked()
        {
            action = Some(XtcAction::Start);
        }
        if running {
            if ui.button("Cancel").clicked() {
                action = Some(XtcAction::Cancel);
            }
            ui.spinner();
        }
    });

    if let Some(job) = ctx.job {
        let snapshot = job.snapshot();
        if snapshot.total > 0 {
            ui.separator();
            let fraction = if snapshot.total == 0 {
                0.0
            } else {
                (snapshot.done + snapshot.failed) as f32 / snapshot.total as f32
            };
            ui.add(
                egui::ProgressBar::new(fraction)
                    .show_percentage()
                    .text(format!(
                        "{}/{} files · {} failed",
                        snapshot.done + snapshot.failed,
                        snapshot.total,
                        snapshot.failed
                    )),
            );
            if let Some(current) = &snapshot.current {
                ui.label(format!("rendering {}", current.display()));
            }
            if !snapshot.argv.is_empty() {
                egui::ScrollArea::horizontal()
                    .id_salt("xtc_live_argv")
                    .max_height(54.0)
                    .show(ui, |ui| {
                        ui.monospace(shell_join(&snapshot.argv));
                    });
            }
            if !snapshot.lines.is_empty() {
                egui::ScrollArea::vertical()
                    .id_salt("xtc_log")
                    .max_height(150.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &snapshot.lines {
                            ui.monospace(line);
                        }
                    });
            }
            if snapshot.finished {
                if snapshot.cancelled {
                    ui.label("cancelled.");
                } else if snapshot.failed == 0 {
                    ui.colored_label(
                        egui::Color32::from_rgb(102, 204, 102),
                        format!("done — {} file(s).", snapshot.done),
                    );
                } else {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        format!(
                            "{} file(s) failed — the first failure is in the log above.",
                            snapshot.failed
                        ),
                    );
                }
            }
        }
    }

    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Settings;

    fn stereo() -> Settings {
        let mut settings = Settings::default();
        settings.xtc.mode = XtcMode::Stereo;
        settings
    }

    #[test]
    fn default_settings_match_the_core_canceller() {
        let xtc = crate::settings::XtcSettings::default();
        let cfg = xtc.config(48_000);
        assert_eq!(cfg.span_deg, 20.0);
        assert_eq!(cfg.dist_m, 0.9);
        assert_eq!(cfg.reg_beta, 0.02);
        assert_eq!(cfg.bass_hz, 120.0);
        assert_eq!(cfg.sigma_floor, 0.03);
        assert!(!cfg.enabled, "the panel starts with the canceller off");
        // The latency is the core's own answer, not a second implementation.
        let expected =
            XtcConfig::default().effective_modeling_delay_samples(abras_core::tracking::Pose::ZERO);
        assert_eq!(xtc.latency_samples(48_000), expected);
        assert!(expected > 0);
        let ms = xtc.latency_ms(48_000);
        assert!((ms - expected as f64 * 1000.0 / 48_000.0).abs() < 1e-12);
    }

    #[test]
    fn the_knobs_and_the_sabotage_switch_reach_the_argv() {
        let mut settings = stereo();
        settings.xtc.span_deg = 17.5;
        settings.xtc.dist_m = 1.1;
        settings.xtc.reg_beta = 0.035;
        settings.xtc.bass_bypass = false;
        let mut item = batch::Item::new(PathBuf::from("/in/a.wav"), PathBuf::from("/out/a.wav"));
        item.note = None;
        let argv = render_argv(
            &settings,
            &item,
            Path::new("/usr/bin/abras"),
            Path::new("/tmp/p.json"),
        );
        // SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_XTC_GUI` drops the
        // mode flag in `XtcSettings::cli_flags`, so this assertion goes red.
        for expected in [
            "--xtc-stereo",
            "--xtc-span-deg",
            "17.5",
            "--xtc-dist-m",
            "1.1",
            "--xtc-reg-beta",
            "0.035",
            "--xtc-bass-hz",
            "0",
            "--profile-load",
        ] {
            assert!(
                argv.iter().any(|word| word == expected),
                "argv is missing {expected}: {argv:?}"
            );
        }
        assert_eq!(argv[0], "/usr/bin/abras");
        assert_eq!(argv[1], "/in/a.wav");
        let out = argv.iter().position(|word| word == "-o").unwrap();
        assert_eq!(argv[out + 1], "/out");
        assert!(
            argv.windows(2)
                .any(|pair| pair[0] == "-f" && pair[1] == "flac")
        );
        assert!(
            argv.windows(2)
                .any(|pair| pair[0] == "--depth" && pair[1] == "s24")
        );
    }

    #[test]
    fn a_normal_session_passes_its_plus_sofa_because_the_profile_drops_it() {
        let mut settings = stereo();
        settings.plus.sofa = Some(PathBuf::from("/heads/me.sofa"));
        settings.plus.sofa_itd_radius_m = Some(0.088);
        settings.plus.masked_magls = true;
        let item = batch::Item::new(PathBuf::from("/in/a.wav"), PathBuf::from("/out/a.wav"));
        let argv = render_argv(
            &settings,
            &item,
            Path::new("abras"),
            Path::new("/tmp/p.json"),
        );
        assert!(
            argv.windows(2)
                .any(|pair| pair[0] == "--sofa" && pair[1] == "/heads/me.sofa")
        );
        assert!(
            argv.windows(2)
                .any(|pair| pair[0] == "--sofa-itd-radius-mm" && pair[1] == "88")
        );
        // `--xtc-stereo` refuses the masked-MagLS flag; it is not sent here.
        assert!(!argv.iter().any(|word| word == "--masked-magls"));
    }

    /// Every mastering/spatial setting the panel shows reaches the CLI render.
    /// The `abras-profile/2` schema carries only the engine block, so these
    /// stages would otherwise run at the CLI's own defaults and the delivered
    /// file would not be the one the panel describes. The limiter's shaping
    /// knobs ride only with the limiter: the CLI refuses them beside
    /// `--no-limit`, so a disabled limiter sends none.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_MASTERING=1` drops the whole block
    /// from `render_argv`, so the presence assertions red.
    #[test]
    fn xtc_argv_forwards_the_mastering_settings_the_panel_shows() {
        use abras_core::tp::Ratio;

        let mut settings = Settings::default();
        settings.xtc.mode = XtcMode::Binaural;
        settings.tp_ratio = Ratio::X16;
        settings.attack_ms = 5.0;
        settings.ir = true;
        settings.ir_file = PathBuf::from("/ir/phone.wav");
        settings.upmix.enable = true;
        settings.enhance.vbass.enable = true;
        settings.enhance.detail.enable = true;
        settings.unmask.enable = true;
        settings.sha256 = true;
        let item = batch::Item::new(PathBuf::from("/in/a.wav"), PathBuf::from("/out/a.wav"));
        let argv = render_argv(
            &settings,
            &item,
            Path::new("abras"),
            Path::new("/tmp/p.json"),
        );
        for expected in [
            "--upmix",
            "--vbass",
            "--detail",
            "--unmask",
            "--ir",
            "--sha256",
            "--limit-style",
            "--attack",
            "--true-peak",
        ] {
            assert!(
                argv.iter().any(|word| word == expected),
                "argv is missing {expected}: {argv:?}"
            );
        }
        for (flag, value) in [
            ("--true-peak", "16"),
            ("--attack", "5"),
            ("--ir", "/ir/phone.wav"),
            ("--limit-style", "transparent"),
            ("--upmix-center", "0.8"),
            ("--unmask-recover", "0.35"),
            ("--vbass-cutoff", "100"),
            ("--detail-intensity", "0.35"),
        ] {
            assert!(
                argv.windows(2)
                    .any(|pair| pair[0] == flag && pair[1] == value),
                "argv is missing `{flag} {value}`: {argv:?}"
            );
        }

        // A disabled limiter is `--no-limit`, and the CLI refuses its shaping
        // knobs beside it; the forwarder must not send them.
        settings.limiter = false;
        let argv = render_argv(
            &settings,
            &item,
            Path::new("abras"),
            Path::new("/tmp/p.json"),
        );
        assert!(argv.iter().any(|word| word == "--no-limit"));
        for refused in ["--attack", "--release", "--lookahead", "--limit-style"] {
            assert!(
                !argv.iter().any(|word| word == refused),
                "{refused} rides with --no-limit, which the CLI refuses: {argv:?}"
            );
        }
    }

    /// The plain-stereo refusal names the one mode that does apply the
    /// upmixer, and the binaural mode does not refuse it: `render_argv`
    /// forwards `--upmix` there, so the message and the argv agree.
    #[test]
    fn the_upmix_refusal_names_the_path_that_forwards_it() {
        let mut settings = Settings::default();
        settings.upmix.enable = true;
        settings.xtc.mode = XtcMode::Stereo;
        let problems = settings.xtc.problems(&settings);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("available only on the binaural --xtc path")),
            "the plain-stereo refusal must name the binaural path: {problems:?}"
        );
        settings.xtc.mode = XtcMode::Binaural;
        let problems = settings.xtc.problems(&settings);
        assert!(
            !problems.iter().any(|p| p.contains("upmix")),
            "the binaural path forwards --upmix, so it must not refuse it: {problems:?}"
        );
    }

    /// Applying the panel stages the four knobs on the daemon the window is
    /// following: one `set_xtc` document with the settings' values, and the
    /// bass checkbox off sending `0` exactly like `--xtc-bass-hz 0`.
    ///
    /// SABOTAGE: `ABRAS_SABOTAGE_GUI_XTC_FIELDS=1` drops `bass_hz`, so the
    /// server's key assertion fails and this test goes red.
    #[cfg(unix)]
    #[test]
    fn applying_the_panel_stages_the_four_knobs_on_the_live_daemon() {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::net::UnixListener;

        let socket = std::env::temp_dir().join(format!(
            "abras-xtc-live-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let listener = UnixListener::bind(&socket).expect("bind the fake daemon");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut line = String::new();
            reader.read_line(&mut line).expect("read the request");
            let request: serde_json::Value =
                serde_json::from_str(line.trim_end()).expect("json request");
            assert_eq!(request["cmd"], "set_xtc");
            assert_eq!(request["span_deg"], 17.5);
            assert_eq!(request["dist_m"], 1.1);
            assert_eq!(request["reg_beta"], 0.035);
            assert_eq!(request["bass_hz"], 0.0);
            stream
                .write_all(b"{\"v\":1,\"id\":1,\"ok\":true}\n")
                .expect("reply");
        });

        let client = ipc::Client::connect(&socket);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !client.is_connected() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            client.is_connected(),
            "client did not connect: {:?}",
            client.error()
        );

        let mut settings = stereo();
        settings.xtc.span_deg = 17.5;
        settings.xtc.dist_m = 1.1;
        settings.xtc.reg_beta = 0.035;
        settings.xtc.bass_bypass = false;
        let note = ipc::stage_live_xtc(&client, &live_spec(&settings.xtc));
        assert!(note.starts_with("staged ±17.5°"), "{note}");
        server.join().expect("server");
        let _ = std::fs::remove_file(&socket);
    }

    /// The bass checkbox off is the CLI's `--xtc-bass-hz 0`, not a silent
    /// default; the other three knobs pass through unchanged.
    #[test]
    fn a_live_spec_turns_the_bass_checkbox_off_into_zero() {
        let mut xtc = XtcSettings {
            span_deg: 25.0,
            dist_m: 1.1,
            reg_beta: 0.05,
            bass_bypass: true,
            bass_hz: 150.0,
            ..XtcSettings::default()
        };
        assert_eq!(
            live_spec(&xtc),
            LiveXtcSpec {
                span_deg: 25.0,
                dist_m: 1.1,
                reg_beta: 0.05,
                bass_hz: 150.0,
            }
        );
        xtc.bass_bypass = false;
        assert_eq!(live_spec(&xtc).bass_hz, 0.0);
    }

    /// Headless render of the whole panel with a disconnected client: the live
    /// section must draw its "no live daemon" state without a socket, an audio
    /// device or a child process.
    #[cfg(unix)]
    #[test]
    fn the_panel_renders_headless_with_a_disconnected_live_client() {
        let mut settings = stereo();
        let mut state = XtcPanelState::default();
        let client = ipc::Client::connect(Path::new("/nonexistent/abras-xtc-headless.sock"));
        egui::__run_test_ctx(|ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let action = panel(
                    ui,
                    &mut settings,
                    &mut state,
                    &XtcPanelContext {
                        job: None,
                        queue_len: 0,
                        queue_running: false,
                        program_ready: false,
                        ipc: Some(&client),
                    },
                );
                assert_eq!(action, None, "an idle panel asks for no action");
            });
        });
    }

    #[test]
    fn the_panel_state_reuses_one_design_until_the_config_changes() {
        let mut state = XtcPanelState::default();
        let cfg = crate::settings::XtcSettings::default().config(48_000);
        assert!(state.report_for(cfg).is_ok());
        let first = state.report_for(cfg).as_ref().expect("design").span_deg;
        assert_eq!(state.designs, 1, "the first report builds one design");
        assert_eq!(
            state.report_for(cfg).as_ref().expect("design").span_deg,
            first
        );
        assert_eq!(state.designs, 1, "an unchanged config must not redesign");
        let mut other = cfg;
        other.span_deg = 30.0;
        assert_eq!(
            state.report_for(other).as_ref().expect("design").span_deg,
            30.0
        );
        assert_eq!(state.designs, 2, "a changed config must redesign");
    }
}
