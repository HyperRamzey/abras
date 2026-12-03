//! LUFS-matched A/B on the render path.
//!
//! This build never opens an audio device (`Cargo.toml`: no `monitor` feature),
//! so an A/B switch cannot crossfade two live streams. What it can do — and what
//! this module does — is render both sides of the comparison and measure them:
//!
//! 1. **A**: the current settings, exactly as the queue would render them.
//! 2. **B**: [`Settings::ab_bypass_cfg`](crate::settings::Settings::ab_bypass_cfg),
//!    the same render with the mastering chain switched out.
//! 3. **B matched**: B rendered again with the *measured* gain
//!    `A.integrated_lufs - B.integrated_lufs`, so the two sides sit at the same
//!    BS.1770 integrated loudness. The residual is then measured, not assumed:
//!    `matched.integrated_lufs - A.integrated_lufs`, which comes back near zero
//!    only if the match actually held.
//!
//! The gain is a measurement from `abras-core`'s ITU-R BS.1770-5 meter, never a
//! fixed offset, and it is `None` when either side has no integrated loudness
//! (silence, or shorter than the 400 ms gating window) — the window says so
//! instead of inventing a number.
//!
//! The copies are WAV/F32 with no dither so the comparison is not coloured by
//! the delivery encoder. They are written to a per-run scratch directory.

use std::path::{Path, PathBuf};

use crate::ipc::{AbSide, DaemonState};
use abras_core::pcm::{BitDepth, Dither};
use abras_core::pipeline::{self, RenderOpts, Report};
use abras_core::probe::{Caps, Tools};
use abras_core::stages::{OutFormat, RenderCfg};

/// Live A/B when the `abras-pipewire` daemon answers, offline renders when it
/// does not. [`LiveAb`] can only be built from a real telemetry snapshot.
pub const LIVE_DAEMON_ABSENT: &str = "live daemon not connected — start `abras-pipewire --connect` to audition \
     while the system plays; the offline render below is a measurement, not a live number";

/// The daemon's live A/B state, copied from one telemetry snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveAb {
    pub ab_side: AbSide,
    pub match_gain_db: f64,
    pub peak_l: f64,
    pub peak_r: f64,
    pub integrated_lufs: Option<f64>,
    pub blocks: u64,
    pub input_frames: u64,
    pub output_frames: u64,
    pub overrun_frames: u64,
    pub underrun_frames: u64,
    pub nupola_active: bool,
    pub latency_samples: usize,
    pub sample_rate: u32,
    pub renderer: String,
    pub profile: String,
}

impl LiveAb {
    /// Copy the daemon's numbers verbatim; `integrated_lufs` stays `None`
    /// until the daemon measured one.
    pub fn from_state(state: &DaemonState) -> Self {
        Self {
            ab_side: state.ab_side,
            match_gain_db: state.match_gain_db,
            peak_l: state.peak_l,
            peak_r: state.peak_r,
            integrated_lufs: state.integrated_lufs,
            blocks: state.blocks,
            input_frames: state.input_frames,
            output_frames: state.output_frames,
            overrun_frames: state.overrun_frames,
            underrun_frames: state.underrun_frames,
            nupola_active: state.nupola_active,
            latency_samples: state.latency_samples,
            sample_rate: state.sample_rate,
            renderer: state.renderer.clone(),
            profile: state.profile.clone(),
        }
    }

    /// `None` when no daemon snapshot exists. There is no zero-filled
    /// placeholder: absence and a silent programme are different states.
    pub fn find(state: Option<&DaemonState>) -> Option<Self> {
        state.map(Self::from_state)
    }
}

/// Linear peak as dBFS. Silence has no finite dBFS value, so it returns
/// `None` rather than `-inf` or a fabricated floor.
pub fn peak_dbfs(linear: f64) -> Option<f64> {
    (linear.is_finite() && linear > 0.0).then(|| 20.0 * linear.log10())
}

/// One rendered side.
#[derive(Clone, Debug, PartialEq)]
pub struct Side {
    pub path: PathBuf,
    /// Integrated loudness from the render's own BS.1770 meter, when defined.
    pub lufs: Option<f64>,
    pub true_peak_dbtp: f64,
}

/// The outcome of one A/B render.
#[derive(Clone, Debug, PartialEq)]
pub struct AbReport {
    pub source: PathBuf,
    pub processed: Side,
    pub bypass: Side,
    /// The bypass side re-rendered at the measured match gain, when it could be
    /// measured at all.
    pub matched: Option<Side>,
    pub match_gain_db: Option<f64>,
    /// `matched.integrated_lufs - processed.integrated_lufs`.
    pub residual_db: Option<f64>,
}

pub const NO_PLAYBACK_NOTE: &str = "This build has no audio device of its own. With `abras-pipewire --connect` \
     running, the side buttons, automatic level match, and trim below control the live sink over IPC: B is \
     the dry downmix delayed to the renderer's timeline, not a second binaural render. Without it, A/B \
     renders both sides to WAV and measures them, so the switch chooses which file to listen to in your own \
     player. The offline loudness match is measured with the core ITU-R BS.1770 meter, not a fixed offset.";

pub const MATCH_UNAVAILABLE: &str = "not available — one side has no integrated loudness (silence, or shorter than the 400 ms gate)";

/// The gain that brings `bypass_lufs` to `processed_lufs`.
///
/// `None` unless both sides were measured and finite: an undefined loudness is
/// not a zero.
pub fn match_gain_db(processed_lufs: Option<f64>, bypass_lufs: Option<f64>) -> Option<f64> {
    match (processed_lufs, bypass_lufs) {
        (Some(p), Some(b)) if p.is_finite() && b.is_finite() => Some(p - b),
        _ => None,
    }
}

/// `matched_lufs - processed_lufs`: how far the matched copy landed from A.
///
/// `None` unless both sides were measured and finite, for the same reason the
/// gain is: a residual computed against an undefined loudness is a fiction.
pub fn residual_db(processed_lufs: Option<f64>, matched_lufs: Option<f64>) -> Option<f64> {
    match (processed_lufs, matched_lufs) {
        (Some(p), Some(m)) if p.is_finite() && m.is_finite() => Some(m - p),
        _ => None,
    }
}

/// True when the matched copy's true peak exceeds 0 dBTP.
///
/// The matched side is written as F32, which cannot clip in the file, but a
/// sample peak above full scale clips once it reaches an OS mixer or any
/// fixed-point stage. The A/B window shows a warning badge for that case; the
/// threshold is strict, so exactly 0 dBTP is not a warning.
#[must_use]
pub fn true_peak_warning(matched: Option<&Side>) -> bool {
    matched.is_some_and(|side| side.true_peak_dbtp > 0.0)
}

/// Test-only: keep the configured output-side second resample in the analysis
/// copies, so the clearing assertion reds.
/// `ABRAS_SABOTAGE_AB_KEEP_RESAMPLE=1`.
fn keep_resample_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_AB_KEEP_RESAMPLE")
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

/// The analysis copy: same render, WAV/F32, no dither, overwritable.
///
/// The delivery container is replaced, not the render — renderer, geometry,
/// input rate conversion (`cfg.resample`), IR and channel order stay as
/// configured, or the two sides would not be comparable. The output-side
/// second resample belongs to the delivery encoder, so the copy is written at
/// the render's own rate.
pub fn analysis_cfg(mut cfg: RenderCfg) -> RenderCfg {
    cfg.out.format = OutFormat::Wav;
    cfg.out.depth = BitDepth::F32;
    cfg.out.dither = Dither::None;
    if !keep_resample_sabotage() {
        cfg.out.resample = None;
    }
    cfg.out.copy_metadata = false;
    cfg.out.overwrite = true;
    cfg
}

fn side(report: Report) -> Side {
    Side {
        path: report.output,
        lufs: report.loudness.and_then(|l| l.integrated_lufs),
        true_peak_dbtp: report.true_peak_dbtp,
    }
}

fn render(
    role: &str,
    src: &Path,
    dst: &Path,
    cfg: &RenderCfg,
    tools: &Tools,
    caps: &Caps,
) -> Result<Side, String> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("{role}: cannot create {}: {e}", parent.display()))?;
    }
    let report = pipeline::render_file(src, dst, cfg, &RenderOpts::new(tools, caps))
        .map_err(|e| format!("{role}: {e}"))?;
    Ok(side(report))
}

/// Render A, B, and B matched. Blocking: callers run this off the UI thread.
pub fn run(
    src: &Path,
    processed_cfg: &RenderCfg,
    bypass_cfg: &RenderCfg,
    tools: &Tools,
    caps: &Caps,
    work_dir: &Path,
) -> Result<AbReport, String> {
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "input".to_string());

    let a_cfg = analysis_cfg(processed_cfg.clone());
    let b_cfg = analysis_cfg(bypass_cfg.clone());

    let processed = render(
        "A (processed)",
        src,
        &work_dir.join(format!("{stem}-A-processed.wav")),
        &a_cfg,
        tools,
        caps,
    )?;
    let bypass = render(
        "B (bypass)",
        src,
        &work_dir.join(format!("{stem}-B-bypass.wav")),
        &b_cfg,
        tools,
        caps,
    )?;

    let gain = match_gain_db(processed.lufs, bypass.lufs);
    let (matched, residual_db) = match gain {
        None => (None, None),
        Some(g) => {
            let mut m_cfg = b_cfg.clone();
            m_cfg.output_gain_db = bypass_cfg.output_gain_db + g;
            let m = render(
                "B (matched)",
                src,
                &work_dir.join(format!("{stem}-B-matched.wav")),
                &m_cfg,
                tools,
                caps,
            )?;
            let residual = residual_db(processed.lufs, m.lufs);
            (Some(m), residual)
        }
    };

    Ok(AbReport {
        source: src.to_path_buf(),
        processed,
        bypass,
        matched,
        match_gain_db: gain,
        residual_db,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::loudness::LoudnessMeter;
    use abras_core::plus::RendererMode;

    fn sine(amp: f64, secs: f64, rate: u32) -> Vec<f64> {
        let n = (f64::from(rate) * secs) as usize;
        (0..n)
            .map(|i| amp * (2.0 * std::f64::consts::PI * 997.0 * i as f64 / f64::from(rate)).sin())
            .collect()
    }

    fn integrated(x: &[f64], rate: u32) -> f64 {
        let mut m = LoudnessMeter::new(rate);
        m.push(x, x);
        m.summarize(f64::NEG_INFINITY)
            .integrated_lufs
            .expect("2 s of a 997 Hz sine has an integrated loudness")
    }

    #[test]
    fn the_match_gain_is_the_measured_bs1770_difference() {
        let rate = 48_000;
        let loud = sine(0.2, 2.0, rate);
        let quiet = sine(0.1, 2.0, rate); // exactly -6.0206 dB against `loud`
        let l_loud = integrated(&loud, rate);
        let l_quiet = integrated(&quiet, rate);

        let g = match_gain_db(Some(l_loud), Some(l_quiet)).expect("both sides measured");
        // The meter is the authority, so the expected value comes from the same
        // amplitude ratio, not from a constant baked into the GUI.
        let expected = 20.0 * (0.2f64 / 0.1).log10();
        assert!(
            (g - expected).abs() < 0.05,
            "measured match {g:.4} dB vs amplitude ratio {expected:.4} dB"
        );

        // Apply the measured gain to the quiet side and prove the residual closes.
        let k = 10f64.powf(g / 20.0);
        let matched: Vec<f64> = quiet.iter().map(|x| x * k).collect();
        let residual = integrated(&matched, rate) - l_loud;
        assert!(
            residual.abs() < 0.02,
            "residual {residual:.4} dB after a measured match"
        );

        // And the gain is not a constant: a different pair moves it.
        let g2 = match_gain_db(Some(l_loud), Some(l_loud)).expect("both sides measured");
        assert!(g2.abs() < 1e-9, "identical sides need no gain, got {g2}");
    }

    /// The badge is a strict `> 0 dBTP` predicate on the matched side: exactly
    /// 0 dBTP passes, +0.3 dBTP warns, and a missing or undefined peak never
    /// warns.
    #[test]
    fn matched_true_peak_above_zero_raises_the_badge() {
        let side = |dbtp: f64| Side {
            path: PathBuf::from("B-matched.wav"),
            lufs: Some(-14.0),
            true_peak_dbtp: dbtp,
        };
        assert!(!true_peak_warning(None), "no matched side, no badge");
        assert!(
            !true_peak_warning(Some(&side(0.0))),
            "0.0 dBTP is not above 0"
        );
        assert!(!true_peak_warning(Some(&side(-0.1))));
        assert!(true_peak_warning(Some(&side(0.3))), "+0.3 dBTP must warn");
        assert!(
            !true_peak_warning(Some(&side(f64::NAN))),
            "an undefined true peak is not a warning"
        );
    }

    #[test]
    fn an_undefined_loudness_is_not_a_zero() {
        assert_eq!(match_gain_db(None, Some(-14.0)), None);
        assert_eq!(match_gain_db(Some(-14.0), None), None);
        assert_eq!(
            match_gain_db(Some(f64::NEG_INFINITY), Some(-14.0)),
            None,
            "-inf integrated loudness must not become a gain"
        );
        assert_eq!(match_gain_db(Some(-14.0), Some(-20.0)), Some(6.0));
        assert_eq!(match_gain_db(Some(-20.0), Some(-14.0)), Some(-6.0));

        assert_eq!(residual_db(None, Some(-20.0)), None);
        assert_eq!(residual_db(Some(-20.0), None), None);
        assert_eq!(
            residual_db(Some(f64::NAN), Some(-20.0)),
            None,
            "a NaN loudness must not become a residual"
        );
        assert_eq!(residual_db(Some(-20.0), Some(-22.5)), Some(-2.5));
    }

    /// The copy replaces the delivery container and nothing else: the render,
    /// the input rate conversion and the channel order stay, while the
    /// output-side second resample goes with the encoder.
    /// `ABRAS_SABOTAGE_AB_KEEP_RESAMPLE=1` keeps it and reds the clearing
    /// assertion.
    #[test]
    fn the_analysis_copy_changes_only_the_delivery_container() {
        let mut cfg = RenderCfg {
            renderer: RendererMode::Plus,
            output_gain_db: -3.0,
            ..Default::default()
        };
        cfg.out.format = OutFormat::Flac { level: 8 };
        cfg.out.depth = BitDepth::S24;
        cfg.out.dither = Dither::TriangularHp;
        cfg.out.resample = Some(96_000);
        cfg.out.copy_metadata = true;
        cfg.out.overwrite = false;
        cfg.resample.enable = true;
        cfg.resample.rate = 44_100;
        cfg.order = Some(vec![abras_core::mask::Slot::Fl, abras_core::mask::Slot::Fr]);

        let a = analysis_cfg(cfg.clone());
        assert_eq!(a.out.format, OutFormat::Wav);
        assert_eq!(a.out.depth, BitDepth::F32);
        assert_eq!(a.out.dither, Dither::None);
        assert!(
            a.out.resample.is_none(),
            "an output-side resample is part of the delivery encoder, not the comparison"
        );
        assert!(!a.out.copy_metadata, "analysis copies carry no tags");
        assert!(a.out.overwrite, "scratch files are ours to replace");
        assert_eq!(a.renderer, cfg.renderer);
        assert_eq!(a.output_gain_db, cfg.output_gain_db);
        assert_eq!(a.resample, cfg.resample, "input rate conversion must stay");
        assert_eq!(a.order, cfg.order);
        assert_eq!(a.plus, cfg.plus);
    }

    fn daemon_state() -> DaemonState {
        DaemonState {
            ab_side: AbSide::B,
            match_gain_db: -6.0206,
            peak_l: 0.5,
            peak_r: 0.25,
            integrated_lufs: Some(-18.5),
            blocks: 42,
            input_frames: 43_008,
            output_frames: 43_008,
            overrun_frames: 1,
            underrun_frames: 2,
            nupola_active: true,
            latency_samples: 48,
            sample_rate: 48_000,
            quantum: 1024,
            renderer: "plus".to_string(),
            profile: "studio".to_string(),
            ..DaemonState::default()
        }
    }

    #[test]
    fn live_ab_needs_a_real_snapshot_and_copies_it_verbatim() {
        assert_eq!(LiveAb::find(None), None, "absence is not a zero state");

        let state = daemon_state();
        let live = LiveAb::find(Some(&state)).expect("a snapshot is a live state");
        assert_eq!(live.ab_side, AbSide::B);
        assert_eq!(live.match_gain_db, -6.0206);
        assert_eq!(live.peak_l, 0.5);
        assert_eq!(live.integrated_lufs, Some(-18.5));
        assert_eq!(live.blocks, 42);
        assert_eq!(live.underrun_frames, 2);
        assert!(live.nupola_active);

        let silent = DaemonState {
            peak_l: 0.0,
            peak_r: 0.0,
            integrated_lufs: None,
            ..DaemonState::default()
        };
        let live = LiveAb::find(Some(&silent)).unwrap();
        assert_eq!(live.blocks, 0, "a real zero counter is not absence");
        assert_eq!(live.integrated_lufs, None, "no measured LUFS is invented");
    }

    #[test]
    fn peak_dbfs_does_not_invent_a_value_for_silence() {
        assert_eq!(peak_dbfs(0.0), None);
        assert_eq!(peak_dbfs(-0.5), None);
        assert_eq!(peak_dbfs(f64::NAN), None);
        let value = peak_dbfs(0.5).expect("half scale has a dBFS value");
        assert!((value - (-6.0206)).abs() < 1e-3, "{value}");
        assert!((peak_dbfs(1.0).unwrap()).abs() < 1e-12);
    }

    /// Minimal IEEE-float stereo WAV, so the test does not depend on an encoder
    /// to produce its own input.
    fn write_wav_f32(path: &Path, rate: u32, samples: &[f64]) -> std::io::Result<()> {
        use std::io::Write;
        let channels: u16 = 2;
        let bits: u16 = 32;
        let block = u32::from(channels) * u32::from(bits) / 8;
        let data = samples.len() as u32 * block;
        let mut f = std::fs::File::create(path)?;
        f.write_all(b"RIFF")?;
        f.write_all(&(36 + data).to_le_bytes())?;
        f.write_all(b"WAVEfmt ")?;
        f.write_all(&16u32.to_le_bytes())?;
        f.write_all(&3u16.to_le_bytes())?; // WAVE_FORMAT_IEEE_FLOAT
        f.write_all(&channels.to_le_bytes())?;
        f.write_all(&rate.to_le_bytes())?;
        f.write_all(&(rate * block).to_le_bytes())?;
        f.write_all(&(block as u16).to_le_bytes())?;
        f.write_all(&bits.to_le_bytes())?;
        f.write_all(b"data")?;
        f.write_all(&data.to_le_bytes())?;
        for s in samples {
            let v = (*s as f32).to_le_bytes();
            f.write_all(&v)?;
            f.write_all(&v)?;
        }
        Ok(())
    }

    /// The repo-wide `ABRAS_REQUIRE_*` rule: a missing host tool skips loudly by
    /// default, and fails hard when the switch is set.
    fn require_ffmpeg() -> bool {
        matches!(
            std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
            Ok("1") | Ok("true")
        )
    }

    /// End to end through `pipeline::render_file`: three real renders, and the
    /// residual comes from the core meter on the delivered audio.
    #[test]
    #[ignore = "renders through ffmpeg; run with `cargo test -p abras-gui -- --ignored`; \
               ABRAS_REQUIRE_FFMPEG_TESTS=1 makes a missing ffmpeg a failure"]
    fn live_ab_renders_both_sides_and_closes_the_residual() {
        let tools = Tools::discover();
        if !tools.is_usable() {
            if require_ffmpeg() {
                panic!(
                    "ffmpeg/ffprobe are required but were not found ({}); \
                     ABRAS_REQUIRE_FFMPEG_TESTS=1",
                    tools.describe()
                );
            }
            eprintln!(
                "skipping: ffmpeg/ffprobe not usable on this machine ({}); set \
                 ABRAS_REQUIRE_FFMPEG_TESTS=1 to make this a failure",
                tools.describe()
            );
            return;
        }
        let caps = abras_core::probe::probe_caps(&tools);
        let work = std::env::temp_dir().join(format!("abras-ab-test-{}", std::process::id()));
        std::fs::create_dir_all(&work).expect("create work dir");
        let src = work.join("tone.wav");
        write_wav_f32(&src, 48_000, &sine(0.1, 2.0, 48_000)).expect("write test wav");

        let processed = RenderCfg {
            renderer: RendererMode::Plus,
            output_gain_db: -6.0,
            ..Default::default()
        };
        let bypass = RenderCfg {
            output_gain_db: 0.0,
            ..processed.clone()
        };

        let r = run(&src, &processed, &bypass, &tools, &caps, &work).expect("A/B render");
        let pa = r.processed.lufs.expect("A has an integrated loudness");
        let pb = r.bypass.lufs.expect("B has an integrated loudness");
        let g = r.match_gain_db.expect("match gain measured");
        assert!((g - (pa - pb)).abs() < 1e-9, "gain is A - B");
        assert!(
            (g + 6.0206).abs() < 0.1,
            "a 6 dB trim should measure about -6 dB, got {g:.3}"
        );
        let res = r.residual_db.expect("residual measured");
        eprintln!(
            "live A/B: A {pa:.3} LUFS, B {pb:.3} LUFS, match {g:+.3} dB, residual {res:+.3} dB"
        );
        assert!(res.abs() < 0.05, "residual {res:.4} dB after matching");
        for side in [
            &r.processed,
            &r.bypass,
            r.matched.as_ref().expect("matched side rendered"),
        ] {
            assert!(
                side.path.exists(),
                "{} must exist on disk",
                side.path.display()
            );
        }
    }
}
