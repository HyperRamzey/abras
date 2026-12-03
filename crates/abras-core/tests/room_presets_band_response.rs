//! Measurement harness: every Tier-A shoebox preset's rendered late field
//! against its marketed per-band RT60 curve.
//!
//! The preset library documents, per room, a mid-frequency RT60 (`mid_rt60_s`)
//! and - for the eight `Rt60Model::EyringDesign` presets - a per-band design
//! curve (`rt60_bands_s`, bands at/above `geometric_bands_from_hz`). Those
//! numbers are the product's marketed response; this harness measures what the
//! renderer actually emits, band by band.
//!
//! Method: render the hybrid late field exactly as the production path does.
//! The shipped render feeds the room from all 17 late-bus speakers
//! ([`late_bus_speaker_positions`]), each synthesized with its own frozen seed
//! ([`late_bus_seeds`], `0x6736_4D45_0000_0001 + slot * 0x9E37_79B9`), so the
//! default `bus` mode measures every feed and reports the per-band distribution
//! (median, min...max) across the 17 realizations, plus the EDC of the summed
//! 17-feed late field - what a listener actually hears. `single` mode keeps the
//! one-source diagnostic (reference source, `ABRAS_ROOM_BANDS_SEED`).
//!
//! The IR length selector is the production one (`KernelBank`: double
//! `N_IR_THEATER` until the tail reaches the -35 dB point of the preset's mid
//! RT60). Each band's `(zone, band)` late records are summed, irfft'd, and the
//! Schroeder EDC is fit with the ISO 3382 regression
//! ([`decay_time_between_levels`]) over -5...-25 dB (T20) and -5...-35 dB
//! (T30), the same measurement the Control Room contracts use. Bands below
//! `geometric_bands_from_hz` have no declared target (the FDTD wave solver owns
//! them in a full render); their values are printed for information and never
//! compared.
//!
//! This is a report, not a gate: the only assertion is that the measurement is
//! observable (the allocated tail spans -35 dB and every advertised band emits
//! energy). Mismatches are printed with their ratio so the calibration can be
//! judged against the research doc's per-band tolerances.
//!
//! Run with:
//! `cargo test --release -p abras-core --test room_presets_band_response -- --ignored --nocapture`
//!
//! Env:
//! * `ABRAS_ROOM_BANDS_PRESETS=musikverein,wigmore` - subset by `as_str` name.
//! * `ABRAS_ROOM_BANDS_QUALITY=preview|production` - ray/FDTD fidelity
//!   (default `production`: what the product renders).
//! * `ABRAS_ROOM_BANDS_VELVET=1` - FDN+velvet late carrier instead of the
//!   `PlusCfg` default velvet-only carrier.
//! * `ABRAS_ROOM_BANDS_FEEDS=bus|single` - `bus` (default) renders the 17
//!   production feeds at their speaker positions with their frozen seeds;
//!   `single` renders one diagnostic source.
//! * `ABRAS_ROOM_BANDS_FEED_LIMIT=<n>` - cap the feeds measured (default 17;
//!   a quick look, not a product measurement).
//! * `ABRAS_ROOM_BANDS_SEED=<u64>` - `single`-mode realization (default
//!   `0x52304F4D00000001`); ignored in `bus` mode.
//! * `ABRAS_ROOM_BANDS_ABSORPTION_SCALE=<f64>` - diagnostic only: multiply
//!   every wall absorption coefficient by this factor (clamped to 0.01..0.99)
//!   to measure the material tables' authority over the rendered decay.
//! * `ABRAS_ROOM_BANDS_MULT_FILE=<path>` - diagnostic/calibration: per-preset
//!   per-band absorption multipliers (lines `preset m0 m1 ... m9`); overrides
//!   the scalar above.
//! * `ABRAS_ROOM_BANDS_DUMP=<path>` - append per-feed T20/T30 vectors per
//!   (preset, band) as `DUMP`-prefixed TSV rows, for spread and decay-shape
//!   analysis.
//! * `ABRAS_ROOM_BANDS_TAIL_SCALE=<f64>` - diagnostic: multiply the
//!   production IR length (capped at `MAX_N_IR_LONG`) to test whether the
//!   measured T30 is truncated by the allocated window rather than by the
//!   rendered decay.
//! * `ABRAS_ROOM_BANDS_SCATTER_SCALE=<f64>` - diagnostic: multiply every wall
//!   scattering coefficient (clamped to 0..0.99) to test whether the hall's
//!   slow late tail is an under-mixed wall-grazing mode rather than a decay
//!   the material tables cannot express.

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::fft::{Complex, FftPlan};
use abras_core::hoa::MagLsDecoder;
use abras_core::plus::{PlusCfg, late_bus_speaker_positions};
use abras_core::room::decay::decay_time_between_levels;
use abras_core::room::{
    ROOM_BAND_COUNT, ROOM_BAND_MID, ROOM_BANDS_HZ, ROOM_LATE_BUS_CHANNELS, RoomGeometry,
    RoomQuality, ShoeboxPreset, WallMaterial, late_bus_seeds,
};
use abras_core::scattering::SnowmanGeom;

const FS: f64 = 48_000.0;
/// Historical bank granularity: the production IR starts here (0.667 s tail).
const N_IR_BASE: usize = 32_768;
/// `plus::MAX_N_IR_LONG`: upper bound of the production doubling selector.
const N_IR_MAX: usize = 131_072;
const PRE_DELAY_S: f64 = 0.001;

/// `plus::late_tail_duration_s`, replicated because it is `pub(crate)`.
fn tail_duration_s(n_ir: usize, fs: f64, pre_delay_s: f64) -> f64 {
    ((n_ir as f64) / fs - pre_delay_s - 0.015).max(0.144)
}

/// The IR length the production selector allocates for a decay time: double
/// the historical 32,768 samples until the late tail spans the full RT60 —
/// a Schroeder integral over a window that ends at its -35 dB point is
/// truncated and its least-squares T30 reads short even when the rendered
/// envelope is exact — capped at `MAX_N_IR_LONG`.
fn n_ir_for(rt60_s: f64, fs: f64) -> usize {
    let needed_tail_s = rt60_s.max(0.0);
    let pre_delay_s = (PRE_DELAY_S * fs).round().max(1.0) / fs;
    let mut n_ir = N_IR_BASE;
    while tail_duration_s(n_ir, fs, pre_delay_s) < needed_tail_s && n_ir < N_IR_MAX {
        n_ir *= 2;
    }
    n_ir
}

/// The decay the production selector sizes for: the preset's mid target and
/// its slowest declared per-band RT60, whichever is longer.
fn sizing_rt60_s(geom: &RoomGeometry) -> f64 {
    let declared = geom
        .targets
        .as_ref()
        .map(|t| {
            t.rt60_bands_s
                .iter()
                .flatten()
                .copied()
                .fold(0.0_f64, f64::max)
        })
        .unwrap_or(0.0);
    geom.target_rt60_s.max(declared)
}

/// Per-band multipliers for one preset: `scalar_var` fills every band, then a
/// matching row of `file_var` (lines `preset m0 m1 ... m9`, `#` comments
/// ignored) overrides it. Default all `1.0`. Diagnostic/calibration levers
/// only.
fn mult_env(scalar_var: &str, file_var: &str, preset: &str) -> [f64; ROOM_BAND_COUNT] {
    let mut mult = [1.0_f64; ROOM_BAND_COUNT];
    if let Ok(s) = std::env::var(scalar_var) {
        let s: f64 = s
            .parse()
            .unwrap_or_else(|e| panic!("{scalar_var} must be an f64: {e}"));
        mult.fill(s);
    }
    if let Ok(path) = std::env::var(file_var) {
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{file_var} {path}: {e}"));
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split_whitespace();
            let name = fields.next().expect("non-empty line has a preset name");
            if name != preset {
                continue;
            }
            let vals: Vec<f64> = fields
                .map(|x| {
                    x.parse()
                        .unwrap_or_else(|e| panic!("{path}: `{x}` is not an f64: {e}"))
                })
                .collect();
            assert_eq!(
                vals.len(),
                ROOM_BAND_COUNT,
                "{path}: `{preset}` row must carry {ROOM_BAND_COUNT} multipliers"
            );
            mult.copy_from_slice(&vals);
        }
    }
    mult
}

/// Per-band wall-absorption multipliers (`ABRAS_ROOM_BANDS_ABSORPTION_SCALE`,
/// `ABRAS_ROOM_BANDS_MULT_FILE`).
fn band_multipliers(preset: &str) -> [f64; ROOM_BAND_COUNT] {
    mult_env(
        "ABRAS_ROOM_BANDS_ABSORPTION_SCALE",
        "ABRAS_ROOM_BANDS_MULT_FILE",
        preset,
    )
}

/// Per-band wall-scattering multipliers (`ABRAS_ROOM_BANDS_SCATTER_SCALE`,
/// `ABRAS_ROOM_BANDS_SCATTER_FILE`), clamped to a valid coefficient after
/// multiplication.
fn scatter_multipliers(preset: &str) -> [f64; ROOM_BAND_COUNT] {
    mult_env(
        "ABRAS_ROOM_BANDS_SCATTER_SCALE",
        "ABRAS_ROOM_BANDS_SCATTER_FILE",
        preset,
    )
}

/// One room feed: a source position and the seed of its late-field
/// realization. In `bus` mode these are the 17 production late-bus feeds.
struct Feed {
    src: [f64; 3],
    seed: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FeedMode {
    /// The 17 production late-bus feeds (`late_bus_speaker_positions` paired
    /// with `late_bus_seeds`).
    Bus,
    /// One diagnostic source with `ABRAS_ROOM_BANDS_SEED`.
    Single,
}

/// One band's measured decay across every feed of a preset.
struct BandStats {
    center_hz: f64,
    declared_s: Option<f64>,
    /// Per-feed selected RT (T30 when it agrees with T20, else T20).
    measured_s: Vec<f64>,
    /// Per-feed T20 whenever the -5...-25 dB span was observable.
    t20_s: Vec<f64>,
    /// Per-feed T30 whenever the -5...-35 dB span was observable.
    t30_s: Vec<f64>,
    /// Feeds whose T30 was the selected estimator.
    t30_feeds: usize,
    /// Feeds that emitted energy in this band.
    present_feeds: usize,
}

fn median_of(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    Some(if v.len() % 2 == 0 {
        0.5 * (v[mid - 1] + v[mid])
    } else {
        v[mid]
    })
}

impl BandStats {
    fn median_s(&self) -> Option<f64> {
        median_of(&self.measured_s)
    }

    fn median_t20_s(&self) -> Option<f64> {
        median_of(&self.t20_s)
    }

    fn median_t30_s(&self) -> Option<f64> {
        median_of(&self.t30_s)
    }

    fn range_s(&self) -> Option<(f64, f64)> {
        if self.measured_s.is_empty() {
            return None;
        }
        let mut v = self.measured_s.clone();
        v.sort_by(f64::total_cmp);
        Some((v[0], *v.last().unwrap()))
    }
}

struct PresetMeasurement {
    preset: ShoeboxPreset,
    mid_target_s: f64,
    model: &'static str,
    geometric_from_hz: f64,
    summed_rt60_s: f64,
    summed_t20_s: Option<f64>,
    summed_t30_s: Option<f64>,
    feeds: usize,
    bands: [BandStats; ROOM_BAND_COUNT],
}

fn measure_preset(
    preset: ShoeboxPreset,
    quality: RoomQuality,
    use_fdn_velvet: bool,
    feed_mode: FeedMode,
    feed_limit: usize,
    seed: u64,
    sabotage_declarative: bool,
) -> PresetMeasurement {
    let mut geom = RoomGeometry::from_shoebox_preset(preset);
    // Diagnostic preview of the MidBandOnly fix: give the preset the design
    // material table's Eyring shape, scaled so the mid band equals the
    // published mid target, and let the declarative T60 envelope render it.
    // Off by default; never a production path.
    if std::env::var("ABRAS_ROOM_BANDS_MID_ANCHORED").as_deref() == Ok("1")
        && geom
            .targets
            .as_ref()
            .is_some_and(|t| matches!(t.model, abras_core::room::Rt60Model::MidBandOnly))
    {
        let atm = AtmosphereCfg::default();
        let eyring = geom.eyring_rt60_bands(&atm);
        let scale = geom.target_rt60_s / eyring[ROOM_BAND_MID];
        if let Some(t) = geom.targets.as_mut() {
            for (band, &t60) in eyring.iter().enumerate() {
                t.rt60_bands_s[band] = Some(t60 * scale);
            }
        }
    }
    // Diagnostic/calibration lever, not a production path: scale the wall
    // absorption coefficients per band to measure how much authority the
    // material tables have over the rendered decay.
    let mult = band_multipliers(preset.as_str());
    for wall in &mut geom.walls {
        for (band, a) in wall.absorption.iter_mut().enumerate() {
            *a = (*a * mult[band]).clamp(0.01, 0.99);
        }
    }
    let smult = scatter_multipliers(preset.as_str());
    for wall in &mut geom.walls {
        for (band, s) in wall.scattering.iter_mut().enumerate() {
            *s = (*s * smult[band]).clamp(0.0, 0.99);
        }
    }
    // Copy the documented targets out before rendering: the sabotage leg drops
    // the declared band curve from the geometry, and every reported field must
    // still describe the preset as documented.
    let (mid_target_s, model, geometric_from_hz, reference_source_m, declared_s) = {
        let targets = geom
            .targets
            .as_ref()
            .unwrap_or_else(|| panic!("{} preset must carry documented targets", preset.as_str()));
        (
            targets.mid_rt60_s,
            match targets.model {
                abras_core::room::Rt60Model::MidBandOnly => "MidBandOnly",
                abras_core::room::Rt60Model::EyringDesign => "EyringDesign",
            },
            targets.geometric_bands_from_hz,
            targets.reference_source_m,
            targets.rt60_bands_s,
        )
    };
    if sabotage_declarative {
        // Sabotage: remove the declared per-band curve and the mid-anchored
        // mode so the renderer falls back to the ray-traced decay (the
        // pre-declarative behaviour).
        if let Some(targets) = geom.targets.as_mut() {
            targets.rt60_bands_s = [None; ROOM_BAND_COUNT];
            targets.render_mid_declaratively = false;
        }
    }
    let atm = AtmosphereCfg::default();

    // The production selector sizes the IR from `max(mid, slowest declared
    // band)` (`sizing_rt60_s`), so the window covers the slowest documented
    // decay. A band whose decay still runs past the allocated tail has no
    // observable T30 in the product either; it is reported as `-` rather than
    // measured through an artificially lengthened analysis window.
    let tail_scale: f64 = std::env::var("ABRAS_ROOM_BANDS_TAIL_SCALE")
        .ok()
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_TAIL_SCALE must be an f64: {e}"))
        })
        .unwrap_or(1.0);
    let n_ir = (((n_ir_for(sizing_rt60_s(&geom), FS) as f64) * tail_scale).round() as usize)
        .next_power_of_two()
        .clamp(N_IR_BASE, N_IR_MAX);
    let n_fft = 2 * n_ir;
    let nb = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / n_fft as f64).collect();
    let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
    let plan = FftPlan::new(n_fft);
    let tail_s = tail_duration_s(n_ir, FS, PRE_DELAY_S);

    let feeds: Vec<Feed> = match feed_mode {
        FeedMode::Bus => {
            let cfg = PlusCfg::default();
            let positions = late_bus_speaker_positions(&geom, &cfg);
            let seeds = late_bus_seeds();
            let count = feed_limit.clamp(1, ROOM_LATE_BUS_CHANNELS);
            (0..count)
                .map(|i| Feed {
                    src: positions[i],
                    seed: seeds[i],
                })
                .collect()
        }
        FeedMode::Single => {
            let src = reference_source_m.unwrap_or_else(|| {
                [
                    (geom.listener_m[0] + 0.6).clamp(0.25, geom.dims_m[0] - 0.25),
                    (geom.listener_m[1] + 0.4).clamp(0.25, geom.dims_m[1] - 0.25),
                    (geom.listener_m[2] + 0.2).clamp(0.25, geom.dims_m[2] - 0.25),
                ]
            });
            vec![Feed { src, seed }]
        }
    };

    // Accumulated 17-feed late field: what a listener hears from the late layer.
    let mut summed_l = vec![Complex::ZERO; nb];
    let mut summed_r = vec![Complex::ZERO; nb];
    let mut band_measured: [Vec<f64>; ROOM_BAND_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut band_t20: [Vec<f64>; ROOM_BAND_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut band_t30_values: [Vec<f64>; ROOM_BAND_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut band_t30: [usize; ROOM_BAND_COUNT] = [0; ROOM_BAND_COUNT];
    let mut band_present: [usize; ROOM_BAND_COUNT] = [0; ROOM_BAND_COUNT];
    let mut spec_l = vec![Complex::ZERO; nb];
    let mut spec_r = vec![Complex::ZERO; nb];

    let mut tail_len: Option<usize> = None;
    for feed in &feeds {
        let (_out, probe) =
            abras_core::room::synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                &geom,
                &atm,
                &decoder,
                &freqs,
                FS,
                PRE_DELAY_S,
                feed.src,
                None,
                None,
                0.0,
                use_fdn_velvet,
                quality,
                tail_s,
                feed.seed,
                &plan,
                None,
                false,
            );
        let probe_n = 2 * (probe.late_l.len() - 1);
        assert_eq!(
            probe_n,
            n_fft,
            "{}: probe spectrum is {probe_n}, expected the {n_fft}-point plan",
            preset.as_str()
        );
        tail_len = Some(probe.tail_len);
        for rec in &probe.bands {
            for (acc, (&t, &sc)) in summed_l.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                *acc = acc.add(t.scale(sc));
            }
            for (acc, (&t, &sc)) in summed_r.iter_mut().zip(rec.tail_r.iter().zip(&rec.scale)) {
                *acc = acc.add(t.scale(sc));
            }
        }
        for (band_idx, ((measured, t30_feeds), present_feeds)) in band_measured
            .iter_mut()
            .zip(band_t30.iter_mut())
            .zip(band_present.iter_mut())
            .enumerate()
        {
            spec_l.fill(Complex::ZERO);
            spec_r.fill(Complex::ZERO);
            let mut present = false;
            for rec in probe.bands.iter().filter(|r| r.band == band_idx) {
                present = true;
                for (acc, (&t, &sc)) in spec_l.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                    *acc = acc.add(t.scale(sc));
                }
                for (acc, (&t, &sc)) in spec_r.iter_mut().zip(rec.tail_r.iter().zip(&rec.scale)) {
                    *acc = acc.add(t.scale(sc));
                }
            }
            if !present {
                continue;
            }
            *present_feeds += 1;
            let (t20, t30) = edc_rt(
                &plan,
                &spec_l,
                &spec_r,
                n_fft,
                pre_samples(),
                probe.tail_len,
            );
            if let Some(t) = t20 {
                band_t20[band_idx].push(t);
            }
            if let Some(t) = t30 {
                band_t30_values[band_idx].push(t);
            }
            match (t20, t30) {
                (Some(t20), Some(t30)) if (t30 / t20 - 1.0).abs() <= 0.15 => {
                    measured.push(t30);
                    *t30_feeds += 1;
                }
                (Some(t20), _) => measured.push(t20),
                (None, Some(t30)) => {
                    measured.push(t30);
                    *t30_feeds += 1;
                }
                (None, None) => {}
            }
        }
    }

    let n = n_fft;
    let tail_len = tail_len.expect("at least one feed must render a late tail");
    let mut summed_ir = vec![0.0_f64; n];
    let mut summed_ir_r = vec![0.0_f64; n];
    let mut scratch = vec![Complex::ZERO; n];
    plan.irfft(&summed_l, &mut scratch, &mut summed_ir);
    plan.irfft(&summed_r, &mut scratch, &mut summed_ir_r);
    let (summed_t20_s, summed_t30_s, summed_rt60_s) = {
        let pre = pre_samples();
        let mut e: Vec<f64> = (0..tail_len)
            .map(|i| {
                summed_ir[pre + i] * summed_ir[pre + i]
                    + summed_ir_r[pre + i] * summed_ir_r[pre + i]
            })
            .collect();
        let total: f64 = e.iter().sum();
        assert!(total > 0.0, "{}: late field is silent", preset.as_str());
        e.reverse();
        let mut acc = 0.0_f64;
        for v in &mut e {
            acc += *v;
            *v = acc;
        }
        e.reverse();
        let edc_db: Vec<f64> = e.iter().map(|&v| 10.0 * (v / total).log10()).collect();
        let t20 = decay_time_between_levels(&edc_db, 1.0 / FS, -5.0, -25.0);
        let t30 = decay_time_between_levels(&edc_db, 1.0 / FS, -5.0, -35.0);
        let selected = match (t20, t30) {
            (Some(t20), Some(t30)) if (t30 / t20 - 1.0).abs() <= 0.15 => t30,
            (Some(t20), _) => t20,
            (None, Some(t30)) => t30,
            (None, None) => panic!(
                "{}: allocated tail {tail_s:.3} s does not span the summed -5...-25 dB EDC \
                 (mid target {:.3} s, n_ir {n_ir})",
                preset.as_str(),
                mid_target_s
            ),
        };
        (t20, t30, selected)
    };

    let bands = std::array::from_fn(|band_idx| BandStats {
        center_hz: ROOM_BANDS_HZ[band_idx],
        declared_s: declared_s[band_idx],
        measured_s: std::mem::take(&mut band_measured[band_idx]),
        t20_s: std::mem::take(&mut band_t20[band_idx]),
        t30_s: std::mem::take(&mut band_t30_values[band_idx]),
        t30_feeds: band_t30[band_idx],
        present_feeds: band_present[band_idx],
    });

    PresetMeasurement {
        preset,
        mid_target_s,
        model,
        geometric_from_hz,
        summed_rt60_s,
        summed_t20_s,
        summed_t30_s,
        feeds: feeds.len(),
        bands,
    }
}

/// Energy offset of the synthesized tail relative to the IR start.
fn pre_samples() -> usize {
    ((PRE_DELAY_S + 0.012) * FS).round() as usize
}

/// Schroeder EDC RT of one binaural spectrum pair (left + right energy).
fn edc_rt(
    plan: &FftPlan,
    spec_l: &[Complex],
    spec_r: &[Complex],
    n: usize,
    pre: usize,
    tail_len: usize,
) -> (Option<f64>, Option<f64>) {
    let edc_db = edc_curve(plan, spec_l, spec_r, n, pre, tail_len);
    if edc_db.is_empty() {
        return (None, None);
    }
    let dt = 1.0 / FS;
    // A fit is only a decay measurement when the lower level is reached with
    // margin *before* the tail ends. The production IR is sized from the
    // declared RT60, so a rendered decay longer than its declaration reaches
    // -25/-35 dB only through the EDC's hard end (a cliff in the last few
    // milliseconds); regressing across that cliff reports the window's length,
    // not the room's decay. Reject those.
    let last_t = tail_len.saturating_sub(1) as f64 * dt;
    let margin_s = (0.05 * last_t).max(0.02);
    let fit = |lower: f64| -> Option<f64> {
        let idx = edc_db.iter().position(|&v| v <= lower)?;
        if idx as f64 * dt > last_t - margin_s {
            return None;
        }
        decay_time_between_levels(&edc_db, dt, -5.0, lower)
    };
    (fit(-25.0), fit(-35.0))
}

/// Schroeder energy-decay curve in dB (`0 dB` at the tail's total energy) of
/// the `tail_len` samples starting at `pre`, or empty when the tail is silent.
fn edc_curve(
    plan: &FftPlan,
    spec_l: &[Complex],
    spec_r: &[Complex],
    n: usize,
    pre: usize,
    tail_len: usize,
) -> Vec<f64> {
    let mut scratch = vec![Complex::ZERO; n];
    let mut ir_l = vec![0.0_f64; n];
    let mut ir_r = vec![0.0_f64; n];
    plan.irfft(spec_l, &mut scratch, &mut ir_l);
    plan.irfft(spec_r, &mut scratch, &mut ir_r);
    let mut e: Vec<f64> = (0..tail_len)
        .map(|i| ir_l[pre + i] * ir_l[pre + i] + ir_r[pre + i] * ir_r[pre + i])
        .collect();
    let total: f64 = e.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Vec::new();
    }
    e.reverse();
    let mut acc = 0.0_f64;
    for v in &mut e {
        acc += *v;
        *v = acc;
    }
    e.reverse();
    e.iter().map(|&v| 10.0 * (v / total).log10()).collect()
}

/// Append the per-feed T20/T30 vectors of one preset to
/// `ABRAS_ROOM_BANDS_DUMP` (TSV, `DUMP`-prefixed) for offline spread and
/// decay-shape analysis.
fn dump_feed_values(m: &PresetMeasurement) {
    let Ok(path) = std::env::var("ABRAS_ROOM_BANDS_DUMP") else {
        return;
    };
    let join = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:.6}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut out = String::new();
    for (band_idx, b) in m.bands.iter().enumerate() {
        out.push_str(&format!(
            "DUMP\t{}\t{}\t{:.1}\t{}\t{}\t{}\n",
            m.preset.as_str(),
            band_idx,
            b.center_hz,
            b.declared_s
                .map_or_else(|| "-".to_string(), |d| format!("{d:.6}")),
            join(&b.t20_s),
            join(&b.t30_s),
        ));
    }
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_DUMP {path}: {e}"));
    f.write_all(out.as_bytes())
        .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_DUMP {path}: {e}"));
}

/// Decay-shape diagnostic: the Schroeder EDC of one preset, band and feed,
/// with its level-crossing times and the RT60 implied by each 10 dB segment.
///
/// A single exponential has one slope at every level; a curve whose segment
/// RT60 changes with the level window is either a genuinely multi-exponential
/// decay (a fast, seat-dominated early decay plus a slow wall-grazing tail) or
/// a window-truncation artifact. `ABRAS_ROOM_BANDS_TAIL_SCALE=2` lengthens the
/// analysis window and separates the two: a real multi-slope curve keeps its
/// shape, a truncated one flattens as the window grows.
///
/// `ABRAS_ROOM_BANDS_PRESETS`, `ABRAS_ROOM_BANDS_BAND`, `ABRAS_ROOM_BANDS_FEEDS`,
/// `ABRAS_ROOM_BANDS_FEED_INDEX`, `ABRAS_ROOM_BANDS_ABSORPTION_SCALE`,
/// `ABRAS_ROOM_BANDS_TAIL_SCALE` and `ABRAS_ROOM_BANDS_QUALITY` apply.
#[test]
#[ignore = "diagnostic: prints the Schroeder EDC of one preset/band/feed"]
fn decay_shape_diagnostic() {
    let quality = match std::env::var("ABRAS_ROOM_BANDS_QUALITY").as_deref() {
        Ok("preview") => RoomQuality::Preview,
        Ok("production") | Err(_) => RoomQuality::Production,
        Ok(other) => panic!("ABRAS_ROOM_BANDS_QUALITY must be preview|production, got `{other}`"),
    };
    let want = std::env::var("ABRAS_ROOM_BANDS_PRESETS").unwrap_or_else(|_| "musikverein".into());
    let name = want
        .split(',')
        .next()
        .unwrap_or("musikverein")
        .trim()
        .to_ascii_lowercase();
    let preset = ShoeboxPreset::ALL
        .iter()
        .copied()
        .find(|p| p.as_str() == name)
        .unwrap_or_else(|| panic!("unknown preset `{name}`"));
    let band: usize = std::env::var("ABRAS_ROOM_BANDS_BAND")
        .ok()
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_BAND: {e}"))
        })
        .unwrap_or(ROOM_BAND_MID)
        .min(ROOM_BAND_COUNT - 1);
    let feed_index: usize = std::env::var("ABRAS_ROOM_BANDS_FEED_INDEX")
        .ok()
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_FEED_INDEX: {e}"))
        })
        .unwrap_or(0);

    let mut geom = RoomGeometry::from_shoebox_preset(preset);
    let mult = band_multipliers(preset.as_str());
    for wall in &mut geom.walls {
        for (b, a) in wall.absorption.iter_mut().enumerate() {
            *a = (*a * mult[b]).clamp(0.01, 0.99);
        }
    }
    let smult = scatter_multipliers(preset.as_str());
    for wall in &mut geom.walls {
        for (b, s) in wall.scattering.iter_mut().enumerate() {
            *s = (*s * smult[b]).clamp(0.0, 0.99);
        }
    }
    let atm = AtmosphereCfg::default();
    let tail_scale: f64 = std::env::var("ABRAS_ROOM_BANDS_TAIL_SCALE")
        .ok()
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_TAIL_SCALE: {e}"))
        })
        .unwrap_or(1.0);
    let n_ir = (((n_ir_for(sizing_rt60_s(&geom), FS) as f64) * tail_scale).round() as usize)
        .next_power_of_two()
        .clamp(N_IR_BASE, N_IR_MAX);
    let n_fft = 2 * n_ir;
    let nb = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / n_fft as f64).collect();
    let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
    let plan = FftPlan::new(n_fft);
    let tail_s = tail_duration_s(n_ir, FS, PRE_DELAY_S);

    let cfg = PlusCfg::default();
    let positions = late_bus_speaker_positions(&geom, &cfg);
    let seeds = late_bus_seeds();
    let (src, seed) = match std::env::var("ABRAS_ROOM_BANDS_FEEDS").as_deref() {
        Ok("single") => (
            geom.targets
                .as_ref()
                .and_then(|t| t.reference_source_m)
                .unwrap_or(positions[0]),
            std::env::var("ABRAS_ROOM_BANDS_SEED")
                .ok()
                .map(|s| {
                    s.parse()
                        .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_SEED: {e}"))
                })
                .unwrap_or(0x5230_4F4D_0000_0001),
        ),
        Ok("bus") | Err(_) => (
            positions[feed_index.min(positions.len() - 1)],
            seeds[feed_index.min(seeds.len() - 1)],
        ),
        Ok(other) => panic!("ABRAS_ROOM_BANDS_FEEDS must be bus|single, got `{other}`"),
    };

    let (_out, probe) =
        abras_core::room::synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
            &geom,
            &atm,
            &decoder,
            &freqs,
            FS,
            PRE_DELAY_S,
            src,
            None,
            None,
            0.0,
            false,
            quality,
            tail_s,
            seed,
            &plan,
            None,
            false,
        );

    let mut spec_l = vec![Complex::ZERO; nb];
    let mut spec_r = vec![Complex::ZERO; nb];
    for rec in probe.bands.iter().filter(|r| r.band == band) {
        for (acc, (&t, &sc)) in spec_l.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
            *acc = acc.add(t.scale(sc));
        }
        for (acc, (&t, &sc)) in spec_r.iter_mut().zip(rec.tail_r.iter().zip(&rec.scale)) {
            *acc = acc.add(t.scale(sc));
        }
    }
    let tail_len = probe.tail_len;
    let edc = edc_curve(&plan, &spec_l, &spec_r, n_fft, pre_samples(), tail_len);
    assert!(
        !edc.is_empty(),
        "{} band {band}: no late energy",
        preset.as_str()
    );
    let dt = 1.0 / FS;
    eprintln!(
        "\n=== decay shape {} band {band} ({:.1} Hz), feed src {:?} seed {seed:#x}, \
         n_ir {n_ir}, tail {:.3} s, {} records",
        preset.as_str(),
        ROOM_BANDS_HZ[band],
        src,
        tail_len as f64 / FS,
        probe.bands.iter().filter(|r| r.band == band).count()
    );
    let mut line = String::from("  EDC dB:");
    let mut t = 0.0_f64;
    while (t * FS) as usize + 1 < edc.len() {
        line.push_str(&format!(" {t:.2}s={:.1}", edc[(t * FS) as usize]));
        t += 0.05;
    }
    eprintln!("{line}");
    let crossing = |level: f64| -> Option<f64> {
        let idx = edc.iter().position(|&v| v <= level)?;
        if idx == 0 {
            return Some(0.0);
        }
        let (a, b) = (edc[idx - 1], edc[idx]);
        let frac = if (a - b).abs() > 1e-12 {
            (a - level) / (a - b)
        } else {
            0.0
        };
        Some((idx as f64 - 1.0 + frac) * dt)
    };
    let mut crosses = Vec::new();
    for level in [-5.0, -15.0, -25.0, -35.0, -45.0] {
        match crossing(level) {
            Some(t) => {
                crosses.push((level, t));
                eprintln!("  crosses {level:6.1} dB at {t:8.4} s");
            }
            None => eprintln!(
                "  crosses {level:6.1} dB beyond the {:.3} s window",
                tail_len as f64 * dt
            ),
        }
    }
    for pair in crosses.windows(2) {
        let (l0, t0) = pair[0];
        let (l1, t1) = pair[1];
        let slope_t = 6.0 * (t1 - t0) * 10.0 / (l0 - l1).abs();
        eprintln!(
            "  segment {l0:6.1}..{l1:6.1} dB: {t0:.4}..{t1:.4} s -> segment RT60 {slope_t:.3} s"
        );
    }
    eprintln!(
        "  ISO T20 {:?} T30 {:?}",
        decay_time_between_levels(&edc, dt, -5.0, -25.0),
        decay_time_between_levels(&edc, dt, -5.0, -35.0),
    );
}

#[test]
#[ignore = "measurement harness: renders every Tier-A preset through the production late field; \
            run with --release --ignored --nocapture"]
fn all_tier_a_presets_measured_against_marketed_bands() {
    let quality = match std::env::var("ABRAS_ROOM_BANDS_QUALITY").as_deref() {
        Ok("preview") => RoomQuality::Preview,
        Ok("production") | Err(_) => RoomQuality::Production,
        Ok(other) => panic!("ABRAS_ROOM_BANDS_QUALITY must be preview|production, got `{other}`"),
    };
    // `PlusCfg::from_profile` defaults `use_fdn_velvet = false`; `=1` selects
    // the FDN+velvet carrier instead.
    let use_fdn_velvet = matches!(std::env::var("ABRAS_ROOM_BANDS_VELVET").as_deref(), Ok("1"));
    let feed_mode = match std::env::var("ABRAS_ROOM_BANDS_FEEDS").as_deref() {
        Ok("bus") | Err(_) => FeedMode::Bus,
        Ok("single") => FeedMode::Single,
        Ok(other) => panic!("ABRAS_ROOM_BANDS_FEEDS must be bus|single, got `{other}`"),
    };
    let feed_limit: usize = std::env::var("ABRAS_ROOM_BANDS_FEED_LIMIT")
        .ok()
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_FEED_LIMIT must be a usize: {e}"))
        })
        .unwrap_or(ROOM_LATE_BUS_CHANNELS);
    let seed: u64 = std::env::var("ABRAS_ROOM_BANDS_SEED")
        .ok()
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("ABRAS_ROOM_BANDS_SEED must be a u64: {e}"))
        })
        .unwrap_or(0x5230_4F4D_0000_0001);
    let filter: Option<Vec<String>> = std::env::var("ABRAS_ROOM_BANDS_PRESETS").ok().map(|s| {
        s.split(',')
            .map(|x| x.trim().to_ascii_lowercase())
            .filter(|x| !x.is_empty())
            .collect()
    });
    if feed_mode == FeedMode::Bus && feed_limit < ROOM_LATE_BUS_CHANNELS {
        eprintln!(
            "NOTE: feed limit {feed_limit}/{ROOM_LATE_BUS_CHANNELS} - a quick look, not the \
             product measurement"
        );
    }
    let mut measured = Vec::new();
    for preset in ShoeboxPreset::ALL {
        if let Some(filter) = &filter
            && !filter.iter().any(|f| f == preset.as_str())
        {
            continue;
        }
        let t0 = std::time::Instant::now();
        let m = measure_preset(
            preset,
            quality,
            use_fdn_velvet,
            feed_mode,
            feed_limit,
            seed,
            false,
        );
        eprintln!(
            "\n=== {} ({}, mid target {:.3} s, declared bands from {:.0} Hz, {} feed(s), \
             render {:.1} s)",
            preset.as_str(),
            m.model,
            m.mid_target_s,
            m.geometric_from_hz,
            m.feeds,
            t0.elapsed().as_secs_f64(),
        );
        for (band_idx, b) in m.bands.iter().enumerate() {
            let median = b.median_s();
            let measured = match (median, b.range_s()) {
                (Some(t), Some((lo, hi))) => {
                    let est = if b.t30_feeds == b.measured_s.len() {
                        "T30"
                    } else if b.t30_feeds == 0 {
                        "T20"
                    } else {
                        "mix"
                    };
                    let fmt = |v: Option<f64>| match v {
                        Some(v) => format!("{v:.4}"),
                        None => "-".to_string(),
                    };
                    format!(
                        "median {t:8.4} s [{lo:.4}..{hi:.4}] n={:2} ({est}) T20 {:>8} T30 {:>8}",
                        b.measured_s.len(),
                        fmt(b.median_t20_s()),
                        fmt(b.median_t30_s())
                    )
                }
                _ => "          -        ".to_string(),
            };
            let declared = match b.declared_s {
                Some(d) => format!("{d:8.4} s"),
                None => "       -  ".to_string(),
            };
            let ratio = match (b.declared_s, median) {
                (Some(d), Some(t)) => t / d,
                _ => f64::NAN,
            };
            let flag = if !ratio.is_finite() {
                ""
            } else if (ratio - 1.0).abs() > 0.10 {
                "  <-- outside 5%/10% (B5)"
            } else if (ratio - 1.0).abs() > 0.05 {
                "  <-- outside 5% (B5)"
            } else {
                ""
            };
            eprintln!(
                "  band {band_idx:2} {:7.1} Hz: {measured}  declared {declared}  \
                 ratio {:6.3}{flag}",
                b.center_hz, ratio
            );
        }
        eprintln!(
            "  summed {}-feed late-tail EDC RT60 {:.4} s (T20 {:?}, T30 {:?})",
            m.feeds, m.summed_rt60_s, m.summed_t20_s, m.summed_t30_s
        );
        dump_feed_values(&m);
        measured.push(m);
    }

    // Report, not gate: every advertised band must at least be observable.
    for m in &measured {
        for (band_idx, b) in m.bands.iter().enumerate() {
            if b.declared_s.is_some() {
                assert!(
                    b.present_feeds > 0,
                    "{} band {band_idx} ({} Hz) has a declared target but no feed emits \
                     energy there; the harness cannot verify the marketed curve",
                    m.preset.as_str(),
                    b.center_hz
                );
            }
        }
        let mid = &m.bands[ROOM_BAND_MID];
        if let Some(t) = mid.median_s() {
            eprintln!(
                "SUMMARY {:<14} mid {:.4} s vs target {:.4} s (ratio {:.3}; mid T20 {:?} T30 {:?}); \
                 summed {:.4} s",
                m.preset.as_str(),
                t,
                m.mid_target_s,
                t / m.mid_target_s,
                mid.median_t20_s(),
                mid.median_t30_s(),
                m.summed_rt60_s
            );
        }
    }
}

/// Uniform-absorption control: a shoebox whose six walls share one absorption
/// coefficient, where Eyring is exact by construction.
///
/// Purpose: decide whether a rendered decay that misses its declared RT60 is a
/// property of the ray model (a bug) or of the room's *non-uniform* absorption
/// (a physical multi-exponential decay that no single RT60 number can
/// describe). A uniform room must land on `0.161 V / (-S ln(1-alpha))`; if it
/// does, the Tier-A hall mismatch is the latter.
///
/// `ABRAS_UNIFORM_ALPHA=0.2,0.3,0.5` sets the sweep (default).
#[test]
#[ignore = "diagnostic: uniform-absorption shoebox against the Eyring reference"]
fn uniform_absorption_decay_diagnostic() {
    let alphas: Vec<f64> = std::env::var("ABRAS_UNIFORM_ALPHA")
        .unwrap_or_else(|_| "0.2,0.3,0.5".to_string())
        .split(',')
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|e| panic!("ABRAS_UNIFORM_ALPHA must be f64s: {e}"))
        })
        .collect();
    let quality = match std::env::var("ABRAS_ROOM_BANDS_QUALITY").as_deref() {
        Ok("preview") => RoomQuality::Preview,
        Ok("production") | Err(_) => RoomQuality::Production,
        Ok(other) => panic!("ABRAS_ROOM_BANDS_QUALITY must be preview|production, got `{other}`"),
    };
    let geom_base = RoomGeometry {
        name: "Uniform control".to_string(),
        dims_m: [20.0, 15.0, 10.0],
        listener_m: [10.0, 7.5, 1.7],
        walls: std::array::from_fn(|_| WallMaterial::uniform(0.2, 0.1)),
        bass_trap_admittance: 0.0,
        target_rt60_s: 1.0,
        targets: None,
        edges: Vec::new(),
    };
    let [lx, ly, lz] = geom_base.dims_m;
    let volume = lx * ly * lz;
    let surface = 2.0 * (lx * ly + lx * lz + ly * lz);
    let n_ir = N_IR_MAX;
    let n_fft = 2 * n_ir;
    let nb = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..nb).map(|k| k as f64 * FS / n_fft as f64).collect();
    let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
    let plan = FftPlan::new(n_fft);
    let tail_s = tail_duration_s(n_ir, FS, PRE_DELAY_S);
    let atm = AtmosphereCfg::default();
    let src = [2.0, ly * 0.5, 1.5];

    for alpha in alphas {
        let mut geom = geom_base.clone();
        geom.walls = std::array::from_fn(|_| WallMaterial::uniform(alpha, 0.1));
        let eyring_s = 0.161 * volume / (-surface * (1.0 - alpha).ln());
        let (_out, probe) =
            abras_core::room::synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
                &geom,
                &atm,
                &decoder,
                &freqs,
                FS,
                PRE_DELAY_S,
                src,
                None,
                None,
                0.0,
                false,
                quality,
                tail_s,
                0x5230_4F4D_0000_0001,
                &plan,
                None,
                false,
            );
        let band = ROOM_BAND_MID;
        let mut spec_l = vec![Complex::ZERO; nb];
        let mut spec_r = vec![Complex::ZERO; nb];
        for rec in probe.bands.iter().filter(|r| r.band == band) {
            for (acc, (&t, &sc)) in spec_l.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                *acc = acc.add(t.scale(sc));
            }
            for (acc, (&t, &sc)) in spec_r.iter_mut().zip(rec.tail_r.iter().zip(&rec.scale)) {
                *acc = acc.add(t.scale(sc));
            }
        }
        let edc = edc_curve(
            &plan,
            &spec_l,
            &spec_r,
            n_fft,
            pre_samples(),
            probe.tail_len,
        );
        assert!(!edc.is_empty(), "alpha {alpha}: no late energy");
        let dt = 1.0 / FS;
        let crossing = |level: f64| -> Option<f64> {
            let idx = edc.iter().position(|&v| v <= level)?;
            if idx == 0 {
                return Some(0.0);
            }
            let (a, b) = (edc[idx - 1], edc[idx]);
            let frac = if (a - b).abs() > 1e-12 {
                (a - level) / (a - b)
            } else {
                0.0
            };
            Some((idx as f64 - 1.0 + frac) * dt)
        };
        eprintln!(
            "\n=== uniform alpha {alpha:.2}: Eyring {eyring_s:.3} s, tail {:.3} s, \
             V {volume:.0} m3, S {surface:.0} m2",
            probe.tail_len as f64 / FS
        );
        let mut prev: Option<(f64, f64)> = None;
        for level in [-5.0, -15.0, -25.0, -35.0, -45.0] {
            match crossing(level) {
                Some(t) => {
                    if let Some((l0, t0)) = prev {
                        let seg = 60.0 * (t - t0) / (l0 - level).abs();
                        eprintln!("  {level:6.1} dB at {t:8.4} s   segment RT60 {seg:.3} s");
                    } else {
                        eprintln!("  {level:6.1} dB at {t:8.4} s");
                    }
                    prev = Some((level, t));
                }
                None => eprintln!("  {level:6.1} dB beyond the window"),
            }
        }
        eprintln!(
            "  ISO T20 {:?} T30 {:?}",
            decay_time_between_levels(&edc, dt, -5.0, -25.0),
            decay_time_between_levels(&edc, dt, -5.0, -35.0),
        );
    }
}

/// Contract: every declared (preset, band) row renders its T30 within the
/// ISO 3382-1 JND (5%) of the declared value.
///
/// The declarative T60 envelope owns the late decay (`room.rs`,
/// `declarative_t60_envelopes`) and the production selector sizes the IR
/// window from the slowest declared band (`plus.rs`, `long_room_n_ir`), so the
/// measurement is a property of the preset's documented curve, not of a Monte
/// Carlo realization; one Preview feed per preset keeps it fast. Measured
/// 2026-12-05: 52/52 rows 0.974-1.016 (evidence
/// `target/agent-logs/room-rt60/gate-harness-green.log`). `MidBandOnly` presets
/// (control room, theater, wigmore) declare no per-band curve and are covered
/// by their own contracts.
///
/// `ABRAS_SABOTAGE_DECLARATIVE_T60=1` drops the declared band curve before the
/// render, restoring the ray-traced decay (48 of 52 rows outside the JND,
/// ratios up to 3.64x), so the contract must go red.
#[test]
fn declared_band_t30_is_within_the_iso_jnd() {
    let sabotage = matches!(
        std::env::var("ABRAS_SABOTAGE_DECLARATIVE_T60").as_deref(),
        Ok("1") | Ok("true")
    );
    let mut failures: Vec<String> = Vec::new();
    let mut rows = 0usize;
    for preset in ShoeboxPreset::ALL {
        let declared: Vec<(usize, f64)> = {
            let geom = RoomGeometry::from_shoebox_preset(preset);
            let Some(targets) = geom.targets.as_ref() else {
                continue;
            };
            targets
                .rt60_bands_s
                .iter()
                .enumerate()
                .filter_map(|(band, v)| v.map(|t| (band, t)))
                .collect()
        };
        if declared.is_empty() {
            continue;
        }
        let m = measure_preset(
            preset,
            RoomQuality::Preview,
            false,
            FeedMode::Single,
            1,
            0x5230_4F4D_0000_0001,
            sabotage,
        );
        for (band, d) in declared {
            rows += 1;
            let Some(t) = m.bands[band].median_t30_s() else {
                failures.push(format!(
                    "{} band {band} ({:.0} Hz): no observable T30",
                    preset.as_str(),
                    ROOM_BANDS_HZ[band]
                ));
                continue;
            };
            let ratio = t / d;
            eprintln!(
                "CONTRACT {:<14} band {band:2} {:7.0} Hz: T30 {t:8.4} s declared {d:8.4} s \
                 ratio {ratio:6.3}",
                preset.as_str(),
                ROOM_BANDS_HZ[band]
            );
            if (ratio - 1.0).abs() > 0.05 {
                failures.push(format!(
                    "{} band {band} ({:.0} Hz): T30 {t:.4} s vs declared {d:.4} s \
                     (ratio {ratio:.3})",
                    preset.as_str(),
                    ROOM_BANDS_HZ[band]
                ));
            }
        }
    }
    assert!(rows > 0, "no declared band rows found");
    assert!(
        failures.is_empty(),
        "{} declared (preset, band) rows outside the ISO 3382-1 5% JND:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Contract: Wigmore Hall publishes only an occupied mid-band T (1.5 s), so
/// the `MidBandOnly` path must render that mid band at its published value.
///
/// The design material table alone implies 1.268 s at 1 kHz (16% below the
/// published mid) and the ray-traced decay is 2.3-2.8x the table at every band
/// (seat-floor two-slope decay), so the preset renders the design table's
/// Eyring shape anchored to the published mid instead of the raw ray decay.
///
/// `ABRAS_SABOTAGE_DECLARATIVE_T60=1` drops the mid-anchored mode before the
/// render, restoring the ray-traced decay (measured 1.932 s, ratio 1.288), so
/// the contract must go red.
#[test]
fn wigmore_mid_band_t30_is_within_the_iso_jnd() {
    let sabotage = matches!(
        std::env::var("ABRAS_SABOTAGE_DECLARATIVE_T60").as_deref(),
        Ok("1") | Ok("true")
    );
    let m = measure_preset(
        ShoeboxPreset::WigmoreHall,
        RoomQuality::Preview,
        false,
        FeedMode::Single,
        1,
        0x5230_4F4D_0000_0002,
        sabotage,
    );
    let declared = 1.5_f64;
    let t = m.bands[ROOM_BAND_MID]
        .median_t30_s()
        .expect("Wigmore 1 kHz band must have an observable T30");
    let ratio = t / declared;
    eprintln!("WIGMORE 1 kHz T30 {t:.4} s vs published {declared:.1} s (ratio {ratio:.3})");
    assert!(
        (ratio - 1.0).abs() <= 0.05,
        "Wigmore 1 kHz T30 {t:.4} s is outside the ISO 3382-1 5% JND of the \
         published {declared:.1} s (ratio {ratio:.3})"
    );
}

/// Diagnostic: the Eyring design curve each preset's material table implies,
/// against its published mid target.
///
/// A `MidBandOnly` preset whose Eyring 1 kHz value matches its published
/// target, but whose ray render does not, has the same two-slope decay the
/// `EyringDesign` presets had before the declarative T60: the renderer is
/// sound, but the well-mixed Eyring model cannot describe a decay dominated
/// by an absorptive seat floor under hard plaster walls. A preset whose Eyring
/// value itself misses the target has a material-table/target mismatch
/// instead.
#[test]
#[ignore = "diagnostic: prints the Eyring design curve of every Tier-A preset"]
fn eyring_design_curve_diagnostic() {
    let atm = AtmosphereCfg::default();
    for preset in ShoeboxPreset::ALL {
        let geom = RoomGeometry::from_shoebox_preset(preset);
        let [l, w, h] = geom.dims_m;
        let v = l * w * h;
        let areas = [w * h, w * h, l * h, l * h, l * w, l * w];
        let s: f64 = areas.iter().sum();
        let eyring = geom.eyring_rt60_bands(&atm);
        let model = geom
            .targets
            .as_ref()
            .map(|t| match t.model {
                abras_core::room::Rt60Model::MidBandOnly => "MidBandOnly",
                abras_core::room::Rt60Model::EyringDesign => "EyringDesign",
            })
            .unwrap_or("none");
        eprintln!(
            "EYRING {:<14} {:<12} mid {:5.2} s  V {v:7.0} m3  S {s:7.0} m2  \
             1k {:6.3} s  ratio {:5.3}",
            preset.as_str(),
            model,
            geom.target_rt60_s,
            eyring[ROOM_BAND_MID],
            eyring[ROOM_BAND_MID] / geom.target_rt60_s,
        );
        eprintln!(
            "  bands {}",
            eyring
                .iter()
                .map(|t| format!("{t:.3}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let alphas: Vec<String> = (0..ROOM_BAND_COUNT)
            .map(|b| {
                let absorbed: f64 = areas
                    .iter()
                    .enumerate()
                    .map(|(i, a)| a * geom.walls[i].absorption[b])
                    .sum();
                format!("{:.3}", absorbed / s)
            })
            .collect();
        eprintln!("  alpha_bar {}", alphas.join(" "));
    }
}
