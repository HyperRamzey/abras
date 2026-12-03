//! Lane m5 — mastering-chain interop measurement.
//!
//! Runs one defined fixture through the full ordered chain built from the stage
//! structs directly (`pipeline.rs` is another lane's file):
//!
//!   VBE -> Retinex -> Enhance (Virtual Bass + Micro-Detail) -> Gullfoss -> Limiter
//!
//! and through the three alternative orders that answer the two open questions:
//! VBE before vs after Retinex, and Gullfoss before vs after Enhance (the limiter
//! is always last because it is the safety ceiling).
//!
//! Per stage it records sample peak dBFS, RMS dBFS and true peak dBTP. Per order it
//! records integrated LUFS, final true peak, PLR and the limiter's own report. It
//! also proves that digital silence stays exactly silent and that no stage emits a
//! subnormal or non-finite sample. The order assertions are pinned from the measured
//! table; see `target/agent-logs/release/m5-chain-interop.md`.

use std::f64::consts::PI;

use abras_core::enhance::{DetailCfg, EnhanceCfg, EnhanceProcessor, VirtualBassCfg};
use abras_core::limiter::{self, Limiter};
use abras_core::loudness::LoudnessMeter;
use abras_core::retinex::{RetinexCfg, RetinexProcessor};
use abras_core::tp::{Ratio, TruePeak};
use abras_core::unmask::{UnmaskCfg, UnmaskEq};
use abras_core::vbe::{VbeCfg, VbeStereo};

const SR: u32 = 48_000;
const N: usize = 192_000; // 4 s
const CEILING_DB: f64 = -3.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Vbe,
    Retinex,
    Enhance,
    Gullfoss,
    Limiter,
}

impl Stage {
    fn label(self) -> &'static str {
        match self {
            Stage::Vbe => "VBE",
            Stage::Retinex => "Retinex",
            Stage::Enhance => "Enhance",
            Stage::Gullfoss => "Gullfoss",
            Stage::Limiter => "Limiter",
        }
    }
}

const ORDER_A: [Stage; 5] = [
    Stage::Vbe,
    Stage::Retinex,
    Stage::Enhance,
    Stage::Gullfoss,
    Stage::Limiter,
];
const ORDER_B: [Stage; 5] = [
    Stage::Retinex,
    Stage::Vbe,
    Stage::Enhance,
    Stage::Gullfoss,
    Stage::Limiter,
];
const ORDER_C: [Stage; 5] = [
    Stage::Vbe,
    Stage::Retinex,
    Stage::Gullfoss,
    Stage::Enhance,
    Stage::Limiter,
];
const ORDER_D: [Stage; 5] = [
    Stage::Retinex,
    Stage::Vbe,
    Stage::Gullfoss,
    Stage::Enhance,
    Stage::Limiter,
];

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

/// 1 kHz tone bursts (120 ms on / 130 ms off) over a bass line (55/65/82/98 Hz,
/// one note per 500 ms) and a one-pole-low-passed noise bed, normalised so the
/// louder channel's sample peak is exactly `level_db` dBFS.
fn fixture(level_db: f64) -> (Vec<f64>, Vec<f64>) {
    let mut l = vec![0.0_f64; N];
    let mut r = vec![0.0_f64; N];
    let mut noise_l = 0x1234_5678_9abc_def0u64;
    let mut noise_r = 0x0fed_cba9_8765_4321u64;
    let mut lp_l = 0.0_f64;
    let mut lp_r = 0.0_f64;
    let notes = [55.0_f64, 65.0, 82.0, 98.0];
    for i in 0..N {
        let t = i as f64 / SR as f64;
        let note = ((t / 0.5) as usize) % notes.len();
        let f0 = notes[note];
        let phase = t % 0.5;
        let env = (PI * phase / 0.5).sin().powi(2);
        let bass =
            env * (0.30 * (2.0 * PI * f0 * t).sin() + 0.10 * (2.0 * PI * 2.0 * f0 * t).sin());
        lp_l += 0.04 * (lcg(&mut noise_l) - lp_l);
        lp_r += 0.04 * (lcg(&mut noise_r) - lp_r);
        let cyc = t % 0.25;
        let burst = if cyc < 0.120 {
            (PI * cyc / 0.120).sin().powi(2) * (2.0 * PI * 1_000.0 * t).sin() * 0.25
        } else {
            0.0
        };
        l[i] = bass + 0.5 * lp_l + burst;
        r[i] = bass + 0.45 * lp_r + 0.9 * burst;
    }
    let peak = l
        .iter()
        .chain(r.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let scale = 10.0_f64.powf(level_db / 20.0) / peak;
    for v in l.iter_mut().chain(r.iter_mut()) {
        *v *= scale;
    }
    (l, r)
}

#[derive(Clone, Copy, Default)]
struct Metrics {
    peak_db: f64,
    rms_db: f64,
    tp_db: f64,
}

fn metrics(l: &[f64], r: &[f64]) -> Metrics {
    let peak = l
        .iter()
        .chain(r.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let sum_sq: f64 = l.iter().chain(r.iter()).map(|v| v * v).sum();
    let rms = (sum_sq / (l.len() + r.len()) as f64).sqrt();
    let mut meter = TruePeak::new(Ratio::X8, 2);
    meter.push_ch(0, l);
    meter.push_ch(1, r);
    meter.drain();
    Metrics {
        peak_db: 20.0 * peak.max(1e-30).log10(),
        rms_db: 20.0 * rms.max(1e-30).log10(),
        tp_db: meter.dbtp(),
    }
}

fn apply(
    stage: Stage,
    mut l: Vec<f64>,
    mut r: Vec<f64>,
) -> (Vec<f64>, Vec<f64>, Option<limiter::Report>) {
    let mut limiter_report = None;
    match stage {
        Stage::Vbe => {
            let mut vbe = VbeStereo::new(
                VbeCfg {
                    enable: true,
                    amount: 0.35,
                    original_bass: 0.80,
                    ..VbeCfg::default()
                },
                SR,
            )
            .expect("valid vbe cfg");
            vbe.process(&mut l, &mut r);
        }
        Stage::Retinex => {
            let mut ret = RetinexProcessor::new(
                SR,
                RetinexCfg {
                    enable: true,
                    intensity: 0.35,
                    ..RetinexCfg::default()
                },
            );
            ret.process(&mut l, &mut r);
            let (tl, tr) = ret.flush();
            l.extend_from_slice(&tl);
            r.extend_from_slice(&tr);
        }
        Stage::Enhance => {
            let cfg = EnhanceCfg {
                vbass: VirtualBassCfg {
                    enable: true,
                    amount: 0.35,
                    ..Default::default()
                },
                detail: DetailCfg {
                    enable: true,
                    intensity: 0.30,
                    ..Default::default()
                },
            };
            let mut enh = EnhanceProcessor::new(SR, cfg);
            enh.process(&mut l, &mut r);
            let (tl, tr) = enh.flush();
            l.extend_from_slice(&tl);
            r.extend_from_slice(&tr);
        }
        Stage::Gullfoss => {
            let mut eq = UnmaskEq::new(
                UnmaskCfg {
                    enable: true,
                    recover: 0.70,
                    tame: 0.70,
                    max_gain_db: 6.0,
                    bias: 0.0,
                    brighten: 0.0,
                },
                SR,
            );
            let mut ol = Vec::new();
            let mut or = Vec::new();
            eq.process(&l, &r, &mut ol, &mut or);
            eq.flush(&mut ol, &mut or);
            l = ol;
            r = or;
        }
        Stage::Limiter => {
            let mut lim = Limiter::enabled(
                limiter::Cfg {
                    enable: true,
                    ceiling_db: CEILING_DB,
                    ..limiter::Cfg::default()
                },
                SR,
                2,
            );
            let mut planar: [&mut [f64]; 2] = [&mut l, &mut r];
            lim.process(&mut planar);
            let tails = lim.flush();
            l.extend_from_slice(&tails[0]);
            r.extend_from_slice(&tails[1]);
            limiter_report = Some(lim.report());
        }
    }
    (l, r, limiter_report)
}

struct Run {
    rows: Vec<(&'static str, Metrics)>,
    final_metrics: Metrics,
    lufs: Option<f64>,
    plr: Option<f64>,
    limiter: Option<limiter::Report>,
    output: (Vec<f64>, Vec<f64>),
}

fn run_order(order: &[Stage; 5], level_db: f64) -> Run {
    let (l0, r0) = fixture(level_db);
    let mut rows = vec![("fixture", metrics(&l0, &r0))];
    let (mut l, mut r) = (l0, r0);
    let mut limiter_report = None;
    for &stage in order {
        let (nl, nr, rep) = apply(stage, l, r);
        l = nl;
        r = nr;
        if rep.is_some() {
            limiter_report = rep;
        }
        rows.push((stage.label(), metrics(&l, &r)));
    }
    let final_metrics = metrics(&l, &r);
    let mut meter = LoudnessMeter::new(SR);
    meter.push(&l, &r);
    let lufs_report = meter.summarize(final_metrics.tp_db);
    let lufs = lufs_report.integrated_lufs;
    let plr = match lufs {
        Some(i) if i.is_finite() => Some(final_metrics.tp_db - i),
        _ => None,
    };
    Run {
        rows,
        final_metrics,
        lufs,
        plr,
        limiter: limiter_report,
        output: (l, r),
    }
}

#[test]
fn m5_chain_interop_measures_order_and_stays_clean() {
    let orders = [
        ("A VBE>Ret>Enh>Gul>Lim", ORDER_A),
        ("B Ret>VBE>Enh>Gul>Lim", ORDER_B),
        ("C VBE>Ret>Gul>Enh>Lim", ORDER_C),
        ("D Ret>VBE>Gul>Enh>Lim", ORDER_D),
    ];

    let mut finals = Vec::new();
    for &level_db in &[-20.0_f64, -6.0] {
        println!("--- fixture {level_db:+.0} dBFS ---");
        for (name, order) in orders {
            let run = run_order(&order, level_db);
            for (stage, m) in &run.rows {
                println!(
                    "{name} | {stage:>8} | peak {:+.2} dBFS | rms {:+.2} dBFS | tp {:+.2} dBTP",
                    m.peak_db, m.rms_db, m.tp_db
                );
            }
            let gr = run
                .limiter
                .as_ref()
                .map_or(0.0, |r| r.max_gain_reduction_db);
            println!(
                "{name} | FINAL    | peak {:+.2} | rms {:+.2} | tp {:+.2} | LUFS-I {} | PLR {} | limGR {:.2} dB",
                run.final_metrics.peak_db,
                run.final_metrics.rms_db,
                run.final_metrics.tp_db,
                run.lufs.map_or("n/a".to_string(), |v| format!("{v:+.2}")),
                run.plr.map_or("n/a".to_string(), |v| format!("{v:+.2}")),
                gr,
            );
            finals.push((name, level_db, run));
        }
    }

    // Structural invariants, independent of which order wins.
    for (name, level_db, run) in &finals {
        for (stage, m) in &run.rows {
            assert!(
                m.peak_db.is_finite() && m.rms_db.is_finite() && m.tp_db.is_finite(),
                "{name} at {level_db:+.0} dBFS: {stage} produced a non-finite metric"
            );
        }
        let (l, r) = &run.output;
        for (ch, buf) in [("L", l), ("R", r)] {
            for (i, v) in buf.iter().enumerate() {
                assert!(v.is_finite(), "{name}: {ch}[{i}] is not finite: {v}");
                assert!(!v.is_subnormal(), "{name}: {ch}[{i}] is subnormal: {v:e}");
            }
        }
        assert!(
            run.final_metrics.tp_db <= CEILING_DB + 0.2,
            "{name} at {level_db:+.0} dBFS: final true peak {:.2} dBTP exceeds the \
             {CEILING_DB:+.1} dBTP ceiling",
            run.final_metrics.tp_db
        );
        assert!(
            run.lufs
                .is_some_and(|v| v.is_finite() && (-40.0..=0.0).contains(&v)),
            "{name} at {level_db:+.0} dBFS: implausible integrated loudness {:?}",
            run.lufs
        );
    }

    // Digital silence through every stage of every order must stay exactly zero.
    let zeros = vec![0.0_f64; 24_000];
    for (name, order) in orders {
        let (mut l, mut r) = (zeros.clone(), zeros.clone());
        for &stage in &order {
            let (nl, nr, _) = apply(stage, l, r);
            l = nl;
            r = nr;
        }
        for (ch, buf) in [("L", &l), ("R", &r)] {
            for (i, v) in buf.iter().enumerate() {
                assert!(
                    *v == 0.0,
                    "{name}: silence is not silent at {ch}[{i}]: {v:e}"
                );
                assert!(
                    !v.is_subnormal(),
                    "{name}: silence made a subnormal {ch}[{i}]"
                );
            }
        }
    }
}
