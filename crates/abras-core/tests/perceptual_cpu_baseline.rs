//! CPU baselines for the three held-out perceptual stages (W2-B/W2-C closure).
//!
//! `vbe`, `retinex` and `unmask` stay on the CPU this wave: their sample loops
//! are serial per-channel feedback chains and their band models need
//! correctly-rounded libm (`exp`/`log`/`log10`/`pow`), which libdevice expands
//! to contracted DFMA and therefore cannot pass the zero-FMA module audit.
//! These ignored benches record what the production CPU path actually costs,
//! so the inventory/ledger entry is a measurement rather than an estimate.
//!
//! Run (10 s of stereo 48 kHz program, best of 5, fresh processor per pass):
//!
//! ```text
//! cargo test --release -p abras-core --test perceptual_cpu_baseline -- --ignored --nocapture
//! ```

use std::time::Instant;

use abras_core::retinex::{RetinexCfg, RetinexProcessor};
use abras_core::unmask::{UnmaskCfg, UnmaskEq};
use abras_core::vbe::{VbeCfg, VbeStereo};

const FS: u32 = 48_000;
const SECONDS: usize = 10;
const BLOCK: usize = 480; // 10 ms at 48 kHz, the production block shape

/// Deterministic stereo program material: two tones per channel plus a quiet
/// HF bed, so every band model sees signal and the dynamics are not at rest.
fn program() -> (Vec<f64>, Vec<f64>) {
    let n = FS as usize * SECONDS;
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / FS as f64;
        let tau = std::f64::consts::TAU;
        l.push(
            0.10 * (tau * 440.0 * t).sin()
                + 0.02 * (tau * 1370.0 * t).sin()
                + 0.005 * (tau * 6100.0 * t).sin(),
        );
        r.push(
            0.10 * (tau * 523.25 * t).sin()
                + 0.02 * (tau * 1370.0 * t).sin()
                + 0.005 * (tau * 7300.0 * t).sin(),
        );
    }
    (l, r)
}

fn report(name: &str, best_ms: f64) {
    let audio_ms = (SECONDS * 1000) as f64;
    println!(
        "{name} cpu baseline: {best_ms:.2} ms for {SECONDS} s stereo @ {FS} Hz \
         ({:.1}x realtime, {:.2} ns/sample)",
        audio_ms / best_ms,
        best_ms * 1e6 / (SECONDS * FS as usize) as f64
    );
}

#[test]
#[ignore = "CPU baseline measurement; run with --ignored --nocapture"]
fn bench_vbe_cpu_stage() {
    let (l, r) = program();
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let cfg = VbeCfg {
            enable: true,
            ..VbeCfg::default()
        };
        let mut vbe = VbeStereo::new(cfg, FS).expect("valid vbe cfg");
        let (mut bl, mut br) = (l.clone(), r.clone());
        let t = Instant::now();
        for (cl, cr) in bl.chunks_mut(BLOCK).zip(br.chunks_mut(BLOCK)) {
            vbe.process(cl, cr);
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box((&bl, &br));
    }
    report("vbe", best);
}

#[test]
#[ignore = "CPU baseline measurement; run with --ignored --nocapture"]
fn bench_retinex_cpu_stage() {
    let (l, r) = program();
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let cfg = RetinexCfg {
            enable: true,
            ..RetinexCfg::default()
        };
        let mut rx = RetinexProcessor::new(FS, cfg);
        let (mut bl, mut br) = (l.clone(), r.clone());
        let t = Instant::now();
        for (cl, cr) in bl.chunks_mut(BLOCK).zip(br.chunks_mut(BLOCK)) {
            rx.process(cl, cr);
        }
        let _ = rx.flush();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box((&bl, &br));
    }
    report("retinex", best);
}

#[test]
#[ignore = "CPU baseline measurement; run with --ignored --nocapture"]
fn bench_unmask_cpu_stage() {
    let (l, r) = program();
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let cfg = UnmaskCfg {
            enable: true,
            ..UnmaskCfg::default()
        };
        let mut eq = UnmaskEq::new(cfg, FS);
        let mut out_l = Vec::with_capacity(l.len());
        let mut out_r = Vec::with_capacity(r.len());
        let t = Instant::now();
        for (cl, cr) in l.chunks(BLOCK).zip(r.chunks(BLOCK)) {
            eq.process(cl, cr, &mut out_l, &mut out_r);
        }
        eq.flush(&mut out_l, &mut out_r);
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box((&out_l, &out_r));
    }
    report("unmask", best);
}
