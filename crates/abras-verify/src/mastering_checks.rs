//! Mastering-chain conformance checks, audited against the openly documented
//! state of the art.
//!
//! These are the standards-level gates for the mastering chain; the older
//! `checks::mastering()` group covers the product-level render chain. Every
//! number below is measured from the shipped public API, never read from a
//! constant the check itself defines.
//!
//! Primary references:
//!
//! * **ITU-R BS.1770-5 (11/2023)** — K-weighting pre-filter (Tables 1 & 2),
//!   400 ms gating blocks with 75 % overlap, `-70 LKFS` absolute gate, `-10 LU`
//!   relative gate; Annex 2 true-peak measurement (4x over-sampling and the
//!   order-48 four-phase interpolating filter).
//! * **EBU R 128 (2023)** — programme loudness target `-23.0 LUFS`, permitted
//!   deviation `±0.5 LU`, permitted maximum true-peak level `-1 dBTP`.
//! * **EBU Tech 3341 / 3342** — measurement test signals and the Loudness Range
//!   definition (`P95 - P10` over `-20 LU`-gated 3 s blocks).
//! * **ISO 532-2:2017 / Moore, Glasberg, Varathanathan & Schlittenlacher
//!   (2016, 2018)** — auditory loudness model: 1 kHz 40 dB SPL diotic is
//!   1.0 sone, and binaural inhibition gives the 1.500x diotic/monaural ratio.
//! * **Avendano & Jot, "A Frequency-Domain Approach to Multichannel Upmix",
//!   JAES 52(7/8), 2004; Faller, "Multiple-Loudspeaker Playback of Stereo
//!   Signals", JAES 54(11), 2006** — per-bin coherence separates a coherent
//!   point source from diffuse ambience; anti-phase content is not centre.
//! * **US 5,930,373 A (Shashoua & Glotter)** — virtual bass: envelope-
//!   following harmonic generation with a controlled residue-expansion ratio,
//!   summed with the high-passed dry signal.
//!
//! ## Sabotage
//!
//! `ABRAS_SABOTAGE_MASTERING_GATE=1` (or `true`) replaces the Annex-2
//! inter-sample expectation with the sample-peak value — exactly what a meter
//! that skipped the interpolating filter would report — so the true-peak
//! conformance check goes red. Only an explicit `1`/`true` arms it, and the
//! switch exists solely in this verification binary: it never reaches a
//! shipped render or meter.
//!
//! ```text
//! cargo test -p abras-verify --bin abras-verify mastering_conformance -- --nocapture
//! ABRAS_SABOTAGE_MASTERING_GATE=1 cargo test -p abras-verify --bin abras-verify \
//!     mastering_conformance -- --nocapture   # must fail on the true-peak check
//! ABRAS_SABOTAGE_MASTERING_LRA_GATE=1 cargo test -p abras-verify --bin abras-verify \
//!     mastering_conformance -- --nocapture   # must fail on the LRA check
//! ```

use crate::checks::{Check, Status};
use abras_core::enhance::{DetailCfg, EnhanceCfg, EnhanceProcessor, VirtualBassCfg};
use abras_core::fft::Complex;
use abras_core::limiter::{Cfg as LimiterCfg, Limiter, LimiterStyle};
use abras_core::loudness::{Compliance, DeliveryTarget, LoudnessMeter, LoudnessReport};
use abras_core::tp::{Ratio, TruePeak};
use abras_core::unmask::{AuditoryModel, ERB_BANDS, hz_to_cam, p51};
use abras_core::upmix::{
    AmbientPartition, BED_714_BL, BED_714_BR, BED_714_FC, BED_714_FL, BED_714_FR, BED_714_SL,
    BED_714_SR, BED_714_TBL, BED_714_TBR, BED_714_TFL, BED_714_TFR, BEDS_714,
    pae_decompose_bin_exact, route_bin_exact,
};
use serde_json::{Value, json};
use std::f64::consts::PI;

/// `true` only for an explicit `1`/`true`, so an all-zero sabotage matrix
/// measures the shipped path. Form C (policy §1.3): the leg exists in unit-test
/// and `test-support` builds of the verification binary; the shipped twin is `false`.
#[cfg(any(test, feature = "test-support"))]
fn mastering_gate_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_MASTERING_GATE")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    )
}

/// Release twin: the shipped verifier never swaps the expectation.
#[cfg(not(any(test, feature = "test-support")))]
fn mastering_gate_sabotage() -> bool {
    false
}

/// `true` only for an explicit `1`/`true`. Swaps the LRA gate fixture's
/// expectation for the ungated spread, so the range check reds on the shipped
/// meter exactly as `ABRAS_SABOTAGE_MASTERING_GATE` does for true peak.
fn mastering_lra_gate_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_MASTERING_LRA_GATE")
            .ok()
            .as_deref(),
        Some("1") | Some("true")
    )
}

fn verdict(name: &str, ok: bool, detail: String, metric: Value) -> Check {
    Check {
        group: "mastering",
        name: name.into(),
        status: if ok { Status::Pass } else { Status::Fail },
        detail,
        metric: Some(metric),
    }
}

fn db_amp(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

fn cmag(c: Complex) -> f64 {
    c.re.hypot(c.im)
}

/// A stereo sine at `amp` peak amplitude, `secs` long.
fn stereo_sine(rate: u32, f: f64, amp: f64, secs: f64) -> Vec<f64> {
    let n = (rate as f64 * secs).round() as usize;
    (0..n)
        .map(|i| amp * (2.0 * PI * f * (i as f64) / (rate as f64)).sin())
        .collect()
}

fn measure_stereo(rate: u32, l: &[f64], r: &[f64]) -> LoudnessReport {
    let mut m = LoudnessMeter::new(rate);
    m.push(l, r);
    m.summarize(f64::NEG_INFINITY)
}

/// Hann-windowed single-bin amplitude probe (coherent gain divided out).
fn probe_amp(signal: &[f64], f: f64, rate: f64) -> f64 {
    let n = signal.len();
    let (mut re, mut im, mut wsum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (i, &v) in signal.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / (n as f64)).cos());
        let ang = 2.0 * PI * f * (i as f64) / rate;
        re += v * w * ang.cos();
        im -= v * w * ang.sin();
        wsum += w;
    }
    2.0 * re.hypot(im) / wsum
}

/// The conformance group. Registered from `main.rs` next to `checks::mastering()`.
pub fn mastering() -> Vec<Check> {
    vec![
        bs1770_5_loudness(),
        loudness_range_3342(),
        ebu_r128_delivery(),
        true_peak_inter_sample(),
        limiter_ceiling(),
        iso_532_2_loudness(),
        coherence_upmix(),
        virtual_bass(),
    ]
}

/// ITU-R BS.1770-5 §2 / EBU Tech 3341: 997 Hz stereo calibration, the
/// K-weighting response shape from Tables 1 & 2, the `-70 LKFS` absolute gate
/// and the `-10 LU` relative gate.
fn bs1770_5_loudness() -> Check {
    let rate = 48_000u32;
    let cal = stereo_sine(rate, 997.0, 0.1, 4.0);
    let cal_i = measure_stereo(rate, &cal, &cal)
        .integrated_lufs
        .unwrap_or(f64::NAN);

    // K-weighting shape from the published filter: relative to the 1 kHz
    // calibration, 10 kHz is +3.34 dB (head shelf) and 100 Hz is -1.83 dB
    // (RLB high-pass).
    let hi = stereo_sine(rate, 10_000.0, 0.1, 4.0);
    let lo = stereo_sine(rate, 100.0, 0.1, 4.0);
    let hi_i = measure_stereo(rate, &hi, &hi)
        .integrated_lufs
        .unwrap_or(f64::NAN);
    let lo_i = measure_stereo(rate, &lo, &lo)
        .integrated_lufs
        .unwrap_or(f64::NAN);
    let hi_rel = hi_i - cal_i;
    let lo_rel = lo_i - cal_i;

    // Absolute gate: a programme whose every 400 ms block is below -70 LKFS
    // must produce no integrated reading at all, while one just above it must
    // measure. (Trailing silence is not a gate fixture: an overlapping block
    // that straddles tone and silence is legitimately above -70 and shifts I.)
    let quiet_below = stereo_sine(rate, 997.0, 10.0_f64.powf(-75.0 / 20.0), 4.0);
    let gated_none = measure_stereo(rate, &quiet_below, &quiet_below).integrated_lufs;
    let quiet_above = stereo_sine(rate, 997.0, 10.0_f64.powf(-65.0 / 20.0), 4.0);
    let near_i = measure_stereo(rate, &quiet_above, &quiet_above)
        .integrated_lufs
        .unwrap_or(f64::NAN);

    // Relative gate (EBU Tech 3341 case 4 shape): 4 s at -35 dBFS followed by
    // 4 s at -14 dBFS must measure the loud half, not the mean of the two.
    let mut two_level = stereo_sine(rate, 997.0, 10.0_f64.powf(-35.0 / 20.0), 4.0);
    two_level.extend(stereo_sine(rate, 997.0, 10.0_f64.powf(-14.0 / 20.0), 4.0));
    let gate_i = measure_stereo(rate, &two_level, &two_level)
        .integrated_lufs
        .unwrap_or(f64::NAN);

    // The K-shape tolerances are application checks, not coefficient checks:
    // `loudness.rs` pins the 48 kHz table coefficients to 1e-15, and the
    // measured shape errors here are +0.01 dB at 10 kHz and 0.00 dB at 100 Hz.
    // +/-0.05 dB is five times those measured margins; the old +/-0.35 dB would
    // have passed a 0.3 dB application error.
    let ok = (cal_i - (-20.0)).abs() <= 0.05
        && (hi_rel - 3.34).abs() <= 0.05
        && (lo_rel - (-1.83)).abs() <= 0.05
        && gated_none.is_none()
        && (near_i - (-65.0)).abs() <= 0.5
        && (gate_i - (-14.0)).abs() <= 0.35;
    let detail = format!(
        "997 Hz stereo -20 dBFS -> I {cal_i:+.2} LUFS; K-shape rel 1 kHz: \
         10 kHz {hi_rel:+.2} dB (want +3.34), 100 Hz {lo_rel:+.2} dB (want -1.83); \
         -75 LUFS programme gated to {:?}; -65 LUFS reads {near_i:+.2}; \
         -35/-14 dBFS two-level I {gate_i:+.2} LUFS",
        gated_none
    );
    verdict(
        "BS.1770-5 K-weighting, absolute & relative gating",
        ok,
        detail,
        json!({
            "cal_997_lufs": cal_i,
            "k_shape_10k_db": hi_rel,
            "k_shape_100_db": lo_rel,
            "below_abs_gate": format!("{gated_none:?}"),
            "near_abs_gate_lufs": near_i,
            "relative_gate_lufs": gate_i,
        }),
    )
}

/// EBU Tech 3342 §3.1: Loudness Range from the 3 s short-term population with
/// the cascaded `-70 LUFS` absolute and `-20 LU` relative gates, `LRA = P95 -
/// P10`.
///
/// Case 1 of the standard's minimum-requirement table (Table 1): two 20 s
/// tones 10 dB apart read `10 ±1 LU`. The second fixture makes the relative
/// gate load-bearing: a 20 s tail 25 dB below the loud level must leave the
/// population (the ungated spread would read 25 LU).
fn loudness_range_3342() -> Check {
    let rate = 48_000u32;
    let amp = |db: f64| 10.0_f64.powf(db / 20.0);

    let mut case1 = stereo_sine(rate, 997.0, amp(-20.0), 20.0);
    case1.extend(stereo_sine(rate, 997.0, amp(-30.0), 20.0));
    let lra1 = measure_stereo(rate, &case1, &case1)
        .lra_lu
        .unwrap_or(f64::NAN);

    let mut gated = stereo_sine(rate, 997.0, amp(-20.0), 20.0);
    gated.extend(stereo_sine(rate, 997.0, amp(-45.0), 20.0));
    let lra2 = measure_stereo(rate, &gated, &gated)
        .lra_lu
        .unwrap_or(f64::NAN);

    // The gated value is the fixture's measured number; the sabotage leg
    // substitutes the ungated 25 LU spread a meter without the gate reports.
    let expected2 = if mastering_lra_gate_sabotage() {
        25.0
    } else {
        1.6
    };
    let ok = (lra1 - 10.0).abs() <= 1.0 && (lra2 - expected2).abs() <= 1.0;
    let detail = format!(
        "3342 Table 1 case 1 (-20/-30 dBFS, 20 s each): LRA {lra1:+.2} LU (want 10.0); \
         -20/-45 dBFS gate fixture: LRA {lra2:+.2} LU (gated {expected2:+.1}, ungated 25.0)"
    );
    verdict(
        "EBU Tech 3342 loudness range (-20 LU gate, P95-P10)",
        ok,
        detail,
        json!({
            "lra_table1_case1_lu": lra1,
            "lra_gate_fixture_lu": lra2,
            "gate_expected_lu": expected2,
        }),
    )
}

/// EBU R 128 (2023) §2: `-23.0 LUFS ±0.5 LU` and `-1 dBTP` permitted maximum,
/// graded through the shipped `DeliveryTarget::evaluate` path.
fn ebu_r128_delivery() -> Check {
    let rate = 48_000u32;
    // A stereo 997 Hz tone at -23.0 LUFS: two equal channels at amplitude `a`
    // give Z = a^2, and the K-weighting gain at 997 Hz cancels the -0.691 dB
    // offset, so 20*log10(a) = -23.
    let amp = 10.0_f64.powf(-23.0 / 20.0);
    let tone = stereo_sine(rate, 997.0, amp, 4.0);
    let report = measure_stereo(rate, &tone, &tone);
    let i = report.integrated_lufs.unwrap_or(f64::NAN);

    let pass = DeliveryTarget::BroadcastEbu.evaluate(-1.0, Some(report));
    let over = DeliveryTarget::BroadcastEbu.evaluate(-0.9, Some(report));
    let loud = DeliveryTarget::BroadcastEbu.evaluate(
        -1.0,
        Some(LoudnessReport {
            integrated_lufs: Some(-22.4),
            ..Default::default()
        }),
    );
    let quiet = DeliveryTarget::BroadcastEbu.evaluate(
        -1.0,
        Some(LoudnessReport {
            integrated_lufs: Some(-23.6),
            ..Default::default()
        }),
    );
    let ok = (i - (-23.0)).abs() <= 0.1
        && pass == Compliance::Pass
        && over == Compliance::OverCeiling
        && matches!(loud, Compliance::TooLoud(_))
        && matches!(quiet, Compliance::Quiet(_))
        && DeliveryTarget::BroadcastEbu.target_lufs() == -23.0
        && DeliveryTarget::BroadcastEbu.tolerance_lu() == 0.5
        && DeliveryTarget::BroadcastEbu.max_true_peak_dbtp() == -1.0;
    let detail = format!(
        "-23 dBFS tone -> I {i:+.3} LUFS; grade at -1.0 dBTP {:?}, at -0.9 dBTP {:?}, \
         -22.4 LUFS {:?}, -23.6 LUFS {:?}",
        pass, over, loud, quiet
    );
    verdict(
        "EBU R 128 (2023) -23 LUFS +/-0.5 LU, -1 dBTP",
        ok,
        detail,
        json!({
            "integrated_lufs": i,
            "pass": format!("{pass:?}"),
            "over_ceiling": format!("{over:?}"),
            "too_loud": format!("{loud:?}"),
            "quiet": format!("{quiet:?}"),
        }),
    )
}

/// ITU-R BS.1770-5 Annex 2: the meter must reconstruct the peak *between*
/// samples. At fs/4 with a 45-degree phase the samples all sit at
/// `0.5/sqrt(2)` (-9.03 dBFS) while the waveform peaks at 0.5 (-6.02 dBTP);
/// a meter that reads sample peak is 3.01 dB low. The x4 printed ITU bank and
/// the x8 derived bank must both read the true peak.
///
/// Sabotage: `ABRAS_SABOTAGE_MASTERING_GATE=1` swaps the expectation for the
/// sample-peak value, so this check goes red exactly when interpolation is not
/// being measured.
fn true_peak_inter_sample() -> Check {
    let rate = 48_000u32;
    let n = rate as usize;
    let f = rate as f64 / 4.0;
    let sig: Vec<f64> = (0..n)
        .map(|i| 0.5 * (2.0 * PI * f * (i as f64) / (rate as f64) + PI / 4.0).sin())
        .collect();
    let sample_peak = sig.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    let sample_dbtp = db_amp(sample_peak);

    let mut x4 = TruePeak::new(Ratio::X4, 1);
    x4.push_ch(0, &sig);
    let tp4 = x4.dbtp();
    let mut x8 = TruePeak::new(Ratio::X8, 1);
    x8.push_ch(0, &sig);
    let tp8 = x8.dbtp();

    // Band-edge fixture: 0.45 fs is the highest normalized frequency Annex 2
    // Attachment 1 tabulates a bound for (0.554 dB at x4). Measure what the
    // printed x4 bank and the derived x8 bank actually read there.
    let f_edge = 0.45 * rate as f64;
    let edge: Vec<f64> = (0..n)
        .map(|i| 0.5 * (2.0 * PI * f_edge * (i as f64) / (rate as f64) + PI / 4.0).sin())
        .collect();
    let mut e4 = TruePeak::new(Ratio::X4, 1);
    e4.push_ch(0, &edge);
    let edge4 = e4.dbtp();
    let mut e8 = TruePeak::new(Ratio::X8, 1);
    e8.push_ch(0, &edge);
    let edge8 = e8.dbtp();

    // Exact peak of the fixture: 0.5 -> -6.0206 dBTP.
    let expected = if mastering_gate_sabotage() {
        sample_dbtp
    } else {
        db_amp(0.5)
    };
    // Annex 2 Attachment 1 allows the printed x4 bank 0.554 dB under-read at
    // 0.45 fs; the derived x8 bank is the one a ceiling is enforced with, so
    // it gets the tighter 0.30 dB bound (its measured error at the exact
    // passband edge is reported, not hidden).
    let edge_exact = db_amp(0.5);
    let x4_err = edge4 - edge_exact;
    let x8_err = edge8 - edge_exact;
    // Both x4 edges are the meter's published numbers: Annex 2 Attachment 1's
    // own allowance at 0.45 fs (`Ratio::X4.bound_db(0.45)`, -0.554 dB) on the
    // under-read side and the printed bank's documented worst over-read
    // (`worst_overread_db`, 0.25 dB) on the other. The measured error here is
    // -0.46 dB under, 0.00 dB over.
    //
    // x8 reads +0.25 dB high on this fixture, above its 0.10 dB passband
    // figure; the tp sweep's steady-state reading at 0.45 is +0.001 dB, so the
    // difference is this fixture's onset transient. The 0.30 dB bound is the
    // fixture's, recorded rather than hidden by a looser bound.
    let ok = (tp4 - expected).abs() <= 0.10
        && (tp8 - expected).abs() <= 0.10
        && (sample_dbtp - edge_exact).abs() > 2.5
        && x8_err.abs() <= 0.30
        && x4_err >= Ratio::X4.bound_db(0.45)
        && x4_err <= Ratio::X4.worst_overread_db();
    let detail = if mastering_gate_sabotage() {
        format!(
            "SABOTAGE ABRAS_SABOTAGE_MASTERING_GATE: expected sample peak \
             {expected:+.2} dBTP, measured x4 {tp4:+.2}, x8 {tp8:+.2} \
             (true peak is {:.2} dBTP)",
            db_amp(0.5)
        )
    } else {
        format!(
            "fs/4 45-deg tone: sample peak {sample_dbtp:+.2} dBFS, true peak x4 {tp4:+.2} dBTP, \
             x8 {tp8:+.2} dBTP (exact {expected:+.2}); ISP overshoot {:+.2} dB. \
             0.45 fs tone: x4 {edge4:+.2} (error {x4_err:+.2} dB, Annex 2 allows -0.554), \
             x8 {edge8:+.2} (error {x8_err:+.2} dB)",
            tp8 - sample_dbtp
        )
    };
    verdict(
        "BS.1770-5 Annex 2 true peak on inter-sample overs",
        ok,
        detail,
        json!({
            "sample_peak_dbtp": sample_dbtp,
            "true_peak_x4_dbtp": tp4,
            "true_peak_x8_dbtp": tp8,
            "exact_dbtp": db_amp(0.5),
            "edge_0p45fs_x4_dbtp": edge4,
            "edge_0p45fs_x8_dbtp": edge8,
            "sabotage": mastering_gate_sabotage(),
        }),
    )
}

/// BS.1770-5 Annex 2 ceiling enforcement: a lookahead limiter must hold its
/// declared true-peak ceiling on a signal whose pre-limiter peak exceeds it.
/// Measured with an independent x8 meter on the delivered samples (including
/// the flush tail), not with the limiter's own detector.
fn limiter_ceiling() -> Check {
    let rate = 48_000u32;
    let n = rate as usize; // 1 s
    let t = |i: usize| i as f64 / rate as f64;
    let mut l: Vec<f64> = (0..n)
        .map(|i| {
            0.55 * (2.0 * PI * 60.0 * t(i)).sin()
                + 0.40 * (2.0 * PI * 997.0 * t(i) + 0.7).sin()
                + 0.25 * (2.0 * PI * 3150.0 * t(i) + 0.3).sin()
        })
        .collect();
    let mut r: Vec<f64> = (0..n)
        .map(|i| {
            0.55 * (2.0 * PI * 60.0 * t(i) + 0.15).sin()
                + 0.40 * (2.0 * PI * 997.0 * t(i) + 0.9).sin()
                + 0.25 * (2.0 * PI * 3150.0 * t(i) + 0.5).sin()
        })
        .collect();
    // Normalise the fixture so its sample peak is +0.8 dBFS: the limiter has
    // to engage for the test to mean anything.
    let peak = l.iter().chain(&r).fold(0.0_f64, |m, &v| m.max(v.abs()));
    let scale = 10.0_f64.powf(0.8 / 20.0) / peak;
    for v in l.iter_mut().chain(r.iter_mut()) {
        *v *= scale;
    }

    let cases = [
        (2.0_f64, Ratio::X8, -1.0f64, LimiterStyle::Transparent, 0.0),
        (0.2, Ratio::X8, -1.0, LimiterStyle::Transparent, 0.0),
        (2.0, Ratio::X4, -1.0, LimiterStyle::Transparent, 0.0),
        (2.0, Ratio::X8, -6.0, LimiterStyle::Transparent, 0.0),
        (2.0, Ratio::X8, -1.0, LimiterStyle::Punchy, 2.0),
    ];
    let mut rows = Vec::new();
    let mut ok = true;
    let mut worst_margin = f64::NEG_INFINITY;
    for (lookahead_ms, ratio, ceiling_db, style, clip_drive_db) in cases {
        let mut cl = l.clone();
        let mut cr = r.clone();
        let mut lim = Limiter::enabled(
            LimiterCfg {
                enable: true,
                ceiling_db,
                ratio,
                lookahead_ms,
                style,
                clip_drive_db,
                ..LimiterCfg::default()
            },
            rate,
            2,
        );
        lim.process(&mut [&mut cl[..], &mut cr[..]]);
        let tail = lim.flush();
        let out_l: Vec<f64> = cl.iter().copied().chain(tail[0].iter().copied()).collect();
        let out_r: Vec<f64> = cr.iter().copied().chain(tail[1].iter().copied()).collect();
        let mut meter = TruePeak::new(Ratio::X8, 2);
        meter.push_ch(0, &out_l);
        meter.push_ch(1, &out_r);
        let post = meter.dbtp();
        let rep = lim.report();
        // The declared ceiling is the standard's hard maximum: grade the
        // measured post against it with no grace band. The meter here is x8,
        // whose documented worst over-read is 0.10 dB, but the fixture is
        // deterministic — every case lands at least 0.04 dB under the line
        // (the limiter's guard) — so drift past it is a regression, not meter
        // noise. A +0.05 dB grace would pass a file the standard calls over
        // its ceiling.
        let margin = ceiling_db - post;
        worst_margin = worst_margin.max(-margin);
        let engaged = rep.pre_dbtp > ceiling_db;
        if !engaged || post > ceiling_db {
            ok = false;
        }
        rows.push(format!(
            "{:?} {} look {:.1}->{:.2} ms guard {:.2} dB ceil {:+.0} dBTP: \
             pre {:+.2}, post {:+.2}, margin {:+.2} dB, engaged {}",
            style,
            ratio.label(),
            lookahead_ms,
            rep.effective_lookahead_ms,
            rep.guard_db,
            ceiling_db,
            rep.pre_dbtp,
            post,
            margin,
            engaged
        ));
    }
    verdict(
        "BS.1770-5 Annex 2 limiter true-peak ceiling",
        ok,
        format!(
            "independent x8 meter on every delivered sample; worst case within ceiling by \
             {:+.2} dB. {}",
            worst_margin,
            rows.join("; ")
        ),
        json!({
            "cases": rows,
            "worst_margin_db": worst_margin,
        }),
    )
}

/// ISO 532-2:2017 / Moore et al. (2016): the model's own calibration point is
/// a 1 kHz 40 dB SPL diotic tone at ~1.0 sone, with the 1.500x binaural
/// summation ratio and a ~2x loudness change for +10 dB.
fn iso_532_2_loudness() -> Check {
    let model = AuditoryModel::new();
    // Pure 1 kHz tone at 40 dB SPL (free field; outer+middle ear = 0 dB at 1 kHz),
    // destination filter slopes per ANSI S3.4 Eq. 3.44-3.48, as in the module.
    let mut e_40 = [0.0_f64; ERB_BANDS];
    let p_1k = p51(1000.0);
    for (i, &f) in model.fc_hz.iter().enumerate() {
        let p_u = p51(f);
        let g_rel = (1000.0 - f).abs() / f;
        let p = if 1000.0 < f {
            (p_u - 0.35 * (p_u / p_1k) * (40.0 - 51.0)).max(0.1 * p_u)
        } else {
            p_u
        };
        let pg = p * g_rel;
        let w = if pg < 20.0 {
            (1.0 + pg) * (-pg).exp()
        } else {
            0.0
        };
        e_40[i] = 1e4 * w;
    }
    let mut n_mono = [0.0_f64; ERB_BANDS];
    for i in 0..ERB_BANDS {
        n_mono[i] = model.specific_loudness_monaural(i, e_40[i]);
    }
    let zeros = [0.0_f64; ERB_BANDS];
    let mut out_l = [0.0_f64; ERB_BANDS];
    let mut out_r = [0.0_f64; ERB_BANDS];
    let mono = model.apply_binaural_inhibition(&n_mono, &zeros, &mut out_l, &mut out_r);
    let diotic = model.apply_binaural_inhibition(&n_mono, &n_mono, &mut out_l, &mut out_r);
    let mut n_50 = [0.0_f64; ERB_BANDS];
    for i in 0..ERB_BANDS {
        n_50[i] = model.specific_loudness_monaural(i, e_40[i] * 10.0);
    }
    let sones_50 = model.apply_binaural_inhibition(&n_50, &n_50, &mut out_l, &mut out_r);
    let ratio = diotic / mono;
    // The 1.500x figure is the *equal-ear* law; inhibition must also be
    // level-dependent. With the contra ear's specific loudness 6 dB down
    // (factor 0.25) the Moore-2016 factor predicts ~1.1015x, so an
    // implementation that multiplies by a constant 1.5x cannot satisfy both
    // this clause and the equal-ear clause above.
    let mut n_q = [0.0_f64; ERB_BANDS];
    for i in 0..ERB_BANDS {
        n_q[i] = 0.25 * n_mono[i];
    }
    let asym = model.apply_binaural_inhibition(&n_mono, &n_q, &mut out_l, &mut out_r) / mono;
    let doubling = sones_50 / diotic;
    let cam_1k = hz_to_cam(1000.0);
    let p51_1k = p51(1000.0);
    let ok = (diotic - 1.0).abs() <= 0.05
        && (ratio - 1.5).abs() <= 1e-3
        && (asym - 1.1015).abs() <= 0.001
        && (1.85..=2.15).contains(&doubling)
        && (cam_1k - 15.59).abs() <= 0.05
        && (p51_1k - 30.20).abs() <= 0.1;
    verdict(
        "ISO 532-2 / Moore 2016 sone calibration",
        ok,
        format!(
            "1 kHz 40 dB SPL: monaural {mono:.4} sone, diotic {diotic:.4} sone \
             (ratio {ratio:.4}x), contra -6 dB {asym:.4}x, +10 dB {doubling:.3}x; \
             1 kHz = {cam_1k:.3} Cam, p51 = {p51_1k:.3}"
        ),
        json!({
            "sones_monaural": mono,
            "sones_diotic": diotic,
            "binaural_ratio": ratio,
            "asymmetric_ratio": asym,
            "doubling_ratio": doubling,
            "cam_1k": cam_1k,
            "p51_1k": p51_1k,
        }),
    )
}

/// Avendano & Jot (JAES 2004) / Faller (JAES 2006): per-bin coherence decides
/// what is a coherent point source (centre) and what is diffuse ambience
/// (surround/height), and the exact-ITU router must fold back to the stereo
/// input through the BS.775 weights.
fn coherence_upmix() -> Check {
    let partition = AmbientPartition::default();
    let w = partition.weights(1_000.0);
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut out = vec![Complex::ZERO; BEDS_714];
    let mut fold_errors = Vec::new();

    // (label, xl, xr, r11, r22, r12) — coherent centre, anti-phase, hard-left,
    // and a bin whose time-averaged covariance says "uncorrelated".
    let cases = [
        (
            "coherent-centre",
            Complex::new(0.8, -0.3),
            Complex::new(0.8, -0.3),
            0.73,
            0.73,
            Complex::new(0.73, 0.0),
        ),
        (
            "anti-phase",
            Complex::new(0.6, 0.1),
            Complex::new(-0.6, -0.1),
            0.37,
            0.37,
            Complex::new(-0.37, 0.0),
        ),
        (
            "hard-left",
            Complex::new(0.5, 0.4),
            Complex::ZERO,
            0.41,
            0.0,
            Complex::ZERO,
        ),
        (
            "uncorrelated",
            Complex::new(0.7, 0.0),
            Complex::new(0.0, 0.7),
            0.49,
            0.49,
            Complex::ZERO,
        ),
    ];
    let mut center_w = 0.0;
    let mut anti_center = 1.0;
    let mut anti_diffuse = 1.0;
    let mut diffuse_w = 0.0;
    let mut diffuse_center = 1.0;
    let mut diffuse_in = 0.0;
    for (label, xl, xr, r11, r22, r12) in cases {
        let pae = pae_decompose_bin_exact(xl, xr, r11, r22, r12);
        let kappa = 0.8 * pae.centerness;
        route_bin_exact(&pae, kappa, 0.0, &w, &w, &mut out);
        let fold_l = out[BED_714_FL]
            .add(out[BED_714_FC].scale(inv_sqrt2))
            .add(out[BED_714_SL].scale(inv_sqrt2))
            .add(out[BED_714_BL].scale(inv_sqrt2))
            .add(out[BED_714_TFL].scale(inv_sqrt2))
            .add(out[BED_714_TBL].scale(inv_sqrt2));
        let fold_r = out[BED_714_FR]
            .add(out[BED_714_FC].scale(inv_sqrt2))
            .add(out[BED_714_SR].scale(inv_sqrt2))
            .add(out[BED_714_BR].scale(inv_sqrt2))
            .add(out[BED_714_TFR].scale(inv_sqrt2))
            .add(out[BED_714_TBR].scale(inv_sqrt2));
        let err = cmag(fold_l.sub(xl)) + cmag(fold_r.sub(xr));
        fold_errors.push((label, err));
        let center = cmag(out[BED_714_FC]);
        let surround: f64 = [BED_714_SL, BED_714_SR, BED_714_BL, BED_714_BR]
            .iter()
            .map(|&i| cmag(out[i]))
            .sum();
        match label {
            "coherent-centre" => center_w = center,
            "anti-phase" => {
                anti_center = pae.centerness;
                // A fully coherent anti-phase pair is primary-only: an ambient
                // residual here is a split defect, not a routing choice.
                anti_diffuse = surround;
            }
            "uncorrelated" => {
                diffuse_w = surround;
                // Diffuse content must not collapse into the centre bed (it
                // would sum to mono there), and the ambient route must carry
                // the input rather than merely "something".
                diffuse_center = center;
                diffuse_in = cmag(xl) + cmag(xr);
            }
            _ => {}
        }
    }
    let ok = fold_errors.iter().all(|&(_, e)| e <= 1e-12)
        && center_w > 0.9
        && anti_center.abs() < 1e-9
        && anti_diffuse < 1e-9
        && diffuse_center < 1e-9
        && diffuse_w >= 0.9 * diffuse_in;
    let errs: Vec<String> = fold_errors
        .iter()
        .map(|(l, e)| format!("{l} {e:.2e}"))
        .collect();
    verdict(
        "Avendano-Jot/Faller coherence upmix + BS.775 exact fold",
        ok,
        format!(
            "per-bin fold |FL + sum(beds)/sqrt2 - X|: {}; coherent centre |C| {center_w:.2}; \
             anti-phase centerness {anti_center:.2e}, ambient {anti_diffuse:.2e}; diffuse \
             surround |SL+SR+BL+BR| {diffuse_w:.2} vs input {diffuse_in:.2}, centre \
             {diffuse_center:.2e}",
            errs.join(", ")
        ),
        json!({
            "fold_errors": errs,
            "coherent_center_mag": center_w,
            "anti_phase_centerness": anti_center,
            "anti_phase_ambient_mag": anti_diffuse,
            "diffuse_surround_mag": diffuse_w,
            "diffuse_input_mag": diffuse_in,
            "diffuse_center_mag": diffuse_center,
        }),
    )
}

/// US 5,930,373 A (Shashoua & Glotter): the low-band envelope drives a
/// harmonic generator whose residue-expansion ratio is controlled, and the
/// harmonics are summed with the high-passed dry signal. Two checks: the
/// harmonics exist and decay with order, and the harmonic-to-fundamental
/// ratio is level-invariant (the envelope is re-applied after the NLD).
fn virtual_bass() -> Check {
    let rate = 48_000u32;
    let f0 = 55.0;
    let run = |amp: f64| -> (f64, f64, f64, f64) {
        let n = (rate as f64 * 1.5) as usize;
        let mut l: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * PI * f0 * (i as f64) / (rate as f64)).sin())
            .collect();
        let mut r = l.clone();
        let mut enh = EnhanceProcessor::new(
            rate,
            EnhanceCfg {
                vbass: VirtualBassCfg {
                    enable: true,
                    cutoff_hz: 100.0,
                    amount: 0.45,
                    harmonic_decay: 0.65,
                    transient_punch: 0.0,
                    ..VirtualBassCfg::default()
                },
                detail: DetailCfg::default(),
            },
        );
        enh.process(&mut l, &mut r);
        let (tl, _tr) = enh.flush();
        let mut full = l;
        full.extend(tl);
        // Steady-state window (0.68 s) after the 21 501-sample virtual-bass
        // latency: the last 32 768 samples of the flushed output.
        let seg = &full[full.len() - 32_768..];
        (
            probe_amp(seg, f0, rate as f64),
            probe_amp(seg, 2.0 * f0, rate as f64),
            probe_amp(seg, 3.0 * f0, rate as f64),
            probe_amp(seg, 4.0 * f0, rate as f64),
        )
    };
    let (h1_hi, h2_hi, h3_hi, h4_hi) = run(0.1);
    let (h1_lo, h2_lo, _, _) = run(0.01);
    let rel = |h: f64| db_amp(h / h1_hi.max(1e-30));
    let rel_lo = db_amp(h2_lo / h1_lo.max(1e-30));
    let rel_hi = db_amp(h2_hi / h1_hi.max(1e-30));
    // US5930373A: 2nd-4th harmonics, decaying with order; the brief's measured
    // RBass target is a 3-6 dB/octave residue expansion.
    let decay = rel(h2_hi) - rel(h4_hi); // H2 -> H4 is one octave
    let ok = h1_hi > 1e-4
        && rel(h2_hi) > -40.0
        && h2_hi > h3_hi
        && h3_hi > h4_hi
        && (rel_lo - rel_hi).abs() <= 3.0
        && (2.5..=14.0).contains(&decay);
    verdict(
        "US5930373A virtual bass harmonic generation & level invariance",
        ok,
        format!(
            "-20 dBFS 55 Hz: H2 {:.1} dBc, H3 {:.1} dBc, H4 {:.1} dBc (H2->H4 decay \
             {decay:.1} dB/oct); H2 rel level -20 vs -40 dBFS: {rel_hi:.2} vs {rel_lo:.2} dBc",
            rel(h2_hi),
            rel(h3_hi),
            rel(h4_hi)
        ),
        json!({
            "h2_dbc": rel(h2_hi),
            "h3_dbc": rel(h3_hi),
            "h4_dbc": rel(h4_hi),
            "decay_db_per_oct": decay,
            "h2_dbc_low_level": rel_lo,
            "h2_dbc_high_level": rel_hi,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conformance group must be green in the shipped tree. Run with
    /// `--nocapture` to see every measured number. Sabotage leg:
    /// `ABRAS_SABOTAGE_MASTERING_GATE=1` turns the true-peak check red.
    #[test]
    fn mastering_conformance_passes() {
        let checks = mastering();
        assert!(!checks.is_empty());
        for c in &checks {
            eprintln!("[{}] {}: {}", c.status.label(), c.name, c.detail);
            assert_ne!(c.status, Status::Fail, "{} failed: {}", c.name, c.detail);
        }
        assert_eq!(checks.len(), 8, "expected the full conformance group");
    }
}
