//! Contract: the ITU-R BS.1116 Control Room preset must actually render the
//! 0.25 s reverberation time it declares.
//!
//! The preset's `target_rt60_s` is 0.25 s and its documented range is the
//! BS.1116 / EBU Tech 3276 window 0.20-0.40 s (`targets.mid_rt60_range_s`).
//! Before the absorption calibration the hybrid late field measured
//! **0.1975 s** summed EDC RT60 and **0.1657 s** at the 500 Hz octave, both
//! below the declared window; the README carried that as a known limitation.
//! The calibrated preset measures **0.2474 s** and **0.2487 s**: both inside
//! the stated range and within 1 % of the 0.25 s target.
//!
//! Measurement identity: the same fixture as the in-module gate
//! `room::tests::hybrid_late_tail_decays_once_at_the_ray_band_rate` - Preview
//! quality, one source 0.6/0.4/0.2 m from the listener, the 16 384-sample
//! late tail, seed `0x6736_4D45_0000_0001`, no FDTD layer and no head pose.
//! The summed late-tail EDC is the ISO 3382 -5...-35 dB regression scaled to
//! 60 dB; the band value is the same regression on the 500 Hz band's emitted
//! EDC (sum of that band's zone records).
//!
//! Sabotage: `ABRAS_SABOTAGE_RT60_PRESET=1` divides the preset's per-band
//! absorption by the calibration multipliers, reconstructing the
//! pre-calibration (HEAD) materials to within 0.001 in absorption. The
//! measured RT60 then falls back to the 0.1975 s / 0.1657 s baseline and both
//! tests must fail.

use std::sync::OnceLock;

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::fft::{Complex, FftPlan};
use abras_core::hoa::MagLsDecoder;
use abras_core::room::decay::decay_time_between_levels;
use abras_core::room::{
    ROOM_BAND_COUNT, RoomGeometry, RoomPreset, RoomQuality,
    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe,
};
use abras_core::scattering::SnowmanGeom;

const FS: f64 = 48_000.0;
const N_FFT: usize = 32_768;
const PRE_DELAY_S: f64 = 0.001;
/// 16 384-sample late tail, same as the in-module gate.
const TAIL_DURATION_S: f64 = 16_384.0 / FS - PRE_DELAY_S - 0.015;
const SEED: u64 = 0x6736_4D45_0000_0001;
/// Octave-band index of 500 Hz in [`ROOM_BANDS_HZ`](abras_core::room::ROOM_BANDS_HZ).
const BAND_500_HZ: usize = 4;
/// Target tolerance: the regression pins the measured value to within 10 % of
/// the preset's declared 0.25 s. The pre-calibration baseline is 21 % (late
/// tail) and 34 % (500 Hz) low, so the window discriminates the old preset.
const TARGET_REL_TOL: f64 = 0.10;

/// Per-band absorption multipliers of the calibrated preset relative to the
/// pre-calibration (HEAD) materials. The preset tables are `round(old * mult,
/// 3)`, so dividing by these values reconstructs the old tables to <= 0.001.
const CALIBRATION_MULT: [f64; ROOM_BAND_COUNT] = [
    0.959, 0.920, 0.898, 0.767, 0.670, 0.590, 0.497, 0.455, 0.514, 0.377,
];

struct ControlRoomTail {
    rt60_s: f64,
    band_500_t30_s: f64,
    target_rt60_s: f64,
    stated_range_s: [f64; 2],
}

/// Render the Control Room late field once and measure both decay times.
fn control_room_tail() -> &'static ControlRoomTail {
    static TAIL: OnceLock<ControlRoomTail> = OnceLock::new();
    TAIL.get_or_init(|| {
        let mut geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        if matches!(
            std::env::var("ABRAS_SABOTAGE_RT60_PRESET").as_deref(),
            Ok("1") | Ok("true")
        ) {
            for wall in &mut geom.walls {
                for (band, mult) in CALIBRATION_MULT.iter().enumerate() {
                    wall.absorption[band] = (wall.absorption[band] / mult).clamp(0.01, 0.99);
                }
            }
        }
        let targets = geom
            .targets
            .as_ref()
            .expect("the Control Room preset must declare its BS.1116 targets");
        let stated_range_s = targets
            .mid_rt60_range_s
            .expect("the Control Room preset must declare its RT60 range");
        let target_rt60_s = geom.target_rt60_s;

        let freqs: Vec<f64> = (0..N_FFT / 2 + 1)
            .map(|k| k as f64 * FS / N_FFT as f64)
            .collect();
        let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
        let plan = FftPlan::new(N_FFT);
        let atm = AtmosphereCfg::default();
        let src = [
            (geom.listener_m[0] + 0.6).clamp(0.25, geom.dims_m[0] - 0.25),
            (geom.listener_m[1] + 0.4).clamp(0.25, geom.dims_m[1] - 0.25),
            (geom.listener_m[2] + 0.2).clamp(0.25, geom.dims_m[2] - 0.25),
        ];
        let (_spectra, probe) =
            synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe(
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
                true,
                RoomQuality::Preview,
                TAIL_DURATION_S,
                SEED,
                &plan,
                None,
                false,
            );
        assert!(
            probe.bands.iter().any(|r| r.band == BAND_500_HZ),
            "the Control Room late field emitted no 500 Hz band record"
        );
        assert!(
            probe.tail_len > 0
                && probe.late_l.len() >= 2
                && probe.late_r.len() == probe.late_l.len(),
            "the Control Room late field produced no measurable tail \
             (tail_len {}, spectra {}/{})",
            probe.tail_len,
            probe.late_l.len(),
            probe.late_r.len()
        );
        let n = 2 * (probe.late_l.len() - 1);
        let mut scratch = vec![Complex::ZERO; n];
        let pre = ((PRE_DELAY_S + 0.012) * FS).round() as usize;

        // Summed late-tail Schroeder EDC over both ears.
        let mut irl = vec![0.0_f64; n];
        let mut irr = vec![0.0_f64; n];
        plan.irfft(&probe.late_l, &mut scratch, &mut irl);
        plan.irfft(&probe.late_r, &mut scratch, &mut irr);
        let energy: Vec<f64> = (0..probe.tail_len)
            .map(|i| irl[pre + i] * irl[pre + i] + irr[pre + i] * irr[pre + i])
            .collect();
        let rt60_s = edc_decay_time(&energy, "summed late tail");

        // The 500 Hz band's own emitted EDC, accumulated in synthesis order.
        let mut spec = vec![Complex::ZERO; probe.late_l.len()];
        for rec in probe.bands.iter().filter(|r| r.band == BAND_500_HZ) {
            for (acc, (&t, &sc)) in spec.iter_mut().zip(rec.tail_l.iter().zip(&rec.scale)) {
                *acc = acc.add(t.scale(sc));
            }
        }
        let mut band_ir = vec![0.0_f64; n];
        plan.irfft(&spec, &mut scratch, &mut band_ir);
        let band_energy: Vec<f64> = (0..probe.tail_len)
            .map(|i| band_ir[pre + i] * band_ir[pre + i])
            .collect();
        let band_500_t30_s = edc_decay_time(&band_energy, "500 Hz band");

        ControlRoomTail {
            rt60_s,
            band_500_t30_s,
            target_rt60_s,
            stated_range_s,
        }
    })
}

/// ISO 3382 -5...-35 dB regression (scaled to 60 dB) of a Schroeder EDC.
fn edc_decay_time(energy: &[f64], what: &str) -> f64 {
    let total: f64 = energy.iter().sum();
    assert!(
        total > 0.0,
        "{what}: the late field produced no energy to measure"
    );
    let mut e = energy.to_vec();
    e.reverse();
    let mut acc = 0.0_f64;
    for v in &mut e {
        acc += *v;
        *v = acc;
    }
    e.reverse();
    let edc_db: Vec<f64> = e
        .iter()
        .map(|&v| 10.0 * (v / total.max(1e-300)).log10())
        .collect();
    decay_time_between_levels(&edc_db, 1.0 / FS, -5.0, -35.0)
        .unwrap_or_else(|| panic!("{what} EDC does not span the -5...-35 dB window"))
}

#[test]
fn control_room_late_tail_rt60_meets_the_declared_target() {
    let tail = control_room_tail();
    eprintln!(
        "Control Room late-tail EDC RT60 = {:.4} s (target {:.4} s, stated range {:?} s)",
        tail.rt60_s, tail.target_rt60_s, tail.stated_range_s
    );
    assert!(
        tail.rt60_s >= tail.stated_range_s[0] && tail.rt60_s <= tail.stated_range_s[1],
        "late-tail EDC RT60 {:.4} s is outside the preset's stated BS.1116 range {:?} s; \
         pre-calibration measured 0.1975 s",
        tail.rt60_s,
        tail.stated_range_s
    );
    assert!(
        (tail.rt60_s / tail.target_rt60_s - 1.0).abs() <= TARGET_REL_TOL,
        "late-tail EDC RT60 {:.4} s is more than {:.0} % from the {:.4} s target \
         (pre-calibration 0.1975 s; ABRAS_SABOTAGE_RT60_PRESET restores it)",
        tail.rt60_s,
        100.0 * TARGET_REL_TOL,
        tail.target_rt60_s
    );
}

#[test]
fn control_room_500hz_band_t30_meets_the_declared_target() {
    let tail = control_room_tail();
    eprintln!(
        "Control Room 500 Hz band EDC T30 = {:.4} s (target {:.4} s)",
        tail.band_500_t30_s, tail.target_rt60_s
    );
    assert!(
        (tail.band_500_t30_s / tail.target_rt60_s - 1.0).abs() <= TARGET_REL_TOL,
        "500 Hz band EDC T30 {:.4} s is more than {:.0} % from the {:.4} s target \
         (pre-calibration 0.1657 s; ABRAS_SABOTAGE_RT60_PRESET restores it)",
        tail.band_500_t30_s,
        100.0 * TARGET_REL_TOL,
        tail.target_rt60_s
    );
}
