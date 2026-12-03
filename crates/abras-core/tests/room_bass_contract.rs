//! Contract: the Control Room (BS.1116) 3D room bass layer must not generate a
//! low-frequency artifact of its own.
//!
//! Operator report (2026-12): in 3D mode with the Control Room preset at
//! Production quality the bass "jumps in frequency in discontinuous steps,
//! falls apart and reassembles"; the rear-left channel is worst. The defect was
//! the FDTD layer, not the head, the level or the ray field:
//!
//! * The leapfrog solver started from `p_prev = 0`. That is a velocity kick, not
//!   rest: the uniform (`k = 0`) component sits on a Jordan block of the
//!   leapfrog companion at the unit root, grows linearly and parks at a DC
//!   plateau of ~20 % of the peak that never decays. The stitch's rectangular
//!   window turned the plateau into a low-frequency burst at the end of every
//!   BRIR (a ~3.1 Hz comb over 40-400 Hz for the 0.32 s tail).
//! * The stitch also read the series from `t_dir + 8 ms` but wrote at
//!   `pre_delay + i`, placing the modal layer 8 ms early, and the ISM high-pass
//!   was 12 dB/oct against the FDTD's 24 dB/oct, so the two room models
//!   cancelled into speaker-dependent notches below the 670 Hz crossover.
//!
//! These two tests pin the measurable invariants of the fix. Both are
//! fixture-free: the decoder is the synthetic snowman, so the gate needs no
//! measured SOFA.
//!
//! Sabotage: `ABRAS_SABOTAGE_FDTD_ZERO_PREV=1` restores the zero `p_prev`
//! companion state in `inject_impulse_from_rest`; both tests must fail.

use std::sync::OnceLock;

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::fft::{Complex, FftPlan};
use abras_core::hoa::MagLsDecoder;
use abras_core::room::{
    FdtdSolver3d, LateFieldPlan, RoomGeometry, RoomPreset, RoomQuality,
    synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan,
};
use abras_core::scattering::{SnowmanGeom, sph_to_cart};

const FS: f64 = 48_000.0;
/// The production synthesis FFT (16 384-sample bank, no circular wrap).
const N_SYNTH: usize = 32_768;
/// Rear-left is the reported-worst slot; front-left is the control.
const RECEIVER_AZIMUTHS: [(&str, f64); 2] = [("FL", 30.0), ("BL", 142.5)];

struct Runs {
    geom: RoomGeometry,
    fdtd: FdtdSolver3d,
    /// `[ear][receiver]`: ear L then R, receiver FL then BL.
    series: [[Vec<f64>; 2]; 2],
}

/// The four FDTD receiver series both tests measure, run once per process.
///
/// Reciprocity: the source is at the ear, the receivers are at the speakers,
/// exactly as the room synthesis drives it. `FdtdSolver3d` holds grid
/// parameters only, so keeping it alongside the series is cheap.
fn control_room_runs() -> &'static Runs {
    static RUNS: OnceLock<Runs> = OnceLock::new();
    RUNS.get_or_init(|| {
        let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
        let c = AtmosphereCfg::default().speed_of_sound_m_s();
        let fdtd = FdtdSolver3d::for_room_budget(&geom, c, 670.0, 260_000);
        let spk = |az: f64| {
            let rel = sph_to_cart(az, 0.0, 2.0);
            fdtd.coord_to_voxel([
                (geom.listener_m[0] + rel[0]).clamp(0.25, geom.dims_m[0] - 0.25),
                (geom.listener_m[1] + rel[1]).clamp(0.25, geom.dims_m[1] - 0.25),
                (geom.listener_m[2] + rel[2]).clamp(0.25, geom.dims_m[2] - 0.25),
            ])
        };
        let ear = |dy: f64| {
            fdtd.coord_to_voxel([
                geom.listener_m[0],
                geom.listener_m[1] + dy,
                geom.listener_m[2],
            ])
        };
        let receivers = [spk(30.0), spk(142.5)];
        let steps = ((0.35 / fdtd.dt_s).ceil() as usize).clamp(120, 3_200);
        let run = |src| {
            let out = fdtd.simulate(src, &receivers, steps);
            let pair: [Vec<f64>; 2] = out
                .try_into()
                .unwrap_or_else(|_| panic!("expected FL and BL receiver series"));
            pair
        };
        Runs {
            series: [run(ear(0.0875)), run(ear(-0.0875))],
            geom,
            fdtd,
        }
    })
}

/// The released-from-rest state is the invariant: no DC plateau in the tail.
///
/// A room mode decays; a constant offset does not. The old zero companion state
/// left a tail mean of 15.6-22.6 % of the peak in all four series (it was
/// receiver-independent, the signature of a grid-wide uniform mode). A
/// rest-started run measures <= 0.011 %.
#[test]
fn fdtd_impulse_starts_from_rest_no_secular_dc() {
    let runs = control_room_runs();
    for (ear, series) in ["left", "right"].iter().zip(&runs.series) {
        for (recv, data) in RECEIVER_AZIMUTHS.iter().map(|(name, _)| name).zip(series) {
            let peak = data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(peak > 0.0, "{ear} ear -> {recv}: silent FDTD run");
            let tail = &data[data.len() * 3 / 4..];
            let mean = tail.iter().sum::<f64>() / tail.len() as f64;
            assert!(
                mean.abs() < 0.01 * peak,
                "{ear} ear -> {recv}: FDTD tail mean {mean:.3e} is {:.2} % of peak \
                 {peak:.3e}; a leapfrog run started from rest must not carry a DC \
                 plateau. ABRAS_SABOTAGE_FDTD_ZERO_PREV restores the zero `p_prev` \
                 defect this contract exists to catch.",
                100.0 * mean.abs() / peak
            );
        }
    }
}

/// The stitched room layer must end quietly: no windowed burst at the seam.
///
/// The FDTD tail is windowed into the BRIR, so a plateau in the raw series
/// becomes a broadband low-frequency click at the end of the layer. Old code:
/// -38.0 dB re layer peak (FL, left ear) and -36.3 dB (BL, right ear), which
/// produced the "falls apart and reassembles" comb. Rest-started: <= -92.9 dB.
#[test]
fn room_layer_stitch_ends_without_low_frequency_burst() {
    let runs = control_room_runs();
    let freqs: Vec<f64> = (0..=N_SYNTH / 2)
        .map(|k| k as f64 * FS / N_SYNTH as f64)
        .collect();
    let decoder = MagLsDecoder::build(&freqs, SnowmanGeom::default(), 2.0, 343.0, true, 0.35);
    let plan = FftPlan::new(N_SYNTH);
    let atm = AtmosphereCfg::default();
    let tail_duration_s = 16_384.0 / FS - 0.001 - 0.015;
    // The late ray field is empty on purpose: this contract is about the FDTD
    // stitch, and the ray field is bit-identical across the fix.
    let empty = LateFieldPlan::default();
    let mut scratch = vec![Complex::ZERO; N_SYNTH];
    let mut time = vec![0.0_f64; N_SYNTH];
    let b0 = (0.30 * FS) as usize;
    let b1 = (0.36 * FS) as usize;

    for (idx, (name, az)) in RECEIVER_AZIMUTHS.iter().enumerate() {
        let rel = sph_to_cart(*az, 0.0, 2.0);
        let src = [
            (runs.geom.listener_m[0] + rel[0]).clamp(0.25, runs.geom.dims_m[0] - 0.25),
            (runs.geom.listener_m[1] + rel[1]).clamp(0.25, runs.geom.dims_m[1] - 0.25),
            (runs.geom.listener_m[2] + rel[2]).clamp(0.25, runs.geom.dims_m[2] - 0.25),
        ];
        let (spec_l, spec_r) =
            synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_with_late_plan(
                &runs.geom,
                &atm,
                &decoder,
                &freqs,
                FS,
                0.001,
                src,
                Some(runs.series[0][idx].as_slice()),
                Some(runs.series[1][idx].as_slice()),
                runs.fdtd.dt_s,
                false,
                RoomQuality::Production,
                tail_duration_s,
                0x6736_4D45_0000_0001,
                &plan,
                None,
                false,
                &empty,
            );
        for (ear, spec) in [("left", &spec_l), ("right", &spec_r)] {
            plan.irfft(spec, &mut scratch, &mut time);
            let peak = time.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(peak > 0.0, "{name}, {ear} ear: silent room layer");
            let seg = &time[b0..b1];
            let rms = (seg.iter().map(|v| v * v).sum::<f64>() / seg.len() as f64).sqrt();
            let db = 20.0 * (rms / peak).log10();
            assert!(
                db < -80.0,
                "{name}, {ear} ear: low-frequency burst at 0.30-0.36 s is {db:.1} dB re \
                 layer peak (limit -80 dB). ABRAS_SABOTAGE_FDTD_ZERO_PREV restores the \
                 zero `p_prev` plateau that this contract exists to catch."
            );
        }
    }
}
