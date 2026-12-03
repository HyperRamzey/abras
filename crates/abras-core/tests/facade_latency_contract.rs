//! Facade latency-alignment contract for the World-Space NUPOLA late bus.
//!
//! Pins the daemon bug class fixed in pipewire `run.rs:292`: A/V sync used
//! `engine_latency_samples()` (the bypass bank's convolution latency, excluding the
//! facade's one-hop output staging) where the facade total `latency_samples()` was
//! meant. The contract is measured, not restated: a single impulse goes through
//! `LateHoaBusRenderer` (the block facade the daemon drives as `PlusTracked`), and
//! the first output sample above the floor must land exactly on the reported
//! latency.
//!
//! Derivation (No-Prose-Algebra; python3 one-liner):
//!   `python3 -c "hop=256; pre=round(0.001*48000); print(pre, pre+hop, hop)"`
//!   -> `48 304 256`
//! The anechoic 48 kHz bank is a single 2048-tap partition (`use_upola == false`,
//! no scheduling block), so the bypass engine's latency is exactly the causal
//! 1 ms pre-delay: `engine_latency_samples() == 48`. The facade prefills its output
//! FIFO with one hop of zeros, so `latency_samples() == 48 + 256 == 304` and
//! `latency_samples() - engine_latency_samples() == 256`, the late-bus block size
//! (256 samples at 48 kHz). The impulse test below measures the first nonzero at
//! 304.
//!
//! The floor is `1e-6`: the pre-delay is an exact integer delay in the synthesis
//! spectrum, so taps before index 48 are zero to FFT roundoff (~1e-16 relative to
//! a ~0.1..1 direct-path peak), ten orders below the floor, while the first
//! direct-path tap is O(0.1). A floor of `1e-6` therefore separates "numerical
//! zero" from "signal".
//!
//! HpTF: the correction stage is a zero-latency convolution with the synthesized
//! minimum-phase IR (its first tap is nonzero), so output sample `i` depends only on
//! input samples `<= i` and cannot move the first nonzero sample. The second test
//! proves the measured index is unchanged with a profile installed.

use abras_core::dsp::{MASK_7_1, SLOTS};
use abras_core::plus::{
    BinauralPlus, LateHoaBusDecoder, LateHoaBusEngine, LateHoaBusFilters, LateHoaBusRenderer,
    LateHoaBusSchedule, PlusCfg,
};

/// The late bus block size in samples at 48 kHz (production schedule hop).
const HOP: usize = 256;
const SAMPLE_RATE: u32 = 48_000;
/// Front-left slot index (`SLOT_FL` in plus.rs; the 3D bus slot order is fixed).
const SLOT_FL: usize = 0;
/// Causal pre-delay baked into the synthesized bank: round(0.001 s * 48 kHz) = 48.
const PRE_DELAY: usize = 48;
/// Four hops of output: the expected first nonzero (304) is well inside.
const FRAMES: usize = 4 * HOP;
/// |x| above this is signal; numerical zeros before the pre-delay are ~1e-16.
const FLOOR: f64 = 1e-6;

/// AutoEq profile with one low shelf, one peak and one high shelf.
const HPTF_PROFILE: &str = "\
Preamp: -3.0 dB
Filter 1: ON LSC Fc 80 Hz Gain 4.0 dB Q 0.70
Filter 2: ON PK Fc 1200 Hz Gain -5.0 dB Q 1.40
Filter 3: ON HSC Fc 6000 Hz Gain 3.0 dB Q 0.70
";

/// The daemon's `PlusTracked` pipeline: an anechoic single-partition full bank, a
/// direct + early twin, zero folded late-bus filters and a ZERO decoder, wrapped in
/// the block facade at the production 256-sample schedule hop.
fn facade(hptf: Option<&str>) -> LateHoaBusRenderer {
    let schedule = LateHoaBusSchedule::world_space(HOP);
    let full = BinauralPlus::new(MASK_7_1, PlusCfg::default(), SAMPLE_RATE);
    let direct = BinauralPlus::new(MASK_7_1, PlusCfg::default(), SAMPLE_RATE);
    let n = 2 * 2 * schedule.group_stride(17);
    let filters = LateHoaBusFilters::new(schedule, 17, 2, 2, vec![0.0; n], vec![0.0; n])
        .expect("zero late-bus filters");
    let decoder = LateHoaBusDecoder::zeros(schedule, 2, 2);
    let engine =
        LateHoaBusEngine::new(full, direct, filters, decoder, false).expect("late bus engine");
    let mut facade = LateHoaBusRenderer::new(engine).expect("facade");
    if let Some(text) = hptf {
        facade.set_hptf_profile(text).expect("hptf profile");
    }
    facade
}

/// Render one impulse into the front-left slot (the canonical, best-understood
/// direct path: the ipsilateral ear has no ITD term, so its first nonzero is exactly
/// the baked pre-delay) through the facade, hop by hop, and return the first output
/// index whose |x| exceeds [`FLOOR`] on either ear.
fn first_impulse_sample(t: &mut LateHoaBusRenderer) -> (usize, f64) {
    let mut input = vec![0.0_f64; FRAMES];
    input[0] = 1.0;
    let mut out_l = vec![0.0_f64; FRAMES];
    let mut out_r = vec![0.0_f64; FRAMES];
    for start in (0..FRAMES).step_by(HOP) {
        let hop = &input[start..start + HOP];
        let slots: [Option<&[f64]>; SLOTS] =
            std::array::from_fn(|slot| (slot == SLOT_FL).then_some(hop));
        t.process(
            &slots,
            &mut out_l[start..start + HOP],
            &mut out_r[start..start + HOP],
            HOP,
        );
    }
    for i in 0..FRAMES {
        let peak = out_l[i].abs().max(out_r[i].abs());
        if peak > FLOOR {
            return (i, peak);
        }
    }
    panic!("the impulse produced no output above the {FLOOR:e} floor");
}

#[test]
fn facade_latency_is_pre_delay_plus_one_hop() {
    let mut t = facade(None);

    let engine_latency = t.engine_latency_samples();
    assert_eq!(
        engine_latency, PRE_DELAY,
        "the single-partition 2048-tap anechoic bank has no scheduling block, so \
         engine_latency_samples() must be exactly the {PRE_DELAY}-sample pre-delay"
    );
    assert_eq!(
        t.latency_samples(),
        engine_latency + HOP,
        "facade latency must be engine latency + one {HOP}-sample staging hop"
    );
    assert_eq!(
        t.latency_samples() - t.engine_latency_samples(),
        HOP,
        "the documented one-hop staging count is the {HOP}-sample late-bus block"
    );

    let (first, peak) = first_impulse_sample(&mut t);
    assert_eq!(
        first,
        t.latency_samples(),
        "first sample above {FLOOR:e} is index {first} (|x| = {peak:.6e}), but the \
         facade reports latency {} = {PRE_DELAY} pre-delay + {HOP} staging",
        t.latency_samples()
    );
}

#[test]
fn hptf_correction_adds_no_latency() {
    let mut t = facade(Some(HPTF_PROFILE));
    assert!(t.hptf_active(), "the profile must be installed");

    let (first, _) = first_impulse_sample(&mut t);
    assert_eq!(
        first,
        t.latency_samples(),
        "the causal HpTF biquad cascade must not add or remove latency"
    );
    assert_eq!(
        first,
        PRE_DELAY + HOP,
        "the corrected first nonzero must stay at the {PRE_DELAY} + {HOP} index"
    );
}
