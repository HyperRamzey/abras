//! Independent contract for the public `HoaBinauralRenderer` streaming surface
//! (2.0 -> order-7 HOA -> MagLS binaural), written against the public API only:
//! `upmix::HoaBinauralRenderer`, `hoa::{MagLsDecoder, HoARotation}` and
//! `scattering::SnowmanGeom`. No crate-internal test helper is called and no
//! source file is edited.
//!
//! Contract points:
//! 1. total latency at 48 kHz is the STFT OLA (`n_fft - hop` = 1,536) plus the
//!    MagLS decoder's baked bulk delay (128 on the hoa7 grid) plus the STN
//!    decomposer delay (13,310) = 14,974 with `HoaUpmixCfg::default()`, and the
//!    OLA plus the decoder delay (1,664) with `stn_assist = false`; the measured
//!    impulse onset is checked against the reported value, not the arithmetic
//!    alone;
//! 2. the construction-time pose state is the exact `HoARotation::identity()` and
//!    `decoder()` returns the exact base decoder the renderer was built from, and
//!    re-establishing the identity pose reproduces the never-posed decode to fp
//!    rounding, while a 30 deg yaw measurably moves the decode. The strict
//!    weight-level `max_fold == 0` assertion lives in the module test because
//!    `HoaBinauralWeights` is private; this file pins the public equivalent
//!    (pose state + base decoder + decode equivalence) instead;
//! 3. `out_channels() == 2` and the stream is length-preserving plus latency:
//!    after `flush_planar` each channel holds `fed + latency_samples()` samples,
//!    and a second flush adds nothing;
//! 4. arbitrary chunk schedules produce `to_bits()`-identical output to one
//!    whole-buffer call (streaming state is exact across hop boundaries).
//!
//! Run (the production MagLS decoder build dominates; ~14 s debug, ~1 s release):
//! `cargo test --release -p abras-core --test hoa_binaural_contract -- --nocapture`
//!
//! Each assertion family has an env-gated sabotage that must turn its test red
//! (the default path is unchanged, no source edit):
//! `ABRAS_SABOTAGE_HOA_LATENCY=1` swaps `stn_assist` against the pinned latency;
//! `ABRAS_SABOTAGE_HOA_CHANNELS=1` flips the channel expectation to 64;
//! `ABRAS_SABOTAGE_HOA_IDENTITY=1` gives the "identity" renderer a 1 mrad yaw;
//! `ABRAS_SABOTAGE_HOA_BASE_DECODER=1` perturbs one expected base-decoder weight;
//! `ABRAS_SABOTAGE_HOA_LENGTH=1` skips the flush drain;
//! `ABRAS_SABOTAGE_HOA_CHUNK=1` re-instantiates the renderer on every chunk.

use std::sync::OnceLock;

use abras_core::hoa::{HoARotation, MagLsDecoder};
use abras_core::scattering::SnowmanGeom;
use abras_core::upmix::{HoaBinauralRenderer, HoaUpmixCfg};

const SR: u32 = 48_000;
const N_FFT: usize = 2_048;
const HOP: usize = 512;
const OLA_LATENCY: usize = N_FFT - HOP;
/// The MagLS decoder's bulk delay baked into the hoa7 table (`time_shift`).
const DECODER_LATENCY: usize = 128;
const STN_LATENCY: usize = 13_310;
const TOTAL_LATENCY: usize = OLA_LATENCY + DECODER_LATENCY + STN_LATENCY;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a run.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate.
fn sabotage(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

/// Production MagLS decoder on the renderer's bin grid (built once; the
/// Snowman MagLS build is deterministic).
fn decoder() -> MagLsDecoder {
    static DECODER: OnceLock<MagLsDecoder> = OnceLock::new();
    DECODER
        .get_or_init(|| {
            MagLsDecoder::build(
                &HoaBinauralRenderer::bin_frequencies(SR),
                SnowmanGeom::default(),
                2.0,
                343.0,
                true,
                0.35,
            )
        })
        .clone()
}

fn make_renderer(cfg: HoaUpmixCfg) -> HoaBinauralRenderer {
    HoaBinauralRenderer::new(cfg, SR, decoder())
}

fn noise(len: usize, mut seed: u64) -> Vec<f64> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        out.push(2.0 * u - 1.0);
    }
    out
}

fn energy(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn bit_mismatches(a: &[f64], b: &[f64]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn assert_decoder_bit_identical(got: &MagLsDecoder, want: &MagLsDecoder, what: &str) {
    assert_eq!(got.freqs.len(), want.freqs.len(), "{what}: bin count");
    for (k, (g, w)) in got.freqs.iter().zip(&want.freqs).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: freqs[{k}]");
    }
    assert_eq!(got.dec_l.len(), want.dec_l.len(), "{what}: dec_l bins");
    assert_eq!(got.dec_r.len(), want.dec_r.len(), "{what}: dec_r bins");
    for (k, ((gl, gr), (wl, wr))) in got
        .dec_l
        .iter()
        .zip(&got.dec_r)
        .zip(want.dec_l.iter().zip(&want.dec_r))
        .enumerate()
    {
        for (c, ((g_l, g_r), (w_l, w_r))) in gl.iter().zip(gr).zip(wl.iter().zip(wr)).enumerate() {
            assert_eq!(
                g_l.re.to_bits(),
                w_l.re.to_bits(),
                "{what}: dec_l[{k}][{c}].re"
            );
            assert_eq!(
                g_l.im.to_bits(),
                w_l.im.to_bits(),
                "{what}: dec_l[{k}][{c}].im"
            );
            assert_eq!(
                g_r.re.to_bits(),
                w_r.re.to_bits(),
                "{what}: dec_r[{k}][{c}].re"
            );
            assert_eq!(
                g_r.im.to_bits(),
                w_r.im.to_bits(),
                "{what}: dec_r[{k}][{c}].im"
            );
        }
    }
}

fn assert_bit_identical(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: length {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: sample {i} differs: {x:e} vs {y:e}"
        );
    }
}

/// Feed `left`/`right` as one whole buffer (`schedule = None`) or as the given
/// chunk schedule (cycled), then flush; returns the L/R sample vectors.
fn run(
    r: &mut HoaBinauralRenderer,
    left: &[f64],
    right: &[f64],
    schedule: Option<&[usize]>,
) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
    match schedule {
        None => r.process_planar(left, right, &mut out),
        Some(sizes) => {
            assert!(!sizes.is_empty(), "chunk schedule must not be empty");
            let mut pos = 0usize;
            let mut i = 0usize;
            while pos < left.len() {
                // Sabotage: emulating a caller that re-instantiates the
                // renderer per chunk destroys the streaming state.
                if sabotage("ABRAS_SABOTAGE_HOA_CHUNK") {
                    *r = make_renderer(HoaUpmixCfg::default());
                }
                let take = sizes[i % sizes.len()].min(left.len() - pos);
                i += 1;
                if take == 0 {
                    continue;
                }
                r.process_planar(&left[pos..pos + take], &right[pos..pos + take], &mut out);
                pos += take;
            }
        }
    }
    r.flush_planar(&mut out);
    out
}

#[test]
fn latency_and_channels_match_the_documented_48k_contract() {
    assert_eq!(OLA_LATENCY, 1_536, "stale OLA constant");
    assert_eq!(DECODER_LATENCY, 128, "stale decoder bulk-delay constant");
    assert_eq!(TOTAL_LATENCY, 14_974, "stale total-latency constant");
    assert_eq!(HoaBinauralRenderer::n_fft(SR), N_FFT, "n_fft at 48 kHz");
    assert_eq!(HoaBinauralRenderer::hop(SR), HOP, "hop at 48 kHz");
    assert_eq!(
        HoaBinauralRenderer::bin_frequencies(SR).len(),
        N_FFT / 2 + 1,
        "bin grid"
    );
    assert_eq!(
        decoder().latency_samples(),
        DECODER_LATENCY,
        "the production hoa7 decoder's baked bulk delay moved"
    );

    let latency_sabotage = sabotage("ABRAS_SABOTAGE_HOA_LATENCY");
    let want_channels = if sabotage("ABRAS_SABOTAGE_HOA_CHANNELS") {
        64
    } else {
        2
    };
    for (stn_assist, want_latency) in [
        (true, TOTAL_LATENCY),
        (false, OLA_LATENCY + DECODER_LATENCY),
    ] {
        // Sabotage: flip the configured STN assist while keeping the pinned
        // expectation, so a latency that ignored `stn_assist` (or a wrong STN
        // delay) cannot pass.
        let cfg_assist = if latency_sabotage {
            !stn_assist
        } else {
            stn_assist
        };
        let cfg = HoaUpmixCfg {
            stn_assist: cfg_assist,
            ..HoaUpmixCfg::default()
        };
        let r = HoaBinauralRenderer::new(cfg, SR, decoder());
        println!(
            "stn_assist={stn_assist}: latency {} samples (ola {OLA_LATENCY} + decoder \
             {DECODER_LATENCY} + stn {}), out_channels {}",
            r.latency_samples(),
            if stn_assist { STN_LATENCY } else { 0 },
            r.out_channels()
        );
        assert_eq!(
            r.latency_samples(),
            want_latency,
            "stn_assist={stn_assist}: latency must be {want_latency} samples"
        );
        assert_eq!(
            r.out_channels(),
            want_channels,
            "stn_assist={stn_assist}: binaural renderer must expose {want_channels} channels"
        );
    }
}

/// Contract point 1, measured rather than asserted arithmetically: the reported
/// latency must equal where the rendered impulse actually arrives. The shipped
/// MagLS decoder bakes a 128-sample bulk delay into the hoa7 table, so a
/// renderer that omits it reports 1,536 while the impulse lands near 1,664 and
/// the flush stops 128 samples early. The linear-phase bulk delay puts the
/// energy peak a few samples before the nominal latency, so the windows below
/// allow the documented zero-phase lead but nothing near a whole shift.
#[test]
fn reported_latency_matches_the_measured_impulse_onset() {
    let cfg = HoaUpmixCfg {
        stn_assist: false,
        ..HoaUpmixCfg::default()
    };
    let mut r = HoaBinauralRenderer::new(cfg, SR, decoder());
    let n = 8_000usize;
    let mut left = vec![0.0_f64; n];
    let mut right = vec![0.0_f64; n];
    left[0] = 1.0;
    right[0] = 1.0;
    let mut out: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
    r.process_planar(&left, &right, &mut out);
    r.flush_planar(&mut out);

    let latency = r.latency_samples();
    assert_eq!(out[0].len(), n + latency, "flush must emit fed + latency");
    assert_eq!(out[1].len(), n + latency);

    // Energy envelope over both ears, so an interaural delay cannot split the
    // onset between channels.
    let envelope: Vec<f64> = out[0]
        .iter()
        .zip(&out[1])
        .map(|(l, r)| l * l + r * r)
        .collect();
    let peak = envelope.iter().copied().fold(0.0_f64, f64::max);
    assert!(peak > 0.0, "the impulse rendered to silence");
    let peak_index = envelope
        .iter()
        .position(|e| *e == peak)
        .expect("peak sample");
    let onset = envelope
        .iter()
        .position(|e| *e >= 0.1 * peak)
        .expect("10% energy onset");
    let lead = latency as isize - onset as isize;
    println!(
        "measured impulse (stn off): reported latency {latency}, 10% energy onset {onset}, \
         peak {peak_index} (onset lead {lead} samples), output {} samples",
        out[0].len()
    );

    assert!(
        peak_index.abs_diff(latency) <= 32,
        "impulse peak at {peak_index} does not match the reported latency {latency}: \
         the renderer is reporting a latency it does not have"
    );
    assert!(
        onset.abs_diff(latency) <= 64,
        "10% energy onset at {onset} does not match the reported latency {latency}: \
         the renderer is reporting a latency it does not have"
    );
}

#[test]
fn stream_output_length_is_input_plus_latency() {
    let n = 10_000usize;
    let left = noise(n, 0x1234_5678_9abc_def1);
    let right = noise(n, 0x0fed_cba9_8765_4321);
    let mut r = make_renderer(HoaUpmixCfg::default());
    let latency = r.latency_samples();
    assert_eq!(latency, TOTAL_LATENCY);

    let mut out: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
    r.process_planar(&left, &right, &mut out);
    let after_process = out[0].len();
    // Sabotage: omit the flush, emulating a caller that never drains the
    // algorithmic latency through the public API.
    if !sabotage("ABRAS_SABOTAGE_HOA_LENGTH") {
        r.flush_planar(&mut out);
    }
    println!(
        "stream length: fed {n} -> {} samples/channel after flush (pre-flush {after_process}, latency {latency})",
        out[0].len()
    );
    assert_eq!(
        out[0].len(),
        n + latency,
        "left output must be fed + latency"
    );
    assert_eq!(
        out[1].len(),
        n + latency,
        "right output must be fed + latency"
    );
    assert!(
        after_process < n + latency,
        "the flush must supply the remaining {} samples, only {after_process} were emitted by process_planar",
        n + latency - after_process
    );

    // A second flush is a no-op: the target length was already emitted.
    r.flush_planar(&mut out);
    assert_eq!(
        out[0].len(),
        n + latency,
        "flush_planar must be idempotent once the target length is reached"
    );
    assert_eq!(out[1].len(), n + latency);

    let e_l = energy(&out[0]);
    let e_r = energy(&out[1]);
    assert!(
        e_l > 1e-6 && e_r > 1e-6,
        "a non-silent stereo input must produce non-silent binaural output (e_l {e_l:e}, e_r {e_r:e})"
    );
    println!("stream energy: left {e_l:e}, right {e_r:e}");
}

#[test]
fn identity_pose_state_and_decode_equivalence() {
    // 2.1 Construction-time pose state is the exact identity rotation.
    let fresh = make_renderer(HoaUpmixCfg::default());
    let identity = HoARotation::identity();
    assert_eq!(fresh.rotation().matrix().len(), identity.matrix().len());
    for (row_got, row_want) in fresh.rotation().matrix().iter().zip(identity.matrix()) {
        for (got, want) in row_got.iter().zip(row_want) {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "construction rotation must be the exact identity matrix"
            );
        }
    }

    // 2.1b The renderer retains the exact base (identity-pose) decoder it was
    // built from; every pose refold starts from these weights. Sabotage:
    // perturb one expected weight so the bit comparison must fail.
    let mut base = decoder();
    if sabotage("ABRAS_SABOTAGE_HOA_BASE_DECODER") {
        base.dec_l[0][0].re += 1.0;
    }
    assert_decoder_bit_identical(fresh.decoder(), &base, "construction-time base decoder");
    println!(
        "identity pose: base decoder retained bit-exactly ({} bins x 64 SH, L/R)",
        fresh.decoder().dec_l.len()
    );

    let n = 24_000usize;
    let left = noise(n, 0xdead_beef_cafe_f00d);
    let right = noise(n, 0x0bad_5eed_0bad_5eed);
    let mut never_posed = make_renderer(HoaUpmixCfg::default());

    // 2.2 Explicitly re-establishing the identity pose must reproduce the
    // never-posed decode to fp rounding. Sabotage: a 1 mrad yaw must break it.
    let mut explicit_identity = make_renderer(HoaUpmixCfg::default());
    let yaw = if sabotage("ABRAS_SABOTAGE_HOA_IDENTITY") {
        1.0e-3
    } else {
        0.0
    };
    explicit_identity.set_pose(yaw, 0.0, 0.0);

    let out_base = run(&mut never_posed, &left, &right, None);
    let out_ident = run(&mut explicit_identity, &left, &right, None);
    assert_eq!(out_base[0].len(), out_ident[0].len());
    assert_eq!(out_base[1].len(), out_ident[1].len());
    let d_l = max_abs_diff(&out_base[0], &out_ident[0]);
    let d_r = max_abs_diff(&out_base[1], &out_ident[1]);
    let mism =
        bit_mismatches(&out_base[0], &out_ident[0]) + bit_mismatches(&out_base[1], &out_ident[1]);
    println!(
        "identity pose: max|diff| L {d_l:e} R {d_r:e}, {mism} bit-mismatched samples of {}",
        out_base[0].len() + out_base[1].len()
    );
    assert!(
        d_l.max(d_r) < 1.0e-12,
        "identity pose must reproduce the never-posed decode (max|diff| {:.3e})",
        d_l.max(d_r)
    );

    // 2.3 A real pose change must be observable on the same signal, so 2.2 is
    // not a vacuous comparison of two silent (or equal) streams.
    let mut posed = make_renderer(HoaUpmixCfg::default());
    posed.set_pose(30.0_f64.to_radians(), 0.0, 0.0);
    let out_posed = run(&mut posed, &left, &right, None);
    assert_eq!(out_posed[0].len(), out_base[0].len());
    let separation =
        max_abs_diff(&out_base[0], &out_posed[0]).max(max_abs_diff(&out_base[1], &out_posed[1]));
    println!("identity pose: 30 deg yaw separation {separation:e}");
    assert!(
        separation > 1.0e-3,
        "30 deg yaw must move the binaural decode (separation {separation:.3e})"
    );
}

#[test]
fn chunked_processing_is_bit_identical_to_one_whole_buffer() {
    let n = 12_345usize;
    let left = noise(n, 0x00c0_ffee_0000_1111);
    let right = noise(n, 0x2222_3333_4444_5555);
    let mut whole = make_renderer(HoaUpmixCfg::default());
    let reference = run(&mut whole, &left, &right, None);
    assert_eq!(
        reference[0].len(),
        n + whole.latency_samples(),
        "whole-buffer output length"
    );
    assert_eq!(reference[1].len(), n + whole.latency_samples());

    let schedules: [&[usize]; 4] = [&[1], &[13, 1, 256, 997, 7, 1_024], &[511, 513], &[4_096]];
    for schedule in schedules {
        let mut r = make_renderer(HoaUpmixCfg::default());
        let got = run(&mut r, &left, &right, Some(schedule));
        assert_eq!(
            got[0].len(),
            n + r.latency_samples(),
            "chunked output length for {schedule:?}"
        );
        assert_bit_identical(
            &reference[0],
            &got[0],
            &format!("left, chunks {schedule:?}"),
        );
        assert_bit_identical(
            &reference[1],
            &got[1],
            &format!("right, chunks {schedule:?}"),
        );
        println!(
            "chunked {schedule:?}: {} samples/channel to_bits-identical to whole",
            got[0].len()
        );
    }
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the contract.
#[test]
fn sabotage_switches_require_an_explicit_affirmative() {
    for on in [Some("1"), Some("true")] {
        assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some(" 1"),
    ] {
        assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
    }
}
