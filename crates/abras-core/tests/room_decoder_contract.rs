//! Option A contract for the live-pose late bus: the bank must hand back the
//! exact Order-7 MagLS room decoder it folded with (`KernelBank::room_decoder`)
//! and the fold-time room tail duration
//! (`KernelBank::room_tail_duration_s`), with no BEM re-solve or decoder
//! re-derivation on call.
//!
//! Built only on the public `abras_core::plus` API, so a contract number can be
//! recomputed rather than re-asserted.
//!
//! Run: `cargo test -p abras-core --test room_decoder_contract`
//!
//! Sabotage legs (each must go red):
//! - `ABRAS_SABOTAGE_ROOM_DECODER_DROP=1` discards the retained decoder at
//!   synthesis: `magls_bank_retains_the_decoder_it_folded_with` panics.
//! - `ABRAS_SABOTAGE_ROOM_TAIL_NO_PRE_DELAY=1` omits the causal pre-delay term:
//!   `room_tail_duration_matches_the_fold_formula_at_two_rates` fails its
//!   bit-exact comparison.

use abras_core::dsp::SLOTS;
use abras_core::plus::{
    KernelBank, N_IR, N_IR_ROOM, PRE_DELAY_S, PhysicsEngine, PlusCfg, SlotGeometry,
};

/// Room-shaped fixture: an IR long enough that the linear tail term dominates
/// the 0.144 s floor. Only the first row's length feeds the accessor, but a full
/// `SLOTS` table keeps the fixture a legal `KernelBank`.
fn room_shaped_bank(n_ir: usize, sample_rate: u32, pre_delay_samples: usize) -> KernelBank {
    KernelBank {
        sample_rate,
        cfg: PlusCfg::default(),
        geometry: SlotGeometry::WFX,
        ir_l: vec![vec![0.0; n_ir]; SLOTS],
        ir_r: vec![vec![0.0; n_ir]; SLOTS],
        pre_delay_samples,
        room_decoder: None,
        fdtd_dt_s: None,
    }
}

/// `room_tail_duration_s` must equal the independently computed fold-time
/// durations at two sample rates (hard-coded below as
/// `n_ir/fs - pre_delay_s - 0.015`, floored at 0.144), and clamp to the 0.144 s
/// floor for a real anechoic 48 kHz bank. The literals are not recomputed from
/// the accessor's own expression, so a drift in the shared fold formula reds
/// this test.
#[test]
fn room_tail_duration_matches_the_fold_formula_at_two_rates() {
    for &(fs, scale, want) in &[
        // python3: 16384/44100 - 44/44100 - 0.015
        (44_100u32, 1usize, 0.355_521_541_950_113_4_f64),
        // python3: 32768/96000 - 96/96000 - 0.015
        (96_000u32, 2usize, 0.325_333_333_333_333_3_f64),
    ] {
        let n_ir = N_IR_ROOM * scale;
        let pre_delay_samples = (PRE_DELAY_S * fs as f64).round().max(1.0) as usize;
        let bank = room_shaped_bank(n_ir, fs, pre_delay_samples);
        assert!(
            want > 0.144,
            "fs {fs}: fixture must not sit on the 0.144 s floor"
        );
        assert_eq!(
            bank.room_tail_duration_s().to_bits(),
            want.to_bits(),
            "fs {fs}: accessor must match the independent fold-time value"
        );
    }
    // A real anechoic 48 kHz bank is below the floor: n_ir = N_IR.
    let anechoic =
        KernelBank::synthesize_cached_with_heights(PlusCfg::default(), 48_000, None, None, false);
    assert_eq!(anechoic.ir_l[0].len(), N_IR, "fixture must be anechoic");
    let raw = (N_IR as f64) / 48_000.0 - (anechoic.pre_delay_samples as f64) / 48_000.0 - 0.015;
    assert!(raw < 0.144, "fixture must exercise the floor, raw {raw}");
    assert_eq!(anechoic.room_tail_duration_s(), 0.144);
}

/// A bank with no room / MagLS path retains no decoder.
#[test]
fn missing_room_decoder_is_none() {
    let plain =
        KernelBank::synthesize_cached_with_heights(PlusCfg::default(), 48_000, None, None, false);
    assert!(
        plain.room_decoder().is_none(),
        "an anechoic Brown-Duda bank has no room decoder"
    );
}

/// A bank that folds a room MagLS decoder must hand back that exact decoder:
/// its grid is the bank's own synthesis grid, without a rebuild on call.
#[test]
fn magls_bank_retains_the_decoder_it_folded_with() {
    let cfg = PlusCfg {
        physics_engine: PhysicsEngine::HankelSnowmanMagLs,
        ..PlusCfg::default()
    };
    let bank = KernelBank::synthesize_cached_with_heights(cfg, 48_000, None, None, false);
    let dec = bank
        .room_decoder()
        .expect("a MagLS bank must retain the room decoder it folded with");
    assert_eq!(
        dec.freqs,
        bank.synthesis_freqs(),
        "the retained decoder must sit on the bank's synthesis grid"
    );
}
