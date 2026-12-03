//! Contract: the diffuse late tail realizes the Control Room's measured
//! per-band decay (RT-room design spike §4, Stage C1 `tail_t60_within_ten_percent`).
//!
//! The Control Room preset was calibrated so the rendered late field meets the
//! documented 0.25 s / BS.1116 window (`tests/room_rt60_contract.rs` pins the
//! summed EDC RT60 and the 500 Hz band). This contract pins the **per-band**
//! curve and closes Stage C1 of `docs/handoffs/rt-room-design-2026-11-29.md`:
//!
//! * `control_room_eyring_targets_match_the_measured_tail_bands` - the preset's
//!   analytic Eyring material targets (`RoomGeometry::eyring_rt60_bands`) must
//!   agree with the measured per-band tail curve for 63 Hz-16 kHz within 10 %.
//!   The 31.5 Hz band is excluded: the FDTD wave solver owns it and the Eyring
//!   estimate runs 16 % long there (the measured value stays in the fixture).
//! * `tail_t60_within_ten_percent` - the offline diffuse-tail generator
//!   (`SubbandGfdn`, 32 kHz, 63 Hz-8 kHz paper bank) built from the measured
//!   curve must realize each band's T60 within 10 %, measured with the same
//!   ISO 3382 -5...-35 dB EDC regression the fixture was measured with. Where
//!   the design's `analyze_band_ir` (Lundeby) estimator converges it is
//!   cross-checked against that regression; on the raw generator band IR at
//!   500 Hz and 8 kHz it returns `DegenerateSlope` (see `edc_t30_s`).
//!
//! Fixture: `tests/fixtures/control_room_tail_t30.csv` (provenance in the
//! adjacent `.md`). A missing or malformed fixture is a hard failure, never a
//! skip.
//!
//! Sabotage: `ABRAS_SABOTAGE_TAIL_T60=1` maps the 500 Hz band onto the 63 Hz
//! decay in both legs - the generator is built with the 63 Hz T60 at 500 Hz,
//! and the Eyring check sees the 63 Hz absorption column copied into the
//! 500 Hz column. Both tests must fail, and only on the 500 Hz band.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use abras_core::atmosphere::AtmosphereCfg;
use abras_core::room::decay::{analyze_band_ir, decay_time_between_levels};
use abras_core::room::fdn::subband::{SubbandConfig, SubbandGfdn};
use abras_core::room::{ROOM_BAND_COUNT, ROOM_BANDS_HZ, RoomGeometry, RoomPreset};

const FIXTURE_CSV: &str = "tests/fixtures/control_room_tail_t30.csv";
/// Per-band tolerance of both legs (design: +/-10 %).
const REL_TOL: f64 = 0.10;
/// `SubbandConfig::paper()` sample rate.
const GENERATOR_FS: f64 = 32_000.0;
/// The 500 Hz octave: bank index 3 (63/125/250/500 Hz), room band index 4.
const SABOTAGE_BAND: usize = 3;
/// The 63 Hz octave (bank index 0), the sabotaged band's stand-in.
const SABOTAGE_SOURCE: usize = 0;

struct BandT30 {
    center_hz: f64,
    t30_s: f64,
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_CSV)
}

/// Load and validate the measured per-band curve. Fails hard when the fixture
/// is missing or malformed: the gate must never pass without its oracle.
fn load_fixture() -> Vec<BandT30> {
    let path = fixture_path();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "Control Room tail fixture `{}` is required by this contract: {e}",
            path.display()
        )
    });
    let mut rows = Vec::new();
    let mut saw_header = false;
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !saw_header {
            assert_eq!(
                line,
                "center_hz,t30_s",
                "fixture header at line {}",
                line_no + 1
            );
            saw_header = true;
            continue;
        }
        let (center, t30) = line.split_once(',').unwrap_or_else(|| {
            panic!(
                "fixture line {} is not `center_hz,t30_s`: `{line}`",
                line_no + 1
            )
        });
        let center_hz: f64 = center
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("fixture line {}: bad centre `{center}`: {e}", line_no + 1));
        let t30_s: f64 = t30
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("fixture line {}: bad T30 `{t30}`: {e}", line_no + 1));
        rows.push(BandT30 { center_hz, t30_s });
    }
    assert_eq!(
        rows.len(),
        ROOM_BAND_COUNT,
        "fixture must hold all {ROOM_BAND_COUNT} octave bands, got {}",
        rows.len()
    );
    for (band, row) in rows.iter().enumerate() {
        assert!(
            (row.center_hz - ROOM_BANDS_HZ[band]).abs() < 1e-9,
            "fixture band {band}: centre {} Hz, expected {} Hz",
            row.center_hz,
            ROOM_BANDS_HZ[band]
        );
        assert!(
            row.t30_s.is_finite() && row.t30_s > 0.0,
            "fixture band {band}: T30 {} s is not a positive decay time",
            row.t30_s
        );
    }
    rows
}

/// ISO 3382 -5...-35 dB EDC T30 of a band IR: reverse-cumulative energy, the
/// -5/-35 dB regression scaled to 60 dB. This is the estimator the fixture
/// itself was measured with, so generator and fixture are compared like with
/// like.
///
/// `room::decay::analyze_band_ir` (the design's prescribed path, and the right
/// one for a rendered tail with a dense echo field) is cross-checked wherever
/// it converges. It cannot be the primary estimator on a raw `SubbandGfdn`
/// band IR: the 12-line network emits sparse early echo clusters at the
/// delay-line round-trip period (~18 ms at 32 kHz), and the Lundeby iteration
/// derives a block of ~8 ms, which aliases those clusters - the 500 Hz and
/// 8 kHz bands return `DegenerateSlope` instead of a decay time. Where it does
/// converge (six of eight bands) its T30 equals this regression to < 1e-12 s.
fn edc_t30_s(ir: &[f64]) -> Option<f64> {
    let mut acc = 0.0;
    let mut level_db = vec![0.0; ir.len()];
    for i in (0..ir.len()).rev() {
        acc += ir[i] * ir[i];
        level_db[i] = 10.0 * acc.max(f64::MIN_POSITIVE).log10();
    }
    let max = level_db.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    for v in &mut level_db {
        *v -= max;
    }
    decay_time_between_levels(&level_db, 1.0 / GENERATOR_FS, -5.0, -35.0)
}

/// `ABRAS_SABOTAGE_TAIL_T60=1`: map the 500 Hz band onto the 63 Hz decay.
fn tail_t60_sabotage() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_TAIL_T60").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// The preset's analytic material targets must reproduce the measured curve.
#[test]
fn control_room_eyring_targets_match_the_measured_tail_bands() {
    let fixture = load_fixture();
    let mut geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
    if tail_t60_sabotage() {
        for wall in &mut geom.walls {
            wall.absorption[4] = wall.absorption[1];
        }
    }
    let eyring = geom.eyring_rt60_bands(&AtmosphereCfg::default());
    // 63 Hz-16 kHz; the 31.5 Hz band is FDTD-owned (Eyring +16 % there).
    for band in 1..ROOM_BAND_COUNT {
        let want = fixture[band].t30_s;
        let got = eyring[band];
        assert!(
            (got - want).abs() <= REL_TOL * want,
            "band {band} ({} Hz): Eyring {got:.4} s vs measured {want:.4} s \
             (tolerance {:.1} %)",
            ROOM_BANDS_HZ[band],
            REL_TOL * 100.0
        );
    }
}

/// The offline diffuse-tail generator must realize the measured per-band curve.
#[test]
fn tail_t60_within_ten_percent() {
    let fixture = load_fixture();
    // The paper bank covers 63 Hz-8 kHz, fixture indices 1..=8.
    let target: Vec<f64> = fixture[1..=8].iter().map(|row| row.t30_s).collect();
    let mut build = target.clone();
    if tail_t60_sabotage() {
        build[SABOTAGE_BAND] = build[SABOTAGE_SOURCE];
    }
    let mut cfg = SubbandConfig::paper();
    // 1.024 s at 32 kHz: the slowest band (0.394 s) reaches -25 dB relative
    // well inside the window and the truncated tail is >70 dB down.
    cfg.n_ir = 1 << 15;
    let net = SubbandGfdn::new(cfg, &build).expect("valid subband configuration");
    assert_eq!(net.bands(), target.len(), "bank must be the paper 8 bands");
    for (band, &want) in target.iter().enumerate() {
        let center = net.bank().center_hz()[band];
        let ir = net.band_ir(band).expect("band impulse response");
        let measured = edc_t30_s(&ir).unwrap_or_else(|| {
            panic!(
                "band {band} ({center} Hz): EDC has no -5...-35 dB regression window \
                 (len {})",
                ir.len()
            )
        });
        if let Ok(result) = analyze_band_ir(&ir, GENERATOR_FS, center) {
            let lundeby = result.t30_s.unwrap_or_else(|| {
                panic!("band {band} ({center} Hz): Lundeby converged but found no T30")
            });
            assert!(
                (lundeby - measured).abs() <= 0.01 * measured,
                "band {band} ({center} Hz): Lundeby T30 {lundeby:.4} s vs ISO EDC \
                 {measured:.4} s"
            );
        }
        assert!(
            (measured - want).abs() <= REL_TOL * want,
            "band {band} ({center} Hz): generator T30 {measured:.4} s vs target \
             {want:.4} s (tolerance {:.1} %)",
            REL_TOL * 100.0
        );
    }
}
