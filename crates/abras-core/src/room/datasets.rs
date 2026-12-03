//! Published measured band-RT60 tables used as validation oracles.
//!
//! # dEchorate
//!
//! C. Di Carlo, P. Tandeitnik, C. Foy, N. Bertin, A. Deleforge, and S. Gannot,
//! "dEchorate: a calibrated room impulse response dataset for echo-aware
//! signal processing," EURASIP Journal on Audio, Speech, and Music Processing
//! **2021**, 149, DOI [10.1186/s13636-021-00229-0], Table 5.
//!
//! The dataset is one cuboid room, `6.0 × 6.0 × 2.4 m`, whose six facets are
//! covered by switchable absorbent/reflective panels. Table 5 reports the
//! measured RT60 per octave band `b ∈ {500, 1000, 2000, 4000} Hz` for ten
//! panel configurations. Each stored RT60 is six times the median RT10 (the
//! paper measures RT10 over −5…−15 dB and extrapolates by ×6) of the
//! Schroeder curves that passed the authors' linearity inspection; the number
//! of curves behind each median is given in parentheses in the paper and
//! stored here in [`DechorateConfig::n_curves`]. The paper states that the
//! 125 Hz and 250 Hz bands did not carry enough power for a reliable estimate
//! (the loudspeakers roll off below 300 Hz), so they are deliberately absent.
//!
//! Configuration codes follow the paper's Table 2: one binary digit per facet
//! in the order floor, ceiling, west, south, east, north; `0` = absorbent and
//! `1` = reflective. The floor panel was always kept absorbent, hence the
//! leading `0`. `010001*` is the extra furniture session (chairs, coat hanger,
//! and table); the paper's asterisk notes that the released dataset stores
//! that configuration under the code `020002`.
//!
//! # OpenAIR
//!
//! The Open Acoustic Impulse Response Library publishes RT60 at
//! `31.25, 62.5, 125, 250, 500, 1k, 2k, 4k, 8k, 16k Hz` per venue, but the
//! site (`openairlib.net`, later `openair.hosted.york.ac.uk`) returned
//! "Account Suspended" throughout this work and the Internet Archive held no
//! snapshot of the venue pages. The audEERING `audb` packaging of the same
//! dataset carries only the 500 Hz value per file
//! (<https://audeering.github.io/datasets/datasets/openair.html>). No OpenAIR
//! per-band number is therefore transcribed here: inventing one would defeat
//! the purpose of a validation gate. The 500 Hz values remain available in
//! that data card for a future single-band gate.
//!
//! [10.1186/s13636-021-00229-0]: https://doi.org/10.1186/s13636-021-00229-0

use crate::atmosphere::AtmosphereCfg;
use crate::room::{ROOM_BANDS_HZ, RoomGeometry, WallMaterial};

/// Interior dimensions of the dEchorate room (m), from the paper §2.
pub const DECHORATE_DIMS_M: [f64; 3] = [6.0, 6.0, 2.4];

/// Octave-band indices (into [`ROOM_BANDS_HZ`]) that Table 5 reports.
pub const DECHORATE_BAND_INDICES: [usize; 4] = [4, 5, 6, 7];

/// One row of dEchorate Table 5.
#[derive(Debug, Clone, Copy)]
pub struct DechorateConfig {
    /// Six-bit facet code from the paper (Table 2); `*` marks the paper's
    /// extra furniture session, stored as `020002` in the released dataset.
    pub code: &'static str,
    /// Measured RT60 (s) at 500, 1000, 2000 and 4000 Hz.
    pub rt60_s: [f64; 4],
    /// Number of Schroeder curves behind each median (paper, parentheses).
    pub n_curves: [u32; 4],
}

/// dEchorate Table 5, transcribed exactly (10 configurations × 4 bands).
pub const DECHORATE_TABLE5: [DechorateConfig; 10] = [
    DechorateConfig {
        code: "000000",
        rt60_s: [0.18, 0.14, 0.16, 0.22],
        n_curves: [11, 62, 65, 15],
    },
    DechorateConfig {
        code: "011000",
        rt60_s: [0.40, 0.33, 0.25, 0.25],
        n_curves: [7, 83, 81, 17],
    },
    DechorateConfig {
        code: "011100",
        rt60_s: [0.46, 0.34, 0.30, 0.37],
        n_curves: [20, 86, 86, 22],
    },
    DechorateConfig {
        code: "011110",
        rt60_s: [0.60, 0.56, 0.48, 0.55],
        n_curves: [51, 89, 82, 16],
    },
    DechorateConfig {
        code: "011111",
        rt60_s: [0.75, 0.73, 0.68, 0.81],
        n_curves: [48, 90, 88, 29],
    },
    DechorateConfig {
        code: "001000",
        rt60_s: [0.22, 0.19, 0.18, 0.22],
        n_curves: [8, 79, 74, 17],
    },
    DechorateConfig {
        code: "000100",
        rt60_s: [0.21, 0.19, 0.20, 0.23],
        n_curves: [5, 74, 64, 12],
    },
    DechorateConfig {
        code: "000010",
        rt60_s: [0.21, 0.18, 0.18, 0.26],
        n_curves: [8, 69, 66, 14],
    },
    DechorateConfig {
        code: "000001",
        rt60_s: [0.22, 0.19, 0.18, 0.24],
        n_curves: [7, 70, 67, 18],
    },
    DechorateConfig {
        code: "010001*",
        rt60_s: [0.37, 0.26, 0.24, 0.28],
        n_curves: [12, 72, 69, 14],
    },
];

/// dEchorate validation room: a `6 × 6 × 2.4 m` shoebox with all six walls at
/// the same absorption per band. The walls start at 0.10; callers fill the
/// four measured bands with [`uniform_absorption_for_rt60`] and hold the
/// nearest measured band at the unmeasured edges so that the ray tracer can
/// emit them. `target_rt60_s` holds the most reflective Table 5 row's 1 kHz
/// RT60 (0.73 s). This geometry is a validation fixture, not a claimed
/// material survey of the Bar-Ilan laboratory.
#[must_use]
pub fn dechorate_room() -> RoomGeometry {
    RoomGeometry {
        name: "dEchorate validation room".to_string(),
        dims_m: DECHORATE_DIMS_M,
        listener_m: [3.0, 3.0, 1.2],
        walls: [WallMaterial::uniform(0.10, 0.10); 6],
        bass_trap_admittance: 0.0,
        target_rt60_s: 0.73,
        targets: None,
        edges: Vec::new(),
    }
}

/// Uniform absorption coefficient that makes the Eyring formula of `geom`
/// reproduce `rt60_s` in `band`, including ISO 9613-1 air absorption.
///
/// Inverting `T = 0.161 V / (-S ln(1-α) + 4 m V)` gives
/// `α = 1 - exp((4 m V - 0.161 V / T) / S)`. Returns `None` for a degenerate
/// geometry (any non-finite or non-positive dimension) and when the inversion
/// falls outside the physical `[0.01, 0.99]` range that
/// [`WallMaterial::alpha`] can represent.
#[must_use]
pub fn uniform_absorption_for_rt60(
    geom: &RoomGeometry,
    atm: &AtmosphereCfg,
    band: usize,
    rt60_s: f64,
) -> Option<f64> {
    if band >= ROOM_BANDS_HZ.len() || rt60_s <= 0.0 || !rt60_s.is_finite() {
        return None;
    }
    let [l, w, h] = geom.dims_m;
    if [l, w, h].iter().any(|&d| !d.is_finite() || d <= 0.0) {
        return None;
    }
    let volume = l * w * h;
    let surface = 2.0 * (l * w + l * h + w * h);
    let m = -2.0 * atm.air_gain_linear(ROOM_BANDS_HZ[band], 1.0).ln();
    let alpha = 1.0 - ((4.0 * m * volume - 0.161 * volume / rt60_s) / surface).exp();
    (0.01..=0.99).contains(&alpha).then_some(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room::decay::decay_time_between_levels;
    use crate::room::{ROOM_BAND_COUNT, raytrace_hoa_histogram_per_band};

    #[test]
    fn dechorate_table5_matches_the_papers_stated_invariants() {
        assert_eq!(DECHORATE_TABLE5.len(), 10);
        let codes: Vec<&str> = DECHORATE_TABLE5.iter().map(|r| r.code).collect();
        assert_eq!(
            codes,
            [
                "000000", "011000", "011100", "011110", "011111", "001000", "000100", "000010",
                "000001", "010001*"
            ]
        );
        for row in &DECHORATE_TABLE5 {
            for (b, &t) in row.rt60_s.iter().enumerate() {
                assert!(
                    (0.1..=0.9).contains(&t),
                    "{} band {b}: RT60 {t} s outside the paper's 0.1-0.9 s range",
                    row.code
                );
                assert!(
                    (1..=90).contains(&row.n_curves[b]),
                    "{} band {b}: {} curves",
                    row.code,
                    row.n_curves[b]
                );
            }
        }
        // Paper text: at 1 kHz the RT60 ranges from 0.14 s (000000) to 0.73 s
        // (011111); single-reflector configurations remain around 0.19 s.
        let mid = DECHORATE_TABLE5
            .iter()
            .map(|r| r.rt60_s[1])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| {
                (lo.min(t), hi.max(t))
            });
        assert!((mid.0 - 0.14).abs() < 1e-12 && (mid.1 - 0.73).abs() < 1e-12);
        for row in &DECHORATE_TABLE5[5..9] {
            assert!(
                (0.15..=0.23).contains(&row.rt60_s[1]),
                "{} is not a ~0.19 s single-reflector room",
                row.code
            );
        }
        // Table 2 is ordered by progressive reflectivity: adding a reflective
        // facet cannot shorten the measured RT60 in any band.
        for (b, _) in DECHORATE_TABLE5[0].rt60_s.iter().enumerate() {
            let t = |i: usize| DECHORATE_TABLE5[i].rt60_s[b];
            assert!(t(1) < t(2) && t(2) < t(3) && t(3) < t(4), "band {b}");
        }
    }

    /// Pin the exact Table 5 transcription. The expected per-band sums were
    /// read off the published table (DOI 10.1186/s13636-021-00229-0) when the
    /// review compared all 80 entries; the range/order test above cannot catch
    /// one value drifting by a few hundredths.
    #[test]
    fn dechorate_table5_transcription_matches_the_published_sums() {
        let rt60_sums: [f64; 4] =
            std::array::from_fn(|b| DECHORATE_TABLE5.iter().map(|row| row.rt60_s[b]).sum());
        let n_curves_sums: [u32; 4] =
            std::array::from_fn(|b| DECHORATE_TABLE5.iter().map(|row| row.n_curves[b]).sum());
        let want_rt60 = [3.62_f64, 3.11, 2.85, 3.43];
        for (b, (&got, &want)) in rt60_sums.iter().zip(&want_rt60).enumerate() {
            assert!(
                (got - want).abs() < 1e-9,
                "band {b}: RT60 sums to {got} s, published Table 5 sums to {want} s"
            );
        }
        assert!((rt60_sums.iter().sum::<f64>() - 13.01).abs() < 1e-9);
        assert_eq!(n_curves_sums, [177, 774, 742, 174]);
        assert_eq!(n_curves_sums.iter().sum::<u32>(), 1867);
    }

    #[test]
    fn eyring_inversion_reproduces_every_dechorate_band() {
        let atm = AtmosphereCfg::default();
        let mut geom = dechorate_room();
        geom.validate().expect("dEchorate fixture must validate");
        for row in &DECHORATE_TABLE5 {
            for (k, &band) in DECHORATE_BAND_INDICES.iter().enumerate() {
                let alpha = uniform_absorption_for_rt60(&geom, &atm, band, row.rt60_s[k])
                    .unwrap_or_else(|| panic!("{} band {band}: no physical absorption", row.code));
                for wall in &mut geom.walls {
                    wall.absorption[band] = alpha;
                }
                let predicted = geom.eyring_rt60_band(&atm, band);
                assert!(
                    (predicted - row.rt60_s[k]).abs() < 1e-9,
                    "{} band {band}: Eyring {predicted} s vs measured {} s",
                    row.code,
                    row.rt60_s[k]
                );
            }
        }
    }

    /// The inversion's failure paths: an unmeasured band, non-positive or
    /// non-finite RT60 values, decay times whose implied absorption is outside
    /// `[0.01, 0.99]`, and a degenerate geometry must all return `None` rather
    /// than a clamped or fabricated coefficient.
    #[test]
    fn inversion_rejects_degenerate_geometry_and_unphysical_rt60() {
        let atm = AtmosphereCfg::default();
        let band = DECHORATE_BAND_INDICES[0];
        let geom = dechorate_room();

        for bad_band in [ROOM_BAND_COUNT, usize::MAX] {
            assert!(
                uniform_absorption_for_rt60(&geom, &atm, bad_band, 0.5).is_none(),
                "band {bad_band} is outside the ten-band table"
            );
        }
        for bad_rt60 in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            assert!(
                uniform_absorption_for_rt60(&geom, &atm, band, bad_rt60).is_none(),
                "RT60 {bad_rt60} s is not a positive finite decay time"
            );
        }
        // 100 s implies alpha <= 0 at this volume; 1 us implies alpha >= 1.
        for unphysical in [100.0, 1e-6] {
            assert!(
                uniform_absorption_for_rt60(&geom, &atm, band, unphysical).is_none(),
                "RT60 {unphysical} s has no physical absorption"
            );
        }

        // Negative dims used to invert to a plausible alpha because the
        // volume, surface and numerator all flip sign together.
        for bad_dim in [-6.0, 0.0, f64::NAN, f64::INFINITY] {
            let mut degenerate = dechorate_room();
            degenerate.dims_m[0] = bad_dim;
            assert!(
                uniform_absorption_for_rt60(&degenerate, &atm, band, 0.5).is_none(),
                "dimension {bad_dim} m must not produce an absorption"
            );
        }

        assert!(uniform_absorption_for_rt60(&geom, &atm, band, 0.5).is_some());
    }

    #[test]
    fn raytraced_dechorate_most_reflective_room_matches_measured_bands() {
        let atm = AtmosphereCfg::default();
        let row = DECHORATE_TABLE5
            .iter()
            .find(|r| r.code == "011111")
            .expect("011111 row");
        let mut geom = dechorate_room();
        let mut alphas = [0.1_f64; ROOM_BAND_COUNT];
        for (k, &band) in DECHORATE_BAND_INDICES.iter().enumerate() {
            let alpha = uniform_absorption_for_rt60(&geom, &atm, band, row.rt60_s[k])
                .expect("physical absorption");
            alphas[band] = alpha;
        }
        // Nearest measured band for the unmeasured edges (validation fixture).
        let low = alphas[4];
        let high = alphas[7];
        alphas[0..4].fill(low);
        alphas[8..10].fill(high);
        // Eyring's formula assumes a diffuse field, so the fixture is run fully
        // diffuse. With specular walls (`scattering = 0.1`) the fitted T30 is a
        // mix of per-direction chord-length decay rates and reads 8-17 % long at
        // this geometry even with 4x the rays; that is a property of the
        // specular model, not of the band-energy accounting.
        for wall in &mut geom.walls {
            wall.absorption = alphas;
            wall.scattering = [1.0; ROOM_BAND_COUNT];
        }

        let (n_rays, max_bounces, n_bins, bin_dt_s) = (16_384usize, 200usize, 600usize, 0.002);
        let hist = raytrace_hoa_histogram_per_band(
            &geom,
            &atm,
            [0.6, 0.6, 1.2],
            n_rays,
            max_bounces,
            n_bins,
            bin_dt_s,
            0x0DEC_004A,
        );
        // 10 ms block smoothing fills the empty histogram bins in the sparse
        // tail so the -5/-35 dB crossings are sampled rather than skipped.
        //
        // Each histogram cell already carries **energy** (the tracer accumulates
        // `arrival_energy * Y_lm`), so the bin energy envelope is the HOA-vector
        // norm `sqrt(sum_i h_i^2)`, exactly as `band_energy_envelopes` consumes
        // it in production. Squaring this quantity again would halve the fitted
        // T30; that doubled-square measurement was the source of the original
        // ~0.50 ratios at this gate.
        let block = 5usize;
        let dt = bin_dt_s * block as f64;
        for (k, &band) in DECHORATE_BAND_INDICES.iter().enumerate() {
            let energy: Vec<f64> = hist
                .chunks_exact(block)
                .map(|bins| {
                    bins.iter()
                        .map(|bin| bin[band].iter().map(|x| x * x).sum::<f64>().sqrt())
                        .sum::<f64>()
                        / block as f64
                })
                .collect();
            let peak = energy.iter().copied().fold(0.0_f64, f64::max);
            assert!(peak > 0.0, "band {band}: no ray energy");
            let levels: Vec<f64> = energy
                .iter()
                .map(|e| 10.0 * (e / peak).max(1e-30).log10())
                .collect();
            let t30 = decay_time_between_levels(&levels, dt, -5.0, -35.0)
                .unwrap_or_else(|| panic!("band {band}: T30 not measurable"));
            let measured = row.rt60_s[k];
            // Measured residual at this setting over four seeds: ratios
            // 1.023-1.054. The 10 % tolerance keeps ~2x margin over the Monte
            // Carlo spread while still rejecting a wrong-band absorption wiring
            // (500 Hz alpha everywhere reads -14.4 % at 4 kHz; 4 kHz alpha
            // everywhere reads +27.5 % at 500 Hz, both verified in the harness).
            let tolerance = 0.10 * measured;
            assert!(
                (t30 - measured).abs() <= tolerance,
                "band {band}: ray-traced T30 {t30:.3} s vs measured {measured} s \
                 (tolerance {tolerance:.3} s)"
            );
        }
    }
}
