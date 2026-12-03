//! HeSuVi 14-channel HRIR export.
//!
//! HeSuVi (and kode54's converter) expect one interleaved WAV holding seven
//! directional stereo pairs in a fixed order, with the LFE excluded:
//!
//! ```text
//!  0 FL->L   1 FL->R   2 SL->L   3 SL->R   4 BL->L   5 BL->R   6 FC->L
//!  7 FR->R   8 FR->L   9 SR->R  10 SR->L  11 BR->R  12 BR->L  13 FC->R
//! ```
//!
//! The slot names HeSuVi uses are `L0 R1 SL0 SR1 RL0 RR1 C0 R0 L1 SR0 SL1
//! RR0 RL1 C1`; the order above is the one its shipped `hesuvi.txt` and its
//! per-ear `mix.txt` sums define.
//!
//! The numeric format is this exporter's convention, not something read out of
//! HeSuVi's files: 48 kHz, 32-bit IEEE float, 24,000 samples (500 ms) per
//! direction, no pre-roll, and one global gain so the loudest sample across all
//! 14 channels sits at -2 dBFS. HeSuVi's own `hrir/atmos.wav` uses 5,147-sample
//! IRs at 48 kHz; the 24,000/500 ms/-2 dBFS values are the operator's spec for
//! this export and are labelled as such.
//!
//! PCM16 is not written and not claimed: kode54's converter accepts only WAV
//! format tag 3 (32-bit float), which is what [`crate::wav::write_f32_fact`]
//! emits.
//!
//! The file is 24,000 samples. A **full-length linear-phase IR** of that length
//! would add half its length — 12,000 samples, 250 ms at 48 kHz
//! ([`HESUVI_LINEAR_PHASE_LATENCY_SAMPLES`]). The measured HRIRs written here
//! are not such a filter: their latency is their own onset, typically a few
//! samples, not the half-length. The APO header states both facts so the
//! difference is not discovered as an unexplained delay.

use crate::error::{Error, Result};
use crate::plus::MeasuredHead;
use crate::scattering::sph_to_cart;
use std::path::Path;

/// Render rate the shipped HeSuVi sets use (its `hrir/atmos.wav` header reads
/// 48 kHz, 14 channels, 32-bit float).
pub const HESUVI_SAMPLE_RATE_HZ: u32 = 48_000;
/// Taps per direction: 500 ms at 48 kHz. Operator convention, not HeSuVi's.
pub const HESUVI_RESPONSE_SAMPLES: usize = 24_000;
/// Global peak all 14 channels are normalized to. Operator convention.
pub const HESUVI_PEAK_DBFS: f64 = -2.0;
/// Directional channel count: seven speakers times two ears.
pub const HESUVI_CHANNELS: usize = 14;
/// File name the APO config refers to inside the export directory.
pub const HESUVI_WAV_FILE: &str = "hesuvi.wav";
/// Half-length of a full-length 24,000-sample linear-phase IR: 12,000 samples =
/// 250 ms. This is not the latency of the measured HRIRs; they carry their own
/// onset.
pub const HESUVI_LINEAR_PHASE_LATENCY_SAMPLES: usize = HESUVI_RESPONSE_SAMPLES / 2;

/// The seven speakers HeSuVi carries (LFE is deliberately absent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speaker {
    FrontLeft,
    FrontRight,
    FrontCenter,
    SideLeft,
    SideRight,
    BackLeft,
    BackRight,
}

impl Speaker {
    /// Order [`HeSuViHrirSet::from_pairs`] expects: one `(left, right)` measured
    /// pair per speaker, in this order.
    pub const RENDER_ORDER: [Speaker; 7] = [
        Speaker::FrontLeft,
        Speaker::FrontRight,
        Speaker::FrontCenter,
        Speaker::SideLeft,
        Speaker::SideRight,
        Speaker::BackLeft,
        Speaker::BackRight,
    ];

    /// Azimuth in degrees, `+` left, matching the measured-slot geometry the
    /// rest of the engine renders with (`plus::SLOT_AZ_DEG`).
    #[must_use]
    pub const fn azimuth_deg(self) -> f64 {
        match self {
            Speaker::FrontLeft => 30.0,
            Speaker::FrontRight => -30.0,
            Speaker::FrontCenter => 0.0,
            Speaker::SideLeft => 100.0,
            Speaker::SideRight => -100.0,
            Speaker::BackLeft => 142.5,
            Speaker::BackRight => -142.5,
        }
    }

    const fn index(self) -> usize {
        match self {
            Speaker::FrontLeft => 0,
            Speaker::FrontRight => 1,
            Speaker::FrontCenter => 2,
            Speaker::SideLeft => 3,
            Speaker::SideRight => 4,
            Speaker::BackLeft => 5,
            Speaker::BackRight => 6,
        }
    }
}

/// Ear a slot's HRIR is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ear {
    Left,
    Right,
}

/// One HeSuVi virtual channel: the APO slot name, the 7.1 source it is copied
/// from, and the measured pair + ear the WAV channel holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeSuViSlot {
    pub name: &'static str,
    pub source: &'static str,
    pub speaker: Speaker,
    pub ear: Ear,
}

/// The exact channel order: 0..13 as documented in the module header.
pub const SLOTS: [HeSuViSlot; HESUVI_CHANNELS] = [
    HeSuViSlot {
        name: "L0",
        source: "L",
        speaker: Speaker::FrontLeft,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "R1",
        source: "L",
        speaker: Speaker::FrontLeft,
        ear: Ear::Right,
    },
    HeSuViSlot {
        name: "SL0",
        source: "SL",
        speaker: Speaker::SideLeft,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "SR1",
        source: "SL",
        speaker: Speaker::SideLeft,
        ear: Ear::Right,
    },
    HeSuViSlot {
        name: "RL0",
        source: "RL",
        speaker: Speaker::BackLeft,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "RR1",
        source: "RL",
        speaker: Speaker::BackLeft,
        ear: Ear::Right,
    },
    HeSuViSlot {
        name: "C0",
        source: "C",
        speaker: Speaker::FrontCenter,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "R0",
        source: "R",
        speaker: Speaker::FrontRight,
        ear: Ear::Right,
    },
    HeSuViSlot {
        name: "L1",
        source: "R",
        speaker: Speaker::FrontRight,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "SR0",
        source: "SR",
        speaker: Speaker::SideRight,
        ear: Ear::Right,
    },
    HeSuViSlot {
        name: "SL1",
        source: "SR",
        speaker: Speaker::SideRight,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "RR0",
        source: "RR",
        speaker: Speaker::BackRight,
        ear: Ear::Right,
    },
    HeSuViSlot {
        name: "RL1",
        source: "RR",
        speaker: Speaker::BackRight,
        ear: Ear::Left,
    },
    HeSuViSlot {
        name: "C1",
        source: "C",
        speaker: Speaker::FrontCenter,
        ear: Ear::Right,
    },
];

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables a leg. `0`, `false`, empty, or any other value is disabled, so a gate
/// or profiling matrix that exports every flag as `0` cannot perturb a shipped
/// binary.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Read one sabotage switch from the environment with the affirmative-only
/// predicate. Test-only: a shipped build compiles the read out, and the stub
/// ignores the name, so a stray variable cannot perturb an exported set.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// Slot table, with an env-gated permutation so the order test can be shown to
/// discriminate (`ABRAS_SABOTAGE_HESUVI_PERMUTE=1` swaps slots 0 and 1).
fn slot_order() -> [HeSuViSlot; HESUVI_CHANNELS] {
    let mut slots = SLOTS;
    if sabotage_flag("ABRAS_SABOTAGE_HESUVI_PERMUTE") {
        slots.swap(0, 1);
    }
    slots
}

/// A rendered HeSuVi set: 14 channels, each [`HESUVI_RESPONSE_SAMPLES`] long.
#[derive(Clone, Debug)]
pub struct HeSuViHrirSet {
    channels: Vec<Vec<f32>>,
    sample_rate: u32,
}

impl HeSuViHrirSet {
    /// Assemble 14 channels from seven `(left, right)` pairs in
    /// [`Speaker::RENDER_ORDER`] order, zero-pad/truncate each to `n_samples`,
    /// and apply one global gain for `peak_dbfs`.
    ///
    /// This is the pure ordering + normalization step; [`Self::from_sofa`] is
    /// the measured-set loader that feeds it. Errors on a wrong pair count, an
    /// empty response, a silent/non-finite set, a peak that yields a
    /// non-finite normalization gain, or a gain that pushes the samples out of
    /// the f32 range (a silent export would be a file full of zeros that still
    /// looks valid).
    pub fn from_pairs(
        pairs: &[(Vec<f64>, Vec<f64>)],
        n_samples: usize,
        peak_dbfs: f64,
    ) -> Result<Self> {
        if pairs.len() != Speaker::RENDER_ORDER.len() {
            return Err(Error::msg(format!(
                "HeSuVi assembly needs {} (left, right) pairs, got {}",
                Speaker::RENDER_ORDER.len(),
                pairs.len()
            )));
        }
        if n_samples == 0 {
            return Err(Error::msg("HeSuVi response length must be nonzero"));
        }
        if !peak_dbfs.is_finite() {
            return Err(Error::msg("HeSuVi peak must be a finite dBFS value"));
        }
        let mut raw: Vec<Vec<f64>> = slot_order()
            .iter()
            .map(|slot| {
                let (left, right) = &pairs[slot.speaker.index()];
                let source = match slot.ear {
                    Ear::Left => left,
                    Ear::Right => right,
                };
                let mut out = vec![0.0_f64; n_samples];
                let len = source.len().min(n_samples);
                out[..len].copy_from_slice(&source[..len]);
                out
            })
            .collect();
        // SABOTAGE (env-gated, test-only): shift the response by one sample so
        // the no-pre-roll test can be shown red.
        if sabotage_flag("ABRAS_SABOTAGE_HESUVI_PREROLL") {
            for channel in &mut raw {
                channel.rotate_right(1);
            }
        }
        // `f64::max` returns the other operand when one side is NaN, so the old
        // fold hid a mixed NaN buffer behind its finite neighbours and passed the
        // refusal below. Propagate any non-finite sample instead: the refusal is
        // the point (a silent or corrupt export must not look valid).
        let old_fold = sabotage_flag("ABRAS_SABOTAGE_HESUVI_NAN_FOLD");
        let peak = raw
            .iter()
            .flat_map(|channel| channel.iter())
            .fold(0.0_f64, |m, v| {
                let a = v.abs();
                if old_fold {
                    m.max(a)
                } else if m.is_nan() || !a.is_finite() {
                    f64::NAN
                } else {
                    m.max(a)
                }
            });
        // SABOTAGE (env-gated, test-only): accept an all-zero set so the
        // silent-export refusal can be shown red. It only lifts this refusal
        // for a zero peak; a non-finite set still fails the gain check below.
        let accept_silent = sabotage_flag("ABRAS_SABOTAGE_HESUVI_SILENT_ACCEPT");
        if !accept_silent && (!peak.is_finite() || peak <= 0.0) {
            return Err(Error::msg(
                "HeSuVi assembly: the HRIR set is silent or non-finite; refusing to write \
                 an all-zero response",
            ));
        }
        // SABOTAGE (env-gated, test-only): skip the -2 dBFS normalization so
        // the peak test can be shown red.
        let gain = if (accept_silent && peak <= 0.0) || sabotage_flag("ABRAS_SABOTAGE_HESUVI_GAIN")
        {
            1.0
        } else {
            10f64.powf(peak_dbfs / 20.0) / peak
        };
        // The sample peak was checked above, but the gain itself can still leave
        // the finite range: a denormal peak overflows `10^(dBFS/20)/peak` to
        // infinity, and an absurd finite `peak_dbfs` underflows it to zero.
        // Either writes a file of inf/NaN or silent samples that still looks
        // exported.
        if !gain.is_finite() || gain <= 0.0 {
            return Err(Error::msg(format!(
                "HeSuVi assembly: peak {peak_dbfs} dBFS against a sample peak of {peak} \
                 yields a non-finite or zero gain; refusing the export"
            )));
        }
        let channels: Vec<Vec<f32>> = raw
            .iter()
            .map(|channel| channel.iter().map(|&v| (v * gain) as f32).collect())
            .collect();
        // SABOTAGE (env-gated, test-only): skip the f32-range refusal so the
        // extreme-dBFS test can be shown red. An accepted silent set is exempt
        // so the silent-switch leg can reach `Ok` (the f32 peak is 0 by
        // construction there).
        let silent_accepted = accept_silent && peak <= 0.0;
        if !silent_accepted && !sabotage_flag("ABRAS_SABOTAGE_HESUVI_F32_RANGE") {
            // A finite f64 gain does not guarantee finite f32 samples: +1000
            // dBFS scales every sample past `f32::MAX` to +inf, and -1000 dBFS
            // underflows the loudest sample to 0, which writes a silent file
            // that still looks exported.
            let f32_peak = channels
                .iter()
                .flat_map(|channel| channel.iter())
                .fold(0.0_f32, |peak, &v| peak.max(v.abs()));
            if !f32_peak.is_finite() || f32_peak <= 0.0 {
                return Err(Error::msg(format!(
                    "HeSuVi assembly: peak {peak_dbfs} dBFS does not survive the f32 cast \
                     (largest sample {f32_peak}); refusing the export"
                )));
            }
        }
        Ok(Self {
            channels,
            sample_rate: HESUVI_SAMPLE_RATE_HZ,
        })
    }

    /// Load a measured AES69 `SimpleFreeFieldHRIR` SOFA file at 48 kHz and
    /// assemble the 14 HeSuVi channels by nearest measured direction (the
    /// engine's measured-SOFA direct path, `MeasuredHead::nearest_hrirs`).
    ///
    /// Directions come from the same slot azimuths the Plus speaker bed uses:
    /// FL +30, FR -30, FC 0, SL +100, SR -100, BL +142.5, BR -142.5 degrees.
    pub fn from_sofa(path: &Path) -> Result<Self> {
        let head = MeasuredHead::load(path, HESUVI_SAMPLE_RATE_HZ, None, None, false)
            .map_err(Error::msg)?;
        let dirs: Vec<[f64; 3]> = Speaker::RENDER_ORDER
            .iter()
            .map(|speaker| sph_to_cart(speaker.azimuth_deg(), 0.0, 1.0))
            .collect();
        let pairs = head.nearest_hrirs(&dirs, HESUVI_RESPONSE_SAMPLES);
        Self::from_pairs(&pairs, HESUVI_RESPONSE_SAMPLES, HESUVI_PEAK_DBFS)
    }

    /// 14 channels in [`SLOTS`] order.
    #[must_use]
    pub fn channels(&self) -> &[Vec<f32>] {
        &self.channels
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn samples_per_channel(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Largest absolute sample across all 14 channels (after normalization).
    #[must_use]
    pub fn peak(&self) -> f32 {
        self.channels
            .iter()
            .flat_map(|channel| channel.iter())
            .fold(0.0_f32, |m, &v| m.max(v.abs()))
    }

    /// Write the interleaved 32-bit-float WAV (format tag 3, `fact` chunk) that
    /// kode54's converter and HeSuVi expect.
    pub fn write_wav(&self, path: &Path) -> Result<()> {
        let n = self.samples_per_channel();
        let mut interleaved = Vec::with_capacity(HESUVI_CHANNELS * n);
        for sample in 0..n {
            for channel in &self.channels {
                interleaved.push(channel[sample]);
            }
        }
        crate::wav::write_f32_fact(path, self.sample_rate, HESUVI_CHANNELS as u16, &interleaved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Seven distinguishable synthetic pairs: speaker `i` carries 10*(i+1) in
    /// the left ear and 10*(i+1)+1 in the right ear.
    fn synthetic_pairs(n: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
        (0..7)
            .map(|i| {
                (
                    vec![10.0 * (i as f64 + 1.0); n],
                    vec![10.0 * (i as f64 + 1.0) + 1.0; n],
                )
            })
            .collect()
    }

    /// A mixed NaN buffer used to hide behind its finite neighbours because
    /// `f64::max` returns the other operand, so the exporter normalized a
    /// corrupt set. Sabotage `ABRAS_SABOTAGE_HESUVI_NAN_FOLD=1` restores that
    /// fold and this test fails.
    #[test]
    fn non_finite_responses_are_rejected_not_normalized() {
        let n = 4;
        let mut mixed = synthetic_pairs(n);
        mixed[0].0[1] = f64::NAN;
        let err = HeSuViHrirSet::from_pairs(&mixed, n, HESUVI_PEAK_DBFS).unwrap_err();
        assert!(
            err.to_string().contains("non-finite"),
            "mixed NaN set must be refused as non-finite, got {err}"
        );

        let mut all_nan = synthetic_pairs(n);
        for (l, r) in &mut all_nan {
            l.fill(f64::NAN);
            r.fill(f64::NAN);
        }
        let err = HeSuViHrirSet::from_pairs(&all_nan, n, HESUVI_PEAK_DBFS).unwrap_err();
        assert!(
            err.to_string().contains("non-finite"),
            "all-NaN set must be refused as non-finite, got {err}"
        );
    }

    fn fixture_path() -> PathBuf {
        if let Some(path) = std::env::var_os("ABRAS_HESUVI_SOFA") {
            return PathBuf::from(path);
        }
        let home = std::env::var_os("HOME")
            .expect("HOME is unset; set ABRAS_HESUVI_SOFA to a measured SOFA file");
        PathBuf::from(home).join(".cache/abras-papers/validation/hutubs/pp1_HRIRs_measured.sofa")
    }

    #[test]
    fn channel_order_is_the_hesuvi_convention() {
        let n = 4;
        let set = HeSuViHrirSet::from_pairs(&synthetic_pairs(n), n, HESUVI_PEAK_DBFS).unwrap();
        // The literal table, so an edit to `SLOTS` is caught even without the
        // sabotage leg.
        let expected: [(Speaker, Ear); HESUVI_CHANNELS] = [
            (Speaker::FrontLeft, Ear::Left),
            (Speaker::FrontLeft, Ear::Right),
            (Speaker::SideLeft, Ear::Left),
            (Speaker::SideLeft, Ear::Right),
            (Speaker::BackLeft, Ear::Left),
            (Speaker::BackLeft, Ear::Right),
            (Speaker::FrontCenter, Ear::Left),
            (Speaker::FrontRight, Ear::Right),
            (Speaker::FrontRight, Ear::Left),
            (Speaker::SideRight, Ear::Right),
            (Speaker::SideRight, Ear::Left),
            (Speaker::BackRight, Ear::Right),
            (Speaker::BackRight, Ear::Left),
            (Speaker::FrontCenter, Ear::Right),
        ];
        let actual: Vec<(Speaker, Ear)> = SLOTS.iter().map(|s| (s.speaker, s.ear)).collect();
        assert_eq!(actual, expected);
        let names: Vec<&str> = SLOTS.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            [
                "L0", "R1", "SL0", "SR1", "RL0", "RR1", "C0", "R0", "L1", "SR0", "SL1", "RR0",
                "RL1", "C1"
            ]
        );
        let sources: Vec<&str> = SLOTS.iter().map(|s| s.source).collect();
        assert_eq!(
            sources,
            [
                "L", "L", "SL", "SL", "RL", "RL", "C", "R", "R", "SR", "SR", "RR", "RR", "C"
            ]
        );

        // Runtime ordering: each output channel must carry the HRIR of the
        // speaker/ear the slot names, after the one global gain. Raw values:
        // FL 10/11, FR 20/21, FC 30/31, SL 40/41, SR 50/51, BL 60/61, BR 70/71.
        let peak_raw = 71.0_f64;
        let gain = 10f64.powf(HESUVI_PEAK_DBFS / 20.0) / peak_raw;
        let expected_raw = [
            10.0, 11.0, 40.0, 41.0, 60.0, 61.0, 30.0, 21.0, 20.0, 51.0, 50.0, 71.0, 70.0, 31.0,
        ];
        assert_eq!(set.channels().len(), HESUVI_CHANNELS);
        for (index, (channel, &raw)) in set.channels().iter().zip(&expected_raw).enumerate() {
            let want = (raw * gain) as f32;
            assert_eq!(channel.len(), n, "channel {index} length");
            for (sample, &value) in channel.iter().enumerate() {
                assert_eq!(value, want, "channel {index} sample {sample}");
            }
        }
    }

    #[test]
    fn assembly_has_no_pre_roll_and_normalizes_to_minus_two_dbfs() {
        let n = 8;
        let mut pairs = vec![(vec![0.0_f64; n], vec![0.0_f64; n]); 7];
        // One impulse at sample 0 of FL's left ear -> HeSuVi channel 0 (L0).
        pairs[0].0[0] = 1.0;
        let set = HeSuViHrirSet::from_pairs(&pairs, n, HESUVI_PEAK_DBFS).unwrap();
        let peak_db = 20.0 * f64::from(set.peak()).log10();
        assert!(
            (peak_db - HESUVI_PEAK_DBFS).abs() < 1e-5,
            "peak {peak_db} dBFS"
        );
        let gain = 10f64.powf(HESUVI_PEAK_DBFS / 20.0) as f32;
        assert_eq!(
            set.channels()[0][0],
            gain,
            "impulse shifted to a later sample"
        );
        assert!(
            set.channels()[0][1..].iter().all(|&v| v == 0.0),
            "assembly introduced a tail"
        );
        for (index, channel) in set.channels().iter().enumerate().skip(1) {
            assert!(
                channel.iter().all(|&v| v == 0.0),
                "channel {index} should be silent, got {}",
                channel[0]
            );
        }
        assert_eq!(set.samples_per_channel(), n);
        assert_eq!(set.sample_rate(), HESUVI_SAMPLE_RATE_HZ);
    }

    /// An empty or all-zero set is refused: writing it would produce a
    /// valid-looking silent WAV. Sabotage
    /// `ABRAS_SABOTAGE_HESUVI_SILENT_ACCEPT=1` accepts the zero set, so the
    /// first `is_err` below panics.
    #[test]
    fn silent_or_wrong_sized_assembly_is_an_error() {
        let empty = vec![(Vec::new(), Vec::new()); 7];
        assert!(HeSuViHrirSet::from_pairs(&empty, 8, HESUVI_PEAK_DBFS).is_err());
        let wrong_count = vec![(vec![1.0], vec![1.0]); 6];
        assert!(HeSuViHrirSet::from_pairs(&wrong_count, 8, HESUVI_PEAK_DBFS).is_err());
        assert!(HeSuViHrirSet::from_pairs(&synthetic_pairs(4), 0, HESUVI_PEAK_DBFS).is_err());
        for peak_dbfs in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                HeSuViHrirSet::from_pairs(&synthetic_pairs(4), 4, peak_dbfs).is_err(),
                "peak {peak_dbfs} dBFS must be refused"
            );
        }
    }

    #[test]
    fn measured_sofa_renders_the_full_14_channel_set() {
        let path = fixture_path();
        assert!(
            path.exists(),
            "HeSuVi export fixture missing: {} — set ABRAS_HESUVI_SOFA to a measured \
             SimpleFreeFieldHRIR SOFA file; this test fails rather than skipping",
            path.display()
        );
        let set = HeSuViHrirSet::from_sofa(&path)
            .unwrap_or_else(|e| panic!("render {}: {e}", path.display()));
        assert_eq!(set.channels().len(), HESUVI_CHANNELS);
        for (index, channel) in set.channels().iter().enumerate() {
            assert_eq!(
                channel.len(),
                HESUVI_RESPONSE_SAMPLES,
                "channel {index} length"
            );
            assert!(
                channel.iter().any(|&v| v != 0.0),
                "channel {index} is silent"
            );
            assert!(
                channel.iter().all(|v| v.is_finite()),
                "channel {index} is non-finite"
            );
        }
        let peak_db = 20.0 * f64::from(set.peak()).log10();
        assert!(
            (peak_db - HESUVI_PEAK_DBFS).abs() < 1e-3,
            "peak {peak_db} dBFS"
        );
        // FL left and right are different measured directions; a table that
        // duplicated one ear into both channels would pass a per-channel
        // energy check but fail this one.
        assert!(
            set.channels()[0]
                .iter()
                .zip(&set.channels()[1])
                .any(|(a, b)| a != b),
            "FL->L and FL->R are identical"
        );
    }

    #[test]
    fn missing_sofa_fails_loudly() {
        let err = HeSuViHrirSet::from_sofa(Path::new("/nonexistent/abras-hesuvi.sofa"))
            .expect_err("a missing SOFA file must be an error, never an empty set")
            .to_string();
        assert!(err.contains("abras-hesuvi.sofa"), "unhelpful error: {err}");
    }

    #[test]
    fn exported_wav_is_tag3_float_with_fact_chunk() {
        let n = HESUVI_RESPONSE_SAMPLES;
        let set = HeSuViHrirSet::from_pairs(&synthetic_pairs(n), n, HESUVI_PEAK_DBFS).unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("abras-hesuvi-{}-{stamp}.wav", std::process::id()));
        set.write_wav(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let le32 = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let le16 = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let data_len = HESUVI_RESPONSE_SAMPLES * HESUVI_CHANNELS * 4;
        assert_eq!(bytes.len(), 56 + data_len);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(le32(4) as usize, bytes.len() - 8);
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(le32(16), 16, "classic fmt chunk size");
        assert_eq!(le16(20), 3, "format tag must be IEEE float, not extensible");
        assert_eq!(le16(22), 14);
        assert_eq!(le32(24), 48_000);
        assert_eq!(le32(28), 48_000 * 56);
        assert_eq!(le16(32), 56, "block align");
        assert_eq!(le16(34), 32, "bits per sample");
        assert_eq!(&bytes[36..40], b"fact", "kode54 reads fact right after fmt");
        assert_eq!(le32(40), 4);
        assert_eq!(le32(44) as usize, HESUVI_RESPONSE_SAMPLES);
        assert_eq!(&bytes[48..52], b"data");
        assert_eq!(le32(52) as usize, data_len);
        // First interleaved frame is channel 0..13 at sample 0.
        for channel in 0..HESUVI_CHANNELS {
            let at = 56 + channel * 4;
            let value =
                f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
            assert_eq!(
                value,
                set.channels()[channel][0],
                "interleave channel {channel}"
            );
        }
    }

    /// The normalization gain is `10^(peak_dbfs/20) / peak`. The set refusal
    /// checks the samples, not the gain, so a denormal peak overflowed the gain
    /// to infinity and an absurd but finite `peak_dbfs` underflowed it to zero;
    /// both produced a file of inf/NaN or silent samples that looked exported.
    #[test]
    fn degenerate_normalization_gain_is_refused() {
        let n = 4;
        let mut denormal = vec![(vec![0.0_f64; n], vec![0.0_f64; n]); 7];
        denormal[0].0[0] = f64::from_bits(1);
        let err = HeSuViHrirSet::from_pairs(&denormal, n, HESUVI_PEAK_DBFS).unwrap_err();
        assert!(err.to_string().contains("gain"), "denormal peak: {err}");
        for peak_dbfs in [-1.0e308, 1.0e308] {
            let err = HeSuViHrirSet::from_pairs(&synthetic_pairs(n), n, peak_dbfs).unwrap_err();
            assert!(
                err.to_string().contains("gain"),
                "peak {peak_dbfs} dBFS: {err}"
            );
        }
    }

    /// +1000 dBFS gives a finite f64 gain of 1e50, so the gain check passes,
    /// but every sample casts to f32 +inf; -1000 dBFS casts the loudest sample
    /// to 0 and writes a silent WAV. Both must be refused.
    /// Sabotage `ABRAS_SABOTAGE_HESUVI_F32_RANGE=1` skips the refusal and makes
    /// this test fail.
    #[test]
    fn a_gain_that_leaves_the_f32_range_is_refused() {
        let n = 4;
        for peak_dbfs in [1_000.0, -1_000.0] {
            let err = HeSuViHrirSet::from_pairs(&synthetic_pairs(n), n, peak_dbfs).unwrap_err();
            assert!(
                err.to_string().contains("f32"),
                "peak {peak_dbfs} dBFS must be refused at the f32 cast, got {err}"
            );
        }
    }

    /// Sabotage switches are affirmative-only: a gate or profiling matrix that
    /// exports every flag as `0`, `false`, or empty must not perturb the exporter.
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
        // Exercise the environment path under a name no production switch uses.
        let name = "ABRAS_SABOTAGE_TEST_HESUVI_SEMANTICS";
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::remove_var(name) };
        assert!(!sabotage_flag(name), "unset must be disabled");
        for off in ["0", "false", ""] {
            // SAFETY: single-threaded test setup, no concurrent env access.
            unsafe { std::env::set_var(name, off) };
            assert!(!sabotage_flag(name), "{off:?} must be disabled");
        }
        for on in ["1", "true"] {
            // SAFETY: single-threaded test setup, no concurrent env access.
            unsafe { std::env::set_var(name, on) };
            assert!(sabotage_flag(name), "{on:?} must be enabled");
        }
        // SAFETY: single-threaded test setup, no concurrent env access.
        unsafe { std::env::remove_var(name) };
        assert!(!sabotage_flag(name), "removed must be disabled");
    }
}
