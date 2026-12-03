//! Transaural crosstalk cancellation (XTC) for two loudspeakers.
//!
//! Two speakers in front of one listener each reach both ears. Plain stereo
//! therefore collapses into the segment between the speakers, because the right
//! ear hears the left speaker too (and vice versa). XTC feeds each speaker an
//! anti-signal derived from the *other* channel so the two contributions cancel
//! at the far ear: the left ear receives essentially only the left channel and
//! the right ear only the right one, restoring headphone-like separation from
//! real speakers.
//!
//! # What this implements, and what it deliberately does not
//!
//! Patent hygiene: the code builds only on expired or openly published work.
//!
//! * Atal & Schroeder (1962/1966, US 3,236,949, expired 1983) and Cooper &
//!   Bauck (JAES 1989): the basic 2×2 transaural inversion.
//! * Kirkeby, Nelson, Hamada & Orduña-Bustamante (IEEE TSAP 1998): Tikhonov
//!   regularization for a fast, stable multichannel deconvolution,
//!   `H(ω) = (CᴴC + βI)⁻¹ Cᴴ e^{−jωτ}`.
//! * Takeuchi & Nelson (JASA 2002), OSD: the singular-value decomposition
//!   `C(ω) = UΣVᴴ` and limiting the inverse by `σ_min` instead of inverting an
//!   ill-conditioned matrix blindly. This is also the exact explanation of the
//!   ringing frequencies `f_ring = n·c/(2Δr)`.
//! * Lentz & Schmitz (AES 21st Conf. 2002): recomputing the delays and
//!   directions from a tracked listener position ([`XtcProcessor::retune_for_pose`]).
//!
//! No BACCH SU-XTC / FDRP or any other Choueiri-specific formula is implemented
//! here. The crossover, equalization and regularization below are the classical
//! published ones named above.
//!
//! # Signal model
//!
//! [`XtcConfig`] fixes the speaker span and distance. The crosstalk matrix at
//! frequency `f` is
//!
//! ```text
//! C(f) = [[ H_LL(f)·e^(−jωτ_LL),  H_LR(f)·e^(−jωτ_LR) ],
//!         [ H_RL(f)·e^(−jωτ_RL),  H_RR(f)·e^(−jωτ_RR) ]]
//! ```
//!
//! where row is the ear (left, right), column is the speaker (left, right),
//! `H_ij` is the listener's own HRTF at that speaker direction (a measured
//! `SimpleFreeFieldHrir`, a caller-supplied HRIR pair, or a rigid-sphere model),
//! and `τ_ij = ‖p_ear,i − p_speaker,j‖ / c` uses the exact thermodynamic speed
//! of sound from [`AtmosphereCfg::speed_of_sound_m_s`].
//!
//! The filters `P = C⁻¹` (regularized) are synthesized into four causal FIRs,
//! delayed by `modeling_delay` so that no path is an advance. Frequencies below
//! `bass_hz` bypass the XTC filters entirely through a 4th-order Linkwitz–Riley
//! crossover: the head is acoustically transparent down there, cancellation
//! would need enormous anti-signal, and the drivers would pay for it in
//! excursion.
//!
//! The synthesis is band-limited: between `bass_hz` and 90% of the first ring
//! `f_ring = c/(2Δr)` the inverse runs as designed, and outside that band the
//! diagonal fades to a pure modeling delay while the anti channel fades to
//! zero. Above the first ring the 2×2 system has no stable inverse, and the
//! unwindowed regularized filters ring there for tens of milliseconds — the
//! truncated tail would be audible as a smear. Outside the band, sending each
//! channel to its own speaker is also the only physically meaningful choice:
//! no anti-signal can cancel a wrapped phase difference.
//!
//! # What the processor adds
//!
//! [`XtcProcessor::process_planar`] filters interleaved streams in place. It is
//! `f64`, uses no fused multiply-add, and introduces exactly
//! [`XtcReport::modeling_delay_samples`] samples of latency.

use std::sync::OnceLock;

use crate::atmosphere::AtmosphereCfg;
use crate::error::{Error, Result};
use crate::fft::{Complex, FftPlan};
use crate::sofa::SimpleFreeFieldHrir;
use crate::tracking::Pose;

/// One speaker's HRIR pair for the design pose: the response at the left ear
/// and at the right ear. Both are time-domain, causal, at
/// [`XtcConfig::sample_rate`].
///
/// # Delay contract
///
/// These are measured responses: each HRIR must carry its own acoustic onset
/// delay (the propagation time from that speaker to that ear). The design adds
/// no further propagation term, so a delay-free synthetic pair is not a valid
/// input to [`XtcProcessor::from_hrirs`] and will not produce a working
/// canceller. Only the analytic [`XtcProcessor::from_sphere`] model, whose
/// response has no delay of its own, gets the geometry term added.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeakerHrir {
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

impl SpeakerHrir {
    fn validate(&self, name: &str, n_fft: usize) -> Result<()> {
        for (ear, hrir) in [("left", &self.left), ("right", &self.right)] {
            if hrir.is_empty() {
                return Err(Error::msg(format!(
                    "XTC {name} speaker: the {ear}-ear HRIR is empty"
                )));
            }
            if hrir.len() > n_fft {
                return Err(Error::msg(format!(
                    "XTC {name} speaker: the {ear}-ear HRIR has {} taps, more than the \
                     {n_fft}-point design FFT",
                    hrir.len()
                )));
            }
            if hrir.iter().any(|v| !v.is_finite()) {
                return Err(Error::msg(format!(
                    "XTC {name} speaker: the {ear}-ear HRIR contains a non-finite sample"
                )));
            }
        }
        Ok(())
    }
}

/// Physical and numerical configuration of the transaural stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XtcConfig {
    /// Processing sample rate, Hz.
    pub sample_rate: f64,
    /// Half-angle of the speaker span, degrees. The speakers sit at `±span`
    /// around straight ahead (`span = 20` is a 40° total stage).
    pub span_deg: f64,
    /// Distance from the listener's head centre to each speaker, metres.
    pub dist_m: f64,
    /// Half the inter-ear distance, metres (ear at ±radius on the lateral axis).
    pub ear_radius_m: f64,
    /// Tikhonov regularization, relative to the smoothed largest singular value
    /// of `C`. `0` disables the Tikhonov term; the `σ_min` floor still applies.
    pub reg_beta: f64,
    /// `σ_min` floor as a fraction of the smoothed largest singular value. The
    /// inverse of a singular value below this floor is ramped linearly instead
    /// of exploding (Takeuchi & Nelson OSD limiting).
    pub sigma_floor: f64,
    /// Linkwitz–Riley 4th-order bass-bypass crossover, Hz. `0` disables the
    /// bypass and runs the XTC filters over the full band.
    pub bass_hz: f64,
    /// Length of each of the four synthesized FIRs, samples.
    pub taps: usize,
    /// Design FFT size, power of two and comfortably larger than `taps`.
    pub n_fft: usize,
    /// Delay inserted into all four filters so the earliest path stays causal.
    /// `None` selects the adaptive default: `taps / 2` while that covers the
    /// longest speaker-to-ear path, otherwise the first integer delay above it
    /// (capped before the tail fade). [`Self::effective_modeling_delay_samples`]
    /// reports the value a design at a given pose will use.
    pub modeling_delay_samples: Option<usize>,
    /// Air state used for the propagation delays.
    pub atmosphere: AtmosphereCfg,
    /// `false` keeps the module cold; the CLI only builds a processor when the
    /// user asked for XTC, and callers that store a config can carry the switch.
    pub enabled: bool,
}

impl Default for XtcConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000.0,
            span_deg: 20.0,
            dist_m: 0.9,
            ear_radius_m: 0.0875,
            reg_beta: 0.02,
            sigma_floor: 0.03,
            bass_hz: 120.0,
            taps: 2048,
            n_fft: 8192,
            modeling_delay_samples: None,
            atmosphere: AtmosphereCfg::default(),
            enabled: true,
        }
    }
}

impl XtcConfig {
    /// Check every knob before any allocation or filter design.
    pub fn validate(&self) -> Result<()> {
        let finite = |v: f64| v.is_finite();
        if !finite(self.sample_rate) || !(8_000.0..=384_000.0).contains(&self.sample_rate) {
            return Err(Error::msg(format!(
                "XTC sample rate must be in 8000..=384000 Hz, got {}",
                self.sample_rate
            )));
        }
        if !finite(self.span_deg) || !(1.0..=60.0).contains(&self.span_deg) {
            return Err(Error::msg(format!(
                "XTC speaker half-span must be in 1..=60 degrees, got {}",
                self.span_deg
            )));
        }
        if !finite(self.dist_m) || !(0.2..=4.0).contains(&self.dist_m) {
            return Err(Error::msg(format!(
                "XTC speaker distance must be in 0.2..=4.0 m, got {}",
                self.dist_m
            )));
        }
        if !finite(self.ear_radius_m) || !(0.04..=0.13).contains(&self.ear_radius_m) {
            return Err(Error::msg(format!(
                "XTC ear radius must be in 0.04..=0.13 m, got {}",
                self.ear_radius_m
            )));
        }
        if !finite(self.reg_beta) || !(0.0..=10.0).contains(&self.reg_beta) {
            return Err(Error::msg(format!(
                "XTC Tikhonov beta must be in 0..=10 (relative), got {}",
                self.reg_beta
            )));
        }
        if !finite(self.sigma_floor) || !(0.0..=1.0).contains(&self.sigma_floor) {
            return Err(Error::msg(format!(
                "XTC sigma floor must be in 0..=1 (relative), got {}",
                self.sigma_floor
            )));
        }
        if !finite(self.bass_hz) || self.bass_hz < 0.0 || self.bass_hz >= self.sample_rate * 0.45 {
            return Err(Error::msg(format!(
                "XTC bass crossover must be in 0..{} Hz (or 0 to disable), got {}",
                self.sample_rate * 0.45,
                self.bass_hz
            )));
        }
        if !self.n_fft.is_power_of_two() || self.n_fft < 1024 {
            return Err(Error::msg(format!(
                "XTC design FFT size must be a power of two >= 1024, got {}",
                self.n_fft
            )));
        }
        if self.taps < 32 || self.taps > self.n_fft / 2 {
            return Err(Error::msg(format!(
                "XTC filter length must be in 32..={} taps, got {}",
                self.n_fft / 2,
                self.taps
            )));
        }
        if let Some(delay) = self.modeling_delay_samples
            && (delay == 0 || delay >= self.taps)
        {
            return Err(Error::msg(format!(
                "XTC modeling delay must be in 1..{} samples, got {delay}",
                self.taps
            )));
        }
        self.atmosphere
            .validate()
            .map_err(|e| Error::msg(format!("XTC atmosphere: {e}")))?;
        Ok(())
    }

    /// Longest speaker-to-ear propagation delay for `pose`, in samples.
    ///
    /// The same geometry the design uses (span, distance, ear radius and air
    /// state), exposed so callers that report or account latency do not
    /// re-derive it. The config is used as-is; call [`Self::validate`] first if
    /// its knobs came from untrusted input.
    pub fn max_propagation_delay_samples(&self, pose: Pose) -> f64 {
        let speed = self.atmosphere.speed_of_sound_m_s();
        Geometry::new(self, speed, pose)
            .delays_seconds
            .iter()
            .flatten()
            .fold(0.0_f64, |m, &v| m.max(v))
            * self.sample_rate
    }

    /// The modeling delay a design at `pose` uses: the explicit
    /// [`Self::modeling_delay_samples`] when set, otherwise the adaptive
    /// default that covers [`Self::max_propagation_delay_samples`].
    pub fn effective_modeling_delay_samples(&self, pose: Pose) -> usize {
        self.modeling_delay_samples.unwrap_or_else(|| {
            default_modeling_delay(self.taps, self.max_propagation_delay_samples(pose))
        })
    }
}

/// What the designed stage did, for the CLI report and the log.
#[derive(Clone, Debug, PartialEq)]
pub struct XtcReport {
    pub enabled: bool,
    pub span_deg: f64,
    pub dist_m: f64,
    pub bass_hz: f64,
    pub taps: usize,
    /// Latency the processor adds, samples.
    pub modeling_delay_samples: usize,
    /// `τ_ij` at the design pose, in samples, rows ears and columns speakers.
    pub delays_samples: [[f64; 2]; 2],
    /// Lowest OSD ring frequency of the geometry, Hz (`c / (2·max path difference)`).
    pub first_ring_hz: f64,
    /// Largest spectral magnitude of the four designed filters, dB (0 dB is the
    /// flat ipsilateral reference after equalization).
    pub max_filter_gain_db: f64,
    /// Predicted crosstalk separation at the design pose in the working band,
    /// measured 1-ERB-wide on the actual truncated FIRs: dB of ipsilateral over
    /// contralateral power.
    pub predicted_separation_db: f64,
    /// Largest 1-ERB deviation of the ipsilateral response from its band mean, dB.
    pub predicted_flatness_db: f64,
    /// Working band used by the two predictions, Hz.
    pub working_band_hz: [f64; 2],
}

/// A designed transaural crosstalk canceller.
#[derive(Clone)]
pub struct XtcProcessor {
    cfg: XtcConfig,
    head: HeadModel,
    /// `fir[source][destination]`; source and destination are L/R channel indices.
    fir: [[Vec<f64>; 2]; 2],
    report: XtcReport,
    /// Ring history of the high-passed input, one per source channel.
    history: [Vec<f64>; 2],
    /// Ring history of the low band, so the bypass exits at the same time as
    /// the FIR's direct path.
    low_history: [Vec<f64>; 2],
    /// Samples the bypass is delayed by; equals the modeling delay, or 0 under
    /// the alignment sabotage.
    low_delay: usize,
    /// Write cursor shared by both history rings.
    cursor: usize,
    /// LR4 bass split, one per input channel.
    bass: [Lr4Split; 2],
    /// Whether the last design ran with the anti channel zeroed (sabotage leg).
    anti_disabled: bool,
}

impl XtcProcessor {
    /// Design from an explicit pair of speaker HRIRs (left speaker first).
    ///
    /// This is the wiring point for a measured head: the caller asks its SOFA
    /// set for the HRIR at each speaker direction and hands the two pairs over.
    /// The pairs are measured responses and must already carry their own onset
    /// delay (see [`SpeakerHrir`]); the design adds no propagation term.
    pub fn from_hrirs(cfg: &XtcConfig, speakers: &[SpeakerHrir; 2]) -> Result<Self> {
        cfg.validate()?;
        speakers[0].validate("left", cfg.n_fft)?;
        speakers[1].validate("right", cfg.n_fft)?;
        let head = HeadModel::Fixed(speakers.clone());
        Self::design(cfg, head, Pose::ZERO)
    }

    /// Design from a `SimpleFreeFieldHRIR` SOFA record already at
    /// [`XtcConfig::sample_rate`]. The nearest measured direction to each
    /// speaker is used; if the listener moves, [`Self::retune_for_pose`]
    /// re-queries the set at the new directions.
    ///
    /// Refused: a nonzero AES69 `Data.Delay`. It is a delay *additional* to
    /// `Data.IR`, and this design reads `Data.IR` only, so accepting it would
    /// silently drop part of the ITD (the same convention as
    /// [`crate::localization::BinauralHrirSet::from_sofa`] and
    /// [`crate::sofa::customize_sofa_itd`]).
    pub fn from_sofa(cfg: &XtcConfig, sofa: &SimpleFreeFieldHrir) -> Result<Self> {
        cfg.validate()?;
        if sofa.n > cfg.n_fft {
            return Err(Error::msg(format!(
                "XTC/ SOFA HRIRs are {} taps, longer than the {}-point design FFT",
                sofa.n, cfg.n_fft
            )));
        }
        if (sofa.sampling_rate_hz - cfg.sample_rate).abs() > 0.5 {
            return Err(Error::msg(format!(
                "XTC/ SOFA sample-rate mismatch: the set is {:.1} Hz and the processor is \
                 {:.1} Hz; load it at the render rate first",
                sofa.sampling_rate_hz, cfg.sample_rate
            )));
        }
        if sofa.r < 2 {
            return Err(Error::msg(format!(
                "XTC needs a two-receiver SOFA set (left ear, right ear); this one has {}",
                sofa.r
            )));
        }
        sofa.validate()?;
        if !sabotage_sofa_ignore_delay()
            && let Some(index) = sofa.delay_samples.iter().position(|&d| d != 0.0)
        {
            return Err(Error::msg(format!(
                "XTC/ SOFA Data.Delay is nonzero ({:.6} samples for measurement {index}); \
                 AES69 defines it as a delay additional to Data.IR and this design reads \
                 Data.IR only — bake the delay into the IR first",
                sofa.delay_samples[index]
            )));
        }
        Self::design(cfg, HeadModel::Sofa(Box::new(sofa.clone())), Pose::ZERO)
    }

    /// Design from the built-in rigid-sphere model: a transparent ipsilateral
    /// path and a first-order head-shadow low-pass on the contralateral one.
    /// Useful without a personal SOFA set; a measured head gives a wider sweet
    /// spot and better high-frequency separation.
    pub fn from_sphere(cfg: &XtcConfig) -> Result<Self> {
        cfg.validate()?;
        Self::design(cfg, HeadModel::Sphere, Pose::ZERO)
    }

    fn design(cfg: &XtcConfig, head: HeadModel, pose: Pose) -> Result<Self> {
        let design = Design::new(cfg, &head, pose)?;
        let low_delay = bypass_delay_for(&design.report);
        Ok(Self {
            cfg: *cfg,
            head,
            fir: design.fir,
            report: design.report,
            history: std::array::from_fn(|_| vec![0.0; cfg.taps]),
            low_history: std::array::from_fn(|_| vec![0.0; cfg.taps]),
            low_delay,
            cursor: 0,
            bass: [
                Lr4Split::new(cfg.bass_hz, cfg.sample_rate),
                Lr4Split::new(cfg.bass_hz, cfg.sample_rate),
            ],
            anti_disabled: sabotage_no_anti(),
        })
    }

    /// The measured behaviour of the current filters.
    pub fn report(&self) -> &XtcReport {
        &self.report
    }

    /// The configuration the processor was designed with.
    pub fn config(&self) -> &XtcConfig {
        &self.cfg
    }

    /// Latency the stage adds, in samples.
    pub fn latency_samples(&self) -> usize {
        self.report.modeling_delay_samples
    }

    /// Recompute delays, HRTF directions and the four FIRs for a new listener
    /// pose (Lentz & Schmitz). The caller invokes this once per accepted
    /// tracking packet; the sample FIFO inside the processor is not flushed, so
    /// the switch is a hard retune, not a smooth crossfade.
    pub fn retune_for_pose(&mut self, pose: &Pose) -> Result<()> {
        if sabotage_retune_frozen() {
            return Ok(());
        }
        let design = Design::new(&self.cfg, &self.head, *pose)?;
        // The bypass delay belongs to the design, not the processor: it must
        // follow the new FIR's direct path. A stale `low_delay` leaves the LR4
        // low band at the old pose's delay, so the two bands no longer sum to
        // an allpass and the crossover notches.
        if !sabotage_retune_low_delay_stale() {
            self.low_delay = bypass_delay_for(&design.report);
        }
        self.fir = design.fir;
        self.report = design.report;
        self.anti_disabled = sabotage_no_anti();
        self.reset();
        Ok(())
    }

    /// Predicted 1-ERB separation with the *current* filters against the
    /// crosstalk matrix at `pose`. This is the number the moving-listener gate
    /// compares: a frozen filter collapses, a retuned one does not.
    pub fn separation_db_at_pose(&self, pose: &Pose) -> Result<f64> {
        let c = c_matrix(&self.cfg, &self.head, *pose)?;
        let h = fir_spectra(&self.fir, self.cfg.n_fft);
        Ok(erb_separation_db(
            &c,
            &h,
            self.cfg.n_fft,
            self.cfg.sample_rate,
            self.report.working_band_hz[0],
            self.report.working_band_hz[1],
        ))
    }

    /// First measured OSD ring frequency of the current geometry, Hz.
    pub fn first_ring_hz(&self) -> f64 {
        self.report.first_ring_hz
    }

    /// True when the last design ran with the anti channel zeroed. Only the
    /// `ABRAS_SABOTAGE_XTC_NO_ANTI` test leg makes this true.
    pub fn anti_channel_disabled(&self) -> bool {
        self.anti_disabled
    }

    /// Drop the filter history. Call between unrelated streams; the design is
    /// untouched.
    pub fn reset(&mut self) {
        for h in &mut self.history {
            h.fill(0.0);
        }
        for h in &mut self.low_history {
            h.fill(0.0);
        }
        self.cursor = 0;
        for b in &mut self.bass {
            *b = Lr4Split::new(self.cfg.bass_hz, self.cfg.sample_rate);
        }
    }

    /// Filter one block in place. `left` and `right` are the two input/output
    /// channels and must be the same length.
    pub fn process_planar(&mut self, left: &mut [f64], right: &mut [f64]) -> Result<()> {
        if left.len() != right.len() {
            return Err(Error::msg(format!(
                "XTC block must have equal channel lengths, got {} and {}",
                left.len(),
                right.len()
            )));
        }
        let taps = self.cfg.taps;
        let bypass = self.cfg.bass_hz > 0.0;
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let in_l = *l;
            let in_r = *r;
            let (low_l, high_l) = if bypass {
                self.bass[0].split(in_l)
            } else {
                (0.0, in_l)
            };
            let (low_r, high_r) = if bypass {
                self.bass[1].split(in_r)
            } else {
                (0.0, in_r)
            };
            self.history[0][self.cursor] = high_l;
            self.history[1][self.cursor] = high_r;
            self.low_history[0][self.cursor] = low_l;
            self.low_history[1][self.cursor] = low_r;
            // The FIR's direct path peaks at the modeling delay; the low band
            // must leave the split at the same instant or the crossover sums
            // two bands that are tens of milliseconds apart.
            let low_idx = (self.cursor + taps - self.low_delay) % taps;
            let mut out_l = self.low_history[0][low_idx];
            let mut out_r = self.low_history[1][low_idx];
            let mut idx = self.cursor;
            for k in 0..taps {
                let hl = self.history[0][idx];
                let hr = self.history[1][idx];
                out_l += self.fir[0][0][k] * hl + self.fir[1][0][k] * hr;
                out_r += self.fir[0][1][k] * hl + self.fir[1][1][k] * hr;
                idx = if idx == 0 { taps - 1 } else { idx - 1 };
            }
            *l = out_l;
            *r = out_r;
            self.cursor = if self.cursor + 1 == taps {
                0
            } else {
                self.cursor + 1
            };
        }
        Ok(())
    }

    /// Convenience wrapper over [`Self::process_planar`] for one interleaved
    /// block (`L, R, L, R, …`). The buffer must have even length.
    pub fn process_interleaved(&mut self, interleaved: &mut [f64]) -> Result<()> {
        if !interleaved.len().is_multiple_of(2) {
            return Err(Error::msg(format!(
                "XTC interleaved block must have an even length, got {}",
                interleaved.len()
            )));
        }
        let mut left = Vec::with_capacity(interleaved.len() / 2);
        let mut right = Vec::with_capacity(interleaved.len() / 2);
        for pair in interleaved.as_chunks::<2>().0 {
            left.push(pair[0]);
            right.push(pair[1]);
        }
        self.process_planar(&mut left, &mut right)?;
        for (pair, (&l, &r)) in interleaved
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(left.iter().zip(right.iter()))
        {
            pair[0] = l;
            pair[1] = r;
        }
        Ok(())
    }
}

/// Where the ear responses come from.
#[derive(Clone)]
enum HeadModel {
    /// Two speaker HRIR pairs fixed at the design pose.
    Fixed([SpeakerHrir; 2]),
    /// A measured set; directions are re-queried when the listener moves.
    Sofa(Box<SimpleFreeFieldHrir>),
    /// Rigid-sphere model, direction-dependent.
    Sphere,
}

/// Default modeling delay: `taps / 2` when that covers the longest
/// speaker-to-ear path, otherwise the first integer delay above the path delay,
/// capped at `taps - TAIL_FADE_TAPS` so the direct path lands before the tail
/// fade that shapes the inverse's ringing.
///
/// `taps / 2` is the historical default and stays bit-exact at 48 kHz/0.9 m
/// (129.9 path samples). A validated high rate or long distance can exceed it —
/// 4 m at 96 kHz is 1122.1 path samples, 0.9 m at 384 kHz is 1039.5 — and the
/// default config must not refuse geometry that its own `validate()` accepts.
fn default_modeling_delay(taps: usize, max_delay_samples: f64) -> usize {
    let half = taps / 2;
    if (half as f64) > max_delay_samples {
        return half;
    }
    (max_delay_samples.floor() as usize + 1).min(taps.saturating_sub(TAIL_FADE_TAPS))
}

/// Samples the LR4 bypass must delay the low band by so it leaves the split
/// at the FIR's direct-path peak. The `ABRAS_SABOTAGE_XTC_NO_BASS_DELAY` leg
/// forces 0, reproducing the pre-fix misalignment.
fn bypass_delay_for(report: &XtcReport) -> usize {
    if sabotage_no_bass_delay() {
        0
    } else {
        report.modeling_delay_samples
    }
}

struct Design {
    fir: [[Vec<f64>; 2]; 2],
    report: XtcReport,
}

impl Design {
    fn new(cfg: &XtcConfig, head: &HeadModel, pose: Pose) -> Result<Self> {
        cfg.validate()?;
        let speed = cfg.atmosphere.speed_of_sound_m_s();
        let geometry = Geometry::new(cfg, speed, pose);
        let n_bins = cfg.n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..n_bins)
            .map(|k| k as f64 * cfg.sample_rate / cfg.n_fft as f64)
            .collect();
        let max_delay = cfg.max_propagation_delay_samples(pose);
        let delay_samples = match (cfg.modeling_delay_samples, sabotage_half_delay()) {
            (Some(explicit), _) => explicit,
            // Sabotage: keep the pre-fix fixed `taps / 2` default even when the
            // longest propagation path exceeds it.
            (None, true) => cfg.taps / 2,
            (None, false) => cfg.effective_modeling_delay_samples(pose),
        };
        if (delay_samples as f64) <= max_delay {
            return Err(Error::msg(format!(
                "XTC modeling delay {delay_samples} samples does not cover the {:.1}-sample \
                 propagation delay of this geometry; the delay must stay before the \
                 {TAIL_FADE_TAPS}-tap tail fade of a {}-tap design — shorten the speaker \
                 distance or raise taps",
                max_delay, cfg.taps
            )));
        }
        // `fade_tail` tapers the last `TAIL_FADE_TAPS` taps to zero, so a direct
        // path that lands inside the fade reaches the output attenuated to
        // nothing. The default already caps below it; refuse an explicit delay
        // there instead of designing a dead direct path.
        let max_fit = cfg.taps.saturating_sub(TAIL_FADE_TAPS);
        if delay_samples > max_fit && !sabotage_delay_in_fade() {
            return Err(Error::msg(format!(
                "XTC modeling delay {delay_samples} samples lands in the {TAIL_FADE_TAPS}-tap \
                 tail fade of a {}-tap design (the last usable tap is {max_fit}); the direct \
                 path would be attenuated to nothing",
                cfg.taps
            )));
        }

        let c = c_matrix(cfg, head, pose)?;

        let anti_disabled = sabotage_no_anti();
        let unclamped = sabotage_sigma_unclamped();
        let mut p: Vec<Mat2> = c
            .iter()
            .map(|m| {
                // P maps source channel (ear signal) to speaker feed:
                // `p[speaker][source]`. The anti channel is the off-diagonal.
                let mut p = regularized_inverse(m, cfg.reg_beta, cfg.sigma_floor, !unclamped);
                if anti_disabled {
                    p[0][1] = Complex::ZERO;
                    p[1][0] = Complex::ZERO;
                }
                p
            })
            .collect();
        equalize_ipsilateral(&mut p, &c, &freqs);

        let path_diff = geometry.max_path_difference_seconds();
        let first_ring = if path_diff > 0.0 {
            (0.5 / path_diff).min(cfg.sample_rate * 0.5)
        } else {
            cfg.sample_rate * 0.5
        };
        let band_lo = if cfg.bass_hz > 0.0 {
            cfg.bass_hz.max(200.0)
        } else {
            200.0
        };
        let band_hi = (first_ring * 0.9)
            .min(cfg.sample_rate * 0.45)
            .max(band_lo + 200.0);
        // The inverse only means something above the crossover and below the
        // first ring: under the crossover the LR4 bypass owns the band, and
        // above the ring the 2x2 system has no stable inverse — the
        // regularized filters there ring for tens of milliseconds and would
        // be cut by the truncation. Outside the band the direct path (a pure
        // modeling delay) takes over and the anti channel is zero.
        let win_lo = cfg.bass_hz;

        let plan = FftPlan::new(cfg.n_fft);
        let mut scratch = vec![Complex::ZERO; cfg.n_fft];
        let mut fir = [
            [vec![0.0; cfg.taps], vec![0.0; cfg.taps]],
            [vec![0.0; cfg.taps], vec![0.0; cfg.taps]],
        ];
        for (src, row) in fir.iter_mut().enumerate() {
            for (dst, taps) in row.iter_mut().enumerate() {
                let mut bins = vec![Complex::ZERO; n_bins];
                for (k, bin) in bins.iter_mut().enumerate() {
                    let w = 2.0 * std::f64::consts::PI * freqs[k];
                    let direct =
                        Complex::from_polar(1.0, -w * delay_samples as f64 / cfg.sample_rate);
                    let weight = design_window(freqs[k], win_lo, band_hi, cfg.sample_rate * 0.5);
                    // `p` is [speaker][source]; the FIR is [source][speaker].
                    let inverse = p[k][dst][src].mul(direct).scale(weight);
                    *bin = if dst == src {
                        inverse.add(direct.scale(1.0 - weight))
                    } else {
                        inverse
                    };
                }
                let mut time = vec![0.0_f64; cfg.n_fft];
                plan.irfft(&bins, &mut scratch, &mut time);
                taps.copy_from_slice(&time[..cfg.taps]);
                fade_tail(taps, TAIL_FADE_TAPS);
            }
        }

        let h = fir_spectra(&fir, cfg.n_fft);
        let (separation, flatness) =
            erb_metrics(&c, &h, cfg.n_fft, cfg.sample_rate, band_lo, band_hi);
        // The report promises the magnitude of the four *designed* filters, so
        // measure the truncated, band-windowed FIRs — not the pre-window inverse
        // target `p`, whose out-of-band bins never reach the output.
        let max_gain = h
            .iter()
            .flat_map(|m| m.iter().flatten())
            .fold(0.0_f64, |m, v| m.max(v.norm()));
        let report = XtcReport {
            enabled: cfg.enabled,
            span_deg: cfg.span_deg,
            dist_m: cfg.dist_m,
            bass_hz: cfg.bass_hz,
            taps: cfg.taps,
            modeling_delay_samples: delay_samples,
            delays_samples: [
                [
                    geometry.delays_seconds[0][0] * cfg.sample_rate,
                    geometry.delays_seconds[0][1] * cfg.sample_rate,
                ],
                [
                    geometry.delays_seconds[1][0] * cfg.sample_rate,
                    geometry.delays_seconds[1][1] * cfg.sample_rate,
                ],
            ],
            first_ring_hz: first_ring,
            max_filter_gain_db: 20.0 * max_gain.max(1.0e-12).log10(),
            predicted_separation_db: separation,
            predicted_flatness_db: flatness,
            working_band_hz: [band_lo, band_hi],
        };
        Ok(Self { fir, report })
    }
}

/// Raised-cosine band weight for the inverse design: 1 inside `[lo, hi]`,
/// 0 outside, with a smooth ramp on each edge. The ramp starts at half the
/// lower edge and spans 35% above the upper edge, so the truncated FIR has
/// no step for the tail to ring from. `lo = 0` leaves the low end open (the
/// full-band mode).
fn design_window(freq: f64, lo: f64, hi: f64, nyquist: f64) -> f64 {
    let hi_edge = (hi * 1.35).min(0.95 * nyquist);
    if freq >= hi_edge {
        return 0.0;
    }
    if lo > 0.0 {
        let lo_edge = 0.5 * lo;
        if freq <= lo_edge {
            return 0.0;
        }
        if freq < lo {
            let t = (freq - lo_edge) / (lo - lo_edge);
            return 0.5 - 0.5 * (std::f64::consts::PI * t).cos();
        }
    }
    if freq <= hi {
        return 1.0;
    }
    if hi_edge <= hi {
        return 0.0;
    }
    let t = (freq - hi) / (hi_edge - hi);
    0.5 + 0.5 * (std::f64::consts::PI * t).cos()
}

/// Cosine fade over the last `fade` taps of a truncated FIR.
/// Length of the raised-cosine tail fade the FIR design applies. A direct path
/// must land at or before `taps - TAIL_FADE_TAPS` to survive it.
const TAIL_FADE_TAPS: usize = 32;

fn fade_tail(taps: &mut [f64], fade: usize) {
    let len = taps.len();
    let fade = fade.min(len);
    let start = len - fade;
    for (i, tap) in taps.iter_mut().enumerate().skip(start) {
        let phase = (i - start) as f64 / fade as f64;
        *tap *= 0.5 * (1.0 + (std::f64::consts::PI * phase).cos());
    }
}

type Mat2 = [[Complex; 2]; 2];

fn mat2_zeros() -> Mat2 {
    [[Complex::ZERO; 2]; 2]
}

/// Rigid-sphere head model: direction-dependent head shadow.
fn sphere_response(cos_angle: f64, freq: f64, speed: f64, ear_radius: f64) -> Complex {
    let w = 0.5 * (1.0 - cos_angle);
    let fc = speed / (std::f64::consts::PI * ear_radius);
    // First-order head-shadow low-pass, blended between the transparent
    // ipsilateral path (w = 0) and the fully shadowed contralateral one (w = 1).
    let denom = 1.0 + (freq / fc) * (freq / fc);
    let shadow_re = 1.0 / denom;
    let shadow_im = -freq / fc / denom;
    Complex::new((1.0 - w) + w * shadow_re, w * shadow_im)
}

impl HeadModel {
    /// True when the model's HRIRs already carry their own propagation delay.
    ///
    /// Measured `Fixed` and SOFA HRIRs contain the acoustic flight time; the
    /// analytic [`HeadModel::Sphere`] response does not, so only that model
    /// needs the geometry delay added in [`c_matrix`].
    fn includes_own_delay(&self) -> bool {
        matches!(self, HeadModel::Fixed(_) | HeadModel::Sofa(_))
    }

    /// `hrtf[speaker * 2 + ear][bin]` spectra at the design pose.
    fn spectra(
        &self,
        cfg: &XtcConfig,
        geometry: &Geometry,
        freqs: &[f64],
    ) -> Result<[Vec<Complex>; 4]> {
        let mut out: [Vec<Complex>; 4] = [
            vec![Complex::ZERO; freqs.len()],
            vec![Complex::ZERO; freqs.len()],
            vec![Complex::ZERO; freqs.len()],
            vec![Complex::ZERO; freqs.len()],
        ];
        match self {
            HeadModel::Fixed(speakers) => {
                for (spk, speaker) in speakers.iter().enumerate() {
                    let left = hrir_spectrum(&speaker.left, cfg.n_fft)?;
                    let right = hrir_spectrum(&speaker.right, cfg.n_fft)?;
                    out[spk * 2].copy_from_slice(&left);
                    out[spk * 2 + 1].copy_from_slice(&right);
                }
            }
            HeadModel::Sofa(sofa) => {
                let plan = FftPlan::new(cfg.n_fft);
                for spk in 0..2 {
                    let dir = geometry.speaker_directions[spk];
                    let m = nearest_sofa_measurement(sofa, dir)?
                        .ok_or_else(|| Error::msg("XTC/ SOFA set has no measurement directions"))?;
                    for ear in 0..2 {
                        let hrir = sofa.response(m, ear).ok_or_else(|| {
                            Error::msg(format!("XTC/ SOFA measurement {m} has no receiver {ear}"))
                        })?;
                        let mut buf = vec![Complex::ZERO; cfg.n_fft];
                        for (dst, &src) in buf.iter_mut().zip(hrir.iter()) {
                            *dst = Complex::new(src, 0.0);
                        }
                        plan.forward(&mut buf);
                        let mut bins = vec![Complex::ZERO; freqs.len()];
                        bins.copy_from_slice(&buf[..freqs.len()]);
                        out[spk * 2 + ear] = bins;
                    }
                }
            }
            HeadModel::Sphere => {
                let speed = cfg.atmosphere.speed_of_sound_m_s();
                for spk in 0..2 {
                    let dir = geometry.speaker_directions[spk];
                    for ear in 0..2 {
                        let outward = if ear == 0 {
                            [0.0, 1.0, 0.0]
                        } else {
                            [0.0, -1.0, 0.0]
                        };
                        let cos_angle =
                            (dir[0] * outward[0] + dir[1] * outward[1] + dir[2] * outward[2])
                                .clamp(-1.0, 1.0);
                        for (k, &f) in freqs.iter().enumerate() {
                            out[spk * 2 + ear][k] =
                                sphere_response(cos_angle, f, speed, cfg.ear_radius_m);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Zero-pad an HRIR and return its spectrum on the `n_fft/2 + 1` grid.
fn hrir_spectrum(hrir: &[f64], n_fft: usize) -> Result<Vec<Complex>> {
    if hrir.len() > n_fft {
        return Err(Error::msg(format!(
            "XTC HRIR is {} taps, longer than the {n_fft}-point design FFT",
            hrir.len()
        )));
    }
    let plan = FftPlan::new(n_fft);
    let mut buf = vec![Complex::ZERO; n_fft];
    for (dst, &src) in buf.iter_mut().zip(hrir.iter()) {
        *dst = Complex::new(src, 0.0);
    }
    plan.forward(&mut buf);
    buf.truncate(n_fft / 2 + 1);
    Ok(buf)
}

/// Cartesian unit vector of one SOFA measurement direction.
///
/// Spherical `SourcePosition` is converted from the units declared in
/// `SourcePosition:Units`; an unknown angular unit is rejected rather than
/// silently read as degrees. `ABRAS_SABOTAGE_XTC_SOFA_UNITS` restores the old
/// unconditional degree interpretation for the regression leg.
fn sofa_direction(sofa: &SimpleFreeFieldHrir, m: usize) -> Result<[f64; 3]> {
    let p = sofa
        .source_position
        .get(m)
        .copied()
        .unwrap_or([0.0, 0.0, 1.0]);
    let source_type = sofa.position_metadata.source_type.to_ascii_lowercase();
    let dir = if source_type.starts_with("spherical") {
        let units = &sofa.position_metadata.source_units;
        let (az, el) = if sabotage_sofa_units() {
            (p[0].to_radians(), p[1].to_radians())
        } else {
            (
                crate::sofa::source_angle_rad(p[0], units, 0, "azimuth")?,
                crate::sofa::source_angle_rad(p[1], units, 1, "elevation")?,
            )
        };
        let r = if p[2].abs() > 1.0e-12 { p[2] } else { 1.0 };
        [
            r * el.cos() * az.cos(),
            r * el.cos() * az.sin(),
            r * el.sin(),
        ]
    } else {
        p
    };
    let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if norm > 1.0e-12 {
        Ok([dir[0] / norm, dir[1] / norm, dir[2] / norm])
    } else {
        Ok([1.0, 0.0, 0.0])
    }
}

fn nearest_sofa_measurement(sofa: &SimpleFreeFieldHrir, dir: [f64; 3]) -> Result<Option<usize>> {
    let mut best = None;
    let mut best_dot = f64::NEG_INFINITY;
    for m in 0..sofa.m {
        let d = sofa_direction(sofa, m)?;
        let dot = d[0] * dir[0] + d[1] * dir[1] + d[2] * dir[2];
        if dot > best_dot {
            best_dot = dot;
            best = Some(m);
        }
    }
    // The selection sabotage runs after the loop so `sofa_direction` still
    // validates every measurement's declared angular units.
    if sabotage_sofa_first() && sofa.m > 0 {
        return Ok(Some(0));
    }
    Ok(best)
}

/// Listener and speaker positions for one pose, plus the exact path delays.
struct Geometry {
    /// `delays_seconds[ear][speaker]`.
    delays_seconds: [[f64; 2]; 2],
    /// Unit direction from the head centre to each speaker, head-local axes.
    speaker_directions: [[f64; 3]; 2],
}

impl Geometry {
    fn new(cfg: &XtcConfig, speed: f64, pose: Pose) -> Self {
        let span = cfg.span_deg.to_radians();
        // World axes are SOFA's: +x front, +y left, +z up. The speakers stay put.
        let speakers = [
            [cfg.dist_m * span.cos(), cfg.dist_m * span.sin(), 0.0],
            [cfg.dist_m * span.cos(), -cfg.dist_m * span.sin(), 0.0],
        ];
        // OpenTrack pose: x right, y up, z forward, centimetres.
        let head = [pose.z_cm / 100.0, -pose.x_cm / 100.0, pose.y_cm / 100.0];
        let rot = rotation_matrix(pose);
        let ear_local = [[0.0, cfg.ear_radius_m, 0.0], [0.0, -cfg.ear_radius_m, 0.0]];
        let ears = [
            add3(head, rotate(&rot, ear_local[0])),
            add3(head, rotate(&rot, ear_local[1])),
        ];
        let mut delays_seconds = [[0.0; 2]; 2];
        let mut speaker_directions = [[0.0; 3]; 2];
        for spk in 0..2 {
            let world = sub3(speakers[spk], head);
            let local = rotate_transpose(&rot, world);
            let norm = (local[0] * local[0] + local[1] * local[1] + local[2] * local[2]).sqrt();
            speaker_directions[spk] = if norm > 1.0e-12 {
                [local[0] / norm, local[1] / norm, local[2] / norm]
            } else {
                [1.0, 0.0, 0.0]
            };
            for ear in 0..2 {
                let d = sub3(ears[ear], speakers[spk]);
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                delays_seconds[ear][spk] = len / speed;
            }
        }
        Self {
            delays_seconds,
            speaker_directions,
        }
    }

    fn max_path_difference_seconds(&self) -> f64 {
        let mut worst = 0.0_f64;
        for delays in &self.delays_seconds {
            worst = worst.max((delays[0] - delays[1]).abs());
        }
        worst
    }
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `R = Rz(yaw)·Ry(pitch)·Rx(roll)` in SOFA axes (+x front, +y left, +z up).
fn rotation_matrix(pose: Pose) -> [[f64; 3]; 3] {
    let (sy, cy) = pose.yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pose.pitch_deg.to_radians().sin_cos();
    let (sr, cr) = pose.roll_deg.to_radians().sin_cos();
    [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
}

fn rotate(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

fn rotate_transpose(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
        r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
        r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
    ]
}

/// The 2×2 crosstalk matrix at a pose, on the design FFT grid.
fn c_matrix(cfg: &XtcConfig, head: &HeadModel, pose: Pose) -> Result<Vec<Mat2>> {
    let speed = cfg.atmosphere.speed_of_sound_m_s();
    let geometry = Geometry::new(cfg, speed, pose);
    let n_bins = cfg.n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..n_bins)
        .map(|k| k as f64 * cfg.sample_rate / cfg.n_fft as f64)
        .collect();
    let hrtf = head.spectra(cfg, &geometry, &freqs)?;
    let mut c = Vec::with_capacity(n_bins);
    for (k, &f) in freqs.iter().enumerate() {
        let w = 2.0 * std::f64::consts::PI * f;
        // `hrtf` is `[speaker * 2 + ear][bin]`; the old code read
        // `hrtf[speaker][ear]`, i.e. bin `ear`, and never touched rows 2/3.
        let bin = if sabotage_cmatrix_bin0() { 0 } else { k };
        let mut m = mat2_zeros();
        for (ear, row) in m.iter_mut().enumerate() {
            for (spk, cell) in row.iter_mut().enumerate() {
                // Measured HRIRs (Fixed/Sofa) carry their own onset; only the
                // analytic Sphere model gets the geometry term.
                let tau = if head.includes_own_delay() {
                    if sabotage_hrir_delay() {
                        geometry.delays_seconds[ear][spk]
                    } else {
                        0.0
                    }
                } else if sabotage_sphere_delay() {
                    0.0
                } else {
                    geometry.delays_seconds[ear][spk]
                };
                *cell = hrtf[spk * 2 + ear][bin].mul(Complex::from_polar(1.0, -w * tau));
            }
        }
        c.push(m);
    }
    Ok(c)
}

/// Spectra of the four FIRs on the design FFT grid: `h[k][source][destination]`.
fn fir_spectra(fir: &[[Vec<f64>; 2]; 2], n_fft: usize) -> Vec<Mat2> {
    let plan = FftPlan::new(n_fft);
    let mut out = vec![mat2_zeros(); n_fft / 2 + 1];
    for src in 0..2 {
        for dst in 0..2 {
            let mut buf = vec![Complex::ZERO; n_fft];
            for (slot, &tap) in buf.iter_mut().zip(fir[src][dst].iter()) {
                *slot = Complex::new(tap, 0.0);
            }
            plan.forward(&mut buf);
            for (k, bin) in buf.iter().take(n_fft / 2 + 1).enumerate() {
                out[k][src][dst] = *bin;
            }
        }
    }
    out
}

/// Solve one bin: `P = V diag(g) Uᴴ` with Tikhonov and `σ_min` limiting.
fn regularized_inverse(c: &Mat2, reg_beta: f64, sigma_floor: f64, clamp: bool) -> Mat2 {
    let (u, s, vh) = svd_2x2(c);
    let smax = s[0].max(1.0e-30);
    let floor = if clamp { sigma_floor * smax } else { 0.0 };
    let beta = reg_beta * smax;
    let limit = (beta * beta).max(floor * floor);
    let mut g = [0.0_f64; 2];
    for (slot, &sigma) in g.iter_mut().zip(s.iter()) {
        let denom = sigma * sigma + limit;
        *slot = if denom > 0.0 { sigma / denom } else { 0.0 };
    }
    let mut p = mat2_zeros();
    for i in 0..2 {
        for j in 0..2 {
            let mut acc = Complex::ZERO;
            for l in 0..2 {
                // V[i][l] = conj(Vh[l][i]); Uᴴ[l][j] = conj(U[j][l]).
                let v = vh[l][i].conj();
                let u = u[j][l].conj();
                acc = acc.add(v.mul(u).scale(g[l]));
            }
            p[i][j] = acc;
        }
    }
    p
}

/// SVD of a 2×2 complex matrix: `C = U·diag(σ)·Vᴴ`.
fn svd_2x2(c: &Mat2) -> (Mat2, [f64; 2], Mat2) {
    // M = CᴴC, Hermitian positive semidefinite.
    let m00 = c[0][0].norm_sq() + c[1][0].norm_sq();
    let m11 = c[0][1].norm_sq() + c[1][1].norm_sq();
    let b = c[0][0].conj().mul(c[0][1]).add(c[1][0].conj().mul(c[1][1]));
    let tr = m00 + m11;
    let det = (m00 * m11 - b.norm_sq()).max(0.0);
    let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
    let l1 = (0.5 * (tr + disc)).max(0.0);
    let l2 = (0.5 * (tr - disc)).max(0.0);
    let s = [l1.sqrt(), l2.sqrt()];

    let v1 = if b.norm() > 1.0e-300 {
        let norm = (b.norm_sq() + (l1 - m00) * (l1 - m00)).sqrt();
        if norm > 1.0e-300 {
            [b.scale(1.0 / norm), Complex::new((l1 - m00) / norm, 0.0)]
        } else {
            [Complex::ONE, Complex::ZERO]
        }
    } else if m00 >= m11 {
        [Complex::ONE, Complex::ZERO]
    } else {
        [Complex::ZERO, Complex::ONE]
    };
    let v2 = [v1[1].conj().scale(-1.0), v1[0].conj()];

    let cv = |v: [Complex; 2]| {
        [
            c[0][0].mul(v[0]).add(c[0][1].mul(v[1])),
            c[1][0].mul(v[0]).add(c[1][1].mul(v[1])),
        ]
    };
    let normalize = |v: [Complex; 2]| {
        let n = (v[0].norm_sq() + v[1].norm_sq()).sqrt();
        if n > 1.0e-300 {
            [v[0].scale(1.0 / n), v[1].scale(1.0 / n)]
        } else {
            [Complex::ONE, Complex::ZERO]
        }
    };
    let mut u1 = if s[0] > 0.0 {
        let t = cv(v1);
        normalize([t[0].scale(1.0 / s[0]), t[1].scale(1.0 / s[0])])
    } else {
        [Complex::ONE, Complex::ZERO]
    };
    // Gram-Schmidt the second column for numerical robustness.
    let mut u2 = if s[1] > 0.0 {
        let t = cv(v2);
        normalize([t[0].scale(1.0 / s[1]), t[1].scale(1.0 / s[1])])
    } else {
        [u1[1].conj().scale(-1.0), u1[0].conj()]
    };
    let proj = u1[0].conj().mul(u2[0]).add(u1[1].conj().mul(u2[1]));
    u2 = [u2[0].sub(u1[0].mul(proj)), u2[1].sub(u1[1].mul(proj))];
    u2 = normalize(u2);
    // Keep u1 as the first column; re-orthonormalize it against u2's final form.
    let proj1 = u2[0].conj().mul(u1[0]).add(u2[1].conj().mul(u1[1]));
    u1 = [u1[0].sub(u2[0].mul(proj1)), u1[1].sub(u2[1].mul(proj1))];
    u1 = normalize(u1);

    let u = [[u1[0], u2[0]], [u1[1], u2[1]]];
    let vh = [[v1[0].conj(), v1[1].conj()], [v2[0].conj(), v2[1].conj()]];
    (u, s, vh)
}

/// 1-ERB ipsilateral power equalization (the DFEQ-style stage): a common real
/// gain per frequency, so the ipsilateral response is flat and the separation
/// ratio is untouched.
fn equalize_ipsilateral(p: &mut [Mat2], c: &[Mat2], freqs: &[f64]) {
    let mut power = vec![0.0_f64; p.len()];
    for (k, slot) in power.iter_mut().enumerate() {
        let e0 = c[k][0][0].mul(p[k][0][0]).add(c[k][0][1].mul(p[k][1][0]));
        let e1 = c[k][1][0].mul(p[k][0][1]).add(c[k][1][1].mul(p[k][1][1]));
        *slot = 0.5 * (e0.norm_sq() + e1.norm_sq());
    }
    let smoothed = erb_smooth(freqs, &power);
    for (k, m) in p.iter_mut().enumerate() {
        let gain = (1.0 / smoothed[k].max(1.0e-30).sqrt()).clamp(0.05, 20.0);
        for row in m.iter_mut() {
            for cell in row.iter_mut() {
                *cell = cell.scale(gain);
            }
        }
    }
}

/// Average `power` over a Glasberg–Moore ERB window centred on each bin.
fn erb_smooth(freqs: &[f64], power: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; freqs.len()];
    for (k, slot) in out.iter_mut().enumerate() {
        let f = freqs[k];
        let erb = 24.7 * (4.37 * f / 1000.0 + 1.0);
        let lo = f - erb * 0.5;
        let hi = f + erb * 0.5;
        let mut sum = 0.0;
        let mut count = 0usize;
        for (j, &fj) in freqs.iter().enumerate() {
            if fj >= lo && fj <= hi {
                sum += power[j];
                count += 1;
            }
        }
        *slot = if count > 0 {
            sum / count as f64
        } else {
            power[k]
        };
    }
    out
}

/// Response at each ear for each source: `r[k][ear][source]`.
fn response_matrix(c: &[Mat2], h: &[Mat2], k: usize) -> Mat2 {
    let mut r = mat2_zeros();
    for (ear, row) in r.iter_mut().enumerate() {
        for (src, cell) in row.iter_mut().enumerate() {
            *cell = c[k][ear][0]
                .mul(h[k][src][0])
                .add(c[k][ear][1].mul(h[k][src][1]));
        }
    }
    r
}

fn erb_separation_db(
    c: &[Mat2],
    h: &[Mat2],
    n_fft: usize,
    sample_rate: f64,
    f_lo: f64,
    f_hi: f64,
) -> f64 {
    let mut worst = f64::INFINITY;
    let mut fc = f_lo;
    while fc < f_hi {
        let erb = 24.7 * (4.37 * fc / 1000.0 + 1.0);
        let lo = fc - erb * 0.5;
        let hi = fc + erb * 0.5;
        let mut e_ii = 0.0;
        let mut e_ic = 0.0;
        let mut count = 0usize;
        for k in 0..c.len() {
            let f = k as f64 * sample_rate / n_fft as f64;
            if f < lo || f > hi {
                continue;
            }
            let r = response_matrix(c, h, k);
            e_ii += r[0][0].norm_sq() + r[1][1].norm_sq();
            e_ic += r[1][0].norm_sq() + r[0][1].norm_sq();
            count += 1;
        }
        if count > 0 {
            let sep = if e_ic > 1.0e-300 {
                10.0 * (e_ii / e_ic).log10()
            } else {
                300.0
            };
            worst = worst.min(sep);
        }
        fc *= 1.259_921_049_894_873_2; // 2^(1/3): 1/3-octave band centres
    }
    if worst.is_finite() { worst } else { 0.0 }
}

fn erb_metrics(
    c: &[Mat2],
    h: &[Mat2],
    n_fft: usize,
    sample_rate: f64,
    f_lo: f64,
    f_hi: f64,
) -> (f64, f64) {
    let mut levels = Vec::new();
    let mut worst = f64::INFINITY;
    let mut fc = f_lo;
    while fc < f_hi {
        let erb = 24.7 * (4.37 * fc / 1000.0 + 1.0);
        let lo = fc - erb * 0.5;
        let hi = fc + erb * 0.5;
        let mut e_ii = 0.0;
        let mut e_ic = 0.0;
        let mut count = 0usize;
        for k in 0..c.len() {
            let f = k as f64 * sample_rate / n_fft as f64;
            if f < lo || f > hi {
                continue;
            }
            let r = response_matrix(c, h, k);
            e_ii += r[0][0].norm_sq() + r[1][1].norm_sq();
            e_ic += r[1][0].norm_sq() + r[0][1].norm_sq();
            count += 1;
        }
        if count > 0 {
            let sep = if e_ic > 1.0e-300 {
                10.0 * (e_ii / e_ic).log10()
            } else {
                300.0
            };
            worst = worst.min(sep);
            let level = 10.0 * (e_ii / (2.0 * count as f64)).max(1.0e-300).log10();
            levels.push(level);
        }
        fc *= 1.259_921_049_894_873_2;
    }
    let sep = if worst.is_finite() { worst } else { 0.0 };
    let flat = if levels.is_empty() {
        0.0
    } else {
        let mean = levels.iter().sum::<f64>() / levels.len() as f64;
        levels.iter().fold(0.0_f64, |m, &v| m.max((v - mean).abs()))
    };
    (sep, flat)
}

/// 4th-order Linkwitz–Riley split: two cascaded 2nd-order Butterworth sections
/// on each side. The low and high outputs sum to an all-pass within the
/// crossover region, which is what keeps the bypass inaudible.
#[derive(Clone)]
struct Lr4Split {
    low1: Biquad,
    low2: Biquad,
    high1: Biquad,
    high2: Biquad,
    bypass: bool,
}

impl Lr4Split {
    fn new(fc: f64, fs: f64) -> Self {
        let bypass = fc <= 0.0;
        let (low, high) = if bypass {
            (Biquad::identity(), Biquad::identity())
        } else {
            (Biquad::butter_lp(fc, fs), Biquad::butter_hp(fc, fs))
        };
        Self {
            low1: low,
            low2: low,
            high1: high,
            high2: high,
            bypass,
        }
    }

    fn split(&mut self, x: f64) -> (f64, f64) {
        if self.bypass {
            return (0.0, x);
        }
        let low = self.low2.process(self.low1.process(x));
        let high = self.high2.process(self.high1.process(x));
        (low, high)
    }
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn butter_lp(fc: f64, fs: f64) -> Self {
        let (b0, b1, b2, a1, a2) = Self::coefficients(fc, fs, false);
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn butter_hp(fc: f64, fs: f64) -> Self {
        let (b0, b1, b2, a1, a2) = Self::coefficients(fc, fs, true);
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// RBJ 2nd-order Butterworth (Q = 1/√2), normalized by `a0`.
    fn coefficients(fc: f64, fs: f64, high: bool) -> (f64, f64, f64, f64, f64) {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        if high {
            (
                (1.0 + cos_w0) * 0.5 / a0,
                -(1.0 + cos_w0) / a0,
                (1.0 + cos_w0) * 0.5 / a0,
                -2.0 * cos_w0 / a0,
                (1.0 - alpha) / a0,
            )
        } else {
            (
                (1.0 - cos_w0) * 0.5 / a0,
                (1.0 - cos_w0) / a0,
                (1.0 - cos_w0) * 0.5 / a0,
                -2.0 * cos_w0 / a0,
                (1.0 - alpha) / a0,
            )
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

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
/// ignores the name, so no environment can move a filter.
#[cfg(test)]
fn sabotage_flag(name: &str) -> bool {
    sabotage_flag_enabled(std::env::var(name).ok().as_deref())
}

#[cfg(not(test))]
#[inline]
fn sabotage_flag(_name: &str) -> bool {
    false
}

/// The anti-channel sabotage: zero the off-diagonal filters, so the speakers
/// never receive the opposite channel and the model separation collapses to the
/// raw acoustic crosstalk (~0 dB on the symmetric test fixture).
fn sabotage_no_anti() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| sabotage_flag("ABRAS_SABOTAGE_XTC_NO_ANTI"))
}

/// The `σ_min` sabotage: ignore the singular-value floor and invert blindly.
fn sabotage_sigma_unclamped() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SIGMA_UNCLAMPED")
}

/// The bypass-alignment sabotage: let the low band leave the split undelayed.
fn sabotage_no_bass_delay() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_NO_BASS_DELAY")
}

/// The RH-1 sabotage: force every frequency to the DC bin, reproducing the
/// pre-fix "reuse bins 0/1 for every frequency" matrix.
fn sabotage_cmatrix_bin0() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_CMATRIX_BIN0")
}

/// The RH-2 delay sabotage: re-apply the geometry delay to measured HRIRs,
/// reproducing the pre-fix double count.
fn sabotage_hrir_delay() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_HRIR_DELAY")
}

/// The mirror sabotage: drop the geometry delay from the analytic Sphere model
/// even though its response has none of its own. The fix must not over-correct
/// in the other direction.
fn sabotage_sphere_delay() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SPHERE_NO_DELAY")
}

/// The RH-2 units sabotage: read spherical SourcePosition as degrees even when
/// the file declares radians.
fn sabotage_sofa_units() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SOFA_UNITS")
}

/// The default-delay sabotage: keep the old fixed `taps / 2` default even when
/// the longest propagation path exceeds it, reproducing the refusal a supported
/// high rate or long speaker distance used to hit.
fn sabotage_half_delay() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_HALF_DELAY")
}

/// The SOFA-delay sabotage: accept a nonzero AES69 `Data.Delay` and silently
/// drop it, reproducing the pre-fix behavior the refusal must catch.
fn sabotage_sofa_ignore_delay() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SOFA_IGNORE_DELAY")
}

/// The nearest-measurement sabotage: always take measurement 0, reproducing the
/// pre-fix "first row" selection the nearest-direction test must reject.
fn sabotage_sofa_first() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_SOFA_FIRST")
}

/// The retune sabotage: leave the filters at the design pose, the frozen design
/// the moving-listener gate must reject.
fn sabotage_retune_frozen() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_RETUNE_FROZEN")
}

/// The stale-bypass-delay sabotage: retune the FIR and report but keep the
/// design pose's `low_delay`, reproducing the pre-fix retune bug the
/// bypass-alignment-after-retune test must reject.
fn sabotage_retune_low_delay_stale() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_RETUNE_LOW_DELAY_STALE")
}

/// The tail-fade sabotage: accept an explicit modeling delay inside the faded
/// tail, where the direct path is attenuated to nothing.
fn sabotage_delay_in_fade() -> bool {
    sabotage_flag("ABRAS_SABOTAGE_XTC_DELAY_IN_FADE")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> XtcConfig {
        XtcConfig::default()
    }

    fn one_pole(pole: f64, n: usize) -> Vec<f64> {
        (0..n).map(|i| pole.powi(i as i32)).collect()
    }

    /// Both speakers see the same, symmetric measured pair: one one-pole
    /// spectrum whose onset sits at that speaker-ear path's propagation delay.
    /// This is the hardest case for the inversion (no measured asymmetry helps
    /// it) and exactly the fixture whose anti-off control has 0 dB separation.
    fn measured_symmetric_speakers(cfg: &XtcConfig) -> [SpeakerHrir; 2] {
        let geometry = Geometry::new(cfg, cfg.atmosphere.speed_of_sound_m_s(), Pose::ZERO);
        let base = one_pole(0.5, 256);
        let make = |ear: usize, spk: usize| {
            let delay = (geometry.delays_seconds[ear][spk] * cfg.sample_rate).round() as usize;
            let mut hrir = vec![0.0; delay];
            hrir.extend_from_slice(&base);
            hrir
        };
        [
            SpeakerHrir {
                left: make(0, 0),
                right: make(1, 0),
            },
            SpeakerHrir {
                left: make(0, 1),
                right: make(1, 1),
            },
        ]
    }

    /// Four distinct one-poles with distinct onset taps, so every c-matrix bin
    /// differs from its neighbours and a wrong bin index is observable.
    fn frequency_dependent_speakers() -> [SpeakerHrir; 2] {
        let make = |pole: f64, delay: usize| {
            let mut hrir = vec![0.0; delay];
            hrir.extend_from_slice(&one_pole(pole, 192));
            hrir
        };
        [
            SpeakerHrir {
                left: make(0.50, 3),
                right: make(0.35, 5),
            },
            SpeakerHrir {
                left: make(0.60, 7),
                right: make(0.45, 11),
            },
        ]
    }

    /// A synthetic measured SOFA set: five azimuths at 30-degree spacing, each
    /// with a one-pole spectrum whose onset is that source-to-ear flight time
    /// and a first-order head-shadow ILD. It exercises the real retune path
    /// (`nearest_sofa_measurement` re-queries by pose).
    fn measured_sofa(cfg: &XtcConfig) -> SimpleFreeFieldHrir {
        let speed = cfg.atmosphere.speed_of_sound_m_s();
        let azimuths: Vec<f64> = (-60..=60).step_by(30).map(|a| a as f64).collect();
        let m = azimuths.len();
        let r = 2usize;
        let n = 512usize;
        let base = one_pole(0.5, n);
        let mut ir = vec![0.0_f64; m * r * n];
        for (mi, &az_deg) in azimuths.iter().enumerate() {
            let az = az_deg.to_radians();
            let src = [cfg.dist_m * az.cos(), cfg.dist_m * az.sin(), 0.0];
            for ear in 0..r {
                let ear_y = if ear == 0 {
                    cfg.ear_radius_m
                } else {
                    -cfg.ear_radius_m
                };
                let d = [src[0], src[1] - ear_y, src[2]];
                let delay = ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / speed
                    * cfg.sample_rate)
                    .round() as usize;
                // A first-order head-shadow ILD: ipsilateral ear 1.0,
                // contralateral 0.25, matching the ear's outward axis.
                let side = if ear == 0 { 1.0 } else { -1.0 };
                let gain = 0.625 + 0.375 * az.sin() * side;
                let start = (mi * r + ear) * n;
                let len = base.len().min(n - delay);
                for (i, &v) in base[..len].iter().enumerate() {
                    ir[start + delay + i] = gain * v;
                }
            }
        }
        SimpleFreeFieldHrir {
            metadata: crate::sofa::SofaMetadata::default(),
            m,
            r,
            n,
            sampling_rate_hz: cfg.sample_rate,
            ir,
            delay_samples: vec![0.0; m * r],
            source_position: azimuths.iter().map(|&az| [az, 0.0, cfg.dist_m]).collect(),
            receiver_position: vec![[0.0, cfg.ear_radius_m, 0.0], [0.0, -cfg.ear_radius_m, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: crate::sofa::PositionMetadata::default(),
            normalization: None,
        }
    }

    /// Onset tap of one c-matrix entry, from the peak of its inverse FFT.
    fn c_onset_tap(c: &[Mat2], ear: usize, spk: usize, n_fft: usize) -> usize {
        let mut buf = vec![Complex::ZERO; n_fft];
        for (k, m) in c.iter().enumerate() {
            buf[k] = m[ear][spk];
            if k > 0 && k < n_fft / 2 {
                buf[n_fft - k] = Complex::new(m[ear][spk].re, -m[ear][spk].im);
            }
        }
        FftPlan::new(n_fft).inverse(&mut buf);
        let mut peak = 0usize;
        let mut best = f64::NEG_INFINITY;
        for (i, v) in buf.iter().enumerate() {
            let p = v.re * v.re + v.im * v.im;
            if p > best {
                best = p;
                peak = i;
            }
        }
        peak
    }

    fn rms(samples: &[f64]) -> f64 {
        let sum: f64 = samples.iter().map(|s| s * s).sum();
        (sum / samples.len() as f64).sqrt()
    }

    fn peak_gain(m: &Mat2) -> f64 {
        m.iter().flatten().fold(0.0_f64, |acc, c| acc.max(c.norm()))
    }

    #[test]
    fn osd_svd_reconstructs_and_inverts_a_known_two_by_two_matrix() {
        let c: Mat2 = [
            [Complex::new(0.8, 0.1), Complex::new(0.3, -0.2)],
            [Complex::new(0.25, 0.4), Complex::new(0.9, -0.05)],
        ];
        let (u, s, vh) = svd_2x2(&c);
        assert!(s[0] >= s[1], "singular values must be sorted: {s:?}");
        for i in 0..2 {
            for j in 0..2 {
                let mut acc = Complex::ZERO;
                for l in 0..2 {
                    acc = acc.add(u[i][l].scale(s[l]).mul(vh[l][j]));
                }
                let err = acc.sub(c[i][j]).norm();
                assert!(
                    err < 1.0e-12,
                    "SVD reconstruction error at [{i}][{j}] is {err}"
                );
            }
        }

        let inv = regularized_inverse(&c, 0.0, 0.0, false);
        for (i, row) in c.iter().enumerate() {
            for j in 0..2 {
                let mut acc = Complex::ZERO;
                for (l, inv_row) in inv.iter().enumerate() {
                    acc = acc.add(row[l].mul(inv_row[j]));
                }
                let expected = if i == j { Complex::ONE } else { Complex::ZERO };
                let err = acc.sub(expected).norm();
                assert!(err < 1.0e-10, "C·P − I at [{i}][{j}] is {err}");
            }
        }
    }

    #[test]
    fn sigma_floor_bounds_the_inverse_of_an_ill_conditioned_matrix() {
        // One singular value is 10^-4 of the other. Blind inversion asks for
        // +80 dB of gain; the OSD floor has to stop that.
        let c: Mat2 = [
            [Complex::ONE, Complex::ZERO],
            [Complex::ZERO, Complex::new(1.0e-4, 0.0)],
        ];
        let clamp = !sabotage_sigma_unclamped();
        let bounded = regularized_inverse(&c, 0.0, 0.05, clamp);
        let blind = regularized_inverse(&c, 0.0, 0.05, false);
        let bounded_gain = 20.0 * peak_gain(&bounded).max(1.0e-12).log10();
        let blind_gain = 20.0 * peak_gain(&blind).max(1.0e-12).log10();
        println!("sigma-floor gain {bounded_gain:.1} dB, blind {blind_gain:.1} dB");
        assert!(
            peak_gain(&bounded) < 1.0e3,
            "σ_min floor must bound the inverse; max element gain is {bounded_gain:.1} dB"
        );
        assert!(
            peak_gain(&blind) > 1.0e3,
            "the blind inverse must actually explode for this fixture; got {blind_gain:.1} dB"
        );
    }

    #[test]
    fn synthetic_brir_separation_is_high_and_collapses_without_the_anti_channel() {
        let cfg = config();
        let mut processor =
            XtcProcessor::from_hrirs(&cfg, &measured_symmetric_speakers(&cfg)).unwrap();
        let report = processor.report().clone();
        println!(
            "design: separation {:.1} dB, flatness {:.2} dB, ring {:.0} Hz, band {:.0}..{:.0} Hz, gain {:.1} dB",
            report.predicted_separation_db,
            report.predicted_flatness_db,
            report.first_ring_hz,
            report.working_band_hz[0],
            report.working_band_hz[1],
            report.max_filter_gain_db
        );
        assert!(
            report.predicted_separation_db >= 20.0,
            "crosstalk separation is only {:.1} dB",
            report.predicted_separation_db
        );

        // The control the sabotage leg reproduces: with the anti channel gone,
        // two identical speakers on a symmetric head have ~0 dB separation.
        processor.fir[0][1].fill(0.0);
        processor.fir[1][0].fill(0.0);
        let off = processor.separation_db_at_pose(&Pose::ZERO).unwrap();
        println!("anti channel zeroed: separation {off:.1} dB");
        assert!(
            off < 3.0,
            "without the anti channel the separation must collapse, got {off:.1} dB"
        );
    }

    #[test]
    fn bass_bypass_leaves_the_low_band_to_the_direct_path() {
        let n = 48_000;
        let input_l: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 60.0 * i as f64 / 48_000.0).sin())
            .collect();
        let input_r = vec![0.0; n];

        let bypass_cfg = config();
        let mut bypass =
            XtcProcessor::from_hrirs(&bypass_cfg, &measured_symmetric_speakers(&bypass_cfg))
                .unwrap();
        let mut l = input_l.clone();
        let mut r = input_r.clone();
        bypass.process_planar(&mut l, &mut r).unwrap();
        let skip = 4_800;
        let cross_bypass = rms(&r[skip..]) / rms(&input_l[skip..]);
        let through = rms(&l[skip..]) / rms(&input_l[skip..]);
        println!("bypass: through {through:.3}, cross {cross_bypass:.4}");

        let full = XtcConfig {
            bass_hz: 0.0,
            ..config()
        };
        let mut full_band =
            XtcProcessor::from_hrirs(&full, &measured_symmetric_speakers(&full)).unwrap();
        let mut l2 = input_l.clone();
        let mut r2 = input_r.clone();
        full_band.process_planar(&mut l2, &mut r2).unwrap();
        let cross_full = rms(&r2[skip..]) / rms(&input_l[skip..]);
        println!("full band: cross {cross_full:.4}");

        // The 60 Hz tone is below the 120 Hz crossover. The low band must
        // leave the split at the FIR's modeling delay: a 4th-order
        // Linkwitz-Riley low + high sums to an allpass, so the through path is
        // unity only when both bands are time-aligned. With the low band
        // undelayed the sum measures 0.939 (-0.53 dB, the crossover notch).
        assert!(
            (0.99..=1.01).contains(&through),
            "the LR4 low and high bands do not reconstruct the input ({through:.3}); \
             the low band is not delayed to the modeling delay"
        );
        // Below the crossover the design window has already zeroed the
        // inverse, so nothing at all reaches the anti speaker.
        assert!(
            cross_bypass < 0.02,
            "bypass leaked {cross_bypass:.3} of the 60 Hz tone into the anti speaker"
        );
        assert!(
            cross_full > 0.4,
            "without the bypass the full-band XTC must feed the anti speaker; got {cross_full:.3}"
        );
        assert!(
            20.0 * (cross_full / cross_bypass).log10() > 15.0,
            "the bypass must suppress the low-frequency anti path by >15 dB"
        );
    }

    #[test]
    fn moving_listener_recompute_holds_separation_where_frozen_filters_collapse() {
        // A measured (SOFA) head is the model whose design follows the pose:
        // `retune_for_pose` re-queries the nearest measurement. `from_hrirs`
        // (Fixed) is documented as pose-invariant — its HRIRs are measured at
        // one pose — so a moving-listener test on it only measures the C-matrix
        // change, which is a different claim. Keep this test on the SOFA path.
        let cfg = config();
        let mut processor = XtcProcessor::from_sofa(&cfg, &measured_sofa(&cfg)).unwrap();
        // At the design pose the speakers are at +-20 degrees, nearest the
        // measured +-30 cells. At this pose speaker 0 moves to 5.7 degrees
        // (nearest 0) while speaker 1 stays nearest -30, so the frozen design
        // sees a different c matrix and the retune re-queries the set.
        let moved = Pose {
            x_cm: 10.0,
            yaw_deg: 20.0,
            ..Pose::ZERO
        };
        let frozen = processor.separation_db_at_pose(&moved).unwrap();
        processor.retune_for_pose(&moved).unwrap();
        let retuned = processor.separation_db_at_pose(&moved).unwrap();
        println!("moving listener: frozen {frozen:.1} dB, retuned {retuned:.1} dB");
        assert!(
            frozen < 3.0,
            "a frozen filter must collapse at the moved pose, got {frozen:.1} dB"
        );
        assert!(
            retuned >= 20.0,
            "the retuned filter must hold separation, got {retuned:.1} dB"
        );
    }

    #[test]
    fn retune_retunes_the_bypass_delay_with_the_modeling_delay() {
        // At 384 kHz the adaptive modeling delay already exceeds `taps / 2` at
        // the design pose, so a modest listener move changes it. The bass
        // bypass must leave the LR4 split at the *retuned* delay: a stale
        // `low_delay` puts the low band at the old pose's delay, the low and
        // high bands stop summing to an allpass, and the through path notches.
        let cfg = XtcConfig {
            sample_rate: 384_000.0,
            bass_hz: 1_300.0,
            ..config()
        };
        let mut processor = XtcProcessor::from_sphere(&cfg).unwrap();
        let design_delay = processor.report().modeling_delay_samples;
        // Moving the head 30 cm back lengthens the speaker-to-ear path enough
        // to cross an integer delay step of the adaptive default.
        let moved = Pose {
            z_cm: -30.0,
            ..Pose::ZERO
        };
        processor.retune_for_pose(&moved).unwrap();
        let retuned_delay = processor.report().modeling_delay_samples;
        assert_ne!(
            design_delay, retuned_delay,
            "the fixture must change the adaptive modeling delay on retune"
        );
        let mismatch = retuned_delay.abs_diff(design_delay);
        // Probe at the half period of the delay mismatch: a stale bypass delay
        // then lands the low band in antiphase with the FIR's direct path,
        // where the reconstruction error is largest. Both bands are still a
        // pure delay there (below the design window's lower edge), so the
        // matched case is exactly the LR4 allpass.
        let tone = cfg.sample_rate / (2.0 * mismatch as f64);
        assert!(
            tone <= cfg.bass_hz * 0.5,
            "the probe tone {tone:.1} Hz must stay below the design window's lower edge \
             ({} Hz); re-pick the fixture pose",
            cfg.bass_hz * 0.5
        );
        // Settle the ring and the LR4 transient, then measure over an integer
        // number of tone cycles so both RMS estimates are exact.
        let skip = 6_000;
        let window = (80.0 * cfg.sample_rate / tone).round() as usize;
        let n = skip + window;
        let input: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * tone * i as f64 / cfg.sample_rate).sin())
            .collect();
        let mut left = input.clone();
        let mut right = vec![0.0; n];
        processor.process_planar(&mut left, &mut right).unwrap();
        let through = rms(&left[skip..]) / rms(&input[skip..]);
        println!(
            "retuned bypass: design delay {design_delay}, retuned {retuned_delay}, \
             probe {tone:.1} Hz, through {through:.4}"
        );
        // A stale bypass delay lands the low band in antiphase and the sum
        // loses ~10% (measured 0.893); the aligned case stays within the FIR's
        // truncation residual of unity (measured 1.009), so the band separates
        // the two outcomes with margin on both sides.
        assert!(
            (0.98..=1.02).contains(&through),
            "after the pose retune the bypass low band is not aligned with the new \
             modeling delay ({design_delay} -> {retuned_delay}, {mismatch} samples); \
             LR4 through-path reconstruction is {through:.3}"
        );
    }

    #[test]
    fn the_designed_filters_are_causal() {
        // Circular-wrap check by synthesis convergence: the same design on a
        // 4x finer frequency grid must produce the same first `taps` samples.
        // Time aliasing would fold the long inverse tail into the start and
        // the two grids would disagree.
        let coarse = config();
        let fine = XtcConfig {
            n_fft: 32_768,
            ..coarse
        };
        let a = XtcProcessor::from_hrirs(&coarse, &measured_symmetric_speakers(&coarse)).unwrap();
        let b = XtcProcessor::from_hrirs(&fine, &measured_symmetric_speakers(&fine)).unwrap();
        let mut worst = 0.0_f64;
        for src in 0..2 {
            for dst in 0..2 {
                let peak = a.fir[src][dst].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let diff = a.fir[src][dst]
                    .iter()
                    .zip(b.fir[src][dst].iter())
                    .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                let rel = diff / peak.max(1.0e-300);
                println!(
                    "fir[{src}][{dst}]: 8192-vs-32768 max difference {:.1} dB",
                    20.0 * rel.max(1.0e-300).log10()
                );
                worst = worst.max(rel);
            }
        }
        assert!(
            worst < 0.02,
            "the 8192- and 32768-point designs differ by {:.1} dB in the FIR body; \
             the coarse grid is too short (time aliasing)",
            20.0 * worst.max(1.0e-300).log10()
        );
        // Both ends of the cut: the fade zeroes the last 32 taps, so the
        // samples before it must already be small; the zero-phase design's
        // pre-wing is truncated at sample 0 without any fade, so it must sit
        // under the same floor there.
        for src in 0..2 {
            for dst in 0..2 {
                let fir = &a.fir[src][dst];
                let peak = fir.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let end = fir[a.cfg.taps - 96..a.cfg.taps - 32]
                    .iter()
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
                let start = fir[..64].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                println!(
                    "fir[{src}][{dst}]: start {:.1} dB, pre-fade tail {:.1} dB",
                    20.0 * (start / peak.max(1.0e-300)).max(1.0e-300).log10(),
                    20.0 * (end / peak.max(1.0e-300)).max(1.0e-300).log10()
                );
                assert!(
                    start < peak * 0.01,
                    "fir[{src}][{dst}] starts at {:.1} dB: the pre-wing does not fit \
                     before the modeling delay",
                    20.0 * (start / peak.max(1.0e-300)).max(1.0e-300).log10()
                );
                assert!(
                    end < peak * 0.01,
                    "fir[{src}][{dst}] still carries {:.1} dB at the truncation point",
                    20.0 * (end / peak.max(1.0e-300)).max(1.0e-300).log10()
                );
            }
        }
        // Zero-FMA gate: the module must not use fused multiply-add anywhere.
        // The needle is split so this check does not match its own source line.
        let source = include_str!("xtc.rs");
        let needle = concat!("mul", "_add");
        assert!(
            !source.contains(needle),
            "xtc.rs must stay zero-FMA; found a fused multiply-add call"
        );
    }

    /// Three measurements at +20, 0, -20 degrees; a unit impulse at the start
    /// of each receiver, scaled so the three directions differ.
    fn nearest_sofa_fixture() -> SimpleFreeFieldHrir {
        let mut ir = vec![0.0_f64; 64 * 2 * 3];
        for m in 0..3 {
            for ear in 0..2 {
                let base = (m * 2 + ear) * 64;
                ir[base] = 1.0 - 0.1 * m as f64 - 0.05 * ear as f64;
            }
        }
        SimpleFreeFieldHrir {
            metadata: crate::sofa::SofaMetadata::default(),
            m: 3,
            r: 2,
            n: 64,
            sampling_rate_hz: 44_100.0,
            ir,
            delay_samples: vec![0.0; 6],
            source_position: vec![[20.0, 0.0, 1.0], [0.0, 0.0, 1.0], [-20.0, 0.0, 1.0]],
            receiver_position: vec![[0.0, 0.0875, 0.0], [0.0, -0.0875, 0.0]],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: crate::sofa::PositionMetadata::default(),
            normalization: None,
        }
    }

    #[test]
    fn from_sofa_uses_the_nearest_measured_direction() {
        let cfg = XtcConfig {
            sample_rate: 44_100.0,
            ..config()
        };
        let sofa = nearest_sofa_fixture();
        // The speakers sit at +-20 degrees, so speaker 0 must select the +20
        // measurement (m = 0) and speaker 1 the -20 one (m = 2).
        let geometry = Geometry::new(&cfg, cfg.atmosphere.speed_of_sound_m_s(), Pose::ZERO);
        for (spk, want) in [(0usize, 0usize), (1, 2)] {
            let got = nearest_sofa_measurement(&sofa, geometry.speaker_directions[spk])
                .unwrap()
                .unwrap();
            assert_eq!(got, want, "speaker {spk} must select measurement {want}");
        }
        // The whole design must equal one built from those two measured pairs.
        let measurement = |m: usize, ear: usize| -> Vec<f64> {
            let base = (m * 2 + ear) * 64;
            let mut hrir = vec![0.0_f64; 64];
            hrir[0] = sofa.ir[base];
            hrir
        };
        let expected = [
            SpeakerHrir {
                left: measurement(0, 0),
                right: measurement(0, 1),
            },
            SpeakerHrir {
                left: measurement(2, 0),
                right: measurement(2, 1),
            },
        ];
        let got = XtcProcessor::from_sofa(&cfg, &sofa).unwrap();
        let want = XtcProcessor::from_hrirs(&cfg, &expected).unwrap();
        assert_eq!(got.report().working_band_hz[0], 200.0);
        assert!(got.report().predicted_separation_db.is_finite());
        for src in 0..2 {
            for dst in 0..2 {
                let diff = got.fir[src][dst]
                    .iter()
                    .zip(want.fir[src][dst].iter())
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    diff < 1e-12,
                    "fir[{src}][{dst}] differs from the nearest-measurement design by {diff:e}; \
                     the first row was used instead of the nearest direction"
                );
            }
        }
    }

    #[test]
    fn from_sofa_refuses_a_nonzero_data_delay() {
        let cfg = XtcConfig {
            sample_rate: 44_100.0,
            ..config()
        };
        let mut sofa = nearest_sofa_fixture();
        sofa.delay_samples[1] = 0.5;
        let err = match XtcProcessor::from_sofa(&cfg, &sofa) {
            Ok(_) => panic!("a nonzero AES69 Data.Delay must be refused, not silently dropped"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("Data.Delay"),
            "the refusal must name the field: {err}"
        );
    }

    #[test]
    fn default_modeling_delay_covers_the_validated_geometry() {
        // taps/2 = 1024: enough at 48 kHz/0.9 m (129.9 samples) but not at
        // 96 kHz/4 m (1122.1) or 384 kHz/0.9 m (1039.5). The default must grow
        // instead of refusing a config its own validate() accepts.
        let base = XtcProcessor::from_sphere(&config()).unwrap();
        assert_eq!(
            base.report().modeling_delay_samples,
            config().taps / 2,
            "the 48 kHz default must stay taps/2"
        );
        for (sample_rate, dist_m) in [(96_000.0, 4.0), (384_000.0, 0.9)] {
            let cfg = XtcConfig {
                sample_rate,
                dist_m,
                ..config()
            };
            let geometry = Geometry::new(&cfg, cfg.atmosphere.speed_of_sound_m_s(), Pose::ZERO);
            let max_path = geometry
                .delays_seconds
                .iter()
                .flatten()
                .fold(0.0_f64, |m, &v| m.max(v))
                * cfg.sample_rate;
            assert!(
                max_path > (cfg.taps / 2) as f64,
                "fixture must exceed taps/2"
            );
            let processor = XtcProcessor::from_sphere(&cfg).unwrap_or_else(|e| {
                panic!("{sample_rate} Hz / {dist_m} m must design with the default: {e}")
            });
            let delay = processor.report().modeling_delay_samples;
            assert!(
                (delay as f64) > max_path,
                "{sample_rate} Hz / {dist_m} m: delay {delay} does not cover {max_path:.1}"
            );
            assert_eq!(delay, default_modeling_delay(cfg.taps, max_path));
            assert!(delay < cfg.taps, "the delay must leave room in the FIR");
        }
        // An explicit delay inside the 32-tap tail fade would attenuate the
        // direct path to nothing; the design must refuse it rather than ship a
        // dead direct path.
        let in_fade = XtcConfig {
            modeling_delay_samples: Some(config().taps - 1),
            ..config()
        };
        assert!(
            XtcProcessor::from_sphere(&in_fade).is_err(),
            "a modeling delay at taps - 1 lands inside the tail fade and must be refused"
        );
    }

    #[test]
    fn public_effective_delay_matches_the_design_report() {
        // The engine, the CLI and the daemon must derive one delay from one
        // function: the report a caller reads is exactly what the shared helper
        // answers for the same config and pose.
        for (sample_rate, dist_m) in [
            (48_000.0, 0.9),
            (48_000.0, 4.0),
            (96_000.0, 0.9),
            (96_000.0, 4.0),
            (384_000.0, 0.9),
        ] {
            let cfg = XtcConfig {
                sample_rate,
                dist_m,
                ..config()
            };
            let processor = XtcProcessor::from_sphere(&cfg)
                .unwrap_or_else(|e| panic!("{sample_rate} Hz / {dist_m} m must design: {e}"));
            assert_eq!(
                cfg.effective_modeling_delay_samples(Pose::ZERO),
                processor.report().modeling_delay_samples,
                "{sample_rate} Hz / {dist_m} m: the shared helper and the report disagree"
            );
            let reported = processor.report().delays_samples;
            assert_eq!(
                cfg.max_propagation_delay_samples(Pose::ZERO),
                reported[0][0]
                    .max(reported[0][1])
                    .max(reported[1][0])
                    .max(reported[1][1]),
                "{sample_rate} Hz / {dist_m} m: the shared geometry and the report disagree"
            );
        }
    }

    #[test]
    fn measured_hrir_onset_is_not_delayed_twice() {
        let cfg = config();
        let impulse = |tap: usize| {
            let mut h = vec![0.0_f64; 256];
            h[tap] = 1.0;
            h
        };
        // A measured pair whose onset sits at a known tap: speaker 0 at 7/19,
        // speaker 1 at 23/37 taps. The design must invert these spectra and
        // must not add the geometry delay a second time.
        let speakers = [
            SpeakerHrir {
                left: impulse(7),
                right: impulse(19),
            },
            SpeakerHrir {
                left: impulse(23),
                right: impulse(37),
            },
        ];
        let onsets = [[7usize, 23], [19, 37]];
        let c = c_matrix(&cfg, &HeadModel::Fixed(speakers), Pose::ZERO).unwrap();
        let n = cfg.n_fft as f64;
        for ear in 0..2 {
            for spk in 0..2 {
                let d = onsets[ear][spk];
                let tap = c_onset_tap(&c, ear, spk, cfg.n_fft);
                assert_eq!(tap, d, "ear {ear} speaker {spk}: onset tap {tap}, want {d}");
                for k in [1usize, 7, 101, 1000] {
                    // C(e^{jw}) = e^{-j w d} exactly: a resampled impulse.
                    let want = Complex::from_polar(
                        1.0,
                        -2.0 * std::f64::consts::PI * k as f64 * d as f64 / n,
                    );
                    let got = c[k][ear][spk];
                    let err = got.sub(want).norm();
                    assert!(
                        err < 1.0e-9,
                        "ear {ear} speaker {spk} bin {k}: |C| = {}, |C - e^-jwd| = {err:e}; \
                         the measured onset was delayed a second time",
                        got.norm()
                    );
                }
            }
        }
    }

    #[test]
    fn fixed_hrirs_match_their_spectra_and_are_pose_invariant() {
        let cfg = config();
        let speakers = frequency_dependent_speakers();
        let head = HeadModel::Fixed(speakers.clone());
        let speed = cfg.atmosphere.speed_of_sound_m_s();
        let geometry = Geometry::new(&cfg, speed, Pose::ZERO);
        let n_bins = cfg.n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..n_bins)
            .map(|k| k as f64 * cfg.sample_rate / cfg.n_fft as f64)
            .collect();
        let hrtf = head.spectra(&cfg, &geometry, &freqs).unwrap();
        let c = c_matrix(&cfg, &head, Pose::ZERO).unwrap();
        for k in 0..n_bins {
            for ear in 0..2 {
                for spk in 0..2 {
                    let diff = c[k][ear][spk].sub(hrtf[spk * 2 + ear][k]).norm();
                    assert!(
                        diff < 1.0e-12,
                        "bin {k} ear {ear} speaker {spk}: c differs from the HRIR spectrum \
                         by {diff:e}; a measured HRIR must not get a propagation term added"
                    );
                }
            }
        }
        // The frequency index must be the bin, not a constant.
        for k in [10usize, 50, 200] {
            let d = c[k][0][0].sub(c[k + 1][0][0]).norm();
            assert!(
                d > 1.0e-9,
                "bins {k} and {} are identical ({d:e}); the frequency index was dropped",
                k + 1
            );
        }
        // Fixed HRIRs are measured at one pose; the c matrix must not move.
        let moved = Pose {
            x_cm: 20.0,
            yaw_deg: 20.0,
            ..Pose::ZERO
        };
        let c_moved = c_matrix(&cfg, &head, moved).unwrap();
        for k in 0..n_bins {
            for ear in 0..2 {
                for spk in 0..2 {
                    let diff = c_moved[k][ear][spk].sub(c[k][ear][spk]).norm();
                    assert!(
                        diff < 1.0e-12,
                        "bin {k} ear {ear} speaker {spk}: the Fixed matrix changed by \
                         {diff:e} at a pose change; its HRIRs already carry the delay"
                    );
                }
            }
        }
        let processor = XtcProcessor::from_hrirs(&cfg, &speakers).unwrap();
        let sep_design = processor.separation_db_at_pose(&Pose::ZERO).unwrap();
        let sep_moved = processor.separation_db_at_pose(&moved).unwrap();
        println!(
            "fixed head: separation {sep_design:.2} dB at design, {sep_moved:.2} dB at the moved pose"
        );
        assert!(
            (sep_design - sep_moved).abs() < 1.0e-9,
            "a Fixed head is pose-invariant, got {sep_design:.3} vs {sep_moved:.3} dB"
        );
    }

    #[test]
    fn separation_db_at_pose_uses_the_frequency_indexed_c_matrix() {
        let cfg = config();
        let speakers = frequency_dependent_speakers();
        let processor = XtcProcessor::from_hrirs(&cfg, &speakers).unwrap();
        let pose = Pose::ZERO;
        let sep = processor.separation_db_at_pose(&pose).unwrap();
        let speed = cfg.atmosphere.speed_of_sound_m_s();
        let geometry = Geometry::new(&cfg, speed, pose);
        let n_bins = cfg.n_fft / 2 + 1;
        let freqs: Vec<f64> = (0..n_bins)
            .map(|k| k as f64 * cfg.sample_rate / cfg.n_fft as f64)
            .collect();
        let hrtf = HeadModel::Fixed(speakers)
            .spectra(&cfg, &geometry, &freqs)
            .unwrap();
        // Direct reference: hrtf[speaker * 2 + ear][bin], the defined indexing.
        let reference: Vec<Mat2> = (0..n_bins)
            .map(|k| {
                let mut m = mat2_zeros();
                for (ear, row) in m.iter_mut().enumerate() {
                    for (spk, cell) in row.iter_mut().enumerate() {
                        *cell = hrtf[spk * 2 + ear][k];
                    }
                }
                m
            })
            .collect();
        // Pre-fix matrix: hrtf[speaker][ear], i.e. bin `ear` for every frequency
        // and rows 2/3 never read.
        let legacy: Vec<Mat2> = (0..n_bins)
            .map(|_| {
                let mut m = mat2_zeros();
                for (ear, row) in m.iter_mut().enumerate() {
                    for (spk, cell) in row.iter_mut().enumerate() {
                        *cell = hrtf[spk][ear];
                    }
                }
                m
            })
            .collect();
        let h = fir_spectra(&processor.fir, cfg.n_fft);
        let lo = processor.report().working_band_hz[0];
        let hi = processor.report().working_band_hz[1];
        let direct = erb_separation_db(&reference, &h, cfg.n_fft, cfg.sample_rate, lo, hi);
        let legacy_db = erb_separation_db(&legacy, &h, cfg.n_fft, cfg.sample_rate, lo, hi);
        println!(
            "separation: processor {sep:.2} dB, indexed reference {direct:.2} dB, \
             pre-fix indexing {legacy_db:.2} dB"
        );
        assert!(
            (sep - direct).abs() < 1.0e-9,
            "separation_db_at_pose must use the frequency-indexed matrix: \
             {sep:.3} vs reference {direct:.3} dB"
        );
        assert!(
            (sep - legacy_db).abs() > 1.0,
            "the wrong-bin indexing must change separation by >1 dB; got {sep:.2} vs \
             {legacy_db:.2} dB"
        );
    }

    #[test]
    fn sphere_keeps_the_geometric_delay_and_responds_to_pose() {
        let cfg = config();
        let speed = cfg.atmosphere.speed_of_sound_m_s();
        let zero = Geometry::new(&cfg, speed, Pose::ZERO);
        let moved_pose = Pose {
            x_cm: 20.0,
            yaw_deg: 20.0,
            ..Pose::ZERO
        };
        let moved = Geometry::new(&cfg, speed, moved_pose);
        let head = HeadModel::Sphere;
        let c_zero = c_matrix(&cfg, &head, Pose::ZERO).unwrap();
        let c_moved = c_matrix(&cfg, &head, moved_pose).unwrap();
        let mut shifted = 0;
        for ear in 0..2 {
            for spk in 0..2 {
                let d0 = (zero.delays_seconds[ear][spk] * cfg.sample_rate).round() as i64;
                let d1 = (moved.delays_seconds[ear][spk] * cfg.sample_rate).round() as i64;
                let t0 = c_onset_tap(&c_zero, ear, spk, cfg.n_fft) as i64;
                let t1 = c_onset_tap(&c_moved, ear, spk, cfg.n_fft) as i64;
                assert!(
                    (t0 - d0).abs() <= 1,
                    "design pose ear {ear} speaker {spk}: onset {t0}, \
                     geometry delay {d0} samples"
                );
                assert!(
                    (t1 - d1).abs() <= 1,
                    "moved pose ear {ear} speaker {spk}: onset {t1}, \
                     geometry delay {d1} samples"
                );
                assert!(
                    (t1 - t0 - (d1 - d0)).abs() <= 1,
                    "ear {ear} speaker {spk}: onset moved by {} samples, geometry by {}",
                    t1 - t0,
                    d1 - d0
                );
                if (d1 - d0).abs() >= 5 {
                    shifted += 1;
                }
            }
        }
        assert!(
            shifted >= 2,
            "the chosen pose must move at least two path delays by >=5 samples; {shifted} did"
        );
        let processor = XtcProcessor::from_sphere(&cfg).unwrap();
        let s0 = processor.separation_db_at_pose(&Pose::ZERO).unwrap();
        let s1 = processor.separation_db_at_pose(&moved_pose).unwrap();
        println!("sphere separation: design {s0:.2} dB, moved {s1:.2} dB");
        assert!(
            (s0 - s1).abs() > 1.0,
            "a pose change must move the sphere c matrix enough to change separation; \
             got {s0:.2} vs {s1:.2} dB"
        );
    }

    #[test]
    fn sofa_direction_honours_radian_source_units() {
        let cfg = config();
        let degrees = measured_sofa(&cfg);
        let mut radians = degrees.clone();
        radians.position_metadata.source_units = "radian, radian, metre".to_string();
        for p in &mut radians.source_position {
            p[0] = p[0].to_radians();
            p[1] = p[1].to_radians();
        }
        let c_deg = c_matrix(
            &cfg,
            &HeadModel::Sofa(Box::new(degrees.clone())),
            Pose::ZERO,
        )
        .unwrap();
        let c_rad = c_matrix(&cfg, &HeadModel::Sofa(Box::new(radians)), Pose::ZERO).unwrap();
        for k in 0..c_deg.len() {
            for ear in 0..2 {
                for spk in 0..2 {
                    let diff = c_deg[k][ear][spk].sub(c_rad[k][ear][spk]).norm();
                    assert!(
                        diff < 1.0e-12,
                        "bin {k} ear {ear} speaker {spk}: the radian set differs from the \
                         degree set by {diff:e}"
                    );
                }
            }
        }
        let mut bad = degrees;
        bad.position_metadata.source_units = "degree, gon, metre".to_string();
        let err = XtcProcessor::from_sofa(&cfg, &bad)
            .err()
            .expect("unknown angular units must be rejected")
            .to_string();
        assert!(
            err.contains("expected \"degree\" or \"radian\""),
            "unknown angular units must be rejected, got: {err}"
        );
    }

    /// Sabotage switches are affirmative-only: a gate or profiling matrix that
    /// exports every flag as `0`, `false`, or empty must not perturb the
    /// processor.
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
        let name = "ABRAS_SABOTAGE_TEST_XTC_SEMANTICS";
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
