//! Stand -> ear transfer: convert a blocked-canal or in-ear capture to the
//! eardrum (DRP) reference the HRTF/HpTF pipeline expects.
//!
//! ## The model (pinned)
//!
//! Møller, Hammershøi, Jensen & Sørensen, "Binaural synthesis: obtaining the
//! correct sound at the eardrums", *Proc. 15th Int. Congress on Acoustics
//! (ICA'95)*, Trondheim, 1995, pp. 473–476, Eq. (1) and Fig. 2, split the
//! free-field-to-eardrum transmission into three factors:
//!
//! ```text
//! p_eardrum / p_ref = (p_blocked / p_ref) · (p_open / p_blocked) · (p_eardrum / p_open)
//! ```
//!
//! * `p_blocked / p_ref` is the direction-dependent blocked-canal HRTF — what a
//!   blocked-canal measurement (or a loudspeaker "stand" capture at the blocked
//!   entrance) records.
//! * `p_open / p_blocked = Z_canal / (Z_canal + Z_source)` is the pressure
//!   division at the measurement plane: the ear canal is the load, and the
//!   recording source (free-air radiation for a stand, the headphone/IEM
//!   output for a coupled capture) has acoustic impedance `Z_source`. This is
//!   the Thévenin equivalent of Møller et al. Fig. 2 (`Z_radiation`,
//!   `P_blocked`).
//! * `p_eardrum / p_open` is the transmission along the ear canal, modelled by
//!   the Webster horn of [`crate::scattering::webster_ear_canal_tf`]
//!   (Shaw 1974 / Hudde 1998 tympanic-membrane impedance, 16-segment ABCD,
//!   viscothermal wall loss).
//!
//! The second and third factors are direction-independent (Møller et al.;
//! Hammershøi & Møller, *J. Acoust. Soc. Am.* 100(1):408–427, 1996), so the
//! conversion is one scalar complex correction per frequency, applied to both
//! directions and both ears:
//!
//! ```text
//! H_drp(f) = H_captured(f) · H_canal(f) · Z_canal(f) / (Z_canal(f) + Z_source(f))
//! ```
//!
//! For an in-ear capture the probe blocks the canal at the insertion depth, so
//! `H_canal` is evaluated over the remaining length `canal_mm - depth_mm`
//! (the same Webster model, with its documented 15..38 mm clamp; validation
//! keeps the remaining length inside that range). The capture reference is
//! declared, never guessed: [`CaptureMode`].
//!
//! ## Source impedance
//!
//! [`SourceModel::Ideal`] is the open-circuit reading (`Z_source = 0`, division
//! 1). [`SourceModel::FreeField`] uses the unflanged-pipe radiation impedance of
//! Levine & Schwinger, *Phys. Rev.* 73(4):383–406, 1948, in the plane-wave
//! limit: `Z_rad = (rho c / S) [ (ka)^2 / 4 + i · 0.6127 · ka ]` (the corrected
//! static end correction `l0/a = 0.6127` from arXiv:2612.01816, Eq. (17);
//! the often-quoted 0.6133 is 0.1 % high). The model is clamped at `ka = 1`
//! (≈14 kHz for a 3.74 mm-radius canal), its stated range. A coupled
//! headphone/IEM has a device-specific `Z_source`; supply it as measured knots
//! with [`SourceModel::Measured`] in rayl (Pa·s/m³), the units of `Z_canal`.
//! The twin-rig estimator [`estimate_source_impedance`] recovers `Z_source`
//! from two known loads (e.g. a 711 and a 5128 coupler).
//!
//! ## Unvalidated pieces (named, not faked)
//!
//! * No measured 711/5128 impedance pair or human canal-length distribution is
//!   in-tree, so the free-field path is the only one exercised by the release
//!   tests; the measured-source path is validated with synthetic impedances.
//! * The canal model is the existing one-dimensional Webster horn: it is
//!   lossy, tapered and tympanically loaded, but it is not a subject-specific
//!   geometry and a bent canal is not modelled.
//! * One canal length applies to both receivers. Per-ear lengths are not
//!   carried by the config yet.
//! * The conversion zero-pads each HRIR to at least `2·n` before the bin
//!   multiply (the linear-convolution length for an `n`-tap HRIR and an
//!   `n`-tap correction) and truncates back to `n`, so the stored length is
//!   unchanged and the near tail cannot fold onto the onset. The residual is
//!   the correction response beyond the padded grid, measured in
//!   `correction_does_not_wrap_the_tail_onto_the_onset`.
//! * The correction is not causal: the Webster attenuation is amplitude-only
//!   (`alpha ∝ sqrt(f)`, no matching dispersion), so a pre-response of a few
//!   percent of the peak precedes lag 0 even under an exact linear
//!   convolution. It is a property of the pinned canal model, not of the FFT
//!   grid, and the release tests state it rather than hiding it.
//!
//! ## SABOTAGE
//!
//! `ABRAS_SABOTAGE_STAND_TO_EAR=1` makes [`inverse_correction`] return the
//! correction itself instead of its reciprocal, so the synthetic round trip
//! (`H_drp -> blocked capture -> recover`) is no longer the identity and
//! `blocked_canal_round_trip_recovers_the_eardrum_response` goes red.

use serde::{Deserialize, Serialize};

use crate::fft::{Complex, FftPlan};
use crate::scattering::{DEFAULT_EAR_CANAL_MM, webster_ear_canal_tf};
use crate::sofa::SimpleFreeFieldHrir;

use std::f64::consts::PI;

/// Speed of sound used by the canal and radiation models, m/s.
pub const STAND_TO_EAR_C_M_S: f64 = 343.0;
/// Air density used by the radiation model, kg/m³.
pub const AIR_DENSITY_KG_M3: f64 = 1.2041;
/// Canal entrance cross-section of the Webster model, m² (matches `scattering`).
pub const CANAL_ENTRANCE_AREA_M2: f64 = 44.0e-6;
/// Accepted canal-length range, mm (the Webster model's documented clamp).
pub const CANAL_MIN_MM: f64 = 15.0;
/// Accepted canal-length range, mm.
pub const CANAL_MAX_MM: f64 = 38.0;
/// Largest accepted probe insertion depth, mm.
pub const MAX_PROBE_DEPTH_MM: f64 = 15.0;
/// Corrected static end correction `l0/a` of the unflanged pipe (arXiv:2612.01816).
pub const UNFLANGED_END_CORRECTION: f64 = 0.6127;

/// What the input capture is referenced to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureMode {
    /// No conversion: the capture is already at the reference the bake expects.
    #[default]
    #[serde(rename = "off")]
    Off,
    /// Probe at the blocked canal entrance (`p_blocked`).
    #[serde(rename = "blocked")]
    BlockedCanal,
    /// Probe inserted `probe_depth_mm` into the canal; the remaining horn to
    /// the drum is `canal_mm - probe_depth_mm`.
    #[serde(rename = "in-ear")]
    InEar,
}

impl CaptureMode {
    /// Every mode, in CLI help order.
    pub const ALL: [Self; 3] = [Self::Off, Self::BlockedCanal, Self::InEar];

    /// Stable token for config files and the CLI parser.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::BlockedCanal => "blocked",
            Self::InEar => "in-ear",
        }
    }

    /// Parse [`Self::as_str`] plus the one obvious alias.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "blocked" | "blocked-canal" | "blocked_canal" => Some(Self::BlockedCanal),
            "in-ear" | "in_ear" | "inear" | "insert" => Some(Self::InEar),
            _ => None,
        }
    }
}

/// The acoustic source impedance loading the canal at the capture plane.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SourceModel {
    /// Open-circuit reading: `Z_source = 0`, pressure division exactly 1.
    #[default]
    #[serde(rename = "ideal")]
    Ideal,
    /// Free-field stand capture: unflanged-pipe radiation impedance.
    #[serde(rename = "free-field")]
    FreeField,
    /// A measured `Z_source(f)` curve, in rayl, with at least two knots.
    #[serde(rename = "measured")]
    Measured(Vec<SourceZPoint>),
}

impl SourceModel {
    /// Stable token for config files and the CLI parser.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ideal => "ideal",
            Self::FreeField => "free-field",
            Self::Measured(_) => "measured",
        }
    }

    /// Parse the token; `Measured` needs the curve supplied separately.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "ideal" | "open" => Some(Self::Ideal),
            "free-field" | "free_field" | "freefield" | "stand" => Some(Self::FreeField),
            "measured" | "file" => Some(Self::Measured(Vec::new())),
            _ => None,
        }
    }
}

/// One knot of a measured acoustic impedance, in rayl (Pa·s/m³).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceZPoint {
    /// Frequency, Hz (> 0).
    pub f_hz: f64,
    /// Real part of the acoustic impedance, rayl.
    pub re_rayl: f64,
    /// Imaginary part of the acoustic impedance, rayl.
    pub im_rayl: f64,
}

/// Configuration of the stand -> ear reference conversion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StandToEarCfg {
    /// Capture reference being converted. `Off` is a bit-exact no-op.
    pub mode: CaptureMode,
    /// Effective canal length, mm (15..=38, default 25).
    pub canal_mm: f64,
    /// Probe insertion depth for [`CaptureMode::InEar`], mm. The remaining
    /// canal must stay at least [`CANAL_MIN_MM`] long.
    pub probe_depth_mm: f64,
    /// Source impedance loading the canal at the capture plane.
    pub source: SourceModel,
}

impl Default for StandToEarCfg {
    fn default() -> Self {
        Self {
            mode: CaptureMode::Off,
            canal_mm: DEFAULT_EAR_CANAL_MM,
            probe_depth_mm: 0.0,
            source: SourceModel::FreeField,
        }
    }
}

impl StandToEarCfg {
    /// True when a conversion should run.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.mode != CaptureMode::Off
    }

    /// Validate the ranges and the measured curve, naming the offending field.
    pub fn validate(&self) -> Result<(), String> {
        if !self.is_active() {
            return Ok(());
        }
        if !self.canal_mm.is_finite() || !(CANAL_MIN_MM..=CANAL_MAX_MM).contains(&self.canal_mm) {
            return Err(format!(
                "stand-to-ear.canal_mm must be in {CANAL_MIN_MM}..={CANAL_MAX_MM} mm, got {}",
                self.canal_mm
            ));
        }
        if !self.probe_depth_mm.is_finite()
            || !(0.0..=MAX_PROBE_DEPTH_MM).contains(&self.probe_depth_mm)
        {
            return Err(format!(
                "stand-to-ear.probe_depth_mm must be in 0.0..={MAX_PROBE_DEPTH_MM} mm, got {}",
                self.probe_depth_mm
            ));
        }
        if self.mode == CaptureMode::InEar && self.canal_mm - self.probe_depth_mm < CANAL_MIN_MM {
            return Err(format!(
                "stand-to-ear: in-ear probe at {} mm leaves {:.1} mm of canal; the Webster \
                 model needs at least {CANAL_MIN_MM} mm",
                self.probe_depth_mm,
                self.canal_mm - self.probe_depth_mm
            ));
        }
        if let SourceModel::Measured(points) = &self.source {
            validate_source_curve(points)?;
        }
        Ok(())
    }

    /// One-line summary for stage logging and the sidecar.
    pub fn summary(&self) -> String {
        if !self.is_active() {
            return "off".to_string();
        }
        let src = match &self.source {
            SourceModel::Ideal => "ideal source".to_string(),
            SourceModel::FreeField => "free-field radiation".to_string(),
            SourceModel::Measured(p) => format!("measured source ({} knots)", p.len()),
        };
        match self.mode {
            CaptureMode::Off => "off".to_string(),
            CaptureMode::BlockedCanal => {
                format!("stand->ear blocked canal {:.1} mm · {src}", self.canal_mm)
            }
            CaptureMode::InEar => format!(
                "stand->ear in-ear {:.1} mm canal, {:.1} mm probe · {src}",
                self.canal_mm, self.probe_depth_mm
            ),
        }
    }
}

fn validate_source_curve(points: &[SourceZPoint]) -> Result<(), String> {
    if points.len() < 2 {
        return Err(format!(
            "stand-to-ear.source measured needs at least two impedance knots, got {}",
            points.len()
        ));
    }
    for (i, p) in points.iter().enumerate() {
        if !p.f_hz.is_finite() || p.f_hz <= 0.0 {
            return Err(format!(
                "stand-to-ear.source knot {i}: f_hz must be finite and > 0, got {}",
                p.f_hz
            ));
        }
        if !p.re_rayl.is_finite() || !p.im_rayl.is_finite() {
            return Err(format!(
                "stand-to-ear.source knot {i}: impedance must be finite, got {}+j{}",
                p.re_rayl, p.im_rayl
            ));
        }
        if i > 0 && p.f_hz <= points[i - 1].f_hz {
            return Err(format!(
                "stand-to-ear.source knots must be strictly increasing in frequency: \
                 {} Hz follows {} Hz",
                p.f_hz,
                points[i - 1].f_hz
            ));
        }
    }
    Ok(())
}

/// The pressure division `Z_ear / (Z_ear + Z_source)`.
#[inline]
pub fn pressure_division(z_ear: Complex, z_source: Complex) -> Complex {
    z_ear.div(z_ear.add(z_source))
}

/// Thévenin source-impedance recalculation of a measured transfer.
///
/// With a source impedance `Z` the pressure across the ear load `Z_ear` is
/// `p(Z) = p_oc · Z_ear / (Z + Z_ear)`. The transfer measured with `Z_source`
/// therefore converts to one measured with `Z_ref` by
///
/// ```text
/// H_ref = H_meas · (Z_source + Z_ear) / (Z_ref + Z_ear)
/// ```
///
/// (`Z_ref = 0` is the open-circuit/open-air reference; `Z_ref = Z_source` is
/// the identity).
#[inline]
pub fn thevenin_recalc(
    h_meas: Complex,
    z_source: Complex,
    z_ear: Complex,
    z_ref: Complex,
) -> Complex {
    h_meas.mul(z_source.add(z_ear).div(z_ref.add(z_ear)))
}

/// Twin-rig estimate of an unknown source impedance from two known loads.
///
/// With `p_i = p_oc · Z_i / (Z_s + Z_i)` for the two loads `Z1`, `Z2`,
///
/// ```text
/// Z_s = Z1 · Z2 · (p2 - p1) / (p1 · Z2 - p2 · Z1)
/// ```
///
/// Degenerate when `p1 / Z1 == p2 / Z2` (for example two equal loads with
/// equal pressures): the pair carries no information about `Z_s`, and the
/// function refuses instead of returning a huge number. Equal pressures across
/// *different* loads are meaningful: they imply `Z_s = 0`.
pub fn estimate_source_impedance(
    p1: Complex,
    p2: Complex,
    z1: Complex,
    z2: Complex,
) -> Result<Complex, String> {
    let num = z1.mul(z2).mul(p2.sub(p1));
    let den = p1.mul(z2).sub(p2.mul(z1));
    if den.norm() <= 1e-30 {
        return Err(
            "stand-to-ear twin-rig: the two measurements carry no source-impedance \
             information (p1/Z1 equals p2/Z2)"
                .to_string(),
        );
    }
    Ok(num.div(den))
}

/// Acoustic radiation impedance of an unflanged circular pipe, in rayl.
///
/// Levine & Schwinger (1948) plane-wave limit,
/// `Z = (rho c / S) [ (ka)^2 / 4 + i · l0/a · ka ]`, with the corrected
/// `l0/a = 0.6127` (arXiv:2612.01816, Eq. (17)). Clamped at `ka = 1`, the
/// limit of the approximation; above it the reactance is held, not extrapolated.
pub fn radiation_impedance_rayl(f_hz: f64, area_m2: f64, c_m_s: f64) -> Complex {
    if f_hz <= 0.0 || area_m2 <= 0.0 || c_m_s <= 0.0 {
        return Complex::ZERO;
    }
    let radius = (area_m2 / PI).sqrt();
    let ka = (2.0 * PI * f_hz / c_m_s * radius).min(1.0);
    let z0 = AIR_DENSITY_KG_M3 * c_m_s / area_m2;
    Complex::new(0.25 * ka * ka, UNFLANGED_END_CORRECTION * ka).scale(z0)
}

#[cfg(test)]
fn sabotage_env(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// `ABRAS_SABOTAGE_STAND_TO_EAR=1`: make the "inverse" correction the
/// correction itself, so the synthetic round trip cannot recover the input.
#[cfg(test)]
fn stand_to_ear_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_STAND_TO_EAR"))
}

#[cfg(not(test))]
fn stand_to_ear_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_STAND_TO_EAR_UNPADDED=1`: apply the correction on the
/// unpadded HRIR grid, so the bin multiply is a circular convolution and the
/// correction tail folds onto the HRIR onset.
/// `correction_does_not_wrap_the_tail_onto_the_onset` goes red.
#[cfg(test)]
fn stand_to_ear_unpadded_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| sabotage_env("ABRAS_SABOTAGE_STAND_TO_EAR_UNPADDED"))
}

#[cfg(not(test))]
fn stand_to_ear_unpadded_sabotage() -> bool {
    false
}

/// Algebraic inverse of a per-bin correction: `1 / C`.
///
/// Under `ABRAS_SABOTAGE_STAND_TO_EAR=1` this returns `C` unchanged, which
/// turns the round-trip test red.
pub fn inverse_correction(correction: &[Complex]) -> Vec<Complex> {
    if stand_to_ear_sabotage() {
        return correction.to_vec();
    }
    correction
        .iter()
        .map(|c| {
            if c.norm() <= 1e-30 {
                Complex::ZERO
            } else {
                Complex::ONE.div(*c)
            }
        })
        .collect()
}

/// A per-bin blocked/in-ear -> eardrum correction for one sample rate.
pub struct StandToEar {
    cfg: StandToEarCfg,
    sample_rate_hz: f64,
    n_fft: usize,
    correction: Vec<Complex>,
}

impl StandToEar {
    /// Build the correction on an `n_fft`-point real FFT grid.
    ///
    /// `n_fft` is a power of two (the [`FftPlan`] rule). The correction covers
    /// bins `0..=n_fft/2`.
    pub fn new(cfg: StandToEarCfg, sample_rate_hz: f64, n_fft: usize) -> Result<Self, String> {
        cfg.validate()?;
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err(format!(
                "stand-to-ear: sample rate must be finite and > 0, got {sample_rate_hz}"
            ));
        }
        if n_fft < 2 || !n_fft.is_power_of_two() {
            return Err(format!(
                "stand-to-ear: FFT length must be a power of two >= 2, got {n_fft}"
            ));
        }
        let correction = correction_bins(&cfg, sample_rate_hz, n_fft);
        Ok(Self {
            cfg,
            sample_rate_hz,
            n_fft,
            correction,
        })
    }

    /// Configured correction, indexed by FFT bin.
    #[inline]
    pub fn correction(&self) -> &[Complex] {
        &self.correction
    }

    /// Sample rate the correction was built for.
    #[inline]
    pub fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }

    /// FFT length the correction was built for.
    #[inline]
    pub fn n_fft(&self) -> usize {
        self.n_fft
    }

    /// Multiply a spectrum by the correction, in place.
    pub fn apply(&self, bins: &mut [Complex]) -> Result<(), String> {
        if bins.len() != self.correction.len() {
            return Err(format!(
                "stand-to-ear: spectrum has {} bins, correction has {}",
                bins.len(),
                self.correction.len()
            ));
        }
        for (b, c) in bins.iter_mut().zip(&self.correction) {
            *b = b.mul(*c);
        }
        Ok(())
    }

    /// Apply the correction to every HRIR of a measured set, in place.
    ///
    /// The correction is a sampled analytic response with a long tail (the
    /// canal's ringing decays over thousands of samples). Multiplying on the
    /// HRIR grid itself would therefore be a *circular* convolution: the tail
    /// beyond `set.n - at` folds onto the pre-onset samples, contaminating the
    /// onset and with it the ITD. The HRIR is instead zero-padded to at least
    /// `2·set.n` (>= `set.n + m - 1` for an `m = set.n`-tap correction, the
    /// linear-convolution length), corrected there, and truncated back to
    /// `set.n` samples. The stored HRIR length is therefore unchanged, and the
    /// residual error is only the correction response beyond the padded grid
    /// (measured in `correction_does_not_wrap_the_tail_onto_the_onset`), not a
    /// fold of the near tail.
    ///
    /// Both receivers get the same filter, so the interaural phase difference
    /// (and therefore the ITD) is unchanged.
    pub fn convert_set(&self, set: &mut SimpleFreeFieldHrir) -> Result<(), String> {
        if !self.cfg.is_active() {
            return Ok(());
        }
        set.validate().map_err(|e| e.to_string())?;
        if (set.sampling_rate_hz - self.sample_rate_hz).abs() > 1e-6 {
            return Err(format!(
                "stand-to-ear: set is {:.1} Hz but the correction was built for {:.1} Hz",
                set.sampling_rate_hz, self.sample_rate_hz
            ));
        }
        let hrir_grid = set.n.max(2).next_power_of_two();
        if hrir_grid != self.n_fft {
            return Err(format!(
                "stand-to-ear: set needs a {hrir_grid}-point FFT but the correction was built \
                 for {} points",
                self.n_fft
            ));
        }
        let n_fft = if stand_to_ear_unpadded_sabotage() {
            hrir_grid
        } else {
            (2 * set.n).max(2).next_power_of_two()
        };
        let plan = FftPlan::new(n_fft);
        let n_bins = n_fft / 2 + 1;
        let correction = correction_bins(&self.cfg, self.sample_rate_hz, n_fft);
        let mut padded = vec![0.0_f64; n_fft];
        let mut scratch = vec![Complex::ZERO; n_fft];
        let mut bins = vec![Complex::ZERO; n_bins];
        let mut full = vec![0.0_f64; n_fft];
        let n = set.n;
        for m in 0..set.m {
            for r in 0..set.r {
                padded.iter_mut().for_each(|v| *v = 0.0);
                let start = (m * set.r + r) * n;
                padded[..n].copy_from_slice(&set.ir[start..start + n]);
                plan.rfft(&padded, &mut scratch, &mut bins);
                for (b, c) in bins.iter_mut().zip(&correction) {
                    *b = b.mul(*c);
                }
                plan.irfft(&bins, &mut scratch, &mut full);
                set.ir[start..start + n].copy_from_slice(&full[..n]);
            }
        }
        set.validate().map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// The correction sampled on an `n_fft`-point real-FFT grid, bins `0..=n_fft/2`.
fn correction_bins(cfg: &StandToEarCfg, sample_rate_hz: f64, n_fft: usize) -> Vec<Complex> {
    let n_bins = n_fft / 2 + 1;
    let mut correction = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        let f = k as f64 * sample_rate_hz / n_fft as f64;
        correction.push(correction_at(cfg, f));
    }
    correction
}

/// The correction at one frequency: canal transmission times pressure division.
fn correction_at(cfg: &StandToEarCfg, f_hz: f64) -> Complex {
    if !cfg.is_active() {
        return Complex::ONE;
    }
    // The Webster model is the identity at DC and the pressure division is
    // undefined there (the tympanic impedance tends to infinity); both limits
    // are 1, and the DC bin must stay real.
    if f_hz <= 1e-6 {
        return Complex::ONE;
    }
    let remaining_mm = match cfg.mode {
        CaptureMode::InEar => cfg.canal_mm - cfg.probe_depth_mm,
        CaptureMode::BlockedCanal | CaptureMode::Off => cfg.canal_mm,
    };
    let h_canal = webster_ear_canal_tf(f_hz, remaining_mm, STAND_TO_EAR_C_M_S);
    let (z_ear, z0) = canal_input_impedance(f_hz, remaining_mm);
    let z_source = source_impedance(cfg, f_hz, z0);
    if z_ear.norm() <= 1e-30 {
        return h_canal;
    }
    h_canal.mul(pressure_division(z_ear, z_source))
}

/// Input impedance of the Webster horn at the capture plane, normalized by the
/// characteristic impedance `rho c / S_entrance`, plus that impedance in rayl.
fn canal_input_impedance(f_hz: f64, canal_mm: f64) -> (Complex, f64) {
    let z0 = AIR_DENSITY_KG_M3 * STAND_TO_EAR_C_M_S / CANAL_ENTRANCE_AREA_M2;
    if f_hz <= 1e-6 {
        return (Complex::ONE, z0);
    }
    let (a, b, c, d) = horn_abcd(f_hz, canal_mm);
    let l_m = canal_mm.clamp(CANAL_MIN_MM, CANAL_MAX_MM) * 1e-3;
    let flare = -0.5 * (36.0_f64 / 44.0_f64).ln() / l_m;
    let area_l = (-2.0 * flare * l_m).exp();
    let w = 2.0 * PI * f_hz;
    // Normalized tympanic-membrane impedance (Shaw 1974 / Hudde 1998), the same
    // load `crate::scattering::webster_ear_canal_tf` terminates the horn with.
    let z_tm = Complex::new(4.8, 1.5e-5 * w - 2.0e3 / w);
    let z_load = z_tm.scale(1.0 / area_l);
    // Z_in = (A Z_L + B) / (C Z_L + D).
    let num = a.mul(z_load).add(b);
    let den = c.mul(z_load).add(d);
    if den.norm() <= 1e-30 {
        return (Complex::ONE, z0);
    }
    (num.div(den), z0)
}

/// 16-segment ABCD transmission matrix of the tapered, lossy ear canal.
///
/// Mirrors `crate::scattering::webster_ear_canal_tf`'s integration (44 mm²
/// entrance, 36 mm² drum, `alpha_v = 3.5e-5 sqrt(f) / 0.0037`); the module's
/// `horn_abcd_matches_the_scattering_transfer` test pins the two together.
fn horn_abcd(f_hz: f64, canal_mm: f64) -> (Complex, Complex, Complex, Complex) {
    let l_m = canal_mm.clamp(CANAL_MIN_MM, CANAL_MAX_MM) * 1e-3;
    let k = 2.0 * PI * f_hz / STAND_TO_EAR_C_M_S;
    let flare = -0.5 * (36.0_f64 / 44.0_f64).ln() / l_m;
    const N_SEG: usize = 16;
    let dx = l_m / (N_SEG as f64);
    let alpha_v = 3.5e-5 * f_hz.sqrt() / 0.0037;
    let g_re = alpha_v * dx;
    let g_im = k * dx;
    let ch = Complex::new(g_re.cosh() * g_im.cos(), g_re.sinh() * g_im.sin());
    let sh = Complex::new(g_re.sinh() * g_im.cos(), g_re.cosh() * g_im.sin());
    let mut a = Complex::ONE;
    let mut b = Complex::ZERO;
    let mut c = Complex::ZERO;
    let mut d = Complex::ONE;
    for s in 0..N_SEG {
        let x_mid = (s as f64 + 0.5) * dx;
        let area_ratio = (-2.0 * flare * x_mid).exp();
        let z_c = Complex::new(1.0 / area_ratio, 0.0);
        let next_a = a.mul(ch).add(b.mul(sh.div(z_c)));
        let next_b = a.mul(sh.mul(z_c)).add(b.mul(ch));
        let next_c = c.mul(ch).add(d.mul(sh.div(z_c)));
        let next_d = c.mul(sh.mul(z_c)).add(d.mul(ch));
        a = next_a;
        b = next_b;
        c = next_c;
        d = next_d;
    }
    (a, b, c, d)
}

/// The source impedance at `f_hz`, normalized to `z0_rayl`.
fn source_impedance(cfg: &StandToEarCfg, f_hz: f64, z0_rayl: f64) -> Complex {
    match &cfg.source {
        SourceModel::Ideal => Complex::ZERO,
        SourceModel::FreeField => {
            radiation_impedance_rayl(f_hz, CANAL_ENTRANCE_AREA_M2, STAND_TO_EAR_C_M_S)
                .scale(1.0 / z0_rayl)
        }
        SourceModel::Measured(points) => {
            let z = interpolate_source_curve(points, f_hz);
            z.scale(1.0 / z0_rayl)
        }
    }
}

/// Linear interpolation of the measured impedance components in log frequency,
/// with constant extrapolation outside the knots.
fn interpolate_source_curve(points: &[SourceZPoint], f_hz: f64) -> Complex {
    if points.is_empty() {
        return Complex::ZERO;
    }
    let f = f_hz.max(1e-9);
    if f <= points[0].f_hz {
        return Complex::new(points[0].re_rayl, points[0].im_rayl);
    }
    let last = points[points.len() - 1];
    if f >= last.f_hz {
        return Complex::new(last.re_rayl, last.im_rayl);
    }
    for w in points.windows(2) {
        let (p0, p1) = (w[0], w[1]);
        if f <= p1.f_hz {
            let t = ((f / p0.f_hz).ln()) / ((p1.f_hz / p0.f_hz).ln());
            return Complex::new(
                p0.re_rayl + t * (p1.re_rayl - p0.re_rayl),
                p0.im_rayl + t * (p1.im_rayl - p0.im_rayl),
            );
        }
    }
    Complex::new(last.re_rayl, last.im_rayl)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;
    const N_FFT: usize = 1024;

    /// A shape-valid, all-zero HRIR set (`SimpleFreeFieldHrir` has no
    /// `Default`, and `validate` checks every dimension).
    fn blank_set(m: usize, r: usize, n: usize, fs: f64) -> SimpleFreeFieldHrir {
        SimpleFreeFieldHrir {
            metadata: crate::sofa::SofaMetadata::default(),
            m,
            r,
            n,
            sampling_rate_hz: fs,
            ir: vec![0.0; m * r * n],
            delay_samples: vec![0.0; m * r],
            source_position: vec![[0.0; 3]; m],
            receiver_position: vec![[0.0; 3]; r],
            listener_position: vec![[0.0; 3]],
            listener_view: vec![[0.0, 0.0, 1.0]],
            listener_up: vec![[0.0, 1.0, 0.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: crate::sofa::PositionMetadata::default(),
            normalization: None,
        }
    }

    fn active_blocked() -> StandToEarCfg {
        StandToEarCfg {
            mode: CaptureMode::BlockedCanal,
            canal_mm: 25.0,
            probe_depth_mm: 0.0,
            source: SourceModel::FreeField,
        }
    }

    /// A synthetic eardrum-referenced response: two resonances, a broadband
    /// tilt and a propagation delay. Not a measured HRTF, only a smooth
    /// complex curve the round trip must preserve exactly.
    fn synthetic_drp(f_hz: f64) -> Complex {
        if f_hz <= 0.0 {
            return Complex::ONE;
        }
        let r1 = 1.0 + 0.8 * (-0.5 * ((f_hz / 3_000.0).log2() / 0.18).powi(2)).exp();
        let r2 = 1.0 + 0.5 * (-0.5 * ((f_hz / 9_000.0).log2() / 0.25).powi(2)).exp();
        let tilt = (f_hz / 1_000.0).powf(-0.05);
        let delay_s = 0.000_12;
        Complex::from_polar(r1 * r2 * tilt, -2.0 * PI * f_hz * delay_s)
    }

    fn recover(cfg: &StandToEarCfg, n_fft: usize) -> (f64, f64) {
        let conv = StandToEar::new(cfg.clone(), FS, n_fft).unwrap();
        let universe = inverse_correction(conv.correction());
        let n_bins = n_fft / 2 + 1;
        let mut max_abs = 0.0_f64;
        let mut ref_abs = 0.0_f64;
        let mut captured = Vec::with_capacity(n_bins);
        for (k, u) in universe.iter().enumerate() {
            let f = k as f64 * FS / n_fft as f64;
            let drp = synthetic_drp(f);
            // Forward model: the capture is the eardrum response without the
            // canal/pressure-division factors.
            captured.push(drp.mul(*u));
            ref_abs = ref_abs.max(drp.norm());
        }
        let mut bins = captured.clone();
        conv.apply(&mut bins).unwrap();
        for (k, b) in bins.iter().enumerate() {
            let f = k as f64 * FS / n_fft as f64;
            let drp = synthetic_drp(f);
            max_abs = max_abs.max(b.sub(drp).norm());
        }
        (max_abs / ref_abs.max(1e-30), ref_abs)
    }

    #[test]
    fn blocked_canal_round_trip_recovers_the_eardrum_response() {
        let (err, _) = recover(&active_blocked(), N_FFT);
        println!("stand->ear blocked round trip: max relative error {err:e}");
        assert!(
            err < 1e-12,
            "blocked-canal round trip must recover the eardrum response: {err:e}"
        );
    }

    #[test]
    fn in_ear_and_thevenin_round_trips_recover_the_eardrum_response() {
        let in_ear = StandToEarCfg {
            mode: CaptureMode::InEar,
            probe_depth_mm: 6.0,
            ..active_blocked()
        };
        let (err, _) = recover(&in_ear, N_FFT);
        println!("stand->ear in-ear 6 mm round trip: max relative error {err:e}");
        assert!(err < 1e-12, "in-ear round trip: {err:e}");

        let curve = vec![
            SourceZPoint {
                f_hz: 20.0,
                re_rayl: 2.0e6,
                im_rayl: -9.0e6,
            },
            SourceZPoint {
                f_hz: 1_000.0,
                re_rayl: 4.0e6,
                im_rayl: -2.0e6,
            },
            SourceZPoint {
                f_hz: 10_000.0,
                re_rayl: 9.0e6,
                im_rayl: 1.0e6,
            },
        ];
        let thevenin = StandToEarCfg {
            source: SourceModel::Measured(curve),
            ..active_blocked()
        };
        let (err, _) = recover(&thevenin, N_FFT);
        println!("stand->ear measured-source round trip: max relative error {err:e}");
        assert!(err < 1e-12, "measured-source round trip: {err:e}");
    }

    #[test]
    fn horn_abcd_matches_the_scattering_transfer() {
        for &canal in &[15.0, 20.0, 25.0, 31.0, 38.0] {
            for &f in &[100.0, 1_000.0, 3_500.0, 9_000.0, 16_000.0] {
                let (a, b, _, _) = horn_abcd(f, canal);
                let l_m = canal * 1e-3;
                let flare = -0.5 * (36.0_f64 / 44.0_f64).ln() / l_m;
                let area_l = (-2.0 * flare * l_m).exp();
                let w = 2.0 * PI * f;
                let z_tm = Complex::new(4.8, 1.5e-5 * w - 2.0e3 / w);
                let z_load = z_tm.scale(1.0 / area_l);
                let mine = Complex::ONE.div(a.add(b.div(z_load)));
                let pinned = webster_ear_canal_tf(f, canal, STAND_TO_EAR_C_M_S);
                let rel = mine.sub(pinned).norm() / pinned.norm().max(1e-30);
                assert!(
                    rel < 1e-12,
                    "Webster ABCD drift at {f} Hz / {canal} mm: {rel:e}"
                );
            }
        }
    }

    #[test]
    fn canal_and_source_models_move_the_correction() {
        let blocked = StandToEar::new(active_blocked(), FS, N_FFT).unwrap();
        let ideal = StandToEar::new(
            StandToEarCfg {
                source: SourceModel::Ideal,
                ..active_blocked()
            },
            FS,
            N_FFT,
        )
        .unwrap();
        // The canal alone is a real correction: its magnitude departs from 1
        // by more than 3 dB somewhere in the 2..10 kHz band.
        let n_bins = N_FFT / 2 + 1;
        let mut max_db = 0.0_f64;
        for k in 0..n_bins {
            let f = k as f64 * FS / N_FFT as f64;
            if (2_000.0..=10_000.0).contains(&f) {
                max_db = max_db.max(20.0 * blocked.correction()[k].norm().log10().abs());
            }
        }
        assert!(
            max_db > 3.0,
            "the Webster canal must color the correction by > 3 dB, got {max_db:.2} dB"
        );
        // The free-field pressure division is a second-order effect, but it is
        // not the identity: at 1 kHz the two sources differ.
        let k1k = (1_000.0 / (FS / N_FFT as f64)).round() as usize;
        let d = blocked.correction()[k1k]
            .sub(ideal.correction()[k1k])
            .norm();
        assert!(
            d > 1e-6,
            "free-field radiation must change the 1 kHz division"
        );
        // In-ear differs from blocked: the remaining canal is shorter.
        let in_ear = StandToEar::new(
            StandToEarCfg {
                mode: CaptureMode::InEar,
                probe_depth_mm: 6.0,
                ..active_blocked()
            },
            FS,
            N_FFT,
        )
        .unwrap();
        let d = in_ear.correction()[k1k]
            .sub(blocked.correction()[k1k])
            .norm();
        assert!(d > 1e-3, "a 6 mm probe must change the canal correction");
    }

    #[test]
    fn off_is_a_bit_exact_no_op() {
        let off = StandToEar::new(StandToEarCfg::default(), FS, N_FFT).unwrap();
        assert!(
            off.correction()
                .iter()
                .all(|c| c.sub(Complex::ONE).norm() == 0.0)
        );
        let mut set = blank_set(1, 2, 64, FS);
        set.ir[0] = 1.0;
        let before = set.clone();
        let mut after = set.clone();
        off.convert_set(&mut after).unwrap();
        assert_eq!(after.ir, before.ir, "off must not touch the samples");
    }

    #[test]
    fn convert_set_applies_the_correction_to_both_receivers_and_keeps_itd() {
        let conv = StandToEar::new(active_blocked(), FS, 64).unwrap();
        let mut set = blank_set(1, 2, 33, FS);
        // Left: impulse at 8; right: impulse at 12 (4-sample ITD).
        for (r, at) in [(0usize, 8usize), (1, 12)] {
            set.ir[(r * set.n) + at] = 1.0;
        }
        let mut after = set.clone();
        conv.convert_set(&mut after).unwrap();
        // Same filter on both receivers: the ITD (peak lag) is unchanged.
        let peak = |ir: &[f64]| -> usize {
            ir.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        let l = &after.ir[0..after.n];
        let r = &after.ir[after.n..2 * after.n];
        assert_eq!(
            peak(r) as isize - peak(l) as isize,
            4,
            "a common correction must preserve the interaural lag"
        );
        // And the response is not the identity.
        assert_ne!(after.ir, set.ir, "the conversion must change the set");
    }

    #[test]
    fn correction_does_not_wrap_the_tail_onto_the_onset() {
        // A delayed impulse is the cleanest onset probe. With a power-of-two
        // HRIR length the unpadded bin multiply is a circular convolution mod
        // n, so the correction's response at lags n-at..n-1 lands exactly on
        // the samples before the impulse (measured: onset index 2 instead of
        // 41 for n = 64, at = 40). The conversion must instead reproduce the
        // linear convolution, computed here on a grid large enough that its
        // own fold is negligible.
        let n = 64usize;
        let at = 40usize;
        let oracle_n = 65_536usize;
        let conv_oracle = StandToEar::new(active_blocked(), FS, oracle_n).unwrap();
        let mut x = vec![0.0_f64; oracle_n];
        x[at] = 1.0;
        let mut bins = crate::fft::rfft(&x);
        conv_oracle.apply(&mut bins).unwrap();
        let oracle_full = crate::fft::irfft(&bins);
        let oracle = &oracle_full[..n];

        let mut set = blank_set(1, 1, n, FS);
        set.ir[at] = 1.0;
        let conv = StandToEar::new(active_blocked(), FS, n).unwrap();
        conv.convert_set(&mut set).unwrap();
        let got = &set.ir[..n];

        let peak = |ir: &[f64]| ir.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // Onset: first sample that reaches 10 % of the response peak. The
        // pinned canal model has a small non-causal pre-response, so an
        // exact-zero onset is not a property of the model; equality with the
        // linear convolution is.
        let onset = |ir: &[f64], peak: f64| ir.iter().position(|v| v.abs() >= 0.1 * peak).unwrap();
        let max_diff = got
            .iter()
            .zip(oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "onset oracle {} padded {}; max |padded - linear| {max_diff:e}",
            onset(oracle, peak(oracle)),
            onset(got, peak(oracle))
        );
        assert_eq!(
            onset(got, peak(oracle)),
            onset(oracle, peak(oracle)),
            "zero-padding must keep the onset where the linear convolution puts it"
        );
        assert!(
            max_diff < 1.5e-2,
            "padded conversion must match the linear convolution: {max_diff:e}"
        );
    }

    #[test]
    fn twin_rig_estimator_recovers_the_source_impedance() {
        // Two known loads (71 1 and 5 1 28 coupler-scale impedances) and a
        // synthetic source; p_i = Z_i / (Z_s + Z_i).
        let zs = Complex::new(3.0e6, -1.0e6);
        let z1 = Complex::new(2.0e6, -6.0e6);
        let z2 = Complex::new(8.0e6, -2.0e6);
        let p1 = z1.div(zs.add(z1));
        let p2 = z2.div(zs.add(z2));
        let got = estimate_source_impedance(p1, p2, z1, z2).unwrap();
        let err = got.sub(zs).norm() / zs.norm();
        println!("twin-rig Z_s error {err:e}");
        assert!(err < 1e-12, "twin-rig must recover Z_s: {err:e}");
        // No information: equal loads with equal pressures.
        assert!(estimate_source_impedance(p1, p1, z1, z1).is_err());
        // Equal pressures across different loads are meaningful: Z_s = 0.
        let open = estimate_source_impedance(p1, p1, z1, z2).unwrap();
        assert!(
            open.norm() < 1e-12,
            "equal pressures imply Z_s = 0, got {open:?}"
        );
        assert!(estimate_source_impedance(p1, p2, z1, z2).is_ok());
    }

    #[test]
    fn thevenin_recalc_matches_the_pressure_division() {
        let zs = Complex::new(4.0e6, -2.0e6);
        let ze = Complex::new(1.0e6, 3.0e6);
        let h_meas = Complex::new(0.5, -0.25);
        // Forward: measure with Z_source; reference is open circuit (Z_ref = 0).
        let h_ref = h_meas.mul(zs.add(ze).div(ze));
        let recovered = thevenin_recalc(h_meas, zs, ze, Complex::ZERO);
        assert!((recovered.sub(h_ref).norm() / h_ref.norm()) < 1e-12);
        // Ref = source is the identity.
        let same = thevenin_recalc(h_meas, zs, ze, zs);
        assert!((same.sub(h_meas).norm()) < 1e-15);
    }

    #[test]
    fn config_validation_names_the_bad_field() {
        let mut cfg = active_blocked();
        cfg.canal_mm = 10.0;
        assert!(cfg.validate().unwrap_err().contains("canal_mm"));
        cfg = active_blocked();
        cfg.mode = CaptureMode::InEar;
        cfg.probe_depth_mm = 20.0;
        assert!(cfg.validate().unwrap_err().contains("probe_depth_mm"));
        cfg = active_blocked();
        cfg.mode = CaptureMode::InEar;
        cfg.canal_mm = 20.0;
        cfg.probe_depth_mm = 10.0;
        assert!(cfg.validate().unwrap_err().contains("at least 15"));
        cfg = active_blocked();
        cfg.source = SourceModel::Measured(vec![]);
        assert!(cfg.validate().unwrap_err().contains("at least two"));
        cfg = active_blocked();
        cfg.source = SourceModel::Measured(vec![
            SourceZPoint {
                f_hz: 1_000.0,
                re_rayl: 1.0,
                im_rayl: 0.0,
            },
            SourceZPoint {
                f_hz: 500.0,
                re_rayl: 1.0,
                im_rayl: 0.0,
            },
        ]);
        assert!(cfg.validate().unwrap_err().contains("strictly increasing"));
        assert!(!StandToEarCfg::default().is_active());
    }

    #[test]
    fn mode_and_source_tokens_round_trip() {
        for m in CaptureMode::ALL {
            assert_eq!(CaptureMode::parse(m.as_str()), Some(m));
        }
        assert_eq!(
            CaptureMode::parse("blocked-canal"),
            Some(CaptureMode::BlockedCanal)
        );
        assert_eq!(CaptureMode::parse("insert"), Some(CaptureMode::InEar));
        assert_eq!(CaptureMode::parse("bogus"), None);
        for s in [
            SourceModel::Ideal,
            SourceModel::FreeField,
            SourceModel::Measured(vec![]),
        ] {
            assert_eq!(SourceModel::parse(s.as_str()), Some(s));
        }
        // The serde forms are the stable config spelling.
        let json = serde_json::to_string(&active_blocked()).unwrap();
        let back: StandToEarCfg = serde_json::from_str(&json).unwrap();
        assert_eq!(back, active_blocked());
    }
}
