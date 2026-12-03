//! Klippel (2006) & King–Agerkvist (JAES 2018) electro-mechanical-thermal
//! nonlinear transducer assessment monitor.
//!
//! Runs a non-invasive parallel stereo electro-mechanical-thermal ODE model on
//! the post-limiter output stream to quantify physical driver stress without
//! coloring the delivered audio:
//!
//! - **Semi-implicit electrical ODE** with displacement-dependent voice-coil
//!   inductance `L_e(x) = L_e0 * (1 + l_1 * x / X_max)`, reluctance force
//!   `F_rel = 0.5 * (dL_e/dx) * i^2`, and thermal resistance drift
//!   `R_e(T) = R_e0 * (1 + alpha_Cu * dT)` (`alpha_Cu = 0.00393 / K`).
//! - **Nonlinear motor force factor** `Bl(x) = Bl_0 * (1 - bl_2 * (x / X_max)^2)`.
//! - **Nonlinear suspension stiffness + 5-pole viscoelastic creep**
//!   (Ritter–Klippel / King–Agerkvist 5-pole log-spaced exponential integrator
//!   spanning 1–100 Hz) integrated with 4x sub-stepped symplectic Euler.
//! - **Voice-coil thermal ODE** `C_th * d(dT)/dt = i^2 * R_e(T) - dT / R_th`.
//! - **Parallel linear Thiele–Small reference oscillator** sharing the exact
//!   linear parameters and 5-pole linear creep so orthogonal nonlinear velocity
//!   distortion (`est_thd_pct`) is measured directly on arbitrary music program.

use serde::{Deserialize, Serialize};

/// Pure predicate for this file's test-only sabotage legs: only the exact
/// strings `1` and `true` enable a leg. `0`, empty, padded, or any other value
/// is disabled, so a gate or profiling matrix that exports every flag as `0`
/// cannot perturb a green run.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// Define one `ABRAS_SABOTAGE_*` leg: a cached test-only predicate plus a
/// `false` production stub. The shipped library never reads the environment —
/// a stray `ABRAS_SABOTAGE_TRANSDUCER_*` variable must not change a rendered
/// assessment — and the per-sample production calls compile the branch away.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
            })
        }

        $(#[$doc])*
        #[cfg(not(test))]
        #[inline]
        fn $name() -> bool {
            false
        }
    };
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSDUCER_IGNORE_OHM=1`: keep the built-in profile's
    /// voice-coil resistance when a user calibration asks for another. Reds
    /// `a_custom_high_impedance_case_changes_predicted_drive_and_excursion`.
    transducer_ignore_ohm_sabotage,
    "ABRAS_SABOTAGE_TRANSDUCER_IGNORE_OHM"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSDUCER_SKIP_VALIDATION=1`: accept every
    /// [`TransducerCalibration`], restoring the pre-audit behaviour. Reds
    /// `calibration_rejects_each_non_physical_field`.
    transducer_skip_validation_sabotage,
    "ABRAS_SABOTAGE_TRANSDUCER_SKIP_VALIDATION"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSDUCER_FORCE_CALIBRATION=1`: apply a disabled
    /// calibration anyway (the "magic numeric default" the opt-in flag exists
    /// to prevent). Reds
    /// `the_default_calibration_is_bit_identical_to_the_legacy_monitor`.
    transducer_force_calibration_sabotage,
    "ABRAS_SABOTAGE_TRANSDUCER_FORCE_CALIBRATION"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSDUCER_LINEAR_BL=1`: ignore the `Bl(x)` droop and
    /// keep the motor force factor constant. Reds
    /// `klippel_transducer_scales_excursion_bl_compression_and_distortion_physically`.
    transducer_linear_bl_sabotage,
    "ABRAS_SABOTAGE_TRANSDUCER_LINEAR_BL"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSDUCER_SENSITIVITY_UNITS=1`: convert dB SPL per mW
    /// to dB SPL per V with a `20 log10` slope instead of `10 log10`. Reds
    /// `a_custom_calibration_converts_sensitivity_to_drive_volts` and
    /// `the_default_calibration_numbers_are_a_real_driver_not_the_profile_scale`.
    transducer_sensitivity_units_sabotage,
    "ABRAS_SABOTAGE_TRANSDUCER_SENSITIVITY_UNITS"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_TRANSDUCER_HEADROOM_NULL=1`: write a non-finite
    /// excursion headroom as a bare `null` (the pre-fix serializer) instead of
    /// the `"unbounded"` tag. Reds `excursion_headroom_round_trips_including_unbounded`.
    transducer_headroom_null_sabotage,
    "ABRAS_SABOTAGE_TRANSDUCER_HEADROOM_NULL"
);

/// Why a [`TransducerCalibration`] cannot be applied to a profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransducerCalibrationError {
    /// `re0_ohm` must be finite and strictly positive.
    Resistance,
    /// `sensitivity_db_mw` must be finite.
    Sensitivity,
    /// `drive_spl_db` must be finite.
    DriveSpl,
}

impl std::fmt::Display for TransducerCalibrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Resistance => write!(f, "re0_ohm must be finite and > 0"),
            Self::Sensitivity => write!(f, "sensitivity_db_mw must be finite"),
            Self::DriveSpl => write!(f, "drive_spl_db must be finite"),
        }
    }
}

impl std::error::Error for TransducerCalibrationError {}

/// Selectable reference transducer profiles for post-limiter physical stress assessment.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum TransducerProfile {
    /// Assessment disabled (zero CPU overhead, `Report::transducer == None`).
    #[default]
    None,
    /// 32-ohm dynamic over-ear headphone driver (0.80 mm Xmax, 1.1 V peak FS).
    HeadphoneDynamic32,
    /// 32-ohm planar-magnetic over-ear headphone driver (0.55 mm Xmax, low Bl/Kms nonlinearity).
    HeadphonePlanar,
    /// 5-inch active studio monitor woofer (6.4 ohm, 4.0 mm Xmax, 11.0 V peak FS).
    StudioMonitor5In,
}

impl TransducerProfile {
    pub const ALL: [TransducerProfile; 4] = [
        TransducerProfile::None,
        TransducerProfile::HeadphoneDynamic32,
        TransducerProfile::HeadphonePlanar,
        TransducerProfile::StudioMonitor5In,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            TransducerProfile::None => "none",
            TransducerProfile::HeadphoneDynamic32 => "headphone-dynamic",
            TransducerProfile::HeadphonePlanar => "headphone-planar",
            TransducerProfile::StudioMonitor5In => "studio-monitor",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(TransducerProfile::None),
            "headphone-dynamic" | "dynamic" | "hp-dynamic" => {
                Some(TransducerProfile::HeadphoneDynamic32)
            }
            "headphone-planar" | "planar" | "hp-planar" => Some(TransducerProfile::HeadphonePlanar),
            "studio-monitor" | "monitor" | "woofer" | "5in" => {
                Some(TransducerProfile::StudioMonitor5In)
            }
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            TransducerProfile::None => "off",
            TransducerProfile::HeadphoneDynamic32 => "headphone dynamic (32 ohm)",
            TransducerProfile::HeadphonePlanar => "headphone planar (32 ohm)",
            TransducerProfile::StudioMonitor5In => "studio monitor (5\" woofer)",
        }
    }

    pub fn params(self) -> Option<TransducerParams> {
        match self {
            TransducerProfile::None => None,
            TransducerProfile::HeadphoneDynamic32 => Some(TransducerParams {
                re0_ohm: 32.0,
                le0_h: 0.28e-3,
                bl0_tm: 1.8,
                mms_kg: 0.25e-3,
                kms0_nm: 45.0,
                rms_nsm: 0.085,
                xmax_m: 0.80e-3,
                v_peak_fs: 1.1,
                r_th_kw: 35.0,
                c_th_jk: 0.45,
                bl2: 0.25,
                k2: 0.35,
                k4: 0.15,
                l1: -0.15,
                creep_frac: 0.12,
            }),
            TransducerProfile::HeadphonePlanar => Some(TransducerParams {
                re0_ohm: 32.0,
                le0_h: 0.02e-3,
                bl0_tm: 2.2,
                mms_kg: 0.35e-3,
                kms0_nm: 55.0,
                rms_nsm: 0.120,
                xmax_m: 0.55e-3,
                v_peak_fs: 0.85,
                r_th_kw: 18.0,
                c_th_jk: 1.20,
                bl2: 0.04,
                k2: 0.10,
                k4: 0.04,
                l1: -0.02,
                creep_frac: 0.06,
            }),
            TransducerProfile::StudioMonitor5In => Some(TransducerParams {
                re0_ohm: 6.4,
                le0_h: 0.48e-3,
                bl0_tm: 5.8,
                mms_kg: 9.50e-3,
                kms0_nm: 1500.0,
                rms_nsm: 0.72,
                xmax_m: 4.00e-3,
                v_peak_fs: 11.0,
                r_th_kw: 4.5,
                c_th_jk: 14.0,
                bl2: 0.32,
                k2: 0.45,
                k4: 0.20,
                l1: -0.20,
                creep_frac: 0.14,
            }),
        }
    }
}

/// User calibration of a real driver for the excursion monitor.
///
/// The built-in profiles carry fixed Thiele–Small parameters for a reference
/// driver. A real headphone differs first of all in its voice-coil resistance
/// and its sensitivity, so those three numbers are enough to scale the
/// assessment to the hardware on the operator's head:
///
/// * `re0_ohm` replaces the profile's DC resistance — the electrical ODE, the
///   thermal `i²R` power and the current drawn for a given drive voltage all
///   follow it.
/// * `sensitivity_db_mw` is the usual headphone spec, **dB SPL per mW** into
///   `re0_ohm`. [`Self::sensitivity_db_v`] converts it explicitly to dB SPL per
///   V rms, which is the unit the model's drive voltage lives in.
/// * `drive_spl_db` is the listening level the assessment is scaled to: the SPL
///   a full-scale (0 dBFS) sine is taken to produce. [`Self::drive_peak_v`]
///   turns that into the profile's `v_peak_fs`.
///
/// The calibration is opt-in through [`Self::enabled`], and that flag is what
/// keeps the built-in profiles bit-identical: the numeric defaults describe a
/// real 32 Ω / 97 dB SPL per mW driver at 94 dB SPL, whose peak drive is
/// 0.179 V — not the reference profile's 1.1 V. The built-in profiles carry
/// three different full-scale voltages (1.1 V, 0.85 V, 11.0 V), so no single
/// numeric default could reproduce them all; applying anything unconditionally
/// would silently rescale every assessment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransducerCalibration {
    /// Apply the values below. `false` (the default) keeps the selected
    /// profile's own electrical parameters untouched.
    #[serde(default)]
    pub enabled: bool,
    /// Voice-coil DC resistance, ohm.
    pub re0_ohm: f64,
    /// Sensitivity, dB SPL per mW into `re0_ohm`.
    pub sensitivity_db_mw: f64,
    /// SPL a full-scale sine is taken to produce, dB.
    pub drive_spl_db: f64,
}

impl Default for TransducerCalibration {
    fn default() -> Self {
        Self {
            enabled: false,
            re0_ohm: 32.0,
            sensitivity_db_mw: 97.0,
            drive_spl_db: 94.0,
        }
    }
}

impl TransducerCalibration {
    /// Reject a calibration that cannot produce a physical drive voltage.
    /// Checked even while [`Self::enabled`] is false: the GUI edits the numbers
    /// before the operator opts in, and a zero resistance or a NaN sensitivity
    /// must fail here rather than turn the excursion ODE into NaN at render
    /// time. Sabotage `ABRAS_SABOTAGE_TRANSDUCER_SKIP_VALIDATION=1` accepts
    /// everything and reds the per-field validation test.
    pub fn validate(&self) -> Result<(), TransducerCalibrationError> {
        if transducer_skip_validation_sabotage() {
            return Ok(());
        }
        if !self.re0_ohm.is_finite() || self.re0_ohm <= 0.0 {
            return Err(TransducerCalibrationError::Resistance);
        }
        if !self.sensitivity_db_mw.is_finite() {
            return Err(TransducerCalibrationError::Sensitivity);
        }
        if !self.drive_spl_db.is_finite() {
            return Err(TransducerCalibrationError::DriveSpl);
        }
        Ok(())
    }

    /// Sensitivity in dB SPL per V rms. One mW into `re0_ohm` is
    /// `sqrt(re0_ohm / 1000)` V rms, so `dB/V = dB/mW + 10·log10(1000 / R)`.
    pub fn sensitivity_db_v(&self) -> f64 {
        let slope = if transducer_sensitivity_units_sabotage() {
            // Wrong: dB per mW -> dB per V needs 10·log10(1000/R), not 20·.
            20.0
        } else {
            10.0
        };
        self.sensitivity_db_mw + slope * (1000.0 / self.re0_ohm.max(1e-9)).log10()
    }

    /// Peak drive voltage at 0 dBFS. A full-scale sine has `sqrt(2)` times the
    /// rms voltage that produces `drive_spl_db`:
    /// `V_rms = 10^((SPL − sensitivity_dB/V) / 20)`, `V_peak = √2 · V_rms`.
    pub fn drive_peak_v(&self) -> f64 {
        let v_rms = 10f64.powf((self.drive_spl_db - self.sensitivity_db_v()) / 20.0);
        std::f64::consts::SQRT_2 * v_rms
    }
}

/// Physical Thiele–Small, Klippel nonlinear, and thermal parameters for one driver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransducerParams {
    pub re0_ohm: f64,
    pub le0_h: f64,
    pub bl0_tm: f64,
    pub mms_kg: f64,
    pub kms0_nm: f64,
    pub rms_nsm: f64,
    pub xmax_m: f64,
    /// Peak amplifier drive voltage corresponding to 0 dBFS (`1.0`).
    pub v_peak_fs: f64,
    pub r_th_kw: f64,
    pub c_th_jk: f64,
    /// Quadratic `Bl(x)` droop coefficient at `|x| = X_max`.
    pub bl2: f64,
    /// Quadratic stiffness hardening coefficient at `|x| = X_max`.
    pub k2: f64,
    /// Quartic stiffness hardening coefficient at `|x| = X_max`.
    pub k4: f64,
    /// Linear inductance slope `l_1` at `x = X_max`.
    pub l1: f64,
    /// Total fractional viscoelastic creep stiffness ratio across 5 log-spaced poles.
    pub creep_frac: f64,
}

impl TransducerParams {
    /// Apply the operator's electrical calibration: `re0_ohm` and the
    /// sensitivity-derived `v_peak_fs` are replaced, while the profile's
    /// mechanical, magnetic and thermal parameters stay the reference driver's.
    ///
    /// A disabled calibration is a no-op, so the built-in profiles never
    /// change until the operator opts in. Sabotage
    /// `ABRAS_SABOTAGE_TRANSDUCER_IGNORE_OHM=1` keeps the profile's resistance
    /// instead, which makes a high-impedance calibration behave like the
    /// reference driver and reds the calibration test.
    pub fn calibrated(
        self,
        calibration: &TransducerCalibration,
    ) -> Result<Self, TransducerCalibrationError> {
        if !calibration.enabled && !transducer_force_calibration_sabotage() {
            return Ok(self);
        }
        calibration.validate()?;
        let re0_ohm = if transducer_ignore_ohm_sabotage() {
            self.re0_ohm
        } else {
            calibration.re0_ohm
        };
        let effective = TransducerCalibration {
            re0_ohm,
            ..*calibration
        };
        Ok(Self {
            re0_ohm,
            v_peak_fs: effective.drive_peak_v(),
            ..self
        })
    }
}

/// Summary report emitted in [`crate::pipeline::Report::transducer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransducerAssessment {
    pub profile: String,
    pub peak_excursion_mm: f64,
    pub peak_excursion_pct_xmax: f64,
    pub thermal_rise_c: f64,
    pub peak_power_w: f64,
    pub min_bl_ratio: f64,
    pub est_thd_pct: f64,
    /// Excursion headroom in dB; `+∞` when the programme never moved the
    /// diaphragm (`max_x <= 1e-12`). Serialized as the string `"unbounded"`
    /// because JSON has no infinity literal: `serde_json` writes a bare
    /// non-finite `f64` as `null`, which cannot be read back into `f64`.
    #[serde(with = "headroom_serde")]
    pub excursion_headroom_db: f64,
}

/// Finite headroom stays a JSON number; unbounded headroom round-trips as the
/// string `"unbounded"`. A legacy `null` (written by the pre-fix serializer) is
/// accepted as unbounded too, so old reports still load.
mod headroom_serde {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_finite() || super::transducer_headroom_null_sabotage() {
            // Under the sabotage leg a non-finite value reaches serde_json as a
            // bare `null`, which the pre-fix serializer wrote and which cannot
            // be read back into `f64`.
            serializer.serialize_f64(*value)
        } else {
            serializer.serialize_str("unbounded")
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Number(f64),
            Tag(String),
            LegacyNull(()),
        }
        match Repr::deserialize(deserializer)? {
            Repr::Number(v) => Ok(v),
            Repr::Tag(tag) if tag == "unbounded" => Ok(f64::INFINITY),
            Repr::Tag(tag) => Err(serde::de::Error::custom(format!(
                "unknown excursion headroom tag {tag:?}"
            ))),
            Repr::LegacyNull(()) => Ok(f64::INFINITY),
        }
    }
}

impl TransducerAssessment {
    pub fn detail_line(&self) -> String {
        format!(
            "transducer ({}): peak excursion {:.3} mm ({:.1}% Xmax, headroom {:+.1} dB), \
             min Bl/Bl0 {:.3}, thermal +{:.2} C, peak {:.3} W, est nonlinear distortion {:.2}%",
            self.profile,
            self.peak_excursion_mm,
            self.peak_excursion_pct_xmax,
            self.excursion_headroom_db,
            self.min_bl_ratio,
            self.thermal_rise_c,
            self.peak_power_w,
            self.est_thd_pct,
        )
    }
}

/// 5-pole log-spaced creep frequencies (Hz) spanning 1 Hz .. 100 Hz (King–Agerkvist 2018).
const CREEP_POLES_HZ: [f64; 5] = [1.0, 3.162_277_66, 10.0, 31.622_776_6, 100.0];
/// Copper voice-coil temperature coefficient of resistance (`1 / K`).
const ALPHA_CU: f64 = 0.00393;
/// Mechanical/electrical sub-steps per audio sample for symplectic ODE accuracy.
const SUBSTEPS: usize = 4;

#[derive(Clone, Debug)]
struct ChannelState {
    x: f64,
    v: f64,
    i: f64,
    dt_temp: f64,
    z_creep: [f64; 5],
    // Parallel linear reference state for orthogonal nonlinear distortion estimation.
    x_lin: f64,
    v_lin: f64,
    i_lin: f64,
    z_lin: [f64; 5],
    // Running metrics.
    max_abs_x: f64,
    max_dt_temp: f64,
    max_power_w: f64,
    min_bl_ratio: f64,
    sum_v2: f64,
    sum_vl2: f64,
    sum_v_vl: f64,
}

impl Default for ChannelState {
    fn default() -> Self {
        Self {
            x: 0.0,
            v: 0.0,
            i: 0.0,
            dt_temp: 0.0,
            z_creep: [0.0; 5],
            x_lin: 0.0,
            v_lin: 0.0,
            i_lin: 0.0,
            z_lin: [0.0; 5],
            max_abs_x: 0.0,
            max_dt_temp: 0.0,
            max_power_w: 0.0,
            min_bl_ratio: 1.0,
            sum_v2: 0.0,
            sum_vl2: 0.0,
            sum_v_vl: 0.0,
        }
    }
}

/// Non-invasive stereo electro-mechanical-thermal transducer assessment monitor.
#[derive(Clone, Debug)]
pub struct TransducerMonitor {
    profile: TransducerProfile,
    p: TransducerParams,
    dt: f64,
    inv_dt: f64,
    inv_mms: f64,
    inv_xmax: f64,
    dldx: f64,
    alpha_creep_k: f64,
    creep_exp: [f64; 5],
    creep_one_minus: [f64; 5],
    lin_elec_denom: f64,
    ch: [ChannelState; 2],
}

impl TransducerMonitor {
    /// Construct a monitor for `profile` at `sample_rate`. Returns `None` for
    /// [`TransducerProfile::None`].
    pub fn new(profile: TransducerProfile, sample_rate: u32) -> Option<Self> {
        let p = profile.params()?;
        Some(Self::from_params(profile, p, sample_rate))
    }

    /// Construct the monitor with the operator's [`TransducerCalibration`]
    /// applied to `profile`: their voice-coil resistance and
    /// sensitivity-derived drive voltage feed the same excursion and thermal
    /// ODE. Returns `Ok(None)` for [`TransducerProfile::None`] and the typed
    /// calibration error for values that cannot drive the model.
    pub fn new_calibrated(
        profile: TransducerProfile,
        calibration: &TransducerCalibration,
        sample_rate: u32,
    ) -> Result<Option<Self>, TransducerCalibrationError> {
        let Some(p) = profile.params() else {
            return Ok(None);
        };
        let p = p.calibrated(calibration)?;
        Ok(Some(Self::from_params(profile, p, sample_rate)))
    }

    fn from_params(profile: TransducerProfile, p: TransducerParams, sample_rate: u32) -> Self {
        let sr = f64::from(sample_rate.max(1));
        let dt = 1.0 / (sr * (SUBSTEPS as f64));
        let inv_dt = 1.0 / dt;
        let mut creep_exp = [0.0f64; 5];
        let mut creep_one_minus = [0.0f64; 5];
        for (k, &f_hz) in CREEP_POLES_HZ.iter().enumerate() {
            let e = (-2.0 * std::f64::consts::PI * f_hz * dt).exp();
            creep_exp[k] = e;
            creep_one_minus[k] = 1.0 - e;
        }
        Self {
            profile,
            p,
            dt,
            inv_dt,
            inv_mms: 1.0 / p.mms_kg,
            inv_xmax: 1.0 / p.xmax_m,
            dldx: p.le0_h * p.l1 / p.xmax_m,
            alpha_creep_k: (p.creep_frac / 5.0) * p.kms0_nm,
            creep_exp,
            creep_one_minus,
            lin_elec_denom: p.le0_h * inv_dt + p.re0_ohm,
            ch: [ChannelState::default(), ChannelState::default()],
        }
    }

    #[inline]
    fn step_channel(&mut self, idx: usize, sample: f64) {
        let p = self.p;
        let dt = self.dt;
        let inv_dt = self.inv_dt;
        let inv_mms = self.inv_mms;
        let inv_xmax = self.inv_xmax;
        let dldx = self.dldx;
        let alpha_ck = self.alpha_creep_k;
        let c_exp = self.creep_exp;
        let c_om = self.creep_one_minus;
        let lin_denom = self.lin_elec_denom;
        let linear_bl = transducer_linear_bl_sabotage();
        let u = p.v_peak_fs * sample;
        let st = &mut self.ch[idx];

        for _ in 0..SUBSTEPS {
            // 1. Nonlinear driver state
            let xn = st.x * inv_xmax;
            let xn2 = xn * xn;
            let bl_ratio = if linear_bl {
                // Wrong: keep the motor force factor constant instead of Bl(x).
                1.0
            } else {
                (1.0 - p.bl2 * xn2).clamp(0.15, 1.0)
            };
            let bl = p.bl0_tm * bl_ratio;
            let le = (p.le0_h * (1.0 + p.l1 * xn)).max(0.2 * p.le0_h);
            let re = p.re0_ohm * (1.0 + ALPHA_CU * st.dt_temp);

            // Unconditionally stable semi-implicit electrical update (explicit ops, zero FMA).
            // A non-finite state must not poison the denominator: fall back to
            // the DC-resistance floor, which is the same floor `.max` applies.
            let denom_raw = le * inv_dt + re + dldx * st.v;
            let denom = if denom_raw.is_finite() {
                denom_raw.max(0.1 * re)
            } else {
                0.1 * re
            };
            let num = (le * st.i) * inv_dt + u - bl * st.v;
            let cur = num / denom;

            // Nonlinear stiffness + 5-pole exponential-integrator viscoelastic creep
            let k_nl = p.kms0_nm * (1.0 + p.k2 * xn2 + p.k4 * xn2 * xn2);
            let mut f_creep = 0.0;
            for k in 0..5 {
                let zk = c_exp[k] * st.z_creep[k] + c_om[k] * st.x;
                st.z_creep[k] = zk;
                f_creep += alpha_ck * (st.x - zk);
            }
            let f_spring = k_nl * st.x + f_creep;
            let f_reluct = 0.5 * dldx * cur * cur;
            let acc = (bl * cur + f_reluct - p.rms_nsm * st.v - f_spring) * inv_mms;

            // Symplectic Euler mechanical update
            let v_next = st.v + acc * dt;
            let x_next = st.x + v_next * dt;

            // Voice-coil thermal ODE
            let p_elec = cur * cur * re;
            let dt_next = (st.dt_temp + (p_elec - st.dt_temp / p.r_th_kw) * (dt / p.c_th_jk))
                .clamp(0.0, 250.0);

            st.i = cur;
            st.v = v_next;
            st.x = x_next;
            st.dt_temp = dt_next;

            // 2. Parallel linear reference state (identical linear TS + 5-pole creep)
            let cur_l = ((p.le0_h * st.i_lin) * inv_dt + u - p.bl0_tm * st.v_lin) / lin_denom;
            let mut f_creep_l = 0.0;
            for k in 0..5 {
                let zkl = c_exp[k] * st.z_lin[k] + c_om[k] * st.x_lin;
                st.z_lin[k] = zkl;
                f_creep_l += alpha_ck * (st.x_lin - zkl);
            }
            let acc_l =
                (p.bl0_tm * cur_l - p.rms_nsm * st.v_lin - p.kms0_nm * st.x_lin - f_creep_l)
                    * inv_mms;
            let vl_next = st.v_lin + acc_l * dt;
            let xl_next = st.x_lin + vl_next * dt;
            st.i_lin = cur_l;
            st.v_lin = vl_next;
            st.x_lin = xl_next;

            // 3. Peak & distortion accumulators
            let ax = x_next.abs();
            if ax > st.max_abs_x {
                st.max_abs_x = ax;
            }
            if dt_next > st.max_dt_temp {
                st.max_dt_temp = dt_next;
            }
            if p_elec > st.max_power_w {
                st.max_power_w = p_elec;
            }
            if bl_ratio < st.min_bl_ratio {
                st.min_bl_ratio = bl_ratio;
            }
            st.sum_v2 += v_next * v_next;
            st.sum_vl2 += vl_next * vl_next;
            st.sum_v_vl += v_next * vl_next;
        }
    }

    /// Feed one post-limiter stereo block into the assessment monitor.
    pub fn push(&mut self, left: &[f64], right: &[f64]) {
        for (&l, &r) in left.iter().zip(right.iter()) {
            self.step_channel(0, l);
            self.step_channel(1, r);
        }
    }

    /// Summarize worst-case excursion, thermal rise, Bl compression, and distortion
    /// across both stereo channels.
    pub fn summarize(&self) -> TransducerAssessment {
        let max_x = self.ch[0].max_abs_x.max(self.ch[1].max_abs_x);
        let pct_xmax = 100.0 * max_x * self.inv_xmax;
        let thermal_rise_c = self.ch[0].max_dt_temp.max(self.ch[1].max_dt_temp);
        let peak_power_w = self.ch[0].max_power_w.max(self.ch[1].max_power_w);
        let min_bl_ratio = self.ch[0].min_bl_ratio.min(self.ch[1].min_bl_ratio);

        let mut worst_thd = 0.0f64;
        for st in &self.ch {
            if st.sum_v2 > 1e-24 && st.sum_vl2 > 1e-24 {
                let proj = (st.sum_v_vl * st.sum_v_vl) / st.sum_vl2;
                let orth = (st.sum_v2 - proj).max(0.0);
                let pct = 100.0 * (orth / st.sum_v2).sqrt();
                if pct > worst_thd {
                    worst_thd = pct;
                }
            }
        }
        let excursion_headroom_db = if max_x > 1e-12 {
            20.0 * (self.p.xmax_m / max_x).log10()
        } else {
            f64::INFINITY
        };

        TransducerAssessment {
            profile: self.profile.as_str().to_string(),
            peak_excursion_mm: max_x * 1000.0,
            peak_excursion_pct_xmax: pct_xmax,
            thermal_rise_c,
            peak_power_w,
            min_bl_ratio,
            est_thd_pct: worst_thd,
            excursion_headroom_db,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Red/green matrix (each leg run alone in a fresh process, explicit
    // `=1`; the matrix is recorded under
    // `target/agent-logs/release/a7-transducer-red-matrix.log`):
    //
    // | test | red under |
    // | --- | --- |
    // | `klippel_transducer_scales_excursion_bl_compression_and_distortion_physically` | `ABRAS_SABOTAGE_TRANSDUCER_LINEAR_BL` |
    // | `a_custom_calibration_converts_sensitivity_to_drive_volts` | `ABRAS_SABOTAGE_TRANSDUCER_SENSITIVITY_UNITS` |
    // | `the_default_calibration_numbers_are_a_real_driver_not_the_profile_scale` | `ABRAS_SABOTAGE_TRANSDUCER_SENSITIVITY_UNITS` |
    // | `a_custom_high_impedance_case_changes_predicted_drive_and_excursion` | `ABRAS_SABOTAGE_TRANSDUCER_IGNORE_OHM` |
    // | `the_default_calibration_is_bit_identical_to_the_legacy_monitor` | `ABRAS_SABOTAGE_TRANSDUCER_FORCE_CALIBRATION` |
    // | `calibration_rejects_each_non_physical_field` | `ABRAS_SABOTAGE_TRANSDUCER_SKIP_VALIDATION` |
    // | `excursion_headroom_round_trips_including_unbounded` | `ABRAS_SABOTAGE_TRANSDUCER_HEADROOM_NULL` |
    //
    // `klippel_transducer_profile_parsing_round_trips` is a four-row
    // `as_str`/`parse` identity table with no numeric invariant to perturb.

    /// Sabotage legs accept only an explicit affirmative (`1` or `true`).
    #[test]
    fn transducer_sabotage_requires_an_explicit_affirmative() {
        assert!(sabotage_flag_enabled(Some("1")));
        assert!(sabotage_flag_enabled(Some("true")));
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_flag_enabled(off), "{off:?} must not enable a leg");
        }
    }

    #[test]
    fn klippel_transducer_scales_excursion_bl_compression_and_distortion_physically() {
        let sr = 48_000u32;
        let n = 24_000usize; // 0.5 s at 64 Hz (exact 32 cycles)
        let sine = |amp: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    amp * (2.0 * std::f64::consts::PI * 64.0 * (i as f64) / f64::from(sr)).sin()
                })
                .collect()
        };

        let quiet = sine(0.10);
        let loud = sine(1.00);

        let mut m_q = TransducerMonitor::new(TransducerProfile::HeadphoneDynamic32, sr).unwrap();
        m_q.push(&quiet, &quiet);
        let a_q = m_q.summarize();

        let mut m_l = TransducerMonitor::new(TransducerProfile::HeadphoneDynamic32, sr).unwrap();
        m_l.push(&loud, &loud);
        let a_l = m_l.summarize();

        // Low drive stays linear: high Bl/Bl0, low distortion, positive headroom.
        assert!(
            a_q.min_bl_ratio > 0.99,
            "expected near-unity Bl/Bl0 at -20 dBFS, got {}",
            a_q.min_bl_ratio
        );
        assert!(
            a_q.est_thd_pct < 0.5,
            "expected low distortion at -20 dBFS, got {}%",
            a_q.est_thd_pct
        );
        assert!(a_q.excursion_headroom_db > 15.0);

        // Full-scale 64 Hz resonance drive compresses Bl(x), heats voice coil, raises distortion.
        assert!(
            a_l.peak_excursion_mm > a_q.peak_excursion_mm * 5.0,
            "full-scale excursion did not scale: {} vs {}",
            a_l.peak_excursion_mm,
            a_q.peak_excursion_mm
        );
        assert!(
            a_l.min_bl_ratio < 0.85,
            "expected substantial Bl(x) compression near Xmax, got {}",
            a_l.min_bl_ratio
        );
        assert!(
            a_l.est_thd_pct > a_q.est_thd_pct * 10.0,
            "expected nonlinear distortion jump near Xmax: loud={}%, quiet={}%",
            a_l.est_thd_pct,
            a_q.est_thd_pct
        );
        assert!(a_l.thermal_rise_c > 0.0 && a_l.peak_power_w > 0.0);

        // Planar headphone must show strictly lower distortion than dynamic at full scale.
        let mut m_p = TransducerMonitor::new(TransducerProfile::HeadphonePlanar, sr).unwrap();
        m_p.push(&loud, &loud);
        let a_p = m_p.summarize();
        assert!(
            a_p.est_thd_pct < a_l.est_thd_pct,
            "planar distortion ({:.2}%) should be lower than dynamic ({:.2}%)",
            a_p.est_thd_pct,
            a_l.est_thd_pct
        );

        // Studio monitor at full scale dissipates multi-watt electrical power and heats up.
        let mut m_s = TransducerMonitor::new(TransducerProfile::StudioMonitor5In, sr).unwrap();
        m_s.push(&loud, &loud);
        let a_s = m_s.summarize();
        assert!(
            a_s.peak_power_w > 2.0 && a_s.peak_excursion_mm > 2.0,
            "unexpected studio monitor physics: {a_s:?}"
        );
    }

    #[test]
    fn klippel_transducer_profile_parsing_round_trips() {
        for p in TransducerProfile::ALL {
            assert_eq!(TransducerProfile::parse(p.as_str()), Some(p));
        }
        assert!(TransducerMonitor::new(TransducerProfile::None, 48_000).is_none());
    }

    /// The calibration's units are explicit: dB SPL per mW converts to dB SPL
    /// per V through the coil resistance, and 0 dBFS becomes a peak voltage.
    /// Hand-checked with python3 (log under `target/agent-logs/room-bass/`):
    /// 300 Ω, 97 dB/mW, 94 dB SPL → 102.22878745280337 dB/V and
    /// 0.5483724465875026 V peak.
    #[test]
    fn a_custom_calibration_converts_sensitivity_to_drive_volts() {
        let cal = TransducerCalibration {
            enabled: true,
            re0_ohm: 300.0,
            sensitivity_db_mw: 97.0,
            drive_spl_db: 94.0,
        };
        assert!((cal.sensitivity_db_v() - 102.228_787_452_803_37).abs() < 1e-9);
        assert!((cal.drive_peak_v() - 0.548_372_446_587_502_6).abs() < 1e-12);

        let p = TransducerProfile::HeadphoneDynamic32.params().unwrap();
        let custom = p.calibrated(&cal).expect("valid calibration");
        assert_eq!(custom.re0_ohm, 300.0);
        assert!((custom.v_peak_fs - 0.548_372_446_587_502_6).abs() < 1e-12);
        // Everything mechanical, magnetic and thermal stays the reference driver's.
        assert_eq!(custom.bl0_tm, p.bl0_tm);
        assert_eq!(custom.xmax_m, p.xmax_m);
        assert_eq!(custom.kms0_nm, p.kms0_nm);
        // And the built-in profile itself is untouched.
        assert_eq!(p.re0_ohm, 32.0);
        assert_eq!(p.v_peak_fs, 1.1);
    }

    /// A 300-ohm calibration draws far less current than the 32-ohm reference,
    /// so the same programme moves the diaphragm far less at the calibrated
    /// listening level. The expected ratio at 64 Hz is the linearized DUT run
    /// with python3 (same discrete semi-implicit equations and 5-pole creep,
    /// nonlinear terms dropped): 0.0921827648097052. Sabotage
    /// `ABRAS_SABOTAGE_TRANSDUCER_IGNORE_OHM=1` keeps 32 Ω in the model, so the
    /// ratio lands nowhere near that number and this goes red.
    #[test]
    fn a_custom_high_impedance_case_changes_predicted_drive_and_excursion() {
        let sr = 48_000u32;
        let n = 24_000usize;
        // Quiet enough that the Klippel nonlinear terms stay negligible: this
        // asserts the electrical calibration, not the Bl(x) curve.
        let amp = 0.05;
        let sine: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * std::f64::consts::PI * 64.0 * (i as f64) / f64::from(sr)).sin())
            .collect();

        let cal = TransducerCalibration {
            enabled: true,
            re0_ohm: 300.0,
            sensitivity_db_mw: 97.0,
            drive_spl_db: 94.0,
        };
        let mut reference =
            TransducerMonitor::new(TransducerProfile::HeadphoneDynamic32, sr).unwrap();
        reference.push(&sine, &sine);
        let a_ref = reference.summarize();

        let mut custom =
            TransducerMonitor::new_calibrated(TransducerProfile::HeadphoneDynamic32, &cal, sr)
                .unwrap()
                .unwrap();
        custom.push(&sine, &sine);
        let a_custom = custom.summarize();

        let ratio = a_custom.peak_excursion_mm / a_ref.peak_excursion_mm;
        assert!(
            (ratio - 0.092_182_764_809_705_2).abs() < 0.001,
            "300-ohm excursion ratio {ratio} is not the linearized-DUT 0.09218"
        );
        assert!(
            a_custom.thermal_rise_c < a_ref.thermal_rise_c,
            "lower current must heat the coil less: {} vs {}",
            a_custom.thermal_rise_c,
            a_ref.thermal_rise_c
        );
    }

    /// The calibration is opt-in: with the default (disabled) calibration the
    /// calibrated constructor must produce exactly the legacy assessment on a
    /// fixture signal — field for field, for every built-in profile. This is
    /// the precondition for wiring `new_calibrated` into the render path
    /// unconditionally.
    #[test]
    fn the_default_calibration_is_bit_identical_to_the_legacy_monitor() {
        let sr = 48_000u32;
        let n = 24_000usize;
        let amp = 0.05;
        let sine: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * std::f64::consts::PI * 64.0 * (i as f64) / f64::from(sr)).sin())
            .collect();
        for profile in TransducerProfile::ALL {
            let legacy = TransducerMonitor::new(profile, sr);
            let calibrated =
                TransducerMonitor::new_calibrated(profile, &TransducerCalibration::default(), sr)
                    .expect("the default calibration is valid");
            match (legacy, calibrated) {
                (None, None) => {}
                (Some(mut a), Some(mut b)) => {
                    a.push(&sine, &sine);
                    b.push(&sine, &sine);
                    assert_eq!(a.summarize(), b.summarize(), "{profile:?}");
                }
                _ => panic!("{profile:?}: one constructor ran and the other did not"),
            }
        }
    }

    /// Why the calibration is opt-in rather than a magic numeric default: the
    /// default values describe a real 32 Ω / 97 dB SPL per mW driver at
    /// 94 dB SPL, whose peak drive is 0.179 V — not the reference profile's
    /// 1.1 V. Hand-checked with python3:
    /// `dB/V = 97 + 10·log10(1000/32) = 111.94850021680094`,
    /// `V_peak = √2·10^((94 − dB/V)/20) = 0.17909769108546725`.
    /// Enabling the same numbers rescales the drive 6.141899× (15.77 dB)
    /// below the profile, which is exactly what an unconditional application
    /// would have done to every built-in assessment.
    #[test]
    fn the_default_calibration_numbers_are_a_real_driver_not_the_profile_scale() {
        let cal = TransducerCalibration::default();
        assert!(!cal.enabled);
        assert!((cal.sensitivity_db_v() - 111.948_500_216_800_94).abs() < 1e-12);
        assert!((cal.drive_peak_v() - 0.179_097_691_085_467_25).abs() < 1e-15);
        let p = TransducerProfile::HeadphoneDynamic32.params().unwrap();
        let enabled = TransducerCalibration {
            enabled: true,
            ..cal
        };
        let scaled = p.calibrated(&enabled).expect("valid calibration");
        assert_eq!(scaled.re0_ohm, 32.0);
        assert!((scaled.v_peak_fs - 0.179_097_691_085_467_25).abs() < 1e-15);
        assert!((p.v_peak_fs / scaled.v_peak_fs - 6.141_899_392_075_74).abs() < 1e-12);
    }

    /// Every non-physical calibration field is refused with its own typed
    /// error, and the refusal reaches both constructors. Sabotage
    /// `ABRAS_SABOTAGE_TRANSDUCER_SKIP_VALIDATION=1` restores the pre-audit
    /// acceptance and this test fails on the first case.
    #[test]
    fn calibration_rejects_each_non_physical_field() {
        use TransducerCalibrationError as E;
        let base = TransducerCalibration::default();
        assert_eq!(base.validate(), Ok(()));

        let mut cases: Vec<(TransducerCalibration, E)> = Vec::new();
        for re0 in [0.0, -8.0, f64::NAN, f64::INFINITY] {
            cases.push((
                TransducerCalibration {
                    re0_ohm: re0,
                    ..base
                },
                E::Resistance,
            ));
        }
        for sensitivity in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            cases.push((
                TransducerCalibration {
                    sensitivity_db_mw: sensitivity,
                    ..base
                },
                E::Sensitivity,
            ));
        }
        for drive in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            cases.push((
                TransducerCalibration {
                    drive_spl_db: drive,
                    ..base
                },
                E::DriveSpl,
            ));
        }

        let params = TransducerProfile::HeadphoneDynamic32.params().unwrap();
        for (cal, want) in cases {
            assert_eq!(cal.validate(), Err(want), "{cal:?}");
            // A disabled calibration is checked as well, so a bad number cannot
            // sit in settings until the operator flips the opt-in.
            let enabled = TransducerCalibration {
                enabled: true,
                ..cal
            };
            assert_eq!(params.calibrated(&enabled).unwrap_err(), want, "{cal:?}");
            assert_eq!(
                TransducerMonitor::new_calibrated(
                    TransducerProfile::HeadphoneDynamic32,
                    &enabled,
                    48_000,
                )
                .unwrap_err(),
                want,
                "{cal:?}"
            );
        }
    }

    /// The headroom field must survive a JSON round trip in both the ordinary
    /// finite case and the never-moved case, where the pre-fix serializer wrote
    /// a bare `null` that could not be read back into `f64`.
    #[test]
    fn excursion_headroom_round_trips_including_unbounded() {
        let finite = TransducerAssessment {
            profile: "headphone_dynamic_32".to_string(),
            peak_excursion_mm: 0.012,
            peak_excursion_pct_xmax: 3.0,
            thermal_rise_c: 0.4,
            peak_power_w: 0.02,
            min_bl_ratio: 0.995,
            est_thd_pct: 0.01,
            excursion_headroom_db: 12.5,
        };
        let json = serde_json::to_string(&finite).expect("finite assessment serializes");
        assert!(json.contains("12.5"), "{json}");
        assert_eq!(
            serde_json::from_str::<TransducerAssessment>(&json).unwrap(),
            finite
        );

        let unbounded = TransducerAssessment {
            excursion_headroom_db: f64::INFINITY,
            ..finite
        };
        let json = serde_json::to_string(&unbounded).expect("unbounded assessment serializes");
        assert!(
            json.contains("\"unbounded\""),
            "unbounded headroom must not serialize as null: {json}"
        );
        let back = serde_json::from_str::<TransducerAssessment>(&json).unwrap();
        assert_eq!(back.excursion_headroom_db, f64::INFINITY);
        assert_eq!(back, unbounded);

        // The legacy spelling is still readable.
        let legacy = json.replace("\"unbounded\"", "null");
        let back = serde_json::from_str::<TransducerAssessment>(&legacy).unwrap();
        assert_eq!(back.excursion_headroom_db, f64::INFINITY);
    }
}
