//! Atmospheric thermodynamics and quantum molecular sound absorption.
//!
//! Replaces the hardcoded `343 m/s` constant with:
//!
//! 1. **Owen Cramer (JASA 1993)** — *"The variation of the specific heat ratio and
//!    the speed of sound in air with temperature, pressure, humidity, and CO₂
//!    concentration"*: the interpolating-equation speed of sound `c(T, P, RH, CO₂)`.
//! 2. **Bass, Sutherland, Zuckerwar, Blackstock & Hester (JASA 1995 / ISO 9613-1)** —
//!    *"Atmospheric absorption of sound: Further developments"*: exact vibrational
//!    relaxation frequencies of oxygen (`O₂`) and nitrogen (`N₂`) molecules in air
//!    plus classical thermoviscous attenuation, yielding frequency-dependent
//!    atmospheric attenuation `α(f)` in dB/m.
//!
//! Cramer's interpolating equation is calibrated for 0 °C .. 30 °C, 75 kPa ..
//! 102 kPa and a water-vapour mole fraction below 0.06. The engine admits a
//! wider envelope (-20 °C .. 50 °C, 50 kPa .. 120 kPa, 0 .. 100 % RH) because
//! the ISO 9613-1 absorption formula covers it; outside Cramer's calibration
//! range [`AtmosphereCfg::speed_of_sound_m_s`] evaluates the same polynomial as
//! an extrapolation, with the water-vapour mole fraction capped at 0.2 so that
//! corner stays bounded.
//!
//! All arithmetic uses plain IEEE-754 `f64` operations with zero FMA contraction.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Sabotage switches (release-review verification only)
// ---------------------------------------------------------------------------

/// `ABRAS_SABOTAGE_*` values are affirmative only: exactly `"1"` or `"true"`.
/// Anything else — unset, empty, `"0"`, `"false"`, whitespace — leaves the
/// invariant on.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// One `ABRAS_SABOTAGE_*` leg: a cached read under `cfg(test)` and a stub that
/// returns `false` in every production build, so a stray environment variable
/// can never change a delivered speed of sound or absorption coefficient.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])* #[cfg(test)] #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
            })
        }
        $(#[$doc])* #[cfg(not(test))] #[inline]
        fn $name() -> bool { false }
    };
}

sabotage_leg!(
    /// Skip every numeric range check in `validate`.
    sabotage_validate_skip,
    "ABRAS_SABOTAGE_ATMOS_VALIDATE"
);
sabotage_leg!(
    /// Return the water-vapour mole fraction as a fraction instead of percent.
    sabotage_vapor_fraction,
    "ABRAS_SABOTAGE_ATMOS_VAPOR_FRACTION"
);
sabotage_leg!(
    /// Hand Cramer's polynomial the unclamped water-vapour mole fraction.
    sabotage_xw_clamp,
    "ABRAS_SABOTAGE_ATMOS_XW_CLAMP"
);
sabotage_leg!(
    /// Convert the dB attenuation with the intensity (10) instead of the
    /// amplitude (20) divisor.
    sabotage_gain_intensity,
    "ABRAS_SABOTAGE_ATMOS_GAIN_INTENSITY"
);

/// Upper bound on the water-vapour mole fraction handed to Cramer's polynomial.
///
/// The fit is quoted for `x_w < 0.06`; the admitted envelope (100 % RH at 50 °C
/// and 50 kPa) reaches about 0.25. This cap keeps the extrapolated polynomial
/// bounded at that corner instead of tracking the unphysical mole fraction.
const XW_MOLE_FRACTION_CLAMP: f64 = 0.2;

/// Thermodynamic & chemical state of the virtual listening room air.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AtmosphereCfg {
    /// Ambient air temperature in degrees Celsius (`-20.0 ..= 50.0`, default `21.5`).
    pub temp_c: f64,
    /// Relative humidity percentage (`0.0 ..= 100.0`, default `45.0`).
    pub rh_pct: f64,
    /// Atmospheric carbon dioxide concentration in ppm (`0.0 ..= 10_000.0`, default `420.0`).
    pub co2_ppm: f64,
    /// Ambient barometric pressure in kilopascals (`50.0 ..= 120.0`, default `101.325`).
    pub pressure_kpa: f64,
}

impl Default for AtmosphereCfg {
    fn default() -> Self {
        Self {
            temp_c: 21.5,
            rh_pct: 45.0,
            co2_ppm: 420.0,
            pressure_kpa: 101.325,
        }
    }
}

impl AtmosphereCfg {
    pub fn validate(&self) -> std::result::Result<(), String> {
        if sabotage_validate_skip() {
            return Ok(());
        }
        if !self.temp_c.is_finite() || !(-20.0..=50.0).contains(&self.temp_c) {
            return Err(format!(
                "atmosphere.temp_c must be in -20.0..=50.0 °C, got {}",
                self.temp_c
            ));
        }
        if !self.rh_pct.is_finite() || !(0.0..=100.0).contains(&self.rh_pct) {
            return Err(format!(
                "atmosphere.rh_pct must be in 0.0..=100.0 %, got {}",
                self.rh_pct
            ));
        }
        if !self.co2_ppm.is_finite() || !(0.0..=10_000.0).contains(&self.co2_ppm) {
            return Err(format!(
                "atmosphere.co2_ppm must be in 0..=10000 ppm, got {}",
                self.co2_ppm
            ));
        }
        if !self.pressure_kpa.is_finite() || !(50.0..=120.0).contains(&self.pressure_kpa) {
            return Err(format!(
                "atmosphere.pressure_kpa must be in 50.0..=120.0 kPa, got {}",
                self.pressure_kpa
            ));
        }
        Ok(())
    }

    /// Speed of sound in m/s from Cramer's (JASA 1993, Table II) interpolating
    /// equation.
    ///
    /// The equation is calibrated for 0 °C .. 30 °C, 75 kPa .. 102 kPa and a
    /// water-vapour mole fraction below 0.06. This evaluates it over the
    /// module's wider envelope as an extrapolation, with the mole fraction
    /// capped at `XW_MOLE_FRACTION_CLAMP`.
    ///
    /// Incorporates the Davis (1992) saturation vapor pressure and enhancement factor
    /// for water-vapor mole fraction `x_w`, barometric pressure `P` (Pa), temperature
    /// `t` (°C), and `CO₂` mole fraction `x_c = co2_ppm * 1e-6`.
    #[inline]
    pub fn speed_of_sound_m_s(&self) -> f64 {
        let t = self.temp_c;
        let t_k = t + 273.15;
        let p_pa = self.pressure_kpa * 1_000.0;

        // Davis (1992) / Cramer (1993) saturation vapor pressure of water (Pa).
        let p_sv = (1.237_884_7e-5 * t_k * t_k - 1.912_131_6e-2 * t_k + 33.937_110_47
            - 6.343_164_5e3 / t_k)
            .exp();
        // Enhancement factor for moist air.
        let f_enh = 1.000_62 + 3.14e-8 * p_pa + 5.6e-7 * t * t;
        let x_w = (self.rh_pct * 0.01) * f_enh * p_sv / p_pa;
        let x_w = if sabotage_xw_clamp() {
            x_w
        } else {
            x_w.clamp(0.0, XW_MOLE_FRACTION_CLAMP)
        };
        let x_c = (self.co2_ppm * 1e-6).max(0.0);

        // Cramer (1993) 16-coefficient virial polynomial (Table II).
        const A0: f64 = 331.5024;
        const A1: f64 = 0.603_055;
        const A2: f64 = -0.000_528;
        const A3: f64 = 51.471_935;
        const A4: f64 = 0.149_587_4;
        const A5: f64 = -0.000_782;
        const A6: f64 = -1.82e-7;
        const A7: f64 = 3.73e-8;
        const A8: f64 = -2.93e-10;
        const A9: f64 = -85.209_31;
        const A10: f64 = -0.228_525;
        const A11: f64 = 5.91e-5;
        const A12: f64 = -2.835_149;
        const A13: f64 = -2.15e-13;
        const A14: f64 = 29.179_762;
        const A15: f64 = 0.000_486;

        let t2 = t * t;
        A0 + A1 * t
            + A2 * t2
            + (A3 + A4 * t + A5 * t2) * x_w
            + (A6 + A7 * t + A8 * t2) * p_pa
            + (A9 + A10 * t + A11 * t2) * x_c
            + A12 * x_w * x_w
            + A13 * p_pa * p_pa
            + A14 * x_c * x_c
            + A15 * x_w * p_pa * x_c
    }

    /// Molar concentration of water vapor `h` in percent per ISO 9613-1 / Bass (1995).
    #[inline]
    pub fn water_vapor_pct(&self) -> f64 {
        let t_k = self.temp_c + 273.15;
        const T01: f64 = 273.16;
        const PR_KPA: f64 = 101.325;
        let c_sat = -6.8346 * (T01 / t_k).powf(1.261) + 4.6151;
        let psat_pr = 10.0_f64.powf(c_sat);
        let h = self.rh_pct * psat_pr / (self.pressure_kpa / PR_KPA);
        if sabotage_vapor_fraction() {
            h * 0.01
        } else {
            h
        }
    }

    /// Molecular vibrational relaxation frequencies `(f_rO2, f_rN2)` in Hz
    /// (Bass, Sutherland, Zuckerwar, Blackstock & Hester, JASA 1995 / ISO 9613-1).
    #[inline]
    pub fn relaxation_frequencies_hz(&self) -> (f64, f64) {
        let t_k = self.temp_c + 273.15;
        const T0: f64 = 293.15;
        const PR_KPA: f64 = 101.325;
        let p_ratio = self.pressure_kpa / PR_KPA;
        let t_ratio = t_k / T0;
        let h = self.water_vapor_pct();

        let fr_o2 = p_ratio * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
        let fr_n2 = p_ratio
            * t_ratio.powf(-0.5)
            * (9.0 + 280.0 * h * (-4.170 * (t_ratio.powf(-1.0 / 3.0) - 1.0)).exp());
        (fr_o2, fr_n2)
    }

    /// Frequency-dependent atmospheric attenuation coefficient `α(f)` in dB/m
    /// (ISO 9613-1 / Bass et al. JASA 1995).
    ///
    /// Combines classical thermoviscous absorption (`∝ f²`) with quantum vibrational
    /// relaxation of `O₂` (`Θ_O2 = 2239.1 K`) and `N₂` (`Θ_N2 = 3352.0 K`).
    #[inline]
    pub fn alpha_db_per_m(&self, f_hz: f64) -> f64 {
        if f_hz <= 0.0 {
            return 0.0;
        }
        let t_k = self.temp_c + 273.15;
        const T0: f64 = 293.15;
        const PR_KPA: f64 = 101.325;
        let p_ratio = self.pressure_kpa / PR_KPA;
        let t_ratio = t_k / T0;
        let (fr_o2, fr_n2) = self.relaxation_frequencies_hz();
        let f2 = f_hz * f_hz;

        let classical = 1.84e-11 * (1.0 / p_ratio) * t_ratio.sqrt();
        let relax_o2 = 0.012_75 * (-2239.1 / t_k).exp() / (fr_o2 + f2 / fr_o2);
        let relax_n2 = 0.106_8 * (-3352.0 / t_k).exp() / (fr_n2 + f2 / fr_n2);
        8.686 * f2 * (classical + t_ratio.powf(-2.5) * (relax_o2 + relax_n2))
    }

    /// Linear propagation amplitude gain (`<= 1.0`) due to molecular air absorption
    /// over propagation distance `distance_m` at frequency `f_hz`.
    #[inline]
    pub fn air_gain_linear(&self, f_hz: f64, distance_m: f64) -> f64 {
        if f_hz <= 0.0 || distance_m <= 0.0 {
            return 1.0;
        }
        let atten_db = self.alpha_db_per_m(f_hz) * distance_m;
        // `alpha_db_per_m` is a power (intensity) attenuation in dB; the gain
        // here is an amplitude, hence the 20 rather than 10 divisor.
        let divisor = if sabotage_gain_intensity() {
            10.0
        } else {
            20.0
        };
        10.0_f64.powf(-atten_db / divisor)
    }

    /// Compact human-readable telemetry string for CLI/GUI readouts.
    pub fn summary(&self) -> String {
        let c = self.speed_of_sound_m_s();
        let a20 = self.alpha_db_per_m(20_000.0);
        format!(
            "{:.1}°C, {:.0}% RH, {:.0} ppm CO₂, {:.2} kPa (c = {:.3} m/s, α₂₀k = {:.3} dB/m)",
            self.temp_c, self.rh_pct, self.co2_ppm, self.pressure_kpa, c, a20
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cramer_speed_of_sound_matches_reference_values() {
        // Standard studio air: 21.5°C, 45% RH, 420 ppm CO2, 101.325 kPa -> 344.854 m/s.
        let studio = AtmosphereCfg::default();
        let c_studio = studio.speed_of_sound_m_s();
        assert!(
            (c_studio - 344.854_446).abs() < 1e-4,
            "unexpected studio speed of sound: {c_studio}"
        );

        // Dry air at 20°C, 314 ppm CO2 (Cramer 1993 benchmark) -> 343.367 m/s.
        let dry20 = AtmosphereCfg {
            temp_c: 20.0,
            rh_pct: 0.0,
            co2_ppm: 314.0,
            pressure_kpa: 101.325,
        };
        let c_dry = dry20.speed_of_sound_m_s();
        assert!(
            (c_dry - 343.367_184).abs() < 1e-4,
            "unexpected dry 20C speed of sound: {c_dry}"
        );

        // Elevated CO2 (heavier molar mass -> lower gamma & lower c) must reduce c.
        let high_co2 = AtmosphereCfg {
            co2_ppm: 5000.0,
            ..studio
        };
        assert!(
            high_co2.speed_of_sound_m_s() < c_studio - 0.3,
            "elevated CO2 did not reduce speed of sound"
        );

        // Higher humidity (lighter H2O vs N2/O2) must increase c.
        let humid = AtmosphereCfg {
            rh_pct: 90.0,
            ..studio
        };
        assert!(
            humid.speed_of_sound_m_s() > c_studio + 0.5,
            "higher humidity did not increase speed of sound"
        );
    }

    #[test]
    fn iso9613_molecular_absorption_matches_physics() {
        let atm = AtmosphereCfg::default();
        let (fr_o2, fr_n2) = atm.relaxation_frequencies_hz();
        assert!(fr_o2 > 20_000.0 && fr_o2 < 50_000.0, "fr_o2={fr_o2}");
        assert!(fr_n2 > 200.0 && fr_n2 < 500.0, "fr_n2={fr_n2}");

        let a1k = atm.alpha_db_per_m(1_000.0);
        let a10k = atm.alpha_db_per_m(10_000.0);
        let a20k = atm.alpha_db_per_m(20_000.0);
        assert!(a1k > 0.0 && a1k < a10k && a10k < a20k);
        // At 21.5°C, 45% RH, 20 kHz alpha is ~0.5404 dB/m (~1.08 dB over 2 m).
        assert!(
            (a20k - 0.5404).abs() < 0.005,
            "unexpected 20kHz alpha: {a20k}"
        );

        // ISO 9613-1 at a second climate (10 °C, 70 % RH): 0.0036577 dB/m at
        // 1 kHz. This exercises the (T/T0) terms at a temperature well away
        // from the reference, not just the default state.
        let cold = AtmosphereCfg {
            temp_c: 10.0,
            rh_pct: 70.0,
            ..AtmosphereCfg::default()
        };
        let a1k_cold = cold.alpha_db_per_m(1_000.0);
        assert!(
            (a1k_cold - 0.003_657_7).abs() < 1e-6,
            "unexpected 10C/70% 1kHz alpha: {a1k_cold}"
        );

        // Gain at 20 kHz over 2 m is strictly < 1.0 (~0.883).
        let g2m = atm.air_gain_linear(20_000.0, 2.0);
        assert!(g2m > 0.85 && g2m < 0.92, "20kHz 2m air gain={g2m}");
        assert_eq!(atm.air_gain_linear(0.0, 2.0), 1.0);
    }

    /// The sabotage legs are release-review instrumentation: only an explicit
    /// `1`/`true` may fire one, so an all-zero sabotage matrix measured across
    /// the workspace cannot perturb a delivered speed of sound.
    #[test]
    fn sabotage_flags_require_an_explicit_affirmative() {
        assert!(sabotage_flag_enabled(Some("1")));
        assert!(sabotage_flag_enabled(Some("true")));
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("TRUE "),
            Some("yes"),
        ] {
            assert!(
                !sabotage_flag_enabled(off),
                "{off:?} must not fire a sabotage leg"
            );
        }
    }

    /// `validate` is the only gate between a user recipe and the physics: every
    /// field's advertised inclusive limits must be accepted, and every value
    /// outside them — including the non-finite ones that would silently poison
    /// `speed_of_sound_m_s` and `alpha_db_per_m` — refused by field name.
    #[test]
    fn validate_accepts_the_advertised_envelope_and_names_each_refused_field() {
        let base = AtmosphereCfg::default();
        for accepted in [
            AtmosphereCfg {
                temp_c: -20.0,
                ..base
            },
            AtmosphereCfg {
                temp_c: 50.0,
                ..base
            },
            AtmosphereCfg {
                rh_pct: 0.0,
                ..base
            },
            AtmosphereCfg {
                rh_pct: 100.0,
                ..base
            },
            AtmosphereCfg {
                co2_ppm: 0.0,
                ..base
            },
            AtmosphereCfg {
                co2_ppm: 10_000.0,
                ..base
            },
            AtmosphereCfg {
                pressure_kpa: 50.0,
                ..base
            },
            AtmosphereCfg {
                pressure_kpa: 120.0,
                ..base
            },
        ] {
            assert!(accepted.validate().is_ok(), "{accepted:?} must be accepted");
        }

        for (refused, field) in [
            (
                AtmosphereCfg {
                    temp_c: -20.001,
                    ..base
                },
                "temp_c",
            ),
            (
                AtmosphereCfg {
                    temp_c: 50.001,
                    ..base
                },
                "temp_c",
            ),
            (
                AtmosphereCfg {
                    temp_c: f64::NAN,
                    ..base
                },
                "temp_c",
            ),
            (
                AtmosphereCfg {
                    rh_pct: -0.001,
                    ..base
                },
                "rh_pct",
            ),
            (
                AtmosphereCfg {
                    rh_pct: 100.001,
                    ..base
                },
                "rh_pct",
            ),
            (
                AtmosphereCfg {
                    rh_pct: f64::INFINITY,
                    ..base
                },
                "rh_pct",
            ),
            (
                AtmosphereCfg {
                    co2_ppm: -1.0,
                    ..base
                },
                "co2_ppm",
            ),
            (
                AtmosphereCfg {
                    co2_ppm: 10_000.1,
                    ..base
                },
                "co2_ppm",
            ),
            (
                AtmosphereCfg {
                    pressure_kpa: 49.999,
                    ..base
                },
                "pressure_kpa",
            ),
            (
                AtmosphereCfg {
                    pressure_kpa: 120.001,
                    ..base
                },
                "pressure_kpa",
            ),
            (
                AtmosphereCfg {
                    pressure_kpa: f64::NAN,
                    ..base
                },
                "pressure_kpa",
            ),
        ] {
            let err = refused.validate().unwrap_err();
            assert!(
                err.contains(field),
                "{refused:?} must be refused naming `{field}`: {err}"
            );
        }
    }

    /// ISO 9613-1's `h` is the molar concentration of water vapour **in
    /// percent**, not a fraction: `h = h_r · p_sat / p_a`. A fraction here
    /// shifts `f_rO` by nearly three orders of magnitude and is the easiest
    /// silent unit bug in the whole module, so the value is pinned directly
    /// rather than only through `alpha_db_per_m`.
    #[test]
    fn water_vapor_mole_fraction_is_percent_under_iso9613() {
        let atm = AtmosphereCfg::default();
        let h = atm.water_vapor_pct();
        assert!(
            (h - 1.138_138_944_5).abs() < 1e-9,
            "default h must be 1.1381 % (21.5 C, 45 % RH), got {h}"
        );

        // Saturated air at 20 °C: p_sat/p_a = 2.3061 %.
        let saturated = AtmosphereCfg {
            temp_c: 20.0,
            rh_pct: 100.0,
            ..AtmosphereCfg::default()
        };
        let h_sat = saturated.water_vapor_pct();
        assert!(
            (h_sat - 2.306_074_959_8).abs() < 1e-9,
            "saturated 20 C h must be 2.3061 %, got {h_sat}"
        );

        // h is inversely proportional to total pressure: halving p_a doubles it.
        let half_pressure = AtmosphereCfg {
            pressure_kpa: 50.6625,
            ..saturated
        };
        assert!(
            (half_pressure.water_vapor_pct() - 2.0 * h_sat).abs() < 1e-9,
            "h must scale as 1/p_a: {} vs {}",
            half_pressure.water_vapor_pct(),
            2.0 * h_sat
        );

        // Dry air carries no vapour at all.
        let dry = AtmosphereCfg {
            rh_pct: 0.0,
            ..AtmosphereCfg::default()
        };
        assert_eq!(dry.water_vapor_pct(), 0.0);
    }

    /// `air_gain_linear` converts the power attenuation `alpha_db_per_m`
    /// returns into an amplitude gain: the divisor is 20, not 10. A 10 would
    /// double every attenuation in dB terms and is a real physical error, so
    /// the conversion is pinned against the coefficient it consumes.
    #[test]
    fn air_gain_is_the_amplitude_of_the_db_attenuation() {
        let atm = AtmosphereCfg::default();
        for (f_hz, distance_m) in [(1_000.0, 10.0), (20_000.0, 2.0), (4_000.0, 0.5)] {
            let expected = 10.0_f64.powf(-atm.alpha_db_per_m(f_hz) * distance_m / 20.0);
            let got = atm.air_gain_linear(f_hz, distance_m);
            assert!(
                (got - expected).abs() < 1e-12,
                "air gain at {f_hz} Hz over {distance_m} m: {got} vs amplitude {expected}"
            );
        }
        // The no-attenuation guards return unity, not a NaN or a boost.
        assert_eq!(atm.air_gain_linear(-1.0, 2.0), 1.0);
        assert_eq!(atm.air_gain_linear(1_000.0, 0.0), 1.0);
        assert_eq!(atm.air_gain_linear(1_000.0, -1.0), 1.0);
    }

    /// The widest state `validate` admits (50 °C, 100 % RH, 50 kPa) has a raw
    /// water-vapour mole fraction of ~0.248, above the 0.2 extrapolation cap.
    /// The cap is what the polynomial actually sees, and it must keep the
    /// corner bounded rather than following the unphysical fraction.
    #[test]
    fn the_water_vapor_clamp_bounds_the_envelope_corner() {
        let corner = AtmosphereCfg {
            temp_c: 50.0,
            rh_pct: 100.0,
            co2_ppm: 10_000.0,
            pressure_kpa: 50.0,
        };
        assert!(corner.validate().is_ok());
        let c = corner.speed_of_sound_m_s();
        assert!(
            (c - 370.754_632).abs() < 1e-3,
            "clamped envelope corner c={c} (unclamped would be ~373.437)"
        );
    }
}
