//! The live `set_xtc` design path ([`SinkXtcBuilder`]).
//!
//! The wire command names four `f64` knobs (`span_deg`, `dist_m`, `reg_beta`,
//! `bass_hz`); the control thread builds the candidate off the render callback
//! and stages it, and [`crate::run::Bridge::drain_xtc`] installs it at the next
//! block boundary. The builder deliberately routes through
//! [`crate::run::build_startup_xtc`], the same function the startup chain uses,
//! so a live rebuild cannot drift from the design the daemon booted with.

use crate::config::SinkConfig;
use crate::ipc::{XtcBuilder, XtcSpec};
use abras_core::plus::MeasuredHead;
use abras_core::xtc::XtcProcessor;

/// `ABRAS_SABOTAGE_PIPEWIRE_XTC_BUILDER_DRIFT=1`: nudge the live design's span
/// by one degree, so the X7 parity test goes red. Test-only, read once.
fn builder_drift_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PIPEWIRE_XTC_BUILDER_DRIFT")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Designs live `set_xtc` candidates from the startup sink config.
///
/// It keeps the startup `SinkConfig` (so taps/FFT/atmosphere and the measured
/// head are the ones the daemon booted with) and overwrites only the four
/// knobs the wire command carries.
pub struct SinkXtcBuilder {
    cfg: SinkConfig,
    measured: Option<MeasuredHead>,
}

impl SinkXtcBuilder {
    pub fn new(cfg: SinkConfig, measured: Option<MeasuredHead>) -> Self {
        Self { cfg, measured }
    }

    /// The four-knob design this daemon started with, or `None` when the
    /// canceller is not armed (`--xtc` off and no bundle request). Live
    /// `set_xtc` is refused when this is `None`: arm/disarm is a restart.
    pub fn startup_spec(cfg: &SinkConfig) -> Option<XtcSpec> {
        cfg.xtc.then_some(XtcSpec {
            span_deg: cfg.xtc_span_deg,
            dist_m: cfg.xtc_dist_m,
            reg_beta: cfg.xtc_reg_beta,
            bass_hz: cfg.xtc_bass_hz,
        })
    }
}

impl XtcBuilder for SinkXtcBuilder {
    fn build(&self, spec: &XtcSpec) -> Result<XtcProcessor, String> {
        let mut cfg = self.cfg.clone();
        cfg.xtc = true;
        cfg.xtc_span_deg = spec.span_deg;
        cfg.xtc_dist_m = spec.dist_m;
        cfg.xtc_reg_beta = spec.reg_beta;
        cfg.xtc_bass_hz = spec.bass_hz;
        if builder_drift_sabotage() {
            cfg.xtc_span_deg += 1.0;
        }
        crate::run::build_startup_xtc(&cfg, self.measured.as_ref())
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn armed_config() -> SinkConfig {
        SinkConfig {
            xtc: true,
            ..SinkConfig::default()
        }
    }

    /// X7: the startup spec through the live builder must equal the startup
    /// design — `report()` field for field and a probe render bit for bit.
    /// Red under `ABRAS_SABOTAGE_PIPEWIRE_XTC_BUILDER_DRIFT=1`.
    #[test]
    fn live_builder_matches_the_startup_design_bit_for_bit() {
        let cfg = armed_config();
        let startup = crate::run::build_startup_xtc(&cfg, None).expect("the startup design");
        let spec = SinkXtcBuilder::startup_spec(&cfg).expect("the armed startup spec");
        let live = SinkXtcBuilder::new(cfg.clone(), None)
            .build(&spec)
            .expect("the live design");
        assert_eq!(
            live.report(),
            startup.report(),
            "the live `set_xtc` design must equal the startup design"
        );

        // Same probe signal through both processors, compared as raw bits.
        let frames = 4096;
        let probe = |i: usize| (i as f64 * 0.013).sin() * 0.5;
        let mut startup_l: Vec<f64> = (0..frames).map(probe).collect();
        let mut startup_r: Vec<f64> = (0..frames).map(|i| probe(i + 7)).collect();
        let mut live_l = startup_l.clone();
        let mut live_r = startup_r.clone();
        let mut startup = startup;
        startup
            .process_planar(&mut startup_l, &mut startup_r)
            .expect("the startup design renders");
        let mut live = live;
        live.process_planar(&mut live_l, &mut live_r)
            .expect("the live design renders");
        for (a, b) in startup_l
            .iter()
            .zip(&live_l)
            .chain(startup_r.iter().zip(&live_r))
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "the live design must render the startup design bit for bit"
            );
        }
    }

    /// An unarmed daemon has no startup spec, so `set_xtc` is refused before
    /// the builder runs (arm/disarm is a restart).
    #[test]
    fn startup_spec_is_none_without_an_armed_canceller() {
        let cfg = SinkConfig::default();
        assert!(!cfg.xtc);
        assert!(SinkXtcBuilder::startup_spec(&cfg).is_none());
    }
}
