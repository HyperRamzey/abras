//! The live daemon loop: pump device periods through a [`FrameProcessor`].
//!
//! The loop is deliberately backend-agnostic: [`run`] drives any
//! [`WasapiBackend`] whose device implements the pump half of
//! [`crate::backend::WasapiDevice`]. The real device runs its streams on their
//! own threads at the device clock; the mock device in the tests scripts whole
//! periods, so the accounting and the stop/telemetry paths are exercised on
//! Linux without audio hardware.

#[cfg(test)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::backend::{PeriodReport, WasapiBackend, WasapiDevice};
use crate::negotiate::{Negotiated, WasapiError};
use crate::processor::FrameProcessor;

/// The deterministic `--print-config` text for a requested negotiation.
#[must_use]
pub fn config_text(negotiated: &Negotiated) -> String {
    format!(
        "mode={:?} device_rate={} engine_rate={} period_ms={} period_frames={} latency_frames={} resample={}",
        negotiated.mode,
        negotiated.device_rate,
        negotiated.engine_rate,
        negotiated.period_ms,
        negotiated.period_frames,
        negotiated.latency_frames,
        negotiated.resample
    )
}

/// `ABRAS_SABOTAGE_WASAPI_PUMP=1`: skip the processor so the transform test
/// goes red. Test-only; never set in a daemon run.
#[cfg(test)]
pub(crate) fn pump_sabotage() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_WASAPI_PUMP").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
pub(crate) fn pump_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_WASAPI_RATE=1`: skip the capture/render resamplers, so a
/// differing-rate stream runs device frames as engine frames and the rate-path
/// test goes red. Test-only; never set in a daemon run.
#[cfg(test)]
pub(crate) fn rate_sabotage() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_WASAPI_RATE").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
pub(crate) fn rate_sabotage() -> bool {
    false
}

/// What one daemon run measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EngineStats {
    pub periods: u64,
    /// Captured device frames.
    pub input_frames: u64,
    /// Frames processed at the engine rate (differs from `input_frames` when
    /// the endpoint rate differs and the async resampler is in the chain).
    pub engine_frames: u64,
    pub underrun_frames: u64,
    pub overrun_frames: u64,
    pub generation: u64,
    pub drift_ppm: f64,
}

/// Pump periods until `max_periods` is reached or `stop` is set.
///
/// `on_period` runs after each period with that period's report, so the daemon
/// publishes live telemetry without the engine knowing about IPC. A device
/// change that cannot be honored (a new rate with no resampler) aborts with the
/// named error rather than running one clock at the other's rate.
pub fn run<D, P>(
    backend: &mut WasapiBackend<D>,
    processor: &mut P,
    max_periods: Option<u64>,
    stop: &AtomicBool,
    mut on_period: impl FnMut(&PeriodReport),
) -> Result<EngineStats, WasapiError>
where
    D: WasapiDevice,
    P: FrameProcessor + ?Sized,
{
    let mut stats = EngineStats::default();
    while !stop.load(Ordering::SeqCst) {
        if max_periods.is_some_and(|max| stats.periods >= max) {
            break;
        }
        let report = backend.pump_period(processor)?;
        stats.periods += 1;
        stats.input_frames += report.frames as u64;
        stats.engine_frames += report.engine_frames as u64;
        stats.underrun_frames = report.underrun_frames;
        stats.overrun_frames = report.overrun_frames;
        on_period(&report);
    }
    let live = backend.stats();
    stats.underrun_frames = live.underrun_frames;
    stats.overrun_frames = live.overrun_frames;
    stats.generation = live.generation;
    stats.drift_ppm = live.drift_ppm;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::negotiate::{WasapiFormat, WasapiMode};
    use crate::test_support::{Half, ScriptedDevice, open};
    use std::sync::Arc;

    #[test]
    fn config_text_names_every_negotiated_field() {
        let text = config_text(&Negotiated {
            mode: WasapiMode::Shared,
            device_rate: 48_000,
            engine_rate: 48_000,
            period_ms: 10,
            period_frames: 480,
            resample: false,
            latency_frames: 1_201,
        });
        assert!(text.contains("mode=Shared"));
        assert!(text.contains("period_frames=480"));
        assert!(text.contains("latency_frames=1201"));
        assert!(text.contains("resample=false"));
    }

    #[test]
    fn pump_processes_every_period_and_stops_at_the_limit() {
        let (device, rendered) = ScriptedDevice::new(3);
        let mut backend = open(device);
        let mut seen = 0;
        let stats = run(
            &mut backend,
            &mut Half,
            Some(3),
            &AtomicBool::new(false),
            |_| seen += 1,
        )
        .unwrap();
        assert_eq!(stats.periods, 3);
        assert_eq!(stats.input_frames, 1_440);
        assert_eq!(seen, 3);
        let rendered = rendered.lock().unwrap();
        assert_eq!(rendered.len(), 2_880);
        assert!(
            rendered
                .iter()
                .all(|sample| *sample == 0.125 || *sample == -0.125)
        );
    }

    #[test]
    fn starved_capture_renders_silence_without_advancing_frames() {
        let (device, rendered) = ScriptedDevice::new(1);
        let mut backend = open(device);
        let stop = AtomicBool::new(false);
        let mut starved = 0;
        let stats = run(&mut backend, &mut Half, Some(2), &stop, |report| {
            if report.frames == 0 {
                starved += 1;
            }
        })
        .unwrap();
        assert_eq!(stats.periods, 2);
        assert_eq!(stats.input_frames, 480);
        assert_eq!(starved, 1);
        let rendered = rendered.lock().unwrap();
        assert_eq!(rendered.len(), 1_920);
        assert!(rendered[960..].iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn stop_flag_ends_the_loop_between_periods() {
        let (device, _) = ScriptedDevice::new(100);
        let mut backend = open(device);
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let stats = run(&mut backend, &mut Half, None, &stop, |_| {
            flag.store(true, Ordering::SeqCst);
        })
        .unwrap();
        assert_eq!(stats.periods, 1);
    }

    #[test]
    fn device_change_reopens_the_streams_and_bumps_the_generation() {
        let (mut device, _) = ScriptedDevice::new(2);
        device.pending = true;
        device.refresh_mix = Some(WasapiFormat::f32_stereo(48_000));
        let mut backend = open(device);
        run(
            &mut backend,
            &mut Half,
            Some(1),
            &AtomicBool::new(false),
            |_| {},
        )
        .unwrap();
        let stats = backend.stats();
        assert_eq!(stats.generation, 1);
    }

    #[test]
    fn device_change_to_a_different_rate_reopens_with_the_resampler() {
        let (mut device, _) = ScriptedDevice::new(2);
        device.pending = true;
        device.refresh_mix = Some(WasapiFormat::f32_stereo(44_100));
        let mut backend = open(device);
        let stats = run(
            &mut backend,
            &mut Half,
            Some(1),
            &AtomicBool::new(false),
            |_| {},
        )
        .unwrap();
        assert_eq!(stats.generation, 1);
        assert!(backend.negotiated().resample);
        assert_eq!(backend.negotiated().device_rate, 44_100);
        assert_eq!(stats.input_frames, 441);
        // First block: the capture resampler primes its 64-frame lookahead.
        assert_eq!(stats.engine_frames, 411);
    }

    #[test]
    fn a_differing_device_rate_is_resampled_period_by_period() {
        let (device, rendered) = ScriptedDevice::at_rate(44_100, 30);
        let mut backend = open(device);
        assert!(backend.negotiated().resample);
        assert_eq!(backend.negotiated().period_frames, 441);
        let mut engine_per_period = Vec::new();
        let mut render_per_period = Vec::new();
        let stats = run(
            &mut backend,
            &mut Half,
            Some(30),
            &AtomicBool::new(false),
            |report| {
                engine_per_period.push(report.engine_frames);
                render_per_period.push(report.rendered_frames);
            },
        )
        .unwrap();

        assert_eq!(stats.input_frames, 30 * 441);
        // The first period primes both kernel lookaheads; from the second
        // period on, one device period of capture yields exactly one device
        // period of render at the same rate, through the 48 kHz engine.
        assert_eq!(engine_per_period[0], 411);
        assert_eq!(render_per_period[0], 314);
        for period in 1..30 {
            assert_eq!(
                engine_per_period[period], 480,
                "engine frames, period {period}"
            );
            assert_eq!(
                render_per_period[period], 441,
                "rendered frames, period {period}"
            );
        }
        assert_eq!(stats.engine_frames, 411 + 29 * 480);
        let rendered = rendered.lock().unwrap();
        assert_eq!(rendered.len() / 2, 314 + 29 * 441);
    }

    #[test]
    fn the_pump_applies_the_equal_rate_slip_from_the_measured_backlog() {
        let (mut device, rendered) = ScriptedDevice::new(2_000);
        device.render_capacity = 4_800;
        // The endpoint reports an empty queue every period: the actuator must
        // produce extra frames, which the equal-rate path emits as whole-frame
        // duplicates.
        device.queued = 0;
        let mut backend = open(device);
        let stats = run(
            &mut backend,
            &mut Half,
            Some(2_000),
            &AtomicBool::new(false),
            |_| {},
        )
        .unwrap();
        assert_eq!(stats.input_frames, 2_000 * 480);
        let rendered = rendered.lock().unwrap();
        let extra = rendered.len() / 2 - 2_000 * 480;
        assert!(
            (3..=5).contains(&extra),
            "the actuator emitted {extra} slip frames"
        );
        assert!(
            backend.stats().drift_ppm > 1_000.0,
            "reported {} ppm",
            backend.stats().drift_ppm
        );
    }
}
