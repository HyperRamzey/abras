//! The WASAPI device boundary and the core [`AudioBackend`] implementation.
//!
//! [`WasapiDevice`] is the OS-device boundary: it reports the default
//! endpoint's mix format, opens/closes the render and loopback-capture
//! streams, and owns the `IMMNotificationClient` callback that flags a
//! default-device change for [`WasapiBackend::device_changed`]. The Windows
//! COM implementation is [`crate::platform::PlatformDevice`] (`platform.rs`
//! holds every unsafe expression); keeping the boundary a trait means the
//! negotiation, generation, counter and stop behavior is exercised on Linux
//! with a mock device, exactly as the design demands ("fixture-gated tests
//! fail loudly; they never silently skip").
//!
//! There is no silent fallback: a non-Windows host refuses with
//! [`WasapiError::UnsupportedPlatform`], and a Windows host without a default
//! endpoint fails with [`WasapiError::DeviceUnavailable`] naming the COM call.

use crate::drift::{DriftActuator, DriftUpdate};
use crate::negotiate::{
    DEFAULT_PERIOD_MS, EnginePeriod, Negotiated, WasapiError, WasapiFormat, WasapiMode,
    align_shared_period, frames_for, negotiate_system_daemon,
};
#[cfg(test)]
use crate::platform::PlatformDevice;
use crate::processor::FrameProcessor;
use crate::resample::StereoResampler;
use abras_daemon_core::backend::{
    AudioBackend, BackendConfig, BackendError, DeviceInfo, DeviceListener, QueueBackend, QueueStats,
};

/// One pumped device period, as published to the daemon.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PeriodReport {
    /// Captured device frames read this period (`0` when capture starved and
    /// silence was rendered to keep the endpoint clock fed).
    pub frames: usize,
    /// Frames processed at the engine rate; equals [`Self::frames`] when the
    /// device and engine rates match.
    pub engine_frames: usize,
    /// Frames submitted at the device rate (after the render resampler).
    pub rendered_frames: usize,
    pub peak_l: f32,
    pub peak_r: f32,
    pub underrun_frames: u64,
    pub overrun_frames: u64,
}

/// The OS-facing half: mix format, stream open/close, default-device changes,
/// and the period pump the engine drives.
///
/// The pump methods default to `UnsupportedPlatform` so a test double only has
/// to implement what it exercises, but they are what the daemon runs: the
/// trait [`AudioBackend`] contract above them is the shared queue/state
/// machine, while [`WasapiBackend::pump_period`] is the live device path.
pub trait WasapiDevice {
    /// Open the default render endpoint (and its loopback capture in the
    /// system daemon) in shared mode.
    fn open_default() -> Result<Self, WasapiError>
    where
        Self: Sized;

    /// The default endpoint's current mix format.
    fn mix_format(&self) -> WasapiFormat;

    /// The shared-mode engine period range for [`Self::mix_format`], when the
    /// device layer can report it. Scripted doubles return `None`; the live
    /// Windows device reports the `IAudioClient3::GetSharedModeEnginePeriod`
    /// values and the backend aligns the negotiated period to them.
    fn engine_period(&self) -> Option<EnginePeriod> {
        None
    }

    /// Build the event-driven streams for the negotiated configuration. A
    /// failure must close anything already opened.
    fn open_streams(&mut self, negotiated: &Negotiated) -> Result<(), WasapiError>;

    /// Stop and release every stream and COM object.
    fn close(&mut self);

    /// Wait up to two device periods for captured interleaved stereo frames.
    /// Returns frames copied (`0` on a capture stall) and never partially
    /// fills a frame.
    fn capture_period(&mut self, _out: &mut [f32]) -> Result<usize, WasapiError> {
        Err(WasapiError::UnsupportedPlatform)
    }

    /// Submit interleaved stereo frames for the render endpoint. Bounded
    /// backpressure: a full queue is an error after the device's grace.
    fn render_period(&mut self, _input: &[f32]) -> Result<(), WasapiError> {
        Err(WasapiError::UnsupportedPlatform)
    }

    /// Frames waiting for the render endpoint, for the drift controller.
    fn queued_render_frames(&self) -> usize {
        0
    }

    /// Frames the render queue can hold; `0` when the device exposes no live
    /// queue (a scripted double), which keeps the drift actuator off so the
    /// equal-rate path stays bit-exact in tests.
    fn render_capacity_frames(&self) -> usize {
        0
    }

    fn underrun_frames(&self) -> u64 {
        0
    }

    fn overrun_frames(&self) -> u64 {
        0
    }

    /// A default-endpoint change was signalled by the OS callback.
    fn device_change_pending(&mut self) -> bool {
        false
    }

    /// Re-enumerate the default endpoint after a change and return its mix
    /// format. Streams are closed; the caller renegotiates and reopens.
    fn refresh(&mut self) -> Result<WasapiFormat, WasapiError> {
        Ok(self.mix_format())
    }
}

/// Published state for the daemon `state` snapshot and `relay_stats`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WasapiStats {
    pub negotiated: Negotiated,
    pub generation: u64,
    pub queued_frames: usize,
    pub capacity_frames: usize,
    pub underrun_frames: u64,
    pub overrun_frames: u64,
    /// Estimated device clock offset in ppm (positive = the device runs fast),
    /// from the drift actuator's settled production scale.
    pub drift_ppm: f64,
    /// The render production scale applied for drift correction (1.0 =
    /// nominal). The differing-rate path trims the render resampler by its
    /// reciprocal; the equal-rate path applies it as whole-frame slips.
    pub resample_ratio: f64,
}

/// A WASAPI system-daemon backend over a [`WasapiDevice`].
pub struct WasapiBackend<D: WasapiDevice> {
    device: D,
    negotiated: Negotiated,
    /// The processor's algorithmic latency at the engine rate
    /// (`config.latency_frames`), stored so a device change does not inherit
    /// the previous stream's SRC allowance.
    engine_latency_frames: u32,
    queue: QueueBackend,
    actuator: DriftActuator,
    /// Whether the device exposes a live render queue to steer.
    actuator_enabled: bool,
    /// The processor's capacity in engine frames.
    engine_period: usize,
    /// One device period of captured interleaved stereo f32.
    capture: Vec<f32>,
    /// The captured period at the engine rate (resampled when needed).
    engine: Vec<f32>,
    /// The processed period at the device rate (resampled when needed).
    render: Vec<f32>,
    /// Device → engine, built only when the rates differ.
    capture_resampler: Option<StereoResampler>,
    /// Engine → device, built only when the rates differ.
    render_resampler: Option<StereoResampler>,
}

impl<D: WasapiDevice> WasapiBackend<D> {
    /// Negotiate `mode` against `device`'s mix format and open the streams.
    ///
    /// `config.latency_frames` is the engine latency at `config.sample_rate`;
    /// the device period (and the resampler period, when the rates differ) is
    /// added by [`negotiate`]. The published value is stored back in the queue
    /// so `device_info().latency_frames` is the number the relay handshake
    /// reports.
    pub fn open_with(
        config: &BackendConfig,
        mut device: D,
        mode: WasapiMode,
        period_ms: u32,
    ) -> Result<Self, WasapiError> {
        let mix = device.mix_format();
        let mut negotiated = negotiate_system_daemon(
            mode,
            mix,
            config.sample_rate,
            period_ms,
            config.latency_frames,
        )?;
        if negotiated.mode == WasapiMode::Shared
            && let Some(limits) = device.engine_period()
        {
            negotiated = align_shared_period(negotiated, limits)?;
        }
        device.open_streams(&negotiated)?;
        let engine_period = frames_for(negotiated.engine_rate, negotiated.period_ms);
        let queue_config = BackendConfig {
            sample_rate: negotiated.engine_rate,
            period_frames: engine_period,
            queue_frames: config.queue_frames.max(engine_period),
            latency_frames: negotiated.latency_frames,
            channels: 2,
        };
        let queue = match QueueBackend::open(&queue_config) {
            Ok(queue) => queue,
            Err(error) => {
                // The streams are already running; do not leak their threads
                // behind a failed queue open.
                device.close();
                return Err(WasapiError::Backend {
                    detail: error.to_string(),
                });
            }
        };
        let mut backend = Self {
            device,
            negotiated,
            engine_latency_frames: config.latency_frames,
            queue,
            actuator: DriftActuator::new(negotiated.period_frames),
            actuator_enabled: false,
            engine_period: engine_period as usize,
            capture: Vec::new(),
            engine: Vec::new(),
            render: Vec::new(),
            capture_resampler: None,
            render_resampler: None,
        };
        backend.install_pipeline();
        Ok(backend)
    }

    /// Build the rate-conversion chain and the drift actuator for the current
    /// negotiation. Called after the streams open, because the render queue's
    /// capacity (and therefore a reachable depth target) is only known then.
    fn install_pipeline(&mut self) {
        let device_period = self.negotiated.period_frames as usize;
        self.engine_period =
            frames_for(self.negotiated.engine_rate, self.negotiated.period_ms) as usize;
        self.capture = vec![0.0; device_period * 2];
        self.engine.clear();
        self.render.clear();
        if self.negotiated.resample && !crate::rate_sabotage() {
            self.capture_resampler = Some(StereoResampler::new(
                self.negotiated.device_rate,
                self.negotiated.engine_rate,
            ));
            self.render_resampler = Some(StereoResampler::new(
                self.negotiated.engine_rate,
                self.negotiated.device_rate,
            ));
        } else {
            self.capture_resampler = None;
            self.render_resampler = None;
        }
        let capacity = self.device.render_capacity_frames();
        self.actuator_enabled = capacity > 0;
        let target = if capacity > 0 {
            (device_period * 2).min(capacity / 2).max(1) as f64
        } else {
            (device_period * 2) as f64
        };
        self.actuator = DriftActuator::with_target(self.negotiated.period_frames, target);
    }

    /// The honored stream configuration.
    #[must_use]
    pub fn negotiated(&self) -> Negotiated {
        self.negotiated
    }

    /// Queue-depth and drift state. The live pump path has no `QueueBackend`
    /// traffic, so the device's own counters are merged in; exactly one side is
    /// non-zero in practice.
    #[must_use]
    pub fn stats(&self) -> WasapiStats {
        let queue = self.queue.stats();
        let device_capacity = self.device.render_capacity_frames();
        WasapiStats {
            negotiated: self.negotiated,
            generation: queue.generation,
            queued_frames: queue.queued_frames.max(self.device.queued_render_frames()),
            capacity_frames: if device_capacity > 0 {
                device_capacity
            } else {
                queue.capacity_frames
            },
            underrun_frames: queue.underrun_frames + self.device.underrun_frames(),
            overrun_frames: queue.overrun_frames + self.device.overrun_frames(),
            drift_ppm: self.actuator.device_ppm(),
            resample_ratio: self.actuator.scale(),
        }
    }

    /// The queue counters without the drift decoration.
    #[must_use]
    pub fn queue_stats(&self) -> QueueStats {
        self.queue.stats()
    }

    /// The default endpoint changed: renegotiate, reopen the streams (with the
    /// resampler when the new rate differs), advance `device_generation`, and
    /// keep control/IPC clients connected (the caller owns those, not this
    /// type). The generation advances even if the reopen fails, because the
    /// old streams are gone.
    pub fn device_changed(&mut self, mix: WasapiFormat, period_ms: u32) -> Result<(), WasapiError> {
        // The engine latency is a property of the processor, not of the old
        // stream; subtracting one period from the old published latency would
        // also carry the old SRC allowance into the new negotiation.
        let engine_latency = if crate::negotiate::sabotage("latency") {
            self.negotiated
                .latency_frames
                .saturating_sub(self.negotiated.period_frames)
        } else {
            self.engine_latency_frames
        };
        let mut negotiated = negotiate_system_daemon(
            self.negotiated.mode,
            mix,
            self.negotiated.engine_rate,
            period_ms,
            engine_latency,
        )?;
        if negotiated.mode == WasapiMode::Shared
            && let Some(limits) = self.device.engine_period()
        {
            negotiated = align_shared_period(negotiated, limits)?;
        }
        self.queue.device_changed(DeviceInfo {
            rate: negotiated.engine_rate,
            period_frames: frames_for(negotiated.engine_rate, negotiated.period_ms),
            latency_frames: negotiated.latency_frames,
            generation: 0,
        });
        self.device.close();
        self.negotiated = negotiated;
        if let Err(error) = self.device.open_streams(&self.negotiated) {
            // The streams are gone; size the pump for the new negotiation so a
            // later pump cannot index the old buffers, then report the failure.
            self.install_pipeline();
            return Err(error);
        }
        self.install_pipeline();
        Ok(())
    }

    /// Observe the queue-backed depth once per period and return the
    /// production scale (the queue-backed daemon path, not the live pump).
    pub fn observe_queue_depth(&mut self) -> f64 {
        let queued = self.queue.queued_frames();
        self.actuator.observe(queued).scale
    }

    /// Re-enumerate the default endpoint after [`WasapiDevice::device_change_pending`]
    /// fired, returning its mix format for [`Self::device_changed`].
    pub fn refresh_device(&mut self) -> Result<WasapiFormat, WasapiError> {
        self.device.refresh()
    }

    /// Run one live device period: capture, resample to the engine rate,
    /// process, resample back to the device rate, render, and steer the drift
    /// correction from the render backlog.
    ///
    /// A starved capture renders one silence period so the endpoint clock keeps
    /// running, and reports `frames == 0`; that is a counted underrun, not an
    /// error. A device change is renegotiated in place before the period.
    pub fn pump_period<P: FrameProcessor + ?Sized>(
        &mut self,
        processor: &mut P,
    ) -> Result<PeriodReport, WasapiError> {
        if self.queue.is_stopped() {
            return Err(WasapiError::Stopped);
        }
        if self.device.device_change_pending() {
            let period_ms = self.negotiated.period_ms;
            let mix = self.device.refresh()?;
            self.device_changed(mix, period_ms)?;
        }
        let update = self.observe_live_depth();
        let period_frames = self.negotiated.period_frames as usize;
        let period_samples = period_frames * 2;
        let frames = self
            .device
            .capture_period(&mut self.capture[..period_samples])?;
        let frames = frames.min(period_frames);
        if frames == 0 {
            self.render.clear();
            self.render.resize(period_samples, 0.0);
            self.device.render_period(&self.render[..period_samples])?;
            let stats = self.stats();
            return Ok(PeriodReport {
                frames: 0,
                engine_frames: 0,
                rendered_frames: period_frames,
                peak_l: 0.0,
                peak_r: 0.0,
                underrun_frames: stats.underrun_frames,
                overrun_frames: stats.overrun_frames,
            });
        }

        // Device rate -> engine rate.
        let engine_frames = match &mut self.capture_resampler {
            Some(resampler) => {
                resampler.process(&self.capture[..frames * 2], frames, &mut self.engine)
            }
            None => {
                self.engine.clear();
                self.engine.extend_from_slice(&self.capture[..frames * 2]);
                frames
            }
        };

        // The processor's capacity is one engine period; a resampled capture
        // block may be one frame longer, so process in bounded chunks.
        if !crate::pump_sabotage() {
            let chunk_samples = self.engine_period.max(1) * 2;
            for chunk in self.engine[..engine_frames * 2].chunks_mut(chunk_samples) {
                let chunk_frames = chunk.len() / 2;
                processor.process(chunk, chunk_frames);
            }
        }

        // Engine rate -> device rate, carrying the drift correction.
        let rendered = match &mut self.render_resampler {
            Some(resampler) => {
                if self.actuator_enabled {
                    resampler.set_trim(1.0 / update.scale);
                } else {
                    resampler.set_trim(1.0);
                }
                resampler.process(
                    &self.engine[..engine_frames * 2],
                    engine_frames,
                    &mut self.render,
                )
            }
            None => {
                self.render.clear();
                self.render
                    .extend_from_slice(&self.engine[..engine_frames * 2]);
                let slip = if self.actuator_enabled {
                    update.slip
                } else {
                    0
                };
                apply_frame_slip(&mut self.render, engine_frames, slip)
            }
        };

        let mut peak_l = 0.0_f32;
        let mut peak_r = 0.0_f32;
        for frame in (0..rendered * 2).step_by(2) {
            peak_l = peak_l.max(self.render[frame].abs());
            peak_r = peak_r.max(self.render[frame + 1].abs());
        }
        self.device.render_period(&self.render[..rendered * 2])?;
        let stats = self.stats();
        Ok(PeriodReport {
            frames,
            engine_frames,
            rendered_frames: rendered,
            peak_l,
            peak_r,
            underrun_frames: stats.underrun_frames,
            overrun_frames: stats.overrun_frames,
        })
    }

    /// Read the live render backlog once per period. Scripted devices expose no
    /// queue, so the actuator stays at its nominal scale and the pump is
    /// bit-exact for them.
    fn observe_live_depth(&mut self) -> DriftUpdate {
        if self.actuator_enabled {
            self.actuator.observe(self.device.queued_render_frames())
        } else {
            DriftUpdate {
                scale: 1.0,
                slip: 0,
                device_ppm: 0.0,
                ratio: 1.0,
            }
        }
    }
}

impl<D: WasapiDevice> AudioBackend for WasapiBackend<D> {
    fn open(config: &BackendConfig) -> Result<Self, BackendError> {
        let device = D::open_default().map_err(BackendError::from)?;
        WasapiBackend::open_with(config, device, WasapiMode::Shared, DEFAULT_PERIOD_MS)
            .map_err(BackendError::from)
    }

    fn device_info(&self) -> DeviceInfo {
        self.queue.device_info()
    }

    fn set_device_listener(&mut self, listener: Option<DeviceListener>) {
        self.queue.set_device_listener(listener);
    }

    fn render_pull(&mut self, out: &mut [f32], frames: usize) -> Result<(), BackendError> {
        self.queue.render_pull(out, frames)
    }

    fn capture_push(&mut self, input: &[f32], frames: usize) -> Result<(), BackendError> {
        self.queue.capture_push(input, frames)
    }

    fn stop(&mut self) {
        self.queue.stop();
        self.device.close();
    }

    fn is_stopped(&self) -> bool {
        self.queue.is_stopped()
    }
}

/// Duplicate (`+1`) or drop (`-1`) one whole frame at the end of a block.
/// The equal-rate drift path uses this when no resampler exists to carry a
/// fractional trim.
fn apply_frame_slip(buffer: &mut Vec<f32>, frames: usize, slip: i32) -> usize {
    match slip {
        1 if frames > 0 => {
            let last = (frames - 1) * 2;
            let (left, right) = (buffer[last], buffer[last + 1]);
            buffer.push(left);
            buffer.push(right);
            frames + 1
        }
        -1 if frames > 1 => {
            buffer.truncate((frames - 1) * 2);
            frames - 1
        }
        _ => frames,
    }
}

impl From<WasapiError> for BackendError {
    fn from(error: WasapiError) -> Self {
        match error {
            WasapiError::DeviceUnavailable { detail } => BackendError::DeviceUnavailable { detail },
            WasapiError::UnsupportedPlatform => BackendError::UnsupportedPlatform,
            WasapiError::RateUnsupported { rate, .. } => BackendError::UnsupportedRate {
                rate,
                supported: Vec::new(),
            },
            WasapiError::Backend { detail } => BackendError::Backend(detail),
            other => BackendError::FormatUnavailable {
                detail: other.to_string(),
            },
        }
    }
}

/// `ABRAS_REQUIRE_WASAPI=1`: a test that needs a real WASAPI device fails hard
/// when the layer cannot open, instead of passing as a named refusal. The
/// default is off so the Linux suite stays green.
#[must_use]
pub fn require_wasapi() -> bool {
    matches!(
        std::env::var("ABRAS_REQUIRE_WASAPI").ok().as_deref(),
        Some("1") | Some("true")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A mock endpoint: no COM, no device, just the facts and the call log.
    struct MockDevice {
        mix: WasapiFormat,
        opened: usize,
        closed: usize,
        limits: Option<EnginePeriod>,
    }

    impl MockDevice {
        fn new(rate: u32) -> Self {
            Self {
                mix: WasapiFormat::f32_stereo(rate),
                opened: 0,
                closed: 0,
                limits: None,
            }
        }

        fn with_limits(rate: u32, limits: EnginePeriod) -> Self {
            let mut device = Self::new(rate);
            device.limits = Some(limits);
            device
        }
    }

    impl WasapiDevice for MockDevice {
        fn open_default() -> Result<Self, WasapiError> {
            Ok(Self::new(48_000))
        }

        fn mix_format(&self) -> WasapiFormat {
            self.mix
        }

        fn engine_period(&self) -> Option<EnginePeriod> {
            self.limits
        }

        fn open_streams(&mut self, _negotiated: &Negotiated) -> Result<(), WasapiError> {
            self.opened += 1;
            Ok(())
        }

        fn close(&mut self) {
            self.closed += 1;
        }
    }

    fn config() -> BackendConfig {
        BackendConfig {
            sample_rate: 48_000,
            period_frames: 480,
            queue_frames: 4_800,
            latency_frames: 721,
            channels: 2,
        }
    }

    /// Microsoft's documented 44.1 kHz example range: default 448 frames,
    /// fundamental 4, min 48, max 448.
    fn docs_44k_limits() -> EnginePeriod {
        EnginePeriod {
            default_frames: 448,
            fundamental_frames: 4,
            min_frames: 48,
            max_frames: 448,
        }
    }

    #[test]
    fn opens_an_equal_rate_shared_stream_and_publishes_latency() {
        let backend =
            WasapiBackend::open_with(&config(), MockDevice::new(48_000), WasapiMode::Shared, 10)
                .unwrap();
        let n = backend.negotiated();
        assert_eq!(n.device_rate, 48_000);
        assert_eq!(n.period_frames, 480);
        assert_eq!(n.latency_frames, 721 + 480);
        assert_eq!(backend.device_info().latency_frames, 721 + 480);
        assert_eq!(backend.device_info().period_frames, 480);
        assert_eq!(backend.stats().generation, 0);
        assert_eq!(backend.stats().resample_ratio, 1.0);
    }

    #[test]
    fn equal_rate_stream_is_bit_exact_through_the_queue() {
        let mut backend =
            WasapiBackend::open_with(&config(), MockDevice::new(48_000), WasapiMode::Shared, 10)
                .unwrap();
        let input: Vec<f32> = (0..960).map(|i| (i as f32) * 0.5 - 240.0).collect();
        backend.capture_push(&input, 480).unwrap();
        let mut out = [0.0_f32; 960];
        backend.render_pull(&mut out, 480).unwrap();
        assert_eq!(out, input[..]);
        assert_eq!(backend.stats().underrun_frames, 0);
        assert_eq!(backend.stats().overrun_frames, 0);
    }

    #[test]
    fn differing_rates_open_with_the_resampler_and_publish_the_latency() {
        let backend =
            WasapiBackend::open_with(&config(), MockDevice::new(44_100), WasapiMode::Shared, 10)
                .unwrap();
        let n = backend.negotiated();
        assert!(n.resample);
        assert_eq!(n.device_rate, 44_100);
        assert_eq!(n.engine_rate, 48_000);
        assert_eq!(n.period_frames, 441);
        assert_eq!(n.latency_frames, 721 + 441 + 441);
        assert_eq!(backend.device_info().latency_frames, 721 + 441 + 441);
        assert_eq!(backend.stats().resample_ratio, 1.0);
        assert_eq!(backend.stats().drift_ppm, 0.0);
        assert_eq!(backend.device.opened, 1);
    }

    #[test]
    fn device_change_advances_generation_reopens_and_notifies() {
        let seen = Arc::new(AtomicU64::new(0));
        let mut backend =
            WasapiBackend::open_with(&config(), MockDevice::new(48_000), WasapiMode::Shared, 10)
                .unwrap();
        let seen_clone = seen.clone();
        backend.set_device_listener(Some(Box::new(move |info| {
            seen_clone.store(info.generation, Ordering::SeqCst);
        })));

        backend
            .device_changed(WasapiFormat::f32_stereo(48_000), 3)
            .unwrap();
        assert_eq!(backend.stats().generation, 1);
        assert_eq!(backend.negotiated().period_frames, 144);
        assert_eq!(backend.device_info().latency_frames, 721 + 144);
        assert_eq!(seen.load(Ordering::SeqCst), 1);
        assert_eq!(backend.device.opened, 2);
        assert_eq!(backend.device.closed, 1);
    }

    #[test]
    fn device_change_to_a_different_rate_reopens_with_the_resampler() {
        let mut backend =
            WasapiBackend::open_with(&config(), MockDevice::new(48_000), WasapiMode::Shared, 10)
                .unwrap();
        backend
            .device_changed(WasapiFormat::f32_stereo(44_100), 10)
            .unwrap();
        assert!(backend.negotiated().resample);
        assert_eq!(backend.negotiated().device_rate, 44_100);
        assert_eq!(backend.negotiated().period_frames, 441);
        assert_eq!(backend.stats().generation, 1);
        assert_eq!(backend.device.closed, 1);
        assert_eq!(backend.device.opened, 2);
    }

    #[test]
    fn stop_closes_the_device_and_refuses_io() {
        let mut backend =
            WasapiBackend::open_with(&config(), MockDevice::new(48_000), WasapiMode::Shared, 10)
                .unwrap();
        backend.stop();
        assert!(backend.is_stopped());
        assert_eq!(backend.device.closed, 1);
        let mut out = [0.0_f32; 960];
        assert_eq!(
            backend.render_pull(&mut out, 480),
            Err(BackendError::Stopped)
        );
    }

    #[test]
    fn platform_device_refusal_is_named_and_require_wasapi_turns_it_hard() {
        // The generic trait path opens a mock as usual.
        let result = <WasapiBackend<MockDevice> as AudioBackend>::open(&config());
        assert!(result.is_ok());

        // Linux has no WASAPI and names UnsupportedPlatform. On Windows the
        // real COM layer opens the default endpoint; a host without one (an
        // audio-less runner) names DeviceUnavailable, and an endpoint whose
        // mix rate differs from the 48 kHz config is the named
        // FormatUnavailable refusal. `ABRAS_REQUIRE_WASAPI=1` (the host-gated
        // contract) makes any of those a hard failure.
        let real = <WasapiBackend<PlatformDevice> as AudioBackend>::open(&config());
        match real {
            Ok(_) => {}
            Err(error) => {
                if require_wasapi() {
                    panic!(
                        "ABRAS_REQUIRE_WASAPI=1 but the WASAPI device layer is unavailable: {error}"
                    );
                }
                #[cfg(not(windows))]
                assert_eq!(error, BackendError::UnsupportedPlatform);
                #[cfg(windows)]
                assert!(
                    matches!(
                        error,
                        BackendError::DeviceUnavailable { .. }
                            | BackendError::FormatUnavailable { .. }
                    ),
                    "expected a named refusal from the Windows device layer, got: {error}"
                );
            }
        }
    }

    #[test]
    fn queue_depth_observation_publishes_drift_state() {
        let mut backend =
            WasapiBackend::open_with(&config(), MockDevice::new(48_000), WasapiMode::Shared, 10)
                .unwrap();
        let target = backend.actuator.target_frames() as usize;
        let input = vec![0.0_f32; target * 2];
        backend.capture_push(&input, target).unwrap();
        assert_eq!(backend.observe_queue_depth(), 1.0);
        assert_eq!(backend.stats().drift_ppm, 0.0);
    }

    #[test]
    fn the_negotiated_period_is_aligned_to_the_engine_range() {
        let backend = WasapiBackend::open_with(
            &config(),
            MockDevice::with_limits(44_100, docs_44k_limits()),
            WasapiMode::Shared,
            10,
        )
        .unwrap();
        let n = backend.negotiated();
        assert_eq!(n.period_frames, 440);
        assert_eq!(n.latency_frames, 721 + 440 + 440);
        assert!(n.resample);
        // The pump buffers are sized from the aligned device period, not the
        // unaligned 441 the rate arithmetic produced.
        assert_eq!(backend.capture.len(), 440 * 2);
        assert_eq!(backend.device.opened, 1);
    }

    #[test]
    fn a_device_change_to_an_equal_rate_drops_the_src_allowance_from_the_latency() {
        let mut backend =
            WasapiBackend::open_with(&config(), MockDevice::new(44_100), WasapiMode::Shared, 10)
                .unwrap();
        assert_eq!(backend.negotiated().latency_frames, 721 + 441 + 441);
        backend
            .device_changed(WasapiFormat::f32_stereo(48_000), 10)
            .unwrap();
        assert_eq!(backend.negotiated().period_frames, 480);
        assert!(!backend.negotiated().resample);
        assert_eq!(backend.device_info().latency_frames, 721 + 480);
    }

    #[test]
    fn exclusive_is_refused_for_the_loopback_daemon() {
        let refused = WasapiBackend::open_with(
            &config(),
            MockDevice::new(48_000),
            WasapiMode::Exclusive,
            10,
        );
        assert!(matches!(
            refused,
            Err(WasapiError::ExclusiveLoopbackUnsupported)
        ));
    }
}
