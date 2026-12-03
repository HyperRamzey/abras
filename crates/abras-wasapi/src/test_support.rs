//! Shared scripted device for the engine and daemon tests. Compiled only in
//! test builds; it never reaches the daemon binary.

use std::sync::{Arc, Mutex};

use crate::backend::{WasapiBackend, WasapiDevice};
use crate::negotiate::{Negotiated, WasapiError, WasapiFormat, WasapiMode};
use crate::processor::FrameProcessor;
use abras_daemon_core::backend::BackendConfig;

/// A device that yields `periods` whole periods of a constant stereo signal,
/// then starves. Every rendered sample is recorded.
pub struct ScriptedDevice {
    mix: WasapiFormat,
    period_frames: usize,
    remaining: usize,
    rendered: Arc<Mutex<Vec<f32>>>,
    pub opened: usize,
    pub closed: usize,
    pub pending: bool,
    pub refresh_mix: Option<WasapiFormat>,
    /// Render-queue capacity; `0` (the default) keeps the drift actuator off.
    pub render_capacity: usize,
    /// What `queued_render_frames` reports; the pump reads it once per period.
    pub queued: usize,
}

impl ScriptedDevice {
    #[must_use]
    pub fn new(periods: usize) -> (Self, Arc<Mutex<Vec<f32>>>) {
        let rendered = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                mix: WasapiFormat::f32_stereo(48_000),
                period_frames: 0,
                remaining: periods,
                rendered: rendered.clone(),
                opened: 0,
                closed: 0,
                pending: false,
                refresh_mix: None,
                render_capacity: 0,
                queued: 0,
            },
            rendered,
        )
    }

    /// A device whose mix rate differs from the engine's 48 kHz.
    #[must_use]
    pub fn at_rate(rate: u32, periods: usize) -> (Self, Arc<Mutex<Vec<f32>>>) {
        let (mut device, rendered) = Self::new(periods);
        device.mix = WasapiFormat::f32_stereo(rate);
        (device, rendered)
    }
}

impl WasapiDevice for ScriptedDevice {
    fn open_default() -> Result<Self, WasapiError> {
        Err(WasapiError::UnsupportedPlatform)
    }

    fn mix_format(&self) -> WasapiFormat {
        self.mix
    }

    fn open_streams(&mut self, negotiated: &Negotiated) -> Result<(), WasapiError> {
        self.opened += 1;
        self.period_frames = negotiated.period_frames as usize;
        Ok(())
    }

    fn close(&mut self) {
        self.closed += 1;
    }

    fn capture_period(&mut self, out: &mut [f32]) -> Result<usize, WasapiError> {
        if self.remaining == 0 {
            return Ok(0);
        }
        self.remaining -= 1;
        let frames = self.period_frames.min(out.len() / 2);
        for frame in 0..frames {
            out[frame * 2] = 0.25;
            out[frame * 2 + 1] = -0.25;
        }
        Ok(frames)
    }

    fn render_period(&mut self, input: &[f32]) -> Result<(), WasapiError> {
        self.rendered
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .extend_from_slice(input);
        Ok(())
    }

    fn queued_render_frames(&self) -> usize {
        self.queued
    }

    fn render_capacity_frames(&self) -> usize {
        self.render_capacity
    }

    fn device_change_pending(&mut self) -> bool {
        self.pending
    }

    fn refresh(&mut self) -> Result<WasapiFormat, WasapiError> {
        self.pending = false;
        if let Some(mix) = self.refresh_mix.take() {
            self.mix = mix;
        }
        Ok(self.mix)
    }
}

/// Halves every sample, so a test can see whether the processor ran.
pub struct Half;

impl FrameProcessor for Half {
    fn process(&mut self, buffer: &mut [f32], frames: usize) {
        for sample in &mut buffer[..frames * 2] {
            *sample *= 0.5;
        }
    }
}

#[must_use]
pub fn config() -> BackendConfig {
    BackendConfig {
        sample_rate: 48_000,
        period_frames: 480,
        queue_frames: 4_800,
        latency_frames: 721,
        channels: 2,
    }
}

pub fn open(device: ScriptedDevice) -> WasapiBackend<ScriptedDevice> {
    WasapiBackend::open_with(&config(), device, WasapiMode::Shared, 10).unwrap()
}
