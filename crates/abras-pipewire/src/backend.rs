//! The Linux backend's implementation of [`abras_daemon_core::backend::AudioBackend`].
//!
//! The live PipeWire graph is built by [`crate::run::connect`]: an `Audio/Sink`
//! capture stream, the renderer, and a playback stream, connected by a
//! [`StereoRing`]. This module exposes that same queue/device contract through
//! the core trait so the engine loop and the relay path have one backend
//! boundary to drive, and so the Linux side is tested through exactly the
//! signatures `abras-wasapi` implements.
//!
//! Behavior is unchanged: the graph still owns its callbacks, and this adapter
//! delegates the queue, overrun/underrun counters, device generation and stop
//! refusal to [`QueueBackend`], the same implementation the WASAPI path uses.

use abras_daemon_core::backend::{
    AudioBackend, BackendConfig, BackendError, DeviceInfo, DeviceListener, QueueBackend, QueueStats,
};
use abras_daemon_core::config::SinkConfig;

/// The Linux (PipeWire) backend handle.
pub struct PipeWireBackend {
    queue: QueueBackend,
}

impl PipeWireBackend {
    /// Open from the daemon's sink configuration: the sink rate and quantum
    /// fix the period, the ring capacity is the configured queue, and the
    /// device latency is the graph's published fraction of a quantum.
    pub fn open_for_sink(cfg: &SinkConfig) -> Result<Self, BackendError> {
        let config = BackendConfig {
            sample_rate: cfg.sample_rate,
            period_frames: cfg.quantum,
            queue_frames: u32::try_from(cfg.ring_capacity_frames()).unwrap_or(u32::MAX),
            latency_frames: cfg.quantum,
            channels: 2,
        };
        Self::open(&config)
    }

    /// Queue-depth counters for `relay_stats` and the `state` snapshot.
    #[must_use]
    pub fn stats(&self) -> QueueStats {
        self.queue.stats()
    }

    /// A default-device change reopened the graph: advance the generation and
    /// notify the control plane.
    pub fn device_changed(&mut self, info: DeviceInfo) {
        self.queue.device_changed(info);
    }
}

impl AudioBackend for PipeWireBackend {
    fn open(config: &BackendConfig) -> Result<Self, BackendError> {
        Ok(Self {
            queue: QueueBackend::open(config)?,
        })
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
    }

    fn is_stopped(&self) -> bool {
        self.queue.is_stopped()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend() -> PipeWireBackend {
        PipeWireBackend::open_for_sink(&SinkConfig::default()).unwrap()
    }

    #[test]
    fn opens_from_the_sink_configuration() {
        let cfg = SinkConfig::default();
        let backend = backend();
        assert_eq!(backend.device_info().rate, cfg.sample_rate);
        assert_eq!(backend.device_info().period_frames, cfg.quantum);
        assert_eq!(backend.stats().capacity_frames, cfg.ring_capacity_frames());
    }

    #[test]
    fn render_pull_and_capture_push_delegate_to_the_core_queue() {
        let mut backend = backend();
        let frames = 64;
        let input: Vec<f32> = (0..frames * 2).map(|i| i as f32).collect();
        backend.capture_push(&input, frames).unwrap();
        let mut out = [0.0_f32; 128];
        backend.render_pull(&mut out, frames).unwrap();
        assert_eq!(out, input[..]);
        assert_eq!(backend.stats().underrun_frames, 0);
    }

    #[test]
    fn stop_is_visible_through_the_trait() {
        let mut backend = backend();
        backend.stop();
        assert!(backend.is_stopped());
        let mut out = [0.0_f32; 128];
        assert_eq!(
            backend.render_pull(&mut out, 64),
            Err(BackendError::Stopped)
        );
    }
}
