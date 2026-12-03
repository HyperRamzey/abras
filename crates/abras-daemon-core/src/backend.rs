//! The device-backend boundary.
//!
//! The daemon core owns the queue, the counters and the device snapshot; a
//! platform crate owns the device and implements [`AudioBackend`]. The engine
//! loop therefore never names PipeWire, WASAPI, or any other API — it only
//! pushes captured frames and pulls render frames through this trait.
//!
//! [`QueueBackend`] is the reference implementation: a [`StereoRing`] plus a
//! [`DeviceInfo`] snapshot, listener notification on a device change, and the
//! named refusals. Platform backends delegate their ring/device bookkeeping to
//! it (composition, not inheritance) so the counters and the generation rule
//! cannot drift between Linux and Windows.

use crate::ring::StereoRing;
use thiserror::Error;

/// Lowest sample rate a backend may be configured with.
pub const MIN_RATE: u32 = 8_000;
/// Highest sample rate a backend may be configured with.
pub const MAX_RATE: u32 = 384_000;

/// `ABRAS_SABOTAGE_DAEMON_BACKEND=1`: skip the device-generation bump and
/// remove one from the underrun count a short pull just added, so the
/// delegation tests go red. Test-only: production compiles the read out.
#[cfg(test)]
fn backend_sabotage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_DAEMON_BACKEND")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn backend_sabotage() -> bool {
    false
}

/// What the configured backend hands the engine at open time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendConfig {
    /// Engine rate in Hz. The backend builds the device stream at this rate or
    /// refuses with [`BackendError::UnsupportedRate`].
    pub sample_rate: u32,
    /// One device period in frames (10 ms default on the system paths).
    pub period_frames: u32,
    /// Render-queue capacity in frames.
    pub queue_frames: u32,
    /// Published capture-to-output latency in frames: engine latency + any
    /// resampler + the device period. This is the number the relay handshake
    /// reports, so it must be computed by the backend that knows its device.
    pub latency_frames: u32,
    /// Interleaved channel count of the engine-facing queue.
    pub channels: u16,
}

impl BackendConfig {
    /// The stereo, 48 kHz, 1024-frame defaults the daemon has always used.
    #[must_use]
    pub fn stereo_defaults() -> Self {
        Self {
            sample_rate: crate::config::DEFAULT_SAMPLE_RATE,
            period_frames: crate::config::DEFAULT_QUANTUM,
            queue_frames: crate::config::DEFAULT_QUANTUM * crate::config::RING_QUANTA as u32,
            latency_frames: crate::config::DEFAULT_QUANTUM,
            channels: 2,
        }
    }

    /// Refuse a configuration the queue cannot honour.
    pub fn validate(&self) -> Result<(), BackendError> {
        if !(MIN_RATE..=MAX_RATE).contains(&self.sample_rate) {
            return Err(BackendError::UnsupportedRate {
                rate: self.sample_rate,
                supported: Vec::new(),
            });
        }
        if self.period_frames == 0 || self.queue_frames < self.period_frames {
            return Err(BackendError::InvalidPeriod {
                period_frames: self.period_frames,
                queue_frames: self.queue_frames,
            });
        }
        if self.channels != 2 {
            return Err(BackendError::UnsupportedChannels {
                channels: self.channels,
            });
        }
        Ok(())
    }
}

/// The device facts the engine publishes in `state` and the relay handshake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub rate: u32,
    pub period_frames: u32,
    pub latency_frames: u32,
    /// Incremented on every successful reopen (default-device change).
    pub generation: u64,
}

/// A named backend refusal. There is no silent fallback: a missing device, an
/// unsupported rate, or an absent platform implementation is an error the
/// caller reports and exits on.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BackendError {
    #[error("no audio backend is implemented for this platform")]
    UnsupportedPlatform,
    #[error("sample rate {rate} Hz is not supported by this backend")]
    UnsupportedRate { rate: u32, supported: Vec<u32> },
    #[error("device period {period_frames} frames is invalid for a {queue_frames}-frame queue")]
    InvalidPeriod {
        period_frames: u32,
        queue_frames: u32,
    },
    #[error("the engine queue is stereo; {channels} channels were requested")]
    UnsupportedChannels { channels: u16 },
    #[error("the audio device is unavailable: {detail}")]
    DeviceUnavailable { detail: String },
    #[error("the device format is unsupported: {detail}")]
    FormatUnavailable { detail: String },
    #[error("audio backend is stopped")]
    Stopped,
    #[error("{0}")]
    Backend(String),
}

/// Called when the default device changes and the backend reopens its streams.
pub type DeviceListener = Box<dyn Fn(DeviceInfo) + Send + Sync>;

/// One platform audio backend.
///
/// The signatures are the design contract: `open` builds the streams,
/// `device_info` reports the negotiated facts, `set_device_listener` installs
/// the default-device callback, `render_pull` fills an interleaved stereo
/// block, `capture_push` queues captured frames, and `stop` closes the streams.
pub trait AudioBackend {
    /// Build the device streams. A missing or incompatible device is a named
    /// error, never a silent host fallback.
    fn open(config: &BackendConfig) -> Result<Self, BackendError>
    where
        Self: Sized;

    /// The currently open device's facts.
    fn device_info(&self) -> DeviceInfo;

    /// Install (or clear) the default-device-change callback.
    fn set_device_listener(&mut self, listener: Option<DeviceListener>);

    /// Fill `out[..frames * 2]` with interleaved stereo. A short queue is
    /// zero-filled and counted by the backend.
    fn render_pull(&mut self, out: &mut [f32], frames: usize) -> Result<(), BackendError>;

    /// Queue `input[..frames * 2]` interleaved stereo frames.
    fn capture_push(&mut self, input: &[f32], frames: usize) -> Result<(), BackendError>;

    /// Close the streams. Further pulls/pushes return [`BackendError::Stopped`].
    fn stop(&mut self);

    /// `true` once [`AudioBackend::stop`] has run.
    fn is_stopped(&self) -> bool;
}

/// Queue-depth counters published by a backend and the relay stats event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueStats {
    pub queued_frames: usize,
    pub capacity_frames: usize,
    pub overrun_frames: u64,
    pub underrun_frames: u64,
    pub generation: u64,
}

/// A backend body that owns the engine-side queue and device snapshot.
///
/// Platform crates construct it in their `open`, forward `render_pull` /
/// `capture_push` / `stop` to it, and call [`QueueBackend::device_changed`]
/// from their device-change callback. The queue and the generation rule are
/// therefore identical on every platform.
pub struct QueueBackend {
    config: BackendConfig,
    info: DeviceInfo,
    ring: StereoRing,
    listener: Option<DeviceListener>,
    stopped: bool,
}

impl QueueBackend {
    /// Build the queue for a validated configuration.
    pub fn open(config: &BackendConfig) -> Result<Self, BackendError> {
        config.validate()?;
        Ok(Self {
            config: *config,
            info: DeviceInfo {
                rate: config.sample_rate,
                period_frames: config.period_frames,
                latency_frames: config.latency_frames,
                generation: 0,
            },
            ring: StereoRing::new(config.queue_frames as usize),
            listener: None,
            stopped: false,
        })
    }

    /// The validated configuration this backend was built with.
    #[must_use]
    pub fn config(&self) -> BackendConfig {
        self.config
    }

    /// Frames currently queued for the render side.
    #[must_use]
    pub fn queued_frames(&self) -> usize {
        self.ring.available_frames()
    }

    /// Queue capacity in frames.
    #[must_use]
    pub fn capacity_frames(&self) -> usize {
        self.ring.capacity_frames()
    }

    /// Queue-depth counters for `relay_stats`.
    #[must_use]
    pub fn stats(&self) -> QueueStats {
        QueueStats {
            queued_frames: self.ring.available_frames(),
            capacity_frames: self.ring.capacity_frames(),
            overrun_frames: self.ring.overrun_frames,
            underrun_frames: self.ring.underrun_frames,
            generation: self.info.generation,
        }
    }

    /// A default-device change reopened the streams: advance the generation
    /// and notify the control plane. `info` must describe the new device.
    pub fn device_changed(&mut self, info: DeviceInfo) {
        let generation = if backend_sabotage() {
            self.info.generation
        } else {
            self.info.generation.saturating_add(1)
        };
        self.info = DeviceInfo { generation, ..info };
        if let Some(listener) = &self.listener {
            listener(self.info);
        }
    }

    fn check_running(&self) -> Result<(), BackendError> {
        if self.stopped {
            Err(BackendError::Stopped)
        } else {
            Ok(())
        }
    }
}

impl AudioBackend for QueueBackend {
    fn open(config: &BackendConfig) -> Result<Self, BackendError> {
        QueueBackend::open(config)
    }

    fn device_info(&self) -> DeviceInfo {
        self.info
    }

    fn set_device_listener(&mut self, listener: Option<DeviceListener>) {
        self.listener = listener;
    }

    fn render_pull(&mut self, out: &mut [f32], frames: usize) -> Result<(), BackendError> {
        self.check_running()?;
        if frames == 0 {
            return Ok(());
        }
        let samples = frames * 2;
        if out.len() < samples {
            return Err(BackendError::Backend(format!(
                "render_pull needs {samples} interleaved samples, got {}",
                out.len()
            )));
        }
        let pulled = self.ring.pop_interleaved(&mut out[..samples]);
        if backend_sabotage() && pulled < frames {
            // Restore the pre-fix behaviour: a short pull is not counted.
            self.ring.underrun_frames = self.ring.underrun_frames.saturating_sub(1);
        }
        Ok(())
    }

    fn capture_push(&mut self, input: &[f32], frames: usize) -> Result<(), BackendError> {
        self.check_running()?;
        if frames == 0 {
            return Ok(());
        }
        let samples = frames * 2;
        if input.len() < samples {
            return Err(BackendError::Backend(format!(
                "capture_push needs {samples} interleaved samples, got {}",
                input.len()
            )));
        }
        self.ring.push_interleaved(&input[..samples]);
        Ok(())
    }

    fn stop(&mut self) {
        self.stopped = true;
    }

    fn is_stopped(&self) -> bool {
        self.stopped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> BackendConfig {
        BackendConfig {
            sample_rate: 48_000,
            period_frames: 480,
            queue_frames: 4_800,
            latency_frames: 960,
            channels: 2,
        }
    }

    #[test]
    fn queue_backend_delegates_push_pull_without_loss() {
        let mut backend = QueueBackend::open(&config()).unwrap();
        assert_eq!(backend.device_info().period_frames, 480);
        assert_eq!(backend.device_info().latency_frames, 960);

        let input: Vec<f32> = (0..960).map(|i| (i as f32) * 0.25).collect();
        backend.capture_push(&input, 480).unwrap();
        assert_eq!(backend.queued_frames(), 480);

        let mut out = [0.0_f32; 960];
        backend.render_pull(&mut out, 480).unwrap();
        assert_eq!(out, input[..960]);
        assert_eq!(backend.stats().underrun_frames, 0);
        assert_eq!(backend.stats().overrun_frames, 0);
    }

    #[test]
    fn short_pull_is_zero_filled_and_counted() {
        let mut backend = QueueBackend::open(&config()).unwrap();
        let mut out = [9.0_f32; 960];
        backend.render_pull(&mut out, 480).unwrap();
        assert!(out.iter().all(|&x| x == 0.0));
        assert_eq!(backend.stats().underrun_frames, 480);
    }

    /// The buffer contract is a named refusal, not a partial read: a slice
    /// shorter than `frames * 2` moves no counters, and a zero-frame call is
    /// a no-op rather than an error.
    #[test]
    fn short_buffers_are_named_refusals_and_move_no_counters() {
        let mut backend = QueueBackend::open(&config()).unwrap();
        assert!(matches!(
            backend.render_pull(&mut [0.0; 3], 2),
            Err(BackendError::Backend(_))
        ));
        assert!(matches!(
            backend.capture_push(&[0.0; 3], 2),
            Err(BackendError::Backend(_))
        ));
        let stats = backend.stats();
        assert_eq!(stats.underrun_frames, 0);
        assert_eq!(stats.overrun_frames, 0);
        assert_eq!(stats.queued_frames, 0);
        backend.render_pull(&mut [], 0).unwrap();
        backend.capture_push(&[], 0).unwrap();
    }

    #[test]
    fn overrun_keeps_the_newest_frames_and_counts_the_loss() {
        let mut backend = QueueBackend::open(&config()).unwrap();
        let input: Vec<f32> = (0..(4_802 * 2)).map(|i| i as f32).collect();
        backend.capture_push(&input, 4_802).unwrap();
        assert_eq!(backend.stats().overrun_frames, 2);
        assert_eq!(backend.queued_frames(), 4_800);
    }

    /// The generation bump is what a default-device change publishes; a
    /// passive reopen must never look like the same device to a host.
    /// Sabotage: `ABRAS_SABOTAGE_DAEMON_BACKEND=1` disables the bump and this
    /// test goes red.
    #[test]
    fn device_change_advances_generation_and_notifies() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        let seen = Arc::new(AtomicU64::new(0));
        let mut backend = QueueBackend::open(&config()).unwrap();
        let seen_clone = seen.clone();
        backend.set_device_listener(Some(Box::new(move |info| {
            seen_clone.store(info.generation, Ordering::SeqCst);
        })));
        backend.device_changed(DeviceInfo {
            rate: 44_100,
            period_frames: 441,
            latency_frames: 882,
            generation: 0,
        });
        assert_eq!(backend.device_info().generation, 1);
        assert_eq!(backend.device_info().rate, 44_100);
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn stop_refuses_further_io() {
        let mut backend = QueueBackend::open(&config()).unwrap();
        backend.stop();
        assert!(backend.is_stopped());
        let mut out = [0.0_f32; 960];
        assert_eq!(
            backend.render_pull(&mut out, 480),
            Err(BackendError::Stopped)
        );
        assert_eq!(backend.capture_push(&out, 480), Err(BackendError::Stopped));
    }

    #[test]
    fn invalid_configurations_are_named_refusals() {
        let mut bad = config();
        bad.sample_rate = 7_999;
        assert!(matches!(
            QueueBackend::open(&bad),
            Err(BackendError::UnsupportedRate { .. })
        ));
        let mut bad = config();
        bad.period_frames = 5_000;
        assert!(matches!(
            QueueBackend::open(&bad),
            Err(BackendError::InvalidPeriod { .. })
        ));
        let mut bad = config();
        bad.channels = 6;
        assert!(matches!(
            QueueBackend::open(&bad),
            Err(BackendError::UnsupportedChannels { channels: 6 })
        ));
    }

    /// A generic engine loop drives only the trait; this is the delegation
    /// contract every platform backend is tested through.
    #[test]
    fn engine_loop_drives_any_audio_backend() {
        fn drive(backend: &mut dyn AudioBackend, blocks: usize, frames: usize) -> Vec<f32> {
            let mut capture = vec![0.0_f32; frames * 2];
            let mut render = vec![0.0_f32; frames * 2];
            let mut output = Vec::new();
            for block in 0..blocks {
                for i in 0..frames {
                    capture[i * 2] = (block * frames + i) as f32;
                    capture[i * 2 + 1] = -((block * frames + i) as f32);
                }
                backend.capture_push(&capture, frames).unwrap();
                backend.render_pull(&mut render, frames).unwrap();
                output.extend_from_slice(&render);
            }
            output
        }

        let mut backend = QueueBackend::open(&config()).unwrap();
        let out = drive(&mut backend, 4, 480);
        assert_eq!(out.len(), 4 * 480 * 2);
        for frame in 0..(4 * 480) {
            assert_eq!(out[frame * 2], frame as f32);
            assert_eq!(out[frame * 2 + 1], -(frame as f32));
        }
        assert_eq!(backend.stats().underrun_frames, 0);
    }
}
