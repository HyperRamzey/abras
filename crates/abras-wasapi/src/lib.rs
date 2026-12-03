//! # abras-wasapi
//!
//! The Windows system-daemon backend (design §4.2): WASAPI loopback capture of
//! the default render device → the shared engine → WASAPI render to headphones.
//!
//! * [`negotiate`] — shared/exclusive mode rules, the 3–20 ms period clamp,
//!   device-vs-engine rate reporting, and the published latency arithmetic.
//! * [`resample`] — the streaming stereo Kaiser-windowed-sinc rate converter
//!   (48 kHz <-> 44.1 kHz THD+N at or below -116 dB, 23.9 kHz rejected by
//!   -103 dB) with a drift trim.
//! * [`drift`] — the PI controller on render-queue depth (500 ppm tracked with
//!   sub-millisecond depth error over 30 simulated minutes) and the actuator
//!   that turns its ratio into a slew-limited production scale (±100 ppm per
//!   device period) or a whole-frame slip.
//! * [`backend`] — [`backend::WasapiBackend`], which implements the core
//!   [`abras_daemon_core::backend::AudioBackend`] over a [`backend::WasapiDevice`]
//!   boundary; the OS device is a trait so the state machine is testable
//!   without audio hardware. The pump resamples device↔engine whenever the
//!   mix rate differs and carries the drift correction.
//! * [`processor`] — the in-place block transform: [`processor::Bypass`] for the
//!   exact pass-through and [`processor::PlusProcessor`] for the product path.
//! * [`engine`] — [`engine::run`], the live period pump shared by the daemon
//!   and its scripted-device tests.
//! * [`platform`] — the OS device layer. On Windows it is the COM
//!   implementation (`IAudioClient3`, `IAudioRenderClient`,
//!   `IAudioCaptureClient`, `IMMNotificationClient`); on other hosts
//!   [`platform::PlatformDevice`] is the named refusal
//!   ([`negotiate::WasapiError::UnsupportedPlatform`]). Every `unsafe`
//!   expression in the crate lives in `platform.rs`.
//!
//! There is no silent fallback: a device that cannot be opened fails with a
//! named error, and `ABRAS_REQUIRE_WASAPI=1` turns that into a hard test failure
//! rather than a skip.

#![deny(unsafe_code)]

pub mod backend;
/// The control/relay surface is Unix-domain until the shared crate grows a
/// named-pipe transport; the audio path itself is platform-neutral.
#[cfg(unix)]
pub mod daemon;
pub mod drift;
pub mod engine;
pub mod negotiate;
pub mod platform;
pub mod processor;
pub mod resample;

/// Scripted devices shared by the engine and daemon tests.
#[cfg(test)]
pub(crate) mod test_support;

/// The period pump's test-only sabotage switches are defined with the engine;
/// `backend::pump_period` refers to them as `crate::pump_sabotage` and
/// `crate::rate_sabotage`.
pub(crate) use engine::{pump_sabotage, rate_sabotage};

pub use backend::{PeriodReport, WasapiBackend, WasapiDevice, WasapiStats, require_wasapi};
pub use drift::{DriftActuator, DriftController, DriftUpdate};
pub use engine::{EngineStats, run};
pub use negotiate::{
    DEFAULT_PERIOD_MS, EnginePeriod, MAX_PERIOD_MS, MIN_PERIOD_MS, Negotiated, WasapiError,
    WasapiFormat, WasapiMode, align_shared_period, negotiate, negotiate_system_daemon,
};
pub use platform::PlatformDevice;
pub use processor::{Bypass, FrameProcessor, PlusProcessor};
pub use resample::StereoResampler;
