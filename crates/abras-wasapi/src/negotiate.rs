//! WASAPI stream negotiation (design §4.2/§4.4).
//!
//! The device clock is master for the system path, so the device's mix format
//! fixes the stream rate. Shared mode may then run the engine at a different
//! rate and resample (reported, never hidden); exclusive mode is refused
//! without a float32 format at the engine rate, and refused outright for the
//! system daemon because its loopback capture is shared-mode only. The device
//! period is clamped to 3–20 ms, aligned to the engine's reported fundamental
//! period when the device layer reports it, and one period is part of the
//! published latency.

use abras_daemon_core::backend::{MAX_RATE, MIN_RATE};
use thiserror::Error;

/// Shortest configurable device period.
pub const MIN_PERIOD_MS: u32 = 3;
/// Longest configurable device period.
pub const MAX_PERIOD_MS: u32 = 20;
/// Default device period (10 ms).
pub const DEFAULT_PERIOD_MS: u32 = 10;

/// `ABRAS_SABOTAGE_WASAPI_PERIOD=1`: skip the 3–20 ms clamp so
/// `period_is_clamped_to_the_supported_window` goes red. Test-only.
#[cfg(test)]
fn period_sabotage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_WASAPI_PERIOD")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn period_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_WASAPI_NEGOTIATE=align|exclusive|latency|quantum`:
/// selects one negotiation invariant to disable so its test goes red.
/// Test-only; the release twin is always false.
#[cfg(test)]
pub(crate) fn sabotage(which: &str) -> bool {
    std::env::var("ABRAS_SABOTAGE_WASAPI_NEGOTIATE")
        .ok()
        .as_deref()
        == Some(which)
}

#[cfg(not(test))]
#[inline]
pub(crate) fn sabotage(_which: &str) -> bool {
    false
}

/// WASAPI stream mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasapiMode {
    /// Shared mode: the device mix format is authoritative.
    Shared,
    /// Exclusive mode, opt-in: the engine's float32 format must match the
    /// device exactly or the open is refused.
    Exclusive,
}

/// A WASAPI device format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasapiFormat {
    pub rate: u32,
    pub channels: u16,
    pub bits: u16,
    /// `true` for `WAVE_FORMAT_EXTENSIBLE` float32; `false` for integer PCM.
    pub float: bool,
}

impl WasapiFormat {
    /// The mix format of a typical default endpoint.
    #[must_use]
    pub fn f32_stereo(rate: u32) -> Self {
        Self {
            rate,
            channels: 2,
            bits: 32,
            float: true,
        }
    }

    fn is_engine_compatible(&self) -> bool {
        self.float && self.bits == 32 && self.channels == 2
    }
}

/// The shared-mode engine period range
/// `IAudioClient3::GetSharedModeEnginePeriod` reports for a format: the allowed
/// periodicity is `[min_frames, max_frames]` in integral multiples of
/// `fundamental_frames`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnginePeriod {
    pub default_frames: u32,
    pub fundamental_frames: u32,
    pub min_frames: u32,
    pub max_frames: u32,
}

impl EnginePeriod {
    /// The nearest valid period to `requested`: clamped into `[min, max]` and
    /// rounded to an integral multiple of the fundamental period. `None` when
    /// the range contains no multiple (a driver invariant violation), which the
    /// caller reports instead of guessing a period `InitializeSharedAudioStream`
    /// would refuse with `AUDCLNT_E_INVALID_DEVICE_PERIOD`.
    #[must_use]
    pub fn align(&self, requested: u32) -> Option<u32> {
        let fundamental = self.fundamental_frames;
        if fundamental == 0 || self.min_frames == 0 || self.min_frames > self.max_frames {
            return None;
        }
        if sabotage("align") {
            return Some(requested);
        }
        let fundamental = u64::from(fundamental);
        let low = u64::from(self.min_frames).div_ceil(fundamental) * fundamental;
        let high = (u64::from(self.max_frames) / fundamental) * fundamental;
        if low > high {
            return None;
        }
        let clamped = u64::from(requested).clamp(low, high);
        let steps = (clamped + fundamental / 2) / fundamental;
        let aligned = (steps * fundamental).clamp(low, high);
        u32::try_from(aligned).ok()
    }
}

/// The honored stream configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Negotiated {
    pub mode: WasapiMode,
    /// The device mix rate (the clock master).
    pub device_rate: u32,
    /// The rate the engine is built at.
    pub engine_rate: u32,
    /// The clamped device period in milliseconds.
    pub period_ms: u32,
    /// The device period in frames (the event-driven callback interval).
    pub period_frames: u32,
    /// `true` when device and engine rates differ and the async resampler is
    /// in the chain. Published, never hidden.
    pub resample: bool,
    /// Engine latency + one resampler period (when resampling) + one device
    /// period. This is the number `relay_hello` and the PCM handshake report.
    pub latency_frames: u32,
}

impl Negotiated {
    /// Device frames per engine frame, 1.0 when the rates match.
    #[must_use]
    pub fn resample_ratio(&self) -> f64 {
        f64::from(self.device_rate) / f64::from(self.engine_rate)
    }

    /// Device frames the engine period occupies at the engine rate. The control
    /// and relay state publish this as the quantum, so `quantum / sample_rate`
    /// is the engine period even when the endpoint runs at another rate.
    #[must_use]
    pub fn engine_period_frames(&self) -> u32 {
        if sabotage("quantum") {
            return self.period_frames;
        }
        frames_for(self.engine_rate, self.period_ms)
    }
}

/// A named negotiation refusal.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum WasapiError {
    #[error("no WASAPI device is available: {detail}")]
    DeviceUnavailable { detail: String },
    #[error("WASAPI is not available on this platform")]
    UnsupportedPlatform,
    #[error("the WASAPI streams are stopped")]
    Stopped,
    #[error("engine rate {rate} Hz is outside {min}..={max} Hz")]
    RateUnsupported { rate: u32, min: u32, max: u32 },
    #[error("the device mix format is not float32 stereo: {detail}")]
    MixFormatUnsupported { detail: String },
    #[error(
        "exclusive mode needs a float32 device format at the engine rate {engine_rate} Hz (device {device_rate} Hz)"
    )]
    ExclusiveFormatUnsupported { engine_rate: u32, device_rate: u32 },
    #[error(
        "the shared-mode engine period range {min_frames}..={max_frames} frames (fundamental {fundamental_frames}) admits no period for the negotiated {requested} frames"
    )]
    EnginePeriodUnsupported {
        requested: u32,
        fundamental_frames: u32,
        min_frames: u32,
        max_frames: u32,
    },
    #[error(
        "exclusive mode cannot serve the system daemon: loopback capture is shared-mode only on the render endpoint; use shared mode"
    )]
    ExclusiveLoopbackUnsupported,
    #[error("device period {period_ms} ms is outside {MIN_PERIOD_MS}..={MAX_PERIOD_MS} ms")]
    PeriodOutOfRange { period_ms: u32 },
    #[error("{detail}")]
    Backend { detail: String },
}

/// Clamp a requested device period to the supported window.
#[must_use]
pub fn clamp_period_ms(period_ms: u32) -> u32 {
    if period_sabotage() {
        return period_ms;
    }
    period_ms.clamp(MIN_PERIOD_MS, MAX_PERIOD_MS)
}

/// Round `rate * ms / 1000` to the nearest frame.
#[must_use]
pub fn frames_for(rate: u32, period_ms: u32) -> u32 {
    u32::try_from((u64::from(rate) * u64::from(period_ms) + 500) / 1000).unwrap_or(u32::MAX)
}

/// Negotiate the stream for `mode` against the device's mix format.
///
/// `engine_latency_frames` is the renderer's algorithmic latency at
/// `engine_rate` (the core already publishes it); one period is added for the
/// device buffer, plus one period for the resampler when the rates differ.
pub fn negotiate(
    mode: WasapiMode,
    mix: WasapiFormat,
    engine_rate: u32,
    period_ms: u32,
    engine_latency_frames: u32,
) -> Result<Negotiated, WasapiError> {
    if !(MIN_RATE..=MAX_RATE).contains(&engine_rate) {
        return Err(WasapiError::RateUnsupported {
            rate: engine_rate,
            min: MIN_RATE,
            max: MAX_RATE,
        });
    }
    if !(MIN_RATE..=MAX_RATE).contains(&mix.rate) {
        return Err(WasapiError::RateUnsupported {
            rate: mix.rate,
            min: MIN_RATE,
            max: MAX_RATE,
        });
    }
    if !mix.is_engine_compatible() {
        return Err(WasapiError::MixFormatUnsupported {
            detail: format!(
                "{} channels, {} bits, {}",
                mix.channels,
                mix.bits,
                if mix.float { "float" } else { "integer" }
            ),
        });
    }

    let period_ms = clamp_period_ms(period_ms);
    let frames = frames_for(mix.rate, period_ms);
    match mode {
        WasapiMode::Shared => {
            let resample = mix.rate != engine_rate;
            let resampler_frames = if resample { frames } else { 0 };
            Ok(Negotiated {
                mode,
                device_rate: mix.rate,
                engine_rate,
                period_ms,
                period_frames: frames,
                resample,
                latency_frames: engine_latency_frames
                    .saturating_add(resampler_frames)
                    .saturating_add(frames),
            })
        }
        WasapiMode::Exclusive => {
            if mix.rate != engine_rate {
                return Err(WasapiError::ExclusiveFormatUnsupported {
                    engine_rate,
                    device_rate: mix.rate,
                });
            }
            Ok(Negotiated {
                mode,
                device_rate: mix.rate,
                engine_rate,
                period_ms,
                period_frames: frames,
                resample: false,
                latency_frames: engine_latency_frames.saturating_add(frames),
            })
        }
    }
}

/// Negotiate the system daemon's stream: [`negotiate`] plus the loopback rule.
///
/// The system daemon always captures the render endpoint in loopback, which
/// WASAPI allows only in shared mode; an exclusive render client holds the
/// endpoint exclusively and makes that capture fail with
/// `AUDCLNT_E_DEVICE_IN_USE`. Exclusive is therefore a named refusal here.
/// [`negotiate`] still models exclusive for a render-only configuration; this
/// crate does not implement one (a separate render endpoint would be needed).
pub fn negotiate_system_daemon(
    mode: WasapiMode,
    mix: WasapiFormat,
    engine_rate: u32,
    period_ms: u32,
    engine_latency_frames: u32,
) -> Result<Negotiated, WasapiError> {
    let negotiated = negotiate(mode, mix, engine_rate, period_ms, engine_latency_frames)?;
    if negotiated.mode == WasapiMode::Exclusive && !sabotage("exclusive") {
        return Err(WasapiError::ExclusiveLoopbackUnsupported);
    }
    Ok(negotiated)
}

/// Replace the negotiated device period with the nearest period the shared-mode
/// engine accepts, and move the published latency by the same amount (the SRC
/// allowance is one period, so it moves too when the rates differ).
pub fn align_shared_period(
    mut negotiated: Negotiated,
    limits: EnginePeriod,
) -> Result<Negotiated, WasapiError> {
    let requested = negotiated.period_frames;
    let aligned = limits
        .align(requested)
        .ok_or(WasapiError::EnginePeriodUnsupported {
            requested,
            fundamental_frames: limits.fundamental_frames,
            min_frames: limits.min_frames,
            max_frames: limits.max_frames,
        })?;
    if aligned != requested {
        let units: u64 = if negotiated.resample { 2 } else { 1 };
        let latency = u64::from(negotiated.latency_frames)
            .saturating_sub(u64::from(requested) * units)
            .saturating_add(u64::from(aligned) * units);
        negotiated.latency_frames = u32::try_from(latency).unwrap_or(u32::MAX);
        negotiated.period_frames = aligned;
    }
    Ok(negotiated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn period_is_clamped_to_the_supported_window() {
        assert_eq!(clamp_period_ms(1), MIN_PERIOD_MS);
        assert_eq!(clamp_period_ms(0), MIN_PERIOD_MS);
        assert_eq!(clamp_period_ms(3), 3);
        assert_eq!(clamp_period_ms(DEFAULT_PERIOD_MS), 10);
        assert_eq!(clamp_period_ms(20), 20);
        assert_eq!(clamp_period_ms(1_000), MAX_PERIOD_MS);
    }

    #[test]
    fn shared_mode_negotiates_at_the_device_rate_matrix() {
        // Arithmetic checked independently: 44100*10/1000 = 441,
        // 48000*3/1000 = 144, 96000*20/1000 = 1920, 192000*10/1000 = 1920.
        for (rate, ms, frames) in [
            (44_100, 10, 441),
            (48_000, 3, 144),
            (96_000, 20, 1_920),
            (192_000, 10, 1_920),
        ] {
            let n = negotiate(
                WasapiMode::Shared,
                WasapiFormat::f32_stereo(rate),
                rate,
                ms,
                721,
            )
            .unwrap();
            assert_eq!((n.period_frames, n.resample), (frames, false));
            assert_eq!(n.latency_frames, 721 + frames);
        }
    }

    #[test]
    fn shared_mode_reports_resampling_when_rates_differ() {
        // 44100 device / 48000 engine at 10 ms: device period 441 frames,
        // resampler one period + device period => 721 + 441 + 441 = 1603.
        let n = negotiate(
            WasapiMode::Shared,
            WasapiFormat::f32_stereo(44_100),
            48_000,
            10,
            721,
        )
        .unwrap();
        assert_eq!(n.device_rate, 44_100);
        assert_eq!(n.engine_rate, 48_000);
        assert!(n.resample);
        assert_eq!(n.period_frames, 441);
        assert_eq!(n.latency_frames, 1_603);
        assert!((n.resample_ratio() - 0.918_75).abs() < 1e-12);
    }

    #[test]
    fn exclusive_mode_requires_matching_rates_and_float32() {
        let ok = negotiate(
            WasapiMode::Exclusive,
            WasapiFormat::f32_stereo(48_000),
            48_000,
            10,
            721,
        )
        .unwrap();
        assert_eq!(ok.latency_frames, 721 + 480);
        assert!(!ok.resample);

        let err = negotiate(
            WasapiMode::Exclusive,
            WasapiFormat::f32_stereo(44_100),
            48_000,
            10,
            721,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            WasapiError::ExclusiveFormatUnsupported { .. }
        ));
    }

    #[test]
    fn integer_and_non_stereo_mix_formats_are_named_refusals() {
        let integer = WasapiFormat {
            rate: 48_000,
            channels: 2,
            bits: 16,
            float: false,
        };
        assert!(matches!(
            negotiate(WasapiMode::Shared, integer, 48_000, 10, 721),
            Err(WasapiError::MixFormatUnsupported { .. })
        ));
        let surround = WasapiFormat {
            rate: 48_000,
            channels: 6,
            bits: 32,
            float: true,
        };
        assert!(matches!(
            negotiate(WasapiMode::Shared, surround, 48_000, 10, 721),
            Err(WasapiError::MixFormatUnsupported { .. })
        ));
    }

    #[test]
    fn out_of_range_rates_are_refused() {
        assert!(matches!(
            negotiate(
                WasapiMode::Shared,
                WasapiFormat::f32_stereo(48_000),
                7_999,
                10,
                721
            ),
            Err(WasapiError::RateUnsupported { rate: 7_999, .. })
        ));
    }

    #[test]
    fn engine_period_aligns_to_the_fundamental_and_clamps() {
        // Microsoft's documented 44.1 kHz example: default 448, fundamental 4,
        // min 48, max 448. 441 is not a multiple of 4; 882 exceeds the max.
        let limits = EnginePeriod {
            default_frames: 448,
            fundamental_frames: 4,
            min_frames: 48,
            max_frames: 448,
        };
        assert_eq!(limits.align(441), Some(440));
        assert_eq!(limits.align(98), Some(100));
        assert_eq!(limits.align(4), Some(48));
        assert_eq!(limits.align(882), Some(448));
        assert_eq!(limits.align(48), Some(48));
        assert_eq!(limits.align(448), Some(448));
    }

    #[test]
    fn engine_period_rejects_a_range_without_a_multiple() {
        let limits = EnginePeriod {
            default_frames: 448,
            fundamental_frames: 4,
            min_frames: 450,
            max_frames: 451,
        };
        assert_eq!(limits.align(450), None);
        let zero = EnginePeriod {
            default_frames: 0,
            fundamental_frames: 0,
            min_frames: 0,
            max_frames: 0,
        };
        assert_eq!(zero.align(480), None);
    }

    #[test]
    fn aligning_a_shared_period_moves_the_frames_latency_and_src_allowance() {
        let negotiated = negotiate(
            WasapiMode::Shared,
            WasapiFormat::f32_stereo(44_100),
            48_000,
            10,
            721,
        )
        .unwrap();
        assert_eq!(
            (negotiated.period_frames, negotiated.latency_frames),
            (441, 1_603)
        );
        let aligned = align_shared_period(
            negotiated,
            EnginePeriod {
                default_frames: 448,
                fundamental_frames: 4,
                min_frames: 48,
                max_frames: 448,
            },
        )
        .unwrap();
        assert_eq!(aligned.period_frames, 440);
        assert_eq!(aligned.latency_frames, 721 + 440 + 440);
        assert!(aligned.resample);
    }

    #[test]
    fn the_system_daemon_refuses_exclusive_loopback() {
        assert_eq!(
            negotiate_system_daemon(
                WasapiMode::Exclusive,
                WasapiFormat::f32_stereo(48_000),
                48_000,
                10,
                721,
            ),
            Err(WasapiError::ExclusiveLoopbackUnsupported)
        );
        assert!(
            negotiate_system_daemon(
                WasapiMode::Shared,
                WasapiFormat::f32_stereo(48_000),
                48_000,
                10,
                721,
            )
            .is_ok()
        );
    }

    #[test]
    fn the_published_quantum_is_the_engine_period() {
        let resampled = negotiate(
            WasapiMode::Shared,
            WasapiFormat::f32_stereo(44_100),
            48_000,
            10,
            721,
        )
        .unwrap();
        assert_eq!(resampled.period_frames, 441);
        assert_eq!(resampled.engine_period_frames(), 480);
        let equal = negotiate(
            WasapiMode::Shared,
            WasapiFormat::f32_stereo(48_000),
            48_000,
            10,
            721,
        )
        .unwrap();
        assert_eq!(equal.engine_period_frames(), 480);
    }
}
