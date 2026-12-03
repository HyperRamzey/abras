//! Clock-drift control for the system path (design §4.3).
//!
//! The device clock is master. Captured device frames enter the engine queue;
//! the engine consumes at `engine_rate`, and the async resampler's ratio is
//! steered by a PI controller on the render-queue depth so the queue parks at
//! two device periods. The controller publishes the measured
//! `drift_ppm = (ratio - 1) * 1e6` and the ratio itself; both are reported in
//! `relay_stats` and the state snapshot.
//!
//! The gains below are the result of a 30-minute, 48 kHz simulation at 3, 10
//! and 20 ms periods with ±500 ppm offsets: after a 30 s warm-up the depth
//! error stays below half a frame, and the settled ratio is 1 ± 500 ppm
//! without oscillation. The tests replay that simulation.
//!
//! [`DriftActuator`] turns the controller's ratio into the correction the
//! pump applies: a production scale on the render resampler (fractional, for
//! the differing-rate path) and a whole-frame slip for the equal-rate path.
//! The scale is slew-limited to 100 ppm per device period, so a step in the
//! queue depth can never step the render ratio audibly.
//!
//! Sign convention: the render queue is filled by the engine and drained by
//! the device, so a device that runs fast drains it and the engine must
//! produce *more* frames. The controller's ratio is the document's
//! device→engine consumption ratio; the production scale is its mirror
//! (`2 - ratio`), and the reported `device_ppm` is `(scale - 1) * 1e6`, i.e.
//! positive when the device clock runs fast.

/// Proportional gain, depth error in periods.
pub const KP: f64 = 0.01;
/// Integral gain, depth error in periods per tick.
pub const KI: f64 = 5e-5;
/// Hard clamp on the resample-ratio correction (±2000 ppm = 0.2 %).
pub const MAX_RATIO_DEVIATION: f64 = 0.002;
/// Queue-depth target in device periods.
pub const TARGET_PERIODS: f64 = 2.0;
/// Bounded slew of the production scale per device period (100 ppm).
pub const MAX_SLEW_PER_UPDATE: f64 = 100e-6;
/// One-pole smoothing constant for the queue-depth observation, in updates.
pub const DEPTH_SMOOTHING: f64 = 16.0;

/// `ABRAS_SABOTAGE_WASAPI_DRIFT=1`: pin the applied production scale at 1.0 so
/// the convergence test goes red. Test-only; never set in a daemon run.
#[cfg(test)]
fn drift_sabotage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_WASAPI_DRIFT").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
#[inline]
fn drift_sabotage() -> bool {
    false
}

/// PI controller on render-queue depth.
#[derive(Clone, Debug)]
pub struct DriftController {
    period_frames: f64,
    target_frames: f64,
    integral: f64,
    ratio: f64,
}

impl DriftController {
    /// A controller for a device period of `period_frames`.
    #[must_use]
    pub fn new(period_frames: u32) -> Self {
        let period = f64::from(period_frames.max(1));
        Self::with_target(period_frames, period * TARGET_PERIODS)
    }

    /// A controller whose queue parks at `target_frames`. The live backend
    /// clamps the target to half the render queue's capacity so the target is
    /// always reachable.
    #[must_use]
    pub fn with_target(period_frames: u32, target_frames: f64) -> Self {
        Self {
            period_frames: f64::from(period_frames.max(1)),
            target_frames: target_frames.max(1.0),
            integral: 0.0,
            ratio: 1.0,
        }
    }

    /// Observe the queue depth for one device period and return the resample
    /// ratio to use for the next period.
    pub fn update(&mut self, queued_frames: usize) -> f64 {
        let error = (queued_frames as f64 - self.target_frames) / self.period_frames;
        self.integral += error;
        self.ratio = (1.0 + KP * error + KI * self.integral)
            .clamp(1.0 - MAX_RATIO_DEVIATION, 1.0 + MAX_RATIO_DEVIATION);
        self.ratio
    }

    /// The ratio most recently published.
    #[must_use]
    pub fn resample_ratio(&self) -> f64 {
        self.ratio
    }

    /// The measured clock offset in parts per million implied by the ratio.
    #[must_use]
    pub fn drift_ppm(&self) -> f64 {
        (self.ratio - 1.0) * 1e6
    }

    /// The depth target in frames (two device periods).
    #[must_use]
    pub fn target_frames(&self) -> f64 {
        self.target_frames
    }
}

/// One actuator decision, applied to the next render period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriftUpdate {
    /// Production scale for the render side (1.0 = nominal). The differing-rate
    /// path sets the render resampler trim to `1 / scale`; the equal-rate path
    /// applies `slip` instead.
    pub scale: f64,
    /// Whole frames to duplicate (`+1`) or drop (`-1`) on the equal-rate path.
    pub slip: i32,
    /// Estimated device clock offset in ppm (positive = the device runs fast).
    pub device_ppm: f64,
    /// The raw controller ratio (the device→engine consumption ratio).
    pub ratio: f64,
}

/// The correction half of the drift loop: a PI controller on the smoothed
/// render-queue depth, mapped to a slew-limited production scale and a
/// whole-frame slip credit.
#[derive(Clone, Debug)]
pub struct DriftActuator {
    controller: DriftController,
    depth: f64,
    primed: bool,
    scale: f64,
    slip_credit: f64,
    slips_applied: i64,
}

impl DriftActuator {
    /// An actuator for a device period of `period_frames`, targeting two
    /// periods.
    #[must_use]
    pub fn new(period_frames: u32) -> Self {
        let period = f64::from(period_frames.max(1));
        Self::with_target(period_frames, period * TARGET_PERIODS)
    }

    /// An actuator whose queue parks at `target_frames` (device frames).
    #[must_use]
    pub fn with_target(period_frames: u32, target_frames: f64) -> Self {
        Self {
            controller: DriftController::with_target(period_frames, target_frames),
            depth: target_frames.max(1.0),
            primed: false,
            scale: 1.0,
            slip_credit: 0.0,
            slips_applied: 0,
        }
    }

    /// Observe the render-queue depth (device frames) once per device period
    /// and return the correction for the next period.
    pub fn observe(&mut self, queued_frames: usize) -> DriftUpdate {
        let measured = queued_frames as f64;
        if self.primed {
            self.depth += (measured - self.depth) / DEPTH_SMOOTHING;
        } else {
            self.depth = measured;
            self.primed = true;
        }
        let ratio = self.controller.update(self.depth.round().max(0.0) as usize);
        // Mirror of the controller's consumption ratio: a deep queue must
        // produce fewer frames, a shallow one more.
        let desired = (2.0 - ratio).clamp(1.0 - MAX_RATIO_DEVIATION, 1.0 + MAX_RATIO_DEVIATION);
        let step = (desired - self.scale).clamp(-MAX_SLEW_PER_UPDATE, MAX_SLEW_PER_UPDATE);
        self.scale += step;

        let mut slip = 0;
        if !drift_sabotage() {
            self.slip_credit += self.scale - 1.0;
            if self.slip_credit >= 1.0 {
                slip = 1;
                self.slip_credit -= 1.0;
            } else if self.slip_credit <= -1.0 {
                slip = -1;
                self.slip_credit += 1.0;
            }
            self.slips_applied += i64::from(slip);
        } else {
            self.scale = 1.0;
            self.slip_credit = 0.0;
        }

        DriftUpdate {
            scale: self.scale,
            slip,
            device_ppm: (self.scale - 1.0) * 1e6,
            ratio,
        }
    }

    /// The production scale currently applied.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The estimated device clock offset in ppm (positive = device fast).
    #[must_use]
    pub fn device_ppm(&self) -> f64 {
        (self.scale - 1.0) * 1e6
    }

    /// The depth target in frames.
    #[must_use]
    pub fn target_frames(&self) -> f64 {
        self.controller.target_frames()
    }

    /// Net whole frames duplicated (positive) or dropped (negative).
    #[must_use]
    pub fn slips_applied(&self) -> i64 {
        self.slips_applied
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Simulation {
        max_error_after_warmup: f64,
        max_error_tail: f64,
        ratio_spread_tail: f64,
        drift_ppm: f64,
    }

    /// Replay the plant: the device produces at `rate * (1 + ppm)` and the
    /// engine consumes at `rate * ratio`; the depth integrates the difference.
    fn simulate(ppm: f64, period_ms: u32, seconds: u32) -> Simulation {
        let rate = 48_000.0_f64;
        let period_s = f64::from(period_ms) / 1000.0;
        let period_frames = rate * period_s;
        let target = period_frames * TARGET_PERIODS;
        let mut depth = target;
        let mut controller = DriftController::new(period_frames as u32);
        let ticks = (seconds * 1000 / period_ms) as usize;
        let warmup = (30_000 / period_ms) as usize;
        let tail_start = ticks / 2;
        let mut max_error_after_warmup = 0.0_f64;
        let mut max_error_tail = 0.0_f64;
        let (mut ratio_min, mut ratio_max) = (f64::INFINITY, f64::NEG_INFINITY);

        for tick in 0..ticks {
            let produced = rate * (1.0 + ppm * 1e-6) * period_s;
            let ratio = controller.update(depth.round() as usize);
            depth += produced - rate * period_s * ratio;
            depth = depth.clamp(0.0, 4.0 * period_frames);
            let error = (depth - target).abs();
            if tick > warmup {
                max_error_after_warmup = max_error_after_warmup.max(error);
            }
            if tick > tail_start {
                max_error_tail = max_error_tail.max(error);
                ratio_min = ratio_min.min(ratio);
                ratio_max = ratio_max.max(ratio);
            }
        }

        Simulation {
            max_error_after_warmup,
            max_error_tail,
            ratio_spread_tail: ratio_max - ratio_min,
            drift_ppm: controller.drift_ppm(),
        }
    }

    /// Design §4.3: a 500 ppm offset is tracked with < 1 ms (48 frames at
    /// 48 kHz) depth error over 30 minutes, and the settled ratio is the
    /// offset itself.
    #[test]
    fn five_hundred_ppm_is_tracked_across_the_period_range() {
        for period_ms in [3, 10, 20] {
            for ppm in [500.0, -500.0] {
                let sim = simulate(ppm, period_ms, 1_800);
                assert!(
                    sim.max_error_after_warmup < 48.0,
                    "period {period_ms} ms, {ppm} ppm: depth error {} frames",
                    sim.max_error_after_warmup
                );
                assert!(
                    sim.max_error_tail < 1.0,
                    "period {period_ms} ms, {ppm} ppm: tail depth error {} frames",
                    sim.max_error_tail
                );
                assert!(
                    sim.ratio_spread_tail < 1e-9,
                    "period {period_ms} ms, {ppm} ppm: ratio oscillates by {}",
                    sim.ratio_spread_tail
                );
                assert!(
                    (sim.drift_ppm - ppm).abs() < 1.0,
                    "period {period_ms} ms: reported drift {} ppm for {ppm} ppm",
                    sim.drift_ppm
                );
            }
        }
    }

    #[test]
    fn zero_offset_holds_the_target_without_correction() {
        let mut controller = DriftController::new(480);
        assert_eq!(controller.target_frames(), 960.0);
        for _ in 0..100 {
            assert_eq!(controller.update(960), 1.0);
        }
        assert_eq!(controller.drift_ppm(), 0.0);
    }

    #[test]
    fn ratio_is_clamped_at_two_thousand_ppm() {
        let mut controller = DriftController::new(480);
        for _ in 0..10_000 {
            controller.update(4_800);
        }
        assert!((controller.resample_ratio() - (1.0 + MAX_RATIO_DEVIATION)).abs() < 1e-12);
        let mut controller = DriftController::new(480);
        for _ in 0..10_000 {
            controller.update(0);
        }
        assert!((controller.resample_ratio() - (1.0 - MAX_RATIO_DEVIATION)).abs() < 1e-12);
    }

    /// The render-queue plant: the device drains one period at its own clock,
    /// the engine produces one period at the actuator's scale.
    struct ActuatorSim {
        tail_error: f64,
        scale: f64,
        device_ppm: f64,
        max_slew: f64,
    }

    fn simulate_actuator(ppm: f64, period_ms: u32, seconds: u32, target_div: f64) -> ActuatorSim {
        let rate = 48_000.0_f64;
        let period_s = f64::from(period_ms) / 1000.0;
        let period = rate * period_s;
        let target = period * TARGET_PERIODS / target_div;
        let mut depth = target;
        let mut actuator = DriftActuator::with_target(period as u32, target);
        let ticks = (seconds * 1000 / period_ms) as usize;
        let tail_start = ticks / 2;
        let mut tail_error = 0.0_f64;
        let mut max_slew = 0.0_f64;
        let mut previous = 1.0_f64;
        let mut last = DriftUpdate {
            scale: 1.0,
            slip: 0,
            device_ppm: 0.0,
            ratio: 1.0,
        };
        for tick in 0..ticks {
            let update = actuator.observe(depth.round().max(0.0) as usize);
            max_slew = max_slew.max((update.scale - previous).abs());
            previous = update.scale;
            let drained = period * (1.0 + ppm * 1e-6);
            let produced = period * update.scale;
            depth = (depth + produced - drained).clamp(0.0, 4.0 * period);
            if tick > tail_start {
                tail_error = tail_error.max((depth - target).abs());
            }
            last = update;
        }
        ActuatorSim {
            tail_error,
            scale: last.scale,
            device_ppm: last.device_ppm,
            max_slew,
        }
    }

    #[test]
    fn production_scale_converges_to_the_clock_offset() {
        for period_ms in [3, 10, 20] {
            for ppm in [500.0, -500.0, 1_500.0, -1_500.0] {
                let sim = simulate_actuator(ppm, period_ms, 1_800, 1.0);
                eprintln!(
                    "actuator {period_ms} ms, {ppm} ppm: tail {} frames, scale {}",
                    sim.tail_error, sim.scale
                );
                assert!(
                    sim.tail_error < 2.0,
                    "period {period_ms} ms, {ppm} ppm: tail depth error {} frames",
                    sim.tail_error
                );
                assert!(
                    (sim.scale - (1.0 + ppm * 1e-6)).abs() < 5e-6,
                    "period {period_ms} ms: settled scale {} for {ppm} ppm",
                    sim.scale
                );
                assert!(
                    (sim.device_ppm - ppm).abs() < 5.0,
                    "period {period_ms} ms: reported {} ppm for {ppm} ppm",
                    sim.device_ppm
                );
                assert!(
                    sim.max_slew <= MAX_SLEW_PER_UPDATE + 1e-12,
                    "period {period_ms} ms: scale stepped by {} per update",
                    sim.max_slew
                );
            }
        }
    }

    #[test]
    fn the_two_thousand_ppm_clamp_bounds_the_correction() {
        for period_ms in [3, 10, 20] {
            for ppm in [2_000.0, -2_000.0] {
                let sim = simulate_actuator(ppm, period_ms, 1_800, 1.0);
                eprintln!(
                    "clamp {period_ms} ms, {ppm} ppm: tail {} frames, scale {}",
                    sim.tail_error, sim.scale
                );
                // Exactly at the clamp the loop has no headroom left, so a
                // residual depth offset is expected; it must stay a small
                // fraction of a period and never diverge.
                let period = 48_000.0 * f64::from(period_ms) / 1000.0;
                assert!(
                    (sim.scale - (1.0 + ppm * 1e-6)).abs() < 1e-9,
                    "period {period_ms} ms: clamped scale {} for {ppm} ppm",
                    sim.scale
                );
                assert!(
                    sim.tail_error < 0.5 * period,
                    "period {period_ms} ms, {ppm} ppm: tail depth error {} frames",
                    sim.tail_error
                );
                assert!(sim.max_slew <= MAX_SLEW_PER_UPDATE + 1e-12);
            }
        }
    }

    #[test]
    fn a_target_clamped_to_half_the_queue_capacity_is_reachable() {
        // A shared-mode endpoint whose buffer is one period: the live backend
        // parks the queue at capacity / 2 instead of two periods.
        let sim = simulate_actuator(500.0, 10, 600, 4.0);
        assert!(
            sim.tail_error < 2.0,
            "half-capacity target: tail depth error {} frames",
            sim.tail_error
        );
        assert!((sim.scale - 1.0005).abs() < 5e-6, "settled {}", sim.scale);
    }

    #[test]
    fn the_first_correction_is_slew_limited() {
        let mut actuator = DriftActuator::new(480);
        // An empty queue asks for the full +2 %, but the first step is 100 ppm.
        let update = actuator.observe(0);
        assert!(update.scale > 1.0, "no correction requested");
        assert!(
            update.scale <= 1.0 + MAX_SLEW_PER_UPDATE + 1e-12,
            "first correction {} ppm",
            update.device_ppm
        );
    }

    #[test]
    fn equal_rate_slip_emits_whole_frames_within_one_of_the_credit() {
        let mut actuator = DriftActuator::new(480);
        let mut slips = 0_i64;
        let mut credit = 0.0;
        for _ in 0..2_000 {
            let update = actuator.observe(0);
            credit += update.scale - 1.0;
            slips += i64::from(update.slip);
            assert!(update.slip.abs() <= 1, "slip {}", update.slip);
        }
        assert!(slips > 0, "a shallow queue must duplicate frames");
        assert!(
            (slips as f64 - credit).abs() <= 1.0,
            "emitted {slips} frames for {credit} frames of credit"
        );

        let mut actuator = DriftActuator::new(480);
        let mut slips = 0_i64;
        let mut credit = 0.0;
        for _ in 0..2_000 {
            let update = actuator.observe(4_800);
            credit += update.scale - 1.0;
            slips += i64::from(update.slip);
            assert!(update.slip.abs() <= 1, "slip {}", update.slip);
        }
        assert!(slips < 0, "a deep queue must drop frames");
        assert!(
            (slips as f64 - credit).abs() <= 1.0,
            "emitted {slips} frames for {credit} frames of credit"
        );
    }
}
