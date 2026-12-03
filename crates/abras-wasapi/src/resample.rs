//! Streaming stereo asynchronous sample-rate conversion (design §4.2/§4.3).
//!
//! The device clock is master. When the endpoint mix rate differs from the
//! engine rate, captured device frames are resampled up/down to the engine rate
//! before processing, and the processed block is resampled back to the device
//! rate for rendering. The same resampler type carries the drift correction:
//! [`StereoResampler::set_trim`] scales the input step by a small bounded
//! factor (the actuator in [`crate::drift`] supplies it), so clock drift is
//! absorbed as a fractional resample instead of a drop/duplicate click.
//!
//! # Kernel
//!
//! A Kaiser-windowed sinc: `h(t) = c * sinc(c t) * kaiser(t / W)` with
//! `c = min(1, rate_out / rate_in)` (the anti-alias cutoff for downsampling)
//! and `W = 64 / c` input samples of support (64 zeros each side). The kernel
//! is tabulated over `[0, W]` at 32768 points and read with linear
//! interpolation; one global gain normalises the DC response. Coefficients are
//! `f32`, the dot product accumulates in `f64`.
//!
//! Measured on this kernel (48 kHz <-> 44.1 kHz, 0.3 s tones, coherent fit):
//! THD+N is at or below -116 dB at 100 Hz, 1 kHz, 5 kHz, 10 kHz and 15 kHz;
//! a 23.9 kHz tone downsampled 48 -> 44.1 kHz is rejected by about -103 dB
//! (23.0 kHz, inside the transition band, by about -61 dB).
//!
//! # Latency
//!
//! The symmetric kernel has a group delay of `W/2` input frames, i.e.
//! `ceil(W / (2 * step))` output frames (32 frames for 48 <-> 44.1 kHz) and
//! `W` input frames of lookahead before the first output. That is well under
//! one device period at 3 ms (144 frames at 48 kHz), which is the resampler
//! allowance [`crate::negotiate`] already adds to the published latency.
//! The streaming output is therefore short by about `2 * latency` frames at
//! end-of-stream until the tail is flushed; a live pump never ends.

use std::f64::consts::PI;

/// Kernel half-width in zeros at unit cutoff.
const HALF_ZEROS: f64 = 64.0;
/// Kaiser window shape (about -100 dB stopband sidelobes).
const KAISER_BETA: f64 = 10.0;
/// Kernel table points over `[0, W]`.
const TABLE_POINTS: usize = 32_768;
/// Phase samples used to normalise the DC gain.
const GAIN_PHASES: usize = 512;
/// Largest allowed drift trim, so a bad actuator cannot re-tune the stream.
const MAX_TRIM: f64 = 0.05;

/// A streaming stereo band-limited resampler with an optional drift trim.
pub struct StereoResampler {
    /// Nominal input frames consumed per output frame (`rate_in / rate_out`).
    step: f64,
    /// Kernel support in input frames.
    half_width: f64,
    /// `h(t)` for `t = i * half_width / TABLE_POINTS`.
    table: Vec<f32>,
    /// `TABLE_POINTS / half_width`.
    table_scale: f64,
    /// DC normalisation.
    gain: f64,
    /// Interleaved input history.
    history: Vec<f32>,
    /// Absolute input-frame index of `history[0]`.
    history_start: i64,
    /// Absolute count of frames pushed.
    total: i64,
    /// Next output position in absolute input frames.
    pos: f64,
    /// Drift trim applied to `step` (1.0 = nominal).
    trim: f64,
}

impl StereoResampler {
    /// Build a resampler from `rate_in` to `rate_out`.
    #[must_use]
    pub fn new(rate_in: u32, rate_out: u32) -> Self {
        let rate_in = rate_in.max(1);
        let rate_out = rate_out.max(1);
        let step = f64::from(rate_in) / f64::from(rate_out);
        let cutoff = (f64::from(rate_out) / f64::from(rate_in)).min(1.0);
        let half_width = HALF_ZEROS / cutoff;

        let mut table = Vec::with_capacity(TABLE_POINTS + 1);
        for i in 0..=TABLE_POINTS {
            let t = half_width * (i as f64) / (TABLE_POINTS as f64);
            table.push(raw_kernel(t, cutoff, half_width) as f32);
        }
        let table_scale = TABLE_POINTS as f64 / half_width;

        // Mean discrete DC gain across phases; a single global factor keeps the
        // interpolation linear and time-invariant (per-phase normalisation
        // would modulate the gain at the phase rate).
        let mut acc = 0.0;
        for q in 0..GAIN_PHASES {
            let phase = q as f64 / GAIN_PHASES as f64;
            let mut sum = 0.0;
            let first = (phase - half_width).ceil() as i64;
            let last = (phase + half_width).floor() as i64;
            for k in first..=last {
                sum += table_kernel(&table, table_scale, half_width, phase - k as f64);
            }
            acc += sum;
        }
        let gain = acc / GAIN_PHASES as f64;

        Self {
            step,
            half_width,
            table,
            table_scale,
            gain,
            history: Vec::new(),
            history_start: 0,
            total: 0,
            pos: 0.0,
            trim: 1.0,
        }
    }

    /// Scale the input step by `trim` (clamped to ±5 %); the drift actuator
    /// uses values inside ±2000 ppm.
    pub fn set_trim(&mut self, trim: f64) {
        self.trim = trim.clamp(1.0 - MAX_TRIM, 1.0 + MAX_TRIM);
    }

    /// The applied trim.
    #[must_use]
    pub fn trim(&self) -> f64 {
        self.trim
    }

    /// Input frames of lookahead (`ceil(W)`).
    #[must_use]
    pub fn input_delay_frames(&self) -> u32 {
        self.half_width.ceil() as u32
    }

    /// Group delay in output frames at the nominal ratio
    /// (`ceil(W / (2 * step))`).
    #[must_use]
    pub fn latency_frames(&self) -> u32 {
        ((self.half_width / (2.0 * self.step)).ceil() as u32).max(1)
    }

    /// Drop all history; the next output starts at the next input frame.
    pub fn reset(&mut self) {
        self.history.clear();
        self.history_start = 0;
        self.total = 0;
        self.pos = 0.0;
    }

    /// Consume `frames` interleaved stereo input frames and append interleaved
    /// stereo output frames to `out` (which is cleared first). Returns the
    /// number of frames appended.
    pub fn process(&mut self, input: &[f32], frames: usize, out: &mut Vec<f32>) -> usize {
        out.clear();
        let frames = frames.min(input.len() / 2);
        self.history.extend_from_slice(&input[..frames * 2]);
        self.total += frames as i64;
        let step = self.step * self.trim;
        out.reserve(((frames as f64 / step).ceil() as usize + 2) * 2);

        while self.pos + self.half_width <= self.total as f64 {
            let center = self.pos;
            let first = (center - self.half_width).ceil() as i64;
            let last = (center + self.half_width).floor() as i64;
            let history_frames = (self.history.len() / 2) as i64;
            let mut left = 0.0_f64;
            let mut right = 0.0_f64;
            for k in first..=last {
                let index = k - self.history_start;
                if index < 0 || index >= history_frames {
                    continue;
                }
                let h = table_kernel(
                    &self.table,
                    self.table_scale,
                    self.half_width,
                    center - k as f64,
                );
                let base = index as usize * 2;
                left += h * f64::from(self.history[base]);
                right += h * f64::from(self.history[base + 1]);
            }
            out.push((left / self.gain) as f32);
            out.push((right / self.gain) as f32);
            self.pos += step;
        }

        // Drop history the next output can no longer reach.
        let keep_from = (self.pos - self.half_width).ceil() as i64;
        let drop = (keep_from - self.history_start).max(0) as usize;
        let drop = drop.min(self.history.len() / 2);
        if drop > 0 {
            self.history.drain(..drop * 2);
            self.history_start += drop as i64;
        }
        out.len() / 2
    }

    /// Kernel value at `t`, from the tabulated half-kernel.
    #[must_use]
    pub fn kernel(&self, t: f64) -> f64 {
        table_kernel(&self.table, self.table_scale, self.half_width, t)
    }
}

/// Kaiser-windowed sinc at `t`.
fn raw_kernel(t: f64, cutoff: f64, half_width: f64) -> f64 {
    let z = cutoff * t;
    let sinc = if z.abs() < 1e-12 {
        1.0
    } else {
        (PI * z).sin() / (PI * z)
    };
    let x = t / half_width;
    if x.abs() >= 1.0 {
        return 0.0;
    }
    let window = bessel_i0(KAISER_BETA * (1.0 - x * x).max(0.0).sqrt()) / bessel_i0(KAISER_BETA);
    cutoff * sinc * window
}

/// Tabulated kernel lookup with linear interpolation.
fn table_kernel(table: &[f32], scale: f64, half_width: f64, t: f64) -> f64 {
    let a = t.abs();
    if a >= half_width {
        return 0.0;
    }
    let x = a * scale;
    let i = x as usize;
    let i = i.min(TABLE_POINTS - 1);
    let frac = x - i as f64;
    let a0 = f64::from(table[i]);
    let a1 = f64::from(table[i + 1]);
    a0 + (a1 - a0) * frac
}

/// Modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let y = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..=40 {
        term *= y / (k * k) as f64;
        sum += term;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, freq: f64, frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * 2);
        for n in 0..frames {
            let v = (2.0 * PI * freq * n as f64 / f64::from(rate)).sin() as f32;
            out.push(v);
            out.push(v);
        }
        out
    }

    /// Resample and append the zero tail needed to flush the kernel lookahead.
    fn run(resampler: &mut StereoResampler, input: &[f32], frames: usize) -> Vec<f32> {
        let mut out = Vec::new();
        resampler.process(input, frames, &mut out);
        // Exactly the lookahead: this pushes the last nominal output position
        // through the kernel without inventing extra frames.
        let tail = vec![0.0_f32; resampler.input_delay_frames() as usize * 2];
        let mut flushed = Vec::new();
        resampler.process(&tail, tail.len() / 2, &mut flushed);
        out.extend_from_slice(&flushed);
        out
    }

    /// Resample without flushing; the last output still lies inside the input,
    /// which is where a tone's spectrum must be measured.
    fn resample(resampler: &mut StereoResampler, input: &[f32], frames: usize) -> Vec<f32> {
        let mut out = Vec::new();
        resampler.process(input, frames, &mut out);
        out
    }

    /// THD+N in dB from a coherent least-squares sine fit.
    fn thd_n_db(y: &[f32], rate: u32, freq: f64, window: usize) -> f64 {
        let n = window.min(y.len());
        let start = y.len() - n;
        let rate = f64::from(rate);
        let (mut ss, mut cc, mut sc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let w = 2.0 * PI * freq * i as f64 / rate;
            let (s, c) = w.sin_cos();
            let v = f64::from(y[start + i]);
            ss += s * s;
            cc += c * c;
            sc += s * c;
            ys += v * s;
            yc += v * c;
        }
        let det = ss * cc - sc * sc;
        assert!(det > 0.0, "degenerate sine fit");
        let a = (ys * cc - yc * sc) / det;
        let b = (yc * ss - ys * sc) / det;
        let mut res = 0.0;
        let mut sig = 0.0;
        for i in 0..n {
            let w = 2.0 * PI * freq * i as f64 / rate;
            let (s, c) = w.sin_cos();
            let v = f64::from(y[start + i]);
            let fit = a * s + b * c;
            res += (v - fit) * (v - fit);
            sig += v * v;
        }
        10.0 * (res / sig).log10()
    }

    fn rms(samples: &[f32]) -> f64 {
        let start = samples.len() / 4;
        let end = samples.len() * 3 / 4;
        let sum: f64 = samples[start..end]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        (sum / (end - start) as f64).sqrt()
    }

    #[test]
    fn thd_plus_noise_across_a_stepped_sweep_is_below_minus_95_db() {
        // 0.3 s at 48 kHz = 14 400 frames; the fit window is 0.05 s.
        for (rate_in, rate_out) in [(48_000_u32, 44_100_u32), (44_100, 48_000)] {
            let frames = rate_in as usize * 3 / 10;
            for freq in [100.0, 1_000.0, 5_000.0, 10_000.0, 15_000.0] {
                let input = tone(rate_in, freq, frames);
                let mut resampler = StereoResampler::new(rate_in, rate_out);
                let out = resample(&mut resampler, &input, frames);
                // Coherent window: an integer number of cycles (freq / 20 s).
                let window = rate_out as usize / 20;
                let mono: Vec<f32> = out.as_chunks::<2>().0.iter().map(|c| c[0]).collect();
                let db = thd_n_db(&mono, rate_out, freq, window);
                eprintln!("THD+N {rate_in}->{rate_out} at {freq:>6} Hz: {db:7.1} dB");
                assert!(
                    db < -95.0,
                    "{rate_in}->{rate_out} at {freq} Hz: THD+N {db:.1} dB"
                );
            }
        }
    }

    #[test]
    fn a_tone_above_the_output_nyquist_is_rejected_before_downsampling() {
        let rate_in = 48_000_u32;
        let rate_out = 44_100_u32;
        let frames = rate_in as usize / 2;
        // 23.9 kHz is 1.85 kHz above the 22.05 kHz output Nyquist: deep in the
        // stopband for the 64-zero Kaiser kernel (23.0 kHz is the transition).
        for (freq, limit_db) in [(23_900.0_f64, -80.0_f64), (23_000.0, -50.0)] {
            let input = tone(rate_in, freq, frames);
            let mut resampler = StereoResampler::new(rate_in, rate_out);
            let out = run(&mut resampler, &input, frames);
            let db = 20.0 * (rms(&out) / rms(&input)).log10();
            eprintln!("alias: {freq} Hz rejected by {db:.1} dB (48k->44.1k)");
            assert!(
                db < limit_db,
                "{freq} Hz alias rejection {db:.1} dB, want < {limit_db}"
            );
        }
    }

    #[test]
    fn frame_counts_track_the_rate_ratio() {
        for (rate_in, rate_out) in [(48_000_u32, 44_100_u32), (44_100, 48_000)] {
            // One second of input at the input rate.
            let frames = rate_in as usize;
            let silent = vec![0.0_f32; frames * 2];
            let mut resampler = StereoResampler::new(rate_in, rate_out);
            let out = run(&mut resampler, &silent, frames);
            let got = out.len() / 2;
            let want = rate_out as usize;
            assert!(
                got.abs_diff(want) <= 4,
                "{rate_in}->{rate_out}: {got} frames for one second, want {want}"
            );
        }
    }

    #[test]
    fn a_drift_trim_changes_the_output_rate() {
        let frames = 48_000_usize;
        let silent = vec![0.0_f32; frames * 2];
        let mut resampler = StereoResampler::new(48_000, 44_100);
        resampler.set_trim(1.0005);
        let out = run(&mut resampler, &silent, frames);
        let got = out.len() / 2;
        let want = (f64::from(44_100_u32) / 1.0005).round() as usize;
        assert!(
            got.abs_diff(want) <= 4,
            "trimmed output {got} frames, want {want}"
        );
        assert!((resampler.trim() - 1.0005).abs() < 1e-12);
    }

    #[test]
    fn block_chunking_is_sample_exact() {
        let frames = 9_600_usize;
        let input = tone(48_000, 1_000.0, frames);
        let mut one = StereoResampler::new(48_000, 44_100);
        let mut whole = Vec::new();
        one.process(&input, frames, &mut whole);

        let mut chunked = StereoResampler::new(48_000, 44_100);
        let mut joined = Vec::new();
        let mut part = Vec::new();
        let mut offset = 0;
        for size in [97_usize, 211, 512, 1_003, 257, 1_024, 2_048, 1_331, 3_117] {
            let n = size.min(frames - offset);
            if n == 0 {
                break;
            }
            chunked.process(&input[offset * 2..(offset + n) * 2], n, &mut part);
            joined.extend_from_slice(&part);
            offset += n;
        }
        if offset < frames {
            chunked.process(&input[offset * 2..], frames - offset, &mut part);
            joined.extend_from_slice(&part);
        }
        assert_eq!(whole, joined, "chunked resampling changed the samples");
    }

    #[test]
    fn latency_is_under_one_device_period() {
        // The negotiated latency adds one device period; the kernel's group
        // delay must fit inside it at the shortest 3 ms period.
        for (rate_in, rate_out) in [(48_000_u32, 44_100_u32), (44_100, 48_000)] {
            let resampler = StereoResampler::new(rate_in, rate_out);
            for period_ms in [3_u32, 10, 20] {
                let period = (u64::from(rate_out) * u64::from(period_ms) / 1000) as u32;
                assert!(
                    resampler.latency_frames() < period,
                    "{rate_in}->{rate_out}: latency {} frames, period {period}",
                    resampler.latency_frames()
                );
            }
        }
    }

    #[test]
    fn kernel_is_symmetric_and_normalised() {
        let resampler = StereoResampler::new(48_000, 44_100);
        let w = HALF_ZEROS / (44_100.0_f64 / 48_000.0);
        for t in [0.0, 0.25, 1.0, 2.5, w * 0.5, w - 0.001] {
            assert!((resampler.kernel(t) - resampler.kernel(-t)).abs() < 1e-12);
        }
        assert_eq!(resampler.kernel(w + 0.001), 0.0);
        // DC gain per phase is close to unity (the global gain divides it).
        let mut sum = 0.0;
        for k in -200..=200 {
            sum += resampler.kernel(0.37 - k as f64);
        }
        assert!((sum - resampler.gain).abs() < 1e-3, "DC gain {sum}");
    }
}
