//! The fixed PDC delay the dry path passes through.
//!
//! The v2 relay plane is client-to-daemon: the shell sends the host's stereo
//! mix to the daemon, and the daemon renders it to its own output device. The
//! plugin's own output is therefore the dry mix, delayed by the daemon's
//! reported `pdc_frames = pre_roll_frames + latency_samples` so that what the
//! host monitors through the plugin lands in time with what the daemon emits.
//! While no session is open the reported latency is 0 and the dry path is
//! direct (the host compensates nothing); a session that opens later engages
//! the delay behind a 5 ms equal-gain crossfade rather than stepping the
//! output.
//!
//! The buffer is allocated once in `open_session`, so [`PdcDelay::process`] is
//! allocation-free, lock-free and syscall-free. It also never indexes out of
//! bounds: the delay is clamped to the buffer capacity.

/// Interleaved stereo delay line with a short crossfade when the delay changes.
pub struct PdcDelay {
    /// Interleaved L/R, `2 * capacity` samples.
    buffer: Box<[f32]>,
    capacity: usize,
    /// Next frame slot to write.
    write: usize,
    /// Frames written since the last reset; bounds the delay read until the
    /// buffer has been primed.
    written: u64,
    /// The delay the output currently runs at.
    current: u32,
    /// Frames left in the current crossfade; 0 means no crossfade.
    ramp_left: u32,
    ramp_total: u32,
}

impl std::fmt::Debug for PdcDelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdcDelay")
            .field("capacity", &self.capacity)
            .field("current", &self.current)
            .field("written", &self.written)
            .finish()
    }
}

impl PdcDelay {
    /// Build a delay line of `capacity_frames` and start at `initial_delay`.
    /// Both are fixed for the activation, so the first block never crossfades.
    #[must_use]
    pub fn new(capacity_frames: usize, initial_delay: u32, ramp_frames: u32) -> Self {
        let capacity = capacity_frames.max(1);
        let mut buffer = Vec::with_capacity(capacity * 2);
        buffer.resize(capacity * 2, 0.0);
        Self {
            buffer: buffer.into_boxed_slice(),
            capacity,
            write: 0,
            written: 0,
            current: initial_delay.min(capacity as u32),
            ramp_left: 0,
            ramp_total: ramp_frames.max(1),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub fn current_delay(&self) -> u32 {
        self.current
    }

    /// Re-arm at a new initial delay without a crossfade. Used only when a
    /// fresh activation is prepared before the first `process` call.
    pub fn reset_to(&mut self, initial_delay: u32) {
        self.buffer.fill(0.0);
        self.write = 0;
        self.written = 0;
        self.current = initial_delay.min(self.capacity as u32);
        self.ramp_left = 0;
    }

    /// Delay one stereo block. `delay` is the daemon's reported PDC for this
    /// activation; it is normally constant, and a change is crossfaded over
    /// `ramp_frames` samples.
    pub fn process(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        delay: u32,
    ) {
        let frames = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        if frames == 0 {
            return;
        }
        let target = delay.min(self.capacity as u32);
        let previous = self.current;
        let crossfading = target != previous;
        if crossfading {
            self.current = target;
            self.ramp_left = self.ramp_total;
        }

        for frame in 0..frames {
            let l = in_l[frame];
            let r = in_r[frame];

            // Read before writing: at `delay == capacity` the read slot is the
            // one about to be overwritten, so writing first would return the
            // current sample instead of the one from `capacity` frames ago.
            let direct_l = l;
            let direct_r = r;
            let (previous_l, previous_r) = self.read_delayed(previous);
            let (target_l, target_r) = self.read_delayed(target);

            let slot = self.write * 2;
            self.buffer[slot] = l;
            self.buffer[slot + 1] = r;

            let (out_l_sample, out_r_sample) = if self.ramp_left > 0 {
                // Equal-gain (linear) crossfade: the two endpoints sum to the
                // same amplitude, so a dry/wet style switch never bumps.
                let done = self.ramp_total - self.ramp_left;
                let t = done as f32 / self.ramp_total as f32;
                let (from_l, from_r) =
                    mode_output(previous, previous_l, previous_r, direct_l, direct_r);
                let (to_l, to_r) = mode_output(target, target_l, target_r, direct_l, direct_r);
                self.ramp_left -= 1;
                (from_l + (to_l - from_l) * t, from_r + (to_r - from_r) * t)
            } else {
                mode_output(target, target_l, target_r, direct_l, direct_r)
            };

            out_l[frame] = out_l_sample;
            out_r[frame] = out_r_sample;

            self.write += 1;
            if self.write == self.capacity {
                self.write = 0;
            }
            self.written = self.written.saturating_add(1);
        }
    }

    /// The delayed pair for `delay` frames ago. Before the line is primed the
    /// answer is silence: the host has been told to compensate, so emitting
    /// direct audio there would play the block twice.
    fn read_delayed(&self, delay: u32) -> (f32, f32) {
        if delay == 0 || self.written < u64::from(delay) {
            return (0.0, 0.0);
        }
        let index = (self.write + self.capacity - delay as usize) % self.capacity;
        (self.buffer[index * 2], self.buffer[index * 2 + 1])
    }
}

fn mode_output(
    delay: u32,
    delayed_l: f32,
    delayed_r: f32,
    direct_l: f32,
    direct_r: f32,
) -> (f32, f32) {
    if delay == 0 {
        (direct_l, direct_r)
    } else {
        (delayed_l, delayed_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_delay_is_direct_passthrough() {
        let mut delay = PdcDelay::new(64, 0, 240);
        let input = [0.1f32, 0.2, 0.3, 0.4];
        let mut out_l = [0.0f32; 2];
        let mut out_r = [0.0f32; 2];
        delay.process(&input[..2], &input[2..], &mut out_l, &mut out_r, 0);
        assert_eq!(out_l, [0.1, 0.2]);
        assert_eq!(out_r, [0.3, 0.4]);
    }

    #[test]
    fn a_fixed_delay_emits_the_input_exactly_delay_frames_later() {
        let mut delay = PdcDelay::new(16, 4, 1);
        let mut output = Vec::new();
        for block in 0..8 {
            let in_l = [block as f32; 2];
            let in_r = [block as f32 + 0.5; 2];
            let mut out_l = [0.0f32; 2];
            let mut out_r = [0.0f32; 2];
            delay.process(&in_l, &in_r, &mut out_l, &mut out_r, 4);
            output.push((out_l, out_r));
        }
        // Frames 0..4 are silence (the line is priming); block 2 is the first
        // block that reads a primed frame (block 0's zeros), and block 3 reads
        // block 1's ones. The value written `delay` frames earlier is exact.
        assert_eq!(output[0].0, [0.0, 0.0]);
        assert_eq!(output[1].0, [0.0, 0.0]);
        assert_eq!(output[2].0, [0.0, 0.0]);
        assert_eq!(output[3].0, [1.0, 1.0]);
        assert_eq!(output[4].0, [2.0, 2.0]);
        assert_eq!(output[4].1, [2.5, 2.5]);
    }

    #[test]
    fn changing_the_delay_crossfades_instead_of_stepping() {
        let mut delay = PdcDelay::new(64, 0, 4);
        let zeros = [0.0f32; 4];
        let ones = [1.0f32; 4];
        let mut out_l = [0.0f32; 4];
        let mut out_r = [0.0f32; 4];
        // Prime the line with zeros so the delayed pair is silence while the
        // direct pair is 1.0.
        delay.process(&zeros, &zeros, &mut out_l, &mut out_r, 0);
        delay.process(&zeros, &zeros, &mut out_l, &mut out_r, 0);
        assert_eq!(out_l, [0.0; 4]);
        // Engage a 4-frame delay whose primed content is silence: the ramp
        // steps the output down over four samples instead of jumping.
        delay.process(&ones, &ones, &mut out_l, &mut out_r, 4);
        assert_eq!(out_l, [1.0, 0.75, 0.5, 0.25]);
        // After the ramp the delayed (now primed) ones are emitted.
        delay.process(&ones, &ones, &mut out_l, &mut out_r, 4);
        assert_eq!(out_l, [1.0; 4]);
    }

    #[test]
    fn delay_is_clamped_to_the_buffer_capacity() {
        let mut delay = PdcDelay::new(8, 1_000, 1);
        assert_eq!(delay.current_delay(), 8);
        let ones = [1.0f32; 4];
        let mut out_l = [0.0f32; 4];
        let mut out_r = [0.0f32; 4];
        // A full-capacity delay primes for 8 frames, then the first four
        // input frames emerge exactly (the read slot is no longer clobbered by
        // the write).
        delay.process(&ones, &ones, &mut out_l, &mut out_r, 1_000);
        assert_eq!(out_l, [0.0; 4]);
        delay.process(&ones, &ones, &mut out_l, &mut out_r, 1_000);
        assert_eq!(out_l, [0.0; 4]);
        delay.process(&ones, &ones, &mut out_l, &mut out_r, 1_000);
        assert_eq!(out_l, [1.0; 4]);
    }
}
