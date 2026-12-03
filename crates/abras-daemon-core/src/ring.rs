//! A fixed-capacity stereo queue between the sink's capture callback and the
//! playback callback.
//!
//! The capture and playback sides are independent: a capture buffer can
//! arrive before the playback side asks for one, and a playback request can
//! arrive with nothing queued.
//! The queue absorbs both, counts every frame it had to drop or invent, and
//! never allocates after construction.

/// Interleaved stereo (L, R) ring buffer, measured in frames.
#[derive(Debug)]
pub struct StereoRing {
    data: Vec<f32>,
    capacity: usize,
    read: usize,
    filled: usize,
    /// Frames dropped because the producer outran the queue (oldest dropped).
    pub overrun_frames: u64,
    /// Frames of silence invented because the producer fell behind.
    pub underrun_frames: u64,
}

impl StereoRing {
    pub fn new(capacity_frames: usize) -> Self {
        let capacity = capacity_frames.max(1);
        Self {
            data: vec![0.0; capacity * 2],
            capacity,
            read: 0,
            filled: 0,
            overrun_frames: 0,
            underrun_frames: 0,
        }
    }

    pub fn capacity_frames(&self) -> usize {
        self.capacity
    }

    pub fn available_frames(&self) -> usize {
        self.filled
    }

    /// Queue `min(l.len(), r.len())` frames. On overflow the oldest frame is
    /// dropped, so the queue always holds the most recent audio.
    pub fn push(&mut self, l: &[f32], r: &[f32]) -> usize {
        let frames = l.len().min(r.len());
        for i in 0..frames {
            if self.filled == self.capacity {
                self.read = (self.read + 1) % self.capacity;
                self.filled -= 1;
                self.overrun_frames += 1;
            }
            let write = (self.read + self.filled) % self.capacity;
            self.data[write * 2] = l[i];
            self.data[write * 2 + 1] = r[i];
            self.filled += 1;
        }
        frames
    }

    /// Queue interleaved frames (`[L, R, L, R, …]`), dropping the oldest on
    /// overflow. Returns the number of frames queued.
    pub fn push_interleaved(&mut self, input: &[f32]) -> usize {
        let frames = input.len() / 2;
        for i in 0..frames {
            if self.filled == self.capacity {
                self.read = (self.read + 1) % self.capacity;
                self.filled -= 1;
                self.overrun_frames += 1;
            }
            let write = (self.read + self.filled) % self.capacity;
            self.data[write * 2] = input[i * 2];
            self.data[write * 2 + 1] = input[i * 2 + 1];
            self.filled += 1;
        }
        frames
    }

    /// Dequeue into two planar slices, zero-filling whatever is missing.
    /// Returns the number of frames that came from real audio.
    pub fn pop_into(&mut self, out_l: &mut [f32], out_r: &mut [f32]) -> usize {
        let want = out_l.len().min(out_r.len());
        let real = want.min(self.filled);
        for i in 0..real {
            let index = (self.read + i) % self.capacity;
            out_l[i] = self.data[index * 2];
            out_r[i] = self.data[index * 2 + 1];
        }
        self.read = (self.read + real) % self.capacity;
        self.filled -= real;
        if real < want {
            out_l[real..want].fill(0.0);
            out_r[real..want].fill(0.0);
            self.underrun_frames += (want - real) as u64;
        }
        real
    }

    /// Dequeue into one interleaved slice (`[L, R, L, R, …]`), zero-filling
    /// whatever is missing. Returns the number of real frames.
    pub fn pop_interleaved(&mut self, out: &mut [f32]) -> usize {
        let want = out.len() / 2;
        let real = want.min(self.filled);
        for i in 0..real {
            let index = (self.read + i) % self.capacity;
            out[i * 2] = self.data[index * 2];
            out[i * 2 + 1] = self.data[index * 2 + 1];
        }
        self.read = (self.read + real) % self.capacity;
        self.filled -= real;
        if real < want {
            out[real * 2..want * 2].fill(0.0);
            self.underrun_frames += (want - real) as u64;
        }
        real
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_preserves_order_and_channels() {
        let mut ring = StereoRing::new(4);
        assert_eq!(ring.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]), 3);
        let (mut l, mut r) = ([0.0; 2], [0.0; 2]);
        assert_eq!(ring.pop_into(&mut l, &mut r), 2);
        assert_eq!(l, [1.0, 2.0]);
        assert_eq!(r, [-1.0, -2.0]);
        // Fill past the wrap point.
        assert_eq!(ring.push(&[4.0, 5.0, 6.0], &[-4.0, -5.0, -6.0]), 3);
        let (mut l, mut r) = ([0.0; 4], [0.0; 4]);
        assert_eq!(ring.pop_into(&mut l, &mut r), 4);
        assert_eq!(l, [3.0, 4.0, 5.0, 6.0]);
        assert_eq!(r, [-3.0, -4.0, -5.0, -6.0]);
        // One frame was left after the first pop; three more exactly fill the
        // four-frame ring, so nothing is dropped.
        assert_eq!(ring.overrun_frames, 0);
        assert_eq!(ring.underrun_frames, 0);
    }

    #[test]
    fn overflow_keeps_the_newest_frames_and_counts_the_loss() {
        let mut ring = StereoRing::new(4);
        ring.push(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[0.0; 6]);
        assert_eq!(ring.available_frames(), 4);
        assert_eq!(ring.overrun_frames, 2);
        let (mut l, mut r) = ([0.0; 4], [0.0; 4]);
        ring.pop_into(&mut l, &mut r);
        assert_eq!(l, [3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn underrun_returns_silence_and_counts_it() {
        let mut ring = StereoRing::new(4);
        let (mut l, mut r) = ([9.0; 4], [9.0; 4]);
        assert_eq!(ring.pop_into(&mut l, &mut r), 0);
        assert_eq!(l, [0.0; 4]);
        assert_eq!(r, [0.0; 4]);
        assert_eq!(ring.underrun_frames, 4);
    }

    #[test]
    fn arbitrary_producer_and_consumer_chunk_sizes_reconstruct_the_signal() {
        let frames = 1000usize;
        let left: Vec<f32> = (0..frames).map(|i| i as f32 * 0.5).collect();
        let right: Vec<f32> = (0..frames).map(|i| -(i as f32) * 0.25).collect();
        let mut ring = StereoRing::new(37);
        let mut out_l = Vec::with_capacity(frames);
        let mut out_r = Vec::with_capacity(frames);
        let mut produced = 0usize;
        let mut consumed = 0usize;
        let producer_chunks = [1usize, 7, 13, 64, 3, 200];
        let consumer_chunks = [5usize, 64, 1, 111, 32];
        let mut pi = 0;
        let mut ci = 0;
        while consumed < frames {
            if ring.available_frames() == 0 {
                // Never push more than the queue can hold, so a chunk larger
                // than the ring cannot silently drop its own oldest frames.
                let n = producer_chunks[pi % producer_chunks.len()]
                    .min(frames - produced)
                    .min(ring.capacity_frames());
                ring.push(
                    &left[produced..produced + n],
                    &right[produced..produced + n],
                );
                produced += n;
                pi += 1;
            } else {
                // Consume only what is queued; a partial pop would zero-fill
                // and make the reconstructed signal longer than the input.
                let n = consumer_chunks[ci % consumer_chunks.len()]
                    .min(ring.available_frames())
                    .min(frames - consumed);
                let mut l = vec![0.0; n];
                let mut r = vec![0.0; n];
                assert_eq!(ring.pop_into(&mut l, &mut r), n);
                out_l.extend_from_slice(&l);
                out_r.extend_from_slice(&r);
                consumed += n;
                ci += 1;
            }
        }
        assert_eq!(out_l, left);
        assert_eq!(out_r, right);
        assert_eq!(ring.overrun_frames, 0);
        assert_eq!(ring.underrun_frames, 0);
    }

    #[test]
    fn interleaved_push_matches_planar_push() {
        let mut a = StereoRing::new(8);
        let mut b = StereoRing::new(8);
        a.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        b.push_interleaved(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0]);
        let (mut al, mut ar) = ([0.0; 3], [0.0; 3]);
        let (mut bl, mut br) = ([0.0; 3], [0.0; 3]);
        a.pop_into(&mut al, &mut ar);
        b.pop_into(&mut bl, &mut br);
        assert_eq!((al, ar), (bl, br));

        // A buffer past capacity drops the oldest frames in both forms.
        let mut a = StereoRing::new(4);
        let mut b = StereoRing::new(4);
        a.push(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[0.0; 6]);
        b.push_interleaved(&[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0]);
        assert_eq!(a.overrun_frames, b.overrun_frames);
        let (mut al, mut ar) = ([0.0; 4], [0.0; 4]);
        let (mut bl, mut br) = ([0.0; 4], [0.0; 4]);
        a.pop_into(&mut al, &mut ar);
        b.pop_into(&mut bl, &mut br);
        assert_eq!((al, ar), (bl, br));
    }

    #[test]
    fn interleaved_pop_matches_planar_pop() {
        let mut a = StereoRing::new(8);
        let mut b = StereoRing::new(8);
        a.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        b.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        let (mut l, mut r) = ([0.0; 4], [0.0; 4]);
        a.pop_into(&mut l, &mut r);
        let mut interleaved = [0.0; 8];
        b.pop_interleaved(&mut interleaved);
        assert_eq!(interleaved, [1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 0.0, 0.0]);
        assert_eq!(l, [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(r, [-1.0, -2.0, -3.0, 0.0]);
    }
}
