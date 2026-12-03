//! Lock-free single-producer/single-consumer stereo ring.
//!
//! The producer is the host's audio thread ([`crate::ShellCore::process`]);
//! the consumer is the relay worker thread. Nothing here allocates after
//! [`AudioRing::new`], takes a lock, or calls into the OS, so it is safe on the
//! realtime path. Stereo frames live in two `AtomicU32` slots holding the f32
//! bits, which is what lets the ring be a safe abstraction: there is no
//! `UnsafeCell` anywhere, and the crate stays `#![forbid(unsafe_code)]`.
//!
//! Memory ordering: the producer publishes `head` with `Release` after writing
//! the slots and loads `tail` with `Acquire`; the consumer loads `head` with
//! `Acquire` before reading and publishes `tail` with `Release`. Each side is
//! the only writer of its own index. When the ring is full the producer drops
//! the *newest* frames and counts them; dropping old frames would desynchronise
//! the daemon's running timeline position, while a short block is a plain
//! content gap the daemon already counts as an underrun.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// A preallocated stereo SPSC queue.
pub struct AudioRing {
    /// Interleaved L/R f32 bits, `2 * capacity` slots.
    data: Box<[AtomicU32]>,
    /// `capacity - 1`, valid because capacity is a power of two.
    mask: usize,
    capacity: usize,
    /// Next frame index the producer will write.
    head: AtomicUsize,
    /// Next frame index the consumer will read.
    tail: AtomicUsize,
    dropped_frames: AtomicU64,
}

impl std::fmt::Debug for AudioRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioRing")
            .field("capacity", &self.capacity)
            .field("queued", &self.queued_frames())
            .field("dropped_frames", &self.dropped_frames())
            .finish()
    }
}

impl AudioRing {
    /// Build a ring with at least `capacity_frames` frames, rounded up to a
    /// power of two and floored at 64. Allocates once, here, off the audio
    /// thread.
    #[must_use]
    pub fn new(capacity_frames: usize) -> Self {
        let capacity = capacity_frames.max(64).next_power_of_two();
        let mut data = Vec::with_capacity(capacity * 2);
        data.resize_with(capacity * 2, || AtomicU32::new(0));
        Self {
            data: data.into_boxed_slice(),
            mask: capacity - 1,
            capacity,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            dropped_frames: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn queued_frames(&self) -> usize {
        self.head
            .load(Ordering::Acquire)
            .wrapping_sub(self.tail.load(Ordering::Acquire))
    }

    #[cfg(test)]
    #[must_use]
    pub fn free_frames(&self) -> usize {
        self.capacity - self.queued_frames()
    }

    #[must_use]
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }

    /// Producer: append up to `left.len()` stereo frames. Returns the number
    /// actually queued; frames that did not fit are dropped and counted.
    /// Allocation-free, lock-free, syscall-free.
    pub fn push_stereo(&self, left: &[f32], right: &[f32]) -> usize {
        let frames = left.len().min(right.len());
        if frames == 0 {
            return 0;
        }
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let free = self.capacity - head.wrapping_sub(tail);
        let pushed = frames.min(free);
        for frame in 0..pushed {
            let slot = (head.wrapping_add(frame) & self.mask) * 2;
            self.data[slot].store(left[frame].to_bits(), Ordering::Relaxed);
            self.data[slot + 1].store(right[frame].to_bits(), Ordering::Relaxed);
        }
        self.head
            .store(head.wrapping_add(pushed), Ordering::Release);
        if pushed < frames {
            self.dropped_frames
                .fetch_add((frames - pushed) as u64, Ordering::Relaxed);
        }
        pushed
    }

    /// Consumer: pop up to `out.len() / 2` interleaved stereo frames. Returns
    /// the number of frames written. Allocation-free and lock-free.
    pub fn pop_interleaved(&self, out: &mut [f32]) -> usize {
        let want = out.len() / 2;
        if want == 0 {
            return 0;
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let available = head.wrapping_sub(tail);
        let popped = want.min(available);
        for frame in 0..popped {
            let slot = (tail.wrapping_add(frame) & self.mask) * 2;
            out[frame * 2] = f32::from_bits(self.data[slot].load(Ordering::Relaxed));
            out[frame * 2 + 1] = f32::from_bits(self.data[slot + 1].load(Ordering::Relaxed));
        }
        self.tail
            .store(tail.wrapping_add(popped), Ordering::Release);
        popped
    }

    /// Consumer only: discard everything queued (session restart, bypass
    /// entry). Never called from the producer side.
    pub fn clear(&self) {
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_frames_round_trip_in_order() {
        let ring = AudioRing::new(64);
        let left: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let right: Vec<f32> = (0..32).map(|i| -(i as f32)).collect();
        assert_eq!(ring.push_stereo(&left, &right), 32);
        assert_eq!(ring.queued_frames(), 32);

        let mut out = vec![0.0f32; 64];
        assert_eq!(ring.pop_interleaved(&mut out), 32);
        for frame in 0..32 {
            assert_eq!(out[frame * 2], frame as f32);
            assert_eq!(out[frame * 2 + 1], -(frame as f32));
        }
        assert_eq!(ring.queued_frames(), 0);
    }

    #[test]
    fn full_ring_drops_the_newest_block_without_blocking() {
        let ring = AudioRing::new(64);
        let block = [0.25f32; 64];
        assert_eq!(ring.push_stereo(&block, &block), 64);
        assert_eq!(ring.free_frames(), 0);
        assert_eq!(ring.push_stereo(&block, &block), 0);
        assert_eq!(ring.dropped_frames(), 64);
        assert_eq!(ring.queued_frames(), 64);
    }

    #[test]
    fn clear_discards_queued_audio() {
        let ring = AudioRing::new(64);
        let block = [0.5f32; 16];
        assert_eq!(ring.push_stereo(&block, &block), 16);
        ring.clear();
        assert_eq!(ring.queued_frames(), 0);
        let mut out = [0.0f32; 32];
        assert_eq!(ring.pop_interleaved(&mut out), 0);
    }
}
