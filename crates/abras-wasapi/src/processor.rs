//! The engine stage between loopback capture and the render endpoint.
//!
//! [`FrameProcessor`] is deliberately narrow: the daemon owns the device
//! clocks, and the processor owns only the sample transform. [`Bypass`] is the
//! exact pass-through (bit-identical f32 round-trip, used by the protocol and
//! engine tests and by `--bypass`), and [`PlusProcessor`] is the product path:
//! the stereo system mix enters the same `abras-core` Plus renderer the
//! PipeWire daemon uses, through the shared stereo channel map.

use abras_core::dsp::SLOTS;
use abras_core::plus::{PlusCfg, PlusProfile, Renderer, RendererMode};
use abras_daemon_core::mapping::{ChannelMap, layout_by_name};

/// One in-place stereo block transform. `buffer` is interleaved L,R and only
/// the first `frames * 2` samples are live.
pub trait FrameProcessor {
    fn process(&mut self, buffer: &mut [f32], frames: usize);

    /// Algorithmic latency in samples at the engine rate; the daemon adds it
    /// to the published device latency.
    fn latency_samples(&self) -> usize {
        0
    }
}

impl<T: FrameProcessor + ?Sized> FrameProcessor for Box<T> {
    fn process(&mut self, buffer: &mut [f32], frames: usize) {
        (**self).process(buffer, frames);
    }

    fn latency_samples(&self) -> usize {
        (**self).latency_samples()
    }
}

/// Exact pass-through: the block is unchanged.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bypass;

impl FrameProcessor for Bypass {
    fn process(&mut self, _buffer: &mut [f32], _frames: usize) {}
}

/// The product path: stereo loopback -> Plus binaural renderer.
pub struct PlusProcessor {
    renderer: Renderer,
    /// Renderer slot for each of the two input channels (FL, FR).
    slots: [usize; 2],
    left: Vec<f64>,
    right: Vec<f64>,
    out_l: Vec<f64>,
    out_r: Vec<f64>,
}

impl PlusProcessor {
    /// Build the Plus renderer at `sample_rate` for blocks up to
    /// `capacity_frames`. Construction synthesizes the kernel bank and is a
    /// startup cost, never an audio-thread operation.
    pub fn new(sample_rate: u32, capacity_frames: usize) -> Result<Self, String> {
        let layout = layout_by_name("stereo")
            .ok_or_else(|| "the shared mapping has no `stereo` layout".to_string())?;
        let map = ChannelMap::from_layout(&layout).map_err(|error| error.to_string())?;
        if map.channels.len() != 2 {
            return Err(format!(
                "the stereo map resolved to {} channels",
                map.channels.len()
            ));
        }
        let renderer = Renderer::new(
            RendererMode::Plus,
            PlusCfg::from_profile(PlusProfile::Studio),
            map.mask,
            sample_rate,
        );
        Ok(Self {
            renderer,
            slots: [map.channels[0].slot, map.channels[1].slot],
            left: vec![0.0; capacity_frames],
            right: vec![0.0; capacity_frames],
            out_l: vec![0.0; capacity_frames],
            out_r: vec![0.0; capacity_frames],
        })
    }

    /// The renderer's algorithmic latency in samples at the engine rate.
    #[must_use]
    pub fn latency_samples(&self) -> usize {
        self.renderer.latency_samples()
    }
}

impl FrameProcessor for PlusProcessor {
    fn process(&mut self, buffer: &mut [f32], frames: usize) {
        let frames = frames.min(self.left.len()).min(buffer.len() / 2);
        for frame in 0..frames {
            self.left[frame] = f64::from(buffer[frame * 2]);
            self.right[frame] = f64::from(buffer[frame * 2 + 1]);
        }
        let mut inputs: [Option<&[f64]>; SLOTS] = [None; SLOTS];
        inputs[self.slots[0]] = Some(&self.left[..frames]);
        inputs[self.slots[1]] = Some(&self.right[..frames]);
        self.renderer.process(
            &inputs,
            &mut self.out_l[..frames],
            &mut self.out_r[..frames],
            frames,
        );
        for frame in 0..frames {
            buffer[frame * 2] = self.out_l[frame] as f32;
            buffer[frame * 2 + 1] = self.out_r[frame] as f32;
        }
    }

    fn latency_samples(&self) -> usize {
        self.renderer.latency_samples()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bypass_is_bit_exact() {
        let input: Vec<f32> = (0..960).map(|i| (i as f32) * 0.125 - 60.0).collect();
        let mut buffer = input.clone();
        Bypass.process(&mut buffer, 480);
        assert_eq!(buffer, input);
    }
}
