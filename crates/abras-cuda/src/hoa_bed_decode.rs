//! GPU copy of `abras_core::hoa::HoaBedDecoder::decode_interleaved`
//! (`crates/abras-core/src/hoa.rs`): the order-7 (64-channel) HOA bed decode,
//! one thread per (feed, frame), bit-identical to the CPU loop.
//!
//! The kernel (`kernels/hoa_bed_decode.cu`) replays the CPU's ascending-ACN
//! accumulation from `0.0` with explicit non-contracted IEEE operations
//! (`__dmul_rn` + `__dadd_rn`), including the `w[c] != 0.0` skip that keeps a
//! zero weight from turning a NaN input into a NaN output.
//!
//! Registration lives in `lib.rs` (const, [`crate::ALL_CUDA_KERNELS`] entry,
//! module load, runtime field `hoa_bed_decode_mod`) and is owned by the
//! registry lane; this module only extends [`AbrasCudaRuntime`].

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::AbrasCudaRuntime;

/// Threads per block for [`AbrasCudaRuntime::run_hoa_bed_decode`]. One thread
/// owns one (feed, frame) output, so the block size only trades launch count
/// against per-thread register pressure; 128 matches the HOA rotation kernel.
const BED_DECODE_THREADS: u32 = 128;

/// Number of ACN/N3D channels of an order-7 HOA bus.
const HOA_CH: usize = 64;

impl AbrasCudaRuntime {
    /// Decode `frames` interleaved order-7 ACN/N3D frames into one buffer per
    /// speaker feed: the GPU copy of
    /// `abras_core::hoa::HoaBedDecoder::decode_interleaved`.
    ///
    /// `weights` is `[feed][acn]` row-major (`feeds * 64` doubles), `input` is
    /// `frames * 64` interleaved frames, and the returned vector is
    /// `[feed][frame]` row-major (`feeds * frames` doubles). The launch is
    /// device-synchronised by the output copy, so a returned `Ok` means the
    /// device finished.
    ///
    /// `terms` is the number of leading ACN terms accumulated (64 in
    /// production). The test-only `ABRAS_SABOTAGE_HOA_BED_TERMS=1` switch
    /// passes 63 to prove the bit-parity test discriminates.
    pub fn run_hoa_bed_decode(
        &self,
        weights: &[f64],
        input: &[f64],
        frames: usize,
        feeds: usize,
        terms: usize,
    ) -> Result<Vec<f64>, String> {
        if feeds == 0 {
            return Err("HOA bed decode requires feeds > 0".into());
        }
        if frames == 0 {
            return Err("HOA bed decode requires frames > 0".into());
        }
        if terms == 0 || terms > HOA_CH {
            return Err(format!(
                "HOA bed decode terms must be 1..={HOA_CH}, got {terms}"
            ));
        }
        let weight_need = feeds
            .checked_mul(HOA_CH)
            .ok_or_else(|| "HOA bed decode feed count overflow".to_string())?;
        if weights.len() != weight_need {
            return Err(format!(
                "HOA bed decode weights have {} entries, expected {weight_need} (feeds * 64)",
                weights.len()
            ));
        }
        let input_need = frames
            .checked_mul(HOA_CH)
            .ok_or_else(|| "HOA bed decode frame count overflow".to_string())?;
        if input.len() != input_need {
            return Err(format!(
                "HOA bed decode input has {} entries, expected {input_need} (frames * 64)",
                input.len()
            ));
        }
        let out_need = feeds
            .checked_mul(frames)
            .ok_or_else(|| "HOA bed decode output size overflow".to_string())?;
        if out_need > i32::MAX as usize {
            return Err("HOA bed decode output exceeds the kernel's i32 indexing".into());
        }

        let st = self.ts()?;
        let d_w = st
            .stream
            .clone_htod(weights)
            .map_err(|e| format!("htod hoa bed decode weights: {e}"))?;
        let d_in = st
            .stream
            .clone_htod(input)
            .map_err(|e| format!("htod hoa bed decode input: {e}"))?;
        let mut d_out = st
            .stream
            .alloc_zeros::<f64>(out_need)
            .map_err(|e| format!("alloc hoa bed decode output: {e}"))?;

        let func = self.kernel(&self.hoa_bed_decode_mod, "abras_hoa_bed_decode")?;
        let cfg = LaunchConfig {
            grid_dim: ((out_need as u32).div_ceil(BED_DECODE_THREADS), 1, 1),
            block_dim: (BED_DECODE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let frames_i = frames as i32;
        let feeds_i = feeds as i32;
        let terms_i = terms as i32;
        let mut b = st.stream.launch_builder(&func);
        b.arg(&d_w)
            .arg(&d_in)
            .arg(&mut d_out)
            .arg(&frames_i)
            .arg(&feeds_i)
            .arg(&terms_i);
        unsafe { b.launch(cfg) }.map_err(|e| format!("launch hoa_bed_decode: {e}"))?;

        self.ts()?
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh hoa bed decode output: {e}"))
    }
}
