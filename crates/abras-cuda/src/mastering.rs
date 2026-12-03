//! GPU counterparts of the mastering stages.
//!
//! Three stages, one module each:
//!
//! * [`CudaTruePeak`] — the ITU-R BS.1770-5 Annex 2 polyphase true-peak
//!   detector (`abras-core/src/tp.rs`), streaming: every call returns the same
//!   per-input-sample peak `Detector::push` returns, and the carried refine pair
//!   crosses calls, so a sequence of blocks reads exactly like one run.
//! * [`CudaLoudness`] — the K-weighting biquads and 100 ms hop powers of
//!   `LoudnessMeter::push`. The gating histogram and report formatting stay on
//!   the host: they are bookkeeping over these powers, not signal processing.
//! * [`CudaLimiter`] — `Limiter::step` in `LimiterStyle::Transparent`, with the
//!   side-chain detector run through [`CudaTruePeak`] first. `Punchy` and link
//!   weights outside `{0, 0.25, 0.5, 0.75, 1}` are rejected rather than
//!   silently approximated; see `kernels/mastering_limiter.cu`.
//!
//! These APIs take primitives, not `abras-core` types: `abras-cuda` stays
//! dependency-free so `abras-core` can depend on it, never the reverse. The
//! caller builds a plan from the public `Cfg`/`Ratio` accessors.
//!
//! Every stage has an env-gated sabotage lever (`ABRAS_SABOTAGE_MASTERING_*`)
//! that perturbs a kernel argument; the verify parity checks go red under it.

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use crate::{
    AbrasCudaRuntime, KERNEL_MASTERING_LIMITER_CU, KERNEL_MASTERING_LOUDNESS_CU,
    KERNEL_MASTERING_TP_CU,
};

const TP_INTERP: &str = "abras_mastering_tp_interp_f64";
const TP_PEAKS: &str = "abras_mastering_tp_peaks_f64";
const LOUDNESS_KWEIGHT: &str = "abras_mastering_loudness_kweight_f64";
const LOUDNESS_HOPS: &str = "abras_mastering_loudness_hop_powers_f64";
const LIMITER_PROCESS: &str = "abras_mastering_limiter_process_f64";

fn launch_config(total: usize, block: u32) -> LaunchConfig {
    let grid = total.div_ceil(block as usize).max(1) as u32;
    LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

// ---------------------------------------------------------------------------
// True peak
// ---------------------------------------------------------------------------

/// Everything `kernels/mastering_tp.cu` needs, computed by the caller from a
/// `tp::Ratio`: `coeffs` is `ratio.branches()` flattened phase-major, oldest
/// tap first.
#[derive(Clone, Debug)]
pub struct TruePeakPlan {
    pub taps: usize,
    pub phases: usize,
    pub lag: usize,
    pub refine: bool,
    pub floor_sample: bool,
    pub taps_even: bool,
    pub coeffs: Vec<f64>,
}

impl TruePeakPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.taps == 0 || self.phases == 0 || self.phases > 32 {
            return Err(format!(
                "true-peak plan needs 1..=32 phases and taps >= 1 (got {} phases, {} taps)",
                self.phases, self.taps
            ));
        }
        if self.coeffs.len() != self.taps * self.phases {
            return Err(format!(
                "true-peak plan has {} coefficients, expected {} x {} = {}",
                self.coeffs.len(),
                self.phases,
                self.taps,
                self.taps * self.phases
            ));
        }
        if self.coeffs.iter().any(|c| !c.is_finite()) {
            return Err("true-peak plan contains a non-finite coefficient".into());
        }
        Ok(())
    }
}

/// Streaming true-peak detector over one or more channels.
pub struct CudaTruePeak {
    plan: TruePeakPlan,
    coeffs: CudaSlice<f64>,
    history: Vec<Vec<f64>>,
    older: Vec<f64>,
    newest: Vec<f64>,
    peak: Vec<f64>,
}

impl CudaTruePeak {
    pub fn new(rt: &AbrasCudaRuntime, plan: TruePeakPlan, channels: usize) -> Result<Self, String> {
        plan.validate()?;
        if channels == 0 {
            return Err("true-peak detector needs at least one channel".into());
        }
        let coeffs = rt
            .ts()?
            .stream
            .clone_htod(&plan.coeffs)
            .map_err(|e| format!("htod true-peak coefficients: {e}"))?;
        Ok(Self {
            history: vec![vec![0.0; plan.taps - 1]; channels],
            older: vec![0.0; channels],
            newest: vec![0.0; channels],
            peak: vec![0.0; channels],
            coeffs,
            plan,
        })
    }

    /// Feed one channel's block; returns the per-input-sample peak values
    /// exactly as `tp::Detector::push` returns them.
    pub fn push(
        &mut self,
        rt: &AbrasCudaRuntime,
        ch: usize,
        block: &[f64],
    ) -> Result<Vec<f64>, String> {
        if ch >= self.history.len() {
            return Err(format!(
                "true-peak channel {ch} out of range (0..{})",
                self.history.len()
            ));
        }
        let n = block.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let taps = self.plan.taps;
        let pad = taps - 1;
        let mut padded = Vec::with_capacity(pad + n);
        padded.extend_from_slice(&self.history[ch]);
        padded.extend(block.iter().map(|&v| if v.is_finite() { v } else { 0.0 }));

        let st = rt.ts()?;
        let d_padded = st
            .stream
            .clone_htod(&padded)
            .map_err(|e| format!("htod true-peak input: {e}"))?;
        let total = n * self.plan.phases;
        let mut d_grid = st
            .stream
            .alloc_zeros::<f64>(total)
            .map_err(|e| format!("alloc true-peak grid: {e}"))?;

        // The sabotage lever shortens the dot product by one tap while the
        // padded input and coefficient table keep their real stride. The kernel
        // then reads a shifted coefficient row: a deterministic perturbation of
        // the interpolated grid, never an out-of-bounds access (taps >= 2 for
        // every audited ratio; a 1-tap plan is clamped).
        let taps_arg = if crate::mastering_tp_sabotage() {
            taps.saturating_sub(1).max(1)
        } else {
            taps
        };
        let func = rt.kernel(&rt.mastering_tp_mod, TP_INTERP)?;
        let cfg = launch_config(total, 256);
        let channels_i = 1i32;
        let taps_i = taps_arg as i32;
        let phases_i = self.plan.phases as i32;
        let n_i = n as i32;
        {
            let mut b = st.stream.launch_builder(&func);
            b.arg(&d_padded)
                .arg(&self.coeffs)
                .arg(&channels_i)
                .arg(&taps_i)
                .arg(&phases_i)
                .arg(&n_i)
                .arg(&mut d_grid);
            unsafe { b.launch(cfg) }.map_err(|e| format!("launch true-peak interp: {e}"))?;
        }

        let mut d_per_sample = st
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc true-peak samples: {e}"))?;
        let mut d_tail = st
            .stream
            .alloc_zeros::<f64>(2)
            .map_err(|e| format!("alloc true-peak tail: {e}"))?;
        let mut d_last = st
            .stream
            .alloc_zeros::<f64>(1)
            .map_err(|e| format!("alloc true-peak last: {e}"))?;
        let d_older = st
            .stream
            .clone_htod(&[self.older[ch]])
            .map_err(|e| format!("htod true-peak older: {e}"))?;
        let d_newest = st
            .stream
            .clone_htod(&[self.newest[ch]])
            .map_err(|e| format!("htod true-peak newest: {e}"))?;
        let lag_i = self.plan.lag as i32;
        let taps_even_i = i32::from(self.plan.taps_even);
        let refine_i = i32::from(self.plan.refine);
        let floor_i = i32::from(self.plan.floor_sample);
        let func = rt.kernel(&rt.mastering_tp_mod, TP_PEAKS)?;
        {
            let mut b = st.stream.launch_builder(&func);
            b.arg(&d_grid)
                .arg(&d_padded)
                .arg(&channels_i)
                .arg(&taps_i)
                .arg(&phases_i)
                .arg(&n_i)
                .arg(&lag_i)
                .arg(&taps_even_i)
                .arg(&refine_i)
                .arg(&floor_i)
                .arg(&d_older)
                .arg(&d_newest)
                .arg(&mut d_per_sample)
                .arg(&mut d_tail)
                .arg(&mut d_last);
            unsafe { b.launch(launch_config(n, 128)) }
                .map_err(|e| format!("launch true-peak peaks: {e}"))?;
        }

        let per_sample = st
            .stream
            .clone_dtoh(&d_per_sample)
            .map_err(|e| format!("dtoh true-peak samples: {e}"))?;
        let tail = st
            .stream
            .clone_dtoh(&d_tail)
            .map_err(|e| format!("dtoh true-peak tail: {e}"))?;
        let last = st
            .stream
            .clone_dtoh(&d_last)
            .map_err(|e| format!("dtoh true-peak last: {e}"))?;

        if pad > 0 {
            self.history[ch] = padded[padded.len() - pad..].to_vec();
        }
        self.older[ch] = tail[0];
        self.newest[ch] = tail[1];
        let mut block_peak = last[0];
        for &p in &per_sample {
            if p > block_peak {
                block_peak = p;
            }
        }
        if block_peak > self.peak[ch] {
            self.peak[ch] = block_peak;
        }
        Ok(per_sample)
    }

    /// Feed `n` zero samples, finishing the filter's memory exactly as
    /// `TruePeak::drain` does.
    pub fn drain(&mut self, rt: &AbrasCudaRuntime, ch: usize, n: usize) -> Result<(), String> {
        let zeros = vec![0.0; n];
        self.push(rt, ch, &zeros).map(|_| ())
    }

    #[must_use]
    pub fn peak(&self) -> f64 {
        self.peak.iter().copied().fold(0.0, f64::max)
    }

    #[must_use]
    pub fn per_channel_peak(&self) -> &[f64] {
        &self.peak
    }

    /// Start a new reporting window over the same stream: clear the reading,
    /// keep the filter memory (the `Detector::reset_peak` contract).
    pub fn reset_peak(&mut self) {
        self.peak.fill(0.0);
    }

    /// Forget the stream: clear the reading and the filter memory.
    pub fn clear(&mut self) {
        self.peak.fill(0.0);
        self.older.fill(0.0);
        self.newest.fill(0.0);
        for h in &mut self.history {
            h.fill(0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Loudness
// ---------------------------------------------------------------------------

/// K-weighting coefficients and hop length from `LoudnessMeter`.
#[derive(Clone, Debug)]
pub struct LoudnessPlan {
    pub hop: usize,
    /// Stage 1 then stage 2, each `[b0, b1, b2, a1, a2]`.
    pub coeffs: [[f64; 5]; 2],
}

impl LoudnessPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.hop == 0 {
            return Err("loudness plan needs a non-zero hop".into());
        }
        if self.coeffs.iter().flatten().any(|c| !c.is_finite()) {
            return Err("loudness plan contains a non-finite coefficient".into());
        }
        Ok(())
    }
}

/// Streaming stereo K-weighting meter.
pub struct CudaLoudness {
    plan: LoudnessPlan,
    state: CudaSlice<f64>,
    pending_l: Vec<f64>,
    pending_r: Vec<f64>,
}

impl CudaLoudness {
    pub fn new(rt: &AbrasCudaRuntime, plan: LoudnessPlan) -> Result<Self, String> {
        plan.validate()?;
        let state = rt
            .ts()?
            .stream
            .alloc_zeros::<f64>(8)
            .map_err(|e| format!("alloc loudness state: {e}"))?;
        Ok(Self {
            plan,
            state,
            pending_l: Vec::new(),
            pending_r: Vec::new(),
        })
    }

    /// Feed a stereo block and return every complete 100 ms hop power it closed.
    /// A trailing partial hop is carried into the next call.
    pub fn push(
        &mut self,
        rt: &AbrasCudaRuntime,
        left: &[f64],
        right: &[f64],
    ) -> Result<Vec<f64>, String> {
        let n = left.len().min(right.len());
        if n == 0 {
            return Ok(Vec::new());
        }
        let st = rt.ts()?;
        let d_l = st
            .stream
            .clone_htod(&left[..n])
            .map_err(|e| format!("htod loudness left: {e}"))?;
        let d_r = st
            .stream
            .clone_htod(&right[..n])
            .map_err(|e| format!("htod loudness right: {e}"))?;
        let mut d_out_l = st
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc loudness left: {e}"))?;
        let mut d_out_r = st
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| format!("alloc loudness right: {e}"))?;

        // Sabotage: detune the head-shelf numerator by 0.1 %, a deterministic
        // change to the filtered stream that no longer matches the CPU meter.
        let c1 = &self.plan.coeffs[0];
        let c2 = &self.plan.coeffs[1];
        let detune = if crate::mastering_loudness_sabotage() {
            1.0 + 1e-3
        } else {
            1.0
        };
        let s1_b0 = c1[0] * detune;
        let (s1_b1, s1_b2, s1_a1, s1_a2) = (c1[1], c1[2], c1[3], c1[4]);
        let (s2_b0, s2_b1, s2_b2, s2_a1, s2_a2) = (c2[0], c2[1], c2[2], c2[3], c2[4]);
        let n_i = n as i32;
        let func = rt.kernel(&rt.mastering_loudness_mod, LOUDNESS_KWEIGHT)?;
        {
            let mut b = st.stream.launch_builder(&func);
            b.arg(&d_l)
                .arg(&d_r)
                .arg(&n_i)
                .arg(&s1_b0)
                .arg(&s1_b1)
                .arg(&s1_b2)
                .arg(&s1_a1)
                .arg(&s1_a2)
                .arg(&s2_b0)
                .arg(&s2_b1)
                .arg(&s2_b2)
                .arg(&s2_a1)
                .arg(&s2_a2)
                .arg(&mut self.state)
                .arg(&mut d_out_l)
                .arg(&mut d_out_r);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (2, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| format!("launch loudness K-weighting: {e}"))?;
        }
        let new_l = st
            .stream
            .clone_dtoh(&d_out_l)
            .map_err(|e| format!("dtoh loudness left: {e}"))?;
        let new_r = st
            .stream
            .clone_dtoh(&d_out_r)
            .map_err(|e| format!("dtoh loudness right: {e}"))?;

        let mut all_l = std::mem::take(&mut self.pending_l);
        let mut all_r = std::mem::take(&mut self.pending_r);
        all_l.extend_from_slice(&new_l);
        all_r.extend_from_slice(&new_r);
        let hop = self.plan.hop;
        let full = all_l.len() / hop;
        if full == 0 {
            self.pending_l = all_l;
            self.pending_r = all_r;
            return Ok(Vec::new());
        }
        let used = full * hop;
        let d_kl = st
            .stream
            .clone_htod(&all_l[..used])
            .map_err(|e| format!("htod loudness hops left: {e}"))?;
        let d_kr = st
            .stream
            .clone_htod(&all_r[..used])
            .map_err(|e| format!("htod loudness hops right: {e}"))?;
        let mut d_powers = st
            .stream
            .alloc_zeros::<f64>(full)
            .map_err(|e| format!("alloc loudness powers: {e}"))?;
        let full_i = full as i32;
        let hop_i = hop as i32;
        let func = rt.kernel(&rt.mastering_loudness_mod, LOUDNESS_HOPS)?;
        {
            let mut b = st.stream.launch_builder(&func);
            b.arg(&d_kl)
                .arg(&d_kr)
                .arg(&hop_i)
                .arg(&full_i)
                .arg(&mut d_powers);
            unsafe { b.launch(launch_config(full, 64)) }
                .map_err(|e| format!("launch loudness hop powers: {e}"))?;
        }
        let powers = st
            .stream
            .clone_dtoh(&d_powers)
            .map_err(|e| format!("dtoh loudness powers: {e}"))?;
        self.pending_l = all_l[used..].to_vec();
        self.pending_r = all_r[used..].to_vec();
        Ok(powers)
    }

    /// Drop the carried partial hop. The K-weighting state is deliberately kept:
    /// this is a reporting reset, not a new stream.
    pub fn reset_pending(&mut self) {
        self.pending_l.clear();
        self.pending_r.clear();
    }
}

// ---------------------------------------------------------------------------
// Limiter
// ---------------------------------------------------------------------------

/// `Limiter::blend` weight as the kernel's sqrt-composition code.
///
/// `None` means the weight has no exact product-of-square-roots form; the GPU
/// stage must not run it, because substituting a different mix would change the
/// sound. The default configuration uses 1.0 (transient) and 0.75 (release),
/// both supported.
#[must_use]
pub fn link_weight_code(w: f64) -> Option<i32> {
    for (code, v) in [(0, 0.0), (1, 0.25), (2, 0.5), (3, 0.75), (4, 1.0)] {
        if (w - v).abs() <= 1e-12 {
            return Some(code);
        }
    }
    None
}

/// Everything `Limiter::step` reads from `Cfg` plus the state dimensions the
/// caller derives from the public `Cfg` accessors.
#[derive(Clone, Debug)]
pub struct LimiterPlan {
    pub channels: usize,
    pub ceiling_lin: f64,
    pub atk_coef: f64,
    pub slow_rel_coef: f64,
    pub release_coef: f64,
    pub slope: f64,
    pub delta: usize,
    pub delay_len: usize,
    pub latency: usize,
    pub ramp: usize,
    pub ring_len: usize,
    pub release_window: usize,
    pub link_transient_code: i32,
    pub link_release_code: i32,
    /// Side-chain detector plan: `Detector::new_floored(cfg.ratio)`.
    pub side: TruePeakPlan,
}

impl LimiterPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.channels == 0 {
            return Err("limiter plan needs at least one channel".into());
        }
        if self.delay_len == 0 || self.ring_len < self.delay_len.max(1) {
            return Err(format!(
                "limiter plan delays: delay_len={}, ring_len={}",
                self.delay_len, self.ring_len
            ));
        }
        if self.ramp == 0 {
            return Err("limiter plan needs a non-zero ramp".into());
        }
        if self.release_window == 0 {
            return Err("limiter plan needs a non-zero release window".into());
        }
        for v in [
            self.ceiling_lin,
            self.atk_coef,
            self.slow_rel_coef,
            self.release_coef,
            self.slope,
        ] {
            if !v.is_finite() {
                return Err("limiter plan contains a non-finite coefficient".into());
            }
        }
        self.side.validate()
    }
}

/// Streaming transparent-style limiter. Construct with [`Self::new`], feed
/// blocks with [`Self::process`], then drain the look-ahead with [`Self::flush`].
pub struct CudaLimiter {
    plan: LimiterPlan,
    side: CudaTruePeak,
    lines: CudaSlice<f64>,
    d_pos: CudaSlice<i32>,
    req: CudaSlice<f64>,
    sched: CudaSlice<f64>,
    gr: CudaSlice<f64>,
    hold_ring: CudaSlice<f64>,
    d_hold_idx: CudaSlice<i32>,
    gain: CudaSlice<f64>,
    g_rel: CudaSlice<f64>,
    hold: CudaSlice<f64>,
    g_target: CudaSlice<f64>,
    gr_now: CudaSlice<f64>,
    ramp_target: CudaSlice<f64>,
    g_rel_group: CudaSlice<f64>,
    g_target_group: CudaSlice<f64>,
    fed: CudaSlice<u64>,
    scheduled: CudaSlice<u64>,
}

impl CudaLimiter {
    pub fn new(rt: &AbrasCudaRuntime, plan: LimiterPlan) -> Result<Self, String> {
        plan.validate()?;
        let channels = plan.channels;
        let ones = |n: usize| vec![1.0f64; n];
        let channel_ones = || ones(channels);
        let st = rt.ts()?;
        let stream = &st.stream;
        let side = CudaTruePeak::new(rt, plan.side.clone(), channels)?;
        let lines = stream
            .alloc_zeros::<f64>(plan.channels * plan.delay_len)
            .map_err(|e| format!("alloc limiter lines: {e}"))?;
        let d_pos = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| format!("alloc limiter pos: {e}"))?;
        let req = stream
            .clone_htod(&ones(plan.channels * plan.ring_len))
            .map_err(|e| format!("htod limiter req: {e}"))?;
        let sched = stream
            .clone_htod(&ones(plan.channels * plan.ring_len))
            .map_err(|e| format!("htod limiter sched: {e}"))?;
        let gr = stream
            .clone_htod(&ones(plan.channels * plan.ring_len))
            .map_err(|e| format!("htod limiter gr: {e}"))?;
        let hold_ring = stream
            .alloc_zeros::<f64>(plan.channels * plan.release_window)
            .map_err(|e| format!("alloc limiter hold ring: {e}"))?;
        let d_hold_idx = stream
            .alloc_zeros::<i32>(1)
            .map_err(|e| format!("alloc limiter hold idx: {e}"))?;
        let gain = stream
            .clone_htod(&channel_ones())
            .map_err(|e| format!("htod limiter gain: {e}"))?;
        let g_rel = stream
            .clone_htod(&channel_ones())
            .map_err(|e| format!("htod limiter g_rel: {e}"))?;
        let hold = stream
            .alloc_zeros::<f64>(channels)
            .map_err(|e| format!("alloc limiter hold: {e}"))?;
        let g_target = stream
            .clone_htod(&channel_ones())
            .map_err(|e| format!("htod limiter g_target: {e}"))?;
        let gr_now = stream
            .clone_htod(&channel_ones())
            .map_err(|e| format!("htod limiter gr_now: {e}"))?;
        let ramp_target = stream
            .clone_htod(&channel_ones())
            .map_err(|e| format!("htod limiter ramp target: {e}"))?;
        let g_rel_group = stream
            .clone_htod(&[1.0f64])
            .map_err(|e| format!("htod limiter group release: {e}"))?;
        let g_target_group = stream
            .clone_htod(&[1.0f64])
            .map_err(|e| format!("htod limiter group target: {e}"))?;
        let fed = stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc limiter fed: {e}"))?;
        let scheduled = stream
            .alloc_zeros::<u64>(1)
            .map_err(|e| format!("alloc limiter scheduled: {e}"))?;
        Ok(Self {
            plan,
            side,
            lines,
            d_pos,
            req,
            sched,
            gr,
            hold_ring,
            d_hold_idx,
            gain,
            g_rel,
            hold,
            g_target,
            gr_now,
            ramp_target,
            g_rel_group,
            g_target_group,
            fed,
            scheduled,
        })
    }

    /// Process one planar block in place-equivalent form: returns the delayed,
    /// limited block; the input slices are not modified.
    pub fn process(
        &mut self,
        rt: &AbrasCudaRuntime,
        planar: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, String> {
        if planar.is_empty() {
            return Ok(Vec::new());
        }
        let n = planar[0].len();
        if planar.iter().any(|p| p.len() != n) {
            return Err("ragged block into the CUDA limiter".into());
        }
        let nch = planar.len().min(self.plan.channels);
        if n == 0 {
            return Ok(vec![Vec::new(); nch]);
        }
        let mut x_all = vec![0.0f64; nch * n];
        let mut peaks_all = vec![0.0f64; nch * n];
        for c in 0..nch {
            let peaks = self.side.push(rt, c, &planar[c][..n])?;
            x_all[c * n..(c + 1) * n].copy_from_slice(&planar[c][..n]);
            peaks_all[c * n..(c + 1) * n].copy_from_slice(&peaks);
        }
        let st = rt.ts()?;
        let d_x = st
            .stream
            .clone_htod(&x_all)
            .map_err(|e| format!("htod limiter input: {e}"))?;
        let d_peaks = st
            .stream
            .clone_htod(&peaks_all)
            .map_err(|e| format!("htod limiter peaks: {e}"))?;
        let mut d_out = st
            .stream
            .alloc_zeros::<f64>(nch * n)
            .map_err(|e| format!("alloc limiter output: {e}"))?;

        let n_i = n as i32;
        let nch_i = nch as i32;
        let delay_i = self.plan.delay_len as i32;
        let ring_i = self.plan.ring_len as i32;
        let window_i = self.plan.release_window as i32;
        let ramp_i = self.plan.ramp as i32;
        let delta_i = self.plan.delta as i32;
        let mut ceiling = self.plan.ceiling_lin;
        let mut atk = self.plan.atk_coef;
        let rel = self.plan.slow_rel_coef;
        let release = self.plan.release_coef;
        let mut slope = self.plan.slope;
        if crate::mastering_limiter_sabotage() {
            // Sabotage: aim 0.05 dB lower and ramp 50 % faster. Both reach the
            // gain recurrences, so the delivered block no longer matches CPU.
            ceiling *= 0.994_000_000_000_000_1;
            atk *= 0.5;
            slope *= 1.5;
        }
        let link_t = self.plan.link_transient_code;
        let link_r = self.plan.link_release_code;
        let func = rt.kernel(&rt.mastering_limiter_mod, LIMITER_PROCESS)?;
        {
            let mut b = st.stream.launch_builder(&func);
            b.arg(&d_x)
                .arg(&d_peaks)
                .arg(&mut d_out)
                .arg(&n_i)
                .arg(&nch_i)
                .arg(&mut self.lines)
                .arg(&delay_i)
                .arg(&mut self.d_pos)
                .arg(&mut self.req)
                .arg(&mut self.sched)
                .arg(&mut self.gr)
                .arg(&ring_i)
                .arg(&mut self.hold_ring)
                .arg(&window_i)
                .arg(&mut self.d_hold_idx)
                .arg(&mut self.gain)
                .arg(&mut self.g_rel)
                .arg(&mut self.hold)
                .arg(&mut self.g_target)
                .arg(&mut self.gr_now)
                .arg(&mut self.ramp_target)
                .arg(&mut self.g_rel_group)
                .arg(&mut self.g_target_group)
                .arg(&mut self.fed)
                .arg(&mut self.scheduled)
                .arg(&ceiling)
                .arg(&atk)
                .arg(&rel)
                .arg(&release)
                .arg(&slope)
                .arg(&ramp_i)
                .arg(&delta_i)
                .arg(&link_t)
                .arg(&link_r);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| format!("launch limiter: {e}"))?;
        }
        let out = st
            .stream
            .clone_dtoh(&d_out)
            .map_err(|e| format!("dtoh limiter output: {e}"))?;
        Ok((0..nch).map(|c| out[c * n..(c + 1) * n].to_vec()).collect())
    }

    /// Run `latency` zero frames through the same path, returning the tail.
    pub fn flush(&mut self, rt: &AbrasCudaRuntime) -> Result<Vec<Vec<f64>>, String> {
        let zeros = vec![vec![0.0; self.plan.latency]; self.plan.channels];
        self.process(rt, &zeros)
    }

    #[must_use]
    pub fn latency_samples(&self) -> usize {
        self.plan.latency
    }

    #[must_use]
    pub fn peak(&self) -> f64 {
        self.side.peak()
    }
}

// ---------------------------------------------------------------------------
// Kernel sources
// ---------------------------------------------------------------------------

/// The three kernel sources, in registration order.
pub const MASTERING_KERNELS: [(&str, &str); 3] = [
    ("mastering_tp", KERNEL_MASTERING_TP_CU),
    ("mastering_loudness", KERNEL_MASTERING_LOUDNESS_CU),
    ("mastering_limiter", KERNEL_MASTERING_LIMITER_CU),
];
