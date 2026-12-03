//! Exact Finite-Field Number-Theoretic Transform (NTT) FIR Convolution (`--exact-ntt`).
//!
//! Maps 24-bit signed integer PCM (`[-2^23, 2^23 - 1]`) and fixed-point FIR kernels
//! (`Q28` quantized `i64`) into the 64-bit **Goldilocks prime field**
//! `Z / pZ` with `p = 2^64 - 2^32 + 1 = 18_446_744_069_414_584_321` (Pollard 1971;
//! Agarwal & Burrus 1974), executing linear convolution via radix-2 Cooley–Tukey NTT
//! with **strictly 0 ULPs of intermediate floating-point rounding error** — mathematically
//! bit-identical on x86, ARM, RISC-V, and GPU targets without any floating-point flags.
//!
//! Because `p - 1 = 2^32 * (2^32 - 1)`, the Goldilocks field possesses exact primitive
//! `2^k`-th roots of unity up to `N = 2^32`, with primitive generator `g = 7` and
//! `2^32`-th root `w_32 = 7^(2^32 - 1) mod p = 1_753_635_133_440_165_772`.

// The integer field core is not a copy: it is the Lean-verified
// `abras-verified-core` crate, compiled into this module.  Every proof in
// `crates/abras-verified-core/proofs/lean` is therefore about the code this
// binary executes.  `GOLDILOCKS_P`, `GOLDILOCKS_G`, `GOLDILOCKS_W32`,
// `NTT_KERNEL_QBITS`, the eight field operations and `butterfly` are
// re-exported below; the only local body left is the debug-guarded `mod_inv`
// wrapper, whose release path calls the proved function.

/// Fixed-point PCM integer scale (`2^23`, exact 24-bit signed audio range).
pub const NTT_PCM_SCALE: f64 = 8_388_608.0; // 2^23

/// Fixed-point FIR kernel scale (`2^28`).
pub const NTT_KERNEL_SCALE: f64 = 268_435_456.0; // 2^28

// Linked from the verified crate; the paths `ntt::GOLDILOCKS_P`,
// `ntt::mod_add`, ... stay valid for every existing caller.
pub(crate) use abras_verified_core::butterfly;
pub use abras_verified_core::{
    GOLDILOCKS_G, GOLDILOCKS_P, GOLDILOCKS_W32, NTT_KERNEL_QBITS, field_to_i128, i64_to_field,
    mod_add, mod_mul, mod_pow, mod_sub, reduce128,
};

/// Exact multiplicative inverse `a^(-1) mod p` via Fermat's Little Theorem (`a^(p-2) mod p`).
///
/// The wrapper exists only for the debug-mode zero guard: debug assertions are
/// compiled out of release builds and Aeneas cannot model `is_multiple_of`, so
/// the extracted copy is assert-free and carries the precondition in its Lean
/// spec instead.  Release builds execute `abras_verified_core::mod_inv`.
pub fn mod_inv(a: u64) -> u64 {
    debug_assert!(
        !a.is_multiple_of(GOLDILOCKS_P),
        "cannot invert zero in Goldilocks field"
    );
    abras_verified_core::mod_inv(a)
}

/// `ABRAS_SABOTAGE_NTT_INV_N=1`: skip the `n^-1` scaling in
/// [`NttPlan::inverse`], so a forward/inverse round trip returns `n * x mod p`
/// and the exact-integer oracle no longer matches the naive `i128`
/// convolution. Test-only (compiled out of library builds) and only an explicit
/// `1`/`true` enables it.
fn ntt_inv_n_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            crate::room::sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_NTT_INV_N").ok().as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `ABRAS_SABOTAGE_NTT_OVERLAP=1`: drop the previous block's overlap-add carry
/// in [`NttOverlapAddConvolver::flush_block`], so the streaming path diverges
/// from the one-shot slice convolution from the second block on. The
/// discriminators are `overlap_add_ntt_convolver_matches_direct_convolution_and_streaming`
/// (short IR) and `overlap_add_carries_a_long_ir_tail_across_blocks` (long IR,
/// where `ir_len - 1 > block_size` makes the `overlap[block_size + i]` carry
/// term live). Test-only and only an explicit `1`/`true` enables it.
fn ntt_overlap_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            crate::room::sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_NTT_OVERLAP").ok().as_deref(),
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Precomputed radix-2 Cooley–Tukey Number-Theoretic Transform plan over `Z / pZ`.
#[derive(Debug, Clone)]
pub struct NttPlan {
    n: usize,
    bitrev: Vec<usize>,
    twiddles_fwd: Vec<Vec<u64>>,
    twiddles_inv: Vec<Vec<u64>>,
    inv_n: u64,
}

impl NttPlan {
    /// Construct an exact NTT plan for power-of-two length `n` (`1 <= n <= 2^32`).
    pub fn new(n: usize) -> Self {
        assert!(
            n.is_power_of_two() && n >= 1,
            "NTT length must be a power of two, got {n}"
        );
        let log_n = n.trailing_zeros();
        assert!(log_n <= 32, "Goldilocks 2-adicity is 32, got 2^{log_n}");

        let mut bitrev = vec![0usize; n];
        if log_n > 0 {
            for (i, slot) in bitrev.iter_mut().enumerate() {
                *slot = i.reverse_bits() >> (usize::BITS - log_n);
            }
        }

        // Primitive n-th root of unity: w_n = w_32^(2^(32 - log_n)) mod p
        let w_n = mod_pow(GOLDILOCKS_W32, 1u64 << (32 - log_n));
        let w_n_inv = mod_inv(w_n);

        let mut twiddles_fwd = Vec::with_capacity(log_n as usize);
        let mut twiddles_inv = Vec::with_capacity(log_n as usize);
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step_exp = (n / len) as u64;
            let step_fwd = mod_pow(w_n, step_exp);
            let step_inv = mod_pow(w_n_inv, step_exp);

            let mut tf = Vec::with_capacity(half);
            let mut ti = Vec::with_capacity(half);
            let mut wf = 1u64;
            let mut wi = 1u64;
            for _ in 0..half {
                tf.push(wf);
                ti.push(wi);
                wf = mod_mul(wf, step_fwd);
                wi = mod_mul(wi, step_inv);
            }
            twiddles_fwd.push(tf);
            twiddles_inv.push(ti);
            len <<= 1;
        }

        Self {
            n,
            bitrev,
            twiddles_fwd,
            twiddles_inv,
            inv_n: mod_inv(n as u64),
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn twiddles_fwd(&self) -> &[Vec<u64>] {
        &self.twiddles_fwd
    }

    pub fn twiddles_inv(&self) -> &[Vec<u64>] {
        &self.twiddles_inv
    }

    pub fn inv_n(&self) -> u64 {
        self.inv_n
    }

    /// Execute in-place forward Number-Theoretic Transform over `Z / pZ`.
    pub fn forward(&self, buf: &mut [u64]) {
        self.transform(buf, false);
    }

    /// Execute in-place inverse Number-Theoretic Transform over `Z / pZ` (including `n^-1`).
    pub fn inverse(&self, buf: &mut [u64]) {
        self.transform(buf, true);
        if ntt_inv_n_sabotage() {
            return;
        }
        for v in buf.iter_mut() {
            *v = mod_mul(*v, self.inv_n);
        }
    }

    fn transform(&self, buf: &mut [u64], inverse: bool) {
        assert_eq!(buf.len(), self.n);
        if self.n <= 1 {
            return;
        }
        for (i, &j) in self.bitrev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }
        let stages = if inverse {
            &self.twiddles_inv
        } else {
            &self.twiddles_fwd
        };
        for (stage_idx, twiddles) in stages.iter().enumerate() {
            let half = 1usize << stage_idx;
            let len = half << 1;
            let mut start = 0usize;
            while start < self.n {
                for (k, &w) in twiddles.iter().enumerate() {
                    let (lo, hi) = butterfly(buf[start + k], buf[start + k + half], w);
                    buf[start + k] = lo;
                    buf[start + k + half] = hi;
                }
                start += len;
            }
        }
    }
}

/// Exact integer linear convolution `y = x * h` via Goldilocks NTT (`0` rounding error).
///
/// Requires `sum_k |x[k]| * max|h|` to stay below `p / 2 ≈ 9.22e18`.
///
/// **Verification-only.** This is an independent 0-ULP oracle, not a renderer
/// building block: it has no production caller. Its consumers are the
/// `abras-verify` check "0-ULP exact integer linear convolution"
/// (`crates/abras-verify/src/checks.rs`, `checks::ntt()`, compared against a
/// naive `i128` reference) and the in-crate tests
/// `exact_int_convolve_matches_naive_integer_convolution_zero_error` and
/// `overlap_add_ntt_convolver_matches_direct_convolution_and_streaming`. The
/// live renderer runs the `BinauralPlus` exact-NTT streaming path
/// (`plus.rs::process_hop` with the FDL/UPOLA levels), not this function.
pub fn exact_int_convolve(x: &[i64], h: &[i64]) -> Vec<i128> {
    if x.is_empty() || h.is_empty() {
        return Vec::new();
    }
    let out_len = x.len() + h.len() - 1;
    let n = out_len.next_power_of_two();
    let plan = NttPlan::new(n);

    let mut fx = vec![0u64; n];
    let mut fh = vec![0u64; n];
    for (i, &v) in x.iter().enumerate() {
        fx[i] = i64_to_field(v);
    }
    for (i, &v) in h.iter().enumerate() {
        fh[i] = i64_to_field(v);
    }

    plan.forward(&mut fx);
    plan.forward(&mut fh);
    for i in 0..n {
        fx[i] = mod_mul(fx[i], fh[i]);
    }
    plan.inverse(&mut fx);

    fx[..out_len].iter().map(|&v| field_to_i128(v)).collect()
}

/// Streaming Overlap-Add Exact Finite-Field NTT FIR Convolver for 24-bit fixed-point PCM
/// (`--exact-ntt`).
///
/// Quantizes the FIR impulse response once to `Q28` exact signed integers, converts each
/// incoming audio sample to exact 24-bit signed integer (`round(x * 2^23)`), executes
/// partitioned Overlap-Add convolution strictly inside the 64-bit Goldilocks prime field
/// `Z / pZ` (0 ULP intermediate error), and rescales the exact integer sum back to `f64`.
///
/// **Verification-only.** The production exact-NTT renderer is the
/// `BinauralPlus` streaming engine (`plus.rs::process_hop` →
/// `process_hop_ntt_cuda` or the CPU FDL-UPOLA branch), not this standalone
/// convolver. Consumers: the `abras-verify` checks "Streaming Goldilocks OLA +
/// BinauralPlus --exact-ntt" and "Live GPU Goldilocks NTT bit-exact parity"
/// (`crates/abras-verify/src/checks.rs`: `checks::ntt()` and `checks::cuda()`
/// respectively), plus the in-crate tests
/// `overlap_add_ntt_convolver_matches_direct_convolution_and_streaming` and the
/// CUDA fallback/stage tests.
#[derive(Debug, Clone)]
pub struct NttOverlapAddConvolver {
    block_size: usize,
    ir_len: usize,
    plan: NttPlan,
    ir_ntt: Vec<u64>,
    in_buf: Vec<i64>,
    in_pos: usize,
    overlap: Vec<i128>,
    out_buf: Vec<i128>,
    out_pos: usize,
    out_ready: usize,
}

// Test-only failpoint: send the next `convolve_slice_with_cuda` call on this
// thread through the device-error swallow path. Without it the branch is
// unreachable on a healthy GPU host, so the report it must emit would be
// untestable except by removing the device.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static FORCE_CUDA_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Record a CPU fallback of the `ntt` stage. `run_goldilocks_ntt_convolve` can
/// fail after the caller has already committed to the GPU path; the convolution
/// is still completed on the CPU, so the report must say so instead of the
/// caller mistaking a CPU result for a GPU one.
#[cfg(feature = "cuda")]
fn record_gpu_to_cpu_fallback(reason: impl Into<String>) {
    crate::cuda_report::record_cpu_fallback("ntt", reason);
}

// Thread-local GPU-call counter for the success-path test. The stage map is
// process-wide and another test in this binary can also record stage `ntt`
// (the plus.rs transform path), so the summary line alone cannot discriminate
// a missing record here. Mirrors `NUPOLA_MAC_GPU_CALLS` in plus.rs:3442-3461.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static NTT_GPU_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "cuda"))]
#[inline]
fn ntt_note_gpu_call() {
    NTT_GPU_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(not(all(test, feature = "cuda")))]
#[allow(dead_code)]
#[inline(always)]
fn ntt_note_gpu_call() {}

#[cfg(all(test, feature = "cuda"))]
fn ntt_gpu_calls() -> usize {
    NTT_GPU_CALLS.with(|c| c.get())
}

impl NttOverlapAddConvolver {
    /// Create a streaming exact Goldilocks NTT convolver from an `f64` FIR impulse response.
    pub fn new(ir: &[f64]) -> Self {
        let ir_len = ir.len().max(1);
        let block_size = ir_len.next_power_of_two().clamp(256, 4096);
        let fft_n = (block_size + ir_len - 1).next_power_of_two();
        let plan = NttPlan::new(fft_n);

        let mut ir_ntt = vec![0u64; fft_n];
        for (i, &v) in ir.iter().enumerate() {
            let q = (v * NTT_KERNEL_SCALE).round() as i64;
            ir_ntt[i] = i64_to_field(q);
        }
        plan.forward(&mut ir_ntt);

        Self {
            block_size,
            ir_len,
            plan,
            ir_ntt,
            in_buf: vec![0i64; block_size],
            in_pos: 0,
            overlap: vec![0i128; ir_len.saturating_sub(1)],
            out_buf: vec![0i128; block_size],
            out_pos: 0,
            out_ready: 0,
        }
    }

    /// Convolve an entire slice of `f64` audio samples (mapped to 24-bit exact integer PCM)
    /// through the Goldilocks prime field NTT convolver, returning `x.len()` samples.
    pub fn convolve_slice(&self, x: &[f64]) -> Vec<f64> {
        if x.is_empty() {
            return Vec::new();
        }
        let inv_scale = 1.0 / (NTT_PCM_SCALE * NTT_KERNEL_SCALE);
        let n = self.plan.len();
        let mut out = vec![0i128; x.len() + self.ir_len - 1];
        let mut blk = vec![0u64; n];

        let mut offset = 0usize;
        while offset < x.len() {
            let take = (x.len() - offset).min(self.block_size);
            blk.fill(0);
            for i in 0..take {
                let q = (x[offset + i] * NTT_PCM_SCALE)
                    .round()
                    .clamp(-8_388_608.0, 8_388_607.0) as i64;
                blk[i] = i64_to_field(q);
            }
            self.plan.forward(&mut blk);
            for (b, &kern) in blk.iter_mut().zip(self.ir_ntt.iter()) {
                *b = mod_mul(*b, kern);
            }
            self.plan.inverse(&mut blk);
            let conv_len = take + self.ir_len - 1;
            for i in 0..conv_len {
                out[offset + i] += field_to_i128(blk[i]);
            }
            offset += take;
        }

        out[..x.len()]
            .iter()
            .map(|&v| (v as f64) * inv_scale)
            .collect()
    }

    /// Convolve an entire slice of `f64` audio samples through the exact 64-bit Goldilocks
    /// prime field NTT convolver, optionally offloading NTT butterfly stages & pointwise
    /// field multiplication to a live NVIDIA GPU via `abras-cuda` when `use_cuda` is true.
    /// Falls back bit-identically (0 ULP) to [`Self::convolve_slice`] on CPU-only hosts.
    pub fn convolve_slice_with_cuda(&self, x: &[f64], use_cuda: bool) -> Vec<f64> {
        #[cfg(feature = "cuda")]
        if use_cuda && !x.is_empty() {
            #[cfg(test)]
            if FORCE_CUDA_FALLBACK.with(|f| f.replace(false)) {
                record_gpu_to_cpu_fallback("test failpoint: forced device error");
                return self.convolve_slice(x);
            }
            if let Some(rt) = crate::blackwell::shared_cuda_runtime() {
                let inv_scale = 1.0 / (NTT_PCM_SCALE * NTT_KERNEL_SCALE);
                let n = self.plan.len();
                let mut out = vec![0i128; x.len() + self.ir_len - 1];
                let mut blk = vec![0u64; n];
                let mut offset = 0usize;
                let mut gpu_ok = true;
                while offset < x.len() {
                    let take = (x.len() - offset).min(self.block_size);
                    blk.fill(0);
                    for i in 0..take {
                        let q = (x[offset + i] * NTT_PCM_SCALE)
                            .round()
                            .clamp(-8_388_608.0, 8_388_607.0)
                            as i64;
                        blk[i] = i64_to_field(q);
                    }
                    match rt.run_goldilocks_ntt_convolve(
                        &blk,
                        &self.ir_ntt,
                        self.plan.twiddles_fwd(),
                        self.plan.twiddles_inv(),
                        self.plan.inv_n(),
                    ) {
                        Ok(res) => {
                            let conv_len = take + self.ir_len - 1;
                            for i in 0..conv_len {
                                out[offset + i] += field_to_i128(res[i]);
                            }
                        }
                        Err(e) => {
                            record_gpu_to_cpu_fallback(format!(
                                "run_goldilocks_ntt_convolve failed: {e}"
                            ));
                            gpu_ok = false;
                            break;
                        }
                    }
                    offset += take;
                }
                if gpu_ok {
                    ntt_note_gpu_call();
                    crate::cuda_report::record_gpu("ntt", "");
                    return out[..x.len()]
                        .iter()
                        .map(|&v| (v as f64) * inv_scale)
                        .collect();
                }
            } else {
                record_gpu_to_cpu_fallback("CUDA runtime unavailable");
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = use_cuda;
        self.convolve_slice(x)
    }

    /// Process a streaming block of `f64` samples in place with exact block-size-invariant
    /// Goldilocks NTT arithmetic (zero floating-point rounding inside the convolution).
    ///
    /// Note: introduces `block_size` samples of deterministic streaming framing latency,
    /// matching `self.latency()`.
    pub fn process_sample(&mut self, sample: f64) -> f64 {
        let q = (sample * NTT_PCM_SCALE)
            .round()
            .clamp(-8_388_608.0, 8_388_607.0) as i64;
        self.in_buf[self.in_pos] = q;
        self.in_pos += 1;

        let out_val = if self.out_pos < self.out_ready {
            let v = self.out_buf[self.out_pos];
            self.out_pos += 1;
            (v as f64) / (NTT_PCM_SCALE * NTT_KERNEL_SCALE)
        } else {
            0.0
        };

        if self.in_pos == self.block_size {
            self.flush_block();
        }
        out_val
    }

    pub fn latency(&self) -> usize {
        self.block_size
    }

    pub fn reset(&mut self) {
        self.in_buf.fill(0);
        self.in_pos = 0;
        self.overlap.fill(0);
        self.out_buf.fill(0);
        self.out_pos = 0;
        self.out_ready = 0;
    }

    fn flush_block(&mut self) {
        let n = self.plan.len();
        let mut blk = vec![0u64; n];
        for (i, &v) in self.in_buf.iter().enumerate() {
            blk[i] = i64_to_field(v);
        }
        self.plan.forward(&mut blk);
        for (b, &kern) in blk.iter_mut().zip(self.ir_ntt.iter()) {
            *b = mod_mul(*b, kern);
        }
        self.plan.inverse(&mut blk);

        let ov_len = self.overlap.len();
        let carry_prev_block = !ntt_overlap_sabotage();
        for (i, &b) in blk.iter().take(self.block_size).enumerate() {
            let mut val = field_to_i128(b);
            if i < ov_len && carry_prev_block {
                val += self.overlap[i];
            }
            self.out_buf[i] = val;
        }
        for i in 0..ov_len {
            let tail = field_to_i128(blk[self.block_size + i]);
            let carry = if self.block_size + i < ov_len {
                self.overlap[self.block_size + i]
            } else {
                0
            };
            self.overlap[i] = tail + carry;
        }
        self.in_pos = 0;
        self.out_pos = 0;
        self.out_ready = self.block_size;
    }
}

/// Zero-floating-point Blackwell (`sm_120`) CUDA kernel source for exact 64-bit Goldilocks
/// Prime Field NTT butterfly execution (`p = 2^64 - 2^32 + 1`, pure integer ALU).
pub const BLACKWELL_GOLDILOCKS_NTT_CUDA: &str = r#"
// abras Exact 64-bit Goldilocks Prime Field NTT Kernel for Blackwell (sm_120)
// Zero floating-point instructions anywhere — 0.000000000000000000 ULP error!
#include <stdint.h>

static constexpr uint64_t GOLDILOCKS_P = 0xFFFFFFFF00000001ULL;

__device__ __forceinline__ uint64_t gl_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a + (unsigned __int128)b;
    return (s >= GOLDILOCKS_P) ? (uint64_t)(s - GOLDILOCKS_P) : (uint64_t)s;
}

__device__ __forceinline__ uint64_t gl_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (GOLDILOCKS_P - (b - a));
}

__device__ __forceinline__ uint64_t gl_mul(uint64_t a, uint64_t b) {
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t lo = (uint64_t)prod;
    uint64_t hi_all = (uint64_t)(prod >> 64);
    uint64_t mid = hi_all & 0xFFFFFFFFULL;
    uint64_t hi  = hi_all >> 32;
    uint64_t t = lo - hi;
    if (lo < hi) t -= 0xFFFFFFFFULL;
    uint64_t mid_term = (mid << 32) - mid;
    uint64_t res = t + mid_term;
    if (res < t) {
        uint64_t r2 = res + 0xFFFFFFFFULL;
        res = (r2 < res) ? (r2 + 0xFFFFFFFFULL) : r2;
    }
    if (res >= GOLDILOCKS_P) res -= GOLDILOCKS_P;
    return res;
}

extern "C" __global__ void abras_goldilocks_ntt_stage(
    uint64_t* __restrict__ buf,
    const uint64_t* __restrict__ twiddles,
    uint32_t n,
    uint32_t half
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (n >> 1)) return;
    uint32_t grp = tid / half;
    uint32_t k   = tid % half;
    uint32_t idx = grp * (half << 1) + k;
    uint64_t u = buf[idx];
    uint64_t v = gl_mul(buf[idx + half], twiddles[k]);
    buf[idx]        = gl_add(u, v);
    buf[idx + half] = gl_sub(u, v);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// `butterfly` is `pub(crate)`, so its runtime-identity check lives here;
    /// the public items are covered by `tests/verified_core_link.rs`.
    #[test]
    fn butterfly_and_mod_inv_wrapper_are_linked_to_the_verified_core() {
        use std::ptr::fn_addr_eq;
        assert!(
            fn_addr_eq(
                butterfly as fn(u64, u64, u64) -> (u64, u64),
                abras_verified_core::butterfly as fn(u64, u64, u64) -> (u64, u64)
            ),
            "ntt::butterfly must be the verified-core item, not a local copy"
        );
        assert!(
            !fn_addr_eq(
                mod_inv as fn(u64) -> u64,
                abras_verified_core::mod_inv as fn(u64) -> u64
            ),
            "ntt::mod_inv must be the local debug-guard wrapper, not an alias"
        );
        assert_eq!(mod_inv(7), abras_verified_core::mod_inv(7));
    }

    #[test]
    fn goldilocks_field_identities_and_primitive_root_exact() {
        // 2^64 ≡ 2^32 - 1 (mod p), 2^96 ≡ -1 (mod p)
        assert_eq!(reduce128(1u128 << 64), (1u64 << 32) - 1);
        assert_eq!(reduce128(1u128 << 96), GOLDILOCKS_P - 1);

        // Edge case: (p-1) * (p-1) = 1 mod p
        assert_eq!(mod_mul(GOLDILOCKS_P - 1, GOLDILOCKS_P - 1), 1);
        // Arbitrary large multiplication checked against u128 exact remainder
        let a = GOLDILOCKS_P - 123_456_789;
        let b = GOLDILOCKS_P - 987_654_321;
        let exact = (((a as u128) * (b as u128)) % (GOLDILOCKS_P as u128)) as u64;
        assert_eq!(mod_mul(a, b), exact);

        // Primitive 2^32-th root check
        assert_eq!(mod_pow(GOLDILOCKS_W32, 1u64 << 31), GOLDILOCKS_P - 1);
        assert_eq!(mod_pow(GOLDILOCKS_W32, 1u64 << 32), 1);

        // Multiplicative inverse check
        let inv7 = mod_inv(7);
        assert_eq!(mod_mul(7, inv7), 1);
    }

    #[test]
    fn ntt_forward_inverse_roundtrip_zero_error() {
        let n = 1024;
        let plan = NttPlan::new(n);
        let mut orig = Vec::with_capacity(n);
        for i in 0..n {
            let signed = ((i as i64 * 1_047_293) % 16_777_216) - 8_388_608;
            orig.push(i64_to_field(signed));
        }
        let mut work = orig.clone();
        plan.forward(&mut work);
        plan.inverse(&mut work);
        assert_eq!(work, orig, "NTT roundtrip must be bit-exact (0 ULP error)");
    }

    #[test]
    fn exact_int_convolve_matches_naive_integer_convolution_zero_error() {
        // 24-bit PCM samples × Q28 signed FIR taps
        let x: Vec<i64> = (0..317)
            .map(|i| (((i as i64 * 73_856_093) ^ (i as i64 * 19_349_663)) % 16_777_215) - 8_388_607)
            .collect();
        let h: Vec<i64> = (0..129)
            .map(|i| {
                let s = ((i as f64) * 0.17).sin() * ((i as f64) * -0.03).exp();
                (s * NTT_KERNEL_SCALE).round() as i64
            })
            .collect();

        let ntt_y = exact_int_convolve(&x, &h);
        let mut direct_y = vec![0i128; x.len() + h.len() - 1];
        for (i, &xv) in x.iter().enumerate() {
            for (j, &hv) in h.iter().enumerate() {
                direct_y[i + j] += (xv as i128) * (hv as i128);
            }
        }
        assert_eq!(
            ntt_y, direct_y,
            "Goldilocks NTT linear convolution must equal exact i128 direct convolution bit-for-bit!"
        );
    }

    #[test]
    fn overlap_add_ntt_convolver_matches_direct_convolution_and_streaming() {
        let ir: Vec<f64> = (0..96)
            .map(|i| {
                let t = i as f64;
                ((-t * 0.06).exp()) * (t * 0.23).cos() * 0.25
            })
            .collect();
        let x: Vec<f64> = (0..900)
            .map(|i| 0.7 * ((i as f64) * 0.07).sin() + 0.2 * ((i as f64) * 0.31).cos())
            .collect();

        let conv = NttOverlapAddConvolver::new(&ir);
        let y_slice = conv.convolve_slice(&x);

        // Compare against exact quantized integer direct convolution (0 ULP diff!)
        let x_q: Vec<i64> = x
            .iter()
            .map(|&v| (v * NTT_PCM_SCALE).round() as i64)
            .collect();
        let h_q: Vec<i64> = ir
            .iter()
            .map(|&v| (v * NTT_KERNEL_SCALE).round() as i64)
            .collect();
        let direct = exact_int_convolve(&x_q, &h_q);
        let inv_scale = 1.0 / (NTT_PCM_SCALE * NTT_KERNEL_SCALE);
        for i in 0..x.len() {
            let expected = (direct[i] as f64) * inv_scale;
            assert_eq!(
                y_slice[i].to_bits(),
                expected.to_bits(),
                "sample {i}: slice NTT != exact direct integer convolution"
            );
        }

        // Verify streaming sample-by-sample matches slice output after `latency()` frames!
        let mut stream = NttOverlapAddConvolver::new(&ir);
        let lat = stream.latency();
        let mut y_stream = Vec::with_capacity(x.len());
        for &s in &x {
            y_stream.push(stream.process_sample(s));
        }
        for _ in 0..lat {
            y_stream.push(stream.process_sample(0.0));
        }
        for i in 0..x.len() {
            assert_eq!(
                y_stream[i + lat].to_bits(),
                y_slice[i].to_bits(),
                "sample {i}: streaming NTT != slice NTT"
            );
        }
    }

    /// A long IR (`ir_len - 1 > block_size`) leaves a tail that outlives the
    /// next block, so `flush_block` must carry `overlap[block_size + i]`
    /// forward in addition to adding `overlap[i]` to `out_buf`. The short-IR
    /// test above never reaches that branch: its 95-sample tail is consumed by
    /// the next block's first 256 outputs.
    ///
    /// Red leg: `ABRAS_SABOTAGE_NTT_OVERLAP=1` drops the carry, and the
    /// streaming path diverges from the slice path at the second block.
    #[test]
    fn overlap_add_carries_a_long_ir_tail_across_blocks() {
        let ir: Vec<f64> = (0..5000)
            .map(|i| {
                let t = i as f64;
                (-t * 0.0008).exp() * (t * 0.011).cos() * 0.05
            })
            .collect();
        let x: Vec<f64> = (0..9000)
            .map(|i| 0.5 * ((i as f64) * 0.013).sin() + 0.2 * ((i as f64) * 0.31).cos())
            .collect();
        let conv = NttOverlapAddConvolver::new(&ir);
        assert!(
            conv.overlap.len() > conv.block_size,
            "test premise: ir_len-1 ({}) must exceed block_size ({})",
            conv.overlap.len(),
            conv.block_size
        );
        let y_slice = conv.convolve_slice(&x);

        let mut stream = NttOverlapAddConvolver::new(&ir);
        let lat = stream.latency();
        let mut y_stream = Vec::with_capacity(x.len() + lat);
        for &s in &x {
            y_stream.push(stream.process_sample(s));
        }
        for _ in 0..lat {
            y_stream.push(stream.process_sample(0.0));
        }
        for i in 0..x.len() {
            assert_eq!(
                y_stream[i + lat].to_bits(),
                y_slice[i].to_bits(),
                "sample {i}: long-IR streaming NTT != slice NTT"
            );
        }
    }

    /// The GPU path in `convolve_slice_with_cuda` silently returns the CPU
    /// convolution on a device error. That is fine numerically, but the CUDA
    /// report must say the stage fell back, or an e2e gate can count a CPU
    /// result as a GPU stage. The test failpoint makes the branch deterministic
    /// on a healthy GPU host.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_convolve_failure_records_a_cpu_fallback() {
        let ir: Vec<f64> = (0..32)
            .map(|i| ((-0.08 * (i as f64)).exp()) * ((i as f64) * 0.3).cos() * 0.2)
            .collect();
        let x: Vec<f64> = (0..256).map(|i| 0.6 * ((i as f64) * 0.11).sin()).collect();
        let conv = NttOverlapAddConvolver::new(&ir);
        let cpu = conv.convolve_slice(&x);

        FORCE_CUDA_FALLBACK.with(|f| f.set(true));
        let returned = conv.convolve_slice_with_cuda(&x, true);
        assert!(
            returned
                .iter()
                .zip(&cpu)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "fallback must return the CPU convolution bit-identically"
        );

        let summary = crate::cuda_report::summary();
        let ntt_line = summary
            .lines
            .iter()
            .find(|l| l.starts_with("stage ntt:"))
            .unwrap_or_else(|| panic!("no ntt stage recorded: {:?}", summary.lines));
        assert!(
            ntt_line.contains("CPU fallback"),
            "device-error swallow was not reported as a CPU fallback: {ntt_line}"
        );
        assert!(summary.cpu_fallback_stages >= 1);
    }

    /// The GPU convolve success path must record the `ntt` stage. A summary-line
    /// check alone is not discriminating (the plus.rs transform path records the
    /// same stage from another test in this binary), so the thread-local counter
    /// proves this call reached the record. Red leg: delete the `record_gpu` line
    /// in `convolve_slice_with_cuda` and this assertion fails.
    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_convolve_records_the_ntt_stage() {
        if crate::cuda_test_policy::shared_cuda_runtime_or_skip(
            "gpu_convolve_records_the_ntt_stage",
        )
        .is_none()
        {
            return;
        }
        let ir: Vec<f64> = (0..64)
            .map(|i| ((-0.07 * (i as f64)).exp()) * ((i as f64) * 0.21).cos() * 0.3)
            .collect();
        let x: Vec<f64> = (0..600).map(|i| 0.5 * ((i as f64) * 0.13).sin()).collect();
        let conv = NttOverlapAddConvolver::new(&ir);

        let before = ntt_gpu_calls();
        let y = conv.convolve_slice_with_cuda(&x, true);
        let after = ntt_gpu_calls();

        assert_eq!(y.len(), x.len());
        let summary = crate::cuda_report::summary();
        assert!(
            summary
                .lines
                .iter()
                .any(|l| l.starts_with("stage ntt: GPU (")),
            "GPU convolve did not record stage ntt as GPU: {:?}",
            summary.lines
        );
        assert!(
            after > before,
            "GPU convolve did not reach the success record (calls {before} -> {after})"
        );
    }
}
