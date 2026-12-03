//! Zero-FMA Blackwell (`sm_120`) GPU Architecture — CPU-Verified Exact Reference Model,
//! Functional `sm_120` CUDA/PTX Kernel Sources, and Real `nvcc`/`cuobjdump` SASS Auditor.
//!
//! **Execution Honesty**: All Ozaki-I/II (`INT8`, `FP8 E4M3`, `FP4 E2M1 Base-13`), Kulisch
//! superaccumulator, Matsuoka Bailey 4-Step FFT, and Blelloch/Overlap-Save IIR algorithms in
//! this module execute deterministically in pure Rust on the CPU as a zero-dependency exact
//! numerical reference model (bit-identical across all three quantized backends). Hardware GPU
//! compilation & SASS verification (`nvcc --fmad=false` + `cuobjdump --dump-sass`) are invoked
//! via [`compile_and_audit_cuda_sass`] whenever the NVIDIA CUDA Toolkit is installed; on
//! CPU-only systems it reports `CudaAuditStatus::ToolchainUnavailable` without faking GPU runs.
//!
//! 1. **Zero-FMA CUDA/PTX Kernel Emitter & SASS/PTX Static Verifier**:
//!    emits `--fmad=false` CUDA C++ & functional `sm_120` PTX kernels for Stockham Radix-4
//!    `f64` FFT and 3D FDTD wave PDE, and audits PTX/SASS text to guarantee zero
//!    `fma.*` / `mad.*` / `DFMA` / `FFMA` / `DMAD` contraction instructions. SASS forms
//!    with a zero-register multiplicand (ptxas constant loads) are not contractions.
//! 2. **Phase-Exact GPU IIR Biquad Algorithms**:
//!    - **Overlap-Save with `-320 dBFS` settling margin**: chunked parallel biquad
//!      achieving **0 ULP bit-exact** parity against sequential DF-II transposed IIR.
//!    - **Blelloch Parallel-Prefix 2×2 State-Matrix Scan**: reformulates `s[n] = M s[n-1] + v[n]`
//!      as an associative tree scan (`O(log N)` parallel depth, `< 1e-13` parity).
//! 3. **Ozaki Scheme I (INT8 Bit-Slicing)**: classic `O(S²/2)` exact signed `i8` GEMM
//!    reconstructing IEEE-754 `f64` matrix products to `< 1e-14`.
//! 4. **Ozaki Scheme II (Chinese Remainder Theorem, Uchino, Ozaki & Imamura,
//!    arXiv:2504.08009 / arXiv:2602.02549, 2025–2026)**:
//!    replaces quadratic `O(S²/2)` slices with linear `O(M)` (`M = 20` pairwise-coprime
//!    moduli `<= 113`, `log2(∏ m_j) = 124.31 bits`) modular GEMMs + exact `u128` integer
//!    CRT reconstruction (bit-identical CPU reference and CUDA Stage 4) across THREE
//!    low-precision Tensor Core backends:
//!    - `TensorBackend::Int8` (`INT8` Tensor Cores),
//!    - `TensorBackend::Fp8E4m3` (`FP8 E4M3` 2-limb exact integer decomposition),
//!    - `TensorBackend::Fp4E2m1Base13` (**Hayashi, Mukunoki, Hoshino & Katagiri,
//!      arXiv:2608.06812, Aug 2026**: exact Base-13 FP4 E2M1 limb representation
//!      `{0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0}` covering every residue in `[-56, +56]`
//!      in just 2 FP4 limbs!).
//! 5. **Full-FP64 FFT with Zero FP64 GEMM Instructions (Matsuoka, Sept 2026)**:
//!    factors a size-`N = N1 × N2` complex FFT via **Bailey's 4-step FFT** where both
//!    DFT matrix multiplies execute strictly on `INT8`, `FP8 E4M3`, or `FP4 E2M1` via
//!    Ozaki-II CRT, paired with an exact **Kulisch Fixed-Point Superaccumulator**!

use crate::fft::Complex;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// ============================================================================
// 1. Exact Kulisch Fixed-Point Superaccumulator (Zero Rounding on Summation)
// ============================================================================

/// Exact IEEE-754 `f64` **Kulisch Fixed-Point Superaccumulator** (`2304` bits across
/// `36 × u64` limbs covering the complete normal+subnormal `f64` exponent range
/// `2^{-1074} .. 2^{+1024}` with zero intermediate rounding error!).
///
/// Correctly evaluates catastrophic cancellation sums such as `1e16 + 1.0 - 1e16 == 1.0`
/// to exact 0 ULP IEEE-754 rounding.
#[derive(Debug, Clone)]
pub struct KulischAcc {
    /// Positive-magnitude fixed-point limbs (`limb[0]` = bit `2^{-1088}`, `36` limbs = 2304 bits).
    pos: [u64; 36],
    /// Negative-magnitude fixed-point limbs.
    neg: [u64; 36],
}

impl Default for KulischAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl KulischAcc {
    const BIAS_BITS: i32 = 1088; // Limb 0 bit 0 represents 2^(-1088)

    pub fn new() -> Self {
        Self {
            pos: [0u64; 36],
            neg: [0u64; 36],
        }
    }

    /// Add one finite `f64` exactly with zero rounding loss.
    pub fn add(&mut self, val: f64) {
        if val == 0.0 || !val.is_finite() {
            return;
        }
        let bits = val.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_raw = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mant, exp2) = if exp_raw == 0 {
            (frac, -1074)
        } else {
            (frac | (1u64 << 52), exp_raw - 1023 - 52)
        };

        let bit_pos = exp2 + Self::BIAS_BITS;
        if !(0..(36 * 64 - 64)).contains(&bit_pos) {
            return;
        }
        let limb = (bit_pos as usize) / 64;
        let shift = (bit_pos as usize) % 64;
        let target = if neg { &mut self.neg } else { &mut self.pos };

        let lo = mant << shift;
        let hi = if shift == 0 { 0 } else { mant >> (64 - shift) };
        let (s0, c0) = target[limb].overflowing_add(lo);
        target[limb] = s0;
        let mut carry = (hi as u128) + (c0 as u128);
        let mut idx = limb + 1;
        while carry != 0 && idx < target.len() {
            let sum = (target[idx] as u128) + carry;
            target[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
    }

    /// Finalize exact fixed-point difference `pos - neg` rounded once to nearest IEEE-754 `f64`.
    pub fn finalize(&self) -> f64 {
        // Compare pos vs neg from most significant limb downward.
        let mut cmp = 0i32;
        for i in (0..36).rev() {
            if self.pos[i] != self.neg[i] {
                cmp = if self.pos[i] > self.neg[i] { 1 } else { -1 };
                break;
            }
        }
        if cmp == 0 {
            return 0.0;
        }
        let (big, small, sign) = if cmp > 0 {
            (&self.pos, &self.neg, 1.0_f64)
        } else {
            (&self.neg, &self.pos, -1.0_f64)
        };
        // Exact multi-precision subtraction diff = big - small.
        let mut diff = [0u64; 36];
        let mut borrow = 0u128;
        for i in 0..36 {
            let bi = big[i] as u128;
            let si = (small[i] as u128) + borrow;
            if bi >= si {
                diff[i] = (bi - si) as u64;
                borrow = 0;
            } else {
                diff[i] = ((1u128 << 64) + bi - si) as u64;
                borrow = 1;
            }
        }
        // Locate highest non-zero bit.
        let mut top_limb = 35usize;
        while top_limb > 0 && diff[top_limb] == 0 {
            top_limb -= 1;
        }
        if diff[top_limb] == 0 {
            return 0.0;
        }
        let lead = 63 - (diff[top_limb].leading_zeros() as usize);
        let top_bit = top_limb * 64 + lead;

        // A result below 2^-1022 is subnormal: fewer than 53 significand bits fit,
        // so the 53-bit rounding position below (`top_bit - 52`) is finer than the
        // subnormal grid `2^-1074` (fixed-point bit 14). Round the exact difference
        // once, directly onto that grid. Scaling a rounded 53-bit significand by
        // `ldexp_exact` instead would underflow `2^exp2` to zero (`exp2 < -1074`)
        // or, with the operand-first form, double-round through the subnormal grid.
        if top_bit < 66 {
            // `top_bit < 66` leaves only limbs 0 and 1 non-zero.
            let exact = (diff[0] as u128) | ((diff[1] as u128) << 64);
            let mut frac = (exact >> 14) as u64; // units of 2^-1074, < 2^52
            let sub_round = ((exact >> 13) & 1) as u64;
            let sub_sticky = (exact & ((1u128 << 13) - 1)) != 0;
            if sub_round == 1 && (sub_sticky || (frac & 1) == 1) {
                frac += 1; // 2^52 lands exactly on the smallest normal, 2^-1022.
            }
            return sign * f64::from_bits(frac);
        }

        // Extract top 54 bits (53 mantissa + round bit) + sticky bit for exact round-to-nearest-even.
        let get_bit = |b: usize| -> u64 { (diff[b / 64] >> (b % 64)) & 1 };
        let mut sig53 = 0u64;
        for k in 0..53 {
            if top_bit >= k {
                sig53 = (sig53 << 1) | get_bit(top_bit - k);
            } else {
                sig53 <<= 1;
            }
        }
        let round_bit = if top_bit >= 53 {
            get_bit(top_bit - 53)
        } else {
            0
        };
        let mut sticky = 0u64;
        if top_bit >= 54 {
            let sb = top_bit - 54;
            let s_limb = sb / 64;
            let s_rem = sb % 64;
            let mask = if s_rem == 63 {
                u64::MAX
            } else {
                (1u64 << (s_rem + 1)) - 1
            };
            if (diff[s_limb] & mask) != 0 {
                sticky = 1;
            } else {
                for &limb_val in &diff[..s_limb] {
                    if limb_val != 0 {
                        sticky = 1;
                        break;
                    }
                }
            }
        }
        // Round to nearest, ties to even.
        if round_bit == 1 && (sticky == 1 || (sig53 & 1) == 1) {
            sig53 += 1;
        }
        let exp2 = (top_bit as i32) - Self::BIAS_BITS - 52;
        ldexp_exact(sign * (sig53 as f64), exp2)
    }
}

/// Power-of-two scaling `x * 2^exp` in IEEE-754 `f64`, chunked so arbitrary exponents
/// never form an unrepresentable intermediate factor.
///
/// Exact only while every intermediate stays in the normal range: each chunk is a real
/// multiply, so a value that passes through the subnormal range can round more than once
/// (and a tiny `x` scaled by a very small factor can flush to zero early). The Ozaki-II
/// epilogues pass an integer-valued `val >= 1` with exponents `>= -1140`, so the chunk is
/// exact and only the final multiply rounds once, matching the device `ldexp_zero_fma`.
#[inline]
pub fn ldexp_exact(mut x: f64, mut exp: i32) -> f64 {
    while exp > 1000 {
        x *= f64::from_bits(((1000 + 1023) as u64) << 52);
        exp -= 1000;
    }
    while exp < -1000 {
        x *= f64::from_bits(((-1000 + 1023) as u64) << 52);
        exp += 1000;
    }
    if exp == 0 {
        return x;
    }
    let factor = f64::from_bits(((exp + 1023) as u64) << 52);
    x * factor
}

/// Extract normalized IEEE-754 binary exponent `e` such that `|x| = m * 2^e`, `m in [0.5, 1.0)`.
#[inline]
fn frexp_exp(x: f64) -> i32 {
    let ax = x.abs();
    if ax == 0.0 {
        return 0;
    }
    let bits = ax.to_bits();
    let e = ((bits >> 52) & 0x7FF) as i32;
    if e == 0 {
        // Subnormal: normalize via 2^64
        let norm = ax * ldexp_exact(1.0, 64);
        (((norm.to_bits() >> 52) & 0x7FF) as i32) - 1022 - 64
    } else {
        e - 1022
    }
}

// ============================================================================
// 2. Ozaki Scheme I (INT8 Bit-Slicing) & Ozaki Scheme II (CRT) on
//    INT8, FP8 (E4M3), and FP4 (E2M1 Base-13) Blackwell Tensor Cores
// ============================================================================

/// Low-precision Blackwell Tensor Core arithmetic substrate for Ozaki-II CRT emulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorBackend {
    /// Standard INT8 Tensor Core (`i8 * i8 -> i32`).
    Int8,
    /// FP8 E4M3 Tensor Core (exact 2-limb base-16 integer decomposition, every limb in `[-8, +8]`).
    Fp8E4m3,
    /// Blackwell FP4 (E2M1) Tensor Core using Hayashi–Mukunoki–Hoshino–Katagiri (arXiv:2608.06812)
    /// Base-13 E2M1 limb representation (`2 * E2M1 in {0, ±1, ±2, ±3, ±4, ±6, ±8}`).
    Fp4E2m1Base13,
}

/// Exact FP4 E2M1 value check: returns `true` iff `v` is an exact OCP/Blackwell FP4 E2M1 float.
#[inline]
pub fn is_exact_fp4_e2m1(v: f64) -> bool {
    matches!((v.abs() * 2.0) as i32, 0 | 1 | 2 | 3 | 4 | 6 | 8 | 12)
        && ((v.abs() * 2.0) - ((v.abs() * 2.0) as i32 as f64)).abs() == 0.0
}

/// Encode any symmetric modular residue `r in [-56, +56]` into exact 2-limb Base-13 FP4 E2M1
/// values `(e0, e1)` such that `r == 2 * e0 + 26 * e1` and BOTH `e0`, `e1` are exact FP4 E2M1!
#[inline]
pub fn encode_base13_fp4_e2m1(r: i32) -> (f64, f64) {
    // Complete residue system mod 13 from doubled E2M1 set {0, ±1, ±2, ±3, ±4, ±6, ±8}:
    // rem in 0..13 -> d0 in {0, 1, 2, 3, 4, -8, 6, -6, 8, -4, -3, -2, -1}
    const REM_TO_D: [i32; 13] = [0, 1, 2, 3, 4, -8, 6, -6, 8, -4, -3, -2, -1];
    let mut rem0 = r % 13;
    if rem0 < 0 {
        rem0 += 13;
    }
    let d0 = REM_TO_D[rem0 as usize];
    let d1 = (r - d0) / 13;
    debug_assert_eq!(d0 + 13 * d1, r);
    let e0 = (d0 as f64) * 0.5;
    let e1 = (d1 as f64) * 0.5;
    debug_assert!(is_exact_fp4_e2m1(e0) && is_exact_fp4_e2m1(e1));
    (e0, e1)
}

/// Ozaki Scheme I (`O(S²/2)` INT8 bit-slicing) IEEE-754 `f64` matrix multiplication `C = A * B`.
///
/// Slices rows of `A` and columns of `B` into `n_slices` (`9`, 6 bits per slice -> 54 bits)
/// exact signed `i8` matrices, executes integer dot products, and accumulates into `f64`.
///
/// Scales are carried as binary exponents, never as `f64` factors: for a subnormal row or
/// column maximum the slice quantum `2^(e - 6)` underflows to zero, any division by it is
/// meaningless, and an `f64` scale of zero would be indistinguishable from an all-zero row.
/// Quantizing with `ldexp_exact(v, -se)` scales the value up by a power of two (exact for
/// every finite `f64`), while `i32::MIN` marks a genuinely zero row/column.
pub fn ozaki1_int8_gemm(a: &[Vec<f64>], b: &[Vec<f64>], n_slices: usize) -> Vec<Vec<f64>> {
    let m = a.len();
    let k_dim = a[0].len();
    let n = b[0].len();
    const BITS: i32 = 6;

    let mut ea = vec![i32::MIN; m];
    let mut sl_a = vec![vec![vec![0i8; k_dim]; m]; n_slices];
    for i in 0..m {
        let mx = a[i].iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            continue;
        }
        #[cfg(test)]
        if ozaki1_subnormal_sabotage() && mx < f64::MIN_POSITIVE {
            // Sabotage: restore the pre-fix silent skip of subnormal rows.
            continue;
        }
        let e = frexp_exp(mx);
        ea[i] = e;
        let mut rem = a[i].clone();
        for (sl, slice_mat) in sl_a.iter_mut().enumerate() {
            let se = e - BITS * (sl as i32 + 1);
            for t in 0..k_dim {
                let q = ldexp_exact(rem[t], -se).round().clamp(-127.0, 127.0) as i8;
                slice_mat[i][t] = q;
                rem[t] -= ldexp_exact(q as f64, se);
            }
        }
    }

    let mut eb = vec![i32::MIN; n];
    let mut sl_b = vec![vec![vec![0i8; k_dim]; n]; n_slices];
    for j in 0..n {
        let mx = (0..k_dim).map(|t| b[t][j].abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            continue;
        }
        #[cfg(test)]
        if ozaki1_subnormal_sabotage() && mx < f64::MIN_POSITIVE {
            continue;
        }
        let e = frexp_exp(mx);
        eb[j] = e;
        let mut rem: Vec<f64> = (0..k_dim).map(|t| b[t][j]).collect();
        for (sl, slice_mat) in sl_b.iter_mut().enumerate() {
            let se = e - BITS * (sl as i32 + 1);
            for t in 0..k_dim {
                let q = ldexp_exact(rem[t], -se).round().clamp(-127.0, 127.0) as i8;
                slice_mat[j][t] = q;
                rem[t] -= ldexp_exact(q as f64, se);
            }
        }
    }

    let mut c = vec![vec![0.0_f64; n]; m];
    for (p, slice_a) in sl_a.iter().enumerate() {
        for (q, slice_b) in sl_b.iter().enumerate() {
            if p + q > n_slices + 1 {
                continue;
            }
            let shift = -((p + q) as i32) * BITS;
            for i in 0..m {
                if ea[i] == i32::MIN {
                    continue;
                }
                let row_a = &slice_a[i];
                for j in 0..n {
                    if eb[j] == i32::MIN {
                        continue;
                    }
                    let col_b = &slice_b[j];
                    let mut acc = 0i32;
                    for t in 0..k_dim {
                        acc += (row_a[t] as i32) * (col_b[t] as i32);
                    }
                    if acc != 0 {
                        c[i][j] += ldexp_exact(acc as f64, ea[i] + eb[j] - 2 * BITS + shift);
                    }
                }
            }
        }
    }
    c
}

/// Test-only: restore the pre-fix Ozaki-I behavior, where a subnormal row/column
/// maximum underflowed the `f64` scale `2^(e - 6)` to zero and the row was silently
/// skipped. `ABRAS_SABOTAGE_OZAKI1_SUBNORMAL=1` (explicit `1`/`true`), cached once per
/// process.
#[cfg(test)]
fn ozaki1_subnormal_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_OZAKI1_SUBNORMAL")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// 20 pairwise-coprime moduli `<= 113` (`log2(∏ m_j) = 124.31 bits`), simultaneously valid for
/// single-limb `INT8`, 2-limb `FP8 E4M3`, AND 2-limb Base-13 `FP4 E2M1` (`[-56, +56]`)!
pub const OZAKI2_MODULI: [i32; 20] = [
    113, 109, 107, 103, 101, 97, 89, 83, 81, 79, 73, 71, 67, 64, 61, 59, 53, 49, 47, 43,
];

#[inline]
fn sym_mod_i64(x: i64, m: i32) -> i32 {
    let m64 = m as i64;
    let mut r = x % m64;
    if r < 0 {
        r += m64;
    }
    if r > m64 / 2 {
        r -= m64;
    }
    r as i32
}

/// Fixed-point scaling exponent used by the Ozaki-II limb decomposition.
///
/// `53` keeps the full IEEE-754 `f64` mantissa for every row/column magnitude when
/// `k <= 131_072` (worst-case product sum `< 2^123 < M_BIG / 2`). Larger `K` reduces the
/// per-element bit budget so the CRT reconstruction stays inside `M_BIG / 2`.
///
/// This MUST stay identical to `abras_cuda::ozaki2_shift_bits`: the live GPU stage-1
/// decomposition and this CPU reference must quantize identical limbs for bit-exact parity.
#[inline]
pub fn ozaki2_shift_bits(k_dim: usize) -> i32 {
    if k_dim <= 131_072 {
        53
    } else {
        let log2_k = (k_dim as f64).log2().ceil() as i32;
        ((123 - log2_k) / 2).clamp(40, 53)
    }
}

/// Quantize one operand to the Stage-1 limb grid: `round_ties_even(x * 2^(shift - e))`,
/// where `e = frexp_exp(max|x|)` over the row (A) or column (B) and
/// `shift = ozaki2_shift_bits(K)`.
///
/// The device Stage-1 kernels scale the value *up* by `2^(shift - e)`
/// (`ldexp_zero_fma(v, shift_bits - ea)` then `llrint`, in both
/// `ozaki2_blackwell_mma.cu` and `ozaki2_optimal_q.cu`). Forming the reciprocal
/// scale `2^(e - shift)` instead underflows to `+0.0` once `e - shift < -1074`,
/// i.e. for any row/column whose maximum magnitude is below `2^-1021`; `x / 0.0`
/// is then infinite and the `as i64` cast saturates. Scaling the value the same
/// way the device does is exact for every finite `f64`: `|x| < 2^e` keeps the
/// product below `2^shift`.
///
/// Test-only: `ABRAS_SABOTAGE_BLACKWELL_LIMB_SCALE=1` (explicit `1`/`true`)
/// restores the reciprocal scale so the subnormal Stage-1 regression test reds.
#[inline]
fn ozaki_limb(x: f64, e: i32, shift: i32) -> i64 {
    #[cfg(test)]
    {
        if blackwell_limb_scale_sabotage() {
            let sc = ldexp_exact(1.0, e - shift);
            return (x / sc).round_ties_even() as i64;
        }
    }
    ldexp_exact(x, shift - e).round_ties_even() as i64
}

/// Test-only: restore the pre-fix reciprocal limb scale in [`ozaki_limb`] so the
/// subnormal Stage-1 test reds. An explicit `1`/`true` enables it; cached once
/// per process.
#[cfg(test)]
fn blackwell_limb_scale_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_BLACKWELL_LIMB_SCALE")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Test-only: perturb one legacy CRT residue per cell so the legacy-vs-optimal-Q
/// equality test reds. An explicit `1`/`true` enables it; cached once per process.
#[cfg(test)]
fn blackwell_legacy_crt_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_BLACKWELL_LEGACY_CRT")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Exact CRT accumulation of one output cell's modular residues into `[0, M_BIG)`.
///
/// This is the same arithmetic as `abras_ozaki2_crt_reconstruct_u128_f64` Stage 4:
/// canonical residue -> `t = r * (M/m)^-1 mod m` -> `acc += t * (M/m)` folded mod `M`.
/// Kept separate so tests can assert the reconstructed *integer* limb result directly,
/// rather than only the final rounded `f64`.
fn crt_accumulate(residues: &[i32], m_big: u128, invs: &[i32], m_divs: &[u128]) -> u128 {
    let mut acc = 0u128;
    for (idx, &m) in OZAKI2_MODULI.iter().enumerate() {
        let m_u = m as u128;
        let r = residues[idx].rem_euclid(m) as u128;
        let t = (r * invs[idx] as u128) % m_u;
        acc += t * m_divs[idx];
        if acc >= m_big {
            acc -= m_big;
        }
    }
    acc
}

fn mod_inv_u128(a: u128, m: u128) -> i32 {
    let mut t = 0i128;
    let mut new_t = 1i128;
    let mut r = m as i128;
    let mut new_r = (a % m) as i128;
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    if t < 0 {
        t += m as i128;
    }
    t as i32
}

/// **Ozaki Scheme II (Chinese Remainder Theorem)** IEEE-754 `f64` matrix multiply `C = A * B`
/// (Uchino, Ozaki & Imamura, arXiv:2504.08009 / arXiv:2602.02549) across `INT8`, `FP8 E4M3`,
/// or **Blackwell FP4 (E2M1 Base-13)** (Hayashi, Mukunoki, Hoshino & Katagiri, arXiv:2608.06812).
///
/// Uses linear `O(M)` (`M = 20`) modular GEMMs with zero FMA contraction and an **exact
/// 128-bit integer CRT reconstruction** (`INT8`, `FP8`, and `FP4` produce bit-identical
/// results to each other and, for identical inputs, bit-identical results to the live
/// CUDA [`ozaki2_crt_gemm_with_cuda`] Stage-4 reconstruction).
///
/// Invariant: with `shift = ozaki2_shift_bits(K)`, every scaled limb is
/// `q = round(a * 2^(shift - e))` with `|q| <= 2^shift`, so
/// `|sum_t q_a q_b| <= K * 2^(2*shift) < M_BIG / 2` for the shipped `K` budget. The CRT
/// therefore recovers the signed integer product exactly, and both the CPU and GPU paths
/// convert that same `u128` to `f64` with the identical single round-to-nearest-even
/// conversion (`abras_u128_to_f64_rn`).
pub fn ozaki2_crt_gemm(a: &[Vec<f64>], b: &[Vec<f64>], backend: TensorBackend) -> Vec<Vec<f64>> {
    // Optimal-Q schedules (Mazumder, Calotoiu & Hoefler, arXiv:2609.37693): when the
    // paper's pinned schedule for this alphabet covers `k_dim`, execute its construction
    // (optimal Q, per-channel forms, reduce-then-combine epilogue) instead of the legacy
    // fixed 20-modulus set. Both recover the same exact integer product, so the returned
    // FP64 values are bit-identical wherever the two windows overlap.
    let alphabet = match backend {
        TensorBackend::Int8 => OzakiAlphabet::Int8,
        TensorBackend::Fp8E4m3 => OzakiAlphabet::Fp8E4m3,
        TensorBackend::Fp4E2m1Base13 => OzakiAlphabet::Fp4E2m1,
    };
    if let Some(out) = ozaki2_optimal_q_gemm(a, b, alphabet) {
        return out;
    }

    ozaki2_crt_gemm_legacy(a, b, backend)
}

/// Legacy fixed 20-modulus Ozaki-II pipeline (the CPU reference for
/// `ozaki2_blackwell_mma.cu`), used when the optimal-Q schedule is not exact at this
/// `K`. Kept separate from [`ozaki2_crt_gemm`] so the fallback has direct test coverage:
/// the public entry point prefers the optimal-Q path wherever its window covers `K`, so
/// this substrate would otherwise never run on the shapes the tests use.
fn ozaki2_crt_gemm_legacy(a: &[Vec<f64>], b: &[Vec<f64>], backend: TensorBackend) -> Vec<Vec<f64>> {
    let m_rows = a.len();
    let k_dim = a[0].len();
    let n_cols = b[0].len();

    // Product of all 20 coprime moduli fits cleanly inside u128 (124.31 bits < 128 bits!).
    let mut m_big = 1u128;
    for &m in &OZAKI2_MODULI {
        m_big *= m as u128;
    }
    let m_half = m_big / 2;
    let mut invs = [0i32; 20];
    let mut m_divs = [0u128; 20];
    for (idx, &m) in OZAKI2_MODULI.iter().enumerate() {
        m_divs[idx] = m_big / (m as u128);
        invs[idx] = mod_inv_u128(m_divs[idx], m as u128);
    }

    // Scale rows of A and columns of B to exact `shift`-bit integers (all 53 mantissa bits
    // when K <= 131072). `i32::MIN` marks an identically-zero row/column.
    let shift = ozaki2_shift_bits(k_dim);
    let mut ea = vec![i32::MIN; m_rows];
    let mut a_int = vec![vec![0i64; k_dim]; m_rows];
    for i in 0..m_rows {
        let mx = a[i].iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            continue;
        }
        ea[i] = frexp_exp(mx);
        for t in 0..k_dim {
            // Device Stage 1 scales the value up (`ldexp_zero_fma(v, shift - e)` then
            // `llrint`); `ozaki_limb` mirrors that direction and rounding exactly.
            a_int[i][t] = ozaki_limb(a[i][t], ea[i], shift);
        }
    }

    let mut eb = vec![i32::MIN; n_cols];
    let mut b_int = vec![vec![0i64; n_cols]; k_dim];
    for j in 0..n_cols {
        let mx = (0..k_dim).map(|t| b[t][j].abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            continue;
        }
        eb[j] = frexp_exp(mx);
        for t in 0..k_dim {
            b_int[t][j] = ozaki_limb(b[t][j], eb[j], shift);
        }
    }

    // Linear O(M) modular GEMMs on the selected low-precision Tensor Core substrate.
    let mut c_mods = vec![vec![vec![0i32; n_cols]; m_rows]; OZAKI2_MODULI.len()];
    for (idx, &m) in OZAKI2_MODULI.iter().enumerate() {
        let mut am = vec![vec![0i32; k_dim]; m_rows];
        for i in 0..m_rows {
            for t in 0..k_dim {
                am[i][t] = sym_mod_i64(a_int[i][t], m);
            }
        }
        let mut bm = vec![vec![0i32; n_cols]; k_dim];
        for t in 0..k_dim {
            for j in 0..n_cols {
                bm[t][j] = sym_mod_i64(b_int[t][j], m);
            }
        }

        match backend {
            TensorBackend::Int8 => {
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        let mut acc = 0i64;
                        for t in 0..k_dim {
                            acc += (am[i][t] as i8 as i64) * (bm[t][j] as i8 as i64);
                        }
                        c_mods[idx][i][j] = sym_mod_i64(acc, m);
                    }
                }
            }
            TensorBackend::Fp8E4m3 => {
                // Split residue r in [-56, +56] into exact FP8 E4M3 limbs r = lo + 16*hi (both in [-8, +8]).
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        let mut p00 = 0.0_f64;
                        let mut p01 = 0.0_f64;
                        let mut p10 = 0.0_f64;
                        let mut p11 = 0.0_f64;
                        for t in 0..k_dim {
                            let a_hi = ((am[i][t] as f64) / 16.0).round();
                            let a_lo = (am[i][t] as f64) - 16.0 * a_hi;
                            let b_hi = ((bm[t][j] as f64) / 16.0).round();
                            let b_lo = (bm[t][j] as f64) - 16.0 * b_hi;
                            p00 += a_lo * b_lo;
                            p01 += a_lo * b_hi;
                            p10 += a_hi * b_lo;
                            p11 += a_hi * b_hi;
                        }
                        let acc = (p00.round() as i64)
                            + 16 * ((p01 + p10).round() as i64)
                            + 256 * (p11.round() as i64);
                        c_mods[idx][i][j] = sym_mod_i64(acc, m);
                    }
                }
            }
            TensorBackend::Fp4E2m1Base13 => {
                // Hayashi et al. (Aug 2026, arXiv:2608.06812): exact 2-limb Base-13 FP4 E2M1 MMA!
                let mut a0 = vec![vec![0.0_f64; k_dim]; m_rows];
                let mut a1 = vec![vec![0.0_f64; k_dim]; m_rows];
                for i in 0..m_rows {
                    for t in 0..k_dim {
                        let (e0, e1) = encode_base13_fp4_e2m1(am[i][t]);
                        a0[i][t] = e0;
                        a1[i][t] = e1;
                    }
                }
                let mut b0 = vec![vec![0.0_f64; n_cols]; k_dim];
                let mut b1 = vec![vec![0.0_f64; n_cols]; k_dim];
                for t in 0..k_dim {
                    for j in 0..n_cols {
                        let (e0, e1) = encode_base13_fp4_e2m1(bm[t][j]);
                        b0[t][j] = e0;
                        b1[t][j] = e1;
                    }
                }
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        let mut p00 = 0.0_f64;
                        let mut p01 = 0.0_f64;
                        let mut p10 = 0.0_f64;
                        let mut p11 = 0.0_f64;
                        for t in 0..k_dim {
                            p00 += a0[i][t] * b0[t][j];
                            p01 += a0[i][t] * b1[t][j];
                            p10 += a1[i][t] * b0[t][j];
                            p11 += a1[i][t] * b1[t][j];
                        }
                        let acc = ((4.0 * p00).round() as i64)
                            + 13 * ((4.0 * (p01 + p10)).round() as i64)
                            + 169 * ((4.0 * p11).round() as i64);
                        c_mods[idx][i][j] = sym_mod_i64(acc, m);
                    }
                }
            }
        }
    }

    // Exact 128-bit integer Chinese Remainder Theorem reconstruction (Uchino–Ozaki–Imamura).
    //
    // Identical arithmetic to the live CUDA `abras_ozaki2_crt_reconstruct_u128_f64` Stage 4:
    // canonical residues -> `t = r * (M/m)^-1 mod m` -> `acc += t * (M/m)` (all in `u128`,
    // folded mod `M` each step) -> balanced signed magnitude -> one RNE `u128` -> `f64`.
    let mut c = vec![vec![0.0_f64; n_cols]; m_rows];
    let mut residues = [0i32; 20];
    for i in 0..m_rows {
        if ea[i] == i32::MIN {
            continue;
        }
        for j in 0..n_cols {
            if eb[j] == i32::MIN {
                continue;
            }
            for (idx, slot) in residues.iter_mut().enumerate() {
                *slot = c_mods[idx][i][j];
            }
            // Test-only: shift one residue so the legacy-vs-optimal-Q equality test reds.
            #[cfg(test)]
            if blackwell_legacy_crt_sabotage() {
                residues[0] = sym_mod_i64(residues[0] as i64 + 1, OZAKI2_MODULI[0]);
            }
            let acc = crt_accumulate(&residues, m_big, &invs, &m_divs);
            let neg = acc > m_half;
            let mag = if neg { m_big - acc } else { acc };
            // One round-to-nearest-even u128 -> f64 conversion (Rust `as`), matching the
            // live CUDA `abras_u128_to_f64_rn` epilogue bit for bit. The old spliced
            // `(hi as f64) * 2^64 + (lo as f64)` rounded `hi` and `lo` independently and
            // differed by 1 ULP for magnitudes at or above the first double-rounding
            // threshold (2^117; e.g. hi = 2^53 + 1, lo = 1).
            let mut val = mag as f64;
            if neg {
                val = -val;
            }
            c[i][j] = ldexp_exact(val, ea[i] + eb[j] - 2 * shift);
        }
    }
    c
}

/// Execute Ozaki-II CRT FP64 matrix multiply `C = A * B`, optionally offloading all 4 stages
/// (device FP64 residue reduction → precision pack → Tensor Core MMA → `u128` CRT → `f64`)
/// to a live NVIDIA GPU via `abras-cuda` when `use_cuda` is true and `--features cuda` is built.
/// Falls back deterministically to the bit-identical CPU [`ozaki2_crt_gemm`] when no GPU is present.
pub fn ozaki2_crt_gemm_with_cuda(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    backend: TensorBackend,
    use_cuda: bool,
    precision: CudaTensorPrecision,
) -> Vec<Vec<f64>> {
    ozaki2_crt_gemm_with_cuda_precision(a, b, backend, use_cuda, precision).0
}

/// [`ozaki2_crt_gemm_with_cuda`], additionally reporting the Tensor Core precision the device
/// actually executed. The runtime resolves [`CudaTensorPrecision::Auto`] against the live
/// architecture and may downgrade an unsupported explicit format, so the executed format is
/// not always the requested one. Returns `None` when the multiply ran on the CPU reference
/// path (no GPU present, runtime init failed, or the device call failed), where no Tensor Core
/// precision exists.
pub fn ozaki2_crt_gemm_with_cuda_precision(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    backend: TensorBackend,
    use_cuda: bool,
    precision: CudaTensorPrecision,
) -> (Vec<Vec<f64>>, Option<CudaTensorPrecision>) {
    if a.is_empty() || b.is_empty() || a[0].is_empty() || b[0].is_empty() {
        return (Vec::new(), None);
    }
    #[cfg(feature = "cuda")]
    if use_cuda {
        match shared_cuda_runtime() {
            Some(rt) => {
                let m = a.len();
                let k = a[0].len();
                let n = b[0].len();
                let mut a_flat = Vec::with_capacity(m * k);
                for row in a {
                    a_flat.extend_from_slice(row);
                }
                let mut b_flat = Vec::with_capacity(k * n);
                for row in b {
                    b_flat.extend_from_slice(row);
                }
                // Optimal-Q Ozaki-II (arXiv:2609.37693): when the resolved device precision
                // is INT8 and the pinned sixteen-modulus schedule is exact at this K, run the
                // paper's Q-GEMM construction (runtime moduli, runtime CRT tables) on device.
                if rt.active_precision(precision.to_cuda()) == abras_cuda::CudaTensorPrecision::Int8
                    && let Some(sched) = ozaki_schedule_for_k(OzakiAlphabet::Int8, k)
                {
                    let moduli: Vec<i32> = sched.channels.iter().map(|c| c.modulus).collect();
                    match abras_cuda::Ozaki2OptimalInt8Schedule::new(moduli) {
                        Ok(dev_sched) => {
                            match rt
                                .run_ozaki2_optimal_int8_gemm(&a_flat, &b_flat, m, k, n, &dev_sched)
                            {
                                Ok(c_flat) => {
                                    crate::cuda_report::record_gpu(
                                        "ozaki2",
                                        "precision int8 (optimal-Q)".to_string(),
                                    );
                                    let mut out = vec![vec![0.0_f64; n]; m];
                                    for i in 0..m {
                                        out[i].copy_from_slice(&c_flat[i * n..(i + 1) * n]);
                                    }
                                    return (out, Some(CudaTensorPrecision::Int8));
                                }
                                Err(e) => crate::cuda_report::record_cpu_fallback("ozaki2-optq", e),
                            }
                        }
                        Err(e) => crate::cuda_report::record_cpu_fallback("ozaki2-optq", e),
                    }
                }
                // Same construction for the FP8 E4M3 schedule (Q = 30: 15 one-limb +
                // 5 Toom channels) when FP8 is the resolved device precision.
                if rt.active_precision(precision.to_cuda())
                    == abras_cuda::CudaTensorPrecision::Fp8E4m3
                    && let Some(sched) = ozaki_schedule_for_k(OzakiAlphabet::Fp8E4m3, k)
                {
                    match sched.mp_plan() {
                        Some(plan) => match rt.run_ozaki2_optimal_mp_gemm(
                            &a_flat,
                            &b_flat,
                            m,
                            k,
                            n,
                            abras_cuda::Ozaki2MpAlphabet::Fp8E4m3,
                            &plan,
                        ) {
                            Ok(c_flat) => {
                                crate::cuda_report::record_gpu(
                                    "ozaki2",
                                    "precision fp8 (optimal-Q)".to_string(),
                                );
                                let mut out = vec![vec![0.0_f64; n]; m];
                                for i in 0..m {
                                    out[i].copy_from_slice(&c_flat[i * n..(i + 1) * n]);
                                }
                                return (out, Some(CudaTensorPrecision::Fp8E4m3));
                            }
                            Err(e) => crate::cuda_report::record_cpu_fallback("ozaki2-optq-fp8", e),
                        },
                        None => crate::cuda_report::record_cpu_fallback(
                            "ozaki2-optq-fp8",
                            "FP8 device plan construction failed",
                        ),
                    }
                }
                // And for the FP4 E2M1 schedule (Q = 59 at K = 2^14: 4 one-limb, 12 Toom,
                // 1 rank-3 and 4 rank-4 schoolbook channels) when NVFP4 is the resolved
                // device precision.  On architectures without an E2M1 MMA the resolution
                // above already downgrades the request to FP8, so this arm only runs where
                // the block-scaled m16n8k64 instruction exists.
                if rt.active_precision(precision.to_cuda())
                    == abras_cuda::CudaTensorPrecision::Nvfp4E2m1
                    && let Some(sched) = ozaki_schedule_for_k(OzakiAlphabet::Fp4E2m1, k)
                {
                    match sched.mp_plan() {
                        Some(plan) => match rt.run_ozaki2_optimal_mp_gemm(
                            &a_flat,
                            &b_flat,
                            m,
                            k,
                            n,
                            abras_cuda::Ozaki2MpAlphabet::Fp4E2m1,
                            &plan,
                        ) {
                            Ok(c_flat) => {
                                crate::cuda_report::record_gpu(
                                    "ozaki2",
                                    "precision fp4 (optimal-Q)".to_string(),
                                );
                                let mut out = vec![vec![0.0_f64; n]; m];
                                for i in 0..m {
                                    out[i].copy_from_slice(&c_flat[i * n..(i + 1) * n]);
                                }
                                return (out, Some(CudaTensorPrecision::Nvfp4E2m1));
                            }
                            Err(e) => crate::cuda_report::record_cpu_fallback("ozaki2-optq-fp4", e),
                        },
                        None => crate::cuda_report::record_cpu_fallback(
                            "ozaki2-optq-fp4",
                            "FP4 device plan construction failed",
                        ),
                    }
                }
                match rt.run_ozaki2_crt_gemm(&a_flat, &b_flat, m, k, n, precision.to_cuda()) {
                    Ok((c_flat, actual_prec)) => {
                        let actual = CudaTensorPrecision::from_cuda(actual_prec);
                        crate::cuda_report::record_gpu(
                            "ozaki2",
                            format!("precision {}", actual.short_tag()),
                        );
                        let mut out = vec![vec![0.0_f64; n]; m];
                        for i in 0..m {
                            out[i].copy_from_slice(&c_flat[i * n..(i + 1) * n]);
                        }
                        return (out, Some(actual));
                    }
                    Err(e) => crate::cuda_report::record_cpu_fallback("ozaki2", e),
                }
            }
            None => crate::cuda_report::record_cpu_fallback("ozaki2", "CUDA runtime unavailable"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (use_cuda, precision);
    (ozaki2_crt_gemm(a, b, backend), None)
}

/// Complex matrix multiply `C = A * B` executed strictly via real Ozaki-II CRT GEMMs
/// on the chosen low-precision Tensor Core backend (`INT8`, `FP8 E4M3`, or `FP4 E2M1`).
pub fn ozaki2_complex_gemm(
    a: &[Vec<Complex>],
    b: &[Vec<Complex>],
    backend: TensorBackend,
) -> Vec<Vec<Complex>> {
    let m = a.len();
    let n = b[0].len();
    let ar: Vec<Vec<f64>> = a.iter().map(|r| r.iter().map(|c| c.re).collect()).collect();
    let ai: Vec<Vec<f64>> = a.iter().map(|r| r.iter().map(|c| c.im).collect()).collect();
    let br: Vec<Vec<f64>> = b.iter().map(|r| r.iter().map(|c| c.re).collect()).collect();
    let bi: Vec<Vec<f64>> = b.iter().map(|r| r.iter().map(|c| c.im).collect()).collect();

    let rr = ozaki2_crt_gemm(&ar, &br, backend);
    let ii = ozaki2_crt_gemm(&ai, &bi, backend);
    let ri = ozaki2_crt_gemm(&ar, &bi, backend);
    let ir = ozaki2_crt_gemm(&ai, &br, backend);

    let mut out = vec![vec![Complex::ZERO; n]; m];
    for i in 0..m {
        for j in 0..n {
            // Final recombination via exact Kulisch superaccumulator (Matsuoka Sept 2026!).
            let mut k_re = KulischAcc::new();
            k_re.add(rr[i][j]);
            k_re.add(-ii[i][j]);
            let mut k_im = KulischAcc::new();
            k_im.add(ri[i][j]);
            k_im.add(ir[i][j]);
            out[i][j] = Complex::new(k_re.finalize(), k_im.finalize());
        }
    }
    out
}

/// **Full-FP64 Bailey 4-Step FFT on Low-Precision Tensor Cores (Matsuoka, Sept 2026)**:
/// computes an exact IEEE-754 `f64` DFT of size `N = n1 * n2` by factoring the FFT into
/// two complex matrix multiplies (`W_{n1} * X` and `Y * W_{n2}^T`) executed strictly via
/// **Ozaki-II CRT (`INT8`, `FP8 E4M3`, or `FP4 E2M1 Base-13`)** + **Kulisch superaccumulator**!
pub fn bailey_ozaki_fft(
    x: &[Complex],
    n1: usize,
    n2: usize,
    backend: TensorBackend,
) -> Vec<Complex> {
    let n = n1 * n2;
    assert_eq!(x.len(), n);

    let w1: Vec<Vec<Complex>> = (0..n1)
        .map(|k1| {
            (0..n1)
                .map(|j1| {
                    let ang = -2.0 * PI * ((k1 * j1) as f64) / (n1 as f64);
                    Complex::new(ang.cos(), ang.sin())
                })
                .collect()
        })
        .collect();

    let w2_t: Vec<Vec<Complex>> = (0..n2)
        .map(|j2| {
            (0..n2)
                .map(|k2| {
                    let ang = -2.0 * PI * ((k2 * j2) as f64) / (n2 as f64);
                    Complex::new(ang.cos(), ang.sin())
                })
                .collect()
        })
        .collect();

    let mut x_mat = vec![vec![Complex::ZERO; n2]; n1];
    for j1 in 0..n1 {
        for j2 in 0..n2 {
            x_mat[j1][j2] = x[j1 * n2 + j2];
        }
    }

    // Step 1: N2 column DFTs of size N1 via Ozaki-II CRT Tensor Core GEMM.
    let mut y1 = ozaki2_complex_gemm(&w1, &x_mat, backend);

    // Step 2: Multiply by Bailey twiddle factors W_N^{k1 * j2}.
    for (k1, row) in y1.iter_mut().enumerate() {
        for (j2, cell) in row.iter_mut().enumerate() {
            let ang = -2.0 * PI * ((k1 * j2) as f64) / (n as f64);
            let tw = Complex::new(ang.cos(), ang.sin());
            *cell = cell.mul(tw);
        }
    }

    // Step 3: N1 row DFTs of size N2 via Ozaki-II CRT Tensor Core GEMM.
    let y3 = ozaki2_complex_gemm(&y1, &w2_t, backend);

    // Step 4: Transpose read-out k = k2 * n1 + k1.
    let mut out = vec![Complex::ZERO; n];
    for k1 in 0..n1 {
        for k2 in 0..n2 {
            out[k2 * n1 + k1] = y3[k1][k2];
        }
    }
    out
}

// ============================================================================
// 3. Phase-Exact GPU IIR Biquad Algorithms:
//    (A) Overlap-Save with -320 dBFS settling margin (0 ULP bit-exact)
//    (B) Blelloch Parallel-Prefix 2×2 State-Matrix Scan
// ============================================================================

/// Chunk length actually used by [`BiquadCoeffs::process_overlap_save`].
///
/// A `block_len` of `0` would make `end == pos` on every iteration and the chunk loop
/// would never advance, so it degenerates to a single-sample block. Every `block_len >= 1`
/// is returned unchanged, so those outputs stay bit-identical to the pre-fix loop.
///
/// Test-only: `ABRAS_SABOTAGE_BLACKWELL_BLOCK_ZERO=1` restores the unguarded `0` so the
/// helper-level test reds; that test asserts on this helper before it ever enters the loop,
/// so the red leg fails instead of hanging.
fn overlap_save_block_len(block_len: usize) -> usize {
    #[cfg(test)]
    {
        if blackwell_block_zero_sabotage() {
            return block_len;
        }
    }
    block_len.max(1)
}

/// Test-only: let [`overlap_save_block_len`] return `0` so its test reds without running
/// the zero-length chunk loop (which would spin forever). An explicit `1`/`true` enables
/// it; cached once per process.
#[cfg(test)]
fn blackwell_block_zero_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_BLACKWELL_BLOCK_ZERO")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Direct Form II Transposed biquad coefficients (`a0 == 1.0`).
#[derive(Debug, Clone, Copy)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    /// Reference sequential DF-II transposed biquad (zero FMA).
    pub fn process_sequential(&self, x: &[f64]) -> Vec<f64> {
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        let mut out = Vec::with_capacity(x.len());
        for &xn in x {
            let y = self.b0 * xn + z1;
            let nz1 = self.b1 * xn - self.a1 * y + z2;
            let nz2 = self.b2 * xn - self.a2 * y;
            z1 = nz1;
            z2 = nz2;
            out.push(y);
        }
        out
    }

    /// Exact `-320 dBFS` pole impulse settling margin (in samples) for Overlap-Save GPU IIR.
    ///
    /// Computes the spectral radius `r = max(|pole_1|, |pole_2|)` of `1 + a1 z^-1 + a2 z^-2`
    /// and returns `ceil(-320 / (20 * log10(r)))` plus a 16-sample safety guard.
    pub fn settling_margin_samples(&self) -> usize {
        let disc = self.a1 * self.a1 - 4.0 * self.a2;
        let r = if disc < 0.0 {
            self.a2.abs().sqrt()
        } else {
            let s = disc.sqrt();
            let r1 = (-self.a1 + s).abs() * 0.5;
            let r2 = (-self.a1 - s).abs() * 0.5;
            r1.max(r2)
        };
        if r <= 1e-12 {
            return 16;
        }
        let r_clamped = r.min(0.9999);
        let n = (-320.0 / (20.0 * r_clamped.log10())).ceil() as usize;
        n + 16
    }

    /// Parallel-chunk **Overlap-Save GPU IIR** with exact `-320 dBFS` settling margin.
    ///
    /// Each block starts `margin` samples early with zero state; because every pole decays
    /// below `-320 dBFS` (`< 10^{-16}`) across the overlap apron, every kept output sample
    /// matches the sequential IIR to **0–1 ULP** without cross-block state dependencies!
    ///
    /// A `block_len` of `0` is treated as `1` (one-sample blocks) so the chunk loop always
    /// advances; every `block_len >= 1` is used as given and stays bit-identical.
    pub fn process_overlap_save(&self, x: &[f64], block_len: usize) -> Vec<f64> {
        let block_len = overlap_save_block_len(block_len);
        let n = x.len();
        let margin = self.settling_margin_samples();
        let mut out = vec![0.0_f64; n];
        let mut pos = 0usize;
        while pos < n {
            let end = (pos + block_len).min(n);
            let start = pos.saturating_sub(margin);
            let mut z1 = 0.0_f64;
            let mut z2 = 0.0_f64;
            for (idx, &xn) in x[start..end].iter().enumerate() {
                let y = self.b0 * xn + z1;
                let nz1 = self.b1 * xn - self.a1 * y + z2;
                let nz2 = self.b2 * xn - self.a2 * y;
                z1 = nz1;
                z2 = nz2;
                let abs_i = start + idx;
                if abs_i >= pos {
                    out[abs_i] = y;
                }
            }
            pos = end;
        }
        out
    }

    /// **Blelloch Parallel-Prefix 2×2 State-Matrix Scan** (`O(log N)` parallel depth).
    ///
    /// Expresses DF-II transposed state update as the affine recurrence
    /// `s[n] = M s[n-1] + v[n]` where `M = [[-a1, 1], [-a2, 0]]` and
    /// `v[n] = [(b1 - a1*b0)*x[n], (b2 - a2*b0)*x[n]]^T`, and executes an exact Blelloch
    /// up-sweep + down-sweep exclusive tree scan over the associative composition
    /// `(M2, v2) ∘ (M1, v1) = (M2*M1, M2*v1 + v2)`.
    pub fn process_blelloch_scan(&self, x: &[f64]) -> Vec<f64> {
        if x.is_empty() {
            return Vec::new();
        }
        let n_orig = x.len();
        let n = n_orig.next_power_of_two();

        #[derive(Clone, Copy)]
        struct Elem {
            m: [f64; 4], // row-major 2x2
            v: [f64; 2],
        }
        const IDENT: Elem = Elem {
            m: [1.0, 0.0, 0.0, 1.0],
            v: [0.0, 0.0],
        };
        let compose = |e2: Elem, e1: Elem| -> Elem {
            let m = [
                e2.m[0] * e1.m[0] + e2.m[1] * e1.m[2],
                e2.m[0] * e1.m[1] + e2.m[1] * e1.m[3],
                e2.m[2] * e1.m[0] + e2.m[3] * e1.m[2],
                e2.m[2] * e1.m[1] + e2.m[3] * e1.m[3],
            ];
            let v = [
                e2.m[0] * e1.v[0] + e2.m[1] * e1.v[1] + e2.v[0],
                e2.m[2] * e1.v[0] + e2.m[3] * e1.v[1] + e2.v[1],
            ];
            Elem { m, v }
        };

        let c1 = self.b1 - self.a1 * self.b0;
        let c2 = self.b2 - self.a2 * self.b0;
        let m_step = [-self.a1, 1.0, -self.a2, 0.0];

        let mut tree = vec![IDENT; n];
        for i in 0..n_orig {
            tree[i] = Elem {
                m: m_step,
                v: [c1 * x[i], c2 * x[i]],
            };
        }

        // Up-sweep (parallel reduction phase).
        let mut d = 1usize;
        while d < n {
            let step = 2 * d;
            let mut i = 0usize;
            while i < n {
                tree[i + step - 1] = compose(tree[i + step - 1], tree[i + d - 1]);
                i += step;
            }
            d = step;
        }

        // Exclusive root = identity.
        tree[n - 1] = IDENT;

        // Down-sweep (parallel prefix distribution phase).
        d >>= 1;
        while d >= 1 {
            let step = 2 * d;
            let mut i = 0usize;
            while i < n {
                let t = tree[i + d - 1];
                tree[i + d - 1] = tree[i + step - 1];
                tree[i + step - 1] = compose(t, tree[i + step - 1]);
                i += step;
            }
            d >>= 1;
        }

        // tree[i].v[0] now holds exact pre-sample state z1[i - 1]!
        (0..n_orig).map(|i| self.b0 * x[i] + tree[i].v[0]).collect()
    }
}

// ============================================================================
// 4. Zero-FMA Blackwell (`sm_120`) CUDA C++ & PTX Kernel Source + Static Audit
// ============================================================================

/// Zero-FMA (`--fmad=false`) Blackwell `sm_120` CUDA C++ kernel source covering:
/// 1. Stockham Radix-4 `f64` FFT (`__dmul_rn` / `__dadd_rn` intrinsics, zero FMA),
/// 2. 3D Wave-Equation FDTD PDE stencil (operand-for-operand mirror of production
///    `crates/abras-cuda/kernels/fdtd_3d.cu`).
///
/// This is the self-contained SASS-audit fixture for this module; the production
/// ray-tracer, BEM, FDN and NTT kernels live in the `abras-cuda` crate.
pub const BLACKWELL_CUDA_KERNELS: &str = r#"// abras Blackwell (sm_120) Zero-FMA Acoustic Physics Kernels
// Compile with: nvcc -std=c++23 -arch=sm_120 --fmad=false -Xcompiler -ffp-contract=off -O3 -ptx
#include <stdint.h>

extern "C" __global__ void stockham_radix4_f64_step(
    const double* __restrict__ in_re, const double* __restrict__ in_im,
    const double* __restrict__ tw_re, const double* __restrict__ tw_im,
    double* __restrict__ out_re, double* __restrict__ out_im,
    int n, int m, double sign_dir)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int q = n >> 2;
    if (idx >= q) return;
    int j = idx & (m - 1);
    int k = idx - j;
    // Host-precomputed twiddles for this stage: three (cos, sin) pairs per j.
    int tw = 3 * j;
    double c1 = tw_re[tw], s1 = tw_im[tw];
    double c2 = tw_re[tw + 1], s2 = tw_im[tw + 1];
    double c3 = tw_re[tw + 2], s3 = tw_im[tw + 2];

    double x0r = in_re[idx],         x0i = in_im[idx];
    double x1r = in_re[idx + q],     x1i = in_im[idx + q];
    double x2r = in_re[idx + 2 * q], x2i = in_im[idx + 2 * q];
    double x3r = in_re[idx + 3 * q], x3i = in_im[idx + 3 * q];

    // Strict zero-FMA complex twiddle products via __dmul_rn + __dadd_rn.
    double t1r = __dadd_rn(__dmul_rn(x1r, c1), -__dmul_rn(x1i, s1));
    double t1i = __dadd_rn(__dmul_rn(x1r, s1),  __dmul_rn(x1i, c1));
    double t2r = __dadd_rn(__dmul_rn(x2r, c2), -__dmul_rn(x2i, s2));
    double t2i = __dadd_rn(__dmul_rn(x2r, s2),  __dmul_rn(x2i, c2));
    double t3r = __dadd_rn(__dmul_rn(x3r, c3), -__dmul_rn(x3i, s3));
    double t3i = __dadd_rn(__dmul_rn(x3r, s3),  __dmul_rn(x3i, c3));

    double a0r = __dadd_rn(x0r, t2r), a0i = __dadd_rn(x0i, t2i);
    double a1r = __dadd_rn(x0r, -t2r), a1i = __dadd_rn(x0i, -t2i);
    double a2r = __dadd_rn(t1r, t3r), a2i = __dadd_rn(t1i, t3i);
    double a3r = __dadd_rn(t1r, -t3r), a3i = __dadd_rn(t1i, -t3i);

    int o = (k << 2) + j;
    out_re[o]         = __dadd_rn(a0r, a2r);
    out_im[o]         = __dadd_rn(a0i, a2i);
    out_re[o + m]     = __dadd_rn(a1r, __dmul_rn(sign_dir, a3i));
    out_im[o + m]     = __dadd_rn(a1i, -__dmul_rn(sign_dir, a3r));
    out_re[o + 2 * m] = __dadd_rn(a0r, -a2r);
    out_im[o + 2 * m] = __dadd_rn(a0i, -a2i);
    out_re[o + 3 * m] = __dadd_rn(a1r, -__dmul_rn(sign_dir, a3i));
    out_im[o + 3 * m] = __dadd_rn(a1i, __dmul_rn(sign_dir, a3r));
}

// Mirrors the production `crates/abras-cuda/kernels/fdtd_3d.cu` stencil operand for
// operand: interior raw-neighbour sum, boundary `p_nb - pc`, and one correctly-rounded
// `__ddiv_rn(num, 1 + g)` per boundary voxel (no host reciprocal table).
extern "C" __global__ void fdtd_3d_srl_step(
    const double* __restrict__ p_prev, const double* __restrict__ p_curr,
    double* __restrict__ p_next,
    int nx, int ny, int nz, double lam2, double half_lam_beta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    int s_x = ny * nz;
    int id = i * s_x + j * nz + k;
    if (i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && k > 0 && k + 1 < nz) {
        double sum_nb = p_curr[id - s_x];
        sum_nb = __dadd_rn(sum_nb, p_curr[id + s_x]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id - nz]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id + nz]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id - 1]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id + 1]);
        double center = __dsub_rn(2.0, __dmul_rn(6.0, lam2));
        double t = __dsub_rn(__dmul_rn(center, p_curr[id]), p_prev[id]);
        p_next[id] = __dadd_rn(t, __dmul_rn(lam2, sum_nb));
        return;
    }
    double pc = p_curr[id];
    double lap = 0.0;
    int kb = 0;
    if (i > 0)      lap = __dadd_rn(lap, __dsub_rn(p_curr[id - s_x], pc)); else kb++;
    if (i + 1 < nx) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + s_x], pc)); else kb++;
    if (j > 0)      lap = __dadd_rn(lap, __dsub_rn(p_curr[id - nz],  pc)); else kb++;
    if (j + 1 < ny) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + nz],  pc)); else kb++;
    if (k > 0)      lap = __dadd_rn(lap, __dsub_rn(p_curr[id - 1],   pc)); else kb++;
    if (k + 1 < nz) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + 1],   pc)); else kb++;
    double g = __dmul_rn(half_lam_beta, (double)kb);
    double two_pc = __dmul_rn(2.0, pc);
    double lam_lap = __dmul_rn(lam2, lap);
    double num = __dsub_rn(__dadd_rn(two_pc, lam_lap), __dmul_rn(__dsub_rn(1.0, g), p_prev[id]));
    p_next[id] = __ddiv_rn(num, __dadd_rn(1.0, g));
}
"#;

/// Functional zero-FMA `sm_120` PTX 8.7 assembly for the core Stockham complex twiddle
/// butterfly and 3D FDTD wave stencil step. Loads parameters (`ld.param`), computes global
/// thread indices, bounds-checks `n_elems`, loads operands via `ld.global.f64`, computes
/// strictly with separate IEEE-754 `mul.rn.f64` / `add.rn.f64` / `sub.rn.f64` (zero `fma.*`
/// or `mad.*` contractions), and stores results via `st.global.f64`.
pub const BLACKWELL_ZERO_FMA_PTX: &str = r#".version 8.7
.target sm_120
.address_size 64

.visible .entry stockham_radix4_f64_step(
    .param .u64 p_in,
    .param .u64 p_tw,
    .param .u64 p_out,
    .param .u32 n_elems
) {
    .reg .pred %p<2>;
    .reg .b32  %r<6>;
    .reg .b64  %rd<10>;
    .reg .f64  %fd<12>;

    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_tw];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1,  [n_elems];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mul.lo.u32 %r5, %r2, %r3;
    add.u32 %r5, %r5, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_STOCKHAM_DONE;

    // Complex interleaved f64 stride = 16 bytes per element
    mul.wide.u32 %rd4, %r5, 16;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.f64 %fd0, [%rd5];
    ld.global.f64 %fd1, [%rd5 + 8];
    ld.global.f64 %fd2, [%rd6];
    ld.global.f64 %fd3, [%rd6 + 8];

    // Strict IEEE-754 zero-FMA complex multiply: (a + ib)*(w_r + i*w_i)
    mul.rn.f64 %fd4, %fd0, %fd2;
    mul.rn.f64 %fd5, %fd1, %fd3;
    sub.rn.f64 %fd6, %fd4, %fd5;
    mul.rn.f64 %fd7, %fd0, %fd3;
    mul.rn.f64 %fd8, %fd1, %fd2;
    add.rn.f64 %fd9, %fd7, %fd8;

    st.global.f64 [%rd7],     %fd6;
    st.global.f64 [%rd7 + 8], %fd9;

L_STOCKHAM_DONE:
    ret;
}

.visible .entry fdtd_3d_srl_step(
    .param .u64 p_prev,
    .param .u64 p_curr,
    .param .u64 p_lap,
    .param .u64 p_next,
    .param .f64 lam2,
    .param .u32 n_elems
) {
    .reg .pred %p<2>;
    .reg .b32  %r<6>;
    .reg .b64  %rd<11>;
    .reg .f64  %fd<10>;

    ld.param.u64 %rd1, [p_prev];
    ld.param.u64 %rd2, [p_curr];
    ld.param.u64 %rd3, [p_lap];
    ld.param.u64 %rd4, [p_next];
    ld.param.f64 %fd3, [lam2];
    ld.param.u32 %r1,  [n_elems];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mul.lo.u32 %r5, %r2, %r3;
    add.u32 %r5, %r5, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_FDTD_DONE;

    mul.wide.u32 %rd5, %r5, 8;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd4, %rd5;

    ld.global.f64 %fd1, [%rd6];
    ld.global.f64 %fd0, [%rd7];
    ld.global.f64 %fd2, [%rd8];

    // Strict IEEE-754 zero-FMA SRL update: p_next = (2.0 * p_curr - p_prev) + lam2 * p_lap
    mul.rn.f64 %fd4, %fd0, 0d4000000000000000;
    sub.rn.f64 %fd5, %fd4, %fd1;
    mul.rn.f64 %fd6, %fd2, %fd3;
    add.rn.f64 %fd7, %fd5, %fd6;

    st.global.f64 [%rd9], %fd7;

L_FDTD_DONE:
    ret;
}
"#;

/// Audit PTX or `cuobjdump --dump-sass` assembly text for forbidden floating-point FMA /
/// MAD contraction mnemonics (`fma.*`, `mad.*`, `DFMA`, `FFMA`, `HFMA2`, `DMAD`, `FMAD`).
///
/// SASS forms whose multiplicand is the zero register (`HFMA2 Rd, -RZ, RZ, ...`) are ptxas
/// constant materialisation, not contractions: `0 * 0 + c` is exactly `c`, so no rounding can
/// be fused. They are counted as instructions but not reported as offenders.
///
/// Returns `Ok(instruction_count)` if no arithmetic FMA instructions exist, or `Err(offenders)`
/// listing every offending line.
pub fn audit_gpu_asm_zero_fma(asm_text: &str) -> std::result::Result<usize, Vec<String>> {
    audit_gpu_asm_zero_fma_policy(asm_text, false)
}

/// Audit with an explicit IEEE-division allowance, mirroring
/// `abras_cuda::audit_sass_zero_fma_policy`: ptxas expands one correctly-rounded
/// `div.rn.f64` into `MUFU.RCP64H` plus DFMA refinement, so that DFMA microcode is one
/// IEEE operation, not a source-level contraction. Every other FMA/MAD form is still an
/// offender.
pub fn audit_gpu_asm_zero_fma_policy(
    asm_text: &str,
    allow_ieee_dfma: bool,
) -> std::result::Result<usize, Vec<String>> {
    let mut offenders = Vec::new();
    let mut instrs = 0usize;
    for (idx, raw) in asm_text.lines().enumerate() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with('.')
            || line.starts_with('{')
            || line.starts_with('}')
            || line.ends_with(':')
        {
            continue;
        }
        instrs += 1;
        // Tokenize instruction line so predicated PTX (`@%p1 fma.rn.f64 ...`) and SASS
        // (`/*0020*/ DFMA R8, R4, R2, R6;`) are both caught cleanly without false positives.
        let toks: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|t| !t.is_empty())
            .collect();
        let fma_at = toks.iter().position(|tok| {
            let up = tok.to_ascii_uppercase();
            up == "DFMA"
                || up == "FFMA"
                || up == "HFMA2"
                || up == "DMAD"
                || up == "FMAD"
                || up.starts_with("DFMA.")
                || up.starts_with("FFMA.")
                || up.starts_with("HFMA2.")
                || up.starts_with("DMAD.")
                || up.starts_with("FMAD.")
                || up.starts_with("FMA.")
                || up.starts_with("MAD.")
        });
        let has_fma = match fma_at {
            None => false,
            Some(mi) => {
                let up = toks[mi].to_ascii_uppercase();
                let sass = up == "DFMA"
                    || up == "FFMA"
                    || up == "HFMA2"
                    || up == "DMAD"
                    || up == "FMAD"
                    || up.starts_with("DFMA.")
                    || up.starts_with("FFMA.")
                    || up.starts_with("HFMA2.")
                    || up.starts_with("DMAD.")
                    || up.starts_with("FMAD.");
                // ptxas materialises small integer constants as `HFMA2 Rd, -RZ, RZ, ...`.
                // A zero multiplicand makes the fused operation exactly an add, so it cannot
                // introduce the rounding difference this audit exists to exclude.
                let is_dfma = up == "DFMA" || up.starts_with("DFMA.");
                let zero_mul = sass
                    && [2usize, 3].iter().any(|&off| {
                        toks.get(mi + off)
                            .map(|t| t.trim_start_matches(['+', '-']).eq_ignore_ascii_case("RZ"))
                            .unwrap_or(false)
                    });
                let ieee_microcode = allow_ieee_dfma && is_dfma;
                !(zero_mul || ieee_microcode)
            }
        };
        if has_fma {
            offenders.push(format!("line {}: {}", idx + 1, line));
        }
    }
    if offenders.is_empty() {
        Ok(instrs)
    } else {
        Err(offenders)
    }
}

/// Split a `cuobjdump --dump-sass` dump into `(function_name, body)` sections.
fn split_sass_functions(sass: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    for line in sass.lines() {
        if let Some(name) = line.trim_start().strip_prefix("Function :") {
            sections.push((name.trim().to_string(), String::new()));
        } else if let Some((_, body)) = sections.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    sections
}

/// Audit a whole-cubin SASS dump function by function. Only `fdtd_3d_srl_step` may contain
/// ptxas' DFMA microcode for its correctly-rounded `__ddiv_rn` boundary solve; every other
/// kernel stays under the strict zero-FMA rule, so a contraction elsewhere is still caught.
fn audit_cuda_sass_zero_fma(sass: &str) -> std::result::Result<usize, Vec<String>> {
    let sections = split_sass_functions(sass);
    if sections.is_empty() {
        return audit_gpu_asm_zero_fma(sass);
    }
    let mut total = 0usize;
    let mut offenders = Vec::new();
    for (name, body) in &sections {
        match audit_gpu_asm_zero_fma_policy(body, name == "fdtd_3d_srl_step") {
            Ok(n) => total += n,
            Err(errs) => offenders.extend(errs.into_iter().map(|e| format!("{name}: {e}"))),
        }
    }
    if offenders.is_empty() {
        Ok(total)
    } else {
        Err(offenders)
    }
}

/// Outcome of attempting real hardware CUDA compilation (`nvcc --fmad=false`) and SASS
/// disassembly auditing (`cuobjdump --dump-sass`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaAuditStatus {
    /// `nvcc` and `cuobjdump` were found, compiled `BLACKWELL_CUDA_KERNELS` to `.cubin`,
    /// dumped real SASS, and found no arithmetic FMA/MAD contraction across
    /// `sass_instructions`, except ptxas' DFMA microcode for the FDTD boundary solve's
    /// correctly-rounded `div.rn.f64`.
    VerifiedSass {
        arch: String,
        sass_instructions: usize,
    },
    /// `nvcc` or `cuobjdump` is not installed on this host; only the embedded CPU-verified
    /// reference PTX (`BLACKWELL_ZERO_FMA_PTX`) was statically audited.
    ToolchainUnavailable { ptx_reference_instructions: usize },
    /// `nvcc` was found, but compilation or SASS zero-FMA audit failed.
    Failed(String),
}

/// Process-wide counter stamped into the per-call `nvcc`/`cuobjdump` temp filenames, so
/// concurrent [`compile_and_audit_cuda_sass`] calls in one process cannot overwrite or
/// unlink each other's files.
static CUDA_TEMP_FILE_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Unique `(.cu, .cubin)` temp paths for one compile/audit call.
///
/// The filename carries both the process id and a process-wide monotonic call `id`;
/// consecutive ids yield distinct paths, and both files in a pair share the same id.
fn temp_paths(pid: u32, id: u64) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir();
    // Test-only: drop the id so consecutive calls collide again and the uniqueness test reds.
    #[cfg(test)]
    let id = if blackwell_temp_id_sabotage() { 0 } else { id };
    (
        dir.join(format!("abras_blackwell_{pid}_{id}.cu")),
        dir.join(format!("abras_blackwell_{pid}_{id}.cubin")),
    )
}

/// Test-only: let [`temp_paths`] ignore the per-call id, restoring the old
/// `abras_blackwell_{pid}.cu` collision so the uniqueness test reds.
/// `ABRAS_SABOTAGE_BLACKWELL_TEMP_ID=1` (explicit `1`/`true`), cached once per process.
#[cfg(test)]
fn blackwell_temp_id_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_BLACKWELL_TEMP_ID")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Create `path` exclusively and write `contents`.
///
/// `create_new(true)` never follows or truncates an existing file, so a symlink planted in
/// the shared temp directory fails with `AlreadyExists` instead of redirecting the write.
/// The caller retries with the next process-wide id.
fn create_new_file(path: &std::path::Path, contents: &[u8]) -> std::io::Result<()> {
    #[cfg(test)]
    if blackwell_create_new_sabotage() {
        // Sabotage: follow an existing path/symlink (the pre-fix `std::fs::write` form),
        // so the exclusive-creation test reds.
        return std::fs::write(path, contents);
    }
    use std::io::Write as _;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(contents)
}

/// Test-only: make [`create_new_file`] follow existing paths/symlinks, restoring the
/// pre-fix `std::fs::write` behavior. `ABRAS_SABOTAGE_BLACKWELL_CREATE_NEW=1` (explicit
/// `1`/`true`), cached once per process.
#[cfg(test)]
fn blackwell_create_new_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_BLACKWELL_CREATE_NEW")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// Attempt real CUDA compilation (`nvcc --fmad=false -cubin`) and `cuobjdump --dump-sass`
/// verification on `BLACKWELL_CUDA_KERNELS`. Honestly reports `ToolchainUnavailable` on
/// CPU-only machines without pretending to run on a GPU. Temp files are uniquely named per
/// call (`abras_blackwell_{pid}_{id}.cu/.cubin`) and created exclusively, retrying on a
/// collision: names stay predictable, so a hostile local user can still exhaust the retry
/// budget into an honest `Failed`, but cannot redirect a write or truncate a chosen file.
pub fn compile_and_audit_cuda_sass(arch: &str) -> CudaAuditStatus {
    let ptx_count = audit_gpu_asm_zero_fma(BLACKWELL_ZERO_FMA_PTX).unwrap_or(0);
    let has_nvcc = std::process::Command::new("nvcc")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let has_cuobjdump = std::process::Command::new("cuobjdump")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !has_nvcc || !has_cuobjdump {
        return CudaAuditStatus::ToolchainUnavailable {
            ptx_reference_instructions: ptx_count,
        };
    }

    // Create both names exclusively (`std::fs::write` would follow a pre-planted symlink
    // in the shared temp directory) and retry with the next id on a collision.
    let pid = std::process::id();
    let mut created = None;
    let mut last_collision = String::new();
    for _ in 0..16 {
        let id = CUDA_TEMP_FILE_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (cu, cubin) = temp_paths(pid, id);
        match create_new_file(&cu, BLACKWELL_CUDA_KERNELS.as_bytes()) {
            Ok(()) => match create_new_file(&cubin, b"") {
                Ok(()) => {
                    created = Some((cu, cubin));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let _ = std::fs::remove_file(&cu);
                    last_collision = format!("temp .cubin: {e}");
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&cu);
                    return CudaAuditStatus::Failed(format!(
                        "failed to create exclusive temp .cubin: {e}"
                    ));
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last_collision = format!("temp .cu: {e}");
            }
            Err(e) => {
                return CudaAuditStatus::Failed(format!(
                    "failed to create exclusive temp .cu: {e}"
                ));
            }
        }
    }
    let Some((cu_path, cubin_path)) = created else {
        return CudaAuditStatus::Failed(format!(
            "exclusive temp paths stayed occupied for 16 ids: {last_collision}"
        ));
    };

    // C++23 where the toolkit supports it; older nvcc falls back rather than failing the audit.
    // `--fmad=false` stops device-side FMA contraction; `-ffp-contract=off` does the same for
    // any host-side code in the translation unit (C++ otherwise defaults to fast contraction).
    let mut compiled = false;
    let mut nvcc_error = String::new();
    for std_flag in ["-std=c++23", "-std=c++20", ""] {
        let mut cmd = std::process::Command::new("nvcc");
        cmd.args([
            "--fmad=false",
            "-Xcompiler",
            "-ffp-contract=off",
            "-O3",
            "-cubin",
        ]);
        if !std_flag.is_empty() {
            cmd.arg(std_flag);
        }
        cmd.arg(format!("-arch={arch}"))
            .arg("-o")
            .arg(&cubin_path)
            .arg(&cu_path);
        match cmd.output() {
            Ok(o) if o.status.success() => {
                compiled = true;
                break;
            }
            Ok(o) => nvcc_error = String::from_utf8_lossy(&o.stderr).to_string(),
            Err(e) => {
                nvcc_error = format!("nvcc spawn error: {e}");
                break;
            }
        }
    }
    let _ = std::fs::remove_file(&cu_path);

    if !compiled {
        let _ = std::fs::remove_file(&cubin_path);
        return CudaAuditStatus::Failed(format!("nvcc failed: {nvcc_error}"));
    }

    let dump = std::process::Command::new("cuobjdump")
        .arg("--dump-sass")
        .arg(&cubin_path)
        .output();
    let _ = std::fs::remove_file(&cubin_path);

    match dump {
        Ok(o) if o.status.success() => {
            let sass = String::from_utf8_lossy(&o.stdout);
            match audit_cuda_sass_zero_fma(&sass) {
                Ok(n) => CudaAuditStatus::VerifiedSass {
                    arch: arch.to_string(),
                    sass_instructions: n,
                },
                Err(hits) => CudaAuditStatus::Failed(format!(
                    "SASS zero-FMA audit caught {} FMA/MAD hit(s): {:?}",
                    hits.len(),
                    hits.first()
                )),
            }
        }
        Ok(o) => CudaAuditStatus::Failed(format!(
            "cuobjdump failed: {}",
            String::from_utf8_lossy(&o.stderr)
        )),
        Err(e) => CudaAuditStatus::Failed(format!("cuobjdump spawn error: {e}")),
    }
}

/// User-selectable or architecture-optimal Tensor Core precision for Ozaki-II CRT FP64 GEMM.
///
/// Tensor Cores accumulate low-precision operands in FP32 (`OMMA`/`QMMA`/`HMMA`) or S32 (`IMMA`);
/// IEEE-754 `f64` exactness is achieved via 20-moduli Chinese Remainder Theorem reconstruction
/// (`log2(∏ m_j) = 124.31 bits`) outside the MMA instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CudaTensorPrecision {
    /// Automatically pick the highest-throughput Tensor Core format for the detected GPU:
    /// single-limb `INT8` (one MMA per modulus) on Blackwell/Hopper/Ada/Ampere/Turing.
    /// `NVFP4 E2M1` is never automatic; it is an explicit `sm_120a` opt-in.
    #[default]
    Auto,
    /// Blackwell (`sm_120a`) NVFP4 E2M1 Base-13 2-limb (`OMMA.SF.16864` with UE4M3=2.0 → FP32 → u128 CRT → FP64).
    Nvfp4E2m1,
    /// Hopper/Ada/Blackwell (`sm_89+`) FP8 E4M3 Base-16 2-limb (`m16n8k32` → FP32 → u128 CRT → FP64).
    Fp8E4m3,
    /// Turing/Ampere+ (`sm_75+`) INT8 single-limb (`IMMA` → S32 → u128 CRT → FP64).
    Int8,
    /// Turing/Ampere+ (`sm_75+`) IEEE FP16 single-limb (`HMMA` → FP32 → u128 CRT → FP64).
    Fp16,
}

impl CudaTensorPrecision {
    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::Nvfp4E2m1,
        Self::Fp8E4m3,
        Self::Int8,
        Self::Fp16,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "nvfp4" | "fp4" | "nvfp4-e2m1" | "e2m1" => Some(Self::Nvfp4E2m1),
            "fp8" | "fp8-e4m3" | "e4m3" => Some(Self::Fp8E4m3),
            "int8" | "s8" => Some(Self::Int8),
            "fp16" | "f16" => Some(Self::Fp16),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Nvfp4E2m1 => "nvfp4",
            Self::Fp8E4m3 => "fp8",
            Self::Int8 => "int8",
            Self::Fp16 => "fp16",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Nvfp4E2m1 => "NVFP4→FP64",
            Self::Fp8E4m3 => "FP8→FP64",
            Self::Int8 => "INT8→FP64",
            Self::Fp16 => "FP16→FP64",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Peak Desktop TOPS Optimal)",
            Self::Nvfp4E2m1 => "NVFP4 E2M1 Base-13 → FP32 OMMA.SF → u128 CRT → FP64",
            Self::Fp8E4m3 => "FP8 E4M3 Base-16 → FP32 QMMA → u128 CRT → FP64",
            Self::Int8 => "INT8 S8 (1-limb IMMA) → S32 → u128 CRT → FP64",
            Self::Fp16 => "FP16 → FP32 HMMA → u128 CRT → FP64",
        }
    }

    /// Resolve `Auto` or downgrade an unsupported format for a given compute capability `(major, minor)`.
    ///
    /// This is the device-only preview used by the GUI/CLI status readout. It assumes the
    /// runtime compiled an architecture-specific target for this device (what
    /// `AbrasCudaRuntime::init` does by default: `sm_arch()` maps CC 12.0 to `sm_120a`).
    /// The live dispatch decision is made by `abras_cuda`'s
    /// `CudaTensorPrecision::resolve_for_arch`, which additionally checks the *compiled*
    /// target because `ABRAS_CUDA_ARCH` can request an older baseline (e.g. `sm_75` on an
    /// sm_89 card compiles the FP8/FP16 bodies out). NVFP4 therefore needs both the CC 12.0
    /// device *and* an `sm_120a` compile target; this function cannot see the latter.
    ///
    /// For Ozaki-II (`m_j <= 113`, residues in `[-56, +56]`):
    /// - Single-limb INT8 fits in 1 byte (`1 MMA/mod`, exact S32 accumulation) and delivers the highest
    ///   effective Ozaki-II FP64 throughput on every supported desktop generation: Blackwell
    ///   (41.9 TF), Ada (33.0 TF), Ampere (14.2 TF), and Turing (10.8 TF, the `sm_75` floor).
    /// - `Auto` therefore always resolves to `Int8`. NVFP4 is an explicit opt-in available only
    ///   on `sm_120a`; B200/B300 (`sm_100a`/`sm_103a`) would need a `tcgen05` FP4 kernel that this
    ///   crate does not implement, so an explicit NVFP4 request there downgrades to FP8.
    pub fn resolve_for_cc(self, major: i32, minor: i32) -> Self {
        let cc = major * 10 + minor;
        let has_fp4 = cc == 120;
        let has_fp8 = cc >= 89;
        let has_fp16_tc = cc >= 75;
        match self {
            Self::Auto => Self::Int8,
            Self::Nvfp4E2m1 => {
                if has_fp4 {
                    Self::Nvfp4E2m1
                } else if has_fp8 {
                    Self::Fp8E4m3
                } else {
                    Self::Int8
                }
            }
            Self::Fp8E4m3 => {
                if has_fp8 {
                    Self::Fp8E4m3
                } else {
                    Self::Int8
                }
            }
            Self::Int8 => Self::Int8,
            Self::Fp16 => {
                if has_fp16_tc {
                    Self::Fp16
                } else {
                    Self::Int8
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn to_cuda(self) -> abras_cuda::CudaTensorPrecision {
        match self {
            Self::Auto => abras_cuda::CudaTensorPrecision::Auto,
            Self::Nvfp4E2m1 => abras_cuda::CudaTensorPrecision::Nvfp4E2m1,
            Self::Fp8E4m3 => abras_cuda::CudaTensorPrecision::Fp8E4m3,
            Self::Int8 => abras_cuda::CudaTensorPrecision::Int8,
            Self::Fp16 => abras_cuda::CudaTensorPrecision::Fp16,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn from_cuda(p: abras_cuda::CudaTensorPrecision) -> Self {
        match p {
            abras_cuda::CudaTensorPrecision::Auto => Self::Auto,
            abras_cuda::CudaTensorPrecision::Nvfp4E2m1 => Self::Nvfp4E2m1,
            abras_cuda::CudaTensorPrecision::Fp8E4m3 => Self::Fp8E4m3,
            abras_cuda::CudaTensorPrecision::Int8 => Self::Int8,
            abras_cuda::CudaTensorPrecision::Fp16 => Self::Fp16,
        }
    }
}

/// Per-architecture NVIDIA GPU Tensor Core (`IMMA`/`HMMA`) & zero-FMA FP64 capability entry
/// (Turing `sm_75` and up; for GUI/CLI status).
#[derive(Debug, Clone, Copy)]
pub struct CudaArchCapability {
    pub arch_name: &'static str,
    pub sm_target: &'static str,
    pub cc_range: &'static str,
    pub supports_nvfp4: bool,
    pub supports_fp8: bool,
    pub supports_int8: bool,
    pub supports_fp16: bool,
    pub default_precision: CudaTensorPrecision,
    pub mma_summary: &'static str,
    pub non_gemm_summary: &'static str,
}

/// Capability matrix across the 6 supported NVIDIA GPU generations (Turing `sm_75` and up).
pub const ALL_CUDA_ARCH_CAPABILITIES: [CudaArchCapability; 6] = [
    CudaArchCapability {
        arch_name: "Blackwell (RTX 5090 / 5080)",
        sm_target: "sm_120a",
        cc_range: "CC 12.0+",
        supports_nvfp4: true,
        supports_fp8: true,
        supports_int8: true,
        supports_fp16: true,
        default_precision: CudaTensorPrecision::Int8,
        mma_summary: "IMMA.16832 S8→S32 (838 eff TOPS, ~41.9 TF FP64); opt OMMA.SF NVFP4 (419 eff)",
        non_gemm_summary: "FDTD/BEM/RayTrace/Stockham: Zero-FMA FP64; NTT: Exact u64",
    },
    CudaArchCapability {
        arch_name: "Blackwell datacenter (B200 / B300)",
        sm_target: "sm_100 / sm_103",
        cc_range: "CC 10.0–10.3",
        supports_nvfp4: false,
        supports_fp8: true,
        supports_int8: true,
        supports_fp16: true,
        default_precision: CudaTensorPrecision::Int8,
        mma_summary: "IMMA.16832 S8→S32 (exact 1-limb); opt FP8 QMMA / FP16 HMMA (FP4 needs tcgen05, not implemented)",
        non_gemm_summary: "FDTD/BEM/RayTrace/Stockham: Zero-FMA FP64; NTT: Exact u64",
    },
    CudaArchCapability {
        arch_name: "Hopper (H100 / H200)",
        sm_target: "sm_90",
        cc_range: "CC 9.0",
        supports_nvfp4: false,
        supports_fp8: true,
        supports_int8: true,
        supports_fp16: true,
        default_precision: CudaTensorPrecision::Int8,
        mma_summary: "IMMA.16832 S8→S32 (1-limb exact); opt FP8 QMMA / FP16 HMMA (no HW FP4)",
        non_gemm_summary: "FDTD/BEM/RayTrace/Stockham: Zero-FMA FP64; NTT: Exact u64",
    },
    CudaArchCapability {
        arch_name: "Ada Lovelace (RTX 4090 / 4080)",
        sm_target: "sm_89",
        cc_range: "CC 8.9",
        supports_nvfp4: false,
        supports_fp8: true,
        supports_int8: true,
        supports_fp16: true,
        default_precision: CudaTensorPrecision::Int8,
        mma_summary: "IMMA.16832 S8→S32 (661 eff TOPS, ~33.0 TF FP64, 8x > FP8-FP32 QMMA)",
        non_gemm_summary: "FDTD/BEM/RayTrace/Stockham: Zero-FMA FP64; NTT: Exact u64",
    },
    CudaArchCapability {
        arch_name: "Ampere (RTX 3090 / A100)",
        sm_target: "sm_80",
        cc_range: "CC 8.0–8.7",
        supports_nvfp4: false,
        supports_fp8: false,
        supports_int8: true,
        supports_fp16: true,
        default_precision: CudaTensorPrecision::Int8,
        mma_summary: "IMMA.16832 S8→S32 (284 eff TOPS, ~14.2 TF FP64, 4x > FP16 HMMA)",
        non_gemm_summary: "FDTD/BEM/RayTrace/Stockham: Zero-FMA FP64; NTT: Exact u64",
    },
    CudaArchCapability {
        arch_name: "Turing (RTX 2080 Ti / T4)",
        sm_target: "sm_75",
        cc_range: "CC 7.5",
        supports_nvfp4: false,
        supports_fp8: false,
        supports_int8: true,
        supports_fp16: true,
        default_precision: CudaTensorPrecision::Int8,
        mma_summary: "IMMA.8816 S8→S32 (215 eff TOPS, ~10.8 TF FP64, 4x > FP16 HMMA)",
        non_gemm_summary: "FDTD/BEM/RayTrace/Stockham: Zero-FMA FP64; NTT: Exact u64",
    },
];

/// Map a CUDA compute capability `(major, minor)` to its architecture capability profile.
///
/// CUDA support is Turing (`sm_75`) and up. A pre-Turing device is below the
/// supported floor and reports the Turing profile, never a capability entry of
/// its own.
pub fn arch_capability_for_cc(major: i32, minor: i32) -> CudaArchCapability {
    let cc = major * 10 + minor;
    if cc >= 120 {
        ALL_CUDA_ARCH_CAPABILITIES[0]
    } else if cc >= 100 {
        ALL_CUDA_ARCH_CAPABILITIES[1]
    } else if cc >= 90 {
        ALL_CUDA_ARCH_CAPABILITIES[2]
    } else if cc >= 89 {
        ALL_CUDA_ARCH_CAPABILITIES[3]
    } else if cc >= 80 {
        ALL_CUDA_ARCH_CAPABILITIES[4]
    } else {
        ALL_CUDA_ARCH_CAPABILITIES[5]
    }
}

/// Structured live NVIDIA CUDA device details for GUI and CLI inspection.
#[derive(Debug, Clone)]
pub struct CudaDeviceDetail {
    pub index: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub sm_arch: String,
    pub capability: CudaArchCapability,
}

/// Returns true if `abras-core` was compiled with `--features cuda`.
pub fn cuda_compiled_in() -> bool {
    cfg!(feature = "cuda")
}

/// Probe live NVIDIA CUDA device details when built with `--features cuda`.
/// Returns `None` on CPU-only builds or machines without an active NVIDIA driver/GPU.
pub fn cuda_hardware_detail() -> Option<CudaDeviceDetail> {
    #[cfg(feature = "cuda")]
    {
        abras_cuda::cuda_device_info().map(|info| {
            let cap = arch_capability_for_cc(info.compute_capability.0, info.compute_capability.1);
            CudaDeviceDetail {
                index: info.index,
                name: info.name.clone(),
                compute_capability: info.compute_capability,
                sm_arch: info.sm_arch(),
                capability: cap,
            }
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// Probe for a live NVIDIA CUDA device when built with `--features cuda`.
/// Returns `None` on CPU-only builds or machines without an active NVIDIA driver/GPU.
pub fn cuda_hardware_summary() -> Option<String> {
    cuda_hardware_detail().map(|d| {
        format!(
            "{} ({}, {}, dev #{}, default: {})",
            d.name,
            d.sm_arch,
            d.capability.arch_name,
            d.index,
            d.capability.default_precision.short_tag()
        )
    })
}

/// Initialize the real zero-FMA CUDA Driver runtime (`abras-cuda`) on device 0.
///
/// The result (success or the init error) is cached process-wide, so calling this from the
/// CLI to report an unavailable runtime and later from the DSP stages returns the same
/// instance rather than compiling the kernel set twice.
#[cfg(feature = "cuda")]
pub fn try_init_cuda_runtime()
-> std::result::Result<std::sync::Arc<abras_cuda::AbrasCudaRuntime>, String> {
    use std::sync::{Arc, OnceLock};
    static RUNTIME: OnceLock<std::result::Result<Arc<abras_cuda::AbrasCudaRuntime>, String>> =
        OnceLock::new();
    RUNTIME
        .get_or_init(|| abras_cuda::AbrasCudaRuntime::init().map(Arc::new))
        .clone()
}

/// Process-wide cached CUDA runtime (`OnceLock`) so `nvcc --fmad=false` PTX compilation and
/// CUDA module loading happen at most once per process across FDTD, BEM, RayTrace, Ozaki-II,
/// Stockham FFT, and Goldilocks NTT.
#[cfg(feature = "cuda")]
pub fn shared_cuda_runtime() -> Option<std::sync::Arc<abras_cuda::AbrasCudaRuntime>> {
    match try_init_cuda_runtime() {
        Ok(rt) => Some(rt),
        Err(e) => {
            // The result is cached, so every later stage sees `None`; record the
            // reason once instead of letting each one fail silently.
            crate::cuda_report::record_init_failure(&e);
            None
        }
    }
}

// ============================================================================
// 2c. Optimal-Q Ozaki-II scheme construction
//     (Mazumder, Calotoiu & Hoefler, "FP64 Is All You Want, INT8 Is All You
//      Need, FP4/6/8 Is All You Have", arXiv:2609.37693)
//
// A scheme is an alphabet S of exact integer tensor-core values plus a set of
// pairwise-coprime channels.  Channel m represents a scaled integer A' by
// limbs c_i in S at base b, issues rank(f) GEMMs of the limb planes, and
// recombines them with integer weights lambda_k = w w^T (mod m) [eq. (4)].
// Exactness follows from the CRT window (6), the accumulator bound (8) and the
// reduce-then-combine epilogue bound (11a); K_max is the least of the caps in
// (12).  The least total GEMM count Q is program (13)/(14), solved here by the
// paper's five-step tau-split search with tau = 15.
// ============================================================================

/// Smallest prime above the paper's split cutoff `tau = 15`; primes up to this
/// value form the set `P` the dynamic program tracks.
const OZAKI_TAU: i32 = 15;
const OZAKI_SMALL_PRIMES: [i32; 6] = [2, 3, 5, 7, 11, 13];

/// Exact integer alphabet of a low-precision Tensor Core unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OzakiAlphabet {
    /// FP4 E2M1: `{0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}` (15 values).
    Fp4E2m1,
    /// FP8 E4M3 integers: every exact integer in `[-32, +32]` (49 values).
    Fp8E4m3,
    /// INT8: `[-128, +127]` (256 values).
    Int8,
}

impl OzakiAlphabet {
    /// Every exact integer value the unit stores, in a fixed canonical order.
    pub fn values(self) -> Vec<i32> {
        match self {
            Self::Fp4E2m1 => vec![0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12],
            Self::Fp8E4m3 => {
                // E4M3: value = (1 + m/8) * 2^(e-7), e in 0..16, m in 0..8.
                let mut pos = vec![0i32];
                for m in 0..8 {
                    for e in 0..16 {
                        let v = (1.0 + m as f64 / 8.0) * 2f64.powi(e - 7);
                        if v <= 32.0 && (v - v.round()).abs() == 0.0 {
                            let n = v.round() as i32;
                            if !pos.contains(&n) {
                                pos.push(n);
                            }
                        }
                    }
                }
                let mut all: Vec<i32> = pos.iter().flat_map(|&n| [n, -n]).collect();
                all.sort_unstable();
                all.dedup();
                all
            }
            Self::Int8 => (-128..=127).collect(),
        }
    }

    /// Accumulator exactness bound `Lambda`: 2^24 in the FP32 accumulators of
    /// the FP4/FP8 Tensor Cores, `2^31 - 1` in the INT32 accumulator of INT8.
    pub fn accumulate_bound(self) -> i64 {
        match self {
            Self::Int8 => (1i64 << 31) - 1,
            _ => 1i64 << 24,
        }
    }

    /// Largest modulus a two-limb channel can cover: `|S|^2` (one class per
    /// limb pair at most).  INT8's search is one-limb only, so its bound is
    /// `|S|`.
    pub fn max_modulus(self) -> i32 {
        let n = self.values().len() as i32;
        match self {
            Self::Int8 => n,
            _ => n * n,
        }
    }

    /// Largest base the search tries.  The paper searches every base; these
    /// are the ranges that reproduce its Table I schedules (E2M1's searched
    /// bases in Figure 3 are 4..14, E4M3's up to 128).
    pub fn max_base(self) -> i32 {
        match self {
            Self::Fp4E2m1 => 64,
            Self::Fp8E4m3 => 128,
            Self::Int8 => 1,
        }
    }

    /// Candidate limb-radius bounds (`rho_0`, `rho_1`).  Every radius is an
    /// exact alphabet magnitude; the paper searches every choice, these sets
    /// are the choices its Table I pool resolves to.
    pub fn radius_candidates(self) -> Vec<i32> {
        match self {
            Self::Fp4E2m1 => vec![1, 2, 3, 4, 6, 8, 12],
            Self::Fp8E4m3 => vec![4, 8, 16, 24, 32],
            Self::Int8 => vec![127],
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fp4E2m1 => "FP4 E2M1",
            Self::Fp8E4m3 => "FP8 E4M3",
            Self::Int8 => "INT8",
        }
    }
}

/// Limb form of a channel at two limbs.  `radius0`/`radius1` bound the limb
/// digits; the channel's actual radius is the largest plane value kept by the
/// encoder (which may include the Toom sum plane).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OzakiForm {
    /// One limb: every class is a single alphabet value; rank 1.
    OneLimb { radius: i32 },
    /// Schoolbook: all four limb products; rank `4 - [m | b^2]` by eq. (5).
    Schoolbook {
        base: i32,
        radius0: i32,
        radius1: i32,
    },
    /// Toom-2 (Karatsuba): `T0 = A0B0`, `T1 = (A0+A1)(B0+B1)`, `T2 = A1B1`
    /// with weights `(1-b, b, b^2-b)`; rank 2 or 3.
    Toom {
        base: i32,
        radius0: i32,
        radius1: i32,
    },
}

/// One GEMM of a form: `(A plane, B plane, weight mod m)`.  Plane 0 is limb 0,
/// plane 1 is limb 1, plane 2 is the Toom sum plane `A0 + A1`.
pub type OzakiProduct = (usize, usize, i32);

impl OzakiForm {
    pub fn base(self) -> i32 {
        match self {
            Self::OneLimb { .. } => 0,
            Self::Schoolbook { base, .. } | Self::Toom { base, .. } => base,
        }
    }

    /// The form's GEMMs under reduce-then-combine, eq. (4).  Zero-weight
    /// products vanish modulo `m` and are not issued, which is exactly the
    /// struck case of eq. (5) and the rank-two Toom case.
    pub fn products(self, m: i32) -> Vec<OzakiProduct> {
        let mm = m as i64;
        match self {
            Self::OneLimb { .. } => vec![(0, 0, 1)],
            Self::Schoolbook { base, .. } => {
                let b = base as i64 % mm;
                let mut out = vec![(0usize, 0usize, 1i32), (0, 1, b as i32), (1, 0, b as i32)];
                let w11 = ((b * b) % mm) as i32;
                if w11 != 0 {
                    out.push((1, 1, w11));
                }
                out
            }
            Self::Toom { base, .. } => {
                let b = base as i64 % mm;
                let w0 = (1 - b).rem_euclid(mm) as i32;
                let w1 = b as i32;
                let w2 = ((b * b - b).rem_euclid(mm)) as i32;
                let mut out = Vec::with_capacity(3);
                if w0 != 0 {
                    out.push((0usize, 0usize, w0));
                }
                if w1 != 0 {
                    out.push((2, 2, w1));
                }
                if w2 != 0 {
                    out.push((1, 1, w2));
                }
                out
            }
        }
    }

    /// Rank of the form for modulus `m` (number of GEMMs actually issued).
    pub fn rank(self, m: i32) -> usize {
        self.products(m).len()
    }
}

/// A channel with its per-class encoder: `digits[r]` is the limb tuple for the
/// canonical residue `r in [0, m)`.  `digits[r][1] == 0` for a one-limb form.
#[derive(Debug, Clone)]
pub struct OzakiOptimalChannel {
    pub modulus: i32,
    pub form: OzakiForm,
    /// `r_m`: largest plane-value magnitude over the tuples kept for the
    /// channel's `m` classes (the paper's channel radius).
    pub radius: i32,
    pub digits: Vec<[i32; 2]>,
}

impl OzakiOptimalChannel {
    pub fn rank(&self) -> usize {
        self.form.rank(self.modulus)
    }

    pub fn products(&self) -> Vec<OzakiProduct> {
        self.form.products(self.modulus)
    }

    /// Reduce-then-combine epilogue bound (11a): `(m-1) * sum(eta_j mod m)`.
    pub fn epilogue_bound(&self) -> i128 {
        let s: i128 = self
            .products()
            .iter()
            .map(|&(_, _, w)| (w.rem_euclid(self.modulus)) as i128)
            .sum();
        (self.modulus as i128 - 1) * s
    }

    pub fn weight_sum(&self) -> i128 {
        self.products()
            .iter()
            .map(|&(_, _, w)| (w.rem_euclid(self.modulus)) as i128)
            .sum()
    }
}

/// A complete optimal-Q scheme: channels, GEMM count `Q`, the CRT modulus
/// `P_M`, and the largest inner dimension at which the paper's exactness
/// conditions (6), (8) and (11a) all hold.
#[derive(Debug, Clone)]
pub struct OzakiOptimalSchedule {
    pub alphabet: OzakiAlphabet,
    pub channels: Vec<OzakiOptimalChannel>,
    pub q: usize,
    pub k_max: u64,
    pub m_big: u128,
}

impl OzakiOptimalSchedule {
    pub fn moduli(&self) -> Vec<i32> {
        self.channels.iter().map(|c| c.modulus).collect()
    }

    pub fn log2_m_big(&self) -> f64 {
        (self.m_big as f64).log2()
    }

    /// Convert this CPU schedule into the device plan for the runtime-schedule
    /// FP8/FP4 pipeline: per-class limb LUTs, the plane layout, one
    /// `(plane_a, plane_b, weight)` descriptor per GEMM, and CRT tables.
    ///
    /// The device consumes exactly the digits the CPU executor uses, so the
    /// modular residues (and therefore the reconstructed integers) are identical.
    #[cfg(feature = "cuda")]
    pub fn mp_plan(&self) -> Option<abras_cuda::Ozaki2OptimalMpSchedule> {
        let planes: Vec<(i32, i32)> = self
            .channels
            .iter()
            .enumerate()
            .flat_map(|(ci, ch)| {
                let n = match ch.form {
                    OzakiForm::OneLimb { .. } => 1,
                    OzakiForm::Schoolbook { .. } => 2,
                    OzakiForm::Toom { .. } => 3,
                };
                (0..n).map(move |p| (ci as i32, p))
            })
            .collect();
        let luts: Vec<(Vec<i8>, Vec<i8>)> = self
            .channels
            .iter()
            .map(|ch| {
                (
                    ch.digits.iter().map(|d| d[0] as i8).collect(),
                    ch.digits.iter().map(|d| d[1] as i8).collect(),
                )
            })
            .collect();
        let products: Vec<(i32, i32, i32, i32)> = self
            .channels
            .iter()
            .enumerate()
            .flat_map(|(ci, ch)| {
                ch.products()
                    .into_iter()
                    .map(move |(pa, pb, w)| (ci as i32, pa as i32, pb as i32, w))
            })
            .collect();
        abras_cuda::Ozaki2OptimalMpSchedule::new(self.moduli(), planes, luts, products).ok()
    }
}

fn ozaki_prime_factors(mut n: i32) -> Vec<i32> {
    let mut out = Vec::new();
    let mut d = 2i32;
    while d * d <= n {
        if n % d == 0 {
            out.push(d);
            while n % d == 0 {
                n /= d;
            }
        }
        d += 1;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

fn ozaki_small_mask(factors: &[i32]) -> u16 {
    let mut mask = 0u16;
    for (bit, &p) in OZAKI_SMALL_PRIMES.iter().enumerate() {
        if factors.contains(&p) {
            mask |= 1 << bit;
        }
    }
    mask
}

/// Bitset feasibility test for a form: does every class modulo `m` contain a
/// limb tuple whose plane values all lie in the alphabet (and, for Toom,
/// within the alphabet for the sum plane too)?  This is the paper's
/// admissibility condition at the form's radii; the exact channel radius is
/// computed by the encoder.
fn ozaki_form_covers(
    m: i32,
    form: OzakiForm,
    vals: &[i32],
    value_set: &std::collections::HashSet<i32>,
    rmax: i32,
) -> bool {
    let nwords = (m as usize).div_ceil(64);
    let mut cov = vec![0u64; nwords];
    let m64 = m as i64;
    // Two-limb arms: the shifted limb is in [0, m); the limb itself is in
    // [-rbound, rbound], and one conditional suffices whenever m > rbound.
    // For the small moduli where m <= rbound the fallback completes the
    // reduction.
    let set_fast = |r: i32, cov: &mut [u64]| {
        let mut r = if r < 0 {
            r + m
        } else if r >= m {
            r - m
        } else {
            r
        };
        if r < 0 || r >= m {
            r = r.rem_euclid(m);
        }
        let r = r as usize;
        cov[r >> 6] |= 1u64 << (r & 63);
    };
    let s = |radius: i32| -> Vec<i32> {
        vals.iter()
            .copied()
            .filter(|v| v.abs() <= radius && v.abs() <= rmax)
            .collect()
    };
    match form {
        OzakiForm::OneLimb { radius } => {
            for c0 in s(radius) {
                let r = c0.rem_euclid(m) as usize;
                cov[r >> 6] |= 1u64 << (r & 63);
            }
        }
        OzakiForm::Schoolbook {
            base,
            radius0,
            radius1,
        } => {
            let b = base as i64;
            let s0 = s(radius0);
            for c1 in s(radius1) {
                let bc = (b * c1 as i64).rem_euclid(m64) as i32;
                for &c0 in &s0 {
                    set_fast(c0 + bc, &mut cov);
                }
            }
        }
        OzakiForm::Toom {
            base,
            radius0,
            radius1,
        } => {
            let b = base as i64;
            let s0 = s(radius0);
            let s1 = s(radius1);
            for &c0 in &s0 {
                for &c1 in &s1 {
                    let sum = c0 + c1;
                    if !value_set.contains(&sum) || sum.abs() > rmax {
                        continue;
                    }
                    let r = (c0 as i64 + b * c1 as i64).rem_euclid(m64) as i32;
                    set_fast(r, &mut cov);
                }
            }
        }
    }
    let full_words = m as usize / 64;
    for (i, &w) in cov.iter().enumerate() {
        let need = if i < full_words {
            u64::MAX
        } else {
            let rem = m as usize - full_words * 64;
            if rem == 0 { 0 } else { (1u64 << rem) - 1 }
        };
        if w & need != need {
            return false;
        }
    }
    true
}

/// Build the paper's per-class encoder.  For each class the tuple minimizing
/// the largest plane value is kept (limb radii bound the search; the Toom sum
/// must itself be an exact alphabet value), and the channel radius is the
/// largest plane value over the kept tuples.  Returns `None` if any class is
/// unreachable.
pub fn ozaki_encode_channel(
    m: i32,
    form: OzakiForm,
    alphabet: OzakiAlphabet,
) -> Option<OzakiOptimalChannel> {
    let vals = alphabet.values();
    let value_set: std::collections::HashSet<i32> = vals.iter().copied().collect();
    let (r0, r1) = match form {
        OzakiForm::OneLimb { radius } => (radius, 0),
        OzakiForm::Schoolbook {
            radius0, radius1, ..
        }
        | OzakiForm::Toom {
            radius0, radius1, ..
        } => (radius0, radius1),
    };
    let s0: Vec<i32> = vals.iter().copied().filter(|v| v.abs() <= r0).collect();
    let s1: Vec<i32> = vals.iter().copied().filter(|v| v.abs() <= r1).collect();
    if s0.is_empty() || (form.rank(m) > 1 && s1.is_empty()) {
        return None;
    }
    let base = form.base() as i64;
    let toom = matches!(form, OzakiForm::Toom { .. });
    // One pass over the limb pairs: each pair represents exactly one class,
    // and the encoder keeps that class's tuple of least largest plane value
    // (ties by |c0|, then c0, then c1).  This is the paper's per-class
    // minimum and runs in O(|S0| |S1| + m), not O(m |S0| |S1|).
    let mut best: Vec<Option<(i32, i32, i32, i32)>> = vec![None; m as usize];
    for &c1 in &s1 {
        for &c0 in &s0 {
            let mut maxp = c0.abs().max(c1.abs());
            if toom {
                let sum = c0 + c1;
                if !value_set.contains(&sum) {
                    continue;
                }
                maxp = maxp.max(sum.abs());
            }
            let r = (c0 as i64 + base * c1 as i64).rem_euclid(m as i64) as usize;
            let key = (maxp, c0.abs(), c0, c1);
            if best[r].is_none_or(|b| key < b) {
                best[r] = Some(key);
            }
        }
    }
    let mut digits = Vec::with_capacity(m as usize);
    let mut channel_radius = 0i32;
    for slot in best {
        let (maxp, _, c0, c1) = slot?;
        digits.push([c0, c1]);
        channel_radius = channel_radius.max(maxp);
    }
    Some(OzakiOptimalChannel {
        modulus: m,
        form,
        radius: channel_radius,
        digits,
    })
}

/// Floor of the square root of a non-negative `i64`.
fn ozaki_isqrt(n: i64) -> i64 {
    if n < 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt() as i64;
    while x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    x
}

/// Build the candidate pool at inner dimension `k`: for every modulus, the
/// form of least rank whose encoder is exact at `k` (the paper's `C_m` with
/// `F_m(K)` filtering by eq. (8)), ties broken by the smaller channel radius.
pub fn ozaki_build_pool(alphabet: OzakiAlphabet, k: usize) -> Vec<OzakiOptimalChannel> {
    use std::collections::HashSet;
    let lam = alphabet.accumulate_bound();
    let kk = k as i64;
    let rmax = ozaki_isqrt(lam / kk) as i32;
    if rmax < 1 {
        return Vec::new();
    }
    let vals = alphabet.values();
    let value_set: HashSet<i32> = vals.iter().copied().collect();
    let max_value = vals.iter().map(|v| v.abs()).max().unwrap_or(0);
    let m_max = alphabet.max_modulus();
    let bmax = alphabet.max_base();
    // The widest admissible limb bound is (rmax, rmax): a plane value above
    // rmax violates eq. (8), and widening the bound only enlarges the tuple
    // set the encoder minimizes over, so it yields the smallest channel
    // radius.  Enumerating narrower radius pairs cannot change the rank and
    // can only raise r_m, so one pair dominates the paper's radius search.
    let rbound = rmax.min(max_value);
    let capacity = s_capacity(&vals, rbound);
    let mut pool = Vec::new();
    for m in 2..=m_max {
        let mut best: Option<OzakiOptimalChannel> = None;
        // One-limb form first: rank 1 dominates every two-limb form.
        let one = OzakiForm::OneLimb { radius: rbound };
        if ozaki_form_covers(m, one, &vals, &value_set, rbound)
            && let Some(ch) = ozaki_encode_channel(m, one, alphabet)
            && kk * (ch.radius as i64).pow(2) <= lam
        {
            best = Some(ch);
        }
        if best.is_none() && bmax >= 2 && capacity * capacity >= m as usize {
            let mut best_rank = usize::MAX;
            let mut best_radius = i32::MAX;
            let mut best_map: Option<OzakiOptimalChannel> = None;
            let b_hi = bmax.min(m - 1);
            for b in 2..=b_hi {
                // Schoolbook coverage is a prerequisite of Toom coverage
                // (Toom tuples are schoolbook tuples with a sum-plane
                // constraint), so test the cheap form first.
                let school = OzakiForm::Schoolbook {
                    base: b,
                    radius0: rbound,
                    radius1: rbound,
                };
                if !ozaki_form_covers(m, school, &vals, &value_set, rbound) {
                    continue;
                }
                let toom = OzakiForm::Toom {
                    base: b,
                    radius0: rbound,
                    radius1: rbound,
                };
                let mut forms = Vec::new();
                if toom.rank(m) < school.rank(m)
                    && ozaki_form_covers(m, toom, &vals, &value_set, rbound)
                {
                    forms.push(toom);
                }
                forms.push(school);
                for form in forms {
                    let rank = form.rank(m);
                    if rank > best_rank {
                        continue;
                    }
                    let Some(ch) = ozaki_encode_channel(m, form, alphabet) else {
                        continue;
                    };
                    if kk * (ch.radius as i64).pow(2) > lam {
                        continue;
                    }
                    let better = rank < best_rank || (rank == best_rank && ch.radius < best_radius);
                    if better {
                        best_rank = rank;
                        best_radius = ch.radius;
                        best_map = Some(ch);
                    }
                }
            }
            best = best_map;
        }
        if let Some(ch) = best {
            pool.push(ch);
        }
    }
    pool
}

fn s_capacity(vals: &[i32], radius: i32) -> usize {
    vals.iter().filter(|v| v.abs() <= radius).count()
}

struct OzakiDpResult {
    q: usize,
    product: u128,
    channels: Vec<usize>,
}

/// Largest CRT modulus the u128 Stage-4 reconstruction supports
/// (`acc + term < 2 M < 2^128`).
const OZAKI_M_BIG_CAP: u128 = 1u128 << 127;

/// The paper's five-step search over a pool, restricted to moduli `<= m_limit`
/// (used for the max-K_max sweep).  `target` is `2 K B_A B_B` (eq. (6)).
fn ozaki_solve_dp(
    pool: &[OzakiOptimalChannel],
    target: u128,
    m_limit: i32,
) -> Option<OzakiDpResult> {
    use std::collections::BTreeMap;
    let mut h_buckets: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    let mut l_items: Vec<usize> = Vec::new();
    for (idx, ch) in pool.iter().enumerate() {
        if ch.modulus > m_limit {
            continue;
        }
        let factors = ozaki_prime_factors(ch.modulus);
        let big: Vec<i32> = factors.iter().copied().filter(|&p| p > OZAKI_TAU).collect();
        if big.len() > 1 {
            // Step 1 of the search requires at most one prime above tau.
            continue;
        }
        match big.first() {
            Some(&p) => h_buckets.entry(p).or_default().push(idx),
            None => l_items.push(idx),
        }
    }

    type State = (usize, u16); // (Q, mask of primes <= tau)
    let mut hdp: BTreeMap<State, (u128, Vec<usize>)> = BTreeMap::new();
    hdp.insert((0, 0), (1, Vec::new()));
    for items in h_buckets.values() {
        let mut nd = hdp.clone();
        for (&(q, mask), (prod, sel)) in hdp.iter() {
            for &idx in items {
                let ch = &pool[idx];
                let imask = ozaki_small_mask(&ozaki_prime_factors(ch.modulus));
                if mask & imask != 0 {
                    continue;
                }
                let nq = q + ch.rank();
                let nm = mask | imask;
                let Some(nprod) = prod.checked_mul(ch.modulus as u128) else {
                    continue;
                };
                if nprod > OZAKI_M_BIG_CAP {
                    continue;
                }
                let entry = nd.entry((nq, nm)).or_insert((0, Vec::new()));
                if nprod > entry.0 {
                    let mut nsel = sel.clone();
                    nsel.push(idx);
                    *entry = (nprod, nsel);
                }
            }
        }
        hdp = nd;
    }

    let mut ldp: BTreeMap<State, (u128, Vec<usize>)> = BTreeMap::new();
    ldp.insert((0, 0), (1, Vec::new()));
    for &idx in &l_items {
        let ch = &pool[idx];
        let imask = ozaki_small_mask(&ozaki_prime_factors(ch.modulus));
        let mut nd = ldp.clone();
        for (&(q, mask), (prod, sel)) in ldp.iter() {
            if mask & imask != 0 {
                continue;
            }
            let nq = q + ch.rank();
            let nm = mask | imask;
            let Some(nprod) = prod.checked_mul(ch.modulus as u128) else {
                continue;
            };
            if nprod > OZAKI_M_BIG_CAP {
                continue;
            }
            let entry = nd.entry((nq, nm)).or_insert((0, Vec::new()));
            if nprod > entry.0 {
                let mut nsel = sel.clone();
                nsel.push(idx);
                *entry = (nprod, nsel);
            }
        }
        ldp = nd;
    }

    let mut best: Option<(usize, u128, Vec<usize>)> = None;
    for (&(qh, mh), (ph, sh)) in hdp.iter() {
        for (&(ql, ml), (pl, sl)) in ldp.iter() {
            if mh & ml != 0 {
                continue;
            }
            let Some(prod) = ph.checked_mul(*pl) else {
                continue;
            };
            if prod <= target || prod > OZAKI_M_BIG_CAP {
                continue;
            }
            let q = qh + ql;
            let better = match &best {
                None => true,
                Some((bq, bp, _)) => q < *bq || (q == *bq && prod > *bp),
            };
            if better {
                let mut sel = sh.clone();
                sel.extend_from_slice(sl);
                best = Some((q, prod, sel));
            }
        }
    }
    best.map(|(q, product, channels)| OzakiDpResult {
        q,
        product,
        channels,
    })
}

/// Exact CRT width of a channel set, and its `K_max` under the paper's caps:
/// `min(floor(kappa_rec), floor(kappa_acc))` with (11a) required.
fn ozaki_schedule_caps(channels: &[OzakiOptimalChannel], alphabet: OzakiAlphabet) -> (u128, u64) {
    let mut m_big = 1u128;
    for ch in channels {
        m_big = m_big
            .checked_mul(ch.modulus as u128)
            .expect("optimal-Q CRT modulus overflows u128");
    }
    let lam = alphabet.accumulate_bound() as u128;
    let b = (1u128 << 53) - 1;
    let denom = 2 * b * b;
    let mut kmax = (m_big - 1) / denom;
    for ch in channels {
        let r = ch.radius as u128;
        let kacc = lam / (r * r);
        kmax = kmax.min(kacc);
        assert!(
            ch.epilogue_bound() <= lam as i128,
            "channel m={} violates the R>C epilogue bound (11a): {} > {}",
            ch.modulus,
            ch.epilogue_bound(),
            lam
        );
    }
    (m_big, kmax.min(u64::MAX as u128) as u64)
}

fn ozaki_schedule_from_channels(
    alphabet: OzakiAlphabet,
    channels: Vec<OzakiOptimalChannel>,
) -> OzakiOptimalSchedule {
    let q: usize = channels.iter().map(|c| c.rank()).sum();
    let (m_big, k_max) = ozaki_schedule_caps(&channels, alphabet);
    OzakiOptimalSchedule {
        alphabet,
        channels,
        q,
        k_max,
        m_big,
    }
}

/// Derive the least-Q schedule at inner dimension `k`.
///
/// Step 4 of the paper's search minimizes `Q`; among the least-Q sets the
/// search keeps one of largest `K_max`.  INT8's one-limb pool is small enough
/// to sweep every max-modulus cutoff exactly (reproducing the published
/// 151,647 at the 16-modulus set); for the two-limb float pools the same
/// product-maximizing dynamic program is used, whose selected set is the one
/// step 4 returns (the largest `P_M` at the least `Q`).
pub fn ozaki_solve_optimal_q(alphabet: OzakiAlphabet, k: usize) -> Option<OzakiOptimalSchedule> {
    let pool = ozaki_build_pool(alphabet, k);
    if pool.is_empty() {
        return None;
    }
    // eq. (6) with B_A = B_B = 2^53 - 1.
    let b = (1u128 << 53) - 1;
    let target = 2u128
        .checked_mul(k as u128)?
        .checked_mul(b)?
        .checked_mul(b)?;
    let mut best: Option<OzakiOptimalSchedule> = None;
    let limits: Vec<i32> = if alphabet == OzakiAlphabet::Int8 {
        let mut ms: Vec<i32> = pool.iter().map(|c| c.modulus).collect();
        ms.sort_unstable();
        ms.dedup();
        ms
    } else {
        Vec::new()
    };
    let limits: Vec<i32> = if limits.is_empty() {
        vec![i32::MAX]
    } else {
        limits
    };
    for limit in limits {
        let Some(dp) = ozaki_solve_dp(&pool, target, limit) else {
            continue;
        };
        let mut channels: Vec<OzakiOptimalChannel> =
            dp.channels.iter().map(|&i| pool[i].clone()).collect();
        channels.sort_by_key(|c| std::cmp::Reverse(c.modulus));
        let sched = ozaki_schedule_from_channels(alphabet, channels);
        debug_assert_eq!(sched.q, dp.q, "GEMM count recomputed from the channel set");
        if sched.m_big != dp.product {
            // Saturating product on an over-window set; recompute guarantees.
            debug_assert!(sched.m_big >= dp.product || dp.product == u128::MAX);
        }
        let better = match &best {
            None => true,
            Some(cur) => sched.q < cur.q || (sched.q == cur.q && sched.k_max > cur.k_max),
        };
        if better {
            best = Some(sched);
        }
    }
    best
}

// The schedules at the paper's K = 2^14 operating point, derived by
// `ozaki_solve_optimal_q` and pinned here so the live paths do not rebuild the
// search pool.  Tests re-derive them and assert equality.

/// FP4 E2M1, Q = 59 = 4*1 + 12*3 + 4*4 + 1*3, P_M = 2^121.20, K_max = 18,826.
///
/// Composition: four one-limb channels, twelve rank-3 Toom channels, four rank-4
/// schoolbook channels, and one rank-3 schoolbook channel (`m = 169`, base 13, where
/// `13^2 == 0 (mod 169)` strikes the `A1B1` plane by eq. (5)).
pub const OZAKI_FP4_K14_SPECS: &[(i32, OzakiForm)] = &[
    (7, OzakiForm::OneLimb { radius: 12 }),
    (8, OzakiForm::OneLimb { radius: 12 }),
    (9, OzakiForm::OneLimb { radius: 12 }),
    (11, OzakiForm::OneLimb { radius: 12 }),
    (
        43,
        OzakiForm::Toom {
            base: 4,
            radius0: 4,
            radius1: 6,
        },
    ),
    (
        47,
        OzakiForm::Toom {
            base: 4,
            radius0: 4,
            radius1: 8,
        },
    ),
    (
        53,
        OzakiForm::Toom {
            base: 5,
            radius0: 4,
            radius1: 6,
        },
    ),
    (
        59,
        OzakiForm::Toom {
            base: 5,
            radius0: 6,
            radius1: 8,
        },
    ),
    (
        61,
        OzakiForm::Toom {
            base: 5,
            radius0: 4,
            radius1: 8,
        },
    ),
    (
        67,
        OzakiForm::Toom {
            base: 6,
            radius0: 8,
            radius1: 8,
        },
    ),
    (
        71,
        OzakiForm::Toom {
            base: 6,
            radius0: 8,
            radius1: 8,
        },
    ),
    (
        73,
        OzakiForm::Toom {
            base: 6,
            radius0: 6,
            radius1: 8,
        },
    ),
    (
        79,
        OzakiForm::Toom {
            base: 9,
            radius0: 12,
            radius1: 8,
        },
    ),
    (
        83,
        OzakiForm::Toom {
            base: 8,
            radius0: 8,
            radius1: 8,
        },
    ),
    (
        85,
        OzakiForm::Toom {
            base: 9,
            radius0: 12,
            radius1: 8,
        },
    ),
    (
        89,
        OzakiForm::Toom {
            base: 14,
            radius0: 8,
            radius1: 12,
        },
    ),
    (
        139,
        OzakiForm::Schoolbook {
            base: 11,
            radius0: 12,
            radius1: 8,
        },
    ),
    (
        149,
        OzakiForm::Schoolbook {
            base: 34,
            radius0: 8,
            radius1: 8,
        },
    ),
    (
        151,
        OzakiForm::Schoolbook {
            base: 35,
            radius0: 8,
            radius1: 8,
        },
    ),
    (
        157,
        OzakiForm::Schoolbook {
            base: 24,
            radius0: 8,
            radius1: 8,
        },
    ),
    (
        169,
        OzakiForm::Schoolbook {
            base: 13,
            radius0: 8,
            radius1: 8,
        },
    ),
];

/// FP8 E4M3, Q = 30 = 15*1 + 5*3, P_M = 2^122.40, K_max = 16,384.
///
/// This is the composition the paper states for K = 2^14 (Section IV-A:
/// "15 one-limb channels at one GEMM each and 5 two-limb channels at
/// three") and the exact output of [`ozaki_solve_optimal_q`] at that K.
pub const OZAKI_FP8_K14_SPECS: &[(i32, OzakiForm)] = &[
    (11, OzakiForm::OneLimb { radius: 32 }),
    (13, OzakiForm::OneLimb { radius: 32 }),
    (17, OzakiForm::OneLimb { radius: 32 }),
    (19, OzakiForm::OneLimb { radius: 32 }),
    (23, OzakiForm::OneLimb { radius: 32 }),
    (25, OzakiForm::OneLimb { radius: 32 }),
    (27, OzakiForm::OneLimb { radius: 32 }),
    (29, OzakiForm::OneLimb { radius: 32 }),
    (31, OzakiForm::OneLimb { radius: 32 }),
    (32, OzakiForm::OneLimb { radius: 32 }),
    (37, OzakiForm::OneLimb { radius: 32 }),
    (41, OzakiForm::OneLimb { radius: 32 }),
    (43, OzakiForm::OneLimb { radius: 32 }),
    (47, OzakiForm::OneLimb { radius: 32 }),
    (49, OzakiForm::OneLimb { radius: 32 }),
    (
        1153,
        OzakiForm::Toom {
            base: 119,
            radius0: 32,
            radius1: 32,
        },
    ),
    (
        1163,
        OzakiForm::Toom {
            base: 104,
            radius0: 32,
            radius1: 32,
        },
    ),
    (
        1181,
        OzakiForm::Toom {
            base: 126,
            radius0: 32,
            radius1: 32,
        },
    ),
    (
        1193,
        OzakiForm::Toom {
            base: 49,
            radius0: 32,
            radius1: 32,
        },
    ),
    (
        1201,
        OzakiForm::Toom {
            base: 128,
            radius0: 32,
            radius1: 32,
        },
    ),
];

/// INT8, Q = 16, moduli <= 239, radius 119, K_max = 151,647 (paper Section IV-B).
pub const OZAKI_INT8_K14_SPECS: &[(i32, OzakiForm)] = &[
    (239, OzakiForm::OneLimb { radius: 127 }),
    (237, OzakiForm::OneLimb { radius: 127 }),
    (236, OzakiForm::OneLimb { radius: 127 }),
    (235, OzakiForm::OneLimb { radius: 127 }),
    (233, OzakiForm::OneLimb { radius: 127 }),
    (229, OzakiForm::OneLimb { radius: 127 }),
    (227, OzakiForm::OneLimb { radius: 127 }),
    (223, OzakiForm::OneLimb { radius: 127 }),
    (221, OzakiForm::OneLimb { radius: 127 }),
    (217, OzakiForm::OneLimb { radius: 127 }),
    (211, OzakiForm::OneLimb { radius: 127 }),
    (209, OzakiForm::OneLimb { radius: 127 }),
    (199, OzakiForm::OneLimb { radius: 127 }),
    (197, OzakiForm::OneLimb { radius: 127 }),
    (193, OzakiForm::OneLimb { radius: 127 }),
    (191, OzakiForm::OneLimb { radius: 127 }),
];

fn ozaki_specs(alphabet: OzakiAlphabet) -> &'static [(i32, OzakiForm)] {
    match alphabet {
        OzakiAlphabet::Fp4E2m1 => OZAKI_FP4_K14_SPECS,
        OzakiAlphabet::Fp8E4m3 => OZAKI_FP8_K14_SPECS,
        OzakiAlphabet::Int8 => OZAKI_INT8_K14_SPECS,
    }
}

fn ozaki_schedule_from_specs(alphabet: OzakiAlphabet) -> OzakiOptimalSchedule {
    let channels: Vec<OzakiOptimalChannel> = ozaki_specs(alphabet)
        .iter()
        .map(|&(m, form)| {
            ozaki_encode_channel(m, form, alphabet)
                .unwrap_or_else(|| panic!("pinned channel m={m} {form:?} does not encode"))
        })
        .collect();
    ozaki_schedule_from_channels(alphabet, channels)
}

/// The pinned optimal-Q schedule for this alphabet (the K = 2^14 operating point).
/// Use [`ozaki_schedule_for_k`] when the caller needs the `K <= K_max` gate.
pub fn ozaki_pinned_schedule(alphabet: OzakiAlphabet) -> &'static OzakiOptimalSchedule {
    use std::sync::OnceLock;
    static FP4: OnceLock<OzakiOptimalSchedule> = OnceLock::new();
    static FP8: OnceLock<OzakiOptimalSchedule> = OnceLock::new();
    static INT8: OnceLock<OzakiOptimalSchedule> = OnceLock::new();
    match alphabet {
        OzakiAlphabet::Fp4E2m1 => FP4.get_or_init(|| ozaki_schedule_from_specs(alphabet)),
        OzakiAlphabet::Fp8E4m3 => FP8.get_or_init(|| ozaki_schedule_from_specs(alphabet)),
        OzakiAlphabet::Int8 => INT8.get_or_init(|| ozaki_schedule_from_specs(alphabet)),
    }
}

/// The pinned schedule when it is exact at `k`, otherwise `None` (the caller
/// falls back to the legacy 20-modulus path).
pub fn ozaki_schedule_for_k(
    alphabet: OzakiAlphabet,
    k: usize,
) -> Option<&'static OzakiOptimalSchedule> {
    let sched = ozaki_pinned_schedule(alphabet);
    if k as u64 <= sched.k_max {
        Some(sched)
    } else {
        None
    }
}

/// Exact integer reconstruction of one optimal-Q multiply: the signed
/// `i128` product per cell, plus the scaling exponents needed to place it.
#[derive(Debug, Clone)]
pub struct OzakiOptimalCrt {
    pub integers: Vec<Vec<i128>>,
    pub exp_a: Vec<i32>,
    pub exp_b: Vec<i32>,
    pub shift: i32,
}

/// Exact CPU execution of an optimal-Q schedule, mirroring the device
/// pipeline: row/column power-of-two scaling, per-channel limb encoding,
/// reduce-then-combine GEMMs, and exact 128-bit CRT.  Returns the
/// reconstructed signed integers; [`ozaki2_optimal_q_gemm`] applies the final
/// single round-to-nearest-even `u128` -> `f64` conversion.
pub fn ozaki2_optimal_q_crt(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    alphabet: OzakiAlphabet,
) -> Option<OzakiOptimalCrt> {
    let m_rows = a.len();
    if m_rows == 0 || b.is_empty() || a[0].is_empty() || b[0].is_empty() {
        return None;
    }
    let k_dim = a[0].len();
    let n_cols = b[0].len();
    let sched = ozaki_schedule_for_k(alphabet, k_dim)?;

    let shift = ozaki2_shift_bits(k_dim);
    let mut ea = vec![i32::MIN; m_rows];
    let mut a_int = vec![vec![0i64; k_dim]; m_rows];
    for i in 0..m_rows {
        let mx = a[i].iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            continue;
        }
        ea[i] = frexp_exp(mx);
        for t in 0..k_dim {
            a_int[i][t] = ozaki_limb(a[i][t], ea[i], shift);
        }
    }
    let mut eb = vec![i32::MIN; n_cols];
    let mut b_int = vec![vec![0i64; n_cols]; k_dim];
    for j in 0..n_cols {
        let mx = (0..k_dim).map(|t| b[t][j].abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            continue;
        }
        eb[j] = frexp_exp(mx);
        for t in 0..k_dim {
            b_int[t][j] = ozaki_limb(b[t][j], eb[j], shift);
        }
    }

    // Per-channel encoders applied once per element: `planes[..][0..2]` are
    // the limbs, `[2]` is the Toom sum plane.
    let encode = |v: i64, ch: &OzakiOptimalChannel| -> [i32; 3] {
        let s = sym_mod_i64(v, ch.modulus);
        let d = ch.digits[s.rem_euclid(ch.modulus) as usize];
        [d[0], d[1], d[0] + d[1]]
    };
    let a_planes: Vec<Vec<Vec<[i32; 3]>>> = (0..m_rows)
        .map(|i| {
            sched
                .channels
                .iter()
                .map(|ch| (0..k_dim).map(|t| encode(a_int[i][t], ch)).collect())
                .collect()
        })
        .collect();
    let b_planes: Vec<Vec<Vec<[i32; 3]>>> = (0..k_dim)
        .map(|t| {
            sched
                .channels
                .iter()
                .map(|ch| (0..n_cols).map(|j| encode(b_int[t][j], ch)).collect())
                .collect()
        })
        .collect();

    let mut invs = Vec::with_capacity(sched.channels.len());
    let mut m_divs = Vec::with_capacity(sched.channels.len());
    for ch in &sched.channels {
        let m = ch.modulus as u128;
        let m_div = sched.m_big / m;
        m_divs.push(m_div);
        invs.push(mod_inv_u128(m_div, m));
    }
    let m_half = sched.m_big / 2;

    let mut integers = vec![vec![0i128; n_cols]; m_rows];
    for i in 0..m_rows {
        if ea[i] == i32::MIN {
            continue;
        }
        for j in 0..n_cols {
            if eb[j] == i32::MIN {
                continue;
            }
            let mut acc = 0u128;
            for (ci, ch) in sched.channels.iter().enumerate() {
                let m = ch.modulus as i64;
                let mut residue = 0i64;
                for &(pa, pb, w) in &ch.products() {
                    let mut dot = 0i64;
                    for t in 0..k_dim {
                        dot += a_planes[i][ci][t][pa] as i64 * b_planes[t][ci][j][pb] as i64;
                    }
                    residue = (residue + (w as i64) * dot.rem_euclid(m)).rem_euclid(m);
                }
                let m_u = m as u128;
                let r = residue as u128;
                let t = (r * invs[ci] as u128) % m_u;
                acc += t * m_divs[ci];
                if acc >= sched.m_big {
                    acc -= sched.m_big;
                }
            }
            integers[i][j] = if acc > m_half {
                -((sched.m_big - acc) as i128)
            } else {
                acc as i128
            };
        }
    }
    Some(OzakiOptimalCrt {
        integers,
        exp_a: ea,
        exp_b: eb,
        shift,
    })
}

/// Exact CPU execution of an optimal-Q schedule, rounded once to `f64` with
/// the same single round-to-nearest-even `u128` conversion as the device Stage 4
/// (`abras_u128_to_f64_rn`).
pub fn ozaki2_optimal_q_gemm(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    alphabet: OzakiAlphabet,
) -> Option<Vec<Vec<f64>>> {
    let crt = ozaki2_optimal_q_crt(a, b, alphabet)?;
    let m_rows = crt.integers.len();
    let n_cols = crt.integers.first().map_or(0, |r| r.len());
    let mut out = vec![vec![0.0_f64; n_cols]; m_rows];
    for i in 0..m_rows {
        if crt.exp_a[i] == i32::MIN {
            continue;
        }
        for j in 0..n_cols {
            if crt.exp_b[j] == i32::MIN {
                continue;
            }
            let acc = crt.integers[i][j];
            let neg = acc < 0;
            let mag = acc.unsigned_abs();
            // One round-to-nearest-even u128 -> f64 conversion, identical to the live
            // CUDA `abras_u128_to_f64_rn` epilogue (see the note in `ozaki2_crt_gemm`).
            let mut val = mag as f64;
            if neg {
                val = -val;
            }
            out[i][j] = ldexp_exact(val, crt.exp_a[i] + crt.exp_b[j] - 2 * crt.shift);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use crate::cuda_test_policy::{require_capability_or_skip, shared_cuda_runtime_or_skip};
    use crate::fft::FftPlan;

    #[test]
    fn kulisch_superaccumulator_eliminates_catastrophic_cancellation() {
        // Plain f64: (1e16 + 1.0) - 1e16 == 0.0 (catastrophic loss of 1.0!).
        let naive = (1e16_f64 + 1.0) - 1e16_f64;
        assert_eq!(naive, 0.0);

        let mut acc = KulischAcc::new();
        acc.add(1e16);
        acc.add(1.0);
        acc.add(0.25);
        acc.add(-1e16);
        let exact = acc.finalize();
        assert_eq!(
            exact, 1.25,
            "Kulisch superaccumulator lost precision: {exact}"
        );
    }

    /// Every finite `f64` is an exact multiple of `2^-1074`, so a single added
    /// subnormal is an exact fixed-point grid point. The pre-fix `finalize`
    /// computed `sign * sig53 * ldexp_exact(1.0, exp2)`; for any subnormal result
    /// `exp2 < -1074`, so the `ldexp_exact(1.0, exp2)` factor flushed to zero and
    /// the accumulator returned 0.0 for the whole subnormal range.
    #[test]
    fn kulisch_finalize_round_trips_subnormals_exactly() {
        let min_subnormal = f64::from_bits(1); // 2^-1074
        let half_min_normal = f64::from_bits(1u64 << 51); // 2^-1023
        let max_subnormal = f64::from_bits((1u64 << 52) - 1); // (2^52 - 1) * 2^-1074
        let min_normal = f64::from_bits(1u64 << 52); // 2^-1022
        let odd_subnormal = f64::from_bits(3); // 3 * 2^-1074

        for value in [
            min_subnormal,
            half_min_normal,
            max_subnormal,
            min_normal,
            odd_subnormal,
            -min_subnormal,
            -half_min_normal,
            -max_subnormal,
        ] {
            let mut acc = KulischAcc::new();
            acc.add(value);
            assert_eq!(
                acc.finalize().to_bits(),
                value.to_bits(),
                "finalize must return {value:e} bit-exactly"
            );
        }
    }

    /// Exact subnormal sums, including cancellation and the rounding step that
    /// lands exactly on the smallest normal (`2^-1022`).
    #[test]
    fn kulisch_finalize_subnormal_sums_stay_exact_across_the_normal_boundary() {
        let min_subnormal = f64::from_bits(1);
        let max_subnormal = f64::from_bits((1u64 << 52) - 1);
        let half_min_normal = f64::from_bits(1u64 << 51);
        let min_normal = f64::from_bits(1u64 << 52);

        let mut acc = KulischAcc::new();
        for _ in 0..3 {
            acc.add(min_subnormal);
        }
        assert_eq!(
            acc.finalize().to_bits(),
            f64::from_bits(3).to_bits(),
            "3 * 2^-1074"
        );

        acc.add(-min_subnormal);
        acc.add(-min_subnormal);
        assert_eq!(acc.finalize().to_bits(), min_subnormal.to_bits());
        acc.add(-min_subnormal);
        assert_eq!(
            acc.finalize().to_bits(),
            0.0f64.to_bits(),
            "exact cancellation is +0.0"
        );

        // Largest subnormal + smallest subnormal == smallest normal, exactly.
        let mut acc = KulischAcc::new();
        acc.add(max_subnormal);
        acc.add(min_subnormal);
        assert_eq!(acc.finalize().to_bits(), min_normal.to_bits());

        // 2^-1023 + 2^-1023 == 2^-1022.
        let mut acc = KulischAcc::new();
        acc.add(half_min_normal);
        acc.add(half_min_normal);
        assert_eq!(acc.finalize().to_bits(), min_normal.to_bits());
    }

    /// Round-to-nearest-ties-to-even with round and sticky bits, on the normal
    /// path that the subnormal fix must leave untouched.
    #[test]
    fn kulisch_finalize_rounds_ties_to_even_with_sticky_bits() {
        let half_ulp = f64::from_bits((1023u64 - 53) << 52); // 2^-53
        let ulp = f64::from_bits((1023u64 - 52) << 52); // 2^-52
        let min_subnormal = f64::from_bits(1); // 2^-1074, a sticky bit 1.0 can see

        // 1.0 + 2^-53 is an exact tie between 1.0 and 1.0 + 2^-52;
        // ties-to-even keeps 1.0.
        let mut acc = KulischAcc::new();
        acc.add(1.0);
        acc.add(half_ulp);
        assert_eq!(acc.finalize().to_bits(), 1.0f64.to_bits());

        // Same tie plus a sticky bit below the round bit rounds up.
        acc.add(min_subnormal);
        assert_eq!(
            acc.finalize().to_bits(),
            f64::from_bits(0x3FF0_0000_0000_0001).to_bits(),
            "1.0 + 2^-52"
        );

        // 1.0 + 2^-52 + 2^-53 ties between an odd and an even mantissa;
        // the even neighbour (1.0 + 2^-51) wins.
        let mut acc = KulischAcc::new();
        acc.add(1.0);
        acc.add(ulp);
        acc.add(half_ulp);
        assert_eq!(
            acc.finalize().to_bits(),
            f64::from_bits(0x3FF0_0000_0000_0002).to_bits(),
            "1.0 + 2^-51"
        );

        // Negative ties are symmetric.
        let mut acc = KulischAcc::new();
        acc.add(-1.0);
        acc.add(-half_ulp);
        assert_eq!(acc.finalize().to_bits(), (-1.0f64).to_bits());
    }

    #[test]
    fn ozaki1_and_ozaki2_int8_fp8_fp4_match_f64_and_each_other_bit_exact() {
        // Deterministic pseudo-random Order-7 style matrices (6x16 * 16x8).
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_val = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let a: Vec<Vec<f64>> = (0..6)
            .map(|_| (0..16).map(|_| next_val()).collect())
            .collect();
        let b: Vec<Vec<f64>> = (0..16)
            .map(|_| (0..8).map(|_| next_val()).collect())
            .collect();

        let mut c_ref = vec![vec![0.0_f64; 8]; 6];
        for i in 0..6 {
            for j in 0..8 {
                for t in 0..16 {
                    c_ref[i][j] += a[i][t] * b[t][j];
                }
            }
        }

        let c_oz1 = ozaki1_int8_gemm(&a, &b, 9);
        let c_i8 = ozaki2_crt_gemm(&a, &b, TensorBackend::Int8);
        let c_fp8 = ozaki2_crt_gemm(&a, &b, TensorBackend::Fp8E4m3);
        let c_fp4 = ozaki2_crt_gemm(&a, &b, TensorBackend::Fp4E2m1Base13);

        let max_diff = |x: &[Vec<f64>], y: &[Vec<f64>]| -> f64 {
            let mut m = 0.0_f64;
            for i in 0..x.len() {
                for j in 0..x[0].len() {
                    m = m.max((x[i][j] - y[i][j]).abs());
                }
            }
            m
        };

        assert!(max_diff(&c_ref, &c_oz1) < 1e-13, "Ozaki-I err too high");
        assert!(
            max_diff(&c_ref, &c_i8) < 1e-13,
            "Ozaki-II INT8 err too high"
        );
        assert!(
            max_diff(&c_ref, &c_fp8) < 1e-13,
            "Ozaki-II FP8 err too high"
        );
        assert!(
            max_diff(&c_ref, &c_fp4) < 1e-13,
            "Ozaki-II FP4 E2M1 err too high"
        );

        // All three Ozaki-II backends (INT8, FP8 E4M3, FP4 E2M1 Base-13) compute the EXACT same integer residues!
        assert_eq!(
            c_i8, c_fp8,
            "Ozaki-II INT8 vs FP8 must be bit-exact identical"
        );
        assert_eq!(
            c_i8, c_fp4,
            "Ozaki-II INT8 vs FP4 E2M1 must be bit-exact identical"
        );
    }

    #[test]
    fn bailey_4step_fp64_fft_on_fp4_tensor_cores_matches_fftplan_to_1e_12() {
        let n = 64; // 8 x 8 Bailey factorization
        let plan = FftPlan::new(n);
        let input: Vec<Complex> = (0..n)
            .map(|i| {
                let t = i as f64;
                Complex::new(
                    (0.19 * t).sin() + 0.45 * (0.73 * t).cos(),
                    0.35 * (0.41 * t).sin() - 0.2 * (0.11 * t).cos(),
                )
            })
            .collect();
        let mut ref_fft = input.clone();
        plan.forward(&mut ref_fft);

        let fp4_fft = bailey_ozaki_fft(&input, 8, 8, TensorBackend::Fp4E2m1Base13);
        let fp8_fft = bailey_ozaki_fft(&input, 8, 8, TensorBackend::Fp8E4m3);

        let max_err_fp4 = ref_fft
            .iter()
            .zip(fp4_fft.iter())
            .map(|(a, b)| a.sub(*b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err_fp4 < 1e-12,
            "Bailey 4-step FP4 Ozaki-II FFT error: {max_err_fp4:e}"
        );
        assert_eq!(
            fp4_fft, fp8_fft,
            "FP4 vs FP8 Bailey Ozaki-II FFT must match bit-exact"
        );
    }

    #[test]
    fn gpu_iir_overlap_save_and_blelloch_scan_match_sequential_biquad() {
        let bq = BiquadCoeffs {
            b0: 0.067_455_273_889_071_9,
            b1: 0.134_910_547_778_143_8,
            b2: 0.067_455_273_889_071_9,
            a1: -1.142_980_502_539_901_1,
            a2: 0.412_801_598_096_188_77,
        };
        let x: Vec<f64> = (0..256)
            .map(|i| (0.13 * (i as f64)).sin() + 0.5 * (0.47 * (i as f64)).cos())
            .collect();

        let y_seq = bq.process_sequential(&x);
        let y_os = bq.process_overlap_save(&x, 32);
        let y_par = bq.process_blelloch_scan(&x);

        let err_os = y_seq
            .iter()
            .zip(y_os.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let err_par = y_seq
            .iter()
            .zip(y_par.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            err_os < 1e-14,
            "Overlap-Save (-320 dBFS margin) IIR error: {err_os:e}"
        );
        assert!(
            err_par < 1e-13,
            "Blelloch parallel-prefix 2x2 scan IIR error: {err_par:e}"
        );
    }

    /// `block_len == 0` used to leave `pos` unchanged (`end == pos`) and spin the chunk
    /// loop forever. It must degenerate to one-sample blocks: the call returns, and its
    /// output equals the `block_len == 1` output bit-for-bit.
    #[test]
    fn overlap_save_zero_block_len_terminates_and_matches_unit_blocks() {
        // Assert on the guard before any loop can see a zero block, so the
        // `ABRAS_SABOTAGE_BLACKWELL_BLOCK_ZERO=1` leg reds here instead of hanging.
        assert_eq!(
            overlap_save_block_len(0),
            1,
            "block_len == 0 must degenerate to a single-sample block"
        );
        assert_eq!(overlap_save_block_len(1), 1);
        assert_eq!(overlap_save_block_len(37), 37);

        let bq = BiquadCoeffs {
            b0: 0.067_455_273_889_071_9,
            b1: 0.134_910_547_778_143_8,
            b2: 0.067_455_273_889_071_9,
            a1: -1.142_980_502_539_901_1,
            a2: 0.412_801_598_096_188_77,
        };
        let x: Vec<f64> = (0..64)
            .map(|i| (0.13 * (i as f64)).sin() + 0.5 * (0.47 * (i as f64)).cos())
            .collect();

        let y_zero = bq.process_overlap_save(&x, 0);
        let y_one = bq.process_overlap_save(&x, 1);

        assert_eq!(y_zero.len(), x.len());
        for (i, (a, b)) in y_zero.iter().zip(y_one.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "sample {i}: block_len=0 must match block_len=1 bit-exactly"
            );
        }
    }

    /// Concurrent `compile_and_audit_cuda_sass` calls in one process must never share temp
    /// filenames. The per-call counter id distinguishes them, and both files in a pair
    /// carry the same pid and id.
    #[test]
    fn cuda_temp_paths_are_unique_per_call_and_share_pid_and_id() {
        let (cu_a, cubin_a) = temp_paths(4242, 7);
        let (cu_b, cubin_b) = temp_paths(4242, 8);

        assert_ne!(cu_a, cu_b, "consecutive ids must yield distinct .cu paths");
        assert_ne!(
            cubin_a, cubin_b,
            "consecutive ids must yield distinct .cubin paths"
        );
        assert_ne!(cu_a, cubin_a, ".cu and .cubin paths must differ");

        let name = |p: &std::path::Path| {
            p.file_name()
                .expect("temp path has a file name")
                .to_string_lossy()
                .into_owned()
        };
        for path in [&cu_a, &cubin_a] {
            let n = name(path);
            assert!(
                n.contains("_4242_7"),
                "`{n}` must carry both the pid and the call id"
            );
        }
        assert!(name(&cu_a).ends_with(".cu"));
        assert!(name(&cubin_a).ends_with(".cubin"));
    }

    /// R3: temp files are created exclusively, so a pre-planted symlink in the shared temp
    /// directory cannot redirect the write; a collision is skipped with a fresh id instead
    /// of followed. Direct probe names are used so `ABRAS_SABOTAGE_BLACKWELL_TEMP_ID`
    /// cannot collapse them into the uniqueness test's paths.
    #[test]
    #[cfg(unix)]
    fn cuda_temp_files_are_created_exclusively_and_retry_past_collisions() {
        let pid = std::process::id();
        let probe =
            |id: u32| std::env::temp_dir().join(format!("abras_blackwell_probe_{pid}_{id}.cu"));
        let target = std::env::temp_dir().join(format!("abras_blackwell_probe_target_{pid}"));
        let cu = probe(1_000_000);
        let cu_next = probe(1_000_001);
        for p in [&cu, &cu_next, &target] {
            let _ = std::fs::remove_file(p);
        }
        std::fs::write(&target, b"sentinel").expect("write the symlink target");
        std::os::unix::fs::symlink(&target, &cu).expect("plant the symlink");
        let err = create_new_file(&cu, b"payload").expect_err("must refuse an existing name");
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read(&target).expect("read the symlink target"),
            b"sentinel",
            "the planted symlink target must be untouched"
        );
        // Retry path: the next id is free, so exclusive creation succeeds.
        create_new_file(&cu_next, b"payload").expect("a fresh id must create exclusively");
        assert_eq!(
            std::fs::read(&cu_next).expect("read the created file"),
            b"payload"
        );
        for p in [&cu, &cu_next, &target] {
            let _ = std::fs::remove_file(p);
        }
    }

    /// `sm_120` needs CUDA 12.8 or newer; an unknown version is not evidence of an old
    /// toolkit and does not gate the compile.
    fn nvcc_supports_sm_120(version: Option<(u32, u32)>) -> bool {
        match version {
            Some((major, minor)) => (major, minor) >= (12, 8),
            None => true,
        }
    }

    /// Test-only: pretend `nvcc` predates `sm_120` even on a modern host, so the loud-skip
    /// path (and its `ABRAS_REQUIRE_CUDA_TESTS=1` hard-failure leg) is provable.
    /// `ABRAS_SABOTAGE_NVCC_VERSION=1` (explicit `1`/`true`), cached once per process.
    fn nvcc_version_sabotage() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_NVCC_VERSION").ok().as_deref(),
                Some("1") | Some("true")
            )
        })
    }

    /// `nvcc --version` release as `(major, minor)`; `None` when nvcc is absent or its
    /// version line cannot be parsed.
    fn nvcc_release_version() -> Option<(u32, u32)> {
        if nvcc_version_sabotage() {
            return Some((12, 7));
        }
        let out = std::process::Command::new("nvcc")
            .arg("--version")
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let ver = text.lines().find(|l| l.contains("release"))?;
        let ver = ver.split("release").nth(1)?.trim_start();
        let ver = ver.split(',').next()?.trim();
        let mut parts = ver.split('.');
        Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
    }

    #[test]
    fn gpu_ptx_sass_zero_fma_audit_passes_clean_and_catches_negative_control() {
        // Verify functional PTX actually loads params/global memory and stores output (not a no-op stub!)
        assert!(BLACKWELL_ZERO_FMA_PTX.contains("ld.param.u64"));
        assert!(BLACKWELL_ZERO_FMA_PTX.contains("ld.global.f64"));
        assert!(BLACKWELL_ZERO_FMA_PTX.contains("st.global.f64"));

        let count = audit_gpu_asm_zero_fma(BLACKWELL_ZERO_FMA_PTX)
            .expect("zero-FMA Blackwell PTX must pass");
        assert!(
            count >= 40,
            "expected full functional PTX kernels, got {count} instrs"
        );

        // Negative controls: injected PTX fma/mad and SASS DFMA/FFMA/DMAD MUST all fail!
        for poison in [
            "    fma.rn.f64 %fd9, %fd0, %fd1, %fd2;",
            "    mad.rn.f64 %fd9, %fd0, %fd1, %fd2;",
            "/*0020*/ DFMA R8, R4, R2, R6;",
            "/*0020*/ FFMA R8, R4, R2, R6;",
            "/*0020*/ HFMA2 R8, R4, R2, R6;",
            "/*0020*/ DMAD R8, R4, R2, R6;",
        ] {
            let err = audit_gpu_asm_zero_fma(poison)
                .expect_err(&format!("auditor MUST reject `{poison}`"));
            assert_eq!(err.len(), 1);
        }

        // ptxas materialises small integer constants as `HFMA2 Rd, -RZ, RZ, ...`.
        // With a zero multiplicand this is exactly an add, not a contraction.
        let constant_load = "/*0160*/ HFMA2 R6, -RZ, RZ, 0, 1.1920928955078125e-07 ;";
        assert!(
            audit_gpu_asm_zero_fma(constant_load).is_ok(),
            "zero-operand HFMA2 constant loads must not count as contractions"
        );

        // Honest CUDA toolchain probe: a toolkit older than 12.8 cannot target `sm_120`,
        // so that leg skips loudly (and is a hard failure under
        // `ABRAS_REQUIRE_CUDA_TESTS=1`) instead of panicking on the nvcc error. A missing
        // nvcc/cuobjdump still audits the embedded PTX reference and reports it.
        let require_cuda = crate::cuda_test_policy::env_flag_value(
            std::env::var(crate::cuda_test_policy::REQUIRE_CUDA_TESTS)
                .ok()
                .as_deref(),
        );
        // Pin the version gate's boundary: 12.7 cannot target sm_120, 12.8 can, and an
        // unknown version does not gate the compile.
        assert!(!nvcc_supports_sm_120(Some((12, 7))));
        assert!(nvcc_supports_sm_120(Some((12, 8))));
        assert!(nvcc_supports_sm_120(Some((13, 0))));
        assert!(nvcc_supports_sm_120(None));
        if let Some((major, minor)) = nvcc_release_version()
            && !nvcc_supports_sm_120(Some((major, minor)))
        {
            let why = format!(
                "nvcc release {major}.{minor} predates sm_120 support (needs 12.8 or newer)"
            );
            if require_cuda {
                panic!(
                    "{} is set but the CUDA SASS audit cannot run: {why}",
                    crate::cuda_test_policy::REQUIRE_CUDA_TESTS
                );
            }
            eprintln!(
                "warning: skipping the `sm_120` SASS compile: {why}; set {}=1 to make \
                 this a hard failure",
                crate::cuda_test_policy::REQUIRE_CUDA_TESTS
            );
            return;
        }
        match compile_and_audit_cuda_sass("sm_120") {
            CudaAuditStatus::VerifiedSass {
                sass_instructions, ..
            } => assert!(sass_instructions > 0),
            CudaAuditStatus::ToolchainUnavailable {
                ptx_reference_instructions,
            } => {
                assert!(ptx_reference_instructions >= 40);
                if require_cuda {
                    panic!(
                        "{} is set but the CUDA SASS audit did not run: nvcc/cuobjdump \
                         unavailable (embedded PTX reference: {ptx_reference_instructions} \
                         instructions)",
                        crate::cuda_test_policy::REQUIRE_CUDA_TESTS
                    );
                }
                eprintln!(
                    "warning: nvcc/cuobjdump unavailable; only the embedded PTX reference \
                     was audited ({ptx_reference_instructions} instructions); set {}=1 to \
                     make this a hard failure",
                    crate::cuda_test_policy::REQUIRE_CUDA_TESTS
                );
            }
            CudaAuditStatus::Failed(msg) => panic!("CUDA SASS audit failed: {msg}"),
        }
    }

    /// Deterministic Ozaki-II operand generator: wide per-row/column exponent spread plus an
    /// all-zero final row and column so the `i32::MIN` sentinel path runs on both CPU and GPU.
    fn ozaki2_test_matrices(m: usize, k: usize, n: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            let exp = ((seed >> 3) % 21) as i32 - 10;
            (u * 2.0 - 1.0) * 2f64.powi(exp)
        };
        let mut a: Vec<Vec<f64>> = (0..m).map(|_| (0..k).map(|_| next()).collect()).collect();
        let mut b: Vec<Vec<f64>> = (0..k).map(|_| (0..n).map(|_| next()).collect()).collect();
        if m > 1 {
            a[m - 1].fill(0.0);
        }
        if n > 1 {
            for row in &mut b {
                row[n - 1] = 0.0;
            }
        }
        (a, b)
    }

    /// Production-exact limb scaling: `frexp_exp(max|v|)` then
    /// `round_ties_even(v * 2^(shift - e))`, the device Stage-1 direction (`ozaki_limb`).
    fn ozaki2_test_scaled_limbs(v: &[f64], shift: i32) -> (i32, Vec<i64>) {
        let mx = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        if mx == 0.0 {
            return (i32::MIN, vec![0; v.len()]);
        }
        let e = frexp_exp(mx);
        (e, v.iter().map(|&x| ozaki_limb(x, e, shift)).collect())
    }

    /// Independent reference: the exact `i128` limb-product integer per cell (no modular
    /// arithmetic), plus the single round-to-nearest-even `u128` -> `f64` conversion shared
    /// by the CPU and GPU Stage 4 (`abras_u128_to_f64_rn`). Zero rows/columns produce exact
    /// zeros.
    fn ozaki2_test_exact_limb_product(
        a: &[Vec<f64>],
        b: &[Vec<f64>],
    ) -> (Vec<Vec<i128>>, Vec<Vec<f64>>) {
        let m_rows = a.len();
        let k_dim = a[0].len();
        let n_cols = b[0].len();
        let shift = ozaki2_shift_bits(k_dim);
        let scaled_a: Vec<(i32, Vec<i64>)> = a
            .iter()
            .map(|row| ozaki2_test_scaled_limbs(row, shift))
            .collect();
        let ea: Vec<i32> = scaled_a.iter().map(|(e, _)| *e).collect();
        let mut eb = vec![i32::MIN; n_cols];
        let mut b_int = vec![vec![0i64; n_cols]; k_dim];
        for j in 0..n_cols {
            let col: Vec<f64> = (0..k_dim).map(|t| b[t][j]).collect();
            let (e, q) = ozaki2_test_scaled_limbs(&col, shift);
            eb[j] = e;
            for t in 0..k_dim {
                b_int[t][j] = q[t];
            }
        }
        let mut ints = vec![vec![0i128; n_cols]; m_rows];
        let mut vals = vec![vec![0.0_f64; n_cols]; m_rows];
        for i in 0..m_rows {
            for j in 0..n_cols {
                if ea[i] == i32::MIN || eb[j] == i32::MIN {
                    continue;
                }
                let mut acc = 0i128;
                for t in 0..k_dim {
                    acc += scaled_a[i].1[t] as i128 * b_int[t][j] as i128;
                }
                ints[i][j] = acc;
                let mag = acc.unsigned_abs();
                // Same single RNE u128 -> f64 conversion as the production CRT path.
                let mut val = mag as f64;
                if acc < 0 {
                    val = -val;
                }
                vals[i][j] = ldexp_exact(val, ea[i] + eb[j] - 2 * shift);
            }
        }
        (ints, vals)
    }

    /// The CRT epilogue is one round-to-nearest-even u128 -> f64 conversion, matching the
    /// live CUDA `abras_u128_to_f64_rn`. The pre-fix spliced formula rounded `hi` and `lo`
    /// independently; on magnitudes at or above 2^117 its double rounding differs from the
    /// single conversion by 1 ULP. Assert both halves: the fixed conversion agrees with
    /// `u128 as f64` everywhere, and the pre-fix formula is shown wrong (red) on the
    /// discriminating inputs (the `discriminated` count below).
    #[test]
    fn u128_to_f64_epilogue_is_a_single_round_to_nearest_even() {
        // The pre-fix formula, kept only to show the 1-ULP mismatch.
        fn legacy_double_round(mag: u128) -> f64 {
            let hi = (mag >> 64) as u64;
            let lo = mag as u64;
            (hi as f64) * 18_446_744_073_709_551_616.0_f64 + (lo as f64)
        }
        let p53 = 1u128 << 53;
        let mut mags: Vec<u128> = vec![
            0,
            1,
            p53,
            1u128 << 64,
            u64::MAX as u128,
            (1u128 << 117) - 1,
            1u128 << 117,
            // Halfway between the two f64s at 2^117, and its immediate neighbours.
            (1u128 << 117) + (1u128 << 64) - 1,
            (1u128 << 117) + (1u128 << 64),
            (1u128 << 117) + (1u128 << 64) + 1,
            // hi = 2^53 + 1 with lo in {0, 1, 2}: hi's own rounding is the fault line.
            (p53 + 1) << 64,
            ((p53 + 1) << 64) | 1,
            ((p53 + 1) << 64) | 2,
            // The same halfway structure one and eight exponents up.
            (1u128 << 118) + (1u128 << 65) + 1,
            (1u128 << 126) + (1u128 << 73) + 1,
            u128::MAX,
        ];
        // Deterministic batch, all magnitudes >= 2^117.
        let mut seed = 0x9E37_79B9_7F4A_7C15u128;
        for _ in 0..64 {
            seed = seed
                .wrapping_mul(0xDA94_2042_E4DD_58B5u128)
                .wrapping_add(0x2545_F491_4F6C_DD1Du128);
            mags.push((1u128 << 117) | (seed & ((1u128 << 117) - 1)));
        }
        let mut discriminated = 0usize;
        for &mag in &mags {
            let fixed = mag as f64;
            if fixed.to_bits() != legacy_double_round(mag).to_bits() {
                discriminated += 1;
            }
        }
        // The adversarial set must actually exercise the difference.
        assert!(
            discriminated >= 4,
            "adversarial set does not discriminate the spliced formula: {discriminated} of {}",
            mags.len()
        );
        // The canonical red case, 1 ULP apart at 2^117: the spliced formula rounds `hi`
        // ties-to-even down and drops `lo`, giving 2^117; the single conversion is just
        // above the halfway point and rounds up to (2^53 + 2) * 2^64.
        let red = ((p53 + 1) << 64) | 1;
        assert_eq!(
            legacy_double_round(red).to_bits(),
            ((1u128 << 117) as f64).to_bits(),
        );
        assert_eq!((red as f64).to_bits(), (((p53 + 2) << 64) as f64).to_bits(),);
    }

    /// `M_BIG`, CRT inverse constants and `M/m` multipliers, identical to `ozaki2_crt_gemm`.
    fn ozaki2_test_crt_constants() -> (u128, [i32; 20], [u128; 20]) {
        let mut m_big = 1u128;
        for &m in &OZAKI2_MODULI {
            m_big *= m as u128;
        }
        let mut invs = [0i32; 20];
        let mut m_divs = [0u128; 20];
        for (idx, &m) in OZAKI2_MODULI.iter().enumerate() {
            m_divs[idx] = m_big / (m as u128);
            invs[idx] = mod_inv_u128(m_divs[idx], m as u128);
        }
        (m_big, invs, m_divs)
    }

    /// Exactness at the *integer* level: the CRT accumulation must return the balanced residue
    /// whose signed magnitude equals the direct `i128` limb-product sum `sum_t q_a * q_b`, for
    /// every backend and every cell (including padded K and zero rows/columns). The final `f64`
    /// must also be bit-identical to the single-RNE `u128` -> `f64` reference. This is
    /// stronger than any backward-error bound: a one-limb CRT/rounding error would show here
    /// even when the resulting `f64` rounds to the same value.
    #[test]
    fn ozaki2_crt_reconstructs_exact_integer_limb_product() {
        let (m_big, invs, m_divs) = ozaki2_test_crt_constants();
        let m_half = m_big / 2;
        for &(m_rows, k_dim, n_cols) in &[(5usize, 17usize, 7usize), (16, 64, 8), (3, 129, 4)] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let shift = ozaki2_shift_bits(k_dim);
            let (ints, vals) = ozaki2_test_exact_limb_product(&a, &b);

            let mut ea = vec![i32::MIN; m_rows];
            let mut a_int = vec![vec![0i64; k_dim]; m_rows];
            for i in 0..m_rows {
                let (e, q) = ozaki2_test_scaled_limbs(&a[i], shift);
                ea[i] = e;
                a_int[i] = q;
            }
            let mut eb = vec![i32::MIN; n_cols];
            let mut b_int = vec![vec![0i64; n_cols]; k_dim];
            for j in 0..n_cols {
                let col: Vec<f64> = (0..k_dim).map(|t| b[t][j]).collect();
                let (e, q) = ozaki2_test_scaled_limbs(&col, shift);
                eb[j] = e;
                for t in 0..k_dim {
                    b_int[t][j] = q[t];
                }
            }

            for backend in [
                TensorBackend::Int8,
                TensorBackend::Fp8E4m3,
                TensorBackend::Fp4E2m1Base13,
            ] {
                let c = ozaki2_crt_gemm(&a, &b, backend);
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        if ea[i] == i32::MIN || eb[j] == i32::MIN {
                            assert_eq!(
                                c[i][j].to_bits(),
                                0.0_f64.to_bits(),
                                "{backend:?} zero row/col ({i},{j}) must be +0.0"
                            );
                            continue;
                        }
                        // Residues exactly as the production INT8 substrate computes them.
                        let mut residues = [0i32; 20];
                        for (idx, &modu) in OZAKI2_MODULI.iter().enumerate() {
                            let mut acc = 0i64;
                            for t in 0..k_dim {
                                acc += sym_mod_i64(a_int[i][t], modu) as i64
                                    * sym_mod_i64(b_int[t][j], modu) as i64;
                            }
                            residues[idx] = sym_mod_i64(acc, modu);
                        }
                        let acc = crt_accumulate(&residues, m_big, &invs, &m_divs);
                        let neg = acc > m_half;
                        let mag = if neg { m_big - acc } else { acc };
                        let want = ints[i][j];
                        assert_eq!(
                            neg,
                            want < 0,
                            "{backend:?} shape {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             CRT sign disagrees with exact i128 limb product {want}"
                        );
                        assert_eq!(
                            mag,
                            want.unsigned_abs(),
                            "{backend:?} shape {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             CRT magnitude {mag} != exact i128 limb product magnitude {}",
                            want.unsigned_abs()
                        );
                        assert_eq!(
                            c[i][j].to_bits(),
                            vals[i][j].to_bits(),
                            "{backend:?} shape {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             f64 {} != exact-conversion reference {}",
                            c[i][j],
                            vals[i][j]
                        );
                    }
                }
            }
        }
    }

    /// Ozaki-I must represent a subnormal row/column maximum by its binary exponent, not
    /// by an `f64` scale that underflows to zero. The pre-fix form formed
    /// `s0 = 2^(e-6)` (zero for `e < -1068`), divided by the reciprocal slice scale, and
    /// then treated `sa == 0.0` as a zero row, silently returning 0 for any subnormal
    /// input. Sabotage: `ABRAS_SABOTAGE_OZAKI1_SUBNORMAL=1` restores that skip.
    #[test]
    fn ozaki1_subnormal_rows_and_columns_match_the_exact_product() {
        // 2^-1074, the smallest positive subnormal.
        let min_sub = f64::from_bits(1);
        // Subnormal row of A against a unit column of B.
        let a = vec![vec![min_sub, 0.0]];
        let b = vec![vec![1.0], vec![1.0]];
        let c = ozaki1_int8_gemm(&a, &b, 9);
        assert_eq!(
            c[0][0].to_bits(),
            min_sub.to_bits(),
            "subnormal A row: got {} (bits {:?}), want 2^-1074",
            c[0][0],
            c[0][0].to_bits()
        );
        // Subnormal column of B against a unit row of A.
        let a = vec![vec![1.0, 0.0]];
        let b = vec![vec![min_sub], vec![min_sub]];
        let c = ozaki1_int8_gemm(&a, &b, 9);
        assert_eq!(
            c[0][0].to_bits(),
            min_sub.to_bits(),
            "subnormal B column: got {} (bits {:?}), want 2^-1074",
            c[0][0],
            c[0][0].to_bits()
        );
        // The sign of a subnormal row survives.
        let a = vec![vec![-min_sub, 0.0]];
        let b = vec![vec![1.0], vec![1.0]];
        let c = ozaki1_int8_gemm(&a, &b, 9);
        assert_eq!(
            c[0][0].to_bits(),
            (-min_sub).to_bits(),
            "negative subnormal row: got {} (bits {:?}), want -2^-1074",
            c[0][0],
            c[0][0].to_bits()
        );
    }

    /// The legacy fixed 20-modulus substrate is the CPU reference for
    /// `ozaki2_blackwell_mma.cu`, but the public entry point prefers the optimal-Q schedule
    /// wherever its window covers K. Call the fallback directly and require bit-for-bit
    /// agreement with the optimal-Q reconstruction and the exact i128 limb product on all
    /// three low-precision substrates.
    ///
    /// Test-only: `ABRAS_SABOTAGE_BLACKWELL_LEGACY_CRT=1` shifts one legacy CRT residue so
    /// this test reds.
    #[test]
    fn ozaki2_legacy_20_modulus_path_matches_optimal_q_and_exact_integer() {
        for &(m_rows, k_dim, n_cols) in &[(3usize, 17usize, 4usize), (5, 64, 3), (2, 129, 5)] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let (_, vals) = ozaki2_test_exact_limb_product(&a, &b);
            for (backend, alphabet) in [
                (TensorBackend::Int8, OzakiAlphabet::Int8),
                (TensorBackend::Fp8E4m3, OzakiAlphabet::Fp8E4m3),
                (TensorBackend::Fp4E2m1Base13, OzakiAlphabet::Fp4E2m1),
            ] {
                let legacy = ozaki2_crt_gemm_legacy(&a, &b, backend);
                let optimal = ozaki2_optimal_q_gemm(&a, &b, alphabet)
                    .unwrap_or_else(|| panic!("{alphabet:?} schedule must cover k={k_dim}"));
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        assert_eq!(
                            legacy[i][j].to_bits(),
                            vals[i][j].to_bits(),
                            "{backend:?} {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             legacy {} != exact limb-product reference {}",
                            legacy[i][j],
                            vals[i][j]
                        );
                        assert_eq!(
                            legacy[i][j].to_bits(),
                            optimal[i][j].to_bits(),
                            "{backend:?} {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             legacy {} != optimal-Q {}",
                            legacy[i][j],
                            optimal[i][j]
                        );
                    }
                }
            }
        }
    }

    /// Stage-1 limb quantization must scale the value up, exactly as the device kernels do
    /// (`ldexp_zero_fma(v, shift_bits - e)` then `llrint`), and never form the reciprocal
    /// scale. For a row or column whose maximum is subnormal, `2^(e - shift)` underflows to
    /// zero, `v / 0.0` is infinite, and the `as i64` cast saturates, so every reconstructed
    /// cell is wrong.
    ///
    /// Test-only: `ABRAS_SABOTAGE_BLACKWELL_LIMB_SCALE=1` restores the reciprocal scale so
    /// this test reds.
    #[test]
    fn ozaki2_subnormal_rows_and_columns_scale_up_like_the_device_stage1() {
        // Smallest positive subnormal, 2^-1074.
        let min_sub = f64::from_bits(1);
        // The limb grid itself: 2^-1074 becomes 2^52 at shift 53, as on device.
        assert_eq!(ozaki_limb(min_sub, -1073, 53), 1i64 << 52);
        assert_eq!(ozaki_limb(-3.0 * min_sub, -1072, 53), -(3i64 << 51));

        // A deep-subnormal row of A against a normal column of B: exact -2^-1073.
        let a = vec![vec![min_sub, -3.0 * min_sub, 0.0]];
        let b = vec![vec![1.0], vec![1.0], vec![1.0]];
        let want = (-2.0 * min_sub).to_bits();
        let c = ozaki2_crt_gemm(&a, &b, TensorBackend::Int8);
        assert_eq!(c[0][0].to_bits(), want, "dispatched: {}", c[0][0]);
        let legacy = ozaki2_crt_gemm_legacy(&a, &b, TensorBackend::Int8);
        assert_eq!(legacy[0][0].to_bits(), want, "legacy: {}", legacy[0][0]);
        let cq = ozaki2_optimal_q_gemm(&a, &b, OzakiAlphabet::Int8)
            .expect("the pinned INT8 schedule covers k = 3");
        assert_eq!(cq[0][0].to_bits(), want, "optimal-Q: {}", cq[0][0]);

        // A deep-subnormal column of B against a normal row of A: exact 2^-1073.
        let a = vec![vec![1.0]];
        let b = vec![vec![2.0 * min_sub]];
        let c = ozaki2_crt_gemm(&a, &b, TensorBackend::Int8);
        assert_eq!(
            c[0][0].to_bits(),
            (2.0 * min_sub).to_bits(),
            "column path: {}",
            c[0][0]
        );
    }

    /// Live CPU-vs-GPU Ozaki-II parity across every selectable Tensor Core precision and ragged
    /// shapes: the GPU reconstruction must be bit-identical to the CPU exact-u128 CRT path, and
    /// both must match the independent exact-integer limb-product reference.
    #[test]
    #[cfg(feature = "cuda")]
    fn ozaki2_crt_cpu_gpu_bit_exact_and_integer_exact() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("ozaki2_crt_cpu_gpu_bit_exact_and_integer_exact")
        else {
            return;
        };
        for &(m_rows, k_dim, n_cols) in &[(2usize, 17usize, 3usize), (16, 64, 8), (5, 129, 4)] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
            let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
            let c_cpu = ozaki2_crt_gemm(&a, &b, TensorBackend::Int8);
            let (_ints, vals) = ozaki2_test_exact_limb_product(&a, &b);

            for precision in CudaTensorPrecision::ALL {
                let (c_gpu_flat, used) = rt
                    .run_ozaki2_crt_gemm(
                        &a_flat,
                        &b_flat,
                        m_rows,
                        k_dim,
                        n_cols,
                        precision.to_cuda(),
                    )
                    .unwrap_or_else(|e| {
                        panic!("GPU Ozaki-II {precision:?} shape {m_rows}x{k_dim}x{n_cols}: {e}")
                    });
                assert_eq!(c_gpu_flat.len(), m_rows * n_cols);
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        let gpu = c_gpu_flat[i * n_cols + j];
                        assert_eq!(
                            gpu.to_bits(),
                            c_cpu[i][j].to_bits(),
                            "GPU {precision:?} (resolved {used:?}) cell ({i},{j}) {} != CPU {}",
                            gpu,
                            c_cpu[i][j]
                        );
                        assert_eq!(
                            gpu.to_bits(),
                            vals[i][j].to_bits(),
                            "GPU {precision:?} (resolved {used:?}) cell ({i},{j}) {} \
                             != exact limb-product reference {}",
                            gpu,
                            vals[i][j]
                        );
                    }
                }
            }
        }
    }

    /// Exact reference for a sampled subset of cells: the same `i128` limb-product sum and
    /// single-RNE conversion as [`Self::ozaki2_test_exact_limb_product`], evaluated only for
    /// `cells` so a 2048³ benchmark can report a backward error without the full `m*n*k`
    /// CPU sweep. The full-matrix reference and the CPU `u128` CRT agree with this helper
    /// bit for bit (`ozaki2_crt_reconstructs_exact_integer_limb_product`).
    #[cfg(feature = "cuda")]
    fn ozaki2_test_exact_cells(
        a: &[Vec<f64>],
        b: &[Vec<f64>],
        cells: &[(usize, usize)],
    ) -> Vec<f64> {
        let k_dim = a[0].len();
        let shift = ozaki2_shift_bits(k_dim);
        let scaled_a: Vec<(i32, Vec<i64>)> = a
            .iter()
            .map(|row| ozaki2_test_scaled_limbs(row, shift))
            .collect();
        let n_cols = b[0].len();
        let mut scaled_b: Vec<Option<(i32, Vec<i64>)>> = vec![None; n_cols];
        cells
            .iter()
            .map(|&(i, j)| {
                let (ea, qa) = &scaled_a[i];
                if *ea == i32::MIN {
                    return 0.0;
                }
                let (eb, qb) = scaled_b[j].get_or_insert_with(|| {
                    let col: Vec<f64> = (0..k_dim).map(|t| b[t][j]).collect();
                    ozaki2_test_scaled_limbs(&col, shift)
                });
                if *eb == i32::MIN {
                    return 0.0;
                }
                let mut acc = 0i128;
                for t in 0..k_dim {
                    acc += qa[t] as i128 * qb[t] as i128;
                }
                let mag = acc.unsigned_abs();
                // Same single RNE u128 -> f64 conversion as the production CRT path.
                let mut val = mag as f64;
                if acc < 0 {
                    val = -val;
                }
                ldexp_exact(val, *ea + *eb - 2 * shift)
            })
            .collect()
    }

    /// B5 benchmark: Ozaki-II CRT GEMM at 512² and 2048². Reports wall time, the effective
    /// FP64-GEMM rate (`2*m*n*k`), the Tensor Core residue rate over all 20 moduli, and the
    /// max absolute/relative backward error against the exact `i128` limb product on a
    /// deterministic row sample. `ABRAS_OZAKI2_TRACE_LAUNCHES=1` makes the runtime print the
    /// launch count it actually issued per GEMM. Run with:
    /// `cargo test -p abras-core --release --features cuda --lib \
    ///  ozaki2_crt_gemm_bench_2048_and_512 -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark: run in release with --features cuda"]
    #[cfg(feature = "cuda")]
    fn ozaki2_crt_gemm_bench_2048_and_512() {
        let Some(rt) = shared_cuda_runtime_or_skip("ozaki2_crt_gemm_bench_2048_and_512") else {
            return;
        };
        let (cc_major, cc_minor) = rt.info.compute_capability;
        eprintln!(
            "BENCH device={} cc={cc_major}.{cc_minor} compiled_arch={}",
            rt.info.name, rt.compiled_arch
        );
        for &(m_rows, k_dim, n_cols) in &[(512usize, 512usize, 512usize), (2048, 2048, 2048)] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
            let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
            // Five deterministic rows across M, every column: 5*n exact cells, O(5*n*k).
            let rows = [0usize, m_rows / 4, m_rows / 2, (3 * m_rows) / 4, m_rows - 1];
            let cells: Vec<(usize, usize)> = rows
                .iter()
                .flat_map(|&i| (0..n_cols).map(move |j| (i, j)))
                .collect();
            let exact = ozaki2_test_exact_cells(&a, &b, &cells);

            for &precision in &[
                CudaTensorPrecision::Nvfp4E2m1,
                CudaTensorPrecision::Fp8E4m3,
                CudaTensorPrecision::Int8,
            ] {
                let resolved = rt.active_precision(precision.to_cuda());
                if resolved != precision.to_cuda() {
                    eprintln!(
                        "BENCH m={m_rows} k={k_dim} n={n_cols} precision={precision:?} \
                         skipped: runtime resolves to {resolved:?}"
                    );
                    continue;
                }
                let iters: usize = if m_rows >= 1024 { 8 } else { 30 };
                let mut best_s = f64::INFINITY;
                let mut worst_abs = 0.0f64;
                let mut worst_rel = 0.0f64;
                let mut c_last: Vec<f64> = Vec::new();
                for it in 0..=iters {
                    let t0 = std::time::Instant::now();
                    let (c, used) = rt
                        .run_ozaki2_crt_gemm(
                            &a_flat,
                            &b_flat,
                            m_rows,
                            k_dim,
                            n_cols,
                            precision.to_cuda(),
                        )
                        .unwrap_or_else(|e| {
                            panic!("bench {precision:?} {m_rows}x{k_dim}x{n_cols}: {e}")
                        });
                    let dt = t0.elapsed().as_secs_f64();
                    assert_eq!(used, precision.to_cuda());
                    assert_eq!(c.len(), m_rows * n_cols);
                    if it > 0 {
                        best_s = best_s.min(dt);
                    }
                    c_last = c;
                }
                for (idx, &(i, j)) in cells.iter().enumerate() {
                    let gpu = c_last[i * n_cols + j];
                    let want = exact[idx];
                    let abs = (gpu - want).abs();
                    worst_abs = worst_abs.max(abs);
                    worst_rel = worst_rel.max(abs / want.abs().max(f64::MIN_POSITIVE));
                }
                let flops = 2.0 * (m_rows as f64) * (k_dim as f64) * (n_cols as f64);
                let effective_tflops = flops / best_s / 1.0e12;
                let residue_tops = 20.0 * flops / best_s / 1.0e12;
                eprintln!(
                    "BENCH m={m_rows} k={k_dim} n={n_cols} precision={precision:?} \
                     best_ms={:.3} effective_TFLOPs={effective_tflops:.3} \
                     residue_TOPS={residue_tops:.3} max_abs_err={worst_abs:.6e} \
                     max_rel_err={worst_rel:.6e} sampled_cells={}",
                    best_s * 1.0e3,
                    cells.len()
                );
                assert_eq!(
                    worst_abs, 0.0,
                    "{precision:?} {m_rows}x{k_dim}x{n_cols}: GPU output must be bit-exact \
                     ({worst_abs:e} on sampled cells)"
                );
            }
        }
    }

    /// Fused prologue vs legacy prologue must be bit-identical for every precision the fused
    /// path serves: the legacy path runs `scale_reduce_{a,b}` then `pack_*`, the fused path
    /// packs directly from FP64. `ABRAS_OZAKI2_LEGACY_PROLOGUE=1` selects the legacy path.
    /// `ABRAS_SABOTAGE_OZAKI2_FUSED_PACK=1` perturbs one nibble in the fused packing, so the
    /// equality assertion goes red and proves this test discriminates. The sabotage
    /// predicate is parsed here and passed explicitly: `abras-cuda`'s own switch is
    /// `cfg(test)`-gated and compiles to `false` in this test build, which links it as a
    /// dependency rather than compiling it under `--test`.
    #[test]
    #[cfg(feature = "cuda")]
    fn ozaki2_fused_prologue_matches_legacy_path_bit_exact() {
        let Some(rt) =
            shared_cuda_runtime_or_skip("ozaki2_fused_prologue_matches_legacy_path_bit_exact")
        else {
            return;
        };
        let (cc_major, cc_minor) = rt.info.compute_capability;
        let _ = (cc_major, cc_minor);
        for &(m_rows, k_dim, n_cols) in &[
            (1usize, 1usize, 1usize),
            (2, 17, 3),
            (16, 64, 8),
            (5, 129, 4),
            (7, 300, 11),
            (33, 65, 37),
        ] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
            let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
            for &precision in &[
                CudaTensorPrecision::Nvfp4E2m1,
                CudaTensorPrecision::Fp8E4m3,
                CudaTensorPrecision::Int8,
            ] {
                let resolved = rt.active_precision(precision.to_cuda());
                if resolved != precision.to_cuda() {
                    continue;
                }
                // SAFETY: test-only process-global switch; the legacy path is the same
                // bit-exact pipeline, so a concurrent test observing it still passes.
                unsafe { std::env::set_var("ABRAS_OZAKI2_LEGACY_PROLOGUE", "1") };
                let legacy = rt
                    .run_ozaki2_crt_gemm(
                        &a_flat,
                        &b_flat,
                        m_rows,
                        k_dim,
                        n_cols,
                        precision.to_cuda(),
                    )
                    .unwrap_or_else(|e| {
                        panic!("legacy {precision:?} {m_rows}x{k_dim}x{n_cols}: {e}")
                    });
                // SAFETY: test-only process-global switch; the legacy and default
                // paths are the same bit-exact pipeline, so a concurrent test
                // observing either still passes.
                unsafe { std::env::remove_var("ABRAS_OZAKI2_LEGACY_PROLOGUE") };
                let fused_pack_sabotage = matches!(
                    std::env::var("ABRAS_SABOTAGE_OZAKI2_FUSED_PACK")
                        .ok()
                        .as_deref(),
                    Some("1") | Some("true")
                );
                let fused = rt
                    .run_ozaki2_crt_gemm_with_fused_pack_sabotage(
                        &a_flat,
                        &b_flat,
                        m_rows,
                        k_dim,
                        n_cols,
                        precision.to_cuda(),
                        fused_pack_sabotage,
                    )
                    .unwrap_or_else(|e| {
                        panic!("fused {precision:?} {m_rows}x{k_dim}x{n_cols}: {e}")
                    });
                assert_eq!(legacy.0.len(), fused.0.len());
                for (idx, (l, f)) in legacy.0.iter().zip(fused.0.iter()).enumerate() {
                    assert_eq!(
                        l.to_bits(),
                        f.to_bits(),
                        "{precision:?} {m_rows}x{k_dim}x{n_cols} cell {idx}: \
                         fused {f} != legacy {l}"
                    );
                }
            }
        }
    }

    /// The paper's optimal-Q INT8 pipeline (arXiv:2609.37693, Section IV-B) on device must be
    /// bit-identical to the CPU optimal-Q reconstruction and to the independent exact-i128
    /// limb product: sixteen pairwise-coprime moduli <= 239, one limb per channel, the
    /// reduce-then-combine epilogue, and runtime 128-bit CRT constants.
    #[test]
    #[cfg(feature = "cuda")]
    fn ozaki2_optimal_q_int8_cpu_gpu_bit_exact() {
        let Some(rt) = shared_cuda_runtime_or_skip("ozaki2_optimal_q_int8_cpu_gpu_bit_exact")
        else {
            return;
        };
        let sched = ozaki_pinned_schedule(OzakiAlphabet::Int8);
        let moduli: Vec<i32> = sched.channels.iter().map(|c| c.modulus).collect();
        let dev_sched = abras_cuda::Ozaki2OptimalInt8Schedule::new(moduli.clone())
            .expect("pinned INT8 schedule must build device CRT tables");
        assert_eq!(dev_sched.moduli(), moduli.as_slice());
        assert_eq!(moduli.len(), 16, "paper: sixteen INT8 channels at K = 2^14");
        assert!(
            (dev_sched.log2_m_big() - sched.log2_m_big()).abs() < 1e-9,
            "device CRT window 2^{} != CPU 2^{}",
            dev_sched.log2_m_big(),
            sched.log2_m_big()
        );

        for &(m_rows, k_dim, n_cols) in &[
            (1usize, 1usize, 1usize),
            (2, 17, 3),
            (16, 64, 8),
            (5, 129, 4),
            (7, 300, 11),
        ] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
            let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
            let c_cpu = ozaki2_optimal_q_gemm(&a, &b, OzakiAlphabet::Int8)
                .expect("pinned INT8 schedule must cover the test K");
            let (_ints, vals) = ozaki2_test_exact_limb_product(&a, &b);
            let c_gpu = rt
                .run_ozaki2_optimal_int8_gemm(&a_flat, &b_flat, m_rows, k_dim, n_cols, &dev_sched)
                .unwrap_or_else(|e| {
                    panic!("optimal-Q INT8 GPU shape {m_rows}x{k_dim}x{n_cols}: {e}")
                });
            assert_eq!(c_gpu.len(), m_rows * n_cols);
            for i in 0..m_rows {
                for j in 0..n_cols {
                    let gpu = c_gpu[i * n_cols + j];
                    assert_eq!(
                        gpu.to_bits(),
                        c_cpu[i][j].to_bits(),
                        "optimal-Q INT8 cell ({i},{j}) GPU {gpu} != CPU {}",
                        c_cpu[i][j]
                    );
                    assert_eq!(
                        gpu.to_bits(),
                        vals[i][j].to_bits(),
                        "optimal-Q INT8 cell ({i},{j}) GPU {gpu} != exact limb product {}",
                        vals[i][j]
                    );
                }
            }

            if (m_rows, k_dim, n_cols) == (5, 129, 4) {
                // The public dispatcher must route explicit Int8 precision through the
                // optimal-Q device path and remain bit-identical to the CPU reference.
                let (c_disp, used) = ozaki2_crt_gemm_with_cuda_precision(
                    &a,
                    &b,
                    TensorBackend::Int8,
                    true,
                    CudaTensorPrecision::Int8,
                );
                assert_eq!(used, Some(CudaTensorPrecision::Int8));
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        assert_eq!(
                            c_disp[i][j].to_bits(),
                            c_cpu[i][j].to_bits(),
                            "dispatcher Int8 cell ({i},{j}) {} != CPU {}",
                            c_disp[i][j],
                            c_cpu[i][j]
                        );
                    }
                }
            }
        }
    }

    /// The paper's optimal-Q FP8 E4M3 pipeline (arXiv:2609.37693, Q = 30 = 15 one-limb +
    /// 5 Toom at K = 2^14) on device must be bit-identical to the CPU optimal-Q
    /// reconstruction and to the independent exact-i128 limb product.
    #[test]
    #[cfg(feature = "cuda")]
    fn ozaki2_optimal_q_fp8_cpu_gpu_bit_exact() {
        let Some(rt) = shared_cuda_runtime_or_skip("ozaki2_optimal_q_fp8_cpu_gpu_bit_exact") else {
            return;
        };
        let (cc_major, cc_minor) = rt.info.compute_capability;
        if !require_capability_or_skip(
            cc_major * 10 + cc_minor >= 89,
            "ozaki2_optimal_q_fp8_cpu_gpu_bit_exact",
            &format!(
                "device CC {cc_major}.{cc_minor} has no E4M3 MMA (FP8 E4M3 requires CC >= 8.9)"
            ),
        ) {
            return;
        }
        let sched = ozaki_pinned_schedule(OzakiAlphabet::Fp8E4m3);
        let plan = sched
            .mp_plan()
            .expect("pinned FP8 schedule must build a device plan");
        assert_eq!(plan.moduli(), sched.moduli().as_slice());
        assert_eq!(plan.gemm_count(), 30, "paper: E4M3 Q = 30 at K = 2^14");
        assert_eq!(plan.plane_count(), 30, "15 one-limb + 5 Toom planes");
        assert!(
            (plan.log2_m_big() - sched.log2_m_big()).abs() < 1e-9,
            "device CRT window 2^{} != CPU 2^{}",
            plan.log2_m_big(),
            sched.log2_m_big()
        );

        for &(m_rows, k_dim, n_cols) in &[
            (1usize, 1usize, 1usize),
            (2, 17, 3),
            (16, 64, 8),
            (5, 129, 4),
            (7, 300, 11),
        ] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
            let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
            let c_cpu = ozaki2_optimal_q_gemm(&a, &b, OzakiAlphabet::Fp8E4m3)
                .expect("pinned FP8 schedule must cover the test K");
            let (_ints, vals) = ozaki2_test_exact_limb_product(&a, &b);
            let c_gpu = rt
                .run_ozaki2_optimal_mp_gemm(
                    &a_flat,
                    &b_flat,
                    m_rows,
                    k_dim,
                    n_cols,
                    abras_cuda::Ozaki2MpAlphabet::Fp8E4m3,
                    &plan,
                )
                .unwrap_or_else(|e| {
                    panic!("optimal-Q FP8 GPU shape {m_rows}x{k_dim}x{n_cols}: {e}")
                });
            assert_eq!(c_gpu.len(), m_rows * n_cols);
            for i in 0..m_rows {
                for j in 0..n_cols {
                    let gpu = c_gpu[i * n_cols + j];
                    assert_eq!(
                        gpu.to_bits(),
                        c_cpu[i][j].to_bits(),
                        "optimal-Q FP8 cell ({i},{j}) GPU {gpu} != CPU {}",
                        c_cpu[i][j]
                    );
                    assert_eq!(
                        gpu.to_bits(),
                        vals[i][j].to_bits(),
                        "optimal-Q FP8 cell ({i},{j}) GPU {gpu} != exact limb product {}",
                        vals[i][j]
                    );
                }
            }

            if (m_rows, k_dim, n_cols) == (5, 129, 4) {
                let (c_disp, used) = ozaki2_crt_gemm_with_cuda_precision(
                    &a,
                    &b,
                    TensorBackend::Fp8E4m3,
                    true,
                    CudaTensorPrecision::Fp8E4m3,
                );
                assert_eq!(used, Some(CudaTensorPrecision::Fp8E4m3));
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        assert_eq!(
                            c_disp[i][j].to_bits(),
                            c_cpu[i][j].to_bits(),
                            "dispatcher FP8 cell ({i},{j}) {} != CPU {}",
                            c_disp[i][j],
                            c_cpu[i][j]
                        );
                    }
                }
            }
        }
    }

    /// The paper's optimal-Q FP4 E2M1 pipeline (arXiv:2609.37693, Q = 59 at K = 2^14) on
    /// device must be bit-identical to the CPU optimal-Q reconstruction and to the
    /// independent exact-i128 limb product.
    #[test]
    #[cfg(feature = "cuda")]
    fn ozaki2_optimal_q_fp4_cpu_gpu_bit_exact() {
        let Some(rt) = shared_cuda_runtime_or_skip("ozaki2_optimal_q_fp4_cpu_gpu_bit_exact") else {
            return;
        };
        let (cc_major, cc_minor) = rt.info.compute_capability;
        if !require_capability_or_skip(
            cc_major * 10 + cc_minor >= 120,
            "ozaki2_optimal_q_fp4_cpu_gpu_bit_exact",
            &format!(
                "device CC {cc_major}.{cc_minor} has no E2M1 MMA (FP4 E2M1 requires CC >= 12.0)"
            ),
        ) {
            return;
        }
        let sched = ozaki_pinned_schedule(OzakiAlphabet::Fp4E2m1);
        let plan = sched
            .mp_plan()
            .expect("pinned FP4 schedule must build a device plan");
        assert_eq!(plan.moduli(), sched.moduli().as_slice());
        assert_eq!(sched.q, 59, "paper: E2M1 Q = 59 at K = 2^14");
        assert_eq!(plan.gemm_count(), 59, "paper: E2M1 Q = 59 at K = 2^14");
        let expected_planes: usize = sched
            .channels
            .iter()
            .map(|c| match c.form {
                OzakiForm::OneLimb { .. } => 1,
                OzakiForm::Schoolbook { .. } => 2,
                OzakiForm::Toom { .. } => 3,
            })
            .sum();
        assert_eq!(plan.plane_count(), expected_planes);
        assert_eq!(
            plan.plane_count(),
            50,
            "4 one-limb + 5 schoolbook + 12 Toom planes"
        );
        assert!(
            (plan.log2_m_big() - sched.log2_m_big()).abs() < 1e-9,
            "device CRT window 2^{} != CPU 2^{}",
            plan.log2_m_big(),
            sched.log2_m_big()
        );

        for &(m_rows, k_dim, n_cols) in &[
            (1usize, 1usize, 1usize),
            (2, 17, 3),
            (16, 64, 8),
            (5, 129, 4),
            (7, 300, 11),
        ] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
            let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
            let c_cpu = ozaki2_optimal_q_gemm(&a, &b, OzakiAlphabet::Fp4E2m1)
                .expect("pinned FP4 schedule must cover the test K");
            let (_ints, vals) = ozaki2_test_exact_limb_product(&a, &b);
            let c_gpu = rt
                .run_ozaki2_optimal_mp_gemm(
                    &a_flat,
                    &b_flat,
                    m_rows,
                    k_dim,
                    n_cols,
                    abras_cuda::Ozaki2MpAlphabet::Fp4E2m1,
                    &plan,
                )
                .unwrap_or_else(|e| {
                    panic!("optimal-Q FP4 GPU shape {m_rows}x{k_dim}x{n_cols}: {e}")
                });
            assert_eq!(c_gpu.len(), m_rows * n_cols);
            for i in 0..m_rows {
                for j in 0..n_cols {
                    let gpu = c_gpu[i * n_cols + j];
                    assert_eq!(
                        gpu.to_bits(),
                        c_cpu[i][j].to_bits(),
                        "optimal-Q FP4 cell ({i},{j}) GPU {gpu} != CPU {}",
                        c_cpu[i][j]
                    );
                    assert_eq!(
                        gpu.to_bits(),
                        vals[i][j].to_bits(),
                        "optimal-Q FP4 cell ({i},{j}) GPU {gpu} != exact limb product {}",
                        vals[i][j]
                    );
                }
            }

            if (m_rows, k_dim, n_cols) == (5, 129, 4) {
                let (c_disp, used) = ozaki2_crt_gemm_with_cuda_precision(
                    &a,
                    &b,
                    TensorBackend::Fp4E2m1Base13,
                    true,
                    CudaTensorPrecision::Nvfp4E2m1,
                );
                assert_eq!(used, Some(CudaTensorPrecision::Nvfp4E2m1));
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        assert_eq!(
                            c_disp[i][j].to_bits(),
                            c_cpu[i][j].to_bits(),
                            "dispatcher FP4 cell ({i},{j}) {} != CPU {}",
                            c_disp[i][j],
                            c_cpu[i][j]
                        );
                    }
                }
            }
        }
    }

    /// CPU and GPU Stage-1 limb decomposition must agree on the fixed-point exponent for every
    /// K, including the `K > 131072` branch where the shift is reduced below 53 bits.
    #[test]
    #[cfg(feature = "cuda")]
    fn ozaki2_shift_bits_matches_cuda_crate() {
        for &k in &[
            1usize,
            7,
            64,
            1024,
            4096,
            65_536,
            131_072,
            131_073,
            1 << 18,
            1 << 20,
        ] {
            assert_eq!(
                ozaki2_shift_bits(k),
                abras_cuda::ozaki2_shift_bits(k),
                "CPU/GPU Ozaki-II fixed-point shift disagrees at k={k}"
            );
        }
    }

    // ------------------------------------------------------------------
    // Optimal-Q Ozaki-II construction (arXiv:2609.37693)
    // ------------------------------------------------------------------

    #[test]
    fn ozaki_alphabets_match_paper() {
        let e2m1 = OzakiAlphabet::Fp4E2m1.values();
        assert_eq!(e2m1.len(), 15);
        assert_eq!(e2m1.iter().map(|v| v.abs()).max(), Some(12));

        let e4m3 = OzakiAlphabet::Fp8E4m3.values();
        assert_eq!(e4m3.len(), 49, "E4M3 has 49 exact integers in [-32, 32]");
        assert_eq!(e4m3.iter().map(|v| v.abs()).max(), Some(32));
        for v in &e4m3 {
            assert!(
                v.abs() <= 16 || (v % 2 == 0 && v.abs() <= 32),
                "{v} is not an exact E4M3 integer"
            );
        }

        let int8 = OzakiAlphabet::Int8.values();
        assert_eq!(int8.len(), 256);
        assert_eq!(int8[0], -128);
        assert_eq!(int8[255], 127);
    }

    #[test]
    fn ozaki_form_ranks_match_eq5_and_toom() {
        // Figure 4: (115, 13) is rank 4; (169, 13) is struck to rank 3.
        let school = OzakiForm::Schoolbook {
            base: 13,
            radius0: 8,
            radius1: 8,
        };
        assert_eq!(school.rank(115), 4);
        assert_eq!(school.rank(169), 3);

        // Toom weights (1 - b, b, b^2 - b) in Z/m.
        let toom = OzakiForm::Toom {
            base: 5,
            radius0: 4,
            radius1: 6,
        };
        assert_eq!(
            toom.products(53),
            vec![(0, 0, (1 - 5i32).rem_euclid(53)), (2, 2, 5), (1, 1, 20)]
        );

        // b^2 == b (mod m) strikes the last Toom product: rank 2.
        let degenerate = OzakiForm::Toom {
            base: 4,
            radius0: 3,
            radius1: 3,
        };
        assert_eq!(degenerate.rank(12), 2);
    }

    #[test]
    fn ozaki_encoder_covers_every_class_and_bounds_the_radius() {
        let e2m1_values = OzakiAlphabet::Fp4E2m1.values();
        for &(m, form) in OZAKI_FP4_K14_SPECS {
            let ch = ozaki_encode_channel(m, form, OzakiAlphabet::Fp4E2m1).unwrap();
            assert_eq!(ch.digits.len(), m as usize);
            for (r, d) in ch.digits.iter().enumerate() {
                assert!(
                    d[0].abs().max(d[1].abs()) <= ch.radius,
                    "m={m} class {r} exceeds channel radius {}",
                    ch.radius
                );
                assert_eq!(
                    (d[0] as i64 + form.base() as i64 * d[1] as i64).rem_euclid(m as i64),
                    r as i64,
                    "m={m} class {r} not represented by {:?}",
                    d
                );
                if matches!(form, OzakiForm::Toom { .. }) {
                    assert!(
                        e2m1_values.contains(&(d[0] + d[1])),
                        "Toom sum plane {} is not an exact E2M1 value",
                        d[0] + d[1]
                    );
                }
            }
        }
    }

    #[test]
    fn ozaki_pinned_schedules_reproduce_paper_table_i_k14() {
        // FP4 E2M1: Q = 59, P_M = 2^121.20, K_max bounded by kappa_rec.
        let fp4 = ozaki_pinned_schedule(OzakiAlphabet::Fp4E2m1);
        assert_eq!(fp4.q, 59, "paper: E2M1 Q = 59 at K = 2^14");
        assert_eq!(fp4.channels.len(), 21);
        assert!(
            fp4.log2_m_big() > 121.0 && fp4.log2_m_big() < 121.5,
            "P_M = 2^{}",
            fp4.log2_m_big()
        );
        assert!(fp4.k_max >= 16_384, "K_max = {}", fp4.k_max);

        // FP8 E4M3: Q = 30 = 15 one-limb + 5 Toom, P_M = 2^122.40.
        let fp8 = ozaki_pinned_schedule(OzakiAlphabet::Fp8E4m3);
        assert_eq!(fp8.q, 30, "paper: E4M3 Q = 30 at K = 2^14");
        assert_eq!(fp8.channels.len(), 20);
        assert!(
            fp8.log2_m_big() > 122.0 && fp8.log2_m_big() < 122.5,
            "P_M = 2^{}",
            fp8.log2_m_big()
        );
        assert!(fp8.k_max >= 16_384, "K_max = {}", fp8.k_max);

        // INT8: Q = 16 over the published 16 moduli <= 239, K_max = 151,647.
        let int8 = ozaki_pinned_schedule(OzakiAlphabet::Int8);
        assert_eq!(int8.q, 16);
        assert_eq!(
            int8.moduli(),
            vec![
                239, 237, 236, 235, 233, 229, 227, 223, 221, 217, 211, 209, 199, 197, 193, 191
            ],
            "paper Section IV-B keeps the sixteen moduli up to 239"
        );
        assert_eq!(
            int8.k_max, 151_647,
            "paper: largest K_max among Q = 16 sets"
        );
    }

    /// The pinned schedule must decline a K past its `K_max` instead of returning a product
    /// reconstructed outside the CRT window (where the integer product can exceed `M_BIG / 2`
    /// and wrap). `k_max` is the paper's exactness limit, not an advisory hint.
    #[test]
    fn ozaki_schedule_gate_stops_at_k_max() {
        let sched = ozaki_pinned_schedule(OzakiAlphabet::Int8);
        assert!(ozaki_schedule_for_k(OzakiAlphabet::Int8, sched.k_max as usize).is_some());
        assert!(ozaki_schedule_for_k(OzakiAlphabet::Int8, sched.k_max as usize + 1).is_none());

        let k = sched.k_max as usize + 1;
        let a = vec![vec![1.0_f64; k]];
        let b = vec![vec![1.0_f64]; k];
        assert!(
            ozaki2_optimal_q_gemm(&a, &b, OzakiAlphabet::Int8).is_none(),
            "K = k_max + 1 must decline the optimal-Q schedule, not risk a wrapped CRT product"
        );
    }

    #[test]
    fn ozaki_optimal_q_crt_matches_exact_integer_limb_product() {
        for &(m_rows, k_dim, n_cols) in &[(3usize, 17usize, 4usize), (5, 64, 3), (2, 129, 5)] {
            let (a, b) = ozaki2_test_matrices(m_rows, k_dim, n_cols);
            let (ints, vals) = ozaki2_test_exact_limb_product(&a, &b);
            for alphabet in [
                OzakiAlphabet::Fp4E2m1,
                OzakiAlphabet::Fp8E4m3,
                OzakiAlphabet::Int8,
            ] {
                let crt = ozaki2_optimal_q_crt(&a, &b, alphabet)
                    .unwrap_or_else(|| panic!("{alphabet:?} has no schedule for k={k_dim}"));
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        assert_eq!(
                            crt.integers[i][j], ints[i][j],
                            "{alphabet:?} {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             CRT {} != exact i128 limb product {}",
                            crt.integers[i][j], ints[i][j]
                        );
                    }
                }
                let c = ozaki2_optimal_q_gemm(&a, &b, alphabet).unwrap();
                for i in 0..m_rows {
                    for j in 0..n_cols {
                        assert_eq!(
                            c[i][j].to_bits(),
                            vals[i][j].to_bits(),
                            "{alphabet:?} {m_rows}x{k_dim}x{n_cols} cell ({i},{j}): \
                             f64 {} != exact-conversion reference {}",
                            c[i][j],
                            vals[i][j]
                        );
                    }
                }
            }
        }
    }

    /// Full five-step search over all three alphabets at the paper's four
    /// plotted K values.  This rebuilds every pool from scratch and is the
    /// expensive derivation that pins [`OZAKI_FP4_K14_SPECS`] and friends;
    /// run it with `--ignored` for the Table I evidence.
    #[test]
    #[ignore = "rebuilds the full search pools (~minutes); run with --ignored"]
    fn ozaki_optimal_q_reproduces_paper_table_i() {
        let ks = [1usize << 12, 1 << 14, 1 << 16, 1 << 18];
        let cases = [
            (OzakiAlphabet::Fp4E2m1, [58usize, 59, 61, 62]),
            (OzakiAlphabet::Fp8E4m3, [29, 30, 35, 49]),
            (OzakiAlphabet::Int8, [16, 16, 16, 18]),
        ];
        for (alphabet, want) in cases {
            for (idx, &k) in ks.iter().enumerate() {
                let t0 = std::time::Instant::now();
                let sched = ozaki_solve_optimal_q(alphabet, k)
                    .unwrap_or_else(|| panic!("{alphabet:?}: no schedule derived at k={k}"));
                eprintln!(
                    "{} K=2^{}: Q={} K_max={} P=2^{:.3} channels={} ({} ms)",
                    alphabet.name(),
                    (k as f64).log2(),
                    sched.q,
                    sched.k_max,
                    sched.log2_m_big(),
                    sched.channels.len(),
                    t0.elapsed().as_millis()
                );
                assert_eq!(
                    sched.q,
                    want[idx],
                    "{alphabet:?} K=2^{}: derived Q={} != paper {}",
                    (k as f64).log2(),
                    sched.q,
                    want[idx]
                );
                assert!(
                    k as u64 <= sched.k_max,
                    "{alphabet:?} K=2^{}: derived K_max {} does not cover K",
                    (k as f64).log2(),
                    sched.k_max
                );
                if k == 1 << 14 {
                    for ch in &sched.channels {
                        eprintln!(
                            "  {} m={} form={:?} radius={}",
                            alphabet.name(),
                            ch.modulus,
                            ch.form,
                            ch.radius
                        );
                    }
                }
            }
        }
        // The derived K = 2^14 schedules must be the pinned ones.
        for (alphabet, pinned) in [
            (OzakiAlphabet::Fp4E2m1, OZAKI_FP4_K14_SPECS),
            (OzakiAlphabet::Fp8E4m3, OZAKI_FP8_K14_SPECS),
            (OzakiAlphabet::Int8, OZAKI_INT8_K14_SPECS),
        ] {
            let sched = ozaki_solve_optimal_q(alphabet, 1 << 14).unwrap();
            let mut got = sched.moduli();
            got.sort_unstable();
            let mut want: Vec<i32> = pinned.iter().map(|&(m, _)| m).collect();
            want.sort_unstable();
            assert_eq!(got, want, "{alphabet:?}: derived K = 2^14 modulus set");
        }
    }

    /// The capability table is a runtime-reported support claim, so it must
    /// never name NVIDIA Pascal or `sm_61`: CUDA support is Turing (`sm_75`)
    /// and up. `ABRAS_SABOTAGE_PASCAL_CLAIM=1` reintroduces the retired entry
    /// and turns this test red.
    #[test]
    fn cuda_capability_table_never_claims_pascal_support() {
        let sabotage = matches!(
            std::env::var("ABRAS_SABOTAGE_PASCAL_CLAIM").ok().as_deref(),
            Some("1") | Some("true")
        );
        let mut caps: Vec<CudaArchCapability> = ALL_CUDA_ARCH_CAPABILITIES.to_vec();
        if sabotage {
            caps.push(CudaArchCapability {
                arch_name: "Pascal (GTX 1080 Ti / 1080)",
                sm_target: "sm_61",
                cc_range: "CC 6.1",
                supports_nvfp4: false,
                supports_fp8: false,
                supports_int8: true,
                supports_fp16: false,
                default_precision: CudaTensorPrecision::Int8,
                mma_summary: "IDP.4A.S8.S8 (__dp4a→S32)",
                non_gemm_summary: "sabotage entry",
            });
        }
        for cap in &caps {
            let claim = format!(
                "{} {} {} {}",
                cap.arch_name, cap.sm_target, cap.mma_summary, cap.non_gemm_summary
            );
            let lower = claim.to_ascii_lowercase();
            for banned in ["pascal", "sm_61", "dp4a", "idp.4a", "cc 6.1"] {
                assert!(
                    !lower.contains(banned),
                    "capability entry claims retired Pascal support: {claim}"
                );
            }
        }
        assert_eq!(
            caps.len(),
            6,
            "the capability table must name exactly the six Turing+ generations"
        );
        assert_eq!(caps[0].sm_target, "sm_120a");
        assert_eq!(caps[5].sm_target, "sm_75");
        // A pre-Turing device clamps to the supported floor instead of
        // reporting a Pascal capability profile.
        assert_eq!(arch_capability_for_cc(6, 1).sm_target, "sm_75");
        assert_eq!(arch_capability_for_cc(7, 5).sm_target, "sm_75");
        assert_eq!(arch_capability_for_cc(12, 0).sm_target, "sm_120a");
    }
}
