// Term-ordered spectral multiply-accumulate kernels for the Gardner non-uniform
// partitioned (NUPOLA) convolution engine.
//
// CPU reference (crates/abras-core/src/plus.rs, NupolaFloatLevel::push_partial_chunk /
// push_completed_block and NupolaNttLevel equivalents):
//
//     acc = 0
//     for term t in 0..n_terms:            // tail partitions, then partition 0
//         acc = acc + x[t] * h[t]          // f64: Complex::add(acc, Complex::mul(..))
//
// (NTT domain: acc = mod_add(acc, mod_mul(x[t], h[t])).
//
// Terms are packed by the caller as `x[t * nbins + k]`; one thread owns one bin and
// walks the terms in the same ascending order as the CPU loops, so every f64
// multiply/add and every field operation is applied in an identical sequence.
// Compiled with nvcc --fmad=false -Xcompiler -ffp-contract=off: __dmul_rn/__dadd_rn/
// __dsub_rn are explicit IEEE-754 round-to-nearest operations, never contracted.

#include <stdint.h>

extern "C" __global__ void abras_nupola_spectral_mac_f64(
    const double* __restrict__ x_re,
    const double* __restrict__ x_im,
    const double* __restrict__ h_re,
    const double* __restrict__ h_im,
    double* __restrict__ acc_re,
    double* __restrict__ acc_im,
    int nbins,
    int n_terms
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nbins) return;

    double ar = acc_re[k];
    double ai = acc_im[k];
    for (int t = 0; t < n_terms; ++t) {
        int64_t idx = (int64_t)t * (int64_t)nbins + (int64_t)k;
        double xr = x_re[idx];
        double xi = x_im[idx];
        double hr = h_re[idx];
        double hi = h_im[idx];
        // Complex::mul operand order: (xr*hr - xi*hi, xr*hi + xi*hr).
        double pr = __dsub_rn(__dmul_rn(xr, hr), __dmul_rn(xi, hi));
        double pi = __dadd_rn(__dmul_rn(xr, hi), __dmul_rn(xi, hr));
        ar = __dadd_rn(ar, pr);
        ai = __dadd_rn(ai, pi);
    }
    acc_re[k] = ar;
    acc_im[k] = ai;
}

// Exact Goldilocks modular reduction of a 128-bit product given as (lo, hi_all),
// `p` the field prime and `c64 = 2^64 mod p` (0xFFFFFFFF for p = 2^64 - 2^32 + 1).
//
// Identity (valid because c64 = 2^32 - 1): 2^96 = 2^32 * 2^64 == 2^32 * c64
// = 2^64 - 2^32 == c64 - 2^32 = -1 (mod p). Writing hi_all = mid + 2^32 * hi,
// x = lo + 2^64 * mid + 2^96 * hi == lo - hi + mid * c64 (mod p).
__device__ __forceinline__ unsigned long long abras_goldilocks_reduce128(
    unsigned long long lo,
    unsigned long long hi_all,
    unsigned long long p,
    unsigned long long c64
) {
    unsigned long long mid = hi_all & 0xFFFFFFFFull;
    unsigned long long hi = hi_all >> 32;

    // Step 1: (lo - hi) mod p.
    unsigned long long t = lo - hi;
    if (lo < hi) {
        t -= c64;
    }

    // Step 2: add mid * c64.
    unsigned long long mid_term = mid * c64;
    unsigned long long res = t + mid_term;
    if (res < t) {
        unsigned long long r2 = res + c64;
        res = (r2 < res) ? r2 + c64 : r2;
    }

    if (res >= p) {
        res -= p;
    }
    return res;
}

__device__ __forceinline__ unsigned long long abras_goldilocks_mul(
    unsigned long long a,
    unsigned long long b,
    unsigned long long p,
    unsigned long long c64
) {
    return abras_goldilocks_reduce128(a * b, __umul64hi(a, b), p, c64);
}

__device__ __forceinline__ unsigned long long abras_goldilocks_add(
    unsigned long long a,
    unsigned long long b,
    unsigned long long p,
    unsigned long long c64
) {
    unsigned long long s = a + b;
    if (s < a) {
        // Sum exceeded 2^64; the true sum minus p is `s + c64` (<= p).
        s += c64;
        if (s >= p) {
            s -= p;
        }
    } else if (s >= p) {
        s -= p;
    }
    return s;
}

extern "C" __global__ void abras_nupola_spectral_mac_ntt(
    const unsigned long long* __restrict__ x,
    const unsigned long long* __restrict__ h,
    unsigned long long* __restrict__ acc,
    int nbins,
    int n_terms,
    unsigned long long p,
    unsigned long long c64
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nbins) return;

    unsigned long long a = acc[k];
    for (int t = 0; t < n_terms; ++t) {
        int64_t idx = (int64_t)t * (int64_t)nbins + (int64_t)k;
        unsigned long long m = abras_goldilocks_mul(x[idx], h[idx], p, c64);
        a = abras_goldilocks_add(a, m, p, c64);
    }
    acc[k] = a;
}
