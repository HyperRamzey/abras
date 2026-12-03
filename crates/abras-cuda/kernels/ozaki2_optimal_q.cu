// Optimal-Q Ozaki-II pipeline (Mazumder, Calotoiu & Hoefler, "FP64 Is All You
// Want, INT8 Is All You Need, FP4/6/8 Is All You Have", arXiv:2609.37693).
//
// This file implements the paper's INT8 configuration end to end:
//   Q = 16 one-limb channels over the sixteen pairwise-coprime moduli <= 239,
//   radius 119, K_max = 151,647 (Section IV-B), reconstructed exactly with the
//   R > C (reduce-then-combine) epilogue of Section III-C and the 128-bit CRT
//   of Stage 4.
//
// Unlike ozaki2_blackwell_mma.cu, every schedule-dependent value is a runtime
// argument: the modulus list, its length, the CRT inverse / M/m tables and the
// per-channel GEMM weight.  The host builds them from the Rust implementation
// of the paper's search (abras-core/src/blackwell.rs), so the device runs the
// same optimal-Q schedule the search derives instead of a fixed 20-modulus set.
//
// Compiled with the same nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
// flags as the legacy pipeline; all integer stages are exact, the only FP
// scalings are IEEE-754 power-of-two __dmul_rn/__dadd_rn operations, and the
// final u128 -> f64 epilogue is one round-to-nearest-even conversion built
// from integer ops (abras_u128_to_f64_rn).

#include <stdint.h>

// ============================================================================
// Zero-FMA IEEE-754 power-of-two scaling & symmetric modular reduction helpers
// ============================================================================

__device__ __forceinline__ int32_t frexp_exp_f64(double x) {
    uint64_t bits = (uint64_t)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFULL;
    if (bits == 0ULL) return 0;
    int32_t raw_e = (int32_t)(bits >> 52);
    if (raw_e != 0) {
        return raw_e - 1022; // matches frexp(): x in [0.5, 1.0) * 2^exp
    }
    // Subnormal: normalize by 2^54 (zero FMA)
    double norm = __dmul_rn(__longlong_as_double((long long)bits), 18014398509481984.0);
    uint64_t nbits = (uint64_t)__double_as_longlong(norm) & 0x7FFFFFFFFFFFFFFFULL;
    return ((int32_t)(nbits >> 52) - 1022) - 54;
}

__device__ __forceinline__ double pow2_f64(int32_t exp) {
    // Valid for exp in [-1022, 1023]
    uint64_t bits = (uint64_t)(exp + 1023) << 52;
    return __longlong_as_double((long long)bits);
}

__device__ __forceinline__ double ldexp_zero_fma(double x, int32_t exp) {
    if (x == 0.0 || exp == 0) return x;
    while (exp > 1000) {
        x = __dmul_rn(x, pow2_f64(1000));
        exp -= 1000;
    }
    while (exp < -1000) {
        x = __dmul_rn(x, pow2_f64(-1000));
        exp += 1000;
    }
    return __dmul_rn(x, pow2_f64(exp));
}

// ============================================================================
// Exact unsigned 128-bit -> IEEE-754 f64 conversion (single RNE, zero FMA)
//
// `hi * 2^64 + lo` must round ONCE. The spliced form
// `__dadd_rn(__dmul_rn((double)hi, 2^64), (double)lo)` rounds hi and lo
// independently first, which is a double rounding and is 1 ULP away from the
// correctly-rounded u128 conversion on adversarial magnitudes (hi =
// 0x0020000000000001, lo = 1: the exact value 2^117 + 2^64 + 1 rounds up to
// 2^117 + 2^65, the spliced form returns 2^117). Here the top 53 significand
// bits are extracted with `__clzll` and integer shifts, the highest discarded
// bit is the guard, a sticky OR covers every lower bit, and the increment is
// round-to-nearest-even. Integer ops only — no FP arithmetic, no FMA.
// ============================================================================

__device__ __forceinline__ double abras_u128_to_f64_rn(
    unsigned long long hi, unsigned long long lo)
{
    if (hi == 0ULL) {
        // One correctly-rounded u64 -> f64 conversion (cvt.rn.f64.u64).
        return (double)lo;
    }
    int bl = 64 - __clzll((long long)hi);   // significant bits of hi, 1..64
    int s = bl + 11;                        // n - 53 with n = 64 + bl, 12..75
    unsigned long long sig;                 // top 53 bits of (hi, lo)
    if (s >= 64) {
        sig = hi >> (s - 64);
    } else {
        sig = (hi << (64 - s)) | (lo >> s);
    }
    int p = s - 1;                          // highest discarded bit
    unsigned long long guard;
    bool sticky;
    if (p >= 64) {
        guard = (hi >> (p - 64)) & 1ULL;
        sticky = ((hi & ((1ULL << (p - 64)) - 1ULL)) != 0ULL) || (lo != 0ULL);
    } else {
        guard = (lo >> p) & 1ULL;
        sticky = (lo & ((1ULL << p) - 1ULL)) != 0ULL;
    }
    if (guard != 0ULL && (sticky || (sig & 1ULL) != 0ULL)) {
        sig += 1ULL;
        if ((sig >> 53) != 0ULL) {          // carry out of bit 52
            sig >>= 1;
            s += 1;
        }
    }
    unsigned long long bits =
        ((unsigned long long)(s + 52 + 1023) << 52) | (sig & ((1ULL << 52) - 1ULL));
    return __longlong_as_double((long long)bits);
}

// Pre-fix epilogue, kept only for the probe kernel's discrimination leg. The
// host selects it with ABRAS_SABOTAGE_U128_F64_LEGACY=1; no production kernel
// calls it.
__device__ __forceinline__ double abras_u128_to_f64_legacy_double_round(
    unsigned long long hi, unsigned long long lo)
{
    return __dadd_rn(__dmul_rn((double)hi, 18446744073709551616.0), (double)lo);
}

// Test probe: converts host-supplied (hi, lo) pairs with the fixed or the
// legacy epilogue so the single-rounding parity test can be shown red under
// the sabotage switch.
extern "C" __global__ void abras_optq_u128_to_f64_probe(
    const unsigned long long* __restrict__ hi,
    const unsigned long long* __restrict__ lo,
    double* __restrict__ out,
    int n,
    int legacy)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = legacy ? abras_u128_to_f64_legacy_double_round(hi[i], lo[i])
                    : abras_u128_to_f64_rn(hi[i], lo[i]);
}

// Balanced residue in (-m/2, m/2] (an element of the INT8 alphabet for m <= 256).
__device__ __forceinline__ int8_t sym_mod_i64(int64_t v, int32_t m) {
    int64_t r = v % (int64_t)m;
    if (r < 0) r += (int64_t)m;
    if (r > (int64_t)(m >> 1)) r -= (int64_t)m;
    return (int8_t)r;
}

__device__ __forceinline__ int32_t pos_mod_i64(int64_t v, int32_t m) {
    int64_t r = v % (int64_t)m;
    if (r < 0) r += (int64_t)m;
    return (int32_t)r;
}

// ============================================================================
// Stage 1: FP64 scaling to a 53-bit integer grid, stored once (not per modulus)
//
// The legacy pipeline reduced the scaled row into all 20 residue planes inside
// Stage 1.  The optimal-Q pipeline stores the exact scaled integer q[row][k]
// once and lets each channel's pack kernel reduce modulo its own modulus; this
// keeps Stage 1 independent of the schedule length.
// ============================================================================

extern "C" __global__ void abras_optq_scale_reduce_a_f64(
    const double* __restrict__ a_f64, // [m * k] row-major
    int32_t* __restrict__ exp_a,      // [m] (0x7fffffff marks zero row)
    int64_t* __restrict__ q_out,      // [m * k] exact scaled integers
    int m,
    int k_dim,
    int shift_bits
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    const double* a_row = a_f64 + (size_t)row * (size_t)k_dim;
    int64_t* q_row = q_out + (size_t)row * (size_t)k_dim;
    double mx = 0.0;
    for (int k = 0; k < k_dim; ++k) {
        double v = fabs(a_row[k]);
        if (v > mx) mx = v;
    }

    if (mx == 0.0) {
        exp_a[row] = 0x7fffffff;
        for (int k = 0; k < k_dim; ++k) q_row[k] = 0;
        return;
    }

    int32_t ea = frexp_exp_f64(mx);
    exp_a[row] = ea;
    int32_t scale_exp = shift_bits - ea;
    for (int k = 0; k < k_dim; ++k) {
        q_row[k] = llrint(ldexp_zero_fma(a_row[k], scale_exp));
    }
}

// B is read column-wise from the row-major [k * n] operand and stored
// TRANSPOSED as q_b[col][k], ready for the .row.col MMA layouts.
extern "C" __global__ void abras_optq_scale_reduce_b_f64(
    const double* __restrict__ b_f64, // [k * n] row-major
    int32_t* __restrict__ exp_b,      // [n] (0x7fffffff marks zero col)
    int64_t* __restrict__ q_out,      // [n * k] transposed exact scaled integers
    int k_dim,
    int n,
    int shift_bits
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;

    int64_t* q_col = q_out + (size_t)col * (size_t)k_dim;
    double mx = 0.0;
    for (int k = 0; k < k_dim; ++k) {
        double v = fabs(b_f64[(size_t)k * (size_t)n + (size_t)col]);
        if (v > mx) mx = v;
    }

    if (mx == 0.0) {
        exp_b[col] = 0x7fffffff;
        for (int k = 0; k < k_dim; ++k) q_col[k] = 0;
        return;
    }

    int32_t eb = frexp_exp_f64(mx);
    exp_b[col] = eb;
    int32_t scale_exp = shift_bits - eb;
    for (int k = 0; k < k_dim; ++k) {
        q_col[k] = llrint(ldexp_zero_fma(b_f64[(size_t)k * (size_t)n + (size_t)col], scale_exp));
    }
}

// ============================================================================
// Stage 2: INT8 one-limb packing
//
// Channel `ch` has one plane; its digit is the balanced residue of q modulo
// moduli[ch], which is exactly the minimum-magnitude INT8 value congruent to
// q (the alphabet is the full two's-complement range, so every class of every
// modulus <= 256 is covered).  plane_off[] locates each channel's plane in the
// shared packed buffer.
// ============================================================================

extern "C" __global__ void abras_optq_pack_int8(
    const int64_t* __restrict__ q,           // [rows * k_dim]
    const int32_t* __restrict__ moduli,      // [nch]
    const int32_t* __restrict__ plane_off,   // [nch]
    uint32_t* __restrict__ out_i8,           // [planes * rows_pad * (k_pad / 4)]
    int rows,
    int k_dim,
    int rows_pad,
    int k_pad,
    int nch
) {
    int k_word = blockIdx.x * blockDim.x + threadIdx.x;
    int row    = blockIdx.y * blockDim.y + threadIdx.y;
    int ch     = blockIdx.z;
    int k_words = k_pad >> 2;
    if (row >= rows_pad || k_word >= k_words || ch >= nch) return;

    uint32_t w = 0u;
    if (row < rows) {
        const int64_t* src_row = q + (size_t)row * (size_t)k_dim;
        int32_t m = moduli[ch];
        int k_base = k_word << 2;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int k = k_base + s;
            if (k < k_dim) {
                uint32_t byte_val = (uint32_t)(uint8_t)sym_mod_i64(src_row[k], m);
                w |= (byte_val << (s * 8));
            }
        }
    }
    size_t dst_idx = ((size_t)plane_off[ch] * (size_t)rows_pad + (size_t)row) * (size_t)k_words
                   + (size_t)k_word;
    out_i8[dst_idx] = w;
}

// ============================================================================
// Stage 2b: FP8 E4M3 packing (one-limb and two-limb Toom/schoolbook channels)
//
// A channel's digit for class r = q mod m is read from its per-class LUT
// (lut0/lut1, built on the host from the paper's encoder choice).  Plane 0
// holds limb 0, plane 1 limb 1, and plane 2 the Toom sum limb0 + limb1.  The
// E4M3 byte is looked up in code_lut (exact integer encodings only).
// ============================================================================

extern "C" __global__ void abras_optq_pack_fp8(
    const int64_t* __restrict__ q,           // [rows * k_dim]
    const int32_t* __restrict__ moduli,      // [nch]
    const int32_t* __restrict__ lut_off,     // [nch + 1] cumulative modulus
    const int8_t* __restrict__ lut0,         // [lut_off[nch]] limb-0 digits per class
    const int8_t* __restrict__ lut1,         // [lut_off[nch]] limb-1 digits per class
    const int32_t* __restrict__ plane_ch,    // [nplanes]
    const int32_t* __restrict__ plane_idx,   // [nplanes] 0, 1 or 2
    const uint8_t* __restrict__ code_lut,    // [256] value + 128 -> E4M3 byte
    uint32_t* __restrict__ out_fp8,          // [nplanes * rows_pad * (k_pad / 4)]
    int rows,
    int k_dim,
    int rows_pad,
    int k_pad,
    int nplanes
) {
    int k_word = blockIdx.x * blockDim.x + threadIdx.x;
    int row    = blockIdx.y * blockDim.y + threadIdx.y;
    int pz     = blockIdx.z;
    int k_words = k_pad >> 2;
    if (row >= rows_pad || k_word >= k_words || pz >= nplanes) return;

    uint32_t w = 0u;
    if (row < rows) {
        const int64_t* src_row = q + (size_t)row * (size_t)k_dim;
        int ch = plane_ch[pz];
        int plane = plane_idx[pz];
        int m = moduli[ch];
        int lut_base = lut_off[ch];
        int k_base = k_word << 2;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int k = k_base + s;
            if (k < k_dim) {
                int idx = lut_base + pos_mod_i64(src_row[k], m);
                int v = (plane == 0) ? (int)lut0[idx]
                      : (plane == 1) ? (int)lut1[idx]
                                     : (int)lut0[idx] + (int)lut1[idx];
                w |= ((uint32_t)code_lut[v + 128] << (s * 8));
            }
        }
    }
    size_t dst_idx = ((size_t)pz * (size_t)rows_pad + (size_t)row) * (size_t)k_words
                   + (size_t)k_word;
    out_fp8[dst_idx] = w;
}

// ============================================================================
// Stage 3: INT8 Tensor Core residue GEMM with the R > C epilogue
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_int8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
__device__ __forceinline__ void mma_int8_m8n8k16(
    int32_t& d0, int32_t& d1,
    uint32_t a0, uint32_t b0,
    int32_t c0, int32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1)
    );
}
#endif

// Launch: blockDim = (128, 1, 1), gridDim = (ceil(n/32), ceil(m/32), nch).
// One channel per blockIdx.z; the channel's rank-1 product is scaled by
// weights[ch] modulo moduli[ch] in the epilogue (R > C: reduce the exact
// integer dot product first, then combine).
extern "C" __global__ void abras_optq_int8_mma_residue_gemm(
    const uint32_t* __restrict__ a_i8,      // [planes * m_pad * (k_pad / 4)]
    const uint32_t* __restrict__ b_i8,      // [planes * n_pad * (k_pad / 4)]
    const int32_t* __restrict__ moduli,     // [nch]
    const int32_t* __restrict__ weights,    // [nch]
    const int32_t* __restrict__ plane_off,  // [nch]
    int32_t* __restrict__ c_mod,            // [nch * m * n]
    int m,
    int n,
    int m_pad,
    int n_pad,
    int k_pad,
    int nch
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    int ch = blockIdx.z;
    if (ch >= nch) return;
    int tile_m = blockIdx.y * 32;
    int tile_n = blockIdx.x * 32;
    int tid = threadIdx.x;

    int k_words = k_pad >> 2;
    int k_tiles = k_pad >> 5; // 32 INT8 elements = 8 uint32 words per K-tile
    int32_t modulus = moduli[ch];
    int32_t weight = weights[ch];
    size_t plane = (size_t)plane_off[ch];

    const uint32_t* a_base = a_i8 + plane * (size_t)m_pad * (size_t)k_words;
    const uint32_t* b_base = b_i8 + plane * (size_t)n_pad * (size_t)k_words;

    // Bank-conflict-free shared-memory tiles: 32 rows x 8 uint32 words (2.3 KB per CTA)
    __shared__ uint32_t sm_a[32][9];
    __shared__ uint32_t sm_b[32][9];

    // Tensor Core path (Turing sm_75 IMMA.8816, Ampere+ IMMA.16832):
    // 4 warps arranged 2x2 over 32x32; each warp computes 16x16 (2 N-subtiles of 8).
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tidg = lane & 3;
    int wm = (warp_id >> 1) * 16;
    int wn = (warp_id & 1) * 16;

    int64_t tot[2][4] = {{0,0,0,0},{0,0,0,0}};

    // Flush s32 accumulator into int64 every 1024 K-tiles (K = 32,768;
    // max |sum| <= 32,768 * 119^2 = 4.64e8 < 2^31; 5.29e8 at the radius-127
    // search cap).
    for (int kt_outer = 0; kt_outer < k_tiles; kt_outer += 1024) {
        int kt_end = kt_outer + 1024;
        if (kt_end > k_tiles) kt_end = k_tiles;

        int32_t acc[2][4] = {{0,0,0,0},{0,0,0,0}};
        for (int kt = kt_outer; kt < kt_end; ++kt) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int idx = tid + u * 128;
                int r_s = idx >> 3;
                int w_s = idx & 7;
                sm_a[r_s][w_s] = a_base[(size_t)(tile_m + r_s) * (size_t)k_words + (size_t)(kt * 8 + w_s)];
                sm_b[r_s][w_s] = b_base[(size_t)(tile_n + r_s) * (size_t)k_words + (size_t)(kt * 8 + w_s)];
            }
            __syncthreads();

            int ar0 = wm + group_id;
            int ar1 = ar0 + 8;
            uint32_t a0 = sm_a[ar0][tidg];
            uint32_t a1 = sm_a[ar1][tidg];
            uint32_t a2 = sm_a[ar0][tidg + 4];
            uint32_t a3 = sm_a[ar1][tidg + 4];

            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int bc = wn + ns * 8 + group_id;
                uint32_t b0 = sm_b[bc][tidg];
                uint32_t b1 = sm_b[bc][tidg + 4];
#if (__CUDA_ARCH__ >= 800)
                mma_int8_m16n8k32(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3],
                                  a0, a1, a2, a3, b0, b1,
                                  acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3]);
#else
                // Turing sm_75: 2x along M (ar0, ar1) x 2x along K (kw0, kw1) using m8n8k16
                mma_int8_m8n8k16(acc[ns][0], acc[ns][1], a0, b0, acc[ns][0], acc[ns][1]);
                mma_int8_m8n8k16(acc[ns][0], acc[ns][1], a2, b1, acc[ns][0], acc[ns][1]);
                mma_int8_m8n8k16(acc[ns][2], acc[ns][3], a1, b0, acc[ns][2], acc[ns][3]);
                mma_int8_m8n8k16(acc[ns][2], acc[ns][3], a3, b1, acc[ns][2], acc[ns][3]);
#endif
            }
            __syncthreads();
        }
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) tot[ns][v] += (int64_t)acc[ns][v];
        }
    }

    int32_t* c_plane = c_mod + (size_t)ch * (size_t)m * (size_t)n;
    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int out_r = tile_m + wm + group_id + 8 * (v >> 1);
            int out_c = tile_n + wn + ns * 8 + 2 * tidg + (v & 1);
            if (out_r < m && out_c < n) {
                int64_t residue = pos_mod_i64(tot[ns][v], modulus);
                c_plane[(size_t)out_r * (size_t)n + (size_t)out_c] =
                    pos_mod_i64(residue * (int64_t)weight, modulus);
            }
        }
    }
#else
    (void)a_i8; (void)b_i8; (void)moduli; (void)weights; (void)plane_off; (void)c_mod;
    (void)m; (void)n; (void)m_pad; (void)n_pad; (void)k_pad; (void)nch;
#endif
}

// ============================================================================
// Stage 3b: FP8 E4M3 MMA (sm_89+), one warp per 16x8 tile, one full K pass per
// channel product.  A channel has rank 1 (one-limb), 2 (schoolbook on the sum
// plane) or 3 (Toom), so the product descriptors are runtime data:
//   (plane_off[ch] + prod_a[t], plane_off[ch] + prod_b[t], prod_w[t]).
// The weighted residues are combined with the R > C epilogue.
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
#endif

// Launch: blockDim = (32, 1, 1), gridDim = (ceil(n/8), ceil(m/16), nch).
extern "C" __global__ void abras_optq_fp8_mma_residue_gemm(
    const uint32_t* __restrict__ a_fp8,    // [planes * m_pad * (k_pad / 4)]
    const uint32_t* __restrict__ b_fp8,    // [planes * n_pad * (k_pad / 4)]
    const int32_t* __restrict__ moduli,    // [nch]
    const int32_t* __restrict__ plane_off, // [nch + 1]
    const int32_t* __restrict__ prod_start,// [nch + 1]
    const int32_t* __restrict__ prod_a,    // [nprod]
    const int32_t* __restrict__ prod_b,    // [nprod]
    const int32_t* __restrict__ prod_w,    // [nprod]
    int32_t* __restrict__ c_mod,           // [nch * m * n]
    int m,
    int n,
    int m_pad,
    int n_pad,
    int k_pad,
    int nch
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    int ch = blockIdx.z;
    if (ch >= nch) return;
    int tile_m = blockIdx.y * 16;
    int tile_n = blockIdx.x * 8;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tidg = lane & 3;

    int k_words = k_pad >> 2;
    int k_tiles = k_pad >> 5;
    int32_t modulus = moduli[ch];

    int row0 = tile_m + group_id;
    int row1 = row0 + 8;
    int col_b = tile_n + group_id;

    int64_t residue[4] = {0, 0, 0, 0};
    for (int t = prod_start[ch]; t < prod_start[ch + 1]; ++t) {
        const uint32_t* a_base =
            a_fp8 + (size_t)(plane_off[ch] + prod_a[t]) * (size_t)m_pad * (size_t)k_words;
        const uint32_t* b_base =
            b_fp8 + (size_t)(plane_off[ch] + prod_b[t]) * (size_t)n_pad * (size_t)k_words;
        int64_t weight = (int64_t)prod_w[t];
        int64_t total[4] = {0, 0, 0, 0};

        // Flush every 512 K-tiles of 32 (K = 16,384; max |sum| = 16,384 * 32^2
        // = 16,777,216 = 2^24 exactly, the last exact FP32 integer).
        for (int kt_outer = 0; kt_outer < k_tiles; kt_outer += 512) {
            int kt_end = kt_outer + 512;
            if (kt_end > k_tiles) kt_end = k_tiles;
            float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kt = kt_outer; kt < kt_end; ++kt) {
                int kw0 = kt * 8 + tidg;
                int kw1 = kw0 + 4;
                uint32_t a0 = a_base[(size_t)row0 * (size_t)k_words + (size_t)kw0];
                uint32_t a1 = a_base[(size_t)row1 * (size_t)k_words + (size_t)kw0];
                uint32_t a2 = a_base[(size_t)row0 * (size_t)k_words + (size_t)kw1];
                uint32_t a3 = a_base[(size_t)row1 * (size_t)k_words + (size_t)kw1];
                uint32_t b0 = b_base[(size_t)col_b * (size_t)k_words + (size_t)kw0];
                uint32_t b1 = b_base[(size_t)col_b * (size_t)k_words + (size_t)kw1];
                mma_fp8_m16n8k32(p[0], p[1], p[2], p[3],
                                 a0, a1, a2, a3, b0, b1,
                                 p[0], p[1], p[2], p[3]);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) total[v] += llrintf(p[v]);
        }
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            residue[v] = (residue[v] + weight * pos_mod_i64(total[v], modulus))
                       % (int64_t)modulus;
        }
    }

    int32_t* c_plane = c_mod + (size_t)ch * (size_t)m * (size_t)n;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int out_r = tile_m + group_id + 8 * (v >> 1);
        int out_c = tile_n + 2 * tidg + (v & 1);
        if (out_r < m && out_c < n) {
            c_plane[(size_t)out_r * (size_t)n + (size_t)out_c] =
                pos_mod_i64(residue[v], modulus);
        }
    }
#else
    (void)a_fp8; (void)b_fp8; (void)moduli; (void)plane_off; (void)prod_start;
    (void)prod_a; (void)prod_b; (void)prod_w; (void)c_mod;
    (void)m; (void)n; (void)m_pad; (void)n_pad; (void)k_pad; (void)nch;
#endif
}

// ============================================================================
// Stage 3c: FP4 E2M1 MMA (sm_120a, m16n8k64 block scale, scale_vec::4X, ue4m3),
// one warp per 16x8 tile, one full K pass per channel product.
//
// The hardware E2M1 code for a paper digit v is the code whose value is v/2
// (0x1 = 0.5 ... 0x7 = 6.0), and every 16-element K block carries the UE4M3
// block scale 2.0 (0x40).  The product the tensor core forms is therefore
// (v_a/2 * 2.0) * (v_b/2 * 2.0) = v_a * v_b, exactly the integer digit
// product the CPU executor reduces.  No per-block scale data is needed
// because the scale is 2.0 for every block, so the kernel passes the
// constant register directly instead of reading a scale buffer.
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__))
__device__ __forceinline__ void mma_fp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
}
#endif

// Packs residues [rows * k_dim] into E2M1 nibbles, 8 nibbles per word.
extern "C" __global__ void abras_optq_pack_fp4(
    const int64_t* __restrict__ q,           // [rows * k_dim]
    const int32_t* __restrict__ moduli,      // [nch]
    const int32_t* __restrict__ lut_off,     // [nch + 1] cumulative modulus
    const int8_t* __restrict__ lut0,         // [lut_off[nch]] limb-0 digits
    const int8_t* __restrict__ lut1,         // [lut_off[nch]] limb-1 digits
    const int32_t* __restrict__ plane_ch,    // [nplanes]
    const int32_t* __restrict__ plane_idx,   // [nplanes] 0, 1 or 2
    const uint8_t* __restrict__ code_lut,    // [256] value + 128 -> E2M1 nibble
    uint32_t* __restrict__ out_fp4,          // [nplanes * rows_pad * (k_pad / 8)]
    int rows,
    int k_dim,
    int rows_pad,
    int k_pad,
    int nplanes
) {
    int k_word = blockIdx.x * blockDim.x + threadIdx.x;
    int row    = blockIdx.y * blockDim.y + threadIdx.y;
    int pz     = blockIdx.z;
    int k_words = k_pad >> 3;
    if (row >= rows_pad || k_word >= k_words || pz >= nplanes) return;

    uint32_t w = 0u;
    if (row < rows) {
        const int64_t* src_row = q + (size_t)row * (size_t)k_dim;
        int ch = plane_ch[pz];
        int plane = plane_idx[pz];
        int m = moduli[ch];
        int lut_base = lut_off[ch];
        int k_base = k_word << 3;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int k = k_base + s;
            if (k < k_dim) {
                int idx = lut_base + pos_mod_i64(src_row[k], m);
                int v = (plane == 0) ? (int)lut0[idx]
                      : (plane == 1) ? (int)lut1[idx]
                                     : (int)lut0[idx] + (int)lut1[idx];
                w |= ((uint32_t)(code_lut[v + 128] & 0xF) << (s * 4));
            }
        }
    }
    size_t dst_idx = ((size_t)pz * (size_t)rows_pad + (size_t)row) * (size_t)k_words
                   + (size_t)k_word;
    out_fp4[dst_idx] = w;
}

// Launch: blockDim = (32, 1, 1), gridDim = (ceil(n/8), ceil(m/16), nch).
extern "C" __global__ void abras_optq_fp4_mma_residue_gemm(
    const uint32_t* __restrict__ a_fp4,    // [planes * m_pad * (k_pad / 8)]
    const uint32_t* __restrict__ b_fp4,    // [planes * n_pad * (k_pad / 8)]
    const int32_t* __restrict__ moduli,    // [nch]
    const int32_t* __restrict__ plane_off, // [nch + 1]
    const int32_t* __restrict__ prod_start,// [nch + 1]
    const int32_t* __restrict__ prod_a,    // [nprod]
    const int32_t* __restrict__ prod_b,    // [nprod]
    const int32_t* __restrict__ prod_w,    // [nprod]
    int32_t* __restrict__ c_mod,           // [nch * m * n]
    int m,
    int n,
    int m_pad,
    int n_pad,
    int k_pad,
    int nch
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__))
    int ch = blockIdx.z;
    if (ch >= nch) return;
    int tile_m = blockIdx.y * 16;
    int tile_n = blockIdx.x * 8;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tidg = lane & 3;

    int k_words = k_pad >> 3;
    int k_tiles = k_pad >> 6;
    int32_t modulus = moduli[ch];

    int row0 = tile_m + group_id;
    int row1 = row0 + 8;
    int col_b = tile_n + group_id;
    const uint32_t sf2 = 0x40404040u; // UE4M3 2.0 in all four 16-element blocks

    int64_t residue[4] = {0, 0, 0, 0};
    for (int t = prod_start[ch]; t < prod_start[ch + 1]; ++t) {
        const uint32_t* a_base =
            a_fp4 + (size_t)(plane_off[ch] + prod_a[t]) * (size_t)m_pad * (size_t)k_words;
        const uint32_t* b_base =
            b_fp4 + (size_t)(plane_off[ch] + prod_b[t]) * (size_t)n_pad * (size_t)k_words;
        int64_t weight = (int64_t)prod_w[t];
        int64_t total[4] = {0, 0, 0, 0};

        // Flush every 512 K-tiles of 64 (K = 32,768; max |sum| <= 512*64*144 = 4,718,592 < 2^24).
        for (int kt_outer = 0; kt_outer < k_tiles; kt_outer += 512) {
            int kt_end = kt_outer + 512;
            if (kt_end > k_tiles) kt_end = k_tiles;
            float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kt = kt_outer; kt < kt_end; ++kt) {
                int kw0 = kt * 8 + tidg;
                int kw1 = kw0 + 4;
                uint32_t a0 = a_base[(size_t)row0 * (size_t)k_words + (size_t)kw0];
                uint32_t a1 = a_base[(size_t)row1 * (size_t)k_words + (size_t)kw0];
                uint32_t a2 = a_base[(size_t)row0 * (size_t)k_words + (size_t)kw1];
                uint32_t a3 = a_base[(size_t)row1 * (size_t)k_words + (size_t)kw1];
                uint32_t b0 = b_base[(size_t)col_b * (size_t)k_words + (size_t)kw0];
                uint32_t b1 = b_base[(size_t)col_b * (size_t)k_words + (size_t)kw1];
                mma_fp4_m16n8k64(p[0], p[1], p[2], p[3],
                                 a0, a1, a2, a3, b0, b1,
                                 p[0], p[1], p[2], p[3], sf2, sf2);
            }
            #pragma unroll
            for (int v = 0; v < 4; ++v) total[v] += llrintf(p[v]);
        }
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            residue[v] = (residue[v] + weight * pos_mod_i64(total[v], modulus))
                       % (int64_t)modulus;
        }
    }

    int32_t* c_plane = c_mod + (size_t)ch * (size_t)m * (size_t)n;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int out_r = tile_m + group_id + 8 * (v >> 1);
        int out_c = tile_n + 2 * tidg + (v & 1);
        if (out_r < m && out_c < n) {
            c_plane[(size_t)out_r * (size_t)n + (size_t)out_c] =
                pos_mod_i64(residue[v], modulus);
        }
    }
#else
    (void)a_fp4; (void)b_fp4; (void)moduli; (void)plane_off; (void)prod_start;
    (void)prod_a; (void)prod_b; (void)prod_w; (void)c_mod;
    (void)m; (void)n; (void)m_pad; (void)n_pad; (void)k_pad; (void)nch;
#endif
}

// ============================================================================
// Stage 4: Exact 128-bit integer CRT reconstruction -> IEEE-754 FP64 (zero-FMA)
//
// Runtime M_BIG = prod(moduli), M_HALF = M_BIG / 2, and per-channel
// crt_inv[ch] = (M_BIG / m_ch)^{-1} mod m_ch, m_div[ch] = M_BIG / m_ch.
// ============================================================================

extern "C" __global__ void abras_optq_crt_reconstruct_u128_f64(
    const int32_t* __restrict__ c_mod,   // [nch * m * n] residues in [0, m_ch - 1]
    const int32_t* __restrict__ exp_a,   // [m] (0x7fffffff marks zero row)
    const int32_t* __restrict__ exp_b,   // [n] (0x7fffffff marks zero col)
    double* __restrict__ out_f64,        // [m * n]
    int m,
    int n,
    int shift_bits,
    int nch,
    const int32_t* __restrict__ moduli,      // [nch]
    const uint32_t* __restrict__ crt_inv,    // [nch]
    const uint64_t* __restrict__ mdiv_lo,    // [nch]
    const uint64_t* __restrict__ mdiv_hi,    // [nch]
    uint64_t mbig_lo,
    uint64_t mbig_hi,
    uint64_t mhalf_lo,
    uint64_t mhalf_hi
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;

    size_t idx = (size_t)row * (size_t)n + (size_t)col;
    int32_t ea = exp_a[row];
    int32_t eb = exp_b[col];
    if (ea == 0x7fffffff || eb == 0x7fffffff) {
        out_f64[idx] = 0.0;
        return;
    }

    const unsigned __int128 m_big  = ((unsigned __int128)mbig_hi << 64) | (unsigned __int128)mbig_lo;
    const unsigned __int128 m_half = ((unsigned __int128)mhalf_hi << 64) | (unsigned __int128)mhalf_lo;
    size_t plane_stride = (size_t)m * (size_t)n;

    // Exact 128-bit integer CRT accumulation: term < M_BIG < 2^125, acc + term < 2*M_BIG < 2^126 << 2^128.
    unsigned __int128 acc = 0;
    for (int ch = 0; ch < nch; ++ch) {
        uint32_t r = (uint32_t)c_mod[(size_t)ch * plane_stride + idx];
        uint32_t mod = (uint32_t)moduli[ch];
        // Widen the residue multiply: r, inv < mod, and the MP plan constructor
        // accepts any i32 modulus, so `r * inv` can exceed 32 bits (e.g. at
        // mod = 65537 with r = inv = 65536 the u32 product wraps to 0 while the
        // exact residue is 1). The 64-bit product fits in 62 bits, so the
        // residue is exact for every accepted modulus. The pinned schedules
        // stay far below this (INT8 <= 239, FP8/FP4 <= 1201).
        uint32_t t = (uint32_t)(((uint64_t)r * (uint64_t)crt_inv[ch]) % mod);
        unsigned __int128 m_div = ((unsigned __int128)mdiv_hi[ch] << 64) | (unsigned __int128)mdiv_lo[ch];
        unsigned __int128 term = (unsigned __int128)t * m_div;
        acc += term;
        if (acc >= m_big) acc -= m_big;
    }

    bool neg = acc > m_half;
    unsigned __int128 mag = neg ? (m_big - acc) : acc;
    uint64_t hi = (uint64_t)(mag >> 64);
    uint64_t lo = (uint64_t)mag;

    // Single round-to-nearest-even u128 -> f64 conversion (zero FMA). The
    // spliced `hi * 2^64 + lo` form double-rounds and is 1 ULP off on
    // adversarial 128-bit magnitudes; see abras_u128_to_f64_rn.
    double val = abras_u128_to_f64_rn(hi, lo);
    if (neg) val = -val;

    out_f64[idx] = ldexp_zero_fma(val, ea + eb - 2 * shift_bits);
}
