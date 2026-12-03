// Per-bin PAE routing matrix for the 7.1.4 and 9.1.6 speaker beds.
//
// CPU reference (crates/abras-core/src/upmix.rs):
//   `route_bin_exact`     — 7.1.4: out[0..11] =
//                           FL FR FC BL BR SL SR TFL TFR TBL TBR
//   `route_bin_exact_916` — 9.1.6: out[0..15] =
//                           FL FR FC BL BR FLC FRC SL SR TFL TFR TBL TBR TFC TBC
//
// Thread mapping: one thread owns one (bed, bin) output pair. `blockIdx.y` is
// the bed and `blockIdx.x * blockDim.x + threadIdx.x` is the bin, so both the
// interleaved pae loads (one 16-byte `double2` per component per bin) and the
// interleaved output stores are coalesced across a warp.
//
// Numerics: every gain is replayed in the same IEEE operation and the same
// accumulation order as the CPU. The three scalars the CPU evaluates once per
// call (`FRAC_1_SQRT_2`, `1.0 / FRAC_1_SQRT_2`, `wide / FRAC_1_SQRT_2`) are
// precomputed on the host with the identical IEEE division (note: the host's
// `1.0 / FRAC_1_SQRT_2` is 0x3ff6a09e667f3bcc, not `SQRT_2`), so the kernel
// contains only ordered adds, subtracts and multiplies. That keeps it zero-FMA
// at both the PTX and SASS level with no IEEE div/sqrt expansion to excuse.
//
// The PAE primary/ambient split itself is `upmix_pae.cu`; this kernel is the
// routing stage that consumes its output.

#include <cuda_runtime.h>

struct abras_c64 {
    double re;
    double im;
};

__device__ __forceinline__ struct abras_c64 abras_c64_add(struct abras_c64 a,
                                                          struct abras_c64 b) {
    struct abras_c64 r;
    r.re = __dadd_rn(a.re, b.re);
    r.im = __dadd_rn(a.im, b.im);
    return r;
}

__device__ __forceinline__ struct abras_c64 abras_c64_sub(struct abras_c64 a,
                                                          struct abras_c64 b) {
    struct abras_c64 r;
    r.re = __dsub_rn(a.re, b.re);
    r.im = __dsub_rn(a.im, b.im);
    return r;
}

__device__ __forceinline__ struct abras_c64 abras_c64_scale(struct abras_c64 a,
                                                            double s) {
    struct abras_c64 r;
    r.re = __dmul_rn(a.re, s);
    r.im = __dmul_rn(a.im, s);
    return r;
}

__device__ __forceinline__ struct abras_c64 abras_c64_zero(void) {
    struct abras_c64 r;
    r.re = 0.0;
    r.im = 0.0;
    return r;
}

// One bin of an interleaved [re, im] complex plane: a 16-byte vector load whose
// per-lane addresses are consecutive, i.e. fully coalesced across a warp.
__device__ __forceinline__ struct abras_c64 abras_c64_load(
    const double* __restrict__ p, int k) {
    const double2 v = *reinterpret_cast<const double2*>(p + 2 * (size_t)k);
    struct abras_c64 r;
    r.re = v.x;
    r.im = v.y;
    return r;
}

// `out` is bed-major complex data: out[(bed * nb + k) * 2 + {0,1}] = {re, im}.
__device__ __forceinline__ void abras_c64_store(double* __restrict__ out, int bed,
                                                int k, int nb,
                                                struct abras_c64 v) {
    double2* p =
        reinterpret_cast<double2*>(out + 2 * ((size_t)bed * (size_t)nb + (size_t)k));
    double2 r;
    r.x = v.re;
    r.y = v.im;
    *p = r;
}

extern "C" __global__ void abras_pae_upmix_bins(
    const double* __restrict__ p_l,      // [2*nb] interleaved re,im
    const double* __restrict__ p_r,      // [2*nb] interleaved re,im
    const double* __restrict__ a_l,      // [2*nb] interleaved re,im
    const double* __restrict__ a_r,      // [2*nb] interleaved re,im
    const double* __restrict__ kappa,    // [nb]
    const double* __restrict__ w_left,   // [4*nb] per bin: SL BL TFL TBL
    const double* __restrict__ w_right,  // [4*nb] per bin: SR BR TFR TBR
    double* __restrict__ out,            // [n_beds*2*nb] bed-major complex
    int nb,
    int n_beds,
    int layout,  // 0 = 7.1.4, 1 = 9.1.6
    double inv_sqrt2,   // FRAC_1_SQRT_2
    double ambient_g,   // 1.0 / FRAC_1_SQRT_2
    double wide_scale   // wide / FRAC_1_SQRT_2
) {
    const int bed = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (bed >= n_beds || k >= nb) return;

    const struct abras_c64 pl = abras_c64_load(p_l, k);
    const struct abras_c64 pr = abras_c64_load(p_r, k);
    const struct abras_c64 al = abras_c64_load(a_l, k);
    const struct abras_c64 ar = abras_c64_load(a_r, k);
    const double kap = kappa[k];
    // 4 doubles per side as two coalesced 16-byte vector loads.
    const double2 wl01 =
        *reinterpret_cast<const double2*>(w_left + 4 * (size_t)k);
    const double2 wl23 =
        *reinterpret_cast<const double2*>(w_left + 4 * (size_t)k + 2);
    const double2 wr01 =
        *reinterpret_cast<const double2*>(w_right + 4 * (size_t)k);
    const double2 wr23 =
        *reinterpret_cast<const double2*>(w_right + 4 * (size_t)k + 2);

    // Common prefix of `route_bin_exact` / `route_bin_exact_916`:
    //   fc   = (p_l + p_r) * (kappa * inv_sqrt2)
    //   fl   = p_l - fc * inv_sqrt2 - (p_l * wide_scale) * inv_sqrt2
    //   fr   = p_r - fc * inv_sqrt2 - (p_r * wide_scale) * inv_sqrt2
    const double k_scale = __dmul_rn(kap, inv_sqrt2);
    const struct abras_c64 fc =
        abras_c64_scale(abras_c64_add(pl, pr), k_scale);
    const struct abras_c64 fc_s = abras_c64_scale(fc, inv_sqrt2);
    const struct abras_c64 sl_p = abras_c64_scale(pl, wide_scale);
    const struct abras_c64 sr_p = abras_c64_scale(pr, wide_scale);
    const struct abras_c64 fl = abras_c64_sub(
        abras_c64_sub(pl, fc_s), abras_c64_scale(sl_p, inv_sqrt2));
    const struct abras_c64 fr = abras_c64_sub(
        abras_c64_sub(pr, fc_s), abras_c64_scale(sr_p, inv_sqrt2));

    // Ambient route gain g_m = W_m / d_m with d_m = 1/sqrt(2), in CPU order:
    // the weight product is one rounded multiply, then the complex scale.
    const double wl0 = __dmul_rn(wl01.x, ambient_g);
    const double wl1 = __dmul_rn(wl01.y, ambient_g);
    const double wl2 = __dmul_rn(wl23.x, ambient_g);
    const double wl3 = __dmul_rn(wl23.y, ambient_g);
    const double wr0 = __dmul_rn(wr01.x, ambient_g);
    const double wr1 = __dmul_rn(wr01.y, ambient_g);
    const double wr2 = __dmul_rn(wr23.x, ambient_g);
    const double wr3 = __dmul_rn(wr23.y, ambient_g);

    struct abras_c64 v;
    if (layout == 0) {
        switch (bed) {
            case 0:
                v = fl;
                break;
            case 1:
                v = fr;
                break;
            case 2:
                v = fc;
                break;
            case 3:  // BL
                v = abras_c64_scale(al, wl1);
                break;
            case 4:  // BR
                v = abras_c64_scale(ar, wr1);
                break;
            case 5:  // SL = a_l * (w0 * g) + primary side send
                v = abras_c64_add(abras_c64_scale(al, wl0), sl_p);
                break;
            case 6:  // SR = a_r * (w0 * g) + primary side send
                v = abras_c64_add(abras_c64_scale(ar, wr0), sr_p);
                break;
            case 7:  // TFL
                v = abras_c64_scale(al, wl2);
                break;
            case 8:  // TFR
                v = abras_c64_scale(ar, wr2);
                break;
            case 9:  // TBL
                v = abras_c64_scale(al, wl3);
                break;
            case 10:  // TBR
                v = abras_c64_scale(ar, wr3);
                break;
            default:
                v = abras_c64_zero();
                break;
        }
    } else {
        switch (bed) {
            case 0:
                v = fl;
                break;
            case 1:
                v = fr;
                break;
            case 2:
                v = fc;
                break;
            case 3:  // BL
                v = abras_c64_scale(al, wl1);
                break;
            case 4:  // BR
                v = abras_c64_scale(ar, wr1);
                break;
            case 5:  // FLC = p_l * (wide / inv_sqrt2)
                v = sl_p;
                break;
            case 6:  // FRC = p_r * (wide / inv_sqrt2)
                v = sr_p;
                break;
            case 7:  // SL
                v = abras_c64_scale(al, wl0);
                break;
            case 8:  // SR
                v = abras_c64_scale(ar, wr0);
                break;
            case 9:  // TFL
                v = abras_c64_scale(al, wl2);
                break;
            case 10:  // TFR
                v = abras_c64_scale(ar, wr2);
                break;
            case 11:  // TBL
                v = abras_c64_scale(al, wl3);
                break;
            case 12:  // TBR
                v = abras_c64_scale(ar, wr3);
                break;
            case 13:  // TFC (outside the stereo fold, silent)
            case 14:  // TBC (outside the stereo fold, silent)
            default:
                v = abras_c64_zero();
                break;
        }
    }

    abras_c64_store(out, bed, k, nb, v);
}
