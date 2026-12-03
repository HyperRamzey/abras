// Zero-FMA FP64 radix-2 DIT complex FFT kernels, in the exact operation order of
// the CPU `FftPlan` (`crates/abras-core/src/fft.rs`): out-of-place bit-reversal
// permutation, then one launch per stage with `len = 2, 4, ..., n` and twiddle
// index `k` inside each block. The CPU butterfly is
//     v = b * w;  a' = a + v;  b' = a - v
// with `Complex::mul` = `(br*wr - bi*wi, br*wi + bi*wr)`. Every device operation
// below is the same single rounded IEEE op (`__dadd_rn`/`__dsub_rn`/`__dmul_rn`),
// so the device transform is bit-identical to the CPU plan, not merely close.
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3

// out[i] = in[bitrev[i]].
extern "C" __global__ void abras_fft_dit_bitrev_f64(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    const int* __restrict__ bitrev,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = bitrev[i];
    out_re[i] = in_re[j];
    out_im[i] = in_im[j];
}

// One DIT stage. Thread `t` owns butterfly `k = t % half` in block
// `blk = t / half`, i.e. elements `i+k` and `i+k+half` of `i = blk * 2 * half`.
extern "C" __global__ void abras_fft_dit_stage_f64(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    const double* __restrict__ tw_re,
    const double* __restrict__ tw_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int half_n,
    int half
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= half_n) return;

    int blk = t / half;
    int k = t - blk * half;
    int a = blk * (half << 1) + k;
    int b = a + half;

    double ar = in_re[a];
    double ai = in_im[a];
    double br = in_re[b];
    double bi = in_im[b];
    double wr = tw_re[k];
    double wi = tw_im[k];

    double vr = __dsub_rn(__dmul_rn(br, wr), __dmul_rn(bi, wi));
    double vi = __dadd_rn(__dmul_rn(br, wi), __dmul_rn(bi, wr));

    out_re[a] = __dadd_rn(ar, vr);
    out_im[a] = __dadd_rn(ai, vi);
    out_re[b] = __dsub_rn(ar, vr);
    out_im[b] = __dsub_rn(ai, vi);
}

extern "C" __global__ void abras_fft_dit_scale_f64(
    double* __restrict__ re,
    double* __restrict__ im,
    double scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    re[i] = __dmul_rn(re[i], scale);
    im[i] = __dmul_rn(im[i], scale);
}
