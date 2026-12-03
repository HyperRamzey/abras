// ITU-R BS.1770-5 K-weighting + 100 ms hop energy, GPU counterpart of the
// signal-processing half of `abras-core/src/loudness.rs` (`LoudnessMeter::push`
// up to the point where a hop is committed).
//
// The meter's gating histogram, LRA percentiles and report formatting are
// bookkeeping over the hop powers this kernel returns; they run on the host and
// are not duplicated here. What cannot run on the host without moving the audio
// is the per-sample biquad cascade, and that is what this module computes.
//
// `Biquad::tick` is a Direct Form II transposed recursion; the CPU evaluates
// `b1*x - a1*y + z2` left to right as `((b1*x) - (a1*y)) + z2`, with no FMA.
// The device code below reproduces that order with explicit rounding
// intrinsics, so the filtered stream and every hop power are bit-identical.
// A non-finite sample is fed to the biquads as 0.0, matching `push`.
//
// Hop powers are accumulated per sample as `sum += (kl*kl + kr*kr)`, one hop
// per thread, in sample order: the same association the CPU uses, so the mean
// square is bit-exact and reproducible across block cuts.

__device__ __forceinline__ double abras_loudness_biquad(
    double x,
    double b0,
    double b1,
    double b2,
    double a1,
    double a2,
    double* z1,
    double* z2) {
    const double y = __dadd_rn(__dmul_rn(b0, x), *z1);
    const double nz1 =
        __dadd_rn(__dsub_rn(__dmul_rn(b1, x), __dmul_rn(a1, y)), *z2);
    const double nz2 = __dsub_rn(__dmul_rn(b2, x), __dmul_rn(a2, y));
    *z1 = nz1;
    *z2 = nz2;
    return y;
}

// One thread per channel (0 = left, 1 = right), walking the block in sample
// order. The two channels are independent recursions; the CPU's interleaving of
// left-then-right inside one loop does not change either channel's sequence.
extern "C" __global__ void abras_mastering_loudness_kweight_f64(
    const double* __restrict__ left,
    const double* __restrict__ right,
    int n,
    double s1_b0,
    double s1_b1,
    double s1_b2,
    double s1_a1,
    double s1_a2,
    double s2_b0,
    double s2_b1,
    double s2_b2,
    double s2_a1,
    double s2_a2,
    double* __restrict__ state, // [2][4]: (s1.z1, s1.z2, s2.z1, s2.z2)
    double* __restrict__ out_l,
    double* __restrict__ out_r) {
    const int ch = (int)threadIdx.x;
    if (ch > 1) {
        return;
    }
    const double* src = ch == 0 ? left : right;
    double* dst = ch == 0 ? out_l : out_r;
    double* z = state + (long long)ch * 4;
    for (int i = 0; i < n; ++i) {
        const double raw = src[i];
        const double v = isfinite(raw) ? raw : 0.0;
        const double y1 =
            abras_loudness_biquad(v, s1_b0, s1_b1, s1_b2, s1_a1, s1_a2, &z[0], &z[1]);
        const double y2 =
            abras_loudness_biquad(y1, s2_b0, s2_b1, s2_b2, s2_a1, s2_a2, &z[2], &z[3]);
        dst[i] = y2;
    }
}

// One thread per complete 100 ms hop. `full_hops = n / hop`; a trailing partial
// hop is carried by the host to the next call and never metered twice.
extern "C" __global__ void abras_mastering_loudness_hop_powers_f64(
    const double* __restrict__ kl,
    const double* __restrict__ kr,
    int hop,
    int full_hops,
    double* __restrict__ powers) {
    const long long total = full_hops;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long h = (long long)blockIdx.x * blockDim.x + threadIdx.x; h < total; h += stride) {
        const long long start = h * hop;
        double sum = 0.0;
        for (int i = 0; i < hop; ++i) {
            const double l = kl[start + i];
            const double r = kr[start + i];
            const double term = __dadd_rn(__dmul_rn(l, l), __dmul_rn(r, r));
            sum = __dadd_rn(sum, term);
        }
        powers[h] = __ddiv_rn(sum, (double)hop);
    }
}
