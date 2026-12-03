// ITU-R BS.1770-5 Annex 2 true-peak detector, GPU counterpart of
// `abras-core/src/tp.rs` (`Stage::push` + `Detector::push`).
//
// The CPU contract is an ordered polyphase FIR: for input sample `n` and phase
// `p`, `y[n][p] = sum_k coeff[p][k] * x[n - (taps-1) + k]`, accumulated k
// ascending with one multiply and one add per tap. Rust does not contract
// mul+add without fast-math, so every arithmetic step here is the explicit
// `__dmul_rn`/`__dadd_rn`/`__ddiv_rn` form: `--fmad=false` plus these
// intrinsics keep the SASS audit at zero FFMA.
//
// Two kernels, because the two halves have different shapes:
//   1. `abras_mastering_tp_interp_f64`: one thread per (channel, sample, phase)
//      computes the interpolated grid. Fully parallel; history is supplied as a
//      padded prefix so no device ring is needed.
//   2. `abras_mastering_tp_peaks_f64`: one thread per sample applies the
//      parabolic peak refinement (`vertex`) over that sample's phase sweep and
//      the sample-peak floor, exactly in the CPU's emission order. The two
//      refine grid points that cross a call boundary are kernel arguments, so a
//      streaming sequence of calls is bit-identical to one unbroken run.
//
// Non-finite samples are sanitized by the caller before upload, matching
// `Detector::push` (a NaN is fed to the bank as 0.0).

// Magnitude of the parabola through three adjacent signed samples, mirroring
// `tp::vertex`. `a` is the oldest point, `b` the middle/newest, `c` the sample
// being finalised.
__device__ __forceinline__ double abras_tp_vertex(double a, double b, double c) {
    const bool is_max = (b >= a) && (b >= c);
    const bool is_min = (b <= a) && (b <= c);
    if (is_max || is_min) {
        const double den = __dadd_rn(__dsub_rn(a, __dmul_rn(2.0, b)), c);
        if ((is_max && den < 0.0) || (is_min && den > 0.0)) {
            const double num = __dsub_rn(c, a);
            const double frac = __ddiv_rn(__dmul_rn(num, num), __dmul_rn(8.0, den));
            const double v = __dsub_rn(b, frac);
            const double av = fabs(v);
            const double ab = fabs(b);
            return av > ab ? av : ab;
        }
    }
    return fabs(b);
}

extern "C" __global__ void abras_mastering_tp_interp_f64(
    const double* __restrict__ padded, // [ch][taps-1 + n], history then block
    const double* __restrict__ coeffs, // [phases][taps], oldest tap first
    int channels,
    int taps,
    int phases,
    int n,
    double* __restrict__ grid) // [ch][n][phases], phase index as in the CPU bank
{
    const long long total = (long long)channels * (long long)n * (long long)phases;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long long per_ch = (long long)n * (long long)phases;
        const int ch = (int)(idx / per_ch);
        const long long rem = idx - (long long)ch * per_ch;
        const int sample = (int)(rem / phases);
        const int phase = (int)(rem - (long long)sample * phases);
        const double* x = padded + (long long)ch * (long long)(taps - 1 + n);
        const double* h = coeffs + (long long)phase * taps;
        // padded[sample + k] == x[sample - (taps-1) + k]; k ascending is the
        // CPU's fixed accumulation order.
        double acc = 0.0;
        for (int k = 0; k < taps; ++k) {
            acc = __dadd_rn(acc, __dmul_rn(h[k], x[sample + k]));
        }
        // Stored in emission order: `Detector::push` sweeps phase `phases-1`
        // down to 0, so slot `phases-1-phase` is the q-th value emitted.
        grid[((long long)ch * n + sample) * phases + (phases - 1 - phase)] = acc;
    }
}

// Per-sample refinement. One thread per (channel, sample); the phase sweep runs
// in the CPU's order (phase `phases-1` down to 0), and the previous two grid
// points are read from the flattened stream, crossing the call boundary through
// `carry_older`/`carry_newest` on the first sample.
//
// Outputs:
//   per_sample[ch][n]  the value `Detector::push` returns for that input sample
//   tail[ch][0..2]     the two grid points the next call must seed with
//                      (`older`, `newest` at the end of this call)
//   last_abs[ch]       |newest grid point|; the only interpolated magnitude the
//                      vertex pass never folds into `per_sample`
extern "C" __global__ void abras_mastering_tp_peaks_f64(
    const double* __restrict__ grid, // [ch][n][phases]
    const double* __restrict__ padded,
    int channels,
    int taps,
    int phases,
    int n,
    int lag,
    int taps_even,
    int refine,
    int floor_sample,
    const double* __restrict__ carry_older,  // [ch]
    const double* __restrict__ carry_newest, // [ch]
    double* __restrict__ per_sample,         // [ch][n]
    double* __restrict__ tail,               // [ch][2]
    double* __restrict__ last_abs)           // [ch]
{
    const long long total = (long long)channels * (long long)n;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int ch = (int)(idx / n);
        const int sample = (int)(idx - (long long)ch * n);
        const long long base = (long long)ch * n * phases;
        const double* g = grid + base;

        double peak = 0.0;
        if (refine) {
            for (int q = 0; q < phases; ++q) {
                // q ascending is phase `phases-1-q` descending: the CPU sweep.
                const long long fi = (long long)sample * phases + q;
                const double cur = g[fi];
                double prev1;
                double prev2;
                if (fi >= 2) {
                    prev1 = g[fi - 1];
                    prev2 = g[fi - 2];
                } else if (fi == 1) {
                    prev1 = g[0];
                    prev2 = carry_newest[ch];
                } else {
                    prev1 = carry_newest[ch];
                    prev2 = carry_older[ch];
                }
                const double v = abras_tp_vertex(prev2, prev1, cur);
                if (v > peak) {
                    peak = v;
                }
            }
        } else {
            for (int q = 0; q < phases; ++q) {
                const double ca = fabs(g[(long long)sample * phases + q]);
                if (ca > peak) {
                    peak = ca;
                }
            }
        }

        if (floor_sample) {
            // `Detector::push` reads the floor at the filter centre: the sample
            // `lag` frames back, plus its neighbour when the bank has an even
            // tap count (half-integer group delay).
            const long long pad = (long long)ch * (long long)(taps - 1 + n);
            long long j = (long long)(taps - 1) + sample - lag;
            double xs = 0.0;
            if (j >= 0 && j < (long long)(taps - 1 + n)) {
                xs = fabs(padded[pad + j]);
            }
            if (taps_even) {
                const long long j2 = j + 1;
                if (j2 >= 0 && j2 < (long long)(taps - 1 + n)) {
                    const double x2 = fabs(padded[pad + j2]);
                    if (x2 > xs) {
                        xs = x2;
                    }
                }
            }
            if (xs > peak) {
                peak = xs;
            }
        }

        per_sample[(long long)ch * n + sample] = peak;
        if (sample == n - 1) {
            // `older`/`newest` after the sweep are the last two values in
            // emission order, i.e. the final two slots of the flattened grid.
            const long long count = (long long)n * phases;
            tail[(long long)ch * 2] =
                count >= 2 ? g[count - 2] : carry_newest[ch];
            tail[(long long)ch * 2 + 1] = g[count - 1];
            // The newest grid point is the one magnitude no vertex call folds
            // into `per_sample` (it is the `cur` of the last vertex, never its
            // middle). `Detector::peak` counts it, so the host needs it.
            last_abs[ch] = fabs(g[count - 1]);
        }
    }
}
