// Bit-exact GPU copy of the paraunitary scattering FDN late tail
// (crates/abras-core/src/room.rs: `ScatteringFdn::tick` / `synthesize_stereo_tail`).
//
// The CPU recursion is serial over samples but parallel over the 8 delay lines, so one
// warp owns one tail: lane `i < 8` owns line `i` (delay-line sample, one-pole damping
// state, write position) and the 8x8 paraunitary feedback mix is computed with warp
// shuffles in ascending `j` order, exactly as the CPU `for j in 0..8` loop. Lane 0 and
// lane 1 accumulate the left and right readout taps in ascending `i` order. Every
// floating-point operation is an explicit non-contracted IEEE-754 round-to-nearest op
// (__dadd_rn/__dsub_rn/__dmul_rn), so the output is bit-identical to the CPU recursion.
//
// The matrix, delays and per-line gains are built on the host with the CPU expressions
// (same libm), because `sqrt`/`powf` in the matrix/gain construction are transcendental.

#define ABRAS_FDN_LINES 8

extern "C" __global__ void abras_fdn_tail_f64(
    const double* __restrict__ matrix,   // [8][8], row-major
    const double* __restrict__ g_line,   // [8]
    const double* __restrict__ damp_p,   // [8]
    const int* __restrict__ delays,      // [8]
    const double* __restrict__ inj,      // [8] impulse injected at n == 0
    const double* __restrict__ out_l,    // [8] left readout taps
    const double* __restrict__ out_r,    // [8] right readout taps
    double* __restrict__ line_buf,       // [8][max_delay], zero-initialised
    double* __restrict__ ir_l,
    double* __restrict__ ir_r,
    int max_delay,
    int len
) {
    const int tid = threadIdx.x;
    const bool active = tid < ABRAS_FDN_LINES;

    int pos = 0;
    int delay = 1;
    double damp_z = 0.0;
    double p = 0.0;
    double g = 0.0;
    double one_minus_p = 1.0;
    if (active) {
        p = damp_p[tid];
        g = g_line[tid];
        // `(1.0 - p)` is loop-invariant on the CPU too; computing it once is exact.
        one_minus_p = __dsub_rn(1.0, p);
        delay = delays[tid];
    }

    for (int n = 0; n < len; ++n) {
        double filt = 0.0;
        if (active) {
            double raw = line_buf[tid * max_delay + pos];
            filt = raw;
            if (p > 0.0) {
                // CPU: (1.0 - p) * raw + p * damp_z[i]
                filt = __dadd_rn(__dmul_rn(one_minus_p, raw), __dmul_rn(p, damp_z));
                damp_z = filt;
            }
        }
        double y = active ? __dmul_rn(filt, g) : 0.0;

        // CPU: fb = input; for j in 0..8 { fb += matrix[i][j] * y[j] }
        double fb = (active && n == 0) ? inj[tid] : 0.0;
        for (int j = 0; j < ABRAS_FDN_LINES; ++j) {
            double yj = __shfl_sync(0xFFFFFFFFu, y, j);
            if (active) {
                fb = __dadd_rn(fb, __dmul_rn(matrix[tid * ABRAS_FDN_LINES + j], yj));
            }
        }
        if (active) {
            line_buf[tid * max_delay + pos] = fb;
            pos += 1;
            if (pos >= delay) {
                pos = 0;
            }
        }

        // CPU readout: sl = sum_i out_l[i] * y[i], sr likewise, both ascending i.
        double sum_l = 0.0;
        double sum_r = 0.0;
        for (int j = 0; j < ABRAS_FDN_LINES; ++j) {
            double yj = __shfl_sync(0xFFFFFFFFu, y, j);
            if (tid == 0) {
                sum_l = __dadd_rn(sum_l, __dmul_rn(out_l[j], yj));
            }
            if (tid == 1) {
                sum_r = __dadd_rn(sum_r, __dmul_rn(out_r[j], yj));
            }
        }
        if (tid == 0) {
            ir_l[n] = sum_l;
        }
        if (tid == 1) {
            ir_r[n] = sum_r;
        }
        __syncwarp();
    }
}
