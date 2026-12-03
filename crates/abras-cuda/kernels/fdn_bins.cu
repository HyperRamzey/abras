// GPU copy of the room FDN frequency-sampled response.
//
// Source modules (CPU): crates/abras-core/src/room/fdn/{diff,gfdn,linalg}.rs
//   * DiffFDN  H_i(z) = c_i [(D_m(z) - U Gamma)^{-1} b]_i   (Dal Santo et al., DAFx 2023)
//   * GFDN     H(z)   = c^T (D_m(z)^{-1} Gamma^{-1} - A)^{-1} b (Das et al., arXiv:2508.06686)
//
// Both reduce to one generic per-bin system
//
//     S_ij(q) = delta_ij * z_q^{m_i} * diag_scale_i - a_eff_ij ,
//     y = S^{-1} b ,   H_i = c_i y_i ,   z_q = exp(j pi q / (n_ir/2)) ,
//
// with (diag_scale, a_eff) = (1, U Gamma) for DiffFDN and
// (gamma_k^{-1}, A) for one GFDN band.  The kernel reproduces the CPU
// Gauss-Jordan inverse (`cmat_inverse`) operation for operation: same partial
// pivoting rule (largest squared magnitude, first maximum wins), same
// normalize-then-eliminate order, same complex formulas.  `z_q^{m_i}` is
// computed on the host with the same `cos`/`sin` and binary exponentiation as
// the CPU (`Complex::from_polar` + `cpow`) and passed in, which also keeps the
// device code free of libdevice transcendentals — their implementations carry
// explicit `fma.rn.f64` that `--fmad=false` cannot remove.
//
// One CTA per bin: the n x n system and its inverse live in shared memory.
// Sizes are 4-8 in the current room callers; the hard ceiling is
// ABRAS_FDN_MAX_N.
//
// Compiled with nvcc --fmad=false -Xcompiler -ffp-contract=off like every
// sibling kernel, and every FP operation is an explicit IEEE-754
// __dadd_rn/__dsub_rn/__dmul_rn/__ddiv_rn intrinsic so the rounding policy is
// visible in the source and cannot depend on contraction flags. ptxas may
// expand the single __ddiv_rn `cinv` into MUFU.RCP64H + DFMA refinement
// microcode; that is the hardware implementation of one correctly-rounded
// operation (the `ieee_div_sqrt` audit allowance), not a contraction of the
// kernel's own arithmetic.

#define ABRAS_FDN_MAX_N 32

extern "C" __global__ void abras_fdn_bin_transfer(
    const double* __restrict__ a_eff,       // [n*n] row-major, real
    const double* __restrict__ b,           // [n]
    const double* __restrict__ c,           // [n]
    const double* __restrict__ dpow_re,     // [nbins*n] host-computed Re z_q^{m_i}
    const double* __restrict__ dpow_im,     // [nbins*n] host-computed Im z_q^{m_i}
    const double* __restrict__ diag_scale,  // [n] multiplies z^{m_i}
    double* __restrict__ out_re,            // [nbins * n_out]
    double* __restrict__ out_im,            // [nbins * n_out]
    int* __restrict__ singular,             // [1] set to 1 if any bin is singular
    int n,
    int nbins,
    int n_out,                              // 1 (summed) or n (per channel)
    int sum_channels
) {
    int bin = blockIdx.x;
    if (bin >= nbins) return;
    if (n < 1 || n > ABRAS_FDN_MAX_N) return;

    int tid = threadIdx.x;

    __shared__ double s_re[ABRAS_FDN_MAX_N * ABRAS_FDN_MAX_N];
    __shared__ double s_im[ABRAS_FDN_MAX_N * ABRAS_FDN_MAX_N];
    __shared__ double x_re[ABRAS_FDN_MAX_N * ABRAS_FDN_MAX_N];
    __shared__ double x_im[ABRAS_FDN_MAX_N * ABRAS_FDN_MAX_N];
    __shared__ double d_re[ABRAS_FDN_MAX_N];
    __shared__ double d_im[ABRAS_FDN_MAX_N];
    __shared__ double f_re[ABRAS_FDN_MAX_N];
    __shared__ double f_im[ABRAS_FDN_MAX_N];
    __shared__ double y_re[ABRAS_FDN_MAX_N];
    __shared__ double y_im[ABRAS_FDN_MAX_N];
    __shared__ double p_re, p_im;
    __shared__ int pivot;
    __shared__ int bad;

    if (tid < n) {
        d_re[tid] = dpow_re[bin * n + tid];
        d_im[tid] = dpow_im[bin * n + tid];
    }
    __syncthreads();

    // S = diag(z^{m_i} * diag_scale_i) - a_eff ; X = I.
    for (int idx = tid; idx < n * n; idx += blockDim.x) {
        int i = idx / n;
        int j = idx - i * n;
        double sr = -a_eff[idx];
        double si = 0.0;
        if (i == j) {
            double dr = __dmul_rn(d_re[i], diag_scale[i]);
            double di = __dmul_rn(d_im[i], diag_scale[i]);
            sr = __dadd_rn(sr, dr);
            si = __dadd_rn(si, di);
        }
        s_re[idx] = sr;
        s_im[idx] = si;
        x_re[idx] = (i == j) ? 1.0 : 0.0;
        x_im[idx] = 0.0;
    }
    __syncthreads();

    if (tid == 0) bad = 0;
    __syncthreads();

    for (int col = 0; col < n; ++col) {
        // Partial pivot: largest norm_sq in this column, first maximum wins.
        if (tid == 0) {
            int best_i = col;
            double sr0 = s_re[col * n + col];
            double si0 = s_im[col * n + col];
            double best = __dadd_rn(__dmul_rn(sr0, sr0), __dmul_rn(si0, si0));
            for (int r = col + 1; r < n; ++r) {
                double vr = s_re[r * n + col];
                double vi = s_im[r * n + col];
                double v = __dadd_rn(__dmul_rn(vr, vr), __dmul_rn(vi, vi));
                if (v > best) {
                    best = v;
                    best_i = r;
                }
            }
            pivot = best_i;
            if (!isfinite(best) || best <= 1e-300) {
                // NaN/inf or numerically zero: CPU cmat_inverse returns None.
                bad = 1;
            }
        }
        __syncthreads();
        if (bad) {
            if (tid == 0) atomicExch(singular, 1);
            return;
        }

        if (tid == 0 && pivot != col) {
            for (int cc = 0; cc < n; ++cc) {
                double tr = s_re[col * n + cc];
                s_re[col * n + cc] = s_re[pivot * n + cc];
                s_re[pivot * n + cc] = tr;
                double ti = s_im[col * n + cc];
                s_im[col * n + cc] = s_im[pivot * n + cc];
                s_im[pivot * n + cc] = ti;
                tr = x_re[col * n + cc];
                x_re[col * n + cc] = x_re[pivot * n + cc];
                x_re[pivot * n + cc] = tr;
                ti = x_im[col * n + cc];
                x_im[col * n + cc] = x_im[pivot * n + cc];
                x_im[pivot * n + cc] = ti;
            }
        }
        __syncthreads();

        // p = 1 / S[col][col] = conj(z) / |z|^2, as CPU `cinv`.
        if (tid == 0) {
            double pr = s_re[col * n + col];
            double pi = s_im[col * n + col];
            double den = __dadd_rn(__dmul_rn(pr, pr), __dmul_rn(pi, pi));
            double inv_den = __ddiv_rn(1.0, den);
            p_re = __dmul_rn(pr, inv_den);
            p_im = __dmul_rn(-pi, inv_den);
        }
        __syncthreads();

        // Normalise the pivot row (S and X).
        for (int cc = tid; cc < n; cc += blockDim.x) {
            int a = col * n + cc;
            double sr = s_re[a];
            double si = s_im[a];
            s_re[a] = __dsub_rn(__dmul_rn(sr, p_re), __dmul_rn(si, p_im));
            s_im[a] = __dadd_rn(__dmul_rn(sr, p_im), __dmul_rn(si, p_re));
            double xr = x_re[a];
            double xi = x_im[a];
            x_re[a] = __dsub_rn(__dmul_rn(xr, p_re), __dmul_rn(xi, p_im));
            x_im[a] = __dadd_rn(__dmul_rn(xr, p_im), __dmul_rn(xi, p_re));
        }
        __syncthreads();

        // Cache the elimination factor of every row before mutating the column.
        if (tid < n) {
            f_re[tid] = s_re[tid * n + col];
            f_im[tid] = s_im[tid * n + col];
        }
        __syncthreads();

        for (int idx = tid; idx < n * n; idx += blockDim.x) {
            int r = idx / n;
            if (r == col) continue;
            int cc = idx - r * n;
            double fr = f_re[r];
            double fi = f_im[r];
            if (fr == 0.0 && fi == 0.0) continue;
            int a = col * n + cc;
            double sr = s_re[a];
            double si = s_im[a];
            s_re[idx] = __dsub_rn(s_re[idx],
                                  __dsub_rn(__dmul_rn(fr, sr), __dmul_rn(fi, si)));
            s_im[idx] = __dsub_rn(s_im[idx],
                                  __dadd_rn(__dmul_rn(fr, si), __dmul_rn(fi, sr)));
            double xr = x_re[a];
            double xi = x_im[a];
            x_re[idx] = __dsub_rn(x_re[idx],
                                  __dsub_rn(__dmul_rn(fr, xr), __dmul_rn(fi, xi)));
            x_im[idx] = __dsub_rn(x_im[idx],
                                  __dadd_rn(__dmul_rn(fr, xi), __dmul_rn(fi, xr)));
        }
        __syncthreads();
    }

    // y = X b  (CPU: acc += x[i][j].scale(b[j])).
    if (tid < n) {
        double ar = 0.0, ai = 0.0;
        for (int j = 0; j < n; ++j) {
            double bj = b[j];
            ar = __dadd_rn(ar, __dmul_rn(x_re[tid * n + j], bj));
            ai = __dadd_rn(ai, __dmul_rn(x_im[tid * n + j], bj));
        }
        y_re[tid] = ar;
        y_im[tid] = ai;
    }
    __syncthreads();

    if (sum_channels) {
        if (tid == 0) {
            double ar = 0.0, ai = 0.0;
            for (int i = 0; i < n; ++i) {
                double ci = c[i];
                ar = __dadd_rn(ar, __dmul_rn(y_re[i], ci));
                ai = __dadd_rn(ai, __dmul_rn(y_im[i], ci));
            }
            out_re[bin] = ar;
            out_im[bin] = ai;
        }
    } else if (tid < n_out) {
        double ci = c[tid];
        out_re[bin * n_out + tid] = __dmul_rn(y_re[tid], ci);
        out_im[bin * n_out + tid] = __dmul_rn(y_im[tid], ci);
    }
}
