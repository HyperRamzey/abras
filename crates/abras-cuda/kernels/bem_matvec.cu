// Zero-FMA Complex Helmholtz FMM-BEM kernels.
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
// Strictly uses IEEE-754 __dadd_rn / __dsub_rn / __dmul_rn (zero DFMA/DMAD contractions).
// Device code performs no libm sin/cos, no sqrt and no IEEE division: every transcendental
// or reciprocal coefficient is precomputed on the host once per `(solver, k, adjoint)` and
// the solid-angle assembly uses a bit-hack + Newton reciprocal square root built only from
// the ordered multiply/add intrinsics, so `ptxas` has no MUFU+DFMA expansion to emit.

extern "C" __global__ void abras_bem_complex_matvec(
    const double* __restrict__ mat_re, // [n * n]
    const double* __restrict__ mat_im, // [n * n]
    const double* __restrict__ x_re,   // [n]
    const double* __restrict__ x_im,   // [n]
    double* __restrict__ y_re,         // [n]
    double* __restrict__ y_im,         // [n]
    int n
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    double sum_re = 0.0;
    double sum_im = 0.0;
    int base = row * n;
    for (int col = 0; col < n; ++col) {
        double ar = mat_re[base + col];
        double ai = mat_im[base + col];
        double xr = x_re[col];
        double xi = x_im[col];
        double pr = __dsub_rn(__dmul_rn(ar, xr), __dmul_rn(ai, xi));
        double pi = __dadd_rn(__dmul_rn(ar, xi), __dmul_rn(ai, xr));
        sum_re = __dadd_rn(sum_re, pr);
        sum_im = __dadd_rn(sum_im, pi);
    }
    y_re[row] = sum_re;
    y_im[row] = sum_im;
}

// ---------------------------------------------------------------------------
// FP64 reciprocal square root from ordered multiply/add only.
//
// `1/sqrt(a)` with the classic double bit-hack seed (~3.4% relative error)
// followed by five Newton steps (`y <- y * (1.5 - 0.5*a*y*y)`), quadratic
// convergence drives the error to the double rounding floor. No division, no
// sqrt and therefore no ptxas MUFU+DFMA expansion; `r = a * rsqrt(a)`.
// ---------------------------------------------------------------------------
__device__ __forceinline__ double abras_bem_rsqrt(double a) {
    double y = __longlong_as_double(
        0x5FE6EB50C7B537A9LL - (__double_as_longlong(a) >> 1));
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        double yy = __dmul_rn(y, y);
        double t = __dmul_rn(__dmul_rn(-0.5, a), yy);
        t = __dadd_rn(1.5, t);
        y = __dmul_rn(y, t);
    }
    return y;
}

// ---------------------------------------------------------------------------
// Closed-surface static solid-angle diagonal
// `A_ii = 1 + sum_{j != i} (-((y_j - x_i) . n_j) / (4 pi r^3)) * area_j`.
// One thread per row, `j` ascending exactly like the CPU `par_map_indexed`
// reference, so the accumulation order matches. The addends are NOT
// bit-identical to the CPU: `solid_angle_diag_cpu` divides by `4 pi r^3`
// (correctly rounded IEEE division) and takes `sqrt` in `v3_norm`, while this
// kernel evaluates the reciprocal with the ordered-multiply/add Newton rsqrt
// above (`abras_bem_rsqrt`, no MUFU/division). The parity gate is the measured
// 1e-13 absolute bound in `cuda_solid_angle_diag_matches_cpu_assembly`.
// ---------------------------------------------------------------------------
extern "C" __global__ void abras_bem_solid_angle_diag(
    const double* __restrict__ cen,  // [3n] interleaved centroids
    const double* __restrict__ nrm,  // [3n] interleaved outward normals
    const double* __restrict__ area, // [n]
    double* __restrict__ diag,       // [n]
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double px = cen[3 * i + 0];
    double py = cen[3 * i + 1];
    double pz = cen[3 * i + 2];
    const double four_pi = 12.566370614359172953850573533118;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        int j3 = 3 * j;
        double dx = __dsub_rn(cen[j3 + 0], px);
        double dy = __dsub_rn(cen[j3 + 1], py);
        double dz = __dsub_rn(cen[j3 + 2], pz);
        double r2 = __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)),
                              __dmul_rn(dz, dz));
        double r = __dmul_rn(r2, abras_bem_rsqrt(r2));
        r = (r > 1e-12) ? r : 1e-12;
        double q = __dmul_rn(__dmul_rn(__dmul_rn(four_pi, r), r), r);
        double dot = __dadd_rn(__dadd_rn(__dmul_rn(dx, nrm[j3 + 0]),
                                         __dmul_rn(dy, nrm[j3 + 1])),
                               __dmul_rn(dz, nrm[j3 + 2]));
        double rsq = abras_bem_rsqrt(q);
        double inv_q = __dmul_rn(rsq, rsq);
        double term = __dmul_rn(__dmul_rn(-dot, inv_q), area[j]);
        sum = __dadd_rn(sum, term);
    }
    diag[i] = __dadd_rn(1.0, sum);
}

// ---------------------------------------------------------------------------
// FMM upward pass (P2M / M2M), one kernel launch per octree depth level,
// deepest level first. One thread per node; a leaf sums its source list in
// stored order and an internal node sums its children in stored order, exactly
// reproducing the CPU `matvec_fmm` moment recursion.
// `mom` layout: [6*node + 2*axis + {0:re, 1:im}] for axis = 0,1,2.
// ---------------------------------------------------------------------------
extern "C" __global__ void abras_bem_fmm_upward(
    const double* __restrict__ x_re,
    const double* __restrict__ x_im,
    const double* __restrict__ src_scale, // [n] = -area
    const double* __restrict__ src_nx,    // [n]
    const double* __restrict__ src_ny,
    const double* __restrict__ src_nz,
    const int* __restrict__ child_start,  // [node_count + 1]
    const int* __restrict__ children,     // [children.len()]
    const int* __restrict__ leaf_start,   // [node_count + 1]
    const int* __restrict__ leaf_src,     // [leaf_src.len()]
    const int* __restrict__ level_nodes,  // [node_count]
    int level_begin,
    int level_count,
    double* __restrict__ mom
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= level_count) return;
    int nid = level_nodes[level_begin + t];
    double m0r = 0.0, m0i = 0.0, m1r = 0.0, m1i = 0.0, m2r = 0.0, m2i = 0.0;
    int cs = child_start[nid];
    int ce = child_start[nid + 1];
    if (cs == ce) {
        for (int e = leaf_start[nid]; e < leaf_start[nid + 1]; ++e) {
            int j = leaf_src[e];
            double wr = __dmul_rn(x_re[j], src_scale[j]);
            double wi = __dmul_rn(x_im[j], src_scale[j]);
            m0r = __dadd_rn(m0r, __dmul_rn(wr, src_nx[j]));
            m0i = __dadd_rn(m0i, __dmul_rn(wi, src_nx[j]));
            m1r = __dadd_rn(m1r, __dmul_rn(wr, src_ny[j]));
            m1i = __dadd_rn(m1i, __dmul_rn(wi, src_ny[j]));
            m2r = __dadd_rn(m2r, __dmul_rn(wr, src_nz[j]));
            m2i = __dadd_rn(m2i, __dmul_rn(wi, src_nz[j]));
        }
    } else {
        for (int c = cs; c < ce; ++c) {
            const double* m = mom + 6 * children[c];
            m0r = __dadd_rn(m0r, m[0]);
            m0i = __dadd_rn(m0i, m[1]);
            m1r = __dadd_rn(m1r, m[2]);
            m1i = __dadd_rn(m1i, m[3]);
            m2r = __dadd_rn(m2r, m[4]);
            m2i = __dadd_rn(m2i, m[5]);
        }
    }
    double* out = mom + 6 * nid;
    out[0] = m0r;
    out[1] = m0i;
    out[2] = m1r;
    out[3] = m1i;
    out[4] = m2r;
    out[5] = m2i;
}

// ---------------------------------------------------------------------------
// FMM forward M2P + near-field pass: one thread per target element, walking a
// single per-target interaction list in CPU DFS order. Entries are tagged
// 0 = near (index is a source element, a/b are the exact host coefficient) and
// 1 = far (index is an octree node, a/b are the exact host cluster scalar and
// d = node.center - x_target). The dot product and complex products replicate
// the CPU association order.
// ---------------------------------------------------------------------------
extern "C" __global__ void abras_bem_fmm_forward(
    const double* __restrict__ x_re,
    const double* __restrict__ x_im,
    const double* __restrict__ diag,
    const int* __restrict__ entry_start, // [n + 1]
    const int* __restrict__ entry_kind,  // [entries]
    const int* __restrict__ entry_index, // [entries]
    const double* __restrict__ ea,       // [entries] near coeff.re / far scalar.re
    const double* __restrict__ eb,       // [entries] near coeff.im / far scalar.im
    const double* __restrict__ edx,      // [entries] far d.x
    const double* __restrict__ edy,
    const double* __restrict__ edz,
    const double* __restrict__ mom,
    double* __restrict__ y_re,
    double* __restrict__ y_im,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double acc_r = __dmul_rn(x_re[i], diag[i]);
    double acc_i = __dmul_rn(x_im[i], diag[i]);
    for (int e = entry_start[i]; e < entry_start[i + 1]; ++e) {
        int kind = entry_kind[e];
        int idx = entry_index[e];
        if (kind == 0) {
            double cr = ea[e];
            double ci = eb[e];
            double pr = __dsub_rn(__dmul_rn(cr, x_re[idx]), __dmul_rn(ci, x_im[idx]));
            double pi = __dadd_rn(__dmul_rn(cr, x_im[idx]), __dmul_rn(ci, x_re[idx]));
            acc_r = __dadd_rn(acc_r, pr);
            acc_i = __dadd_rn(acc_i, pi);
        } else {
            const double* m = mom + 6 * idx;
            double dr = __dadd_rn(__dmul_rn(m[0], edx[e]), __dmul_rn(m[2], edy[e]));
            dr = __dadd_rn(dr, __dmul_rn(m[4], edz[e]));
            double di = __dadd_rn(__dmul_rn(m[1], edx[e]), __dmul_rn(m[3], edy[e]));
            di = __dadd_rn(di, __dmul_rn(m[5], edz[e]));
            double sr = ea[e];
            double si = eb[e];
            double pr = __dsub_rn(__dmul_rn(sr, dr), __dmul_rn(si, di));
            double pi = __dadd_rn(__dmul_rn(sr, di), __dmul_rn(si, dr));
            acc_r = __dadd_rn(acc_r, pr);
            acc_i = __dadd_rn(acc_i, pi);
        }
    }
    y_re[i] = acc_r;
    y_im[i] = acc_i;
}

// ---------------------------------------------------------------------------
// FMM exact-adjoint local field accumulation: for every octree node, sum the
// far-field adjoint gradient contributions of its incoming targets in ascending
// target order (the order the CPU `matvec_fmm_adjoint` outer loop accumulates
// them in). `grad` layout matches `mom`.
// ---------------------------------------------------------------------------
extern "C" __global__ void abras_bem_fmm_adjoint_nodes(
    const double* __restrict__ x_re,
    const double* __restrict__ x_im,
    const int* __restrict__ entry_start, // [node_count + 1]
    const int* __restrict__ entry_index, // [entries] target element i
    const double* __restrict__ ea,       // [entries] scalar.re
    const double* __restrict__ eb,       // [entries] scalar.im
    const double* __restrict__ edx,      // [entries] d.x
    const double* __restrict__ edy,
    const double* __restrict__ edz,
    double* __restrict__ grad,
    int node_count
) {
    int nid = blockIdx.x * blockDim.x + threadIdx.x;
    if (nid >= node_count) return;
    double g0r = 0.0, g0i = 0.0, g1r = 0.0, g1i = 0.0, g2r = 0.0, g2i = 0.0;
    for (int e = entry_start[nid]; e < entry_start[nid + 1]; ++e) {
        int i = entry_index[e];
        double sr = ea[e];
        double si = eb[e];
        double tr = __dsub_rn(__dmul_rn(sr, x_re[i]), __dmul_rn(si, x_im[i]));
        double ti = __dadd_rn(__dmul_rn(sr, x_im[i]), __dmul_rn(si, x_re[i]));
        g0r = __dadd_rn(g0r, __dmul_rn(tr, edx[e]));
        g0i = __dadd_rn(g0i, __dmul_rn(ti, edx[e]));
        g1r = __dadd_rn(g1r, __dmul_rn(tr, edy[e]));
        g1i = __dadd_rn(g1i, __dmul_rn(ti, edy[e]));
        g2r = __dadd_rn(g2r, __dmul_rn(tr, edz[e]));
        g2i = __dadd_rn(g2i, __dmul_rn(ti, edz[e]));
    }
    double* out = grad + 6 * nid;
    out[0] = g0r;
    out[1] = g0i;
    out[2] = g1r;
    out[3] = g1i;
    out[4] = g2r;
    out[5] = g2i;
}

// ---------------------------------------------------------------------------
// FMM exact-adjoint downward pass (L2L / L2P push), one kernel launch per level,
// root first: each parent adds its local field to every child. Children have a
// unique parent, so the reduction stays deterministic with no atomics.
// ---------------------------------------------------------------------------
extern "C" __global__ void abras_bem_fmm_adjoint_push(
    const int* __restrict__ child_start,
    const int* __restrict__ children,
    const int* __restrict__ level_nodes,
    int level_begin,
    int level_count,
    double* __restrict__ grad
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= level_count) return;
    int nid = level_nodes[level_begin + t];
    const double* g = grad + 6 * nid;
    double g0r = g[0], g0i = g[1], g1r = g[2], g1i = g[3], g2r = g[4], g2i = g[5];
    for (int c = child_start[nid]; c < child_start[nid + 1]; ++c) {
        double* gc = grad + 6 * children[c];
        gc[0] = __dadd_rn(gc[0], g0r);
        gc[1] = __dadd_rn(gc[1], g0i);
        gc[2] = __dadd_rn(gc[2], g1r);
        gc[3] = __dadd_rn(gc[3], g1i);
        gc[4] = __dadd_rn(gc[4], g2r);
        gc[5] = __dadd_rn(gc[5], g2i);
    }
}

// ---------------------------------------------------------------------------
// FMM exact-adjoint source pass: one thread per source element j. Starts from
// the diagonal term, adds near-field coefficients in ascending target order,
// then the leaf L2P push `((g0*n0 + g1*n1) + g2*n2) * (-area_j)` — the exact
// arithmetic sequence of the CPU `matvec_fmm_adjoint`.
// ---------------------------------------------------------------------------
extern "C" __global__ void abras_bem_fmm_adjoint_sources(
    const double* __restrict__ x_re,
    const double* __restrict__ x_im,
    const double* __restrict__ diag,
    const int* __restrict__ entry_start, // [n + 1]
    const int* __restrict__ entry_index, // [entries] target element i
    const double* __restrict__ ea,       // [entries] coeff.re
    const double* __restrict__ eb,       // [entries] coeff.im
    const double* __restrict__ src_scale, // [n] = -area
    const double* __restrict__ src_nx,
    const double* __restrict__ src_ny,
    const double* __restrict__ src_nz,
    const int* __restrict__ src_leaf,    // [n]
    const double* __restrict__ grad,
    double* __restrict__ y_re,
    double* __restrict__ y_im,
    int n
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double acc_r = __dmul_rn(x_re[j], diag[j]);
    double acc_i = __dmul_rn(x_im[j], diag[j]);
    for (int e = entry_start[j]; e < entry_start[j + 1]; ++e) {
        int i = entry_index[e];
        double cr = ea[e];
        double ci = eb[e];
        double pr = __dsub_rn(__dmul_rn(cr, x_re[i]), __dmul_rn(ci, x_im[i]));
        double pi = __dadd_rn(__dmul_rn(cr, x_im[i]), __dmul_rn(ci, x_re[i]));
        acc_r = __dadd_rn(acc_r, pr);
        acc_i = __dadd_rn(acc_i, pi);
    }
    const double* g = grad + 6 * src_leaf[j];
    double pr = __dadd_rn(__dmul_rn(g[0], src_nx[j]), __dmul_rn(g[2], src_ny[j]));
    pr = __dadd_rn(pr, __dmul_rn(g[4], src_nz[j]));
    double pi = __dadd_rn(__dmul_rn(g[1], src_nx[j]), __dmul_rn(g[3], src_ny[j]));
    pi = __dadd_rn(pi, __dmul_rn(g[5], src_nz[j]));
    acc_r = __dadd_rn(acc_r, __dmul_rn(pr, src_scale[j]));
    acc_i = __dadd_rn(acc_i, __dmul_rn(pi, src_scale[j]));
    y_re[j] = acc_r;
    y_im[j] = acc_i;
}

// ---------------------------------------------------------------------------
// Device-resident GMRES recurrence kernels (CUDA_PERF_PLAN §3 Part A).
//
// These kernels keep the Krylov vector state (`x`, `r`, `w`, the Arnoldi basis
// `V`, the operator output) on the device for the whole solve. Only scalars
// (dot products, squared norms, Givens coefficients) cross PCIe.
//
// Arithmetic contract: ordered `__dadd_rn` / `__dsub_rn` / `__dmul_rn` only —
// no FMA, no device `sqrt`, no division, no libm. Norms are returned squared
// and the host takes the square root; the host performs the back-substitution
// division. The reduction kernels use one block with a fixed tree order, so the
// per-solve reduction is deterministic run to run. Every vector update mirrors
// the CPU `Complex` sequence (`re*re + im*im`, non-conjugated products, etc.)
// component by component.
// ---------------------------------------------------------------------------

// `out[i] = in[i] * s` (s real), written at `out_off + i`.
extern "C" __global__ void abras_bem_gmres_scale(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    double s,
    int out_off,
    int n
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    out_re[out_off + t] = __dmul_rn(in_re[t], s);
    out_im[out_off + t] = __dmul_rn(in_im[t], s);
}

// `out[i] = b[i] - a[i]` (the GMRES residual).
extern "C" __global__ void abras_bem_gmres_residual(
    const double* __restrict__ b_re,
    const double* __restrict__ b_im,
    const double* __restrict__ a_re,
    const double* __restrict__ a_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    out_re[t] = __dsub_rn(b_re[t], a_re[t]);
    out_im[t] = __dsub_rn(b_im[t], a_im[t]);
}

// One-block deterministic sum of |v|^2. `out[0]` is the squared norm; the host
// takes the square root (never on the device). Launch with exactly 256 threads
// so the shared-memory tree is a power of two.
extern "C" __global__ void abras_bem_gmres_norm2(
    const double* __restrict__ v_re,
    const double* __restrict__ v_im,
    double* __restrict__ out,
    int n
) {
    __shared__ double sx[256];
    int tid = threadIdx.x;
    double acc = 0.0;
    for (int t = tid; t < n; t += blockDim.x) {
        acc = __dadd_rn(acc, __dadd_rn(__dmul_rn(v_re[t], v_re[t]),
                                        __dmul_rn(v_im[t], v_im[t])));
    }
    sx[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sx[tid] = __dadd_rn(sx[tid], sx[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out[0] = sx[0];
}

// One-block deterministic conjugated dot `<a, b> = sum conj(a_i) b_i`, stored at
// `h_re[idx]` / `h_im[idx]` so the following `abras_bem_gmres_mgs_sub` can read it
// without a host round trip. `a` is Arnoldi basis row `a_off`; `b` is the work vector.
extern "C" __global__ void abras_bem_gmres_dot_conj(
    const double* __restrict__ a_re,
    const double* __restrict__ a_im,
    const double* __restrict__ b_re,
    const double* __restrict__ b_im,
    double* __restrict__ h_re,
    double* __restrict__ h_im,
    int a_off,
    int idx,
    int n
) {
    __shared__ double sr[256];
    __shared__ double si[256];
    int tid = threadIdx.x;
    double acc_r = 0.0;
    double acc_i = 0.0;
    for (int t = tid; t < n; t += blockDim.x) {
        double ar = a_re[a_off + t];
        double ai = a_im[a_off + t];
        double br = b_re[t];
        double bi = b_im[t];
        acc_r = __dadd_rn(acc_r, __dadd_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi)));
        acc_i = __dadd_rn(acc_i, __dsub_rn(__dmul_rn(ar, bi), __dmul_rn(ai, br)));
    }
    sr[tid] = acc_r;
    si[tid] = acc_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sr[tid] = __dadd_rn(sr[tid], sr[tid + stride]);
            si[tid] = __dadd_rn(si[tid], si[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        h_re[idx] = sr[0];
        h_im[idx] = si[0];
    }
}

// Modified Gram-Schmidt subtraction: `w -= h_i * v_i` where `h_i` is the dot
// product the preceding `abras_bem_gmres_dot_conj` wrote for basis row `idx`,
// and `v_i` is Arnoldi basis row `idx` at offset `idx * n`.
extern "C" __global__ void abras_bem_gmres_mgs_sub(
    double* __restrict__ w_re,
    double* __restrict__ w_im,
    const double* __restrict__ v_re,
    const double* __restrict__ v_im,
    const double* __restrict__ h_re,
    const double* __restrict__ h_im,
    int idx,
    int n
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int base = idx * n;
    double hr = h_re[idx];
    double hi = h_im[idx];
    double vr = v_re[base + t];
    double vi = v_im[base + t];
    double pr = __dsub_rn(__dmul_rn(hr, vr), __dmul_rn(hi, vi));
    double pi = __dadd_rn(__dmul_rn(hr, vi), __dmul_rn(hi, vr));
    w_re[t] = __dsub_rn(w_re[t], pr);
    w_im[t] = __dsub_rn(w_im[t], pi);
}

// GMRES solution update: `x += sum_{j=first}^{n_terms-1} y_j * v_j`, basis rows
// ascending (the CPU `x[t] = x[t].add(v_basis[j][t].mul(y_j))` order). `first`
// is 0 in production; the `ABRAS_SABOTAGE_BEM_DEVICE_GMRES` leg passes 1 to
// drop basis vector 0 from the update and prove the parity test discriminates.
extern "C" __global__ void abras_bem_gmres_update_x(
    double* __restrict__ x_re,
    double* __restrict__ x_im,
    const double* __restrict__ v_re,
    const double* __restrict__ v_im,
    const double* __restrict__ y_re,
    const double* __restrict__ y_im,
    int first,
    int n_terms,
    int n
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    double ar = x_re[t];
    double ai = x_im[t];
    for (int j = first; j < n_terms; ++j) {
        int base = j * n;
        double vr = v_re[base + t];
        double vi = v_im[base + t];
        double yr = y_re[j];
        double yi = y_im[j];
        ar = __dadd_rn(ar, __dsub_rn(__dmul_rn(vr, yr), __dmul_rn(vi, yi)));
        ai = __dadd_rn(ai, __dadd_rn(__dmul_rn(vr, yi), __dmul_rn(vi, yr)));
    }
    x_re[t] = ar;
    x_im[t] = ai;
}

// CHIEF row dot: one block per row, `cv_m = sum_j c_mj * v_j` (forward) or
// `sum_j conj(c_mj) * v_j` (exact adjoint). Row `m` of the row-major CHIEF
// matrix starts at `m * n`.
extern "C" __global__ void abras_bem_gmres_chief_row(
    const double* __restrict__ v_re,
    const double* __restrict__ v_im,
    const double* __restrict__ c_re,
    const double* __restrict__ c_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n,
    int adjoint
) {
    __shared__ double sr[256];
    __shared__ double si[256];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    const double* cr = c_re + row * n;
    const double* ci = c_im + row * n;
    double acc_r = 0.0;
    double acc_i = 0.0;
    for (int t = tid; t < n; t += blockDim.x) {
        double ar = cr[t];
        double ai = ci[t];
        double vr = v_re[t];
        double vi = v_im[t];
        if (adjoint) {
            acc_r = __dadd_rn(acc_r, __dadd_rn(__dmul_rn(ar, vr), __dmul_rn(ai, vi)));
            acc_i = __dadd_rn(acc_i, __dsub_rn(__dmul_rn(ar, vi), __dmul_rn(ai, vr)));
        } else {
            acc_r = __dadd_rn(acc_r, __dsub_rn(__dmul_rn(ar, vr), __dmul_rn(ai, vi)));
            acc_i = __dadd_rn(acc_i, __dadd_rn(__dmul_rn(ar, vi), __dmul_rn(ai, vr)));
        }
    }
    sr[tid] = acc_r;
    si[tid] = acc_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sr[tid] = __dadd_rn(sr[tid], sr[tid + stride]);
            si[tid] = __dadd_rn(si[tid], si[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_re[row] = sr[0];
        out_im[row] = si[0];
    }
}

// CHIEF scatter: `w[j] += alpha * (C^H C v)_j` for the forward orientation, or
// the exact adjoint `w[j] += alpha * (C^T conj(C) v)_j`. Rows are accumulated in
// ascending order, exactly like the CPU loop's in-place `raw[j] = raw[j].add(..)`.
extern "C" __global__ void abras_bem_gmres_chief_scatter(
    double* __restrict__ w_re,
    double* __restrict__ w_im,
    const double* __restrict__ c_re,
    const double* __restrict__ c_im,
    const double* __restrict__ cv_re,
    const double* __restrict__ cv_im,
    double alpha,
    int rows,
    int n,
    int adjoint
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    double ar = w_re[t];
    double ai = w_im[t];
    for (int m = 0; m < rows; ++m) {
        double cr = c_re[m * n + t];
        double ci = c_im[m * n + t];
        double wr = __dmul_rn(alpha, cv_re[m]);
        double wi = __dmul_rn(alpha, cv_im[m]);
        if (adjoint) {
            ar = __dadd_rn(ar, __dsub_rn(__dmul_rn(cr, wr), __dmul_rn(ci, wi)));
            ai = __dadd_rn(ai, __dadd_rn(__dmul_rn(cr, wi), __dmul_rn(ci, wr)));
        } else {
            ar = __dadd_rn(ar, __dadd_rn(__dmul_rn(cr, wr), __dmul_rn(ci, wi)));
            ai = __dadd_rn(ai, __dsub_rn(__dmul_rn(cr, wi), __dmul_rn(ci, wr)));
        }
    }
    w_re[t] = ar;
    w_im[t] = ai;
}

// Scalar Jacobi preconditioner: `out[i] = in[i] * inv_diag[i]` componentwise
// (the CPU `Precond::Diagonal` arithmetic).
extern "C" __global__ void abras_bem_gmres_diag_scale(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    const double* __restrict__ inv_diag,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    out_re[t] = __dmul_rn(in_re[t], inv_diag[t]);
    out_im[t] = __dmul_rn(in_im[t], inv_diag[t]);
}

// ---------------------------------------------------------------------------
// Fused device-resident GMRES modified Gram-Schmidt step (CUDA_PERF_PLAN §3
// Part A): one launch performs the ENTIRE Arnoldi orthogonalization for basis
// rows 0..=steps-1. The work vector `w` lives in registers across the single
// CTA, every row's conjugated dot is a warp-then-block reduction, and row i is
// subtracted before row i+1 is dotted (MGS order, not CGS). There is no
// per-row launch and no per-row host synchronization.
//
// Thread `tid` owns elements `tid + k * THREADS` for k in 0..SLOTS, so one
// instantiation covers n <= THREADS * SLOTS. The caller dispatches the
// smallest slot count that covers n (512, 1024, 2048, 4096 or 8192 elements)
// and keeps the per-row dot/axpy kernel pair above 8192. The dispatch is not
// cosmetic: a predicated-off slot still issues on the FP64 pipe, and one
// consumer Blackwell SM has only a few FP64 lanes, so running the 8-slot
// instantiation for n=512 measured ~8x slower than the 1-slot one.
//
// The arithmetic is ordered `__dadd_rn` / `__dsub_rn` / `__dmul_rn` only: no
// FMA, no device square root, no division.
//
// Opt-in decision: this engine is NOT the default. `abras-core` runs the host
// GMRES loop unless ABRAS_BEM_DEVICE_GMRES=1, and only for a dense/FMM
// operator with scalar Jacobi; ACA and block-Jacobi keep the host loop.
// Measured on sm_120 (RTX 5070, driver 620.85.02): device wall time is
// 0.94x-1.84x the host GPU loop's across head n=512 at 2.5/16 kHz and an
// 8192-element sphere, while the device HRTF matches the CPU reference to
// 1.7e-15..2.0e-14 relative. The single-CTA MGS is FP64-bound on one SM and
// the host loop runs the same operator applies while doing MGS on every CPU
// core, so the device path is kept for architectures where the f64 roofline
// is not the limiter. Reprint the table with
// `cuda_bem_parity_tests::cuda_device_gmres_benchmark --ignored --nocapture`.
//
// Outputs: `h_all[i]` = real part of <V_i, w>, `h_all[stride + i]` = imaginary
// part, `h_all[2 * stride]` = ||w||^2 after the last subtraction. `w` is
// written back for the caller's normalizing scale kernel.
// ---------------------------------------------------------------------------
#define ABRAS_BEM_MGS_THREADS 512
#define ABRAS_BEM_MGS_SLOTS 16

__device__ __forceinline__ void abras_bem_mgs_warp_reduce(double* r, double* i) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        *r = __dadd_rn(*r, __shfl_down_sync(0xffffffffu, *r, off));
        *i = __dadd_rn(*i, __shfl_down_sync(0xffffffffu, *i, off));
    }
}

template <int THREADS, int SLOTS>
__device__ __forceinline__ void abras_bem_mgs_body(
    double* __restrict__ w_re,
    double* __restrict__ w_im,
    const double* __restrict__ v_re,
    const double* __restrict__ v_im,
    double* __restrict__ h_all,
    int steps,
    int n,
    int stride
) {
    __shared__ double sh_r[THREADS / 32];
    __shared__ double sh_i[THREADS / 32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    double wr[SLOTS];
    double wi[SLOTS];
    #pragma unroll
    for (int k = 0; k < SLOTS; ++k) {
        int t = tid + k * THREADS;
        double r = 0.0;
        double im = 0.0;
        if (t < n) {
            r = w_re[t];
            im = w_im[t];
        }
        wr[k] = r;
        wi[k] = im;
    }
    for (int i = 0; i < steps; ++i) {
        const int base = i * n;
        double acc_r = 0.0;
        double acc_i = 0.0;
        #pragma unroll
        for (int k = 0; k < SLOTS; ++k) {
            int t = tid + k * THREADS;
            if (t < n) {
                double ar = v_re[base + t];
                double ai = v_im[base + t];
                acc_r = __dadd_rn(acc_r, __dadd_rn(__dmul_rn(ar, wr[k]), __dmul_rn(ai, wi[k])));
                acc_i = __dadd_rn(acc_i, __dsub_rn(__dmul_rn(ar, wi[k]), __dmul_rn(ai, wr[k])));
            }
        }
        abras_bem_mgs_warp_reduce(&acc_r, &acc_i);
        if (lane == 0) {
            sh_r[warp] = acc_r;
            sh_i[warp] = acc_i;
        }
        __syncthreads();
        if (warp == 0) {
            double r = (lane < (THREADS / 32)) ? sh_r[lane] : 0.0;
            double im = (lane < (THREADS / 32)) ? sh_i[lane] : 0.0;
            abras_bem_mgs_warp_reduce(&r, &im);
            if (lane == 0) {
                sh_r[0] = r;
                sh_i[0] = im;
            }
        }
        __syncthreads();
        double hr = sh_r[0];
        double hi = sh_i[0];
        if (tid == 0) {
            h_all[i] = hr;
            h_all[stride + i] = hi;
        }
        #pragma unroll
        for (int k = 0; k < SLOTS; ++k) {
            int t = tid + k * THREADS;
            if (t < n) {
                double vr = v_re[base + t];
                double vi = v_im[base + t];
                wr[k] = __dsub_rn(wr[k], __dsub_rn(__dmul_rn(hr, vr), __dmul_rn(hi, vi)));
                wi[k] = __dsub_rn(wi[k], __dadd_rn(__dmul_rn(hr, vi), __dmul_rn(hi, vr)));
            }
        }
        // Every thread has read sh_r[0]/sh_i[0] and finished its subtraction;
        // the next row may now overwrite the reduction scratch.
        __syncthreads();
    }
    double norm = 0.0;
    #pragma unroll
    for (int k = 0; k < SLOTS; ++k) {
        int t = tid + k * THREADS;
        if (t < n) {
            norm = __dadd_rn(norm, __dadd_rn(__dmul_rn(wr[k], wr[k]), __dmul_rn(wi[k], wi[k])));
        }
    }
    double zero = 0.0;
    abras_bem_mgs_warp_reduce(&norm, &zero);
    if (lane == 0) {
        sh_r[warp] = norm;
    }
    __syncthreads();
    if (warp == 0) {
        double r = (lane < (THREADS / 32)) ? sh_r[lane] : 0.0;
        double z = 0.0;
        abras_bem_mgs_warp_reduce(&r, &z);
        if (lane == 0) {
            h_all[2 * stride] = r;
        }
    }
    #pragma unroll
    for (int k = 0; k < SLOTS; ++k) {
        int t = tid + k * THREADS;
        if (t < n) {
            w_re[t] = wr[k];
            w_im[t] = wi[k];
        }
    }
}

// Five slot-count instantiations. The suffix is the number of slots, i.e. the
// kernel covers n <= 512 * suffix elements.
#define ABRAS_BEM_MGS_ENTRY(NAME, SLOTS)                                      \
    extern "C" __global__ void __launch_bounds__(ABRAS_BEM_MGS_THREADS, 1)    \
    NAME(double* __restrict__ w_re, double* __restrict__ w_im,                \
         const double* __restrict__ v_re, const double* __restrict__ v_im,    \
         double* __restrict__ h_all, int steps, int n, int stride) {          \
        abras_bem_mgs_body<ABRAS_BEM_MGS_THREADS, SLOTS>(                     \
            w_re, w_im, v_re, v_im, h_all, steps, n, stride);                 \
    }

ABRAS_BEM_MGS_ENTRY(abras_bem_gmres_mgs_step_1, 1)
ABRAS_BEM_MGS_ENTRY(abras_bem_gmres_mgs_step_2, 2)
ABRAS_BEM_MGS_ENTRY(abras_bem_gmres_mgs_step_4, 4)
ABRAS_BEM_MGS_ENTRY(abras_bem_gmres_mgs_step_8, 8)
ABRAS_BEM_MGS_ENTRY(abras_bem_gmres_mgs_step_16, 16)

#undef ABRAS_BEM_MGS_ENTRY
