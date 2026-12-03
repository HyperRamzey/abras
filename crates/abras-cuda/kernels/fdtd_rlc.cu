// Zero-FMA 3D SRL FDTD kernels with passive boundaries: a per-voxel
// constant-admittance map and parallel-RLC frequency-dependent materials.
// B. Hamilton, "Finite Volume Modelling of Sound Propagation in Rooms",
// Ph.D. thesis, Queen's University Belfast, 2016, §3.4, Eqs. (3.128)-(3.142).
//
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3.
//
// Every arithmetic step is an explicit IEEE-754 round-to-nearest intrinsic in the
// exact operand and accumulation order of `FdtdSolver3d::run_rlc` (room.rs), so the
// device field is bit-identical to the CPU solver:
//   * interior voxels: 7-point SRL stencil, neighbour sum accumulated left to right;
//   * shell voxels: K̄ / Q̃ accumulation, the Eq. (3.139) pressure solve and the
//     Eqs. (3.141)-(3.142) branch state solve.
// `alpha`, `dc = D/k − E/2 − kF/4`, `D`, `F` are built on the host with the CPU
// expressions (`FdtdRlcBranch::coefficients`), and `c_sound = lambda*dx/k` too.
// The only IEEE operation ptxas lowers with DFMA is `div.rn.f64` (the correctly
// rounded division microcode), which is why this kernel carries the
// `ieee_div_sqrt` SASS-audit policy.

// Per-voxel constant-admittance boundary: bit-identical to
// `FdtdSolver3d::simulate_with_beta_map` (room.rs), including the CPU operand
// order (`lap` accumulates (p_nb - p_c) differences, the final division is
// correctly-rounded `__ddiv_rn`, not a precomputed reciprocal).
extern "C" __global__ void abras_fdtd_beta_map_step_f64(
    const double* __restrict__ p_curr,
    const double* __restrict__ p_prev,
    double* __restrict__ p_next,
    const double* __restrict__ beta_map,
    int nx,
    int ny,
    int nz,
    double lam2,
    double lambda
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kk = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kk >= nz) return;

    int s_x = ny * nz;
    int id = i * s_x + j * nz + kk;

    if (i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && kk > 0 && kk + 1 < nz) {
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
    if (i > 0) lap = __dadd_rn(lap, __dsub_rn(p_curr[id - s_x], pc)); else kb++;
    if (i + 1 < nx) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + s_x], pc)); else kb++;
    if (j > 0) lap = __dadd_rn(lap, __dsub_rn(p_curr[id - nz], pc)); else kb++;
    if (j + 1 < ny) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + nz], pc)); else kb++;
    if (kk > 0) lap = __dadd_rn(lap, __dsub_rn(p_curr[id - 1], pc)); else kb++;
    if (kk + 1 < nz) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + 1], pc)); else kb++;

    double half_lam_beta = __dmul_rn(__dmul_rn(0.5, lambda), beta_map[id]);
    double g = __dmul_rn(half_lam_beta, (double)kb);
    double two_pc = __dmul_rn(2.0, pc);
    double lam_lap = __dmul_rn(lam2, lap);
    double sum = __dadd_rn(two_pc, lam_lap);
    double one_minus_g = __dsub_rn(1.0, g);
    double num = __dsub_rn(sum, __dmul_rn(one_minus_g, p_prev[id]));
    double den = __dadd_rn(1.0, g);
    p_next[id] = __ddiv_rn(num, den);
}

// One step of `run_rlc`: identical to the CPU interior stencil + boundary solve.
// Arrays are material-major with row stride `mb` (max branches over materials);
// only the first `mat_n_branches[mat]` entries of a material are live.
extern "C" __global__ void abras_fdtd_rlc_step_f64(
    const double* __restrict__ p_curr,
    const double* __restrict__ p_prev,
    double* __restrict__ p_next,
    const int* __restrict__ material_of_voxel,
    const int* __restrict__ mat_n_branches,
    const double* __restrict__ alpha,
    const double* __restrict__ dc,
    const double* __restrict__ d_s,
    const double* __restrict__ f_per_s,
    double* __restrict__ v,
    double* __restrict__ g,
    int nx,
    int ny,
    int nz,
    int mb,
    double lam2,
    double lambda,
    double c_sound,
    double kdt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kk = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kk >= nz) return;

    int s_x = ny * nz;
    int id = i * s_x + j * nz + kk;

    // ---- Interior: `(2 - 6 lam2) p - p_prev + lam2 * sum_nb` -----------------
    if (i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && kk > 0 && kk + 1 < nz) {
        double sum_nb = p_curr[id - s_x];
        sum_nb = __dadd_rn(sum_nb, p_curr[id + s_x]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id - nz]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id + nz]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id - 1]);
        sum_nb = __dadd_rn(sum_nb, p_curr[id + 1]);
        double center = __dsub_rn(2.0, __dmul_rn(6.0, lam2));
        double lap = __dsub_rn(__dmul_rn(center, p_curr[id]), p_prev[id]);
        p_next[id] = __dadd_rn(lap, __dmul_rn(lam2, sum_nb));
        return;
    }

    // ---- Boundary voxel: locally reacting parallel-RLC material ---------------
    double pc = p_curr[id];
    // K̄ = number of neighbours outside the domain; Q̃ sums p over the in-domain
    // neighbours only. Same accumulation order and count increments as the CPU.
    double q = 0.0;
    double count = 0.0;
    if (i > 0) q = __dadd_rn(q, p_curr[id - s_x]); else count = __dadd_rn(count, 1.0);
    if (i + 1 < nx) q = __dadd_rn(q, p_curr[id + s_x]); else count = __dadd_rn(count, 1.0);
    if (j > 0) q = __dadd_rn(q, p_curr[id - nz]); else count = __dadd_rn(count, 1.0);
    if (j + 1 < ny) q = __dadd_rn(q, p_curr[id + nz]); else count = __dadd_rn(count, 1.0);
    if (kk > 0) q = __dadd_rn(q, p_curr[id - 1]); else count = __dadd_rn(count, 1.0);
    if (kk + 1 < nz) q = __dadd_rn(q, p_curr[id + 1]); else count = __dadd_rn(count, 1.0);

    double k_in = __dsub_rn(6.0, count);
    int mat = material_of_voxel[id];
    int nb = mat_n_branches[mat];
    double half_k = __dmul_rn(0.5, kdt);

    // a = (lambda/4) K̄ Σ α,  branch_sum = Σ α (D v̂ - (k F/2) ĝ)   (Eq. 3.139)
    double a = 0.0;
    double branch_sum = 0.0;
    for (int m = 0; m < nb; ++m) {
        int c = mat * mb + m;
        int idx = id * mb + m;
        double am = alpha[c];
        a = __dadd_rn(a, am);
        double dv = __dmul_rn(d_s[c], v[idx]);
        double fg = __dmul_rn(__dmul_rn(half_k, f_per_s[c]), g[idx]);
        branch_sum = __dadd_rn(branch_sum, __dmul_rn(am, __dsub_rn(dv, fg)));
    }
    a = __dmul_rn(a, __dmul_rn(__dmul_rn(0.25, lambda), count));

    double psi = __dsub_rn(2.0, __dmul_rn(lam2, k_in));
    double t1 = __dmul_rn(psi, pc);
    double t2 = __dmul_rn(__dsub_rn(a, 1.0), p_prev[id]);
    double t3 = __dmul_rn(lam2, q);
    double t4 = __dmul_rn(__dmul_rn(__dmul_rn(c_sound, lambda), count), branch_sum);
    double num = __dsub_rn(__dadd_rn(__dadd_rn(t1, t2), t3), t4);
    double pn = __ddiv_rn(num, __dadd_rn(1.0, a));

    // Eqs. (3.141)-(3.142): trapezoidal branch solve, in branch order.
    double two_c_k = __dmul_rn(__dmul_rn(2.0, c_sound), kdt);
    for (int m = 0; m < nb; ++m) {
        int c = mat * mb + m;
        int idx = id * mb + m;
        double v_old = v[idx];
        double g_old = g[idx];
        double slope = __ddiv_rn(__dsub_rn(pn, p_prev[id]), two_c_k);
        double brack = __dsub_rn(
            __dadd_rn(slope, __dmul_rn(dc[c], v_old)),
            __dmul_rn(f_per_s[c], g_old)
        );
        double v_new = __dmul_rn(alpha[c], brack);
        g[idx] = __dadd_rn(g_old, __dmul_rn(half_k, __dadd_rn(v_new, v_old)));
        v[idx] = v_new;
    }
    p_next[id] = pn;
}
