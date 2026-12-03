// Zero-FMA 3D Standard Rectilinear (SRL) FDTD Acoustic Wave Solver Kernel for ABRAS.
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
// Strictly uses IEEE-754 __dadd_rn / __dsub_rn / __dmul_rn / __ddiv_rn in the exact
// operand and accumulation order of `FdtdSolver3d::simulate` (room.rs), so the
// uniform-medium device field is bit-identical to the CPU solver:
//   * interior voxels: neighbour sum accumulated left-to-right, then
//     `(center*p - p_prev) + lam2*sum` with `center = 2 - 6*lam2`;
//   * shell voxels: `lap` accumulates (p_nb - p_c) differences and the update
//     divides by `1 + g` per voxel (no host-precomputed reciprocal).
// The division is the only IEEE operation ptxas lowers with DFMA (the correctly
// rounded `div.rn.f64` microcode), which is why this kernel carries the
// `ieee_div_sqrt` SASS-audit policy.

extern "C" __global__ void abras_fdtd_3d_srl_step(
    const double* __restrict__ p_prev,
    const double* __restrict__ p_curr,
    double* __restrict__ p_next,
    int nx,
    int ny,
    int nz,
    double lam2,
    double half_lam_beta
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    int s_x = ny * nz;
    int id = i * s_x + j * nz + k;

    // Interior: `(2 - 6*lam2) p - p_prev + lam2 * sum_nb` (same order as CPU).
    if (i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && k > 0 && k + 1 < nz) {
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

    // Boundary voxel: same `lap`/`K¯` accumulation and per-voxel division as CPU.
    double pc = p_curr[id];
    double lap = 0.0;
    int kb = 0;
    if (i > 0) lap = __dadd_rn(lap, __dsub_rn(p_curr[id - s_x], pc)); else kb++;
    if (i + 1 < nx) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + s_x], pc)); else kb++;
    if (j > 0) lap = __dadd_rn(lap, __dsub_rn(p_curr[id - nz], pc)); else kb++;
    if (j + 1 < ny) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + nz], pc)); else kb++;
    if (k > 0) lap = __dadd_rn(lap, __dsub_rn(p_curr[id - 1], pc)); else kb++;
    if (k + 1 < nz) lap = __dadd_rn(lap, __dsub_rn(p_curr[id + 1], pc)); else kb++;

    double g = __dmul_rn(half_lam_beta, (double)kb);
    double two_pc = __dmul_rn(2.0, pc);
    double lam_lap = __dmul_rn(lam2, lap);
    double num = __dsub_rn(
        __dadd_rn(two_pc, lam_lap),
        __dmul_rn(__dsub_rn(1.0, g), p_prev[id])
    );
    p_next[id] = __ddiv_rn(num, __dadd_rn(1.0, g));
}

extern "C" __global__ void abras_fdtd_record_receivers(
    const double* __restrict__ p_curr,
    const int* __restrict__ rec_ids,
    double* __restrict__ rec_out,
    int n_rec,
    int step
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rec) return;
    rec_out[step * n_rec + r] = p_curr[rec_ids[r]];
}

// ---------------------------------------------------------------------------
// Temporal-blocked 3D SRL FDTD step: TB consecutive time steps per launch.
//
// Scheme 2 (redundant-halo slab time skewing), instantiated twice:
//   * `abras_fdtd_3d_srl_step_tb4`: TB=4, interior 8 x 8 x 16, extended
//     16 x 16 x 24 (98304 B shared), one block per SM;
//   * `abras_fdtd_3d_srl_step_tb2`: TB=2, interior 8 x 8 x 8, extended
//     12 x 12 x 12 (27648 B shared), three blocks per SM.
// Each block loads its halo-extended slab once from global; the valid region
// shrinks by one plane per step, so after TB steps exactly the interior is
// valid. Halo planes are redundantly recomputed by neighbouring blocks.
//
// `tb_steps` (1..TB) selects how many skewed steps one launch executes; it is
// TB in production. `tb_steps = 1` on the TB=4 instantiation is the occupancy
// control: same 96 KiB slab and block shape, one step of work per launch.
//
// Per-cell arithmetic is copied operation-for-operation from
// `abras_fdtd_3d_srl_step` (same __dadd_rn/__dsub_rn/__dmul_rn order, same
// boundary __ddiv_rn by `1 + g`, same `center = 2 - 6*lam2`), so the field is
// bit-identical to the per-step path. Receivers are recorded from the current
// shared plane BEFORE each update, exactly like the per-step kernel.
//
// `sabotage_halo != 0` is the ABRAS_SABOTAGE_FDTD_TB_HALO test ablation: the
// halo cells are loaded correctly but never advanced (their temporal halo
// stays frozen at the time-block entry), so interior cells within TB of a
// block boundary read a stale temporal halo and the bit-compare test must
// turn red.
//
// Both instantiations are opt-in performance selectors, never the default:
// `AbrasCudaRuntime::run_fdtd_3d_simulation` runs the per-step kernel unless
// ABRAS_FDTD_TB4=1 selects Tb=4 or ABRAS_FDTD_TB2=1 selects Tb=2 (Tb=2 wins
// if both are set). Measured on sm_120 (RTX 5070, driver 620.85.02) at
// 256^3 x 1000 steps: per-step 1.7188 s, Tb=2 2.5227 s (0.68x), Tb=4
// 4.0603 s (0.42x), Tb=1 occupancy control 7.3847 s (0.23x); at 64^3 x 1000
// steps: 0.0328 / 0.0722 (0.45x) / 0.1119 s (0.29x). All paths execute at the
// same f64 voxel-update roofline, so the redundant halo (1.48x the updates for
// Tb=2, 2.44x for Tb=4) is a straight loss on this GPU. Reprint the table with
// `bench_fdtd_temporal_blocking --ignored --nocapture`.
// ---------------------------------------------------------------------------
template <int TB, int BX, int BY, int BZ>
__device__ __forceinline__ void fdtd_tb_body(
    double* __restrict__ smem,
    const double* __restrict__ p_prev,
    const double* __restrict__ p_curr,
    double* __restrict__ p_out_prev,
    double* __restrict__ p_out_curr,
    const int* __restrict__ rec_ids,
    double* __restrict__ rec_out,
    int nx,
    int ny,
    int nz,
    double lam2,
    double half_lam_beta,
    int n_rec,
    int step_base,
    int sabotage_halo,
    int tb_steps
) {
    constexpr int EX = BX + 2 * TB;
    constexpr int EY = BY + 2 * TB;
    constexpr int EZ = BZ + 2 * TB;
    constexpr int CELLS = EX * EY * EZ;
    constexpr int SX = EY * EZ;
    constexpr int SZ = EZ;

    // s_a holds time s-1 at entry, s_b holds time s.
    double* s_a = smem;
    double* s_b = smem + CELLS;

    const int tid = threadIdx.x;
    const int nthr = blockDim.x;

    const int i0 = (int)blockIdx.x * BX;
    const int j0 = (int)blockIdx.y * BY;
    const int k0 = (int)blockIdx.z * BZ;
    // Unclamped extended origins; out-of-domain local cells stay zero and are
    // never read (domain-boundary cells use the `kb` boundary formula).
    const long long gx0 = (long long)i0 - TB;
    const long long gy0 = (long long)j0 - TB;
    const long long gz0 = (long long)k0 - TB;
    const long long sx_glob = (long long)ny * nz;

    // Load the halo-extended slab once; the skewed updates reuse it.
    for (int e = tid; e < CELLS; e += nthr) {
        int ex = e / SX;
        int rem = e - ex * SX;
        int ey = rem / SZ;
        int ez = rem - ey * SZ;
        long long i = gx0 + ex;
        long long j = gy0 + ey;
        long long k = gz0 + ez;
        double pv = 0.0;
        double cu = 0.0;
        if (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz) {
            long long id = i * sx_glob + j * nz + k;
            pv = p_prev[id];
            cu = p_curr[id];
        }
        s_a[e] = pv;
        s_b[e] = cu;
    }
    __syncthreads();

    double* cur = s_b;  // time s + t
    double* prev = s_a; // time s + t - 1, overwritten in place with s + t + 1

    for (int t = 0; t < tb_steps; ++t) {
        // Record p_curr BEFORE this step's update, from the owning block only.
        for (int rr = tid; rr < n_rec; rr += nthr) {
            int rid = rec_ids[rr];
            int ri = rid / (ny * nz);
            int rrem = rid - ri * (ny * nz);
            int rj = rrem / nz;
            int rk = rrem - rj * nz;
            if (ri >= i0 && ri < i0 + BX &&
                rj >= j0 && rj < j0 + BY &&
                rk >= k0 && rk < k0 + BZ) {
                int lx = ri - (int)gx0;
                int ly = rj - (int)gy0;
                int lz = rk - (int)gz0;
                rec_out[(step_base + t) * n_rec + rr] =
                    cur[lx * SX + ly * SZ + lz];
            }
        }

        // Valid computation region at step t: the extended slab shrunk by
        // (t+1) planes on each side, clamped to the domain (local coords).
        long long one = (long long)(t + 1);
        long long lx_lo = (long long)(TB - i0) > one
                              ? (long long)(TB - i0)
                              : one;
        long long lx_hi = (long long)nx + TB - i0 <
                                  (long long)(EX - (t + 1))
                              ? (long long)nx + TB - i0
                              : (long long)(EX - (t + 1));
        long long ly_lo = (long long)(TB - j0) > one
                              ? (long long)(TB - j0)
                              : one;
        long long ly_hi = (long long)ny + TB - j0 <
                                  (long long)(EY - (t + 1))
                              ? (long long)ny + TB - j0
                              : (long long)(EY - (t + 1));
        long long lz_lo = (long long)(TB - k0) > one
                              ? (long long)(TB - k0)
                              : one;
        long long lz_hi = (long long)nz + TB - k0 <
                                  (long long)(EZ - (t + 1))
                              ? (long long)nz + TB - k0
                              : (long long)(EZ - (t + 1));

        for (int e = tid; e < CELLS; e += nthr) {
            int ex = e / SX;
            int rem = e - ex * SX;
            int ey = rem / SZ;
            int ez = rem - ey * SZ;
            if ((long long)ex < lx_lo || (long long)ex >= lx_hi ||
                (long long)ey < ly_lo || (long long)ey >= ly_hi ||
                (long long)ez < lz_lo || (long long)ez >= lz_hi) {
                continue;
            }
            // Test ablation: leave the temporal halo frozen at the time-block
            // entry so interior cells near a block edge read stale planes.
            if (sabotage_halo != 0 &&
                (ex < TB || ex >= TB + BX ||
                 ey < TB || ey >= TB + BY ||
                 ez < TB || ez >= TB + BZ)) {
                continue;
            }

            long long i = gx0 + ex;
            long long j = gy0 + ey;
            long long k = gz0 + ez;
            int idl = e;

            // Interior: `(2 - 6*lam2) p - p_prev + lam2 * sum_nb` (same order).
            if (i > 0 && i + 1 < nx && j > 0 && j + 1 < ny && k > 0 && k + 1 < nz) {
                double sum_nb = cur[idl - SX];
                sum_nb = __dadd_rn(sum_nb, cur[idl + SX]);
                sum_nb = __dadd_rn(sum_nb, cur[idl - SZ]);
                sum_nb = __dadd_rn(sum_nb, cur[idl + SZ]);
                sum_nb = __dadd_rn(sum_nb, cur[idl - 1]);
                sum_nb = __dadd_rn(sum_nb, cur[idl + 1]);
                double center = __dsub_rn(2.0, __dmul_rn(6.0, lam2));
                double tval = __dsub_rn(__dmul_rn(center, cur[idl]), prev[idl]);
                prev[idl] = __dadd_rn(tval, __dmul_rn(lam2, sum_nb));
                continue;
            }

            // Boundary voxel: same `lap`/kb accumulation and per-voxel division.
            double pc = cur[idl];
            double lap = 0.0;
            int kb = 0;
            if (i > 0) lap = __dadd_rn(lap, __dsub_rn(cur[idl - SX], pc)); else kb++;
            if (i + 1 < nx) lap = __dadd_rn(lap, __dsub_rn(cur[idl + SX], pc)); else kb++;
            if (j > 0) lap = __dadd_rn(lap, __dsub_rn(cur[idl - SZ], pc)); else kb++;
            if (j + 1 < ny) lap = __dadd_rn(lap, __dsub_rn(cur[idl + SZ], pc)); else kb++;
            if (k > 0) lap = __dadd_rn(lap, __dsub_rn(cur[idl - 1], pc)); else kb++;
            if (k + 1 < nz) lap = __dadd_rn(lap, __dsub_rn(cur[idl + 1], pc)); else kb++;

            double g = __dmul_rn(half_lam_beta, (double)kb);
            double two_pc = __dmul_rn(2.0, pc);
            double lam_lap = __dmul_rn(lam2, lap);
            double num = __dsub_rn(
                __dadd_rn(two_pc, lam_lap),
                __dmul_rn(__dsub_rn(1.0, g), prev[idl])
            );
            prev[idl] = __ddiv_rn(num, __dadd_rn(1.0, g));
        }
        __syncthreads();
        double* swap_tmp = cur;
        cur = prev;
        prev = swap_tmp;
    }

    // Store only the interior final states (t = s+TB-1 in `prev`, t = s+TB in
    // `cur`).
    for (int e = tid; e < CELLS; e += nthr) {
        int ex = e / SX;
        int rem = e - ex * SX;
        int ey = rem / SZ;
        int ez = rem - ey * SZ;
        if (ex < TB || ex >= TB + BX ||
            ey < TB || ey >= TB + BY ||
            ez < TB || ez >= TB + BZ) {
            continue;
        }
        long long i = gx0 + ex;
        long long j = gy0 + ey;
        long long k = gz0 + ez;
        if (i >= nx || j >= ny || k >= nz) {
            continue; // partial block at the domain high edge
        }
        long long id = i * sx_glob + j * nz + k;
        p_out_prev[id] = prev[e];
        p_out_curr[id] = cur[e];
    }
}

extern "C" __global__ void abras_fdtd_3d_srl_step_tb4(
    const double* __restrict__ p_prev,
    const double* __restrict__ p_curr,
    double* __restrict__ p_out_prev,
    double* __restrict__ p_out_curr,
    const int* __restrict__ rec_ids,
    double* __restrict__ rec_out,
    int nx,
    int ny,
    int nz,
    double lam2,
    double half_lam_beta,
    int n_rec,
    int step_base,
    int sabotage_halo,
    int tb_steps
) {
    extern __shared__ double smem[];
    fdtd_tb_body<4, 8, 8, 16>(
        smem, p_prev, p_curr, p_out_prev, p_out_curr, rec_ids, rec_out,
        nx, ny, nz, lam2, half_lam_beta, n_rec, step_base, sabotage_halo,
        tb_steps);
}

extern "C" __global__ void abras_fdtd_3d_srl_step_tb2(
    const double* __restrict__ p_prev,
    const double* __restrict__ p_curr,
    double* __restrict__ p_out_prev,
    double* __restrict__ p_out_curr,
    const int* __restrict__ rec_ids,
    double* __restrict__ rec_out,
    int nx,
    int ny,
    int nz,
    double lam2,
    double half_lam_beta,
    int n_rec,
    int step_base,
    int sabotage_halo,
    int tb_steps
) {
    extern __shared__ double smem[];
    fdtd_tb_body<2, 8, 8, 8>(
        smem, p_prev, p_curr, p_out_prev, p_out_curr, rec_ids, rec_out,
        nx, ny, nz, lam2, half_lam_beta, n_rec, step_base, sabotage_halo,
        tb_steps);
}
