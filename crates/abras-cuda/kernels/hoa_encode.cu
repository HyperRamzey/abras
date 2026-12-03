// Batched order-7 HOA encode: the GPU copy of `upmix::hoa_encode_bin_with_seeds`
// (the production per-bin encoder of the 2.0 -> order-7 upmixer).
//
// CPU reference (crates/abras-core/src/upmix.rs, `hoa_encode_bin_with_seeds`):
// every bin is encoded independently from eight host-computable inputs (the
// four complex primary/ambient samples) and the host-precomputed
// transcendentals. One thread owns one bin and replays the CPU's per-bin
// sequence with explicit non-contracted IEEE operations:
//
//   1. dir_sh = eval_sh_order7(az, 0), from the host `trig` table and the 64
//      host N3D norms (the same device recurrence as `hoa_sh.cu`);
//   2. y_sq = sum_{c ascending} dir[c]*dir[c];
//   3. ambient seed = a_l*seeds.left[c] + a_r*seeds.right[c];
//      orthogonalise against dir_sh (`dot`, `1/y_sq`, subtract), with the same
//      degenerate-seed fallback to `seeds.fallback`;
//   4. a_norm = sum |ambient|^2; e_primary_out = max(e_in - a_norm, 0);
//   5. primary = from_polar(sqrt(e_primary_out / y_sq), phase) * dir_sh, where
//      `cos(phase)`/`sin(phase)` are host-precomputed;
//   6. sh = primary + ambient; e_sh = sum |sh|^2.
//
// Every transcendental (`sin/cos` of m*az and of the phase), every square root
// and the phase itself are evaluated on the host with the reference libm;
// `__dadd_rn` / `__dsub_rn` / `__dmul_rn` / `__ddiv_rn` / `__dsqrt_rn` are the
// correctly-rounded IEEE operations, identical to Rust `+ - * / sqrt`. The
// thread-per-bin mapping is mandatory: the reductions in steps 2-4 are
// sequential in the CPU's channel order, so a warp/block reduction would
// reassociate them and break `to_bits` parity.
//
// `max_order` exists for the test-only sabotage lever that drops the
// highest-order SH block (pass 7 in production); channels above `max_order`
// are written as 0.0, exactly like the `hoa_sh.cu` drop-order7 ablation.
// `ABRAS_HOA_ENCODE_SABOTAGE_SKIP_ZERO_INIT` (preprocessor, never defined in
// production) replaces the ambient-accumulator zero-init with a poison value,
// so the parity harness's exact-silence and zero-ambient bins are shown to
// depend on that initialization.

#define ABRAS_HOA_ENCODE_ORDER 7
#define ABRAS_HOA_ENCODE_CH 64
// Per bin: x, cos(1*az)..cos(7*az), sin(1*az)..sin(7*az).
#define ABRAS_HOA_ENCODE_TRIG 15
// Per bin host scalars: e_in, e_ambient, a_energy, cos(phase), sin(phase).
#define ABRAS_HOA_ENCODE_SCALARS 5
// Per bin complex inputs: p_l, p_r, a_l, a_r (re, im interleaved).
#define ABRAS_HOA_ENCODE_IN 8
// Seed rows: left, right, fallback (real, 64 each).
#define ABRAS_HOA_ENCODE_SEED_ROWS 3

extern "C" __global__ void abras_hoa_encode(
    const double* __restrict__ trig,     // [bins][15]
    const double* __restrict__ norms,    // [64] N3D normalization, ACN order
    const double* __restrict__ in8,      // [bins][8] p_l,p_r,a_l,a_r re/im
    const double* __restrict__ scalars,  // [bins][5] e_in,e_ambient,a_energy,cos,sin
    const double* __restrict__ seeds,    // [3][64] left,right,fallback
    double* __restrict__ sh_re,          // [bins][64]
    double* __restrict__ sh_im,          // [bins][64]
    double* __restrict__ e_sh,           // [bins]
    double* __restrict__ amb_re,         // [bins][64] when write_all
    double* __restrict__ amb_im,         // [bins][64] when write_all
    double* __restrict__ prim_re,        // [bins][64] when write_all
    double* __restrict__ prim_im,        // [bins][64] when write_all
    double* __restrict__ dirsh,          // [bins][64] when write_all
    int bins,
    int max_order,
    int write_all
) {
    __shared__ double s_norm[ABRAS_HOA_ENCODE_CH];
    const int tid = threadIdx.x;
    if (tid < ABRAS_HOA_ENCODE_CH) s_norm[tid] = norms[tid];
    __syncthreads();

    const int b = blockIdx.x * blockDim.x + tid;
    if (b >= bins) return;

    const double* t = trig + (long long)b * ABRAS_HOA_ENCODE_TRIG;

    // ---- 1. dir_sh = eval_sh_order7(az, 0), channel-ascending. ----
    double dir[ABRAS_HOA_ENCODE_CH];
    const double x = t[0];
    for (int ch = 0; ch < ABRAS_HOA_ENCODE_CH; ++ch) {
        int n = 0;
        int base = 0;
        int dim = 1;
        for (; n <= ABRAS_HOA_ENCODE_ORDER; ++n) {
            base = n * n;
            dim = 2 * n + 1;
            if (ch < base + dim) break;
        }
        const int m = ch - base - n;
        const int am = m < 0 ? -m : m;

        double pmm = 1.0;
        if (am > 0) {
            const double somx2 =
                __dsqrt_rn(fmax(__dsub_rn(1.0, __dmul_rn(x, x)), 0.0));
            double fact = 1.0;
            for (int i = 1; i <= am; ++i) {
                pmm = __dmul_rn(pmm, __dmul_rn(fact, somx2));
                fact = __dadd_rn(fact, 2.0);
            }
        }
        double p;
        if (n == am) {
            p = pmm;
        } else {
            double pmmp1 = __dmul_rn(__dmul_rn(x, (double)(2 * am + 1)), pmm);
            if (n == am + 1) {
                p = pmmp1;
            } else {
                double pll = 0.0;
                for (int ll = am + 2; ll <= n; ++ll) {
                    const double lhs =
                        __dmul_rn(__dmul_rn((double)(2 * ll - 1), x), pmmp1);
                    const double rhs = __dmul_rn((double)(ll + am - 1), pmm);
                    pll = __ddiv_rn(__dsub_rn(lhs, rhs), (double)(ll - am));
                    pmm = pmmp1;
                    pmmp1 = pll;
                }
                p = pll;
            }
        }
        const double nrm = s_norm[ch];
        const double np = __dmul_rn(nrm, p);
        double v;
        if (m > 0) {
            v = __dmul_rn(np, t[am]);      // cos(am * az)
        } else if (m < 0) {
            v = __dmul_rn(np, t[7 + am]);  // sin(am * az)
        } else {
            v = np;
        }
        // Test-only ablation: drop the highest-order block.
        dir[ch] = (n > max_order) ? 0.0 : v;
    }
    if (write_all) {
        for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
            dirsh[(long long)b * ABRAS_HOA_ENCODE_CH + c] = dir[c];
        }
    }

    // ---- 2. y_sq, ascending channels. ----
    double y_sq = 0.0;
    for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
        y_sq = __dadd_rn(y_sq, __dmul_rn(dir[c], dir[c]));
    }

    const double* in = in8 + (long long)b * ABRAS_HOA_ENCODE_IN;
    const double pl_re = in[0];
    const double pl_im = in[1];
    const double pr_re = in[2];
    const double pr_im = in[3];
    const double al_re = in[4];
    const double al_im = in[5];
    const double ar_re = in[6];
    const double ar_im = in[7];
    const double* sc = scalars + (long long)b * ABRAS_HOA_ENCODE_SCALARS;
    const double e_in = sc[0];
    const double e_ambient = sc[1];
    const double a_energy = sc[2];
    const double phase_cos = sc[3];
    const double phase_sin = sc[4];

    double amb_re_l[ABRAS_HOA_ENCODE_CH];
    double amb_im_l[ABRAS_HOA_ENCODE_CH];
    for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
#ifdef ABRAS_HOA_ENCODE_SABOTAGE_SKIP_ZERO_INIT
        // Test-only ablation of the zero-init below: a poison value is the
        // deterministic stand-in for reading the deleted initialization. Bins
        // whose ambient branch is skipped (exact silence, zero ambient) then
        // disagree with the CPU reference, which is what reds the special-bin
        // parity test. Never defined in production builds.
        amb_re_l[c] = 1.0;
        amb_im_l[c] = -2.0;
#else
        amb_re_l[c] = 0.0;
        amb_im_l[c] = 0.0;
#endif
    }

    // ---- 3. ambient field. ----
    if (e_ambient > 0.0 && a_energy > 1e-30) {
        const double* sl = seeds;
        const double* sr = seeds + ABRAS_HOA_ENCODE_CH;
        const double* fb = seeds + 2 * ABRAS_HOA_ENCODE_CH;

        double seed_re[ABRAS_HOA_ENCODE_CH];
        double seed_im[ABRAS_HOA_ENCODE_CH];
        double dot_re = 0.0;
        double dot_im = 0.0;
        for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
            seed_re[c] = __dadd_rn(__dmul_rn(al_re, sl[c]), __dmul_rn(ar_re, sr[c]));
            seed_im[c] = __dadd_rn(__dmul_rn(al_im, sl[c]), __dmul_rn(ar_im, sr[c]));
            dot_re = __dadd_rn(dot_re, __dmul_rn(seed_re[c], dir[c]));
            dot_im = __dadd_rn(dot_im, __dmul_rn(seed_im[c], dir[c]));
        }
        const bool ortho = y_sq > 1e-30;
        const double inv_y_sq = ortho ? __ddiv_rn(1.0, y_sq) : 0.0;
        double proj_re = __dmul_rn(dot_re, inv_y_sq);
        double proj_im = __dmul_rn(dot_im, inv_y_sq);

        double vec_re[ABRAS_HOA_ENCODE_CH];
        double vec_im[ABRAS_HOA_ENCODE_CH];
        double nrm = 0.0;
        for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
            vec_re[c] = ortho
                ? __dsub_rn(seed_re[c], __dmul_rn(proj_re, dir[c]))
                : seed_re[c];
            vec_im[c] = ortho
                ? __dsub_rn(seed_im[c], __dmul_rn(proj_im, dir[c]))
                : seed_im[c];
            const double ns =
                __dadd_rn(__dmul_rn(vec_re[c], vec_re[c]),
                          __dmul_rn(vec_im[c], vec_im[c]));
            nrm = __dadd_rn(nrm, ns);
        }
        const double floor = __dmul_rn(1e-30, fmax(e_ambient, 1e-30));
        if (nrm <= floor) {
            // Degenerate: the ambient seed was parallel to the primary.
            const double sum_re = __dadd_rn(al_re, ar_re);
            const double sum_im = __dadd_rn(al_im, ar_im);
            const double sum_ns =
                __dadd_rn(__dmul_rn(sum_re, sum_re), __dmul_rn(sum_im, sum_im));
            const double al_ns =
                __dadd_rn(__dmul_rn(al_re, al_re), __dmul_rn(al_im, al_im));
            double amb_re_v;
            double amb_im_v;
            if (sum_ns > 1e-30) {
                amb_re_v = sum_re;
                amb_im_v = sum_im;
            } else if (al_ns > 1e-30) {
                amb_re_v = al_re;
                amb_im_v = al_im;
            } else {
                amb_re_v = ar_re;
                amb_im_v = ar_im;
            }
            double dot2_re = 0.0;
            double dot2_im = 0.0;
            for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
                vec_re[c] = __dmul_rn(amb_re_v, fb[c]);
                vec_im[c] = __dmul_rn(amb_im_v, fb[c]);
                dot2_re = __dadd_rn(dot2_re, __dmul_rn(vec_re[c], dir[c]));
                dot2_im = __dadd_rn(dot2_im, __dmul_rn(vec_im[c], dir[c]));
            }
            proj_re = __dmul_rn(dot2_re, inv_y_sq);
            proj_im = __dmul_rn(dot2_im, inv_y_sq);
            nrm = 0.0;
            for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
                vec_re[c] = ortho
                    ? __dsub_rn(vec_re[c], __dmul_rn(proj_re, dir[c]))
                    : vec_re[c];
                vec_im[c] = ortho
                    ? __dsub_rn(vec_im[c], __dmul_rn(proj_im, dir[c]))
                    : vec_im[c];
                const double ns =
                    __dadd_rn(__dmul_rn(vec_re[c], vec_re[c]),
                              __dmul_rn(vec_im[c], vec_im[c]));
                nrm = __dadd_rn(nrm, ns);
            }
        }
        if (nrm > 1e-30) {
            const double gain = __dsqrt_rn(__ddiv_rn(e_ambient, nrm));
            for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
                amb_re_l[c] = __dmul_rn(vec_re[c], gain);
                amb_im_l[c] = __dmul_rn(vec_im[c], gain);
            }
        }
    }

    // ---- 4. a_norm and e_primary_out. ----
    double a_norm = 0.0;
    for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
        const double ns =
            __dadd_rn(__dmul_rn(amb_re_l[c], amb_re_l[c]),
                      __dmul_rn(amb_im_l[c], amb_im_l[c]));
        a_norm = __dadd_rn(a_norm, ns);
    }
    const double e_primary_out = fmax(__dsub_rn(e_in, a_norm), 0.0);

    // ---- 5. primary scale c = from_polar(radius, phase) with host cos/sin. ----
    // The CPU reference always calls `from_polar`, even when the radius is the
    // literal 0.0: `0.0 * sin(phase)` is -0.0 for a negative sine, and that
    // signed zero propagates into `primary`. The multiply therefore stays
    // unconditional so the device matches the CPU's bits.
    double radius = 0.0;
    if (e_primary_out > 0.0 && y_sq > 1e-30) {
        radius = __dsqrt_rn(__ddiv_rn(e_primary_out, y_sq));
    }
    const double c_re = __dmul_rn(radius, phase_cos);
    const double c_im = __dmul_rn(radius, phase_sin);

    // ---- 6. primary + ambient, and the per-bin energy ledger. ----
    double sum = 0.0;
    for (int c = 0; c < ABRAS_HOA_ENCODE_CH; ++c) {
        const double pr = __dmul_rn(c_re, dir[c]);
        const double pi = __dmul_rn(c_im, dir[c]);
        const double sr = __dadd_rn(pr, amb_re_l[c]);
        const double si = __dadd_rn(pi, amb_im_l[c]);
        const long long idx = (long long)b * ABRAS_HOA_ENCODE_CH + c;
        sh_re[idx] = sr;
        sh_im[idx] = si;
        if (write_all) {
            prim_re[idx] = pr;
            prim_im[idx] = pi;
            amb_re[idx] = amb_re_l[c];
            amb_im[idx] = amb_im_l[c];
        }
        const double ns =
            __dadd_rn(__dmul_rn(sr, sr), __dmul_rn(si, si));
        sum = __dadd_rn(sum, ns);
    }
    e_sh[b] = sum;
}
