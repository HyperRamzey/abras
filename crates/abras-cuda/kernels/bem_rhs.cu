// W2-E-2: device green-function projection and RHS for the BEM reciprocal solve.
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
//
// Every non-trigonometric operation is an ordered IEEE-754 intrinsic
// (__dadd_rn / __dsub_rn / __dmul_rn / __ddiv_rn / __dsqrt_rn) in exactly the
// association of the CPU reference (`helmholtz_green`, `bem.rs`):
//   d   = x - y
//   r   = sqrt(((d0*d0 + d1*d1) + d2*d2)).max(1e-12)
//   inv = 1 / ((4*pi)*r)
//   kr  = k * r
//   g   = (cos kr * inv, -sin kr * inv)
// Those operations are correctly rounded and therefore bit-identical to the CPU.
//
// The only device transcendentals are sin/cos of the reduced argument, computed
// by the same self-contained three-part Cody-Waite reduction + fdlibm minimax
// kernels as `bem_assemble.cu` (the W2-E contract): no libdevice
// sin/cos/sincos call, no MUFU.SIN/MUFU.COS on any target. Measured against
// glibc on the BEM envelope: <= 1 ULP. `rint` compiles to a single FRND.F64.
//
// ptxas lowers __ddiv_rn/__dsqrt_rn to MUFU.RCP64H/MUFU.RSQ64H plus a DFMA
// Newton refinement: that is the hardware form of one correctly-rounded IEEE
// operation, and the only MUFU opcode this module may contain.
//
// Reduction contract (tolerance, not bit-exactness): `abras_bem_green_project`
// reduces the per-source j-sum with a fixed two-level tree (warp shuffle down
// 16..1, then the eight warp leaders in ascending order), and the eight
// `abras_bem_chief_weights` rows the same way. The CPU sums j ascending; the
// tree reassociates, so the parity gate is relative with an absolute floor,
// never `to_bits`.

// 4*pi, exact in f64 (0x1.921fb54442d18p+3); shipped, never folded with `inv`.
#define ABRAS_BEM_FOUR_PI 12.566370614359172

// ---------------------------------------------------------------------------
// Ordered-op f64 sin/cos: three-part Cody-Waite reduction + fdlibm kernels.
// Copied verbatim from `bem_assemble.cu` so both modules carry the same trig
// contract. Coefficients are fdlibm's (k_sin.c / k_cos.c).
// ---------------------------------------------------------------------------

__device__ __forceinline__ double abras_bem_sin_poly(double x) {
    double z = __dmul_rn(x, x);
    double v = __dmul_rn(x, z);
    double r = 1.58969099521155010221e-10;                        /* S6 */
    r = __dadd_rn(-2.50507602534068634195e-08, __dmul_rn(z, r));  /* S5 */
    r = __dadd_rn(2.75573137070700676789e-06, __dmul_rn(z, r));   /* S4 */
    r = __dadd_rn(-1.98412698298579493134e-04, __dmul_rn(z, r));  /* S3 */
    r = __dadd_rn(8.33333333332248946124e-03, __dmul_rn(z, r));   /* S2 */
    double w = __dadd_rn(-1.66666666666666324348e-01, __dmul_rn(z, r)); /* S1 */
    return __dadd_rn(x, __dmul_rn(v, w));
}

__device__ __forceinline__ double abras_bem_cos_poly(double x) {
    double z = __dmul_rn(x, x);
    double r = -1.13596475577881948265e-11;                       /* C6 */
    r = __dadd_rn(2.08757232129817482790e-09, __dmul_rn(z, r));   /* C5 */
    r = __dadd_rn(-2.75573143513906633035e-07, __dmul_rn(z, r));  /* C4 */
    r = __dadd_rn(2.48015872894767294178e-05, __dmul_rn(z, r));   /* C3 */
    r = __dadd_rn(-1.38888888888741095749e-03, __dmul_rn(z, r));  /* C2 */
    r = __dadd_rn(4.16666666666666019037e-02, __dmul_rn(z, r));   /* C1 */
    r = __dmul_rn(z, r);                                          /* z*P(z)   */
    double ax = fabs(x);
    if (ax < 0.3) {
        /* fdlibm small branch: 1 - (0.5*z - z*r), with 0.5*z exact. */
        double hz = __dmul_rn(0.5, z);
        return __dsub_rn(1.0, __dsub_rn(hz, __dmul_rn(z, r)));
    }
    /* fdlibm large branch: subtract a nearby exact qx to keep the tail bits. */
    double qx;
    if (ax > 0.78125) {
        qx = 0.28125;
    } else {
        unsigned long long bits = __double_as_longlong(ax);
        bits &= 0xFFFFFFFF00000000ULL;       /* __LO(qx) = 0 */
        bits -= 0x0020000000000000ULL;       /* __HI(qx) = __HI(ax) - 0x00200000 */
        qx = __longlong_as_double(bits);
    }
    double hz = __dsub_rn(__dmul_rn(0.5, z), qx);
    double a = __dsub_rn(1.0, qx);
    return __dsub_rn(a, __dsub_rn(hz, __dmul_rn(z, r)));
}

__device__ __forceinline__ void abras_bem_sincos(double x, double* out_s, double* out_c) {
    /* fdlibm three-part pi/2 split; n <= 2^20 so every n*part product is exact
     * and the reduced |r| <= pi/4. */
    double n = rint(__dmul_rn(x, 6.36619772367581382433e-01)); /* 2/pi */
    double r = __dsub_rn(x, __dmul_rn(n, 1.57079632673412561417e+00));
    r = __dsub_rn(r, __dmul_rn(n, 6.07710050630396597660e-11));
    r = __dsub_rn(r, __dmul_rn(n, 2.02226624871116645580e-21));
    double s = abras_bem_sin_poly(r);
    double c = abras_bem_cos_poly(r);
    int q = ((int)(long long)n) & 3; /* two's complement: -1 & 3 == 3 */
    if (q == 1) {
        double t = s;
        s = c;
        c = -t;
    } else if (q == 2) {
        s = -s;
        c = -c;
    } else if (q == 3) {
        double t = s;
        s = -c;
        c = t;
    }
    *out_s = s;
    *out_c = c;
}

// ---------------------------------------------------------------------------
// `helmholtz_green(k, x, y)` split into re/im, in the CPU's exact association.
// The caller holds x as three doubles and y as (rx, ry, rz).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void abras_bem_green(
    double x0, double x1, double x2,
    double y0, double y1, double y2,
    double k, double* out_re, double* out_im) {
    double d0 = __dsub_rn(x0, y0);
    double d1 = __dsub_rn(x1, y1);
    double d2 = __dsub_rn(x2, y2);
    double r2 = __dadd_rn(
        __dadd_rn(__dmul_rn(d0, d0), __dmul_rn(d1, d1)), __dmul_rn(d2, d2));
    double r = fmax(__dsqrt_rn(r2), 1e-12);
    double inv = __ddiv_rn(1.0, __dmul_rn(ABRAS_BEM_FOUR_PI, r));
    double kr = __dmul_rn(k, r);
    double s, c;
    abras_bem_sincos(kr, &s, &c);
    *out_re = __dmul_rn(c, inv);
    *out_im = __dmul_rn(-s, inv);
}

// Fixed two-level block reduction of (re, im). Block size is 256 (8 warps), so
// every launch uses the same tree: warp shuffle down 16..1, then the eight warp
// leaders summed in ascending warp order by thread 0. Deterministic across runs
// on one build; the reassociation vs the CPU's ascending sum is the documented
// tolerance.
__device__ __forceinline__ void abras_bem_block_reduce2(double* re, double* im) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double o_re = __shfl_down_sync(0xffffffffu, *re, off);
        double o_im = __shfl_down_sync(0xffffffffu, *im, off);
        if ((threadIdx.x & 31) < off) {
            *re = __dadd_rn(*re, o_re);
            *im = __dadd_rn(*im, o_im);
        }
    }
    __shared__ double s_re[8];
    __shared__ double s_im[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_re[warp] = *re;
        s_im[warp] = *im;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double re_acc = s_re[0];
        double im_acc = s_im[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            re_acc = __dadd_rn(re_acc, s_re[w]);
            im_acc = __dadd_rn(im_acc, s_im[w]);
        }
        *re = re_acc;
        *im = im_acc;
    }
}

// ---------------------------------------------------------------------------
// `abras_bem_chief_weights`: w_m = alpha * sum_j conj(C_{m,j}) * q_j, one block
// per CHIEF row (nc <= 12). The CPU (`solve_reciprocal_hrtfs_impl`) sums j
// ascending; the block tree reassociates, so the gate is tolerance.
// ---------------------------------------------------------------------------

extern "C" __global__ void abras_bem_chief_weights(
    const double* __restrict__ cm_re, /* [nc * n] */
    const double* __restrict__ cm_im, /* [nc * n] */
    const double* __restrict__ q_re,  /* [n] */
    const double* __restrict__ q_im,  /* [n] */
    double alpha,
    int n,
    int nc,
    double* __restrict__ w_re, /* [nc] */
    double* __restrict__ w_im  /* [nc] */
) {
    int m = blockIdx.x;
    if (m >= nc) return;
    long long base = (long long)m * n;
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        double cr = cm_re[base + j];
        double ci = cm_im[base + j];
        double qr = q_re[j];
        double qi = q_im[j];
        /* conj(C) * q: re = C.re*q.re + C.im*q.im, im = C.re*q.im - C.im*q.re */
        double pre = __dadd_rn(__dmul_rn(cr, qr), __dmul_rn(ci, qi));
        double pim = __dsub_rn(__dmul_rn(cr, qi), __dmul_rn(ci, qr));
        acc_re = __dadd_rn(acc_re, pre);
        acc_im = __dadd_rn(acc_im, pim);
    }
    abras_bem_block_reduce2(&acc_re, &acc_im);
    if (threadIdx.x == 0) {
        w_re[m] = __dmul_rn(acc_re, alpha);
        w_im[m] = __dmul_rn(acc_im, alpha);
    }
}

// ---------------------------------------------------------------------------
// `abras_bem_green_project`: one block per source r_src.
//   acc = sum_j q_j * G(y_j, r_src)            (block tree over j)
//   acc += sum_m w_m * G(x_m, r_src)           (thread 0, ascending m)
//   out = c_div(acc, G(0, r_src))              (thread 0)
// Matches `solve_reciprocal_hrtfs_impl`'s projection; `nc == 0` skips CHIEF.
// ---------------------------------------------------------------------------

extern "C" __global__ void abras_bem_green_project(
    const double* __restrict__ cen,    /* [3n], centroids y_j */
    const double* __restrict__ q_re,   /* [n] */
    const double* __restrict__ q_im,   /* [n] */
    const double* __restrict__ cw_re,  /* [nc] */
    const double* __restrict__ cw_im,  /* [nc] */
    const double* __restrict__ cpt,    /* [3*nc], CHIEF points x_m */
    const double* __restrict__ src,    /* [3*ns] */
    double k,
    int n,
    int nc,
    double* __restrict__ out_re, /* [ns] */
    double* __restrict__ out_im  /* [ns] */
) {
    int s_idx = blockIdx.x;
    double y0 = src[3 * s_idx + 0];
    double y1 = src[3 * s_idx + 1];
    double y2 = src[3 * s_idx + 2];

    double acc_re = 0.0;
    double acc_im = 0.0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        double gre, gim;
        abras_bem_green(cen[3 * j + 0], cen[3 * j + 1], cen[3 * j + 2], y0, y1, y2, k,
                        &gre, &gim);
        double qr = q_re[j];
        double qi = q_im[j];
        /* q_j * g: re = q.re*g.re - q.im*g.im, im = q.re*g.im + q.im*g.re */
        double pre = __dsub_rn(__dmul_rn(qr, gre), __dmul_rn(qi, gim));
        double pim = __dadd_rn(__dmul_rn(qr, gim), __dmul_rn(qi, gre));
        acc_re = __dadd_rn(acc_re, pre);
        acc_im = __dadd_rn(acc_im, pim);
    }
    abras_bem_block_reduce2(&acc_re, &acc_im);

    if (threadIdx.x == 0) {
        for (int m = 0; m < nc; ++m) {
            double gre, gim;
            abras_bem_green(cpt[3 * m + 0], cpt[3 * m + 1], cpt[3 * m + 2], y0, y1, y2, k,
                            &gre, &gim);
            double wr = cw_re[m];
            double wi = cw_im[m];
            /* w_m * g */
            double pre = __dsub_rn(__dmul_rn(wr, gre), __dmul_rn(wi, gim));
            double pim = __dadd_rn(__dmul_rn(wr, gim), __dmul_rn(wi, gre));
            acc_re = __dadd_rn(acc_re, pre);
            acc_im = __dadd_rn(acc_im, pim);
        }
        /* g_ref = G([0,0,0], r_src) */
        double gre, gim;
        abras_bem_green(0.0, 0.0, 0.0, y0, y1, y2, k, &gre, &gim);
        /* c_div(acc, g_ref): d = |g|^2.max(1e-30);
         * re = (a.re*b.re + a.im*b.im)/d, im = (a.im*b.re - a.re*b.im)/d */
        double d = __dadd_rn(__dmul_rn(gre, gre), __dmul_rn(gim, gim));
        d = fmax(d, 1e-30);
        out_re[s_idx] = __ddiv_rn(
            __dadd_rn(__dmul_rn(acc_re, gre), __dmul_rn(acc_im, gim)), d);
        out_im[s_idx] = __ddiv_rn(
            __dsub_rn(__dmul_rn(acc_im, gre), __dmul_rn(acc_re, gim)), d);
    }
}

// ---------------------------------------------------------------------------
// Verification-path RHS (`solve_direct_hrtf` is not wired to these; the core
// tests exercise them directly): the green fill then the CHIEF accumulation.
// Both are one thread per element and bit-exact modulo the <= 1 ULP trig.
// ---------------------------------------------------------------------------

extern "C" __global__ void abras_bem_green_rhs(
    const double* __restrict__ cen, /* [3n] */
    double k,
    double y0,
    double y1,
    double y2,
    int n,
    double* __restrict__ rhs_re, /* [n] */
    double* __restrict__ rhs_im  /* [n] */
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    abras_bem_green(cen[3 * j + 0], cen[3 * j + 1], cen[3 * j + 2], y0, y1, y2, k,
                    &rhs_re[j], &rhs_im[j]);
}

extern "C" __global__ void abras_bem_chief_rhs(
    const double* __restrict__ cm_re, /* [nc * n] */
    const double* __restrict__ cm_im, /* [nc * n] */
    const double* __restrict__ g_re,  /* [nc], g_int = alpha * G(x_m, r_src) */
    const double* __restrict__ g_im,  /* [nc] */
    int n,
    int nc,
    double* __restrict__ rhs_re, /* [n] */
    double* __restrict__ rhs_im  /* [n] */
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double re = rhs_re[j];
    double im = rhs_im[j];
    for (int m = 0; m < nc; ++m) {
        double cr = cm_re[(long long)m * n + j];
        double ci = cm_im[(long long)m * n + j];
        double gr = g_re[m];
        double gi = g_im[m];
        /* conj(C) * g_int: re = C.re*g.re + C.im*g.im, im = C.re*g.im - C.im*g.re */
        double pre = __dadd_rn(__dmul_rn(cr, gr), __dmul_rn(ci, gi));
        double pim = __dsub_rn(__dmul_rn(cr, gi), __dmul_rn(ci, gr));
        re = __dadd_rn(re, pre);
        im = __dadd_rn(im, pim);
    }
    rhs_re[j] = re;
    rhs_im[j] = im;
}

// ---------------------------------------------------------------------------
// Verification probe: the device green of one (x, y) pair, for the accuracy
// grid test against the host `helmholtz_green`. Not used in production.
// ---------------------------------------------------------------------------

extern "C" __global__ void abras_bem_green_probe(
    const double* __restrict__ xs, /* [3m] */
    const double* __restrict__ ys, /* [3m] */
    double k,
    int m,
    double* __restrict__ re, /* [m] */
    double* __restrict__ im  /* [m] */
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    abras_bem_green(xs[3 * i + 0], xs[3 * i + 1], xs[3 * i + 2], ys[3 * i + 0],
                    ys[3 * i + 1], ys[3 * i + 2], k, &re[i], &im[i]);
}
