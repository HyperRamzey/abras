// W2-E: device assembly of the dense BEM double-layer matrix.
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
//
// Every non-trigonometric operation is an ordered IEEE-754 intrinsic
// (__dadd_rn / __dsub_rn / __dmul_rn / __ddiv_rn / __dsqrt_rn) in exactly the
// association of the CPU reference (`helmholtz_dgreen_dny` + `dense_matrix`):
//   d   = y - x
//   r   = sqrt(((d0*d0 + d1*d1) + d2*d2)).max(1e-12)
//   dn  = ((d0*n0 + d1*n1) + d2*n2) / r
//   inv = dn / (((4*pi)*r)*r)
//   kr  = k * r
//   e   = (cos kr, -sin kr)
//   m   = (-1, -kr) * e * inv * (-area_j)
// Those operations are correctly rounded and therefore bit-identical to the CPU.
//
// The only device transcendentals are sin/cos of the reduced argument. They are
// computed here by a self-contained three-part Cody-Waite reduction (exact for
// |kr| <= 2^20; the host plan rejects anything larger) plus fdlibm minimax
// kernels evaluated with the ordered-op intrinsics above. No libdevice
// sin/cos/sincos call appears anywhere in this module: double sin/cos under
// --fmad=false would contract to 39 fma.rn / 39 FFMA each, and no f64 MUFU.SIN/
// MUFU.COS exists on any target. `rint` compiles to a single FRND.F64.
//
// ptxas lowers __ddiv_rn/__dsqrt_rn to MUFU.RCP64H/MUFU.RSQ64H plus a DFMA
// Newton refinement: that is the hardware form of one correctly-rounded IEEE
// operation, and the only MUFU opcode this module may contain.

// 4*pi, exact in f64 (0x1.921fb54442d18p+3); shipped, never folded with `inv`.
#define ABRAS_BEM_FOUR_PI 12.566370614359172

// ---------------------------------------------------------------------------
// Ordered-op f64 sin/cos: three-part Cody-Waite reduction + fdlibm kernels.
// Coefficients are fdlibm's (k_sin.c / k_cos.c), already minimax on
// [-pi/4, pi/4]; the evaluation below mirrors fdlibm term-for-term with
// explicit round-to-nearest ops, so `--fmad=false` has nothing left to contract.
// Measured against glibc on the BEM envelope (|kr| <= 16): <= 1 ULP.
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
    /* fdlibm three-part pi/2 split (pio2_1, pio2_2, pio2_3). n <= 2^20 so every
     * n*part product is exact and the reduced |r| <= pi/4. */
    double n = rint(__dmul_rn(x, 6.36619772367581382433e-01)); /* 2/pi */
    double r = __dsub_rn(x, __dmul_rn(n, 1.57079632673412561417e+00));
    r = __dsub_rn(r, __dmul_rn(n, 6.07710050630396597660e-11));
    r = __dsub_rn(r, __dmul_rn(n, 2.02226624871116645580e-21));
    double s = abras_bem_sin_poly(r);
    double c = abras_bem_cos_poly(r);
    int q = ((int)(long long)n) & 3; /* two's complement: -1 & 3 == 3 */
#ifdef ABRAS_SABOTAGE_BEM_ASSEMBLY_TRIG_QUADRANT
    q = (q + 1) & 3; /* test-only: off-by-one quadrant, must red the ULP leg */
#endif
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
// Dense assembly: one thread per entry, 32x8 tiling (x = column, coalesced
// writes). Diagonal is bit-copied from `diag` with im = +0.0; the adjoint leg
// writes [j*n + i] directly (no post-transpose).
// ---------------------------------------------------------------------------

extern "C" __global__ void abras_bem_dense_assemble(
    const double* __restrict__ cen,   /* [3n], row-major x,y,z */
    const double* __restrict__ nrm,   /* [3n] */
    const double* __restrict__ area,  /* [n]  */
    const double* __restrict__ diag,  /* [n]  */
    double k,
    double* __restrict__ mat_re,
    double* __restrict__ mat_im,
    int n,
    int adjoint
) {
    int col = blockIdx.x * 32 + threadIdx.x; /* source element j */
    int row = blockIdx.y * 8 + threadIdx.y;  /* target element i */
    if (row >= n || col >= n) return;

    long long diag_idx = (long long)row * n + row;
    if (row == col) {
        mat_re[diag_idx] = diag[row];
        mat_im[diag_idx] = 0.0;
        return;
    }

    const double* xp = cen + 3 * row; /* x, target centroid */
    const double* yp = cen + 3 * col; /* y, source centroid */
    const double* np = nrm + 3 * col; /* n_y */

    double d0 = __dsub_rn(yp[0], xp[0]);
    double d1 = __dsub_rn(yp[1], xp[1]);
    double d2 = __dsub_rn(yp[2], xp[2]);
    double r2 = __dadd_rn(
        __dadd_rn(__dmul_rn(d0, d0), __dmul_rn(d1, d1)), __dmul_rn(d2, d2));
    double r = fmax(__dsqrt_rn(r2), 1e-12);

    double dn = __ddiv_rn(
        __dadd_rn(__dadd_rn(__dmul_rn(d0, np[0]), __dmul_rn(d1, np[1])),
                  __dmul_rn(d2, np[2])),
        r);
    double inv = __ddiv_rn(dn, __dmul_rn(__dmul_rn(ABRAS_BEM_FOUR_PI, r), r));
    double kr = __dmul_rn(k, r);

    double s, c;
    abras_bem_sincos(kr, &s, &c);
    /* e = (c, -s); m = (-1, -kr) * e:
     *   m.re = -c - kr*s,  m.im = s - kr*c  (negations are exact). */
    double m_re = __dsub_rn(-c, __dmul_rn(-kr, -s));
    double m_im = __dadd_rn(s, __dmul_rn(-kr, c));

#ifdef ABRAS_SABOTAGE_BEM_ASSEMBLY_DROP_AREA
    double scale = -1.0; /* test-only: skip the -area_j scale */
#else
    double scale = -area[col];
#endif
    double coeff_re = __dmul_rn(__dmul_rn(m_re, inv), scale);
    double coeff_im = __dmul_rn(__dmul_rn(m_im, inv), scale);

#ifdef ABRAS_SABOTAGE_BEM_ASSEMBLY_SWAP_ADJOINT
    long long idx = (long long)row * n + col; /* test-only: forward index */
#else
    long long idx = adjoint ? ((long long)col * n + row)
                            : ((long long)row * n + col);
#endif
    mat_re[idx] = coeff_re;
    mat_im[idx] = coeff_im;
}

// ---------------------------------------------------------------------------
// Verification probe: expose the same ordered-op sincos to the accuracy grid
// test (host glibc reference vs device). Not used by production assembly.
// ---------------------------------------------------------------------------

extern "C" __global__ void abras_bem_trig_probe(
    const double* __restrict__ in,
    double* __restrict__ out_s,
    double* __restrict__ out_c,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s, c;
    abras_bem_sincos(in[i], &s, &c);
    out_s[i] = s;
    out_c[i] = c;
}
