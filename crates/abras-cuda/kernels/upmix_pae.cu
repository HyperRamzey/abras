// Per-bin PAE (primary/ambient extraction) decomposition for the 2.0 bed upmixer.
//
// CPU reference (crates/abras-core/src/upmix.rs):
//   `pae_decompose_bin`       — quadrature-ambient variant (Legacy / Immersive3d)
//   `pae_decompose_bin_exact` — He residual split `a = x - p` (ExactItu / HOA)
// including the 5-bin triangular covariance smoothing of `Upmixer::smoothed_cov`.
//
// One thread owns one bin and replays the CPU expression tree in the same order:
// every multiply/add/subtract/divide/sqrt below is an explicit IEEE-754
// round-to-nearest operation, never contracted (nvcc --fmad=false plus
// -Xcompiler -ffp-contract=off). The only documented deviation is
// `f64::hypot` in the eigenvector normalisation: the device computes the
// correctly-rounded `sqrt(a*a + b*b)` instead of the CPU's scaling `hypot`,
// which the core parity test bounds in ULP.

struct abras_c64 {
    double re;
    double im;
};

__device__ __forceinline__ double abras_norm_sq(struct abras_c64 a) {
    return __dadd_rn(__dmul_rn(a.re, a.re), __dmul_rn(a.im, a.im));
}

__device__ __forceinline__ struct abras_c64 abras_cadd(struct abras_c64 a, struct abras_c64 b) {
    struct abras_c64 r;
    r.re = __dadd_rn(a.re, b.re);
    r.im = __dadd_rn(a.im, b.im);
    return r;
}

__device__ __forceinline__ struct abras_c64 abras_cmul(struct abras_c64 a, struct abras_c64 b) {
    struct abras_c64 r;
    r.re = __dsub_rn(__dmul_rn(a.re, b.re), __dmul_rn(a.im, b.im));
    r.im = __dadd_rn(__dmul_rn(a.re, b.im), __dmul_rn(a.im, b.re));
    return r;
}

__device__ __forceinline__ struct abras_c64 abras_cscale(struct abras_c64 a, double s) {
    struct abras_c64 r;
    r.re = __dmul_rn(a.re, s);
    r.im = __dmul_rn(a.im, s);
    return r;
}

__device__ __forceinline__ struct abras_c64 abras_cconj(struct abras_c64 a) {
    struct abras_c64 r;
    r.re = a.re;
    r.im = -a.im;
    return r;
}

// `f64::hypot(a, b)` for the non-negative covariance eigenvector entries here;
// documented deviation: correctly-rounded sqrt of the rounded sum of squares.
__device__ __forceinline__ double abras_hypot_nonneg(double a, double b) {
    double s = __dadd_rn(__dmul_rn(a, a), __dmul_rn(b, b));
    return __dsqrt_rn(fmax(s, 0.0));
}

extern "C" __global__ void abras_upmix_pae_bins(
    const double* __restrict__ xl_re,
    const double* __restrict__ xl_im,
    const double* __restrict__ xr_re,
    const double* __restrict__ xr_im,
    const double* __restrict__ r11,
    const double* __restrict__ r22,
    const double* __restrict__ r12_re,
    const double* __restrict__ r12_im,
    double* __restrict__ p_l_re,
    double* __restrict__ p_l_im,
    double* __restrict__ p_r_re,
    double* __restrict__ p_r_im,
    double* __restrict__ a_l_re,
    double* __restrict__ a_l_im,
    double* __restrict__ a_r_re,
    double* __restrict__ a_r_im,
    double* __restrict__ centerness,
    int nb,
    int exact
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nb) return;

    // Upmixer::smoothed_cov: 5-bin triangular smoothing, indices clamped.
    int k_m2 = k > 1 ? k - 2 : 0;
    int k_m1 = k > 0 ? k - 1 : 0;
    int k_p1 = (k + 1 < nb) ? k + 1 : nb - 1;
    int k_p2 = (k + 2 < nb) ? k + 2 : nb - 1;

    double sr11 = __dmul_rn(0.1, r11[k_m2]);
    sr11 = __dadd_rn(sr11, __dmul_rn(0.2, r11[k_m1]));
    sr11 = __dadd_rn(sr11, __dmul_rn(0.4, r11[k]));
    sr11 = __dadd_rn(sr11, __dmul_rn(0.2, r11[k_p1]));
    sr11 = __dadd_rn(sr11, __dmul_rn(0.1, r11[k_p2]));

    double sr22 = __dmul_rn(0.1, r22[k_m2]);
    sr22 = __dadd_rn(sr22, __dmul_rn(0.2, r22[k_m1]));
    sr22 = __dadd_rn(sr22, __dmul_rn(0.4, r22[k]));
    sr22 = __dadd_rn(sr22, __dmul_rn(0.2, r22[k_p1]));
    sr22 = __dadd_rn(sr22, __dmul_rn(0.1, r22[k_p2]));

    double sr12_re = __dmul_rn(0.1, r12_re[k_m2]);
    sr12_re = __dadd_rn(sr12_re, __dmul_rn(0.2, r12_re[k_m1]));
    sr12_re = __dadd_rn(sr12_re, __dmul_rn(0.4, r12_re[k]));
    sr12_re = __dadd_rn(sr12_re, __dmul_rn(0.2, r12_re[k_p1]));
    sr12_re = __dadd_rn(sr12_re, __dmul_rn(0.1, r12_re[k_p2]));

    double sr12_im = __dmul_rn(0.1, r12_im[k_m2]);
    sr12_im = __dadd_rn(sr12_im, __dmul_rn(0.2, r12_im[k_m1]));
    sr12_im = __dadd_rn(sr12_im, __dmul_rn(0.4, r12_im[k]));
    sr12_im = __dadd_rn(sr12_im, __dmul_rn(0.2, r12_im[k_p1]));
    sr12_im = __dadd_rn(sr12_im, __dmul_rn(0.1, r12_im[k_p2]));

    struct abras_c64 xl;
    xl.re = xl_re[k];
    xl.im = xl_im[k];
    struct abras_c64 xr;
    xr.re = xr_re[k];
    xr.im = xr_im[k];

    double p_lr = 0.0, p_li = 0.0, p_rr = 0.0, p_ri = 0.0;
    double a_lr = 0.0, a_li = 0.0, a_rr = 0.0, a_ri = 0.0;
    double cent = 0.0;

    double e_in = __dadd_rn(abras_norm_sq(xl), abras_norm_sq(xr));
    double tr = __dadd_rn(sr11, sr22);
    if (!(tr <= 1e-24 || e_in <= 1e-30)) {
        double diff = __dsub_rn(sr11, sr22);
        struct abras_c64 r12;
        r12.re = sr12_re;
        r12.im = sr12_im;
        double r12_abs2 = abras_norm_sq(r12);
        double disc = __dadd_rn(__dmul_rn(diff, diff), __dmul_rn(4.0, r12_abs2));
        disc = __dsqrt_rn(fmax(disc, 0.0));
        double lam1 = __dmul_rn(0.5, __dadd_rn(tr, disc));
        double lam2 = fmax(__dmul_rn(0.5, __dsub_rn(tr, disc)), 0.0);

        struct abras_c64 v1_0;
        struct abras_c64 v1_1;
        double a_mag, b_mag, cos_phi;
        if (r12_abs2 > 1e-30) {
            double r12_abs = __dsqrt_rn(r12_abs2);
            struct abras_c64 phase;
            phase.re = __ddiv_rn(sr12_re, r12_abs);
            phase.im = __ddiv_rn(sr12_im, r12_abs);
            double a = (sr11 >= sr22) ? __dsub_rn(lam1, sr22) : r12_abs;
            double b = (sr11 >= sr22) ? r12_abs : __dsub_rn(lam1, sr11);
            double nrm = fmax(abras_hypot_nonneg(a, b), 1e-24);
            a = __ddiv_rn(a, nrm);
            b = __ddiv_rn(b, nrm);
            v1_0.re = a;
            v1_0.im = 0.0;
            v1_1 = abras_cscale(abras_cconj(phase), b);
            a_mag = a;
            b_mag = b;
            cos_phi = phase.re;
        } else if (sr11 >= sr22) {
            v1_0.re = 1.0;
            v1_0.im = 0.0;
            v1_1.re = 0.0;
            v1_1.im = 0.0;
            a_mag = 1.0;
            b_mag = 0.0;
            cos_phi = 0.0;
        } else {
            v1_0.re = 0.0;
            v1_0.im = 0.0;
            v1_1.re = 1.0;
            v1_1.im = 0.0;
            a_mag = 0.0;
            b_mag = 1.0;
            cos_phi = 0.0;
        }

        // v2 = [-conj(v1_1), conj(v1_0)]
        struct abras_c64 v2_0;
        v2_0.re = -v1_1.re;
        v2_0.im = v1_1.im;
        struct abras_c64 v2_1 = abras_cconj(v1_0);

        struct abras_c64 proj1 =
            abras_cadd(abras_cmul(abras_cconj(v1_0), xl), abras_cmul(abras_cconj(v1_1), xr));
        struct abras_c64 proj2 =
            abras_cadd(abras_cmul(abras_cconj(v2_0), xl), abras_cmul(abras_cconj(v2_1), xr));

        double raw_coh = __ddiv_rn(__dsub_rn(lam1, lam2), fmax(lam1, 1e-24));
        raw_coh = fmin(fmax(raw_coh, 0.0), 1.0);
        double p_frac = __dmul_rn(raw_coh, raw_coh);
        double w_p = __dsqrt_rn(p_frac);
        double w_a1 = __dsqrt_rn(fmax(__dsub_rn(1.0, p_frac), 0.0));

        struct abras_c64 pl = abras_cscale(abras_cmul(proj1, v1_0), w_p);
        struct abras_c64 pr = abras_cscale(abras_cmul(proj1, v1_1), w_p);

        struct abras_c64 r1_l = abras_cscale(abras_cmul(proj1, v1_0), w_a1);
        struct abras_c64 r1_r = abras_cscale(abras_cmul(proj1, v1_1), w_a1);
        struct abras_c64 rot_l;
        rot_l.re = -r1_l.im;
        rot_l.im = r1_l.re;
        struct abras_c64 rot_r;
        rot_r.re = r1_r.im;
        rot_r.im = -r1_r.re;

        struct abras_c64 al = abras_cadd(rot_l, abras_cmul(proj2, v2_0));
        struct abras_c64 ar = abras_cadd(rot_r, abras_cmul(proj2, v2_1));

        double e_p = __dadd_rn(abras_norm_sq(pl), abras_norm_sq(pr));
        double e_a_target = fmax(__dsub_rn(e_in, e_p), 0.0);
        double e_a_cur = __dadd_rn(abras_norm_sq(al), abras_norm_sq(ar));
        if (e_a_cur > 1e-30 && e_a_target > 0.0) {
            double s = __dsqrt_rn(__ddiv_rn(e_a_target, e_a_cur));
            al = abras_cscale(al, s);
            ar = abras_cscale(ar, s);
        } else if (e_a_target <= 0.0) {
            al.re = 0.0;
            al.im = 0.0;
            ar.re = 0.0;
            ar.im = 0.0;
        }

        cent = __dmul_rn(__dmul_rn(__dmul_rn(2.0, a_mag), b_mag), fmax(cos_phi, 0.0));
        cent = fmin(fmax(cent, 0.0), 1.0);

        p_lr = pl.re;
        p_li = pl.im;
        p_rr = pr.re;
        p_ri = pr.im;
        a_lr = al.re;
        a_li = al.im;
        a_rr = ar.re;
        a_ri = ar.im;
    }

    // pae_decompose_bin_exact: residual split `a = x - p` (also on the
    // short-circuit path, where p = 0 so a = x).
    if (exact) {
        a_lr = __dsub_rn(xl.re, p_lr);
        a_li = __dsub_rn(xl.im, p_li);
        a_rr = __dsub_rn(xr.re, p_rr);
        a_ri = __dsub_rn(xr.im, p_ri);
    }

    p_l_re[k] = p_lr;
    p_l_im[k] = p_li;
    p_r_re[k] = p_rr;
    p_r_im[k] = p_ri;
    a_l_re[k] = a_lr;
    a_l_im[k] = a_li;
    a_r_re[k] = a_rr;
    a_r_im[k] = a_ri;
    centerness[k] = cent;
}
