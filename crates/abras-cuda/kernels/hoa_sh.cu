// Batched order-7 real spherical harmonics (ACN channel order, N3D normalization).
//
// CPU reference (crates/abras-core/src/hoa.rs: `eval_sh_order7`, line 146):
//
//     x = sin(el_rad).clamp(-1, 1)
//     for n in 0..=7:
//         for m in -n..=n:                       // ACN: channel n*n + n + m
//             am   = |m|
//             norm = sqrt((2n+1) * (n-am)! / (n+am)!) * (sqrt(2) if am > 0)
//             p    = assoc_legendre(n, am, x)    // no Condon-Shortley phase
//             out  = m > 0 ? (norm * p) * cos(am * az)
//                  : m < 0 ? (norm * p) * sin(am * az)
//                  :           norm * p
//
// Parallel mapping: one thread per (direction, ACN channel) output element.
// Each thread evaluates exactly the same per-channel product as the CPU; there
// is no cross-channel reduction, so the output is a pure elementwise function
// and no summation-order question arises.
//
// Bit-exactness rests on three deliberate choices:
//   1. Every transcendental is evaluated on the host. `x = sin(el).clamp(-1,1)`
//      and the seven `cos(m*az)` / `sin(m*az)` pairs arrive precomputed in
//      `trig`; CUDA `sin`/`cos` are not correctly rounded and would break
//      `to_bits` parity with the platform libm the CPU reference uses.
//   2. The 64 N3D normalization factors are precomputed on the host with the
//      reference expression and staged through shared memory, so no constant
//      is recomputed differently on device.
//   3. The Legendre recurrence and the final product use explicit
//      `__dmul_rn` / `__dadd_rn` / `__dsub_rn` / `__ddiv_rn` / `__dsqrt_rn`
//      in the CPU's operation order: `sqrt` and `div.rn.f64` are IEEE
//      correctly rounded, identical to Rust `f64::sqrt` and `/`. ptxas expands
//      them to MUFU + DFMA refinement, the hardware implementation of one
//      correctly-rounded IEEE operation; that is the module's `ieee_div_sqrt`
//      audit policy, not an arithmetic contraction.
//
// Test-only ablations (prepended by the harness at compile time, never
// present in the audited source):
//   ABRAS_HOA_SH_SABOTAGE_DROP_ORDER7      drops the highest order block.
//   ABRAS_HOA_SH_SABOTAGE_REORDER_TERMS    swaps the subtraction operands in
//                                          the Legendre recurrence.

#define ABRAS_HOA_ORDER 7
#define ABRAS_HOA_CH 64
// Per direction: x, cos(1*az)..cos(7*az), sin(1*az)..sin(7*az).
#define ABRAS_HOA_TRIG 15

extern "C" __global__ void abras_hoa_sh_order7(
    const double* __restrict__ trig,   // [dirs][ABRAS_HOA_TRIG]
    const double* __restrict__ norms,  // [ABRAS_HOA_CH] N3D normalization, ACN order
    double* __restrict__ out,          // [dirs][ABRAS_HOA_CH]
    int dirs
) {
    // Shared-memory constants: one copy of the 64 normalization factors per block.
    __shared__ double s_norm[ABRAS_HOA_CH];
    const int tid = threadIdx.x;
    if (tid < ABRAS_HOA_CH) s_norm[tid] = norms[tid];
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= dirs * ABRAS_HOA_CH) return;

    const int dir = idx >> 6;
    const int ch = idx & 63;

    // ACN decode: order n owns channels [n*n, n*n + 2n], channel offset n + m.
    int n = 0;
    int base = 0;
    int dim = 1;
    for (; n <= ABRAS_HOA_ORDER; ++n) {
        base = n * n;
        dim = 2 * n + 1;
        if (ch < base + dim) break;
    }
    const int m = ch - base - n;
    const int am = m < 0 ? -m : m;

#ifdef ABRAS_HOA_SH_SABOTAGE_DROP_ORDER7
    // Test-only ablation: truncate the expansion at order 6.
    if (n == ABRAS_HOA_ORDER) {
        out[idx] = 0.0;
        return;
    }
#endif

    const double* t = trig + (long long)dir * ABRAS_HOA_TRIG;
    const double x = t[0];

    // assoc_legendre(n, am, x) — the CPU recurrence in hoa.rs:99, same order.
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
#ifdef ABRAS_HOA_SH_SABOTAGE_REORDER_TERMS
                // Test-only ablation: reversed subtraction operands.
                pll = __ddiv_rn(__dsub_rn(rhs, lhs), (double)(ll - am));
#else
                pll = __ddiv_rn(__dsub_rn(lhs, rhs), (double)(ll - am));
#endif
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
    out[idx] = v;
}
