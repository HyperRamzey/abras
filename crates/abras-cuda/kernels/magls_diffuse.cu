// Batched solid-angle-weighted diffuse-field power of MagLS decoders.
//
// CPU reference (crates/abras-core/src/magls.rs: `decoder_diffuse_power`):
//
//     num = 0; den = 0
//     for q in 0..q_len:                    // quadrature nodes, ascending
//         pred = 0
//         for c in 0..n_ch:                 // ACN channels, ascending
//             pred = pred + dec[c] * sh_grid[q][c]      // real scale, then add
//         num = num + w[q] * |pred|^2
//         den = den + w[q]
//     power = num / max(den, 1e-30)
//
// One thread owns one decoder row (an anchor's left or right ear) and walks the
// nodes and channels in the same ascending order with explicit non-contracted
// IEEE-754 operations, so every result is bit-identical to the CPU function.
// The final division is one correctly-rounded `div.rn.f64` (the module's
// `ieee_div_sqrt` audit policy).

extern "C" __global__ void abras_magls_diffuse_powers(
    const double* __restrict__ dec_re,
    const double* __restrict__ dec_im,
    const double* __restrict__ sh_grid,
    const double* __restrict__ weights,
    double* __restrict__ out,
    int rows,
    int q_len,
    int n_ch
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    const double* dr = dec_re + (long long)r * (long long)n_ch;
    const double* di = dec_im + (long long)r * (long long)n_ch;
    double num = 0.0;
    double den = 0.0;
    for (int q = 0; q < q_len; ++q) {
        const double* y = sh_grid + (long long)q * (long long)n_ch;
        double pr = 0.0;
        double pi = 0.0;
        for (int c = 0; c < n_ch; ++c) {
            pr = __dadd_rn(pr, __dmul_rn(dr[c], y[c]));
            pi = __dadd_rn(pi, __dmul_rn(di[c], y[c]));
        }
        double ns = __dadd_rn(__dmul_rn(pr, pr), __dmul_rn(pi, pi));
        num = __dadd_rn(num, __dmul_rn(weights[q], ns));
        den = __dadd_rn(den, weights[q]);
    }
    out[r] = __ddiv_rn(num, fmax(den, 1e-30));
}
