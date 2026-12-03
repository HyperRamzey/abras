// Zero-FMA ACA H-matrix BEM kernels: the device copy of `AcaHMatrix::apply`
// (forward and exact adjoint).
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
// Strictly uses __dadd_rn / __dsub_rn / __dmul_rn (zero DFMA/DMAD contractions).
// Device code performs no libm/transcendental work and no division: the ACA factors
// and the exact near-field coefficients are computed on the host by the same
// `aca_entry` expression the CPU operator uses, so every addend is bit-identical.
//
// The CPU operator computes, once per block b:
//   w_b[l] = sum_{c ascending} factor_b[l, c] * x[index_b[c]]
// and then, for every output element in block visitation order:
//   y[i] = diag_i * x[i];  then for each block: for l ascending: y[i] += A_b[l, row] * w_b[l]
// and finally the exact near-field entries in (block pair, row, column) order.
// `abras_bem_aca_w` reproduces the per-block sum with one thread per block and the same
// ascending accumulation; `abras_bem_aca_apply` reproduces the per-element chain with one
// thread per output element, walking that element's block list in storage order and then
// its near list, both in the exact CPU order. Splitting the per-block reduction into its
// own kernel is not an approximation: the CPU also computes `w_b` once per block, and the
// GPU thread evaluates the identical sequence of ordered multiplies and adds.

extern "C" __global__ void abras_bem_aca_w(
    const double* __restrict__ x_re,        // [n]
    const double* __restrict__ x_im,        // [n]
    const double* __restrict__ factor_re,   // concatenated rank x len, column-major
    const double* __restrict__ factor_im,   // concatenated rank x len, column-major
    const int* __restrict__ index_start,    // [block_count + 1] into index
    const int* __restrict__ index,          // source/target element ids in CPU order
    const int* __restrict__ factor_off,     // [block_count] offset of column 0
    const int* __restrict__ rank,           // [block_count]
    const int* __restrict__ w_off,          // [block_count] offset into w
    double* __restrict__ w_re,              // [sum rank]
    double* __restrict__ w_im,              // [sum rank]
    int block_count
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= block_count) return;
    int len = index_start[b + 1] - index_start[b];
    int r = rank[b];
    int fo = factor_off[b];
    int wo = w_off[b];
    const int* idx = index + index_start[b];
    for (int l = 0; l < r; ++l) {
        double acc_r = 0.0;
        double acc_i = 0.0;
        const double* fr = factor_re + fo + l * len;
        const double* fi = factor_im + fo + l * len;
        for (int c = 0; c < len; ++c) {
            int j = idx[c];
            double xr = x_re[j];
            double xi = x_im[j];
            double pr = __dsub_rn(__dmul_rn(fr[c], xr), __dmul_rn(fi[c], xi));
            double pi = __dadd_rn(__dmul_rn(fr[c], xi), __dmul_rn(fi[c], xr));
            acc_r = __dadd_rn(acc_r, pr);
            acc_i = __dadd_rn(acc_i, pi);
        }
        w_re[wo + l] = acc_r;
        w_im[wo + l] = acc_i;
    }
}

// One thread per output element. The CSR lists are built on the host in exactly the
// order `AcaHMatrix::apply` visits blocks and near entries for that element.
extern "C" __global__ void abras_bem_aca_apply(
    const double* __restrict__ x_re,        // [n]
    const double* __restrict__ x_im,        // [n]
    const double* __restrict__ diag,        // [n] exact solid-angle diagonal
    const int* __restrict__ entry_start,    // [n + 1] block entries per output element
    const int* __restrict__ entry_rank,     // [entries]
    const int* __restrict__ entry_factor,   // [entries] factor offset + row/col at l = 0
    const int* __restrict__ entry_stride,   // [entries] block rows/cols
    const int* __restrict__ entry_w,        // [entries] offset into w
    const double* __restrict__ factor_re,   // concatenated rank x len, column-major
    const double* __restrict__ factor_im,   // concatenated rank x len, column-major
    const double* __restrict__ w_re,        // [sum rank]
    const double* __restrict__ w_im,        // [sum rank]
    const int* __restrict__ near_start,     // [n + 1] exact near entries per output element
    const int* __restrict__ near_index,     // [near] input element id
    const double* __restrict__ near_cr,     // [near] exact complex coefficient
    const double* __restrict__ near_ci,     // [near]
    double* __restrict__ y_re,              // [n]
    double* __restrict__ y_im,              // [n]
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double acc_r = __dmul_rn(x_re[i], diag[i]);
    double acc_i = __dmul_rn(x_im[i], diag[i]);
    for (int e = entry_start[i]; e < entry_start[i + 1]; ++e) {
        int r = entry_rank[e];
        int fo = entry_factor[e];
        int st = entry_stride[e];
        int wo = entry_w[e];
        for (int l = 0; l < r; ++l) {
            double fr = factor_re[fo + l * st];
            double fi = factor_im[fo + l * st];
            double wr = w_re[wo + l];
            double wi = w_im[wo + l];
            double pr = __dsub_rn(__dmul_rn(fr, wr), __dmul_rn(fi, wi));
            double pi = __dadd_rn(__dmul_rn(fr, wi), __dmul_rn(fi, wr));
            acc_r = __dadd_rn(acc_r, pr);
            acc_i = __dadd_rn(acc_i, pi);
        }
    }
    for (int e = near_start[i]; e < near_start[i + 1]; ++e) {
        int j = near_index[e];
        double cr = near_cr[e];
        double ci = near_ci[e];
        double pr = __dsub_rn(__dmul_rn(cr, x_re[j]), __dmul_rn(ci, x_im[j]));
        double pi = __dadd_rn(__dmul_rn(cr, x_im[j]), __dmul_rn(ci, x_re[j]));
        acc_r = __dadd_rn(acc_r, pr);
        acc_i = __dadd_rn(acc_i, pi);
    }
    y_re[i] = acc_r;
    y_im[i] = acc_i;
}
