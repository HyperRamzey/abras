// Batched order-7 HOA rotation of a hop of 64-channel coefficient vectors.
//
// CPU reference (crates/abras-core/src/hoa.rs: `HoARotation::apply`, called once
// per frame by `apply_hop`):
//
//     for order n in 0..=7:
//         base = n*n; dim = 2n+1
//         for i in 0..dim:
//             out[base+i] = sum over j in 0..dim of m[base+i][base+j] * in[base+j]
//
// The matrix is block-diagonal per SH order and the CPU sum starts at 0.0 and
// accumulates ascending j, so one thread per (frame, output coefficient) with
// explicit non-contracted IEEE-754 multiply/add is bit-identical. `max_order`
// exists for the test-only sabotage that drops the highest-order block.

extern "C" __global__ void abras_hoa_rotate_hop(
    const double* __restrict__ matrix,
    const double* __restrict__ in,
    double* __restrict__ out,
    int frames,
    int max_order
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frames * 64) return;
    int frame = idx >> 6;
    int i = idx & 63;

    int base = 0;
    int dim = 1;
    int n = 0;
    for (; n <= max_order; ++n) {
        base = n * n;
        dim = 2 * n + 1;
        if (i < base + dim) break;
    }
    if (n > max_order || i < base) {
        out[idx] = 0.0;
        return;
    }

    const double* row = matrix + (long long)(base + (i - base)) * 64LL + (long long)base;
    const double* src = in + (long long)frame * 64LL + (long long)base;
    double acc = 0.0;
    for (int j = 0; j < dim; ++j) {
        acc = __dadd_rn(acc, __dmul_rn(row[j], src[j]));
    }
    out[idx] = acc;
}
