// Order-7 HOA bed encode: the transpose of the bed decode MAC
// (`hoa_bed_decode.cu`, the GPU copy of
// `abras_core::hoa::HoaBedDecoder::decode_interleaved`).
//
// The CPU reference is `abras_core::gpu_hoa::hoa_bed_encode_cpu`, which is the
// exact transpose of the decode loop: with the same `[feed][acn]` weight rows,
//
//     for s in 0..terms:                     // feeds, ascending
//         x = feeds[s][frame]
//         for c in 0..64:                    // ACN, ascending
//             if w[s][c] != 0.0
//                 out[frame][c] = __dadd_rn(out[frame][c], __dmul_rn(w[s][c], x))
//
// One thread owns one (frame, ACN channel) output and replays that ascending
// feed accumulation from 0.0 with explicit non-contracted IEEE operations, so
// the result is bit-identical to the CPU reference.
//
// The `w != 0.0` test is load-bearing, not an optimization: `0.0 * NaN` is NaN,
// while the reference skips the term, so a kernel that always multiplies
// produces a different bit pattern on zero-weight/NaN inputs.
// `hoa_bed_encode_gpu_is_bit_identical_to_the_cpu_reference` proves it.
//
// `terms` is `feeds` in production. The sabotage leg passes `feeds - 1`,
// dropping the last feed's contribution, which must turn the parity test red
// before the green run counts.
//
// Layout: `weights` is `[feed][acn]` row-major (`feeds * 64` doubles), `input`
// is `[feed][frame]` row-major (`feeds * frames` doubles), `out` is
// `[frame][acn]` row-major (`frames * 64` doubles). Grid =
// ceil(frames * 64 / 128), block = 128 threads.
extern "C" __global__ void abras_hoa_bed_encode(
    const double* __restrict__ weights,
    const double* __restrict__ input,
    double* __restrict__ out,
    int frames,
    int feeds,
    int terms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frames * 64) return;
    int frame = idx >> 6;
    int c = idx & 63;

    // Defensive: `terms` is validated on the host, but never read past `feeds`.
    int n_terms = terms < feeds ? terms : feeds;
    double acc = 0.0;
    for (int s = 0; s < n_terms; ++s) {
        double w = weights[(long long)s * 64 + c];
        if (w != 0.0) {
            acc = __dadd_rn(acc, __dmul_rn(w, input[(long long)s * frames + frame]));
        }
    }
    out[idx] = acc;
}
