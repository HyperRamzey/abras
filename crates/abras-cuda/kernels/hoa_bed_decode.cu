// Order-7 HOA bed decode: the GPU copy of
// `abras_core::hoa::HoaBedDecoder::decode_interleaved` (`crates/abras-core/src/hoa.rs`).
//
// One thread per (feed, frame). Each thread replays the CPU loop exactly, in
// ascending ACN order from `acc = 0.0`:
//
//     acc = 0.0;
//     for (c = 0; c < terms; ++c)
//         if (w[c] != 0.0) acc = __dadd_rn(acc, __dmul_rn(w[c], frame[c]));
//
// `--fmad=false` is passed by the crate's NVRTC options and by the SASS audit;
// this file contains no fma, division, or square root (only ordered DMUL/DADD),
// so the result is bit-identical to the Rust reference.
//
// The `w[c] != 0.0` test is load-bearing, not an optimization: `0.0 * NaN` is
// NaN, while the CPU reference leaves the accumulator untouched, so a kernel
// that always multiplies produces a different bit pattern on zero-weight/NaN
// inputs. `hoa_bed_decode_gpu_is_bit_identical_to_the_cpu_reference` proves it
// with an all-zero weight row and a NaN-filled ACN column.
//
// `terms` is 64 in production. `ABRAS_SABOTAGE_HOA_BED_TERMS=1` makes the test
// harness pass 63 (dropping ACN 63, the highest order-7 term), which must turn
// that parity test red before the green run counts.
//
// Layout: `weights` is `[feed][acn]` row-major (`feeds * 64` doubles), `input`
// is `frames * 64` interleaved ACN/N3D frames, `out` is `[feed][frame]`
// row-major (`feeds * frames` doubles). Grid = ceil(feeds * frames / 128),
// block = 128 threads.
extern "C" __global__ void abras_hoa_bed_decode(
    const double* __restrict__ weights,
    const double* __restrict__ input,
    double* __restrict__ out,
    int frames,
    int feeds,
    int terms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= feeds * frames) return;
    int feed = idx / frames;
    int frame = idx - feed * frames;
    const double* w = weights + (long long)feed * 64;
    const double* src = input + (long long)frame * 64;
    double acc = 0.0;
    for (int c = 0; c < terms; ++c) {
        double wc = w[c];
        if (wc != 0.0) {
            acc = __dadd_rn(acc, __dmul_rn(wc, src[c]));
        }
    }
    out[idx] = acc;
}
