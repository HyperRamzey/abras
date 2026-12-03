// Object-bound mix onto a speaker bed.
//
// CPU reference (crates/abras-spatial/src/lib.rs):
//   `ObjectPanner::pan`  ->  row[speaker] += gain * (pcm / 2^23)
// It starts from a +0.0 bed and visits objects in ascending id order, one
// statement per object and output. This kernel replays exactly that
// accumulation and nothing else.
//
// Thread mapping: one thread per output value, linear over the interleaved
// output (`index = sample * outputs + i`, `i` fastest). A warp therefore
// stores contiguous doubles and reads one contiguous gain/coefficient row per
// object; the per-object sample value is a single broadcast load.
//
// Numerics: the host keeps everything that is not the accumulation — the
// `pan_object` gain law and the `pcm / 2^23` scaling — and uploads per-object
// sample values plus gains. One ordered `__dmul_rn` and one ordered
// `__dadd_rn` per term means no FMA, no division, no square root and no
// transcendental, so the SASS audit runs with the strict
// `ieee_div_sqrt = false` policy.
//
// Zero terms are multiplied, not skipped. The CPU loop has no
// `w[c] != 0.0` skip (that skip belongs to the HOA bed decoder/encoder in
// abras-core, which can hand a NaN frame sample to a zero weight); replaying
// the multiply is what keeps a zero gain bit-identical here, including the
// signed-zero cases.
//
// `skip_object` is a test hook: production callers pass -1. The sabotage leg
// passes an object index, which removes exactly that object's term so the
// bit-exact parity test goes red and proves the accumulation is really used.

#include <cuda_runtime.h>

// gains: [n_objects][speakers]   values: [n_objects][samples]
// out:   [samples][speakers]
extern "C" __global__ void abras_pan_bed_mix(
    const double* __restrict__ gains,
    const double* __restrict__ values,
    double* __restrict__ out,
    int n_objects,
    int samples,
    int speakers,
    int skip_object) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= samples * speakers) {
        return;
    }
    const int speaker = idx % speakers;
    const int sample = idx / speakers;
    double acc = 0.0;
    for (int o = 0; o < n_objects; ++o) {
        if (o == skip_object) {
            continue;
        }
        const double gain = gains[(size_t)o * (size_t)speakers + (size_t)speaker];
        const double value = values[(size_t)o * (size_t)samples + (size_t)sample];
        acc = __dadd_rn(acc, __dmul_rn(gain, value));
    }
    out[idx] = acc;
}
