// Bit-exact GPU copy of the maximally sparse ternary velvet-noise generator
// (crates/abras-core/src/room.rs: `generate_velvet_noise`).
//
// The sequence is defined by a single sequential PCG64 stream: each pulse consumes one
// `next_f64()` draw for its grid jitter and one `next_u64()` draw for its sign, and the
// loop terminates when the jittered index leaves the buffer. That dependency chain
// cannot be parallelised without changing the draws, so one thread replays the exact
// CPU stream and draw order; the kernel is the canonical sequence, not an approximation.
//
// PCG64 here is the CPU `Pcg64`: 128-bit LCG with multiplier
// 0x2360ED051FC65DA44385DF649FCCF645, XSL-RR 128/64 output, seeding
// `state = 0; inc = (stream << 1) | 1; discard; state += seed; discard`.
// `unsigned __int128` is used in device code (nvcc lowers it to 64-bit multiplies);
// exactness is checked against the CPU generator by the core parity tests.

#define ABRAS_PCG_MULT_LO 0x4385DF649FCCF645ull
#define ABRAS_PCG_MULT_HI 0x2360ED051FC65DA4ull

__device__ __forceinline__ unsigned __int128 abras_pcg_mult(void) {
    return ((unsigned __int128)ABRAS_PCG_MULT_HI << 64) | (unsigned __int128)ABRAS_PCG_MULT_LO;
}

__device__ __forceinline__ unsigned long long abras_pcg64_next(
    unsigned __int128& state,
    unsigned __int128 inc
) {
    unsigned __int128 old = state;
    state = old * abras_pcg_mult() + inc;
    unsigned long long old_lo = (unsigned long long)old;
    unsigned long long old_hi = (unsigned long long)(old >> 64);
    unsigned long long xorshifted = old_hi ^ old_lo;
    unsigned int rot = (unsigned int)((old >> 122) & 63);
    return (xorshifted >> rot) | (xorshifted << ((64u - rot) & 63u));
}

__device__ __forceinline__ double abras_pcg64_f64(
    unsigned __int128& state,
    unsigned __int128 inc
) {
    // CPU: ((next_u64() >> 11) as f64) * 2^-53
    const double inv_2_53 = 1.0 / 9007199254740992.0; // 2^53
    return __dmul_rn((double)(abras_pcg64_next(state, inc) >> 11), inv_2_53);
}

extern "C" __global__ void abras_velvet_noise_f64(
    double* __restrict__ out,
    int len,
    double td,
    unsigned long long seed,
    unsigned long long stream
) {
    // One canonical stream; the generation loop is sequential by definition.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (len <= 0) return;

    unsigned __int128 inc = ((unsigned __int128)stream << 1) | 1;
    unsigned __int128 state = 0;
    (void)abras_pcg64_next(state, inc);          // Pcg64::new discard
    state += (unsigned __int128)seed;
    (void)abras_pcg64_next(state, inc);          // Pcg64::new discard

    double one_less_td = __dsub_rn(td, 1.0);
    unsigned long long m = 0;
    for (;;) {
        double base = __dmul_rn((double)m, td);
        double u = abras_pcg64_f64(state, inc);
        double idxf = floor(__dadd_rn(base, __dmul_rn(u, one_less_td)));
        long long idx = (long long)idxf;
        if (idx >= (long long)len) break;
        unsigned long long r = abras_pcg64_next(state, inc);
        out[idx] = ((r & 1ull) == 0ull) ? 1.0 : -1.0;
        m += 1ull;
    }
}
