// World-Space NUPOLA late-bus kernels (`plus.rs`: `LateHoaBus`).
//
// The bus convolves 17 speaker feeds (LFE excluded) with 128 world-space HOA filter
// groups (2 ears x 64 HOA channels), then decodes the HOA bus to two ear spectra with
// a pose-folded MagLS decoder D'(k) = D(k) * R. Folded filter spectra are uploaded once
// per synthesis and stay resident; only the current input block spectra cross H2D per
// hop (`abras_pose_bus_store`), and only the two decoded ear spectra cross D2H.
//
// CPU reference (crates/abras-core/src/plus.rs, `late_hoa_mac_cpu` / `late_hoa_decode_cpu`):
//
//     for g in 0..groups:                       // g = ear * hoa + i
//         for k in 0..nbins:
//             acc = 0
//             for p in 0..parts:                // head partitions, then tail partitions
//                 for ch in 0..channels:        // frozen speaker order, LFE excluded
//                     acc = acc + x[p][ch][k] * h[g][p][ch][k]
//             y[g][k] = acc
//     for e in 0..ears:
//         for k in 0..nbins:
//             acc = 0
//             for i in 0..hoa:
//                 acc = acc + d[e][i][k] * y[e * hoa + i][k]
//             z[e][k] = acc
//
// Filters are laid out `[g][p][ch][bin]`, so within one output group the terms of
// partition p are `channels * nbins` contiguous complex values and channel `ch` is the
// term-major stride the CPU loops walk. Partition 0 is the current input block (staged
// spectrum); partitions p >= 1 read the resident input delay line.
//
// Compiled with nvcc --fmad=false -Xcompiler -ffp-contract=off: __dmul_rn/__dadd_rn/
// __dsub_rn are explicit IEEE-754 round-to-nearest operations, never contracted, and
// every multiply/add is applied in the same order as the CPU reference, so the decoded
// spectra are bit-identical.

#include <stdint.h>

extern "C" __global__ void abras_pose_bus_store(
    const double* __restrict__ x_re,
    const double* __restrict__ x_im,
    double* __restrict__ ring_re,
    double* __restrict__ ring_im,
    int n,
    int pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t o = (int64_t)pos * (int64_t)n + (int64_t)i;
    ring_re[o] = x_re[i];
    ring_im[o] = x_im[i];
}

// One thread per (output group, bin). `pbase` is the first tail partition's base inside
// a group (0 for a head-level launch); partition p of this level starts at
// `pbase + p * channels * nbins`.
extern "C" __global__ void abras_pose_bus_mac(
    const double* __restrict__ xnew_re,
    const double* __restrict__ xnew_im,
    const double* __restrict__ ring_re,
    const double* __restrict__ ring_im,
    const double* __restrict__ h_re,
    const double* __restrict__ h_im,
    double* __restrict__ y_re,
    double* __restrict__ y_im,
    int nbins,
    int channels,
    int parts,
    int fdl,
    int pos,
    int gstride,
    int pbase
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int g = blockIdx.y;
    if (k >= nbins) return;

    double ar = 0.0;
    double ai = 0.0;
    int64_t row = (int64_t)channels * (int64_t)nbins;
    for (int p = 0; p < parts; ++p) {
        const double* xr;
        const double* xi;
        if (p == 0) {
            xr = xnew_re;
            xi = xnew_im;
        } else {
            int slot = pos + fdl - p;
            if (slot >= fdl) slot -= fdl;
            int64_t base = (int64_t)slot * row;
            xr = ring_re + base;
            xi = ring_im + base;
        }
        int64_t hb = (int64_t)g * (int64_t)gstride + (int64_t)pbase + (int64_t)p * row;
        for (int c = 0; c < channels; ++c) {
            int64_t idx = (int64_t)c * (int64_t)nbins + (int64_t)k;
            double xrv = xr[idx];
            double xiv = xi[idx];
            double hrv = h_re[hb + idx];
            double hiv = h_im[hb + idx];
            // Complex::mul operand order: (xr*hr - xi*hi, xr*hi + xi*hr).
            double pr = __dsub_rn(__dmul_rn(xrv, hrv), __dmul_rn(xiv, hiv));
            double pi = __dadd_rn(__dmul_rn(xrv, hiv), __dmul_rn(xiv, hrv));
            ar = __dadd_rn(ar, pr);
            ai = __dadd_rn(ai, pi);
        }
    }
    int64_t out = (int64_t)g * (int64_t)nbins + (int64_t)k;
    y_re[out] = ar;
    y_im[out] = ai;
}

// One thread per (ear, bin): D'(k) is `[ear][hoa][bin]`, the bus accumulator is
// `[ear * hoa + i][bin]`; the contraction order is HOA index ascending.
extern "C" __global__ void abras_pose_bus_decode(
    const double* __restrict__ y_re,
    const double* __restrict__ y_im,
    const double* __restrict__ d_re,
    const double* __restrict__ d_im,
    double* __restrict__ z_re,
    double* __restrict__ z_im,
    int nbins,
    int hoa,
    int ears
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int e = blockIdx.y;
    if (k >= nbins || e >= ears) return;

    double ar = 0.0;
    double ai = 0.0;
    int64_t base = (int64_t)e * (int64_t)hoa * (int64_t)nbins;
    for (int i = 0; i < hoa; ++i) {
        int64_t idx = base + (int64_t)i * (int64_t)nbins + (int64_t)k;
        double dr = d_re[idx];
        double di = d_im[idx];
        double yr = y_re[idx];
        double yi = y_im[idx];
        double pr = __dsub_rn(__dmul_rn(dr, yr), __dmul_rn(di, yi));
        double pi = __dadd_rn(__dmul_rn(dr, yi), __dmul_rn(di, yr));
        ar = __dadd_rn(ar, pr);
        ai = __dadd_rn(ai, pi);
    }
    int64_t out = (int64_t)e * (int64_t)nbins + (int64_t)k;
    z_re[out] = ar;
    z_im[out] = ai;
}
