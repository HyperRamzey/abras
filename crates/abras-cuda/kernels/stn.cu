// Streaming-STN (Fierro & Valimaki) two-stage STFT-median batch kernels.
//
// The GPU path reproduces `abras_core::stn::StnDecomposer::process` for a fresh
// decomposer on one whole block. Every kernel below uses explicit ordered IEEE
// double operations (`__dadd_rn`/`__dsub_rn`/`__dmul_rn`/__ddiv_rn/__dsqrt_rn)
// in the CPU's operation order, so the windowed frames, the DIT FFT, the
// magnitudes, the exact medians and the overlap-add are bit-identical to the
// CPU reference. The squared-sine fuzzy membership is the one deliberate
// exception: `f64::sin` is a host libm call (CUDA libdevice sin expands to
// contracted DFMA and can never pass the zero-FMA audit), so the mask uses a
// host-fitted degree-10 polynomial in `z = x^2` for `sin^2(x)`, evaluated with
// ordered mul/add. Its measured max error on [0, pi/2] is ~1.1e-15.
//
// Compiled with: nvcc --fmad=false -Xcompiler -ffp-contract=off -O3
//
// Test-only ablations are selected by the ABRAS_STN_SABOTAGE_* defines that
// `StnSabotage::define` prepends; the audited production source defines none.

// frames[f*n + i] = x[i + (f+1)*hop - n] * win[i] (zero before the stream start).
extern "C" __global__ void abras_stn_frames_f64(
    const double* __restrict__ x,
    const double* __restrict__ win,
    double* __restrict__ frames,
    int n,
    int hop,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx / n;
    int i = idx - f * n;
    int s = i + (f + 1) * hop - n;
#ifdef ABRAS_STN_SABOTAGE_SKIP_WINDOW
    frames[idx] = (s >= 0) ? x[s] : 0.0;
#else
    frames[idx] = (s >= 0) ? __dmul_rn(x[s], win[i]) : 0.0;
#endif
}

// out[i] = in[bitrev[i]] per frame (out-of-place bit reversal, CPU plan order).
extern "C" __global__ void abras_stn_bitrev_f64(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    const int* __restrict__ bitrev,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx / n;
    int i = idx - f * n;
    int src = f * n + bitrev[i];
    out_re[idx] = in_re[src];
    out_im[idx] = in_im[src];
}

// One DIT stage per frame; thread t owns butterfly k = t % half in block
// blk = t / half of frame f. Twiddles are the CPU plan's flattened tables:
// stage `half` uses tw[half - 1 + k].
extern "C" __global__ void abras_stn_stage_f64(
    const double* __restrict__ in_re,
    const double* __restrict__ in_im,
    const double* __restrict__ tw_re,
    const double* __restrict__ tw_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n,
    int half,
    int per_frame,
    int total
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    int f = t / per_frame;
    int u = t - f * per_frame;
    int blk = u / half;
    int k = u - blk * half;
    int a = f * n + blk * (half << 1) + k;
    int b = a + half;

    double ar = in_re[a];
    double ai = in_im[a];
    double br = in_re[b];
    double bi = in_im[b];
    double wr = tw_re[half - 1 + k];
    double wi = tw_im[half - 1 + k];

    double vr = __dsub_rn(__dmul_rn(br, wr), __dmul_rn(bi, wi));
    double vi = __dadd_rn(__dmul_rn(br, wi), __dmul_rn(bi, wr));

    out_re[a] = __dadd_rn(ar, vr);
    out_im[a] = __dadd_rn(ai, vi);
    out_re[b] = __dsub_rn(ar, vr);
    out_im[b] = __dsub_rn(ai, vi);
}

// In-place 1/n inverse scaling over all frames.
extern "C" __global__ void abras_stn_scale_f64(
    double* __restrict__ re,
    double* __restrict__ im,
    double scale,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    re[idx] = __dmul_rn(re[idx], scale);
    im[idx] = __dmul_rn(im[idx], scale);
}

// Hermitian half-spectrum packing, exactly as `FftPlan::irfft` packs it:
// scratch[0] = Re(bins[0]); scratch[k] = bins[k] and scratch[n-k] = conj(bins[k])
// for 1 <= k < nb-1; scratch[nb-1] = Re(bins[nb-1]).
extern "C" __global__ void abras_stn_pack_herm_f64(
    const double* __restrict__ bins_re,
    const double* __restrict__ bins_im,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int n,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int nb = (n >> 1) + 1;
    int f = idx / n;
    int i = idx - f * n;
    int base = f * nb;
    if (i == 0 || i == nb - 1) {
        out_re[idx] = bins_re[base + i];
        out_im[idx] = 0.0;
    } else if (i < nb) {
        out_re[idx] = bins_re[base + i];
        out_im[idx] = bins_im[base + i];
    } else {
        int k = n - i;
        out_re[idx] = bins_re[base + k];
        out_im[idx] = -bins_im[base + k];
    }
}

// mag = sqrt(re^2 + im^2), the CPU `Complex::norm` exactly. The FFT output is
// laid out `n_frames x n` (full spectrum); only the first `nb` bins per frame
// are kept, in a compact `n_frames x nb` array.
extern "C" __global__ void abras_stn_mag_f64(
    const double* __restrict__ re,
    const double* __restrict__ im,
    double* __restrict__ mag,
    int nb,
    int n,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx / nb;
    int k = idx - f * nb;
    int src = f * n + k;
    double r = re[src];
    double i = im[src];
    mag[idx] = __dsqrt_rn(__dadd_rn(__dmul_rn(r, r), __dmul_rn(i, i)));
}

// Horizontal median per bin over the last `win` frames (win = 2*h_half + 1,
// odd, <= 17). The CPU ring is pre-seeded with `h_half` zero frames, so the
// window `[f - 2*h_half, f]` reads zero magnitudes for frames before the stream
// start and the first real emission is `f = h_half`.
extern "C" __global__ void abras_stn_hmedian_f64(
    const double* __restrict__ mag,
    double* __restrict__ mh,
    int nb,
    int win,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx / nb;
    int k = idx - f * nb;
    double v[17];
#ifdef ABRAS_STN_SABOTAGE_HMEDIAN_NEWEST
    for (int m = 0; m < win; ++m) {
        v[m] = mag[idx];
    }
#else
    for (int m = 0; m < win; ++m) {
        int src = f - win + 1 + m;
        v[m] = (src >= 0) ? mag[src * nb + k] : 0.0;
    }
#endif
    // Insertion sort, ascending (values are finite magnitudes).
    for (int a = 1; a < win; ++a) {
        double key = v[a];
        int b = a - 1;
        while (b >= 0 && v[b] > key) {
            v[b + 1] = v[b];
            --b;
        }
        v[b + 1] = key;
    }
    int mid = win >> 1;
    if (win & 1) {
        mh[idx] = v[mid];
    } else {
        mh[idx] = __dmul_rn(0.5, __dadd_rn(v[mid - 1], v[mid]));
    }
}

// Vertical median per bin over the clamped window [k - v_half, k + v_half] of
// one frame. One block per (frame, bin); the window is bitonic-sorted in shared
// memory padded to the next power of two with +inf, which cannot move any order
// statistic below the padding. Matches `median_into` including the truncated
// (even-length) windows at the spectrum edges.
extern "C" __global__ void abras_stn_vmedian_f64(
    const double* __restrict__ mag,
    double* __restrict__ mv,
    int nb,
    int v_half,
    int h_half,
    int pad
) {
    extern __shared__ double sbuf[];
    int block = blockIdx.x;
    int f = block / nb;
    int k = block - f * nb;
    int row = f - h_half;
    if (row < 0) {
        if (threadIdx.x == 0) mv[block] = 0.0;
        return;
    }
    int lo = k - v_half;
    if (lo < 0) lo = 0;
    int hi = k + v_half;
    if (hi > nb - 1) hi = nb - 1;
    int len = hi - lo + 1;
    int base = row * nb + lo;
    for (int t = threadIdx.x; t < pad; t += blockDim.x) {
        sbuf[t] = (t < len) ? mag[base + t] : __longlong_as_double(0x7ff0000000000000LL);
    }
    __syncthreads();
    // Ascending bitonic sort over `pad` elements.
    for (int size = 2; size <= pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int t = threadIdx.x; t < pad; t += blockDim.x) {
                int partner = t ^ stride;
                if (partner > t) {
                    bool ascending = ((t & size) == 0);
                    double a = sbuf[t];
                    double b = sbuf[partner];
                    if (ascending == (a > b)) {
                        sbuf[t] = b;
                        sbuf[partner] = a;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int mid = len >> 1;
        if (len & 1) {
            mv[block] = sbuf[mid];
        } else {
#ifdef ABRAS_STN_SABOTAGE_VMEDIAN_UPPER_PAIR
            mv[block] = __dmul_rn(0.5, __dadd_rn(sbuf[mid], sbuf[mid + 1]));
#else
            mv[block] = __dmul_rn(0.5, __dadd_rn(sbuf[mid - 1], sbuf[mid]));
#endif
        }
    }
}

// Fuzzy masks + complex scaling of the centre frame's spectrum.
//
// Emission `f` masks frame `f - h_half` with the medians measured at emission
// `f` (the CPU ring's centre), reproducing `fuzzy_masks` + `Complex::scale`.
// `fuzzy_sin2` is the host-fitted polynomial: sin^2(x) = z * P(z), z = x^2.
extern "C" __global__ void abras_stn_mask_f64(
    const double* __restrict__ spec_re,
    const double* __restrict__ spec_im,
    const double* __restrict__ mh,
    const double* __restrict__ mv,
    const double* __restrict__ coeff,
    int n_coeff,
    double beta_l,
    double beta_u,
    int extract_sines,
    int h_half,
    double* __restrict__ out_re,
    double* __restrict__ out_im,
    int nb,
    int spec_stride,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx / nb;
    int k = idx - f * nb;
    out_re[idx] = 0.0;
    out_im[idx] = 0.0;
    if (f < h_half) return;

    double m_h = mh[idx];
    double m_v = mv[idx];
    double denom = __dadd_rn(m_h, m_v);
    if (denom <= 1e-30) return;  // S_s = S_t = 0, mask 0

    double bl = beta_l < 0.5 ? 0.5 : (beta_l > 0.99 ? 0.99 : beta_l);
    double bu_lo = bl + 1e-6;
    double bu = beta_u < bu_lo ? bu_lo : (beta_u > 1.0 ? 1.0 : beta_u);
    double span = __dsub_rn(bu, bl);
    if (span < 1e-12) span = 1e-12;
    const double HALF_PI = 1.5707963267948966192313216916398;

    double r_s = __ddiv_rn(m_h, denom);
    double r_t = __dsub_rn(1.0, r_s);

    double mask_s;
    if (r_s <= bl) {
        mask_s = 0.0;
    } else if (r_s >= bu) {
        mask_s = 1.0;
    } else {
        double t = __ddiv_rn(__dsub_rn(r_s, bl), span);
        double x = __dmul_rn(HALF_PI, t);
        double z = __dmul_rn(x, x);
        double p = coeff[n_coeff - 1];
        for (int c = n_coeff - 2; c >= 0; --c) {
            p = __dadd_rn(__dmul_rn(p, z), coeff[c]);
        }
        mask_s = __dmul_rn(z, p);
    }

    double mask_t;
    if (r_t <= bl) {
        mask_t = 0.0;
    } else if (r_t >= bu) {
        mask_t = 1.0;
    } else {
        double t = __ddiv_rn(__dsub_rn(r_t, bl), span);
        double x = __dmul_rn(HALF_PI, t);
        double z = __dmul_rn(x, x);
        double p = coeff[n_coeff - 1];
        for (int c = n_coeff - 2; c >= 0; --c) {
            p = __dadd_rn(__dmul_rn(p, z), coeff[c]);
        }
        mask_t = __dmul_rn(z, p);
    }

#ifdef ABRAS_STN_SABOTAGE_MASK_ZERO
    double mask = 0.0;
#elif defined(ABRAS_STN_SABOTAGE_MASK_RAW_T)
    double mask = __ddiv_rn(__dsub_rn(r_s, bl), span);
    (void)mask_t;
#else
    double mask = extract_sines ? mask_s : mask_t;
#endif
    int centre = (f - h_half) * spec_stride + k;
    out_re[idx] = __dmul_rn(spec_re[centre], mask);
    out_im[idx] = __dmul_rn(spec_im[centre], mask);
}

// Overlap-add of the inverse-transformed frames. Emission `e`, sample `i` sums
// the contributions of frames e-3 .. e (4x overlap) in ascending frame order,
// which is exactly the order the streaming accumulator added them.
extern "C" __global__ void abras_stn_ola_f64(
    const double* __restrict__ time_frames,
    const double* __restrict__ win,
    double* __restrict__ emit,
    int n,
    int hop,
    int first_real,
    int n_emissions
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_emissions * hop) return;
    int e = idx / hop;
    int i = idx - e * hop;
    double sum = 0.0;
    for (int d = 3; d >= 0; --d) {
#ifdef ABRAS_STN_SABOTAGE_DROP_OLA_TERM
        if (d == 3) continue;
#endif
        int f = e - d;
        if (f < first_real || f < 0) continue;
        int pos = i + d * hop;
        if (pos >= n) continue;
        sum = __dadd_rn(sum, __dmul_rn(time_frames[f * n + pos], win[pos]));
    }
    emit[idx] = sum;
}

// The streaming stage's output stream is delayed by `hop - 1` samples relative
// to its emission stream (the ready-queue pop happens one sample after the hop
// completes): out[s] = emit_stream[s - (hop - 1)], zero before that.
__device__ __forceinline__ double abras_stn_stream_at(
    const double* __restrict__ emit,
    int s,
    int hop,
    int n_emissions
) {
    if (s < hop - 1) return 0.0;
    int k = s - (hop - 1);
    int e = k / hop;
    if (e >= n_emissions) return 0.0;
    return emit[e * hop + (k - e * hop)];
}

// Stage-2 input: residual[s] = delayed_input[s] - sines_stream[s], with
// delayed_input[s] = input[s - latency] (zeros before the stream start).
extern "C" __global__ void abras_stn_residual_f64(
    const double* __restrict__ input,
    const double* __restrict__ emit,
    double* __restrict__ residual,
    int n_samples,
    int hop,
    int latency,
    int n_emissions
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_samples) return;
    double v = (s >= latency) ? input[s - latency] : 0.0;
    v = __dsub_rn(v, abras_stn_stream_at(emit, s, hop, n_emissions));
    residual[s] = v;
}

// Final causal alignment: sines are delayed by stage 2's latency, transients
// come straight from stage 2's emission stream, and noise = delayed residual -
// transients, matching `StnDecomposer::process_into`'s last loop.
extern "C" __global__ void abras_stn_align3_f64(
    const double* __restrict__ sines_emit,
    const double* __restrict__ residual,
    const double* __restrict__ trans_emit,
    double* __restrict__ sines_out,
    double* __restrict__ trans_out,
    double* __restrict__ noise_out,
    int n_samples,
    int hop1,
    int n_emit1,
    int hop2,
    int n_emit2,
    int latency
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_samples) return;
    sines_out[s] = (s >= latency)
        ? abras_stn_stream_at(sines_emit, s - latency, hop1, n_emit1)
        : 0.0;
    double t = abras_stn_stream_at(trans_emit, s, hop2, n_emit2);
    trans_out[s] = t;
    double xr = (s >= latency) ? residual[s - latency] : 0.0;
    noise_out[s] = __dsub_rn(xr, t);
}
