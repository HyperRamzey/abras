// Look-ahead true-peak limiter, GPU counterpart of `abras-core/src/limiter.rs`
// (`Limiter::step`, the `LimiterStyle::Transparent` path).
//
// Scope, stated so the host can refuse anything else instead of silently
// changing the sound:
//   * `Transparent` style only. `Punchy` adds the Residual ADAA2 pre-clipper
//     and the log-domain branching detector, which need `ln`/`exp`; those are
//     libdevice polynomials full of contracted DFMA, so they cannot enter a
//     zero-FMA module. The host rejects the style.
//   * Channel-link weights 0, 0.25, 0.5, 0.75 or 1. `Limiter::blend` mixes in
//     the dB domain through `ln`/`exp`; at those five weights the same value is
//     an exact product of square roots (`a^(1-w) * b^w`), and square root is a
//     single correctly-rounded IEEE operation. Other weights are rejected.
//
// The frame loop is serial by contract: the slow-stage peak hold, the
// attack/release followers, the schedule cursor and the emission cursor are all
// recurrences over consecutive frames, and reproducing the CPU's rounding
// requires their exact order. The parallelism in this stage is the side-chain
// detector (`mastering_tp.cu`), which the host runs before this kernel to
// produce `peaks`; everything below is O(frames) scalar bookkeeping, executed
// on the device so no per-frame state crosses the bus.
//
// All f64 arithmetic uses the explicit rounding intrinsics; `--fmad=false`
// keeps ptxas from contracting, and the SASS audit confirms zero FFMA. The
// divisions (`ceiling/after`, `gr/gr_m`) are IEEE `div.rn.f64`, which the
// audit admits under the module's `ieee_div_sqrt` policy, exactly as the
// FDTD/BEM modules do.

#define ABRAS_MIN_POSITIVE 2.2250738585072014e-308
#define ABRAS_GAIN_DEADBAND 1e-9

// `Limiter::blend`: `w` of `b`, the remainder of `a`, mixed in the dB domain.
// Codes: 0 -> 0.0, 1 -> 0.25, 2 -> 0.5, 3 -> 0.75, 4 -> 1.0.
__device__ __forceinline__ double abras_limiter_blend(double a, double b, int code) {
    switch (code) {
        case 0:
            return a;
        case 4:
            return b;
        case 1: {
            // a^0.75 * b^0.25
            const double sa = __dsqrt_rn(a);
            const double qa = __dsqrt_rn(sa);
            const double qb = __dsqrt_rn(__dsqrt_rn(b));
            return __dmul_rn(__dmul_rn(sa, qa), qb);
        }
        case 2: {
            // a^0.5 * b^0.5
            return __dmul_rn(__dsqrt_rn(a), __dsqrt_rn(b));
        }
        default: {
            // a^0.25 * b^0.75
            const double qa = __dsqrt_rn(__dsqrt_rn(a));
            const double sb = __dsqrt_rn(b);
            const double qb = __dsqrt_rn(sb);
            return __dmul_rn(qa, __dmul_rn(sb, qb));
        }
    }
}

__device__ __forceinline__ unsigned long long abras_limiter_slot(
    unsigned long long j,
    int ring_len) {
    return j % (unsigned long long)ring_len;
}

extern "C" __global__ void abras_mastering_limiter_process_f64(
    const double* __restrict__ x,     // [ch][n] input
    const double* __restrict__ peaks, // [ch][n] side-chain per-sample peaks
    double* __restrict__ out,         // [ch][n] delayed, limited output
    int n,
    int nch,
    double* __restrict__ lines, // [ch][delay_len]
    int delay_len,
    int* __restrict__ pos,
    double* __restrict__ req,   // [ch][ring_len]
    double* __restrict__ sched, // [ch][ring_len]
    double* __restrict__ gr,    // [ch][ring_len]
    int ring_len,
    double* __restrict__ hold_ring, // [ch][release_window]
    int release_window,
    int* __restrict__ hold_idx,
    double* __restrict__ gain,       // [ch]
    double* __restrict__ g_rel,      // [ch]
    double* __restrict__ hold,       // [ch]
    double* __restrict__ g_target,   // [ch]
    double* __restrict__ gr_now,     // [ch]
    double* __restrict__ ramp_target,// [ch]
    double* __restrict__ g_rel_group,
    double* __restrict__ g_target_group,
    unsigned long long* __restrict__ fed,
    unsigned long long* __restrict__ scheduled,
    double ceiling_lin,
    double atk_coef,
    double slow_rel_coef,
    double release_coef,
    double slope,
    int ramp,
    int delta,
    int link_t_code,
    int link_r_code) {
    unsigned long long fed_local = *fed;
    unsigned long long sched_local = *scheduled;
    int write_pos = *pos;
    int hidx = *hold_idx;
    double gr_group = *g_rel_group;
    double gt_group = *g_target_group;
    const double atk = __dsub_rn(1.0, atk_coef);
    const double rel = __dsub_rn(1.0, slow_rel_coef);

    for (int i = 0; i < n; ++i) {
        fed_local += 1;

        // --- slow stage: sliding-window peak hold, then attack and release ---
        for (int c = 0; c < nch; ++c) {
            const double new_peak = peaks[(long long)c * n + i];
            double* hr = hold_ring + (long long)c * release_window;
            const double old_peak = hr[hidx];
            hr[hidx] = new_peak;
            if (new_peak >= hold[c]) {
                hold[c] = new_peak;
            } else if (old_peak >= __dsub_rn(hold[c], 1e-12)) {
                double m = 0.0;
                for (int k = 0; k < release_window; ++k) {
                    if (hr[k] > m) {
                        m = hr[k];
                    }
                }
                hold[c] = m;
            }
        }
        hidx = (hidx + 1) % release_window;

        double group_hold = 0.0;
        for (int c = 0; c < nch; ++c) {
            const double h = hold[c];
            if (h > group_hold) {
                group_hold = h;
            }
            const double hp = h > ABRAS_MIN_POSITIVE ? h : ABRAS_MIN_POSITIVE;
            const double t = __ddiv_rn(ceiling_lin, hp);
            g_target[c] = t < 1.0 ? t : 1.0;
        }
        {
            const double hp = group_hold > ABRAS_MIN_POSITIVE ? group_hold : ABRAS_MIN_POSITIVE;
            const double t = __ddiv_rn(ceiling_lin, hp);
            gt_group = t < 1.0 ? t : 1.0;
        }
        for (int c = 0; c < nch; ++c) {
            const double t = g_target[c];
            const double g = g_rel[c];
            double next;
            if (t < g) {
                next = __dadd_rn(g, __dmul_rn(__dsub_rn(t, g), atk));
            } else {
                next = __dadd_rn(g, __dmul_rn(__dsub_rn(t, g), rel));
            }
            const double err = __dsub_rn(t, next);
            g_rel[c] = fabs(err) < ABRAS_GAIN_DEADBAND ? t : next;
        }
        {
            const double t = gt_group;
            const double g = gr_group;
            double next;
            if (t < g) {
                next = __dadd_rn(g, __dmul_rn(__dsub_rn(t, g), atk));
            } else {
                next = __dadd_rn(g, __dmul_rn(__dsub_rn(t, g), rel));
            }
            const double err = __dsub_rn(t, next);
            gr_group = fabs(err) < ABRAS_GAIN_DEADBAND ? t : next;
        }
        for (int c = 0; c < nch; ++c) {
            gr_now[c] = abras_limiter_blend(g_rel[c], gr_group, link_r_code);
        }

        // --- required transient gain, on the frame the peaks describe ---
        const unsigned long long m =
            fed_local >= (unsigned long long)(1 + delta) ? fed_local - 1 - (unsigned long long)delta : 0;
        const unsigned long long slot_m = abras_limiter_slot(m, ring_len);
        double group_req = 1.0;
        for (int c = 0; c < nch; ++c) {
            const double after_raw = __dmul_rn(peaks[(long long)c * n + i], gr_now[c]);
            const double after = after_raw > ABRAS_MIN_POSITIVE ? after_raw : ABRAS_MIN_POSITIVE;
            const double r = after > ceiling_lin ? __ddiv_rn(ceiling_lin, after) : 1.0;
            if (r < group_req) {
                group_req = r;
            }
        }
        for (int c = 0; c < nch; ++c) {
            // Recomputed rather than cached, exactly as `Limiter::step` calls
            // `required(c)` once for the group and once per channel; the value
            // is identical because nothing between the two loops writes state
            // `required` reads.
            const double after_raw = __dmul_rn(peaks[(long long)c * n + i], gr_now[c]);
            const double after = after_raw > ABRAS_MIN_POSITIVE ? after_raw : ABRAS_MIN_POSITIVE;
            double r = after > ceiling_lin ? __ddiv_rn(ceiling_lin, after) : 1.0;
            if (link_t_code != 0) {
                r = abras_limiter_blend(r, group_req, link_t_code);
            }
            if (m == 0) {
                const double cur = req[(long long)c * ring_len + slot_m];
                if (cur < r) {
                    r = cur;
                }
            }
            req[(long long)c * ring_len + slot_m] = r;
            gr[(long long)c * ring_len + slot_m] = gr_now[c];
        }

        // --- passes 2 and 3: neighbourhood minimum, then the backward ramp ---
        const unsigned long long limit =
            fed_local >= (unsigned long long)(2 * delta) ? fed_local - (unsigned long long)(2 * delta) : 0;
        if (limit > sched_local) {
            for (int c = 0; c < nch; ++c) {
                double* rc = req + (long long)c * ring_len;
                double* sc = sched + (long long)c * ring_len;
                double* gc = gr + (long long)c * ring_len;
                for (unsigned long long mm = limit; mm-- > sched_local;) {
                    const unsigned long long lo =
                        mm >= (unsigned long long)delta ? mm - (unsigned long long)delta : 0;
                    const double gr_m_raw = gc[abras_limiter_slot(mm, ring_len)];
                    const double gr_m = gr_m_raw > ABRAS_MIN_POSITIVE ? gr_m_raw : ABRAS_MIN_POSITIVE;
                    double ga = 1.0;
                    const unsigned long long hi = mm + (unsigned long long)delta;
                    for (unsigned long long k = lo; k <= hi; ++k) {
                        const unsigned long long ks = abras_limiter_slot(k, ring_len);
                        const double ratio_raw = __ddiv_rn(gc[ks], gr_m);
                        const double scale = ratio_raw < 1.0 ? ratio_raw : 1.0;
                        const double v = __dmul_rn(rc[ks], scale);
                        if (v < ga) {
                            ga = v;
                        }
                    }
                    sc[abras_limiter_slot(mm, ring_len)] = ga;
                }
            }
            sched_local = limit;
        }

        const unsigned long long j =
            fed_local >= (unsigned long long)(delay_len + 1) ? fed_local - (unsigned long long)delay_len - 1 : 0;
        const unsigned long long jslot = abras_limiter_slot(j, ring_len);
        const bool live = fed_local > (unsigned long long)delay_len;
        for (int c = 0; c < nch; ++c) {
            double target = 1.0;
            if (live) {
                const double* sc = sched + (long long)c * ring_len;
                for (int r = 0; r <= ramp; ++r) {
                    const unsigned long long mm = j + (unsigned long long)r;
                    const double demand =
                        mm < sched_local ? sc[abras_limiter_slot(mm, ring_len)] : 1.0;
                    const double v =
                        __dadd_rn(demand, __dmul_rn((double)r, slope));
                    if (v < target) {
                        target = v;
                    }
                }
            }
            ramp_target[c] = target < 0.0 ? 0.0 : (target > 1.0 ? 1.0 : target);
        }
        for (int c = 0; c < nch; ++c) {
            const double target = ramp_target[c];
            const double g = gain[c];
            if (target < g) {
                gain[c] = target;
            } else {
                const double next = __dadd_rn(
                    g, __dmul_rn(__dsub_rn(1.0, g), __dsub_rn(1.0, release_coef)));
                const double capped = next < target ? next : target;
                const double err = __dsub_rn(target, capped);
                gain[c] = fabs(err) < ABRAS_GAIN_DEADBAND ? target : capped;
            }
        }

        // --- emit one frame through the delay line ---
        for (int c = 0; c < nch; ++c) {
            const double g_slow = gr[(long long)c * ring_len + jslot];
            const double g = __dmul_rn(gain[c], g_slow);
            double* line = lines + (long long)c * delay_len;
            const double old = line[write_pos];
            line[write_pos] = x[(long long)c * n + i];
            out[(long long)c * n + i] = __dmul_rn(old, g);
        }
        write_pos = (write_pos + 1 >= delay_len) ? 0 : write_pos + 1;
    }

    *fed = fed_local;
    *scheduled = sched_local;
    *pos = write_pos;
    *hold_idx = hidx;
    *g_rel_group = gr_group;
    *g_target_group = gt_group;
}
