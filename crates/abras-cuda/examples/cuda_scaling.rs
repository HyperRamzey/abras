//! Controlled N-worker scaling and hop-batching measurement for the process-global CUDA
//! runtime.
//!
//! Reproduces the Wave 15 serialization report: N in-process render workers share one
//! [`AbrasCudaRuntime`]; every audio hop is H2D -> kernel -> D2H (~100 us PCIe round trip
//! against ~5 us of GPU compute at N=4096). The report measured 7 batch files rendering
//! ~8x slower than one because all workers issued on one stream / one workspace mutex.
//!
//! Cells:
//!
//! * `upola`   - the per-hop device-resident streaming UPOLA hop (`CudaUpolaState`: one
//!   H2D row, forward/accumulate/inverse kernels, one D2H), i.e. the streaming render path
//!   before Wave 15 task 2. Measured with 1, 2 and 4 workers: the "before" baseline.
//! * `batched` - `CudaUpolaState::process_aligned_hops_batched`: one H2D, one captured
//!   CUDA-graph replay and one D2H per batch of hops. Swept over batch = 1, 4, ..., 128 at
//!   one worker (the batch-size-1 cell is the control that exercises the same API with no
//!   cross-hop batching) plus 4 workers at the knee, so the batch size beyond which
//!   throughput stops improving is measured, not guessed.
//! * `host`    - a scalar reference of the host hop over the exact production arithmetic
//!   (`ntt.rs` Goldilocks `reduce128` reduction, one forward NTT, `2*N_PARTS` modular MACs
//!   per sample and two inverse NTTs), measured over block lengths to locate the hop size
//!   below which the host is the cheaper place to run a hop.
//! * `fused`   - the stateless fused Goldilocks NTT (`run_goldilocks_ntt_transform`), the
//!   `ntt_forward_buf` / `convolve_slice_with_cuda` path, which also goes through the
//!   shared twiddle cache.
//!
//! Usage: `cargo run --release -p abras-cuda --example cuda_scaling [--hops N] [--n N]
//! [--reps N]`; the same three values may instead be given positionally, in that order
//! (`HOPS N REPS`). `HOPS` and `REPS` must be positive and `N` a power of two >= 2.

use std::sync::{Arc, Barrier};
use std::time::Instant;

use abras_cuda::{AbrasCudaRuntime, CudaUpolaState};

const GL_P: u64 = 0xFFFF_FFFF_0000_0001;
const GL_W32: u64 = 1_753_635_133_440_165_772;
const N_PARTS: usize = 8;
const SLOTS: usize = 1;
/// Batch sizes swept by the `batched` cells; 128 is the API clamp.
const BATCH_SIZES: [usize; 7] = [1, 4, 8, 16, 32, 64, 128];
/// Block lengths swept by the host-vs-device crossover cells.
const CROSSOVER_N: [usize; 6] = [256, 512, 1024, 2048, 4096, 8192];
/// Streaming sample rate, used only to report the latency a batch adds.
const SAMPLE_RATE: f64 = 48_000.0;

// --- Goldilocks field, arithmetic-for-arithmetic the production `abras_core::ntt` code ---

#[inline]
fn mod_add(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    let p = GL_P as u128;
    if s >= p { (s - p) as u64 } else { s as u64 }
}

#[inline]
fn mod_sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { GL_P - (b - a) }
}

#[inline]
fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi_all = (x >> 64) as u64;
    let mid = hi_all & 0xFFFF_FFFF;
    let hi = hi_all >> 32;
    let (mut t, borrow) = lo.overflowing_sub(hi);
    if borrow {
        t = t.wrapping_sub(0xFFFF_FFFF);
    }
    let mid_term = (mid << 32) - mid;
    let (mut res, carry) = t.overflowing_add(mid_term);
    if carry {
        let (r2, carry2) = res.overflowing_add(0xFFFF_FFFF);
        res = if carry2 {
            r2.wrapping_add(0xFFFF_FFFF)
        } else {
            r2
        };
    }
    if res >= GL_P {
        res -= GL_P;
    }
    res
}

#[inline]
fn gl_mul(a: u64, b: u64) -> u64 {
    reduce128((a as u128) * (b as u128))
}

fn gl_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    base %= GL_P;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = gl_mul(acc, base);
        }
        base = gl_mul(base, base);
        exp >>= 1;
    }
    acc
}

/// Same tables as `abras_core::ntt::NttPlan` (`W32 = 7^((p-1)/2^32)`).
#[derive(Clone)]
struct NttTables {
    fwd: Vec<Vec<u64>>,
    inv: Vec<Vec<u64>>,
    inv_n: u64,
    bitrev: Vec<usize>,
}

fn ntt_plan(n: usize) -> NttTables {
    let log_n = n.trailing_zeros();
    let w_n = gl_pow(GL_W32, 1u64 << (32 - log_n));
    let w_n_inv = gl_pow(w_n, GL_P - 2);
    let mut bitrev = vec![0usize; n];
    if log_n > 0 {
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - log_n);
        }
    }
    let mut fwd = Vec::new();
    let mut inv = Vec::new();
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step_f = gl_pow(w_n, (n / len) as u64);
        let step_i = gl_pow(w_n_inv, (n / len) as u64);
        let mut tf = Vec::with_capacity(half);
        let mut ti = Vec::with_capacity(half);
        let (mut wf, mut wi) = (1u64, 1u64);
        for _ in 0..half {
            tf.push(wf);
            ti.push(wi);
            wf = gl_mul(wf, step_f);
            wi = gl_mul(wi, step_i);
        }
        fwd.push(tf);
        inv.push(ti);
        len <<= 1;
    }
    NttTables {
        fwd,
        inv,
        inv_n: gl_pow(n as u64, GL_P - 2),
        bitrev,
    }
}

/// `NttPlan::forward`: bit-reversal permutation, then radix-2 DIT stages.
fn ntt_fwd(buf: &mut [u64], t: &NttTables) {
    for (i, &j) in t.bitrev.iter().enumerate() {
        if i < j {
            buf.swap(i, j);
        }
    }
    for (stage, tw) in t.fwd.iter().enumerate() {
        let half = 1usize << stage;
        let len = half << 1;
        for base in (0..buf.len()).step_by(len) {
            for k in 0..half {
                let u = buf[base + k];
                let v = gl_mul(buf[base + k + half], tw[k]);
                buf[base + k] = mod_add(u, v);
                buf[base + k + half] = mod_sub(u, v);
            }
        }
    }
}

/// `NttPlan::inverse`: inverse stages, then the `n^-1` scaling.
fn ntt_inv(buf: &mut [u64], t: &NttTables) {
    for (i, &j) in t.bitrev.iter().enumerate() {
        if i < j {
            buf.swap(i, j);
        }
    }
    for (stage, tw) in t.inv.iter().enumerate() {
        let half = 1usize << stage;
        let len = half << 1;
        for base in (0..buf.len()).step_by(len) {
            for k in 0..half {
                let u = buf[base + k];
                let v = gl_mul(buf[base + k + half], tw[k]);
                buf[base + k] = mod_add(u, v);
                buf[base + k + half] = mod_sub(u, v);
            }
        }
    }
    for v in buf.iter_mut() {
        *v = gl_mul(*v, t.inv_n);
    }
}

fn field_vec(seed: u64, len: usize) -> Vec<u64> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % GL_P
        })
        .collect()
}

fn upola_kernels(n: usize) -> (Vec<u64>, Vec<u64>) {
    let elem = N_PARTS * SLOTS * n;
    (
        field_vec(0x1234_5678_9abc_def1, elem),
        field_vec(0x0fed_cba9_8765_4321, elem),
    )
}

fn build_upola(rt: &AbrasCudaRuntime, n: usize, td: &NttTables) -> CudaUpolaState {
    let (kern_l, kern_r) = upola_kernels(n);
    rt.create_upola_state(
        n, SLOTS, N_PARTS, td.inv_n, &kern_l, &kern_r, &td.fwd, &td.inv,
    )
    .expect("create_upola_state")
}

/// One aligned streaming hop, operation-for-operation what
/// `BinauralPlus::process_hop_ntt_cuda` issues for a completed whole block.
fn upola_hop(st: &mut CudaUpolaState, head: usize, row: &[u64]) {
    st.accumulate_fdl_prev(head, 1).expect("accumulate prev");
    st.zero_fdl_row(head).expect("zero row");
    st.upload_fdl_row(head, 0, row).expect("upload row");
    st.forward_fdl_row(head, 1).expect("forward row");
    st.accumulate_fdl_add_p0(head, 1).expect("accumulate p0");
    let out = st.inverse_acc_to_host().expect("inverse dtoh");
    std::hint::black_box(&out);
}

// --- host reference hop: the production CPU arithmetic volume, without any GPU work ---

struct HostUpola {
    n: usize,
    head: usize,
    fdl: Vec<u64>,
    kern_l: Vec<u64>,
    kern_r: Vec<u64>,
    tables: NttTables,
    row: Vec<u64>,
    acc_l: Vec<u64>,
    acc_r: Vec<u64>,
}

fn build_host(n: usize, td: &NttTables) -> HostUpola {
    let (kern_l, kern_r) = upola_kernels(n);
    HostUpola {
        n,
        head: 0,
        fdl: vec![0u64; (N_PARTS - 1) * n],
        kern_l,
        kern_r,
        tables: td.clone(),
        row: vec![0u64; n],
        acc_l: vec![0u64; n],
        acc_r: vec![0u64; n],
    }
}

/// One host hop: transform the row, accumulate all `N_PARTS` taps for both ears, store
/// the transformed row into the FDL, inverse-transform both ears.
fn host_hop(st: &mut HostUpola, row: &[u64]) {
    let n = st.n;
    let fdl_slots = N_PARTS - 1;
    st.row.copy_from_slice(row);
    ntt_fwd(&mut st.row, &st.tables);
    let head = st.head;
    st.acc_l.fill(0);
    st.acc_r.fill(0);
    for p in 0..N_PARTS {
        let src = if p == 0 {
            0
        } else {
            ((head + fdl_slots - (p - 1)) % fdl_slots) * n
        };
        for k in 0..n {
            let xv = if p == 0 { st.row[k] } else { st.fdl[src + k] };
            let kl = st.kern_l[p * n + k];
            let kr = st.kern_r[p * n + k];
            st.acc_l[k] = mod_add(st.acc_l[k], gl_mul(xv, kl));
            st.acc_r[k] = mod_add(st.acc_r[k], gl_mul(xv, kr));
        }
    }
    st.fdl[head * n..(head + 1) * n].copy_from_slice(&st.row);
    st.head = (head + 1) % fdl_slots;
    ntt_inv(&mut st.acc_l, &st.tables);
    ntt_inv(&mut st.acc_r, &st.tables);
    std::hint::black_box((&st.acc_l, &st.acc_r));
}

// --- measurement harness ---

struct Run {
    worker: usize,
    hops: usize,
    secs: f64,
}

fn measure_workers<F>(
    name: &str,
    workers: usize,
    hops: usize,
    setup: impl Fn(usize) -> F + Send + Sync + 'static,
    work: impl Fn(&mut F, usize) + Send + Sync + 'static,
) -> Run
where
    F: Send + 'static,
{
    let setup = Arc::new(setup);
    let work = Arc::new(work);
    let barrier = Arc::new(Barrier::new(workers + 1));
    let mut handles = Vec::with_capacity(workers);
    for w in 0..workers {
        let setup = Arc::clone(&setup);
        let work = Arc::clone(&work);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let mut state = setup(w);
            // Warm up stream creation / twiddle uploads / first-touch allocations outside
            // the timed region; the timed loop is then steady-state hops.
            work(&mut state, 0);
            barrier.wait();
            let t0 = Instant::now();
            for hop in 0..hops {
                work(&mut state, hop);
            }
            let secs = t0.elapsed().as_secs_f64();
            (w, secs)
        }));
    }
    barrier.wait();
    let wall0 = Instant::now();
    let mut per_worker = Vec::with_capacity(workers);
    for h in handles {
        per_worker.push(h.join().expect("worker panicked"));
    }
    let wall = wall0.elapsed().as_secs_f64();
    per_worker.sort_by_key(|(w, _)| *w);
    let slowest = per_worker
        .iter()
        .map(|(_, s)| *s)
        .fold(0.0_f64, f64::max)
        .max(wall);
    println!(
        "{name:6} workers={workers:2} wall={wall:8.3} s  aggregate={:8.1} hops/s  \
         per-worker={:8.1} hops/s  worker-times=[{}]",
        hops as f64 * workers as f64 / slowest,
        hops as f64 / slowest,
        per_worker
            .iter()
            .map(|(_, s)| format!("{:.2}s", s))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Run {
        worker: workers,
        hops,
        secs: slowest,
    }
}

/// Time `calls` whole `process_aligned_hops_batched` calls of exactly `batch` hops each.
/// `rows` is one batch `[batch][slots][n]`; the worker advances its own ring head by
/// `batch` per call, exactly as `BinauralPlus::fdl_head` does in the render loop.
fn measure_batched(
    workers: usize,
    batch: usize,
    calls: usize,
    setup: impl Fn(usize) -> CudaUpolaState + Send + Sync + 'static,
    rows: Arc<Vec<u64>>,
) -> f64 {
    let setup = Arc::new(setup);
    let fdl_slots = N_PARTS - 1;
    let barrier = Arc::new(Barrier::new(workers + 1));
    let mut handles = Vec::with_capacity(workers);
    for w in 0..workers {
        let setup = Arc::clone(&setup);
        let rows = Arc::clone(&rows);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let mut st = setup(w);
            let mut head = 0usize;
            // Warm up: N_PARTS-1 calls touch every ring phase, so no graph capture and no
            // staging growth happens inside the timed region.
            for _ in 0..fdl_slots {
                let out = st
                    .process_aligned_hops_batched(&rows, batch, 1, batch, head)
                    .expect("batched warmup");
                std::hint::black_box(&out);
                head = (head + batch) % fdl_slots;
            }
            barrier.wait();
            let t0 = Instant::now();
            for _ in 0..calls {
                let out = st
                    .process_aligned_hops_batched(&rows, batch, 1, batch, head)
                    .expect("batched call");
                std::hint::black_box(&out);
                head = (head + batch) % fdl_slots;
            }
            let secs = t0.elapsed().as_secs_f64();
            (w, secs)
        }));
    }
    barrier.wait();
    let wall0 = Instant::now();
    let mut slowest = 0.0_f64;
    for h in handles {
        let (_, secs) = h.join().expect("worker panicked");
        slowest = slowest.max(secs);
    }
    let slowest = slowest.max(wall0.elapsed().as_secs_f64());
    let hops = batch * calls;
    let rate = hops as f64 * workers as f64 / slowest;
    println!(
        "batched workers={workers:2} batch={batch:3} wall={:8.3} s  aggregate={rate:9.1} hops/s  \
         per-worker={:9.1} hops/s",
        slowest,
        rate / workers as f64
    );
    rate
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Smallest batch whose median rate is within 5% of the best measured rate.
fn knee(rates: &[(usize, f64)]) -> usize {
    let best = rates.iter().map(|(_, r)| *r).fold(0.0_f64, f64::max);
    rates
        .iter()
        .find(|(_, r)| *r >= 0.95 * best)
        .map(|(b, _)| *b)
        .unwrap_or(0)
}

/// Parse `--hops N`, `--n N`, `--reps N`, or the same three values positionally.
///
/// The earlier parser read positional values with `parse().ok().unwrap_or(default)`, so a
/// mistyped argument (including the documented `-- hops` form, whose `--` token is not a
/// number) silently measured the default instead of failing.
fn parse_args() -> Result<(usize, usize, usize), String> {
    let mut hops: Option<usize> = None;
    let mut n: Option<usize> = None;
    let mut reps: Option<usize> = None;
    let mut positional = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let slot = match arg.as_str() {
            "--hops" => &mut hops,
            "--n" => &mut n,
            "--reps" => &mut reps,
            "-h" | "--help" => {
                println!("usage: cuda_scaling [--hops N] [--n N] [--reps N]");
                std::process::exit(0);
            }
            other => {
                let v: usize = other
                    .parse()
                    .map_err(|_| format!("unknown argument {other:?}"))?;
                positional.push(v);
                continue;
            }
        };
        if slot.is_some() {
            return Err(format!("{arg} given more than once"));
        }
        let value = it.next().ok_or_else(|| format!("{arg} needs a value"))?;
        *slot = Some(
            value
                .parse()
                .map_err(|_| format!("{arg}: cannot parse {value:?} as an integer"))?,
        );
    }
    for v in positional {
        if hops.is_none() {
            hops = Some(v);
        } else if n.is_none() {
            n = Some(v);
        } else if reps.is_none() {
            reps = Some(v);
        } else {
            return Err("too many positional arguments".into());
        }
    }
    let hops = hops.unwrap_or(500);
    let n = n.unwrap_or(4096);
    let reps = reps.unwrap_or(3);
    if hops == 0 {
        return Err("--hops must be positive".into());
    }
    if reps == 0 {
        return Err("--reps must be positive: the median of zero samples is undefined".into());
    }
    if n < 2 || !n.is_power_of_two() {
        return Err(format!(
            "--n {n} is not a power of two >= 2 (the Goldilocks NTT block length)"
        ));
    }
    // The fused transform holds the whole block in dynamic shared memory; this cap only
    // keeps the host twiddle planning from allocating unbounded memory before
    // `create_upola_state` can report the device's own shared-memory ceiling.
    if n > 1 << 20 {
        return Err(format!("--n {n} exceeds the 2^20-word host planning cap"));
    }
    Ok((hops, n, reps))
}

fn main() {
    let (hops, n, reps) = match parse_args() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    let rt = Arc::new(AbrasCudaRuntime::init().expect("CUDA runtime + nvcc modules"));
    let tables = ntt_plan(n);
    let rows: Vec<Vec<u64>> = (0..4).map(|w| field_vec(0x9000 + w as u64, n)).collect();

    println!(
        "device: {}  n={n}  n_parts={N_PARTS}  slots={SLOTS}  hops/worker={hops}  reps={reps}",
        rt.info.name
    );

    // ---- per-hop baseline (before): one H2D + one D2H per hop ----
    println!("\n== per-hop baseline ==");
    let mut upola: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut fused: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for _rep in 0..reps {
        for (idx, workers) in [1usize, 2, 4].into_iter().enumerate() {
            let rt2 = Arc::clone(&rt);
            let td2 = tables.clone();
            let rows2 = rows.clone();
            let run = measure_workers(
                "upola",
                workers,
                hops,
                move |_w| build_upola(&rt2, n, &td2),
                move |st, hop| {
                    let row = &rows2[hop % rows2.len()];
                    upola_hop(st, hop % (N_PARTS - 1), row);
                },
            );
            upola[idx].push(run.hops as f64 * run.worker as f64 / run.secs);
        }
        for (idx, workers) in [1usize, 2, 4].into_iter().enumerate() {
            let rt2 = Arc::clone(&rt);
            let td2 = tables.clone();
            let rows2 = rows.clone();
            let run = measure_workers(
                "fused",
                workers,
                hops,
                move |_w| Arc::clone(&rt2),
                move |rt, hop| {
                    let out = rt
                        .run_goldilocks_ntt_transform(&rows2[hop % rows2.len()], &td2.fwd, None)
                        .expect("fused ntt");
                    std::hint::black_box(&out);
                },
            );
            fused[idx].push(run.hops as f64 * run.worker as f64 / run.secs);
        }
    }
    for (name, cells) in [("upola", &upola), ("fused", &fused)] {
        let med: Vec<f64> = cells.iter().map(|v| median(v.clone())).collect();
        println!(
            "{name:6} median aggregate hops/s: 1w={:9.1} 2w={:9.1} (x{:.2}) 4w={:9.1} (x{:.2})",
            med[0],
            med[1],
            med[1] / med[0],
            med[2],
            med[2] / med[0]
        );
    }

    // ---- batched hops (after): 1 H2D + 1 graph replay + 1 D2H per batch ----
    println!("\n== batched hops (after) ==");
    let mut batch_rates: Vec<(usize, f64)> = Vec::new();
    let mut per_batch: Vec<Vec<f64>> = vec![Vec::new(); BATCH_SIZES.len()];
    // Keep each cell near 2000 timed hops so small batches are not timed for 20 ms only.
    let calls_for = |batch: usize| (2000 / batch).max(8);
    for _rep in 0..reps {
        for (idx, &batch) in BATCH_SIZES.iter().enumerate() {
            let rows_batch = Arc::new({
                let mut v = Vec::with_capacity(batch * SLOTS * n);
                let mut s = 0xB00B_0000u64 + batch as u64;
                for _ in 0..batch * SLOTS * n {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    v.push(s % GL_P);
                }
                v
            });
            let rt2 = Arc::clone(&rt);
            let td2 = tables.clone();
            let rate = measure_batched(
                1,
                batch,
                calls_for(batch),
                move |_w| build_upola(&rt2, n, &td2),
                rows_batch,
            );
            per_batch[idx].push(rate);
        }
    }
    for (idx, &batch) in BATCH_SIZES.iter().enumerate() {
        let med = median(per_batch[idx].clone());
        batch_rates.push((batch, med));
    }
    let base = batch_rates[0].1;
    println!("\n batch | median hops/s | vs batch=1 | batch latency (ms @ 48 kHz)");
    for (batch, rate) in &batch_rates {
        println!(
            "{batch:6} | {rate:13.1} | {:10.2}x | {:8.2}",
            rate / base,
            *batch as f64 * n as f64 / SAMPLE_RATE * 1000.0
        );
    }
    let k = knee(&batch_rates);
    println!(
        "throughput knee: batch={k} (first batch within 5% of the best rate); \
         clamping at 128 is the API limit"
    );

    // Concurrency at the knee: captured graphs are per-state, so 4 workers must still scale.
    let k_rows = Arc::new({
        let mut v = Vec::with_capacity(k * SLOTS * n);
        let mut s = 0xB00B_0000u64 + k as u64;
        for _ in 0..k * SLOTS * n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push(s % GL_P);
        }
        v
    });
    let mut batched4: Vec<f64> = Vec::new();
    for _rep in 0..reps {
        let rt2 = Arc::clone(&rt);
        let td2 = tables.clone();
        batched4.push(measure_batched(
            4,
            k,
            calls_for(k),
            move |_w| build_upola(&rt2, n, &td2),
            Arc::clone(&k_rows),
        ));
    }
    let med4 = median(batched4);
    let med1 = batch_rates
        .iter()
        .find(|(b, _)| *b == k)
        .map(|(_, r)| *r)
        .unwrap_or(f64::NAN);
    println!(
        "batched median aggregate hops/s at batch={k}: 1w={med1:.1} 4w={med4:.1} (x{:.2})",
        med4 / med1
    );

    // ---- host vs device crossover over block length (1 worker) ----
    println!("\n== host vs device crossover (1 worker) ==");
    println!("     n | per-hop GPU | batched GPU | host model |  host/GPU(batched)");
    for &nc in CROSSOVER_N.iter() {
        let tdc = ntt_plan(nc);
        let rows_c: Vec<Vec<u64>> = (0..4).map(|w| field_vec(0x9000 + w as u64, nc)).collect();
        let hops_c = (1_000_000 / nc).clamp(64, 2000);
        let calls_c = 64usize;

        let rt2 = Arc::clone(&rt);
        let td2 = tdc.clone();
        let rows2 = rows_c.clone();
        let per_hop = measure_workers(
            "  gpu",
            1,
            hops_c,
            move |_w| build_upola(&rt2, nc, &td2),
            move |st, hop| {
                let row = &rows2[hop % rows2.len()];
                upola_hop(st, hop % (N_PARTS - 1), row);
            },
        );
        let gpu_per_hop = per_hop.hops as f64 / per_hop.secs;

        let mut v = Vec::with_capacity(64 * SLOTS * nc);
        let mut s = 0x0C0C_0000u64 + nc as u64;
        for _ in 0..64 * SLOTS * nc {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push(s % GL_P);
        }
        let rt3 = Arc::clone(&rt);
        let td3 = tdc.clone();
        let batched = measure_batched(
            1,
            64,
            calls_c,
            move |_w| build_upola(&rt3, nc, &td3),
            Arc::new(v),
        );

        let td4 = tdc.clone();
        let rows4 = rows_c.clone();
        let host = measure_workers(
            "host",
            1,
            hops_c,
            move |_w| build_host(nc, &td4),
            move |st, hop| host_hop(st, &rows4[hop % rows4.len()]),
        );
        let host_rate = host.hops as f64 / host.secs;

        println!(
            "{nc:6} | {gpu_per_hop:11.1} | {batched:11.1} | {host_rate:10.1} | {:14.3}",
            host_rate / batched
        );
    }
}
