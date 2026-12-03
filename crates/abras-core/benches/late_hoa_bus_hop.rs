//! Hop-cost probe for [`LateHoaBusEngine`] against the 5.33 ms/hop budget.
//!
//! 48 kHz with a 256-sample hop is `256 / 48_000 = 5.333...` ms, the budget
//! pinned by `docs/handoffs/live-pose-hoa-bus-design.md` §2. The probe builds
//! the production-width world-space schedule (2,176 folded filters over
//! order-7 / 64-channel HOA), a deterministic 18-slot synthetic bank (the same
//! construction the late-bus contract fixtures use, so no external file is
//! read), a zero-valued folded filter bank and decoder, and measures the
//! steady-state [`LateHoaBusEngine::process_hop`] cost in the engaged state
//! after priming. The measurement therefore covers the full engine hop (direct
//! + early bank plus the late bus), not the bus kernel in isolation.
//!
//! Run:
//!
//! ```text
//! cargo bench -p abras-core --bench late_hoa_bus_hop
//! cargo bench -p abras-core --features cuda --bench late_hoa_bus_hop
//! ```
//!
//! The single-threaded CPU reference is expected ~3x the budget (design Stage 0
//! measured 15.3-15.8 ms/hop); only the GPU-resident bus is a real-time
//! candidate, so the budget verdict is applied to the GPU path. With the `cuda`
//! feature enabled and a device present, an over-budget median is a hard
//! failure. Without a device the GPU leg prints a loud skip; setting
//! `ABRAS_REQUIRE_CUDA_TESTS` to any non-empty, non-`0` value makes that a hard
//! failure, matching the test-suite policy. There is no fixture to go missing:
//! every input is generated here.

use std::hint::black_box;
use std::time::Instant;

use abras_core::dsp::SLOTS;
use abras_core::hoa::HOA_CH;
use abras_core::plus::{
    BinauralPlus, KernelBank, LateHoaBusDecoder, LateHoaBusEngine, LateHoaBusFilters,
    LateHoaBusSchedule, LateHoaBusState, PlusCfg, SlotGeometry,
};

/// `256` samples at `48_000` Hz. The design rounds this to 5.33 ms.
const HOP_BUDGET_MS: f64 = 256.0e3 / 48_000.0;
/// LFE is not part of the 17-channel bus feed; the direct/full engines still
/// filter it.
const SLOT_LFE: usize = 3;
/// Frozen bus feed order (the 17 full-range slots, LFE excluded).
const BUS_SLOT_ORDER: [usize; 17] = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
/// Discarded hops after priming, then measured hops. The discard absorbs any
/// lazy first-touch cost in the output buffers; priming itself is one call.
const DISCARD_HOPS: usize = 2;
const MEASURED_HOPS: usize = 32;

/// Deterministic 18-slot bank longer than `N_IR` so the NUPOLA FDL path stays
/// active. Same construction as `tests/late_bus_contract.rs::test_bank`.
fn test_bank() -> KernelBank {
    let n_ir = 4_096usize;
    let mut ir_l = Vec::with_capacity(SLOTS);
    let mut ir_r = Vec::with_capacity(SLOTS);
    for ch in 0..SLOTS {
        let mut l = vec![0.0_f64; n_ir];
        let mut r = vec![0.0_f64; n_ir];
        l[0] = 1.0 - 0.01 * ch as f64;
        r[0] = 0.9 - 0.01 * ch as f64;
        for n in 0..n_ir {
            let env = (-(n as f64) / (n_ir as f64 / 4.0)).exp();
            l[n] += 0.05 * (((ch * 37 + n * 13) % 101) as f64 / 101.0 - 0.5) * env;
            r[n] += 0.05 * (((ch * 53 + n * 29) % 97) as f64 / 97.0 - 0.5) * env;
        }
        ir_l.push(l);
        ir_r.push(r);
    }
    KernelBank {
        sample_rate: 48_000,
        cfg: PlusCfg::default(),
        geometry: SlotGeometry::WFX,
        ir_l,
        ir_r,
        pre_delay_samples: 48,
        room_decoder: None,
        fdtd_dt_s: None,
    }
}

fn test_signals(frames: usize) -> Vec<Vec<f64>> {
    (0..SLOTS)
        .map(|slot| {
            (0..frames)
                .map(|t| {
                    if slot == SLOT_LFE {
                        0.0
                    } else {
                        ((t * 37 + slot * 101) % 211) as f64 / 211.0 - 0.5
                    }
                })
                .collect()
        })
        .collect()
}

fn hop_slots(signals: &[Vec<f64>], start: usize, hop: usize) -> [Option<&[f64]>; SLOTS] {
    let mut out: [Option<&[f64]>; SLOTS] = [None; SLOTS];
    for &slot in BUS_SLOT_ORDER.iter() {
        out[slot] = Some(&signals[slot][start..start + hop]);
    }
    out
}

/// Production-width engine over a zero-valued fold. Zero spectra are legal
/// input (the contract's ZERO-bypass test uses one) and the CPU MAC has no
/// zero shortcut, so the measured arithmetic is the full 2,176-filter hop.
fn build_engine(use_cuda: bool, bank: &KernelBank) -> LateHoaBusEngine {
    let schedule = LateHoaBusSchedule::world_space(256);
    let channels = 17usize;
    let ears = 2usize;
    let groups = ears * HOA_CH;
    let len = groups * schedule.group_stride(channels);
    let filters = LateHoaBusFilters::new(
        schedule,
        channels,
        HOA_CH,
        ears,
        vec![0.0_f64; len],
        vec![0.0_f64; len],
    )
    .expect("zero folded filters must match the world-space schedule");
    let decoder = LateHoaBusDecoder::zeros(schedule, HOA_CH, ears);
    let cfg = PlusCfg::default();
    let mask = (1u32 << SLOTS) - 1;
    let full = BinauralPlus::from_bank(mask, cfg.clone(), 48_000, bank);
    let direct = BinauralPlus::from_bank(mask, cfg, 48_000, bank);
    LateHoaBusEngine::new(full, direct, filters, decoder, use_cuda).expect("late-bus engine")
}

fn run_hop(
    engine: &mut LateHoaBusEngine,
    signals: &[Vec<f64>],
    start: usize,
    hop: usize,
    out_l: &mut [f64],
    out_r: &mut [f64],
) {
    let slots = hop_slots(signals, start, hop);
    engine
        .process_hop(&slots, out_l, out_r, hop)
        .expect("late-bus hop");
}

/// Returns `(median_ms, gpu_active)`. The first call primes the bus from the
/// (zero) input history and is excluded; the following hops are steady state.
fn measure(label: &str, use_cuda: bool, bank: &KernelBank) -> (f64, bool) {
    let mut engine = build_engine(use_cuda, bank);
    let hop = engine.hop();
    assert_eq!(hop, 256, "the budget is pinned to the 256-sample hop");
    // `Pose::ZERO` normally bypasses the bus; force the engaged path so the
    // measurement is the late-bus render, not the baked BRIR.
    engine.force_bus(true);
    let frames = (1 + DISCARD_HOPS + MEASURED_HOPS) * hop;
    let signals = test_signals(frames);
    let mut out_l = vec![0.0_f64; hop];
    let mut out_r = vec![0.0_f64; hop];

    run_hop(&mut engine, &signals, 0, hop, &mut out_l, &mut out_r);
    assert_eq!(
        engine.state(),
        LateHoaBusState::Engaged,
        "the priming hop must leave the engine engaged"
    );
    for d in 0..DISCARD_HOPS {
        let start = (1 + d) * hop;
        run_hop(&mut engine, &signals, start, hop, &mut out_l, &mut out_r);
    }

    let mut samples = Vec::with_capacity(MEASURED_HOPS);
    for h in 0..MEASURED_HOPS {
        let start = (1 + DISCARD_HOPS + h) * hop;
        let begin = Instant::now();
        run_hop(&mut engine, &signals, start, hop, &mut out_l, &mut out_r);
        samples.push(begin.elapsed().as_secs_f64() * 1e3);
    }
    black_box((&out_l, &out_r));

    samples.sort_by(|a, b| a.total_cmp(b));
    let median = samples[samples.len() / 2];
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let gpu = engine.bus_gpu_active();
    println!(
        "{label}: median {median:.3} ms/hop, mean {mean:.3}, min {:.3}, max {:.3} | \
         {:.2}x the {HOP_BUDGET_MS:.3} ms budget | gpu_active={gpu}",
        samples[0],
        samples[samples.len() - 1],
        median / HOP_BUDGET_MS,
    );
    (median, gpu)
}

/// Mirrors the test-suite policy: any non-empty, non-`0` value demands the
/// device leg instead of allowing a loud skip.
fn require_cuda_tests() -> bool {
    std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
        .ok()
        .is_some_and(|v| !v.is_empty() && v != "0")
}

fn main() {
    println!(
        "late-bus hop probe: world_space(256), 17 speakers x 2 ears x {HOA_CH} HOA, \
         48 kHz / 256-sample hop = {HOP_BUDGET_MS:.3} ms budget"
    );
    let bank = test_bank();
    let (cpu_ms, cpu_gpu) = measure("CPU engine", false, &bank);
    assert!(
        cpu_ms.is_finite() && cpu_ms > 0.0,
        "the CPU probe did not measure a hop"
    );
    assert!(
        !cpu_gpu,
        "a use_cuda=false engine must not report a live bus"
    );

    if cfg!(feature = "cuda") {
        let (gpu_ms, gpu_active) = measure("GPU engine", true, &bank);
        if gpu_active {
            println!(
                "GPU verdict: median {gpu_ms:.3} ms/hop vs {HOP_BUDGET_MS:.3} ms budget \
                 ({:.2}x)",
                gpu_ms / HOP_BUDGET_MS
            );
            assert!(
                gpu_ms < HOP_BUDGET_MS,
                "late-bus engine hop {gpu_ms:.3} ms exceeds the {HOP_BUDGET_MS:.3} ms budget"
            );
        } else {
            println!(
                "GPU leg: no resident bus (runtime/device unavailable); CPU reference is \
                 {cpu_ms:.3} ms/hop = {:.2}x the {HOP_BUDGET_MS:.3} ms budget. The budget is \
                 the GPU-resident target; design Stage 0 measured the CPU reference at \
                 15.3-15.8 ms/hop.",
                cpu_ms / HOP_BUDGET_MS
            );
            assert!(
                !require_cuda_tests(),
                "ABRAS_REQUIRE_CUDA_TESTS is set but the late-bus hop probe has no resident \
                 GPU bus (build with --features cuda on a CUDA host)"
            );
        }
    } else {
        println!(
            "GPU leg: not built (enable --features cuda); CPU reference is {cpu_ms:.3} ms/hop \
             = {:.2}x the {HOP_BUDGET_MS:.3} ms budget",
            cpu_ms / HOP_BUDGET_MS
        );
        assert!(
            !require_cuda_tests(),
            "ABRAS_REQUIRE_CUDA_TESTS is set but the bench was built without --features cuda"
        );
    }
}
