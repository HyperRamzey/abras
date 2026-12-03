# Live-pose HOA late bus — World-Space NUPOLA design note

Status: architecture approved; Stage 0 measured in `room.rs` (fold equivalence, memory,
CPU hop model) and re-measured on the `[ear][ch][hoa][part][bin]` ingest order. Stage 1
`LateFieldPlan` extraction verified bit-identical at ZERO with a passing sabotage check;
the decoder-contract rotation cross-check is measured (max relative L2 5.374e-16 at a
nonzero pose). Stages 2-4 not started. No bus code and no commits.
Gate reference: `docs/handoffs/roadmap-temp-2026-11-28.md` Wave 1.5:
"NUPOLA measured rotation-to-sound < 10-15 ms with non-uniform partitions;
head-tracked HOA room rotation driven by `tracking::RotationPlan`; BEM room and
1 ms pre-delay intact; CPU/CUDA parity; sabotage test per new invariant."

## 0. What exists today

`BinauralPlus` is a fixed-kernel partitioned convolution engine. The room late field is
decoded per `(speaker, zone, band)` inside IR synthesis (`room.rs:4838-4878`: one
`sh[ch][z][b]` order-7 vector, one zone-windowed tail spectrum `S_ear[ch][z][b][k]`, one
per-bin `scale[z][b][k]`, then one MagLS decode per cell) and collapsed into 18 stereo
BRIRs by `KernelBank::synthesize_with_assets_heights` (`plus.rs:926-1437`).
`BinauralPlus` owns only the partitioned kernels/FDL/NUPOLA state; `process_hop` is
fixed-kernel MAC. `HeadTrackedRoomDecoder::rotate_hop` has no runtime consumer. A
runtime bus has to be built, not wired.

## 1. Runtime model: World-Space NUPOLA

The bake is algebraically a world-space convolution. For one source and ear `e`:

```
out_e[k] = sum_{z,b} S_e[ch,z,b,k] * (D_e(k) . sh[ch,z,b]) * scale[z,b,k]
         = D_e(k) . sum_i ( sum_{z,b} sh_i[ch,z,b] * scale[z,b,k] * S_e[ch,z,b,k] )
         = D_e(k) . Y_e(k)
```

Fold at synthesis time, per source `ch`, ear `e`, HOA channel `i`:

```
H[ch,e,i,k] = sum_{z,b} sh_i[ch,z,b] * scale[z,b,k] * S_e[ch,z,b,k]
```

At runtime the speaker feeds `X_ch(k)` mix into the HOA domain first:

```
Y_e,i(k) = sum_ch X_ch(k) * H[ch,e,i,k]
out_e(k) = D'_e(k) . Y_e(k),      D'_e(k) = D_e(k) * R
```

`R` is the order-7 Wigner-D rotation. Folding the pose into the decoder means the signal
path contains no Wigner-D at all: a pose update rewrites only the 2 x 64 decoder rows per
bin (`D(k)` has 680 nonzeros), while the 2,176 filter spectra stay resident and static
per synthesis. The real ear channels are `2 x 64 = 128`, not 64: `base_l` and `base_r`
are independent velvet/FDN tails, so `S_L != S_R`.

Static identity is preserved by the additive/bypass rule, not by the equivalence above:
at `Pose::ZERO` the renderer uses the existing full baked BRIR and executes **no bus
arithmetic**, so the output is bit-identical by construction. The folded form is
algebraically equal to the bake (summation order differs), so it is verified with a
stated relative tolerance in Stage 0; it is not a bit-exact reproduction path and never
runs at ZERO.

## 2. Corrected counts, schedule, memory

Measured against the actual bank path, not the earlier 18-speaker estimate:

- The room solver skips LFE: `plus.rs:1195-1198` does `if ch == SLOT_LFE { continue; }`
  before the only room-synthesis call. Active feeds are 17, in frozen mask-slot order
  `[0 FL, 1 FR, 2 FC, 4 BL, 5 BR, 6 FLC, 7 FRC, 8 BC, 9 SL, 10 SR, 11 TC, 12 TFL,
  13 TFC, 14 TFR, 15 TBL, 16 TBC, 17 TBR]`. LFE is non-directional and stays out; adding
  it would change behaviour, not fix a bug.
- `(ch,z,b)` vectors/tails: 17 x 4 x 10 = **680** (not 720). Time-domain tails:
  680 x 2 x 15,616 x 8 B = **169.9 MB (162.0 MiB)**.
- Bus filters: 17 x 2 x 64 = **2,176**. Partition schedule: head 8 x 256 (FFT 512,
  257 bins) + tail 7 x 2048 (FFT 4096, 2,049 bins) = 15 partitions, 16,384 taps,
  **16,399 bins/filter**.
- Resident partition spectra: 2,176 x 16,399 x 16 B = **570.7 MB (544.5 MiB)**.
  Time-domain alternative: 2,176 x 16,384 x 8 B = **285.2 MB (272.0 MiB)**.
- Synthesis-time fold: 2,176 x 40 x 16,385 = **1.426e9 complex MAC** (one-off).
- Tail placement: the 15,616-sample late tail is written at
  `pre_smp = round((pre_delay_s + 0.012) * fs) = 624` samples at 48 kHz
  (`room.rs:4793`). The 16,384-tap folded filter therefore has support
  **[624, 16,240)**, not `[0, 15,616)`; the final 2,048-tap partition ends with 144
  zero samples. **Decided: keep the 624 placement in `H`.** Sample 0 is bake t=0, which
  is the late field's time alignment with the direct+early BRIR; stripping 624 would
  require inserting exactly 624 samples of delay on the bus output for no memory or
  compute saving. No delay element on the bus path.

Settings measured: 48 kHz, `RoomQuality::Preview` (the `PlusCfg::default()` bank),
`use_fdn_velvet = false`, `n_synth = 2 * N_IR_ROOM = 32,768` (nb = 16,385), and
`use_cuda = false` for the reference synthesis (the fold consumes the same `(sh, S, scale)`
records wherever the room solver ran). Figures for other sample rates scale with the
bank's `n_ir` and are not covered by Stage 0.

Compute at the chosen 256-sample hop (187.5 hops/s):

| term | GFLOP/s |
|---|---|
| convolution: 2,176 filters x 3,848.875 average bins/hop x 8 flops | 12.56 |
| decode: 128 groups x (257 + 2,049/8) bins/hop = 65,680 cMAC/hop | 0.10 |
| input/output FFTs | ~0.3 |
| total | ~13.0 |

That is **~2.8% of the RTX 5070's ~0.47 TFLOP/s FP64 ceiling**. The earlier
3.15-3.89 GFLOP/s decode figure was an upper bound that charged the full 16,399 bins on
every hop; `pose_bus.cu` decodes once per launched level, so the real term is 65,680
cMAC/hop. Stage 0 uses the measured kernel shape. The single-threaded CPU reference
measured 15.3-15.8 ms/hop (3.0x the 5.33 ms budget); only the resident GPU bus is a
real-time candidate, and phase-b owns that timing.

Hop basis: **256 samples**, because the head partition block is 256 and the schedule is
built around it. Latency = 256/48k = 5.33 ms + 1 ms pre-delay = **6.33 ms**, inside the
10-15 ms gate. A 128-sample basis would require 16 x 128 head partitions, double the
required TF/s, and give 3.67 ms; it is not used.

## 3. Pose engagement, static identity, bus-at-ZERO policy

- At `Pose::ZERO`: full baked BRIR, bus stopped. Bit-identical to today; no bus arithmetic.
- At a nonzero pose: the main bank must switch from the full BRIR (direct + early + baked
  late) to a **direct + early-only BRIR**, and the bus supplies the late field. Without
  that switch the baked late field and the bus late field would double.
- Chosen policy: the bus is **primed on engagement**, not run continuously at ZERO. The
  engine already keeps per-speaker input history for its own partitioned convolution; on
  engagement the bus primes its FDL from the last 16,384 samples per active speaker,
  computes one priming pass, and crossfades from the full BRIR to direct+early+bus over
  one 256-sample hop (raised cosine). Disengagement crossfades back over one hop, then
  stops the bus. Running the bus continuously at ZERO was rejected: it spends ~13.0
  GFLOP/s FP64 while muted and contradicts the "no bus arithmetic at ZERO" rule.
  If the input history cannot be exposed by `plus.rs`, this is the decision point to
  revisit; the alternative is continuous muted operation at that cost.
- Transition test (Stage 4): engage and disengage at a nonzero pose and assert no click:
  the first bus hop after the fade starts at gain 0 (bit-identical to bypass), the
  crossfade is sample-continuous, and the per-hop energy step is bounded. Sabotage: hard
  switch with no fade must fail the test.

## 4. Folded-filter / decoder contract (room.rs -> LateHoaBus)

Agreed with phase-b (layout counter accepted):

- **Filters** (room.rs output, plain arrays, no room.rs types): room.rs emits the ingest
  order `[ear][ch][hoa][part][bin]` expected by
  `LateHoaBusFilters::from_ear_ch_hoa_part`. Phase-b reorders once at build time to the
  resident global `[e][i][p][ch][bin]`, flattened as
  `H[gbase + pbase(p) + ch*nbins_p + k]` with
  `g = e*64 + i`, `gbase = g * 17 * 16,399`,
  `pbase(p) = sum_{q<p} 17 * nbins_q`. Head parts 0..7 then tail parts 0..6.
  2,176 filters, 48 kHz Stage 0 contract. Bin contiguous per `i`; `ch` in the frozen
  17-slot order.
- **Decoder** (room.rs output): `D'_e(k) = D_e(k) * R` host-side,
  `[ear][grid][i][bin]` split re/im. Two grids: head 257 bins and tail 2,049 bins.
  The tail array is `D'` sampled on the 4,096-FFT grid (synthesis bin `8b`); head bin
  `k` is `D'` at 4,096-grid bin `8k` (synthesis bin `64k`), which is what a 512-FFT
  head partition needs. Pose updates replace only these two matrices; the consumer
  never sees Wigner-D. Confirmed after the ingest reorder: `stage0_cpu_block_bench`
  samples `dec[64*k]` for head bin `k` and `dec[8*k]` for tail bin `b`, and the reorder
  permutes only the `(ch, part)` storage axis, so both grids hold unchanged.
  API (room.rs): `room_decode_grids_for_pose(&MagLsDecoder, Pose) -> RoomDecodeGrids`
  with `head_re/head_im` (`2*64*257`) and `tail_re/tail_im` (`2*64*2,049`) indexed
  `[ear][i][bin]`; `Pose::ZERO` is `to_bits`-identical to the unrotated synthesis rows.
- **Hop input/output**: 17 speaker spectra `[ch][bin]` on both grids in; 2 ear spectra
  out; `LateHoaBus` owns IFFT/OLA and returns the stereo late stream. The bus must be
  time-aligned with the direct+early BRIR (the 624-sample offset is already in `H`).
- **Tail partition padding**: the final 2,048-tap partition is always supplied at full
  length. The 624-sample placement is kept in `H`: support ends at tap 16,240, so the
  last **144** samples of that partition are zero, not 768. Decided with phase-b; there
  is no delay element on the bus path.
- **MAC order** (CPU reference = GPU kernel): head partitions then tail, `g = e*64+i`
  outer, `ch` in the frozen 17-slot order, bin contiguous, `__dmul_rn`/`__dadd_rn`,
  no FMA.
- **Resident requirement**: filters stay resident on device, uploaded once per synthesis
  or pose change; per hop upload only the 17 input spectra and download the two ear
  spectra. The per-call `try_run_nupola_spectral_mac_f64` wall time is **not** the
  production number: it re-uploads every term per call, which at bus width is tens of
  GB per hop.
- **Registry**: `ALL_CUDA_KERNELS` in `crates/abras-cuda/src/lib.rs` holds **20 entries**;
  `pose_bus.cu` is the `pose_bus` entry at index 14 (1-based). `bem_aca` is entry 7, not
  the 13th the earlier layout note assumed. Do not hardcode the count: re-read the
  registry at implementation time. If the bus reuses `nupola_mac` unchanged there is no
  new entry.

## 5. Stages, done criteria, tests, sabotages

**Stage 0 — measurement only (room.rs).**
- Inspection probe for `sh`, `S_ear`, per-bin `scale`, and late-only ear spectra
  (`synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_probe`).
- Build folded `H` from the 17 real sources; record fold MAC/time and memory.
- Verify algebraic equivalence against the bake at ZERO (late-only spectra and IRs,
  relative L2; tolerance recorded, target <= 1e-12; summation order differs).
- Measure CPU per-hop conv+decode time at 48 kHz, 256-sample hop; GPU resident-shape
  throughput from phase-b's kernel if available, otherwise record analytic only and say so.
- Done: numbers recorded here; probe call leaves the production render bit-identical
  (`to_bits` test); no production path altered beyond the inspection API.
- **Measured (release, 48 kHz, `stage0_fold_equivalence_memory_and_cpu_hop_cost`):**
  - ZERO-pose equivalence over all 17 bank speakers: max relative L2 **9.153e-16**
    (asserted <= 1e-12), max partition rfft/irfft round-trip **3.899e-16**, min
    peak `|H|` 1.917e-2. The fold is algebraically the bake, not an approximation.
  - Fold cost: **3.4 s** for all 17 speakers (201.3 ms/speaker), one-off at synthesis
    (3.5-4.3 s across runs); the 17 reference renders themselves took 11.4 s.
  - Memory: spectra **570,947,584 B = 544.5 MiB** (35,684,224 complex values);
    time-domain alternative **285,212,672 B = 272.0 MiB**.
  - CPU hop model follows `pose_bus.cu` (one head launch over 8 partitions and one
    decode per hop, one tail launch over 7 partitions and one decode every 8th hop,
    transient Y): **15.8 ms/hop = 3.0x the 5.33 ms budget** (15.3-15.8 ms across runs),
    535.4 McMAC/s, 4.28 GFLOP/s at 8 flop/cMAC, 8,440,832 cMAC/hop. This is the
    single-threaded scalar reference, not the production path; the GPU kernels are
    phase-b's.
  - GPU timing: phase-b's resident `LateHoaBus::bench_hops(level, iterations)` now
    exists (kernel-only store/MAC/decode with filters and inputs resident), but parity
    has not run on a green core tree, so no GPU number is claimed here.
  - Sabotage discrimination verified: dropping the band `scale` from the fold raises
    relative L2 to 9.24 / 11.50 (test fails at speaker 0); changing a tail partition
    from 2,049 to 2,048 bins fails the layout contract at 16,392 vs 16,399.
  - Re-measured after the ingest-order change: equivalence and memory identical
    (9.153e-16 / 3.899e-16 / 544.5 MiB); fold 3.2 s (185.3 ms/speaker), 17 renders
    13.3 s under load, CPU bus 14.7 ms/hop = 2.8x the 5.33 ms budget, 573.2 McMAC/s,
    4.59 GFLOP/s. The frozen numbers above remain the reference; timing is
    load-dependent.

**Stage 1 — `LateFieldPlan` extraction (room.rs).**
- Refactor the late-field loop into a plan whose ZERO accumulation is the current path;
  the public synthesis functions delegate to it.
- Done: old vs new synthesis at ZERO `to_bits()` equal for bed FL and height TFL (the
  two bank shapes); sabotage: perturb one `sh` component -> test fails.
- **Measured (release, `late_field_plan_injection_is_bit_identical_at_zero_for_bed_and_height`):**
  ZERO `to_bits()` identity between the plain render and the probe ->
  `LateFieldPlan::from_probe` -> injected render for bed FL and height TFL across all
  4,097 bins and both ears (passed, 1.33 s; re-run after revert 1.27 s). The plan is
  `LateFieldBand {zone, band, sh, tail_l, tail_r, scale}` in synthesis order; decode is
  deferred to `accumulate_zero`; injection skips only the late layer.
- Sabotage: doubling the first nonzero `scale` of band 0 in `from_probe` fails at
  `bed FL: left real bin 1` (base bits 4620751528189346867 vs injected
  4620751528346828252); reverted, re-run green. In-test control: `sh[0] += 1e-3`
  changes the output, so the records are load-bearing.

**Rotation cross-check / pose API — decoder contract (room.rs, Stage 2 input).**
- API: `room_decode_grids_for_pose(&MagLsDecoder, Pose) -> RoomDecodeGrids`
  (`head_re/head_im` `2*64*257`, `tail_re/tail_im` `2*64*2,049`, `[ear][i][bin]`).
  Host-side `D'_e(k) = D_e(k) * R` on the two §4 grids (head 257 bins = synthesis bin
  `64k`; tail 2,049 bins = synthesis bin `8b`), built from the same `R` path as the
  cross-check; phase-b never re-derives Wigner-D.
- Through the API, contracted in `pose_bus.cu` order (`sum_i H_i * D'_i`, `i`
  ascending) against a star-operator bake that rotates each band's `sh` by the same `R`
  before decoding: max relative L2 **5.374e-16** (head 5.283e-16 / 5.185e-16, tail
  5.300e-16 / 5.374e-16 per ear; tolerance 1e-12) on the real 32,768-grid zone/band
  field at yaw 30 / pitch -12 / roll 7 deg.
- `Pose::ZERO` returns the unrotated rows `to_bits`-identical to the fold emitter
  samples `dec[64*k][i]` / `dec[8*b][i]` over both grids and ears.
- A pose update changes only the decoder rows: a 571 MB resident filter bank
  (35,684,224 complex values) held alongside keeps the same bit hash
  (`5f545abc30874830`) across two pose changes.
- Skipping the rotation gives **1.805e-1 - 2.503e-1** relative L2 (in-test control
  asserts > 1e-3). Sabotage `ABRAS_SABOTAGE_ROTATION=1` (env-gated inside the API,
  default path clean) reddens the equality assert at 2.503e-1; unset re-runs green.
- Command: `cargo test --release -p abras-core --lib rotation_cross_check -- --ignored
  --nocapture` (ignored: 16,385-bin decoder build + fold; 2.03 s). FDL hop mechanics
  remain phase-b's; this checks the decoder algebra and grid sampling, not bus timing.

**Stage 2 — CPU delta bus (plus.rs, feature-gated off by default).**
- Implement the fold consumer, direct+early-only bank switch on engagement, priming and
  one-hop crossfade; at ZERO the delta path returns without arithmetic.
- Done: ZERO bypass bit-identical to today's render; folded bus equals the bake at ZERO
  within the Stage 0 tolerance; rotation observable at nonzero pose; engage/disengage
  transition test passes; sabotage: ignore the rotation (identity) -> fails; hard switch
  without fade -> fails; revert.

**Stage 3 — GPU resident bus.**
- Resident filters, per-hop input/output only; `pose-bus` (and decode, if split) through
  the existing NUPOLA MAC semantics; CPU/GPU `to_bits()` parity on packed terms;
  no-fallback assertion; registry entry handled per §4.
- Done: parity 0 ulp; measured kernel-only ms/hop within the 5.33 ms budget; sabotage:
  flip one rotation sign or one coefficient -> parity test fails; revert.

**Stage 4 — BinauralPlus/Renderer wiring.**
- `BinauralPlus::set_pose/clear_pose` (`Pose::ZERO` identity, idempotent, no unsafe,
  main-loop thread), `Renderer::set_pose/clear_pose` dispatch, effect on the next
  `process` block; NUPOLA and uniform paths both exercised.
- Done: daemon contract test (pose change between blocks), 18-receiver CUDA FDTD case
  included, end-to-end latency measured, static replay bit-identical, engage/disengage
  no-click test green.

Blast radius: bed-only 12-slot banks, non-room presets, FFT/UPOLA and NTT engines must all
replay bit-identically with pose disabled; every stage keeps the existing static tests
green.

## 6. User-facing limitations (state plainly)

- Only the diffuse room late field rotates. Direct HRTFs and early reflections (ISM/BTM)
  are decoded once at fixed directions and stay fixed when the head turns; this is the
  documented scope of "head-tracked HOA room rotation", not a hidden approximation.
- Translation (`x_cm`, `y_cm`, `z_cm`) is ignored by this gate. The pose struct carries
  translation, but only yaw/pitch/roll affect the render.
- LFE is not part of the bus (non-directional).

These statements go into the user-facing README section when the feature lands; the
README already points at this note.

## 7. Risks and ownership

- Compute: ~13 GFLOP/s FP64 (~2.8% of ceiling) is viable, but only if the filters
  are resident; the per-call shim is transfer-bound and must not be used as the bus path.
  The Stage 0 single-threaded CPU reference is 3.0x over the hop budget, so a CPU
  fallback is not a real-time path.
- Memory: 544.5 MiB resident spectra (or 272 MiB time-domain) plus the existing bank;
  fine on 12 GB, must be budgeted and freed with the bank.
- Equivalence: the fold changes summation order; static identity is guaranteed by the
  ZERO bypass, not by the fold. Stage 0 measured max relative L2 9.153e-16 against the
  bake over all 17 speakers, far inside the 1e-12 gate.
- Engagement: the direct+early-only switch and the priming path are the two places a
  doubling or a click can hide; both get dedicated tests and sabotages.
- Ownership: room.rs (probe, fold, decoder rows) is mine. plus.rs and the CUDA registry
  are phase-b's; the layout contract above is the interface. No `plus.rs` edits by me.

## 8. Open questions

1. Phase-b layout confirmed: `[e][i][p][ch][bin]` with the decoder grids above. The
   tail offset is decided: `H` keeps the 624-sample placement, so the final partition
   has 144 zero samples; no delay element on the bus path.
2. GPU resident-shape timing: phase-b's kernel entry vs analytic-only Stage 0.
3. Registry count at implementation time: `ALL_CUDA_KERNELS` now has 20 entries and
   `pose_bus` is entry 14; phase-b owns it. Re-read the registry rather than assuming a
   count.
