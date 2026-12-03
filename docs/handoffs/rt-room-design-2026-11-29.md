# RT room pipeline — design spike (2026-11-29)

Status: **design only.** No source file was edited for this note. Every API below was
read in this tree; line numbers are against these sha256 (first 16 hex):

| file | sha256 |
|---|---|
| `crates/abras-core/src/room.rs` | `0cd3cf9e7426872b` |
| `crates/abras-core/src/room/fdn/gfdn.rs` | `f5c40912e3c358d7` |
| `crates/abras-core/src/room/fdn/diff.rs` | `d9553b0a8fe73dbd` |
| `crates/abras-core/src/room/fdn/subband.rs` | `f6b9742b21be0718` |
| `crates/abras-core/src/room/decay.rs` | `791f3853a2ec8bea` |
| `crates/abras-core/src/scattering.rs` | `d40d5c05a1978e92` |
| `crates/abras-core/src/plus.rs` | `90f4fa9ce8994c2f` |
| `crates/abras-core/src/hoa.rs` | `bfed5dc240908813` |
| `crates/abras-core/src/magls.rs` | `b3b6d4815c680efd` |
| `crates/abras-core/src/atmosphere.rs` | `446080b514053c6a` |
| `crates/abras-core/src/tracking.rs` | `c937cac7a5cf318e` |
| `crates/abras-core/src/upmix.rs` | `1ffcb9369c0892f3` |
| `crates/abras-core/src/sofa.rs` | `959dbbd5b21449c4` |
| `crates/abras-core/src/externalization.rs` | `9a8b8ffe1a935c81` |
| `crates/abras-core/src/bem.rs` | `0ae0c3b4ffad7a39` |
| `crates/abras-core/src/hptf.rs` | `d08c62e9ceab1007` |
| `crates/abras-core/src/hrtf_dataset.rs` | `0f729362a457a6aa` |
| `crates/abras-core/src/pipeline.rs` | `9e30d78ac0a844ab` |

Target pipeline as recorded at `docs/handoffs/roadmap-temp-2026-11-28.md:1501-1548`
(three contours; missing pieces at 1528). This note fills in the API-level design for
those missing pieces.

**The one structural fact that drives the whole design:** the current synthesis already
produces order-7 HOA for the ray/late layer (`RoomBandHistogram = [[f64; HOA_CH];
ROOM_BAND_COUNT]`, `room.rs:3765`) but decodes the ISM taps per tap to two ears
(`magls.decode_direction`, `room.rs:5066`) and decodes the late records with a fixed
MagLS decoder (`LateFieldPlan::accumulate_zero`, `room.rs:4640`). The "HOA early bus"
is therefore mostly re-plumbing — encode the ISM taps into the same basis the rays
already use, keep the bus decoder-free, and move the decoder to the realtime stage.

All cost arithmetic below was checked with a `python3 -c` one-liner (the numbers printed
by that check are quoted inline).

---

## 1. Hybrid early-bus assembly

### 1.1 FDTD low band (0-80 ms, below the crossover)

- Solver: `FdtdSolver3d` (`room.rs:1801`), `FdtdSolver3d::new(geom, c_m_s, dx_m)`
  (`room.rs:1815`). `dx` is clamped to `[0.07, 0.40]` m (`room.rs:1817`); the Courant
  factor is fixed at `lambda = 0.55 < 1/sqrt(3)` (`room.rs:1825`) and
  `dt_s = lambda * dx / c_m_s` (`room.rs:1826`).
- Grid sizing for a voxel budget: `for_room_budget(geom, c_m_s, target_hz, max_voxels)`
  (`room.rs:1844`), with the documented examples at `room.rs:1838-1841` (ControlRoom
  `dx = 0.114 m`, 53 x 44 x 26 = 60,632 voxels, quoted as `504 Hz`; ControlRoom
  Production `dx = 0.085 m`, 71 x 59 x 35 = 146,615 voxels, quoted as `676 Hz`).
  The quoted Hz correspond to `c ~= 344.75 m/s` (504 * 6 * 0.114 = 344.736;
  676 * 6 * 0.085 = 344.760); at this doc's `c = 343` the same `dx` gives `501.46`
  and `672.55 Hz` (python-checked). Voxel products check out.
  `max_freq_6ppw(&self, c_m_s) = c / (6 dx)` (`room.rs:1858`).
- Boundary: `RoomGeometry::boundary_beta_map(&solver, band) -> Vec<f64>`
  (`room.rs:1140`) and `RoomGeometry::rlc_boundary(&solver, band) ->
  (Vec<Vec<FdtdRlcBranch>>, Vec<u16>)` (`room.rs:1166`); admittance from
  `wall_admittance` (`room.rs:1085`); `FdtdRlcBranch::from_specific_impedance`
  (`room.rs:2400`).
- Runs: `simulate_with_rlc_boundary(src_voxel, receivers, steps, materials,
  material_of_voxel) -> Result<Vec<Vec<f64>>, String>` (`room.rs:2520`); the
  constant-admittance peer `simulate_with_beta_map` (`room.rs:2079`); plain
  `simulate` (`room.rs:1949`). The two-run acoustic-reciprocity protocol (source at
  each ear, every rendered direction as a receiver) is documented at
  `room.rs:1866-1886`.
- Crossover: the synth derives `f_xover = clamp(0.55 / (6 * fdtd_dt_s), 150, 680)`
  when FDTD lows are present (`room.rs:5050-5054`). Within the clamp the expression
  is `c / (6 dx)` (since `dt_s = 0.55 dx / c`) — checked: at `dx = 0.085` m both give
  `672.549 Hz`. The clamp caps the result at **680 Hz**, so at the `dx` clamp floor
  `0.07` m the raw `816.667 Hz` becomes an effective `680.0 Hz` (python-checked against
  the actual clamp). Consequence: a sub-800 Hz contour is reachable, but the ceiling
  is `680 Hz`, not `816.7`; HiFi-HARP's 900 Hz reference (arXiv:2510.21257) is **not**
  reachable with the current `dx` clamp (needs `dx = 0.0635` m, below `0.07`).
  Record as an open gap, not a claim.
- Stitch into the render: `room.rs:5333-5395`. The FDTD series is resampled from
  `dt_s` to `1/fs` by linear interpolation after skipping `t_dir + 8 ms`
  (`room.rs:5347-5354`), peak-normalized and scaled by 0.12
  (`room.rs:5357-5358`), RFFT'd (`room.rs:5362-5365`), then weighted by a 4th-order
  low-pass `(1/(1+(f/f_xover)^2))^2` plus a 25 Hz DC high-pass
  (`room.rs:5371-5377`).
- Time scale: at `dx = 0.085`, `dt = 1.36297e-4 s`, so an 80 ms early window is
  `586.95` FDTD steps (checked). The FDTD **run length** is set by the target RT60,
  not by 80 ms; 587 steps is only the early-window length.

**Design decision (low band is not HOA).** The FDTD result is ear pressure, not a
field decomposition. Encoding it into the early HOA bus would require a receiver
per HOA basis direction (144 nodes at 60k voxels is not affordable, and the modal
field is not spatially resolved at those `ka`). Keep the low band as a **2-channel
bed** (as today) and let the HOA bus cover `f_xover .. Nyquist`; sum both at the
decoder input with the same LP/HP pair already in `room.rs:5069-5077` and
`room.rs:5373-5377`.

### 1.2 ISM above the crossover (orders 1-3, 0-80 ms)

- `image_sources_3d(geom, src_m, c_m_s, max_order) -> Vec<ImageSourceTap>`
  (`room.rs:3162`), `max_order <= 3`; 62 taps at order 3 (checked). Tap fields
  (`room.rs:3134-3150`): `delay_s` (relative to the direct path), `az_deg`, `el_deg`,
  `dist_m`, `wall_hits: [u8; 6]`, `band_reflection_energy: [f64; 10]`;
  `band_reflection_amp(band)` (`room.rs:3151`).
- Current treatment (`room.rs:5056-5090`): per tap, a **per-tap binaural decode**
  `magls.decode_direction(tap.az_deg, tap.el_deg)` at `room.rs:5066`, then per-bin
  gain `(d_dir / dist).min(0.85) * prod_wall refl_amp(f)^hits *
  atm.air_gain_linear(f, dist) * hp(f/f_xover)` (`room.rs:5062-5084`); the high-pass
  is `x^2/(1+x^2)` with `x = f/f_xover` (`room.rs:5069-5074`), applied only when
  FDTD lows are present. Wall absorption `WallMaterial::refl_amp(f_hz)`
  (`room.rs:597`); air absorption `AtmosphereCfg::air_gain_linear(f, distance)`
  (`atmosphere.rs:178`, with `alpha_db_per_m` at `atmosphere.rs:157`).
- **Hook:** replace the per-tap decode with an HOA accumulation. For tap `t` and bin
  `k`: `y = eval_sh_order7(az_t.to_radians(), el_t.to_radians())` (`hoa.rs:146`) and
  add `gain_k * y[c]` into a `[Complex; HOA_CH]` accumulator per bin; after the tap
  loop, one IFFT produces the early bus. The per-bin gain above is reused unchanged;
  only the direction-to-ears map moves from `hoa.rs:534` to `hoa.rs:146`.

### 1.3 Ray tracing above the crossover (already HOA)

- `raytrace_hoa_histogram_per_band(geom, atm, src_m, n_rays, max_bounces,
  n_time_bins, bin_dt_s, seed) -> Vec<RoomBandHistogram>` (`room.rs:3882`), with the
  CUDA peer `..._with_cuda` (`room.rs:4202`). Internally the arrival direction is
  encoded with `eval_sh_order7` at `room.rs:3376` and weighted by energy and
  `air_gain_linear^2`.
- Bin size in the synth: 4 ms (`room.rs:5160`), `n_bins` clamped to `[36, 200]`
  (`room.rs:5161`); rays/bounces by quality: Preview (2,048, 48), Production
  (50,000, 72) (`room.rs:5164-5167`).
- Buffer layout is already `hist[bin][band][channel]`; the early window uses only
  `bin_dt_s = 4 ms` bins 0..19 (80 ms).
- The per-band histogram uses `ROOM_BANDS_HZ` / `ROOM_BAND_COUNT = 10`
  (`room.rs:384-393`), with the same band table the material model uses.

### 1.4 BTM edge diffraction

- `add_btm_edge_diffraction(edge, src, rec, c_m_s, sample_rate, t_direct_s,
  pre_delay_s, ir)` (`room.rs:1651`), called per ear at `room.rs:5107-5124` and
  blended at 0.35 (`room.rs:5144-5146`).
- Design choice: encode each edge contribution by its incidence direction per edge
  segment (the BTM line integral already has a segment direction), or keep the BTM
  pair as an ear-domain bed send. Recommended: keep it as a **stereo send** in the
  first implementation — it is a low-energy desk/baffle cue, and a wrong HOA encode
  of a line source is worse than a correct stereo send. Revisit only if the A/B
  against the measured pp1 HRIRs shows a front-back cue loss.

### 1.5 The assembled early bus

- Representation: `early_bus: Vec<[f64; HOA_CH]>`, one SH vector per sample, length
  `ceil(0.080 * 48_000) = 3_840` frames = 1,966,080 bytes per source (checked).
  The bus starts at the direct arrival; the renderer adds the direct sound and the
  propagation delay separately.
- SH layout: ACN channel order, N3D normalization (`hoa.rs:144-145`); index
  `n^2 + n + m` for `m in -n..=n`, so order blocks start at `n^2`. `HOA_ORDER = 7`
  and `HOA_CH = 64` are compile-time constants (`hoa.rs:27-28`). N=5 keeps indices
  0..35 (36 ch), N=6 keeps 0..48 (49 ch), N=7 keeps all 64. `HoARotation::apply`
  already iterates order blocks as `base = n*n` (`hoa.rs:247-260`), so a truncated
  bus rotates without code changes.
- Synthesis: all three high-band producers are summed in the frequency domain into
  `[Complex; 64]` per bin (ISM), the ray histogram is already `[f64; 64]` per
  (bin, band), and one `irfft` yields the 3,840-frame bus. This keeps the exact
  fractional delays of the current ISM code (a time-domain integer-delay bus would
  quantize them).
- Where it plugs in: the shared implementation is
  `synthesize_hybrid_room_reflections_with_cuda_and_head_tracking_impl`
  (`room.rs:5011`), whose public wrappers are at `room.rs:4502` (plain),
  `4543` (CUDA), `4861` (head tracking), `4912` (probe), `4965` (late plan). Today it
  returns `(Vec<Complex>, Vec<Complex>)` for the two ears; the refactor adds a
  producer returning the bus plus the FDTD low pair, and moves the MagLS decode to
  the realtime stage. **No existing function returns this bus** — this is the
  missing piece at roadmap `1528`.
- Decoder independence is the invariant: the bus must not contain a decoder. The
  bit-exact anchor for the refactor is the ZERO-pose path
  (`LateFieldPlan::accumulate_zero`, `room.rs:4640`, fed by `from_probe`,
  `room.rs:4629`): ZERO-pose output before and after the refactor must be
  bit-identical (`to_bits`) for the late layer and within the documented fp
  rounding for the early layer.

---

## 2. Realtime path

### 2.1 Per-hop SH rotation

- `HoARotation` (`hoa.rs:205`): block-diagonal 64x64 row-major matrix, Wigner-D
  per order block, z-y-z Euler, active interpretation, mapped through the
  ACN/N3D real basis (doc at `hoa.rs:174-204`). Nonzeros:
  `sum_{n=0..7} (2n+1)^2 = 680` (checked). Methods: `identity` (`hoa.rs:212`),
  `from_yaw_pitch_roll` (`223`), `from_rotation_matrix` (`232`), `matrix` (`242`),
  `apply` (`247`, stack array, no allocation), `apply_in_place` (`262`),
  `apply_hop` (`269`, one `apply` per frame, allocation-free), `compose` (`277`).
- Pose plumbing: `Pose` (`tracking.rs:45`: x/y/z cm, yaw/pitch/roll deg, `ZERO` at
  `56`); `RotationPlan::from_pose` (`tracking.rs:240`), `rotation` (`255`),
  `rotate_hop` (`260`); `TrackingState::rotation_plan` (`tracking.rs:223`) and
  `fresh_pose` (`214`); stale threshold `DEFAULT_STALE_AFTER_NS = 100 ms`
  (`tracking.rs:32`); receiver `TrackingReceiver::bind` (`283`) / `poll` (`308`).
- Existing per-hop entry points: `HeadTrackedRoomDecoder::rotate_hop`
  (`plus.rs:4183`) and `decode_zone` (`plus.rs:4192`) — the latter rotates one
  64-vector and decodes it, used by the late-field plan. `decode_bands` (immediately
  after `4192`) rotates a batch and decodes each band.
- N=5/6 rotation: the matrix is built per order block, so a truncated bus is a
  slice; build only blocks 0..=N to save the unused entries. `MagLsConfig::channels()`
  (`magls.rs:292`) already expresses `(order+1)^2` with the `MAX_ORDER = 7` clamp
  (`magls.rs:86`), but `eval_sh_order7` itself is fixed at 64 outputs
  (`hoa.rs:146`) — truncate after evaluation.
- Per-order arithmetic (checked with `python3 -c`): nonzeros are
  `sum_{n=0..N} (2n+1)^2` = **286 (N=5), 455 (N=6), 680 (N=7)** MAC per 64-vector
  frame. At 48 kHz one frame is 20.833 us, so a frame's rotation is
  `2 x MAC` flop = 572 / 910 / 1,360 flop; at a conservative 100 MFLOP/s scalar
  that is 5.72 / 9.10 / 13.60 us, i.e. **27.5 / 43.7 / 65.3% of one frame**; at
  1 GFLOP/s it is 0.57 / 0.91 / 1.36 us (2.7 / 4.4 / 6.5%). Per 512-sample hop the
  rotation is 146,432 / 232,960 / 348,160 MAC, i.e. 13.73 / 21.84 / 32.64M MAC/s
  sustained. It fits the realtime budget at every order; D1 measures the real
  figure.

### 2.2 Decoder from the personal SOFA

- Existing builders: `MagLsDecoder::build(freqs, geom, distance_m, c_m_s,
  include_torso, taper_strength)` (`hoa.rs:473`) and
  `build_with_config` (`hoa.rs:492`), both snowman-model based. The general
  projection is `magls::build_decoder(freqs, anchors, hl_anch, hr_anch, nodes,
  sh_grid, cfg)` (`magls.rs:703`) on the 144-node grid
  `hoa::sphere_quadrature_order7()` (`hoa.rs:77`, 9x16 Gauss-Legendre x equiangular,
  exact for degree <= 14) with `magls::sh_grid` (`magls.rs:355`).
- The BEM early-IR path for a measured head: `FmmBemSolver` (`bem.rs:2381`,
  `new` at `2401`) with the reciprocal adjoint `solve_reciprocal_hrtfs(f_hz, c_m_s,
  sources, ear_elem, use_fmm)` (`bem.rs:3491`, CUDA peer at `3505`), which turns the
  scanned head mesh into HRTFs at every source direction; the decoder bridge is
  `magls_decoder_from_quadrature_hrtf` (`plus.rs:1671`), `bem_quadrature_hrtfs`
  (`plus.rs:1700`), `magls_decoder_from_bem_head` (`plus.rs:1763`), wired by
  `room_binaural_decoder` (`plus.rs:1741`). A SOFA path is the same shape with the
  HRTFs sampled from the file.
- Current end-to-end construction (pipeline.rs `9e30d78a`): `hoa_binaural_decoder
  (freqs, head_mesh, use_cuda)` (`pipeline.rs:953`) — no mesh builds the Snowman
  decoder via `MagLsDecoder::build` (`hoa.rs:473`); a mesh builds
  `FmmBemSolver::new_with_cuda` (`bem.rs:2408`) and calls
  `magls_decoder_from_bem_head` (`plus.rs:1763`), and a rejected mesh is an error,
  not a silent Snowman fallback (doc `pipeline.rs:945-952`). The call site feeds
  `HoaBinauralRenderer::new` with `HoaUpmixCfg` at `pipeline.rs:1129-1134`.
- SOFA data: `SimpleFreeFieldHrir` (`sofa.rs:168`) — `measurement(m)` (`192`),
  `response(m, r)` (`201`), `source_position: Vec<[f64;3]>`,
  `delay_samples: Vec<f64>`, `sampling_rate_hz`; readers `read_sofa_file`
  (`sofa.rs:2435`) and `read_sofa_bytes` (`2444`). The existing SOFA-to-subject
  adapter seam is `MeasuredSubject::from_sofa` (`hrtf_dataset.rs:1164`). No non-test
  SOFA-to-MagLS bridge exists today (the only non-test consumers are
  `localization.rs:404` and the `hrtf_dataset` builder); the new
  function samples the SOFA HRIR at the 144 node directions and feeds
  `magls::build_decoder`.
- ITD individualization has landed API-wise: `scale_hrir_itd(left, right,
  sample_rate_hz, ratio)` (`sofa.rs:357`) rescales one pair's ITD while preserving
  the minimum-phase pinna spectrum (the lagging ear gets `ratio * ITD` via a
  frequency-domain fractional delay, the leading ear is anchored at sample 0), and
  `customize_sofa_itd(sofa, r_eff_target_m, r_eff_source_m)` (`sofa.rs:431`)
  applies `ratio = r_eff_target / r_eff_source` to every direction of a
  two-receiver SOFA, refusing a nonzero `Data.Delay` and out-of-range ratios. The
  remaining gap is wiring: the only caller is
  `crates/abras-core/tests/itd_customize_contract.rs`; nothing in the decoder path
  calls it yet, and the SOFA-to-MagLS bridge itself is still the new function
  above.
- Diffuse-field equalisation: `MagLsConfig::production` (`magls.rs:254`) enables
  DFE with the 600 Hz anchor cap; `decoder_diffuse_power` (`magls.rs:418`),
  `hrtf_diffuse_power` (`438`), `dfe_gains_from_diffuse_levels` (`451`).

### 2.3 World-space NUPOLA bus

- Schedule: `LateHoaBusSchedule` (`plus.rs:5708`); `world_space(hop)`
  (`plus.rs:5719`) is 8 head parts of `hop` plus 7 tail parts of `8*hop`
  (doc `plus.rs:5705`). At `hop = 256`: 16,384 taps = 341.3 ms at 48 kHz (checked),
  head FFT 512 points (257 bins, `head_bins` at `plus.rs:5739`), tail FFT 4,096
  points (2,049 bins, `tail_bins` at `plus.rs:5744`).
- Filters: `LateHoaBusFilters` (`plus.rs:5812`), `new` (`5824`), and the room-fold
  ingest `from_ear_ch_hoa_part` (`plus.rs:5861`) which reorders
  `[ear][channel][hoa][part][bin]` into the canonical
  `[ear][hoa][part][channel][bin]`.
- Decoder sampling: `LateHoaBusDecoder` (`plus.rs:5920`), `from_magls` (`5950`)
  samples a `MagLsDecoder` onto the two level grids (head every 64th synthesis bin,
  tail every 8th on the 32,768-point grid; doc `plus.rs:5953-5962`).
- Engine: `LateHoaBus` (`plus.rs:6076`), `LateHoaBusEngine` (`plus.rs:6894`),
  `new(full, direct, filters, base_decoder, use_cuda)` (`6932`), `set_pose`
  (`7011`), `process_hop(inputs: &[Option<&[f64]>; SLOTS], out_l, out_r, frames)`
  (`7056`), `bus_gpu_active` (`7043`). The state machine fades the bus in on demand.
- Pose-dependent decoder grids (Stage 2): `room_decode_grids_for_pose(decoder,
  pose) -> RoomDecodeGrids` (`room.rs:4764`), requires the 32,768-point synthesis
  grid (`>= 16,385` bins, assert at `room.rs:4766-4771`); layout
  `(e * HOA_CH + i) * bins + k` (`room.rs:4700-4708`), head 257 / tail 2,049
  (`ROOM_HEAD_GRID_BINS` `room.rs:4692`, `ROOM_TAIL_GRID_BINS` `4694`). Sabotage
  scaffolding `ABRAS_SABOTAGE_ROTATION` at `room.rs:4783` forces the unrotated
  grids so the rotation assertions can be shown red.
- Weight count per pose: `2 * 64 * (257 + 2,049) = 295,168` complex weights
  (checked) — a one-time fold per pose change, not per hop.

### 2.4 Cost per hop, checked

Python-checked (the check printed these exact values):

| quantity | value |
|---|---|
| hop 512 at 48 kHz | 93.75 hops/s |
| SH rotation N=5, 286 MAC/frame | 146,432 MAC per 512-hop; 13.73M MAC/s (27.46 Mflop/s) |
| SH rotation N=6, 455 MAC/frame | 232,960 MAC per 512-hop; 21.84M MAC/s (43.68 Mflop/s) |
| SH rotation N=7, 680 MAC/frame | 348,160 MAC per 512-hop; 32.64M MAC/s (65.28 Mflop/s) |
| MagLS decode N=5, 1,025 bins x 36 ch x 2 ears | 73,800 complex MAC/hop; 6.92M complex MAC/s |
| MagLS decode N=6, 1,025 bins x 49 ch x 2 ears | 100,450 complex MAC/hop; 9.42M complex MAC/s |
| MagLS decode N=7, 1,025 bins x 64 ch x 2 ears | 131,200 complex MAC/hop; 12.30M complex MAC/s; 49.2 Mflop/s at 4 flop/complex MAC |
| pose fold, 1,025-bin grid | 131,200 complex weights per pose change |
| world-space grids fold | 295,168 complex weights per pose change |
| NUPOLA bus, hop 256, per input channel and ear | `8*257 + 7*2,049 = 16,399` complex MAC/hop |
| NUPOLA bus, 64 HOA x 2 ears x 1 source | 2,099,072 complex MAC/hop = 393.6M complex MAC/s |
| same, 12 bed channels | 4.72G complex MAC/s (GPU path; `bus_gpu_active`, `plus.rs:7043`) |
| early bus, 80 ms x 64 ch x f64 | 3,840 frames, 1,966,080 bytes per source |
| anechoic `HoaBinauralRenderer` latency | 10,750 samples at 48 kHz (`upmix.rs:2486`; measured 4/4 green in `hoa_binaural_contract`) |

Budget reading against the latency figures (checked): the anechoic
`HoaBinauralRenderer` budget is 10,750 samples = **223.96 ms** (OLA 1,536 + STN
9,214, `upmix.rs:2486`); a 512-sample hop is 10.667 ms and a 256-sample hop is
5.333 ms. The rotation is a sample-wise block-diagonal multiply with **zero
lookahead**, so it adds 0 samples of latency; it fits at every order (N=7:
1,360 flop/frame, 1.36 us at 1 GFLOP/s = 6.5% of the 20.833 us frame, 13.6 us at
100 MFLOP/s = 65.3%). The NUPOLA bus path's algorithmic latency is one base block
plus the shared pre-delay (NUPOLA comment `plus.rs:2683`); on the world-space
schedule the base block is the 256-sample hop = 5.333 ms. So the realtime risk is
the NUPOLA term (393.6M complex MAC/s per source, GPU), not the Wigner-D rotation.
The wall-clock per hop is **estimated, not measured** — Stage D1 is the measurement.
`HoaBinauralRenderer::set_pose` (`upmix.rs:2478`) re-folds the decoder per pose by
design, which is why the room bus must rotate the SH coefficients instead.

### 2.5 One hop in the target renderer

1. `TrackingReceiver::poll` (`tracking.rs:308`) -> `fresh_pose` (`214`).
2. `RotationPlan::from_pose` (`tracking.rs:240`), then `apply_hop` (`hoa.rs:269`) on
   the 256-frame early bus (and on the late bus hops).
3. NUPOLA convolution with the pose grids from `room_decode_grids_for_pose`
   (`room.rs:4764`), plus the 2-channel FDTD low bed.
4. Add the diffuse tail (Section 3).
5. Personal HpTF: the `hptf::measurement` module (`hptf.rs:697`) is the per-ear
   path — `SweepSpec` (`706`) generates the exponential sweep, `inverse_filter`
   (`773`) the Farina deconvolution kernel, `process_measurement` (`1085`)
   deconvolves, smooths and splits minimum/excess phase into `HptfMeasurement`
   (`1042`) with `MeasurementConfig` (`968`); the `autoeq` module (`hptf.rs:131`)
   parses/evaluates the AutoEq parametric EQ. The roadmap lists the end-to-end
   sweep utility as missing (roadmap `1528`): the in-crate DSP is present, but
   nothing outside `hptf.rs` calls `process_measurement`/`SweepSpec` today (rg over
   `crates`).

---

## 3. Diffuse tail

### 3.1 ScatteringFDN (realtime-capable)

- `ScatteringFdn` (`room.rs:1455`): 8 delay lines from the coprime base primes
  443..1249 scaled by rate (`room.rs:1515-1521`), 1-pole HF damping
  `p in [0, 0.85]` (`room.rs:1543-1547`), exact paraunitary 8x8 matrix
  (`paraunitary_matrix`, `room.rs:1471`). API: `new(sample_rate, rt60_dc_s,
  rt60_nyq_s)` (`room.rs:1509`), `tick([f64; 8]) -> [f64; 8]` (`room.rs:1550`),
  `synthesize_stereo_tail(len) -> (Vec<f64>, Vec<f64>)` (`room.rs:1582`, orthogonal
  L/R readout taps at `room.rs:1575-1580`).
- Current use in the synth: `rt60_nyq = 0.55 * rt60_dc` (`room.rs:5205-5206`),
  then `0.65 * FDN + 0.35 * velvet` with an exponential envelope
  (`room.rs:5214-5222`), velvet density 2,200 Hz (`room.rs:5214-5215`,
  `generate_velvet_noise` at `room.rs:1617`, ternary and deterministic).
- Realtime cost: `8x8` matrix plus damping is 80 MAC/sample = 3.84M MAC/s at
  48 kHz (checked) — two orders below the NUPOLA term.

### 3.2 GFDN / DiffFDN / SubbandGFDN (offline IR generators)

- `GfdnConfig` (`room/fdn/gfdn.rs:80`: delays, t60, sample_rate, power-of-two
  `n_ir`, phi, direct_path, seed); `Gfdn::new` (`gfdn.rs:119`); `ir` (`495`),
  `ir_cpu` (`500`), `transfer` (`465`), `spectral_losses` (`527`),
  `sparsity_losses` (`570`), `edc_db` (`714`). There is **no `tick`** on
  `Gfdn` — it is an offline transfer-function/IR model, so the tail it produces
  must be convolved (NUPOLA) or re-synthesized when parameters change.
- `DiffFdnConfig` (`room/fdn/diff.rs:80`), `paper` (`104`: gamma 0.9999,
  T60 1.439 s, K = 2^17), `paper_jasmp` (`138`); `DiffFdn::new` (`291`),
  `impulse_response` (`524`), `loss` (`535`), `train` (`791`).
- `SubbandConfig` (`room/fdn/subband.rs:257`), `paper()` (`280`: 32 kHz,
  63 Hz-8 kHz, N=12 lines, G=3 groups, 4,096-tap bank, `n_ir = 2^14`);
  `OctaveBank::new` (`90`) builds centres `1000 * 2^(i/num_fractions)` inside the
  range — replicated in python: 8 bands, 62.5/125/250/500/1k/2k/4k/8k Hz at
  32 kHz. `SubbandGfdn::new(cfg, t60)` (`321`), `ir_at(src, rec)` (`471`),
  `multiply_count` (`484`) = `gfdn_multiply_count` (`512`) =
  `2 B N^2 + 4 N B + B` = 2,696 multiplies/sample at 32 kHz = 86.3M MAC/s
  (checked) — offline.
- Calibration loop: per-band T60 targets `RoomAcousticTargets::rt60_bands_s`
  (`room.rs:216`) and `geometric_bands_from_hz` (`room.rs:244`); measurement via
  `analyze_ir` (`room/decay.rs:222`), `analyze_band_ir` (`268`),
  `decay_time_between_levels` (`292`), `LundebyConfig::BROADBAND` (`97`) /
  `for_band_center` (`111`).

### 3.3 DTF from the personal SOFA

- The diffuse-field transfer function is the solid-angle mean of `|H_ear(f)|^2`
  over the SOFA grid. The decoder-side checks already exist:
  `hrtf_diffuse_power(h_q, nodes)` (`magls.rs:438`),
  `decoder_diffuse_power(dec, n_ch, nodes, sh_grid)` (`magls.rs:418`), and
  `dfe_gains_from_diffuse_levels(levels, max_gain_db)` (`magls.rs:451`) producing
  bounded per-component gains; `MagLsConfig::production` (`magls.rs:254`) enables
  DFE. What does not exist is the SOFA-to-DTF front end (roadmap `1528`, "personal
  SOFA DTF"); the externalization module only synthesizes a snowman **template**
  DTF (`externalization_template_ir`, `externalization.rs:645`).
- Application point: apply the DTF magnitude to the tail spectrum **before** the
  MagLS decode, so the diffuse timbre matches the listener's own diffuse-field
  power and the decoder sees a colouration-neutral tail.

### 3.4 IACC = sinc(2 pi f r_eff / c)

- Relation: for a diffuse field sampled at two points separated by an effective
  head radius `r_eff`, the interaural coherence magnitude follows
  `|sinc(2 pi f r_eff / c)|`. With `r_eff = DEFAULT_HEAD_RADIUS_M = 0.0875 m`
  (`scattering.rs:32`) and `c = 343 m/s`, the first zero is at
  `c / (2 r_eff) = 1,960 Hz`; checked values: 250 Hz 0.9735, 500 Hz 0.8963,
  1 kHz 0.6236, 2 kHz -0.0200, 4 kHz 0.0199. The sign flips above 1,960 Hz, so the
  implementation target is the absolute value.
- Field target: `RoomAcousticTargets::one_minus_iacc` (`room.rs:236`); measurement
  routine `ext_ic` (`externalization.rs:621`, max normalized correlation over
  +/-1 ms) and the report field `ExternalizationReport::iacc`
  (`externalization.rs:133`).
- Implementation: per octave band, mix the FDN's near-uncorrelated L/R (orthogonal
  readout taps, `room.rs:1575-1580`) with a correlated copy until the measured
  coherence hits `|sinc|` for that band; `r_eff` comes from the personalization
  stage (head circumference -> radius), not the default constant.

---

## 4. Test plan

Format: each stage is a new `*_contract.rs` (or a module test where the API is
private), each non-trivial invariant carries an env-gated sabotage switch, and each
sabotage must be shown to turn its assertion red before the green run counts
(project rule). Fixture-gated tests must fail when the fixture is missing, never
skip.

### Stage A — early-bus assembly (`tests/rt_room_early_bus_contract.rs`)

| test | assertion | sabotage | red line |
|---|---|---|---|
| `early_bus_high_band_is_hpf_shaped` (A1) | with FDTD present, bus energy above `1.5 * f_xover` is < -40 dB relative to below `f_xover` | `ABRAS_SABOTAGE_EARLY_XOVER` (bypass the LP) | the -40 dB bound fails |
| `ism_hoa_encode_matches_per_tap_decode` (A2) | HOA-encoded tap sum decoded == per-tap `decode_direction` sum, max abs <= 1e-12 at zero pose | `ABRAS_SABOTAGE_ISM_ENCODE` (drop the SH vector, order 0 only) | max abs jumps to O(1) |
| `order_truncation_is_bit_identical` (A3) | N=5 (36 ch) encode == 64-ch encode with >35 zeroed, bit-identical after decode | `ABRAS_SABOTAGE_ORDER_TRUNC` (keep all 64) | nonzero difference |
| `early_bus_window_is_80ms` (A4) | bus length == 3,840; every frame >= 3,840 is exactly 0.0 | `ABRAS_SABOTAGE_BUS_LEN` (extend to 4,000) | trailing energy appears |

### Stage B — rotation (module test in `hoa.rs` + contract in `room.rs` tests)

| test | assertion | sabotage | red line |
|---|---|---|---|
| `decode_grids_zero_pose_is_bit_identical` (B1) | `room_decode_grids_for_pose` at `Pose::ZERO` bit-identical to the unrotated grids; 30 deg yaw differs by the measured separation | existing `ABRAS_SABOTAGE_ROTATION` (`room.rs:4783`) forces unrotated | the 30 deg assertion fails |
| `rotation_conserves_order_block_energy` (B2) | per order-block energy conserved: `sum \|R x\|^2 == sum \|x\|^2` <= 1e-12 | `ABRAS_SABOTAGE_ROT_NORM` (scale block n=3 by 1.01) | energy error 2e-2 |
| `apply_hop_matches_per_frame_apply` (B3) | `apply_hop` over 256 frames == 256 `apply` calls, bit-identical | `ABRAS_SABOTAGE_ROT_HOP` (rotate frame 0 only) | frames 1..255 differ |
| `compose_matches_sequential_apply` (B4) | `a.compose(b)` == apply b then a, <= 1e-12 | `ABRAS_SABOTAGE_ROT_ORDER` (swap operands) | difference O(1) at 30/45 deg |

### Stage C — diffuse tail (`tests/rt_room_tail_contract.rs`)

| test | assertion | sabotage | red line |
|---|---|---|---|
| `tail_t60_within_ten_percent` (C1) | per band, `analyze_band_ir` (`decay.rs:268`) within +/-10% of the target | `ABRAS_SABOTAGE_TAIL_T60` (set `rt60_nyq = rt60_dc` on one band) | that band leaves tolerance |
| `tail_dtf_matches_sofa_diffuse_power` (C2) | band-mean tail level after decode within +/-1 dB of the SOFA diffuse-field power | `ABRAS_SABOTAGE_NO_DTF` (skip the DFE gains) | tilt exceeds 1 dB |
| `tail_iacc_follows_sinc` (C3) | measured per-band coherence within +/-0.15 of `\|sinc(2 pi f r_eff/c)\|` at 0.5/1/2/4 kHz | `ABRAS_SABOTAGE_IACC` (one velvet sequence for both ears) | HF coherence ~1.0 |
| `velvet_density_and_ternary` (C4) | ternary, deterministic, density 2,200 Hz +/-1 impulse | existing `room.rs:5430` test covers ternary/determinism; add the density count | count off by >1 |

### Stage D — realtime budget and parity

| test | assertion | sabotage | red line |
|---|---|---|---|
| `realtime_hop_fits_five_ms` (D1) | rotate + decode + NUPOLA convolution <= 5 ms per 256-hop on the freeze machine, median of 1,000 hops | `ABRAS_SABOTAGE_BUDGET` (force a decoder refold every hop) | median > 5 ms |
| `cpu_gpu_bus_parity` (D2) | CPU/GPU bus output bit-identical or within the documented tolerance | reuse `tests/late_bus_contract.rs` (6 tests green at `plus.rs 90f4fa9c`) | parity test fails |
| `zero_pose_refactor_is_bit_identical` (D3) | pre/post-refactor ZERO-pose render bit-identical (`to_bits`) via `LateFieldPlan::accumulate_zero` (`room.rs:4640`) | `ABRAS_SABOTAGE_STAGE0` (decode per tap instead of the plan) | any bit mismatch |

The early bus has no public API yet, so Stage A's contract is written against the
new producer function; until that lands, A1-A4 are specified here and unimplemented.

---

## 5. Open items recorded for the lead

1. **Early-bus producer** (Section 1.5) does not exist; the nearest existing
   signatures are the `synthesize_hybrid_room_reflections*` family
   (`room.rs:4502/4543/4861/4912/4965`, impl `5011`). The per-hop rotation of that
   bus is also unwired: `HeadTrackedRoomDecoder::rotate_hop` (`plus.rs:4183`) is
   consumed only by the late-field decode (`decode_zone`, `plus.rs:4192`), not by a
   bus pipeline.
2. **SOFA-to-MagLS bridge** does not exist in non-test code; the shape is
   `magls_decoder_from_quadrature_hrtf` (`plus.rs:1671`) with SOFA-sampled HRTFs.
3. **`customize_sofa_itd` has landed** (`sofa.rs:431`, with `scale_hrir_itd` at
   `357` and the contract `tests/itd_customize_contract.rs`); what remains is
   wiring it into the SOFA-to-MagLS bridge and the **personal DTF** front end
   (roadmap `1528`), which is still a new function.
4. **FDTD ceiling:** the 900 Hz HiFi-HARP crossover needs `dx = 0.0635 m`, below the
   `0.07` clamp (`room.rs:1817`); the effective maximum is 680 Hz (the `f_xover`
   clamp; the raw `c/(6dx)` at the 0.07 floor would be 816.7 Hz). Either accept
   ~680 Hz or relax the clamp (stability is fine; the voxel count grows).
5. **N=5..7 is runtime truncation**, not a compile-time order: `HOA_ORDER`/
   `HOA_CH` are constants (`hoa.rs:27-28`) and `eval_sh_order7` always returns 64.
   A true lower-order decoder must go through `MagLsConfig::channels()`
   (`magls.rs:292`) consistently or the MAC saving is not realized.
6. **GFDN is offline-only** (no `tick`); a realtime parameter-varying tail needs
   `ScatteringFdn::tick` (`room.rs:1550`) or pre-rendered IR convolution.
7. The per-hop wall-clock figures in Section 2.4 are estimates from MAC counts;
   D1 is the first measurement.
8. **Anthropometry + HUTUBS matcher:** `crates/abras-core/src/anthropometry.rs`
   does not exist (`ls` fails). The matcher substrate is in `hrtf_dataset.rs`:
   `HrtfDatasetBuilder` (`589`), `build_from_measured` (`806`), `SubjectMatch`
   (`262`), `nearest_subject` (`1041`), `reconstruct_features` (`928`), and the
   SOFA adapter `MeasuredSubject::from_sofa` (`1164`).
9. **HpTF sweep utility:** the DSP pieces exist (`hptf.rs:697` measurement module:
   `SweepSpec` `706`, `exponential_sweep` `757`, `inverse_filter` `773`,
   `MeasurementConfig` `968`, `HptfMeasurement` `1042`, `process_measurement`
   `1085`), but nothing outside `hptf.rs` calls them, and no calibration-constant
   or profile-export driver exists in the tree audited here.

---

## References (recorded research notes, roadmap `1528`)

- **Masked MagLS**, arXiv:2501.18224 — candidate `magls.rs` upgrade above the MagLS
  cutoff; testable with the existing `localization.rs` audit. Not implemented here.
- **HiFi-HARP**, arXiv:2510.21257 — FDTD <= 900 Hz + ray tracing above, 7th-order
  AmbiX ACN; source of the 900 Hz crossover comparison in Section 1.1.
- **ITD individualization**, doi:10.1186/s13636-022-00241-y — implemented as
  `scale_hrir_itd` / `customize_sofa_itd` (`sofa.rs:357` / `431`, Section 2.2).
- **SHroom**, arXiv:2603.27342 — Wigner-D rotation < 1 ms/frame at N=3 and MagLS
  N=5 LSD figures; order-of-magnitude reference only. The per-order costs in
  Section 2.4 are this tree's arithmetic, not that paper's measurement.
