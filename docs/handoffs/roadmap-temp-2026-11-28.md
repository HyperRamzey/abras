# Roadmap — abras (open work only)

> **SUPERSEDED (2026-12-04).** Open work moved to
> `docs/handoffs/roadmap-abras-2026-12-04.md`; this file is history only.

State as of 2026-12-01: `main` at `cbc951c`, version `0.5.0-beta.1`; tag `v0.5.0-beta.1`
still points at `d5ef43c` (pre-release-subset).
Full history, lane reports, measurements and corrections through this date are preserved in
`docs/handoffs/archive-roadmap-through-2026-12-01.md` (4,538 lines). This file lists only work
that is not closed.

## Release — v0.5.0-beta.1 (highest priority)

- Tag `v0.5.0-beta.1` (d5ef43c) is not yet published. Release runs 46552475442 and 46555818680
  failed in `scripts/release.sh`; 46555818680 died at the FMA guard (`abras ins=798199 fma=2`).
- Diagnosis (lead): both FMA instructions live in compiler-builtins' libm `fma` shim
  (`fma_with_fma`), reached only from the `fma` symbol's own dispatch; no call targets it; the
  only source `mul_add` is the deliberate `abras-verify/src/bin/fma_probe.rs` control. Guard fix
  (uncommitted, `scripts/release.sh`): symbol-aware attribution, compiler-builtins exempt, PE
  scanned on unstripped copies; still fails on any other FMA. Verified locally: fma=0 exempt=2,
  `bash -n` OK. Needs: lane freeze of the file, commit, tag move, rerun, artifact check.
- CI run 46555815082: linux job got past the ffmpeg fix (all bridge-render tests), then failed
  `decoded_oamd_events_pan_onto_the_virtual_arrays` (loader.rs:547) because `temp_dir()` gave
  both loader tests one pid+stem directory. Fixed uncommitted in
  `crates/abras-bridge/tests/loader.rs` (per-request atomic counter + race test + `#![cfg(unix)]`);
  verified 9/0 green, sabotage red. Windows job failures at loader.rs:58/:196 were the mock
  `.so` filename asserts, removed on Windows by the same `#![cfg(unix)]`; covered.
- Guard verified independently by lead on built binaries: `target-rel2/release/abras`
  ins=798621 fma=0 exempt=2; Windows PE `abras.exe` ins=301470 fma=0, `abras-gui.exe`
  ins=1027916 fma=0; platform-release's `fma_probe` control still fails the guard.
- Additional unix-gating in `crates/abras-cli/tests/bridge_render.rs` (`#![cfg(unix)]`),
  measured by its lane: 9/0 loader, sabotage red, clippy both targets 0.
- **New CI-gating blockers at HEAD (found by platform-release, assigned 2026-12-01):**
  (a) `crates/abras-core/tests/sofa_magls_contract.rs:52-68` hard-fails without the external
  HUTUBS pp1 SOFA — reds `cargo test --workspace` in CI; (b) windows-gnu-only
  `magls.rs:1931` golden hash 7099531874942166880 vs 2031160140551732633; (c)
  windows-gnu-only `tracking.rs:1716` round-trip 1.71e-6 deg vs 1e-9. Fix criteria in the
  lane assignment (per-target golden only with a measured libm cause; well-conditioned
  angle_to preferred; external fixture via named opt-out/ignore, never a silent skip).
  The beta cannot be tagged until workspace tests are green without external fixtures on
  both hosts. platform-release reports all three fixed and verified (2026-12-01): per-target
  MagLS golden — unix raw hash unchanged, windows 2^-20-quantised hash `0xc188_ff3b_46e5_fd41`
  on a measured musl-libm basis (wine ucrtbase calls musl math; glibc/musl agree at 2^-20,
  diverge at 2^-36), sabotage red both hosts; `angle_to` rewritten as
  `2*atan2(|vector|,|w|)` of `conj*other` (linux+wine 30/0, `w+=1e-6` sabotage red);
  `sofa_magls_contract` carries `#[ignore = "requires HUTUBS pp1 measured SOFA"]`, missing
  fixture under `--ignored` still fails at :67, real fixture 1/0 in 2.38 s. Status 07:00:
  all three fixed and verified (platform-release lane bullet); the earlier per-target-golden
  and tracking items are closed.
- **Release gate (spec-audit, 17:35):** README status lines still claim workspace
  "1,522/0/38" and verifier "160/0/0"; measured now are 959/2/17 (C4 plain, plus.rs:10504
  remains; the upmix suffix is closed but the full run was not re-executed) and 160/1/0
  (cochlea group, checks.rs 0.60 vs the shared 0.68 — GAP 1). Do not re-stamp README until
  the one-tree rerun. The `fmt`/C1–C7 blockers listed below are closed: workspace fmt green
  (`:741-745`), release.sh/ci.yml committed in `0ff1c37`.
- Freeze blockers, re-measured 07:47: cleared on the gui-playback/engine-sep/platform
  files — windows-gnu workspace clippy (exclude pipewire) rc 0 at 07:32
  (`gui-playback-win-clippy.log`, post-tightening playback.rs), Linux `--features cuda`
  workspace clippy rc 0 (`gui-playback-freeze-cuda.log`), `room.rs`/contract/probe and
  `main.rs` fmt rc 0 on direct `rustfmt --check` (gate-sweep inventory 07:26). Only
  `cargo fmt --all --check` site left: `crates/abras-cli/src/scan_main.rs:3589`, assigned
  to dsp-pipeline. The workspace gate must be re-run once the in-flight lanes (plus-audit,
  dsp-pipeline, room-bass, bem-fmm, audit-bugfix) land their edits.
- main.rs two-writer collision (transient): engine-sep's describe import/call landed while
  gui-playback was integrating playback into the same file, producing an E0425/E0599 storm
  and a rewrite every ~20 s. Resolved 06:56: gui-playback is sole writer; engine-sep closed
  and frozen out. Snapshot main.rs 364,622 B sha `c427556c…` mtime 06:56:01 —
  `cargo check -p abras-gui` exit 0. The freeze gate still needs the final integration tree
  plus the `--features cuda` workspace clippy exits.
- Release subset committed in `0ff1c37` (`scripts/release.sh`, loader.rs, bridge_render.rs,
  ci.yml, README, roadmap/archive/facts). Remaining before re-tag: GAP 1 fix
  (checks.rs 0.60→shared 0.68), full one-tree gate, tag move, `release.sh` rerun, artifact
  sha256 check. Other lanes' WIP (gui-playback, engine-sep, dsp-pipeline, cuda, pipewire)
  stays out of the release commit.
- After publishing: refresh README status/measurements; verify `sha256sum -c` on the release.
- **Release-subset review (room-bass, read-only, 10:34; log
  `target/agent-logs/room-bass/release-subset-review.log`):** C1 release.sh:64 clippy
  without `--features cuda` (ci.yml:41 has it); C2 release.sh:75/:79/:147 build/test without
  CUDA and without `ABRAS_REQUIRE_CUDA_TESTS`/the 160-check suite (CPU-only artifacts by
  design, needs stated guards); C3 release ships only abras+abras-gui — abras-scan now added by
  D11, abras-pipewire decision recorded; C4 release.sh runs no test suite (ci.yml:43/:76
  does); C5 ci.yml:150-159 win-gnu FMA guard lacks the compiler_builtins attribution the
  Linux guard has (fma=0 today, latent); C6 ci.yml:63-71 installs choco flac with no
  consumer; C7 release.sh:40-41 requires jq/python3/objdump but declares none. Verified in
  the same review: loader suite 9/0 EXIT 0, bridge-render 7/0 EXIT 0, release FMA guard
  fma=0 exempt=2 on both Linux binaries (compiler_builtins::…::fma_with_fma), Windows exes
  fma=0; ABI mirror 0.6.0, DEFAULT_BRIDGE_DIR /usr/lib/orender, masks 0x2D63F/0x3F6FF,
  staging prefix `.abras-`, cancellation exit 130 all present. C1/C2/C4/C7 → `pipewire-hooks`
  (D11 addendum); C5/C6 queued to the same lane after D11; C3 abras-pipewire unshipped.
- **D11 packaging done (10:56):** `abras-scan` now ships on Linux (staging/AppImage/tarball)
  and Windows (zip + README-WINDOWS), guarded with the per-call `jxl_` scope; counts and the
  four discriminators in the 10:12 wave block, release.sh `cc5da787…` → `f10c416f…`.

## Lanes in flight (2026-12-01)

- **PC reboot 08:12; all lanes re-dispatched 08:16.** Only written WIP survived:
  plus.rs +665/-72 (compiles — `cargo check -q -p abras-core` rc 0 at 08:15,
  `target/agent-logs/reboot-check-core.log`; resumed `plus-audit` audits and finishes it),
  room.rs +225 (evidence through 07:52 intact), pipeline.rs/scan.rs finals (lanes closed).
  scan_main.rs equals HEAD (no surviving diff) → `scan-cli` restarts audit #3 items 11-13
  from source. bem.rs untouched (mtime 11-30 21:09) → `bem-fmm` restarts. `scan-realdata`
  had copied 13 of the 15 captures to `~/.cache/abras-captures/2026-11-29-ears/` (left/right/
  thumbs dirs empty, the two PNGs not copied) → resumes there. `gate-sweep` ledger through
  pairs intact; extended Kulisch/prominence legs resumed, plus.rs legs deferred until the
  lane's mtime is stable. `room-bass` re-runs final gates and reports (closed 08:35).
- `pipewire-hooks` — lead review of the gui-playback shared files found two sabotage hooks
  in `crates/abras-pipewire/src/run.rs` using the pre-audit `var_os(...).is_some()` pattern:
  `ABRAS_SABOTAGE_PIPEWIRE_BYPASS_ENGINE_ONLY` ~:355 and
  `ABRAS_SABOTAGE_PIPEWIRE_PCM_PLAYBACK` ~:365 (the latter on the playback callback path).
  Assigned 08:40 to convert to the cached explicit-`1`/`true` pattern, with unset/0(green)/
  1(red) discrimination per flag. **Both converted and verified (08:48).**
  `bypass_engine_only_sabotage` :363 and `pcm_playback_sabotage` :387 now use a cached
  `OnceLock` + `matches!(value, Some("1") | Some("true"))`, `#[cfg(test)]`-gated with
  `#[cfg(not(test))] false` twins. Matrix (`discrim-*` logs): unset ok / 0 ok / 1 FAILED
  (exit 101) for both. `cargo test -p abras-pipewire`: lib 105 passed/0 failed/1 ignored,
  binaries 7/0, 19/0, 7/0, 0/0, TEST_EXIT=0; clippy EXIT 0; fmt clean. Lead grep then
  found nine more `var_os(...).is_some()` sabotage reads in the crate: run.rs:2211
  TRACKED_ZERO_BUS, run.rs:3040 POSE_SUBMIT_FAIL, main.rs:213 BUNDLE_LAYOUT, main.rs:220
  PLY_REFUSE, ipc.rs:971/:976/:981/:988 tracking telemetry/ready/tcp-refuse/endpoint-raw,
  ipc.rs:1379 PCM_FEED — assigned 09:00 to the same lane for the same conversion plus the
  `=0` negative matrix. The lane's own crate-wide list is larger: config.rs :48/:49/:50/
  :53/:70/:71/:72/:85/:93/:109/:110/:111/:112; ipc.rs :971/:976/:981/:988/:1379; main.rs
  :213/:220; run.rs test module :2211 and :3040 (the latter an uncached per-call read).
  Re-scoped 09:01 to convert ALL boolean sabotage hooks in the crate, with per-hook
  consumer analysis (unit test → cfg(test); subprocess/integration test → always-compiled
  OnceLock) and the unset/0/1 matrix. Value-based reads (config.rs:46 ROOM_JSON,
  ipc.rs:964-965 WIRE_KEY) are not boolean sabotage and stay, with semantics stated.
- `spec-audit` — dispatched 08:59 per the standing goal: read-only conformance audit of the
  roadmap's fixed/verified claims (cited code present, tests runnable), README measurement
  claims, docs/ABRAS_* spec-vs-code drift, dead/placeholder code and silent skips, plus a
  light CUDA/CPU pairing check. Excludes in-flight plus.rs/bem.rs. Report at
  `target/agent-logs/spec-audit/report.md` with a PASS/FAIL/UNCERTAIN/DEFERRED table.
  **Status 09:36:** the harness blocked the report-file write (findings must come back
  as text), so the ledger is delivered inline and recorded here. Items 1-10 so far:
  PASS for Kulisch subnormals (blackwell::tests 15/0/1), HPTP prominence (31/0, sabotage
  30/1 rc 101), the three hook owners, `--top-k`/`--sofa-out-dir` (scan bin 34/0),
  ear-graft predicate, AprilTag comments, room-bass closure (contract 2/2, ZERO_PREV
  0/2 rc 101), privacy-masked e2e (1/0), pipeline/batch/dsp (46/0+1i, 28/0, 4/0), and
  release.sh syntax/guard. New defects D1-D9 (more presence-sensitive hooks outside the
  three owners; stale spec doc; roadmap bitexact count 51 vs 52) — full list requested
  and to be folded into the bughunt queue. Caveat: its core runs compiled plus.rs at
  08:46/09:16 bytes, so the freeze gate must be re-run after the lanes land.
- `bem-fmm` — spec gap confirmed: `docs/ABRAS_SCAN_FMM_BEM_NTT.md:39-42` specifies an octree
  FMM with multipole-to-local Green's-function expansions, but `bem.rs:2481-2493/:2873-2898`
  has only a p=1 dipole Barnes–Hut far field (`k*a_leaf <= 0.30`), ACA is the production
  operator, and the README's "third-order FMM" claim had no implementation behind it.
  Lane started 06:40 to implement the real spherical-harmonic Helmholtz FMM (degree ≥ 3
  default, upward/M2L/downward passes, near-field exact), keep p=1 as the parity operator,
  wire a third policy choice, and certify vs dense (degree sweep) and vs ACA before any
  README claim returns.
- `room-bass` — **root-caused, fixed and closed (final report 08:35); room.rs 181+/36-.**
  Reproduced at the BRIR layer (no .mka render needed): old production BRIRs (pp52, masked
  MagLS, ControlRoom/Production) carry a 0.30-0.36 s low-frequency burst at −38.0 dB (FL) /
  −36.3 dB (BL) re peak — a 3.1 Hz comb across 40-400 Hz, the measured form of "bass jumps
  in discontinuous steps". Raw FDTD receiver series show a DC plateau at 15.6-22.6 % of
  peak (identical 1.057e-3 across all four FL/BL × L/R series). Cause (a): the leapfrog
  solver was released from zero `p_prev`, a velocity kick whose uniform mode parks at that
  plateau and never decays; the stitch's rectangular window turned it into the end-of-BRIR
  burst. Cause (b): the stitch read from t_dir+8 ms but wrote at pre_delay+i (modal layer
  8 ms early) and the ISM high-pass was 12 dB/oct against the FDTD's 24 dB/oct, cancelling
  at 160-670 Hz; now complementary 4th-order. Ruled out by measurement: late-plan/OLA seam
  (late field bit-identical, −119 dB by 0.2 s), rear-channel branch (defect is
  receiver-independent), modal physics. Fix: `inject_impulse_from_rest` sets
  `p_prev = p_curr` (zero-velocity companion state); `ABRAS_SABOTAGE_FDTD_ZERO_PREV=1`
  restores the old release. Contract test `crates/abras-core/tests/room_bass_contract.rs`
  (fixture-free): GREEN 2/2 in 41.5 s; old→new discriminators: tail mean/peak 15.6-22.6 %
  → ≤0.011 %, 0.30-0.36 s RMS −38.0…−36.3 dB → ≤−92.9 dB. Verified: sabotage red (exit 101;
  contract :109 `fdtd_impulse_starts_from_rest_no_secular_dc` and :179
  `room_layer_stitch_ends_without_low_frequency_burst` both FAILED, 0/2 in 42.59 s), green
  2/2 in 41.54 s; pp52 probe dumps green with `ABRAS_ROOM_BASS_SOFA=…pp52_HRIRs_measured.sofa`
  (148.98 s / 82.90 s); rustfmt clean on the three files. Annihilate braam (TrueHD 7.1,
  48 kHz, first 20 s extracted to `braam-20s.f32`; onset 9 ms, 1 ms-RMS peak 1.44 s):
  fixed-tree copy energy in 0.30-0.36 s is −117.5 dB (FL-L), −105.1 (FL-R), −121.6 (BL-L),
  −108.6 (BL-R) re direct peak — no discrete copy above −105 dB. Pre-fix regenerated bank
  under `ABRAS_SABOTAGE_FDTD_OLD_STITCH=1`: the old-vs-fixed delay/level and ±8 ms
  cross-correlation comparison was not delivered before the reboot; it is superseded by the
  closed contract legs below (the stitch test is the sharp one).
  **Lane closed 08:35.** All six sabotage reads in room.rs route through the shared
  predicate `sabotage_flag_enabled` (:5748, explicit `1`/`true` only); the three contract
  hooks are always-compiled `OnceLock` (the integration test links without `cfg(test)`):
  ZERO_PREV :5760 (call :1994), OLD_STITCH :5776 (call :5259; effects :5277/:5566/:5602/
  :5628), CACHE_RETAIN :6299 (converted this turn from a `#[cfg(test)]`-gated OnceLock;
  calls :6338/:6345). No raw `var_os(...).is_some()` sabotage gate remains; the two
  remaining `var_os` uses are PROBE_ENV (:10362/:10517).
  Fresh gates (`target/agent-logs/room-bass/`): RT60 1/0 EXIT 0; RLC 8/0 EXIT 0; contract
  green 2/2 42.05 s EXIT 0; ZERO_PREV red 0/2 EXIT 101 (tail mean 1.057e-3 = 22.56 % of
  peak, contract :109; burst −63.6 dB, :180); OLD_STITCH red 1 passed/1 failed EXIT 101
  (stitch −77.0 dB vs −80 limit — 3 dB margin; the no-DC test passes by design);
  clippy EXIT 0; rustfmt EXIT 0; cache leg 1/0 EXIT 0 and red 35,790,848 retained bytes vs
  0 EXIT 101 (room.rs:9327). Measurement identity corrected: the green RT60 is T20
  absorptive 1.005738 s with peak-to-tail drop rigid 5.64 dB vs absorptive 38.69 dB — the
  previously quoted 0.773282 s / 6.76 dB / 41.95 dB is the ZERO_PREV sabotage measurement.
  The RT60 test is not a ZERO_PREV discriminator by construction: windowed levels subtract
  the cross-receiver mean (:10142-10146) and the bound is 1.5x (:10236-10240); the contract
  is the red leg. Gap: OLD_STITCH's 3 dB margin — re-check if the fixture grid or fade
  length changes.
  **Open cross-lane interaction (09:35) — room fix vs plus height routing.**
  `plus::tests::room_top_speakers_get_reflections_and_leave_the_bed_bit_identical`
  (pre-existing at HEAD, test body unchanged) is RED on the current tree:
  `left height 12 has no room reflections after 60 ms: late/direct = 1.687e-6`
  (plus.rs:11132, −115 dB vs the −40 dB gate). Attribution: the same test in a detached
  HEAD worktree (e19094c, separate target dir) is GREEN — 1 passed in 118.79 s, exit 0
  (`target/agent-logs/lead-headcheck.log`, worktree `~/.cache/abras-headcheck`). On the
  current tree, ABRAS_SABOTAGE_FDTD_ZERO_PREV=1 alone gives 1.506e-5, OLD_STITCH=1 alone
  8.775e-7, both together PASS (plus-audit logs room-top-*.log) — so the room synth fix
  (24 dB/oct seam, +8 ms modal offset, 100 ms release) is implicated; the old pass rode
  the DC/stitch artifact. Open probes: bed-vs-height late/direct in the same bank
  (plus-audit) and whether room_bass_contract's RT60 path uses this same room layer
  (room-bass). Do not rationalize the old artifact as the pass; the fixed room must leave
  a real late field at height slots, or heights are not routed and the test's absolute
  −40 dB gate must be replaced by a height-vs-bed routing comparison.
  **Resolved 10:42.** room-bass measured the raw pre-stitch field on the test's actual
  Preview grid: bed FL late/early 0.280, height TFL 0.210, tail RMS −18.5/−19.4 dB re peak
  (Production 0.207/0.130); the stitched 1.687e-6 is the seam mix levels by construction
  (layer 3 normalizes by the series peak, ×0.12, +8 ms, 100 ms release; kernel gain 0.175
  for TFL; 0.165 s modal window over the 0.341 s metric). No room.rs change. The test's
  absolute gate is the artifact left by the pre-fix DC/stitch burst; plus-audit replaces it
  in plus.rs with the height-vs-bed routing comparison plus a no-FDTD baseline leg,
  sabotage-proven.
- `cuda-wave15` — **lane done, awaits lead commit.** `ThreadGpuState` gives every OS thread its
  own non-blocking stream plus stream-ordered caches (Stockham/NTT/fused twiddles, NTT workspace,
  `CudaFunction` handles); the single global stream and four global `Mutex<HashMap>` caches are
  gone; no `.cu` or numeric changes (494+/206- in lib.rs + `examples/cuda_scaling.rs`).
  A/B vs pristine-HEAD worktree (cuda-scaling-ab.log, 2 runs): streaming UPOLA 1w→4w
  19,913→19,636 (x0.99, HEAD) vs 19,709→48,537 (x2.46, fixed), second run x2.82;
  fused NTT x0.78 (HEAD) vs x1.90. Core suite with `ABRAS_REQUIRE_CUDA_TESTS=1`:
  953 passed / 2 failed / 19 ignored; both failures are child-process probes hitting
  `CUDA_ERROR_OUT_OF_MEMORY`/None while the game process held 10.6 of 12 GB VRAM, pass on
  isolated rerun, and reproduce on the unmodified HEAD binary — environmental, not a
  regression. Crate suite 15/0/2 twice (final 25.02 s; idle rerun 21.49 s). OOM classified
  external with no code fix: the failing alloc is ≤64 KiB (legacy workspace, n≤8192),
  per-thread state is 588 KiB/test = 0.075 % of the 12,227 MiB card, idle-GPU footprint
  overlaps between modified and pristine HEAD (+374/+543 vs +459/+415 MiB), the exact panic
  reproduces under a cupy hold at 372 MiB free, and at ~330 MiB free the outcome flips by
  run, not by tree (modified 15/0/2 at 329 MiB; HEAD 13/2/2 at 328 MiB, failing in
  `htod ntt data`/`htod nupola x_re`). Clippy `-p abras-cuda --all-targets -D warnings`
  exit 0 (forced example check too, stale LSP note disproved), fmt exit 0, doc-tests 0/0.
  Release run needs the GPU free (recorded environment prerequisite).
  **Wave-15 task 2 done (07:52).** `CudaUpolaState::process_aligned_hops_batched(rows, hops,
  mask, batch, start_head)` — one H2D, one captured-graph replay and one D2H per batch
  (batch 1..=128), graphs keyed by `(batch, absolute ring phase, mask)`; a correctness bug
  found in wiring (phases keyed call-relative, wrong when `fdl_head ≠ 0`) fixed, with a
  two-call parity case and `ABRAS_SABOTAGE_UPOLA_BATCH_HEAD`. Measured (RTX 5070, n=4096):
  per-hop 17,983.7 hops/s 1w → 22,085.7 at batch 16 (1.23x), best 22,983.7 at 64; 4w
  35,991.6 → 71,294.1 (1.98x). Knee at 16; 16-64 flat within 5%; 128 regresses 7%. Batch
  latency 1.37 s at 16 / 5.46 s at 64 → offline/batch rendering only, not the live hop.
  Small hops: host beats GPU only below n≈256, while the engine's hop is 4096 → no CPU
  routing change. Gates: crate suite 16/0/2 in 24.40 s (`...task2-final2.log`), both
  sabotage legs red, clippy all-targets exit 0 (planted-lint coverage), fmt exit 0. Core
  integration change list (buffer 32-64 hops, pass `self.fdl_head`, advance it by hops) is
  documented in the lane report; no abras-core edits.
- `gui-playback` — **lane done, awaits lead review of shared files.** Second Unix stream socket
  `abras-pipewire.pcm.sock` beside the control socket: newline-JSON handshake
  (`pcm_open` v1), then 28-byte LE binary frames (v1 PCM header, kind audio/flush, max 64 KiB
  payload, interleaved f32le). Both crates pin the identical header sequence in tests.
  New `crates/abras-gui/src/playback.rs` (Symphonia FLAC `FlacSource`, non-blocking
  `PcmSocket`, bounded sender, Idle/Playing/Paused/Stopped/Ended/Failed machine,
  `toggle_ab`/`set_match_gain_db`) + `tests/playback.rs` `#[path]` harness + two sha-pinned
  FLAC fixtures with byte-reproducing regeneration. `abras-pipewire/src/ipc.rs` (PCM
  protocol, `PcmFeed` 8192 frames ≈ 170.7 ms, `PcmServer`, 5 tests) and `run.rs`
  (`Bridge::with_pcm`, capture-path precedence, `process_planes`, `render_pcm_block` on the
  sink clock — beyond the named files but required). `gui/Cargo.toml`: symphonia 0.5
  flac-only (no C libs/GPL) + thiserror. `.gitignore` fixture exceptions fixed to
  `!**/fixtures/**/*.flac` / `!**/tests/**/*.flac` (first patterns were root-anchored;
  fixtures would have been silently excluded). Verified: playback 24/0, ipc pcm 5/0,
  sink-clock test 1/0, clippy on the touch targets, fmt clean; sabotage pause/seek legs red
  (exit 101). Lead measured the discriminator (lead-clippy-gui-pipewire.log):
  `abras-gui --all-targets` exit 0 without engine-sep's two allowances (those sites are
  fixed), but with `warning: unused dependency symphonia` — `main.rs` never declares
  `mod playback;`, so the binary has no playback path; `abras-pipewire --all-targets`
  exit 101: `useless vec!` at ipc.rs:3069 (`--lib` was clean; all-targets was not).
  Round 2 (06:43): both defects fixed — the harness `duplicated attribute` on Windows-gnu
  (outer allow is now `#[cfg_attr(unix, allow(dead_code))]`) and `ipc.rs:3069` `useless_vec`
  → `&[0.0; 20]`; red legs pause/seek/rate-check/missing-fixture/feed-bound all exit 101;
  `cargo clippy --locked --workspace --all-targets -- -D warnings` rc 0 and the windows-gnu
  workspace gate (excluding pipewire) rc 0; the `symphonia` line is cargo's soft
  `unused_dependencies` warning and clears only when `main.rs` declares `mod playback;`.
  **Final report 07:47 — lane closed, awaits lead review.** On the frozen tree: Linux
  `cargo clippy --locked --workspace --all-targets --features cuda -- -D warnings` rc 0
  (`gui-playback-freeze-cuda.log`, 10.47 s); windows-gnu workspace gate rc 0 (07:32);
  `abras-gui` and `abras-pipewire` all-targets clippy rc 0 (no `symphonia` unused-dep
  warning: the bin compiles `mod playback;`); `cargo check -p abras-gui` rc 0; fmt rc 0
  scoped to the five files (the only `--all` red is scan_main.rs:3589, dsp-pipeline's).
  Tests: bin 152/0/1, `tests/playback.rs` 24/0, `tests/profile_fixture.rs` 1/0. Red legs
  on the rebuilt binary: pause, seek, rate-check, missing-fixture, daemon feed and
  playback sabotages all exit 101. `main.rs` frozen: sha `c427556c…`, 364,622 B, mtime
  06:56:01; playback window (:5329 call, :5465 def) and engine-sep's `describe_batch`
  (import :38, call :6909) coexist and pass. Single allowance in `playback.rs`:
  `#![cfg_attr(not(unix), allow(dead_code))]`, reason documented; Linux carries none.
  Lead still to review Cargo.toml/Cargo.lock/.gitignore and the run.rs diff before commit.
- `engine-sep` — **lane done, awaits lead commit.** One `Tab::Engine` page (main.rs:133-174,
  dispatch :1465, `tab_engine` :1488) labelled with the active engine; 3D early-returns to
  `tab_three_d` (:1511), Reference gated by `!shows_universal_panel()` (:1552, predicates
  settings.rs:197/:210), Plus draws the universal panel. 3D gains a Spatial sub-page
  (`tab_3d_spatial`, main.rs:3350) sharing `plus_spatial_controls` (:2233)/
  `plus_distance_control` so Plus and 3D cannot diverge; body/head-shape controls
  (`physics_engine`, `torso_height_m`, `pinna_shelf_db`, `ear_canal_mm`, `head_radius_m`)
  are off the 3D surface, with `head_radius_m` still in the shared snapshot as FDTD ear
  spacing (round-trip pinned). Verified: `cargo test -p abras-gui` 141/0/1 + 24/24 playback;
  sabotage `ABRAS_SABOTAGE_ENGINE_PANEL_MERGE=1` red at settings.rs:3910; fmt clean on
  main.rs/settings.rs; clippy all-targets exit 0 with two allowances
  (`wrong_self_convention`, `manual_is_multiple_of`) demanded solely by gui-playback's
  in-flight `playback.rs:471/:579` (not touched by this lane). Task 2 landed: describe() A–E
  — `describe_batch(s, files)` (settings.rs:3037) with the batch thread clamp, resolved
  `room_recipe` (settings.rs:3150; an explicit `room.json` wins over the preset in both
  engines; sabotage `ABRAS_SABOTAGE_DESCRIBE_IGNORE_JSON`), `upmix_recipe` (settings.rs:3177;
  layout decides 7.1.4/9.1.6/hoa7 and legacy refusals are named; sabotage
  `..._IGNORE_LAYOUT`), and the soxr precision/depth/cheby line. Staged fixture reconciled:
  the staged 499 B `b7e075d6` copy is superseded (absolute `head.sofa` path); the wired
  428 B `2f245d1f` relative-path fixture is canonical and now pinned by
  `gui/tests/profile_fixture.rs`, red under `ABRAS_SABOTAGE_FIXTURE_HASH`. GUI tests
  144/0/1 + 24/24 playback + 1/1 profile_fixture. Corrections 07:08: the E0425 storm was a
  transient save by the playback writer — in sha `c427556c…` the import is at main.rs:38 and
  the call at :6909; `playback_window` (:5329 call, :5465 def) is the playback lane's, not
  engine-sep's; and engine-sep's earlier 0.11 s clippy "exit 0" was a cargo freshness
  artifact (cargo does not fingerprint args after `--`), so it forced a genuine re-lint —
  `cargo clippy -p abras-gui --all-targets -- -D warnings` exit 0 after 38.19 s
  (engine-sep-clippy-exact-final.log). Tree touched by this lane: main.rs, settings.rs
  (sha de3b71a9…), and tests/profile_fixture.rs — three files. Residual `PlusCfg::summary()` still prints the
  legacy `room:<preset>` tag (plus.rs:636-682, core lane). Follow-up: derive FDTD ear
  spacing from the measured SOFA in 3D.
- `dsp-pipeline` — pipeline/batch/dsp contract verification done (bitexact 51/0/0, pipeline
  46/0+1i, batch 28/0; three sabotage-proven tests added in pipeline.rs, uncommitted);
  refilled with the `privacy_masked` e2e test. GUI describe() mismatches routed to
  engine-sep.
- `roadmap-audit` — facts sheet `docs/handoffs/readme-facts-2026-12-01.md` requested.
- `platform-release` — **lane done; three CI-gating defects fixed and verified on both hosts.**
  (a) MagLS golden: unix raw hash unchanged, windows 2^-20-quantised hash on the measured
  musl-libm basis, sabotage red both hosts; (b) `angle_to` → `2*atan2(|vector|,|w|)` of
  `conj*other`, Linux and wine 30/0, `w+=1e-6` sabotage red; (c) `sofa_magls_contract`
  explicit `#[ignore]`, missing fixture under `--ignored` still fails at :67, real fixture
  1/0. Final tree: Linux `cargo clippy --locked --workspace --all-targets -- -D warnings`
  exit 0 with zero allowances; windows-gnu workspace clippy exit 101 — 10 dead-code errors,
  all in gui-playback's untracked `playback.rs` (green only with `-A dead_code`); `cargo fmt
  --all --check` exit 1 on other lanes' WIP (`room.rs:1991`, `room_bass_contract.rs:149`,
  `room_bass_probe.rs` ×5, `main.rs:5513/:5563`). No commits, no tags.
- Lead — README rewrite complete: new head (status/implementation/formal verification),
  formulas section, facts register applied (Lean 62 = 25 Tier A + 37 Tier B; workspace
  1,522/0/38 over 48 targets; verifier 141 default / 160 CUDA; scan 50/0; ten CUDA
  arches), no `wave`/`G3a` process tokens remain. Proofread `readme-proofread-2026-12-01.md`
  applied in full — 5 WRONG (BEM is ACA H-matrix with the p=1 Barnes–Hut FMM parity path,
  not third-order; LR4 rows were amplitudes not squared magnitudes; verified-core proof tree
  vs root CI purity gate separated; bit-exactness group 51 not 52; λ/6 at 20 kHz = 2.873 mm),
  2 UNSUPPORTED (dense-BEM timing dropped, 190.2 GiB marked a projection; unpublished
  v0.5.0-beta.1 artefacts stated as not existing), 6 nit (citations, BRIR sample lengths,
  sound-hard normal convention, TP tap scope, engine-tab model incl. Spatial sub-page and
  Plus-only body controls, scan sha source), plus the **Renderer → Engine** tab rename and
  `4c4b49f` WIP pin removed. Remaining: commit with the release subset.
- `gate-sweep` — conformance matrix re-anchor applied and verified: 45 moved rows updated
  (count corrected from 42; matrix has 52 data rows), 47/47 rows OK, 0 mismatches, 171
  anchors; final matrix sha256 `4dfcb2ea…`; corrections caught before green — D-c missing
  from the first list (contract :291→:351), N1/N2 second pass, S16/S17 content re-pins
  (room.metadata :174→:178, scan :175→:179), R2 reader message :1421→:1420. Evidence:
  gate-sweep/conformance-matrix-applied.log, rewrite.diff (102 lines), pre-regrep.md
  backup; the docs copy refreshed verbatim from the updated change list
  (`docs/handoffs/conformance-anchor-regrep-2026-12-01.md`, 268 lines, sha256 `b927f2a7…`).
  No source/workflow/README edits; nothing committed.
- Gate ledger (closed, evidence in `target/agent-logs/gate-sweep/`): fmt, clippy (both
  configs), workspace tests, build-cli-release, --caps, --require-all (141/0/0) and
  lean_gate all PASS on HEAD-equivalent or dirty tree as classified; release.sh's own
  objdump guard still unmeasured.
- `roadmap-audit` — audit complete; deliverables recorded below.
- `platform-release` — FMA guard, loader race, Windows/CI hardening (see release section).

### Wave status 09:45 (before the operator's "push as is" checkpoint)

- `plus-audit` — **lane report received**: audit #2 items 5,6,7,9,10 fixed with red→green
  evidence (see each item above); item 8 conversions done in plus.rs; final matrix build 0,
  8 green legs 0, 8 red legs 101 (LFE_PRIME_RESET, FLUSH_DRAIN_ONLY, DRY_LEGACY_SLOTS,
  SOFA_RADIUS ×4 + intended control), late_hoa 17/0/3, clippy 0, rustfmt 0. One open red:
  `room_top_speakers_get_reflections_and_leave_the_bed_bit_identical` (attribution above).
  Cache-retain isolation is red at the same 1.687e-6 (not the mechanism); the
  bed-vs-height late/direct probe was running at report time. Test threshold untouched.
- `bem-fmm` — prototype validated (P2M-vs-FD 1.4e-9; degree convergence; M2L 7.7e-5);
  the Rust FMM port is in progress in bem.rs (mid-write at 09:45, transient compile errors
  recorded by the LSP, expected for WIP). Order: FMM (degree≥3, exact-transpose adjoint,
  p=1 kept for CUDA parity), flip_edges, BlockJacobi adjoint, 2.5→2.873 mm doc, plus the
  bem.rs:1018 hook conversion.
- `scan-realdata` — **report delivered as text (the harness blocks report-file writes).**
  Six real-capture attempts, every one exit 2 at the frame-0 card anchor; no SfM/TSDF/
  remesh. Binary `target/debug/abras-scan` (100,863,824 B, 07:33) is stale vs scan.rs
  (08:02) and scan_main.rs (08:42). Inventory: 15 files (not 16), all 8160×6120; the two
  PNGs carry EXIF only as a tEXt `Raw profile type exif` chunk (1510 B), no `eXIf` chunk,
  so dng.rs:1494-1522 finds nothing and scan_main.rs:620 falls back to
  fx=fy=0.9×8160=7344 where the true value is (5.4/8.16)×8160 = 5400 (+36 % error; the
  35 mm route would give 5213.33, −3.5 %). Gate arithmetic: `detect_rect_edge_points`
  (scan.rs:2843) long side >800 → step=ceil(8160/760)=11 → 741×556 coarse fit → scale
  back → full-res refine (search_rad 0.015×card_w); each side needs ≥3 sub-pixel samples
  scoring ≥ edge_thr = 0.25×global max|∇|. On both card frames the bottom edge's strongest
  signed derivative anywhere along it is 0.0855 (left) / 0.0844 (right) vs the binary's
  0.1055 / 0.1525; with reference-grade seeds ≤4 px the other three sides pass and the
  bottom stays 0/200 — physical edge contrast + a global threshold, not click accuracy.
  Runs: (1) left auto 27.2 s, candidate 85×133 px at tl(510.8,245.9), top=0 right=10
  bottom=0 left=0, thr=0.2217; (2) right auto 23.6 s, no target matching aspect 1.586 in
  741×556; (3) left manual 38.7 s, top=99 right=0 bottom=0 left=194, thr=0.1055; (4) left
  manual2 38.4 s, top=110 others 0; (5) left scanconvo 37.9 s, top=104 right=32 left=196;
  (6) right scanconvo 39.3 s, top=90 right=108 left=14, thr=0.1525. All local, originals
  untouched. Actionable follow-ups recorded: decode the PNG tEXt raw EXIF profile before
  the fallback, and fix the card-anchor bottom-edge policy.
- `scan-cli` — Lean freeze gate PASS: 62 theorems (25 Tier A / 37 Tier B, Classical.choice
  confined), 2,764 jobs, source-parity and manifest-lock sabotage legs rejected as designed,
  SABOTAGE_EXIT=0 (`lean-gate-20261201-092828.log`).
- `pipewire-hooks` — all boolean hooks converted crate-wide (11 proven + 13 config.rs this
  round); acceptance sweep: unset EXIT=0, all-23-flags-`=0` EXIT=0, per-flag `=1` reds as
  designed (ROOM=1 reds 6, TRACKING_TCP_REFUSE=1 reds 2, etc.), clippy 0; rustfmt found
  two config.rs formatting drifts and the file was re-edited 09:43; the WIRE_KEY
  always-compiled doc line was added per gate-sweep's audit finding.
- `gate-sweep` — pipewire conversion audit ACCEPTED (see item 8) with the one doc-only
  WIRE_KEY finding now routed/fixed; GUI suite (test/clippy/fmt) launched in the
  background; plus.rs deferred legs still pending the plus-audit landing.
- `spec-audit` — full ledger delivered (see the new spec-conformance section below);
  pre-freeze blockers: one-tree freeze gate, D1-D5 decision, D8/D9 doc reconciliation
  (D8/D9 now addressed in README/roadmap), and the D1-D4 uncached live-path getenvs.
- `room-bass` — release-subset review + bed-tail probe for the room-top red pending;
  room.rs untouched since the 08:35 closure pending the numbers.

### Wave status 10:12 (final reports landed; idle slots refilled)

- `plus-audit` — **final report received.** Raw pre-stitch FDTD probe (zero-velocity tree,
  Studio/Preview, ControlRoom, c_air, `for_room_budget(500 Hz, 65k)`, dt 1.8333e-4 s,
  900 steps, source at the left-ear voxel, 18 receivers, CPU): modal late/direct energy after
  60 ms is 4.905e-1 ch0, 1.671e0 ch2, 4.472e-1 ch11, 3.678e-1 ch12 TFL, 4.428e-1 ch13 TFC,
  5.684e-1 ch15 TBL, 2.426e-1 ch17 TBR; peak late/direct −1.2…−14.0 dB. Initially attributed
  the stitched 1.687e-6 to a room.rs stitch loss, but room-bass's 10:34 measurement (below)
  resolves it differently: the raw field is loud and the seam mix levels
  (0.12 layer × 0.45·√½ kernel gain, 0.165 s modal window over a 0.341 s metric, +8 ms skip,
  100 ms release) make 1.7e-6 the by-construction mix number. **No room.rs change; the test
  assertion is the artifact.** Both probes reverted; final plus.rs = HEAD `0ff1c37` minus
  exactly the 16 probe lines (`git diff --numstat` 0/16), rustfmt 0, compile+fast test 0; only
  clippy reds are bem.rs :2780/:3368/:3506. The untracked probe test was removed by room-bass
  (source archived at `target/agent-logs/room-bass/raw-fdtd-tail-probe-src.rs`). At 10:41 it
  had a second temporary public-API probe running (`tests/plus_audit_stage_probe.rs` — must
  be deleted before lane close, not landed) and a late_hoa re-run pending to confirm the
  earlier red was a load-timing flake (the failing test passes alone, EXIT 0). Refilled
  10:42: replace the `late > 1e-4 * early` assertion (`plus.rs:11125-11139`) with the
  height-vs-bed routing comparison plus a no-FDTD baseline leg, sabotage-proven.
  **Status 10:48:** implemented — the test is now
  `room_top_speakers_route_like_their_bed_channels_and_leave_the_bed_bit_identical` and
  asserts height/bed late-energy ratio in `0.1..=10` for the six (top, bed) pairs; the
  discriminator is a new `ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS` hook (cfg(test)
  OnceLock, explicit `1`/`true`) that zeroes the height room spectra. A temporary ratio
  print is filling the measured-range comment; then print removed, green / sabotage-red /
  restore-green, fmt/clippy/late_hoa. **10:52: the edit is still uncompiled** —
  `cargo check -p abras-core --lib` fails E0596 at plus.rs:1946-1947 (`rl`/`rr` need `mut`;
  rustc points at :1900), and the routing-probe log ends EXIT=101. This blocks every lane's
  build (bem-fmm's retry logs the same error). plus-audit resumed to fix the bindings, make
  the crate compile, finish the evidence, and delete both temporary probes. **10:56:**
  fixed with `let (mut rl, mut rr)`; its cargo check + routing test are running, and
  gate-sweep's `clippy --lib --tests --no-deps` exit 0 on the settled tree confirms the
  crate compiles again.
- `room-bass` — **ruling on its 10:34 probe: accept, no room.rs edit for the room-top test.**
  Raw `simulate` output (zero-velocity, before any stitch), Preview grid (52×43×26,
  dx 0.11495, dt 1.8333e-4, 900 steps): bed FL peak 1.2425e-2 at 34.10 ms, late/early 0.280,
  tail RMS −18.5 dB re peak; height TFL peak 1.1911e-2 at 7.52 ms, late/early 0.210, tail
  −19.4 dB; bed 30 ms RMS profile −12.3/−13.8/−16.1/−19.3/−20.4/−21.1 dB (smooth). Production
  (70×58×35, dx 0.08578, 2559 steps 670 Hz): bed 0.207 (−18.4 dB), height 0.130 (−25.2 dB).
  ZERO_PREV control (Preview): bed 0.727 / height 0.703, tail −13.4 dB and flat — the old kick
  lifts the raw tail only ~2.6×, not the ~60× the 1e-4 gate would need. Exact path: plus.rs
  :1861-1867 quality, :1868-1882 voxels, :1883-1886 simulate (CPU room.rs:2138 →
  `inject_impulse_from_rest` room.rs:1989-1998), raw series plus.rs:1902/1923 → room.rs:5206
  synth impl, layer 3 room.rs:5553-5638 (normalize by series peak, t_dir+8 ms, ×0.12,
  100 ms cosine release), kernel add plus.rs:1942 with g = √½·cw·refl_scale·0.45 = 0.175 for
  TFL, irfft :2144-2158, metric :11125-11137 over N_IR_ROOM=16384. **So 1.7e-6 is a mix-level
  number, not a routing observable; the absolute gate must be replaced by a height-vs-bed
  routing comparison (or vs a no-FDTD baseline)** — assigned to plus-audit in plus.rs. Room
  contract/flags stay as closed. Next: F14 (EURASIP primary text + non-hop-aligned IR test),
  F16 (classify BTM heuristics, fix only real deviations), and the release-subset review
  (C1/C2/C4/C7 routed to pipewire-hooks; C3/C5/C6 queued).
- `pipewire-hooks` — **final acceptance sweep (sweep3) complete on disk, 10:04:32 fixed
  bytes** (`target/agent-logs/pipewire-hooks/sweep3-20261201T100432.txt`): UNSET_EXIT 0
  (lib 105/0/1 + binaries 7/0, 19/0, 7/0, 0/0), ALLZERO (all 23 flags `=0`) EXIT 0, all 13
  config boolean flags at `=1` EXIT 101 on their expected consuming tests (ROOM_PARSE 1,
  ROOM 5, ROOM_REFERENCE_OK 1, ROOM_SUMMARY 1, BOTH_HEADS_OK 1, HEAD_REFERENCE_OK 1,
  HEAD_SUMMARY 2, CUSTOM_PROFILE_OK 3, BUNDLE_CUSTOM_REFUSE 1, TRACKING_REFERENCE_OK 1,
  TRACKING_ROOM_OK 1, TRACKING_SUMMARY 2, TRACKING_TCP_REFUSE 2), FMT_EXIT 0, four file
  shas pinned in the log (run.rs `31783c73…`, main.rs `755d4705…`, ipc.rs `2d9fd922…`,
  config.rs `0321747…`), CLIPPY_EXIT 101 solely the bem.rs
  `needless_range_loop` ×3 (zero pipewire diagnostics). Lane closed; refilled 10:12 with D11
  (`abras-scan` release packaging + scoped jxl_* FMA exemption, or the measured reason not to;
  also measure release.sh's own objdump guard).
  **D11 status 10:36:** (a) `fma_probe` fma=1 → guard exit 1; (b) a planted non-jxl FMA in
  `abras-cli` (abras-scan's crate) → exit 1 under the `jxl_` scope, plant removed; (c) `bash -n`
  exit 0; (d) Linux counts: abras ins=798197 fma=0 exempt=2, abras-gui ins=2565743 fma=0
  exempt=2, abras-scan ins=856074 fma=0 exempt=805. release.sh diff minimal, shas HEAD
  `cc5da787…` → working `f10c416f…`. Windows release build still running; then its PE
  ins/fma/exempt counts and the consolidated report, after which F6/F10/F11/F12 start.
  **D11 addendum 10:43 (release-subset review C1/C2/C4/C7):** reconcile release.sh's clippy
  without `--features cuda` (C1, vs ci.yml:41), its CPU-only builds/tests without
  `ABRAS_REQUIRE_CUDA_TESTS`/the 160-check CUDA suite (C2), the absence of any test suite in
  release.sh (C4, vs ci.yml:43/:76), and the undeclared jq/python3/objdump deps at
  release.sh:40-41 (C7) — each with an explicit policy and measured feasibility, not a blind
  flag add. Then C5 (`ci.yml:150-159` win-gnu FMA guard lacks the compiler_builtins
  attribution; measured fma=0 today, latent) and C6 (`ci.yml:63-71` choco flac with no
  consumer); ci.yml's platform-release lane is closed and the lead authorizes the edit.
  **10:52:** the Windows release build has finished (`release-d11-windows-build2-…` log,
  "Finished release profile in 2m 49s", mtime 10:37:18); the lane resumed to measure the PE
  ins/fma/exempt counts, send the consolidated D11 report, then start C1.
  **D11 COMPLETE 10:56.** `abras-scan` is packaged on Linux (staging strip list, AppImage
  usr/bin, tarball) and Windows (zip, README-WINDOWS). The guard takes an optional per-call
  scope arg: compiler_builtins always exempt, the scope regex matches only where passed —
  `fma_scan` calls abras (no scope), abras-gui (no scope), abras-scan `jxl_`, same for the PE
  unstripped copies. Counts (ins/fma/exempt): Linux abras 798197/0/2, gui 2565743/0/2, scan
  856074/0/805 (2 cb + 803 jxl); Windows PE unstripped abras.exe 828165/0/0, gui 1248209/0/0,
  scan 860279/0/819 (attributed: jxl_color 342 + jxl_render 477, cb 0, other 0; the 16 over
  Linux are the PE's own jxl manglings, rebuilt and attributed rather than assumed), then
  stripped/timestamp-zeroed (scan exe sha `61a4558a…`). Discriminators: fma_probe
  ins=67134 fma=1 exempt=0 EXIT 1; a planted non-jxl FMA in the abras bin scanned WITH the
  `jxl_` scope ins=67150 fma=1 exempt=0 EXIT 1; `bash -n` 0; instruction floor >1000 on
  every binary (no silent-zero pass). Attribution note: the 803 are Rust-v0-mangled
  `jxl_color`/`jxl_render` dependency symbols, not C-style exports — anchored `^jxl_`
  matches none, unanchored `jxl_` matches exactly them. release.sh `cc5da787…` →
  `f10c416f…`. C1/C2/C4/C7 now in progress (sole writer; no release process was running).
- `scan-realdata` — re-dispatched 10:12 (was interrupted before edits): dng.rs PNG tEXt
  raw-EXIF decode, scan.rs per-side adaptive edge threshold + TLS/RANSAC + metric-size
  sanity, pre-fix red synthetic tests, rebuild `abras-scan`, re-run both card frames.
  **Status 10:36:** implementation is in the tree (verified by lead rg): scan.rs
  `quad_passes_size_gate` :2851 (10 % auto gate, called :3014), `straight_edge_inliers`
  :3045 (TLS/RANSAC, 1 px), `SIDE_EDGE_FLOOR = 0.01` :3118 and `side_thr =
  (0.25*side_max).max(SIDE_EDGE_FLOOR)` :3154; dng.rs decodes `Raw profile type exif` at
  :1583. No scan_main.rs change is needed: `still_exif_from_file` (:1565) feeds
  `resolve_capture_intrinsics`, and the real tag set (FocalLength 5.4 mm,
  FocalLengthIn35mmFilm 23, no FocalPlaneXResolution) takes the existing EXIF_SOURCE_35MM
  route → fx = fy = 23·8160/36 = 5213.33 px (−3.5 % vs the 5400 px ground truth; predicted,
  to be verified after rebuild). **Status 10:44:** four synthetic tests are green, each shown
  red under its own sabotage; `target/debug/abras-scan` rebuilt at 10:42:51 (0.5.0-beta.1);
  the left card frame is running (fixed anchor + EXIF), the right frame follows one at a
  time. Then the scan.rs/dng.rs hook-conversion phase listed under audit #4 F15.
- `bem-fmm` — **port deliverables implemented (status 10:44); full `bem::` suite and clippy
  running.** Multipole FMM default degree 3 with exact-transpose adjoint, measured rel-L2
  1.1e-2 (deg 3) / 2.9e-3 (deg 6); `flip_edges` valence + vfaces + feature-guard fix with all
  three tests red under `ABRAS_SABOTAGE_FLIP_OLD_CRITERION=1` (covers audit #4 F2); Block-Jacobi
  adjoint blocks (0 vs 43 GMRES iterations, sabotage red); 2.873 mm doc fix; OnceLock/1-true
  remesh hook. Audit #4 F8 (MAC target radius) and F9 (clippy needless_range_loop) were sent
  10:22 and must appear in the final report.
  **Status 10:51:** F2's audit cases added ((7,7,5,5)→(6,6,6,6) accepted, (6,6,5,5) tie
  rejected; the arithmetic was already fixed in the flipped function); the two-radius MAC
  `(r_t + r_s)/dist < theta` is applied; the three `needless_range_loop` sites are fixed.
  The degree/theta sweep is retrying in the background because plus-audit's in-flight plus.rs
  edit transiently breaks the crate build (E0596); full `bem::` suite and red→green report
  follow once the crate compiles. **10:52:** crate still red (`build-retry.log` and
  `fmm-sum-mac-first.log` both end on the same E0596); re-armed a bounded background retry
  (poll every 60 s, 15 min) and will run the sweep/suite when it exits.
- `scan-cli` — **D4/D5 conversion complete (report 10:55); final gate only pending plus.rs.**
  Files: `mesh_io.rs` (affirmative-only predicate, `magic_trailing_sabotage()` OnceLock read
  per header line, site `!magic_trailing_sabotage()`, predicate test); `scan_main.rs`
  (8 sites: atmosphere 417, dummies 718, row 926, sofa 935, sidecar 1055, progress
  407/1319→helper, head_mm 2226, ear_skip 2841, plus `progress_silent_sabotage()`); `main.rs`
  (13 sites: 1318, 1337, 1356, 1378, 1397, 1414, 1815 hoisted, 2102, 2997, 3191, 3779, 4532,
  4652; `=stale` docs → `=1|true`, none left repo-wide). Evidence:
  `d4d5-matrix-scan/main/mesh-io` — 22/22 flags unset/0 green, `=1` red rc 101; predicate
  sabotage (loosened to `is_some()`) reds all three predicate tests while room.rs's stays
  green, restored, rustfmt 0; restored suites abras-scan 35/0, abras 92/0, mesh_io 26/0;
  `clippy -p abras-cli --all-targets --no-deps` 0. External blockers at report time: core
  clippy's three bem.rs `needless_range_loop` (bem-fmm says fixed) and plus.rs E0596
  (plus-audit fixed, check running) — final post-rustfmt re-run and core clippy queue behind
  them. Audit #4 F3 (.ply bridge-render) status was requested explicitly (not in the D4/D5
  report).
  **F3 + F15 complete (report 11:10), all gates green.** F3: new
  `bridge_render_with_staged_head(&mut Cli)` at main.rs:2099 calls `prepare_head_mesh`
  before `bridge_render_files` and returns the guard so the staged OBJ outlives the
  dispatch; the `if cli.bridge_render` branch (:1924-1933) uses it, the ordinary render
  staging (:1958) is unchanged. Test `bridge_render_stages_a_ply_head_before_the_dispatch`
  (:4916) first proves the premise (the raw .ply in `render_cfg` does not parse as OBJ),
  then asserts the dispatched cfg head is a staged .obj that `TriangleMesh::from_obj_file`
  reads (4 verts / 4 faces) and the guard deletes it on drop. Red before (helper temporarily
  reverted) panics ":4947 PLY must be staged before the bridge dispatch" rc 101; restored
  green 93 passed; the temporary sabotage edit is gone (`rg TEMPORARY SABOTAGE` no
  matches). Scope choice: CLI staging, core stays OBJ-only (avoids the bem/pipeline lanes).
  F15 final sites: main.rs 1318/1337/1356/1378/1397/1414, 1815 (ROOM_HELP_DROP hoisted),
  2121, 4551, 4671; helpers pan_cache_sabotage (:3019), pcm_intermediate_sabotage (:3240),
  hoa7_retain_sabotage (:3775); predicate test :4849; no `var_os` sabotage reads remain in
  any of the three files; `progress_silent_sabotage` is scan_main.rs:405 called at :1326.
  Gates: `cargo test -p abras-cli` 93+35+7+4 passed; `mesh_io::` 26/0; clippy abras-cli
  `--all-targets --no-deps` 0; clippy abras-core `--all-targets` 0; rustfmt 0. Files: main.rs,
  scan_main.rs, mesh_io.rs (251+/52-).
- `gate-sweep` — **audit #4 F1 + F15 complete (report 10:57).** `sofa.rs:1293` now follows
  HDF5 3.0 IV.A.2.l (id; name_len iff id≥256; flags; cd_nelmts; name; client_data); the old
  walk survives only as a cfg(test) red leg behind `ABRAS_SABOTAGE_SOFA_FILTER_V2_ORDER`
  (cached 1/true). New test `filter_pipeline_v2_user_defined_filter_followed_by_a_known_one`
  (sofa.rs:4313) builds id=256/name_len=4/flags=1/cd_nelmts=2/"abcd"/{0x11223344,0x55667788}
  plus a following deflate entry: unset exit 0 (1 passed), `=0` exit 0, `=1` exit 101 at
  sofa.rs:4348 ("truncated HDF5 metadata: want 4 byte(s) at offset 30, file is 32 bytes") —
  the old walk reads cd_nelmts = 0x6463 from 'c','d' and overruns. Coverage: `sofa::tests`
  24/0 exit 0; `sofa_magls_contract --ignored` 1/0 exit 0 (HUTUBS present). F15:
  loudness.rs:174 and tracking.rs:595 converted to cfg(test) OnceLock + explicit 1/true with
  `#[cfg(not(test))] false` twins; matrix unset 0, `=0` 0, `=1` 101 at loudness.rs:726
  (400 ms gating bounded, 2797 vs 800) and tracking.rs:2091 (hot path re-read the env,
  19990 vs 0). rustfmt 0 on all three; `cargo clippy -p abras-core --lib --tests --no-deps
  -- -D warnings` exit 0 on the settled tree — the earlier plus.rs E0596 and bem.rs
  needless_range_loop reds are gone (plus.rs compiles again). Final shas sofa `60d0bc96…`,
  loudness `c94b3065…`, tracking `98203da1…`; patch `f1-f15-conversion.patch`. Refilled
  10:58 with audit #4 F7 (CUDA u128→f64 single-round epilogue + adversarial bit-exact
  parity) and F13 (fdn_bins.cu `_rn` intrinsics), then the deferred plus.rs legs.
- `gate-sweep` — **D2 complete (report 10:20).** `playback.rs:117/140/163` PAUSE/SEEK/
  RATE_CHECK and `ipc.rs:87` `gui_sabotage` converted to cached OnceLock + explicit
  `1`/`true`, `#[cfg(test)]`-gated with false twins; pure predicate at ipc.rs:111 with its
  table test :1750. Legs: rate unset/=0 green, =1 red (:1204); state unset/=0 green,
  PAUSE=1 and SEEK=1 red (:1391); TRACKING_PARSE=1 red (:1222), =0 green (17/17 both
  targets). Suite 153/0/1 + playback 25/0 + profile_fixture 1/0 EXIT 0; fmt 0;
  package-only clippy (`--no-deps -D warnings`) 0. Post-edit shas playback `ad5fd4cc`,
  ipc `a287998e`; patch `gui-d2-conversion.patch`. Full-graph clippy red only external
  (hptf dead_code, bem needless_range_loop). Refilled 10:22 with audit #4 F1 (sofa.rs HDF5
  v2 filter order) + F15 core hooks (loudness.rs:176, tracking.rs:597).
- `spec-audit` — **D1/D3/D5 conversions complete and functionally green (close-out 10:25).**
  `cuda/src/lib.rs`: `ABRAS_SABOTAGE_UPOLA_BATCH` and `..._BATCH_HEAD` are cached `#[cfg(test)]`
  predicates with `#[cfg(not(test))] false` twins (only consumer is the in-crate parity test;
  examples never set them); unset 1/0 rc 0 in 8.68 s (a device run, not a skip), `=0` and
  empty green, BATCH=1 red rc 101 at lib.rs:8512 ("batched UPOLA (batch=8) differs from the
  per-hop path"), HEAD=1 red rc 101 at lib.rs:8538 ("batched UPOLA across two calls differs
  from the per-hop path"). `hptf.rs`: `prominence_at` calls a cached `#[cfg(test)]` predicate with a false
  production twin; unset 1/0 rc 0, `=0` green, `=1` red rc 101 at hptf.rs:2497, full
  `hptf::tests` 31/0 rc 0. `core/profile_bundle.rs`: nine flags now use the existing OnceLock's
  `sabotage_flag` (`1`/`true` only), always-compiled because the consumers are the integration
  contract tests; baseline 25/0, all-`0` 25/0, all-`false` 25/0, all-empty 25/0, each of the
  nine `=1` legs reds exactly its documented test(s) rc 101 (PRESENCE_SKIP reds
  `missing_engine_mode_is_refused` and `missing_engine_plus_cfg_is_refused`). No new tests
  were needed: every hook has a consuming test.
  `rustfmt --check` 0 on all three, `cargo check -p abras-core --lib` (production twin) rc 0;
  the two clippy gates were still running as background job `bi0xi5mrq` at close-out
  (`fix-hooks-clippy-{core,cuda}.log`; cuda rc 0 already, core rc 101 is bem.rs only).
  Refilled 10:30 with audit #4 F4 (pipeline.rs spawn-before-validate) + F5 (stages.rs
  in-app-only dither under rate conversion).
  **F4/F5 COMPLETE (close-out 11:06) — red→green verified, clippy clean.** F4: `render_file`
  builds room JSON (:1571), head mesh (:1575), HOA decoder (:1579) and dsp/enhancer/unmasker
  before `Proc::spawn_reader` (:1625) and `EncoderSink::new` (:1626) ("assets first, children
  second", :1550); the shared helper asserts the error text, `ENCODERS_SPAWNED == 0`, output
  absent and no `.abras-` staged leftovers. F5: `encoder_filter` :739 maps Wannamaker across
  an ffmpeg resample to `f_weighted` at S16 (9-tap F-weighted design; ffmpeg has no
  `wannamaker` method) and `triangular` at S24 (`OutCfg::validate` refuses ffmpeg noise
  shaping at 24-bit; matches input_stage's TPDF substitution); the no-resample path stays
  in-app. Tests assert the method strings, not just "not none". RED pre-fix: both refusals
  `ENCODERS_SPAWNED left:1 right:0` (pipeline.rs:3034); resampled Wannamaker filter contained
  `aresample=44100:resampler=soxr:precision=33:dither_method=none` (stages.rs:1238). GREEN:
  room 1/0, head 1/0, wannamaker 1/0; full `pipeline::tests` 48/0/1 in 37.47 s (46/0/1
  before the two added tests), `stages::tests` 26/0; `cargo clippy -p abras-core --all-targets
  -- -D warnings` rc 0 with zero diagnostics — the core is lint-clean on the settled tree;
  rustfmt 0; shas pipeline `d175a1a7…`, stages `6c46e7ce…`. Its one-line observation about
  `room-bass/room-top-probe.log` is the pre-ruling probe log (the old test has since been
  replaced by plus-audit's routing gate). Refilled 11:07 with the workspace-wide sabotage-hook
  conformance sweep (read-only; classify every remaining env read as OK / MATRIX-HAZARD /
  UNCACHED-LIVE / VALUE-READ, with the false-twin trap called out).
- Still running at 10:56: `plus-audit` (routing-gate evidence after the E0596 fix),
  `bem-fmm` (bounded retry → degree/theta sweep + full `bem::` suite), `scan-realdata` (card
  frames, then the scan/dng hook conversion), `room-bass` (F14/F16 + release review),
  `pipewire-hooks` (PE counts + D11 report → C1/C2/C4/C7 → C5/C6 → F6/F10/F11/F12),
  `scan-cli` (final suites/clippy + F3 status), `spec-audit` (F4/F5), and `gate-sweep`
  (F1 + F15 core hooks). Audit #4 (operator-trusted, 10:20) is
  recorded in its own section below with all 16 findings dispatched; only F7 (CUDA u128→f64
  CRT epilogue) and F13 (fdn_bins.cu intrinsics) remain queued for lack of a free slot.

### Wave status 11:20 (room-top closed with an independent trace; fmt single-tree follow-ups)

- `room-bass` — **final stitch trace received: room-top closed; no room.rs change.** Staged
  on the fixed tree: ch0 raw modal late 2.181e-6 → layer3 1.364e-8 (transfer −3.6 dB) →
  measured kernel late 3.013e-10 vs predicted 4.178e-10 (−1.4 dB residual, DFEQ + the
  −1.5 dB bass-trim shelf); ch12 raw 1.616e-6 → 6.902e-9 (−5.3 dB) → 1.196e-10 vs
  2.114e-10 (−2.5 dB). Documented seam: 0.12² = −18.4 dB layer gain + g² = −15.1 dB TFL
  kernel gain (g = 0.175) = −33.5 dB; the raw→stitched drop is by construction, not a
  stitch loss. Old-path control ZERO_PREV+OLD_STITCH: ch12 layer3 late 2.557e-6 (+16.0 dB
  re documented scaling, 25.7 dB above the fixed layer) and ~370× the fixed kernel late —
  the rectangular splice of a DC plateau, not modal energy. Single-flag matrix: default
  FAIL, ZERO_PREV-only FAIL, OLD_STITCH-only FAIL, both PASS → HEAD's green passed only on
  that interaction. plus-audit's routing gate passes independently: renamed test EXIT 0 in
  124.42 s with 12 height/bed late ratios 0.397 0.687 0.511 0.623 0.648 0.340 1.002 1.108
  0.538 0.711 0.229 0.311 (0.23–1.11). D10 gfdn half **done**: `room/fdn/gfdn.rs:426` is a
  cfg(test) OnceLock explicit `1`/`true` (consumer
  `band_transfer_cpu_refreshes_its_per_bin_scratch`), green 0, `ABRAS_SABOTAGE_GFDN_SCRATCH=1`
  red 101. Gates: `room_bass_contract` 2/2 EXIT 0 in 41.03 s; `cargo clippy -p abras-core
  --lib -- -D warnings` 0; rustfmt 0 on gfdn. `cargo fmt --all --check` is red only at
  bem.rs:7124 and scan.rs:3872 (other lanes' files). Started F14/F16.
- `plus-audit` — the routing gate stands; the `<TBD>` was already replaced with
  "0.23-1.11 over 12 ear/pair ratios (both ears)" at plus.rs:11118/:11167 and
  `tests/plus_audit_stage_probe.rs` is deleted. Its own matrix (`routing-final.log`):
  green EXIT 0 in 140.60 s, then `ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS=1` red
  EXIT 101 at plus.rs:11192 ("left height 12 is not routed like bed 0: height/bed late =
  2.832e-3"), i.e. below the 0.1 floor; restore-green next, then fmt/clippy/late_hoa.
  **Close-out 11:52 — lane complete.** plus.rs final sha256 `b3b7f7a9…`, size 655025,
  mtime 11:12:19; room.rs untouched (mtime/sha unchanged from lane start). Matrix: green
  EXIT 0 140.60 s, sabotage red EXIT 101 129.80 s (2.832e-3 at :11192), restore green
  EXIT 0 129.73 s; 12 ratios recorded; print removed (residue rg exit 1), stage probe
  absent; old absolute gate red stands at 1.687e-6 on pre-routing plus.rs sha
  `4074cb4d…`. late_hoa 17 passed / 0 failed / 3 ignored EXIT 0 in 20.84 s after a
  2m24s lock wait — the earlier red was load-timing, not a regression. fmt 0; `cargo
  clippy -p abras-core --lib --tests --no-deps -- -D warnings` EXIT 0. Now converting
  sofa.rs:398 (ITD_ONE_SIDED).
- `scan-cli` — **the verifier's scan group is green on the current tree**:
  `abras-verify --group scan` → 5 passed, 0 failed, 0 skipped, VERIFY-EXIT=0. Measurements:
  DNG 1.7/RAW10 gates with analytical CA err 9.375e-13 px; GOST ID-1 H/V scale err
  1.36e-20 m/px, chip/PAN-CVV mask active; SO(3) err 0, OISSR RMSE 0.0031, glare 0.0055,
  z=0.252 m (true 0.250); GLOMAP 1.42e-7 rad, BA RMS 18.75→0.0006 px on the FP4 Schur path,
  watertight 13940 tris, |H_L(1 kHz)|=1.766; plus env/dsp PASS. This also covers the
  in-flight card/EXIF fixes through the verifier. Rebuilt again at 11:25 from the tree
  including scan.rs's 11:19 fmt/card bytes and re-ran the group detached
  (`verify-scan-…112535.log`); ntt/mastering/bem groups assigned on the same binary.
  Binary provenance corrected: the rebuild took 4m03 s (exit 0) and picked up scan.rs
  11:19; dng.rs was 10:54, already in the 11:16 binary. The binary accepts groups:
  bitexact builds width chunk continuity phase drift contraction asm acoustics cochlea
  blackwell ntt bem scan mastering cuda. The remaining non-CUDA groups are being swept
  with a 600 s per-group cap.
  **All four CPU groups green (11:27-11:28):** `--group ntt` 4/0/0 exit 0 (N=1024
  forward+inverse bit-for-bit 0 ULP; 512×257 convolution max integer error 0; streaming OLA
  max diff 9.436e-8 < 5e-7); `--group mastering` 5/0/0 exit 0 (Wannamaker 1-5 kHz floor
  drop 17.9/22.7/24.4 dB at 48/96/192 kHz; PAE+STN+Unmask+ADAA2 peak 0.8871 ≤ −1 dBTP
  ceiling 0.8913; parallel vs serial raytrace 0-bit diff, ControlRoom N_IR=16384, 341.3 ms,
  cache hit); `--group bem` 5/0/0 exit 0 (boundary 0, w=1.0; remesh max_edge 0.0218 ≤ 0.0250
  m; BEM recip 1.34e-13, FMM recip 1.71e-12 over 71 nodes, ILD 6.82 vs Mie 7.19 dB err
  0.37; CHIEF ka=π recip 9.06e-13, err 0.03 dB).
  **13-group sweep 11:39: ALL GREEN** — 13/13 exit 0, 138 passed, 0 failed, 0 skipped, no
  `[FAIL]`, max 7 s: bitexact 52, builds 5, width 4, chunk 19, continuity 5, phase 9,
  drift 3, contraction 3, asm 18, acoustics 7, cochlea 4, blackwell 7, cuda 2. `cuda` took
  the real path, not the environment stub: nvcc compiled the sm_75 Blackwell kernel with
  `--fmad=false`, 688 SASS instructions, 0 FMA; `builds` ran the cc reference builds
  (partials/noise identical across optimisation levels). So all 17 verifier groups on the
  current tree were green at that 11:39 snapshot (scan+ntt+mastering+bem 19 checks,
  sweep 138). SUPERSEDED: the 15:25 binary fails the cochlea group — checks.rs:1782/
  :1798/:2336 still hardcode 0.60 against measured 0.652 (3 passed / 1 failed, rc=1).
  **CLI `sabotage_flag` caching declined with measurement:** `std::env::var` 88 ns/call
  unset, 95 ns set; ≤~4 µs/process worst case on cold config paths; hot paths already
  cached; a per-name map adds a forgotten-name typo hazard. Residual recorded under the
  hook sweep below.
- `scan-realdata` — **the real card now anchors on the left frame**: EXIF 35 mm route gives
  fx=fy=5213.33 px (predicted, verified); Stage 1 ID-1 horizontal, scale 0.0358 mm/px,
  edge residual 1.443 mm, privacy_mask=true; Stage 2 BA RMS 63.810→0.3579 px (FP4 E2M1
  Schur), VCM ±4.94 % f, scale err 2.160 mm, 8 accepted LM steps; Stage 3-4 mesh 17500
  verts / 35000 tris, watertight (boundary 0, w=1.0000), max_edge 13.24 mm. The final
  FMM-BEM 2 kHz probe hit the lane's 1800 s wall (EXIT 124, MAXRSS 14.3 GB) — a probe
  timeout, not a pipeline failure; right frame is in Stage 2 with the same intrinsics.
  Phase-1 matrix recorded (`tests-green-1/2.log`, `tests-sabotage-red.log`,
  `tests-green-restored.log`): the four synthetic tests are green unset; under their own
  sabotages each is red — bottom side 0 samples at edge_thr 0.2236, the 38-vs-30 distractor
  kept, the 99 px quad accepted, tEXt profile None; restored green. fmt: rustfmt applied to
  scan.rs + dng.rs only (predicates/tests untouched), per-file `rustfmt --check` 0 and
  workspace `cargo fmt --all -- --check` **exit 0** (`scan-realdata/fmt-check.log`).
  **Right frame also anchors (11:25):** same EXIF route fx=fy=5213.33; scale 0.0323 mm/px,
  residual 1.255 mm; BA RMS 209.883→0.0225 px, VCM ±11.03 % f, scale err 0.009 mm, 6 LM
  steps; mesh 17494 verts / 35000 tris watertight, max_edge 11.13 mm; the FMM-BEM 2 kHz
  probe is running (left hit its 1800 s cap there).
  **F14 evidence 11:41-11:50:** `sparsity_loss_matches_eurasip_eq18_not_the_gfdn_eq20_denominator`
  green EXIT 0 (the EURASIP `N'(√N'−1)` denominator is the one diff.rs uses; the gfdn Eq-20
  form is pinned as the non-match); `stft_frame_policy_zero_pads_a_non_hop_aligned_ir_in_both_stfts`
  green EXIT 0 (train.rs and gfdn.rs now agree on zero-padding a non-hop-aligned IR instead
  of dropping trailing frames). A transient `unused import: stft_layout` warning at
  train.rs:89 from the F14 edit must be removed before the clippy gate.
- `bem-fmm` — FMM multipole-sum accuracy (`fmm-sum-mac-first.log`, 1/0 in 119.64 s):
  sphere a=0.0875 n=128, pairs 2432/near 704/nodes 65; rel-L2 deg 3 = 2.74e-4, 2.96e-4,
  8.07e-4 at ka 0.5/1.5/3.0; deg 6 = 6.64e-6, 7.01e-6, 8.59e-6. `cargo fmt --all --check`
  now has no bem.rs site (7124 fixed); the only remaining diffs are scan.rs:3866/:3878.
  **11:34:** bem.rs rustfmt-clean after the trim (exit 0); the FMM degree/theta overlap
  sweep is running in the background (`fmm-overlap-sweep.log`); full `bem::` suite and
  clippy on the final bytes follow.
  **Theta sweep 11:45 (1/0 EXIT 0, 241.68 s):** ka=1.50 theta 0.20 → pairs 1760 / near
  1376, deg-3 rel-L2 4.051e-5; theta 0.50 → pairs 2000 / near 368, rel-L2 1.636e-3; the
  two-radius MAC behaves as intended across the sweep (tight near field lowers the error).
- **fmt is green workspace-wide:** `cargo fmt --all -- --check` exit 0
  (`scan-realdata/fmt-check.log`); the scan.rs:3866/:3878 closure sites
  (`ABRAS_SABOTAGE_CLEAR_SCAN_CAMS`, `ABRAS_SABOTAGE_SCAN_SCALE_RATIO`) were reflowed
  whitespace-only, and bem.rs:7124 is fixed by bem-fmm. Any later edit must re-check
  before the freeze. No commits.

### Sabotage-hook conformance sweep (spec-audit, 11:31, read-only)

Scope: 476 `ABRAS_SABOTAGE*` literals in 55 `.rs` files, ~150 distinct names; 69 are real
env reads/hook definitions, the rest test-side switches, docs, or consumer `set_var`
calls. Classes: OK (cached + explicit `1`/`true`), MATRIX-HAZARD (value matrix not
explicit: `=0`/empty or non-`0` lax), UNCACHED-LIVE (per-call read on a production path),
VALUE-READ (documented selector). Exact rg commands are in the lane report.

**Real findings (dispatched 11:40-11:44).**
1. `burst3d.rs:423/:704/:784/:795` — four live presence-sensitive uncached reads
   (`var_os().is_some()` / `.is_none()`): `=0`/empty **enables** the old behavior on the
   production scan path. Consumers are all in the in-crate `#[cfg(test)] mod tests`:
   Wronski in-place :1148, flat gate :1993, reference frame :1243, support mask :1327.
   → `spec-audit`: cfg(test) OnceLock explicit `1`/`true` + `#[cfg(not(test))] false`
   twins; red proof is the pre-fix `=0` red of each consumer, then unset/`=0` green,
   `=1` red.
2. `sofa.rs:398` `ABRAS_SABOTAGE_ITD_ONE_SIDED` — uncached per-call read in live
   `customize_sofa_itd` (explicit `1` only); consumer `itd_customize_contract` is an
   integration test, so the converted predicate stays always-compiled. → `plus-audit`
   11:44 (moved off gate-sweep's queue).
3. `gui/settings.rs:2838` `profile_sabotage` — 16 flags via
   `var_os(name).is_some_and(|v| v == "1")`, uncached, not cfg(test); abras-gui is
   bin-only and consumers are the 39 in-crate settings tests. → `gate-sweep` after F13:
   cached + cfg(test)/false twin. Must wait for scan-cli's ScanAnchor roster edit in the
   same file (region ownership stated to both).
4. CLI `main.rs:50` + `scan_main.rs:399` `sabotage_flag` helpers — uncached, 17 one-shot
   config gates. **Declined with measurement** (scan-cli): `std::env::var` is 88 ns/call
   unset, 95 ns/call set (1e6 iterations incl. alloc); ≤3 `render_cfg` evaluations per
   process × 10 gates + ~9 scan-run reads = ≤~4 µs/process worst case; hot paths are
   already OnceLock-cached; a per-name map adds a forgotten-name typo hazard. Residual
   recorded by design.
5. Six test-only lax matrices accept any non-empty non-`"0"` value (`=false`/`=stale`
   enables): core `lib.rs` cuda_test_policy (:317/:326/:339/:385), cuda `lib.rs`
   (:7374-7380 NVCC_UNAVAILABLE, :8061-8069 CUDA_UNAVAILABLE), verify `checks.rs`
   (:5119 E2E_STAGE_SCAN, :5183 CUDA_UNAVAILABLE). → `spec-audit` with item 1; convert
   only confirmed ABRAS_SABOTAGE hooks and keep consumer selection under unset/`=0`.
   **Pre-fix red proof 11:50:** `ABRAS_SABOTAGE_WRONSKI_INPLACE=0` reds
   `wronski_fuse_returns_normalized_weighted_mean` (max channel deviation 5.437e-1 at
   burst3d.rs:1162); `ABRAS_SABOTAGE_BURST_FLAT=0` reds `flat_burst_is_masked_to_nan_depths`
   (296/1024 NaNs vs 1024 at :1904); the unset legs are green. The unset-flat leg hit
   RC=124 on the build lock (rerun needed), and the reference/support pair follows.

**Non-issues checked:** every located site has a consuming test (none with zero test);
no `=stale` docs remain; `abras-bridge` reads no sabotage flags and the verify bins use
`--selftest` args; test-side readers (`var_os().is_some()` in several contracts, the lax
`!empty && !=0` in itd_customize_contract) are harness switches, not library reads.
Caveat: the wave-12 matrix records 44 red legs still to run — red-run backlog, not
missing tests.

### Card-anchor roster expansion — US + EU cards, RU kept (user request, 11:42)

User: "add american and EU cards too to the rooster w/ ru card support (scan line)."
Premise checked and stated: US (CR80), EU (ISO/IEC 7810) and RU (GOST R ISO/IEC
7810-2006) payment cards share the ISO/IEC 7810 ID-1 body (85.60 × 53.98 mm, r≈3.18 mm)
and the ISO/IEC 7816-2 contact-chip landmark, so there is one geometry and one detector;
the roster difference is region labeling and Russia-neutral naming. Contract:
`CardRegion { Russia, UnitedStates, EuropeanUnion }`;
`MetricAnchorKind::PaymentCardId1 { region, vertical_layout }`; constants `ID1_*`;
`calibrate_payment_card_id1*`, `detect_payment_card_in_image*` with a `region` parameter;
`calibrate_card_from_coarse_corners` gains `region`. CLI/GUI add `us-card`/`eu-card` and
vertical variants (six card anchors total; `russian-card` stays the default).
Owners: `scan-realdata` — scan.rs + card_detect_contract.rs + verify/checks.rs renames and
the region-invariance test (bit-identical geometry across the three regions, kinds differ
only in `region`); `scan-cli` — scan_main.rs AnchorArg/routing/parse test + GUI ScanAnchor
roster/tooltips/settings tests. Done criteria per lane: suites green, rustfmt 0, scoped
clippy 0, `rg 'RUSSIAN_ID1|calibrate_russian|detect_russian|RussianDebitCardId1'` = 0.
No commits.

## Recorded defects still open

### Independent audit — bugs found (2026-12-01)

Four findings from an external fresh-eyes audit of 18 files; the lead re-read every cited
site and confirmed each against the source before assignment. Every fix requires a test that
fails on the pre-fix code.

1. **BEM remesh valence criterion is wrong — `AdaptiveRemeshWorkspace::flip_edges`,
   `crates/abras-core/src/bem.rs:1892-1898`.** After flipping edge `(u,v) → (w,x)`,
   `val(u)`/`val(v)` must drop by one, but the code uses `let vu = val(u); let vv =
   val(v);` while only `w`/`x` get `+1.0`. `val(vi) = live_face_count(vi) − 6`, squared
   valence energy `before`/`after`. Consequences: a useful high-valence flip (8,8)→(6,6) is
   rejected (buggy `after` 10 vs real 4), while a harmful (4,4)→(3,3) flip is accepted
   (buggy 10 vs real 20), creating degenerate valence-3 vertices. Adjacent same-function
   defects to verify/fix: `vfaces` is not refreshed after a flip (later edges in the pass
   see stale faces for `w`/`x`), and `flip_edges` lacks the `feature_vert`/sharp-edge guard
   that `collapse_short_edges` applies, so a flip can cross an ear-cavity sharp edge.
   Fix: `vu = val(u) - 1.0`, `vv = val(v) - 1.0`, refresh `vfaces`, add the guard.
   Owner: `bem-fmm`. Status: assigned, in flight.
2. **Adjoint solve gets the wrong preconditioner — `BlockJacobi::build`,
   `crates/abras-core/src/bem.rs:4679-4710` (caller ~:3356).** `solve_reciprocal_hrtfs`
   solves the adjoint system `A^T q = e_ear` (`adjoint = true`), but `build` has no
   `adjoint` parameter and always fills the diagonal near-field blocks with the direct
   operator (`aca_entry(&aca.elements, aca.k, i, j)`). The double-layer operator is
   nonsymmetric, and on graded meshes (skull element areas 50-100× the pinna) `A_bb` and
   `A_bb^T` differ materially; as a left preconditioner it still converges to the right
   answer but loses a large part of its iteration-count benefit on adjoint runs. Fix: add
   `adjoint: bool`, fill `aca_entry(..., j, i)` when true, pass the solve's flag; the real
   CHIEF diagonal is unchanged. Test must discriminate on a graded fixture by GMRES
   iteration count. Owner: `bem-fmm`. Status: assigned, in flight.
3. **`KulischAcc::finalize` flushes every subnormal to zero —
   `crates/abras-core/src/blackwell.rs:199-200`.** `sign * (sig53 as f64) *
   ldexp_exact(1.0, exp2)`: for subnormal results (top_bit < 66, exp2 < −1074)
   `ldexp_exact(1.0, exp2)` rounds to 0.0 before the ≈2^52 multiply, so 2^-1023 and 2^-1074
   return 0.0, contradicting the documented exact range 2^-1074..2^1024. Fix:
   `ldexp_exact(sign * (sig53 as f64), exp2)`, and for top_bit < 66 pin the rounding-bit
   position at bit 14 (2^-1074) so subnormal output is rounded once. Tests: exact
   round-trips at 2^-1022/−1023/−1074 plus tie cases vs crafted `f64::from_bits`; red on
   the old expression. Owner: `audit-bugfix`. **Status: fixed, verified red→green
   (07:47).** Fix at blackwell.rs:159-177 (subnormal branch rounds the exact difference
   once onto the 2^-1074 grid; `frac == 2^52` lands on 2^-1022) and :218 (operand-first
   `ldexp_exact`). Pre-fix red: `kulisch_finalize_subnormal_sums_stay_exact_across_the_normal_boundary`
   (3·2^-1074 → 0) and `..._round_trips_subnormals_exactly` (5e-324 → 0), 2 passed/2
   failed; post-fix 4/4 green incl. 2^-1074/−1023/−1022 round-trips, cancellation to +0.0,
   max_sub+min_sub = 2^-1022, and ties (1+2^-53 → 1.0, +sticky → 1+2^-52). `blackwell::tests`
   15/0/1, clippy lib exit 0, fmt exit 0.
   Independent audit (gate-sweep legs 100-102, 08:50): all three tests green; an exact-integer
   model over 18 vectors (scratch/kulisch_old_vs_new.py) matches the new path 18/18, while
   the old expression returns `0x0` for 2^-1074/2^-1023/max_sub/3·2^-1074/5e-324 and
   `0x8000000000000000` for their negatives — 10 non-tie assertions discriminate. Caveat:
   the ties test is NOT an old/new discriminator (old == new == asserted on all four tie
   vectors); it is accepted only as a rounding guard (truncation or round-half-up → 2/4
   tie assertions red). The subnormal red evidence is legs 100/101. The sticky path itself
   is load-bearing, verified separately: 1+2^-53+2^-1074 extracts round=1, sticky=1,
   sig53_lsb=0 and rounds up only because of sticky; the truncate sabotage reds exactly
   that vector (dead sticky would return 0x3ff0000000000000, not the asserted …0001).
4. **`prominence_at` is first-dip, not topological prominence —
   `crates/abras-core/src/hptf.rs:1376-1387`.** The walk stops at the first non-rising
   sample: `while left > low && values[left-1] <= values[left] { left -= 1; }` (same on the
   right), then `base = max(values[left], values[right])`. A shallow 0.4 dB ripple on the
   slope of a genuine +10 dB canal peak stops the walk immediately, reports
   `prominence_db ≈ 0.4`, and the 3.0 dB gate rejects the real resonance on real HpTF
   measurements (1/12-octave smoothing). Fix: walk to the first value greater than the peak
   (or band edge) tracking the running minimum on each side; prominence = peak −
   max(left_min, right_min), clamped at 0. Tests: synthetic +10 dB peak with 0.4 dB slope
   ripple must survive with near-10 dB prominence; a genuine 2 dB bump must still fail the
   3 dB gate; old rule behind `ABRAS_SABOTAGE_HPTP_PROMINENCE=1` must go red.
   Owner: `audit-bugfix`. **Status: fixed, verified red→green (07:47).** Fix at
   hptf.rs:1376-1420; old rule restored verbatim behind `ABRAS_SABOTAGE_HPTP_PROMINENCE=1`
   (:1381-1395). Rippled +10 dB peak (hptf.rs:2457) now detected with prominence
   9.987027 dB at 4185.593 Hz (old rule measured 0.4093 dB — the audit's cap); smooth
   2 dB bump (:2493) still rejected by the 3 dB gate; sabotage run 1 failed/2 passed;
   `hptf::tests` 31/0, clippy lib exit 0, fmt exit 0.
   Independent audit (gate-sweep legs 103-106, probe from the actual library): ripple green
   with freq 4185.593138932 Hz, level 10.106862066 dB, prominence 9.987026746 dB (the
   9.987027 claim confirmed); bump green and rejected at 1.966240232 < 3.0 dB; ripple under
   `ABRAS_SABOTAGE_HPTP_PROMINENCE=1` FAILED at hptf.rs:2477 with the old rule's 0.409342745
   dB (the 0.4093 claim confirmed); bump under sabotage stays green (negative control).

### Independent audit #2 — bugs found (2026-12-01, second pass)

Six more findings from a second independent pass (plus.rs / pipeline.rs / room.rs); the
lead confirmed each site against the source. Every fix needs a test that fails pre-fix.

5. **LFE dips/clicks on every head-tracking engage/disengage —
   `plus.rs:8507-8564` (`LateHoaBusEngine::prime_direct_and_bus` / `prime_full`).**
   `self.history` holds only the 17 `LATE_BUS_SLOT_ORDER` channels (correct for the bus —
   LFE is non-directional), but priming replays 16,384 samples of history into
   `direct`/`full` with `slots[SLOT_LFE] = None` (`LATE_BUS_SLOT_ORDER` omits
   `SLOT_LFE = 3`). On any 5.1/7.1/7.1.4 program with an active .1 track, every
   Off→FadingIn and Engaged→FadingOut resets the 120 Hz Butterworth LFE filter and its
   overlap-add tail to zero → audible dip/click at each tracking transition. The unit test
   `late_hoa_bus_engine_engage_disengage_is_sample_continuous` misses it because its
   fixture zeroes LFE (plus.rs:12890). Fix: record `inputs[SLOT_LFE]` in a separate
   `lfe_history` (taps + hop), feed `slots[SLOT_LFE]` to `self.direct`/`self.full` during
   priming only (never to `self.bus`). Owner: `plus-audit`. **Status: fixed, verified
   red→green (09:25).** `lfe_history` field at :8351 (len taps+hop, :8407), record at
   :8775 (length validated), priming feeds `slots[SLOT_LFE]` only (:8847/:8879) and
   never the bus; zeroed when the LFE input is None. Test
   `late_hoa_bus_engine_priming_preserves_lfe_continuity` :15597 green (13.42 s); red
   under `ABRAS_SABOTAGE_LFE_PRIME_RESET=1` (panic :15481, EXIT=101); the control
   `..._engage_disengage_is_sample_continuous` stays green under the same flag.
6. **`LateHoaBus::flush_tail` drops almost the whole FDL tail at EOF —
   `plus.rs:7805-7817`, called from `LateHoaBusEngine::flush` :8321.** `flush_tail` only
   drains `ring_l/ring_r`; the head[1..8]/tail[1..7] partitions and `tail_in` fold only
   when later hops arrive through `process_hop`. `BinauralPlus::flush` (:6452) does the
   right thing — `self.process(&zeros, ..., tail_len)` — so the baked path keeps its tail
   while the live-pose bus loses nearly all of its 16,384-sample late reverb on EOF. Fix:
   pump `frames.div_ceil(hop)` zero hops through `process_hop` in `flush_tail` (engine
   passed `use_cuda`), then drain and reset. Owner: `plus-audit`. **Status: fixed,
   verified red→green (09:25).** `flush` at :8585 pumps `ceil(taps/hop)=64` zero-input
   `process_hop` calls (with `self.use_cuda`), collects each returned hop, resizes to
   exactly `taps`, then resets. Test :15615 green (13.92 s); red under
   `ABRAS_SABOTAGE_FLUSH_DRAIN_ONLY=1` (tail sample 0 mismatch, EXIT=101). The
   predecessor WIP pumped and discarded the outputs — a real bug the test caught.
7. **`derive_effective_radius_m` breaks on AES69 azimuth [0°, 360°) —
   `plus.rs:1084-1086`.** `az_deg.abs().min(180.0)` maps the entire right semicircle
   (180°, 360°] — including the right-ear 270° node — to 180°, where `sin = 0`, so those
   measurements are discarded. For rear-left angles (90°, 180°) `theta_rad` uses
   `min(|az|, 90°)`: at 120° it feeds 90° instead of Woodworth's 180°−120° = 60°, so a
   grid whose most-lateral node sits at 105–120° derives a head radius 10–26 % low
   (inversion `r = itd·c/(θ+sin θ)` at :1115). Fix: fold with
   `w = az.rem_euclid(360); off = w.min(360 − w); theta = off.min(180 − off)` and
   `lateral = sin(theta)`; keep the |el| ≤ 20° gate. Tests: synthetic 270°/300° nodes
   must participate, 120° must use θ = 60°, old code red. Owner: `plus-audit`.
   **Status: fixed, verified red→green (09:25).** `derive_effective_radius_m`:1046 folds
   `w=az.rem_euclid(360)`, `off=min(w,360-w)`, `theta=min(off,180-off)`, `lateral=sin`;
   the |el|≤20° gate is kept. 270°/300°/120° + synthetic-ITD tests green; all four red
   under `ABRAS_SABOTAGE_SOFA_RADIUS=1` (EXIT=101).
8. **15+ sabotage hooks read `std::env` on live paths without caching — hot-path getenv
   in the PipeWire RT callback.** `plus.rs:5061` (`ABRAS_SABOTAGE_HPTF_BYPASS`, every
   `HptfStage::process`), `pipeline.rs:1303` (`ABRAS_SABOTAGE_OBJECT_HOA_SIGN`, per object
   per STFT hop), `plus.rs:7944-8019` (11 helpers — prefold/stamp/pump/fresh-pose/
   confidence/recenter/submit-fail/latency/measured-none/room-decoder-drop/
   room-tail-pre-delay — hit on every `OpenTrackPump::pump_at`), plus raw `is_some()`
   reads at `plus.rs:1049` (SOFA radius), `room.rs:1994` (`FDTD_ZERO_PREV`),
   `room.rs:5259` (`FDTD_OLD_STITCH`), `room.rs:6261` (`LATE_BUS_CACHE_RETAIN`). The
   correct pattern already exists at `room.rs:5714-5730`: `#[cfg(test)]` + per-function
   `OnceLock` + explicit `1`/`true` only (`room.rs:5755`), and `pipeline::sabotage`
   (pipeline.rs:810-820) compiles the leg out of release. Fix: unit-test-only hooks →
   that pattern. Integration-test hooks (`room.rs` ones used by
   `tests/room_bass_contract.rs`, which links the library without `cfg(test)`) cannot be
   `#[cfg(test)]`-gated: use an always-compiled per-function `OnceLock` with the same
   explicit-value predicate, and document why. `is_some()` → explicit-value also fixes a
   latent matrix hazard (`ABRAS_SABOTAGE_X=0` currently enables plus.rs/pipeline.rs legs).
   Owners: `plus-audit` (plus.rs), `dsp-pipeline` (pipeline.rs), `room-bass` (room.rs).
   **Status: fixed in pipeline.rs and room.rs and independently audited; plus.rs in flight
   (plus-audit).** Gate-sweep legs 107-123: the `=0` negative matrix is green —
   ZERO_PREV/OLD_STITCH/CACHE_RETAIN/HPTP/PCM_PLAYBACK/BYPASS_ENGINE_ONLY are all disabled
   by `0`; `OBJECT_HOA_SIGN=1` reds pipeline.rs:5448 with the release twin compiled out
   (pipeline.rs:807-810/:830-836, call :1348); 33 converted vars exported as `0` at once
   leave hptf ripple+bump, room_bass_contract 2/2 (40.36 s) and the pipeline HOA test green
   (zero reds); room.rs:9114 pins the explicit-affirmative predicate (None/""/0/false/no/
   " 1" disabled; 1/true enabled). Boundary recorded, not counted: the all-zero guarantee
   does NOT yet hold for older presence-sensitive hooks outside this audit's scope —
   loudness.rs:176, mesh_io.rs:284, burst3d.rs:423/:704/:784/:795, profile_bundle.rs:
   431-440 (9 flags), scan.rs:3752, dng.rs:1119/:1231/:1387/:1699, tracking.rs:597,
   bem.rs:1018 (any non-empty except exact "0"); they would fire if a matrix exported every
   flag as 0. Converting them is queued for the bughunt loop, not the release freeze (the
   freeze gates run with a clean env). GFDN_SCRATCH, EAR_GRAFT, ITD_ONE_SIDED and the scan
   SKIP/PRIVACY/SCALE/MEDIAN/CLEAR hooks are value-scoped and 0-safe.
   **Status pipewire (09:20):** pipewire-hooks converted 11 hooks — run.rs
   `BYPASS_ENGINE_ONLY`/`PCM_PLAYBACK`/`TRACKED_ZERO_BUS`/`POSE_SUBMIT_FAIL`, main.rs
   `BUNDLE_LAYOUT`/`PLY_REFUSE`, ipc.rs `TRACKING_TELEMETRY`/`TRACKING_READY`/
   `TRACKING_TCP_REFUSE`/`TRACKING_ENDPOINT_RAW`/`PCM_FEED` — each per-process
   `OnceLock` + explicit `1`/`true`; matrix unset and `=0` green, `=1` exit 101 for every
   leg except POSE_SUBMIT_FAIL (by design: `=1` is the injected green leg; a missed switch
   would red the clean branch). Full suite unset EXIT=0 (lib 105/0/1, main 7/0, cli 19/0,
   ipc_socket 7/0), clippy `--all-targets` EXIT=0, rustfmt EXIT=0. cfg policy: ipc.rs
   helpers `#[cfg(test)]` (unit-test consumers only), run.rs test helpers inside the test
   module, main.rs helpers always compiled (tests/cli.rs spawns the binary without
   `cfg(test)`), all documented at the helpers. config.rs still holds 13 old-pattern
   boolean hooks (incl. the shared `TRACKING_TCP_REFUSE` name at config.rs:112) — the
   all-flags-`=0` crate suite is EXIT=101 at config.rs:1602 until they are converted;
   assigned to pipewire-hooks under whole-crate ownership, ROOM_JSON staying value-typed;
   gate-sweep independently audits the three converted files. Gate-sweep legs 124-127
   refreshed the pipewire pair on post-09:09 run.rs (sha 31783c73): PCM=0 green / `=1` red
   run.rs:3611 "delivered audio claims the sink"; BYPASS=0 green / `=1` red run.rs:2314
   (left 48 vs right 80).
   **Independent audit (gate-sweep, 09:37): ACCEPTED.** All 13 helpers read env once per
   process inside `static OnceLock` + `get_or_init`; 11 booleans use exactly
   `matches!(value, Some("1") | Some("true"))`; WIRE_KEY is a value hook and is inert
   under all-zero (no state key is named "0"); repo-wide rg found no tests/scripts/CI
   consumer of any `cfg(test)`-gated var, and the only outside hit is the always-compiled
   BUNDLE_LAYOUT (tests/cli.rs:740); no raw sabotage read remains on a live path (the only
   production reads are PIPEWIRE/XDG runtime dirs). POSE_SUBMIT_FAIL legs 128/129: green
   at `=1` (1.60 s) and `=0` (1.58 s) — green at `=1` requires both run.rs:3066 and core
   plus.rs:9647, so a dead hook reds it; leg 130 `WIRE_KEY=tracking` reds
   ipc_socket.rs:232 (left Null vs right false), proving that hook is live in integration
   builds. One doc-only finding (WIRE_KEY always-compiled rationale missing at
   ipc.rs:960-962) routed to pipewire-hooks. Premise correction from the lane: the
   documented in-repo red leg is the unit test `every_state_key_crosses_the_wire...`
   (ipc.rs:2858), not tests/ipc_socket.rs (which never sets the var); leg 130 only
   observes the externally-set var because the hook is always compiled. The accurate
   doc line was written instead of the suggested one.
9. **Dry Studio/Cinema heights get no early reflections or FDN — `plus.rs:1919-1961`.**
   With `externalize > 0` and no 3D room, `add_channel_reflections` (:1920) and
   `use_fdn_velvet` (:1960) iterate `0..LEGACY_SLOTS` (12), while the hybrid room and the
   other steps (1, 5, 7, 7b) iterate `0..slot_count` (18). For 7.1.4/9.1.6 the six height
   channels therefore receive no reflections and no FDN while the lower layer does.
   Decide from intent: extend the loops to the height set, or document dry BS.1116 as
   lower-layer-only and pin it. Owner: `plus-audit`. **Status: fixed, verified red→green
   (09:25).** `dry_slots` :1953 covers the full slot set for both the reflection and FDN
   loops; the six height slots take the generic BS.1116 center tap set (documented at
   `itu_bs1116_reflections`). Test :10078 green (2.42 s); red under
   `ABRAS_SABOTAGE_DRY_LEGACY_SLOTS=1` ("height slot 12 gets no dry reflection energy").
   The predecessor test was false-green until the new `normalized_shape_delta` helper
   (:10059) removed the step-5 Parseval gain masking.
10. **Redundant 4095-point pass in CPU `full_aligned_upola` NTT — `plus.rs:6262-6295`.**
    The general OLA loop updates `ntt_ov_l/r[j]`, then `if full_aligned_upola` rewrites
    the same range in a second loop. Correctness unaffected; restructure as
    `if full_aligned_upola { ... } else { ... }`. Owner: `plus-audit`. **Status: fixed
    (09:25).** The full-aligned branch is hoisted out of the per-sample loop and the
    general OLA loop is the else-branch; behavior unchanged, all NUPOLA/NTT tests green
    inside the plus:: suite; clippy and rustfmt EXIT=0.

### Independent audit #3 — CLI/showcase (2026-12-01, third pass)

Findings against README and `abras-scan`; the lead confirmed each site.

11. **The scan showcase sells BEM meshing, not the anthropometry → top-6 HUTUBS → A/B
    flow.** README `## Acoustic scan` and scan_main.rs:1-17 present `abras-scan` as
    "smartphone photos → watertight OBJ for FMM-BEM"; the HUTUBS ranking is one clause
    inside the long State paragraph (README:614), and the working flow
    (photogrammetry → anthropometry → top-6 list → A/B in GUI Live Test) is not the
    headline. The CLI also cannot dump the top-6: `table.rank(&profile, ..., 6)` prints
    six candidates (scan_main.rs:682-688) but `--sofa-out` (:690) writes only
    `hits.first()`. Needed: `--top-k K` (default 6) + `--sofa-out-dir DIR` writing K
    ITD-rescaled SOFAs, so the A/B flow is reachable without the GUI; README and the
    scan_main.rs header re-fronted on the actual flow. Owners: lead (README),
    `scan-cli` (CLI). **Status: fixed and verified (scan-cli final report 08:46).** Flags
    `--sofa-out-dir` :226, `--top-k` :237 (default 6, 1..=96, `parse_top_k` :346); rank
    limit :738; export :762-787 writes `ppNN_matched.sofa` per ranked hit; `--sofa-out`
    remains top-1. Tests :3583 `hutubs_top_k_defaults_to_six_and_range_checks`, :3603
    `...dir_requires_match_hutubs_and_fails_on_missing_csv`, :3635
    `...dir_exports_the_ranked_set` (default 6 writes pp61..pp66; `--top-k 1` only pp61;
    radius identity + x16.2/16.3 rescale within the one-sample bound). Red legs: rank
    forced to 1 (`left: ["pp61_matched.sofa"]`, :3692), flag gates removed (2 failed at
    :3597/:3608). README updated by lead (same wave).
12. **`--match-hutubs` early exit swallows the ear-graft mode — scan_main.rs:1407-1411.**
    `if cli.match_hutubs { run_hutubs_match(cli)?; if cli.dng.is_empty() && cli.burst.is_none()
    { return Ok(()); } }` — `--match-hutubs` with `--left-burst`/`--right-burst` (no
    `--dng`/`--burst`) silently returns at :1410 before `run_ear_graft`. Fix: also require
    `cli.left_burst.is_none() && cli.right_burst.is_none()`. Owner: `scan-cli`.
    **Status: fixed and verified.** Predicate now at :1490-1497; test
    `match_hutubs_with_ear_bursts_falls_through_to_the_graft` :3742 parses a complete
    ear-graft set and asserts `run_ear_graft` is entered (error names `--left-burst`).
    RED on the old predicate (`FAILED 0/1`, panic :3783), GREEN 1/0 after; the lost-WIP
    fixture's `MissingRequiredArgument` is fixed with the 3-row `synthetic_hutubs_csv()`.
13. **Stale AprilTag comments — scan_main.rs:9-10 and scan.rs:5430** say the square-fiducial
    detector "does not decode any tag ID or payload" / works "with no tag ID decode",
    contradicting `apriltag36h11.rs`, which is implemented, wired into
    `detect_square_fiducial_in_image`, and prints `tag36h11 id=…` (the CLI's own
    `AnchorArg::Apriltag3` doc at scan_main.rs:55-58 says it decodes the ID). Fix both
    comments. Owners: `scan-cli` (scan_main.rs), `dsp-pipeline` (scan.rs).
    **Status: fixed.** scan_main.rs:1-31 re-fronted on the real flow (photogrammetry →
    anthropometry → top-K HUTUBS ranking → ITD-rescaled SOFA → GUI Live Test A/B; three
    modes documented); tag claim now "fits the four outer edges and, for tag36h11,
    decodes the tag ID when the payload is readable". scan.rs:5428 was already fixed by
    dsp-pipeline and was verified read-only, untouched. Full scan_main test module 34/0
    TEST-EXIT=0; rustfmt and clippy rc 0 (final run 08:42:35).
14. **Incident — unowned `scan_main.rs` WIP was lost (2026-12-01 ~07:49).** The tree held
    `scan_main.rs` +89/-7 adding `--top-k` / `--sofa-out-dir` (gate-sweep inventory 07:26,
    `hutubs-topk-check.log` 07:23 exit 0). By 07:49 the file was byte-identical to HEAD
    (sha `b8ca1ef7…`, `git diff --quiet` exit 0, mtime 07:49); no stash, nothing staged, so
    git cannot recover the bytes. `dsp-pipeline` answered: it never formatted the file and
    ran only read commands on it; it saw +226/-7 at ~06:5x (so the diff evolved 226→89
    insertions before vanishing), and suspects an external `git restore` or editor rewrite
    between 07:21 and 07:49. `hutubs-tests-run.log` (07:32) names the intended semantics —
    `hutubs_sofa_out_dir_exports_the_ranked_set`,
    `hutubs_sofa_out_dir_requires_match_hutubs_and_fails_on_missing_csv`,
    `hutubs_sofa_resolves_official_and_uncompressed_names`,
    `hutubs_sofa_circumference_path_scales_x16`,
    `hutubs_sofa_self_match_keeps_the_measured_effective_radius`,
    `hutubs_sofa_user_width_scales_the_measured_radius`, and
    `match_hutubs_with_ear_bursts_falls_through_to_the_graft` (that last one FAILED at
    scan_main.rs:3660 — clap `MissingRequiredArgument` — so the lost WIP was not green).
    Item 11/12 re-implements the feature and those tests under `scan-cli`; the incident
    reinforces the one-writer rule.
15. **Landmark → MatchProfile investigation (scan-cli, report only — not scheduled).**
    Not possible as the code stands: `triangulate_ear_landmarks` (scan.rs:4709) returns 11
    pinna-local 3D points plus ZNCC scores in that ear burst's camera/world frame;
    `ear_graft_from_cloud` (scan_main.rs:2516-2622) shifts each ear by its own
    `object_centroid`, and `graft_ears_to_skull` places the two independently
    reconstructed ears with fixed HUTUBS `x4`/`x5` offsets and CLI `x1/x2/x3`
    (ear_graft.rs:11-27) — the left/right clouds never share a metric frame.
    `MatchProfile` terms must name HUTUBS CSV columns (anthropometry.rs:336-389);
    `hutubs_profile` maps only `--head-circ-cm` → `x16` (3.0) and `--head-width-cm` →
    `x1` (2.5). None of the 11 landmarks is a head dimension, and `x16` is not derivable
    from pinna landmarks without a head-shape model. Wiring would require (1) a common
    metric frame for both ears (co-registration, or one capture containing both ears plus
    a head-scale anchor) and (2) a landmark→column model. Not scheduled.
- `privacy_masked` e2e — **done (dsp-pipeline final report 07:52).** Test
  `privacy_mask_scrubs_frame_zero_before_sfm` (scan.rs): states the code-defined bytes
  (scrub writes rgb [0,0,0], luma 0.0 inside the sharp-corner quad inset 4%; nothing
  outside changes), then runs the real pipeline three ways (internal scrub, raw caller
  anchor, caller pre-scrubbed frame 0) and asserts A == C bit-for-bit (cams, BA RMS,
  mesh, centroid via `to_bits`) and A != B. Green 1/0 in 20.38 s; sabotage
  `ABRAS_SABOTAGE_PRIVACY_MASK=1` FAILED at scan.rs:7826 (19.84 s). Production hook
  `privacy_mask_skipped()` (one getenv per reconstruction, matching
  `scan_preprocess_skipped`) gates the branch at scan.rs:5512-5516. Anomaly resolved
  honestly: at 160×120 the branch is unobservable (CLAHE tile = width/8 = 20 px equals
  the background-mask margin; no surfel projects into the quad), so the test uses
  320 px width where the branch changes the reconstruction bit-for-bit; the downstream
  effect on real scans rides on CLAHE tile coupling/photometric refinement, not card
  features. Noted, not changed: the scrub is frame-0-only (scan.rs:5499-5502). Suite
  truth: the 900 s run was killed (EXIT=124, no `test result:` line, 50/51 dots); the
  stage3 test reran alone under 1800 s → 1 passed/0 failed in 695.62 s, EXIT=0 — 51/51
  across the two runs, not claimed as one green line.
- Wave 15 task 2 — **done under `cuda-wave15`** (batched graph path, batch 16-64,
  offline-only with the measured latency caveat; core integration change list issued).
- Six live-GPU legs blocked by operator VRAM (roadmap archive 4453/:4469/:4480).
- Wave B optimizer targets: O1 whole-file `fs::read` (main.rs:2747/:3536/:3749); O5 per-frame
  redundant bed copies; plus.rs sabotage-env reads not cached (plus.rs:7945-7978).
- XTC transaural crosstalk cancellation — user spec recorded, low priority, not started.
- **`abras-scan` real-capture blocker (recorded 09:48, unassigned).** PNG EXIF lives only in
  a tEXt `Raw profile type exif` chunk and is not decoded (dng.rs:1494-1522 → fallback
  fx=fy=0.9×max = 7344 vs true 5400, +36 %). The `--card-corners` four-side straight-edge
  gate is a global 0.25×max|∇| threshold; on the real Z Fold5 card frames the bottom edge's
  strongest derivative is 0.0855 (left) / 0.0844 (right) vs thresholds 0.1055 / 0.1525, so
  the bottom side never passes (0/200 samples) even with reference-grade seeds ≤4 px.
  Also: candidate ranking can lock an 85×133 px background quad at 50 MP. **Assigned to
  `scan-realdata` 09:55** (owner of scan.rs/dng.rs for this fix): per-side adaptive
  threshold + per-side TLS/RANSAC (drop >1 px outliers) + auto-candidate size sanity
  (reject longest side <10 % of the long side) in scan.rs; PNG tEXt raw-EXIF decode
  before the fallback in dng.rs (no scan_main.rs edits; --fx/--fy is a follow-up).
  Pre-fix-red synthetic-fixture tests only — the personal captures stay local and out of
  the repo; rebuild the binary and re-run both card frames. Already-fixed claims that must
  NOT be re-fixed (verified in this tree, from the lane's part 3): no SABOTAGE(item9) in
  scan.rs (adjacent-view chaining :5622-5628), TSDF res clamps to cbrt(MAX_TSDF_VOXELS)
  not 48 (scan_main.rs:504-506), `metric_scale_from_card_homography` returns the full
  CardPose (:503-580) with the contact-patch scale implemented (:634, used :5866, legacy
  median ratio only behind `ABRAS_SABOTAGE_SCAN_SCALE_RATIO`), and `sample_quad_edges`
  already uses a signed derivative with polarity vote/retry (:3058-3161) — the remaining
  defect is the global threshold. Stale-binary caveat: every report number is from
  `target/debug/abras-scan` (07:33; scan.rs 08:02 and scan_main.rs 08:42 are newer);
  rebuild before acting.

### Independent audit #4 — operator-trusted report (2026-12-01, 10:20)

Operator note with the report: "you can trust this report." Recorded without re-litigating;
each fix still needs its own red→green evidence. Dispatched 10:22-10:30 (F1/F2/F3/F6/F8-F12/
F14-F16) and queued (F7/F13) with no free slot; the queue is folded into the bughunt loop.

**High.**
1. `crates/abras-core/src/sofa.rs:1293-1312` — HDF5 Filter Pipeline v2 entries with id ≥ 256
   are parsed in the wrong order (name skipped before Flags/cd_nelmts), so n/client_data read
   from the name and every later filter misaligns. Correct order (HDF5 3.0 IV.A.2.l /
   H5O__pline_decode): id u16; if id≥256 name_len u16; flags u16; cd_nelmts u16; name;
   client_data. → `gate-sweep` 10:22; **done 10:57** (detail in the 10:12 wave block).
2. `crates/abras-core/src/bem.rs:1888-1898` — edge-flip valence adds +1 to w/x but never
   subtracts 1 from u/v; flips away from regular valence 6 (e.g. (7,7,5,5)→(6,6,6,6) scores
   before 4 / after 2 instead of 0). → `bem-fmm` (unit-test both example cases).
3. `crates/abras-cli/src/main.rs:1892-1914, 3811-3817` (pipeline.rs:1602-1605) —
   `--bridge-render --head-mesh scan.ply` dispatches `bridge_render_files` before
   `prepare_head_mesh` converts .ply→.obj, so it always fails to parse. → `scan-cli`.
   **Done 11:10** (`bridge_render_with_staged_head` + premise-then-dispatch test; red→green).
4. `crates/abras-core/src/pipeline.rs:1550-1612` — `render_file` spawns the ffmpeg decoder and
   encoder sink before `resolve_room_spec`, `TriangleMesh::from_obj_file` and the HOA7 decoder
   are validated; invalid inputs abort after child processes/output exist. → `spec-audit`
   10:30 (after its D1/D3/D5 close-out; reorder + no-child/no-output discriminator).
   **Done 11:06** (ENCODERS_SPAWNED 1→0; pipeline 48/0/1; close-out in the wave block).
5. `crates/abras-core/src/stages.rs:247-252, 743-750` — when output rate ≠ work_rate and the
   dither is in-app-only, `in_app_quantize` is false and ffmpeg dither is forced "none", so
   16-bit export truncates undithered. Needs an ffmpeg fallback dither or a clean refusal. →
   `spec-audit` 10:30 (documented fallback mapping or named refusal, with a red→green test).
   **Done 11:06** (S16 f_weighted / S24 triangular; stages 26/0; close-out in the wave block).
6. `crates/abras-pipewire/src/ipc.rs:1345-1356` — overlong-line handler replies and clears
   `pending` without discarding to '\n'; the next read frames the tail as a new request. →
   `pipewire-hooks` (after D11; discard-until-newline + framing test).
7. `crates/abras-cuda/kernels/ozaki2_optimal_q.cu:815`,
   `ozaki2_blackwell_mma.cu:1084` — u128→f64 CRT epilogue computes
   `__dadd_rn(__dmul_rn((double)hi, 2^64), (double)lo)`, double-rounding up to 1 ULP vs
   Rust's single `u128 as f64` (audit's python3 example: hi=0x20000000000001, lo=1 →
   3.689e19 absolute discrepancy). Needs top-53-bit normalization + sticky RNE and a
   bit-exact parity test over 128-bit inputs. → `gate-sweep` 10:58 (after F1/F15), no
   longer queued. **Status 11:50:** implemented with a bit-exact parity test
   `u128_to_f64_epilogue_matches_a_single_round_to_nearest_even`; LEG UNSET 1/0 EXIT 0
   in 13.02 s, LEG ONE red EXIT 101 at lib.rs:8328 (probe hi=0x0020000000000001,
   lo=1 → device 0x4740000000000000 vs correctly rounded 0x4740000000000001), LEG ZERO
   hit EXIT 124 on the build lock and must be rerun before the leg counts.

**Medium.**
8. `bem.rs:2895-2913` — FMM dual-tree MAC uses `ns.radius/dist < theta` and ignores the
   target cluster radius; use `(ns.radius + nt.radius)/dist < theta` and re-check the
   degree/theta accuracy sweep. → `bem-fmm`.
9. `bem.rs:2800/:3388/:3526` — `clippy::needless_range_loop` ×3 blocks the workspace
   `-D warnings` gate. → `bem-fmm`.
10. `pipewire/run.rs:605-619, 673-677` — `pose_apply_error` set while tracking is disabled is
    never cleared on the enabled transition and wins over renderer/submit errors in
    `PoseTelemetry.last_error`. → `pipewire-hooks`.
11. `pipewire/run.rs:1152-1215` — `read_views` copies F32P/F64P/F32/F64 samples without
    filtering NaN/Inf into IIR meter/filter state. → `pipewire-hooks`.
12. `pipewire/main.rs:309-321`, `config.rs:937-941` — `prepare_head_mesh` writes the staged
    .obj non-exclusively and overwrites `config.head_mesh` with the transient temp path
    (summaries print /tmp instead of the .ply). → `pipewire-hooks`.
13. `cuda/kernels/fdn_bins.cu:76-79, 151-156, 177-182, 192-193` — plain `+ - *` under
    `--fmad=false` while sibling kernels use explicit `__d*_rn`; `lib.rs:259-264` sets
    `ieee_div_sqrt: true` and `blackwell.rs:1440-1454` waives DFMA only for
    `fdtd_3d_srl_step`. Verify SASS policy and convert to `_rn` intrinsics. → `gate-sweep`
    10:58 (after F7).
14. `room/fdn/gfdn.rs:589-599` + `train.rs:1442-1446` use `denom = N'√N' − 1` (arXiv:2508.06686v1
    Sec. IV-C2 verbatim) while `diff.rs:648-650` (Eurasip2025) uses `nf(√nf − 1)`; the
    EURASIP primary text was not fetched, so which is right for that named model is open.
    `train.rs:1034-1055` pads non-hop-aligned IRs to the next hop multiple (hop=frame/2)
    while `gfdn.rs:784` computes `1+(len−frame)/hop` and drops the trailing partial frames;
    power-of-two test IRs mask it. → `room-bass` after the stitch fix (deep-fetch the
    EURASIP paper; add a non-hop-aligned IR discriminator).

**Low / spec-divergence.**
15. Presence-sensitive sabotage gates (`=0`/empty enables): `cli/main.rs:1285, 1304, 1323,
    1345, 1364, 1381` (`is_none()`) plus the rg sites `:1786/:2070/:2968/:3189/:3724/:4500/
    :4620` → `scan-cli` (folds into D5); `core/loudness.rs:176` and `core/tracking.rs:597`
    (`is_some()`, inconsistent with tracking.rs:586-590 which requires `"1"`) → `gate-sweep`
    10:22. The audit also observed live edits in `cuda/src/lib.rs` (spec-audit's D1 region).
    **Lead extension (10:43):** `scan.rs`/`dng.rs` carry 11 more presence-sensitive hooks —
    dng.rs:1119, :1231, :1387, :1779; scan.rs:3820, :3887, :3896, :5612, :5949, :6372,
    :9300 — several `is_none()` so `=0`/empty enables them. Assigned to `scan-realdata`
    after the card fix, with the per-hook unset/`=0`/`=1` matrix. The loudness/tracking part
    is **done 10:57** (cached 1/true + false twins; =1 reds loudness.rs:726 and
    tracking.rs:2091; matrix in the wave block).
16. `room.rs:1818-1958, 5301-5345` — analytical BTM edge diffraction: the core Svensson
    `EDbetaoverml` factor matches; N_SEG=48 quadrature (:1869), `.max(0.08)` singularity
    floor (:1948), `.clamp(-0.08, 0.08)` (:1955), cylindrical frame/θ clamps without
    second-face orientation (:1867, :1930-1931) and the 0.35 blend (:5343-5344) are tuning
    heuristics. → `room-bass`: classify justified vs arbitrary, fix only real deviations, no
    cosmetic edits.

**Report's verified-clean sections:** `localization.rs:628-657` gammatone band level matches
robaru/bayesian_listener's `√(mean(max(x,0)))`; gfdn/train sparsity loss matches arXiv
Eq. 20; blackwell/ozaki2 CRT moduli and `round_ties_even` match except F7's epilogue.

### Spec-conformance audit (2026-12-01, read-only lane `spec-audit`)

Independent read of HEAD `e19094c` + dirty tree; in-flight files snapshotted, not failed
(plus.rs 09:16, bem.rs 11-30, pipewire 09:09). Report was delivered inline (the harness
blocks subagent report-file writes); evidence logs under `target/agent-logs/spec-audit/`.

**PASS.** Audit #1.3 subnormals (`blackwell::tests` 15/0/1); #1.4 prominence (31/0, red
30/1 rc 101); #2.8 for pipeline/room/plus owners; #3.11 `--top-k`/`--sofa-out-dir`
(scan bin 34/0); #3.12 ear-graft predicate; #3.13 source-side comments (scan.rs:5428 +
scan_main.rs:1-29); room-bass closure (contract 2/2 40.61 s, ZERO_PREV 0/2 rc 101);
privacy-masked e2e (1/0, 20.10 s); dsp-pipeline (pipeline 46/0+1i, batch 28/0, dsp 4/0);
tracking 30/0 and `angle_to` (tracking.rs:201-205); bridge loader 9/0; CI blockers
sofa explicit-ignore/missing-fixture assert and MagLS per-target golden; FMA guard
replicated (ins 798621, fma 0, exempt 2); conformance re-anchor 47/47 rows, 171 anchors;
workspace 1,522/0/38 summed from 48 result lines; verifier 141/160 and 51 bitexact PASS
lines; Lean 62 theorems (25A/37B, 2,764 jobs); scan suite 50/0 in 829.20 s; 14 kernels
across ten arches; 11 presets / 4 themes; NTT constants and log_n≤32; CHIEF 12;
spec §1/§2/§4; no todo!/unimplemented!/FIXME; no silent fixture skips; CUDA pairing 14/14.

**DEFERRED (in-flight).** plus items 5/6/7/9/10 (radius fold visibly at :1085-1103;
room-top red known); bem items 1/2 + FMM gap (bem.rs untouched at audit time);
pipewire run.rs/ipc.rs conversion.

**FAIL (doc-only).** D6 spec doc `:71` "no tag ID, payload, chessboard decode" contradicts
the 587-codeword apriltag36h11 and scan_main.rs:20-24; D7 spec doc `:100` "compiles all
6 .cu kernels" vs 14 in `ALL_CUDA_KERNELS[14]`.

**UNCERTAIN.** D8 README limiter/`810.mka`/v3-FLAC cells have no in-repo log (now
labelled historical in the README); D17 release tag not published (state matches);
freeze clippy/workspace not re-run on one tree.

**Defects D1-D12 (ranked; queued for the bughunt loop unless noted).**
D1 `crates/abras-cuda/src/lib.rs:6040` `ABRAS_SABOTAGE_UPOLA_BATCH_HEAD` raw
`var_os().is_some()` once per batch on the live GPU path (`=0` enables). D2
`crates/abras-gui/src/playback.rs:112-128` pause/seek/rate sabotage hooks raw `is_some()`,
called from production at :806/:834/:891 (`=0` enables). D3 `hptf.rs:1381-1395`
per-call getenv in the live HpTF path (explicit 1 only; no matrix hazard). D4
`mesh_io.rs:284` per-header-line getenv with `is_none()` (`=0` enables; matrix hazard).
D5 matrix-hazard set, cached but `is_some()` semantics: `pipewire/config.rs:46-112`
(now converted by pipewire-hooks), `profile_bundle.rs:431-440`, CLI one-shot gates
(scan_main.rs:398/702/910/922/1042/1315/2217/2835; main.rs:1285/1304/1323/1345/1364/
1381/1786/2070/2968/3189/3724/4500/4620), `pipewire/main.rs:213/:220` (converted),
`gui/ipc.rs:83`. D6/D7 doc fixes (above). D8 README cells (labelled). D9 roadmap drift
(bitexact 52→51 fixed; sofa assert :65→:67 fixed). D10 `bem.rs:1017-1020` cfg(test)
uncached and lenient (any non-empty except "0" enables), `room/fdn/gfdn.rs:426` per-bin
var_os in test builds. **gfdn half done 11:1x:** cfg(test) OnceLock explicit `1`/`true`,
green 0, `ABRAS_SABOTAGE_GFDN_SCRATCH=1` red 101 (room-bass); the bem.rs half lands with
bem-fmm. D11 release.sh packages abras + abras-gui only (abras-scan built but
unshipped; it carries 803 non-exempt FMA in jxl_* dependency symbols, so adding it needs
a scoped guard) — observation, not a false claim. **Fixed 10:56:** abras-scan is now
packaged on Linux and Windows with the guard's per-call `jxl_` scope; all four
discriminators pass (detail in the 10:12 wave block). D12 Android PoseEstimator "Phase 2
identity stub" documented in README:146; no audio-engine impact.

**Assignment status 09:58 (idle slots refilled).** D1 (cuda lib.rs:6040) + D3 (hptf.rs
per-call getenv) + D5 profile_bundle.rs:431-440 → `spec-audit`; D2 (gui playback.rs
pause/seek/rate) + gui/ipc.rs:83 → `gate-sweep`; D4 (mesh_io.rs:284) + the scan_main.rs/
main.rs one-shot gates → `scan-cli`; D10 gfdn.rs:426 → `room-bass` (bem.rs:1017-1020 is
already `bem-fmm`'s while it ports the FMM); D6/D7 docs fixed by the lead 09:58
(`docs/ABRAS_SCAN_FMM_BEM_NTT.md`: tag36h11 payload decode stated, 6→14 kernels in the two
places); D9 and D8 already reconciled. Each conversion keeps the `1` behavior, makes
`0`/empty/false inert, and must show unset/=0 green and =1 red on its consuming test.

**Wave status 12:12 — card-core syntax unblocked, sofa matrix closed.**

- scan.rs `MetricAnchorKind::PaymentCardId1` arm fixed (block opener restored; the arm is
  now `} => detect_payment_card_in_image_with_warp(...)?,` with the trailing comma — scan-realdata).
  `cargo check -p abras-core --lib` rc=0 at 12:07:41; `cargo check -p abras-verify` rc=0 at
  12:11:03 (scan-realdata/card-region-check.log, card-region-verify-check.log). The card-region
  scan test suite is running (card-region-tests-scan.log). All lanes that were waiting on the
  core build are released.
- plus-audit `ABRAS_SABOTAGE_ITD_ONE_SIDED` matrix closed (sofa-itd-one-sided.log): unset 8/8
  green, explicit `=0` 8/8 green, `=1` red (symmetric tail 4.240e-17 equals pre-fix; leading-ear
  peak 12 does not move — 2 contract tests fail as designed), `=true` red, fmt EXIT=0. Cached
  OnceLock explicit 1/true; consumer is the integration contract test (always-compiled leg).
- gate-sweep F13 SASS audits green earlier (all-14-kernel zero-FMA 21.21 s; multi-arch fdn_bins
  15.07 s); its F13/F7 parity legs had failed only on the scan.rs delimiter and are rerunning now.
- Idle lanes refilled: scan-cli (signature reconciliation + CLI/GUI tests), bem-fmm (final suite +
  clippy + report), pipewire-hooks (C4→C6, F6/F10/F11/F12), plus-audit (fmt one-line form + final
  report). Running: gate-sweep (F7/F13), room-bass (F14 close), spec-audit (burst3d hooks).

**gate-sweep F7/F13 report (received; ledger in `target/agent-logs/gate-sweep/`, patch at
`f7-f13-conversion.patch`, 519+/39-).**

- F7: both kernels (`ozaki2_optimal_q.cu`, `ozaki2_blackwell_mma.cu`) now call
  `abras_u128_to_f64_rn(hi, lo)` — top 53 significand bits via `__clzll`+integer shifts, guard
  bit + sticky OR, RNE-even increment, `__longlong_as_double`; integer ops only, no FP/FMA. The
  pre-fix formula survives only as the legacy helper behind `ABRAS_SABOTAGE_U128_F64_LEGACY`
  (cached 1/true). Test `u128_to_f64_epilogue_matches_a_single_round_to_nearest_even` (lib.rs
  :8277): 102 adversarial pairs (13 discriminate) + 101 crafted magnitudes through the production
  `abras_optq_crt_reconstruct_u128_f64`; expected bits = Rust `mag as f64`, compared via
  `u64::from_bits`. Legs fresh-process with `ABRAS_REQUIRE_CUDA_TESTS=1`: unset 0, `=0` 0,
  `=1` 101 at lib.rs:8328 "hi=0x0020000000000001 lo=0x1: device 0x4740000000000000 !=
  correctly rounded 0x4740000000000001" (exact 1-ULP double rounding). Algorithm pre-verified
  against CPython correctly-rounded int→float on 200k pairs, 0 mismatches. Audits: multi_arch
  ozaki2 23.63 s exit 0, multi_arch optimal_q 19.09 s exit 0, all-14 zero-FMA 21.21 s exit 0.
- F13: every FP site in `fdn_bins.cu` explicit `__dmul_rn/__dadd_rn/__dsub_rn`, `cinv` division
  `__ddiv_rn(1.0, den)`. Bit-identity proof: git-HEAD vs post-edit sources compiled
  `--fmad=false -ffp-contract=off -O3 -arch=sm_120a`, one harness (`fdn_run.cu`): MODE=0
  HASH=2b4e769766784e48, MODE=1 HASH=aae7bad6329539df equal pre/post. PTX 0 fma.rn/mad.rn; SASS
  1264 instr, 0 FFMA, 18 DFMA (division microcode, allowed), 0 FMAD/DMAD. multi_arch fdn_bins
  audit 15.07 s exit 0.
- Open finding granted to gate-sweep: CPU reference `blackwell.rs:659`/`:3186` (+ test helper
  :3607) still uses the spliced double-rounding form and is documented "bit-identical to the
  live CUDA" — stale; on adversarial mags ≥ 2^117 CPU vs GPU now differ by 1 ULP (existing core
  parity tests stay green only because K ≤ 300 keeps mag < 2^115). Grant: those three regions
  only, convert to `mag as f64`, show pre-fix red at mag ≥ 2^117 and post-fix green.
- Settings.rs `profile_sabotage` (:2845–2890) granted to gate-sweep after roster confirmation
  (enum `settings.rs:281`, `ALL: [Self; 8]`, diffstat +111/−13, scan-cli's landing).
- gate-sweep's three core parity retries that failed only on the scan.rs delimiter are rerunning
  against the now-green core.

## Audit #5 — DSP/psychoacoustic spec conformance (operator-supplied 12:22, trusted)

The operator's fresh DSP-lane audit: 8 confirmed divergence groups, 17 modules verified clean.
Recording the confirmed bugs verbatim-in-substance and assigning one writer per file.

- **1.1 `unmask.rs` (Critical/High).** (a) FREE_FIELD (:180-183) and MIDDLE_EAR (:185-188) are
  31-entry tables for 20 Hz..20 kHz; AMT `data_glasberg2002.m`/`moore2016` `tfMiddle2007` has 40
  entries (9 low-frequency entries missing/shifted → up to 37.8 dB error at 20 kHz, 22.1 dB at
  16 kHz), and its 10k/12.5k/16k/20k free-field values are [-1.6, 4.9, 2.5, 2.5] dB, not
  [-1.6, -2.5, -5.0, -8.0]; MIDDLE_EAR ends [7.0, 9.2, 10.2, 12.2] dB, not the spec tail.
  (b) `MOORE_2016_INHIB_SIGMA_CAM = 1.8` (:46, gauss_half 13 → ±6.5 Cam) vs spec
  exp(-(0.08g)^2) → sigma = 1/(0.08·√2) ≈ 8.8388 Cam (±18 Cam) — 4.9× too narrow; inhibition
  applied in the instantaneous stage before temporal integration instead of to short-term
  loudness; high-level E ≥ 10^10 N³ branch missing. (c) Sub-threshold E < e_thrq clamps to
  precomputed n_at_thrq (:257, :323-325) instead of evaluating (gE+A)^α − A^α at the live E.
  (d) Compression lookup L_X driven from 0.5-Cam `band_in[src]` instead of InputLevelPerERB,
  and linear fits α = 0.2 + 0.0033(−gdb), A = 4.7568 + 0.21(−gdb),
  e_thrq = 2.31·10^((3.5−0.1gdb)/10)/2.2387 (:195-256).
- **1.2 `room.rs` (High) — hybrid late-tail double decay.** `reduce_native_arrivals_at` (:3944)
  accumulates w = a.energy·air² into hist_bands; `band_energy_envelopes` (:4500) e = √Σh²;
  `band_relative_envelopes` (:4528) (e/max_e).√ → e_rel already −60 dB over the ray-traced band
  RT60. base_l/base_r (:5394-5425) already decay −60 dB over geom.target_rt60_s (plain
  `exp(−6.907755·i/(target_rt60·fs))` path, or ScatteringFdn g_dc = 10^(−3τ/target_rt60) at
  :1696 with 0.55·target blend). :5511-5512 multiplies them → −120 dB at target_rt60, halving
  the effective late-tail RT60 to ≈0.5×target (ControlRoom :809: ~0.125 s instead of 0.25 s).
- **1.3 `room/fdn` sparsity precedence.** `gfdn.rs:606` `let denom = np * np.sqrt() - 1.0;` and
  `train.rs:1442` `let denom = np as f64 * (np as f64).sqrt() - 1.0;` — the colorless-FDN
  (gdalsanto/diff-fdn-colorless, orchidas/DiffGFDN) normalized-Hoyer denominator is
  N′·(√N′ − 1), not N′·√N′ − 1. Numeric: N′=4 → 7.0 vs 4.0 (loss/grad 0.571×); N′=8 →
  21.6274 vs 14.6274 (0.676×).
- **1.4 `externalization.rs`.** (a) MI (:306-312) unweighted 0.5(L+R) instead of Eq. 9
  ext_binaural_weight (affects cue_errors.mi, cue_ratings[6], WTA/MTA/LTA). (b) Broadband
  normalized cross-correlation IC (:314-316, :622-643) with JND 0.0 instead of
  baumgartner2017_iacc 1-ERB gammatone IACC. (c) Per-cue Fig. 3a sensitivities (:86
  EXT_SENSITIVITY) instead of AMT joint WSM weights S = [0.20029, 0.51084]. (d) li2020
  (:1337-1376, :1449-1462) sg_deviation/ild_deviation omit the 1 dB JND gate and
  ild_tsd_deviation differs from li2020.m.
- **1.5 `magls.rs`.** (a) `one_octave_smooth_power` (:469-496) uniform sample weights over
  geometrically-spaced lower anchors but 600 Hz-capped upper anchors → upper frequencies
  overweighted vs Tylka 2017 log-frequency smoothing. (b) two per-anchor weighted LS passes
  instead of Berebi ICASSP 2025 joint optimization. (c) `Continuation::Solver` (:1064-1067)
  drops notch_l/notch_r when FromSolver + notch_mask active.
- **1.6 `hoa.rs:427-448`.** `hold_sh_taper_weights` docstring names Hold et al. ICASSP 2019
  (getTaperWin.m half-Hann over upper orders) but computes Zotter–Frank max-r_E Legendre
  P_n(cos(137.9°/(N+1.51))) floored .max(0.05), α-blended, Σ(2n+1)w_n² = (N+1)².
- **1.7 `stn.rs:34-36, :405-427`.** Stage 2 uses β = (0.7, 0.8) instead of spec (0.75, 0.85);
  n1 = 4096·sr_scale (85.3 ms at 48 kHz) vs arXiv:2210.14041v2 §3.2 L = 8192 (Stage 1,
  185 ms at 44.1 kHz) / 512 (Stage 2, 11 ms). Perfect reconstruction S_s+S_t+S_n ≡ 1 holds.
- **1.8 Minor.** `room/decay.rs:488-490` Lundeby `.unwrap_or(0)` resets the regression start to
  0 instead of idx_max when SNR < 30 dB. `upmix.rs:396-418` PAE decomposition combines a
  Wishart-debiased primary fraction with ±j quadrature residual rotation and per-bin Parseval
  rescale — distinct from He 2014/2015 `AS.m` (a = x − p) and Song 2025 analytical APES circle
  minimization, while conserving bin energy. `room.rs:1936-1958, :5343` BTM diffraction
  discretizes with `(cosh(νη)−cos(νφ)).max(0.08)`, `(−ν/4π)β(dz·d_dir/(ml))` clamped
  ±0.08, mix 0.35, omitting Svensson EDwedge1st_ir.m's analytic apex integral. `enhance.rs:355,
  :552` doc says −24 dB existing-harmonic threshold, code tests 0.08·target_amp (−21.94 dB).
  `limiter.rs:328-355, :726` BoxcarSmoother splits w = ramp+1 into ceil(w/2)/w−l1+1 instead of
  Luff 0.5822419 box / √gain two-stage shaping (lookahead sliding-min still prevents
  overshoot).

**Verified clean (no action):** dsp.rs/vendored C reference, atmosphere.rs, loudness.rs, tp.rs, pcm.rs,
hptf.rs, pchip.rs, fft.rs (dpss/roex/min-phase), room/datasets.rs, room/fdn modal/subband/diff/
linalg (except 1.3), BiMagLs ear-align/crossfade + Bark-warped all-pass, scattering.rs,
plus.rs, room.rs FDTD RLC/U paraunitary/g_dc, bem.rs (G/CHIEF/ACA/adjoint), transducer.rs,
cochlea.rs/zbc.rs (BEZ2018), localization.rs (bayesian_listener), enhance.rs HWR-FEXP1 core,
limiter ADAA2/meter floor, sofa/hrtf_dataset/abras-pan/tracking.

**Owners (one writer per file):** 1.1 unmask.rs → plus-audit; 1.4 externalization.rs →
bem-fmm; 1.5 magls.rs + 1.6 hoa.rs → scan-realdata; 1.2 room.rs + 1.3 room/fdn + 1.8a decay.rs
+ 1.8c room BTM → room-bass; 1.7 stn.rs + 1.8b enhance.rs → scan-cli (after card CLI/GUI);
1.8d limiter.rs + 1.8e upmix.rs → spec-audit (after burst3d). Every fix: nearest-spec rework +
test updates, sabotage-red evidence for new non-trivial invariants, fmt/clippy on touched
files, report with numbers.

Dispatched 12:24 to all six lanes (three idle slots + three queued behind current closes).
Fixes are to be recorded here as they land, with the before/after numbers each lane reports.

**Audit 1.3 verified by the lead against both primary references (12:31).** The operator's
`orchidas/DiffGFDN` reference at `src/diff_gfdn/colorless_fdn/losses.py:16-17` is
`-(sum(|A|) - N*sqrt(N)) / (N*(sqrt(N)-1))`, and `gdalsanto/diff-fdn-colorless/losses.py:28`
is `-(torch.sum(torch.abs(A)) - N*np.sqrt(N))/(N*(np.sqrt(N)-1))` — both parenthesized, i.e.
denominator N′·(√N′−1); identity → 1, Hadamard-scaled (±1/√N) → 0. room-bass's initial
refutation cited the paper's printed Eq. 20 (`N′√N′ − 1`); the reference implementations the
code ports use the parenthesized form, and the unparenthesized form does not bound identity
to 1, so the audit finding stands. The fix must also correct gfdn.rs's Eq. (20) doc comment
and re-pin its test (identity = 1 for N′=4, not 4/7).

**plus-audit FINAL lane report (12:32), recorded.** All audit-#2 items 5–10 closed: LFE
priming, late-HOA flush tail, Woodworth azimuth folding, sabotage-flag conversion, dry height
slots, NTT restructure. Room-top absolute gate replaced by the routing invariant
`plus::tests::room_top_speakers_route_like_their_bed_channels_and_leave_the_bed_bit_identical`:
old gate red 1.687e-6 at plus.rs:11132 (pre-routing sha 4074cb4d…); new gate measured 12
height/bed late ratios 0.23–1.11, threshold 0.1..=10 stated in the comment. Green EXIT=0
(140.60 s); `ABRAS_SABOTAGE_ROOM_HEIGHT_INJECTION_BYPASS=1` red EXIT=101 (129.80 s) at
plus.rs:11192 "height 12 is not routed like bed 0: height/bed late = 2.832e-3"; restore green
EXIT=0 (129.73 s). late_hoa 17/0/3 EXIT=0 20.84 s (earlier red = concurrent-build timing
flake). fmt --all EXIT=0; clippy core lib+tests -D warnings EXIT=0. Final plus.rs sha256
b3b7f7a9…da60, 655025 B, mtime 11:12:19; room.rs untouched; probe residue rg EXIT=1. Note:
HEAD 0ff1c37 captured plus-audit's temporary bed probe; the working tree reverts it.
SOFA: `ITD_ONE_SIDED` conversion at sofa.rs:341-359 (cached OnceLock, always compiled,
explicit 1/true); matrix unset 8/8 green, =0 8/8 green, =1 and =true red EXIT=101 on the two
intended legs (contract :760 tail 4.240e-17 equal; :730 peak 12 not moved); fmt/clippy 0.
Final sofa.rs sha256 12b8de31…f276de, 176080 B, mtime 12:01:30 (carries gate-sweep's
pre-existing SOFA_FILTER_V2_ORDER helper diff — untouched by plus-audit). plus-audit now
starts audit #5 item 1.1 (unmask.rs).

**Lane gates 12:33.** bem-fmm final: `bem::` suite 48 passed/0 failed/4 ignored EXIT=0 (160.14 s),
clippy EXIT=0, fmt EXIT=0; FMM degrees 3: 2.740e-4/2.962e-4/8.071e-4, degree 6:
6.639e-6/7.013e-6/8.585e-6; θ sweep 4.051e-5 → 2.962e-4 → 1.636e-3 monotone. scan-realdata card
core verified: `abras-verify --group scan` 5 passed/0 failed/0 skipped — the renamed check
"ISO/IEC 7810 ID-1 payment card metric anchor + privacy mask" H/V scale err 1.36e-20 m/px (0%
corner bias), ISO 7816-2 chip + PAN/CVV mask active; `payment_card_regions_share_one_geometry`
and `card_region_display_names_the_regional_standards` green; scan:: suite 56/56 in 502.95 s.
gate-sweep settings.rs =1 leg: 39 passed/1 failed EXIT=101 with the intended consumer
`engine_pages_stay_separated_across_a_3d_profile_round_trip` failing at settings.rs:4151
(`shows_personalization_panel`) — full matrix report pending. both freed lanes
(plus-audit done, bem-fmm, scan-realdata) are now working their audit-#5 assignments.

**Card roster CLI+GUI complete (scan-cli, 12:34), recorded.** Landed contract order is
`(..., vertical_layout, region, Some(CardIntrinsics), warp_prior)` for
`detect_payment_card_in_image_with_warp` and `calibrate_card_from_coarse_corners`; both CLI
call sites match the landed order (contract text had the two swapped). Gates: `cargo test -p
abras-cli` exit 0 (93 abras + 37 abras-scan with +2 new + 11 integration); `cargo test -p
abras-gui settings` 40 passed/0 failed/115 filtered (rerun after gate-sweep's 12:20:59
profile_sabotage landing); `scan_anchor_roster_lists_every_payment_card_in_stable_order` and
`scan_args_mirror_the_scan_cli` green; rustfmt --check exit 0 on all three files; scoped
clippy abras-cli 19.50 s exit 0 and abras-gui 3m44s exit 0 (both post-landing). `--card-corners`
gates on `is_payment_card()` at both GUI sites; CLI startup rejects it for fiducials naming
russian-card/us-card/eu-card horizontal+vertical; parse matrix accepts all six and rejects
apriltag3. Six-name mapping → (CardRegion, vertical_layout) → PaymentCardId1 correct;
`visa-card` rejected. `ScanAnchor::ALL` [Self; 8] stable order RU h/v, US h/v, EU h/v,
apriltag3, charuco; four new main.rs tooltips. Gaps: no end-to-end card fixture run (roster/
labeling only; core geometry untouched by this lane). scan-cli proceeds to audit #5 1.7
stn.rs + 1.8b enhance.rs.

**GUI metering program (operator report, trusted) — dispatched 12:44.** First part stored
as-is at `docs/handoffs/gui-metering-report-2026-12-01.md` — UNTRACKED working note, must
stay untracked (contains vendor references; never `git add` it). Owner: scan-cli, file
grants `abras-gui/src/{main.rs,widgets.rs,settings.rs}` + `abras-core/src/{meter.rs,
limiter.rs,pipeline.rs}`. Implementation order: (1) scroll/id_salt sync — `id_salt` on the
four ScrollAreas (main.rs:1071/1166/1383/1492), fixed card/history heights, prepend offset
compensation, shared `selected_queue_idx`; (2) atomic `LimiterMeters` (pre-TP, post-TP, GR
dB) + wall-clock PPM2 ballistics (0 ms TP attack, 8.57 dB/s = 24 dB/2.8 s, τ≈1.01 s; Type I
11.76 dB/s; separate `peak_hold_db`, 60 fps display with dt = stable_dt clamp); (3)
`segmented_led_bar` rack: −36..+6 dBTP (no 0 dBFS clamp, +6 visible), 1.5 dB/2 px LEDs,
inverted 0..−12 dB GR bank, draggable ceiling/guard, parameter strip; transfer curve moves
to Options popover. Evidence: builds/tests, ballistic red/green at 20/60/144 fps, sabotage
legs. Brand-free tracked text: replace remaining Signalsmith references in its files with
Luff (2022) citations; user-visible "Punchy (Signalsmith + ADAA2)" → "Punchy (Luff + ADAA2)".
Second part verified against the tree and added to README's "Engineering backlog — verified
2026-12-01" bullet (audio-device absence :42/:56/:469/:739, batch-only SampleTap, DeliveryTarget
grading :474/:602/:634, v7.0 two-burst gap :624/:1249, strict --sofa/--head-mesh and hoa7
conflicts, --sha256/--json/abras-profile/2 present; IPC meter telemetry/correlation, Diff
latency compensation, batch watermark/auto-trim, pre-BEM scorecard, preflight warnings, JSON
stage timings, ballistic/docs verify gates are NOT implemented). Brand sweep done on tracked
docs: patent doc genericized third-party plugin/vendor brand names into generic categories,
README "Luff C¹", roadmap Luff. The legacy product and vendor provenance and the trademark
disclaimer are KEPT (project subject + legal notice),
flagged for operator decision. spec-audit's 1.8d limiter.rs item is folded into scan-cli's
limiter telemetry work.

**spec-audit A+B close-out (12:47), recorded.** A: all four live presence-sensitive burst3d
reads (`ABRAS_SABOTAGE_WRONSKI_INPLACE`, `BURST_FLAT`, `BURST_REFERENCE`, `BURST_SUPPORT`) are
per-flag `#[cfg(test)] OnceLock<bool>` predicates, `matches!(v, Some("1")|Some("true"))`,
`#[cfg(not(test))] false` twins; scan functions stay live, only env reads are cfg(test).
Consumer correction: BURST_FLAT's real consumer is `flat_burst_is_masked_to_nan_depths`
(separate_specular_and_micro_depth -> micro_depth_rect), not the :1993 test. Pre-fix `=0`
reds: wronski :1162 dev 5.437e-1; flat :1904 296/1024 depth NaNs; reference :1301 162/576
pixels; support :1353 border column 0 got 0.3. Post-fix unset/`=0`/`=false` green 4/4, `=1`
red 4/4 rc=101, restore green. B: six lax matrices confirmed as ABRAS_SABOTAGE hooks and
converted in core lib.rs, cuda lib.rs, verify checks.rs (`sabotage_flag_value` helpers +
semantics tests); paired `ABRAS_REQUIRE_CUDA_TESTS` stays lax everywhere. Lax-rule
perturbation red in all three crates (core lib.rs:551, cuda lib.rs:7389, checks.rs:4994);
E2E consumer leg unset 0, `=1` 101 naming bem-matvec, `=false` 0, `=0` 0, restore 0. Gates:
rustfmt `skip_children` rc=0 on the four files; scoped clippy rc=0 zero diagnostics (core
--lib --tests, cuda --lib --tests, verify --features cuda --bin abras-verify). SHAs: burst3d
c23db3d7…ca0b7, core lib.rs 11c16d27…c5f2, cuda lib.rs 2e316234…c9e, checks.rs dc227e6c…a0a8.
spec-audit proceeds to audit #5 item 1.8e (upmix.rs).

**README restructure (operator request, 12:55), done.** Progressive-disclosure funnel added
in English: positioning line, download pointer, three-mode table (Reference / ABRAS+ / ABRAS 3D),
"personalization in four steps" (ID-1 card or AprilTag → HUTUBS top-6 → 10–15-click BALD A/B
→ optional FMM-BEM `.sofa`, numbers verified in cochlea.rs:26/:205, hptf.rs CanalPeakTuner,
README:183 ±0.20 dB DFEQ), formats line (5.1/7.1/7.1.4/9.1.6, OAMD→HOA7, 2.0 PAE), and the
teaser. Six `<details>` spoilers now wrap `## Formal Verification` and the five maths groups
(psychoacoustics; low end + room physics; photogrammetry; convolution/Ozaki-II/CUDA; true
peak/limiting/loudness); tag balance 6/6, all existing measured content preserved verbatim.
Brand-free: no competitor names added; the legacy product and vendor provenance and the disclaimer kept.
**Technical finding in the same report NOT added — verification failed:** claimed
`Upmix2To71Stage`/`EnhanceStage`/`UnmaskStage`/`PvocVirtualBass`/`delayed_dry` have zero hits
repo-wide; pipeline.rs:1864-1937 flushes upmix → dsp → enhancer → unmasker in strict order
with `fed + latency - emitted` tails (upmix.rs:1088, enhance.rs:825, unmask.rs:649), and
stn.rs's STFT stage carries a cross-block `VecDeque` delay. The report describes a different
snapshot; nothing was changed for it.

**scan-cli audit 1.7/1.8b (13:17), recorded.** stn.rs: Stage 1 window 8192·sr_scale (paper
§3.2, 185 ms @44.1 kHz), Stage 2 stays 512·sr_scale; Stage 2 betas now (0.75, 0.85) via
per-stage constructors (`with_stage_thresholds`; `with_thresholds` keeps both-stage
semantics); Stage-1 vertical median clamp 32→64 so the ~500 Hz span survives the larger FFT.
New test asserts window lengths + both beta pairs; fuzzy unity-sum covers both pairs too.
enhance.rs: the audited "−24 dB FEXP1 paper value" is in NO cited source (Moliner DAFx-2020,
Moliner thesis, Mu 2012); the repo spec (`docs/PATENT_CLEAN_MASTERING_SUITE.md:62`) pins
−22 dB, which 0.08·target_amp implements (−21.94 dB). Docstring aligned to −22 dB via a named
constant + helper, with a test whose −24 dB leg fails (ratio 0.07). Verified: `cargo check -p
abras-core --lib` exit 0; hoa_binaural_contract 4/4 (pinned STN latency 9,214→13,310, total
14,846); hoa_binaural_cli 4/4; rustfmt --check exit 0. Outstanding: stn/enhance unit tests +
sabotage-red + clippy, blocked on bem-fmm's externalization.rs (E0689) and plus-audit's
unmask.rs (E0609) cfg(test) WIP; bounded 30 s rebuild loop. scan-cli started GUI metering
stage 1 (scroll/sync).

**room-bass close-out (12:27), recorded.**
- Room-top stitch: measured — raw FDTD receiver late/early (Preview bed 0.280/−5.5 dB, height
  0.210/−6.8 dB; Production bed 0.207/−6.8 dB, height 0.130/−8.9 dB; Preview+ZERO_PREV bed
  0.727/−1.4 dB flat); layer-3 isolation ch0 2.181e-6 → 1.364e-8 vs predicted 4.178e-10
  measured 3.013e-10; ch12 1.616e-6 → 6.902e-9 vs predicted 2.114e-10 measured 1.196e-10;
  both-flag case 25.7 dB above fixed late band, kernel 370×. Documented seam accounts within
  1.4–2.5 dB; no >40 dB loss. Single-flag matrix default FAIL 1.687e-6, ZERO_PREV 1.506e-5,
  OLD_STITCH 8.775e-7, both pass. `room_bass_contract` 2/2 EXIT 0 (41.03 s); routing test EXIT
  0 (124.42 s), ratios 0.229–1.108 — plus.rs:11167 `<TBD>` fill belongs to plus-audit. Probes
  archived under target/agent-logs/room-bass/, tree clean.
- D10 gfdn.rs:426 now cached cfg(test) OnceLock explicit 1/true: unset green EXIT 0, =1 red
  EXIT 101 (10-/11-gfdn logs).
- F14 item 1: diff.rs:649 is correct for EURASIP Eq. (18) = `(N√N − Σ|U|)/(N(√N−1))`;
  new discriminator `sparsity_loss_matches_eurasip_eq18_not_the_gfdn_eq20_denominator`
  green, Eq.(20)-denominator sabotage red, restored green (20-/27-/28-diff-eq18 logs). (This
  does NOT resolve audit #5 item 1.3, which is gfdn.rs/train.rs vs the reference code — see
  above.)
- F14 item 2: shared `stft_layout` in gfdn.rs:785 zero-pads to the next hop multiple, used by
  stft_power + stft_complex_power; new test len 1000/frame 256/hop 128 green, truncating
  sabotage red (6 vs 7 frames), restored green (21-/22-/23-stft-policy logs); EDR 2/2.
- F16 BTM: formula matches Svensson (1999 Eqs. 3–8; 2005 Eqs. 3–5/7); N_SEG=48 quadrature
  ≤0.01 dB below 5 kHz, +0.17 dB (5–10k), +0.45 dB (10–20k) vs 400k-segment reference. The
  `.max(0.08)` floor binds on the desk path (min denom 0.0019 at apex/zone boundary) and
  suppresses 8.7 dB @50–100 Hz to 17.1 dB @10–20 kHz — dominant level choice paired with the
  0.35 blend; removing it is a sound change requiring blend re-tuning, not a bug fix; recorded.
  ±0.08 clamp not binding (peak 0.0399); frame/θ guards not binding; 0.35 blend is tuning.
- Release subset review recorded (release-subset-review.log): C1/C2/C4/C7 → pipewire-hooks;
  C3/C5/C6 queued.

**Pre-freeze blockers from the audit:** (1) land plus.rs and bem.rs, then re-run the full
workspace gate on one tree (the audit compiled mixed plus.rs bytes) — plus.rs's routing
gate is green/sabotage-red/restore-green, bem.rs's FMM + F2/F8/F9 land with its report;
the one-tree gate is the closure step; (2) D1-D5 decided: converted to cached
`1`/`true` predicates with false production twins (D1/D3 spec-audit, D2 gate-sweep, D4/D5
scan-cli), each with unset/`=0` green and `=1` red evidence; the scan.rs/dng.rs residual
presence-sensitive set is scan-realdata's after the card fix, and spec-audit's sweep
classifies anything left; (3) D9 reconciled (done); (4) D8 labelled (done).

## Deferred program (after lanes close)

1. Lean 4 kernel-extraction proof agent (may spawn 2 subagents): prove all new and existing math
   from the Rust kernels, extend the 62-theorem gate.
2. CUDA kernel coverage agent: every pipeline stage must have a kernel for Pascal, Turing, Ampere,
   Ada, Blackwell with per-arch tuning (including Ozaki int8 accumulation to fp64).
3. Bughunt review loop (as many agents as the harness allows) with the operator's fresh-eyes
   prompt; record every fix here.
4. Roadmap/README closure update with measured numbers.

## Operator audio incident — 2026-12-01 13:31

Operator reported live PipeWire sound broken and asked which lane did it ("alsa too").

**Measured state (13:29–13:31):** the live chain is the filter-chain sink 36
`g6_ct_downmix` [Audio/Sink] (module properties: the f64 LADSPA matrix-encoder
plugin, label `matrix_encoder`)
whose output stream is **sink-input #37** `g6_ct_downmix.output` (`media.name = "7.1
MatrixEncoder"`, `node.passive = "true"`, target
`alsa_output.pci-0000_08_00.4.pro-output-1` = sink 73). #37 was **`Mute: yes`** (Corked:
yes as expected for the idle passive chain). Default sink 73 unmuted at 100%; ALSA card 0
(NVidia HDMI, no Master/PCM controls) and card 1 (Starship/Matisse) Master + PCM 100%
`[on]`. So PipeWire chain mute, not an ALSA mixer.

**Restored 13:31 by lead:** `pactl set-sink-input-mute 37 0` → `Mute: no` (verified by
re-read). No `set-sink-input-mute` process still running (`pgrep -f 'sink-input-mute'`).

**Attribution:** all eight lanes were asked at 13:32 to report first thing next turn
whether they ran `pactl`/`wpctl` mutes, `amixer`/`alsactl` changes, or spawned
daemon/test nodes altering live audio (PipeWire or ALSA). `pipewire-hooks` flagged
prime suspect: its D11/C report states the full suite was "run with a pactl
sink-input mute poller". No lane log contains the literal `set-sink-input-mute` (the
poller ran outside the logs). The implicated lane must (a) restore every altered
state, (b) harden the poller to mute only stream ids its own test created after start,
never pre-existing persistent nodes (`node.passive` filter-chain outputs like
`g6_ct_downmix.output`), with an unconditional `trap` restore on EXIT/HUP/INT, and
(c) report the exact command that left #37 muted. Other lanes continue as assigned.

## Audio incident — root cause and remediation (14:03)

**Attribution confirmed by pipewire-hooks (verbatim):** the blanket poller
`( for i in $(seq 1 150); do pactl list sink-inputs short | awk '{print $1}' | while read -r id; do pactl set-sink-input-mute "$id" 1; done; sleep 1; done ) &` ran during the full suite at 13:20:40, 13:21:13, 13:23:50. No before/after id diff, no restore: it muted every stream present, including pre-existing persistent #37 (`g6_ct_downmix.output`, target pro-output-1), and `kill` stopped future muting without reverting. That mute is the 13:29 finding. Hardened harness at target/agent-logs/pipewire-hooks/mute-test-audio.sh: snapshots ids before start, mutes only ids that appear afterwards, `trap unmute_ours EXIT HUP INT TERM`; mock-pactl self-test shows pre-existing id 37 touched 0 times, post-start id 99 muted then restored; `bash -n` 0.

**Why "still deaf" after the 13:31 unmute:** module-stream-restore had persisted the poller's mutes to
`~/.local/state/wireplumber/stream-properties` — 6 `"mute":true` entries (Firefox, Waydroid, mpv,
Helium, Notification role, +1), so every new app stream was created muted. Chain-output entry itself was mute=false after the live unmute.

**Remediation 14:02 (lead):** backed up the DB (`stream-properties.bak-*`), stopped wireplumber,
`sed 's/"mute":true/"mute":false/g'` (6 → 0), started wireplumber. Verified after restart: filter-chain
nodes 36/37 present; default sink `g6_ct_downmix`; #37 unmuted 100 %, target pro-output-1; links
`g6_ct_downmix.output:output_FL/FR → pro-output-1:playback_AUX0/AUX1`; sink node ids renumbered to
6637/6638/6639. Confirmation tone (6 s, 440 Hz) played to sink 36 at 14:03 with the stream at 100 %,
unmuted. Monitor-capture measurements were unreliable (all sinks and even direct-to-hardware plays
read the same −66 dB floor), so audibility rests on operator confirmation, not the monitors.
Remaining suspect if still silent: the filter-chain module's in-daemon DSP state (fixed only by a
pipewire restart) — not yet restarted.

**14:12 second automute report from the operator.** pipewire-hooks had relaunched the C4 suite
under `target/agent-logs/pipewire-hooks/mute-test-audio.sh` (PIDs 1002762 → 1002764 → 1002765),
which mutes every sink-input id appearing after its start, every 0.5 s — so the operator's apps
were automuted as they opened. The suite opens no audio device and makes no sound (lane's own
measured evidence), so no mute is needed at all. Lead terminated the run tree at 14:13; verified
zero live `Mute: yes`, restore-DB mute count 0, #37 unmuted. Instructions to the lane: rerun
`RUSTFLAGS="" cargo test --locked --workspace` with no wrapper and a larger cap; retire or
redesign the helper (mute only sink-inputs whose `application.process.id` is a descendant of the
test process, explicit opt-in, self-test that an unrelated stream stays unmuted); the current
`trap unmute_ours EXIT HUP INT TERM` runs the handler but does not exit the loop on signals — add
an explicit exit.

## Lane updates — 13:35

- scan-cli 1.7/1.8b verified with sabotage: STN Stage 1 N=8192*sr_scale (185 ms @44.1k),
  Stage 2 N=512*sr_scale, Stage 2 betas (0.75,0.85) via with_stage_thresholds (new() keeps
  per-stage defaults; with_thresholds keeps both-stage semantics), Stage-1 vertical median
  clamp 32→64. Sabotage-red: betas reverted → FAILED "Stage 2 transition bounds"; n1=4096 →
  FAILED "Stage 1 window length"; restored green (stn-sabotage-*.log). fuzzy_masks now
  iterates both beta pairs over 1001 points; S_s+S_t+S_n==1 within 1e-15 at (0.7,0.8) and
  (0.75,0.85). enhance: no cited source has −24 dB (Moliner DAFx-2020, thesis, Mu 2012);
  docstring −22 dB via EXISTING_HARMONIC_THRESHOLD_DB (0.08 = −21.94 dB); −24.0 sabotage
  leg red at `!existing_harmonic_is_present(0.07,1.0)`, restored green. STN latency 13,310
  @48 k (was 9,214), HOA binaural total 14,846 (was 10,750); hoa_binaural_contract and
  hoa_binaural_cli pinned assertions updated, both 4/4. Stale citations routed to
  spec-audit: upmix.rs:4491/4575 (9,214), checks.rs:3504 (~8.8 k),
  PATENT_CLEAN_MASTERING_SUITE.md:51/53 (N1=4096, shared betas).
- scan-realdata 1.5(a-c)/1.6 implemented green + sabotage-red: half-sided Hann taper
  `[1,1,1,1,1,0.8536,0.5,0.1464]` (Hold ICASSP 2019 §3.1; spaudiopy
  half_sided_Hann reference; α-blend and diffuse-energy normalisation kept; old max-rE
  Legendre kept as max_re_taper_weights for Legacy only — legacy_decoder_golden bit-exact);
  sabotage ABRAS_SABOTAGE_TAPER_MAXRE=1 red. 1.5(a) log-frequency cell-width weighting
  (trapezoid in log2 f; equal on 8 % grid, corrected on 600 Hz-capped grid);
  ABRAS_SABOTAGE_SMOOTH_UNIFORM=1 red. 1.5(c) Solver notch mask M² in
  nonlinear_magnitude_solve/magnitude_objective/magnitude_gradient (FromSolver passes
  notch_l/notch_r); margin 19.4 dB green, 0.0 dB under ABRAS_SABOTAGE_MASK_UNITY=1. 1.5(b)
  measured two-pass non-convergence: margins 8.3/10.5/13.3/17.9/19.5/19.6 dB at
  1/2/8/32/64/128 passes; masked path iterates Eq. (8) to convergence
  (NotchMaskConfig::max_iterations=64, relative-change stop); contract margin 19.5 dB
  (gate 3→15 dB); masked_solver_converges_past_the_two_pass_round +9.0 dB over two passes.
  magls/hoa unit-module runs executing; workspace checks then lane report.
- spec-audit 1.8e closed as DOCUMENTED DEVIATION, no DSP rework: pae_decompose_bin keeps
  the abras quadrature ambient (exact per-bin Parseval rel err 5.743e-16; |p+a−x|/|x|
  7.596e-1 vs He residual 2.585e-17; ambient |ICC| 0.9796 vs 0.8636; v1 xcorr
  −1.222222e-1 vs +1.111111e-2), He's a=x−p lives in pae_decompose_bin_exact, analytic
  APES (Lu/Liang/Shi 2023) not implemented and not cited; Song 2025 TCE paywalled, not
  cited. Three sabotage legs red (Parseval 7.827e-1; rotation 1.222e-1; residual 7.596e-1),
  restored green. Docs §3.4/line 13/27/80 and upmix.rs header/mode/Pae doc updated.
  limiter.rs fully reverted from dropped 1.8d (SHA 63b84209…), no residue. GUI change list
  routed to scan-cli: main.rs:3840 "APES ambient" → "abras quadrature ambient". Limiter
  reference for scan-cli (verified Signalsmith basics/limiter.h): split =
  round(attackSamples*0.5822419); lengths split+1 and attackSamples−split+1; stages==2
  steady state sqrt(box2(box1(gain²))), sqrtWet=1 on reset. clippy abras-core lib+tests
  --no-deps rc 0 at 13:33:13 (earlier hoa.rs manual_div_ceil / unmask.rs unused_mut were
  transient lane edits, now gone).
- Audio-state: scan-realdata answered NO with evidence (0 pactl/wpctl/amixer/alsactl lines
  in target/agent-logs/scan-realdata/; no spawned process; Sink Input #37 confirmed
  Mute: no). spec-audit answered NO with evidence (0 matches for
  pactl|wpctl|amixer|alsactl|sink-input|pw-cli|pipewire|wireplumber|cpal|alsa across its
  logs; no spawned process; abras-gui PID 966921 is the operator's fish terminal, not the
  lane). plus-audit answered NO with transcript-level evidence: 234 Bash command strings
  parsed from its subagent transcript, 0 executions of pactl/wpctl/amixer/alsactl/pw-cli/
  aplay/paplay/speaker-test, 0 compiled-abras-binary spawns; no process running; price
  state read-only check shows #37 mute=False. Pending: scan-cli, bem-fmm, gate-sweep,
  room-bass, pipewire-hooks.

## bem-fmm sabotage-gap finding (lead, 13:42)

ext-final-run.log (13:39:20): green suite now 37/37 (externalized_template_scores_above_
in_head_delta passes), but of the five sabotage legs only three discriminated:
ABRAS_SABOTAGE_MI_UNWEIGHTED, ABRAS_SABOTAGE_IC_BROADBAND, ABRAS_SABOTAGE_STRATEGY_ALL_CUES
red; **ABRAS_SABOTAGE_LI2020_JND_OFF and ABRAS_SABOTAGE_LI2020_TSD_SUM exit 0 where red was
expected**. Per the sabotage rule each non-trivial invariant must fail under perturbation;
these two must either be made discriminating (flag reaches a test that asserts the JND/TSD
invariant) or the dead flag removed. Assigned back to bem-fmm with required evidence
(exact perturbed path, assertion text, per-flag exit).

## plus-audit audit 1.1 (unmask.rs, Moore 2016 / ISO 532-2) — COMPLETE

File crates/abras-core/src/unmask.rs, final SHA d4ed0ca1…2a6e, 64,892 B, +513/−89.
(a) Ear tables: 31-entry 20 Hz..20 kHz replaced by ANSI S3.4-2007 / ISO 532-2
tfOuterMiddle2007 grids from AMT data_glasberg2002.m (fOuter 39, fMiddle 40 incl. 18 kHz).
Middle-ear tail 10/12.5/16/20 kHz now [10.1, 15.0, 32.3, 50.0] dB (was [7.0, 9.2, 10.2,
12.2]); free-field [−1.6, 4.9, 2.5, 2.5] (was [−1.6, −2.5, −5.0, −8.0]); combined 20 kHz
−47.5 dB (was −20.2). Audit's 22.1 dB @16 k and 37.8 dB @20 k deltas reproduce exactly;
the 9 dropped entries are 750 Hz..18 kHz (shift starts at 800 Hz).
(b) Inhibition W(g)=exp(−(0.08 g)²) over ±18 Cam (σ 8.8388 Cam, 73 taps at 0.5 Cam; was
σ 1.8 / 6.3 Cam support), applied per-ear to short-term specific loudness after 22/50 ms
integration (new advance_loudness, AMT moore2016.m stage order); N3 = C(E/1.0707)^0.2 for
E≥1e10 (N1/N3 continuity 6.223933 vs 6.224376, 7.1e-5 rel).
(c) Sub-threshold N2 now (G E + A)^alpha − A^alpha at live E; frozen form over-predicted
1.853× at E=T/2 (1 kHz); continuous at E=T.
(d) Compression from moore2016 tables: tQ(f) 28.18..3.63 dB, G=10^(3.63/10)/10^(tQ/10),
6-point alpha (linear), 90-point A (linear); at 47.5 Hz G_dB −22.5→−24.55, alpha
0.27425→0.265412, A 9.4818→8.8520, eThrq 3.88→657.66. L_X from InputLevelPerERB
(roex-weighted over components, g≤4, own p and frequency normalisation): two adjacent
80 dB components 14.37 % more excitation six bands above than separate runs (was exactly
additive).
Tests: 8 added; unmask:: 13/13 green. Sabotage (unmask-sabotage.log): batch A (tail
50→12.2, old alpha fit, support 18→6.3) red on outer_middle_ear, compression_curves,
inhibition_kernel, inhibition_reaches (20 kHz −9.7 vs −47.5 dB); batch B (frozen N2, N3
const 2.0, inhibition-before-AGC, raw-band L_X) red on sub_threshold, high_level,
inhibition_follows, input_level_per_erb (frozen 3.880e-3 vs live 2.093e-3; N3 5.493 vs
6.224; excess 0.000 %). Restored SHA match (pre-sabotage 231d9043…), 13/13 green.
Gates: rustfmt 0; clippy -p abras-core --lib --tests --no-deps -D warnings 0; cargo check
-p abras-verify 0 (UnmaskEq public API unchanged; unused pub n_at_thrq field removed, no
external refs). Documented deviations: 75-band 0.5-Cam grid (AMT 150×0.25); log-freq
linear interp of ear tables vs AMT pchip-on-linear-f (exact at nodes, ≤0.82 dB between);
InputLevelPerERB over the 75 aggregated band components; per-band kernel-edge
renormalisation and pl ≥ 0.1 pu clamp retained. Only unmask.rs touched; no commits.
(The rust-analyzer "alpha_for_g_db never used" diagnostic was stale mid-edit; the function
is called at unmask.rs:343.)

## Lane closings — 14:05

- **Audio fixed and operator-confirmed working (14:04).** Cause chain: pipewire-hooks poller
  muted every live stream incl. #37; WirePlumber persisted 6 `"mute":true` app entries, so new
  streams were re-muted even after the live unmute. Lead cleared the DB (backup kept) and
  restarted WirePlumber; chain verified (#37 100 % unmuted, output → pro-output-1 AUX0/1).
  pipewire-hooks hardened the poller (snapshot-before, trap restore, pre-existing ids
  untouchable; mock self-test id 37 touched 0 times).
- **room-bass audit #5 1.2/1.3/1.8a/1.8c complete.** 1.2: carrier made flat (ScatteringFdn at
  its 5 s clamp, −0.45 dB over the longest tail; velvet flat), per-band ray envelope owns the
  decay; late-field EDC RT60 0.08050→0.10563 s (velvet path 0.08069→0.10139), ray band T30s
  31.5 Hz 0.4498 / 63 0.3662 / 125 0.3065 / 250 0.2188 / 500 0.1531 / 1k 0.1427 / 2k 0.1313 /
  4k 0.1022 / 8k 0.0937 / 16k 0.0877 s; test hybrid_late_tail_decays_once_at_the_ray_band_rate
  green 0.1056, red 0.0817 under the restored double decay. Residual: tail above the 500 Hz
  crossover 0.10–0.11 s vs 0.25 s preset target is the ray materials' own 0.09–0.15 s decay —
  preset/calibration question, not double decay. 1.3: shared helper
  `sparsity_denominator(n) = n(√n−1)` in gfdn.rs/train.rs (loss + gradient); N′=4→4.0 (paper
  printed form 7.0), N′=8→14.627416997969522 (paper 21.6274); identity→1.0, Hadamard→0; green
  4; sabotage (paper denominator) identity 0.5714, 2 failed, 101. diff.rs Eq. 18 untouched.
  1.8a: Lundeby regression start falls back to idx_max (floor −60→start 10, −70→start 4; old
  0); sabotage 0 vs 4 red. 1.8c: BTM `.max(0.08)` floor and ±0.08 clamp removed (1e-12 guard
  only); ControlRoom desk edge total −0.217747→−0.588642 vs EDwedge1st_ir.m −0.58881 (0.03 %
  low), apex −0.019765→−0.159776 vs −0.16092 (0.7 % low); test pins 0.5 %/2 %; green 3 btm,
  red −0.217747 under restored floor+clamp. Second geometry agrees to 5e-5 (apex 12 % low from
  48-segment bin alignment). Gates: workspace fmt 0; clippy core lib+tests −D warnings 0;
  late_* 39 passed incl. bit-identity probes.
- **bem-fmm audit #5 1.4 complete.** MI Eq. 9 binaural weighting (0.030707919286077485 vs
  unweighted 0.044117647058823525, 30.4 %); IC = 28-band 1-ERB gammatone IACC (700 Hz–18 kHz,
  per-band max |xcorr| ±1 ms, √(E_l·E_r) weighted) 0.8569835295439876 vs broadband
  0.5310776202654935; sensitivities S=[0.20029, 0.51084, 0, 0, 0, 0, 0]
  (exp_baumgartner2021.m:1163 WSM), zero-S cues map to scale offset, LTA/MTA/WTA select
  cueWeights>0; li2020 1 dB JND gates (d<JND→0, exactly 1.0 kept) and TSD
  |mean(t)−mean(tpl)|/mean(tpl); measured SG 0.1→0.075, ILD 0.2→0.15, TSD 1.5→0.25. Gate
  re-pin (anomaly-first): 0.6·0.897534+0.4·0.283985 = 0.652114, ratings 2/(1+exp(d/S)),
  d_MSS=0.041190, d_ISS=0.918919; old S would give 0.497626; EXT_TEMPLATE_LIMITED_DRY_GATE
  0.60→0.68 with measured basis documented. Green externalization 37/37 EXIT 0. Five sabotage
  legs all 101: MI 0.044117647058823525 vs 0.030707919286077485; IC 0.5310776202654935 vs
  0.8569835295439876; STRATEGY_ALL_CUES returns 1.0 from the weightless cue; JND SG got 0.1
  expected 0.075; TSD got 1 expected 0. (The two li2020 legs first ran with the wrong filter —
  `externalization::tests::<name>` vs `externalization::li2020::tests::<name>` — matched 0
  tests; correct-filter reruns 101.) bem suite 48/0/4 ignored at the time (160.14 s; checker
  recount: 60 attrs = 53 main + 7 cuda-gated, 5 ignored); clippy core
  all-targets 0; rustfmt externalization 0.
- **Resumes 14:05:** gate-sweep (plus.rs matrix results + final F7/F13/settings/blackwell
  report), bem-fmm (cochlea.rs:784 stale `< 0.60` gate → shared 0.68/0.652 basis),
  pipewire-hooks (C4 single-command full-suite with larger cap), scan-realdata (real-capture
  blocker closure: tEXt raw-EXIF, per-side threshold/RANSAC, 10 % size gate, rebuild
  abras-scan, rerun card frames). No queued work: plus-audit, room-bass, spec-audit.

## Goal check-in — 14:16

Operator restated the standing program (verify spec-correct + full roadmap implemented in a
free lane; then commit+push; then Lean proof agent with 2 subagents, CUDA per-arch kernel
coverage agent, bughunt loop with the verbatim fresh-eyes prompt; record all here).

**Background-task status.** The five tasks the harness lists as still running are the lanes'
earlier-wave assignments, now superseded by the current work: tbexadv8l = scan-cli scan_main
CLI items 11-13 (landed in earlier waves; lane now runs GUI metering); tkw828s71 = bem-fmm
bem.rs + real FMM (landed; bem suite 48/0/4 ignored at the time (checker recount: 48/0/5, 60 attrs), 160.14 s); tzwdo249a = scan-realdata
real-capture validation (reassigned 14:06 as the closure item); tqkrej8oc = pipewire-hooks
sabotage-hook conversion (landed C1-C7/D11; suite 108 lib + 8 bin + 19 cli + 7 ipc_socket);
bo40u45h5 = shell task for bem-fmm's cochlea:: run — currently "blocking waiting for file
lock on build directory" (normal cargo lock contention, not stuck). Live lane states at
14:16: running scan-cli, bem-fmm, scan-realdata, pipewire-hooks; gate-sweep's plus.rs matrix
is measured (NUPOLA GPU MAC bit-identical EXIT 0 55.56 s; uniform reference EXIT 0 98.71 s;
dry sabotage =1 red 101; =0 green) and it was asked for the final report; spec-audit was
assigned the closure-verification lane (read-only, PASS/GAP table per roadmap item, active
files excluded); plus-audit and room-bass idle with empty queues.

**Closure sequence (unchanged, per standing program):** when the ledger is closed — commit
everything, push (operator authorization required for the push) — then start (a) the Lean 4
kernel-extraction proof agent (may spawn 2 subagents; prove all new and existing math from
the Rust kernels, extend the 62-theorem gate), (b) the CUDA kernel-coverage agent (every
pipeline stage a kernel for Pascal, Turing, Ampere, Ada, Blackwell, per-arch tuning incl.
Ozaki int8 accumulation to fp64), (c) the bughunt review loop with the operator's verbatim
fresh-eyes prompt; record every fix here.

## Lane closings — 14:20

- **scan-cli GUI metering stage 1 complete (green).** id_salt on all four ScrollAreas
  (meters_cards_scroll, finished_history_scroll, queue_list_scroll, central_tab_scroll); card
  height fixed at 120 px (was `area/n` clamped 84–240); history strip fixed at 140 px present
  for the whole batch; prepend compensation from `ScrollAreaOutput.content_size` row height
  (offset advances by new_rows × measured row height; selection scroll overrides one frame);
  shared selection by queue index (`App.selected_queue`, one-frame-deferred scroll_selected;
  queue row / meter card / finished row all select the same file and siblings
  scroll_to_rect(Align::Center); QUEUE_ROW_GONE sentinel; reset on clear/new batch);
  meter_card returns Response, Card gained `selected` (2 px selection border). Tooltip
  main.rs:3840 → "abras quadrature ambient plus the Kraft–Zölzer decorrelation tree"; remaining
  Signalsmith mentions in abras-gui/src replaced with Luff (2022) — rg zero hits. Gates:
  cargo check -p abras-gui 0; cargo test -p abras-gui --bin abras-gui 154 passed/0 failed/1
  ignored; rustfmt 0; clippy gui all-targets -D warnings 0. Next: stage 2 (atomic
  LimiterMeters pre-TP/GR dB/post-TP + wall-clock PPM Type II 8.57 dB/s, 24±0.5 dB/2.8 s,
  sabotage-red leg) then stage 3 rack; boxcar reference (split=round(attack×0.5822419),
  lengths split+1/attack−split+1, sqrt(box2(box1(g²)))) absorbed for the 1.8d fold.
- **gate-sweep closed: F7/F13/settings/blackwell/plus legs.** F7: both CRT epilogues call
  `abras_u128_to_f64_rn` (top-53 sig via __clzll+integer shifts, guard+sticky, RN-even,
  __longlong_as_double; integer ops only) — ozaki2_optimal_q.cu ed35d12a…, ozaki2_blackwell_mma.cu
  6f3c3319…; test cuda lib.rs:8323 over 102 adversarial pairs + 101 production magnitudes;
  legs unset 0, =0 0, =1 EXIT 101 "device 0x4740000000000000 != correctly rounded
  0x4740000000000001"; audits multi_arch_ozaki2 23.63 s, multi_arch_optimal_q 19.09 s, all-14
  zero-FMA 21.21 s; CPython cross-check 200k pairs 0 mismatches. F13 fdn_bins.cu d86627fa…:
  every FP site __dmul_rn/__dadd_rn/__dsub_rn + __ddiv_rn(1.0,den); pre/post hashes identical
  (MODE=0 2b4e769766784e48, MODE=1 aae7bad6329539df); PTX 0 fma; SASS 1264 ins, 0 FFMA,
  18 DFMA (allowed div microcode); fdn_bins audit 15.07 s, all-14 21.21 s. settings.rs sha
  39e10d49…: unset 40/40, =0 40/40, =1 39/1 red at settings.rs:4151
  shows_personalization_panel; clippy gui 39.25 s. blackwell.rs sha 551124aa…: sites
  :656/:3186/:3607 `mag as f64`; test-only legacy helper :3618-3685 (80 vectors, 24
  discriminate, red bits 4740000000000000 vs …0001); three previously blocked parity tests
  now pass 6.60/5.69/5.56 s; clippy core --features cuda 41.27 s. plus.rs (sha b3b7f7a9…da60,
  untouched): LFE prime 0/0/101 ("fade hop 70 sample 1 … got 2.000558578581792e-1, want
  2.0005723182513913e-1"), flush 0/0/101 ("flush differs from the zero-hop continuation"),
  dry heights 0/0/101 ("height slot 12 gets no dry reflection energy"), NTT uniform 98.71 s +
  GPU MAC 55.56 s green. Each leg selected exactly 1 test. Ledger sections 127–129 appended.
- **bem-fmm cochlea red leg fixed.** cochlea.rs:784-791 now asserts
  `e_dry.score < crate::externalization::EXT_TEMPLATE_LIMITED_DRY_GATE` (0.68) with the
  0.652-AMT-sensitivity basis named; green 6/0 at 3.08 s and 3.22 s; sabotage restoring the
  0.60 literal gives EXIT 101 at :788 "got 0.652". rustfmt 0. Queue empty.
  CLARIFICATION (checker, HEAD cbc951c): this fixed only the in-crate cochlea.rs gate;
  abras-verify/src/checks.rs:1782/:1798/:2336 still hardcode 0.60 — GAP 1 open (live repro
  `abras-verify --group cochlea` = 3 passed / 1 failed, rc=1).
- **pipewire-hooks:** mute wrapper and its mock DELETED; MUTE-HELPERS-RETIRED.md records why
  and what any future helper must do (descendant-PID scoping, opt-in, self-test); repo audit
  shows no executable script/CI step calls set-sink-input-mute or set-sink-mute. C4 plain run
  launched (no wrapper, `RUSTFLAGS="" cargo test --locked --workspace`, 5400 s cap,
  c4-full-plain-*.log); per-binary lines pending.
- **Status 14:20:** running scan-cli (stage 2), pipewire-hooks (C4), scan-realdata
  (real-capture closure), spec-audit (closure verification). Idle with empty queues:
  plus-audit, bem-fmm, gate-sweep, room-bass.

## Lane updates — 14:33

- **scan-realdata (real-capture closure):** four green legs pass (EXIT=0) and all four
  sabotage legs are red (EXIT=101: bottom=0, 38≠30, 99 px accepted, `Ok(None)` tEXt) —
  logs `card-fix-green-*.log` / `card-fix-red-*.log`. `abras-scan` rebuild running
  (`card-fix-build-scan.log`); next are the two real card-frame runs (before/after to
  follow).
- **scan-cli stage 2 in tree:** `meter.rs` +246 lines — `LimiterReading` (pre-TP, GR dB,
  post-TP per channel, block count), lock-free `LimiterMeters` (`fetch_max` on
  non-negative f32 bits, `swap(0)` on GUI read, zero-alloc), `PpmFollower` PPM Type II
  display ballistics, `LimiterDisplay` (input/reduction/output banks + max-GR latch).
  `cargo check -p abras-core --lib` green at 14:27 (2m22s, waited on a busy build lock).
  Stage 3 (segmented LED rack) next.
- **CUDA environment confirmed for the deferred build:** RTX 5070 (sm_120, driver
  620.73.04), CUDA 13.5.37 at `/opt/cuda/bin/nvcc`. Install plan when the ledger closes:
  freeze gate → commit+push (standing wave instruction) → x86-64-v3 optimized release
  with `--features cuda` (same flags as `scripts/build-install.sh` plus cuda) →
  `abras-verify --require-all` (160-check cuda suite) → install three bins to
  `~/.local/bin` with `.bak` rotation.

## Install (operator-requested, early) & audit pipeline — 14:53

- **Build + install done at operator request** (`build and install it anyway` — they want
  to test DSP acoustically; GUI rack stage 3 not yet in the binary). Build
  `target/agent-logs/lead/cuda-v3-build-20261201T143527.log`: exit 0, release finished in
  7m 30s, RUSTFLAGS `-C target-cpu=x86-64-v3 -C opt-level=3
  -C llvm-args=-unroll-threshold=1000`, thin LTO, codegen-units=1,
  `cargo build --release --locked --workspace --bins --features cuda`, CARGO_TARGET_DIR=
  `target-v3`. Installed at stamp `20261201_145111` (cp+rename, previous binaries kept as
  `.pre-20261201_145111.bak`): `abras` 6,274,984 B sha `ab745405fc926513…`, `abras-scan`
  6,528,672 B `1047b54eef87f0eb…`, `abras-gui` 20,500,512 B `31b85ac1…` (mid-stage-2 tree
  snapshot), `abras-pipewire` 4,373,016 B `fdb1ed40…`; `abras --version` = 0.5.0-beta.1.
  No abras/abras-gui/abras-pipewire process was running at install time. Verifier started
  after install: `target-v3/release/abras-verify --require-all` (cuda), log
  `target/agent-logs/lead/abras-verify-cuda-*.log`.
- **C4 plain full suite (pipewire-hooks, exit 101):** `-p abras-core --lib` 959 passed /
  2 failed / 17 ignored in 659.52 s. Failures: (a)
  `plus::tests::academic_nuke_hankel_room_slepian_externalization_integration`
  plus.rs:10504 — "ControlRoom externalization (0.511) must exceed Pure (0.621)";
  (b) `upmix::tests::hoa_binaural_hop_energy_is_conserved` upmix.rs:4721 — "only 21
  signal-carrying hops in 46 total" (the upmix.rs diff moved the STN latency comment
  9,214→13,310, so the hardcoded ≥24 threshold is likely stale). Per-binary lines from
  pipewire-hooks pending; folded into spec-audit's GAP table and the consolidation.
- **Operator pipeline (new, in force):** when all read-only audit reports land →
  consolidate them into this roadmap → dispatch per-lane roadmap & docs checkers for
  unimplemented features and record that → fixers → implementation. Web/spec research for
  every downstream dispatch: `mcp__scrapling__make_request` over proxy
  `http://127.0.0.1:2080`, fetch the primary spec/paper PDFs, extract every formula
  verbatim — no simplifications.
- **Read-only audits dispatched (operator prompt, "fix them" overridden by "No need to
  edit anything … procure a report"):** plus-audit → unmask/plus/upmix/externalization/
  localization; bem-fmm → bem/cochlea/hrtf_dataset/sofa/hptf; gate-sweep → abras-cuda/** +
  abras-verify/src/**; room-bass → room.rs + room/** + scattering/atmosphere; scan-realdata
  → scan/dng/burst3d/apriltag36h11/mesh_io (after its two real card-frame runs, rebuild
  EXIT=0 at 14:32); pipewire-hooks → abras-pipewire/** (plus its C4 per-binary report).
  scan-cli continues GUI metering stage 3; spec-audit continues closure verification.

## Operator listening test & GUI feedback — 15:05

- **Acoustic verdict on the installed 14:51 cuda build:** "sonically it sounds okay, bugs are
  gone we wanted to fix so thats good." DSP acceptance for the current tree.
- **CUDA linkage verified in the installed binaries** (crate-path strings): abras 194,
  abras-gui 212, abras-verify 224 — the GUI *has* the cuda feature. The missing button is
  placement: `tab_engine` returns to `tab_three_d` at main.rs:1718-1721 before the
  "CUDA GPU & Multi-Arch Tensor Core Offload" panel at main.rs:2020-2120, so the 3D page
  never shows the render offload control (3D → Scan only has the separate `scan_cuda`
  checkbox at main.rs:3176). Dispatched to scan-cli to surface it on the 3D page.
- **Verifier after install:** `abras-verify --require-all` = **160 passed, 1 failed,
  0 skipped**. `[FAIL] cochlea / Baumgartner-Majdak Bayesian externalization: "expected
  template (1.000) > 0.90 and dry (0.652) < 0.60 by 0.30"` — the check still hardcodes the
  old 0.60 dry gate while `EXT_TEMPLATE_LIMITED_DRY_GATE` is 0.68 (measured 0.652 with AMT
  joint sensitivities S=[0.20029, 0.51084]). Audio path unaffected; fixer-phase item: the
  verifier must consume the shared constant.
- **Operator GUI feedback (verbatim, dispatched to scan-cli):** "meters are still
  unreadable - they need to be 2x bigger by scale per track, with LED patches (WIP i
  guess)"; "they sometimes disappear and dont save last peak state"; "there is no cuda
  button anywhere"; "no profiles tab in g6 3d spatial"; "hud telemetry should spawn as its
  own window". Code pointers given: persist `PpmFollower`/`LimiterDisplay` state per queue
  index (never reconstruct per frame; peak-hold latch separate from decay); add the render
  CUDA panel to the 3D page; add a Profiles section to `ThreeDSection` (Bake keeps the
  writer; "Baked profiles (N)" list at main.rs:3741); convert `hud_window` (main.rs:6261)
  from an in-app `egui::Window` to its own egui viewport / OS window.
- **Stage 3 in flight:** widgets.rs mid-edit warnings (`RACK_MIN_DB`/`RACK_MAX_DB`/
  `RACK_TICKS`/`RACK_LED_DB`/`GR_LED_DB` dead, `float_literal_f32_fallback` at
  :2173/:2180/:2280/:2284, `unused_mut` :2004) — expected until the rack lands green.

## Lane reports — 15:12

- **scan-cli stage 2 green (telemetry + PPM Type II), sabotage included.** limiter-tests log
  28/28 incl. `live_telemetry_reports_pre_gain_reduction_and_post` and the pipeline tap
  test; PPM red leg (fall law perturbed to 2x rate) failed
  `ppm_type_ii_falls_24_db`: "60 fps fall: -47.99999999999991 dB, want -24 dB in 2.8 s",
  exit 101; restore → meter:: 15/15 green at any update rate + peak-hold test. Telemetry is
  `set_telemetry()`-gated on `opts.tap.is_some()` (CLI pays nothing); post-TP uses a
  per-channel `Detector` with `reset_peak()` per block (zero heap alloc); Punchy pre-clip
  attenuation deliberately excluded from GR (frame-misaligned with emission; to be
  documented in code). Realtime playback telemetry (`abras-gui/src/playback.rs`) is a routed
  gap — assigned to scan-cli; queue after stage 3 + operator GUI items.
- **scan-realdata card-frame closure (measured, current tree, no commits).** Rebuilt
  `target/debug/abras-scan` EXIT=0, 101,836,688 B mtime 14:59:52. BEFORE (stale 07:33 binary):
  PNG EXIF undecoded → fx=fy=7344 (+36% vs 5400 ground truth); bottom side 0 samples under
  the global 0.25·max|grad| floor. AFTER: fx=fy=5213.33 px on both frames (tEXt
  `Raw profile type exif` decoded; real tags FocalLength 5.4 mm + 35 mm-equiv 23, no
  FocalPlaneXResolution → EXIF_SOURCE_35MM route 23·8160/36 = 5213.33, −3.5% vs 5400,
  the predicted number); bottom edge 0 → 20/19 samples on identical seeds. Last
  full-pipeline previews: left scale 0.0358 mm/px residual 1.443442 mm, BA RMS 63.810→0.3579
  px, scale err 2.160 mm; right 0.0323 mm/px residual 1.255088 mm, BA RMS 209.883→0.0225 px,
  scale err 0.009 mm. Four tests green (scan.rs:10411/:10461/:10481, dng.rs:6578) and four
  sabotage legs red (GLOBAL_FLOOR bottom=0, NO_RANSAC 38 vs 30, SIZE_GATE 99 px accepted,
  PNG_TEXT_EXIF Ok(None) at dng.rs:6603), logs card-fix-green-*/card-fix-red-*. New shipped
  diagnostic `ABRAS_SCAN_CARD_DEBUG=1`; shas scan.rs `0c5c44356a16…`, dng.rs
  `ecf7ec6fd9f8…`. Read-only scan-lane audit now running.
- **pipewire-hooks C4 per-binary lines:** bridge_api 0/0/0; abras-bridge lib 6/0/0;
  tests/loader.rs 9/0/0 8.07 s; abras bin 93/0/0 1.18 s; abras-scan bin 37/0/0 0.13 s;
  tests/bridge_render.rs 7/0/0 4.31 s; tests/hoa_binaural_cli.rs 4/0/0 9.92 s;
  abras-core lib FAILED 959/2/17 659.52 s. Cargo stops at the first failing target, so the
  remaining targets (core integration contracts, cuda, gui, pan, pipewire, verify, vendor)
  did not run — full-suite rerun required after the two core fixes. Failures already
  recorded above (plus.rs:10504, upmix.rs:4721).

## Read-only audit report — room-bass (15:18)

Scope read line by line: room.rs (10,812 lines, production + tests), room/datasets.rs,
room/decay.rs, room/fdn/{mod,linalg,modal,subband,diff,gfdn,train}.rs, scattering.rs,
atmosphere.rs — 20,381 lines. No file edited. **Found 3 issue(s) — read-only, not fixed:**

1. **room/fdn/diff.rs:650-653 stale sparsity-denominator comment** — still says the GFDN
   paper Eq. (20) "deliberately divides by N′√N′ − 1" and that the constants are not
   interchangeable; after the audit-1.3 correction both gfdn.rs:614 (shared
   `sparsity_denominator(n) = n·(√n − 1)` at :627-628) and train.rs:1438 use the same form,
   pinned by `sparsity_denominator_is_n_sqrt_n_minus_one_at_n4_and_n8` (gfdn.rs:1265).
   Anyone re-deriving Eq. (20) from the comment would reintroduce the wrong normalization.
   Severity low (documentation).
2. **room.rs:5410-5411 wrong dB figure in the late-field carrier comment** — "−0.45 dB over
   the longest tail" vs the actual law: `g_dc = 10^(−3τ/T60)` per delay pass (room.rs:1696,
   T60 clamp 5 s at :1691) = 12 dB/s; yields −3.90 dB over the 0.3253 s production tail,
   −7.94 dB at the 0.6617 s clamp ceiling (:5263), −1.73 dB at the 0.144 s floor; −0.45 dB
   would need ≈ 37.5 ms, below the minimum tail. Design conclusion (flat carrier; ray-band
   envelope owns decay) stands, pinned by `hybrid_late_tail_decays_once_at_the_ray_band_rate`.
   Severity low.
3. **room.rs:5263 reachable `f64::clamp` panic on short synthesis grids** — upper bound
   `n_fft/fs − pre_delay_s − 0.02 < 0.144` for `n_fft < 7,920` at 48 kHz (4,096/7,168-point
   FftPlan), and the public entry
   `synthesize_hybrid_room_reflections_with_cuda_and_head_tracking` (room.rs:5069) is
   callable; smallest in-repo test grid 8,192 points clears by only 5.7 ms. Production
   callers (plus.rs, 32,768 points) unreachable. Severity low (public-API total function).

**Resolved as non-issues against primary sources:** decay.rs:499 window
`min(idx_last_10_percent, idx_10dB_below_crosspoint)` is a line-for-line port of pyrato
`edc.py::_intersection_time_lundby` (`np.nanmin`); BTM pinned to Svensson's
`EDwedge1st_ir.m`; ISO 9613-1 air absorption applied exactly once per path; scene RLC path
(D=F=0, E=1/β) reproduces the per-voxel constant-β update operation for operation; late-bus
fold reproduces the bake to ≤1e-12 on compact and production schedules. The two C4
failures (plus.rs:10504, upmix.rs:4721) are outside this audit's scope.
Fixer-phase items (low severity): 3.

## Operator GUI feedback — addendum (15:34)

- **Renderer toggles gone from the 3D page:** "buttons for Renderer: [ ] Slepian DPSS,
  [ ] Paraunitary FDN + Velvet, [ ] Bark-warped AP, [ ] Goldilocks NTT" are missing. Same
  root cause as the CUDA panel: they live in the Plus universal panel checkbox row
  (main.rs ~1979-2016: `p.use_slepian_tail`, `p.use_fdn_velvet`, `p.use_warped_decorr`,
  `p.exact_ntt`) and `tab_engine` returns to `tab_three_d` at main.rs:1718-1721 before that
  row, although the 3D render consumes the same `PlusCfg` fields. Dispatched to scan-cli to
  surface them on the 3D page (Spatial/shared renderer strip) together with the CUDA
  offload/precision item, before Profiles/HUD in the queue.

## Closure verification — spec-audit (15:42, read-only, no edits)

**Bottom line:** every closed-scope item exists at the cited code, is backed by a named
test, and carries sabotage-red evidence where required. The tree is **not** gate-green yet:
2 real reds in closed-scope files, 1 clippy blocker in an active file, and stale README
counts. Verdict: roadmap implementation present and test-backed; "done" blocked only by
GAPs 1-2 (real reds) and 3-5 (gate/measurement state).

**Spec conformance PASS:** 1.1 unmask (39/40-entry ear tables, exp(−(0.08g)²) σ 8.8388
Cam ±18 Cam, live (gE+A)^α−A^α, InputLevelPerERB, N3 branch; 13/13 tests, sabotage batches
A/B red 4+4, restore 13/13); 1.2 room hybrid late tail (room.rs:8017 test, RT60 0.105628,
room_bass_contract 2/2 39.41 s); 1.3 FDN sparsity n(√n−1) shared gfdn.rs:614/:627-628 +
train.rs:1438, test gfdn.rs:1265 (N=4→4.0, N=8→14.6274); 1.8a Lundeby (decay.rs:656);
1.8c BTM (`.max(0.08)` floor and ±0.08 clamp removed, 3/3); 1.8e PAE documented deviation
(Parseval 5.743e-16, |p+a−x|/|x| 2.585e-17, 3 sabotage legs red; upmix sha 599263b3…);
audit #1 flip_edges (bem.rs:1940-41, 4/4, old criterion behind sabotage → 0/4 red);
#2 BlockJacobi adjoint (bem.rs:5510/:5610, 2/2, wrong-adjoint sabotage 1 failed);
#4 prominence_at (hptf.rs:1398-1420, sabotage 0/1 red, hptf 31 green); #8 getenv hooks;
F3/F5/F7/F8/F13/F14/F16; D1/D3/D4/D5/D6/D7/D8/D9/D10/D11. Suites green by spec-audit:
unmask 13, hptf 31, bem 48/0/4 at the time (checker recount: 48/0/5; 60 attrs = 53 main
+ 7 cuda-gated, 5 ignored), room_bass_contract 2/2, pipeline 48/0/1
(pre-14:40 edit), stages 26, tracking 30, mesh_io 26, loudness 10, sofa 24,
itd_customize_contract 8/8 (+2 sabotage red), card_detect_contract 5/0/1,
profile_bundle_contract 25/25, filter_pipeline_v2 1, sparsity 4, lundeby 1,
hybrid_late_tail 1, btm 3. fmt --all --check rc 0.

**GAP list (ranked):**
1. **BLOCKER (closed scope) — verifier red:** checks.rs:1782/:1798 hardcode `e_dry < 0.60`
   (second stale copy :2336); shared `EXT_TEMPLATE_LIMITED_DRY_GATE` = 0.68
   (externalization.rs:76; model asserts use it :1211/:1275); measured dry 0.652 with AMT
   joint S=[0.20029, 0.51084]. Reproduced: `[FAIL] cochlea / Baumgartner-Majdak`
   (closure-verify-require-all.log:183, closure-cochlea-group.log). Fix: verifier consumes
   the constant, then re-measure README 141/0/0 default and 160/0/0 cuda (install-time cuda
   run already 160/1/0).
2. **BLOCKER (closed scope) — upmix.rs:4721 `hoa_binaural_hop_energy_is_conserved` FAILED:**
   "only 21 signal-carrying hops in 46 total" vs >= 24; the energy invariant itself passes
   at 2.183e-16. Threshold stale after the STN latency 13,310 change (comment :4706-4709).
   Log closure-upmix-hop-test.log (exit 101, 5.50 s). Fixer re-derives the threshold
   (latency_samples()/hop) or widens the hop count with justification.
3. **HIGH — clippy blocker in an active file:** `clippy::type_complexity`
   pipeline.rs:2866 (`seen: Mutex<Option<(Vec<f32>,Vec<f32>,Vec<f32>)>>`). pipeline.rs
   (14:40) and meter.rs (14:57) are scan-cli stage-2 files — add both to the active set;
   F4/F5/pipeline evidence must be re-run after they settle.
4. **MEDIUM — debug fma_probe has no FMA:** at -O0 `mul_add` lowers to libm (symbol
   `core::f64::mul_add`, no vfmadd), so a plain debug `--require-all` downgrades the
   sabotage control to [info] "fma expected but absent" and the count drops to 140; the
   release probe (13:38) has 1 vfmadd. 141 is release-archive-only unless the probe is built
   at opt-level >= 2.
5. **MEDIUM — README counts stale:** workspace 1,522/0/38 is a 05:17 pre-edit snapshot; the
   C4 one-tree core run was 959/2/17 (cargo stopped at the first failing target). One
   post-fixer workspace run + README update required.
6. **LOW** — D12 Android stub doc absent repo-wide; stale ledger citations (upmix
   :4491/:4575→:2514/:4608; scan_main ear-graft :3742→:3850; bem D10 :1017-1020→~:950;
   audit #1.1 :1892-1898→:1940; #1.2 :4679-4710→:5510); room-bass's 3 low items; plus.rs
   :10504 academic_nuke red.

**Deferred as active (not judged):** 1.4 externalization/cochlea (bem-fmm), 1.5/1.6
magls/hoa (scan-realdata), 1.7 STN (file active; read-only verified: Stage-1
n1=8192·sr_scale betas (0.7,0.8); Stage-2 n2=512·sr_scale betas (0.75,0.85); latency
13,310 @48 kHz = 12,287+1,023; HOA total 14,846); #3 KulischAcc (gate-sweep); #5/#6/#7,
#9/#10 plus.rs (gate-sweep); GUI stages 1-3 (scan-cli); release C1-C7 / pipewire on disk
verified.

Recommended order from spec-audit: fix GAPs 1-2, add pipeline.rs/meter.rs to the active
set, then one clean workspace + verifier + cuda + fmt + clippy pass before the
commit/Lean/CUDA/bughunt phase.

---

## Audit consolidation — bem-fmm (read-only; bem/cochlea/hrtf_dataset/sofa/hptf) — 15:46

Scope: `bem.rs, cochlea.rs, hrtf_dataset.rs, sofa.rs, hptf.rs`. Checked against the HDF5
format spec 3.0/4.0, AES69 `SimpleFreeFieldHRIR` v1.0/1.1/1.2 (live sofaconventions.org
table), Baumgartner & Majdak (2021), Hines & Harte NSIM as reproduced in arXiv:2506.12705
Eq. 1–3, ZBC/BEZ 2018, Van Oosterom–Strackee, Meyer et al. 2003, Ericson, Farina, RBJ,
Gasior & Gonzalez. No edits.

| # | Sev | Location | Finding |
|---|-----|----------|---------|
| 1 | Medium | `sofa.rs:3633-3645` (doc 3557-3559; tests 4121-4122, 4132-4133) | `sofa_from_bem_hrirs` writes `SourcePosition` as Cartesian (`Type="cartesian"`, `Units="metre"`). `SimpleFreeFieldHRIR` mandates `SourcePosition:Type="spherical"` (flag m) and `Units="degree, degree, metre"` (m). `PositionMetadata::default()` (sofa.rs:139-140) already holds the conformant values — the writer overrides a correct default. abras's reader honors `Type` so its own roundtrip works, but conformant external readers will read `(az, el, r)` as `(x, y, z)`. The tests codify the violation. |
| 2 | Low | `bem.rs:1985-1988` | `flip_edges` refreshes `vfaces` only for `w` and `x` after replacing `[u,v,w],[v,u,x]` with `[u,x,w]` (new0) and `[v,w,x]` (new0+1); `u` must gain new0 and `v` must gain new0+1, so `val(u)`/`val(v)` stay 1 low for every later candidate in the pass and acceptance at 1940-1944 reads stale valences. Topology/orientation unaffected. |
| 3 | Low | `hptf.rs:1349-1366` | Monotone-band argmax fallback claims a "usable anchor" but assigns prominence 0.0; the default `min_prominence_db = 3.0` (hptf.rs:1260, also 2448) rejects at 1364, so under every default config the fallback always returns `Ok(None)` — dead scan, false comment. Reachable only with `min_prominence_db <= 0`. |
| 4 | Low | `cochlea.rs:19-21` | Module doc says "eight expectation-error cues" including `ITSD`; Baumgartner & Majdak (2021) define seven, and `externalization.rs:6` + `EXT_SENSITIVITY: [f64; 7]` (externalization.rs:142) exclude `ITSD` (the AMT/li2020 cue tracked separately). |
| 5 | Low | `sofa.rs:717-720` | `struct Msg` field `flags` never read; dead field kept with `#[allow(dead_code)]`. |
| 6 | Low | `sofa.rs:2004-2007` | `struct Btree2` field `rec_size` never read; same. |
| 7 | Low | `sofa.rs:2898-2902` | `read_normalization` binds `(space, values)` then discards `space` via `let _ = space;`. Dead binding. |
| 8 | Low | `sofa.rs:1128-1140, 1151-1164` | `parse_dataspace` advances `pos` past the max-extent and permutation-index fields, discards `pos` (twice), and ignores permutation indices when flag bit 1 is set (HDF5 dataspace message v1) — a permuted dataspace would be read with dimensions silently unpermuted. No SOFA file uses one. |
| 9 | Low | `sofa.rs:2608-2613` | Reader substitutes defaults for missing `ListenerPosition`/`ListenerView`/`ListenerUp` although the convention marks all three mandatory ("m") — silently accepts non-conformant files. Possibly deliberate leniency, but undocumented. |

Verified clean (not issues) — **corrected by the addendum below: the earlier
"`cochlea.rs:92-162` `nsim` matches Hines & Harte per arXiv:2506.12705" entry is
WITHDRAWN** (that 2025 paper is a secondary reproduction; the 2012 primary changes the
verdict — findings 10–12). `bem.rs`: Green/dGreen kernels; solid-angle row-sum identity
(diagonal 1/2, row sum 1, consistent with `0.5I − D`); Van Oosterom–Strackee winding;
marching-tet orientation; FMM P2M/M2M/M2L/L *[message truncated at this point — the
remainder of the verified-clean list was not received; the findings list above is
complete]*.

Status: findings queued for the fixer phase (Medium #1; Low #2–9; addendum 10–12).
Checker re-verification at HEAD cbc951c: all 12 present, none fixed; #2 remains
half-applied (bem.rs:1983-1988 refreshes vfaces only for w,x after the :1936-1955 valence
fix).
bem-fmm is idle after this report; natural owner for the hptf/sofa fix batch.

### bem-fmm addendum — 3 new Low findings in `cochlea.rs` NSIM (total 12) — 15:5x

Access: proxy `http://127.0.0.1:2080`; ARROW@TU Dublin and the Acta Acustica publisher are
Cloudflare/JS-gated (403 "Just a moment..." / "enable JS" even through the proxy), so the
primary PDFs were fetched from Wayback snapshots through the same proxy, then pdftotext +
pdftoppm; every quoted equation was read from a rendered page image, not OCR text alone.

| # | Sev | Location | Finding |
|---|-----|----------|---------|
| 10 | Low | `cochlea.rs:16-18, 107-110` | Window weighting: code uses Gaussian weights `exp(-(dc²+dt²)/(2·0.5²))` over 3×3. Hines & Harte (2012), Speech Communication 54(2):306-320, §2.3, verbatim: "the local statistics (µr, σr, σxy) are computed within a 3x3 square window". The cited 2010 paper specifies no Gaussian (it used "a modified version of Wang's published SSIM code for MATLAB" and varied window size 3–30); the Gaussian radius 0.5 appears only in the 2025 reproduction. Measured: one 50 sp/s cell vs silence gives NSIM 0.2026 (uniform) vs 0.0081 (code's Gaussian). Also `cochlea.rs:16-18` cites "Hines & Harte 2010 / Bruce et al. 2018"; the definition is 2012 Eq. 5 (2010 is SSIM/MSSIM; Bruce 2018 is periphery/synapse). |
| 11 | Low | `cochlea.rs:152` | Structure constant: code `(cov_ab + 0.5*C2)/(sig_a*sig_b + 0.5*C2)`; primary Eq. 5 verbatim: `NSIM(r,d) = (2μrμd + C1)/(μr² + μd² + C1) · (σrd + C2)/(σrσd + C2)`. Eq. 2's structure factor uses C3, but NSIM Eq. 5 prints C2; the code uses Wang's C3 = C2/2. Measured delta: 1.3e-3..2.0e-3 (moderate patch), 1.6e-2..2.5e-2 (anti-correlated). `C1 = 0.01L` vs code `(0.01L)²` is NOT counted a defect — Wang et al. (2004), cited by the paper, defines `(0.01L)²`. `L_DYN = 280 sp/s` fixed: confirm 280 is the model's documented maximum. |
| 12 | Low | `cochlea.rs:153` | `.clamp(0.0, 1.0)`: Eq. 5 is not clamped; the paper's Fig. 2 caption states SSIM scores are "bounded from -1 to 1 with -1 being an inverse image", and NSIM = l·s inherits that range. Measured: an anti-correlated example yields −0.21 (uniform) / −0.87 (Gaussian) before clamping, 0 after. |

Confirmations of existing findings (verbatim sources): Issue 1 SOFA —
sofaconventions.org SimpleFreeFieldHRIR, oldid 2682 (edited 29 Sep 2025), v1.0/1.1/1.2
tables: `SourcePosition | [0 0 1] | m | IC, MC | double`; `SourcePosition:Type |
spherical | m`; `SourcePosition:Units | degree, degree, metre | m`; description
"SourcePosition (in spherical coordinates!)"; `sofa.rs:3641-3644` overrides the conformant
default with cartesian/metre — Medium stands. Issue 4 — Acta Acustica 5, 59 (2021), DOI
10.1051/aacus/2021053, §2.1 verbatim lists the seven cues (MSS, ISS, MI, MSSD, ISSD, IC,
ITIT); Table 1 lists exactly these seven; the string "ITSD" occurs zero times — Low
stands. Issue 8 — HDF5 File Format Specification 3.0, Dataspace Message Version 1: "Bit 1
is used to indicate that permutation indices are present"; the permutation index maps each
dimension from the canonical representation to an alternate axis; Version 2 "dropped the
optional permutation index value support, as it was never implemented in the HDF5
Library" — latent only, Low stands. Issues 2, 3, 5, 6, 7, 9 unchanged (internal logic/dead
code, no external formula).

Status: all 12 findings queued for the fixer phase; bem-fmm reassigned as the fixer for
them (checker ledger 17:3x re-verified all 12 present at HEAD cbc951c).

## Audit consolidation — gate-sweep (read-only; CUDA kernels + abras-verify) — 16:1x

Scope: all 14 CUDA kernels, `abras-cuda/src/lib.rs`, and the `abras-verify/src/**` gating
path (`checks.rs`, `signal.rs`, `reference.rs`, `main.rs`, `fma_probe.rs`,
`validate_room.rs`), read line by line and cross-checked against the CPU counterparts and
the papers they claim to implement. Read-only; no edits.

Findings (all Low):

| # | Sev | Location | Finding |
|---|-----|----------|---------|
| 1 | Low | `bem_matvec.cu:62-63` | Header claims "the accumulation order (and every addend) matches" the CPU reference; it does not — the GPU computes `r = r2*rsqrt(r2)` (bit-hack rsqrt + 5 Newton steps), `q = ((4π r) r) r`, `inv_q = rsqrt(q)²`, `term = (-dot · inv_q) · area`, while the CPU (`bem.rs:2435-2439`) computes `r = v3_norm(d).max(1e-12)` and `-v3_dot(d, ny) / (4π r³)` with a true division — different addend values (~1e-16 relative), not a different order. The only backing test, `bem.rs:9639-9674`, asserts `max |gpu − cpu| ≤ 1e-13` (tolerance, not `to_bits` equality). Code is fine; the comment overstates. |
| 2 | Low | `goldilocks_ntt.cu:126`, `:210` | Shift-UB guard: `if (channel_mask != 0xFFFFFFFFu && ((channel_mask >> blockIdx.x) & 1u) == 0u) return;` and `((channel_mask >> ch) & 1u)` shift a 32-bit value by up to `slots-1` / `batch-1`. If either exceeds 32 the shift is undefined. `create_upola_state` (`lib.rs:4841-4853`) validates only `slots > 0`; the only `<32` guard is in the batch path (`lib.rs:6058`). In-tree SLOTS=18, so latent, but the API accepts a value that would silently mis-mask. |
| 3 | Low | `ozaki2_optimal_q.cu:879` | `uint32_t t = (r * crt_inv[ch]) % mod;` overflows u32 whenever a custom modulus exceeds 65536. `Ozaki2OptimalMpSchedule::new` (`lib.rs:743`) accepts moduli `2..=i32::MAX` with no `mod ≤ 65536` bound, so a legal-by-API schedule can silently corrupt CRT reconstruction. Pinned schedules (max modulus 1201, Toom bases ≤ 128, `crt_inv` ≤ 169) are safe; the host doc (`lib.rs:3218`) warns only about `k ≤ K_max`, not modulus size. |
| 4 | Low | `ozaki2_optimal_q.cu:613`, `:413` | Wrong flush-bound comments. `:613` "Flush every 512 K-tiles (K = 16,384; max \|sum\| <= 1,048,576 << 2^24)": the pinned FP8 schedule's alphabet reaches \|digit\| = 32 (one-limb channels at radius 32 and the 5 Toom channels; per-plane radii 5,6,8,9,11,12,13,14,15,16,20,24,26,30,32 / Toom 32,30,30,32,32), so the true worst-case chunk sum is 16,384 × 32² = 16,777,216 = 2^24 **exactly** — zero headroom, not `1,048,576 <<`. The bound is still valid (every integer ≤ 2^24 is exact in f32); stale comment. `:413` "max ~1.03e8 << 2^31" is stale: with the pinned INT8 radii the true worst case is 32,768 × 119² ≈ 4.64e8 (search-radius 127 → 5.28e8), still < 2^31 and within arXiv:2609.37693's Λ bound; the number in the comment is not the one the code relies on. |
| 5 | Low | `nupola_mac.cu:35, 127`; `pose_bus.cu:45, 76, 86, 90, 92, 104, 128, 130, 140` | LLP64 `long` index portability: indices are computed as `long` (e.g. `long idx = (long)t * (long)nbins + (long)k;`). On Windows LLP64 `long` is 32-bit, so large NTT batches / FDL buses could overflow where the Linux LP64 build would not. In-tree sizes (`nbins`, fdl=128, channels=17, groups=128) keep every product < 2^31 — a portability nit that contradicts the kernel convention of explicit `int64_t`/`uint32_t`; no live bug on this host. |

### gate-sweep addendum — primary-source verification (verbatim) — 16:4x

Fetch path: `mcp__scrapling__make_request`, proxy `http://127.0.0.1:2080`; PDFs also pulled
through the same proxy for `pdftotext` cross-checks; evidence at
`target/agent-logs/gate-sweep/web/arxiv-2609.37693v1.pdf` (+ `.txt`),
`.../arxiv-2504.08009v4.pdf` (+ `.txt`), `.../arxiv-2602.02549v1.pdf` (+ `.txt`).

Verbatim, arXiv:2609.37693v1 (Mazumder, Calotoiu, Hoefler), §III-C:

> "The accumulator is exact up to Λ, the largest integer such that the unit holds every
> integer in [−Λ, Λ], forms every product of two stored values lying there exactly, and
> sums them without rounding: 2^24 in FP32 and 2^31 − 1 in INT32."

> (8) "K ∑_{k∈G} ρ^A_k ρ^B_k ≤ Λ."
> (9) "n_m r_m² K ≤ Λ."
> (6) "P_M > 2 K B_A B_B."  (7) "P_M > K · 2^107."
> (10) "r_max(ℓ_m) = ⌊√(Λ/(ℓ_m K))⌋."

arXiv:2504.08009v4 (Ozaki, Uchino, Imamura), Theorem 1 / eq. (9): "C ≡ A′B′ mod M =
∑_{i=1}^{s} C_i M_i y_i mod M", with "M_i = M/m_i and y_i are the modular multiplicative
inverses of M_i modulo m_i, that is, M_i y_i ≡ 1 mod m_i"; eq. (12): "−m_t/2 ≤ (a′_t)_ij ≤
m_t/2". Microsoft Learn (fetched over the proxy): "An int and a long are 32-bit values on
64-bit Windows operating systems."

Tightened findings 3/4:

- #3: `uint32_t t = (r * crt_inv[ch]) % mod;` with `r, crt_inv[ch] < mod` (`crt_inv` is
  `const uint32_t*`, line 850; invariant documented at line 837 as
  `crt_inv[ch] = (M_BIG / m_ch)^{-1} mod m_ch`) requires `mod² ≤ 2^32`, i.e.
  `mod ≤ 65536`. The paper explicitly certifies configurations outside that range —
  Table I footnote †, verbatim: "Also least over every configuration that satisfies (7)
  and whose moduli are all at most 474 or primes up to 246 568 393, whatever its forms,
  accumulators and epilogue order (Section III-F)." Pinned in-tree schedules are safe
  (max modulus 1201; FP4 Toom moduli 1153–1201) → API/implementation gap, not a live
  miscompute. Adjacent comment-only nit: the line-874 bound "term < M_BIG < 2^125" does
  not follow from the host's enforced `< 2^127` guard (lib.rs:746-749); the u128 sum is
  still safe for every accepted schedule (`acc + term < 2·M_BIG < 2^128`).
- #4: boundary untested; line 613 text "Flush every 512 K-tiles (K = 16,384; max |sum| <=
  1,048,576 << 2^24)" against eq. (9) with the pinned FP8 schedule (15 one-limb channels
  at radius 32 and 5 two-limb Toom channels; §IV-A: "At K = 2^14 the E4M3 configuration of
  least Q takes …") gives 2^24 exactly — zero headroom, still valid in f32.

Verified correct (complete, from the remainder):

- `raytrace_hoa.cu`: identical seeding `inc=(rid<<1)|1`, `state=seed^((rid+1)*0x9E3779B97F4A7C15)`,
  one discard; identical `pcg32_next`/`pcg32_uniform` bits (`(hi&0x1FFFFF)<<32|lo)×2^-53`;
  identical Marsaglia rejection order; identical wall/receiver/scatter arithmetic; host
  passes 128-thread blocks with zeroed buffers so unwritten bounce slots are skipped; same
  ray-major/bounce-ascending fold; bit-exact `to_bits` kernel-vs-oracle test at
  room.rs:7159.
- `ozaki2_optimal_q.cu`: u128→f64 single RNE correct incl. adversarial
  `hi=0x0020000000000001, lo=1` (rounds up); `frexp_exp_f64` subnormal path (smallest
  subnormal → −1073) matches CPU; `llrint(ldexp_zero_fma(...))` ≡ CPU `round_ties_even`
  for normal ranges; packers and mma fragment layouts verified (m16n8k32 s8/e4m3,
  m8n8k16, m16n8k64 e2m1 with sf2=0x40404040); per-chunk bounds safe (INT8 5.28e8 < 2^31;
  FP8 exactly 2^24; FP4 4,718,592 < 2^24); exact 128-bit CRT + single RNE epilogue;
  dispatch enforces `k ≤ K_max` via `ozaki_schedule_for_k` (blackwell.rs:3017-3027, used
  at 753/794).
- `fdn_bins.cu`: matches `cmat_inverse` operation for operation (first-max pivot,
  `best ≤ 1e-300 || !isfinite` singular, `__ddiv_rn(1,den)`, conj/|z|²,
  normalize-then-eliminate with cached factors, `y=Xb`, ascending channel sum); static
  shared ≈34 KB < 48 KB; launch `grid=(bins), block=128`, singular flag checked
  (lib.rs:3748-3752).
- `ozaki2_blackwell_mma.cu`: constants, code LUTs, fixed epilogue — no defect.
- Other kernels clean: `goldilocks_ntt` (except the `channel_mask` shift issue),
  `bem_aca`, `bem_matvec` (arithmetic; only the addend claim is wrong), `fdtd_3d`,
  `fdtd_rlc`, `fdn_tail`, `velvet_noise`, `stockham`.
- Audit machinery: PTX `fma.rn/mad.rn` ban; SASS DFMA/FFMA/HFMA2/DMAD/FMAD scan with
  zero-multiplicand RZ exclusion and per-kernel `ieee_div_sqrt` allowance; all 14 kernels
  compiled/audited; multi-arch audit covers `ozaki2_blackwell_mma.cu` only (optimal-Q arch
  bodies covered by live bit-exact tests); `fma_probe` is a correct positive control.
- `abras-verify/src`: `checks.rs`, `signal.rs`, `reference.rs`, `main.rs` (17 groups,
  `--require-all`/`--require-cuda` gate semantics), `fma_probe.rs`, `validate_room.rs`
  (selftest + sabotage discriminates) — no defects; `serde_json` is a declared dependency.
- Addendum cross-checks (arXiv:2609.37693 PDF+HTML, arXiv:2504.08009, arXiv:2602.02549
  over proxy 127.0.0.1:2080): Table I Q values match the pinned schedules (E4M3 30, E2M1
  59, INT8 16 at K=2^14); K_max arithmetic obeys eq. (9)/(10)/(12); CRT reconstruction
  matches arXiv:2504.08009 eq. (9)/(12); epilogue order matches §V-D; the E2M1 "block
  scale is 1" sentence reconciles with the repo's scale-2.0 encoding via the paper's
  `e_S = 1` alphabet definition (documented at `ozaki2_optimal_q.cu:659-666`,
  `lib.rs:911-914`).

Status: audit closed; 5 Low findings queued for the fixer phase (docs-only for #1/#4, API
guards for #2/#3, portability for #5). gate-sweep idle.

---

## Audit consolidation — plus-audit (read-only; unmask/plus/upmix/externalization/localization) — 16:2x

Coverage: `localization.rs` (5,282 lines), `externalization.rs` (2,431), `upmix.rs` (4,735)
and `unmask.rs` read end-to-end earlier; this session completed `plus.rs` — all non-test
code except the device-resident CUDA branches (`process_hop_ntt_cuda`, `spectral_mac_gpu`,
`run_mac_decode_gpu`) and the 6.8k-line test module, which were reviewed for their
alignment/latency contracts. Evidence (log-only, no audio): two targeted tests run —
`nupola_float_matches_direct_convolution` ok (3.79 s); `nupola_matches_uniform_reference_float_and_exact_ntt`
ok (111 s). No file edited; no audio state touched.

| # | Sev | Location | Finding |
|---|-----|----------|---------|
| 1 | MEDIUM | `externalization.rs:1922-1923` (test 2262-2272) | `combined_deviation` multiplies the ILD-TSD term by the reverberation weight `c` (gamma): `c * (b_ild*ild + b_sg*sg + b_ild_tsd*ild_tsd)`. Spec: Li, Baumgartner & Peissig 2020, Eq. 8, as implemented by the authors in AMT 1.4.0 `li2020.m:263`: `delta_m = gamma * ( b_ILD*ILD_deviation + b_SG*delta_xi) + b_ILDTSD*norm_ILD_std_mean;` — the ILD-TSD term is OUTSIDE gamma. Identical only when gamma = 1; with `b_ILDTSD = 2.8` the error is `(1-gamma)*2.8*ILDTSD`, enough to move the Eq. 9 rating. The unit test at 2262 encodes the same wrong grouping (0.405; the paper's value is 0.475). |
| 2 | MEDIUM | `plus.rs:5497-5507` (doc 5491-5496; tests 11753-11772) | `engine_latency_samples` reports one scheduling block of latency the engine does not have — `pre_delay + nupola.hop` (128 @48 kHz) for the Gardner engine, `pre_delay + ola_hop` (2048) for the uniform UPOLA engine. The engine's own contract is sample alignment with direct FIR convolution: `nupola_direct_convolution` (11480-11513, `y[t+k] += h[k]x[t]`) and the two passing tests above; the uniform engine is bit-identical to NUPOLA on the same bank, so both are zero-block-latency (only the ~1 ms pre-delay baked into the kernels remains). The tracked facade already uses the correct value (`LateHoaBusEngine::latency_samples` = `full.latency_samples()` = pre_delay, plus its own one-hop staging at 9341). Consequence: `abras-pipewire/src/run.rs:418-420` delays the dry BS.775 bypass by one extra block (128 or 2048 samples) relative to the wet path — a 2.7/42.7 ms wet-dry misalignment and comb on crossfade — and the latency reported at run.rs:1734 is overstated by the same block. The in-file test `nupola_engine_latency_stays_under_fifteen_milliseconds` asserts the overstated formula, so it cannot catch this. |
| 3 | MEDIUM | `plus.rs:1760-1788` (vs 1651-1658, 2748-2780; module doc 19-27) | Measured/BEM direct branch: when `--sofa` or `--head-mesh` supplies the direct layer, `synthesize_direct_spectrum` is skipped, so `bass_mono_hz` (LR4 bass-mono), `use_warped_decorr` (rear all-pass) and `pinna_shelf_db` (user tone shelf) are silently ignored — the branch copies the IR, scales it and returns. `bass_mono_hz` is consumed only inside `synthesize_direct_spectrum` (1651, 2750-2780), while the module doc promises the LR4 crossover unconditionally ("keeps sub-bass phase-coherent (IC >= 0.97)", plus.rs:19-21). Changing `--plus-bass-mono` with `--sofa` only changes the cache key, not the bank. Silent no-op of a documented guarantee on the personalized path; if intentional it must be documented/reported. |
| 4 | LOW | `upmix.rs:4691-4692` | Stale test comment: "`StnDecomposer::latency_samples()` (9,214 at 48 kHz)" — current arithmetic is `n_fft + h_half*hop − 1` per stage (stn.rs:196-197): stage 1 = 8192 + 2*2048 − 1 = 12,287, stage 2 = 512 + 4*128 − 1 = 1,023, total 13,310 (stated correctly at upmix.rs:2513-2514; 9,214 corresponds to the pre-clamp h_half = 1). |
| 5 | LOW | `localization.rs:2718-2722` | `bessel_ratio` high-kappa branch: the asymptotic I1(κ)/I0(κ) cubic coefficient is `-0.0625/κ³`; the correct series term is `-1/(8κ³) = -0.125/κ³` (verified numerically: residual vs the true ratio is −2.34e-9 at κ=300 with the code's coefficient vs −2.43e-11 with −1/8). The doc claims "accurate to O(κ^-3)" but the retained term is off by 2×. The reference `fitting.py::_bessel_ratio` uses only the two-term expansion; affects `kappa_from_sigma_deg` for sigma < ~1.8° by ~1e-9 in the ratio. |
| 6 | LOW | `externalization.rs:630, 635` | `ext_itit` ITD/IID JND gates use `>` while sibling helpers (610-611 `ext_jnd_ratio`, MI path) use `>=`, documenting that "the AMT zeroes delta < JND, so a difference exactly at the JND is kept"; `ext_itit` drops a difference exactly at 20 us or 1 dB. Float-equality corner only. |

Status: 6 findings queued for the fixer phase. The 3 Medium items are release-relevant:
#1 changes the externalization rating path (AMT grouping), #2 changes PipeWire wet/dry
alignment and the reported latency, #3 is a documented guarantee that silently no-ops on
the personalized (`--sofa`/`--head-mesh`) path.

## Audit consolidation — room-bass retraction + addendum — 15:49

Finding 1 of the room-bass audit (`room/fdn/diff.rs:650-653`: the comment on GFDN
Eq. (20) dividing by N′√N′−1 vs the shared `sparsity_denominator(n) = n·(√n−1)`) is
**RETRACTED**: re-reading the paper's LaTeX verbatim shows the paper's total loss does
divide by N′√N′−1 while the released implementations use N(√N−1); the code comment is
correct. One citation nit remains: the sparsity formula is an unnumbered `align*` display,
not Eq. (20) (Eq. (20) is the total loss).

Open items retained:
- `room.rs:5410-5411`: "−0.45 dB over the longest tail" contradicts
  `g_dc = 10^(−3τ/T60)` with the T60 clamp at 5 s (room.rs:1691, 1695-1696 → 12 dB/s):
  −3.90 dB over the 0.32533 s tail, −7.94 dB at the 0.66167 s ceiling, −1.73 dB at the
  0.144 s floor.
- `room.rs:5263`: `tail_duration_s.clamp(0.144, n_fft as f64 / fs - pre_delay_s - 0.02)`
  panics when `n_fft < 7,920` @48 kHz (public entry
  `synthesize_hybrid_room_reflections_with_cuda_and_head_tracking`, room.rs:5069; the
  smallest test grid is 8,192). The clamp bounds must be ordered/validated.

## Implementation spec — binaural transducer coupling, DTF bridge, HyprEQ port (operator-supplied, trusted) — 15:52

Provenance: operator-pasted design text (two parts, Russian source), treated as trusted.
Recorded in English with every formula and constant preserved; no simplification.
STATUS at HEAD cbc951c (checker ledger 17:3x): task 5 pinna–ITD decoupling is already
implemented (sofa.rs:359-520; CLI scan_main.rs:957-972, Woodworth-derived radius); task 1
is implemented (AutoEq parser hptf.rs:131-700 + PCHIP pchip.rs:1-525; hptf.rs wires
`Pchip::new(...).eval(...)` at :1341-1380 from `process_measurement` :1274, with the old
piecewise-linear rule surviving only under `ABRAS_SABOTAGE_PCHIP_LINEAR`; verified
2026-12-04: test `hptf_profile_interpolation_is_fritsch_carlson_pchip` :7173-7193, hptf
suite 82/82, sabotage red at :7181); task 2 has only the reusable
fft::minimum_phase_spectrum piece (fft.rs:278-299). Missing: QP Global Fit core (task 2),
FEC priors (3), the KB5000 bridge (4), the CLI modes (6), the Regime-2 bake (7), and all
acceptance criteria. All downstream work must
web-research the primaries (Hammershøi & Møller 1996; Møller 1995; Baumgartner & Majdak
2021; Olive & Clark AES 2025 Harman KB5000_7; Algazi ITD/`r_eff`; RBJ; HDF5/AES69) via
`mcp__scrapling__make_request` over proxy `http://127.0.0.1:2080`, pull the PDFs, and
extract formulas verbatim.

### A. Transducer coupling classes (physics the pipeline must respect)

1. **Open-back — the reference case.** Free-air equivalent coupling (FEC) is the condition
   under which a virtual HRTF at the eardrum matches a real loudspeaker in a room
   (Hammershøi & Møller 1996 — the basis of HUTUBS): the acoustic impedance outside the
   ear canal must equal free air. Open cups are acoustically transparent (no sealed
   compression chamber, no cup standing waves). HUTUBS (pp52/pp61/pp36) were measured
   with a blocked-meatus microphone; the listener's own canal then supplies its native
   quarter-wave resonance at ~2.8–3.0 kHz, with no occlusion pressure — the brain accepts
   the externalized scene faster.
   - **Requirement in `hptf.rs`:** the open-back driver illuminates the pinna from the
     side, so the sound passes the real pinna once on the way to the canal. Enforce
     **DTF normalization** (Diffuse-Field Equalization SOFA): divide out the subject's
     diffuse field from every direction, `DTF(θ,φ,f) = HRTF(θ,φ,f) / HRTF_DF(f)`, plus
     the headphone's own FR profile (AutoEQ / DF target / in-ear mic measurement). This
     removes the "double pinna" and leaves only the directional peaks/notches.
2. **IEM — canal-entrance coupling, one advantage and two traps.**
   - Advantage: zero parasitic real-pinna reflections — the driver fires straight into the
     canal past the concha, so the real pinna cannot fight the SOFA pinna (the ideal
     "Binaural Synthesis at the Canal Entrance" condition).
   - **Trap 1 — half-wave resonance of the sealed canal, 7.2–9.2 kHz.** The occluded tube
     (~13–15 mm from tip to eardrum) becomes a hard λ/2 resonator producing a +8…+12 dB
     standing peak between 7.2 and 9.2 kHz (depth-dependent). The N1 elevation notch sits
     at 7.0–7.8 kHz on the horizon and ~9.5 kHz above; an IEM peak landing in N1 fills
     the notch and smears vertical localization (.4 ceiling, front/back). Mitigations:
     memory-foam tips / deep insertion (damps the peak 4–6 dB vs smooth silicone), plus a
     5→12 kHz sine sweep in abras to find the offending 7.8–8.5 kHz peak and place one
     narrow parametric notch (−5…−7 dB, Q = 6).
   - **Trap 2 — factory "foreign pinna gain" at 2.8–3.5 kHz.** Harman IE / JM-1 / DF-tuned
     IEMs already carry a +10 dB 2.8–3.5 kHz hump emulating the KEMAR/711 average ear;
     raw pp52 already has the listener's concha resonance (+10 dB at ~4.4 kHz). Summing
     both → +20 dB, "megaphone" coloration. Correct handling: DTF-normalize the SOFA,
     and/or subtract the IEM's 711/Harman IE diffuse target over 2.5–5 kHz and replace it
     with the subject's own diffuse field (pp52/pp61), so the IEM takes on the timbre of
     the 21-mm concha (4.4 kHz), not the average plastic ear.
3. **Closed-back (JBL Live 770NC, measured on a GRAS 43AG KB006x + 711 clone, Filk).** Raw
   errors: +6.60 dB @ 160 Hz cup boom, −2.60 dB @ 455 Hz, +2.45 dB @ 1.05 kHz nasal honk —
   must be EQ'd out or the cup resonance locks the sound inside the head. Artifact notch
   at 5424 Hz measured +11.26 dB on the ~18 mm KB006x concha; the operator's concha
   d1 = 21.0 mm (16 % larger) moves the driver–pinna interference node down to
   ~4.7–4.8 kHz, so a full +11.26 dB AutoEQ boost at 5424 Hz would ring at 5.4 kHz — the
   QP solver's weights and 3.00 dB adaptive knee pull the boost back to +9.02 dB
   (−2.24 dB). Closed-back FEC prior: +1.50 dB peak @ 7 kHz (Møller 1995: the sealed cup
   lowers eardrum transfer ~1.5 dB at 6–8 kHz vs free air), restoring energy exactly at
   the N1 notch.

### B. Why naive HyprEQ ⊕ abras doubles pinna and bass

Downstream Harman target (Olive & Clark 2025):

```
T_Harman_KB5000_7(f) = DF_KB5000(f) × G_Harman_Room(f)
```

— KB5000 diffuse-field pinna (+10 dB @ 3–4.5 kHz) times room bass shelf (+6 dB < 105 Hz)
plus room slope. abras already contains (i) the subject's pinna DF in raw
`pp52_HRIRs_measured.sofa` (+10 dB @ 4.4 kHz) and (ii) the room's bass/slope in its
FDTD+FDN stage. Multiplying raw abras output by a plain Harman KB5000_7 chain stacks two
pinnae (≈ +20 dB @ 3–5 kHz) and two rooms (Harman +6 dB shelf on top of the FDTD bass).

### C. Binaural FEC bridge ("Regime 1" — active now, with downstream EQ)

When a downstream EQ (HyprEQ with Harman KB5000_7 target, mpv `/etc/mpv/ir.wav`) is
already in the PipeWire chain, abras must emit the **KB5000-bridged DTF** rather than the
raw HRTF:

```
H_abras_out(θ,φ,f) = [ HRTF_pp52(θ,φ,f) / DF_pp52(f) ] · Reg_{±3.5 dB}( DF_pp52(f) / DF_KB5000(f) )
```

- `DF_u(f)` = the subject's diffuse field over the full sphere, area-weighted by `cos(el)`.
- Term 1 = pure 3-D directional DTF (no double pinna).
- Term 2 = regularized bridge shifting the concha peak from the stand's ~3.8 kHz to the
  listener's 4.4 kHz — total shift on the order of ±2.5 dB; the regularizer clamps to
  ±3.5 dB.
- Downstream cancellation identity:
  `DF_KB5000 · [DF_pp52/DF_KB5000] · HRTF_pp52/DF_pp52 = HRTF_pp52` — the KB5000 pinna
  cancels mathematically; at the JBL 770NC eardrums what remains is 100 % the subject's
  HRTF plus the FEC prior (+1.50 dB @ 7 kHz), the cut cup boom (160 Hz), and the
  regularized 5.42 kHz artifact.

### D. Port tasks — HyprEQ solver into `crates/abras-core/src/hptf.rs`

1. **Profile parser + PCHIP (Fritsch–Carlson)** carried over from HyprEQ; measurement
   ensembles from public sources (AutoEQ, Fiik, etc.).
2. **QP Global Fit** with the noise-model weights
   `w(f) = 1 / (σ_r²(f) + σ_rig²(f) + σ_fec²(f))`, adaptive half-octave knee at 3.0 dB,
   and **64-bit minimum-phase Hilbert FIR** synthesis.
3. **Three FEC priors:** `ClosedBack` (+1.50 dB @ 7 kHz, e.g. JBL Live 770NC),
   `OpenBack` (~0 dB free-air coupling), `Iem711` (parametric anti-resonance notch for the
   7.2–9.2 kHz insertion resonance).
4. **`normalize_sofa_to_kb5000_bridge()` in `sofa.rs` / `hrtf_dataset.rs`:**
   - compute `DF_umin(f)` over all sphere directions with `cos(el)` area weights;
   - divide every HRIR by `DF_umin(f)` → pure `DTF_u(θ,φ,f)` (no double pinna);
   - multiply by the regularized bridge `Reg_{±3.5 dB}( DF_umin(f) / DF_KB5000min(f) )`.
5. **Pinna–ITD decoupling:** extract the minimum-phase core from each HRIR and scale the
   fractional ITD delay by `r_eff,user / r_eff,subject` (Algazi formulation, from
   `--head-circ-cm 60`).
6. **Two output modes (CLI and PipeWire `g6_ct_downmix`):**
   - `--downstream-eq kb5000_7` — default for the operator's setup (`/etc/mpv/ir.wav`):
     abras emits the KB5000-bridged DTF and expects the final convolution in mpv
     (`[audio-stereo-to-pro1]`) or the PipeWire post-convolver (`g6_ct_downmix`).
   - `--headphone <model>` — standalone for users without an `ir.wav`: abras bakes the
     HyprEQ filter into HRIR/BRIR at startup; no external files, fully self-contained.
7. **"Regime 2" — native port:** the in-pipeline HyprEQ target is NOT Harman KB5000_7 (it
   carries room bass) but clean `DF_KB5000 + ClosedBack FEC (+1.50 dB @ 7 kHz)` (or
   `DF_711` for IEM). The 64-bit min-phase `H_HP_inv(f)` (`--global-fit --regularize auto`,
   3.0 dB knee, σ_r²+σ_rig²+σ_fec² weights) is convolved **once at startup** into every
   direction of the ITD-adapted `pp52_HRIRs_measured.sofa` and baked into the BRIR/SOFA
   before realtime — **zero additional realtime cost**: no separate 65536-tap convolver in
   PipeWire; headphone correction + FEC + the listener's pinnae + room all run inside the
   single NUPOLA engine.

### Done criteria (for the impl lane)

- Bridge is an identity on the downstream chain: pp52 → bridge → KB5000_7 chain ≈ raw
  pp52 within a stated bound (knob-off path bit-exact or documented tolerance), with the
  pinna-doubling lobe provably absent (measure 3–5 kHz energy vs both alternatives).
- FEC prior curves match the stated constants (ClosedBack +1.50 dB @ 7 kHz ± tolerance;
  OpenBack ≈ unity; Iem711 notch placement/parametrics exposed).
- `normalize_sofa_to_kb5000_bridge()` sabotage tests: removing `cos(el)` weighting,
  removing the ±3.5 dB clamp, or skipping the DF division must each turn its contract red.
- Both CLI modes covered by contract tests with fixtures; missing fixture = fail, never
  skip.
- Realtime path unchanged (no new per-sample cost): prove via the existing kernel/alloc
  gates.

Status: queued for the impl phase (after the audit consolidation / checker → fixer
queue). No agent assigned yet — bem-fmm (hptf/sofa domain) is the natural owner once its
fixer batch clears.

## Acceptance (testable) — HyprEQ / FEC / DTF bridge

Every row names an existing test and the bound is the assertion inside it; a
missing fixture is a typed failure, never a skip. Tests are cited by symbol
because line numbers drift.

| criterion | numeric bound | gate (named test) |
|---|---|---|
| Profile interpolation is Fritsch–Carlson PCHIP | max abs(interp − PCHIP) < 1e-12 at 130/300/700/1500/2100 Hz; differs from piecewise-linear by > 1e-3 at 150 Hz | `hptf_profile_interpolation_is_fritsch_carlson_pchip` (`abras-core/src/hptf.rs`); sabotage `ABRAS_SABOTAGE_PCHIP_LINEAR` |
| Ensemble statistics match the HyprEQ fixture | RMS, median, MAD and upper-variance bins within 1e-12 over 6 curves × 7 bins; default alpha = 1.0 | `ensemble_rms_curve_matches_the_hypr_eq_fixture`, `ensemble_upper_variance_matches_the_hypr_eq_fixture` |
| Closed-back FEC prior | +1.50 dB @ 7 kHz (abs err < 1e-12); exactly 0 dB at 100/2k/16k/24k Hz; monotone rise between | `fec_closed_back_matches_moller_1995_peak` |
| Open-back FEC prior | exactly 0 dB at 20/440/7k/20k Hz; a negative frequency is a typed error | `fec_open_back_is_the_unity_reference` |
| IEM711 notch | −6.00 dB at 8.2 kHz (abs err < 1e-9); abs(response) < 0.05 dB at 2k/16k Hz; spec band 7.2–9.2 kHz, Q = 6, one narrow notch | `fec_iem711_notch_placement_depth_and_validation` |
| FEC uncertainty sigma | ClosedBack 1.5 dB @ 7 kHz (<1e-12), OpenBack 0, IEM711 2.5 dB @ 7 kHz (<1e-12); 0 away from the band | `fec_uncertainty_sigma_peaks_follow_the_coupling_model` |
| sigma_total is root-sum-square | [3,1] + [4,0] + [0,2] → [5.0, sqrt(5)]; mismatched lengths refused | `total_sigma_is_the_root_sum_of_squares` |
| abs(S)^2 regularized inversion | HyprEQ fixture (−4.87, 4.26, 9.7) → 0.177 dB ± 0.005; D = S·G identity < 1e-12; beta=0 → 6.0, beta=inf → 0.0 exactly | `regularize_correction_matches_the_hypr_eq_fixture_and_identity` |
| Global QP fit, unconstrained | matches the closed form < 1e-9 and takes exactly 1 iteration when no box bound is active | `global_fit_unconstrained_matches_the_closed_form_solution` |
| QP noise weights | each bin within 1e-9 of w·r/(w+lambda0); the low-sigma bin exceeds the high-sigma bin by > 5 dB | `global_fit_weights_follow_the_noise_model` |
| QP box bounds / missing bins | clipped bins within 1e-6 of the bound; a NaN (unmeasured) bin stays at its anchor < 1e-9; every bin inside the box | `global_fit_respects_box_bounds_and_leaves_missing_bins_at_the_anchor` |
| Adaptive knee | floor exactly 3.0 dB (<1e-12); a 10 dB comb leaves the floor (>10 dB); knee equals max(3, tail_factor × quantile) < 1e-12 | `adaptive_knee_has_a_3db_floor_and_follows_the_residual_tail` |
| Minimum-phase FIR | late-half energy < 1e-6 of total; peak tap < 16; magnitude error < 1e-6 dB at 375 Hz (0 dB) and 18.75 kHz (−20 dB); non-power-of-two FFT and non-finite scalars are typed errors | `minimum_phase_fir_is_causal_with_the_requested_magnitude`, `minimum_phase_fir_rejects_malformed_requests`, `minimum_phase_fir_rejects_non_finite_synthesis_scalars` |
| KB5000 bridge clamp | ±3.5 dB (`KB5000_BRIDGE_CLAMP_DB`); a +10 dB request lands at 10^(3.5/20) (<1e-9) | `kb5000_bridge_clamps_the_ratio_to_three_point_five_db` (`abras-core/src/sofa.rs`); sabotage `ABRAS_SABOTAGE_DTF_NO_CLAMP` |
| KB5000 DTF division | H/DF = 1 per bin; a target 2.5 dB above DF gives 10^(−2.5/20) (<1e-9); skipping the division doubles the impulse | `kb5000_bridge_divides_out_the_diffuse_field`; sabotage `ABRAS_SABOTAGE_DTF_SKIP_DF_DIVISION` |
| Downstream identity (no double pinna) | bridged × 10^(DF_KB/20) = raw HRIR < 1e-9; the 3–5 kHz pinna-doubling lobe is absent by this identity | `kb5000_bridge_is_the_identity_on_the_downstream_chain` |
| cos(el) diffuse-field weighting | two-direction fixture → DF = 3.0 (+9.5424 dB) < 1e-9; uniform weights would give +11.139 dB (>1 dB apart) | `diffuse_field_weights_directions_by_cos_elevation`; sabotage `ABRAS_SABOTAGE_DTF_NO_COS_WEIGHT` |
| Bridge target validation | empty, repeated, descending and zero-frequency targets refused; one knot is a constant target | `kb5000_bridge_validates_its_target_curve` |
| Bridge report | clamped-entry count and max requested/applied dB; applied ≤ 3.5 dB | `kb5000_bridge_report_counts_the_clamped_entries`, `kb5000_bridge_report_is_quiet_inside_the_clamp` |
| CLI downstream mode | flat target on a +10 dB head: clamp_db 3.5, max requested 10.0, max applied 3.5; an unclamped bridge under sabotage exits 2 and names the ±3.5 dB clamp; missing SOFA / unknown target / missing baseline are typed refusals | `downstream_eq_target_that_clamps_vs_one_that_does_not`, `downstream_eq_refuses_an_unclamped_bridge_under_sabotage`, `downstream_eq_refuses_a_missing_sofa_unknown_target_and_missing_baseline` (`abras-cli/tests/downstream_eq_cli.rs`) |
| Realtime cost | no new per-sample stage: the bake runs before realtime; existing kernel and alloc gates unchanged | `regime2_bake_costs_one_convolution_per_hrir_and_keeps_the_realtime_interface` (`crates/abras-core/src/sofa.rs:7368`; sabotage `ABRAS_SABOTAGE_REGIME2_REDUNDANT_FFT`), relay alloc gates |

## Implementation spec — Easy Mode Master (operator) — 15:53

A guided wizard for users who do not want to understand the DSP knobs: answer a few
questions, click a few buttons, get a ready profile. Requirements:

- **Questionnaire → auto-selection.** Questions cover at least: headphone class
  (open-back / closed-back / IEM), content (games / music / movies), existing scan vs no
  scan, room size, and platform. The wizard maps answers to concrete settings: FEC prior +
  DTF mode from headphone class; room preset / renderer chain (GFDN / FDTD / hybrid) from
  content + room; HRTF source from scan availability.
- **Best-measurement selection.** Without a scan, run the GFDN/room-parameter estimator
  and pick the best-matching measurement/preset for the user (e.g., default HUTUBS pp52;
  select by room estimates and content). With a scan, the photos path (scanner support)
  drives the existing scan pipeline end-to-end: photos → mesh → personalized HRTF.
- **One-click build.** The wizard dispatches the existing pipeline (scan if requested →
  HRTF/bake → room synthesis → install to the daemon/PipeWire), shows progress, and ends
  "ready". No manual DSP steps required anywhere along the default path.
- **Transparency.** Every auto-chosen value is shown with a one-line "why" (which answer
  or measurement produced it) and is still overridable afterwards; choices are logged.
- **Reuse, don't fork.** All steps call the existing modules (scan, hrtf_dataset, pipeline,
  bake, settings); no duplicated rendering logic. The chooser heuristics get unit tests
  and at least one sabotage leg each (forcing a wrong pick must go red).
- **Done criteria:** a fresh profile with zero prior knowledge, ≤ a handful of questions
  and clicks, produces a working profile (render + verify pass); missing scan/fixture
  fails loudly instead of silently defaulting.

Status: queued; touches GUI (scan-cli domain), scan pipeline and settings. Needs the
GUI meter/panel work finished first.

## Acceptance (testable) — Easy Mode Master

N = 5 required answers, one named mapping test each; one numeric match
threshold for the no-scan best-measurement path. Each row names an existing
test; a missing scan or fixture is a typed error, never a silent default.

| criterion | numeric bound / rule | gate (named test) |
|---|---|---|
| Q1 headphone class → FEC prior + DTF mode | 3 classes (open-back / closed-back / IEM711); every class carries its FEC and DTF into the bake step | `every_headphone_class_carries_its_fec_and_dtf_into_the_bake_step` (`abras-core/src/easy_mode.rs`) |
| Q2 content + Q4 room → renderer chain | full 3×3 matrix maps to GFDN / FDTD / hybrid | `content_and_room_select_the_renderer_chain_matrix` |
| Q3 scan present → personalized HRTF | an existing capture dir selects the scan/HRTF source and carries its path | `an_existing_scan_capture_dir_selects_the_personalized_hrtf` |
| Q3 scan absent → measured default | HUTUBS pp52 with a one-line why | `without_a_scan_the_default_hutubs_pp52_is_chosen_with_a_why` |
| Q5 platform → install step | platform answer and its entry point carried into the install step | `install_step_carries_the_platform_answer_and_its_entry_point` |
| Best-measurement match threshold | winner's RT60 within a factor 2.0 either direction (`MAX_RT60_RATIO = 2.0`); score = 0.60·RT60 + 0.25·size class + 0.15·content fit; exact ties to the smallest id | `exact_room_and_content_match_is_picked`, `distant_candidates_fail_the_match_threshold` (`abras-core/src/room/estimate.rs`); sabotage `ABRAS_SABOTAGE_MEASUREMENT_THRESHOLD` |
| Best-measurement selection end to end | exact small-room IR → pp52 default; content breaks a tie between otherwise identical candidates; theater-sized film IR → stage preset; an unanalysable IR is a typed `MeasurementUnavailable` | `an_exact_small_room_measurement_selects_the_pp52_default`, `content_breaks_a_tie_between_otherwise_identical_measurements`, `a_theater_sized_film_measurement_selects_the_stage_preset` |
| Loud failures | missing scan dir / missing HUTUBS fixture is a typed error naming the exact path; scan + measured IR is refused as ambiguous; a missing capture dir is refused before any step is built | `a_missing_scan_capture_dir_is_a_loud_error_with_the_path`, `missing_hrtf_fixture_is_a_loud_error_with_the_exact_path`, `a_scan_and_a_measured_ir_are_refused_as_ambiguous`, `a_missing_capture_dir_is_refused_before_any_step_is_built` |
| Sabotage legs | forcing a wrong pick, chain, threshold, distance term, content term, tie-break or room estimate turns its test red | env switches in `easy_mode.rs` / `room/estimate.rs`: `ABRAS_SABOTAGE_EASY_MODE_*`, `ABRAS_SABOTAGE_MEASUREMENT_*`, `ABRAS_SABOTAGE_ESTIMATE_RT60` |

Questionnaire: `Questionnaire` (`abras-core/src/easy_mode.rs:915`). Required
answers: `headphone`, `content`, `scan`, `room`, `platform`. Optional
refinements: `listening`, `measured_ir`, `hutubs_dir`, `hptf_target`,
`live_playback`, `pipewire_bin`. The earlier audit blocker is gone: the room
estimator exists (`estimate_room`, `abras-core/src/room/estimate.rs`), so the
best-measurement path above is implemented behavior, not a stub.

## Implementation spec — full Windows support: HeSuVi 14-ch WAV, Equalizer APO, VST3+CLAP relay plugins (operator) — 15:54

- **HeSuVi-compatible 14-channel WAV export.** Seven directional stereo pairs, LFE
  excluded (LFE handled by routing). Exact HeSuVi channel order, verified against two
  independent sources (websuvi README and kode54's HeSuVi→7.0 conversion code), 0-based:
  `0 FL→L, 1 FL→R, 2 SL→L, 3 SL→R, 4 BL→L, 5 BL→R, 6 FC→L, 7 FR→R, 8 FR→L, 9 SR→R,
  10 SR→L, 11 BR→R, 12 BR→L, 13 FC→R`. 48 kHz, **32-bit float only** — PCM16 is not
  written and is not claimed: kode54's HeSuVi converter requires classic tag-3 float WAVs
  (the audit at `:3013` already struck "PCM16 also accepted"; the gate-sweep outcome below
  confirms the exporter is float-only),
  per-direction IRs; abras's export convention (not HeSuVi's own): 24,000-sample (500 ms)
  response, 0 pre-roll, peak normalized to −2 dBFS — measured HeSuVi files are e.g. 5,147
  frames with a PEAK chunk between fact and data (closure-fix audit, 2026-12-02). abras
  renders the 7.1→binaural set through its existing convolution path and writes the WAV
  with `wav.rs`/`mesh_io`-style I/O (pure Rust).
- **Equalizer APO config generation.** APO is the Windows engine (a C++ APO inside
  `audiodg.exe`); abras writes the text `config.txt` it consumes: `Device:`, `Channel:`,
  `Copy:` matrix, `Convolution: <wav>` (multi-channel files are assigned round-robin to
  the selected channels), `Preamp:`, `Filter:` lines. The IR sample rate must match the
  device sample rate; linear-phase IRs impose latency ≈ half the file length. Writing our
  own APO COM DLL is possible but needs C++ conventions + signing + admin install — out
  of scope for the pure-Rust plan; generating config + WAV for the existing APO is the
  pure-Rust path.
- **WASAPI backend.** `wasapi-rs` provides safe pure-Rust playback and capture: shared and
  exclusive modes, event-driven and polled, loopback capture, streams that follow the
  default device, device/volume notifications. This gives abras a Windows daemon path
  (capture system output → render → headphones) without a driver.
- **VST3 + CLAP relay plugins ("renderers").** The plugins act as a thin plug, not as a
  DSP host: audio in → IPC to the abras host daemon → processed audio back, with latency
  reporting for host PDC (VST3 `getLatencySamples`, CLAP `clap.latency` extension), basic
  meters (reuse the daemon meter protocol — `LimiterMeters`/PPM over the IPC socket or
  shared-memory atomics), and a room/head selector exposed as enumerated plugin
  parameters (room preset + HRTF profile). Realtime constraints: no allocation or locks in
  `process()`; shared-memory ring buffers; defined behavior when the daemon is down
  (pass-through / explicit error state, never a crash). GUI editor: minimal; egui-based
  editors are the natural fit (vst3-rs has egui integration in progress) but a parameter-
  only UI must always work.
- **Pure-Rust viability (researched 15:55–16:00, sources below).**
  - CLAP plugin side: fully pure Rust and mature — `clack-plugin` (safe wrappers over
    `clap-sys`, feature-complete, MIT/Apache), high-level `nice-plug`, `truce.audio`
    (CLAP/VST3/LV2/AU/AAX framework).
  - VST3 plugin side: pure Rust is possible — `vst3-sys` (RustAudio) exposes the VST3 COM
    objects/interfaces as raw but usable Rust; `vst3-rs` wraps them in safe traits
    (Windows-tested, egui GUI in progress, described as heavy development). **Licensing
    caveat:** the VST 3 SDK is dual-licensed GPLv3 / Steinberg proprietary — the license
    choice must be resolved before distributing a VST3 build (CLAP is MIT/Apache and can
    ship unconditionally; VST3 can be an opt-in feature/build).
  - Hosting third-party plugins (not needed for the relay design, but available):
    `clack-host` (safe, includes a CPAL host example), `vst3-host` (correctness-first, not
    yet realtime-tuned), `plugin_host` crate (scaffolding only, bridges stubbed).
  - WASAPI: `wasapi-rs` (safe Rust, Rust 1.85/edition 2024) as above; `cpal` also carries
    a WASAPI backend.
  - APO/HeSuVi glue is plain file generation — trivially pure Rust.
- **Sources fetched over the scrapling proxy `http://127.0.0.1:2080`:**
  github.com/jesnor/vst3-rs, github.com/prokopyl/clack, github.com/HEnquist/wasapi-rs,
  lib.rs/crates/plugin_host, hesuvi.com/equalizer-apo-basics,
  raw.githubusercontent.com/mirror/equalizerapo/master/Wiki/Configuration%20reference.txt,
  raw.githubusercontent.com/jasonclintford/websuvi/main/README.md,
  gist.githubusercontent.com/kode54/2519179722432fc00be57ffb5155715f/raw.

Status: queued as a new lane (Windows/platform) after the audit fixer phase; needs a
fresh agent (not bem-fmm/scan-cli). The plugin relay is the design the operator confirmed:
"act as a plug and just relay audio to the abras host w/ latency reporting and basic
meters, room/heads selector".

### Relay reality check (pipewire-hooks checker, 17:4x)

The relay's three stated reuse assumptions are **not in the tree**: (i) LimiterMeters/PPM
over IPC — the daemon publishes only `peak_l`/`peak_r`, a sample peak decaying 0.90/block
= 42.90 dB/s at 1024/48k = 5.0× PPM II, with no input/GR/output split, and the core
`LimiterMeters` (meter.rs:374-434) is never constructed daemon-side (the GUI preview meter
is in-process only); (ii) runtime room/head selection — config is startup-only, a second
bundle is refused with a restart message (config.rs:306-309,638-644), the renderer is
built once before the streams (run.rs:1694-1708), and the protocol has no set/list command
(ipc.rs:801-818); enumerations exist (room.rs:42,84-116,179; profile bundles) but the
switch path is new; (iii) a Windows host daemon — `abras-pipewire` links pipewire 0.9
(Cargo.toml:19), is excluded from the windows-gnu gate, absent from the C5 Windows build,
and has no WASAPI/loopback anywhere (core cpal monitor is output-only).

The PCM plane is a file-player design: 8192-frame feed (170.67 ms) + 4096-frame ring
(85.33 ms) = 256 ms max, deliberately filled by a pre-buffering sender; queue depth and
feed underruns are unpublished (`PcmFeedStats` ipc.rs:1776-1788 is test-only;
`render_pcm_block` discards `pop_into`'s count, run.rs:972); fixed 48 kHz with a named
refusal; one session at a time. A real-time DAW relay needs a small **reported** pre-roll,
queue-depth/PDC-total reporting, rate negotiation, and reconnect/pass-through.

Per element: plugin shell BUILD; transport BUILD (codec REUSE); RT ring BUILD (daemon feed
reusable off-RT); latency reporting REUSE for algorithmic / GAP for PDC-total; meters
PARTIAL/REUSE for a coarse output bar, BUILD for PPM/GR; room/head GAP; Windows daemon
GAP/BUILD; host-down PARTIAL (named error yes, pass-through/reconnect no); HeSuVi WAV
REUSE `wav.rs:56-122` + BUILD the 14-ch exporter; APO config BUILD; acceptance criteria
MISSING. **Verdict: the relay is a new build, not a reuse — re-scope it around a reported
small-buffer, queue-aware transport before any relay fixer is dispatched.**

## Acceptance (testable) — full Windows support

Cross-link, not a second copy: the audited criteria are the `## Acceptance (testable)`
block in `docs/handoffs/windows-relay-design-2026-12-02.md:353-394` — HeSuVi 14-ch export,
relay-plugin ABI/RT/PDC/meters, WASAPI loopback/soak/device switch — each row naming its
gate. This heading is the cross-link the `docs` verifier requires inside the spec section;
no criteria are duplicated here.

## Queue placement — new specs (15:56)

The three specs above (HyprEQ/FEC/DTF bridge; Easy Mode Master; Windows/HeSuVi/APO/
VST3+CLAP) join the impl queue **after** the audit consolidation → roadmap/docs checker →
fixer → impl phases already in flight. No roadmap work is removed; these are additions.
Spec-research rule stays in force for every downstream agent: primaries over
`mcp__scrapling__make_request` proxy `http://127.0.0.1:2080`, PDFs pulled and formulas
extracted verbatim, no simplifications.

---

## Audit consolidation — pipewire-hooks (read-only; abras-pipewire) — 15:52

Coverage: every file read end to end — `src/config.rs` (2047), `error.rs` (150),
`format.rs` (338), `ipc.rs` (3395), `lib.rs` (52), `main.rs` (649), `mapping.rs` (379),
`ring.rs` (209), `run.rs` (4206); `tests/cli.rs` (878), `tests/ipc_socket.rs` (428),
`tests/common/mod.rs` (137). Specs: PipeWire docs (virtual sink as `PW_DIRECTION_INPUT`
capture stream + `media.class` Audio/Sink; `pw_buffer.requested`; node.latency "q/rate"),
libspa spa_pod position serialization, ITU-R BS.775-4 Table 2. No source edits; only the
BS.775-4 PDF under `target/agent-logs/pipewire-hooks/spec-bs775/` (gitignored).

Verified clean: `downmix_gains` matches BS.775 Table 2 (Fl/Fr 1.0, Fc/surrounds 0.7071,
LFE excluded per Annex 7); `slots[channel]` bound (SLOTS 18 >= max 16 channels);
`requested==0` full-capacity write (0 = no suggestion; pw-cat does the same); capture
props/roles; PCM feed/ring accounting; gain clamps; config merge matrix. In-flight
scan-cli files (`meter.rs`, gui `main.rs`/`widgets.rs`) untouched.

Findings (none High):

| # | Sev | Location | Finding |
|---|-----|----------|---------|
| 1 | Low | `ipc.rs:1357` + `1380-1385` | Every complete request line resets `next_push = Instant::now()`, and the loop's `>=` check then pushes a telemetry event immediately before scheduling the next at +interval. A subscribed client gets one extra event per request (and per refused oversized line, since :1357 also runs in that branch), so the delivered rate is `max(hz, request rate)`, not `hz`. Violates ipc.rs:25. |
| 2 | Low | `ipc.rs:1393-1394` | `respond`'s Err arm calls `error_reply(None, ...)` for every ParseError, even when the line was well-formed JSON with a valid id and the failure came later (missing/unknown cmd, bad side, bad numeric field; id is read first at 860-867). Contract ipc.rs:14-15: "id is optional and echoed on the reply" — only defensible for UnsupportedVersion, which precedes id parsing. |
| 3 | Low | `ipc.rs:1268-1286` (+ unconditional unlink 1257/1264) | `bind_listener` probes with connect, then `remove_file`, then bind: TOCTOU. Two daemons against one stale socket can both see the probe fail; one binds, the other unlinks the now-live socket and binds over it; `stop()`/Drop also unlink unconditionally. Violates the contract at ipc.rs:9-10; `tests/ipc_socket.rs:355` covers only the sequential case. |
| 4 | Low | `ipc.rs:1295-1297`, `2065-2067` | One thread per accepted connection, no cap, no idle timeout; an idle control client keeps a 50 ms-timeout thread alive forever. Socket is 0600 (same-uid only): robustness, not a security boundary. |
| 5 | Low | `ipc.rs:2090-2098` -> `2134-2135` | Oversized (>8192), non-UTF-8, or unterminated PCM handshake makes `read_pcm_line` return None and `handle_pcm_client` closes with no reply line, while every other handshake refusal answers with `pcm_error_reply` (2137-2152); the documented handshake includes a daemon error line (ipc.rs:41-45; 1612-1613). |
| 6 | Info | `ipc.rs:1654-1660` | `pub PcmFrameHeader::to_bytes` writes `payload_bytes()` as u32 unchecked; `frames` is u32, so `8*frames` overflows for frames > 536,870,911 while `frame_count` is written untruncated, breaking the grammar at ipc.rs:55. Latent: in-tree senders bounded by `PCM_FEED_FRAMES`/`PCM_MAX_PAYLOAD_BYTES`. |
| 7 | Low | `main.rs:284-291` vs `328-336` | `write_staged_mesh` `create_new()`s the staged OBJ then `write_all()`; on write failure the `?` propagates before `TempObj` is constructed, leaving the partial file behind. Contradicts the guard's contract (main.rs:270-271, 298) and the cleanup asserted at tests/cli.rs:705-708. |
| 8 | Info | `ipc.rs:966` | Sabotage doc points at `ipc.rs:2858`; the test `every_state_key_crosses_the_wire_with_its_own_value` is at ipc.rs:2960. Stale hardcoded line reference. |

C4 plain full-workspace run (no mute wrapper;
`target/agent-logs/pipewire-hooks/c4-full-plain-20261201T141700.log`): bridge_api 0/0;
abras-bridge lib 6; tests/loader.rs 9; abras bin 93; abras-scan 37; bridge_render 7;
hoa_binaural_cli 4; **abras-core lib FAILED 959 passed / 2 failed / 17 ignored (659.52 s)**;
`C4_FULL_EXIT=101`; cargo stopped at the first failing target, so remaining core
integration tests, abras-pan, abras-verify, abras-pipewire, abras-gui and doc-tests did not
run. Failures as already recorded: plus.rs:10504 (ControlRoom 0.511 vs Pure 0.621) and
upmix.rs:4721 (21 signal hops of 46; max relative hop-energy error 2.183e-16; A->B decode
gain 0.054955..0.064214).

Status: fixer queue (8 items; #3 TOCTOU is the most substantive, none blocking alone).

## Audit consolidation — spec-audit addendum (read-only; no edits/commits) — 15:5x

- **C4 fold-in (severity revised).** `upmix::tests::hoa_binaural_hop_energy_is_conserved`
  = BLOCKER, closed scope (reproduced exit 101, "only 21 signal-carrying hops in 46
  total"; energy invariant passes at 2.183e-16 vs 1e-12; upmix.rs:4721 asserts >=24, stale
  after the STN latency 13,310 change — comment :4706-4709; fixer re-derives the
  threshold). `plus::tests::academic_nuke_hankel_room_slepian_externalization_integration`
  elevated LOW -> **HIGH**, DEFERRED active (plus.rs is gate-sweep's; measured 0.511 vs
  0.621). Cross-check: checks.rs:1748-1751 documents that the Baumgartner-Majdak model
  predicts cue match against a listener template, not a monotone room-tier ordering — the
  same premise the failing verifier gate over-asserts. Fixer decision: stale test premise
  vs model regression.
- **1.8e citations (fetched via proxy 2080).** He, Tan & Gan, TASLP 2015, DOI
  10.1109/TASLP.2015.2434272 — early-access PDF fetched; verbatim p.2: the mixed signal
  is the sum of primary and ambient components, "discriminated by their inter-channel
  cross-correlations" (primary correlated, ambient uncorrelated). Lu, Liang & Shi,
  TASLP 32:200-202 (2024), DOI 10.1109/TASLP.2023.3328286 — official AS.m fetched
  verbatim from GitHub `SoundControlLab/The-analytical-solution-to-the-APES` (blob
  4125e2a3): `thta=angle(x1_re-k*x0_re); rotation_theta=exp(1i*(-pi/2-thta));
  p_=k.*x0_re.*rotation_theta; q_=x1_re.*rotation_theta;
  d_=sqrt(x_p.^2+((k*k*y_q-y_p)/(k*k-1)).^2); r_=abs(x1_re-k*x0_re)*k/(k*k-1);
  p_min=abs(d_-r_); a1_fre_AS=x1_frame.'-p1_fre_AS; a0_fre_AS=x0_frame.'-p0_fre_AS;`.
  abras: exact split upmix.rs:478-479 `a = x - p` gives `p+a = x` identically
  (2.585e-17); quadrature variant upmix.rs:426-444 is not a published form (rescale `a`
  by `sqrt((e_in - e_p)/e_a_cur)`; Parseval 5.743e-16); no circle-minimisation
  implementation exists ("circle"/"minimising" only in docs :14-15/:358; AS.m
  `d_/r_/p_min` absent). Verdict unchanged: PASS as documented deviation, now cited.
- **LOW doc precision:** upmix.rs:11-12 attributes the residual `a = x - p` to "He
  2014/2015 ASE", but the fetched 2015 preview proves only the sum model; the verbatim
  residual is in AS.m (2023). Suggested wording: "the residual form used by the
  ASE/APES lineage (verbatim in AS.m)".
- **Other spec-dependent PASSes.** 1.1 unmask owner-verified vs AMT
  `data_glasberg2002.m` + `moore2016.m` and ANSI S3.4-2007/ISO 532-2 grids (20 kHz
  −47.5 dB; sigma 8.8388 Cam; N1/N3 6.223933 vs 6.224376; ISO paywalled — the AMT
  implementations are the primary artifacts). 1.3 sparsity, 1.8a Lundeby, 1.8c BTM:
  room-bass resolved vs GFDN Eq. (20), pyrato `edc.py::_intersection_time_lundby`,
  Svensson `EDwedge1st_ir.m`, ISO 9613-1. GAP 1 dry gate consumes
  `EXT_TEMPLATE_LIMITED_DRY_GATE = 0.68` (explicitly non-paper-literal,
  externalization.rs:31, :76). PASS/GAP table unchanged otherwise.

bem-fmm status (15:5x): progressing, not blocked — all five scoped files read, 9 findings
reported; re-running primary-source verification through the proxy (Hines & Harte PDF
first, then Baumgartner & Majdak) for its addendum.

## Lane update — scan-cli meters landed (15:5x)

Operator item 1 (meters) done and gated. Per-track cards now 2× (`BAR_MAX` 20→40 px,
`GAP_MAX` 4→8, fixed card height 120→240, strip budget raised to 520 px); segmented LED
bar on the shared −36..+6 dBTP scale (28 × 1.5 dB segments, unlit backdrop per segment),
green/amber/red zones with 0 dBFS inside the red over region, separate floating hold
tick; the same `led_bar`/`level_fraction` code now drives both the card and the limiter
rack. Ballistics/persistence: each `CardDisplay` owns 20 persistent `PpmFollower` slots
(18 slots + L/R outputs) fed every frame on wall-clock dt; cards live in the
per-queue-index `Cards` registry which is no longer cleared on a new batch (was
`self.cards.clear()` in `start_with_items` — the peak wipe); a finished card keeps its
latched hold until an explicit click/reset; queue-row removal renumbers cards with the
queue; an explicit queue clear removes them. Evidence (`target/agent-logs/scan-cli/`):
`gui-meters-check.log` exit 0, zero warnings; `gui-meters-green.log` 161 passed / 0
failed / 1 ignored, exit 0; sabotage leg with three perturbations at once (inverted
`level_fraction`, `begin_batch` clearing the registry, `remove_row` skipping renumbering)
turned exactly 4 tests red and nothing else (`gui-meters-sabotage.log`, exit 101),
restored green; `rustfmt --check` exit 0; clippy `-D warnings` exit 0
(`gui-meters-clippy.log`). Note: per-slot meters still carry the VST decay on the render
thread (values survive between frames); the GUI side applies PPM Type II wall-clock
ballistics and the latch. Next: 3D CUDA panel, Profiles section, HUD viewport, then
playback.rs telemetry — same gates each.

## Lane update — scan-cli operator GUI items 2–4 landed (16:2x)

- **3D CUDA control.** The Plus panel's status+controls were extracted to
  `cuda_device_status` / `cuda_offload_controls` (gui `main.rs`), called in place on Plus
  and in a framed strip at the bottom of the 3D Spatial section; both edit the same
  `settings.plus` and call `sync_profile()` on change. `scan_cuda` on the Scan page
  untouched.
- **Profiles tab.** `ThreeDSection::Profiles` added (`ALL` is now `[Self; 7]`) with its own
  page `tab_3d_profiles`: refresh, list, Load, Render queue, and a two-step Delete (first
  click arms; only a second click on the same row deletes; any other row re-arms). Writer
  stays on Bake.
- **HUD as a real OS window.** `hud_window` now uses
  `ctx.show_viewport_deferred(ViewportId::from_hash_of("abras-hud"), ...)` (660x580
  default, min 420x260); the closure reports `close_requested` through an
  `Arc<AtomicBool>`, and `hud_after_close_request` clears `show_hud` next frame. Toggle
  preserved.
- **Brand-free sweep.** The 4 remaining "Signalsmith" mentions in
  `crates/abras-core/src/limiter.rs` comments replaced with Luff (2022); the user-visible
  string was already "Punchy (Luff + ADAA2)".

Evidence (`target/agent-logs/scan-cli/`): `cargo check -p abras-gui` exit 0, no warnings
(re-checked after the comment edit: core+gui exit 0); `cargo test -p abras-gui --bin
abras-gui` 164 passed / 0 failed / 1 ignored (was 161; +3 new: two-click delete, HUD close
latch, Profiles in tab bar); sabotage with three simultaneous perturbations (delete always
confirms, HUD latch ignored, Profiles replaced by a duplicate Bake in `ALL`) → 161 passed /
3 failed, exit 101, exactly the three new tests red; restored → 164 green; `rustfmt
--check` 0 (main.rs, limiter.rs); clippy `-D warnings` exit 0. No commits.

Next in this lane: `playback.rs` limiter telemetry (routed gap), then the queued 1.8d
`BoxcarSmoother` split.

## Checker dispatch — roadmap completeness / lane double-check (16:3x)

Three idle lanes dispatched read-only (no edits, no commits), per the consolidation
pipeline:

- **bem-fmm** → personalization/HRTF lane ledger: `hptf.rs, sofa.rs, hrtf_dataset.rs,
  bem.rs, cochlea.rs`, the new HyprEQ/FEC/DTF-bridge spec + acceptance criteria, its 12
  audit findings' fixer queue, and README/docs claims for SOFA/HRTF/HyprEQ. Output:
  item | IMPLEMENTED/PARTIAL/QUEUED/MISSING/CONTRADICTION/NOT-RECORDED | evidence | exact
  roadmap edit.
- **pipewire-hooks** → pipewire/daemon/GUI-IPC lane ledger + feasibility cross-check of
  the new Windows relay spec against what exists today (PCM feed/ring, LimiterMeters/PPM
  protocol, run.rs latency reporting, socket IPC): reuse / build / gap. Output: lane
  ledger + relay feasibility table + exact roadmap edits.
- **spec-audit** → whole-roadmap completeness and lane double-check: claimed-done without
  evidence, roadmap items with no code, code not on the roadmap, new specs missing
  acceptance criteria, stale measurements/citations, README-vs-roadmap contradictions;
  includes the audit-consolidation entries added today. Output: ranked list
  (BLOCKER/HIGH/MEDIUM/LOW) + one-line verdict.
- **gate-sweep** → CUDA/verify lane ledger: every pipeline stage × Pascal/Turing/Ampere/
  Ada/Blackwell kernel coverage and per-arch tuning (incl. the Ozaki int8→fp64
  accumulation path), its 5 findings' fixer queue, and README CUDA claims. Output:
  coverage matrix + gaps + exact roadmap edits.

Rules in force: evidence = command + output; spec research via
`mcp__scrapling__make_request` proxy `http://127.0.0.1:2080`, PDFs, formulas verbatim;
findings are reported to the lead, who records them — agents do not edit the roadmap or
any shared file. Fixers follow once the remaining reports (room-bass round 2,
scan-realdata, scan subagent, gate-sweep addendum) land.

## Audit consolidation — scan three-file subagent (read-only; apriltag36h11, mesh_io, burst3d) — 17:05

Recovered after the operator's machine restart. The Explore subagent `a5e0d17a5936904e8`
(spawned by scan-realdata; marked finished pre-restart, transcript at
`.../356e413a-.../subagents/agent-a5e0d17a5936904e8.jsonl`) audited the three scan-lane
files not owned by the other audit lanes. Its report had never been relayed before the
reboot.

Findings (1):

| # | Sev | Location | Finding |
|---|-----|----------|---------|
| 1 | Medium | `mesh_io.rs:552-557` (+ skip paths `676-678`, `732-734`, `881-883`, `808-813`) | `Source::integer` rejects every non-integer scalar type, and the row-skipping paths use it for each list **item** (unknown elements, unknown vertex list properties, non-index face lists), not just counts/indices. The PLY spec (Turk 1998, "File Structure") allows any numerical type as the second `<numerical-type>` of `property list` (float32/float64 included); the header parser accepts float/double item types (`ScalarType::parse` 132-142) and only the count is required integer (`412-416`); `validate_header` correctly requires integer items only for `vertex_indices`/`vertex_index` (`503-507`). A spec-conforming `property list uchar float texcoord` therefore parses, then dies with `PLY list counts and indices must be integers, not float` instead of being skipped — contradicting `mesh_io.rs:14` ("Unknown elements and properties are parsed and skipped"). Fix: skip paths must use `Source::scalar` (as scalar properties already do at `537-545`). Interop only; the error is explicit, never silent corruption. |

Verified correct:
- `apriltag36h11.rs`: 587 codewords entry-for-entry with official `tag36h11.c`; `BIT_POS`
  36 entries = official `bit_x`/`bit_y`; `rotate90_36` `((w<<9)|(w>>27))&MASK36`; 4-rotation
  loop; max Hamming 2 = official default; 28 black-border + 32 white-ring samples at
  (-0.5,c)/(8.5,c); black/white mean threshold with 0.02 contrast gate; DLT homography
  with h8=1 and partial-pivot elimination; family geometry (nbits 36, width_at_border 8,
  total_width 10, non-reversed).
- `mesh_io.rs`: all 8 scalar types read for ascii + binary LE with range checks; header
  validation (format before elements, version 1.0, integer list count, required x/y/z,
  all-or-none normals); fan triangulation `(v0,vi,vi+1)`; <3-vertex/degenerate/out-of-range
  rejection; writer emits `property list uchar int vertex_indices`, zero-based, float32
  positions, no rescale; OBJ path delegated to `bem.rs:116-247` (1-based, negative
  relative, fan, 1-based writer) verified.
- `burst3d.rs`: `so3_exp` Rodrigues with Taylor guard; `so3_log` Forster Eq. (5); discrete
  Forster preintegration `Δr·Exp(ωdt)`, `Δv+Δr·a·dt`, `Δp+Δv·dt+0.5·Δr·a·dt²` with
  per-sample bias; gravity estimation and manifold preintegration equivalence (Δp−0.5gT²,
  Δv−gT); OIS scanline interpolation (clamp, empty-slice zero, height/2); Wronski OIS-SR
  zero-demosaic fusion; `micro_depth_rect` inverse-depth sweep + lower-60% trimmed
  variance; call-site preconditions (scan.rs:6685-6718, scan_main.rs:2014-2029); ns→s units
  correct.

Not counted (documented limitations / out of domain): `binary_big_endian` rejection is
explicitly documented as unsupported (`mesh_io.rs:10`); `so3_log` at exactly π is outside
Forster's open-ball `||φ|| < π` domain (normal preintegration deltas are near identity) —
docstring overstates the domain, no count.

Status: 1 finding queued for the fixer phase. Subagent slot free.

## Machine restart — swarm resume — 17:1x

Operator restarted the PC; all in-process agents were lost (only unrelated peer sessions
remain). Working tree intact (post-cbc951c edits: gui `main.rs`/`playback.rs`,
`limiter.rs`, `pipeline.rs` — uncommitted, as before). Resumed read-only checkers
(bem-fmm, pipewire-hooks, spec-audit, gate-sweep), scan-cli (playback.rs limiter telemetry
— LANDED 17:25-17:27: 166/0/1 green, sabotage red on
`playback_limiter_telemetry_is_published_only_while_a_display_watches`, clippy/fmt green;
next 1.8d BoxcarSmoother), scan-realdata (real-capture closure), room-bass (round 2:
dsp/fft/stn/loudness/batch/pcm/wav/mask/tp), plus a closure fixer for the upmix
hop-threshold BLOCKER. No commits.

## Fixer outcome — upmix hop-energy BLOCKER closed — 17:2x

- Derivation (python3): 24,000 samples / hop 512 → 46 hops; STN latency = stage-1
  12,287 (8192+2·2048−1) + stage-2 1,023 (512+4·128−1) = 13,310 = renderer latency
  14,846 − STFT OLA 1,536. Zero hops = floor(13,310/512) = 25, leaving exactly 21 signal
  hops. The old `signal_hops >= 24` literal was stale (9,214 would give 29). Measured
  max relative hop-energy error 2.183e-16 < 1e-12 → conservation holds; no signal-path
  regression.
- Fix (crates/abras-core/src/upmix.rs, `hoa_binaural_hop_energy_is_conserved`): latency
  comment 9,214 → 13,310 (14,846 − 1,536); the hardcoded threshold replaced by a
  derivation from the renderer itself —
  `stn_latency = r.latency_samples() - (HoaBinauralRenderer::n_fft(sr) - hop)`,
  `expected_signal_hops = hops.saturating_sub(stn_latency / hop)`,
  `assert_eq!(signal_hops, expected_signal_hops, …)` — so the check tracks the signal
  path, not a stale literal.
- Evidence (target/agent-logs/closure-fix/): `before.log` FAILED (0/1, "only 21 … in
  46"); `green.log`, `green-final.log` 1 passed; `sabotage.log` (delay prefill
  stn_lat+hop) FAILED EXIT 101 — "expected 21 of 46 (STN latency 13310 samples, hop
  512), got 20"; `green-restored.log` 1 passed.
- Gates: rustfmt --check exit 0. clippy `-D warnings` fails only on the pre-existing
  `pipeline.rs:2902 type_complexity` (outside the lane; with `--force-warn
  clippy::type_complexity`, clippy exits 0 with exactly that one warning — upmix.rs is
  clean). The clippy item remains in the fixer queue (line moved from the earlier 2866
  record).
- Effect: C4 core-lib failures reduce to `plus.rs:10504` alone (single-test evidence
  only; the full 959-test run was not re-executed). The plus.rs stale-premise-vs-model
  decision stays queued.

## Checker report — bem-fmm: HRTF/personalization ledger (read-only) — 17:3x

Snapshot: HEAD `cbc951c`; the five scoped files untouched. Lead re-verified the load-bearing
claims: no `normalize_sofa_to_kb5000_bridge|FecPrior|Iem711|ClosedBack|downstream-eq` hits
under `crates/`; no `pchip` reference in `hptf.rs`; no `global_fit` in `hptf.rs`/
`abras-cli`; `0.60` hardcoded at `abras-verify/src/checks.rs:1782`, `:1798`, `:2336`.

Ledger (13 rows; evidence in the report, deltas and contradictions here):

| # | Claim | Status | Evidence |
|---|-------|--------|----------|
| 1 | `prominence_at` topographic fix + sabotage | IMPLEMENTED | `hptf.rs:1376-1434`; 31 tests |
| 2 | SOFA HDF5 filter-pipeline v2 order | IMPLEMENTED | `sofa.rs:1283-1315`; 24 tests |
| 3 | BEM `flip_edges` valence fix + guard | IMPLEMENTED | six-list `vfaces` refresh for all edge classes `bem.rs:2133-2151` (fix in c72ab12); test-only `ABRAS_SABOTAGE_FLIP_WX_ONLY_REFRESH` :2231-2248 restores the w/x-only refresh; discriminating test `edge_flip_refreshes_shared_vertex_adjacency` :8684 (red 42 vs 44 faces); bem 80 pass / aca 7 pass / CUDA ACA bit-exact 1 pass (verified 2026-12-04) |
| 4 | `BlockJacobi` adjoint preconditioner | IMPLEMENTED | `bem.rs:5506-5557` (transposed `aca_entry`, wrong-adjoint sabotage) |
| 5 | Cochlea in-crate dry gate consumes the shared constant | IMPLEMENTED | `cochlea.rs:784-791` (0.68; comment names 0.652) |
| 6 | GAP 1 — verifier must consume `EXT_TEMPLATE_LIMITED_DRY_GATE` | **MISSING** | `checks.rs:1782/:1798/:2336` hardcode `0.60`; live `abras-verify --group cochlea` → `[FAIL] … dry (0.652) < 0.60`, 3 passed / 1 failed, `VERIFY_RC=1` |
| 7 | "All 17 verifier groups green" | CONTRADICTION | 11:39 snapshot; the 15:25 binary fails the cochlea group (row 6) |
| 8 | "Verified clean (no action)" for hptf/sofa/cochlea | CONTRADICTION | superseded by the 12 findings; `hrtf_dataset.rs` genuinely clean |
| 9 | HUTUBS top-K, `--sofa-out-dir`, ITD-rescaled SOFAs | IMPLEMENTED | `scan_main.rs:220-262`, `:930-982` (`customize_sofa_itd` :972) |
| 10 | `--match-hutubs` ear-graft fall-through fix | IMPLEMENTED | `scan_main.rs:12-15` doc; red→green recorded |
| 11 | BEM suite "48/0/4" | STALE COUNT | 60 `#[test]` total (53 in `mod tests` :6587, 7 cuda-gated :9493-9494), 5 ignored (`:7908,9015,9075,9110,9164`) → non-cuda **48 passed / 5 ignored**, not 4 |
| 12 | Spec preface "Nothing here is implemented yet — new scope" | CONTRADICTION | PCHIP port `pchip.rs:1-14`, AutoEq parser `hptf.rs:131-700`, min-phase `fft.rs:278-299`, pinna–ITD `sofa.rs:359-520` all exist |
| 13 | Spec task 5 "pinna–ITD decoupling" recorded as new | IMPLEMENTED (pre-existing) | `sofa.rs:359-520` (min-phase + fractional symmetric delays, `r_eff_target/r_eff_source`), CLI `scan_main.rs:957-972`; source radius is Woodworth inversion (`plus.rs:1046`) — no Algazi formulation/citation |

HyprEQ/FEC/DTF spec tasks 1–7 vs code:

| Task | Status | Detail |
|------|--------|--------|
| 1 Profile parser + PCHIP + ensembles | IMPLEMENTED | PCHIP wired in `interpolate_log_freq` (`hptf.rs:1341-1380`, called :1274; linear only under `ABRAS_SABOTAGE_PCHIP_LINEAR` :1319-1358); ensemble importer `parse_measurement_ensemble_csv` `hptf.rs:4125` (AutoEQ/Fiik docs :3566-3582) plus `parse_squiglink_tsv`; discriminating test :7173-7193; hptf suite 82/82, sabotage red :7181 (verified 2026-12-04) |
| 2 QP Global Fit + weights + knee + 64-bit min-phase FIR | IMPLEMENTED | `global_fit` hptf.rs:4492; σ weights `total_sigma_db` :4595 applied :4722-4734; 3.0 dB half-octave adaptive knee :4899-4910/:4950; f64 min-phase FIR `synthesize_minimum_phase_fir` :5305-5397 via `fft::minimum_phase_spectrum`; tests :8142/:8186/:8252/:8279, sabotage red :8207/:8268/:8294 (verified 2026-12-04) |
| 3 FEC priors (`ClosedBack/OpenBack/Iem711`) | IMPLEMENTED | constants hptf.rs:3147-3165 (`CLOSED_BACK_PEAK_DB=1.50` @7 kHz, IEM 7200-9200 Hz, −6 dB @8.2 kHz Q6), σ_fec 1.5/2.5/0 :3331; tests :8031/:8044/:8054/:8077/:8128, FEC-off sabotage red :7896/:7925/:8131 (verified 2026-12-04) |
| 4 `normalize_sofa_to_kb5000_bridge()` | MISSING | no `DF_umin`, `cos(el)` weighting, or ±3.5 dB clamp; corroborated by `docs/handoffs/rt-room-design-2026-11-29.md:397-399` |
| 5 Pinna–ITD decoupling | IMPLEMENTED (pre-existing) | as ledger row 13; fidelity gap: Woodworth-derived radius, not Algazi |
| 6 `--downstream-eq kb5000_7` / `--headphone` modes | MISSING | no CLI flags in abras-cli; no `ir.wav`/`g6_ct_downmix` path in pipewire; GUI `main.rs:5453` loads an external IR (not the startup-baked mode) |
| 7 Regime-2 bake (zero realtime cost) | MISSING | no `H_HP_inv`, no startup bake into SOFA/BRIR, no cost proof |

Acceptance criteria — ALL MISSING: bridge identity bound, 3–5 kHz pinna-doubling
measurement, FEC constant tests, the three sabotage legs (drop `cos(el)`, drop ±3.5 dB
clamp, skip DF division), fixture-gated CLI modes, realtime-cost gate (vacuously true
today).

Net: 1/7 spec tasks implemented, and it is pre-existing code.

### Part 2b — 12-finding fixer queue (all re-verified present at HEAD cbc951c)

| # | Sev | Location | Fix |
|---|-----|----------|-----|
| 1 | Medium | `sofa.rs:3641-3644` (doc :3557-3559; tests :4121-4122, :4132-4133) | writes SourcePosition `cartesian`/`metre`; convert directions to (az,el,r) and write `spherical` / `degree, degree, metre` |
| 2 | Low | `bem.rs:1983-1988` | vfaces refreshed only for `w`,`x`; add `new0→vfaces[u]`, `new0+1→vfaces[v]` (t0=[u,x,w], t1=[v,w,x]) |
| 3 | Low | `hptf.rs:1349-1366` | monotone argmax fallback assigns prominence 0.0, always rejected by default 3.0 (:1260); delete fallback or exempt it from the gate |
| 4 | Low | `cochlea.rs:19-21` | "eight cues … ITSD"; Baumgartner & Majdak 2021 §2.1 has seven; `externalization.rs:6`/`:142` exclude ITSD; fix doc to seven cues |
| 5 | Low | `sofa.rs:717-720` | dead `Msg.flags`; remove or use |
| 6 | Low | `sofa.rs:2004-2007` | dead `Btree2.rec_size`; remove |
| 7 | Low | `sofa.rs:2894-2906` | `read_normalization` discards `space`; validate `Space::Scalar` or use `_space` |
| 8 | Low | `sofa.rs:1121-1170` | `parse_dataspace` discards `pos`, ignores permutation indices when `flags & 2`; permute or return explicit unsupported error |
| 9 | Low | `sofa.rs:2607-2613` | mandatory ListenerPosition/View/Up silently defaulted; require or document + pin a test |
| 10 | Low | `cochlea.rs:16-18`, `:107-110` | Gaussian 3×3 (σ 0.5) with 2010 citation vs Hines & Harte 2012 §2.3 3×3 square uniform; fix weights + citation, re-pin NSIM (verifier prints distorted 0.3487) |
| 11 | Low | `cochlea.rs:152` | `0.5*C2` vs Eq. 5 `(σrd + C2)/(σrσd + C2)`; use `C2`, re-pin |
| 12 | Low | `cochlea.rs:153` | `.clamp(0,1)` vs Eq. 5 unclamped (−1..1); remove clamp, fix doc :86-91, re-pin |

Adjacent, not among the 12: `bem.rs:1018` presence-sensitive hook (any non-empty except
exact "0") — already recorded as a matrix-hazard boundary (L973).

README/docs contradictions:
- `README.md:605` claims the BEM `--sofa-out` is an AES69 `SimpleFreeFieldHRIR`; finding #1
  makes it non-conformant.
- `README.md:20-21`/`:23-35` + GUI `main.rs:1967` market measured HRTF + AutoEq/Oratory
  stacking; spec §B says exactly that doubles pinna/bass without the DTF bridge, which
  does not exist (`rt-room-design-2026-11-29.md:397-399`).
- `README.md:31-33` says BALD converges "the principal ear components"; the GUI
  instantiates `PersonalizationSession` (3 anatomy scalars, `main.rs:524,847`,
  `hud.rs:2055`); PCA-based `HrtfPersonalizationSession` (`cochlea.rs:455`) is used only in
  `hrtf_dataset.rs:1281,2304` tests.
- `README.md:68-69` advertise causal LR4 bass-mono on Plus; plus-audit #3: with `--sofa`/
  `--head-mesh`, `bass_mono_hz`/`use_warped_decorr`/`pinna_shelf_db` are silently ignored
  (`plus.rs:1760-1788`).
- The roadmap's historical "cochlea fixed / all groups green" claims are contradicted by
  the live verifier failure on the stale 0.60 gate (GAP 1).

Roadmap edits applied inline: `sofa/bem-fmm` status annotations (#1, #2, #5, #6, #7, #8,
#9); the spec preface now carries the implementation status (#2, #3); the 11:39
"all 17 groups green" and "cochlea red leg fixed" claims are annotated (#6, #7); the BEM
counts are corrected to 48/0/5 with the attribute breakdown (#9). The historical
"verified clean (no action)" list for hptf/sofa/cochlea (L1420-1425) is SUPERSEDED by the
15:46 audit and this ledger. README edits (#12) stay with the lead.

Verdict: pre-existing personalization machinery (PCA/BALD/ITD/SOFA I/O/HpTF/AutoEq/BEM) is
implemented and largely test-backed, but the HyprEQ/FEC/DTF bridge is 1/7 (task 5 only),
all 12 audit findings remain, and the roadmap's "cochlea fixed / all groups green" is
contradicted by a live verifier failure on the stale 0.60 gate. bem-fmm reassigned as the
fixer for the 12 findings; GAP 1 (checks.rs) held for a separate fixer.

## Checker report — spec-audit: whole-roadmap completeness (read-only) — 17:35

Snapshot HEAD `cbc951c`, tag `d5ef43c`; the tree was live during the audit (upmix.rs 17:25:56,
gui/main.rs 17:26:11). Verdict: roadmap "closed" claims overstate coverage in six places; 35
open fixer findings have no owner/order table; the three operator specs still lack testable
acceptance. Each finding carried an exact roadmap edit.

### BLOCKER

- **B1 — README status numbers contradict measured gates.** `README.md:105-107`/`:1108-1109`
  claim workspace "1,522 passed, 0 failed, 38 ignored … on this tree (2026-12-01)"; measured
  C4 plain run (`pipewire-hooks/c4-full-plain-20261201T141700.log`) = 959 passed / 2 failed /
  17 ignored, `C4_FULL_EXIT=101`. `README.md:168-169`/`:182`/`:1075`/`:1129` claim verifier
  "160 passed, 0 failed, 0 skipped (2026-11-30)"; measured
  (`lead/abras-verify-cuda-20261201T145237.log`) = 160 passed / 1 failed / 0 skipped. Root
  cause in code: `checks.rs:1782/:1798/:2336` still hardcode `e_dry.score < 0.60` instead of
  `EXT_TEMPLATE_LIMITED_DRY_GATE = 0.68` (GAP 1). **Verdict: do not cut the release on these
  numbers.** Release-gate bullet added inline above.

### HIGH

- **H1 — release ledger stale.** `:3` said `main` at `d5ef43c`; `:60-63` said the release
  subset was uncommitted — both superseded (`cbc951c`; subset committed in `0ff1c37`).
  Corrected inline.
- **H2 — the three operator specs have no testable acceptance.** Windows (`:2518-2576`):
  14-ch order verified exact against both fetched sources, but no Done block; two claims are
  unsupported by the cited sources — "PCM16 also accepted" (kode54's converter rejects
  anything but format tag 3 / 32-bit float) and "24,000-sample / −2 dBFS" (absent from both).
  HyprEQ (`:2471-2483`): acceptance is only "stated bound / ± tolerance / stated constants";
  no parser/QP/min-phase numeric criterion; no HyprEQ source/licence recorded. Easy Mode
  (`:2489-2516`): "a handful" of inputs unquantified; depends on a GFDN/room-parameter
  estimator that does not exist (no estimate_room/room-parameter fn in room.rs, room/, or
  room/fdn/). Required: a `## Acceptance (testable)` block per spec (Windows exact 14-ch
  order test, APO parse test, WASAPI loopback hash, VST3+CLAP load test, PCM16 either
  verified or scoped out; HyprEQ DTF-normalized HRTF error bound, frozen KB5000_7 constants
  with tests, min-phase FIR error bound; Easy Mode enumerated N inputs + either a specified
  estimator or no "best-measurement selection", with a numeric match threshold).
- **H3 — README engineering backlog lists shipped features as missing.** `README.md:1310-1332`
  calls out four ScrollAreas lacking `id_salt` (`main.rs:1071/1166/1383/1492`), a static
  limiter view and no live meter — all landed (`id_salt` at `main.rs:1179/1316/1592/1740`,
  `LimiterDisplay` `main.rs:4858`, `limiter_rack` `widgets.rs:2128`; roadmap `:2674-2695`).

### MEDIUM

- **M1 — README Releases table (`:1146-1151`) omits abras-scan** although `release.sh:127/134/
  179/211` stages and packages it (D11 recorded fixed).
- **M2 — audit coverage overstated.** plus-audit #4 is already fixed in the working tree
  (closure-fix logs: before red, green 1 passed, sabotage red EXIT 101 "expected 21 of 46 …
  got 20", restored green) but its queue entry was not struck (now pointed at those logs).
  Separately, the bem-fmm "verified clean remainder" is truncated at `:2159-2166`; the
  `hrtf_dataset.rs` and part of `bem.rs` coverage was never delivered — **reopen or scope
  out explicitly.**
- **M3 — 35 open fixer findings with no owner/order recorded**: bem-fmm 12, pipewire-hooks
  8, plus-audit 5 after #4, gate-sweep 5, room-bass 2, scan three-file 1, scan-cli 1.8d.
  All re-spot-checked present (sofa.rs:3643-3647 cartesian; bem.rs:1979-1982 vfaces w/x;
  hptf.rs:1362-1368 prominence 0.0; cochlea.rs:105-155 Gaussian/C2/clamp;
  externalization.rs:1922-1923 + :630-635; plus.rs:5497-5505 + :1761-1788;
  localization.rs:2718-2722; room.rs:5411 + :5263; goldilocks_ntt.cu:126/:210;
  ozaki2_optimal_q.cu:879; ipc.rs:1357/:1385; mesh_io.rs:552-557; limiter.rs:320/:890).
  The dispatcher table is maintained by the lead below the lane reports.
- **M4 — doc fix incomplete**: `docs/ABRAS_SCAN_FMM_BEM_NTT.md:37` still says "≤ 2.5 mm at
  20 kHz" vs `bem.rs:12/:896` and README at 2.873 mm; `:524` records the fix as done.
  Assigned to spec-audit as fixer.

### LOW

- **L1 — stale line citations** (drift only, content matches): scan_main :3742→:3850; bem
  D10 :1017→:936-953; plus dry_slots :1953→:1961; scan.rs :3118/:3154→:3175/:3211-3214;
  dng :1583→:1649; plus academic_nuke :10504→:10466; O1 fs::read :2747/:3536/:3749→
  :2798/:3587/:3800; audit #1.1 :1892→:1928-1982; #1.2 :4679→:5069/:5510; pipeline clippy
  :2866→:2902 (already corrected in the `:2810` section). Batch-repoint queued.
- **L2 — bitexact count stale**: README `:169`/`:182` and roadmap `:332` say 51; measured 52
  (`scan-cli/verify-bitexact-20261201-113049.log` "52 PASS"; `verify-sweep-summary.log`
  "bitexact|exit=0|52 passed").
- **L3 — brand sweep incomplete**: `abras-cli/src/main.rs:447` user-visible `--limit-style`
  help still says "(Signalsmith C^1 2-stage boxcar …)"; `:1507-1508` records the sweep as
  complete. Assigned to spec-audit as fixer.
- **L4 — release section stale on fmt/C1–C7**: `:46-53` says fmt red at
  scan_main.rs:3589, but `:741-745` shows workspace fmt green; C1–C7 are implemented in
  release.sh:117/:120/:127-134/:179/:211/:279-302 and ci.yml:141-164 with no closure entry.
  Corrected inline above.
- **L5 — README `:406-409` omits the implemented degree-3 multipole FMM** (`bem.rs:3085/
  :3208`, `fmm_degree=3`, `select_operator` :6143), describing only the p=1 dipole FMM kept
  for parity. ACA remains the production default.
- **L6 — uncommitted PreviewChain work** (`pipeline.rs` ~462-538: DC block, gain trim,
  limiter, shared with GUI preview; plus the playback telemetry) is only loosely covered by
  `:2800-2808`. Give it its own entry and a commit decision.

### Coverage notes

Claimed-done spot-checks that do have evidence: bem 48/0/4 (`bem-suite-final.log`); routing
green + late_hoa 17/0/3 (`routing-final.log:43`, `late-hoa-rerun.log`); GUI meters 161/0/1;
blackwell Kulisch (`blackwell.rs:160-180/:218`); hptf prominence (:1398-1420); room
inject_impulse_from_rest (:2002); DNG tEXt EXIF (dng.rs:1649/:1685); scan top-k
(scan_main.rs:220/:246/:253); release.sh FMA guard (:279-302); ci.yml choco removal.
Roadmap items with no code: only the three specs (queued, expected) and Easy Mode's missing
estimator. Code with no roadmap entry: only PreviewChain/playback WIP (L6). The tree was
being edited during the audit — GAP 2 and plus-audit #4 are already superseded (closure-fix).

Applied inline by the lead: H1, B1 (release-gate bullet), L4, plus-audit #4 strike. Queued:
README truth pass after the one-tree rerun (B1/H3/M1/L2/L5), M2 reopen decision, M3 dispatcher
table, L1 repoint batch, L6 commit decision. M4 + L3 assigned to spec-audit as fixer.

## Checker report — pipewire-hooks: pipewire/daemon/GUI-IPC lane + relay feasibility (read-only) — 17:4x

Snapshot HEAD `cbc951c`; `ipc.rs`/`main.rs` untouched vs HEAD. Evidence: pw-full
(108 lib + 8 bin + 19 cli + 7 ipc_socket passed, 0 failed, 1 ignored), pw-clippy-nodeps
exit 0, GUI telemetry series 166/0/1 with the exact sabotage red and restore, C5 Windows
build `WINGU_BUILD_EXIT=0` for gui/cli/core/verify (no abras-pipewire).

Lane ledger rows 11–32 (rows 1–10 in the earlier consolidation):

| # | Item | Status |
|---|------|--------|
| 11 | GUI preview limiter telemetry (PreviewChain→LimiterMeters→LimiterDisplay) | IMPLEMENTED (uncommitted) + gated — playback.rs:773-786,867-902; main.rs:4739-4745,8459-8463; 166/0/1; sabotage exactly `playback_limiter_telemetry_is_published_only_while_a_display_watches` red; restored; clippy/fmt green |
| 12 | A/B auto LUFS(A)−LUFS(dry B) match every 25 blocks | IMPLEMENTED — run.rs:901-922,936-951; state ipc.rs:397-399 |
| 13 | Input TP / GR / output TP / correlation over IPC | MISSING — README:1320-1322 admits; daemon state has only peaks |
| 14 | Renderer algorithmic latency in RunReport + summary | IMPLEMENTED — run.rs:71-88,96-129,1733-1737 |
| 15 | Latency in daemon state + HUD (samples and ms) | IMPLEMENTED — ipc.rs:400-407,1153-1158; hud.rs:760-774; gui main.rs:6278-6282 |
| 16 | Dry-B delay = renderer total latency (incl. tracked facade) | IMPLEMENTED — run.rs:416-429,835-849 |
| 17 | PipeWire `node.latency` request (quantum/rate) | IMPLEMENTED — config.rs:781-791,908-910; run.rs:1796-1817 |
| 18 | End-to-end/queue latency for PDC | MISSING — no queue depth; 8192 feed (170.67 ms) + 4096 ring (85.33 ms) = 256 ms max |
| 19 | Control protocol v1 + full command set | IMPLEMENTED — ipc.rs:1-80,795-953,1392-1432; unit + 7 socket tests |
| 20 | Socket path resolution, 0600, live-vs-stale | IMPLEMENTED (finding #3 open) — ipc.rs:129-135,1268-1287 |
| 21 | Connection thread cap / idle timeout | IMPLEMENTED — cap ipc.rs:157/2661-2674, idle :162/2746-2817, connection gauge :2447-2451/:2507-2515, tests :6671/:6735/:6782/:5009/:5050; sabotage `ABRAS_SABOTAGE_PIPEWIRE_CONN_CAP`/`_IDLE`/`_GAUGE`/`_HANDLER_IGNORES_SHUTDOWN`/`_SHUTDOWN_NOOP`; 141/141 daemon-core lib tests green |
| 22 | Telemetry rate contract max(hz, request rate) | CONTRADICTION (finding #1) — ipc.rs:1357,1380-1385 vs contract ipc.rs:25 |
| 23 | id echoed on refusal for well-formed requests | CONTRADICTION (finding #2) — ipc.rs:1393-1394; id parsed :860-867; contract :14-15 |
| 24 | PCM header payload u32 overflow | INFO (finding #6) — ipc.rs:1654-1663 |
| 25 | Sabotage doc line reference | INFO (finding #8) — ipc.rs:966 says 2858; test at :2960 |
| 26 | Server stop/join/unlink on normal exit | IMPLEMENTED — run.rs:1974-1976; ipc.rs:1252-1266,2038-2052 |
| 27 | Exit codes 0/2 + printed report | IMPLEMENTED — main.rs:390-404 |
| 28 | Staged PLY mesh guard | IMPLEMENTED (finding #7 fixed in c72ab12) — `write_staged_mesh_with` uses `create_new(true)` and unlinks the staged file on write error (abras-pipewire/src/main.rs:394-412); `TempObj` constructed only after success (:470-478); tests :806/:729/:678, sabotage `ABRAS_SABOTAGE_PIPEWIRE_STAGED_CLEANUP` :419-433 |
| 29 | SIGINT graceful shutdown | MISSING — no signal handler in-crate (run.rs:47 only claims it); default kill leaves sockets//tmp mesh; next bind reaps only the stale socket |
| 30 | GUI reconnect after daemon restart | MISSING — client returns on close (gui ipc.rs:902-1010), created once (main.rs:870), no retry/autostart (main.rs:5995) |
| 31 | Config is startup-only (bundle/room/head; second bundle refused) | IMPLEMENTED by design — config.rs:306-309,638-644 |
| 32 | Non-Unix GUI client / playback transport | MISSING — gui ipc.rs:16-26 `cfg(unix)`; playback.rs:1077-1086 "the daemon PCM data plane is Unix-only" |

Relay feasibility and the PCM-plane reality check are recorded in the Windows spec section
above (three reuse assumptions absent; relay = new build).

Fixer queue (all 8 open; priority order): #3 TOCTOU — ipc.rs:1268-1286 + 1257/1264;
serialize bind with a lock file and unlink only our inode. #5 silent PCM handshake close —
ipc.rs:2079-2104→2134-2136; answer `pcm_error_reply`. #7 partial staged OBJ —
main.rs:284-291; unlink on error. #1 telemetry over-rate — ipc.rs:1357,1380-1385; reset
the schedule only on hz change. #2 dropped id — ipc.rs:1393-1394; echo id when the JSON
had one. #4 unbounded threads — ipc.rs:1295-1297,2065-2067; cap + idle predicate.
#6 unchecked payload u32 — ipc.rs:1654-1663. #8 stale ref — ipc.rs:966.

README deltas: accurate `:73`(partially),`:87-88`,`:1259-1260`,`:524-525`. Overstates once
the preview chain lands: `:73` "the PipeWire daemon owns playback" (limiter/DC/gain now
run GUI-side, playback.rs:867-902) — qualify. Stale, not overstating: `:835` (0.30 s VST
fall vs PPM Type II cards); `:1311-1316` (TruePeak static/peak-hold bug; rack uncommitted
main.rs:4739-4745,8459-8463); `:1320-1322` ("GUI meters fed only by the batch SampleTap"
is false for preview; the IPC-telemetry and Diff-latency halves still true). Queued for the
README truth pass.

Status: checker done; pipewire-hooks now running the 8-finding fixer wave (ipc.rs/main.rs).

## Fixer outcome — plus-audit #1/#5/#6 closed (closure-fix) — 17:5x

- **Eq. 8 grouping** (`externalization.rs:1937-1946` rustdoc+expr; test 2282-2300):
  `delta_m = c*(b_ild*ild + b_sg*sg) + b_ild_tsd*ild_tsd`; python3
  0.5*(2.5*0.2+1.7*0.1)+2.8*0.05 = 0.475; E = 2e^-0.475+1 = 2.24377011293004. Test now
  pins 0.475 / 2.24377011293004. Sabotage (old grouping) → "Eq. 8: got 0.405, expected
  0.475", EXIT 101.
- **JND inclusive** (`externalization.rs:630,635`): both gates `>=` (AMT li2020.m:138,:150
  zero only d < JND). New test `eq5_itit_jnd_boundary_is_kept` (ITD exactly +20 µs → 0.2;
  IID exactly +1 dB → 0.2). Sabotage (strict `>`) → "ITD exactly at the 20 us JND: got 0",
  EXIT 101.
- **Bessel cubic** (`localization.rs:2718-2722`): −0.0625 → −0.125. mpmath exact
  I1/I0(1000) = 0.9994998748748042801989182; residual −1.96e-13 at 1000 and −2.428e-11 at
  300 with −1/8 vs −6.27e-11 and −2.339e-9 with −1/16. Test pins `bessel_ratio(1000)` at
  1e-12. Sabotage (−1/16) → EXIT 101.
- Evidence (`target/agent-logs/closure-fix/`): `triage-green.log`/`-restored`/`-final`
  1 passed each; `sabotage-eq8/jnd/bessel.log` EXIT 101 each; `module-localization.log`
  23/0; `module-externalization.log` 41 passed / 1 failed = pre-existing plus.rs
  `academic_nuke…` (0.511 vs 0.621, recorded before these edits). rustfmt both files
  exit 0; clippy `--force-warn clippy::type_complexity` exit 0 with only the known
  `pipeline.rs:2902` warning.
- Workspace note: `checks.rs`, `docs/ABRAS_SCAN_FMM_BEM_NTT.md`, `abras-cli/src/main.rs`
  are also modified now — spec-audit's GAP-1/M4/L3 fixes in flight.

Status: plus-audit queue now #2 (`engine_latency_samples` 128/2048) and #3 (measured/BEM
branch silently ignores `bass_mono_hz`/`use_warped_decorr`/`pinna_shelf_db`), plus the
academic_nuke triage. closure-fix reassigned: resolve academic_nuke first, then #2/#3.

## Fixer outcome — closure-fix: academic_nuke + plus.rs #2/#3 closed — 2026-12-02 04:2x

Only plus.rs edited. All three items closed; full gate set green.

1. **C4 academic test — stale test premise, not a model regression.** Paper evidence:
   Baumgartner & Majdak, Acta Acustica 5, 59 (2021), DOI 10.1051/aacus/2021053 (full text
   read from bioRxiv v6 2020.04.30.068817; Acta HTML/PDF 403 via proxy). Verbatim abstract:
   "Effects of reverberation and visual information were not considered." Limitations:
   "Reverberation smears the spectral profile and decorrelates the binaural signal,
   effectively increasing the variance of interaural cues and affecting the reliability of
   spectral cues. […] In parallel to the present work, we investigated also the impact of
   situational changes of the amount of reverberation on externalization perception by
   extending the here promoted framework to reverberation-related cues [36]." The model
   scores cue match against a listener template (Eq. 10) with no reverb term; checks.rs:
   1748-1751 already says a monotone room-tier ordering is not predicted. Test reworked to
   assert what the model predicts: Eq. 10 template identity > 0.999 and same-head anechoic
   bank outscores the ControlRoom bank. Green `final-academic_nuke_hankel_room_slepian_
   externalization_integration.log` EXIT 0, 1 passed, 139.53 s; printed Pure=0.621
   ControlRoom=0.511 ControlRoom-anechoic=0.543 template-identity=1.000. Sabotage
   `ABRAS_SABOTAGE_ROOM_SKIP=1` → `academic-room-skip-sabotage.log` EXIT 101:
   "ControlRoom (0.543) must not exceed the same head anechoic (0.543), Pure=0.621"
   (equal-value boundary, so the strict > is what the assertion turns on). Restore green.
2. **engine_latency_samples fixed at the source; no run.rs change.** The engines emit the
   direct path from the partial block at the chunk start (NUPOLA `push_partial_chunk` adds
   partition 0 at chunk_start+offset), so true latency is the pre-delay only; the old report
   added phantom scheduling (+128 NUPOLA hop / +2048 uniform), which run.rs:419-420 took as
   bypass_delay — the 2.7 ms / 42.7 ms dry/wet misalignment. `engine_latency_samples()` now
   returns `pre_delay_samples` (48 @48 kHz). Sabotage `ABRAS_SABOTAGE_ENGINE_LATENCY_BLOCK=1`
   → `latency-block-sabotage.log` EXIT 101 "reported latency must be the pre-delay, left:
   176, right: 48". Green: `final-engine_latency.log` EXIT 0, 2 passed, 148.22 s
   (`nupola_engine_latency_stays_under_fifteen_milliseconds`,
   `engine_latency_matches_the_measured_onset_for_both_engines`); `facade-latency-
   contract.log` EXIT 0, 2 passed (tracked contract from 0ed2a48 pins engine=48,
   total=304 — PlusTracked still adds the facade's real 256-sample one-hop staging at
   run.rs:416-429); parity `parity-direct-conv.log` 1 passed 0.51 s,
   `parity-uniform-ntt.log` 1 passed 101.70 s. Restore green.
3. **Measured/BEM branch implements all three options** instead of silently dropping them:
   LR4 bass-mono crossover (low band = interaural average, no shelf/decorrelator), min-phase
   4 kHz pinna shelf, rear Bark-warped decorrelator, applied to the measured/BEM head layer
   under the existing common DFEQ/Parseval gain ("the measured head replaces the head
   only"). Sabotage `ABRAS_SABOTAGE_MEASURED_OPTIONS_IGNORE=1` restores the raw path;
   green `final-measured_direct_honors_bass_mono_pinna_shelf_and_warped_decorr.log` EXIT 0
   1 passed 3.14 s and `final2-bem_direct_honors_…log` EXIT 0 1 passed 19.70 s; sabotage red
   both: `measured-options-sabotage.log` EXIT 101 ("pinna shelf tilt 8 kHz/500 Hz 1.000,
   want 1.469"), `bem-options-sabotage.log` EXIT 101 ("bass mono left the BEM low band
   unchanged (relative |d|=0e0)"). Restore green both.
Gates: `rustfmt --edition 2021 --check plus.rs` EXIT 0; `cargo clippy -p abras-core
--all-targets --features cuda -- -D warnings -W clippy::type_complexity` `clippy4.log`
EXIT 0, 0 warnings, 0 errors. Transient E0061/E0382/E0308 during the window were other
lanes' live edits, each fixed by its owner before the final runs.

## Restart #2 — Claude Code restart, swarm resumed — 2026-12-02

- HEAD still `cbc951c`; tag `v0.5.0-beta.1` at `d5ef43c`; 13 files modified uncommitted
  (upmix.rs, externalization.rs, localization.rs, checks.rs, cli main.rs,
  docs/ABRAS_SCAN_FMM_BEM_NTT.md, limiter.rs, pipeline.rs, gui main.rs/playback.rs,
  roadmap — the lane fixes below). No commits.
- **Wave-13 freeze gate** (`target/agent-logs/wave13-freeze-gate.log`): Lean gate PASS
  (`lean-gate-wave13-freeze.log`, GATE_EXIT=0, 62 theorems); the workspace gate has exactly
  one red — `scan::tests::anchor_region_clamp_relaxes_when_the_scene_is_far_from_the_anchor`
  (scan.rs:7995; "the unclamped predicate must keep the 13-17 cm cluster (range
  [-0.0145, 0.0274])"; 894 passed / 1 failed / 17 ignored in 961.24 s). **CORRECTED 2026-12-02: this log is stale** — it predates wave-13 commit `625441e`
  (`adopt_essential_refit` guards the collapsed near-planar refit); on current HEAD the
  test passes 5/5 fresh-process and 2/2 serialized (assert now scan.rs:8725), and both
  anchor tests are sabotage-discriminating (fallback removal → n=0 panic; clamp bypass →
  x extent 0.413 m). Re-run the one-tree freeze gate to confirm; do not patch on the stale
  log. The earlier C4
  plain run did not fail this test → flake vs edge case; scan-realdata investigating
  (anomaly-first). Other legs green in the same run: r9-verify-tests (panner parity 2/0),
  reopen-gates (rustfmt 0, scan bin 0, clippy all-targets cuda 0, full scan suite 51/0).
- **GAP-1 edits are in the tree** (`checks.rs` now imports `EXT_TEMPLATE_LIMITED_DRY_GATE`
  at both call sites; release build `BUILD_EXIT=0` in `spec-audit/build-release.log`); the
  green + 0.60-sabotage legs were not yet run → assigned to spec-audit.
- **scan-cli 1.8d**: `limiter-1.8d-green-restored.log` 29 passed/0, `limiter-1.8d-sabotage.log`
  red EXIT 101, `limiter-1.8d-fmt.log` — split implemented and gated; lane report pending.
- **Swarm re-dispatched (8/8)**: scan-realdata (scan anchor red + real-capture closure);
  closure-fix (academic_nuke triage + plus.rs #2/#3); bem-fmm (12 personalization fixes);
  pipewire-hooks (8 daemon fixes); gate-sweep (checker remainder + 5 CUDA fixes);
  spec-audit (GAP-1 verify + M2 coverage gap on hrtf_dataset.rs/bem.rs remainder);
  room-bass (round-2 dsp/fft/stn/loudness/batch/pcm/wav/mask/tp audit); scan-cli (1.8d
  report + the two room.rs Low fixes).

## Checker report — gate-sweep: CUDA stage × arch coverage (read-only) — 17:5x

Snapshot: roadmap at 2,946 lines during the read. Legend: **A** = per-arch SASS-audited
(expected opcode present, 0 FFMA/FMAD at that target); **C** = per-target PTX compiled /
JIT-loadable via the tuning harness (15/15 specs × 9 accepted targets), zero-FMA SASS
audited only at native `sm_120a` (not a per-arch audit); **X** = not built on this toolkit.

Coverage (21 rows; all rows: Pascal `sm_61` = **X**, per-arch tuning = **MISSING**):

| # | stage | kernel entry | evidence | dispatch |
|---|-------|--------------|----------|----------|
| 1 | fdtd | `abras_fdtd_3d_srl_step` + `abras_fdtd_record_receivers` (fdtd_3d.cu:67) | C | none |
| 2 | fdtd-beta | `abras_fdtd_beta_map_step_f64` (fdtd_rlc.cu:24) | C | none |
| 3 | fdtd-rlc | `abras_fdtd_rlc_step_f64` (fdtd_rlc.cu) | C | none |
| 4 | fdn | `abras_fdn_bin_transfer` (fdn_bins.cu:37) | A | none; multi-arch SASS |
| 5 | room-tail | `abras_fdn_tail_f64` (fdn_tail.cu) | A | none; multi-arch SASS |
| 6 | velvet | `abras_velvet_noise_f64` (velvet_noise.cu) | A | none; multi-arch SASS |
| 7 | raytrace-hoa | `abras_raytrace_hoa_pass` (raytrace_hoa.cu) | C | none |
| 8 | raytrace-hoa-bands | same kernel, `wall_scatter!=0` | C | none |
| 9 | bem-matvec | `abras_bem_complex_matvec`, `abras_bem_fmm_*` (bem_matvec.cu) | C | none |
| 10 | bem-aca | `abras_bem_aca_w/_apply` (bem_aca.cu) | C | none |
| 11 | bem-solid-angle | `abras_bem_solid_angle_diag` (bem_matvec.cu:65) | C | none |
| 12 | bem-head-mesh | drives #9/#11 | C | none; test coverage PARTIAL |
| 13 | ozaki2 (legacy) | scale/pack/MMA/CRT (ozaki2_blackwell_mma.cu) | A | `__CUDA_ARCH__` + precision |
| 14 | ozaki2-optq int8 | reduce/pack/MMA/CRT (ozaki2_optimal_q.cu) | A | idem |
| 15 | ozaki2-optq fp8 | QMMA path (same) | A | idem |
| 16 | ozaki2-optq fp4 | OMMA.SF path (same) | A (FP8/INT8 on Ada) | CC>=12 gate |
| 17 | nupola-mac | `abras_nupola_spectral_mac_f64` (nupola_mac.cu) | A | none; multi-arch SASS |
| 18 | nupola-mac-ntt | `abras_nupola_spectral_mac_ntt` (nupola_mac.cu:113) | A | none; multi-arch SASS |
| 19 | ntt | `abras_goldilocks_*` (goldilocks_ntt.cu) | C | none |
| 20 | fft | `abras_stockham_*` (stockham_fft_f64.cu) | C | none |
| 21 | pose-bus | `abras_pose_bus_{store,mac,decode}` (pose_bus.cu:35) | C | none |

Status reading: kernel-per-stage = IMPLEMENTED (18/18 stage names); IMPLEMENTED with
per-arch evidence = the six `A` files (fdn_bins, fdn_tail, velvet_noise, nupola_mac,
ozaki2_blackwell_mma, ozaki2_optimal_q); PARTIAL = the eight `C` files (per-target compiled,
no per-arch SASS, missing T75/A80-86/Ad89/B100-103/B120-120a evidence); MISSING = per-arch
tuning (all 21) and the Pascal build (all 21 — `nvcc 13.5 --list-gpu-arch` has 13 entries,
none 6.x).

Matrix notes (PART 1, re-measured 2026-12-02): 21 rows = 18 distinct stage names / 14 `.cu`
files (variants share kernels: raytrace-hoa-bands = #7, optq fp8/fp4 = one file,
bem-head-mesh drives #9/#11). A-level = six multi-arch audits (ozaki2_mma, optimal_q,
fdn_bins, nupola_mac, room_tail covering fdn_tail + velvet_noise); each compiles 9 of the
10 listed targets — nvcc 13.5 has 13 entries, none 6.x, so sm_61 is skipped via the
Unsupported-gpu-architecture continue (lib.rs:6807-6813, :6958-6964) and the sm_61 DP4A
arms (lib.rs:6984 region) are unreachable on this host. C-level = native-sm_120a zero-FMA
audit only; per-target PTX/JIT evidence is the tuning-resource harness (15/15 specs × 9
accepted targets, `cuda-tuning-resources-2026-11-30.jsonl`), not a per-arch audit. Per-arch
tuning missing everywhere (harness doc, tuning.rs header: "nothing here writes launch
constants … the per-stage timing sweeps are not part of this module … recorded as the
remaining gap").

Fixer queue (5 findings, PART 2 in flight):
1. `goldilocks_ntt.cu:126/:210/:243` — `channel_mask >> ch` with ch ≥ 32 is UB; make the
   bit test defined (`ch < 32 ? (mask == 0xFFFFFFFFu || ((mask >> ch) & 1u)) : (mask ==
   0xFFFFFFFFu)`); test slots=33 mask=0x1 keeps ch=32 untouched (old shift-32 masks to
   bit0=1 and transforms it); follow-up: host `create_upola_state` (lib.rs:4852) accepts
   slots>32 — add a `slots <= 32` reject.
2. `ozaki2_optimal_q.cu:879` — `(r * crt_inv[ch]) % mod` u32-exact only for mod ≤ 65536
   (python: 65535² = 4,294,836,225 < 2^32); add `assert(mod <= 65536u)`; recommend capping
   `Ozaki2OptimalMpSchedule::new` (lib.rs:743).
3. `bem_matvec.cu:62-63` — "every addend matches" is false: CPU `laplace_dgreen_dny`
   (bem.rs:2435) is `-dot/(4πr³)` via Rust division; GPU uses bit-hack + 5-Newton rsqrt;
   only j-ascending order matches; gate is max|gpu−cpu| ≤ 1e-13 (bem.rs:9665).
4. Flush comments: `ozaki2_optimal_q.cu:413` 1024 × 32 = 32,768 terms × 119² = 464,027,648
   (5.285e8 at radius-127) < 2^31; `:613` 512 × 32 = 16,384 × 32² = 16,777,216 = 2^24
   exactly; same `<<` typo at `ozaki2_blackwell_mma.cu:572/:730` (true bound 2^20 = 16,384
   × 8²); lib.rs:7004-7005 says the FP8 accumulator "stays below 2^24" when the optq bound
   is exactly 2^24.
5. LLP64: `nupola_mac.cu:35,:127`, `pose_bus.cu:45,:76,:86,:90,:92,:104,:128,:130,:140` —
   `long` is 32-bit on Windows; use `int64_t` + `<stdint.h>`; no LP64 behavior change; the
   true discriminator is a Windows/LLP64 build (unavailable here — report blocker, not
   skip); add a source-invariant test rejecting `(long)` casts.

README overstatement found by the checker (lead corrected 2026-12-02): README:734-737
claimed the Ozaki-II kernel recompiles "for every architecture in its target list — ten …
sm_61" and requires `IDP.4A`; on this toolkit only 9/10 are accepted (sm_61 skipped), so
no Pascal/DP4A evidence exists. README:770 said "single-limb INT8 … `sm_61..sm_120a`";
buildable floor is `sm_75`. Both edited to measured truth (9/10, sm_75 floor, "thirteen
entries, none 6.x").

## Fixer report — scan-cli: 1.8d verification + room.rs (a)(b) — 2026-12-02

1.8d BoxcarSmoother split: verified complete and green in the current tree —
`limiter.rs` has `BOXCAR_SPLIT_RATIO=0.5822419`, `new` builds q1 len split+1 / q2 len
order−split+1, `push` squares into stage 1 and sqrt after stage 2, Punchy wires
`BoxcarSmoother::new(ramp)` (was ramp+1), reference test compares 7 attack values × 256
samples to 1e-12. Re-run on the current tree:
`scan-cli/limiter-1.8d-reverify-20261202.log` — 29 passed, 0 failed, 957 filtered,
EXIT 0, 52.75 s (prior green-restored 29/0 in 62.93 s). Sabotage:
`limiter-1.8d-sabotage.log` red EXIT 101 (attack 1 sample 0: 0.92989706 vs 0.93253577).
fmt 0 bytes; clippy lib EXIT 0.

room.rs (a) tail-clamp panic — fixed room.rs:5263-5270: `grid_tail_s = (n_fft/fs −
pre_delay_s − 0.02).max(0)`; `clamp(MIN_TAIL_DUR_S.min(grid_tail_s), grid_tail_s)`; floor
semantics unchanged when the floor fits, tail held to the grid otherwise. New test
room.rs:8692 `short_synthesis_grid_validates_tail_bounds_instead_of_panicking` (4,096 and
8,192 grids). Green `room-tail-clamp-green.log` 1/0 EXIT 0; old clamp restored panics
"min = 0.144, max = 0.064333…" EXIT 101 (`room-tail-clamp-sabotage.log`); green restored
`room-fixes-green-restored.log` 1/0 EXIT 0.

room.rs (b) dB figure — corrected room.rs:5417-5424 to the `g_dc = 10^(−3τ/T60)` law at
the 5 s clamp ceiling (12 dB/s, Schlecht & Habets TASLP 2017): −1.73 dB (0.144 s floor),
−3.90 dB (0.325 s production tail), −7.94 dB (0.662 s 32,768-point ceiling). Contract
green `room-carrier-decay-green.log`; sabotage restoring the old base decay at
`target_rt60_s` reds it (RT60 0.0817 s outside [0.09,0.16], EXIT 101; test documents
0.0805 s pre-fix). Evidence nuance: a first sabotage attempt (carrier T60 5→0.15 s) did
NOT red the contract — the −5…−35 dB window is set by the ray envelope, so that test is
insensitive to a very lossy carrier within the window; the discriminating perturbation is
the old base decay at `target_rt60_s`.

Gates: fmt EXIT 0; clippy lib EXIT 0; clippy `--tests` EXIT 101 with exactly one error —
`pipeline.rs:2902 type_complexity`, which sits in the uncommitted telemetry-tap test
(pipeline.rs:2896-2907, `seen: Mutex<Option<(Vec<f32>, Vec<f32>, Vec<f32>)>>`) and not in
HEAD, so it is lane-introduced rather than pre-existing; assigned to scan-cli as a
follow-up (type alias or allow) so `clippy -p abras-core --tests -D warnings` is clean.
Files touched by this lane: room.rs (+41/−6) and limiter.rs; sabotage edits removed.

## Follow-up report — scan-cli: mesh_io PLY skip + pipeline clippy — 2026-12-02

mesh_io Medium (roadmap:2824) fixed in `crates/abras-core/src/mesh_io.rs` only: list ITEMS
in skip paths now read with `Source::scalar` (unknown-element list items :681, face
non-index list :818, `skip_list` item loop :891); counts and `vertex_indices` items stay
integer (:797). Regression test
`mesh_io::tests::spec_conforming_float_list_items_are_skipped` (:1145) uses `property
list uchar float texcoord` (unknown vertex list), `property list uchar double weights`
(unknown `edge` element) and `property list uchar float face_color` (unknown face list)
beside a valid `vertex_indices`; asserts 3 vertices, faces [[0,1,2]], normals None.
Green `mesh-io-float-list-green.log` 1/0 EXIT 0; sabotage (all three sites reverted to
`Source::integer`) `mesh-io-float-list-sabotage.log` red EXIT 101 at mesh_io.rs:1164
("PLY element \"vertex\" row 0: … must be integers, not float"); restored
`mesh-io-pipeline-gates.log` 27/0 EXIT 0.

pipeline telemetry clippy (lane-introduced, confirmed): `type LimiterReading = (Vec<f32>,
Vec<f32>, Vec<f32>)` at pipeline.rs:2901 and `Recorder.seen:
Mutex<Option<LimiterReading>>` at :2905. `cargo clippy -p abras-core --tests -- -D
warnings` EXIT 0 and `--lib` EXIT 0 (`mesh-io-pipeline-gates.log`,
`lane-clippy-lib.log`).

Package `cargo fmt -p abras-core --check` EXIT 1 with only plus.rs:1764/10639/12087 — the
closure-fix lane's uncommitted region, untouched and reported. Targeted rustfmt on
mesh_io.rs + pipeline.rs EXIT 0 (`lane-fmt-targeted.log`).

## Gate correction — scan anchor red was a stale log — 2026-12-02

scan-realdata verdict (evidence `scan-anchor-fallback-run1.log`, `wave13-freeze-gate.log`
vs `wave13-freeze-gate2.log`): the wave-13 freeze-gate red is **not** a flake or edge case
in the current tree — the Nov 30 23:07 log predates wave-13 commit `625441e`, which fixed
the front end (`adopt_essential_refit`, guarding a collapsed near-planar refit). On current
HEAD `cbc951c` the anchor test passes 5/5 fresh-process and 2/2 serialized runs (assert now
scan.rs:8725; DBG tracks=191, vertices=17502). `wave13-freeze-gate2.log` already shows the
test green, and that run timed out. Both anchor tests are sabotage-discriminating:
fallback removal → n=0 panic; clamp bypass → x extent 0.413 m. scan.rs is byte-clean (no
uncommitted diff). Action: re-run the one-tree freeze gate once the fixer wave stops; do
not patch anything on account of the stale log.

Right-frame real capture at this point: Stage 1 anchor residual 1.255088 mm (GOST payment
card, 32.3 µm/px); Stage 2 BA Schur CPU FP4 E2M1 RMS 209.883 → 0.0225 px, VCM ±11.03% f,
scale err 0.009 mm, 6 accepted LM steps; Stage 3-4 mesh 17,494 verts / 35,000 tris,
watertight (boundary=0, w=1.0000), max_edge 11.13 mm; then the FMM-BEM 2 kHz reciprocal
probe. Parse seeds accepted with the operator's exact side samples (78/103/19/35). Mesh
evidence report pending capture completion.

## Fixer report — pipewire-hooks: all 8 audit findings closed — 2026-12-02

Files: `crates/abras-pipewire/src/ipc.rs` (+731/−57), `src/main.rs` (+79/−1) only; no
commits, no other paths.

- #3 TOCTOU bind/unlink: exclusive flock on `<socket>.lock` serializes probe-clear-bind;
  `SocketId` (dev,ino) captured under the lock; `stop()`/`Drop` unlink only if the path
  still names that inode; file-type check before the connect probe (ipc.rs:1278-1425).
  Tests `binding_waits_for_the_lock_file_a_peer_holds` (:3867),
  `a_server_never_unlinks_a_socket_a_later_bind_replaced` (:3900); sabotage BIND_LOCK /
  UNLINK_ANY.
- #5 silent PCM close: `read_pcm_line` → Line/Closed/Refused; oversize, non-UTF-8 and
  handshake-timeout answer `pcm_error_reply` before closing (ipc.rs:2316-2455). Test
  :3993; sabotage PCM_LINE + IDLE.
- #7 partial staged OBJ: `write_staged_mesh_with` drops the just-created file on write
  failure (main.rs:295-333). Test main.rs:698; sabotage STAGED_CLEANUP.
- #1 telemetry over-rate: push schedule resets only when `push_hz` changes (ipc.rs:1505-
  1527). Test :3756; sabotage PUSH_RESET.
- #2 dropped id: `request_id` salvages a valid JSON-object id for any refusal (unknown
  cmd, missing field, version mismatch); non-JSON still null (ipc.rs:1563-1578). Test
  :3826; sabotage ERROR_ID.
- #4 unbounded threads: 32-connection cap per accept loop with AtomicUsize + RAII guard;
  60 s control idle; 10 s PCM handshake and stream idle (ipc.rs:127-138, :1401, :1454,
  :2440). Tests :3930, :3967; sabotage CONN_CAP / IDLE.
- #6 unchecked payload u32: `PcmFrameHeader::to_bytes` returns Result and rejects frames >
  536,870,911 via `PcmFrameError::PayloadOverflow` (u64 math); all in-tree call sites
  updated (ipc.rs:1840, :1950). Test :4054; sabotage PAYLOAD_CAST. API note: fallible now;
  no callers outside ipc.rs (abras-gui has its own encoder).
- #8 stale ref: sabotage doc names the test, no drifting line (ipc.rs:1000-1005).

Evidence: `audit-fixes-final-green.log` — lib 116 passed/1 ignored, bin 9, cli 19,
ipc_socket 7 → 151 passed, 0 failed, exit 0; `audit-fixes-clippy.log` — clippy
`-p abras-pipewire --all-targets -D warnings` exit 0 and rustfmt clean; 10 sabotage logs,
each EXIT 101 on the intended assertion, green restored after. One ERROR_ID sabotage run
first compiled against bem-fmm's mid-edit sofa.rs (E0425) and exited 101 for the wrong
reason; rerun on the clean tree shows the id assertion. Residual: unlink is metadata
check-then-remove (std has no atomic compare-and-unlink) — only a non-cooperating
same-uid process replacing the path inside that window can still be mis-unlinked; the
bind lock covers daemon-vs-daemon.

## Audit report — room-bass round 2 (read-only) — partial, remainder requested

Findings so far:
1. [Medium] `loudness.rs:536-537` — LRA percentiles use a truncating rank estimator
   (`as u64` → floor((n−1)p)) instead of the EBU Tech 3342 / libebur128 round-to-nearest
   form (`(size_t)((n−1)*p + 0.5)`). For 6 gated STLs [0,0,0,0,0,10] the reference gives
   P95=10 → LRA 10 LU; this code gives hi_rank=floor(4.75)=4 → LRA 0 LU. The existing test
   at :648 cannot catch it (the differing ranks land in an equal-valued cluster).
   Secondary: `loudness.rs:150` and :529/:546 gate with strict `>` where EBU 3342 uses
   inclusive for the STL population; strict `>` is correct for the 400 ms integrated path
   per BS.1770-5 Eq. (6)/(7), so a fix must split the two populations.
2. [Low] silent-skip tests when ffmpeg is missing: mask.rs:1003-1008, :1326-1331, :1357;
   batch.rs:1962-1967 return early with "skipped: no ffmpeg on PATH" — violates rule 11
   (fixture-gated tests must fail when the fixture is missing); these are the only
   cross-check of NAMED_LAYOUTS against an external authority.

Verified correct so far: dsp.rs (all coefficient bit patterns, left-associated DF1 form,
matrix rows, BC bypass, denormal guard), fft.rs (radix-2 DIT + bit-reversal, twiddle
cache, Hermitian rfft/irfft, minimum-phase fold, Kaiser/DPSS/ERB helpers). Remainder
truncated — requested verbatim.

Assigned: room-bass as fixer for (1) the rank estimator with a discriminating LRA test and
sabotage, and (2) hard failure instead of silent skip at the four sites (with a
PATH-stripped run as the missing-fixture proof); the inclusive-vs-strict gate question is
recorded as a decision to justify, not changed blindly.

Remainder of the round-2 report (verbatim summary; full verified-correct list): stn.rs
matches arXiv:2210.14041v2 Eq. (23)/(24), Eq. (4) Rs = Xh/(Xh+Xv), Table 1 β (0.7,0.8)/
(0.75,0.85), 8192/512 @44.1 kHz, N/4 hop, sqrt-Hann WOLA, latency re-derived, residual
subtraction = ISTFT of (1−S)X; loudness.rs K-weighting reproduces BS.1770-5 Tables 1-2 at
48 kHz to ≤8.9e-16/2.2e-16, 400 ms/75% + 3 s/100 ms blocks, Eq. (6)/(7) gating, −10/−20
LU, −0.691 offset, PLR/correlation correct; tp.rs BS.1770-5 Annex 2 12-tap × 4-phase
table exact, 4×/12.04 dB, DC sums 1.0015869141/0.9730224609, Nyquist 0.9129638671875
(−0.791 dB), Attachment 1 formula reproduces 0.554/0.688, 0.136/0.169, 0.060/0.075,
0.034/0.042, 0.008/0.010, ring rotation/group delay/drain check out; mask.rs 18-slot table
matches WAVEFORMATEXTENSIBLE dwChannelMask bit order (FL 0x1 … TB 0x20000, LSB-up) and
NAMED_LAYOUTS vs this host's `ffmpeg -layouts`; wav.rs 44/68-byte headers (fmt 40, cbSize
22, wValidBitsPerSample, mask, PCM/FLOAT GUID), RIFF size = file−8, odd-byte pad, chunk
walk, >4 GiB refused at finish; pcm.rs H_e(z)=1−Σh[k]z⁻ᵏ, S16/S24 scaling 32768/32767,
8388608/8388607, TPDF/RPDF/HP-TPDF, Levinson-Durbin, Grid24; batch.rs discovery/staging/
atomic rename/collision numbering, single filter thread under file-level parallelism,
per-render catch_unwind, CAS counters. No other findings. (Room.rs was not in this
round's queue — the (a)/(b) fixes were scan-cli's.)

## Fixer outcome — room-bass: LRA ranks + STL gate + ffmpeg fail-loud closed — 2026-12-02

loudness.rs, mask.rs, batch.rs only; no room.rs edits; no commits.

1. **LRA rank truncation fixed** (`loudness.rs:551-552`): `lo_rank = (((above−1) as
   f64)*0.10+0.5) as u64`, `hi_rank = (((above−1) as f64)*0.95+0.5) as u64` —
   round-to-nearest per libebur128 `(size_t)((n−1)*p + 0.5)`. Test
   `loudness::tests::lra_percentiles_use_rounded_ranks_like_ebu_3342` (loudness.rs:686)
   pushes six gated STLs [0,0,0,0,0,10] through GatedHist::push + LoudnessMeter::lra().
   The exact vector is not constructible at the 10.0/0.0 LUFS centres: the half-open
   histogram [-70,+10) puts +10 in the top bin (centre 9.95) and 0 in centre 0.05 → P10
   0.05, P95 9.95, LRA 9.9 LU; the old truncation gives floor(4.75)=4 → P95 0.05 →
   LRA 0.0. Sabotage (both fixes reverted, rebuild) `sabotage-red.log` EXIT 101, two
   failures: "P95 must land on the +10 LUFS block (bin centers 0.05/9.95 -> LRA 9.9 LU),
   got 0.000 LU" and "assertion `left == right` failed: a short-term block at exactly
   -70 LUFS must be counted". Restored `loudness-final-green.log` "ok. 9 passed; 0
   failed".
2. **STL strict-vs-inclusive gate — fixed, not just recorded.** `GatedHist` now carries
   `gate_inclusive` (loudness.rs:139/143; push :155-160): `gated_3000 = new(true)` per
   EBU Tech 3342 `abs_gate_vec = (ShortTermLoudness >= ABS_THRES)`, `gated_400 =
   new(false)` strict per BS.1770-5 Eq. (6)/(7) (400 ms path unchanged at :518); LRA
   relative gates now `>=` (:540, :561) per `rel_gate_vec = (stl_absgated_vec >=
   stl_integrated + REL_THRES)`. Test `loudness::tests::short_term_gate_is_inclusive_at_
   minus_70_lufs` (:707): a −70.0 LUFS block counts in the short-term histogram and stays
   excluded from the 400 ms one. The relative-gate `>=` has no practical equality case
   (thresholds vs 0.1 LU bin centres), so the discriminating test targets the absolute
   gate where −70.0 is exactly constructible.
3. **Silent ffmpeg skips → hard failures (rule 11).** mask.rs:1002-1006 and :1322-1330
   `.expect("layout cross-check requires ffmpeg on PATH (rule 11: fail, do not skip)")`;
   the missing-7.1.4 branch now `assert!(seen, …)` at :1350-1353. batch.rs:1944
   `tools_and_caps()` now `assert!(t.is_usable(), "these batch tests require ffmpeg on
   PATH (rule 11: fail, do not skip)")`; all 9 call sites simplified (:1139, :1505,
   :1556, :1589, :1609, :1666, :1771, :1797, :1824). Missing-fixture proof with
   `env -u ABRAS_FFMPEG -u ABRAS_FFPROBE PATH=/nonexistent`: `missing-ffmpeg.log` all three
   FAILED, exit 101 with the rule-11 messages (mask.rs:1006 "Os { code: 2, kind:
   NotFound … }", :1326, batch.rs:1946). Normal runs green: `mask-final-green.log` 28
   passed (both ffmpeg tests included), `batch-final-green.log` 1 passed.
4. fmt `rustfmt --edition 2021 --check` on the three files EXIT 0 (`fmt-check.log`);
   `cargo clippy -p abras-core --lib --tests -- -D warnings` EXIT 0, no warnings
   (`clippy.log`); cross-module `loudness` filter 12 passed (`cross-module-loudness.log`);
   pipeline meter tests `dc_is_metered_by_default_…` and `the_meter_ratio_changes_no_
   output_bytes` both ok.

## Fixer report — spec-audit: GAP-1 closed green→red→green + M2 reopened — 2026-12-02

GAP-1 (release `abras-verify --group cochlea`, rebuilt after each checks.rs change):
- `gap1-cochlea-green-final.log` (03:27): 4 passed, 0 failed, 0 skipped, EXIT 0 —
  `[PASS] cochlea / Baumgartner-Majdak Bayesian externalization E(template)=1.000 >
  E(dry in-head)=0.652; tiers Pure=0.621, Studio=0.620, 3D ControlRoom=0.687`.
- Sabotage (one call site back to `0.60`) `gap1-cochlea-red.log` (03:29): 3 passed,
  1 failed, EXIT 1 — `[FAIL] expected template (1.000) > 0.90 and dry (0.652) < 0.68 by
  0.30`; `abras-verify: 1 failed, 0 skipped`.
- Restore `gap1-cochlea-green.log` (03:29): 4 passed, 0 failed, EXIT 0.
Final checks.rs diff is exactly the GAP-1 state (import :1706/:2180, predicate
:1783/:2339, message :1799); no leftover sabotage; `externalization.rs:76` constant
unchanged. GAP-1 closed.

M2 (read-only; hrtf_dataset.rs read in full, bem.rs remainder through the FMM/ACA/GMRES/
policy/synthesis tests): three Low findings.
- H1 silent HUTUBS skip: both real-data tests return `Ok` with no work when
  `ABRAS_HUTUBS_SUBSET_DIR` is unset (`hrtf_dataset.rs:1957-1968`, gates :2003-2005,
  :2220-2232); default `cargo test -p abras-core --lib hrtf_dataset` = 19 passed / 0
  failed in 0.02 s with zero HUTUBS output (`m2-hrtf-dataset-tests.log`), while the
  fixture exists at `~/.cache/abras-papers/validation/hutubs/
  pp1_HRIRs_measured_uncompressed.sofa`; with the gate opened the ingestion runs and
  passes bit-identically — 440 directions × 256 taps × 2 ears, fs 44100 Hz, id "pp1"
  (`m2-hrtf-dataset-hutubs.log`). Rule 11 violation; the 12-file personalization gate
  (:2225-2231) prints but still returns `Ok`, and the local subset has only pp1.
- H2 doc: `z_coordinates` (`:1026-1030`) says "population standard deviation", but
  `component_std = sqrt(eigenvalue)` and the Gram is sample covariance
  (`inv_nm1 = 1/(n−1)` at :411); `PcaBasis::eigenvalues` (:94) is correctly documented;
  the test named `..._population_variance` actually computes the n−1 variance
  (:1665-1667) and passes — code and test are right, the doc name is wrong.
- H3: the adapter switches on `position_metadata.source_type` only and ignores
  `source_units` (`:1211-1229`, spherical copy :1212); the reader reads it
  (`sofa.rs:2852`) and `localization.rs:415-426` honors it; AES69 SimpleFreeFieldHRIR
  mandates degrees, so conformant files are fine, but a radians-declaring file is
  silently reinterpreted as degrees.
M2 remainder (delivered verbatim; two more Low findings, both `bem.rs`):
- Limitation note (not a silent defect): `from_sofa` fixes `n_out = sofa.n + Data.Delay span`
  per file (:1197-1204); two subjects whose SOFA files declare different spans get
  different tap counts and the builder rejects the second with `TapCount` (:659-669) —
  loud, but multi-subject sets with per-direction delays cannot be loaded without
  external padding.
- B1 [Low] `bem.rs:4911-4918` — `fade = (ir_len / 6).max(8)` then `idx = ir_len − fade
  + i`; for any `ir_len < 8` the usize subtraction underflows (debug subtract-overflow
  panic; release index out of bounds). Public `synthesize_binaural_irs` (:4810) /
  `_with_cuda` (:4821) accept any `ir_len`; the doc states no minimum.
- B2 [Low] `bem.rs:3096-3110` (identity :2445-2458; stats :310-334) — constructor doc
  says "in-memory watertight `TriangleMesh`", but validation is only `elements.len() >= 4`;
  the solid-angle diagonal uses the closed-surface identity `A_ii = 1 + Σ_{j≠i} K0_ij A_j`,
  so an open mesh is accepted and silently yields an invalid operator.
  `TriangleMesh::stats` already computes `boundary_edges`/`is_watertight` in O(n); spec
  `docs/ABRAS_SCAN_FMM_BEM_NTT.md` §2 items 2-3 (repair to 0 boundary edges) and §3
  zero-disk handoff.
Verified-correct remainder (one line each): `fit_pca` Gram is the N×N sample covariance
(1/(n−1)), cyclic-Jacobi eigenpairs, rank cap min(k, n−1, f), 1e-10·λmax floor,
deterministic sign flip (:398-506); score amplitude `sqrt(n−1)·sqrt(λ)·v_i` equals the
exact projection (:454-470), reconstruction 7.260e-15 and 2-component sabotage 2.871e-1;
`project`/`reconstruct`/`reconstruct_range` arity + `checked_add`, `project_ear` shape and
finiteness (:155-189, :956-971); builder enforces identical grid/rate/tap count, per-ear
shape/finiteness, Independent truncation, Mirrored over 2N pooled samples (:614-757);
`from_sofa` validation (:1169-1248); `z_score` floor max(1e-6·max_std, 1e-12) (:1650);
`nearest_subject`/`coefficient_distance` (:995-1068); `render_position`/`render_pair`;
`subject_hrir_at` (:981-993); deterministic, no RNG/clock/threads, index tie-break
(:430-435); four sabotage legs plus Jacobi analytic and cartesian/delay adapter tests.
`bem.rs`: FMM M2L/L2P reproduces the double-layer field with the sign absorbed by the
`+A×n` moment; degree-convergence test genuinely exercises the far field; FMM adjoint is
the exact bilinear transpose (:8473+); ACA U Vᵀ / V Uᵀ indexing, i==j near pairs, and the
admissibility test excludes any source node containing the target leaf; unconverged ACA
blocks split, never truncated (:5109-5136); GMRES `max_iters` hard cap, raw residual gate
(:4347, :4435-4470); CHIEF forward/adjoint αCᴴC/αCᵀconj(C) reciprocity at ka=π; BlockJacobi
exact leaf LU + CHIEF diagonal, transposed `aca_entry`; operator policy dense/ACA/FMM
honest with k·a_leaf ≤ 0.30 and reported target failure; binaural synthesis 0 Hz skip,
28 log anchors 80 Hz→min(16k, nyq), air absorption 10^(−αd/20), PRE_DELAY, Hermitian
mirroring; remesh link-condition/orientation/stretch guards, 1-to-4 splits, honest budget
miss; OBJ fan triangulation/negative indices/mm auto-scale; winding + marching-tet
orientation; ear concha-floor scoring. M2 queue: B1/B2 assigned to bem-fmm after its
12-fix report (same file); everything else closed.

## Implementation spec — master setup (one button) + opt-in MCP server (operator) — 2026-12-02

Operator request (2026-12-02): "start one lane on master setup which is one button to
'make it work', and also MCP protocol opt-in server so that local agents can set it up."
No existing master-setup/MCP section was found in this roadmap or the repo (searched
`master`, `mcp`, `setup`, `install`), so this entry records it; the early Install section
at :1938 is the manual predecessor (build + verify + install three bins).

### A. Master setup — one command
- One entry point (e.g. `scripts/master-setup.sh`, run as a single line) takes a fresh
  Linux host to a working install: detect nvcc/GPU → build optimized with `--features
  cuda` when available (clean CPU fallback when not) → run `abras-verify --require-all` →
  install bins + daemon/unit → first-run profile (scan when a capture is given, else the
  default HRTF) → start the daemon → verify "ready".
- Idempotent and reversible: re-runs safe; existing binaries kept as `.bak` (as
  build-install.sh already does); `--dry-run` lists exact steps; `--yes` for agents;
  every failure exits non-zero with the failing command and log path.
- Testable acceptance: cold run on this host ends with `abras --version` working,
  verifier green, daemon running, profile loadable; `--dry-run` output is stable and
  names every step; injected verifier failure stops the run non-zero (sabotage).

### B. Opt-in MCP protocol server
- Speaks MCP over stdio (JSON-RPC: initialize/initialized, tools/list, tools/call),
  disabled by default; only an explicit command starts it (`abras mcp --enable-writes`
  or a `abras-mcp` bin), never the daemon or GUI.
- Minimum tools: `setup_status` (read-only build/hardware/profile/daemon), `setup_plan`
  (dry-run), `setup_run` (the one-button; requires `--enable-writes`), `verify_status`,
  `daemon_start`/`daemon_stop`, `profile_create` (scan path or default). Mutating tools
  are refused unless writes are enabled; all paths confined to the repo,
  `~/.cache/abras-*`, and the install prefix; no arbitrary shell; no network.
- Protocol research: MCP primaries (modelcontextprotocol.io) fetched per the
  spec-research rule; stdout carries protocol frames only, logs go to stderr.
- Testable acceptance: a scripted MCP client (initialize → tools/list → setup_status)
  works; without `--enable-writes` `setup_run` returns a machine-readable refusal and
  the test goes red if the opt-in check is removed (sabotage); an out-of-allowlist path
  is refused.

Status: queued now as a new lane (operator request); independent of the audio fixer
queues and touching no audio DSP files. First slice: explore existing install/CLI
surface, write the interface plan, land the one-command script + a minimal stdio MCP
server with `initialize`/`tools/list`/`setup_status`, with tests and sabotage legs.

## Fresh-eyes review — scan-cli: wave diff verified, no findings — 2026-12-02

Read-only review of the working-tree diff vs `cbc951c`, on the items the lane did not
write; all six verified against code/arithmetic/existing logs:
1. `upmix.rs` — test-only diff (3 hunks inside `mod tests`; production untouched).
   Python: 24,000/512 = 46 hops; STN 12,287 + 1,023 = 13,310; 14,846−1,536 = 13,310;
   zero hops 25; signal 21. The test derives `stn_latency = r.latency_samples() −
   (n_fft − hop)` = 13,310 (since `latency_samples = n_fft−hop+STN`, :1025) and asserts
   exact 21 at :4670/:4727-4728; `closure-fix/before.log` shows the old `>= 24` failing on
   the real path ("only 21 signal-carrying hops in 46 total"); sabotage 21 vs 20 EXIT 101;
   green 1 passed after restore.
2. `externalization.rs` — :1945 `c*(b_ild*ild + b_sg*sg) + b_ild_tsd*ild_tsd` matches Li
   2020 Eq. (8) with ILD-TSD outside gamma; test :2297/:2300 pins 0.475 and
   2.243_770_112_930_04; python re-derivation from PAPER_MEANS/Mapping gives diff 0.0 for
   both; JND gates :632/:637 are `>=`, boundary test :1111 green, sabotage-jnd red "got 0";
   no stale 0.405/2.333 pins. Observation only: `closure-fix/module-externalization.log`
   shows `plus::tests::academic_nuke_hankel_room_slepian_externalization_integration`
   failing, but its path has zero li2020 references — not caused by this diff; plus.rs is
   closure-fix's lane and its triage owns it.
3. `localization.rs` — :2718-2721 series is `1 − 1/(2κ) − 1/(8κ²) − 1/(8κ³)`; mpmath
   I1/I0(1000) = 0.9994998748748042802; −1/8 residual 1.96e-13 vs −1/16 6.27e-11 (tol
   1e-12 at :4334); the pinned literal differs by 2.0e-17; the comment's "2.3e-9 at κ=300"
   verifies; sabotage red 101; module 23 passed. Info nit: the code comment cites DLMF
   10.40.1 only while the test also cites 10.40.3 (documentation only).
4. `checks.rs` — imports :1706/:2180; both call sites :1783/:2339 use
   `< EXT_TEMPLATE_LIMITED_DRY_GATE`; grep finds no 0.60/0.68 literal left; the gate
   hard-fails (`fail()` → `Status::Fail` :63-70; `audit_cochlea` returns Err); dry 0.652
   passes (< 0.68); the measured PASS line is in `spec-audit/gap1-cochlea-green.log`.
5. `abras-cli/src/main.rs` — :447 reads "Luff (2022) C^1 2-stage boxcar"; no Signalsmith in
   main.rs.
6. docs — `ABRAS_SCAN_FMM_BEM_NTT.md:37` 2.873 mm equals `bem.rs:12/:896`;
   344.8/(20,000·6) = 2.87333 mm. `PATENT_CLEAN_MASTERING_SUITE.md:93` matches limiter.rs:
   ratio 0.5822419/0.4177581 (`BOXCAR_SPLIT_RATIO` :321), lengths split+1 and
   ramp−split+1 (:349-353; support ramp+1), squared `g_min` + sqrt (:362/:377), `new(ramp)`
   at :915, window incl. pre-roll :1201-1216.
Verdict: the six wave fixes are spec-correct and their tests discriminate; no findings, no
edits. This is an independent second read, not a substitute for the one-tree gate.

## Fixer report — gate-sweep: 5 CUDA findings closed — 2026-12-02

All five fixed; HEAD unchanged, no commits. Edits: `crates/abras-cuda/kernels/
{goldilocks_ntt, ozaki2_optimal_q, ozaki2_blackwell_mma, bem_matvec, nupola_mac,
pose_bus}.cu` + `crates/abras-cuda/src/lib.rs` (+335 test lines).

1. **goldilocks mask UB** — added `gl_mask_active(mask, idx)` (defined past bit 31: only
   `0xFFFFFFFF` keeps those rows active), routed the fused early-return (:137) and both
   UPOLA loop checks (:221, :254). Test
   `fused_ntt_channel_mask_is_defined_past_bit_31`: mask `0x1` leaves rows 1..=32
   untouched, `0xFFFFFFFF` transforms row 32, UPOLA MAC probe [1,1], plus a source pin.
   Sabotage (raw shifts restored) RED at the source pin; with the pin lifted, runtime MAC
   [0,0] vs [1,1]. Builds sm_120a and sm_75 exit 0.
2. **optq residue multiply** — the prescribed `assert(mod <= 65536)` was **wrong**: the
   existing `u128_to_f64_epilogue_matches_a_single_round_to_nearest_even` test uses a
   synthetic one-channel CRT with mod = 0xFFFFFFFF, r = inv = 1, exact despite the wide
   modulus, so the assert rejected a supported use. Replaced with a widened multiply
   `(uint32_t)(((uint64_t)r * (uint64_t)crt_inv[ch]) % mod)`, exact for every i32 modulus
   the MP plan constructor accepts (product < 2^62), no panic. Test
   `optq_crt_residue_multiply_is_exact_past_2_to_16`: pins 65,535² = 4,294,836,225 < 2^32,
   shows u32 wraps at 65,537 (0 vs exact 1), and launches a two-channel plan
   (m0 = 65,537, m1 = 196,610 = 3·65,537−1, inv0 = 65,536, r0 = 65,536) through the
   production CRT kernel: exact 196,610, u32 form 0. Sabotage bare u32 RED at the source
   pin and, with the pin lifted, runtime Some(0.0) vs Some(196610.0); u128 epilogue test
   rerun green. Builds sm_120a (236 IMAD.WIDE), sm_75, sm_89 exit 0.
3. **bem_matvec addend claim** — comment-only correction: the addends are NOT
   bit-identical (CPU correctly-rounded division + sqrt in `v3_norm` vs the kernel's
   ordered-multiply Newton rsqrt, no MUFU/division); the measured gate is
   max|gpu−cpu| ≤ 1e-13. `cuda_solid_angle_diag_matches_cpu_assembly` green at
   3.331e-16, n = 8,192. No red leg exists by construction. Build sm_120a exit 0.
4. **stale flush bounds** — derived with python: INT8 `:413` 32,768 × 119² = 464,027,648
   (5.285e8 at the radius-127 cap) < 2^31; FP8 `:613` 16,384 × 32² = 16,777,216 = 2^24
   exactly (last exact FP32 integer); same typo class in `ozaki2_blackwell_mma.cu`
   `:572/:730` fixed (16,384 × 8² = 1,048,576 = 2^20); the legacy `:876` "~1.03e8 <<
   2^31" was derived correct for the ≤113-modulus radius-56 schedule and left. Comment-
   only; builds sm_120a exit 0.
5. **LLP64 `long`** — `nupola_mac.cu` 2 sites + `pose_bus.cu` 9 sites → `int64_t`
   (+`<stdint.h>`); `unsigned long long` helpers left (64-bit on LLP64). Test
   `kernel_index_arithmetic_uses_fixed_width_types` scans all 14 kernels for bare `long`;
   sabotage restoring `(long)` in pose_bus RED at [94,94,94,94]; restored green. Build
   sm_120a exit 0.

Final gates: full `abras-cuda` lib suite 21 passed / 0 failed / 2 pre-existing ignored
(`bench_fused_ntt…`, `cuda_per_arch…`), including the native all-14
`nvcc --fmad=false` zero-FMA audit and the multi-arch ozaki2/optimal-Q/nupola/fdn/
room-tail SASS audits; `cargo fmt --all -- --check` exit 0 (only abras-cuda/src/lib.rs
needed formatting, applied with `cargo fmt -p abras-cuda`); clippy `-p abras-cuda
--all-targets -D warnings` exit 0; targeted core: `nupola_` 12/0,
`gpu_path_is_bit_identical` 2/0, solid-angle 1/0, `ozaki2_optimal_q_` 3/0. Logs in
`target/agent-logs/gate-sweep/fix-cuda/` (`final-full-abras-cuda.log`, `final2-*.log`,
`sabotage-*.log`, `audit-*.log`, `parity-*.log`, `fmt-check-v2.log`,
`clippy-abras-cuda.log`, `final-kernel-diff.txt`).
Honest gaps: (a) sm_61 SASS cannot be produced under nvcc 13.5 ("Unsupported gpu
architecture") — the multi-arch audits skip it by design, not a skipped test; (b) LLP64
execution is unavailable on this Linux LP64 host, so the source-token scan plus sabotage
is the discriminator and a real Windows/MSVC run needs a Windows host; (c) findings 3 and
4 are comment-only, so no runtime red leg exists by construction.

## Fixer report — bem-fmm: 12 personalization/HRTF findings closed — 2026-12-02

All 12 closed; full `abras-core` lib suite green 977 passed / 0 failed / 17 ignored in
485.95 s (`core-lib-full.log`). No finding was wrong at code level. Files: `sofa.rs`,
`hptf.rs`, `cochlea.rs`, `bem.rs`.

- #1 Medium `sofa.rs` — SourcePosition now AES69 spherical: new
  `cartesian_to_sofa_spherical` (:3522); `sofa_from_bem_hrirs` (:3552) exports
  (azimuth°, elevation°, radius m) with Type "spherical" and Units "degree, degree,
  metre" (`PositionMetadata::default()`). Tests `check_bem_export_alignment` (:4027) and
  `bem_export_roundtrips_with_full_length_ir` (:4102) assert the triple; sabotage
  (cartesian export restored) red EXIT 101, left "cartesian" right "spherical". Real
  fixtures: 25 sofa tests pass with `ABRAS_SOFA_FIXTURE_ROOT=~/.cache/abras-papers`;
  HUTUBS pp1 reads and decodes bit-identically (`sofa-real-fixtures.log`).
- #2 Low `bem.rs` — `flip_edges` now refreshes all six incident `vfaces` lists (:1891;
  new0→u,w,x and new0+1→v,w,x, was w,x only). Test
  `edge_flip_refreshes_shared_vertex_adjacency` (:7193, two-flip fan); sabotage (w,x-only)
  red EXIT 101, left 42 right 44 faces.
- #3 Low `hptf.rs` — monotone argmax fallback deleted; `let Some((peak_index,
  prominence)) = best else { return Ok(None) }` (:1353); a band with no local maximum
  returns Ok(None). Test (:2416) extended with a zero-gate flat/rising band; sabotage
  (fallback restored) red EXIT 101.
- #4 Low `cochlea.rs` — module doc now lists seven expectation-error cues (MSS, ISS,
  MSSD, ISSD, ITIT, IC, MI) and credits ITSD to Li et al. 2020, not Baumgartner-Majdak
  (:20); doc-only, no behavioral test.
- #5–#8 Low `sofa.rs` dead code — `Msg.flags` (:717), `Btree2.rec_size` (:1985),
  `read_normalization` dead space binding (:2871), `parse_dataspace` simplified (:1115);
  runtime behavior identical, no discriminating test exists or is possible; evidence is
  compilation plus the 25 real HDF5 v1/v2 SOFA reads.
- #9 Low `sofa.rs` — ListenerPosition/ListenerView/ListenerUp are now mandatory:
  `read_positions(..., true)?.ok_or_else(...)` names the missing dataset. Test
  `rejects_missing_mandatory_listener_datasets` (:3926) renames each link in turn;
  sabotage (optional read) red EXIT 101; real AES69 files still load.
- #10–#12 Low `cochlea.rs` NSIM — `nsim` (:96) now uses Hines & Harte 2012 Eq. (5):
  3×3 square uniform window (unweighted sums, WINDOW=9), `(σrd + C2)/(σrσd + C2)` with
  C2 = (0.03L)² (no 0.5 factor), no 0..1 clamp (−1..1); docs fixed. Test
  `cochlea_nsim_matches_hines_harte_2012_eq5` (:739) pins
  0.992_343_348_120_729_8 and −0.787_468_649_071_140_3 at 1e-12 (primaries: ARROW PDF via
  Wayback confirms "3x3 square window" and Eq. 5). Three sabotages red EXIT 101 against
  that test: Gaussian σ0.5 → 0.989676149451470; 0.5·C2 → 0.989089425865808; 0..1 clamp →
  anticorrelated 0.0. ZBC end-to-end re-pinned: identical = 1.000000000000, distorted =
  0.314_013_857_599 (1e-6; zbc.rs seeds fixed, deterministic).

Verification: targeted green — sofa 25, hptf canal 3, bem edge_flip 5, cochlea nsim 2;
rustfmt --check on all four files EXIT 0; clippy workspace non-CUDA shows only the two
pre-existing plus.rs:16473-16474 doc-list warnings (closure-fix lane) and no diagnostics
in the four touched files; the pipeline.rs type_complexity does not appear without
`--features cuda` (and was fixed by scan-cli). No commits. Fixes without a sabotage leg,
stated honestly: #4 doc-only, #5–#8 dead-code removals. B1/B2 follow-up in flight (full
suite rerun `core-lib-full-after-b1b2.log`).

## Audit report — pipewire-hooks: GUI metering spec audit (read-only) — 2026-12-02

One Low finding: `limiter.rs:1489-1492` (with `:803-815`) is missing the promised in-code
note for the Punchy pre-clip GR exclusion (roadmap :2012-2013 says the pre-clip
attenuation is deliberately excluded from GR "to be documented in code"); the GR comment
explains the reduction vs scheduler intent but never names the clipper. Related and also
unstated: `block_pre_tp_lin` is filled at :1302-1306 **after** the ADAA2 clipper runs at
:1280-1284, so in Punchy mode the input bank reads the post-clipper peak, not the raw
input. One comment covering both closes it; nothing functional is wrong.
INFO — the operator report's optional selectors
(`gui-metering-report-2026-12-01.md:127`: PPM Type II/Type I/Fast, Hold 1.5 s/Infinite,
Scale −36..+6/−60..+6) are not implemented; the code fixes Type II (`meter.rs:263-272`),
1.5 s hold (`PPM_HOLD_S` :269) and −36..+6 (`widgets.rs:1925-1926`); the Options popover
(`main.rs:5143-5186`) exposes only detector ratios + transfer curve. This matches the
roadmap's committed stage-2/3 scope (:1511-1515, :1880-1882) → a deferred selector, lead
decision backlog vs omitted. INFO — ledger staleness, not a defect: roadmap :1869
records stage-1 card height 120 px, the tree has `CARD_HEIGHT = 240.0` (`main.rs:1174`),
implementing the later 2× operator request (:1991-1992).
Claims verified: (1) id_salt on all four ScrollAreas (`main.rs:1179/:1316/:1592/:1740`,
unique; fixed heights :1174/:1304; prepend compensation :1313-1322; shared
`selected_queue` + `QUEUE_ROW_GONE` :637; `scroll_to_rect(Align::Center)`
:1214/:1384/:1648). (2) LimiterMeters pre-TP/GR/post-TP banks + max-GR latch
(`meter.rs:374-431`, fetch_max on non-negative f32 bits :383-387, `swap(0)` read
:408-421; `LimiterDisplay` :441-492, latch from `hold_db` :467-472; GUI consumes every
card each frame `main.rs:8444-8446`, preview :8466-8471; reset via `Meters::reset` →
`limiter.clear` :243; tests keep-block-maxima and display-latch). (3) Wall-clock PPM
Type II 8.57 dB/s, 24±0.5 dB/2.8 s (`meter.rs:263-272`, law :305-321; test :817-842 pins
8.571428571 and τ=1.0133537911 at 60 fps and 1 kHz; green `ppm-green.log` 15/15,
sabotage `ppm-sabotage.log` red "60 fps fall: −47.99999999999991 dB"; GUI dt
`clamp(1/120, 0.1)` `main.rs:8443`, 16 ms repaint :8525-8529). (4) Publish only while a
display watches (`playback.rs:900-923` gates `set_telemetry`/`observe` on `watched`;
chains telemetry false :1090/:939; `main.rs:8465` sets it from `tab == TruePeak`;
`set_meter_watched` :1135; test :1721-1802 off→on→off including the ballistic consume;
green `gui-telemetry-green-final.log` 166/0/1; sabotage red at :1736 left 5 right 0).
(5) Zero-alloc read via `swap(0)` — `take()` uses `array::from_fn` + per-cell swaps, no
heap; `observe` slices only; `slot_peaks()`/`peaks()` return fixed arrays (`meter.rs:192`,
:206); post-TP `Detector::reset_peak()` per block (`limiter.rs:1038-1052`); the only
allocation is the `post_side` vec at `set_telemetry(true)` (`:997-999`), once per watch
transition, not per block/frame. (6) BoxcarSmoother 1.8d depth-2 split — `limiter.rs:321`
ratio, :344-379 `split = round(order·0.5822419)`, lengths split+1 / order−split+1, squares
into stage 1, sqrt after stage 2; Punchy-only at :912-916, applied :1216; reference test
`limiter::diag::boxcar_smoother_matches_the_luff_depth_two_reference` (:3048-3083)
recomputes both moving averages literally over 7 attack values × 256 samples at 1e-12;
green `limiter-1.8d-reverify-20261202.log` 29/0 EXIT 0; sabotage red EXIT 101 "attack 1
sample 0: got 0.9298970603904082, reference 0.9325357714665045". (7) Pipeline/CLI gating
— `pipeline.rs:1605` builds `PeakStage::new(cfg, work_rate, opts.tap.is_some())`;
`publish_limiter` :755-766 only publishes when `telemetry_enabled()`; tap test :2896-2950
asserts a positive reading when asked and `seen.is_none()` for `PeakStage::new(..., false)`
("telemetry ran unasked"); clippy alias fix at :2901. (8) Rack call-site —
`main.rs:4853-4891` selects preview only when the audition is active (:4733-4737; sabotage
`gui-telemetry-sabotage-preview.log` red "Idle took the rack"), draws
`limiter_rack(view, ceiling, guard, 176)`, reset :4901-4910; rack internals in
`widgets.rs` match the committed constants (`widgets.rs:1925-1940`, 28-segment test
:2897), and stage-3 sabotage `gui-meters-sabotage.log` reds 4 tests / restored green
`gui-meters-green.log` 161/0/1.
Dead code / unused parameters: none introduced in the scoped changed regions
(`limiter.rs`, `pipeline.rs`, `main.rs`, `playback.rs`; `meter.rs` is committed at HEAD and
carries no diff); `PPM_TYPE_II_TAU_S` is a documented pub constant used by the test;
`LimiterMeters::clear` is used by `Meters::reset`; no new `#[allow(dead_code)]` (only the
pre-existing `#![cfg_attr(not(unix), allow(dead_code))]` at playback.rs:86); clippy logs
for both `abras-gui` and `abras-core` meter work finish with zero diagnostics
(`gui-meters-clippy.log`, `gui-telemetry-clippy2.log` EXIT 0).
Verdict: every recorded GUI-metering spec claim is wired as stated and the tests are real
and discriminating; one comment gap, two informational notes.

## Full-suite baseline — abras-core lib — 2026-12-02 04:10

`target/agent-logs/bem-fmm/core-lib-full.log`: the full `cargo test --release -p
abras-core --features cuda --lib` run on the current working tree (all lanes' uncommitted
fixes in place) finished **977 passed, 0 failed, 17 ignored** in 485.95 s, including
`scan::tests::stage3_2dgs_pgsr_tsdf_to_stage4_watertight_fmm_bem_end_to_end` and
`bem::tests::fmm_multipole_matches_dense_and_converges_with_degree`. This is the first
whole-core green covering the wave's changes; it still needs the one-tree freeze gate
(workspace tests/clippy/fmt/lean_gate) once the fixer lanes stop editing.

## Impl dispatch — Easy Mode core slices (closure-fix + room-bass) — 2026-12-02

Audit fixer slots freed (closure-fix: plus.rs #2/#3 closed; room-bass: LRA/STL/ffmpeg
closed), so the Easy Mode Master spec's core slices start now, before GUI integration;
both are new files in disjoint owners' lanes and touch no audio DSP or GUI code.

- **closure-fix → `crates/abras-core/src/easy_mode.rs`** (new; one `pub mod easy_mode;`
  line in `lib.rs`): questionnaire types (headphone class / content / scan availability /
  room class / platform) → concrete settings mapping (FEC prior + DTF mode from headphone
  class; renderer chain GFDN/FDTD/Hybrid from content + room; HRTF source from scan
  availability), every auto-chosen value carrying its one-line "why" provenance and an
  override path; unit tests per mapping rule plus env-gated sabotage legs forcing a wrong
  pick red; a missing scan/capture asked for by the questionnaire must return a loud
  error, never a silent default. GUI, hptf.rs, sofa.rs, scan code untouched.
- **room-bass → `crates/abras-core/src/room/estimate.rs`** (new; one `pub mod estimate;`
  line in `room.rs`): room-parameter estimator used by the Easy Mode selection — broadband
  RT60 from a supplied impulse response via the existing decay machinery, reverberation
  ratio, and a room-size class; synthetic exponentially-decaying IRs with known T60 as
  the test fixtures (no external files), discrimination/sabotage legs, rustfmt + scoped
  clippy. Easy Mode's best-measurement scoring consumes this later; hrtf_dataset.rs is
  scan-cli's lane until it reports.
Done criteria for both: targeted tests green from the logged command, sabotage leg shown
red on the intended assertion and restored green, `rustfmt --check`, scoped clippy exit 0,
no commits, report with file:line + log names.

## Fixer outcome — bem-fmm: B1/B2 closed; post-fix full core suite 981/0/17 — 2026-12-02

- B1 short-IR underflow (`bem.rs`): `FmmBemSolver::MIN_BINAURAL_IR_LEN = 8` (:4830) with the
  underflow rationale; `synthesize_binaural_irs_with_cuda` clamps
  `ir_len.max(MIN_BINAURAL_IR_LEN)` (:4868); both public docs state the clamp (:4836-4837,
  :4857). Test `bem::tests::binaural_synthesis_clamps_short_ir_len_to_the_documented_
  minimum` (:8471) sweeps ir_len 1..7 and asserts finite 8-sample IRs. Sabotage (clamp
  removed) EXIT 101 `attempt to subtract with overflow` at the taper index
  (`sabotage-b1-short-ir.log`).
- B2 open-mesh rejection (`bem.rs`): `new_with_cuda` runs `mesh.stats(343.0)` and returns
  Err `"BEM mesh is not watertight: N boundary edge(s) …"` when `!is_watertight`
  (:3113-3130); the `new` doc states the closed-surface precondition (:3101-3108). Test
  `fmm_bem_solver_rejects_an_open_mesh` (:8439): 5-triangle open fan (5 boundary edges,
  passes the old len>=4 gate) must return Err naming the count. Sabotage (gate removed)
  EXIT 101 "open mesh must be rejected, not silently assembled" — the old code returned
  Ok (`sabotage-b2-open-mesh.log`). Restored `b1-b2-restored-green.log`; rustfmt EXIT 0;
  `cargo clippy -p abras-core --all-targets` EXIT 0, 0 warnings.
- Full core lib suite after B1/B2: **981 passed, 0 failed, 17 ignored** in 487.13 s,
  EXIT 0 (`core-lib-full-after-b1b2.log`; baseline 977/0/17, +4 tests incl. the two new
  and concurrent lane additions). `stage3_2dgs…` and `fmm_multipole…` both ok.
- Original 12 fixes re-confirmed one line each (file:line / test / sabotage): #1
  sofa.rs:3522,3552 spherical SourcePosition + roundtrip (4027/4102; red EXIT 101);
  #2 bem.rs:1891 flip_edges six vfaces lists (7193; red); #3 hptf.rs:1353 argmax fallback
  deletion (2416; red); #4 cochlea.rs:20 doc-only; #5-#8 sofa.rs dead-field removals
  (717, 1985, 2871, 1115; behavior-identical, no discriminating test applies); #9
  sofa.rs:2769/2777/2586-2590 mandatory listener datasets (3926; red); #10-#12
  cochlea.rs:96 NSIM square window / C2=(0.03L)² / unclamped [-1,1] (739; pins
  0.992_343_348_120_729_8 and −0.787_468_649_071_140_3; three sabotage values
  0.989676 / 0.989089 / 0.0). Real HUTUBS fixture read bit-identically
  (`sofa-real-fixtures.log`).

## Real-capture closure — scan-realdata: right frame deterministic through mesh; probe wall — 2026-12-02

`target/agent-logs/scan-realdata/real/right-full-run-rerun.log`, EXIT=124 /
WALL_S=1800 (03:45:29-04:15:29; the lane timeout killed only the FMM-BEM probe).
- Stage 1: ID-1 Russia horizontal, scale 0.0323 mm/px, residual 1.255088 mm,
  privacy_mask=true. Stage 2 BA: RMS 209.883 → 0.0225 px, VCM ±11.03 % f, scale err
  0.009 mm, 6 LM steps. Stage 3-4: 17494 verts / 35000 tris, watertight=true
  (boundary=0, w=1.0000), max_edge 11.13 mm, remesh budget met. Exact reproduction of
  the 11:25 figures → the current binary is deterministic on the real capture. Seeds
  were the operator's exact corners (side samples 78/103/19/35 identical to the
  interrupted 17:48 run). No `.obj` exported (export follows the probe); scan CLI has no
  audio backend, nothing sounded.
- Same 1800 s CPU wall on left and right frames; MAXRSS recorded 14.3 GB on the left
  run. Recorded as the remaining real-capture item (probe cost/memory), assigned below
  for an anomaly-first investigation.
- Anchor red remains a stale-log artifact: current HEAD green 5/5 fresh + 2/2
  serialized, sabotage-discriminating, scan.rs restored byte-clean; scan suite 56/0.

## Fixer outcome — scan-cli: M2 H1/H2/H3 closed — 2026-12-02

`hrtf_dataset.rs` only (+120/−29); sofa.rs untouched; all logs under
`target/agent-logs/scan-cli/`.
- H1 silent HUTUBS skip: `hutubs_subset_dir()` (:2027) returns PathBuf — env
  `ABRAS_HUTUBS_SUBSET_DIR`, else `$HOME/.cache/abras-papers/validation/hutubs`; panics
  naming every tried path when neither is a directory; an invalid explicit env var fails
  with no cache fallback. Ingestion test (:2089) now does real work: "440 directions x
  256 taps x 2 ears, fs 44100 Hz, id pp1; adapter output bit-identical to the SOFA
  reader" (`h1-green.log`); sabotage (env at /nonexistent) EXIT 101
  (`h1-sabotage.log`). The 12-subject personalization experiment (:2304) is an explicit
  `#[ignore]` (shared cache legitimately holds pp1 only; a runtime panic would red every
  default suite run on this host/CI — libtest's ignored count is the visible not-run
  signal); forced `--ignored` without 12 subjects fails EXIT 101 naming path/count/
  requirement (`h1-personalization-forced.log`), and runs when the full subset exists.
- H2 doc: z_coordinates (:1028-1032) now says sample (1/(n−1)) standard deviation and
  states the Gram basis; test renamed `z_coordinates_have_unit_sample_variance` (:1681);
  doc/name-only (h2-green.log 1 passed).
- H3 source_units honoured: spherical arm (:1213-1225) parses
  `position_metadata.source_units` via `source_angle_deg` (:1293) — degree/degrees
  bit-exact, radian/radians convert, anything else is `HrtfError::Sofa` naming
  SourcePosition:Units; cartesian unchanged. Omitted Units still defaults to degrees
  (verified against sofa.rs `read_position_metadata`). New test
  `sofa_adapter_honours_radian_source_units_and_rejects_unknown_units` (:1925); sabotage
  (old units-blind arm) EXIT 101 at the azimuth assertion; restored green.
- Gates: rustfmt on the file EXIT 0; `clippy -p abras-core --lib -- -D warnings` and
  `--tests` both EXIT 0; file suite 19 passed / 1 ignored.

## Next-wave dispatch — 2026-12-02

- **bem-fmm → HyprEQ/FEC/DTF core tasks 1-4** (hptf.rs, sofa.rs, hrtf_dataset.rs now
  free; CLI/GUI/pipewire excluded — task 6 goes to scan-cli later): PCHIP wiring + ensemble
  importer; QP Global Fit with `w(f)=1/(σr²+σrig²+σfec²)`, 3.0 dB half-octave adaptive
  knee, 64-bit min-phase Hilbert FIR; three FEC priors (ClosedBack +1.50 dB @ 7 kHz,
  OpenBack unity, Iem711 7.2-9.2 kHz notch); `normalize_sofa_to_kb5000_bridge()` with
  cos(el) area weights, DF division, ±3.5 dB regularized bridge. Acceptance: the spec's
  three sabotage legs (drop cos(el), drop clamp, skip DF division) each red, FEC constant
  tests, fixture-gated tests fail loud, no realtime cost.
- **scan-cli → GUI client reconnect after daemon restart** (pipewire ledger row 30;
  abras-gui/src/ipc.rs + main.rs only): bounded-backoff reconnect, socket re-bind on
  restart, autostart option, status surfaced in the GUI; unit/state-machine tests plus a
  dummy-socket daemon-death/restart harness; sabotage leg.
- **scan-realdata → FMM-BEM probe cost/memory investigation** (anomaly-first): 1800 s
  wall + 14.3 GB RSS at the 17,494-vert mesh is anomalous for the ACA/FMM policy; measure
  which operator is selected and attribute phase time/RSS; fix a genuine mis-selection or
  unbounded allocation with tests/sabotage, else record a measured limit and replace the
  silent wall with an honest budget error. bem.rs scope.

## Follow-up outcome — pipewire-hooks: limiter comment + relay contract — 2026-12-02

- Low finding fixed, comment-only (`limiter.rs:1493-1500` inserted; original :1490-1492
  unchanged): Punchy's Residual ADAA2 pre-clipper is deliberately excluded from the GR
  reading — it attenuates the input frame at the top of `step`, while `g` multiplies the
  delayed frame being emitted, so folding the clip in would misattribute a reduction to
  the wrong frame; `block_pre_tp_lin` is filled just after the clipper because in Punchy
  mode the input bank is the post-clipper peak entering the side chain. `rustfmt --check`
  EXIT 0; `git diff` adds only `//` lines; no build/test rerun needed.
- Relay re-scope contract written: `docs/handoffs/windows-relay-design-2026-12-02.md`
  (452 lines, untracked). Contents: decisions D1-D10; control messages
  (`relay_hello`, `relay_stats`, `meter_subscribe`, `reset_meters`, `list_sources`,
  `set_room`, `set_head`) with named error codes; PCM handshake v2 (`mode:"relay"`,
  `pre_roll_frames`, `pdc_frames`, `session_id`, 64-frame clamp; v1 PCM header kept, kind=2
  keepalive; 60 s relay idle timeout); supported-rate set 44.1-192 kHz; pre-roll clamp
  `[2*quantum+256, queue_frames/2]`; queue 5 ms min / 100 ms capacity; meter event
  `pre_tp_lin`/`gr_db`/`post_tp_lin` + PPM in/reduction/out + max-GR latch; reconnect
  250 ms → 2 s backoff, Live within 2 s; runtime room/head selector with generation and
  `latency_change_requires_reactivate`; 20-row REUSE/PARTIAL/BUILD/GAP element table;
  plugin shells (`abras-relay-protocol`, `-clap`, `-vst3` opt-in/MSVC) with eight load
  rules, latency reporting, RT verification (0 allocations/10k calls, no locks/syscalls),
  host acceptance (clap-validator, pluginval 5); WASAPI daemon split with `AudioBackend`,
  10 ms period, PI-controlled SRC with drift reporting, `ABRAS_REQUIRE_WASAPI=1`;
  milestones M0-M5 with gates; six open decisions (VST3 license blocks M3; named-pipe
  transport decision at M0; loopback backend wasapi-rs vs windows crate; one session per
  daemon v1 limit; latency invariance measure-before-promise; Windows CI host-gated).
- **Lead accepts the contract.** Dispatch: M0 + M1 on Linux plus pipewire ledger row 29
  (SIGINT graceful shutdown); M3 stays blocked on the VST3 license; M4/M5 on the Windows
  host later. M1's contents subsume ledger rows 13 (PPM/GR meters over IPC) and 18
  (queue depth / PDC totals).

## Operator decisions — 2026-12-02 (AskUserQuestion)

1. **Plugin format / VST3 license.** Operator asked "How about VST2? if we cant do vst3."
   VST2 is not a viable path: Steinberg discontinued the VST 2 SDK — "From October 2018
   onward we are closing down the second version of VST for good. While the VST 2 SDK has
   been unavailable, and so have …" (forums.steinberg.net/t/vst-2-sdk-discontinued/201774),
   and the Help Center ("VST 2 Discontinued", updated 2022) states Steinberg host apps and
   plug-ins will offer VST 3 compatibility only; VST2 compatibility is legacy-host-only.
   No new VST2 licenses are issued and the SDK is no longer distributed.
   **Decision: CLAP is the shipped relay format (MIT/Apache, no SDK entanglement); no VST2
   build.** VST3 remains a possible opt-in shell later under the GPLv3 SDK option (the
   shell is a thin IPC client, so it does not affect the core crate's licensing); M3 stays
   out of scope until a real host need appears.
2. **Commit scope.** Operator chose "Code + docs, exclude lane reports": at the final
   commit/push include source, README, the roadmap ledger and design docs
   (`docs/handoffs/windows-relay-design-2026-12-02.md` etc.); leave per-lane audit report
   files (e.g. `docs/handoffs/gui-metering-report-2026-12-01.md`) untracked. AGENTS.md is
   never committed (hard rule).
3. **Pascal dropped from the matrix.** Operator chose "Drop Pascal from the matrix".
   README and the two spec docs now list Turing/Ampere/Ada/Blackwell only
   (`sm_75..sm_120a`; Pascal/sm_61 removed from every support claim). Follow-up for the
   CUDA-matrix lane: the code literals still name `sm_61` (`abras-cuda/src/tuning.rs:22`,
   `lib.rs:31-32/99/109/126/182`, `abras-verify/src/checks.rs:4086/4162/4181`) — clean them
   when the dedicated CUDA coverage/tuning agent runs; the promise is already correct.
4. **Master-setup install scope: as installed today.** `scripts/build-install.sh` defaults
   to `$HOME/.local/bin` (`ABRAS_INSTALL_DIR` override, `--prefix` flag); the one-command
   master setup keeps that user-local default.

## Fixer outcome — spec-audit: master setup + opt-in MCP server (first slice) — 2026-12-02

- `scripts/master-setup.sh` (349 lines, +x): one command, 9 steps — preflight → CUDA
  detect (`command -v nvcc` + `timeout 10 nvidia-smi -L` or /dev/nvidiactl) → optimized
  build → `abras-verify --require-all` with a hard stop before install (:219-226) →
  install 5 bins (`abras abras-scan abras-gui abras-pipewire abras-mcp`) with
  `.pre-<stamp>.bak` backups → systemd user unit with
  `ExecStart=<prefix>/abras-pipewire --connect --layout <layout> [--head-mesh …]` →
  first-run profile (scan via `abras-scan --burst DIR --out head.obj` then
  `abras --mode plus --head-mesh … --profile-save …`, or `--profile-save` with no
  capture) → daemon start only when pipewire.service is active → `ready`. Flags
  `--dry-run` (prints exact commands, touches nothing), `--yes`, `--prefix`, `--cuda`,
  `--capture`, `--ref-opcodes`, `--layout`, `--mcp-hint`. Test hooks
  `ABRAS_MASTER_SETUP_SKIP_BUILD/_VERIFY_BIN/_LOG_DIR`.
- MCP server: `crates/abras-cli/src/mcp_main.rs` (759 lines) + `[[bin]] abras-mcp`
  (hand-rolled JSON-RPC 2.0 over serde_json, no new crates): initialize → initialized →
  tools/list → tools/call; protocol versions {2024-11-05, 2025-03-26, 2025-06-18,
  2025-11-25} echoed, else latest; stdout protocol-only, logs stderr. This wave
  advertises only `setup_status` (read-only, readOnlyHint); schemas fixed for
  setup_plan/setup_run/verify_status/daemon_start/daemon_stop/profile_create behind
  `require_writes()` + `is_write_allowed()` confinement (repo, install prefix,
  `~/.cache/abras-*`; relative "." canonicalized so it cannot normalize to an empty
  root).
- Tests: `tests/mcp_protocol.rs` 4 wire tests (every stdout line JSON; version echo;
  pre-initialize -32600; unknown tool -32602); `tests/master_setup.rs` 7 tests incl.
  dry-run determinism/zero writes, ExecStart pins `--head-mesh`, injected verifier
  failure stops before install, sandboxed e2e with fake cargo/systemctl/binaries and
  rerun backups. Measured 12 + 4 + 7 passed, 0 failed; clippy -D warnings clean;
  rustfmt and `bash -n` clean. Seven sabotage legs each red then restored, incl. a weak
  ExecStart assertion (fixed) and a real `tee` failure on a fresh host (run() now mkdirs
  the log dir).
- Honest gaps: five mutating tools not wired yet (next wave); the real build+install
  path exercised only via dry-run/failure ordering and the sandbox e2e, not live; the
  unit uses direct `--head-mesh` (a typed flag that the bundle also states is a hard
  error in the daemon); `setup_status` reads the default verify log dir.

## Fixer outcome — closure-fix: Easy Mode core mapping — 2026-12-02

`crates/abras-core/src/easy_mode.rs` (new) + one `pub mod easy_mode;` line
(lib.rs:62). Premise note: the spec defines three headphone classes, not four —
implemented the three.
- Inputs: HeadphoneClass:41, Content:60, ScanAvailability:80, RoomClass:88,
  Platform:109; Questionnaire:329 defaults open-back/music/no-scan/medium/LinuxPipeWire,
  validate():389. Outputs: DtfMode:117, RendererChain:138, HrtfSource:157, FecBand:171,
  FecPrior:184; constants FEC_PRIOR_OPEN_BACK:200, CLOSED_BACK_FEC_PEAK_HZ/DB:207-208,
  FEC_PRIOR_CLOSED_BACK:212, IEM_711_RESONANCE 7.2-9.2 kHz :224-226, notch 8.2 kHz /
  -6 dB / Q 6 :228-232, FEC_PRIOR_IEM_711:235.
- Provenance: Chosen:246 (value/auto_why/override_why, why():279, with_override():267);
  EasySettings:286 with four with_* overrides; plan():534.
- Pickers (sabotage_enabled:419; umbrella `ABRAS_SABOTAGE_EASY_MODE_PICK` + per-rule
  FEC/DTF/CHAIN/HRTF): open-back → unity FEC + StandaloneBaked; closed-back →
  +1.50 dB @ 7 kHz + DownstreamKb5000; IEM711 → notch 8.2 kHz, -6 dB, Q=6 +
  StandaloneBaked. Games → GFDN all rooms; Music Small/Medium → FDTD, Large → Hybrid;
  Movies → Hybrid. Scan dir → Scan(path); no scan → DefaultPp52 (HutubsPick is the
  estimator slot). Missing capture dir → Err(MissingScanDir{path}) naming rule 11; a
  file instead of a dir → ScanPathNotDir — no silent default-HRTF fallback.
- Evidence: easy-mode-green/restored/final logs EXIT 0, 11 passed / 0 failed; sabotage
  legs FEC/DTF/CHAIN/HRTF/PICK each EXIT 101 on the intended assertion (incl. the
  missing-scan panic "must never fall back to the default HRTF"); rustfmt EXIT 0;
  `clippy -p abras-core --lib --tests -- -D warnings` EXIT 0, 0/0.

## Fixer outcome — room-bass: Easy Mode room estimator — 2026-12-02

- New `crates/abras-core/src/room/estimate.rs` (untracked; add at commit) + one
  `pub mod estimate;` line at room.rs:25. API: `RoomEstimate {rt60_s,
  reverberation_ratio, size_class, confidence}` :120, `RoomSizeClass` :93 with
  `from_rt60` :104, `estimate_room(&[f32], u32)` :140; constants DIRECT_WINDOW_S
  2.5 ms :68, SMALL_MAX_RT60_S 0.30 :75, MEDIUM_MAX_RT60_S 0.60 :84,
  DIRECT_DOMINATED_FRACTION 0.999 :88.
- Method: RT60 = ISO 3382-1 T30 least-squares fit of the Schroeder EDC over −5..−35 dB,
  −60/slope (docs cite Schroeder 1965 JASA 37 409-412; ISO 3382-1 Annex A), with the
  EDC from the existing `room::decay::analyze_ir` (Lundeby 1995; Chu 1978) so no decay
  machinery is duplicated; `late_rt60_s` when the EDC spans <35 dB; direct-only → 0.
  `reverberation_ratio` = E_rev/E_direct (2.5 ms window from the 20 dB leading edge,
  same onset rule as decay::analyze_ir; closed form 1/(e^{W/τ}−1)); `confidence` =
  observed EDC dynamic range / 60 dB clamped. Size thresholds documented with Sabine
  rationale and consistent with datasets.rs measured rows.
- Tests at :257+, 48 kHz noiseless exponentials, 5 % tolerance: 0.20 → 0.2000 s
  (ratio 5.305, Small), 0.40 → 0.4000 s (11.088, Medium), 0.80 → 0.8000 s (22.666,
  Large), all confidence 1.000; direct-only → 0 s / ratio 0 / Small; empty/silent/
  NaN/sample-rate-0 all Err with asserted messages. Sabotage
  `ABRAS_SABOTAGE_ROOM_ESTIMATE_SLOPE` (cfg(test), doubles T60): EXIT 101 "T60 estimate
  0.4000 s differs from 0.2 s by 100.00 % (tolerance 5 %)" at :296; unset green.
- Logs: estimate-1/-final-green/-restored-green (4 passed, EXIT 0), estimate-sabotage-red
  (EXIT 101), fmt-check EXIT 0, clippy feet: one diagnostic outside the lane —
  hptf.rs:2849 `manual_is_multiple_of` in bem-fmm's uncommitted diff; routed to its owner
  (`n_fft % 2 != 0` → `!n_fft.is_multiple_of(2)`); `--force-warn` run shows estimate.rs/
  room.rs clean.

## Install — build-install on the current tree — 2026-12-02 05:0x

Operator asked "build and install it as is now". `scripts/build-install.sh` ran on the
working tree (x86-64-v3, thin LTO, target-v3): workspace `--release --locked --bins`
compiled in 1 m 47 s incl. abras-gui/abras-pipewire (the lanes' transient ipc.rs errors had
cleared), then `abras-verify --require-all`: **141 passed, 0 failed, 0 skipped** (all
groups incl. blackwell sm_120 PTX/SASS zero-FMA with negative control, ntt, bem, scan,
mastering, cuda SASS 688 instrs / 0 FMA). Installed abras 0.5.0-beta.1 into
`/home/sanjxz/.local/bin` with the script's `.pre-<stamp>.bak` reversibility.
`ABRAS_BUILD_INSTALL_EXIT=0` (`target/agent-logs/lead/build-install-20261202.log`).
The freshly built `abras-pipewire` and `abras-mcp` were then installed manually from
`target-v3/release` (build-install only stages the three user binaries; the stale
Dec-1 daemon was replaced, `.pre-<stamp>.bak` kept) — all five bins now 05:02-05:03.
- CUDA parity suite on the same tree: every CUDA parity test ok (BEM dense/ACA/FMM/GMRES,
  Blackwell/Ozaki, NUPOLA, NTT fallback, cuda_report); the run's EXIT 101 is four hptf
  unit tests in bem-fmm's in-flight edit (`InvalidFrequency(0.0)` at hptf.rs:3561),
  flagged to the owner; re-run the suite after that lane lands.

## Dispatch — Body & physics panel must be on the 3D page and actually work — 2026-12-02 (operator priority one)

Operator screenshot of the Plus page's "Body & physics (ABRAS Plus)" block (wave solver,
head radius, torso/snowman, pinna shelf, ear canal, speaker distance, Slepian DPSS tail,
Paraunitary FDN + Velvet, Bark-warped AP, Goldilocks NTT): "those buttons are still only
in plus tab and not in 3d." Directive: "give it to some lane to verify they are there and
actually work in 3d."

Ground truth (lead): `abras-gui/src/settings.rs:171` maps `EngineMode::ThreeD →
RendererMode::Plus`; `BinauralPlus::build` consumes the `PlusCfg` body fields. The
measured-SOFA branch replaces the *head only* (`plus.rs:1757-1835`): pinna shelf, LR4
bass-mono, and the rear decorrelator still apply; ear-canal compensation
(`plus.rs:2175-2191`) and the Slepian/Kaiser tail (`plus.rs:2193-2215`) apply to the
final bank; `physics_engine` selects the Bark-warped rear AP at `plus.rs:1665`. The
comment at `main.rs:3664-3672` ("body-model controls do nothing in 3D") is therefore
wrong for pinna shelf / ear canal / Slepian / AP choice, and head radius / torso /
wave solver are synthesized-head-only when a SOFA is loaded. The lane must produce the
exact per-control truth table.

Assigned to scan-cli (GUI lane): extract the block into one shared render method, render
it on the 3D page (Spatial sub-tab) with labels stating when each control applies, verify
the panel and the per-control effect in 3D mode, test red under sabotage. No commits.

## Lane report — scan-cli row 30: GUI reconnect state machine — 2026-12-02

GUI-only, no commits (`ipc.rs` +572/−24; 6-line status row at `main.rs:1228`; pipewire and
playback.rs untouched). State machine `ipc.rs:1190` Connected → serve → Lost →
Retrying(n, delay) → reconnect on the same path; `ConnectionStatus`/`status_line`
(:624/:674) exposes phase/attempt/measured delay; `Backoff` (:694) DEFAULT 100..2000 ms,
sequence 100/200/400/800/1600/2000 pinned at :2110, reset on success; `sleep_sliced`
(:1248) keeps shutdown responsive; `serve_control` (:1265) is the old pump intact.
Autostart (:749/:767) `abras-pipewire --connect --ipc-socket <path>` detached, once per
outage, default off, `--autostart-daemon` or `ABRAS_GUI_AUTOSTART_DAEMON` exact 1/true.
Sabotage `ABRAS_SABOTAGE_GUI_RECONNECT=1` restores the one-shot return. Tests: backoff
pin :2110, status text :2135, autostart :2152, restart integration :2187 (accept, drop,
unlink, rebind, re-accept, round-trip commands+telemetry). Anomaly caught by the test: the
initial inode-inequality assertion was invalid (Linux recycled the inode on rebind), so
reconnection is proven behaviorally. Evidence `target/agent-logs/scan-cli/`: ipc 21
passed EXIT 0; sabotage EXIT 101 at ipc.rs:2243 (attempt 1, retry 10 ms); restored 1
passed; full GUI 170+30+1 passed EXIT 0; `clippy -p abras-gui --all-targets --no-deps -D
warnings` EXIT 0 (unscoped form blocked only by bem-fmm's hptf.rs:2849); rustfmt EXIT 0;
Windows cross-check EXIT 0.

## Blocked — spec-audit MCP wave 2 test build — 2026-12-02

`mcp_main.rs` + `scripts/master-setup.sh --only-profile` are written, but `cargo test -p
abras-cli --bin abras-mcp` is blocked in `abras-core` by bem-fmm's in-flight `bem.rs` (mtime
05:12): E0107 at :6503 (`BemPlanRefusal`/error alias generic arity) and E0308 at
:6497/:6501/:6528 (`expected usize, found &_`). `cargo check -p abras-cli --bin abras-mcp`
was green 20 minutes earlier. spec-audit is not touching `bem.rs`, continues writing wire
tests, will retry, and will report written-but-unverified rather than claim green if the
lane stays broken. Routed to bem-fmm.

## Lane report — closure-fix: Easy Mode plan executor slice — 2026-12-02

`easy_mode.rs` only (now 1456 lines), `lib.rs` untouched this slice, no commits. Step
model `PlanStep:641` Scan{capture_dir} → HrtfBake{source,dtf_mode,fec_prior} →
RoomSynthesis{room,size_class,chain} → Install{platform} → Ready, with `kind():666`,
`entry_point():677` (existing stages only: `abras-scan`; `abras --sofa-out` +
`sofa::synthesize_bem_hrirs`; `hrtf_dataset::from_sofa`/`build_from_measured`;
`room::fdn`/`room::FdtdSolver3d`/`room::synthesize_hybrid_room_reflections`;
`abras-pipewire --bundle` / `abras --profile-save`; `ready`), `parameters():701`,
`StepOutcome:738`, `StepError:754`, `Executor:779` (`run_step`), `PlanRunError:786`,
`plan_sabotage_enabled:818`, `resolve_capture:832`, `plan_steps:877`, `run_plan:916`
(progress callback immediately before each step; first failure aborts with index).
`RoomSynthesis` carries `room::estimate::RoomSizeClass` with `From` conversions. Guards
before step 0: silent scan override and questionnaire/settings scan-path disagreement →
`InconsistentPlan`; missing capture dir → `MissingScanDir` with the path; a Scan step
cannot exist without a path by construction. Tests at :1211 (order), :1259 (no scan),
:1278 (per-class bake params), :1318 (install/platform), :1344 (room vocabulary), :1357
(override refused), :1377 (path mismatch), :1393 (missing capture before steps), :1409
(failure stops at step), :1435 (progress sequence). Evidence
`target/agent-logs/closure-fix/`: `easy-mode-plan-green-final.log` 21 passed / 0 failed
EXIT 0; sabotage legs `ABRAS_SABOTAGE_EASY_MODE_SKIP_SCAN` / `_STEP_ORDER` /
`_SWALLOW_FAILURE` / `_PLAN` all EXIT 101 on the intended assertions (spot-checked:
SKIP_SCAN log 20 passed/1 failed); rustfmt EXIT 0. Exact clippy gate
(`cargo clippy -p abras-core --lib --tests -- -D warnings`) blocked solely by bem-fmm's
`hptf.rs:2854` `manual_is_multiple_of`; routed to the owner, closure-fix re-runs the gate
once it lands. Next slice assigned: real executor wiring for the plan steps.

## Lane report — room-bass: Easy Mode best-measurement selection — 2026-12-02

`room/estimate.rs` only, no commits. API: `MeasurementSource:274`, `ContentFit:285`
(+`NEUTRAL:293`, `for_content:301`), `MeasurementCandidate:312`, weights
`:327/:329/:331` (0.60 RT60 log-distance, 0.25 size class, 0.15 content),
`MAX_RT60_RATIO:335=2.0`, `pick_measurement:349`, `score_candidate:399`,
`validate_candidate:425`, `tie_break_prefers:451`, `builtin_measurement_candidates:469`
(13 entries: 10 dEchorate Table 5 rows with RT60 = mean of the 500 Hz/1 kHz medians,
ControlRoom + TheaterStage via `RoomGeometry::from_preset`, and the spec's no-scan default
`hutubs/pp52` paired with ControlRoom), `sabotage_rule:520`, module doc `:55`. Scoring:
all candidates validated/scored before selection (one NaN is loud regardless of order);
exact ties → ascending id; winner must be within 2× RT60 or Err. Content fits for the
presets are documented engineering priors, not measurements. Tests 11 total, 7 new at
:701/:733/:751/:786/:810/:844/:859 (exact match, near beats far, content orders equal
rooms, deterministic ties in either list order, empty/NaN/zero/negative/inf + bad-fit
errors, 2× threshold, seed integrity). Evidence: `selection-restored-green.log` 11 passed
EXIT 0; sabotage legs `ABRAS_SABOTAGE_MEASUREMENT_DISTANCE` (nearer must win, picked
`b-far`), `_CONTENT` (content must break the tie, picked `a-games-fit`), `_TIEBREAK`
(inverted id rule, picked `z-last`) all EXIT 101, then restored green; rustfmt EXIT 0;
clippy blocked only by the foreign `hptf.rs:2854` lint (with it force-warned: EXIT 0, zero
diagnostics here). Tree note: a workspace `cargo fmt` reformatted estimate.rs at 05:14:56
(formatting only); evidence re-run after. Next slice assigned: verify the dEchorate/HUTUBS
seed numbers against primary sources and fix estimate.rs if any row is wrong.

## Lane report — scan-realdata: FMM-BEM probe wall explained; pre-solve plan guard — 2026-12-02

- Anomaly resolved (32,768-face procedural head proxy, k=36.44, debug): the 1800 s wall is
  legitimate GMRES work, not dense/unbounded ACA — FMM p=1 at 5.05 s/application (fwd 2.37,
  adj 2.68) x 503 applications/ear ≈ 2,540 s/ear ≈ 85 min both ears; ACA is ~3x worse.
  The 14.3 GB RSS is the scan's 7 x 50 MP f64 frame buffers (11.19 GB + TSDF/working set),
  not BEM (BEM probe peak 5.1 GB ACA, ~0 FMM). No dense allocation (cap 4096 excludes n)
  and no unbounded ACA block (84,310 blocks, max rank 27 / mean 6.39, 5.30 GiB actual;
  70.02 s build). Selection: ACA refused pre-allocation by the rank-cap projection
  16.56 GiB > 16 GiB default; FMM p=1 selected but `meets_target=false` (8.34 dB,
  ka_leaf 0.318 > 0.30). Bounded ACA (12 iters) 259.65 s with true residual 9.25e-2 —
  nowhere near 1e-12, so production really needs the 500+3 applications/ear. The ACA
  estimator over-charges 3.1x (16.56 GiB projected vs 5.30 GiB built).
- Fix, `bem.rs` only: `BemSolvePlan:6140`, `BemSolveBudget:6164`, `BemPlanRefusal:6184`
  (+Display/Error), `FmmBemSolver::plan_reciprocal_hrtfs:6498`, FMM work estimator:6551.
  Refuses before any kernel entry: (a) `meets_target=false` when the budget requires a
  certified operator, (b) `total_macs = ears*(max_iters+3)*matvec_macs > max_total_macs`.
  Existing infallible entry points unchanged (default budget permissive). Tests :9189
  (uncertified refusal), :9239 (budget refusal; ACA model 5,613,192 plan vs 3,656,768
  built), :9317 (capture-scale pin: n=32,768, FMM 8.34 dB, 55.74G MACs). Evidence
  `target/agent-logs/bem-plan-tests.log` (3 new + 2 neighbor tests ok; the capture-scale
  test alone ran 163.85 s), sabotage `SKIP_CERT` :9205 and `SKIP_BUDGET` :9292 both EXIT
  101, `bem-plan-clippy.log` EXIT 0, fmt EXIT 0 (only pre-existing relay-protocol diffs).
  Temporary probe tests removed. No commits.
- Tree state: `cargo check -p abras-core --lib` EXIT 0 (lead-verified) — spec-audit's
  earlier bem.rs E0107/E0308 were this lane's mid-write, now resolved; spec-audit told to
  retry. bem-fmm told bem.rs is not its file.
- Decisions: keep the conservative 16 GiB ACA pre-allocation bound (an allocation guard
  must stay an upper bound; the 3.1x over-charge is recorded as measured and the
  sampled-rank estimator is deferred to the bughunt loop — raising the cap would admit a
  mesh that still fails the MAC budget, buying nothing). Authorized `scan_main.rs` wiring:
  export the OBJ before the guard/probe so a refusal still yields the mesh, print the
  refusal and exit non-zero; plan with `{max_total_macs: 10e9,
  require_certified_operator: true}`.

## Lane report — gate-sweep: HeSuVi 14-ch WAV + Equalizer APO exporter — 2026-12-02

New files: `hesuvi.rs` (HeSuVi's exact 14-slot order decoded from its shipped
hesuvi.txt/mix.txt; `HeSuViHrirSet::{from_pairs, from_sofa, export, write_wav}`; render
via `MeasuredHead::load(48k)` + `nearest_hrirs` at plus-slot azimuths 30/-30/0/100/-100/
142.5/-142.5; global -2 dBFS; 24,000 samples, 0 pre-roll), `apo.rs`
(`ApoConfig::hesuvi(wav, device_rate)` refuses any rate != 48 kHz; Device/Copy/Channel/
Convolution/LFE low-pass/per-ear sums/Preamp, with HeSuVi's own 7.1
`If: outputChannelCount == 8` guard; latency documented 12,000 samples / 250 ms),
`wav.rs::write_f32_fact` (classic 16-byte fmt tag 3 + mandatory fact, deliberately
bypassing the extensible writer; kode54 rejects extensible), `lib.rs` registration, CLI
`--hesuvi-out DIR` + `--hesuvi-rate HZ` (mode verb, no input; requires `--sofa`, rejects
`--head-mesh`; validation before any FS write so a 44.1 kHz request leaves nothing).
Constants documented as operator convention, not fetched (HeSuVi's own atmos.wav is 5,147
samples); PCM16 explicitly not written/claimed. Evidence `target/agent-logs/windows-spec/`:
hesuvi 6 passed, apo 3 passed, CLI 2 passed; sabotage matrix 7/7 EXIT 101 (slot
permutation, skipped gain, one-sample pre-roll, extensible tag, APO slot permutation,
allowed rate mismatch, missing fixture with the loud `set ABRAS_HESUVI_SOFA` message);
E2E HUTUBS pp1: WAV 1,344,056 B = 56 + 24,000*14*4, ffprobe pcm_f32le / 14 ch / 48000 /
0.500 s, fmt tag 3, fact frames 24,000, peak 0.794328213 = -2.000000 dBFS, sha256
0809f597...e63b, config.txt sha256 9203fe23...bd6; `--hesuvi-rate 44100` and missing
`--sofa` exit 2 naming the problem. fmt/clippy clean (only the then-foreign hptf lint).
Lead applied the spec correction at `:2549` (float-only, PCM16 not claimed).

## Lane report — bem-fmm: HyprEQ/FEC/DTF core tasks 1-4 — 2026-12-02

Only `hptf.rs`/`sofa.rs` edited; no commits. hptf.rs: `interpolate_log_freq` PCHIP
(Fritsch-Carlson in log10 f; linear fallback under `ABRAS_SABOTAGE_PCHIP_LINEAR`) :1215;
`fec` module :1742 (CLOSED_BACK_PEAK_DB=1.50 @ 7000 Hz over 2-16 kHz; IEM 7200-9200 Hz,
default 8200 Hz/-6 dB/Q6; `FecPrior` :1814, `response_db` :1829 C1 raised cosine / RBJ
peaking notch, `uncertainty_sigma_db` :1850 = 1.5/2.5/0 dB); `ensemble` :1935 (CSV
parser :2001 with quoted headers/;/#/dedup; analyze :2094 with PCHIP resample, dB
mean/median, power RMS, sigma_r = 1.4826 MAD); `global_fit` :2199 (uniform_log_grid
:2207, total_sigma_db :2302, pentadiagonal LDL^T + over-relaxed ADMM alpha=1.6
solve_global_qp :2410, smooth_octave :2689, min-phase FIR :2852). sofa.rs:
KB5000_BRIDGE_CLAMP_DB=3.5 :3759, DiffuseFieldUmin :3763, cos(el)-weighted
`diffuse_field_umin_db` :3787, `normalize_sofa_to_kb5000_bridge` :3870 implementing
H/DF_u * Reg(+/-3.5 dB)(DF_u/DF_KB5000min); the KB5000 curve is caller-supplied with
strict validation because the repo ships no DF_KB5000 curve. Real regression caught and
fixed: the first PCHIP validation rejected the 0 Hz DC bin that measurement grids contain
(it broke four existing hptf tests); the function now drops only the DC node. Tests hptf
:3935-:4241, sofa :5096-:5173. Sabotage 7 legs EXIT 101 on the intended assertions
(pchip-2 linear vs PCHIP, qp weights, 3 dB knee, min-phase energy split, DTF no-cos /
no-clamp / skip-division). Restore-green 9 groups EXIT 0; hptf module 45 passed; sofa
module 31 passed; exact clippy gate EXIT 0; full core lib **1045 passed, 0 failed, 18
ignored** EXIT 0 in 505.83 s (`core-lib-full-after-hptf-sofa.log`; the final box-bounds
test was appended after that run and verified separately). Next: task 7 (Regime-2
startup bake) assigned.

## Lane report — closure-fix: PlanStep executor inventory; exact clippy green — 2026-12-02

No core executor is drivable from the data a PlanStep carries; stopped per the clause;
`easy_mode.rs` unchanged this slice; no commits. Inventory: Scan capture-dir orchestration
is the binary (`scan_main.rs:988`; core stage utilities take images/surfels/meshes) —
binary-only; HrtfBake has core pieces (`sofa::synthesize_bem_hrirs:3463`,
`MeasuredSubject::from_sofa` hrtf_dataset.rs:1166 + `build_from_measured:806`) but no
mesh/SOFA path/destination in the step and no core pp52 loader — core pieces, CLI-only
wiring; RoomSynthesis has building blocks (`RoomGeometry::from_preset:766`, `Gfdn` :119 /
`ir:526`, `FdtdSolver3d:2018`, `synthesize_hybrid_room_reflections:4711`) but no
step-level callable API, no RoomClass->preset mapping, no IR sink; Install has no core
writer (profile_bundle load only; CLI `profile::save` main.rs:1878) — binary-only; Ready
is a marker. Structural gap: `PlanStep` carries parameters only and `StepOutcome` is
`detail: String` (easy_mode.rs:738-740), so mesh -> SOFA -> room IR -> bundle artifacts
have no channel; the CLI owns those conventions. Recommendation: implement the `Executor`
trait (easy_mode.rs:779) CLI/GUI-side; a core executor needs artifact/output handles
first. The exact clippy gate is now green after bem-fmm's hptf fix: `cargo clippy -p
abras-core --lib --tests -- -D warnings` EXIT 0, zero diagnostics
(`clippy-final-inventory.log`).

## Lane report — room-bass: measurement seed verified vs primary sources — 2026-12-02

Doc-only changes in `room/estimate.rs`; no seed values changed; no commits. dEchorate
Table 5 (DOI 10.1186/s13636-021-00229-0; full-size table fetched from the Springer
article page): 10/10 rows match `datasets.rs:63` and the seed's rt60/class exactly —
40/40 RT medians and 40/40 (n) curve counts matched by machine compare; the seed's rt60
is the documented mean of the 500 Hz/1 kHz medians (the paper publishes per-band medians
only; no broadband value); all rows share the paper's one 6 x 6 x 2.4 m room, so class
varies with panel configuration, exactly as the RT60-derived estimator class does.
HUTUBS pp52: `pp52_HRIRs_{measured,simulated}.sofa` exist on the official mirror
(Documentation.pdf DOI 10.14279/depositonce-8487, 96 subjects); the vendored
anthropometry fixture contains subject 52 (row 53); no local pp52 SOFA (the cache holds
pp1 only). Correction: the pp52+ControlRoom pairing is this catalog's room reference,
not a documented default — `estimate.rs:469-475` and `:74` now say so explicitly;
behavior unchanged (rt60 0.250 s). Presets are read at runtime (`room.rs:810`
ControlRoom 0.25 s, `:849` TheaterStage 0.42 s) so they cannot drift. Evidence:
`cargo test -p abras-core --lib room::estimate -- --nocapture` 11 passed EXIT 0, prints
all 13 seed lines (`seed-verify.log`); rustfmt EXIT 0; exact clippy EXIT 0
(`seed-clippy.log`). Next: read-only Easy Mode spec audit assigned.

## Lane report — spec-audit: MCP wave 2 complete — 2026-12-02

Six new tools wired in `crates/abras-cli/src/mcp_main.rs`: dispatch `call_tool:209`,
writes gate `require_writes:258`, capture resolver `resolve_capture:297`,
`setup_plan:351`, `setup_run:379`, `verify_status:438`, `daemon_control:488`
(start/stop), `profile_create:539`, `ToolError:681`, `run_systemctl:745`,
`tool_definitions:797`, `tool_result:920`, `main:1039`; `scripts/master-setup.sh` gained
`--only-profile` (step 7 alone; requires `$prefix/abras`, plus `abras-scan` when a capture
is given; never builds/verifies/installs) and `first_run_profile()`. Wire contract in
`crates/abras-cli/tests/mcp_protocol.rs` (18 tests): seven names in order, every schema
`type:object` + `additionalProperties:false`, setup_run cuda enum auto|on|off, per-tool
readOnlyHint (true for setup_status/setup_plan/verify_status, false for the four mutating
tools), version fallback, pre-initialize rejection, unknown tool -32602, per-tool
happy/error paths, cross-tool writes gate and capture allowlist. Stable refusal codes:
`writes_disabled`, `script_missing`, `invalid_argument`, `path_not_allowed`,
`capture_not_found`, `verify_missing`, `unit_absent`, `systemctl_missing`/`spawn_failed`,
`command_failed` (with `detail.exit/stdout_tail/stderr_tail`); `isError:true` +
`structuredContent` mirrors the text JSON. Evidence `target/agent-logs/master-setup/`:
16 unit + 7 master_setup + 18 protocol passed, EXIT 0 (`wave2-final-green.log`); clippy
`-p abras-cli --all-targets -D warnings` EXIT 0; rustfmt and `bash -n` EXIT 0; 7/7
sabotage legs EXIT 101 then restored (`ABRAS_SABOTAGE_MCP_{PLAN_NO_SCRIPT_CHECK,
SETUP_RUN_IGNORE_EXIT, VERIFY_IGNORE_STATUS, DAEMON_START_IGNORE_UNIT,
DAEMON_STOP_IGNORE_UNIT, PROFILE_SKIP_CAPTURE_CHECK, WRITES_GATE}`). Known behavior:
`setup_run` is synchronous, so a real full build blocks the tool call for minutes —
progress notifications are the next-wave item. The earlier bem.rs block was the
scan-realdata mid-write; `cargo test -p abras-cli --bin abras-mcp` retried EXIT 0 with zero
warnings. Next: external MCP-spec conformance audit assigned.

## Confirmation — bem-fmm: all lead items green on the current tree — 2026-12-02

`cargo check -p abras-core --lib` EXIT 0 and `cargo check -p abras-cli --tests` EXIT 0
(final-core-check.log, abras-cli-tests-check.log); exact clippy gate EXIT 0 after a forced
re-check (final-clippy-forced.log) with the lint fixed at `hptf.rs:2869`
(`if n_fft < 4 || !n_fft.is_multiple_of(2)`); the four `InvalidFrequency(0.0)` tests are
green (35/35, lead-parity-four-green.log) because `interpolate_log_freq` drops only the
`f == 0.0` DC node (negative/non-finite still error); hptf module 45/45, sofa 31/31,
full core lib 1045 passed / 0 failed / 18 ignored; PCHIP sabotage still red EXIT 101.
bem.rs untouched by this lane — `BemPlanRefusal`/`BemSolvePlan` is scan-realdata's
uncommitted plan-guard work (constructor now `Result<BemSolvePlan, BemPlanRefusal>` at
bem.rs:6505).

## Operator directive — hold build/install until the CPU DSP + GUI/CLI pipeline lands — 2026-12-02

"wait for full dsp & gui\cli pipeline to finish before building so i get the final word
in dsp before review 2", then clarified: "cpu only* and idk about scan or pipewire\mcp for
now". No rebuild or install of the product binaries until the **CPU DSP** and GUI/CLI
lanes land. Explicitly **not blocking**: the scan lane (scan-realdata), pipewire/relay
(pipewire-hooks), MCP (spec-audit), and the CUDA parity run (gate-sweep, verification
only). Blocking set: scan-cli's GUI Body & physics evidence and bem-fmm's CPU DSP slice
(Regime-2 bake). Then build/install once, CPU-only, present the measured CPU DSP state,
let the operator listen and give the final DSP word, and only after that start review 2
(the bughunt loop). The earlier plan to rebuild `abras-gui` alone is cancelled. Tree stays
uncommitted.

## Audit report — spec-audit: MCP/JSON-RPC conformance — 2026-12-02

Sources fetched in full: MCP 2025-11-25 lifecycle/tools/transports/basic/schema (Tool /
ToolAnnotations / CallToolResult, ping/progress/cancellation), MCP 2025-03-26 basic
(batch MUST), 2025-06-18 changelog + tools, jsonrpc.org/specification.

- **MEDIUM (1)**: `mcp_main.rs:24` advertises "2025-03-26" but `:125-127` answers any JSON
  array with one `-32600`, id null. 2025-03-26 requires servers to *receive* batches
  ("MCP implementations MAY support sending JSON-RPC batches, but MUST support receiving
  JSON-RPC batches"); 2025-06-18 removed batching, so the latest path is conformant. No
  batch leg exists in `mcp_protocol.rs` or the unit tests. Fix: drop 2024-11-05/2025-03-26
  from the advertised list, or answer arrays with arrays.
- **LOW (2)**: annotations partly inaccurate (advisory only): `setup_run:839-842`
  `destructiveHint:false, idempotentHint:true`, `profile_create:896-899` same,
  `daemon_stop:875-878` `destructiveHint:false` — setup_run/profile_create overwrite
  installed binaries/profiles with `*.pre-<stamp>.bak` backups and each rerun adds new
  backups, so they are not purely additive and not strictly no-effect; schema defaults are
  destructiveHint true / idempotentHint false. Only readOnlyHint is asserted (wire
  :320-326, unit :1273-1276); the other hints are unasserted.
- **LOW (3)**: an id-less invalid request object (`method` missing/non-string) gets no
  response (`:134-139`), though JSON-RPC 2.0 §5's example returns -32600 with id null.
  The text is ambiguous (notification vs invalid request); lowest-risk reading is to
  reply. Untested. Parse error -32700 and method-not-found -32601 are correct
  (`:119`, `:169-173`) but only unit-tested.
- **INFO (4)**: the server echoes old revisions (`:786-795`) but always includes `title`
  and `structuredContent`, both introduced 2025-06-18; same root as (1).
- Conformant with coverage: lifecycle version negotiation/echo and capabilities
  (`:185-200`, wire :276-282, :349-360), pre-initialize rejection, tools/list shape and
  every inputSchema `type:object/additionalProperties:false`, tools/call content +
  structuredContent + isError placement (tool errors never protocol errors), unknown tool
  -32602, stdio newline framing/EOF (18 wire tests), ping. Invented but permitted: -32600
  as the pre-init code and `writes_disabled` business error. Known gap: `setup_run` is
  synchronous with no progress notifications when `_meta.progressToken` is sent —
  conformance-permitted (receiver MAY omit progress) but timeout-prone; progress plumbing
  or an async task path is the next wave. Fixes 1-3 assigned to spec-audit (MCP explicitly
  non-blocking for the build per the operator directive above).

## Audit report — room-bass: easy_mode.rs vs Easy Mode Master spec — 2026-12-02

Read-only; `easy_mode.rs` untouched; baseline `cargo test -p abras-core --lib easy_mode`
21 passed EXIT 0; all 7 sabotage legs EXIT 101 with the intended failing tests
(`target/agent-logs/room-bass/sabotage-easy-mode-*.log`).

- PASS — questionnaire: all five questions (`HeadphoneClass:41`, `Content:60`,
  `ScanAvailability:80`, `RoomClass:88`, `Platform:132`; fields :379-390, platform
  carried into Install :900-902). Mapping matches the spec: `fec_prior_for:488-498`
  (constants :250-292: open unity, closed +1.50 dB @ 7 kHz, IEM -6 dB Q6 @ 8.2 kHz),
  `dtf_mode_for:501-510`, `renderer_chain_for:513-524` (games GFDN; music small/medium
  FDTD; music large/movies hybrid), `hrtf_source_for:528-541`; tests :954-:1086.
- PASS — transparency: `Chosen<T>:294-332` keeps `auto_why`, `why()` prefers override,
  tests :968-:985 and :1142-:1184; PASS — scan failure honesty (MissingScanDir :410
  with path, ScanPathNotDir :412, InconsistentPlan guards :846-:872, revalidated before
  step 0 :881; tests :1101-:1393).
- HIGH H1: best-measurement selection is entirely unwired — `estimate_room` and
  `pick_measurement` have zero consumers; `hrtf_source_for` returns `DefaultPp52`
  unconditionally (:539); `HutubsPick` is unreachable from `plan()` (:196-199), only
  tests reach it via `with_hrtf_source`; `plan()` has no measured-IR input; test :1086
  pins the non-selection behavior. Suggested API: optional IR + sample rate in the
  questionnaire; `estimate_room -> pick_measurement`; map `hutubs/pp52`->DefaultPp52,
  other `hutubs/ppN`->HutubsPick, preset ids->room preset; feed `estimate.size_class`
  into `RoomSynthesis`; keep DefaultPp52 when no IR is supplied.
- HIGH H2: no production `Executor` (only `FakeExecutor:1194`); Ready is unreachable
  outside tests. CLI/GUI scope — deferred per the roadmap.
- HIGH H3: `StepOutcome { detail: String }` (:737-750) has no artifact channel;
  `HrtfBake` carries the same capture dir while its entry point expects a baked SOFA
  (:681-684); `Install` carries no profile path. Suggested typed artifacts in
  `StepOutcome` plus an executor-owned work-dir convention.
- MEDIUM M1: no room-preset selection — `RoomSynthesis` carries only RoomClass +
  size_class + chain (:653-657), nothing maps to `RoomPreset` (room.rs:31); add
  `room_preset_for(content, room)` and carry it.
- MEDIUM M2: Ready is pushed unconditionally (:903) and run like a step; no verify step,
  so "working profile (render + verify pass)" is executor-asserted; add Verify before
  Ready.
- MEDIUM M3: the no-scan default is never checked for availability — DefaultPp52 emitted
  with no path check (cache holds pp1 only, hrtf_dataset.rs:2304-2310); add
  `MissingHrtfFixture { path }` preflight mirroring `MissingScanDir`.
- MEDIUM M4: "choices are logged" unimplemented (only `parameters()` and the progress
  callback); add `EasySettings::provenance()` or executor logging.
- LOW: `Questionnaire::validate:446` only checks the scan dir; `run_plan` has no cancel
  path; `PlanStep` embeds `room::estimate::RoomSizeClass` (commit ordering note).

Fixes queued to closure-fix in severity order (H1, M3, M4, M1, M2, H3); H2 remains
CLI/GUI scope. Independent CPU-DSP acceptance evidence collection assigned to room-bass.

## Lane report — scan-cli: Body & physics panel shared into 3D Spatial — 2026-12-02

Priority-one operator fix; GUI only (`crates/abras-gui/src/{main.rs,settings.rs}`); no
core edits, no commits. One renderer `body_physics_controls(ui, &mut PlusCfg, running)`
at main.rs:7545, called by `App::plus_body_physics_controls` :2372, which is rendered by
the Plus page (:2057) and by **ABRAS 3D → Spatial** (:3538). The old duplicate speaker-distance
row on the 3D page is gone (distance lives in the shared panel, helper :7731); the stale
"body controls do nothing in 3D" doc/intro is rewritten; tooltips now state per-control
applicability. `settings.rs` ThreeD description (:157) and `shows_universal_panel` doc
(:182) corrected; `physics_anatomy_and_external_assets_forward_to_render_cfg:3914` now
pins distance_m, ear_canal_mm, use_slepian_tail, use_fdn_velvet, use_warped_decorr on top
of physics_engine/head_radius/torso/pinna_shelf/exact_ntt — all reach `RenderCfg.plus`
under engine=ThreeD.

Truth table delivered (plus.rs lines, current tree): measured SOFA/BEM replaces the direct
HRTF layer (:1738-1755); the measured/BEM branch still applies pinna shelf + LR4 bass-mono
+ rear AP (:1757-1835); `physics_engine` selects the rear all-pass (:1664-1682, Hankel
forces Bark-warped) and builds the MagLS decoder (:1696-1710) whose measured/BEM variant
wins in `room_binaural_decoder` (:2506-2529), while a synthesized head selects the whole
direct model; `distance_m` feeds the room speaker ring (:814-826), room air absorption
(room.rs:3589/:3957/:5313) and the BEM direct solve (:1727) but not measured SOFA direct
HRTFs (:1745-1752), and dry-path ISO 9613-1 is synth-only (:2719); `ear_canal_mm` applies
to the final bank, all non-LFE slots, measured and synth (:2174-2191); head radius / torso
spacing are synth-only (Woodworth :2778, Snowman :1686) and inert with measured/BEM via
the decoder preference (:2518-2528); pinna shelf applies in both branches (:1757-1773,
:1821-1830, :2671-2754); Slepian tail both (:2193-2215); FDN+Velvet dry externalization
(:2032) and room late field (room.rs:5427); Goldilocks NTT final FIR/UPOLA (:4865,
:5330-5395).

Evidence: screenshot `target/agent-logs/scan-cli/3d-spatial-live.png` (1310x978 active
window, ABRAS 3D → Spatial, panel open showing wave solver, speaker distance 2.00 m, ear
canal 25.0 mm; lead viewed it); `cargo test -p abras-gui` bin 172 passed/0 failed/1
ignored, playback+ipc 30 passed, profile_fixture 1 passed, EXIT 0
(`body-physics-3d-final-tests.log`); clippy `--all-targets --no-deps -D warnings` EXIT 0;
check EXIT 0; rustfmt EXIT 0. New tests :8739 (source-pinned: 3D call, settings.plus
binding, every field/label, no duplicate distance row; source-pinned because App needs
worker threads/IPC/eframe) and :8803 (real egui `__run_test_ctx` headless render; disabled
panel changes nothing). Sabotage: removing the 3D panel call -> EXIT 101 at the :8739
assertion (`sabotage-3d-panel-red.log`); dropping `ear_canal_mm` in `render_cfg` -> EXIT
101 at the :3914 assertion (`sabotage-render-cfg-red.log`); both restored green.
Anomaly flagged: `playback::tests::playback_limiter_telemetry_is_published_only_while_a_
display_watches` failed 1 of 30 in a full run and passed 2/3 isolated reruns; playback.rs
untouched by this lane (mtime 2026-12-01 17:27) — flake investigation assigned to scan-cli.

## Fix outcome — spec-audit: MCP conformance findings 1-3 — 2026-12-02

Landed in `mcp_main.rs` + `tests/mcp_protocol.rs`; no commits; suite now 19 unit + 20 wire
+ 7 master_setup. (1) Batch-era revisions dropped: `IMPLEMENTED_PROTOCOLS =
["2025-06-18","2025-11-25"] :26`, `advertised_protocols():795` feeds
`negotiate_protocol():802`, so 2024-11-05/2025-03-26 requests negotiate 2025-11-25; an
array still gets one `-32600` id null, correct under both advertised revisions (batching
removed in 2025-06-18). Tests: unit `only_implemented_protocol_revisions_are_advertised`
:1251 (list + four negotiation outcomes), unit `a_batch_is_one_invalid_request_not_a_
partial_answer` :1262, wire `batch_era_versions_negotiate_down_to_the_latest` :368.
(2) Annotations corrected and pinned as a table (unit :1329, wire :320): setup_run
destructive true / idempotent false :871, profile_create same :917, daemon_stop
destructive true :899 (description notes the audio path is interrupted), daemon_start
:889, read-only tools :844/:852/:880. (3) An id-less invalid request object is now
answered `-32600` with id null (:136-143) per JSON-RPC 2.0 sec. 5's example, while valid
notifications stay silent; wire `invalid_requests_batches_and_ping_are_handled_on_the_
wire:380` (id-less invalid, ping `{}`, missing name -32602, non-object args -32602, batch
single -32600), unit :1274. (4) INFO resolved by dropping the old revisions. Sabotage:
`ABRAS_SABOTAGE_MCP_ADVERTISE_BATCH_ERA=1` red left "2024-11-05" vs right "2025-11-25";
`..._STALE_HINTS=1` red left false vs true; `..._SILENT_INVALID_REQUEST=1` red "invalid
request must be answered"; all restored green. Gates: 19/7/20 passed EXIT 0
(`wave3-conformance-green.log`), rustfmt EXIT 0, scoped `--no-deps` clippy EXIT 0. The
workspace clippy failure is another lane's `sofa.rs:4303` `needless_range_loop`
(`correction_spectra[r][k]` at :4313, bem-fmm's in-flight task-7 code) — routed. Next:
`setup_run` progress notifications (the known gap in the conformance audit).

## Acceptance evidence — room-bass: measured CPU-DSP set — 2026-12-02

Every item below was run in this tree and is EXIT 0 unless marked red. These are the
numbers the operator's final DSP word will rest on.

- **Latency.** `plus::tests::engine_latency_matches_the_measured_onset_for_both_engines`
  (2 passed, 49.18 s): the reported latency equals the pre-delay, 48 samples @48 kHz =
  1.0 ms, and matches the measured onset of both engines. NUPOLA compute: 37 hops of 128
  samples in 40.98 ms = 1107.6 µs/hop, 2.4x real time against the 2666.7 µs hop budget;
  `nupola_engine_latency_stays_under_fifteen_milliseconds` passed.
- **Measured branch retains the fixed layers.**
  `measured_direct_honors_bass_mono_pinna_shelf_and_warped_decorr` and
  `bem_direct_honors_bass_mono_pinna_shelf_and_warped_decorr` both passed — the measured
  SOFA/BEM direct layer does not bypass LR4 bass mono, the pinna shelf, or warped
  decorrelation.
- **Facade contract.** `facade_latency_is_pre_delay_plus_one_hop` and
  `hptf_correction_adds_no_latency` passed (0.81 s); under `LATENCY_ONE_HOP` the six
  `late_hoa_bus_renderer_*` tests still pass — the sabotage perturbs only the reported
  contract, not the render path.
- **Externalization (academic nuke).**
  `academic_nuke_hankel_room_slepian_externalization_integration` passed: FL Pure=0.621,
  ControlRoom=0.511, ControlRoom-anechoic=0.543, template-identity=1.000.
- **Bit parity.** `nupola_float_matches_direct_convolution` passed.
- **Sabotage legs, all red then restored.** `ENGINE_LATENCY_BLOCK` red 2/2 (176 vs 48
  samples; "reported latency must be the pre-delay", "engine latency must not add the
  Gardner base block"); academic room-skip red ("Baumgartner-Majdak has no reverberation
  term: ControlRoom (0.543) must not exceed the same head anechoic (0.543)").

## Finding — room-bass acceptance audit: facade sabotage leg is inert (F1) — 2026-12-02

Room-bass's deeper pass over its own evidence found that `ABRAS_SABOTAGE_LATENCY_ONE_HOP`
cannot red `tests/facade_latency_contract.rs`: `late_bus_latency_sabotage()`
(plus.rs:8233-8249) reads the env only under `#[cfg(test)]`, while the integration test
links the library built **without** `cfg(test)`, so the hook is always false there.
Verified: the contract is 2/2 green with the flag, and the six `--lib
late_hoa_bus_renderer_*` tests are green with the flag too (they measure the stream, not
the report). The contract's numbers are exact (engine=48, facade total=304, impulse
onset=304, HpTF still 304), but its documented sabotage leg is undemonstrable as written.
F2 (low): the two honors tests assert bounds but print no magnitudes, so sign-off evidence
is pass/fail rather than numeric.

The repo already has the intended pattern: `room.rs:5779-5791`
(`fdtd_zero_prev_sabotage`) is compiled into library builds on purpose, with a doc
comment explaining exactly this integration-test gap and the "only `1`/`true`, read once
per process" rule. F1 fix: copy that pattern in `plus.rs`; room-bass assigned, including a
systemic audit of which other `tests/*.rs` sabotage legs reference cfg(test)-only hooks.
Roadmap note: every cfg(test) hook is invisible to integration targets — any contract
whose red leg lives in `tests/*.rs` must use the library-build hook pattern.

## Note — scan-cli flake repro invalidated by a peer mid-edit — 2026-12-02

`flake-repro-20x.log`: runs 1-14 service the playback test green; runs 15-20 never
compile — `sofa.rs:4328-4331` E0308 (`correction_db`/`preamp_db`/`fit_iterations`/
`correction_ir` pushed as `Vec<Vec<f64>>` against a `Vec<f64>` result) from bem-fmm's
in-flight task-7 edit. Those six failures say nothing about playback; the flake hunt
resumes once the tree compiles again. Lesson for the ledger: a lane reporting
"test failed" must include the compile status, because a mid-write peer makes every
suite red for reasons unrelated to the test.

## Gate — heavy CUDA parity green (gate-sweep) — 2026-12-02

`target/agent-logs/windows-spec/freeze/01-core-cuda-parity.log`: release build with
`--features cuda`, `ABRAS_REQUIRE_CUDA_TESTS=1`, ended `EXIT 0` at 05:47. All 15 test
binaries ok: core lib 1094 passed / 0 failed / 20 ignored (ignored are fixture- or
hardware-gated, and require=1 turns a cannot-run CUDA parity into a hard failure, so the
green is meaningful); contract binaries green (5, 5/1 ignored, 2, 4, 8, 3, 10/6 ignored,
25, 2, 3); doc-tests 0. This is the CUDA-side parity gate satisfied on the current tree.
The tree has since stopped compiling on bem-fmm's in-flight sofa.rs task-7 edit, so the
fmt/clippy pass waits for that lane to reach a compiling checkpoint.

## Scan_main plan-guard wiring (scan-realdata) — 2026-12-02

Wired in `crates/abras-cli/src/scan_main.rs`: `ProbeRefused` maps to exit 3 (:1032);
`SCAN_PROBE_MAX_TOTAL_MACS = 10_000_000_000` and `plan_scan_probe` (:1443-1466) apply the
cost guard before any solve; the mesh export now runs before the plan call
(:1517-1547), so the OBJ + `.scan.json` sidecar are on disk even when the plan refuses;
refusal prints `FMM-BEM 2 kHz : REFUSED before solving - {refusal}` and returns
`ProbeRefused`. Evidence: unit test `refused_probe_still_exports_the_mesh_before_exiting`
(0.25 s) plans an 8192-element sphere at 75,060,291,696 MACs > the 10 G budget, asserts
the OBJ has vertices/faces and the sidecar exists, and pins the refuse ordering; the
`main()` exit-3 mapping is the same path. `cargo clippy -p abras-cli --all-targets --
-D warnings` EXIT 0 (`target/agent-logs/scan-cli-clippy.log`), full abras-scan suite
38/38 EXIT 0 before the new test, and `cargo check -p abras-core --lib` EXIT 0 at 06:15 —
the sofa.rs compile break has cleared. Real-capture refusal run: first attempt exported
before the guard as intended but died ENOENT because the output directory did not exist;
directory created and the same 7-frame 50 MP right capture relaunched
(`right-probe-guard-run2.log`), in Stage 1-2 at report time. There is no smaller real
capture on this machine, and refusal needs an over-budget n≈35k plan, so the unit test
is the fast ordering evidence and the real run is the end-to-end confirmation.

**Run3 completed — end-to-end refusal evidence, EXIT=3.** The 7-frame 50 MP right capture
(`real/right-probe-guard-run3.log`) ran all four stages: Stage 1 anchor ID-1 payment card
(scale 0.0323 mm/px, residual 1.255088 mm), Stage 2 BA RMS 209.883 -> 0.0225 px (VCM
±11.03 %, scale err 0.009 mm, 6 accepted LM steps), Stages 3-4 mesh 17,494 verts /
35,000 tris, watertight (boundary=0, w=1.0000), max_edge 10.66 mm. It then wrote the
sidecar and the OBJ (`right-out/scan-right.obj`, 1,259,399 B) and refused the probe:
`FMM-BEM 2 kHz : REFUSED before solving - operator fmm-p1-dipole is not certified:
estimated HRTF error 8.34 dB exceeds the 1.50 dB target (no certified operator for
n=35000, k*a_leaf=0.566: ACA refused before allocation: projected 18.91 GiB
(20308327136 bytes; 87424 blocks at rank<=64 plus 7861912 exact near entries, 16 B/complex)
exceeds the 16.00 GiB budget; dense cap 4096 and measured FMM bound 0.30 dB excluded; p=1
FMM selected as the only affordable best-effort operator (error 8.34 dB))`, and exited 3
with the message that the scanned mesh was still exported. This closes the plan-guard
wiring with real-capture evidence, not just the unit test. No commits.

## Audit — closure-fix: HeSuVi/APO exporters vs the real references — 2026-12-02

Deep fetch + installer extraction (HeSuVi 2.0.0.1 `hesuvi.txt`, `unit1_tok.pas`,
`unit1.lfm`, measured `hrir/atmos.wav`; kode54 gist; websuvi README; Equalizer APO
Configuration/Channel/Stage references). Verified exact: the 14-slot order matches
kode54 + websuvi + HeSuVi's own Copy order slot-for-slot; the WAV container is tag 3 /
14 ch / 48 kHz / fmt 16 / fact = frame count / interleaved, every byte offset pinned;
the 24,000-sample/−2 dBFS labels are correctly the operator's convention; APO semantics
used are real (Device all, 7.1 order, Copy replace-by-sum, Convolution round-robin,
Filter ON LP Fc, Preamp −6 dB = HeSuVi default, relative path resolution); ear sums
match HeSuVi SAVEVol defaults; rate mismatch and missing SOFA refuse before any
filesystem work. Measured HeSuVi file: fmt@12, fact@36=5147, PEAK@48 (120 B), data@176.

Findings: **[HIGH]** the generated config omits HeSuVi's conn stage. After the 14-slot
fan-out it overwrites only L, R and LFE (`apo.rs:162-170`), so on the 8-channel endpoint
C, RL, RR, SL, SR keep the dry input while only L/R carry the binaural sum. HeSuVi's
SAVEConn always overwrites or zeroes every device channel, so no dry channel survives;
the golden test `config_lines_are_exact` pins the omission, so no test could catch it.
**[MEDIUM]** LFE routing diverges: `0.5*LFE` is added to L/R after convolution, bypassing
the HRTF, while HeSuVi low-passes and folds LFE into the center pair at 2.00 before the
fan-out; the 0.5 has no provenance. **[MEDIUM]** "12000 samples = 250 ms" is printed and
emitted as fact although only a linear-phase IR of that length has that latency — the
export is zero-padded measured HRIRs, whose added latency is the onset. **[LOW]** no
`Stage: post-mix` (capture-stage guard absent), overclaim that HeSuVi's template guards
"the same way" (HeSuVi has 2/6/4-channel ElseIf branches), non-atomic second write,
`wav.rs` doc misstates HeSuVi's chunk order, LFE-only low-pass inherits APO's
bass-redirection caveat. **[INFO]** the fixed config assumes HeSuVi defaults (positions,
mix 1.00/1.00/1.00, LFE 2.00, master 1.00, front-only conn) — the comment should say so.

Fixes assigned to closure-fix (owner of `apo.rs`/`hesuvi.rs`/`wav.rs` and the CLI print):
recompose the chain to HeSuVi's default settings — pre-fan-out LFE LP then
`C=C+2.00*LFE`, ear sums into LVI/RVI, then a conn stage that assigns all eight device
channels (L/R = LVI/RVI, the rest 0.0), `Stage: post-mix`, no post-conv LFE mix; make the
latency text conditional and rename the JSON field to a linear-phase figure; atomic
temp+rename writes; doc corrections; golden text updated and a new test asserting every
device channel is assigned after the convolution, with a sabotage that drops the conn
line and must go red.

## MCP progress notifications (spec-audit) — 2026-12-02

`setup_run` now streams `notifications/progress` when the caller supplies
`params._meta.progressToken`: `progress_token()` (mcp_main.rs:877) accepts a string or an
integer only, `call_tool` (:258) hands the notifier solely to setup_run (:262), and
setup_run (:420-479) forwards every child stdout line as one progress notification —
progress starts at 1 and increments per line, no total is invented, message = the line,
and the final result shape is unchanged. Child stdout is streamed with
`read_until(b'\n')` (lossy UTF-8, CR/LF trimmed) in `run_program_with` (:795) and
`run_bash_with` (:848); stderr drains on its own thread so the pipe cannot deadlock;
notifications and the final response go through one flushing line writer
(`write_message` :1240), so stdout is one JSON line per message. No token means no
notifications; cancellation stays ignored (the child build cannot be interrupted —
spec-permitted), stated in the doc at :410-419. `handle_line`/`handle_message` are now
`#[cfg(test)]`, clearing the dead-code warning.

Evidence: 22 unit + 7 master_setup + 23 wire passed EXIT 0
(`wave4-progress-final.log`, zero warning lines), three new wire tests
(`setup_run_streams_progress_notifications_with_a_token:557`,
`setup_run_without_a_token_emits_no_progress:601`,
`setup_run_progress_survives_a_child_that_exits_mid_stream:622`) plus unit
`:1666`/`:1674`/`:1684`; `ABRAS_SABOTAGE_MCP_DROP_PROGRESS_TOKEN=1` red EXIT 101
("left: 2 right: 5", zero notifications, result still well-formed), restored 3/3 EXIT 0;
rustfmt EXIT 0; scoped clippy `--all-targets --no-deps -- -D warnings` EXIT 0
(`wave4-progress-clippy.log`). No commits; only `mcp_main.rs` + `mcp_protocol.rs` touched.

## Pipewire relay M0 + M1 (Linux) complete (pipewire-hooks) — 2026-12-02

New crate `crates/abras-relay-protocol`: `src/{lib,wire,frame,ppm,transport}.rs` +
`tests/wire_v2.rs` — lib 10/10, wire_v2 10/10, EXIT 0. Portable `Transport` trait with
`LocalTransport` over `std::os::unix::net::UnixStream`; the non-Unix backend compiles to
`Unsupported`. Named-pipe decision recorded in the crate docs: `interprocess` 2.4.11,
crates.io `0BSD OR Apache-2.0`, target-gated to Windows at M4 and not a dependency now.

`abras-pipewire` M1: handshake v2, pre-roll/queue/PDC accounting, stats, meters, ring,
selector; row 13 (meter/PPM/GR/max-GR latch), row 18 (`relay_stats` queued/target/pdc/
under/overrun/generation), row 29 (SIGINT/SIGTERM flag + 100 ms quit timer,
`run.rs:2111-2139`, real `kill -INT`/`-TERM` unit test). Wire surface (constants in
`wire.rs`): `relay_hello`, `relay_stats`, `meter_subscribe`, `reset_meters`,
`list_sources`, `set_room`, `set_head`; named refusals `rate_unsupported`, `unknown_room`,
`unknown_head`, `session_busy`, `not_negotiated`, `latency_change_requires_reactivate`,
`protocol_error`; PCM v2 `mode:"relay"`, pre-roll/block frames, reply carries
rate/channels/format/max_payload 65536/pre_roll/latency/pdc/quantum/queue/session_id;
28-byte v1 PCM frames kind 0 audio / 1 flush / 2 keepalive. Arithmetic: queue(48k)=4800,
pre-roll bounds (2304, 2368), pdc = pre-roll + latency.

Evidence: `cargo test -p abras-pipewire` — lib 125 passed / 0 failed / 1 ignored, main 9,
`tests/cli.rs` 19, `tests/ipc_socket.rs` 7, `tests/relay_socket.rs` 7, doc 0 =
**167 passed / 0 failed / 1 ignored**, baseline 151/0/1 preserved. Ten sabotage legs red
EXIT 101 on the intended assertion then green (`target/agent-logs/relay-lane/*.red.log` /
`*.green.log`); spot-verified ring ("the consumer lost frames"), signal ("SIGINT did not
set the shutdown flag"), not-negotiated (expected `not_negotiated`, got `ok:true`), PDC
(2304+721=3025). fmt and scoped clippy `--all-targets -- -D warnings` EXIT 0 (fixed three
needless-borrow/lifetime lints in `wire.rs`). M2+/Windows shells queued; lane non-blocking
per the operator directive. No commits; `abras-gui` and Windows crates untouched.

## CUDA stage coverage matrix + freeze gates (gate-sweep) — 2026-12-02

Matrix written: `target/agent-logs/windows-spec/cuda-stage-matrix.md` (206 lines, 19 stage
rows). Build model: no `build.rs`; `init()` (`abras-cuda/src/lib.rs:1210`) embeds the 14
`.cu` files and compiles PTX at runtime for one arch at a time (`nvcc --fmad=false
-Xcompiler -ffp-contract=off -O3 -ptx -arch=<one>`) — no fatbin, no multi-arch image.
Arch selection: `sm_arch()` = `sm_120a` for CC 12.0 (:299); fallback `sm_120a, sm_120,
sm_90, sm_89, sm_86, sm_80, sm_75, sm_61` (:6584); `sm_XYa` exact-CC, baseline PTX
forward-only (:6549); audit `TARGET_ARCHES` is 10 entries (`tuning.rs:21-24`). Measured
toolkit CUDA 13.5.37: `nvcc --list-gpu-arch` has no `compute_61`, so Pascal is dropped by
the toolkit while the `sm_61` `__dp4a` paths/audit row remain. Measured sweep in
`cuda-tuning-resources-2026-11-30.jsonl`: 15 native `sm_120a` rows + 15 specs × 8 foreign
accepted targets (`sm_75..sm_120`), 0 error rows; `sm_61` absent. Launch parameters per
row; BEM grid `ceil(count/128)/128/0`, FDTD `(8,8,4)` with 32-thread receivers, fused
NTT/UPOLA `1/1024/n*8 B`, FDN tail `1/32`, velvet `1/1`, Ozaki-II 16x16 pack/CRT with
32x32-block-128 or block-32 MMA; per-thread non-blocking streams, event tracking off,
CUDA-graph batching for UPOLA; `abras_fdn_bin_transfer` carries 34,328 B static smem and
is capped at 2 blocks/SM. Coverage asymmetry: 53 `__global__` entry points vs 15
`KERNEL_SPECS`; default multi-arch audits cover only Ozaki-II, optimal-Q, NUPOLA MAC, FDN
tail and FDN bins; the full 15-spec per-arch sweep is `#[ignore]`d (`lib.rs:8395`). Gaps
(no kernel): HRTF/SOFA, HOA/MagLS, VBAP/upmix/PAE, limiter, loudness/true-peak, PCM
resampling, diffusion/scattering/room estimate, cochlea/unmask/HPTF/externalization/
localization, and the scan lane except the Ozaki BA GEMM offload.

Freeze gates: `cargo check -p abras-core --lib` EXIT 0; `cargo fmt --all -- --check`
EXIT 0 at 06:34:46 (`freeze/03-fmt.log`); **workspace clippy green** —
`cargo clippy --workspace --all-targets --features cuda -- -D warnings` CLIPPY_EXIT=0 at
06:36:32 (`freeze/04-clippy.log`), zero error sites; the `sofa.rs:5599` lint did not
reproduce (bem-fmm fixed the helper at 06:34:39, one minute before the clippy run). The
master-setup target-v3 release build (`--locked --workspace --bins --features cuda`, thin
LTO/codegen-units=1) finished **BUILD_EXIT=0** at 06:38:37 in 3m50s
(`freeze/02-verify-build.log`); `abras-verify --require-all` runs next against that
binary. Note: a later scoped clippy run of bem-fmm's
(`target/agent-logs/clippy-regime2.log`, 06:37) exited 101 with two `easy_mode.rs`
errors (`unused imports` at :74, `E0063` missing `room_preset`/`room_refinement` at
:751) — that is closure-fix's in-flight easy_mode edit, not a regression; the gate
result above predates it and the workspace gate will be re-run once that lane settles.

## Doc-claim audit — room-bass: 68 claims checked against code/tests — 2026-12-02

`target/agent-logs/room-bass/doc-claim-audit.md`: 48 SUBSTANTIATED / 13 UNTESTED / 7
CONTRADICTED across `docs/ACADEMIC_NUKE_ACOUSTICS.md` and
`docs/PATENT_CLEAN_MASTERING_SUITE.md`. I spot-checked three contradictions directly:
14 `.cu` files and `ALL_CUDA_KERNELS: [CudaKernelSource; 14]` (lib.rs:205); the limiter
test asserts `> 12.0` dB (limiter.rs:2948-2960); the radial-series cutoff is the
Airy-margin formula with `clamp(64, 512)` (scattering.rs:163-170) — all confirmed.

The contradictions: (1) §1.1 stale cutoff formula + a 2.2e-9 "measured" claim that would
fail the test's own `< 1e-9` bound; (2) §4.1 Gram `< 1e-14` vs gate `< 1e-13`
(hoa.rs:653-679); (3) §7.2 "Studio and ControlRoom strictly beat anechoic Pure" —
refuted by the measured set (Pure 0.621, Studio 0.620, ControlRoom 0.511, anechoic 0.543)
and not gated (checks.rs:1749-1810 explicitly expects no monotone room-tier ordering);
(4) §8 "6 kernels" vs 14; (5) PATENT §3.3 sigma 1.8 Cam vs 8.8388 (unmask.rs:51-56, where
the implemented `exp(-(0.08g)^2)` implies sigma 8.8388); (6) §3.4 ICC `< 0.06` vs test
`< 0.10`; (7) §3.5 aliasing `> 15 dB` vs test `> 12 dB` while the code comment says
`> 13 dB` (limiter.rs:211). The PATENT §4 sabotage-magnitude column is doc-only — no
switch exists in stn/enhance/unmask/upmix/limiter/pcm and none of the quoted magnitudes
appears in the tree; the named tests exist, the magnitudes are not reproducible. The 13
UNTESTED items are unpinned numbers (ear-canal resonance trio, −7.4/−69/>70 dB
virtual-bass figures, 1.008 sone, 4.44e-16 magnitude, 2.22e-16 COLA), not missing
implementations.

Fix assignment: room-bass edits only the two docs — align numbers to code/tests with
file:line citations; where a design target exceeds the gate (limiter 15 vs 12/13, ICC
0.06 vs 0.10, Gram 1e-14 vs 1e-13) keep both stated rather than silently weaken the
target; replace the unreproducible sabotage column; label UNTESTED numbers as design
targets. The limiter's 15/13/12 disagreement is flagged for the bughunt loop: it needs a
measured `reduction_db` decision (tighten the gate or correct the target), not a doc
edit alone.

## Task 7 — Regime-2 startup bake complete (bem-fmm) — 2026-12-02

Implemented in `sofa.rs` (bake region :4007-4350) with the fit helpers in `hptf.rs`.
Public API: `Regime2Config` (defaults `--global-fit --regularize auto`, 3.0 dB knee,
20–20 kHz at 48 bins/oct, q −24/+12, sigma_rig 0.5, `FecPrior::ClosedBack` default,
`.with_fec(FecPrior::Iem711(..))` for IEM), `Regime2IrConfig`, `Regime2Report`,
`regime2_target_db` (KB5000/711 + FEC; DF_711 alone for IEM), and
`bake_regime2_headphone_correction`. Chain: receiver-energy-mean `DF_u` -> `Policy::auto`
-> `beta_at_freqs`/`regularized_gain_db` -> `solve_global_qp` with
`sigma^2 = sigma_r^2 + sigma_rig^2 + sigma_fec^2` -> 64-bit minimum-phase FIR -> one
convolution into every direction and receiver. A single `H_HP_inv` is applied to both
ears, so ITD and ILD are invariant by construction; the preamp is divided out of the FIR
and reported for playback gain; `enabled=false` returns a bit-identical clone.

Evidence verified from the lane's logs: `regime2` 5 passed / 0 failed / 1 ignored EXIT 0
(`regime2-tests-green.log`); HUTUBS pp1 fixture 1 passed EXIT 0
(`regime2-fixture-green.log`, `#[ignore]` per repo convention, fails loud if the file is
missing, `ABRAS_REGIME2_FIXTURE` overrides); synthetic one-pole set diffuse-field RMS
deviation 14.928 -> 0.325 dB with peak ITD exactly unchanged; pp1 440 directions
interaural phase/ILD invariant to <1e-6 rad/dB, knee 17.651 dB, preamp −0.105 dB;
identity knob-off bit-exact; three sabotage legs red EXIT 101 (skip-bake "bake must report
itself on"; zero-phase "late energy 0.1257 of 1.5602"; one-ear "interaural phase moved
−0.2764 rad"); full `abras-core --lib` suite **1051 passed / 0 failed / 19 ignored,
EXIT 0, 538.77 s** (`core-lib-full-after-regime2.log`) — it predates only the
`Regime2Config::new(base)` -> `.with_fec(..)` signature rename, whose only deltas are the
lane's own call sites, re-run green; sofa module 36/36, hptf 46/46; rustfmt clean on both
touched files. Startup-only by construction: the bake has no callers outside
`sofa.rs`/tests and all FFT/convolution work happens inside it; the render path receives a
plain `SimpleFreeFieldHrir` (no alloc-count gate exists in the tree to cite).

Open item: the exact `cargo clippy -p abras-core --all-targets -- -D warnings` cannot run
while `easy_mode.rs` is mid-edit (closure-fix). The workspace clippy at 06:36:32 was
already green on bem-fmm's code; the final all-targets run happens once the tree settles.
Integration hazard recorded for closure-fix: `easy_mode.rs:279` defines a **second**
`FecPrior` type — task-6 wiring must use `hptf::fec::FecPrior`, and the duplicate must be
deleted.

**Build-gate status:** bem-fmm's CPU-DSP lane (the only blocking one besides the already
verified GUI panel) is now code-complete and test-green. The remaining prerequisite for
the operator's CPU-only build/install is a compiling tree — i.e. closure-fix landing its
easy_mode edits — plus the final all-targets clippy run.

## Build + install — CPU-only product snapshot — 2026-12-02 06:48

`scripts/build-install.sh` completed **BUILD_INSTALL_EXIT=0** (log
`target/agent-logs/lead/build-install-20261202-cpu.log`): x86-64-v3, thin LTO,
codegen-units=1, `--locked`, target-v3, `cargo build --release --workspace --bins`
(no cuda feature — the operator's product is CPU-only). The in-script numerical contract
`abras-verify --require-all` on the CPU build: **141 passed, 0 failed, 0 skipped**.
Installed into `~/.local/bin` with the usual `.pre-<stamp>.bak` backups: `abras`,
`abras-scan`, `abras-gui` (all 06:48).

Separately, gate-sweep's CUDA-feature verification build (`--features cuda`, 06:38,
BUILD_EXIT=0) ran its own `abras-verify --require-all`: **161 passed, 0 failed,
0 skipped, VERIFY_EXIT=0** at 06:45:29 (`freeze/05-verify.log`) — the 20 extra checks
are the CUDA stages, including live end-to-end `--cuda` room render parity
(max |gpu-cpu| = 4.022e-4 <= 1e-3, 11/7 required stages GPU across 3 invocations,
0 fallbacks). The verified binary was sha256 `8d9a2666…f4772f` (3,867,760 B, 06:37,
`--features cuda`); gate-sweep confirmed no race — the CPU install replaced the path
afterwards (current sha256 `3ecf0251…b0688`), so a future verify on that path runs the
141-check CPU set. Two different builds, both green; the installed binaries are the CPU
one.

The operator's hold is lifted: the CPU DSP lane (bem-fmm task 7) is test-green, the GUI
body panel is verified, and the tree compiles. Operator listens next and gives the final
DSP word; review 2 (bughunt loop) follows that word.

## Flake closed — scan-cli: playback limiter telemetry — 2026-12-02

`playback::tests::playback_limiter_telemetry_is_published_only_while_a_display_watches`
is fixed with a test-only change (`playback.rs:1790-1830`). Root cause is not a
production bug: `Streamer::master` (playback.rs:911) samples `watched` once per chunk
before `chain.process` and publishes after it, so a chunk that sampled `true` may publish
after the display hides — one in-flight chunk is by design. The old test used fixed
sleeps (50 ms drain, 100 ms wait) as a proxy; chunk cadence is daemon/scheduler-paced
(~10-25 ms idle, >50 ms under build load), so under load the late publish lands after the
drain (`quiet.blocks: 1` vs 0). A controlled probe trapped the second watched chunk,
held it until the hide, then published 60 ms late: the old test went 17/20 red, all with
`left: 1` at the reported signature; the fixed test went 20/20 green under the same
probe; the probe was fully removed. Fix: after `set_meter_watched(false)`, wait for the
SeqCst `position` store (which happens after `observe` in `master`) to pass
`hidden_at + 0.5 * chunk`, drain, then wait one more chunk boundary and assert
`blocks == 0`; ended-aware, 5 s deadline with explicit messages.

Evidence: fixed test 50/50 (`flake-fixed-50x.log`, pass=50 fail=0); serial
`--test-threads=1` 50/50 (`flake-fixed-serial-50x.log`) and full 30-test playback binary
parallel 50x, 30/30 each (`flake-fullbin-parallel-50x.log`), both with compile guards
EXIT 0; full 30-test playback binary 10/10 idle and 20/20 under 16 CPU burners
(`flake-fullbin-load-20x-final.log`);
full `cargo test -p abras-gui` 172 + 30 + 1 passed EXIT 0 (`gui-full-suite-final.log`);
scoped clippy `-p abras-gui --all-targets --no-deps -- -D warnings` EXIT 0; rustfmt clean
on playback.rs; `ABRAS_SABOTAGE_GUI_PLAYBACK_TELEMETRY=1` red EXIT 101 at the unwatched
invariant (`left: 5, right: 0`) then restored green. The earlier 20x repro loop is
discarded — runs 15-20 were concurrent compile errors from another lane's mid-edit, not
test failures. Only `playback.rs` (test block) touched; no production or invariant
change. Workspace fmt is red only in `easy_mode.rs` (closure-fix's active file). Lane
writes the H2 GUI wizard/Executor plan while the easy_mode API settles.

## Pipewire relay M2 Windows plan (pipewire-hooks) — 2026-12-02

`crates/abras-relay-protocol/README.md` (362 lines, plan only — no source implemented).
Contents: (1) named-pipe transport — exact Cargo stanza (`interprocess` 2.4.11 under
`[target.'cfg(windows)'.dependencies]`, optional, default-on `windows-pipe` feature), pipe
naming `\\.\pipe\abras-relay-<user>-<instance>` mirroring `ipc.rs:2098` with a
`ABRAS_RELAY_PIPE` override, a member-by-member `LocalTransport` mapping table against
`transport.rs:21-105` (connect, BrokenPipe→Ok(0) EOF, timeouts, `shutdown` via
`Mutex<Option<Stream>>::take`, `pair()` loopback), wire invariance gated by a 1 MiB
parity test, and local-only security (`accept_remote(false)` + SDDL DACL) noted as
impossible from the portable `ListenerOptions` and therefore constructed in the M4
Windows crate (this crate is `forbid(unsafe_code)`). (2) Session lifecycle — M1 daemon
machinery cited (`relay.rs:826/901/929/965`, `ipc.rs:2982/3019/3049/3077`), client state
machine per contract §3.1, and a Windows-diff table (stale sockets vs kernel-owned names,
`0o600` vs DACL, ENOENT vs `NotFound`, `Ok(0)` vs `ERROR_BROKEN_PIPE`, `WouldBlock` vs
`TimedOut`, `signal.rs` ctrlc behavior). (3) Test strategy — Linux-now suites plus five
sabotage legs; Windows-only items fail rather than skip when fixtures are missing.
(4) Seven open questions with recommendations (64 KiB buffer hints at M4,
`instance_limit = 4`, no plugin spawn, env-var discovery, squatting accepted,
`Transport::shutdown(&self)`, own retry loop because `wait_mode` is a no-op on Windows).

Milestone correction recorded: the Windows dependency moves to **M2** (client side) while
the listener stays **M4**, so `crates/abras-relay-protocol/src/lib.rs:38-40` ("target-gated
to Windows at M4") goes stale when M2 code lands. The DACL claim is deliberately not
promised from docs — M4 must measure second-user denial, remote refusal and DACL readback
before per-user isolation is asserted. No commits; no source edits.

## Room-bass closure — F1/F2, doc fixes, sabotage visibility — 2026-12-02

All three follow-ups are done; the doc and `plus.rs` edits are in WIP checkpoint
`5e5618c` (committed and pushed at the operator's request).

**Doc fixes** (only the two docs; committed diffs archived at
`target/agent-logs/room-bass/doc-edits-{academic,patent}.diff`, mapping table
`doc-edit-map.md`): §1.1 now states the implemented Airy-margin cutoff
(scattering.rs:163-170) and replaces 2.2e-9 with the actual `< 1e-9` gate
(scattering.rs:621-643); §4.1 keeps 1e-14 as design target vs the 1e-13 gate
(hoa.rs:653-679); §6 resonance trio labelled design targets (ordering-only gate,
scattering.rs:711-733); §7.2 false room-tier ordering deleted, replaced with the real
gates (checks.rs:1749-1810) and measured Pure 0.621 / Studio 0.620 / ControlRoom 0.511 /
anechoic 0.543; §8 6 -> 14 `.cu` files with the full list (`ALL_CUDA_KERNELS`, lib.rs:205)
and 8,192 histogram values = 128 bins x 64 ch (checks.rs:3565-3580); §8.1 +1e-12 Kulisch
labelled an illustration; §10 monitor null labelled not separately tested. PATENT: §3.3
sigma 1.8 -> 8.8388 Cam (`exp(-(0.08g)^2)`, unmask.rs:51-56); §3.4 magnitudes/ICC kept as
design targets vs current gates ±0.25 dB / 1.5 % / ICC<0.10 (upmix.rs:3733-3760,
:2778-2812); §3.5 aliasing >15 dB kept as target vs gate >12 dB and doc-comment >13 dB
(limiter.rs:2954, :211); §3.2 virtual-bass numbers labelled targets; §1 patent status
external/unverified; §4 sabotage column removed and the intro no longer claims sabotage
proof for those modules.

**F1 fixed and demonstrated.** `late_bus_latency_sabotage` (plus.rs) is now compiled into
library builds on the `room.rs` pattern. With `ABRAS_SABOTAGE_LATENCY_ONE_HOP=1`:
`tests/facade_latency_contract.rs` red EXIT 101, 0/2 (`facade latency must be engine
latency + one 256-sample staging hop`, left 48 / right 304; the HpTF test fails
symmetrically 304/48); without the flag 2/2 green EXIT 0; `--lib late_hoa_bus_renderer`
6/6 green with the flag (only the contract reacts).

**F2 measured magnitudes** (nocapture, `f1-f2-evidence.log`): pinna tilt 8k/500 =
1.469450 (target 1.469450); raw low L/R 0.500000; mono low L/R 0.961541; mono high L/R
0.500000; warped front/side max relative 2.498e-16. BEM: low_rel 1.411324, high_rel
3.874624e-2 (ratio 36.42); shelf tap max delta 1.221834e-1, 8k relative 5.079107e-1.

**Sabotage-visibility audit** (`sabotage-visibility.md`, 99 lines): no scoped
integration contract depends on a `cfg(test)`-only library hook. Most switches
(ANTHRO, HOA_*, ZERO_BYPASS, FOLD, MASK_UNITY, SCAN_COUNT_FIRST, PLANAR_*, REFUSAL,
SOFA_NODE_ORDER, ITD modes) are test-side; PROFILE_*, FDTD_ZERO_PREV, ROOM_DECODER_DROP,
ROOM_TAIL_NO_PRE_DELAY, ITD_ONE_SIDED, SCAN_SCALE_RATIO are LIB-ALWAYS;
LATENCY_ONE_HOP is now LIB-ALWAYS too. Caveats: `room.rs` `rotation_sabotage` is
`cfg(test)`-only (late_bus_contract uses its own test-side switch today, so fine, but a
future integration leg expecting the room hook would be inert), and the verifier's
E2E_STAGE_SCAN / CUDA_UNAVAILABLE switches live inside `checks.rs` `#[cfg(test)] mod
tests` — usable only via `cargo test`, not `abras-verify --group cuda`.

Audit correction: P10 was wrong — `gate_floor = 1e-3` is exactly −60 dBFS
(enhance.rs:724-727, :797-810), so that row is SUBSTANTIATED; totals are now
**49 SUBSTANTIATED / 12 UNTESTED / 7 CONTRADICTED**.

## WIP checkpoint committed — 2026-12-02 06:56

At the operator's request, the working tree was committed as `5e5618c` ("WIP checkpoint
2026-12-02: CPU DSP Regime-2 bake, GUI body panel, relay M0/M1, MCP setup server,
HeSuVi/APO exporters") and pushed: `cbc951c..5e5618c main -> main`. 67 files,
+24,427/−874; `AGENTS.md` excluded (never committed), `target/` artifacts untracked. This
is a safety snapshot, not the freeze: closure-fix is still mid-edit in `easy_mode.rs`,
and the final all-targets clippy / fmt gates will be re-run once that settles.

## spec-audit wave 5 — MCP security audit (2026-12-02, post-checkpoint fix, now in tree)

Adversarial pass over the master-setup MCP server (`abras-cli/src/mcp_main.rs`,
`tests/mcp_protocol.rs`). 5 findings, all fixed and covered:

1. **Unbounded line reads** — a client could stream an arbitrarily long line and pin
   memory. `MAX_MESSAGE_BYTES = 1 MiB` (:34); `read_message_line` (:1272) refuses and
   `discard_line` (:1314) drains the offending remainder so the stream resyncs; the
   client gets `-32700`. Tests :1026/:1049/:1006.
2. **Unknown tool arguments silently ignored** — `reject_unknown_arguments` (:947) now
   errors on any argument a tool does not declare (wired into `setup_run` :452,
   `profile_create` :627). Test :947/:1571.
3. **Layout string injection** — `--layout`/profile layout values were passed through
   unvalidated; now parsed against the known layout set before use (:969). Test :1594.
4. **Capture-path traversal** — `resolve_capture` (:344) refused empty/NUL components;
   test `capture_traversal_variants_and_symlinks_are_refused` (:907) covers `..`,
   absolute, symlink and NUL variants.
5. **`spawn_child` ETXTBSY race** (:822) — fresh-binary exec retried on ETXTBSY
   (kernel write-back race), bounded retries.

Verified safe (examined, no change): shell-free `run_program_with`/`run_bash_with`
argument vectors — `mcp_protocol.rs:1081` proves no command substitution happens;
write gating (`ABRAS_SABOTAGE_MCP_WRITES_GATE` shows the gate is live); allowlist gate
(`ABRAS_SABOTAGE_MCP_SKIP_WRITE_ALLOWLIST`); id-less-invalid handling (:136-143).

Evidence: `target/agent-logs/master-setup/wave5-security-green.log` — `29 passed;
0 failed`; sabotage legs red: `wave5-sabotage-allowlist.log` (FAILED, 101: the
capture-traversal test), `wave5-sabotage-writes-gate.log` (FAILED, 101);
`wave5-restored.log` green 29/29. The wave-3 conformance wire (26) and wave-4
progress-notification (7) legs remain green. These edits are inside HEAD `5e5618c`
(working tree clean for `mcp_main.rs`, `mcp_protocol.rs`); the only lane-dirty file
against the checkpoint is closure-fix's `easy_mode.rs`.

All five findings were latent-hardening: no wire-format or tool-behavior change for a
well-behaved client. Conformance remains MCP 2025-06-18/2025-11-25.

## Operator GUI reports — 2026-12-02 07:1x (dispatch wave G)

The operator tested the freshly installed CPU build and reported, verbatim:

- R1 "there are no plus presets in 3ds gui only the sliders"
- R2 "and limiter in the limit menu only has 2 channels as input."
- R3 "and IR & Headphone should live under EQ tab and have all new eq stuff we wired in
  inc ensemble measurements selector for all online databases we can use as per roadmap;"
- R4 "and there is no save config buttom tp save settings nor easy mode \ mcp button"
- R5 "and limit in the log only goes as far as 0db. source can be hotter than 0db."
- R6 "and in log the data for active led\failing peak thingy is saved as last frame
  rather than peak frame"
- R7 (screenshot of the bottom meters strip, batch running) "and limiter is too far
  right. it should start at left, and have text from bottom on right per track rather
  than a separate window". Confirmed in `widgets::Geometry::layout_slots`
  (widgets.rs:169): the meter row is centred inside the full-width card
  (`row_left = inner.left() + (inner.width() - row_w)/2`), leaving the left half of the
  card empty; the phase correlation readout is a separately framed mini-window at
  `g.row_right + 16` (widgets.rs:421-509). R2/R5/R6/R7 all belong to the meter/rack
  display lane.

Confirmed against the tree before dispatch: `tab_3d_spatial` (main.rs:3519) has the
shared spatial sliders + Body & physics but no `PlusProfile` preset row (that row is
inline on the Plus page, main.rs:1994-2033); `LimiterReading`/`LimiterMeters`/
`LimiterDisplay` hardcode `[_; 2]` (meter.rs:355-429) and `limiter_rack` paints two
lanes (widgets.rs:2126, `RackGeometry` `[Rect; 2]`); tabs are separate `Tab::Ir`
("IR calibration") and `Tab::Hpft` ("Headphone"), no EQ tab; the top bar
(main.rs:1701-1737) has only tabs + "dry run" — no save/easy/MCP buttons; the
limiter-law plot (main.rs:5082-5110) plots -24..0 dBFS on both axes; the rack scale
already tops at +6 dB (`RACK_MAX_DB`), so R5 is the law plot, not the rack. The GUI has
no `easy_mode` or `mcp` reference at all; the MCP server is the separate `abras-mcp`
stdio binary (abras-cli/Cargo.toml [[bin]]).

Dispatch (one writer per file; all eight lanes busy):

| Lane | Files | Task |
|---|---|---|
| scan-cli | `abras-gui/src/main.rs` | R1 presets in 3D Spatial (shared `plus_profile_controls`); R3 new `Tab::Eq` hosting IR-calibration + Headphone sections (retire the two separate tabs); R4 top-bar Save/Load config + Easy mode + MCP buttons (consuming scan-realdata's settings API, closure-fix's `easy_ui.rs`, and pipewire-hooks' MCP spec); R5 extend limiter-law plot to hot inputs. HeSuVi call site: none — gate-sweep corrected that `HeSuViExport` is private to `abras-cli` and the GUI has zero references |
| room-bass | `abras-core/src/meter.rs`, `abras-gui/src/widgets.rs` | R2 multichannel limiter telemetry + rack lanes for every channel; R5/R6 peak-frame semantics for active-LED/failing-peak indicators; R7 left-align the meter row (`Geometry::layout_slots` currently centres it) and de-window the phase readout into bottom-right text; no main.rs edits (change requests route through the lead) |
| spec-audit | `abras-gui/src/hptf_ui.rs`, `docs/handoffs/gui-eq-databases-2026-12-02.md` | R3 "all new EQ stuff": measurement-ensemble import (CSV), mode selector (Average/Median/Rms), μ/σ stats + collapsed curve; database-source selector for the public sources the core can actually parse (AutoEq/Oratory1990 ParametricEQ, AutoEQ/Fiik/Squiglink CSV), verified against primary sources |
| scan-realdata | `abras-gui/src/settings.rs` | R4 full-settings save/load API (versioned `abras-config/1` JSON, atomic write, strict load, round-trip + sabotage tests) |
| pipewire-hooks | `docs/handoffs/gui-easy-mcp-buttons-2026-12-02.md` | R4 wiring spec for the Easy mode panel (`easy_mode::plan`/`run_plan`) and the MCP button (`abras-mcp` stdio process/status), as a change list for scan-cli |
| bem-fmm | `abras-core` only | exact `cargo clippy -p abras-core --all-targets -- -D warnings` + fmt gate now that all-targets check is green (EXIT 0, 07:12) |
| closure-fix | `abras-core/src/easy_mode.rs` | finish the FecPrior migration (final `label` call at :2381) and land the compiling checkpoint; keep the public API stable for the Easy mode GUI |
| gate-sweep | `abras-core/src/apo.rs`, `hesuvi.rs` | finish the APO conn-stage/LFE fix; report the final `HeSuViExport` field names (GUI call site is scan-cli's) |

Acceptance for the wave: every lane's evidence logs under `target/agent-logs/<lane>/gui-*`;
new invariants shown red under `ABRAS_SABOTAGE_*`; then all-targets clippy + fmt, then
the operator's final DSP word and the review-2 loop.

### Wave G completions (lead-verified against logs)

- **closure-fix — Easy Mode audit items H1/M3/M4/M1/M2/H3 complete.** Duplicate
  `easy_mode::FecPrior` deleted; `pub use crate::hptf::fec::FecPrior` (:271) plus
  `fec_prior_label` (:278); `plan()` now refines via `estimate_room`/`pick_measurement`
  (hutubs/pp52, hutubs/ppN, preset/...), `MissingHrtfFixture` preflight, full
  `provenance()`, `room_preset_for` prior, `PlanStep::Verify`, `StepArtifact`/`WorkDir`/
  `inputs()`/`outputs()`. Evidence: `easy-tests-final.log` 36 passed / 0 failed (21+15);
  `easy-clippy.log` EXIT 0; rustfmt EXIT 0; 13/13 `ABRAS_SABOTAGE_EASY_MODE_*` legs red
  101 (`sabotage-*.log`), aggregates PICK 20 failed / PLAN 6 failed. No other file edited.
- **scan-cli — R1 complete.** Shared `plus_profile_controls` (main.rs:2346); Plus page
  call (:1994), 3D Spatial call (:3543) before `plus_spatial_controls` (:3544) inside the
  `!running` gate, one `sync_profile()`; copy now names the shared `settings.plus`
  snapshot. New test `the_3d_spatial_page_renders_the_plus_profile_presets` (:8818).
  Evidence (`target/agent-logs/scan-cli/gui-presets/`): check EXIT 0, test green,
  sabotage (call deleted) red 101 at :8821, restored green, fmt EXIT 0, full GUI
  binary 173 passed/1 ignored, package 173+30+1. Note: `abras-gui` has no lib target;
  the working command is `cargo test -p abras-gui --bin abras-gui <filter>`.
- **gate-sweep — APO/HeSuVi H1 + LFE recomposition complete.** `apo.rs` chain now
  `Stage: post-mix` + `Channel: LFE` low-pass + `Copy: C=C+2.00*LFE` fan-out before
  `Convolution`, then `Copy: LVI/RVI`, fan-out to L/R, and zeroing Copy of LFE/center-
  derived channels; new golden + `conn_stage_assigns_every_device_channel_after_
  convolution`. `hesuvi.rs`/`wav.rs` doc-only; `abras-cli/src/main.rs` JSON/text rename
  + atomic staging. Evidence (`target/agent-logs/windows-spec/apo-fix/`): apo 4/4,
  hesuvi 6/6, CLI hesuvi 2/2, fmt/clippy EXIT 0; seven sabotage legs red 101 incl. new
  `ABRAS_SABOTAGE_APO_DROP_CONN=1`; E2E 48 kHz HUTUBS pp1 export exactly
  `config.txt`+`hesuvi.wav` (1,344,056 B, tag 3, 14 ch, fact at offset 56), JSON
  `linear_phase_latency_samples=12000`/`ms=250.0`; 44.1 kHz refused before filesystem.
  **Correction:** the earlier `main.rs:2304` diagnostic was `abras-cli/src/main.rs`, not
  the GUI — `HeSuViExport` is private to the CLI binary crate and `abras-gui` has zero
  HeSuVi references; `cargo check -p abras-gui` EXIT 0 (`15-check-gui.log`). The rename
  is complete: field `linear_phase_latency_ms`; JSON keys `linear_phase_latency_samples`
  and `linear_phase_latency_ms`. No GUI edit is needed.
- **scan-cli — H2 Easy-mode GUI plan written** (`target/agent-logs/scan-cli/
  easy-mode-gui-plan.md`, plan only). Lead decisions on its five open questions:
  1. Wizard keeps easy_mode's three-variant `RoomPreset`, mapped to the GUI's legacy
     `RoomChoice`; the eleven shoebox presets stay in the Room picker (no core change).
  2. `FecPrior` is the canonical `hptf::fec` type via the re-export; use
     `fec_prior_label` for display.
  3. `DtfMode::StandaloneBaked` is gated (not offered) until a KB5000/DF_711 target
     curve ships; `DownstreamKb5000` remains the executable default.
  4. Verify stays `abras-verify --require-all [--json]` (the flag exists); it verifies
     the build/harness, not an installed profile — documented as such.
  5. `Settings::profile_json` (abras-profile/2) is the blessed wizard writer; the CLI's
     `--profile-save` is its counterpart; no core `profile_bundle` writer is added now.
  Placement: top-bar "Easy mode" button opening a persistent window (operator asked for
  a button, not a tab); `Tab::Eq` remains the only new tab.
- **Dispatch change:** closure-fix now owns a new file `crates/abras-gui/src/easy_ui.rs`
  implementing the wizard + `GuiExecutor` + fake `ToolRunner` tests per the H2 plan;
  scan-cli keeps `main.rs` and only wires the module + button. pipewire-hooks' doc is
  narrowed to the MCP button and the handoff seam (no duplicate Easy-mode plan).
- **bem-fmm — exact gate green.** `cargo clippy -p abras-core --all-targets -- -D
  warnings` EXIT 0 (5.18 s), `cargo fmt --all -- --check` EXIT 0 with zero diffs;
  regime2 re-run 5 passed/0 failed/1 ignored (DF RMS 14.928 -> 0.325 dB) and HUTUBS
  pp1 fixture 1 passed (440 directions, phase/ILD invariant). Logs under
  `target/agent-logs/bem-fmm/clippy-20261202/`. Its earlier poll caught 4 dead-code
  warnings in `easy_mode.rs` test helpers seconds before closure-fix's final save;
  the authoritative later run is clean — the easy_mode rewrite, not lane code.
- **closure-fix — checkpoint verified post-migration.** `cargo check -p abras-core
  --all-targets` EXIT 0 (`easy-check-all-targets.log`), 36/36 easy-mode tests, 13/13
  sabotage legs red EXIT 101, rustfmt/scoped clippy EXIT 0. Public API delta: local
  `FecBand`, `FecPrior`, `FEC_PRIOR_*`, `CLOSED_BACK_FEC_*`, `IEM_711_*` removed;
  `easy_mode::FecPrior` is now a `pub use` of `hptf::fec::FecPrior`; `fec_prior_label`
  added; `Questionnaire` gained `measured_ir`/`hutubs_dir` (Default provided). The
  `Questionnaire`/`plan`/`plan_steps`/`run_plan`/`EasySettings` surface is otherwise
  unchanged.
- **scan-realdata — probe-guard evidence re-confirmed** (pre-existing ledger entry):
  run3 EXIT=3 with the certified-operator refusal after exporting OBJ (1,259,399 B)
  + sidecar (7,785 B); run2 EXIT=137 was the kernel OOM killer under concurrent lane
  builds, not the guard. Post-checkpoint gates: `cargo test -p abras-cli` 207 passed /
  0 failed (scan bin 39/39), clippy `-p abras-cli --all-targets -- -D warnings` EXIT 0,
  rustfmt on scan_main.rs EXIT 0. That lane's new assignment is the `abras-config/1`
  settings persistence API.

## Operator directive — TrueHD/Atmos → HOA7, speakers mode (XTC), GUI wiring — 2026-12-02 07:5x

Operator (verbatim): "does it extract overhead&objects render to ao7 from truehd
tracks now inc mkas? if not finish that from roadmap. and once that and eq line
finishes build and install that for me"; then "also the speakers mode from readmap";
then "and all should be wired to gui".

**Ground-truth probes on this box (lead-run, no source edits).**
- `abras --bridge-probe` EXIT 0: `/usr/lib/orender` has 3 plugins, 13 codec names —
  `libharletty_dolby_bridge.so` (truehd, mlp, eac3, ac3, ec3, e-ac3),
  dts family, iamf. The Windows-plugin assumption is stale: the Dolby bridge is
  installed and loadable here.
- **Direct `.mka` ingest is broken, not missing.** `abras --bridge-decode --out-dir
  target/agent-logs/master-setup/atmos-probe/mka-direct /mnt/aosp/xlam/Atmos/Hatchet.mka`
  EXIT 0 but decoded only 906 frames / 579,840 interleaved samples = **0.755 s**
  (16 ch), 302 OAMD frames; parse errors at frame 962 (`restart_sync_word must be
  0x31EA…`) and 965 (`quantiser_step_size must not exceed huff_lsbs`) with
  "resuming after parse recovery". ffprobe tags the source at 236.7 s / 180,056,836 B
  while the file is 64,417,973 B (stale mkvmerge stats on a ~96 s clip), so the
  pre-fix decode captured <1 % of the real stream. Log: `mka-direct.log`.
- **The ffmpeg demux seam works.** `ffmpeg -i Hatchet.mka -map 0:a:0 -c copy -f truehd`
  → 63,595,218 B `.thd` EXIT 0 (`extract.log`). `abras --bridge-decode` on that `.thd`:
  **115,890 frames, 74,169,600 interleaved samples, 3,018 OAMD frames → 96.575 s**,
  EXIT 0 (`raw-decode.log`). `abras -f wav --bridge-render --bridge-mode hoa7` on the
  same `.thd`: **15 object(s) → order-7 HOA binaural (2 ch, snowman), 96.607 s**,
  WAV 27,822,860 B + OAMD sidecar 82,023,999 B, EXIT 0 (`hoa7-render.log`). The
  object→HOA7 renderer is therefore real and working; the container seam is the gap.
- **`.mkv` direct also fails.** `abras --bridge-decode … Charles_DV7.mkv` (2.8 GB,
  truehd 7.1 + flac) EXIT 2: `bridge decode error: eac3_raw_extract_error=
  InvalidHeader(UnsupportedBitstreamId(29))` (`mkv-direct.log`). `bridge_decode_one`
  reads the whole file with `std::fs::read` (abras-cli/src/main.rs:2970), so a 2.8 GB
  container is also a RAM hazard before the parser even runs.
- **GUI has no bridge path at all.** `crates/abras-gui/Cargo.toml` depends on
  `abras-core` only (no `abras-bridge`); `main.rs` has no bridge/OAMD reference beyond
  the file-picker text at :1632 and the extension filter at :6681. GUI renders
  in-process (`start_bake`, :7280), so wiring Atmos objects needs a library seam, not
  a CLI flag.
- **Speakers mode = XTC**, and it is not started: archive roadmap
  `archive-roadmap-through-2026-12-01.md:4192-4208` records the operator's
  2026-11-30 spec (two modes `--xtc-stereo` and `--mode plus --xtc`, flags
  `--xtc-span-deg/-dist-m/-reg-beta/-bass-hz`, patent-clean classical basis:
  Takeuchi & Nelson OSD, Lentz & Schmitz adaptive); `roadmap-temp:1140` says
  "low priority, not started"; zero `xtc` hits in `crates/`.

**Answer to the operator:** object→HOA7 rendering works today for raw TrueHD
(`--bridge-render --bridge-mode hoa7`, 15 objects on the Hatchet clip); TrueHD inside
`.mka`/`.mkv` is **not** decoded correctly yet (Matroska parser truncates `.mka` to
0.75 s and fails `.mkv`), and neither Atmos objects nor the speakers mode are wired to
the GUI. That is now the dispatch.

**Wave H dispatch (8-agent cap; all slots owned).**
| lane | task | owned files |
|---|---|---|
| pipewire-hooks | Matroska ingest for the bridge path: demux the selected audio stream with ffmpeg (`-map 0:a:N -c copy -f truehd`), decode the extracted stream without whole-container `fs::read`, clean temp on failure, typed errors, end-to-end `--bridge-decode` + `--bridge-render --bridge-mode hoa7` on `/mnt/aosp/xlam/Atmos/Hatchet.mka` and `/mnt/aosp/xlam/Up…/Charles_DV7.mkv`; deliver the GUI wiring spec for scan-cli | `abras-cli/src/main.rs` bridge regions (~2911-4200), `abras-bridge` if the seam belongs there; **not** GUI `main.rs` |
| bem-fmm | XTC speakers mode: new `crates/abras-core/src/xtc.rs` per archive spec (OSD + adaptive, LR4 bass bypass, flags span/dist/beta/bass-hz), unit tests + sabotage legs, `lib.rs` mod line, CLI args/dispatch region | `xtc.rs` (new), `abras-core/src/lib.rs` one line, `abras-cli/src/main.rs` XTC arg/dispatch region (disjoint from bridge) |
| scan-cli | add `mod easy_ui;` at main.rs:34; wire `easy_ui`/MCP panel per pipewire-hooks' narrowed doc; finish R3 (`Tab::Eq`), R4 (Save/Load, Easy, MCP buttons), R5 (plot to +12 dBFS); then add Atmos-object and Speakers(XTC) GUI controls from the lanes' APIs | `abras-gui/src/main.rs` |
| gate-sweep | finish the read-only easy_mode audit; then fresh-eyes verify the Atmos container fix (red under sabotage) before it counts | read-only |
| room-bass / spec-audit / scan-realdata / closure-fix | continue R2/R5/R6/R7 meters; ensemble/database selector; `abras-config/1`; `easy_ui.rs` | as assigned |

**Acceptance:** `.mka` and `.mkv` with TrueHD decode end-to-end through the bridge
with sample-count parity against the ffmpeg-extracted elementary stream; hoa7 render
non-zero object count; sabotage leg red (forced 1 s extraction makes the parity test
fail); GUI exposes the mode; XTC module + CLI flags pass with sabotage-red tests.
**Operator build order:** after the EQ line + Atmos + speakers mode land, run
`scripts/build-install.sh` (CPU-only, as installed) and report the install.

**Lane notes recorded this window:** closure-fix confirmed `easy_ui.rs` cannot compile
in-tree until scan-cli adds `mod easy_ui;` (main.rs:34) — relayed. pipewire-hooks
narrowed `docs/handoffs/gui-easy-mcp-buttons-2026-12-02.md` to the MCP config panel
(no spawn; `probe::which` PATH check) and the `EasyUi` seam; closure-fix owns the
wizard. bem-fmm: `cargo check --workspace --all-targets` EXIT 0 (14.25 s),
`cargo test -p abras-cli` 207 passed / 0 failed across 7 binaries; `core --lib` suite
still running (`target/agent-logs/bem-fmm/full-20261202/`). Transient diagnostics in
this window are mid-edit churn: `meter.rs` `LimiterReading.channels` (room-bass),
`widgets.rs` rack geometry (room-bass), `settings.rs` `CONFIG_SCHEMA` dead-code
(scan-realdata), `main.rs mcp_refresh` (scan-cli) — not lane failures.

### Lane report — gate-sweep: independent easy_mode.rs audit (verdict: 4 MEDIUM, 11 LOW)

Snapshot `easy_mode.rs` sha256 `06370a82…`, 101,379 B, mtime 07:12:16 (+147/-168 vs
HEAD). Evidence `target/agent-logs/gate-sweep/easy-mode-audit/`: 36 passed/0 failed
EXIT 0; `clippy -p abras-core --lib -D warnings` EXIT 0; rustfmt on the file EXIT 0;
independent sabotage `ABRAS_SABOTAGE_EASY_MODE_PICK=1` 21 failed EXIT 101,
`EASY_MODE_PLAN=1` 6 failed EXIT 101 (matches the roadmap count). All six spec items
are landed at type/behavior level; defects are wiring/semantics:

1. **MEDIUM — chain uses the unrefined questionnaire room.** `renderer_chain_for(q.content,
   q.room)` at :885 and `PlanStep::RoomSynthesis{room: q.room}` at :1426 run before/without
   the measured-IR `room` refinement (:950-952); a plan can carry FDTD + TheaterStage +
   Large + size_class=Small and `chain_why` names the stale room. **Lead spot-check
   confirmed both anchors.** Decision: carry the refined `RoomClass` into both.
2. **MEDIUM — default plan not executable.** Default questionnaire is OpenBack and
   `dtf_mode_for` auto-selects `DtfMode::StandaloneBaked` for OpenBack/IEM (:624-627),
   but that bake needs a caller-supplied `Regime2Config.base_target_df_db`
   (sofa.rs:4004-4009) and `PlanStep::HrtfBake` carries no curve. This contradicts
   wave-G decision 3 ("StandaloneBaked gated until the KB5000/DF_711 target ships").
   Decision: default/auto → `DownstreamKb5000`; StandaloneBaked only on explicit
   override with a target.
3. **MEDIUM — no executable default fixture.** Installed corpus is
   `~/.cache/abras-papers/validation/hutubs/pp1_HRIRs_measured{,_uncompressed}.sofa`
   only; no pp52, and `builtin_measurement_candidates` (room/estimate.rs:503) offers
   only `hutubs/pp52`. `plan_steps` correctly fails `MissingHrtfFixture`, so the default
   Easy Mode plan cannot run on this machine. Decision: prefer pp52 when installed,
   else resolve the installed HUTUBS subject with an explicit `why`; the picker lists
   the installed set.
4. **MEDIUM — scan artifact paths contradict.** `PlanStep::Scan{capture_dir}` takes the
   user's input dir, `outputs()` declares `ScanCapture(work.scan_capture())`, and
   `HrtfBake.source` stores the input dir while its declared input is the scan output
   (:1008/:1225/:1417); `ScanAvailability::Scanned` doc is backwards versus the H2 plan.
   Decision: unify on the scan output artifact; doc the input dir as a parameter.
- **LOW (11):** purity claim vs `is_file` (:8-11 vs :981-983), CWD-relative preflight
  with root=None, `room_measurement` provenance row missing the value, needless
  `T: Clone` bound, `PlanStep::Ready` dispatched as an executor entry point, Verify
  declaring a ProfileBundle input, ProfileBundle file-vs-dir contract, non-
  `#[non_exhaustive]` Questionnaire, unvalidated `HutubsPick{subject}` path join,
  duplicated sabotage helpers, unreachable Anechoic rationale arm.

**Dispatch:** closure-fix fixes 1-4 + the LOW batch in `easy_mode.rs` (after or beside
`easy_ui.rs`); room-bass adds installed-subject discovery/candidates in
`room/estimate.rs` after R7; gate-sweep's next read-only task is the `abras-config/1`
API audit, then the Atmos container fix. Note: workspace `cargo fmt --all --check` is
red only in other lanes' mid-edit files (meter.rs 5, gui/main.rs 2, settings.rs 5,
widgets.rs 6 diffs); easy_mode.rs itself is clean — freeze gate waits for the tree.

## PRIORITY — GUI feature parity with CLI/source; TrueHD/Atmos objects in the queue — 2026-12-02 08:0x

Operator (verbatim): "i mean using the gui. if i drop all my mka truehd files … like
this. will it extract truehd objects?"; screenshots show a 384-file `.mka` queue,
10 at once, output 24-bit FLAC; then "add that to roadmap as priority" and "gui must
achieve full feature compatibility with source\cli".

**Measured answer: no, not today.** The GUI queue renders through
`pipeline::plan_file`/`render_file` (gui/main.rs:7584/8364), which shells to ffmpeg and
receives the decoded 5.1/7.1 bed; TrueHD Atmos OAMD objects and height metadata are
never requested, so overhead objects are discarded. `crates/abras-gui/Cargo.toml` links
only `abras-core` — no `abras-bridge`, no OAMD reference anywhere in the GUI. The CLI
object→HOA7 renderer itself works only on a raw elementary stream today
(`--bridge-render --bridge-mode hoa7`: 15 objects / 96.607 s on `Hatchet.thd`); `.mka`
and `.mkv` ingest is broken and is Wave H's active fix. A 384-file `.mka` drop therefore
renders bed-only binaural today.

**Priority program — GUI parity with source/CLI.** Definition: every CLI mode/flag and
every source feature has a GUI control or automatic queue behavior, producing the same
numbers. Areas for the matrix (audit, not assumption): Atmos/bridge decode-render modes
(hoa7 + 7.1.4/9.1.6 bed), XTC speakers mode, container/input formats, EQ + ensemble +
online databases, scan/easy mode, config save/load, MCP, profiles/bake, meters/limiter,
mastering/TP, upmix/HOA, resample/output, CUDA toggles, batch/queue behavior.

**Phase A — library seam (pipewire-hooks).** Add a GUI-consumable library
(`abras-atmos` crate or equivalent, depending on core + bridge; no cycle): decode a
container → PCM bed + OAMD events, render order-7 HOA binaural (and 7.1.4/9.1.6 bed);
the CLI bridge paths delegate to it. Must select the truehd stream (gate-sweep baseline:
`Charles_DV7.mkv` truehd at stream index 1, flac at index 2), never read the whole
container, clean temps, and prove parity 115,890 frames / 74,169,600 interleaved
samples / 3,018 OAMD / 96.575 s on `Hatchet.mka`, with the truncation sabotage red.

**Phase B — GUI queue (scan-cli).** Detect TrueHD/Atmos containers in the queue, call
the seam in-process (no CLI spawn from the GUI; offline render may link the library),
render objects binaurally, then run the existing trim/DC/limiter/encoder chain; expose
a visible "Atmos objects" state per file and a render-mode control. Acceptance: dropping
the operator's 384 `.mka` set extracts OAMD objects per file (non-zero object count in
the per-file log) and writes HOA7 binaural output — parity matrix has no unimplemented
CLI-only rows.

**gate-sweep:** produce the read-only CLI↔GUI parity matrix now (from `abras --help`,
`target/agent-logs/master-setup/cli-help.txt`, and the GUI control surface), ranked by
user-visible gap; then run the queued Atmos-ingest audit when the fix lands.

**Also recorded:** bem-fmm full regression gate green — `cargo test -p abras-core --lib`
1067 passed / 0 failed / 19 ignored EXIT 0 (969.32 s), `cargo test -p abras-cli` 207/0/0
EXIT 0, `cargo check --workspace --all-targets` EXIT 0 (14.25 s);
`target/agent-logs/bem-fmm/full-20261202/`. scan-realdata `abras-config/1` API final:
`CONFIG_SCHEMA` :48, `save_config(&self, &Path)` :2214, `load_config(&Path, base_dir)`
:2321, atomic same-dir temp+rename, foreign schema/type/range refusals, unknown keys
ignored; tests written, run blocked only by room-bass's in-flight `widgets.rs` test
compile errors; sabotage `ABRAS_SABOTAGE_CONFIG_SKIP_RESTORE`. scan-cli can wire the
Save/Load buttons against this API now.

### Operator constraint — Atmos renderer must be lossless / non-coloring before the pipeline — 08:1x

Operator (verbatim): "if possible atmos renderer should be as lossless\non coloring as
possible (before it hits our pipeline0". Ruling for the Wave H seam and the GUI queue:
the Atmos decode/extract stage must be transparent — preserve the OAMD object
positions, sizes and gains exactly as decoded; unity bed gains; no normalization, no
loudness matching, no limiter, no EQ, no HRTF/binaural coloration, no resampling and no
extra quantization before the shared pipeline. Output a canonical float64 object/HOA
bus (existing `hoa.rs` SN3D/N3D conventions) plus the untouched bed so the caller's
HRTF/room/mastering chain is the only thing that colors the signal. Any binaural
convenience decode stays a separate, explicit post-pipeline step (the CLI `hoa7`
binaural mode can remain, but the library seam must expose the pre-HRTF bus). Tests
must pin gain/position transparency (object moved by a known OAMD event must appear at
that direction/gain in the HOA bus within numeric tolerance) and the sabotage leg
(inject a normalization or HRTF color → red).

### Lane report — scan-cli: R3/R5/R4 landed, Easy seam blocked

- **R3 EQ tab:** `Tab::Eq` (:158, label :172, dispatch :1825, hover :1745); `tab_eq`
  :5336 hosts the untouched `tab_ir` :5358 and `tab_hpft` :5534 under collapsing headers
  "IR calibration" / "Headphone compensation"; no bodies deleted. Test
  `the_eq_tab_hosts_ir_and_headphone_in_one_page` :9184; green EXIT 0, sabotage
  (Headphone hosting removed) EXIT 101, restored green.
- **R5 limiter law:** `LIMITER_LAW_MIN_DB=-24` :8238, `LIMITER_LAW_MAX_DB=+12` :8239,
  `limiter_law_points` :8248 (0.5 dB grid, min(x, ceiling), unity/guard lines),
  `limiter_law_plot` :8269; test `the_limiter_law_plot_reaches_past_zero_dbfs` :9276;
  green, sabotage (range reverted to 0 dB) EXIT 101, restored green.
- **R4 Save/Load:** real API wired at :1782 (`save_config`) and :1805
  (`load_config_file` :7347, preserves session-only out_dir/threads, resyncs text
  mirrors); buttons inert while `runner.is_running()`; test :9420; sabotage red,
  restored byte-identical.
- **R4 MCP:** `mcp_window` :5816 + `mcp_refresh` :5897 (`probe::which` :5898, no
  spawn), command/client JSON with Copy via `ctx.copy_text`; test :9353; sabotage
  (unquoted repo path) EXIT 101, restored green. Deviation accepted: `mcp_quote`/
  `mcp_command_line` live in main.rs because settings.rs is another lane; one
  implementation can move later.
- Gates: full abras-gui suite 192 + 30 playback + 1 fixture EXIT 0; clippy
  `-p abras-gui --all-targets` zero warnings; main.rs rustfmt-clean. Evidence
  `target/agent-logs/scan-cli/gui-eq/`, `gui-mcp/`.
- **Blocked:** R4 Easy-mode seam needs `easy_ui.rs`, which does not exist yet; closure-fix
  owns it (fixing the easy_mode audit findings first). Three wiring edits are ready the
  moment it lands: `mod easy_ui;`, App field init, top-bar button + `show(...)`.
- HeSuVi check confirmed misfiled: GUI main.rs has zero hesuvi/latency references;
  `linear_phase_latency_ms` lives only in `abras-cli/src/main.rs` (gate-sweep's lane).

### Lane report — spec-audit: R3 ensemble + database selector (premise corrections)

`hptf_ui.rs` +708/-10; doc `docs/handoffs/gui-eq-databases-2026-12-02.md`. Added under
EQ → Headphone compensation → Preset: "Measurement ensemble" with a DatabaseSource
ComboBox, path field + Import, Average/Median/RMS selector, typed error line, collapsed
curve via the existing `draw_curve`; import parses with
`parse_measurement_ensemble_csv`, resamples onto a 480-bin 20 Hz–20 kHz log grid,
calls `analyze_ensemble`, and reports curves/rows/span/σ mean/median/max/collapsed
range; `ParametricEQ.txt` routes to the preset parser. State is plain data on
`PresetPanel::ensemble`.

Premise corrections (primary URLs in the doc): (1) "Squiglink CSV" does not exist —
the official frontend exports tab-separated, headerless `.txt`; the parser splits
comma/semicolon only, so the selector lists it as listed-but-unsupported and refuses
before reading, with conversion instructions (its "Export filters" output is
ParametricEQ.txt-compatible and routes to the preset parser). (2) "Fiik" has no
verifiable public measurement database; it appears only in the roadmap note and the
core docstring, and is not named in the UI. (3) Oratory1990 presets are PDFs; the
supported route is AutoEq's frequency,raw CSV / ParametricEQ.txt. (4) GUI stays
offline; squig.link timed out (60 s, HTTP and headless).

Evidence: lane tests 19/19, full GUI 192/192, `ABRAS_SABOTAGE_GUI_ENSEMBLE_MODE=1`
red EXIT 101 ("median bin 0 = 3.3333"), restored green; rustfmt and scoped clippy
EXIT 0. Core observations not edited: `HptfError::InvalidFrequency` says "finite and
>= 0" while the CSV parser rejects `f == 0`; `hptf.rs:1992` docstring still says
"AutoEQ / Fiik-style" — assigned back to spec-audit.

### Lane report — room-bass: R2/R5/R6 meters + rack (R7 still open)

- **R2:** `LimiterReading` carries `channels: Vec<LimiterChannel>` (pre/post TP, GR per
  render channel); legacy `[f32;2]` mirrors retained because
  `abras-relay-protocol/src/wire.rs:421` and `abras-pipewire/src/ipc.rs:1632-1644` consume
  them (`Copy` dropped; `cargo check -p abras-pipewire --all-targets` EXIT 0).
  `LimiterMeters` uses an inline atomic bank sized `dsp::SLOTS` (18) + live count: grows
  to the widest block, pads short slices with zero, `clear()` resets; fetch_max/swap
  retained, render path allocation-free and lock-free. `LimiterDisplay` is
  `Vec<PpmFollower>`, folds `max_reduction_db` over every channel (was ch 0/1 only).
- **R6:** added `peak_input_db`/`peak_output_db` latches — persistent output-peak line
  (red when over ceiling) and red cap while any output peak is over; `reset()` clears.
  Rack LEDs previously fell at 8.57 dB/s, so the red record vanished; the meter window
  itself was already peak-of-window (`publish_limiter` per block + flush). No upstream
  last-block defect found.
- **R5:** rack already maps −36…+6 dB with no 0 dB clamp and `level_fraction` maps >1
  linear; the operator's 0 dB cap was the limiter-law plot, fixed by scan-cli.
- Rack: `limiter_rack` signature unchanged; `RackGeometry` Vec lanes (one in/out per
  channel + max-GR), labels 2/6/8/12/16 from `mask`/`dsp` `Slot::ALL_18` order.
- **Upstream R2 gap (routed):** the limiter is constructed stereo at `pipeline.rs:488`,
  `PreviewChain::process` :510/:697, and `abras-pipewire/src/run.rs:1862`, so the rack
  cannot show >2 lanes until the pipeline builds the limiter over the render layout.
  Assigned to room-bass as its next core task.
- Evidence (EXIT 0 unless noted): meter 18/18, widgets 29/29, core limiter 38/38,
  pipeline tap 1/1, playback telemetry 1/1, pipewire relay meter 1/1; sabotage red
  EXIT 101: `ABRAS_SABOTAGE_LIMITER_LAST_BLOCK`, `_STEREO_ONLY`,
  `_DISPLAY_LAST_FRAME`, `_RACK_ZERO_TOP`; clippy core/gui `-D warnings`, rustfmt.
  Logs `target/agent-logs/room-bass/gui-limiter/`.
- **R7 verified NOT done:** `widgets.rs:169` still centers `row_left`, and :421-509
  still paints the framed phase mini-window. Reassigned as room-bass's top priority.

**Dispatch update:** room-bass → R7 first, then N-channel limiter construction, then the
installed-HUTUBS candidate picker; spec-audit → fix the two hptf doc/error mismatches
and add verified tab-separated squig.link import support with fixture + sabotage;
scan-cli → GUI Atmos detection scaffold (App-local); closure-fix → easy_mode audit
fixes then easy_ui; gate-sweep → CLI↔GUI parity matrix (then Atmos audit); pipewire-hooks
→ `abras-atmos` lossless seam; bem-fmm → XTC.

### Lane report — scan-cli: easy_ui wired; R3/R4/R5 closed; seams still absent

- `mod easy_ui;` at main.rs:27; `App` owns `easy_ui: easy_ui::EasyUi`; top-bar
  "Easy mode…" :1031-1037 toggles `open`; `windows()` draws
  `self.easy_ui.show(ctx, &mut self.settings)` :5822. Test
  `the_easy_mode_button_opens_the_wizard_module` :9487 pins all four; green EXIT 0,
  sabotage (draw call removed) red EXIT 101, restored diff-identical.
- Surface delta vs the wiring doc: the landed `EasyUi` exposes `Default`, `pub open`,
  `show(ctx, settings)`; it has no `new/open()/is_open()` and no `running` parameter,
  and its title is "Easy mode — guided profile". scan-cli wired the actual surface;
  render/bake gating is not passed from main.rs. Routed to closure-fix (owner) to either
  add the `running` gate or confirm internal gating.
- Gates: full GUI suite 208 passed + 30 playback + 1 fixture EXIT 0
  (`gui-easy/full-suite-with-easy.log`); `clippy -p abras-gui --all-targets` EXIT 0
  (6 warnings in easy_ui.rs, closure-fix lane); main.rs rustfmt-clean.
- Blocked on seams, re-checked on disk: `abras-core/src/xtc.rs` does not exist (bem-fmm
  starting); no `abras-atmos` library/object API (pipewire-hooks starting). Nothing wired
  by invention — correct.
- room-bass has started R7 in widgets.rs (`PHASE_TEXT_W`, `phase_text_x`,
  `phase_always_sabotage` constants appeared; transient dead-code until wired).

### Lane report — room-bass: R7 complete; GUI test target compiles

- `row_left = inner.left()` now; the centring path exists only under
  `ABRAS_SABOTAGE_METER_CENTRED_ROW=1` (widgets.rs:135-140). The framed phase
  mini-window is gone: a plain "phase" caption + signed value sits on the
  channel-label row right of the meter row (:478-507), dropped when the card is too
  narrow; `ABRAS_SABOTAGE_PHASE_ALWAYS=1` forces it (:149-154). Correlation colour law
  and `meters.correlation()` untouched.
- Evidence: widgets 32 passed (`r7-widgets-green.log`); sabotage red EXIT 101 with
  named assertions (`r7-sabotage-centred.log` "row starts at 289";
  `r7-sabotage-phase.log` left==right); clippy `-D warnings` EXIT 0; rustfmt EXIT 0;
  `cargo test -p abras-gui --bin abras-gui --no-run` EXIT 0 (`r7-compile.log`) — my
  earlier compile report was stale; scan-realdata's config tests are unblocked (relayed).
- **Priority correction:** room-bass started the HUTUBS picker addendum; the N-channel
  limiter construction (`pipeline.rs:488`, `PreviewChain` :510/:697, pipewire
  `run.rs:1862`) is the real R2 acceptance and must come first; picker after.

### Lane report — closure-fix: easy_ui complete (lead-verified); easy_mode fixes still open

- `crates/abras-gui/src/easy_ui.rs` (new, untracked): 9-page wizard
  Welcome→Headphone→Content→Scan→Room→MeasuredIr→Platform→Review→Run, review rows 1:1
  with `PlanStep`, `GuiExecutor` implementing `easy_mode::Executor` on one worker,
  `ToolRunner`/`InProcessBackend` seams with fakes (tests never spawn binaries), typed
  error surfaces, cancel token + child kill → Cancelled, artifacts through `WorkDir`
  with existence/format checks, DTF gate (`StandaloneBaked` unoffered with reason),
  room vocabulary limited to easy_mode's three presets, profile via
  `Settings::profile_json`, Verify copy corrected.
- Lead verification: `cargo test -p abras-gui --bin abras-gui easy_ui::` →
  **18 passed / 0 failed** (201 filtered); sabotage logs EXIT 101 with the intended
  assertions (`SKIP_VALIDATE`, `SWALLOW_STEP_ERROR`, `ARTIFACT`); clippy
  `-p abras-gui --all-targets` EXIT 0; rustfmt clean. Wiring already landed by
  scan-cli (`mod` :27, field/init, button, `show(ctx, &mut settings)`).
- **Outstanding (verified on disk):** the easy_mode.rs audit fixes are NOT in —
  `dtf_mode_for` still returns `StandaloneBaked` for OpenBack/Iem (:626),
  `renderer_chain_for(q.content, q.room)` still uses the unrefined room (:885), and
  `RoomSynthesis{room: q.room}` (:1426) still carries the questionnaire room. The
  wizard-side gate does not fix the core default plan. Reassigned to closure-fix with
  the lead decisions; the `running` gate signature remains its call.

### Lane report — pipewire-hooks: Matroska TrueHD ingest complete; GUI seam must be pre-HRTF

- CLI (`abras-cli/src/main.rs`): Matroska detection (EBML magic or `.mka`/`.mkv`), ffprobe
  selection of the first truehd/mlp audio-relative index (typed `NoObjectStream` naming
  actual codecs), ffmpeg demux `-map 0:a:<i> -vn -sn -dn -c copy -f truehd` to a unique
  temp in the output dir with a `Drop` guard, streaming 64 KiB decode (no whole-file
  read), `"demux"` in every report. `ABRAS_SABOTAGE_ATMOS_TRUNCATE=1` adds `-t 1`.
  New `abras-cli/tests/atmos_container.rs` parity test + ignored 2.8 GB movie test.
- Lead-verified evidence (`target/agent-logs/pipewire-hooks/atmos/`): `.mka` →
  `0:a:0` truehd, 63,595,218 B elementary, **115,890 frames / 74,169,600 samples /
  3,018 OAMD**, WAV SHA-256 identical to the raw-`.thd` baseline; hoa7 15 objects /
  96.607 s / 27,822,860 B. `.mkv` (2.8 GB) → truehd `0:a:0`, 240,302,416 B elementary,
  **381,782 frames / 244,340,480 samples / 9,943 OAMD**, exit 0 (37.68 s). flac-only
  container → exit 2 with a typed refusal and empty output dir. Sabotage parity red
  EXIT 101 (1,201 frames), restored green (20.67 s). CLI bin 99 passed; bridge_render
  7/7, hoa_binaural_cli 4/4; clippy/rustfmt clean.
- **Seam decision:** child-process call to `abras` is accepted — the loader invariant is
  real (`abras-cli/Cargo.toml:22-24`: only the CLI may depend on the loader; dependency
  test in `abras-bridge/tests/loader.rs`). But the GUI feed must honor the operator's
  lossless/non-coloring rule: the documented `--bridge-mode hoa7` decodes binaurally
  with the snowman HRTF, which colors before the GUI pipeline. A new `hoa7-bus` mode
  writes the 16-channel order-7 HOA bus (32-bit float WAV via `wav::write_f32_fact`)
  with no HRTF/normalization/limiter/EQ; the GUI decodes HOA with its own SOFA/room/
  mastering chain. Doc `docs/handoffs/gui-atmos-hoa7-2026-12-02.md` must be updated
  accordingly.

### Task closure — scan-realdata: abras-config/1 green

`cargo test -p abras-gui --bin abras-gui config_` 7 passed EXIT 0
(`tests-green.log`); `ABRAS_SABOTAGE_CONFIG_SKIP_RESTORE=1` fails EXIT 101
(4096 vs 8192, settings.rs:6066) then restored green; clippy `-p abras-gui
--all-targets -- -D warnings` EXIT 0 (11.47 s); rustfmt EXIT 0. API final:
`CONFIG_SCHEMA` :48, `save_config` :2214, `load_config` :2321, `apply_config_json`
:2330, atomic `write_config_json` :3625; profile sections reused through
`profile_json`/`apply_profile_json`; unknown keys ignored; paths resolve against
`base_dir`. Save/Load buttons wired and the wiring test passes. Slice closed; lane idle.

### Report — gate-sweep: CLI↔GUI parity matrix; gaps + dispatch

`docs/handoffs/gui-cli-parity-2026-12-02.md` (189 lines, read-only). Headline: both front
ends build the same `RenderCfg`/`BatchCfg`, so every engine/Plus/room/head/mastering/
limiter/TP/upmix/HOA/resample/IR/CUDA/block/order/stream flag has a bound GUI control.
Real gaps, ranked:
1. Bridge object decode/render is CLI-only. The GUI already has `probe_truehd` :489,
   `AtmosMark`, the disabled "Atmos objects → HOA7 (lossless)" button :1820,
   `ATMOS_OBJECTS_LIBRARY=false` :555, `atmos_route` no-silent-fallback :565/:7772 and
   tests :9812-9904 — only the seam is missing (waiting on `hoa7-bus`).
2. HeSuVi/APO export (`--hesuvi-out`, `--hesuvi-rate`) has zero GUI hits; core APIs
   exist (`HeSuViHrirSet::from_sofa/export/write_wav`, `ApoConfig::hesuvi/render/write`).
3. Standalone BEM SOFA export (`--sofa-out`) CLI-only; core APIs exist
   (`sofa::synthesize_bem_hrirs` :3464, `write_sofa_file` :3392).
4. `--monitor/--device/--list-devices` have no GUI equivalent; GUI Playback/Live Test go
   through `abras-pipewire` — record as GUI-equivalent, not a gap to duplicate.
5. Profile bundles folder-scoped in the GUI (PARTIAL); assess against `abras-config/1`.
XTC is in neither front end yet (bem-fmm building). GUI-only: Easy wizard, scan page,
Bake/Profiles, MCP panel, A/B, daemon playback, `abras-config/1`. Matrix pointers pinned
to main.rs sha f40cab53 / settings.rs 66bbe47c; main.rs moved to b702cb5f during the
audit — re-anchor on function names.

**Dispatch:** scan-realdata → new `crates/abras-gui/src/export_ui.rs` (persistent Export
window: HeSuVi WAV, APO config, BEM SOFA; core APIs only; worker thread; typed errors;
tests + sabotage; no main.rs edits) so parity gaps 2-3 close without main.rs contention;
scan-cli → wire `easy_ui.set_running(runner.is_running())` and the export module's
`mod` + window call when delivered, hold Atmos wiring until `hoa7-bus`; gate-sweep →
run the Atmos-ingest audit now (fix landed) and update matrix rows 4-5 as above.
