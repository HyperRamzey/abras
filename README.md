# ABRAS — Amazing Binaural Renderer And Scanner

ABRAS is an open-source 3D audio engine for Linux: it scans your ears, personalizes a
binaural renderer from the scan, and renders multichannel or object-based audio to
headphones through a measured or synthetic head-related transfer function (HRTF). One
`f64` pipeline carries a file from decode to encode, and the command line, GUI, PipeWire
daemon and MCP server all bind to the same core, so they cannot disagree about a render.

ABRAS is licensed under the GNU Affero General Public License v3.0 only
(`AGPL-3.0-only`). A commercial license is available for parties that cannot meet the AGPL;
see `LICENSE`, `LICENSE-COMMERCIAL.md`, `LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md` and
`NOTICE`.

Version `0.5.0-beta.1` (2026-12-05). Linux x86-64; CUDA is optional behind
`--features cuda`; every GPU stage has a CPU counterpart that is the reference — bit-exact
where the arithmetic allows, otherwise within a measured tolerance (the end-to-end room
render stays within 2.502e-4) — and the parity contract
is bidirectional: every CPU DSP stage is required to get a GPU equivalent written for
massive parallelism and bit-exact against the CPU reference where the arithmetic allows.

## What it does

| mode | for | what it does |
| --- | --- | --- |
| **Plus** | any headphones, no scan | universal physical binauralizer: Brown–Duda head shadow, Woodworth ITD, causal LR4 bass-mono, 1-ERB diffuse-field equalization, BS.1116 early reflections, optional FDN / Slepian / warped-decorrelation variants; anechoic unless a room is selected |
| **3D** | maximum realism with your own head | Plus with a measured AES69 SOFA set (e.g. a HUTUBS subject) or an FMM-BEM mesh built from your ear scan; the measured set supplies the direct HRIRs and the room MagLS decoder |
| **XTC** | two loudspeakers | crosstalk cancellation (`--xtc`) with OSD + LR4 bass bypass and span/distance/regularization controls, exposed in both the CLI and the GUI (XTC tab and the Easy-Mode listening page) |

Input formats: 5.1, 7.1, 7.1.4 and 9.1.6 channel layouts. Object-based containers
(TrueHD/Atmos, DTS, IAMF) are demuxed bit-exact through the orender bridge and panned onto
the 7.1.4 speaker bed by default (`--bridge-render` defaults to `--bridge-mode bed
--bridge-layout 7.1.4`, 12 speakers, no upmix and no HOA intermediate); `9.1.6` is
accepted; with `--bridge-layout 9.1.6` all 16 channels sit at orender's `9.1.6.yaml`
coordinates, reproduced exactly (16/16, no angular substitution), with the four
orender-only names (`FWL`/`FWR`/`TSL`/`TSR`) on the 22-slot table's extension slots — an
orender placement, since BS.2051-3 defines no 9.1.6 system — while `--upmix-layout 9.1.6`
is the WFX 9.1.6 set (`FLC`/`FRC`/`TFC`/`TBC`). The HOA7 binaural decode and
the 64-channel order-7 bus stay available as CLI modes. Stereo music can be upmixed to
7.1.4 / 9.1.6 / HOA7 through the PCA+ASE upmixer (exact-ITU uses He's exact residual; the
legacy and immersive paths use the documented quadrature variant). `--stream <N>` selects
the 0-based audio stream in a multi-stream container.

`--input-ambisonic` decodes a 64-channel order-7 ACN/N3D bus (the `--bridge-mode
hoa7-bus` output) to binaural through the selected head, or with a room to the 7.1.4/9.1.6
bed; `--ambisonic-routing auto|hoa7|bed-auto` selects the decode and refuses combinations
that would silently render anechoic. `--masked-magls` builds the room MagLS decoder with
the paper notch mask instead of the production mask (requires `--sofa`), in the CLI and
in the daemon. `--exact-ntt` runs the Plus FIR/UPOLA convolution strictly inside the
64-bit Goldilocks prime field via radix-2 NTT (no intermediate rounding), the kernel whose
Lean proofs the verification gate checks; the same switch is a checkbox in the GUI's Plus
controls.

The current head can be exported as a HeSuVi 14-channel WAV plus an Equalizer APO
`config.txt` (`--hesuvi-out <DIR>`, which writes both), or as a BEM SOFA (`--sofa-out`).

Batch and folder renders: `abras` takes files and/or folders (folders are scanned
recursively; `-o <DIR>` mirrors the input tree, otherwise each output is written beside
its input). `-f flac` or `-f wav`, `--level` (FLAC compression 0–12), `--depth`
(16/24/32/f32/f64; FLAC takes 16 or 24 only) and `-j <N>` (files rendered in parallel,
DSP single-threaded per file).

`--ir <wav>` convolves a mono headphone/room calibration impulse into every input channel
before the downmix (`--ir-norm`, `--ir-wet`, `--ir-dry`, `--ir-length`, `--ir-gtype`,
`--ir-minp`, `--ir-maxp`); the GUI's EQ page exposes the same calibration alongside the
headphone-compensation panel.

```text
multichannel / object file ──ffmpeg decode──► f64 samples ──► renderer (f64) ──► trim / DC / limiter ──► FLAC or WAV
 .wav .flac .mka .mkv .mp4 …                 (optional resample)   Plus or 3D          measured ceiling
```

## Personalization in four steps

1. **Photograph both ears** with an ordinary bank card or a printed AprilTag. `abras-scan`
   uses the ISO/IEC 7810 ID-1 card (85.60 × 53.98 mm) or the tag as a millimetre ruler,
   scrubs the card number in memory, and uses the burst's IMU/OIS track. `--dng` accepts a
   DNG, JPEG or PNG (multi-view via repeated flags or a directory); EXIF intrinsics come
   from the DNG SubIFD, a JPEG APP1 segment or a PNG `eXIf` chunk. Anchors include
   horizontal/vertical ID-1 cards, `apriltag3`, `charuco` (`--anchor-mm`) and a four-click
   `--card-corners` seed for the sub-pixel edge snapper.
2. **Match laboratory ears.** Head circumference and head width are ranked against the
   HUTUBS anthropometric table (94 real listeners; the dummy IDs are excluded); the closest
   measured ears are printed and exported, and the interaural delay is rescaled to your
   effective head radius. The eleven per-ear landmarks seed the ear graft, not the ranking.
   `--match-hutubs` ranks the HUTUBS listeners; `--sofa-out` writes the top match as an
   ITD-customized AES69 SOFA and `--sofa-out-dir` writes the top `--top-k` SOFA files for
   external A/B (the GUI Live Test lists JSON profiles, not SOFA).
   `--max-edge-mm`, `--remesh-max-faces` and `--grid-res` control the acoustic remesh, which
   returns an explicit error rather than silently shipping an under-resolved mesh.
3. **Tune with A/B clicks.** The BALD active-learning tuner picks each next pair by maximum
   expected information gain and converges the principal ear components from measured HRTF
   data; the separate measured-HpTF canal tuner refines the canal-peak resonance. Live A/B
   playback, the ABX trials and the mic-free trials play through `abras-pipewire`: Easy
   Mode starts a fresh work-root daemon with the active profile bundle when live playback
   is opted in; the other panels reuse the audio host if it is serving and otherwise start
   it on demand with the last requested bundle (none by default), refusing with a typed
   error only when no control socket is configured or the host fails to start. The
   high-frequency processing values feed the HpTF bake through the Regime-2 path. Blind ABX
   runs randomized A/B/X trials with an exact one-tailed p-value and a signed, hash-chained
   trial log; the identity of X stays hidden until the answer is recorded. Hear-to-Hear is a
   Bayesian active-personalization loop that chooses each next pair by expected information
   gain and reports a running confidence; it converges in roughly 10–15 clicks and has no
   fixed trial bound.
4. **Optional:** an FMM-BEM solve of your own ear/head mesh produces a personal `.sofa`;
   `--left-burst`/`--right-burst` graft each ear's scan onto a shared skull using the 11
   landmark seed files and the three HUTUBS head dimensions, producing a watertight two-ear
   mesh from separate bursts.

The CLI exposes the whole HpTF bake: `--hptf-bake` with target families and operator knots
(`--df-target`, `--target-preset`, `--target-base`, `--target-family`, `--target-bass`,
`--target-mid`, `--target-tilt`), the ISO 226 policy (`--target-policy`,
`--iso226-playback-phon`, `--iso226-reference-phon`), FEC priors (`--fec-prior`,
`--fec-uncertainty`), regularization and canal gain, PEQ export (`--peq-out`,
`--peq-bands`, `--peq-bank-out`), the stand→ear transfer (`--stand-to-ear` and its
canal/probe/source knobs), A/B sets (`--hptf-ab-dir`) and a downstream target bridge
(`--downstream-eq`). The HpTF panel holds the measurement ensemble, the AutoEq catalogue
and Squiglink database (one rig per ensemble), the final built-EQ preview, the preset
loader, the canal-peak tuner, the mic-free Wave I-3 tuner with equal-loudness band
calibration and per-band L/R Center-Lock, the multi-seating capsule wizard, headphone
compensation, measured-HRTF personalization, the Regime-2 bake and its live bake status,
and stand→ear conversion. The BEM-motivated high-frequency panel's processing values feed the
Regime-2 bake through its processing plan; the measured-subject list is a viewer — applying a
subject as the head is the separate profile action.

## Room and mastering

The hybrid room combines FDTD low band, image-source reflections and a deterministic
ray-traced late field, with eleven shoebox presets (six concert halls: Musikverein, Boston,
Concertgebouw, Wigmore, Carnegie, Stadtcasino; the Control Room preset is the BS.1116
6 × 5 × 3 m geometry), a ten-band 31.5 Hz–16 kHz wall absorption model, Preview/Production
quality, ISO 9613-1/Cramer atmosphere, non-uniform partitioned (NUPOLA) convolution and a
SHA-256 kernel cache. The mastering stage applies the delivered ceiling, opt-in DC removal
and a Luff limiter; loudness and true-peak meters follow BS.1770-5 and the ITU 12-tap/4-phase
true-peak definition. `--assess` runs a non-intrusive Klippel/King–Agerkvist
electro-mechanical-thermal monitor and reports excursion, voice-coil ΔT and THD without
changing samples.

Optional enhancement stages, each independently switchable on the Mastering tab and the
CLI: `--vbe` (zero-latency virtual bass), `--vbass` (psychoacoustic virtual bass),
`--detail` (transient/detail restoration), `--unmask` (auditory-model unmasking EQ,
ISO 532-2/-3) and `--retinex` (multi-scale micro-detail). The upmixer's STN assist is on
by default (`--upmix-no-stn-assist` disables it).

The limiter's `--limit-style transparent` is the bit-exact linear-ramp default; `punchy`
selects the Luff C¹ two-stage lookahead with a log-domain slow stage and an optional ADAA2
soft clipper (`--limit-clip-db`). `--link-transient`, `--link-release` and `--limit-ratio`
set channel linking and the oversampling ratio. Resampling runs before the downmix
(`-r`/`--rate`, libsoxr); `--precision`, `--dither`, `--resample-dither`,
`--resample-depth` and `--cheby` control precision, output quantization and the
Chebyshev-windowed filter. `--room-json <FILE>` loads a custom shoebox/room description
instead of a preset, and `--head-mesh <OBJ>` uses a scanned mesh as the head; both are
also accepted by the `abras-pipewire` daemon.

## Crates

| crate | purpose |
| --- | --- |
| `abras-core` | the engine: DSP, Plus/3D renderers, room (FDTD/ray/FDN/UPOLA), scan (DNG/SfM/TSDF/winding/BEM), upmix, mastering, metering, pipeline and batch |
| `abras-cli` | bins `abras` (render), `abras-scan` (photogrammetry) and `abras-mcp` (MCP server) |
| `abras-gui` | the eframe window; playback only through the daemon's IPC socket — no cpal/ALSA |
| `abras-daemon-core` | backend-agnostic daemon half: control/PCM protocol, relay ring, meters, queues, reconnect state machine, local (Unix socket / Windows named-pipe) transport |
| `abras-pipewire` | PipeWire Audio/Sink daemon: BS.775-weighted dry downmix, wet/dry A/B, control socket |
| `abras-bridge` + `bridge_api` | loader for installed Omniphony/harletty bridge plugins and the declaration-only API mirror |
| `abras-relay-protocol` | relay wire contract v2: control messages, 28-byte frame header, PPM Type II law, Unix and Windows named-pipe transports |
| `abras-relay-plugin` | shared plugin core hosting the relay for DAW inserts |
| `abras-relay-vst3`, `abras-relay-clap` | VST3 and CLAP cdylib shells (the VST3 entry points are `target_os`-gated: Linux `ModuleEntry`/`ModuleExit`, Windows `InitDll`/`ExitDll`; the CLAP `clap_entry` is platform-neutral; no macOS artifact is built) |
| `abras-pan` | dependency-free VBAP panner onto 7.1.4 / 9.1.6 arrays |
| `abras-spatial` | object-audio (OAMD) demux, 64-channel bus and HOA7 seam |
| `abras-cuda` | zero-FMA `.cu` kernels behind `--features cuda`, with a `nvcc --fmad=false` PTX/SASS auditor |
| `abras-verify` | CPU/GPU parity, zero-FMA disassembly, acoustics, cochlea, NTT/BEM, scan, mastering and CUDA audit harness |
| `abras-verified-core` | hax/Aeneas-extracted Rust and Lean proofs with a source-parity gate |
| `abras-wasapi` | Windows WASAPI daemon (`abras-wasapi-daemon`): COM device I/O, event-driven period pump, loopback capture, device-change notifications, differing-rate resampling with drift correction |
| `abras-track-android` | Android head-tracking client (Phase 3 pose pipeline behind the opt-in `pose.enabled` gate; HFHPE weights not shipped; not a Cargo member) |

## Build

Requirements: Rust nightly (rust-version 1.102 is the floor; edition `future` — the nightly
staging edition; rustc
has no literal 2027 edition), resolver 3, `cargo-features = ["unstable-editions"]` in every
workspace manifest, a C toolchain for native dependencies,
and `ffmpeg` installed separately (ABRAS spawns the `ffmpeg` executable; it does not link
ffmpeg libraries). On Linux the workspace also needs the PipeWire/SPA headers
(`libpipewire-0.3-dev`, `libspa-0.2-dev`; `abras-pipewire` compiles even with
`--no-daemon`), the ALSA headers (`libasound2-dev`), and the
X11/Wayland/EGL development packages eframe needs for `abras-gui`. `rust-toolchain.toml`
floats on the nightly channel, and the build and release scripts (including
`master-setup.sh`) call `scripts/toolchain-update.sh` (`rustup update nightly`) before a
build, so those paths pick up a newer nightly when one exists; CI installs the same
channel fresh per run. `rustfmt` uses style edition 2027, and `abras-verified-core` is a
standalone workspace pinned at edition 2021 for the hax/Charon pipeline. CUDA is optional
and requires the NVIDIA CUDA Toolkit; the toolkit is not redistributed with ABRAS.

```sh
cargo build --locked --release
cargo build --locked --release -p abras-cli --bins
cargo build --locked --release --features cuda        # optional GPU stages
```

The workspace produces `abras`, `abras-scan`, `abras-mcp`, `abras-gui`, `abras-pipewire`,
the verifier, the VST3 and CLAP cdylibs (shipped as `libabras_relay_vst3.so` /
`libabras_relay_clap.so` on Linux, `abras_relay_vst3.dll` / `abras_relay_clap.dll` on
Windows) and the Windows `abras-wasapi-daemon`. Every GPU stage has a CPU counterpart that
is the reference — per-kernel parity is exact where the arithmetic allows, and the
end-to-end `--cuda` room render stays within 2.502e-4 of the CPU render — so a machine
without CUDA runs the same program. The CPU→GPU direction is an explicit requirement
(each CPU DSP stage gets a GPU equivalent, bit-exact where feasible).

## Install

`scripts/master-setup.sh --yes` is the supported installer: it builds the workspace
binaries (`--cuda auto|on|off`; `--cuda off` forces the CPU-only path), runs
`abras-verify --require-all` as a pre-install gate, and installs the four runtime
binaries (`abras`, `abras-scan`, `abras-gui`, `abras-mcp`; five with `abras-pipewire`
unless `--no-daemon`) plus the default profile. `--no-daemon` installs without the
daemon (see Verification).
`--prefix`, `--capture`, `--only-profile` and `--dry-run` are documented in
`scripts/master-setup.sh --help`. `scripts/build-install.sh` is a partial helper that
installs only `abras`, `abras-scan` and `abras-gui`.

GPU stages require NVIDIA Turing (`sm_75`) or newer; the multi-arch SASS audit covers
`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_120` and `sm_120a`,
and Pascal (`sm_61`) and older are not targets.

## Use

```sh
abras track.mka                                # universal binaural render, output beside input
abras track.mka -o out/                        # mirror the input tree under out/
abras track.flac --sofa scan.sofa -o out/      # personalized 3D head
abras track.flac --sofa head.sofa --hesuvi-out hesuvi/  # HeSuVi WAV + APO config
abras --help                                   # full flag reference
abras-scan --help                              # photogrammetry pipeline
abras-gui                                      # desktop app
abras-pipewire                                 # playback daemon (control socket)
abras-mcp --help                               # MCP server for automation
```

`--profile-load <FILE>` restores the engine render configuration — mode, Plus settings
(including atmosphere and machine knobs), sample rate, layout and the VBE/retinex/
ambisonic-routing blocks — from an `abras-profile/2` bundle (stated values are
authoritative; a conflicting explicit flag is an error; every asset is SHA-256-checked
first). Mastering, output-format, IR, upmix and channel-order options are not part of the
profile schema and must be passed as flags. `--profile-save <FILE>` writes the same engine
configuration as a sidecar after a successful render. With the default `monitor` feature,
`abras --monitor` plays the rendered chain to an output device instead of a file
(`--device`, `--list-devices`, `--caps`; disable with `--no-default-features`); metering
uses the same tap semantics as the VST insert. `--bridge-path` plus `--bridge-probe`,
`--bridge-decode` and `--bridge-render` exercise an installed Omniphony/harletty bridge
plugin without a DAW; `--bridge-render` pans OAMD objects onto 7.1.4/9.1.6
(`--bridge-layout`) or SH-encodes them to HOA7, and `--bridge-mode hoa7-bus` writes the
pre-HRTF 64-channel bus.

`abras-gui` is nine tabs — Engine (labelled Normal or 3D), Scan, Mastering, Output, True
peak, Resample, EQ, Advanced and XTC — plus the Easy-mode, Export, Blind-ABX and MCP
windows and a live HUD. The 3D engine splits into Head & Ears, Room, Spatial, Bake,
Profiles and Live Test. A first-run chooser opens Easy mode, the full Advanced window, or
straight into live playback, and a startup dependency report names missing runtime pieces
(ffmpeg/ffprobe, the abras binary, orender plugins, the daemon, and unwritable
output/profile folders). Easy mode is a guided wizard: six questions, a reviewable plan
(scan, HRTF bake, downstream EQ, room synthesis, install, verify, live playback) and a
dry-run by default that prints the daemon command; starting a fresh work-root daemon is an
explicit opt-in. Its tuning chooses the Plus profile, room
quality and upmix per answer with one-line provenance, and candidate chains are ranked by
a deterministic preference model that combines coloration, externalization margin and the
ISO 226 target policy.

`abras-mcp` is a stdio MCP server with read-only status/plan/verify tools (`setup_status`,
`setup_plan`, `verify_status`, `daemon_status`) and, only behind `--enable-writes`, the
fifteen mutating `setup_run`, `scan_run`, `render_demo`, `daemon_start`, `daemon_stop`,
`daemon_shutdown`, `daemon_set_xtc`, `profile_create`, `sofa_export`, `hptf_bake`,
`hptf_sweep`, `hesuvi_export`, `downstream_eq`, `headphone_eq` and `peq_export` tools. `abras-pipewire` takes `--bundle`,
`--layout`, `--rate`, `--quantum`, `--node-name`, `--description`, `--target`,
`--room`/`--room-quality`/`--room-json`, `--renderer`, `--profile`, the `--sofa`/`--head-mesh`/
radius flags, `--tracking*`, `--ipc-socket`, `--limiter`, `--xtc*`, `--unmask*`, `--assess`
and `--quit-after-ms`; an explicit `--xtc*` flag that disagrees with a bundle's `engine.xtc`
is refused (identical duplicates are accepted).

ABRAS-specific environment lookups use the `ABRAS_` prefix; the standard XDG and PipeWire
variables (`XDG_*`, `PIPEWIRE_RUNTIME_DIR`) are honored too. The GUI owns no audio device;
playback goes
through the PipeWire daemon's control socket so exactly one process touches the sink.

## Verification

```sh
ABRAS_REQUIRE_FFMPEG_TESTS=1 RUSTFLAGS="" cargo test --locked --workspace --features test-support --no-fail-fast
cargo clippy --locked --workspace --all-targets --features cuda -- -D warnings
scripts/fmt-gate.sh
scripts/lean_gate.sh
scripts/plus-golden.sh --check --unit-switch
```

`scripts/fmt-gate.sh` is the formatting gate: `cargo fmt` cannot be used because
cargo-fmt rejects the unstable `edition = "future"` in `cargo metadata`, so the script
runs `rustfmt` file-by-file with `--edition 2024` while `rustfmt.toml` applies
`style_edition = "2027"`. A `#[rustfmt::skip]` mod exclusion is honored if one is
reintroduced; there is none today.

The Lean 4 gate audits **375 theorems: 286 Tier A and 89 Tier B** across the extracted
Goldilocks-field kernel proofs and the ported model theorems, with a Tier-B axiom
audit (`Classical.choice` confined to the 89 allowlisted Tier B theorems) and a
source-parity check against the extracted Rust; the gate re-checks the extracted Rust
against its pinned source, and the hax extraction of the eleven covered functions is
byte-identical to a fresh run. The 266-theorem handwritten gate runs unconditionally on its
pinned Lean 4.27 toolchain. The Plus
renderer has a tracked golden gate (`scripts/plus-golden.sh --check --unit-switch`): fixed
inputs are generated by a tracked integer-LCG generator, rendered twice, and the f64
sample-stream SHA-256 compared against `crates/abras-core/tests/fixtures/plus-golden.sha256`;
a one-byte input perturbation changes the hash and turns the check red, and
`ABRAS_SABOTAGE_PLUS_GOLDEN=1` turns the pinned-vector unit test red. Tests named
`*_contract.rs` are spec-conformance contracts. Tests that need tracked fixtures fail
loudly when the fixture is missing. External-dataset comparisons (SOFA/HUTUBS, sample
media) print an explicit skip naming the env var when it is unset, so the default suite
stays hermetic; no skip is silent. CUDA parity tests skip with a loud warning when no GPU
is present; setting `ABRAS_REQUIRE_CUDA_TESTS=1` makes a missing GPU a test failure. Tests that need ffmpeg print why they are skipping and pass by default;
`ABRAS_REQUIRE_FFMPEG_TESTS=1` (or `true`) makes every missing-ffmpeg skip a test failure.

Last frozen checkpoint (2026-12-05 build): the authoritative
`cargo clippy --workspace --all-targets --features cuda -- -D warnings` exited 0
(`GATE_EXIT=0`, 68 s) and `scripts/fmt-gate.sh` reported `253 file(s) checked, 1 skipped`
at that build. Later checkpoints are committed but not frozen; their gate
state is recorded in the project's internal working records, which are not published with
the repository. The verifier's `cuda` group ran 53 passed / 0 failed / 0 skipped
/ 2 info at checkpoint 3 (`target/agent-logs/verifier-groups/cuda-group-inventory.log`, 15:49): it audits zero-FMA SASS on nine targets (`sm_75`, `sm_80`, `sm_86`, `sm_89`,
`sm_90`, `sm_100`, `sm_103`, `sm_120`, `sm_120a`) for the true-peak, K-weighting and
limiter modules; live GPU parity is exact (0) for FDTD on a 65,610-voxel production grid ×
128 steps, the five Ozaki-II CRT GEMM precision pairs and the Goldilocks NTT, 1.96e-14 for
the Stockham FFT, and 1.59e-15 for the FMM-BEM solve. The end-to-end `--cuda` room render
stays within 2.502e-4 of the CPU render with every required stage dispatched on GPU across
3 invocations and 2 documented non-required fallback lines. `scripts/master-setup.sh --yes` gates on the verifier's
advertised group surface — `abras-verify --help` must list all 14 release groups
(`contraction asm acoustics cochlea localization blackwell ntt bem scan mastering
coloration ballistic docs cuda`), so a stub or stale build is rejected before anything is
installed — then runs the verifier as a pre-install gate (PASS, 311 log lines) before
installing `abras`, `abras-scan`, `abras-gui`, `abras-mcp` and the default profile, plus
`abras-pipewire`, the systemd user unit and the daemon start unless the daemon is disabled.
`--no-daemon` (or an existing `$XDG_CONFIG_HOME/abras/daemon-disabled` marker; default
`~/.config/abras/daemon-disabled`) runs the offline renderer only: it skips `abras-pipewire`,
the unit and the enable/start, and writes the marker so later reruns stay daemon-less.
Delete the marker to re-enable the daemon; `--no-daemon` removes an `abras-pipewire` binary
and a unit left by an earlier daemon-enabled install (their `.bak` files are kept).

## Known limitations

- **Measured-head BEM accuracy is mesh-limited; `k*h <= 3` is the gate.** The
  analytical-sphere HRTF-shape target is not a measured-head guarantee. On the HUTUBS pp1
  exact-16 kHz rows the coarse h14 mesh (max edge 13.333 mm, `k*h` 3.91) sits 12.93/11.08 dB
  from the simulation, while the regraded h8 mesh (8.000 mm, `k*h` 2.34) sits 1.56/1.83 dB
  — a level-excess cut of 11.37/9.24 dB. Dense vs ACA at 20 kHz agree to 0.0083 dB, so the
  gap is the discretised geometry, not the operator. A measured head must keep
  `k*h_max <= 3` at the highest solved subfrequency (max edge <= 10.24 mm at 16 kHz,
  <= 8.12 mm at 20.16 kHz): the `validate_hrtf` harness (`cargo run -p abras-verify --bin
  validate_hrtf -- ...`) auto-refines an over-bound mesh (reporting before/after faces,
  edge and `k*h`) or refuses with the typed `BemMeshRefusal::MeasuredHeadUnderResolved`;
  `--no-mesh-refine` requests the refusal
  (`crates/abras-verify/src/bin/validate_hrtf/main.rs:150-152`, refusal at `:854-861`). The render
  head path calls the same gate at its highest decoder frequency (`plus.rs:3531`;
  test `bem_head_decoder_refuses_under_resolved_measured_head`, `plus.rs:13596`), so a
  `--head-mesh` render refuses an under-resolved measured head instead of sampling it;
  the scan lane's Stage 4 remeshes to lambda/6, which is strictly stronger
  (`scan.rs:1858`).
- **Daemon lifecycle.** The GUI brings the playback daemon up on demand: without a bundle it
  enables and starts the packaged `abras-pipewire.service` user unit, falling back to a
  detached `abras-pipewire --connect --ipc-socket` child; when a bundle must be applied it
  spawns that child directly, because `--bundle` is startup-only. Easy Mode passes the active
  profile bundle at start, while the other panels start it on demand with the last requested
  bundle (none by default). Easy Mode can start a fresh work-root daemon per run when live
  playback is opted in; by default it dry-runs and prints the daemon command. The daemon parses a
  `shutdown` control command and exits on it, and `--idle-exit-secs N` (default 0 = off;
  GUI-spawned hosts pass 120 s) reaps a host whose control, PCM and relay clients have all been
  gone for the window. The Playback window shows the `HostLease` for a host it started and its
  "Stop audio host" action stops exactly that host on a worker thread
  (`DaemonAudition::owns_host` / `stop_host`); a host the window did not start is reported
  `NotOwned` and is left running.
- **Daemon live-chain scope.** The PipeWire daemon runs the live chain: Plus/PlusTracked
  rendering, XTC, the wet/dry A/B crossfade, the perceptual unmasker, VBE, Retinex, the limiter,
  meters and observe-only transducer telemetry. `--vbass`, `--detail` and HOA binaural decoding
  remain file-render paths; room synthesis starts from a daemon startup stage
  (`--room`/`--room-quality`/`--room-json` are resolved when the daemon starts), and the live
  `set_room`/`set_head` commands rebuild the chain, except while a relay session is open, where
  the latency change is refused with `latency_change_requires_reactivate`. An active `engine.vbe` /
  `engine.retinex` bundle block arms the corresponding live tail
  (`LiveProcessingPlan::from_sink_config` -> `Processors::from_plan`); an inactive block is the
  bit-exact bypass both renders share. The GUI drives the 64-channel bus from its Atmos-objects
  mode and exposes the bridge probe/decode panel; it does not expose the CLI's monitor mode.
- **Profile-bundle extension keys.** An `abras-profile/2` bundle may also state `engine.vbe`,
  `engine.retinex` and `engine.ambisonic_routing`. In a file render, `--profile-load` applies an
  active `engine.vbe` with full `--vbe*` parity, applies a stated `engine.retinex` block (active
  or off) with full `--retinex*` parity, and accepts all three routing tokens (`auto`, `hoa7`,
  `bed-auto`); a concrete route also selects `--input-ambisonic`, and an unknown routing token is
  refused by name. The PipeWire daemon arms an active `engine.vbe` / `engine.retinex` block as
  its live tail and refuses a concrete routing token until it has the matching live path.
- **Control Room RT60.** The preset targets 0.25 s and its absorption tables are calibrated to
  render it: the gated late-tail EDC RT60 is 0.2474 s and the 500 Hz band EDC T30 is 0.2487 s,
  both inside the BS.1116-3 / EBU Tech 3276 range of 0.2–0.4 s and within the contract's 10 %
  target tolerance of 0.25 s (`crates/abras-core/tests/room_rt60_contract.rs`;
  `ABRAS_SABOTAGE_RT60_PRESET=1` restores the pre-calibration absorption — 0.1975 s / 0.1657 s —
  and reds both tests). The isolated FDTD layer decays at broadband T20 ≈ 1.0 s; its 125 Hz
  octave decays at T20 ≈ 1.54 s. Treat the preset as
  a BS.1116-shaped calibration target, not a certified 0.25 s room.
- **Head tracking covers the direct path, the baked ISM early reflections and the late
  field.** With `--tracking` the daemon re-folds the late-field HOA
  decoder at each pose and refreshes the direct + BTM + FDTD field at the pose from an
  off-audio-thread worker: the first refresh waits for the measured bank build (598 ms at
  the 2026-12-04 measurement; 679/678/717 ms warm and 1235.7 ms cold on the current release
  probe), later requests are spaced by the 700 ms cadence, installs crossfade over one hop,
  and returning
  to the reference pose restores the canonical zero-pose bank without a rebuild. The ISM
  early reflections ride the HOA fold, so the direct+BTM bank, the early layer and the
  late bus all rotate with the pose. The ITD/ILD figures quoted for
  earlier releases were measured on the pre-E17 frozen direct path and no longer describe
  steady-state tracking; only the window before the first refresh (the first bank build)
  still plays a pose-zero direct bank.
- **Tracking clients.** The Android tracker implements its Phase 3 pose pipeline behind an
  opt-in `pose.enabled` profile gate; the YuNet detector (MIT) is vendored, while the HFHPE
  head weights are not redistributable and are provisioned locally with
  `scripts/fetch-android-models.sh`, so an unprovisioned checkout keeps the identity pose
  source. The relay ships the v2 wire contract and the Windows named-pipe client source; the
  Windows host path is not yet validated, as its crate README states. The CLAP
  and VST3 shells ship on Linux, and their Windows DLLs are staged in the Windows zip
  (the VST3 entry points are `target_os`-gated; no macOS artifact is built or staged). The Windows
  WASAPI daemon is implemented in the `abras-wasapi` crate (real COM device I/O,
  event-driven period pump, loopback capture, device-change notifications, and
  differing-rate resampling with drift correction); `scripts/release.sh` stages
  `abras-wasapi-daemon.exe` into the Windows zip and verifies its presence.
- **Live GPU parity.** The CUDA parity legs require CUDA hardware and are not exercised in
  environments without it; every GPU stage's CPU counterpart remains the reference.
- **CPU→GPU coverage is in progress.** The parity contract is bidirectional: every CPU DSP
  stage is required to have a GPU equivalent written for massive parallelism and bit-exact
  against the CPU reference where the arithmetic allows. Verified GPU paths today: FMM-BEM
  (complex matvec and reciprocal solve), FDTD, device GMRES, the Goldilocks NTT
  (bit-identical), Ozaki-II CRT GEMM (five precision pairs bit-identical), Stockham FFT
  (1.96e-14), RayTrace HOA, and the mastering true-peak / K-weighting / limiter stages,
  whose multi-arch SASS audit reports zero FMA on all nine accepted targets. A GPU stage
  only becomes a default where its measured production-dispatch pair beats the CPU
  reference; a stage whose measured dispatch loses stays on the CPU path, keeping its
  kernels and bit-exact parity tests under test configuration (the true-peak mastering
  stage keeps an explicit `ABRAS_MASTERING_GPU=1` opt-in). The HOA encode port is bit-exact
  and dispatched for hops >= 256 bins; the PAE upmix port keeps its batched GPU split
  behind an explicit `ABRAS_PAE_GPU=1` opt-in because the measured production dispatch
  loses to the CPU reference (0.03–0.38× over 129–65537 bins), so the CPU per-bin split
  is the default; the batched kernel and its parity test remain and match the CPU
  reference within the documented 64-ULP, conditioning-aware tolerance; stages without
  a GPU path still run their CPU reference.
- **A 2.0 room render needs `--upmix`.** Plus passes a stereo input (`MASK_STEREO`)
  through untouched, so `--room`/`--room-json` on a 2.0 source renders only when the
  2.0→bed upmixer runs: pass `--upmix` (the default `--upmix-mode legacy` builds the 7.1
  bed; `--upmix-mode immersive-3d --upmix-layout 7.1.4` builds the 3D bed). Without it the
  render is a bit-exact pass-through. Multi-channel inputs render their selected room with
  no `--upmix`. Easy Mode plans the upmixer automatically for any non-anechoic room.
- **Hall-preset RT60 curves are design fits, rendered declaratively.** The eight
  `EyringDesign` presets declare a per-band curve computed from their design material
  table; the late field's decay rate follows that curve (ray tracing keeps direction,
  onset and level) and the IR window is sized from the slowest declared band, so the
  Schroeder T30 is not truncated. The contract gate
  `declared_band_t30_is_within_the_iso_jnd`
  (`crates/abras-core/tests/room_presets_band_response.rs`) passes 52/52 rows inside
  the ISO 3382-1 ±5 % JND in its preview single-feed run (0.974–1.016×); the
  production 17-feed run over the same 52 EyringDesign rows measures 0.990–1.007×
  (`all_tier_a_presets_measured_against_marketed_bands`, `declarative-prod-all.log`).
  The curves remain design fits, not measured
  hall curves. The three `MidBandOnly` presets declare only a mid target and keep the
  ray-traced decay (summed 17-feed EDC RT60: Control Room 0.276 s, Theater 0.408 s,
  Wigmore 2.948 s against 0.25 / 0.42 / 1.50 s; Wigmore is a tracked
  limitation). A
  declared band slower than 2.73 s at 48 kHz would exceed the `MAX_N_IR_LONG` window; no
  current preset does (slowest: Musikverein 250 Hz, 2.405 s).

## References

ABRAS implements methods from the following sources; the module headers carry the exact
equations and constants used. Only works with an implementation in the tree are listed.

- **Standards:** ITU-R BS.1770-5 (including Annex 2 true peak), EBU R128, EBU Tech 3341,
  EBU Tech 3342, EBU Tech 3205-E, AES TD1008, ITU-R BS.775, ITU-R BS.1116-3, ITU-R BS.2051,
  AES69 (SOFA), ISO 9613-1, ISO/IEC 7810 ID-1, ISO/IEC 7816-2, ISO 226:2023, ISO 532-2:2017 /
  ISO 532-3:2023, ANSI S3.4-2007, ISO 3382-1:2009, ISO 266, ISO 17497, IEC 61260-1/-2/-3,
  ANSI S1.11-2004, IEC 60268-10 IIb, IEC 60268-7:2010, ISO/IEC 11172-3 Annex D,
  ATSC A/85.
- **Binaural and auditory perception:** Brown & Duda (1998); Woodworth (1938); Kulkarni,
  Isabelle & Colburn (1999); Duda & Martens (JASA 1998); Algazi et al. (JASA 2002, snowman
  geometry only); Hold, Meyer-Kahlen & Pulkki (DAGA 2023); Hold, Gamper, Pulkki, Raghuvanshi
  & Tashev (ICASSP 2019); Schörkhuber, Zaunschirm & Höldrich (DAGA 2018); Zotter & Frank
  (*Ambisonics*); Deppisch, Helmholz & Ahrens (IEEE/ACM TASLP 2022); Kermit-Canfield & Abel
  (DAFx 2016); Engel, Goodman & Picinali (DAGA 2021; Acta Acustica
  2022); Engel, Daugintis, Vicente, Hogg, Pauwels, Tournier & Picinali (JAES 2023, SONICOM);
  Ben-Hur et al. (2019); McKenzie, Murphy & Kearney (Applied Sciences 2018); Armstrong,
  Thresh, Murphy & Kearney (Applied Sciences 2018, SADIE II); McCormack et al. (IEEE/ACM
  TASLP 2022); Berebi, Brinkmann, Weinzierl & Rafaely (ICASSP 2025); Zaunschirm, Schörkhuber
  & Höldrich (JASA 2018); Hassager, Gran & Dau (JASA 2016); Blauert (1.2 kHz band); Glasberg
  & Moore (1990); Zwicker (1980); Terhardt (1979); Zilany, Bruce & Carney (JASA 2014);
  Bruce, Erfani & Zilany (Hearing Research 2018); Hines & Harte (2012); Baumgartner & Majdak
  (2021); Li, Baumgartner & Peissig (2020); Barumerli et al. (Acta Acustica 2023, 2026);
  Schärer & Lindau (AES 2009); Lindau & Brinkmann (JAES 2012); Masiero & Fels (AES 2011);
  Brinkmann et al. (2019, HUTUBS); He, Tan & Gan (IEEE/ACM TASLP 2014 & 2015); Kraft &
  Zölzer (DAFx-15; AES 140th 2016; DAFx-16); Atal & Schroeder (1962/1966); Cooper & Bauck
  (JAES 1989); Kirkeby, Nelson, Hamada & Orduña-Bustamante (IEEE TSAP 1998); Takeuchi &
  Nelson (JASA 2002); Lentz & Schmitz (AES 21st Conf. 2002); Webster (1D horn equation);
  Beranek (1949); Munson & Wiener (1952); Rudmose (1982); Fastl et al. (1985); Keidser et
  al. (2000); Denk, Kohnen, Llorca-Bofi, Vorländer & Kollmeier (Front. Psychol. 2021);
  Völk & Fastl (AES 131st 2011, paper 8488); Boren, Geronazzo, Brinkmann & Choueiri (ICAD
  2015); Boren, Geronazzo, Majdak & Choueiri (AES 137th 2014, PHOnA); Jobson, Rahman &
  Woodell (IEEE TIP 1997); Petro, Sbert & Morel (IPOL 2014); Driedger, Müller & Disch
  (ISMIR 2014); Hammershøi & Møller (JASA 1996); Møller, Hammershøi, Jensen & Sørensen
  (JAES 1995); Oppenheim & Schafer (Discrete-Time Signal Processing, 3rd ed.); Farina (AES
  108th 2000, preprint 5093); Bristow-Johnson (Audio EQ Cookbook, W3C 2021); Mülleder et
  al. (AES 2025); Malvar, He & Cutler (ICASSP 2004).
- **Room acoustics:** Allen & Berkley (JASA 1979); Savioja & Svensson (JASA 2015);
  Svensson, Fred & Vanderkooy (JASA 1999); Hamilton & Bilbao (IEEE/ACM TASLP 2017);
  Schlecht & Habets (IEEE/ACM TASLP 2017; IEEE TSP 2020); Välimäki, Lehtonen & Takanen
  (IEEE TASLP 2013); Lundeby et al. (Acustica 1995); Chu (JASA 1978); Das, Dal Santo,
  Schlecht, Välimäki & Cvetković (IEEE TASLP 2026); Dal Santo, Prawda, Schlecht & Välimäki
  (DAFx 2023 / EURASIP JASMP 2025); Di Carlo, Tandeitnik, Foy, Bertin, Deleforge & Gannot
  (EURASIP JASMP 2021, dEchorate); Cramer (JASA 1993); Bass, Sutherland, Zuckerwar,
  Blackstock & Hester (JASA 1995 / ISO 9613-1); Davis (1992, saturation vapour pressure).
- **DSP, mastering and hardware:** Wannamaker (JAES 1992); Helmrich–Holters–Zölzer (2007);
  Moore, Glasberg, Varathanathan & Schlittenlacher (2016; JASA 2018); Klippel (2006);
  King–Agerkvist (JAES 2018); Luff (2022); Parker, Zavalishin & Le Bivic (DAFx-2016);
  Giannoulis, Massberg & Reiss (JAES 2012); Moliner, Rämö & Välimäki (DAFx-2020); Mu, Gan &
  Tan (ICASSP 2012 & 2013); Oo, Gan & Hawksford (JAES 2011); Fierro & Välimäki (2022/2023);
  Brecht De Man (AES 145th 2018); Avendano & Jot (JAES 2004); Faller (JAES 2006); Shirley,
  Kendrick & Churchill (JAES 2007); Gardner (JAES, "Efficient Convolution without
  Input-Output Delay").
- **Scan, geometry and BEM:** Pan et al. (ECCV 2024, GLOMAP); Hedborg et al. (CVPR 2012);
  Jacobson, Kavan & Sorkine-Hornung (ACM SIGGRAPH 2013); Van Oosterom & Strackee (1983);
  Bebendorf (Numer. Math. 2000); arXiv:2012.14287; arXiv:2502.03886; Schenck (JASA 1968);
  Gumerov (JASA 2006/2010); Levine & Schwinger (Phys. Rev. 1948); arXiv:2612.01816;
  Rubinstein (1981); Fisher, Lewis & Embleton (1987); Marsaglia (1972); Fritsch & Carlson
  (1980).
- **Numerical and GPU arithmetic:** Pollard (1971); Agarwal & Burrus (1974); Ozaki Scheme I
  and II, Uchino, Ozaki & Imamura (arXiv:2504.08009 / arXiv:2602.02549); Hayashi, Mukunoki,
  Hoshino & Katagiri (arXiv:2608.06812); Mazumder, Calotoiu & Hoefler (arXiv:2609.37693);
  Matsuoka (2026, FP64 FFT on low precision); Bailey (4-step FFT); Kulisch (fixed-point
  superaccumulator); Blelloch (parallel-prefix scan).
- **Patents:** The DSP builds on expired or openly published work: US 3,236,949
  (Atal & Schroeder, expired 1983) and US 5,930,373 A (Shashoua & Glotter, expired
  2017). Active third-party claims are not licensed by the AGPL or the ABRAS
  commercial license. The stereo virtual-bass path (`vbe.rs`) reads the active EP
  and CN result claims EP3613219B1 and CN110832881B and must not be distributed
  in those jurisdictions; the US member US11102577B2 is narrower and is not read.
  The XTC path (`xtc.rs`) is on watchlist for US9167344B2 / EP2612437B1 (no
  literal claim-1 read; claim-construction risk). The full claim-1 ledger and its
  limitations are in `docs/PATENT_CLEAN_MASTERING_SUITE.md`; patent status is an
  external legal claim, not legal advice.

## Third-party data

HUTUBS anthropometric data (CC BY 4.0, TU Berlin) is used for listener matching; the
tracked anthropometric table is redistributed with attribution, while measured HUTUBS SOFA
data is downloaded at the user's request and is not redistributed. Headphone EQ profiles
are downloaded on demand from the AutoEq project (MIT, Copyright © 2018–2022 Jaakko
Pasanen), which redistributes measurements from oratory1990, Crinacle, Kuulokenurkka,
Rtings, InnerFidelity, Filk and other sources. Downloads are not redistributed with ABRAS:
each profile is written under the user's cache with a sidecar naming its source, URL,
revision and SHA-256, and the browser shows the source and credits. The redistributed
AutoEq artifacts are the target curves under `crates/abras-core/assets/autoeq/` (MIT,
same commit, each with a `.csv.json` sidecar and the bundle's `LICENSE` /
`PROVENANCE.md`) and the built-in demo preset, an AutoEq `ParametricEQ.txt` (MIT, commit
`7ae0f56d53074872b028649617a22bbb4232feb7`).

The dEchorate room-acoustics dataset (Di Carlo, Tandeitnik, Foy, Bertin, Deleforge &
Gannot, *EURASIP J. Audio Speech Music Process.* 2021, CC BY 4.0) is used as a validation
oracle: the ten measured RT60 configurations of its Table 5 are transcribed as constants
in `abras-core/src/room/datasets.rs` with attribution. No dEchorate audio files are
redistributed. OpenAIR/OpenAirLib was evaluated as a validation source, but no OpenAIR
impulse response or per-band RT60 value is transcribed or redistributed; the module header
records that the venue pages were unavailable during this work.

The Colorless-FDN initialization fixture is MIT-licensed (Copyright © 2023 Gloria Dal
Santo). Omniphony/harletty bridge plugins are GPL-3.0, distributed separately by their
upstream project, and loaded at runtime. The Android head-tracking HFHPE ViT-T pose-head
weights are not shipped: the models README records that YuNet is MIT-licensed and vendored
with the app, while the HFHPE weights are not redistributable (the student derives from
DINOv3-licensed teacher weights) and are provisioned locally by
`scripts/fetch-android-models.sh`; ONNX Runtime is the user's build-time dependency.

HeSuVi and Equalizer APO are referenced as interchange formats; no HeSuVi or APO code is
bundled. No Steinberg VST 3 SDK C++ code is bundled; the VST3 shell uses the `vst3` Rust
bindings and the CLAP shell uses the `clack` bindings, both dual-licensed upstream. See
`NOTICE` for the attributions and the exact scope of each license.

## License

ABRAS is free software under the GNU Affero General Public License, version 3 only. If you
modify it, run it as a network service, or distribute it, the AGPL's source-availability
obligations apply. A commercial license is available for closed-source application wrappers,
SaaS/cloud deployments that cannot meet those obligations, hardware OEMs and other
proprietary derivatives; see `LICENSE-COMMERCIAL.md`. Linking against the NVIDIA CUDA
Toolkit and loading ABRAS as a VST3, CLAP or PipeWire plugin host are covered by the
additional permissions in `LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md`; that permission does not
cover a proprietary GUI or application that incorporates ABRAS code.

Product and dataset names in this repository are used nominatively to identify formats,
data or interoperability targets; no affiliation or endorsement is implied.
