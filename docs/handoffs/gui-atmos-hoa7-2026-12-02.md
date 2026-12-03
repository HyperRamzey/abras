# GUI wiring: Atmos objects → order-7 pre-HRTF bus (`hoa7-bus`)

Date: 2026-12-02 (design). Rewritten 2026-12-04 against the shipped seam; the
original revision described a `--bridge-mode hoa7` GUI path that was never
shipped. **This document is the G1 parity reference** for the Atmos/bridge row
in `docs/handoffs/gui-cli-parity-2026-12-02.md` (row G1).

The seam as shipped: the GUI spawns the `abras` binary with
`--bridge-render --bridge-mode hoa7-bus`. The child demuxes/decodes and writes
the canonical 64-channel ACN/N3D order-7 bus as a 32-bit float WAV. The GUI
reads that WAV back into its own batch as a pre-HRTF ambisonic input, and its
own chain applies the selected head, room and limiter exactly once. The
binaural `--bridge-mode hoa7` output (2 ch, already HRTF'd) is CLI-only and is
never read by the GUI.

## Why a child process, not `abras-core`

Facts that decide it:

- `crates/abras-gui/Cargo.toml` depends on `abras-core` (plus optional
  `abras-cuda`), `serde_json`, `sha2`, `thiserror`, `symphonia` (FLAC/WAV/PCM
  demux and decode only), `eframe`/`egui`, and optional `rfd`. It does not
  depend on `abras-spatial` or `abras-bridge`, does not link ffmpeg, and never
  opens an audio device.
- `abras-bridge` is the runtime-loaded GPL plugin host (`.so` under
  `/usr/lib/orender`). The crates that link it are `abras-spatial` and
  `abras-cli`; the GUI links neither.
- `abras-core` cannot decode TrueHD/Atmos: the plugin ABI is not part of it.
- The Matroska/EBML demux seam lives in `abras-spatial`
  (`decode_file`, `DemuxInfo`, `EBML_MAGIC`), together with the typed
  refusals. `abras-cli` consumes it; the GUI cannot.

So the unit is the `abras` binary. No new GUI Cargo dependency is needed.

## The CLI contract the GUI consumes

`BridgeMode` in `crates/abras-cli/src/main.rs` (enum at `:1368`) has three
variants:

| mode | output | GUI use |
|---|---|---|
| `bed` | `<stem>.bridge.7.1.4.wav` (+ sidecar), then the ordinary render | not used by the Atmos window; the GUI's Bed route is its in-process ffmpeg decode |
| `hoa7` | `<stem>.bridge.hoa7.wav` — 24-bit, 2 ch, already HRTF'd | **never**: it colors before the GUI chain |
| `hoa7-bus` | `<stem>.bridge.hoa7-bus.wav` + `<stem>.bridge.hoa7-bus.oamd.json` | the only mode the GUI requests |

`hoa7-bus` semantics (`crates/abras-spatial/src/lib.rs`):

- `render_hoa7_bus` (`:1773`) streams exactly what `encode_hoa_block`
  produced: `sample_count * 64` interleaved `f64`, ACN/N3D, unity gains, at
  the stream's own rate — no HRTF, room, limiter, EQ, normalization or
  resampling. `HoaBusSink` is the consumer trait; an OAMD spread object is a
  typed refusal (no defensible order-7 encoding).
- `hoa7_bus_f32` converts `f64 → f32` as a plain round-to-nearest cast;
  `write_hoa7_bus_wav` (`:1824`) writes the same bus as an RF64 WAV for tests
  and one-shot callers. The CLI streams through `HoaBusWavWriter`.
- `Hoa7BusReport` (`:1696`): `decode`, `sample_rate`, `source_channels`,
  `channels` (always 64), `rendered_objects`, `object_events`,
  `frame_metadata`.

The exact command the GUI builds (`atmos_bus_args`,
`crates/abras-gui/src/main.rs:885`):

```
abras -f wav --bridge-render --bridge-mode hoa7-bus --json \
      --bridge-path <bridge-dir> -o <out-dir> <input>
```

Output pair: `<stem>.bridge.hoa7-bus.wav` and
`<stem>.bridge.hoa7-bus.oamd.json`. The stdout report and the sidecar carry:
`source`, `plugin`, `codec`, `coordinate_format`, `mode: "hoa7-bus"`,
`hoa_order: 7`, `hoa_channels: 64`, `sample_rate`, `source_channels`,
`frames`, `samples`, `objects`, `object_events`, `frame_metadata`; the stdout
report adds `wav`, `oamd`, `demux`, `wav_bytes`.

CLI validation (`check_bridge_hoa7_bus`, `main.rs:7046`) refuses, with a typed
line: any `--room`/`--room-json` or non-anechoic preset; any format other than
WAV; any `--sofa` or `--head-mesh` (the bus is pre-HRTF); and
`--sofa-itd-radius-mm`, `--sofa-source-radius-mm` or `--masked-magls`. A
cancelled or failed run leaves no partial WAV or sidecar.

`--bridge-probe` and `--bridge-decode` remain CLI-only; wiring them into the
GUI is the G1 remainder, not part of this seam.

## The GUI child seam

Constants (`crates/abras-gui/src/main.rs`, currently `:724-731`):

- `ATMOS_BUS_MODE = "hoa7-bus"`
- `ATMOS_BUS_WAV_SUFFIX = ".bridge.hoa7-bus.wav"`
- `ATMOS_BUS_SIDECAR_SUFFIX = ".bridge.hoa7-bus.oamd.json"`
- `ATMOS_BRIDGE_DIR = "/usr/lib/orender"`
- `ATMOS_BUS_MAX_BYTES = 4 << 30` (4 GiB read cap: ~5.83 min of 64-ch f32 at
  48 kHz, i.e. 4,294,967,296 B / 12,288,000 B/s. The source comment at
  `abras-gui/src/main.rs:782` says "~5.8 h"; that is off by 60× and the code,
  not the comment, is authoritative.)

Child-process helpers (same file): `atmos_abras_bin` (`ABRAS_BIN` wins over
the PATH search; an empty value is unset), `atmos_work_dir`,
`remove_atmos_work_dir`, `atmos_bus_args`, `atmos_bus_outputs`,
`run_atmos_bus_child` (one run at a time, kill on cancel, the child's own
typed stderr on a nonzero exit), `run_atmos_bus_batch`, `start_atmos_bus`,
`cleanup_atmos_bus_work`, `drain_atmos_bus`.

`validate_atmos_bus_wav` checks, without copying samples: 32-bit float
samples, exactly `abras_core::hoa::HOA_CH` (= 64) channels, a nonzero rate, a
whole number of frames, and `data_len <= ATMOS_BUS_MAX_BYTES`. It
deliberately does not decode: the core's `input_ambisonic` stage decodes the
bus exactly once with the configured head. Decoding in the GUI as well was a
real double-binauralization bug; the end-to-end test below pins the fix.

Queue-level mode: `AtmosMode { Bed, ObjectsHoa7 }` (`:628`) and
`AtmosRoute { Bed, ObjectsHoa7 }` (`:635`). `ATMOS_OBJECTS_LIBRARY = true`
(`:650`); `atmos_route` (`:677`) refuses a requested object render when the
library is unavailable instead of downgrading to the ffmpeg bed;
`toggle_atmos_mode` (`:699`) lets the same control return to the bed.
`start_atmos_bus` refuses when XTC is active: the object export has no
canceller stage, so it will not silently drop one.

Settings (`crates/abras-gui/src/settings.rs`): `AtmosRouting { Auto, Hoa7,
BedAuto }` (`:397`), stable tokens `auto` / `hoa7` / `bed-auto`, `core()`
mapping to the core `AmbisonicRouting`. `batch_cfg_ambisonic_input` builds the
batch with `render.input_ambisonic = true` and the routing applied; the
`Hoa7` routing forces an anechoic room and clears `room_json`.
`ambisonic_input_conflicts` mirrors `pipeline::plan_ambisonic_file`: no input
resampler, no input IR, no PAE upmixer and no speaker order on a pre-HRTF bus;
a room is a conflict only on the anechoic `Hoa7` routing, while the bed
routing needs a 7.1.4/9.1.6 upmix layout.

## Tests that pin the seam

GUI (`crates/abras-gui/src/main.rs`):

- `the_atmos_object_mode_is_enabled_and_never_falls_back`
- `the_atmos_mode_button_returns_to_the_ffmpeg_bed`
- `the_atmos_work_directory_is_removed_after_the_run`
- `the_object_bus_renders_through_the_ambisonic_input_exactly_once`
- `the_atmos_bus_asks_for_the_pre_hrtf_bus_not_the_binaural_render`
- `abras_bin_points_the_bus_child_at_the_binary`
- the `validate_atmos_bus_wav` wrong-channel / integer-PCM refusals

CLI and spatial:

- `hoa7_bus_writes_the_pre_hrtf_64_channel_float_wav`
  (`crates/abras-cli/tests/spatial_container.rs`)
- `hoa7_bus_cancel_mid_run_leaves_no_wav_or_sidecar` (same file)
- `bus_decode_matches_the_spatial_binaural_render`
  (`crates/abras-cli/tests/ambisonic_parity.rs`; sabotage leg in the same
  file)

## Historical CLI baselines (2026-12-02, retained as a record)

Measured on this box, logs under `target/agent-logs/pipewire-hooks/atmos/`
(they predate the ABRAS rename, so their binary name differs): `.mka` → 115,890 frames
/ 74,169,600 samples / 3,018 OAMD frames / 96.575 s, byte-identical WAV to the
raw `.thd` baseline; the same `.mka` through the CLI binaural
`--bridge-mode hoa7` gives 15 objects and a 27,822,860 B WAV; the 2.8 GB
`.mkv` gives 381,782 frames / 244,340,480 samples / 9,943 OAMD frames. These
are CLI measurements; the GUI path is the bus described above.

## Limits

- The GUI never links the bridge loader; the child process is the only seam.
- The binaural `hoa7` WAV must never be read in the GUI: it is already
  HRTF'd, so decoding it again would double the head.
- Selecting objects never falls back to the ffmpeg bed: `atmos_route` refuses
  with a typed reason.
- One bus run at a time; cancel kills and reaps the child; the scratch
  directory is removed after success and after refusal.
- The bus is decoded exactly once by `input_ambisonic`; any GUI-side decode
  is a double-binauralization bug.
- No progress percentage: the CLI prints one report line per file. A
  `--progress` stream would be a CLI change, not a GUI one.
