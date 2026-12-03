# Windows relay — re-scope design and implementable contract

Date: 2026-12-02
Status: design contract for the Windows/platform lane. No relay code exists in the tree
today; this document supersedes the reuse assumptions recorded in
`docs/handoffs/roadmap-temp-2026-11-28.md:2603-2630` ("Relay reality check") and turns
them into implementable requirements.
Scope: VST3/CLAP relay plugin shells, the relay transport, runtime room/head selection,
the meter protocol, and the Windows WASAPI system daemon. The existing file-player PCM
path and the Linux PipeWire daemon keep their current behavior; relay mode is additive.

## 0. Decisions in force

D1. **The relay is a new build, not a reuse.** Only the wire framing (`ipc.rs` v1 PCM framing),
the JSON control plane, the renderer, the algorithmic-latency source (`run.rs:1733`,
`latency_samples` in the state JSON `ipc.rs:1195`) and `wav.rs:56-122` are reused. Every
element the reality check marked BUILD/GAP below is a build item.
D2. **One PCM session per daemon** (existing rule, `ipc.rs:2046-2056`). One relay plugin
instance = one daemon process/socket pair; a second `pcm_open` receives the existing
"another PCM session is already open" refusal.
D3. **Small, reported transport pre-roll.** The relay never inherits the file player's
256 ms pre-buffer (8192 feed + 4096 ring). The daemon reports the pre-roll it honors in
the handshake; the plugin reports PDC from that value. The file path is unchanged.
D4. **PDC is fixed for the lifetime of a plugin instance.** A daemon-side change that
would alter it is refused, or the plugin must be deactivated/reactivated by the host.
D5. **Rates are negotiated explicitly, no hidden resampling in the relay.** The daemon
builds the engine at the host rate or answers `rate_unsupported`. The Windows system
daemon is allowed to resample between device and engine clocks, and reports it.
D6. **Meters carry real block maxima.** Display ballistics are PPM Type II
(8.571428 dB/s = 24 dB/2.8 s, 1.5 s hold, −60 dB floor), never fabricated.
D7. **`process()` is RT-safe:** no allocation, no locks, no syscalls, no IPC, no logging.
D8. **Daemon-down is dry pass-through plus reconnect**, never a crash or a blocked host.
D9. **The Windows system daemon is a separate delivery path** (WASAPI loopback capture →
engine → WASAPI render) sharing the daemon core and the same IPC protocol; the relay
plugin path does not use the WASAPI render device.
D10. **Every element has a measurable acceptance test.** Fixture-gated tests fail loudly
when the fixture is missing (no silent skip).

## 1. Topology

Two products, one engine and one wire protocol:

1. **Relay plugin (DAW insert):** host → CLAP/VST3 shell → control + PCM sockets → relay
   daemon (engine) → processed PCM back to the shell → host.
2. **System daemon (Windows):** WASAPI loopback capture of the default render device →
   same engine → WASAPI render (headphones). The Linux equivalent is today's PipeWire
   daemon; both share `config`, `ipc`, `ring`, `run` and the meter wiring.

| link | today | relay contract |
|---|---|---|
| control | Unix socket `abras-pipewire.sock`, newline JSON | same bytes; named pipe on Windows (`\\.\pipe\abras-relay-<user>-<id>`) behind a `Transport` trait |
| PCM | Unix socket `.pcm.sock`, 28-byte v1 PCM frames | same framing; v2 handshake; named pipe on Windows |
| session | one control + one PCM client | one relay session per daemon; multiple control clients allowed |

## 2. Wire contract

All JSON is one line, UTF-8, newline-terminated. `v` is the protocol version. Version 2
adds the messages below; a v2 daemon still accepts v1 clients with today's behavior, and
a v1 daemon answers a v2 request with the existing `unsupported version` error.

### 2.1 Control messages (new)

| request | fields | reply |
|---|---|---|
| `relay_hello` | `protocol:2` | `{"ok":true,"relay":{"protocol":2,"rates":[48000,…],"max_payload_bytes":65536,"latency_samples":L,"session":"free"\|"busy","features":["meters","selector","relay"]}}` |
| `relay_stats` | `hz:1..=10` (default 10) | subscription; events `{"event":"relay_stats","seq":n,"session_id":S,"stats":{"queued_frames":…,"target_frames":…,"underrun_frames":…,"overrun_frames":…,"drift_ppm":…,"pdc_frames":…,"generation":…}}` |
| `meter_subscribe` | `hz:1..=60` (default 30) | subscription; events in §2.6 |
| `reset_meters` | — | `ok`; clears the max-GR latch and PPM holds |
| `list_sources` | — | `{"ok":true,"sources":{"rooms":[{"id":"anechoic","label":"Anechoic"},…],"heads":[{"id":"synthesized","kind":"synth"},{"id":"sofa:<basename>","kind":"sofa"},…]}}` |
| `set_room` | `id:"…"` | `{"ok":true,"active":{"room":"…","generation":N,"latency_samples":L}}` or a named error |
| `set_head` | `id:"…"` | same shape for `head` |

Error replies use the existing envelope with a `code` field:
`rate_unsupported`, `unknown_room`, `unknown_head`, `session_busy`, `not_negotiated`,
`latency_change_requires_reactivate`, `protocol_error`. The human `error` string stays
for logs; the code is what the shell branches on.

### 2.2 PCM handshake v2

Request (on the PCM socket, one line, then binary frames):

```json
{"v":2,"cmd":"pcm_open","mode":"relay","rate":48000,"channels":2,
 "format":"f32le","pre_roll_frames":960,"block_frames":512}
```

Reply:

```json
{"v":2,"ok":true,"pcm":{"rate":48000,"channels":2,"format":"f32le",
 "max_payload_bytes":65536,"pre_roll_frames":1280,"latency_samples":L,
 "pdc_frames":P,"quantum":Q,"queue_frames":C,"session_id":S}}
```

Rules:

- `mode` absent or `"player"` keeps the v1 file-player behavior exactly (fixed rate,
  8192-frame feed, 10 s idle timeout).
- `rate` must be in the daemon's advertised set; otherwise `pcm_error_reply` with
  `code:"rate_unsupported"` and the `supported` array. The current bare-string refusal at
  `ipc.rs:2462-2470` is kept for v1 and wrapped for v2.
- `pre_roll_frames` is the client's request; the daemon replies with the value it honors,
  clamped to `[2*quantum + 256, queue_frames/2]` (rounded up to 64 frames). The reply
  value is authoritative.
- `pdc_frames = pre_roll_frames + latency_samples` is the only number the plugin reports
  to the host. `latency_samples` is the existing engine latency the daemon already
  publishes (`run.rs:1733`, `state.latency_samples`).
- `session_id` is monotonic per daemon start; every `meter`/`relay_stats` event carries
  it, and the shell discards events from an older session after reconnect.

### 2.3 Frame plane

The v1 PCM framing stays: 28-byte header, `kind` byte, interleaved f32le stereo, payload ≤ 64 KiB.
Version 2 adds `kind=2` = **keepalive** (`frames=0`, `payload=0`, `position` = next
timeline frame): no audio effect, refreshes the idle timer. `kind=1` = flush keeps its
meaning (drop queued audio, re-base the timeline); the relay sends it on host seek/stop.
Every header's `sample_rate` must equal the negotiated rate; a mismatch closes the session
with a named error. Relay sessions use a 60 s idle timeout (v1 stays 10 s) because a DAW
can pause for longer.

### 2.4 Rate negotiation

Advertised set: 44100, 48000, 88200, 96000, 176400, 192000, intersected with what the
configured chain can build (the engine is constructed per session rate; tables are
resampled at load, not per block). The daemon builds the renderer at `pcm_open`, not
lazily. No relay-path resampling: if the host rate is not advertisable, the shell stays
dry and shows `rate_unsupported`; it must not silently resample.

### 2.5 Pre-roll, queue depth, PDC

- Target depth = `pre_roll_frames`; minimum = 5 ms; capacity = 100 ms rounded up to 64
  frames (at 48 kHz: min 240, capacity 4800→4864).
- The daemon starts consuming when depth ≥ `pre_roll_frames`; below the minimum it
  zero-fills and counts `underrun_frames`; above capacity it blocks the socket reader
  first (backpressure, as today) and drops oldest only if the client ignores it, counting
  `overrun_frames`.
- `relay_stats` publishes depth, target, counters, drift and current PDC at ≤10 Hz.
- Acceptance: an impulse injected at the plugin input appears at the plugin output
  exactly `pdc_frames` later (±1 sample) while Live; a 30-minute run at 48 kHz/512 has 0
  underruns after a 10 s warm-up and depth stays within `[min, capacity]`.

### 2.6 Meter protocol

`meter_subscribe {hz}` (1..=60, default 30) → events:

```json
{"v":2,"event":"meter","seq":n,"session_id":S,"meter":{
 "pre_tp_lin":[l,r],"gr_db":[l,r],"post_tp_lin":[l,r],"blocks":n,
 "ppm":{"input_db":[l,r],"reduction_db":[l,r],"output_db":[l,r]},
 "max_gr_db":x}}
```

`pre_tp_lin`/`gr_db`/`post_tp_lin` are the core `LimiterMeters` block maxima
(`meter.rs:374-431`, `swap(0)` read); `ppm` is `LimiterDisplay` at the same tick;
`blocks == 0` means "no render block since the previous event" and the shell must not
advance its hold latch. Publishing happens only while a subscriber exists (same
watch rule as the GUI): hidden, the render path pays one atomic load per block, not a
socket write.

Acceptance: for a fixed PCM input the three raw banks are bit-identical (f32 bits) to an
in-process `LimiterMeters::observe` of the same blocks; event rate is within ±10% of the
subscription; no allocation or lock is added to the block path (allocation counter test).

### 2.7 Reconnect / pass-through state machine

States: `Disconnected → Connecting → Priming → Live`; any state → `Error` on protocol
error; `Live → Disconnected` on socket close or 1 s without a stats event/keepalive ack.

`process()` output per state:

- `Disconnected`, `Connecting`, `Error`: dry L/R passthrough, 5 ms equal-gain ramp on
  entry/exit, delayed by the fixed PDC (pad/trim internally).
- `Priming`: dry until `pre_roll_frames` of wet PCM are queued, then 10 ms crossfade to
  wet and `Live`.
- `Live`: wet.

Reconnect runs on the worker thread: retry every 250 ms, backing off to 2 s after three
failures; a restarted daemon must reach `Live` within 2 s of the socket appearing.
`getLatencySamples`/`clap.latency` never change for the instance. If a new session
reports a smaller `pdc_frames`, the shell pads to the original; if larger, it keeps the
original, stays dry and exposes `latency_mismatch` (the host must re-activate to adopt it).

Acceptance: killing the daemon mid-playback causes no host xrun, no crash, and dry output
within 10 ms; restarting it returns to wet within 2 s with the same reported PDC; a
deliberately larger PDC on the new session raises `latency_mismatch` and never overruns
the host's compensation.

### 2.8 Runtime room/head selector

`list_sources` enumerates the daemon's configured chain:

- rooms: `anechoic`, `control-room`, `theater` (`RoomPreset::ALL`, `room.rs:30-58`) plus
  any configured shoebox presets;
- heads: `synthesized`, `sofa:<basename>` from the configured SOFA directory,
  `mesh:<basename>` from the head-mesh directory, `profile:<name>` from the profile
  bundle directory.

`set_room`/`set_head` apply between processed blocks with a 20 ms crossfade and a
`generation` counter. The daemon accepts only if `latency_samples` is unchanged;
otherwise it answers `latency_change_requires_reactivate` and leaves the old chain
active. A switch while no session is open is always allowed. Unknown ids return
`unknown_room`/`unknown_head` with the available list.

Acceptance: under load a switch returns within 50 ms, the session survives, the first
block after the new `generation` uses the new chain, and `latency_samples` is unchanged;
a latency-changing switch is refused with the named code and the old chain keeps
rendering; `set_room` before `pcm_open` changes the next session.

## 3. Plugin shells (VST3 / CLAP)

### 3.1 Crates and build rules

| crate | contents | build |
|---|---|---|
| `abras-relay-protocol` | wire types (v2 messages, v1 PCM header), `Transport` trait, JSON parse/format, reconnect state machine, PPM display helper | all targets, no platform deps |
| `abras-relay-clap` | CLAP shell (`clack-plugin`), stereo in/out, params, state, latency | ships everywhere (MIT/Apache) |
| `abras-relay-vst3` | VST3 shell (`vst3-sys` + `vst3-rs` wrappers) | opt-in `--features vst3`, **MSVC only**; VST3 SDK license must be resolved before distribution |

`abras-relay-protocol` may not depend on `abras-pipewire` (which links libspa). The daemon
and both shells share it; the daemon's `ipc.rs` re-exports the wire types so there is one
definition of every message string.

### 3.2 Load rules

1. The shell loads with the daemon absent, the abras data directory absent, and no abras
   binary installed: `init`/`initialize` does no I/O and returns in <10 ms. The worker
   thread connects afterwards.
2. No Rust panic crosses the ABI: `catch_unwind` at every exported entry point
   (CLAP entry/plugin vtable, VST3 `InitDll`/factory/component/processor/controller);
   a caught panic sets the error state and returns the ABI's failure value, never aborts
   the host.
3. One instance = one daemon session. A second instance gets `session_busy` from
   `pcm_open` and stays dry with an explicit editor status; it must not retry-spam.
4. `process()` accepts any `0..=max_frames` block; `max_frames` comes from
   `activate`/`setupProcessing`; rings are allocated there, never in `process()`.
   `numSamples == 0` (VST3 flush) and silence flags are handled without state changes.
5. Sample-rate or block-size changes only arrive through
   `deactivate → activate` / `setupProcessing`; the shell renegotiates the PCM session
   and may change latency only at that boundary (D4).
6. Editor-less operation is mandatory: parameters and state work with no GUI; the editor
   reads meters from atomics filled by the worker thread, never from `process()`.
7. State: schema `abras-relay-state/1`, JSON `{room, head, meter_hz, bypass}`. Saved by
   the host via CLAP state / VST3 `IComponent::getState`; restored at activate and
   applied with `set_room`/`set_head` after the session opens. Unknown fields are ignored;
   unknown ids fall back to the daemon's active chain and set a status string (never a
   load failure).
8. Parameters: `room` (stepped, from `list_sources`), `head` (stepped), `meter` (bool),
   `bypass` (bool). Parameter changes take effect at block boundaries; none performs IPC
   on the audio thread (the worker coalesces the latest value).

### 3.3 Latency reporting

- VST3: `IAudioProcessor::getLatencySamples()` returns `pdc_frames`; `getTailSamples()`
  returns 0. Stable after `setActive(true)`.
- CLAP: `clap.latency.get()` returns `pdc_frames`; advertised in the plugin descriptor.
- The value comes from the first successful `pcm_open` reply. Until then the shell reports
  a provisional PDC of the last saved session (or 0) and stays dry; it must not report a
  value it cannot honor.
- Acceptance: a host-level impulse test measures the same delay the host compensates
  for; the reported value equals the daemon's `pdc_frames` (±0) and the measured
  input→output delay (±1 sample).

### 3.4 RT-safety verification

- A counting global allocator wraps the shell's test build; 10,000 `process()` calls at
  alternating block sizes (1, 32, 512, max) must record **0 allocations** after activate.
- No `Mutex`/`RwLock`/`Condvar` in `process()`; only SPSC atomics/rings. A source-check
  test scans the process path for lock types (grep-based gate, fails the build on a hit).
- No syscalls on the audio thread: the IPC socket is owned by the worker; `process()`
  only touches memory. Verified by code inspection plus a `strace` run of the test host
  filtered to the audio thread (documented as host-dependent evidence).

### 3.5 Host acceptance

- CLAP: `clap-validator validate <artifact>` — 0 errors at every level; state
  save/restore round-trip; latency and params reported.
- VST3: `pluginval --strictness-level 5 <artifact>` on Windows — pass; `getLatencySamples`
  stable; no re-activation surprises.
- Load test: host with daemon stopped → plugin loads, passes dry audio, editor shows
  `Disconnected`; starting the daemon brings it to Live without reloading the plugin.

## 4. Windows daemon (WASAPI) path

### 4.1 Crate split

The daemon core is currently locked inside `abras-pipewire`, which links pipewire 0.9
(`crates/abras-pipewire/Cargo.toml:19`) and is excluded from the Windows jobs
(`.github/workflows/ci.yml:65-66`, `scripts/release.sh:189`). Target split:

| crate | contents |
|---|---|
| `abras-daemon-core` (new) | `config`, `ipc`, `ring`, `run` engine loop, meter wiring, `AudioBackend` trait |
| `abras-pipewire` | Linux `AudioBackend` (PipeWire sink/capture) + the existing binary |
| `abras-wasapi` | Windows `AudioBackend` (WASAPI render + loopback capture) + `abras-daemon.exe` |
| `abras-relay-protocol` | shared wire types, transport, state machine |

`AudioBackend` contract: `open(config) -> BackendHandles`, `device_info() ->
{rate, period_frames, latency_frames, generation}`, `set_device_listener(cb)`,
`render_pull(&mut [f32], frames)`, `capture_push(&[f32], frames)`, `stop()`. The engine
loop is backend-agnostic: it pulls/produces at the backend's period and writes the
`DaemonState` atomics the IPC threads read.

The move is mechanical but touches every `abras-pipewire` file: the fixer must land it as
one wave with `cargo test -p abras-pipewire` still green before adding WASAPI.

### 4.2 WASAPI backend requirements

- Shared mode by default (mix format, f32); exclusive mode opt-in (`--exclusive`),
  refused without a compatible format.
- Event-driven streams; period 10 ms default (configurable 3–20 ms), reported in the
  state as `period_frames` and included in `latency_samples`.
- Render: `IAudioRenderClient` on the default output. Capture: **loopback**
  `IAudioCaptureClient` on the default render device (system audio), not a microphone.
- Default-device following via `IMMNotificationClient`: a device change reopens the
  streams, increments `device_generation`, and keeps control/IPC clients connected.
- Format conversion: WASAPI mix format → f32 planar; channel mapping to the configured
  layout; report `device_rate` and `engine_rate`.
- Latency: `state.latency_samples` = engine latency + SRC + period; `relay_hello` and the
  PCM handshake report it so the relay plugins (on the same machine) can include it.
- No silent fallback: no device, no loopback, or an unsupported format is a named error
  and the daemon exits non-zero; `ABRAS_REQUIRE_WASAPI=1` turns a missing device into a
  hard test failure (never a skip).

### 4.3 Clock and drift

The device clock is master for the system path. The engine consumes captured audio at
`engine_rate` and renders to `device_rate` through an async resampler with a PI
controller on the render queue depth:

- target depth = 2 periods; proportional/integral gains tuned so a 500 ppm clock offset
  is tracked with <1 ms depth error and no oscillation over 30 minutes;
- `drift_ppm` (measured input/output rate ratio error) and `resample_ratio` are published
  in `relay_stats`;
- underrun → zero-fill + count; overrun → drop oldest + count; both are visible in the
  state JSON;
- when `engine_rate == device_rate` the resampler is bypassed bit-exactly (null test).

### 4.4 Windows acceptance

- Build/lint: `cargo clippy --locked -p abras-wasapi -p abras-daemon-core --all-targets --
  -D warnings` on `x86_64-pc-windows-gnu` (CI), plus `cargo build --release` for the
  daemon binary; the workspace excludes list drops `abras-pipewire` only on Windows.
- Runtime (Windows host with an audio device; recorded as host-gated):
  `ABRAS_REQUIRE_WASAPI=1 cargo test -p abras-wasapi -- --nocapture` — device open, loopback
  capture of a known 1 kHz tone at the right level (±0.5 dB) and frequency (±1 Hz),
  render callback period within ±1 frame of the requested period.
- Soak: 30 minutes of loopback → render; 0 underruns/overruns after 10 s warm-up; depth
  within [1 period, 4 periods]; drift reported and |drift_ppm| < 500.
- Device switch: change the default output mid-run; `device_generation` increments, audio
  resumes within 500 ms, no daemon exit, control clients stay connected.
- Bypass null test: `--bypass` with equal rates produces bit-identical output to input.

## Acceptance (testable)

Every row names the gate that decides it. Bounds are the assertions inside the
named test unless the row says "host-gated"; a missing fixture or device is a
hard failure, never a skip. Trees move, so tests are cited by symbol, not by
line.

### HeSuVi 14-channel WAV export

| criterion | numeric bound | gate |
|---|---|---|
| Channel order is HeSuVi's | exact 14-slot table, 0..13 = `L0,R1,SL0,SR1,RL0,RR1,C0,R0,L1,SR0,SL1,RR0,RL1,C1`; sources `L,L,SL,SL,RL,RL,C,R,R,SR,SR,RR,RR,C` | `channel_order_is_the_hesuvi_convention` (`abras-core/src/hesuvi.rs`); any edit to `SLOTS` reds it even without the sabotage leg |
| Geometry | 14 ch, 48,000 Hz, 24,000 samples/ch (500 ms), block align 56, 32-bit float format tag 3, `fact` chunk carrying 24,000, file length `56 + 24,000·14·4` bytes | `exported_wav_is_tag3_float_with_fact_chunk`; constants `HESUVI_CHANNELS`, `HESUVI_SAMPLE_RATE_HZ`, `HESUVI_RESPONSE_SAMPLES` |
| Level and alignment | global peak −2.00 dBFS (abs(peak_dB − (−2)) < 1e-5); the impulse stays at sample 0 (no pre-roll, no tail) | `assembly_has_no_pre_roll_and_normalizes_to_minus_two_dbfs` |
| Full measured render | all 14 slots carry the measured pair/ear for their speaker | `measured_sofa_renders_the_full_14_channel_set` |
| Loud refusals | missing SOFA, zero/silent set, non-finite or out-of-f32-range normalization gain are typed errors | `missing_sofa_fails_loudly`, `silent_or_wrong_sized_assembly_is_an_error`, `degenerate_normalization_gain_is_refused`, `a_gain_that_leaves_the_f32_range_is_refused` |
| PCM16 | scoped out, not a silent omission: kode54's converter accepts only format tag 3 / 32-bit float; the exporter never writes PCM16 | contract in `abras-core/src/hesuvi.rs` (module doc) and `abras-cli/src/main.rs` (`--hesuvi-out` help); `exported_wav_is_tag3_float_with_fact_chunk` asserts tag 3 |
| Equalizer APO config | exact `Device` / `Convolution` / `Channel: all` lines; device rate must equal the 48,000 Hz IR rate; injection and bad values refused | `config_lines_are_exact`, `conn_stage_assigns_every_device_channel_after_convolution`, `device_rate_must_match_the_ir_rate`, `injection_and_bad_values_are_refused` (`abras-core/src/apo.rs`) |

### Relay plugins (VST3 / CLAP)

| criterion | numeric bound | gate |
|---|---|---|
| CLAP ABI | factory creates a working processor; the shared v2 plane conforms through the CLAP ABI | `factory_exposes_the_component_and_the_controller`, `the_exported_factory_creates_a_working_processor`, `the_shared_plane_conforms_through_the_clap_abi` |
| VST3 ABI | component and controller exist; four parameters publish display strings; state round-trips through the host stream; the controller mirrors component state | `the_exported_factory_creates_a_working_processor`, `controller_publishes_four_parameters_and_display_strings`, `component_state_round_trips_through_the_host_stream`, `controller_mirrors_the_component_state` (`abras-relay-vst3/tests/{plugin,abi}.rs`) |
| RT safety | 10,000 `process()` calls after activate record 0 allocations; a live session's process path records 0 | `ten_thousand_process_calls_allocate_nothing`, `a_live_session_process_path_allocates_nothing` (`abras-relay-vst3/tests/alloc_gate.rs`, `abras-relay-plugin/tests/alloc_gate.rs`) |
| Latency / PDC | reported latency equals the open reply and delays the dry path by exactly `pdc_frames` | `latency_report_matches_the_open_reply_and_delays_the_dry_path` |
| Meter | PPM Type II falls 24 dB in 2.8 s = 8.571428 dB/s | `ppm_type_ii_falls_24_db_in_2_8_seconds` |
| Transport | a 1 MiB payload crosses byte-identically | `the_local_transport_carries_a_megabyte_byte_identically` (`abras-relay-protocol/src/transport.rs`) |
| Sample-accurate events | a bypass at frame 128 of a 512-frame block applies to exactly the first 128 frames | `mid_block_parameter_changes_do_not_disturb_the_dry_path`, `sample_accurate_parameter_changes_reach_the_core_state` (`abras-relay-clap/tests/live_daemon.rs`) |
| Host down / load | plugin loads with the daemon stopped, passes dry audio and reports disconnected; starting the daemon reaches Live without reloading | `setup_and_process_are_a_dry_monitor_path_without_a_daemon`, `a_missing_daemon_is_reported_and_audio_passes_through` |
| Host tools (host-gated) | `clap-validator validate` → 0 errors at every level; `pluginval --strictness-level 5` → pass | §3.5; recorded on the Windows host, not an in-repo test |

### WASAPI daemon (Windows host, `ABRAS_REQUIRE_WASAPI=1`)

| criterion | numeric bound | gate |
|---|---|---|
| Loopback hash / null | the equal-rate path is bit-exact through the queue; `--bypass` output is bit-identical to the input | `equal_rate_stream_is_bit_exact_through_the_queue` (`abras-wasapi/src/backend.rs`), `bypass_is_bit_exact` (`abras-wasapi/src/processor.rs`) |
| Loopback tone | 1 kHz captured at ±0.5 dB and ±1 Hz; render callback period within ±1 frame of the requested period | §4.4 runtime gate, host-gated; log recorded with the release evidence |
| Soak | 30 min loopback → render: 0 underruns/overruns after a 10 s warm-up; queue depth within [1, 4] periods; abs(drift_ppm) < 500 | §4.4, host-gated |
| Device switch | default output changed mid-run: `device_generation` increments, audio resumes within 500 ms, no daemon exit, control clients stay connected | §4.4, host-gated |
| Missing device | named refusal; `ABRAS_REQUIRE_WASAPI=1` turns an absent device into a hard failure | `platform_device_refusal_is_named_and_require_wasapi_turns_it_hard` |

## 5. Per-element BUILD / REUSE / GAP table

Status vocabulary: **REUSE** = exists and is used as-is; **PARTIAL** = exists but does not
meet the contract; **BUILD** = new; **GAP** = nothing usable exists. Every row carries
its acceptance gate; "test" means a named test that must fail when the feature is
sabotaged (the project's sabotage rule).

| # | Element | Status | Existing basis | Work | Measurable acceptance |
|---|---|---|---|---|---|
| 1 | Wire framing (v1 PCM, JSON control) | REUSE | `ipc.rs:42-70`, `PcmFrameHeader` :1803-1905 | keep v1; add `kind=2` keepalive | `abras-relay-protocol` round-trip test: every message parses byte-identically; unknown `kind`/flags rejected; sabotage removing the keepalive branch reds it |
| 2 | Portable transport (Unix socket / Windows named pipe) | BUILD | Unix-only `std::os::unix` in `ipc.rs` | `Transport` trait + two backends | connect/read/write/close parity test on Linux; Windows named-pipe test in CI; a 1 MiB PCM stream through both is byte-identical |
| 3 | Relay control extensions (`relay_hello`, `relay_stats`, `list_sources`, `set_room`, `set_head`, `meter_subscribe`, `reset_meters`) | BUILD | `Command` enum `ipc.rs:838-990` | new commands + codes; v1 fallback | request/response golden tests; v1 client still served; malformed/unknown id → named error; sabotage removing `code` reds it |
| 4 | PCM handshake v2 (rate, pre-roll, PDC, session_id) | BUILD | `parse_pcm_open` :1724-1775 | v2 fields, clamping, refusal codes | handshake matrix (rates × pre-roll) golden test; unsupported rate → `rate_unsupported`; rate mismatch in a frame closes with the named error |
| 5 | RT ring (daemon feed) | PARTIAL → BUILD | `PcmFeed` is `Mutex`+`Condvar` (`ipc.rs:2010-2056`); `ring.rs` stereo queue with counters | lock-free SPSC ring for relay mode; keep `PcmFeed` off-RT for the file path | producer/consumer stress: 10 M frames, 0 lost frames, 0 allocations; underrun/overrun counters exact; sabotage making the ring blocking reds the RT-latency test |
| 6 | Small reported pre-roll | BUILD | file path pre-buffers 8192+4096 (256 ms) | relay start threshold + clamp | depth trace over a 10-minute run stays in `[min, capacity]`; first wet frame exactly at `pre_roll_frames`; `pdc_frames` reported = measured impulse delay ±1 |
| 7 | Queue-depth / drift stats | BUILD | `PcmFeedStats` is test-only (`ipc.rs:1981-1998`) | production snapshot + `relay_stats` events | stats event at 10 Hz ±10%; counters monotonic; sabotage disabling the snapshot reds the soak test |
| 8 | Algorithmic latency reporting | REUSE | `run.rs:1733`, `state.latency_samples` (`ipc.rs:1195`) | surface in hello/handshake | reported equals `renderer.latency_samples()`; impulse test matches ±1 |
| 9 | PDC-total | GAP → BUILD | none | `pdc_frames` = pre-roll + latency; fixed per instance | plugin impulse test equals reported ±1; PDC change mid-session refused (`latency_change_requires_reactivate`) |
| 10 | Coarse output meter (`peak_l/r`) | PARTIAL / REUSE | `ipc.rs:1187-1188`; 42.9 dB/s decay is 5× PPM II | keep for v1; relay uses §2.6 | v1 telemetry test unchanged; relay meter test below |
| 11 | PPM/GR meters (input / GR / output) | BUILD | core `LimiterMeters`/`LimiterDisplay` (`meter.rs:374-492`) exists, never constructed daemon-side | meter events + watch gate | bit-identical raw banks vs in-process observe; PPM 24 dB/2.8 s at 60 fps and 1 kHz; sabotage zeroing GR reds it |
| 12 | Runtime room/head selector | GAP → BUILD | config startup-only (`config.rs:638-650`), renderer built once (`run.rs:1694-1708`), no opcode (`ipc.rs:838-990`) | `list/set` + chain swap + generation | list/round-trip; switch under load <50 ms, session survives, generation advances, latency unchanged; latency-changing switch refused |
| 13 | CLAP plugin shell | BUILD | none (bridge crate is harletty decoders, `abras-bridge/src/lib.rs:1-37`) | `abras-relay-clap` | `clap-validator` 0 errors; allocation counter 0 allocations over 10 k process calls; loads with daemon absent |
| 14 | VST3 plugin shell | BUILD | none | `abras-relay-vst3`, opt-in | `pluginval --strictness-level 5` pass on Windows; MSVC build only; license decision recorded |
| 15 | Host-down pass-through/reconnect | PARTIAL → BUILD | named error exists; no pass-through/reconnect | state machine §2.7 | kill/restart test: dry within 10 ms, wet within 2 s, no xrun, reported PDC constant |
| 16 | Windows daemon (WASAPI) | GAP → BUILD | `abras-pipewire` is Linux-only (`Cargo.toml:19`, CI excludes it) | `abras-daemon-core` split + `abras-wasapi` | Windows build/clippy; loopback tone level/frequency; 30-min soak; device switch <500 ms; bypass null test |
| 17 | Clock drift / async SRC | GAP → BUILD | none | PI-controlled resampler, bypass at equal rates | 500 ppm test signal tracked with <1 ms depth error; null test bit-exact when rates match; underrun/overrun counters exact |
| 18 | HeSuVi 14-ch WAV export | REUSE + BUILD | `wav.rs:56-122`; channel order in the roadmap :2545-2552 | exporter + 24,000-sample/−2 dBFS normalization | channel-order golden test vs the two sources; 24,000 frames; peak −2.00 dBFS ±0.01; re-parse round-trip |
| 19 | Equalizer APO config generation | BUILD | none | text writer (`Device/Channel/Copy/Convolution/Preamp/Filter`) | golden config test; IR rate equals device rate; linear-phase latency note emitted |
| 20 | Acceptance criteria | MISSING → this document | — | §3.5, §4.4, table column above | each gate lists a command and a threshold; fixture-gated tests fail loudly when the fixture is absent |

## 6. Milestones and gate order

| milestone | contents | gate |
|---|---|---|
| M0 | `abras-relay-protocol` + v2 wire tests + portable transport (Linux side) | `cargo test -p abras-relay-protocol`; v1 compatibility suite green |
| M1 | daemon: handshake v2, pre-roll/queue/PDC, stats, meters, room/head selector, RT ring (Linux daemon first) | `cargo test -p abras-pipewire`; relay integration test with a mock plugin client; all sabotage legs red/green recorded |
| M2 | CLAP shell + host-down/reconnect + allocation/lock gates | `clap-validator` 0 errors; allocation counter 0; kill/restart test |
| M3 | VST3 shell (license decision first) | `pluginval` strictness 5 on Windows; MSVC build |
| M4 | `abras-daemon-core` split + `abras-wasapi` + Windows CI job | Windows build/clippy; host-gated WASAPI tests with `ABRAS_REQUIRE_WASAPI=1` |
| M5 | HeSuVi WAV + APO config exporters | golden tests above |

M0/M1 can land on Linux with no Windows dependency; M2 needs M1; M3 is blocked on the
VST3 SDK license decision; M4 needs the core split (one wave, `abras-pipewire` green
throughout). No relay fixer is dispatched until the lead accepts this contract.

## 7. Open decisions and risks

1. **VST3 SDK license** (GPLv3 vs Steinberg proprietary) — blocks M3 distribution; CLAP
   is unaffected.
2. **Named-pipe transport**: use the `interprocess` crate (local sockets over Unix
   sockets/named pipes) or hand-roll over `std::os::windows::io`; decision at M0, license
   check first.
3. **Loopback capture backend**: `wasapi-rs` vs the `windows` crate directly; cpal 0.18 is
   already vendored for output only (`abras-core/Cargo.toml:26`) and is not known to
   expose loopback — verify at M4.
4. **One session per daemon**: a DAW with several relay instances needs one daemon per
   instance (distinct socket names) or a future mixer daemon. Documented as a v1 limit;
   `session_busy` is explicit, never silent.
5. **Latency invariance across rooms/heads**: if the engine cannot guarantee equal
   latency for every selectable chain, the selector degrades to restart-only with the
   named error; measure before promising runtime switching.
6. **Windows CI has no audio device**: runtime WASAPI tests are host-gated and must be
   run on the Windows machine with the evidence recorded; they are never silently
   skipped (`ABRAS_REQUIRE_WASAPI=1`).

## Appendix A — constants

| constant | value | source |
|---|---|---|
| `RELAY_PROTOCOL_VERSION` | 2 | this contract |
| supported rates | 44100, 48000, 88200, 96000, 176400, 192000 | §2.4 |
| relay idle timeout | 60 s | §2.3 |
| keepalive interval | 5 s | §2.3 |
| pre-roll clamp | `[2*quantum + 256, queue_frames/2]`, 64-frame grid | §2.2 |
| queue min / capacity | 5 ms / 100 ms (64-frame grid) | §2.5 |
| PPM Type II | 24 dB / 2.8 s = 8.571428 dB/s; hold 1.5 s; floor −60 dB | `meter.rs:263-272` |
| reconnect retry | 250 ms, backoff to 2 s; Live within 2 s | §2.7 |
| crossfades | dry↔wet 10 ms; room/head 20 ms | §2.7/§2.8 |
| meter rate | 1..=30 Hz default 30 | §2.6 |
| stats rate | 1..=10 Hz default 10 | §2.1 |
| WASAPI period | 10 ms default, 3–20 ms | §4.2 |

## Appendix B — session sequence

```text
plugin worker                              daemon
  connect control ───────────────────────► accept
  {"v":2,"cmd":"relay_hello","protocol":2} ─► {"ok":true,"relay":{...}}
  {"v":2,"cmd":"list_sources"} ─────────────► rooms/heads
  {"v":2,"cmd":"set_room","id":"control-room"} ► {"ok":true,"active":{...,"generation":1}}
  connect pcm ────────────────────────────► accept
  {"v":2,"cmd":"pcm_open","mode":"relay",...} ► {"ok":true,"pcm":{pre_roll_frames,pdc_frames,...}}
  {"v":2,"cmd":"meter_subscribe","hz":30} ──► ok (events start)
  {"v":2,"cmd":"relay_stats","hz":10} ──────► ok (events start)
  ◄──────────── meter / relay_stats events (session_id, seq)
  v1 PCM audio frames ──────────────────────► render → processed frames back
  kind=2 keepalive every 5 s when idle ───► refresh timeout
  kind=1 flush on host seek ──────────────► drop queue, re-base
```

