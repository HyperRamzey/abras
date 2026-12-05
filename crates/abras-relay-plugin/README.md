# abras-relay-plugin — design record

Status: **implemented 2026-12-03**. The core is green against a loopback mock of the
v2 relay daemon; measured evidence is in
`target/agent-logs/release/w1-relay-plugin.log` (28 tests: 21 lib + 6 contract + 1
allocation gate; six sabotage legs red by name, then restored green) with the lane report
in `target/agent-logs/release/w1-relay-plugin.md`. Where this document and the code
differ, the code is authoritative. Deviations from the design text as written:

- **No plugin factory, descriptor, or host types live here.** This crate is the
  host-agnostic core; `abras-relay-clap` (v1) and the VST3 shell own their ABI, their
  parameter trampolines and their latency publication.
- **There is no wet return.** The v2 PCM plane is client→daemon only (§1), so `process()`
  returns the host's dry mix delayed by the daemon's reported PDC. The daemon design's
  "wet" wording is not implementable without the daemon sending audio back on the PCM
  socket — a protocol change, not a plugin change.
- An in-flight p4 refactor moves the worker internals onto `abras-relay-protocol`'s
  `RelayClient`. The public API in §2 and the semantics in §3–§7 are the contract and do
  not change.

The wire contract is `crates/abras-relay-protocol/README.md` and
`docs/design/windows-relay-design-2026-12-02.md`; this document says how the shared
plugin core consumes that wire and what the shells may rely on.

## 0. Boundary: what the core owns and what the shells own

| the core owns | the shell owns |
|---|---|
| connecting the two v2 planes, hello/negotiation, `pcm_open`, stats/meter subscription | the plugin factory/descriptor and every exported ABI entry |
| the RT-safe audio path and the PDC delay line | host parameter registration and automation dispatch |
| parameter atomics and coalesced `set_room`/`set_head` | mapping host parameter ids onto `ParamId` |
| `abras-relay-state/1` serialization | storing the state blob (`getState`/`setState`, CLAP state extension) |
| reconnect/busy/pass-through behaviour | publishing latency (`setLatencySamples`, CLAP latency extension) |
| panic containment on `process` | panic containment on every non-RT ABI export |

`#![forbid(unsafe_code)]`; no `clack`, no `vst3`, no `build.rs`, no C++ toolchain.
Dependencies are `abras-relay-protocol`, `serde_json`, `thiserror`; `abras-alloc-gate`
is a dev-dependency for the allocation gate.

## 1. The dry-PDC reality

The v2 PCM plane is **client → daemon**. The daemon reads ABR1 audio frames and renders
them to its own output device; it never writes audio back on that socket. Therefore:

- `process()` cannot return processed audio. It copies the host's stereo input to its
  output **delayed by the daemon's `pdc_frames = pre_roll_frames + latency_samples`**
  from the `pcm_open` reply (§6). What the host monitors through the plugin is then
  time-aligned with what the daemon emits on the physical output.
- With no session (disconnected, busy, refused, or before activate) the reported latency
  is **0** and the output is direct pass-through: the host compensates nothing.
- The delay length is fixed for the activation. The core never rewrites it after
  `open_session`, because VST3 forbids a latency change while the processor is active.
  The 5 ms equal-gain ramp exists only as a defensive path if a future shell reopens a
  delay at a different length; it is not used to track daemon changes mid-activation.
- If the daemon ever reports a different PDC, the shell must **deactivate and reactivate**
  (the daemon refuses a latency-changing selector while a session is open with
  `latency_change_requires_reactivate`).

Do not describe the output as a wet/processed return in a shell UI. It is a PDC-aligned
dry monitor path. A wet return requires the daemon to send ABR1 audio frames back (new
protocol version); nothing in this crate pretends otherwise.

## 2. Public API

Everything below is `pub` at the crate root unless noted.

### 2.1 Types

| item | shape | notes |
|---|---|---|
| `Status` | `Disconnected, Connecting, Live, Busy, Error` (`repr(u8)`) | `from_u8`, `as_str`, `is_live` |
| `SessionReport` | `status, rate, latency_frames, pre_roll_frames, queue_frames, quantum, session_id, message: Option<String>` | result of `open_session` |
| `ProcessReport` | `frames, pushed, dropped_total, bypassed, panicked` | result of one `process` |
| `RestoreReport` | `room, head, meter, bypass, notes: Vec<String>` | result of `restore` |
| `ShellConfig` | `control_path, pcm_path, open_timeout, io_timeout, retry_initial, retry_max, busy_retry, keepalive, max_block_frames` | `Clone + Debug` |
| `ParamId` | `Room, Head, Meter, Bypass` | `ALL`, `key()`, `name()`, `is_bool()` |
| `ParamKind` | `Stepped, Bool` | how a host renders the parameter |
| `ParamDesc` | `id, name, kind, value, default_value, count` | `count == 0` for bools |
| `PersistedState` | `room, head, meter, bypass` | re-exported from `state` |
| `StateError` | `NotJson, NotAnObject, WrongSchema, Field` | `thiserror`, re-exported |

### 2.2 `ShellCore`

| method | signature | thread |
|---|---|---|
| `new` | `fn new(config: ShellConfig) -> Self` | any; no I/O, reads env/sabotage flags |
| `config` | `fn config(&self) -> &ShellConfig` | any |
| `open_session` | `fn open_session(&mut self, rate: u32, max_frames: u32) -> SessionReport` | activate only; blocking, bounded by `open_timeout` |
| `close_session` | `fn close_session(&mut self)` | deactivate/teardown; joins the worker |
| `is_open` | `fn is_open(&self) -> bool` | any; true iff `Live` |
| `process` | `fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) -> ProcessReport` | **RT thread only** |
| `set_param` | `fn set_param(&self, id: ParamId, value: u32)` | host/UI thread; atomic |
| `param_value` | `fn param_value(&self, id: ParamId) -> u32` | not RT (may lock) |
| `params` | `fn params(&self) -> [ParamDesc; 4]` | not RT |
| `sources` | `fn sources(&self) -> Sources` | not RT; daemon `list_sources` |
| `selected_room` / `selected_head` | `fn ...(&self) -> Option<String>` | not RT |
| `latency_frames` | `fn latency_frames(&self) -> u32` | any (atomic); publish once per activation |
| `stats` | `fn stats(&self) -> RelayStats` | not RT; last `relay_stats` event |
| `meters` | `fn meters(&self) -> MeterPayload` | not RT; last `meter` event |
| `queue_depth` | `fn queue_depth(&self) -> u32` | any (atomic); frames queued for the daemon |
| `status` | `fn status(&self) -> Status` | any (atomic) |
| `status_text` | `fn status_text(&self) -> Option<String>` | not RT (locks) |
| `pcm_attempts` / `sent_frames` | `fn ...(&self) -> u64` | any; diagnostics/tests |
| `state_json` | `fn state_json(&self) -> String` | host state thread |
| `restore` | `fn restore(&self, text: &str) -> Result<RestoreReport, StateError>` | host state thread |

### 2.3 Configuration and free items

| item | notes |
|---|---|
| `ShellConfig::local(control)` | derives the PCM path as the daemon's sibling (`abras-pipewire.sock` → `abras-pipewire.pcm.sock`; otherwise append `.pcm`) |
| `ShellConfig::fast(control)` | test/rapid-activate timings: 300 ms open, 50 ms I/O, 10→40 ms reconnect, 50 ms busy, 100 ms keepalive |
| `ShellConfig::from_env()` | `ABRAS_DAEMON_SOCKET`, then `PIPEWIRE_RUNTIME_DIR`, then `XDG_RUNTIME_DIR`; no I/O |
| `ShellConfig::default()` | 500 ms open, 100 ms I/O, 250 ms→2 s reconnect, 2 s busy, 5 s keepalive, 4096-frame default block |
| `SOCKET_FILE` | `abras-pipewire.sock` |
| `pcm_socket_path(control)` | the sibling rule above |
| `IDLE_TIMEOUT` | the daemon's 60 s relay idle window (warn before it) |
| `METER_HZ` | 30; meter subscription rate requested on the control plane |

## 3. How the shells consume it

One `ShellCore` per plugin instance, owned by the processor (not shared).

1. Construct in `init`/`createInstance` with `ShellConfig::from_env()` (or an explicit
   socket). `new` does no I/O: the contract's "init does no I/O" rule holds.
2. In activate/setup, call `open_session(host_rate, max_frames)`. It blocks up to
   `open_timeout` (500 ms default) while it connects, negotiates, subscribes and opens
   the PCM session. Publish `report.latency_frames` to the host immediately and freeze
   it for the activation (VST3 `setLatencySamples`, CLAP latency extension).
3. In the audio callback call only `process`. It accepts any block length up to the
   activated maximum; the shortest of the four slices wins. Keep `ShellCore` in the
   processor: `process` takes `&mut self`.
4. `set_param` from the host/UI thread. Out-of-range stepped values are validated by the
   worker against the latest `list_sources`; booleans clamp to 0/1.
5. `state_json`/`restore` on the host's state thread only. The shell stores the string
   (VST3 `IComponent::getState`/`setState`, CLAP state extension).
6. `close_session` in deactivate/teardown. It signals the worker and joins it; a panicked
   worker's join result is ignored rather than unwrapped.

Panic boundary:

- **CLAP:** `clack` 0.2.0 already routes every exported entry through `catch_unwind`.
  `process` is additionally contained inside the core (direct dry copy, `panicked` flag).
- **VST3:** the `vst3` crate does **not** wrap entries. The shell must wrap every
  exported entry (`init`, `getState`, `setState`, `process`, parameter calls) in
  `catch_unwind` and return the ABI failure value. Do not rely on the core for non-RT
  exports.

Concurrency: never call `open_session`, `close_session`, `state_json` or `restore`
concurrently with `process`, and never call the locking getters from the audio thread.

## 4. Parameters

| id | kind | default | count |
|---|---|---|---|
| `Room` | stepped index into `sources().rooms` | 0 | `rooms.len().max(1)` |
| `Head` | stepped index into `sources().heads` | 0 | `heads.len().max(1)` |
| `Meter` | bool | 1 (meters on) | 0 |
| `Bypass` | bool | 0 | 0 |

`set_param` only stores an atomic. The worker coalesces changes into at most one
`set_room`/`set_head` per tick and resolves the index against the latest
`list_sources`; a value past the end falls back to index 0. There is no automation
ramp inside the core: a host that writes a stepped parameter while live gets the
daemon's selector switch, not a crossfade. Bypass silences the send to the daemon and
leaves the dry path intact.

## 5. State: `abras-relay-state/1`

`state_json()` emits:

```json
{"schema":"abras-relay-state/1","room":"studio","head":"synth","meter":true,"bypass":false}
```

- A missing or foreign `schema` is refused by name (`StateError::WrongSchema`), as is a
  non-object or a wrongly typed field. Unknown fields are ignored (forward-compatible).
- Absent `meter` defaults to `true`, absent `bypass` to `false`; absent `room`/`head`
  stay unset (the daemon's first entry applies).
- An unknown room/head id falls back to the first listed entry and is named in
  `RestoreReport::notes`; an id restored before `list_sources` arrives is kept
  explicitly and resolved by the worker once the list is known.
- `state_json`/`restore` never perform I/O; they only touch parameter atomics and the
  source/selection snapshots.

## 6. Session semantics

`Disconnected → Connecting → Live`, with `Busy` while another instance owns the
daemon's single relay session and `Error` for a named refusal such as
`rate_unsupported`. Losing the session returns to `Disconnected`; the worker reconnects
on the configured backoff and comes back `Live` without changing the reported latency.

- **Hello:** the daemon's rate list, `latency_samples` and `session_busy`. A busy hello
  keeps the core dry; `pcm_open` is retried only on `busy_retry` (2 s default), so a
  second instance never storms the daemon.
- **Subscription:** `relay_stats` at 10 Hz, `meter_subscribe` at `METER_HZ` (30, or 0
  while the Meter parameter is off), then `list_sources`. Stats and meter events are
  parsed into the snapshots returned by `stats()`/`meters()`; the queue depth is
  published as an atomic.
- **PCM open:** `pcm_open` with `mode: relay`, two channels, `f32le`,
  `pre_roll_frames: 0` (the daemon clamps it to
  `[ceil64(2*quantum + 256), queue/2 rounded down to 64]`), `block_frames:
  max_frames`. The reply's rate must match the host rate; `pdc_frames` drives both the
  report and the delay line.
- **Audio:** ABR1 28-byte little-endian header, audio frames chunked at ≤ 8192 frames,
  keepalive every 5 s when no audio flows. A host seek/stop sends one kind=1 `flush`
  (`ShellCore::flush` → `send_flush`), which makes the daemon drop its queued tail and
  re-base the timeline; otherwise the daemon owns it. The preallocated ring drops the
  newest block when full and reports the
  cumulative count through `ProcessReport::dropped_total`; the daemon's own queue target
  is visible through `stats()`/`queue_depth()`.
- **Selectors:** `set_room`/`set_head` are applied **before** `pcm_open` (the daemon
  refuses latency-changing switches while a session is open). While live, a refusal is
  remembered and not re-sent every tick.
- **Idle:** the daemon closes a relay session after `IDLE_TIMEOUT` (60 s) without
  traffic; the core's keepalive is what prevents that.

## 7. RT safety and the error boundary

`process()` performs only atomic loads/stores, a preallocated ring push and the
preallocated delay line. No allocation, no lock, no syscall, no unbounded loop. A panic
inside it is caught (`catch_unwind(AssertUnwindSafe)`), the block is emitted as a direct
dry copy, and `ProcessReport::panicked` is set. `ABRAS_SABOTAGE_PLUGIN_NO_CATCH` removes
the guard for the sabotage leg only.

The sabotage switches are read once in `ShellCore::new`, never on the RT path, so the
first `process` call cannot allocate. The ring and delay line are allocated in
`open_session`; the ring is sized from the daemon's queue window and twice the maximum
block (minimum 1024 frames), the delay line from the queue half plus a 16,384-frame
algorithmic-latency allowance.

Everything else (connect, JSON, source resolution, stats parsing) runs on the worker
thread. Mutex poisoning is tolerated: snapshots fall back to defaults rather than
panicking a host thread.

## 8. Sabotage switches

Exactly `"1"` or `"true"` enables a switch; all are read in `ShellCore::new`.

| switch | effect | red test |
|---|---|---|
| `ABRAS_SABOTAGE_PLUGIN_ALLOC` | one allocation per `process` call | 10,000-block allocation gate (`left: 10000 / right: 0`) |
| `ABRAS_SABOTAGE_PLUGIN_LATENCY` | report `pdc + 1`, still apply `pdc` | latency/impulse test (`3026` vs `3025`) |
| `ABRAS_SABOTAGE_PLUGIN_STATE` | omit `room` from the state JSON | state round-trip (`Null` vs `"studio"`) |
| `ABRAS_SABOTAGE_PLUGIN_NO_CATCH` | let `process` unwind | panic containment |
| `ABRAS_SABOTAGE_PLUGIN_RECONNECT` | never reopen a lost session | reconnect (`sessions=1 status=Disconnected`) |
| `ABRAS_SABOTAGE_PLUGIN_BUSY` | retry `session_busy` with no backoff | busy test (`10 attempts` vs ≤ 8 in 300 ms) |

## 9. Tests and evidence

```sh
cargo test -p abras-relay-plugin                      # 28 tests: 21 lib + 6 contract + 1 alloc gate
cargo clippy -p abras-relay-plugin --all-targets -- -D warnings
cargo fmt -p abras-relay-plugin -- --check
```

The contract tests run against a loopback mock daemon over real Unix sockets
(`tests/common/mod.rs`): no live `abras-pipewire` process and no audio device are
needed. The mock can report busy, drop the first PCM session to exercise reconnection,
and serve configured PDC/pre-roll/queue values. The allocation gate uses
`abras_alloc_gate::GLOBAL` and asserts `disarm() == 0` across 10,000 blocks of
1/32/512/512 frames.

Measured on 2026-12-03 (mock: `pdc_frames = 2304 + 721 = 3025`):

- impulse emerges at exactly output frame 3025; `latency_frames()` == 3025;
- a dropped session returns to `sessions=2, status=Live` within the 2 s bound, ≤ 20
  `pcm_open` attempts;
- a busy daemon stays dry at latency 0, ≤ 8 attempts in 300 ms;
- `relay_stats`/`meter` events populate `stats()`/`meters()`;
- a missing daemon reports `Disconnected` and passes audio through untouched;
- 10,000 `process` calls at 1/32/512/512 frames allocate 0 times.

Transcripts: `target/agent-logs/release/w1-relay-plugin.log`. Lane report with the
sabotage evidence and the v1/v2 API handoff: `target/agent-logs/release/w1-relay-plugin.md`.

Because other release lanes hold the default `target/` build-directory lock, the lane
runs used `CARGO_TARGET_DIR=target/w1-relay-plugin --offline`. Same compiler and flags;
only the output directory differs.

## 10. Known gaps

- **No wet return.** The v2 PCM plane has no daemon→client audio path. A processed
  return needs a protocol version that sends ABR1 frames back; until then the output is
  the PDC-aligned dry monitor path described in §1.
- **Latency is fixed per activation.** A daemon PDC change requires reactivation; the
  core never rewrites the reported latency while active.
- **No sample-accurate transport.** The wire has audio/flush/keepalive frames and a
  session position, but no host playhead/tempo/seek command. The core sends a kind=1
  flush on host seek/stop but no transport, and must not be presented as a
  transport-aware processor.
- **No editor/GUI.** `stats()`, `meters()`, `status()` and `sources()` are the data an
  editor needs; drawing is the shell's job.
- **No offline render path.** `open_session` connects to a real daemon; with none
  present the core reports `Disconnected` and passes audio through at latency 0.
- **Windows is untested by this crate.** The named-pipe backend lives in
  `abras-relay-protocol`; the mock here is Unix-socket only, so the Windows shell must
  carry its own load/absence tests.
