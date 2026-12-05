# Daemon lifecycle + live XTC — design (2026-12-04)

Read-only design for two Known-limitations bullets. Line numbers are against the working
tree at `58dac49` + the uncommitted PPM edits; **the PPM lane owns `run.rs`/`main.rs`, so
every `run.rs`/`main.rs` wiring line below is a change list for after that lane lands.**
Nothing here has been edited.

- (a) A daemon the GUI spawned outlives the GUI, and there is no way to ask a daemon to
  stop except SIGTERM or `systemctl stop` (which only works for the unit).
- (b) A changed `engine.xtc` cannot reach a running daemon: `--bundle` is startup-only
  (`audition.rs:1021-1034`), so the GUI either restarts the host and drops the stream or
  silently keeps rendering the old canceller.

The two share one mechanism: a control-plane verb that mutates the running daemon's
lifetime/config instead of requiring a process restart.

---

## 0. Ground truth

### Control plane

- v1 is a JSON-line protocol, `PROTOCOL_VERSION = 1` (`ipc.rs:132`); message table at
  `ipc.rs:24-45`; `Command` enum at `ipc.rs:1542-1569`; `parse_request` at
  `ipc.rs:1603-1722`; unknown command refuses and lists every verb (`ipc.rs:1715-1719`);
  `respond` dispatches at `ipc.rs:2985-3080`. Unknown commands are errors, never defaults.
- Relay v2 commands are routed separately by `is_relay_command` (`ipc.rs:2970-2981`); the
  v1 verbs must stay out of that set.
- Two servers: `IpcServer` (`ipc.rs:2418-2429`, `start_with_relay` `:2450-2470`, `stop`
  `:2474-2481`) and `PcmServer` (`ipc.rs:3998-4058`). Both have a private
  `shutdown: Arc<AtomicBool>` and the accept loop keeps a **local** connection count
  `let active = Arc::new(AtomicUsize::new(0));` (`ipc.rs:2598`), decremented by
  `ConnectionSlot` (`ipc.rs:2634-2640`). That count is not observable from the run loop.
- `PcmFeed::is_active()` is `session_open && started` (`ipc.rs:3855-3860`); a client
  disconnect calls `feed.end_session()` (`ipc.rs:4365`), so `is_active` correctly drops
  when the GUI dies.
- `RelayState::session_busy()` (`relay.rs:1090-1092`) is the authoritative "a DAW holds
  the one relay session" flag.
- `ControlState` (`ipc.rs:1023-1055`) already has the pattern a live command should copy:
  a one-slot mailbox drained by the render block with `try_lock` (never blocks the
  callback; `take_pose` `ipc.rs:1279-1300`) and lock-free telemetry published through
  `LiveTelemetry` atomics (`ipc.rs:733-775`) and merged in `snapshot()` (`ipc.rs:1328`).

### Run loop

- `signal::install()` at `run.rs:2966`; a 100 ms timer quits the loop when the flag is set
  (`run.rs:2967-2978`); `opts.quit_after` is a one-shot timer (`run.rs:2980-2986`,
  `ConnectOptions.quit_after` `run.rs:59-72`); teardown disconnects the nodes, stops both
  servers, and returns a report (`run.rs:2990-2997`, `:3040`).
- `ControlState` is built at `run.rs:2732-2751`, `build_processors` at `run.rs:2700-2703`,
  the IPC server starts at `run.rs:2771`. The measured head is in scope for all three.
- `--quit-after-ms` already exists as a test/probe aid (`main.rs:135-137`); the new idle
  flag is the production sibling.

### XTC today

- `SinkConfig.xtc` and the four knobs (`config.rs:403-414`), defaults (`:446-449`),
  `xtc_config()` (`:887`), `xtc_latency_samples()` (`:903`).
- Startup-only by construction: `Processors` comment says "no runtime arm/disarm: arming
  one mid-stream would change latency and reset state, which the relay refuses by design"
  (`run.rs:319-320`). `relative_latency()` (`run.rs:339-343`) feeds both the dry-path
  delay (`run.rs:2717`) and the published PDC (`run.rs:2716`).
- Build: `from_hrirs` with the nearest measured directions for the two speakers, else
  `from_sphere` (`run.rs:787-819`; `xtc.rs:336`, `:393`). `XtcProcessor` is
  `Clone + Send`, plain vectors (`xtc.rs:305-327`), `config()` at `:428`, `latency_samples`
  at `:433-435`.
- The adaptive delay is not constant across all legal geometries:
  `default_modeling_delay` = `taps/2` only while that covers the longest propagation path
  (`xtc.rs:598-604`), and a validated 384 kHz / 0.9 m design exceeds it. Any live knob
  that can move `max_propagation_delay_samples` must be checked against the live latency.
- Head lock: a relay head swap is refused while XTC is armed because the canceller is
  paired to the startup HRIRs (`relay.rs:551-554`, `:869-881`). A live XTC rebuild must
  reuse the startup head, never re-resolve one.
- Bundle conflict rule: `apply_bundle_with` compares each typed `--xtc*` flag against the
  bundle value and refuses a disagreement by flag name (`config.rs:1034-1049`,
  `ConfigError::BundleXtcConflict` `error.rs:74-77`); identical duplicates are accepted.
  `ExplicitSources` is `Debug + Clone + Default + PartialEq + Eq` (`profile_bundle.rs:581-611`),
  so the daemon can retain the startup flag set.
- Startup conflict refusal is reachable from `main.rs` only: `explicit_sources`
  (`main.rs:266-276`, over the `BUNDLE_CONFLICTS` table `:224-258`, xtc ids `:252-256`)
  is passed to `apply_bundle_with`
  (`main.rs:501-507`) and then dropped. A live verb needs it retained.

### GUI host start/stop

- `HostLauncher::launch(&self, control, bundle) -> Result<(), AuditionRefusal>` has no
  ownership handle and no stop (`audition.rs:272-280`).
- Linux path: bundle → spawn directly; otherwise `timeout 2 systemctl --user enable --now
  abras-pipewire.service`, then a detached spawn fallback (`audition.rs:303-332`);
  `pipewire_args` (`:355-370`), `spawn_pipewire` discards the `Child` (`:388-399`).
  Readiness is a PCM connect (`host_ready` `:406-408`, `HOST_START_WAIT` 2 s `:149`,
  `wait_for_host` `:416-427`). `ensure_host` only launches when the PCM plane is not
  serving (`:1039-1069`); a failure after launch returns `HostStartFailed` (`:1059-1067`).
- `AuditionRefusal` (`audition.rs:181-203`) has no "not mine" variant.
- The GUI daemon playback window already says out loud that it cannot push config to a
  running daemon (`main.rs:7922-7923`, `:5493-5496`).
- The systemd unit is `Type=simple`, `Restart=on-failure`, `RestartSec=2`
  (`master-setup.sh:332-335`), so a clean exit 0 (both SIGTERM today and `shutdown` here)
  does not trigger a restart.
- An MCP `daemon_stop` already exists but is unit-only and refuses with `unit_absent`
  when the unit file is missing (`mcp_main.rs:577-626`, tool text `:1154-1162`, tests
  `abras-cli/tests/mcp_protocol.rs:766`). It cannot stop a GUI-spawned host.

---

## 1. Daemon lifecycle

### 1.1 `shutdown` command

Wire: `{"v":1,"id":<n>,"cmd":"shutdown"}`. No fields. Reply is the ordinary snapshot
(`ok_reply`), then the daemon exits 0.

- Add `Command::Shutdown` to the enum (`ipc.rs:1542-1569`) and a parse arm in
  `parse_request`; add `shutdown` to the unknown-command list (`ipc.rs:1717`) and to the
  message table (`ipc.rs:29-38`).
- `ControlState` gains `shutdown: AtomicBool` (next to `pending_recenter`,
  `ipc.rs:1023-1055`) with `request_shutdown()` / `shutdown_requested()`. Always compiled;
  the sabotage read lives there (§1.6).
- `respond` arm (`ipc.rs:3002-3076`):
  ```rust
  Command::Shutdown => {
      let reply = ok_reply(id, &control.snapshot());
      shutdown_after_reply = true;   // local, acted on after stream.write_all
      reply
  }
  ```
  Setting the flag after the write (not inside the arm) makes the reply strictly ordered
  before the 100 ms quit poll. `IpcServer::stop` only joins the accept thread and unlinks
  the socket; it never closes an accepted connection, so even the current ordering would
  deliver the reply, but strict is free here.
- Idempotence: a second `shutdown` while the listener is still up replies ok again. Once
  the listener is gone the client gets EOF, which a Stop path must treat as success.
- Do **not** route it through the relay set; `is_relay_command` (`ipc.rs:2970-2981`) must
  still return false for `shutdown`.
- Do **not** refuse it while a relay session is open: `shutdown` is an explicit operator
  intent; the CLI already exposes a destructive-annotated unit stop
  (`mcp_main.rs:1154-1162`). Idle reaping (§1.3) is the path that must respect sessions.

### 1.2 Run-loop exit predicate

In `run.rs`, the signal timer closure (`:2967-2978`) becomes the single exit predicate:

```rust
if signal.load(SeqCst) || control.shutdown_requested() {
    exit_reason.set("shutdown");
    main_loop.quit();
}
```

plus the idle branch (§1.3). Teardown (`:2990-2997`) is unchanged, so both servers unlink
their sockets and the process returns `Ok(report)` → exit 0. `RunReport` gains
`exit_reason: &'static str` (`"signal" | "shutdown" | "idle" | "quit_after" | "stream_error"`)
for the report line and for tests; it is optional and additive (`run.rs:76-100`).

No new thread, no new timer: reuse the existing 100 ms cadence.

### 1.3 Idle reaping

New flag: `--idle-exit-secs <SECS>`, default `0` (off), accepted range `0` or
`10..=86400`. `main.rs` maps it to `ConnectOptions.idle_exit: Option<Duration>` next to
`quit_after` (`run.rs:59-72`, construction `main.rs:543-547`).

Idle at instant `t` means **all three**:

1. `control_connections == 0`,
2. `!pcm_feed.is_active()` (`ipc.rs:3855-3860`),
3. `!relay.session_busy()` (`relay.rs:1090-1092`).

Plumbing for (1): move the `active` counter out of `accept_loop_capped` (`ipc.rs:2598`)
into `IpcServer` (created in `start_with_relay`, `:2450-2470`) and expose it, e.g.
`pub fn connection_gauge(&self) -> Arc<AtomicUsize>`. `ConnectionSlot` (`:2634-2640`) is
unchanged, so the count cannot leak. The run loop clones the `Arc` before
`main_loop.run()`; the timer closure does one relaxed load per 100 ms.

`IdleWatch` is a pure struct in `run.rs`:

```rust
struct IdleWatch { window: Duration, since: Option<Instant> }
impl IdleWatch {
    // true exactly once, when idle has held continuously for `window`
    fn poll(&mut self, now: Instant, idle: bool) -> bool;
}
```

Behaviour: a busy poll clears `since`; the first idle poll starts the clock; the watch
fires on the first poll where `now - since >= window`. So with `N` seconds the earliest
exit is `start + N` and the latest is `start + N + 100 ms`, and a connection that arrives
one poll before the deadline cancels the reap. A freshly bound daemon with no client is
idle from its first poll; the GUI's host-start wait is 2 s (`HOST_START_WAIT`,
`audition.rs:149`), far inside the window, and its control client connects as soon as the
window opens.

Who sets it:

- **GUI spawn path only**: `pipewire_args` (`audition.rs:355-370`) appends
  `--idle-exit-secs 120` (a `const IDLE_EXIT_SECS`), for both the bundle and non-bundle
  spawn. 120 s survives a GUI crash plus a restart attempt and still cleans up in two
  minutes.
- **Never the systemd unit**: its `ExecStart` is fixed (`master-setup.sh:333`), so the
  installed service runs with the default `0` and lives until `systemctl stop`.
- A hand-run `abras-pipewire --connect` also keeps the default and never reaps.

The GUI's control client holds a connection for as long as the window needs the host, so
"GUI open, nothing playing" does not reap; "GUI closed" does. A paused PCM session keeps
`started = true`, so pausing a track does not reap either.

### 1.4 GUI Stop semantics

Change the launcher contract (`audition.rs:272-280`) to return ownership and accept a stop:

```rust
pub enum HostLease { Unit, Spawned { child: Arc<Mutex<std::process::Child>> } }

pub trait HostLauncher: Send + Sync {
    fn launch(&self, control: &Path, bundle: Option<&Path>) -> Result<HostLease, AuditionRefusal>;
    fn stop(&self, control: &Path, lease: &HostLease) -> Result<(), AuditionRefusal>;
}
```

- `spawn_pipewire` (`audition.rs:388-399`) returns the `Child` instead of `()` and keeps
  it in the lease. `SystemHost::launch` (`:295-332`) returns `Unit` when `systemctl
  --user enable --now` succeeds, `Spawned` when it falls back to a spawn (and always for
  the bundle path).
- `SystemHost::stop`:
  - `Unit` → `timeout 2 systemctl --user stop abras-pipewire.service` (the same command
    and timeout style as launch, `audition.rs:315-322`).
  - `Spawned` → open the control socket, send `{"v":1,"cmd":"shutdown"}`, read one line,
    then poll `child.try_wait()` for up to 2 s; if it is still alive, `Child::kill()` as
    the backstop. The clean path is the new verb; the kill is only for a wedged daemon.
- `DaemonAudition` stores `lease: Mutex<Option<HostLease>>` in `Shared` (`:911-921`), sets
  it after a successful `launch` (`:1058`), and exposes `owns_host()` and
  `stop_host() -> Result<(), AuditionRefusal>`. `stop_host` returns
  `AuditionRefusal::NotOwned` (new variant, Display arm `:205-237`) when the lease is
  `None`: the host was already serving when this window first looked (`ensure_host`
  `:1045-1047`) or was started by another client. The message names the manual command:
  "the audio host was started outside this window; stop it with `systemctl --user stop
  abras-pipewire.service`".
- If `launch` succeeded but the PCM plane never binds within `HOST_START_WAIT`, drop the
  lease and best-effort stop before returning `HostStartFailed` (`:1059-1067`). Otherwise
  a later Stop could kill an unrelated host that appeared in between.
- `enable --now` on an already-active unit is a successful no-op, so `Unit` is not proof
  of first start. The PCM-plane pre-check makes that case return before `launch`; the
  remaining race (unit active but wedged) is acceptable and documented: stopping the unit
  is what the operator asked for.
- UI (gui-wiring owns `main.rs`): in the daemon Playback window (`main.rs:7945-8250`) add
  a "Stop audio host" button plus a status line naming the lease kind. Enabled only when
  `audition.owns_host()`; disabled with the `NotOwned` text otherwise. The button calls
  `stop_host` on a worker, never on the egui thread (the 2 s waits).

### 1.5 CLI / MCP (optional, closes the same gap)

`daemon_control("stop")` (`mcp_main.rs:577-626`) currently refuses `unit_absent` when the
unit file is missing (`:595-603`). Fall back to the control-socket `shutdown` when a
socket resolves, keeping `unit_absent` only when neither exists. Tests extend the existing
sandbox cases (`abras-cli/tests/mcp_protocol.rs:766-800`, `:1502-1540`). This makes the
MCP tool able to stop a spawned host without teaching it about the GUI.

### 1.6 Lifecycle tests and sabotage

Daemon-core flags must be always compiled because the socket tests are integration tests
(the `relay_not_negotiated_sabotage` pattern, `ipc.rs:3082-3095`); GUI flags stay
`#[cfg(test)]` through `crate::ipc::gui_sabotage`, the helper
`sabotage_drops_bundle_flag` uses (`audition.rs:372-381`).

| # | test | file | asserts | sabotage (red without the fix) |
|---|------|------|---------|-------------------------------|
| L1 | `shutdown_replies_then_requests_the_exit_flag` | `abras-pipewire/tests/ipc_socket.rs` | `ok` reply with `state`, then `control.shutdown_requested()` | `ABRAS_SABOTAGE_PIPEWIRE_SHUTDOWN_NOOP=1` |
| L2 | `shutdown_is_idempotent_while_the_listener_is_up` | same | two calls both `ok`; flag stays set | same flag |
| L3 | `idle_watch_fires_after_the_window` | `run.rs` unit (synthetic `Instant`s) | not before `N`, fires at `N` | `ABRAS_SABOTAGE_PIPEWIRE_IDLE_NEVER=1` |
| L4 | `idle_watch_never_fires_with_a_control_connection` | `run.rs` unit | busy poll resets the clock | `..._IDLE_IGNORE_CONNECTIONS=1` |
| L5 | `idle_watch_never_fires_with_an_active_pcm_session` | `run.rs` unit | predicate with `is_active` | `..._IDLE_IGNORE_PCM=1` |
| L6 | `idle_watch_never_fires_with_a_relay_session` | `run.rs` unit | predicate with `session_busy` | `..._IDLE_IGNORE_RELAY=1` |
| L7 | `shutdown_and_signal_both_end_the_loop` | `run.rs` unit (predicate) | either flag quits | `..._IGNORE_SHUTDOWN=1` |
| L8 | `the_spawned_host_command_line_carries_the_idle_exit_flag` | `audition.rs` unit, extends `the_bundle_flag_reaches_the_daemon_command_line` (`:1692`) | `--idle-exit-secs 120` present | `ABRAS_SABOTAGE_AUDIBLE_IDLE_FLAG=1` |
| L9 | `stop_sends_shutdown_to_a_spawned_host` | `audition.rs` unit (`StubHost`, `:1430-1456`) | stop called with `Spawned`, one launch lease | `..._AUDIBLE_STOP_SKIP=1` |
| L10 | `stop_uses_the_service_stop_for_a_unit_lease` | `audition.rs` unit | `Unit` → service stop | `..._AUDIBLE_STOP_WRONG_KIND=1` |
| L11 | `stop_refuses_a_host_this_window_did_not_start` | `audition.rs` unit | `NotOwned`, no stop call | `..._AUDIBLE_STOP_FOREIGN=1` |
| L12 | `a_failed_bind_drops_the_lease` | `audition.rs` unit (`FlakyPcm`, `:1460+`) | lease `None` after `HostStartFailed` | `..._AUDIBLE_LEASE_KEPT=1` |

The loop exit itself is not driven through PipeWire in tests: `ipc_socket.rs` starts an
in-process `IpcServer` on a temp socket and never contacts PipeWire (module doc,
`ipc_socket.rs:1-5`). L1/L2 test the command at the real socket; L3-L7 test the predicate
at the pure-struct level. That is the honest split — do not add a test that spawns the
binary against a live PipeWire server.

---

## 2. Live XTC

### 2.1 Decision: live `set_xtc`, arm/disarm stays a restart

`--bundle` is startup-only (`audition.rs:1021-1034`), and a restart drops the PCM stream.
So knob changes reach a running daemon through a new v1 command.

The scope is deliberately narrow:

- **Allowed live**: `span_deg`, `dist_m`, `reg_beta`, `bass_hz` while the canceller is
  armed at startup and the rebuild keeps `latency_samples()` identical.
- **Refused, restart required**: arming from off, disarming, and any change that moves the
  latency. Arming changes relative latency `0 → N`, which changes `bypass_delay` and the
  published `pdc_frames` (`run.rs:2716-2717`); the relay contract forbids a PDC change
  without reactivation (`ErrorCode::LatencyChangeRequiresReactivate`,
  `abras-relay-protocol/src/wire.rs:54-55`, `:69`).
- **Refused while a relay session is open** (`relay.rs:1090-1092`): a live rebuild resets
  the canceller history, which is a hard retune (`xtc.rs:438-440`). A DAW's session stays
  PDC- and state-stable; a GUI PCM session is not a relay session, so in-app playback can
  still be edited live.

### 2.2 Wire command

```json
{"v":1,"id":N,"cmd":"set_xtc","span_deg":20.0,"dist_m":0.9,"reg_beta":0.02,"bass_hz":120.0}
```

All four fields required: a document, not a delta, so a lost or duplicated line cannot
leave a half-applied configuration. Parse arm lives with the other commands
(`ipc.rs:1603-1722`) into `Command::SetXtc(XtcSpec)`; `XtcSpec` is four `f64`s in
`ipc.rs`. Parse checks what does not need the sample rate: finite, `span 1..=60`,
`dist 0.2..=4.0`, `reg 0..=10`, `bass >= 0` (mirrors `main.rs:151-170` and
`xtc.rs:180-224`). The `bass < 0.45 * sample_rate` check belongs to
`XtcConfig::validate` in the builder, which refuses with the underlying message.

Reply on success: `ok_reply(id, &control.snapshot())`, exactly like `set_pose` — accepted
for the next block, not "rendered". The state's `xtc` block changes only when the render
drain applies it (§2.4), matching the pose contract asserted at `ipc_socket.rs:174-188`.

### 2.3 ControlState, builder, retained flags

In `ipc.rs`:

```rust
pub struct XtcSpec { pub span_deg: f64, pub dist_m: f64, pub reg_beta: f64, pub bass_hz: f64 }

pub trait XtcBuilder: Send + Sync {
    fn build(&self, spec: &XtcSpec) -> Result<abras_core::xtc::XtcProcessor, String>;
}
```

`ControlState` gains:

- `live_xtc: Mutex<Option<LiveXtc>>` where
  `LiveXtc { builder: Arc<dyn XtcBuilder>, startup: Option<XtcSpec>, latency: usize, explicit: ExplicitSources }`,
- `pending_xtc: Mutex<Option<XtcProcessor>>` (one slot, latest wins),
- `xtc_generation: AtomicU64`,
- `xtc_published: LiveTelemetry` fields (§2.4).

Attached from `run.rs` after `build_processors` (`:2702`) and after `ControlState` is built
(`:2732`): `control.attach_xtc(builder, explicit, startup_spec, latency)`. `explicit` is
the startup `ExplicitSources` (`main.rs:266-276`), threaded through
`ConnectOptions.xtc_explicit` (new field, `run.rs:59-72`, set at `main.rs:543-547`).

`set_xtc` algorithm (all on the control-socket thread, never the render thread):

1. No `LiveXtc` → error "this daemon has no live XTC stage".
2. `startup` is `None` → error "the XTC canceller was not armed at startup; restart the
   daemon with `--xtc` or a bundle whose `engine.xtc.mode` is `binaural`".
3. Relay session busy → `error_reply_code(id, ..., ErrorCode::SessionBusy)`.
4. For each of the four fields, if `explicit.flag(id)` is `Some` (ids `xtc_span_deg`,
   `xtc_dist_m`, `xtc_reg_beta`, `xtc_bass_hz`, `main.rs:252-256`) and the value differs
   from the startup config, refuse by flag name (§2.5).
5. `builder.build(&spec)`; on error reply with its message (geometry vs taps, bass vs
   rate).
6. If `candidate.latency_samples() != live.latency`, refuse with
   `ErrorCode::LatencyChangeRequiresReactivate` and a message naming both latencies and
   the knob that moved (e.g. "set_xtc: distance 4.0 m moves the XTC modeling delay from
   1024 to 1122 samples; close the relay session and restart the daemon").
7. Store the candidate in `pending_xtc`, bump `xtc_generation` with `Release`.

Building in step 5 is FFT work (a 2048-tap design at 8192 FFT), which is why it runs off
the render callback. The mailbox handoff is the pose pattern, not a shared mutable
processor.

### 2.4 Apply path (render block, no allocation, no blocking)

At the top of `Bridge::process_block` (before `needs_a`, `run.rs:1428`), guarded by the
generation so the mutex is not touched on ordinary blocks:

```rust
if control.xtc_generation() != self.xtc_generation {
    if let Some(new) = control.take_xtc() {     // try_lock, retried next block
        self.xtc_generation = control.xtc_generation();
        control.publish_xtc(&new);              // lock-free atomics only
        self.processors.xtc = Some(new);
    }
}
```

`take_xtc` uses `try_lock` and returns `None` on `WouldBlock`, exactly like `take_pose`
(`ipc.rs:1279-1300`): the staged processor is retried on the next block rather than
putting the control thread's critical section on the callback. `publish_xtc` writes
span/dist/reg/bass/latency/generation into `LiveTelemetry` atomics (`ipc.rs:733-775`
pattern) and `snapshot()` (`:1328`) composes:

```rust
pub struct DaemonXtc {
    pub span_deg: f64, pub dist_m: f64, pub reg_beta: f64, pub bass_hz: f64,
    pub latency_samples: usize, pub generation: u64,
}
// DaemonState
pub xtc: Option<DaemonXtc>,   // None when no canceller was armed at startup
```

The render callback never takes the `DaemonState` mutex, matching the existing telemetry
discipline. The GUI mirror (`abras-gui/src/ipc.rs:441`, `from_json` `:1044`) parses the
optional object; an older daemon without the key yields `None`.

History: the new processor starts with empty ring history. That is the same hard retune
`retune_for_pose` performs (`xtc.rs:438-440`); it happens at a block boundary, so it
cannot tear a block.

### 2.5 Preserving the typed `--xtc*` refusal

The startup rule is: a typed flag and the bundle must agree, else
`ConfigError::BundleXtcConflict { flag }` names the flag (`config.rs:1034-1049`,
`error.rs:74-77`). The live rule keeps the same precedence but names the real source.

New variant `ConfigError::XtcLiveConflict { flag }`:

> "{flag} and a live `set_xtc` state different values for the canceller; the typed flag is
> authoritative — align them, drop the flag, or restart the daemon with the new value"

Use `BundleXtcConflict` verbatim only if byte-identical text matters to an existing
consumer; the truthfulness of naming `set_xtc` instead of "the bundle" is worth the new
variant. Comparison is exact `==` on `f64`, same as the bundle path.

Consequences:

- A daemon started with `--xtc-span-deg 30` refuses a live `span_deg: 20.0` by name, even
  though the cancellation would otherwise be legal.
- A daemon whose XTC came from the bundle (no typed flags) accepts live knob changes —
  this is the GUI-edit case.
- Arm/disarm is never expressible in the command, so the typed `--xtc` on/off decision is
  untouched by live edits.

### 2.6 Latency arithmetic to check before coding

Do not reason about this in prose. Run:

```sh
python3 -c 'import math
for rate in (48000,96000,192000,384000):
    worst=0.0
    for d in (0.2,0.9,4.0):
        for span in (1,20,60):
            for ear in (-0.0875,0.0875):
                dx=d*math.cos(math.radians(span))
                dy=d*math.sin(math.radians(span))-ear
                worst=max(worst, math.hypot(dx,dy)/343.0*rate)
    print(rate, round(worst,1))'
```

`default_modeling_delay` (`xtc.rs:598-604`) returns `taps/2 = 1024` only while
`1024 > max_path_samples`. Measured with the script above (speed 343 m/s): the worst
in-range geometry at 48 kHz is 570.4 samples (4.0 m, 60 degrees, far ear), so at the
default rate every knob keeps 1024. At 96 kHz the same geometry is 1140.8 samples, already
past 1024, so the adaptive delay moves (1142) and the live check must refuse. At 384 kHz
even the default 0.9 m / 20 degree geometry is over 1024 (`xtc.rs:595-597` records 1039.5
path samples for its own geometry). This is why step 6 exists even though the 48 kHz
common case never trips it.

### 2.7 GUI path

`xtc_ui.rs` already computes the `XtcConfig` (`:755`) and knows whether the stage is active
(`:835`); the batch worker only runs the CLI per file (`:503`, `:111-125`). Add a **live
apply** path for the daemon:

- When the daemon is connected and armed, "Apply to running host" sends `set_xtc` with the
  four knobs, then waits for the telemetry `xtc` block's generation to change before
  clearing the pending indicator (the reply means staged, not rendered).
- When the daemon refuses with `latency_change_requires_reactivate`, or the stage is not
  armed, or a typed `--xtc*` conflict is named, show the daemon's message and offer
  "Restart host with this bundle": `stop_host()` (§1.4) then
  `ensure_host_with_bundle(bundle)` (`audition.rs:1028`). With §1.4 this restart is a real
  stop, not a second daemon on the same socket.
- When the host is not owned by this window (`NotOwned`), disable the live button and show
  the manual command. Do not silently edit a host the window cannot control.
- The UI must not claim success on `ok` alone; the state block is the evidence.

### 2.8 XTC tests and sabotage

| # | test | file | asserts | sabotage |
|---|------|------|---------|----------|
| X1 | `a_live_xtc_value_that_fights_a_typed_flag_is_refused` | `ipc.rs:8286` unit (stub builder) | error names `--xtc-span-deg`, nothing staged | `ABRAS_SABOTAGE_PIPEWIRE_XTC_IGNORE_EXPLICIT=1` |
| X2 | `a_live_xtc_change_that_moves_the_modeling_delay_is_refused_with_a_code` | `ipc.rs:8334` unit (builder returns +1 latency) | `code == latency_change_requires_reactivate`, nothing staged | `..._XTC_ALLOW_LATENCY=1` |
| X3 | `a_staged_xtc_design_is_not_reported_until_the_render_block_installs_it` | `ipc.rs:8378` unit (mirrors `ipc_socket.rs:174-188`) | `state.xtc` unchanged after `ok` | `..._XTC_PUBLISH_EARLY=1` |
| X4 | `a_live_xtc_edit_cannot_arm_an_unarmed_canceller` | `ipc.rs:8403` unit | names `--xtc` and restart | `..._XTC_ALLOW_UNARMED=1` |
| X5 | `set_xtc_is_refused_while_a_relay_session_is_open` | `ipc.rs` unit | `session_busy`, nothing staged | `..._XTC_ALLOW_BUSY=1` |
| X6 | `the_drained_xtc_design_is_published_with_its_generation` | `ipc.rs:8466` unit (`publish_xtc` + `snapshot`) | new spec + generation visible | `..._XTC_NO_PUBLISH=1` |
| X7 | `live_builder_matches_the_startup_design_bit_for_bit` | `abras-pipewire` unit (`live_xtc.rs`) | startup spec through `SinkXtcBuilder` equals `build_processors`' XTC (`report()` and a probe render) | `..._XTC_BUILDER_DRIFT=1` |
| X8 | `set_xtc_round_trips_over_a_temp_socket` | `abras-pipewire/tests/ipc_socket.rs` | send/reply over the socket; `state.xtc` absent until drained | same always-compiled flag as X3 |

`SinkXtcBuilder` (new `crates/abras-pipewire/src/live_xtc.rs`, to keep `run.rs` small)
copies the XTC block of `build_processors` (`run.rs:791-819`) exactly: same measured-HRIR
nearest-direction selection, same `from_hrirs`/`from_sphere`, same atmosphere/sigma floor/
ear radius/taps/n_fft/modeling-delay carried from the startup `XtcConfig`. X7 is the guard
that it never drifts from the startup path.

---

## 3. Wire compatibility

- Keep `PROTOCOL_VERSION = 1`. Both commands are additive: an old client never sends
  them; the daemon still refuses any `v != 1` (`ipc_socket.rs:332-352`). Bumping to 2
  would lock out every installed GUI for no gain.
- Update the message table (`ipc.rs:29-38`), the unknown-command list (`:1717`), and the
  state wire pin: `every_state_key_crosses_the_wire_with_its_own_value` (`ipc.rs:5762`,
  fed by `wire_key_sabotage` `:1732-1734`) must learn `xtc` or it will red by design.
- `DaemonState` gains one optional key. Old GUIs ignore unknown JSON keys; the in-tree GUI
  mirror must parse it for the live-apply UI.
- `RunReport` gains `exit_reason` (printed line only; no wire impact).

---

## 4. Size estimate (LOC, rough)

| file | prod | test |
|------|------|------|
| `abras-daemon-core/src/ipc.rs` (shutdown, set_xtc, XtcSpec/XtcBuilder/LiveXtc, telemetry, docs) | ~300 | ~280 |
| `abras-daemon-core/src/error.rs` (`XtcLiveConflict`) | ~8 | — |
| `abras-pipewire/src/main.rs` (`--idle-exit-secs`, explicit pass-through) | ~22 | ~15 |
| `abras-pipewire/src/run.rs` (exit predicate, IdleWatch, attach, drain, report) | ~95 | ~130 |
| `abras-pipewire/src/live_xtc.rs` (new: `SinkXtcBuilder` + parity test) | ~120 | ~90 |
| `abras-gui/src/audition.rs` (lease, stop, idle flag, refusals, tests) | ~210 | ~220 |
| `abras-gui/src/ipc.rs` (parse `xtc`) | ~25 | ~20 |
| `abras-gui/src/main.rs` + `xtc_ui.rs` (Stop button, live apply, restart offer) | ~90 | ~60 |
| `abras-cli/src/mcp_main.rs` + tests (optional socket fallback) | ~45 | ~50 |
| README / roadmap / this doc updates | ~80 lines | — |

Core (without the optional CLI item): **~870 prod + ~815 test ≈ 1.7k LOC**, plus docs.
The estimate assumes the run-loop wiring stays in `run.rs` and the builder moves to a new
file so it does not collide with the PPM lane.

---

## 5. Lane split and sequencing

| lane | files | can start |
|------|-------|-----------|
| A — daemon-core | `ipc.rs`, `error.rs` | now; no overlap with PPM |
| B — pipewire | `run.rs`, `main.rs`, new `live_xtc.rs` | **after PPM hands `run.rs`/`main.rs` back**; rebase the line numbers in §0-§1 first |
| C — GUI | `audition.rs`, `ipc.rs`; `main.rs`/`xtc_ui.rs` by gui-wiring | C's unit tests use stubs, so start in parallel with A; the real Stop path verifies after A+B |
| D — CLI (optional) | `mcp_main.rs`, `mcp_protocol.rs` | after A |
| E — docs | README, roadmap Known-limitations | after the gate |

Order: A (verbs + tests green) → B (wiring + gate) → C end-to-end (spawn with idle flag,
Stop via socket, live XTC during playback) → D → E. Each lane's tests run with its own
sabotage env var exported and must be shown **red** under it before the green run counts;
unset it afterwards and re-run green.

Gate for the whole feature:

```sh
cargo test -p abras-daemon-core
cargo test -p abras-pipewire --test ipc_socket
cargo test -p abras-pipewire --lib
cargo test -p abras-gui audition
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

The end-to-end proof that is actually runnable on this host: start the GUI-spawned host
with `--idle-exit-secs`, close the GUI, and observe the PCM socket and control socket
disappear after the window (log line `exit_reason: idle`); then repeat with a live PCM
track playing and confirm it is **not** reaped, and with an open relay session and confirm
the same. No PipeWire-free unit test can prove that; it belongs in the lane's manual
evidence block, not in `cargo test`.

---

## 6. Risks and open questions

- **Adding `state.xtc`** touches the wire-pin test and the GUI `DaemonState` mirror. If
  that is judged too invasive for the wave, ship the command with `ok_reply_extra(...,
  "xtc", ...)` only and defer the state block; the live-apply UI can track its own last
  sent value. The state block is the better contract.
- **`enable --now` cannot prove first start** (§1.4). Accepted and documented; the
  `host_ready` pre-check covers the normal case.
- **Detached child is not reaped by the GUI process today**; the lease keeps the `Child`
  only while the GUI lives. If the GUI dies, §1.3 is the cleanup path, which is why the
  idle flag is not optional on the spawn path.
- **`shutdown` while a DAW session is open** is allowed by design (operator intent). If
  the project prefers the relay contract to win, refuse it with `session_busy` and make
  the GUI Stop button show that refusal; decide before lane A pins the test.
- **Live XTC resets canceller history** even when latency is unchanged. That is the same
  hard retune as `retune_for_pose`; with XTC and tracking mutually exclusive
  (`ConfigError::XtcWithTracking`, `config.rs:828`) it is audible on a running programme.
  Refusing during relay sessions covers the DAW case; the GUI case is the operator's own
  live edit.
- Line numbers in `run.rs`/`main.rs` are pre-PPM; re-verify every citation after that lane
  lands. `ipc.rs`, `config.rs`, `error.rs`, `relay.rs`, `audition.rs`, `xtc_ui.rs` are not
  in the PPM lane's path.
