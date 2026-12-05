# abras-relay-protocol — M1 wire contract and M2 design record

Status: **M1 wire/frame/transport shipped; the M2 client state machine in `src/client.rs`
is a reference implementation that no shipped shell consumes.** The plan below is kept as
the design record; where plan and code differ, the code is authoritative — measured
evidence is in `target/agent-logs/release/p4-namedpipe.md` (lib tests 31 passed / 0
failed at that run; sabotage legs red by name, then restored green).

The shipped relay path is `abras-relay-plugin` (`ShellCore` and `src/worker.rs`), not
`src/client.rs`:

- One-way audio, host → daemon. The worker opens the control plane, sends `relay_hello`,
  subscribes to meters/stats and fetches `list_sources`, then opens the PCM plane with
  `pcm_open`. Once the open reply is accepted it reports `Live` and streams `ABR1` audio
  frames plus keepalives; there is no `Priming` state and no wet return. The shipped
  worker sends a kind=1 flush frame when the host seeks or stops, dropping the queued
  tail before re-basing the daemon timeline.
- The host output is its own dry mix, delayed by the reply's `pdc_frames`
  (`pdc_frames = pre_roll_frames + latency_samples`; a reply that disagrees is refused as
  a protocol error).
- Reconnect doubles `retry_initial` (250 ms default) up to `retry_max` (2 s) on the worker
  thread; `busy_retry` (2 s) paces `pcm_open` while another instance owns the session.
  `ShellConfig` carries those defaults.
- `RelayClient`, `ClientConfig`, and the `Connector` trait in `src/client.rs` have no
  references outside that file (grep), so they pin the contract's full-duplex variant as
  reference code and tests, not as shipped behaviour.

Deviations from the plan text as written:

- The client state machine and the RT `Output` stage live in `src/client.rs`, not
  `src/session.rs`.
- `interprocess` is a hard, target-gated dependency (Windows normal dependency, Unix
  dev-dependency) — there is no `windows-pipe` cargo feature; the bytes-on-the-wire
  invariance is covered by the 1 MiB loopback test.
- Sabotage switches are one `ABRAS_SABOTAGE_*` family per invariant; §3.4 lists the
  families and `grep -rn ABRAS_SABOTAGE crates/abras-relay-protocol/src` is the
  authoritative set.

The contract is `docs/design/windows-relay-design-2026-12-02.md` (cited below as
**contract**); this document records how M2 designed the client half of it and which
parts of M1 it extends.

## 0. Scope: M2 is the client side, M4 is the listener

| milestone | what this plan covers | runs where |
|---|---|---|
| M2 | Windows named-pipe **client** transport in this crate; the reconnect/pass-through state machine is `src/client.rs` (reference, not wired into a shell); the shipped shells consume `abras-relay-plugin` | Linux now; Windows build + `clap-validator` |
| M4 | daemon **listener** abstraction, `abras-daemon-core/src/ipc.rs` generalized off `UnixStream`, WASAPI host | Windows only |

Consequence: this crate gets its Windows dependency at M2, not M4, because the CLAP shell
must connect over a pipe on Windows. The crate-level note in `src/lib.rs` (named-pipe
transport decision) records this as landed: the dependency is target-gated to Windows,
and the Linux test build takes it as a dev-dependency so the loopback suite exercises the
same `interprocess` code path. The listener side stays M4.

M1 facts this plan builds on, all on disk:

- Wire: `wire.rs` — the 7 control command names (`RELAY_COMMANDS`, `:28`), the 7 named
  error codes (`ErrorCode`, `:43`), hello (`parse_relay_hello` / `relay_hello_reply`),
  `pcm_open` (`parse_pcm_open` / `relay_open_reply`), stats/meter events
  (`relay_stats_event`, `meter_event`), sources/active (`sources_reply`, `active_reply`),
  and `error_reply`/`error_reply_with_supported`.
- Frame: `frame.rs` ABR1 28-byte header (`HEADER_BYTES`, `:28`), kinds audio/flush/
  keepalive; parity pinned by
  `abras-pipewire/tests/relay_socket.rs::relay_frame_header_matches_the_daemon_header`.
- Transport: `transport.rs:32` `pub trait Transport: Read + Write + Send`; the Unix
  `LocalTransport` (`transport.rs:62`), the `interprocess` pipe backend
  (`PipeTransport`, `transport.rs:152`), the non-Unix `Unsupported` stub
  (`transport.rs:338`), `pcm_peer_name`/`pcm_path` (`transport.rs:410`/`:420`), and the
  free `connect` (`transport.rs:458`).
- Daemon session objects: `abras-daemon-core/src/relay.rs` — `RelayRing`,
  `RelaySession`, `Selector`, `RelayState`, `session_busy`, `open_session` (refuses a
  second session with `ErrorCode::SessionBusy`), `close_session`.
- Daemon socket plumbing: `abras-daemon-core/src/ipc.rs` — `unlink_socket`,
  `bind_listener` (probe-clear-bind under a lock, `0o600`, nonblocking), the control
  read/write timeouts, the control loop's EOF arm `Ok(0) => break`, `relay_respond`,
  `pcm_socket_path` (which delegates to `transport::pcm_path` on Windows),
  `read_pcm_exact` (EOF and timeout arms), `handle_pcm_client_with`, and `serve_relay`
  (open reply, close on write failure, idle `RELAY_IDLE_TIMEOUT`, keepalive branch,
  final `close_session`).
- Signals: `abras-daemon-core/src/signal.rs` (`install`, `requested`), polled by a
  100 ms timer in `abras-pipewire/src/run.rs` (`signal::install` at `run.rs:3704`, the
  timer at `:3707`).

## 1. Windows named-pipe transport

### 1.1 Dependency

`interprocess` 2.4.11, license `0BSD OR Apache-2.0` (crates.io metadata; recorded in
`src/lib.rs`, named-pipe transport decision). Verified on docs.rs 2026-12-02: the crate
has 4 feature flags, **none enabled by default**; the synchronous `local_socket` API used
here needs none of them. The crate adds no framing — bytes written are the bytes that
come out — so the wire does not change.

Landed stanza in `crates/abras-relay-protocol/Cargo.toml`:

```toml
[target.'cfg(windows)'.dependencies]
interprocess = { version = "2.4.11", default-features = false }

# Dev-only: the same `interprocess` local-socket code path in the Linux loopback tests.
[target.'cfg(unix)'.dev-dependencies]
interprocess = { version = "2.4.11", default-features = false }
```

The dependency is hard *and* target-gated: a Linux release build never resolves it, and
the dev-dependency stanza ships nothing. There is no `windows-pipe` cargo feature (the
plan proposed one; the landed tree does not have it). A platform with neither backend
keeps the loud `Unsupported` stub (`transport.rs:338`) instead of silently losing the
pipe backend.

### 1.2 Endpoint naming

The daemon names both planes as siblings today (`pcm_socket_path`, in
`abras-daemon-core/src/ipc.rs`, `:4133`):
`abras-pipewire.sock` → `abras-pipewire.pcm.sock`; no `.sock` suffix → append `.pcm`; both
sides derive the path with that rule, so one `--socket` override moves both.

Windows mirror (pipe names may contain dots, so the same textual rule is reused):

| plane | name |
|---|---|
| control | `\\.\pipe\abras-relay-<user>-<instance>` |
| PCM | `\\.\pipe\abras-relay-<user>-<instance>.pcm` |
| override | `ABRAS_RELAY_PIPE` carries the full control name; the PCM name is derived from it by the rule above (mirrors `ABRAS_DAEMON_SOCKET`) |

`<user>` is the current account name lowercased with `\` mapped to `_`; `<instance>`
defaults to `default` and exists so the contract's "one session per daemon" limit
(§7 item 4) can be lifted by running a second daemon under another instance name. The
per-user component is collision avoidance, not isolation — isolation is the DACL (§1.4).

Conversion: `interprocess`'s `GenericFilePath` maps a path starting with `\\.\pipe\`
to the named-pipe name unchanged and errors on other paths; `ToNsName` performs the
conversion. `transport::pcm_peer_name(control: &str) -> String` (`transport.rs:410`)
mirrors `pcm_socket_path` exactly for pipe names, and `transport::pcm_path`
(`transport.rs:420`) is its path form — the Windows daemon's `pcm_socket_path` delegates
to it (`abras-daemon-core/src/ipc.rs:4157`). The sibling rule is defined once per
platform and tested once per platform.

### 1.3 `LocalTransport` mapping (wire unchanged)

The Windows variant is `struct LocalTransport { stream: Mutex<Option<interprocess::local_socket::Stream>> }`.
`interprocess::local_socket::Stream` implements `Read + Write`; `traits::Stream` provides
`set_nonblocking`, `set_recv_timeout`, `set_send_timeout`, `connect` (verified on docs.rs;
`split`/`reunite` are deprecated since 2.4.7 and unused here).

| member | Unix today (`transport.rs`) | Windows M2 |
|---|---|---|
| `connect(path)` | `UnixStream::connect` in `LocalTransport::connect` | `ConnectOptions::new().name(name).connect_sync::<Stream>()`; missing pipe → `NotFound` (Windows has no listener object until a server creates the name, so there is no stale-name state) |
| `Read`/`Write` | delegation to the `UnixStream` | delegation; EOF normalization: `BrokenPipe`/`ConnectionAborted` → `Ok(0)` so the line readers written for Unix EOF semantics (e.g. the control loop in `abras-daemon-core/src/ipc.rs`, EOF `Ok(0) => break`) behave identically |
| `set_read_timeout` | `UnixStream::set_read_timeout` | `set_recv_timeout`; timeouts may surface as `TimedOut` rather than `WouldBlock` — every M1 read loop already matches both (the control loop and `read_pcm_exact`) |
| `set_write_timeout` | `UnixStream::set_write_timeout` | `set_send_timeout` |
| `shutdown(&self)` | `shutdown(Both)` | named pipes have no `shutdown(2)`; take the stream out of the `Mutex<Option<_>>` and drop it, which closes the handle. Subsequent `read`/`write` fail `NotConnected` |
| `try_clone` / `peer_addr` / `as_stream` | removed: nothing in the wire path used them (tests use `pair`) | not provided |
| `pair()` | `UnixStream::pair` | loopback only: unique test name `\\.\pipe\abras-relay-test-<pid>-<counter>`, `ListenerOptions::new().name(..).create_sync()`, one accept on a thread, one connect. Test/mock use only, never the plugin path |
| `from_stream` | private; `pair()` builds on it | Unix-only; the Windows tests construct through `pair()` |

`ConnectOptions::wait_mode` has no effect on Windows (verified on docs.rs), so the shell
must own its connect timeout: attempt, and on `NotFound`/`AddrInUse` sleep per the
reconnect schedule. Never rely on a blocking connect with a timeout.

The `Mutex<Option<_>>` is forced by the trait's `shutdown(&self)` signature
(`Transport`, `transport.rs:32`); it is client-side only (control writes and PCM writes
from the worker thread, never the audio thread), so it is not on the RT path. Keeping the
Unix impl untouched avoids perturbing the M1 evidence.

### 1.4 Local-only security

Two different knobs, only one of which the portable API exposes:

- **Remote reachability.** A named pipe is reachable over SMB as `\\host\pipe\<name>`
  only if it was created without `PIPE_REJECT_REMOTE_CLIENTS`. The Windows-specific
  `os::windows::named_pipe::PipeListenerOptions` has an explicit `accept_remote: bool`
  field (verified on docs.rs). The portable `local_socket::ListenerOptions` exposes only
  `name`, `nonblocking`, `reclaim_name`, `try_overwrite`, `max_spin_time` — no ACL or
  remote knob. So M4's daemon must use the Windows-specific builder and set
  `accept_remote(false)` explicitly, not rely on a default.
- **Local identity.** The same builder takes `security_descriptor: Option<SecurityDescriptor>`.
  `interprocess`'s `security_descriptor` module supplies the by-value type but states that
  *constructing* descriptors is "largely outside the scope" of the crate — there is no
  SDDL parser in it. Plan: build the descriptor in the Windows-only daemon crate (M4)
  from SDDL `D:P(A;;GA;;;SY)(A;;GA;;;<user SID>)` via
  `ConvertStringSecurityDescriptorToSecurityDescriptorW` (`windows-sys`), so the `unsafe`
  FFI lives outside this `#![forbid(unsafe_code)]` crate (`src/lib.rs:53`). Without an
  explicit descriptor Windows applies the creating token's default DACL, which normally
  grants the owner and SYSTEM and denies other standard users; that is the fallback, and
  it must be *measured*, not assumed (below).

What M4 must measure before claiming isolation (host-gated, §3.3): a second local
account is denied a connect; a remote connect attempt is refused; `GetSecurityInfo`/
`AccessCheck` on the pipe handle reports the intended DACL. Do not promise per-user
isolation from documentation alone.

Name squatting: pipe names are first-come, and a different local user could create the
name before the daemon starts. The client has no portable server-credential check
(`PeerCreds` is a server-side facility; on Windows it yields only a race-prone PID).
Accepted in this single-operator deployment; if it ever matters, the daemon writes a
per-boot nonce into a user-only file (`%LOCALAPPDATA%\abras\relay.nonce`) and the pipe
name carries it. Recorded as open question 5.

### 1.5 Wire invariance

`interprocess` is a byte stream: no length prefixes, no message boundaries, no encoding.
The ABR1 header and the newline-terminated JSON lines cross it unchanged. The conformance
test (§3.2) pushes 1 MiB of a known pattern through `pair()` on each platform and compares
bytes; `relay_frame_header_matches_the_daemon_header` already pins the two frame encoders.

## 2. Session lifecycle over the pipe

### 2.1 Client state machine (`src/client.rs`, reference — not shipped, per contract §2.7)

**Shipped worker.** The path that actually runs in the CLAP and VST3 shells is
`abras-relay-plugin/src/worker.rs`; `RelayClient`, `ClientConfig`, and the `Connector`
trait have no references outside `src/client.rs` (grep). What the worker does:

- Two planes per session: a JSON-line control connection, then a binary PCM connection
  opened with `pcm_open`.
- Sequence: connect control → `relay_hello` (version gate; `session:"busy"` is published
  as `Status::Busy` and retried after `busy_retry`) → `relay_stats` (10 Hz) +
  `meter_subscribe` → `list_sources` → connect PCM → `pcm_open`. `set_room`/`set_head`
  are sent from the parameter path and applied before the next `pcm_open`.
- Audio is one-way, host → daemon: `send_interleaved` splits blocks into `ABR1` audio
  frames. The daemon sends no wet audio back. The worker does send a kind=1 flush frame
  on host seek/stop (`send_flush`, in band with the audio): the daemon drops its queued
  tail and re-bases the timeline. The pre-fix shell had no flush call site.
- `Status` is `Disconnected → Connecting → Live`, with `Busy` while another instance owns
  the session and `Error` for a named refusal such as `rate_unsupported`. There is no
  `Priming` state: `Live` is reported as soon as the open reply is accepted.
- The host output is its own dry mix delayed by the reply's `pdc_frames`
  (`pdc_frames = pre_roll_frames + latency_samples`; a reply that disagrees is refused as
  a protocol error).
- Idle keepalives (`kind=2`) go out every `ShellConfig::keepalive`, default
  `KEEPALIVE_INTERVAL` (5 s).
- Reconnect: `next_backoff` doubles `retry_initial` (250 ms) up to `retry_max` (2 s);
  `busy_retry` (2 s) paces retries while the session is busy.
- Liveness is control-plane read/write errors and EOF, PCM write errors, and a
  stats-silence watchdog: a Live session with no `relay_stats` event for 1 s is torn
  down and reported `Disconnected` (`STATS_SILENCE`; sabotage
  `ABRAS_SABOTAGE_PLUGIN_STALE` skips the rule).

**Reference implementation.** The rest of this section is the contract's full-duplex
variant, kept as design record and tests; it is not wired into a shell. The planned
module name was `src/session.rs`; it landed as `src/client.rs`, transport-agnostic, with
a shell owning threads and calling it.

```
Disconnected --connect+hello--> Connecting --pcm_open ok--> Priming --pre_roll queued--> Live
      ^                             |  session_busy (stay, backoff)          |
      |                             v                                        |
      +----------- close/error ---- Error <----- protocol error -------------+
```

- **Disconnected / Connecting / Error** output dry L/R passthrough with the 5 ms
  equal-gain entry/exit ramp, delayed by the fixed PDC (contract §2.7).
- **Priming** outputs dry until `pre_roll_frames` of wet PCM are queued, then a 10 ms
  crossfade to wet and `Live`. `pre_roll_frames` is the daemon's reply value
  (`RelayOpenReply`), never the client's request (`parse_pcm_open` parse,
  `clamp_pre_roll`, `lib.rs:167`).
- **Live** outputs wet, sends kind=2 keepalive every 5 s when no audio is flowing
  (`KEEPALIVE_INTERVAL`, `lib.rs:80`), and kind=1 flush on host seek/stop
  (`frame.rs` kinds).
- PDC is the first successful `pcm_open` reply's `pdc_frames` (`relay_open_reply`,
  `pdc = pre_roll + latency`). If a later session reports a smaller PDC the shell pads to
  the original; if larger it keeps the original, stays dry, and raises
  `latency_mismatch` (contract §2.3/§2.7). The reported value never changes for the
  instance.
- Reconnect: 250 ms retry, backing off to 2 s after three failures, on the worker
  thread; `Live → Disconnected` on socket close or 1 s without a stats event/keepalive
  ack. A restarted daemon must reach `Live` within 2 s of the name appearing.

Hello handling: `parse_relay_hello` → `RelayHelloReply`.
`session:"busy"` keeps the shell in `Connecting` with a status for the editor and does
not spam `pcm_open` (contract §3.2 rule 3); `features` gates the optional commands;
`rates` decides whether the host rate can ever open (contract §2.4 — no relay-path
resampling; `rate_unsupported` keeps the shell dry at the host rate, error reply
`error_reply_with_supported`).

The shell sequence maps 1:1 to the existing wire builders: `relay_hello_reply`,
`sources_reply`, `active_reply`, `relay_open_reply`, `error_reply`. Nothing new is
parsed on the client; M1 already serves these.

### 2.2 Where Windows differs from the M1 daemon

| topic | M1 on Unix | Windows |
|---|---|---|
| name lifecycle | socket file; probe-clear-bind under a lock (`bind_listener`), `unlink_socket` | kernel owns the name; nothing to unlink; create fails `AddrInUse` if taken (map to `AlreadyRunning`), `NotFound` if absent; the bind lock disappears |
| permissions | `set_permissions(0o600)` on the bound socket | DACL at create (§1.4) |
| client absence | `ENOENT` on connect | `ERROR_FILE_NOT_FOUND` → `NotFound`; same branch |
| EOF | `Ok(0)` (the control loop and `read_pcm_exact`) | `ERROR_BROKEN_PIPE`; normalized to `Ok(0)` in `LocalTransport::read`, so both loops are untouched |
| read timeout | `WouldBlock` | may be `TimedOut`; both loops already match both kinds |
| shutdown | `shutdown(Both)` | handle close via `Option::take` (§1.3) |
| signals | SIGINT/SIGTERM via `ctrlc` + `termination` | console `CTRL_C_EVENT`/`CTRL_BREAK_EVENT` (see 2.3) |
| peer identity | `peer_addr`/`SocketId` | `PeerCreds::pid()` only, race-prone; the DACL is the boundary |

Daemon-side M1 machinery stays as is for M2; the listener abstraction and the
`UnixStream` → transport generalization of `read_pcm_exact`, `handle_pcm_client_with`
and the control loop are M4 work. Those functions already tolerate both timeout kinds
and treat any other read error as end-of-session, and `serve_relay` closes the session on
every exit path, so the generalization is a signature change, not a logic change.

### 2.3 `signal.rs` on Windows

`ctrlc` 3.5.3 handles Ctrl-C on Windows as `CTRL_C_EVENT`/`CTRL_BREAK_EVENT` on a
dedicated thread; the `termination` feature adds SIGTERM/SIGHUP on Unix only. The existing
`signal::install()`/`signal::requested()` API (`abras-daemon-core/src/signal.rs`) and the
100 ms timer in `abras-pipewire/src/run.rs` (`signal::install` at `:3704`, the timer at
`:3707`) therefore compile and work unchanged for a console-run Windows daemon at M4.
What changes:

- The **plugin never installs a handler** — the DAW owns the console; `signal.rs` stays
  daemon-only.
- `taskkill /F` and `Stop-Process` terminate via `TerminateProcess` without running the
  handler. That is safe here: the pipe name and handles vanish with the process, there is
  no socket file to unlink, and the next daemon start binds immediately.
- If the daemon is ever hosted as a Windows service, `SERVICE_CONTROL_STOP`
  (`windows-service` crate) is the stop path; out of scope for M2/M4 console first.

### 2.4 Teardown ordering

Client: stop the worker, send nothing further, drop the PCM handle then the control
handle, join threads. Daemon (unchanged from M1): a dropped PCM connection ends
`serve_relay` and calls its final `close_session`; a dropped control connection ends its
loop at the control loop's EOF arm. The shell must not half-close one plane and keep the
other: a session is released only when the PCM connection ends, and the contract's
`session_busy` reply is the explicit signal for a second instance.

## 3. Test strategy: Linux now, Windows gated

### 3.1 Already executable and green (M1 evidence)

- `cargo test -p abras-relay-protocol` — lib 37 + `wire_v2` 11 (measured 2026-12-05;
  wire round-trips, errors, pre-roll arithmetic, header layout, the independent PPM
  Type II fall table). The lib count includes the reference client's tests.
- `cargo test -p abras-pipewire` — 167 passed / 0 failed / 1 ignored at the M1 record,
  including `tests/relay_socket.rs` (7): hello v2, negotiation gate, selector,
  stats/meter events, `session_busy` + keepalive, rate refusal, frame-header parity.

These are the protocol-level socket tests the M2 worker is driven against; they need no
new harness.

### 3.2 New tests that run on Linux (M2 deliverable)

1. **Transport conformance** (`src/transport.rs` unit tests; a separate
   `tests/transport.rs` was planned but not created): 1 MiB byte parity through `pair()`
   (`pipe_loopback_carries_a_megabyte_byte_identically`), read/write timeout behavior
   (accept `WouldBlock | TimedOut`), EOF as `Ok(0)`, `shutdown` then `NotConnected`. The
   same tests run on Windows against a pipe pair with no source change — that is the
   portability gate. The EOF normalizer is a shared helper and is unit-tested on Linux
   with a synthetic `BrokenPipe` error.
2. **State machine** (`src/client.rs` unit tests, no sockets): a scripted mock transport
   drives hello → open → priming → live; busy stays in `Connecting`; `rate_unsupported`
   stays dry; smaller PDC pads, larger PDC raises `latency_mismatch`; ramp lengths and
   the 250 ms/2 s backoff schedule (inject a clock, never sleep in tests).
3. **Allocation/lock gates** in `abras-relay-clap`: counting global allocator over 10,000
   `process()` calls (0 allocations, contract §3.4) and the grep gate for
   `Mutex`/`RwLock`/`Condvar` on the process path.
4. **Kill/restart on Linux** (M2 gate row 15): real daemon on temp sockets
   (`--socket`, `pcm_socket_path`), shell worker attached, `SIGKILL` the daemon,
   assert dry within 10 ms and wet within 2 s after restart with the same reported PDC;
   repeat with the first instance still open to exercise `session_busy`.
5. **`clap-validator`** on the Linux `.clap` artifact (0 errors).

### 3.3 Windows-only requirements (host-gated, no silent skips)

Compiled only on Windows; run in the M4 Windows CI job and on the Windows machine with
evidence recorded. Every one must fail loudly when its fixture is absent — a second
account for the DACL test is supplied by `ABRAS_TEST_SECOND_USER` and the test fails when
it is unset (project fixture rule, not a skip).

- pipe create/connect/1 MiB parity (same conformance suite);
- `session_busy` with two real processes over pipes;
- killing the client → server reads EOF → `serve_relay`'s final `close_session`;
- DACL: second local user denied; DACL readback via `GetSecurityInfo`/`AccessCheck`;
- remote connect refused (second machine; record the captured error);
- `taskkill /F` then immediate restart binds the same name;
- `clap-validator` on the Windows artifact; DAW load/host-down test (contract §3.5).

Until the Windows daemon exists (M4), the Windows shell's own gate is narrower and
explicitly so: it builds, loads with the daemon absent, passes dry audio, and reports
`Disconnected` — the contract's load rule 1, testable without any abras process.

### 3.4 Sabotage legs

Each invariant test has an `ABRAS_SABOTAGE_*` switch in the M1 convention (red by name,
then restored green; logs under `target/agent-logs/relay-lane/`). The authoritative list
is `grep -rn ABRAS_SABOTAGE crates/abras-relay-protocol/src`; at this writing the family
is:

| switch | red test |
|---|---|
| `ABRAS_SABOTAGE_FRAME_ENCODE_CAP` / `..._FRAME_ENCODE_VALIDATE` / `..._FRAME_LAYOUT` | frame encode cap, payload validation, 28-byte layout |
| `ABRAS_SABOTAGE_RELAY_GRID_OVERFLOW` | pre-roll/queue grid arithmetic |
| `ABRAS_SABOTAGE_PPM_RATE` | independent Type II fall table |
| `ABRAS_SABOTAGE_RELAY_RECONNECT` (fixed 250 ms, no 2 s step) | backoff schedule |
| `ABRAS_SABOTAGE_RELAY_PARTIAL_WRITE` | partial PCM write restart |
| `ABRAS_SABOTAGE_RELAY_EOF_NORMALIZE` (map `BrokenPipe` to an error instead of `Ok(0)`) | transport conformance EOF |
| `ABRAS_SABOTAGE_RELAY_CLIENT_FLUSH` / `..._SYSTEM_CONNECT` / `..._HANDSHAKE_TIMEOUT` / `..._EOF_FATAL` | reference client (not shipped; see §2.1) |

The plan proposed `..._BACKOFF`, `..._PREROLL`, `..._PDC_PAD` and `..._RAMP` as separate
legs. They were not implemented under those names: the backoff schedule is covered by
`RELAY_RECONNECT`, and the reference client has no switches for pre-roll adoption, PDC
padding or ramp length (those behaviours have no dedicated sabotage leg).

## 4. Open questions and recommendations

1. **Named-pipe buffer sizes.** The portable `ListenerOptions` has no size knob; the
   Windows-specific `PipeListenerOptions` has `input_buffer_size_hint`/
   `output_buffer_size_hint` (u32, clipped/aligned by the OS) and `wait_timeout`.
   *Recommendation:* M2 client sizes nothing (the server owns the pipe buffer); M4 sets
   byte `PipeMode`, both hints to 64 KiB (`MAX_PAYLOAD_BYTES`, `lib.rs:73`), and keeps
   the hitch-free claim contingent on the 30-minute soak counters, not on the hint.
2. **Pipe instance count.** `instance_limit: Option<NonZeroU8>`; `1` breaks `.accept()`,
   `None` is unbounded, `255` is the OS "unlimited" sentinel.
   *Recommendation:* 4 — control + PCM per session, one reconnect overlap, one probe.
3. **Plugin-side spawn model.** *Recommendation:* the plugin never spawns the daemon from
   `process()` or `init`; a DAW that starts background processes is surprising, and the
   contract's load rule requires `init` to do no I/O. When the pipe is absent the shell
   stays dry with an editor status and retries. An optional "start daemon" user setting
   may later spawn the installed executable by absolute path from the worker thread only.
4. **Multi-instance discovery.** *Recommendation:* default per-user name plus
   `ABRAS_RELAY_PIPE` override; no registry, no discovery file in M2. A DAW needing two
   relay instances starts two daemons with distinct instance names.
5. **Name squatting.** A different local user can create the predictable pipe name first;
   the client cannot portably verify the server's identity. *Recommendation:* accept for
   the single-operator deployment, note it in the M4 security record; adopt nonce-file
   discovery only if multi-user hosting appears.
6. **`shutdown` signature.** The Windows mapping needs `Mutex<Option<Stream>>` because
   `Transport::shutdown` takes `&self`. *Recommendation:* keep the M0 trait unchanged and
   absorb the mutex in the Windows impl; changing the trait to `&mut self` would ripple
   through M1's accepted tests for no behavioral gain.
7. **Connect timeout.** `ConnectOptions::wait_mode` is a no-op on Windows.
   *Recommendation:* bounded retry loop owned by the state machine (`NotFound` returns
   immediately); no per-attempt watchdog.

## Appendix — external facts checked (docs.rs, 2026-12-02)

- `interprocess` 2.4.11: 4 feature flags, none default; `local_socket::traits::Stream`
  requires `Read + Write` and provides `set_nonblocking`/`set_recv_timeout`/
  `set_send_timeout`/`connect`; no `close`/`shutdown`; `split`/`reunite` deprecated
  2.4.7; `GenericFilePath` maps `\\.\pipe\...` unchanged; `ConnectOptions::wait_mode`
  has no effect on Windows; `ListenerOptions` exposes no ACL/remote knob and
  `try_overwrite` does nothing on Windows.
- `interprocess::os::windows::named_pipe::PipeListenerOptions` fields include
  `security_descriptor: Option<SecurityDescriptor>`, `accept_remote: bool`,
  `instance_limit: Option<NonZeroU8>`, `input_buffer_size_hint`,
  `output_buffer_size_hint`, `pipe_mode`, `wait_timeout`, `inheritable`.
- `interprocess::os::windows::security_descriptor`: `SecurityDescriptor` in absolute
  format; construction is out of the crate's scope.
- `ctrlc` 3.5.3: Windows Ctrl-C is `CTRL_C_EVENT`/`CTRL_BREAK_EVENT`, handler on a
  dedicated thread; the `termination` feature is Unix-only.
