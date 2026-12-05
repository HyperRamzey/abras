//! End-to-end wire test for `abras-mcp`: the MCP 2025-11-25 lifecycle over
//! stdio, one JSON message per line, nothing but JSON on stdout.
//!
//! Sabotage legs (run this file with one of these set; each must turn red).
//! Only an explicit `1` or `true` enables a switch; `0`, `false`, an empty
//! value, or an unset variable never does.
//!   ABRAS_SABOTAGE_MCP_SILENT_INVALID_REQUEST=1     a malformed request without an id gets no error response
//!   ABRAS_SABOTAGE_MCP_WRITES_GATE=1                a read-only server accepts mutating calls
//!   ABRAS_SABOTAGE_MCP_PLAN_NO_SCRIPT_CHECK=1       setup_plan stops refusing a missing script
//!   ABRAS_SABOTAGE_MCP_SETUP_RUN_IGNORE_EXIT=1      setup_run reports a failed run as ok
//!   ABRAS_SABOTAGE_MCP_VERIFY_IGNORE_STATUS=1       verify_status stops refusing a missing result
//!   ABRAS_SABOTAGE_MCP_DAEMON_START_IGNORE_UNIT=1   daemon_start skips the unit check
//!   ABRAS_SABOTAGE_MCP_DAEMON_STOP_IGNORE_UNIT=1    daemon_stop skips the unit check
//!   ABRAS_SABOTAGE_MCP_CONTROL_NO_FALLBACK=1        daemon_stop refuses instead of using the socket
//!   ABRAS_SABOTAGE_MCP_STATUS_DROP_XTC=1            daemon_status loses the state.xtc block
//!   ABRAS_SABOTAGE_MCP_SHUTDOWN_EOF_ERROR=1         a shutdown EOF is reported as an error
//!   ABRAS_SABOTAGE_MCP_SET_XTC_SKIP_BOUNDS=1        daemon_set_xtc sends out-of-range values
//!   ABRAS_SABOTAGE_MCP_SET_XTC_DROP_CODE=1          a daemon refusal loses its named code
//!   ABRAS_SABOTAGE_MCP_REFUSAL_REQUIRE_CODE=1       a code-less refusal becomes a protocol error
//!   ABRAS_SABOTAGE_MCP_CONTROL_LINE_CAP=1           the reply-line cap is removed
//!   ABRAS_SABOTAGE_MCP_PROFILE_SKIP_CAPTURE_CHECK=1 profile_create accepts a missing capture
//!   ABRAS_SABOTAGE_MCP_DROP_STATUS_FIELD=1          setup_status loses repo.git_head
//!   ABRAS_SABOTAGE_MCP_DROP_PROGRESS_TOKEN=1        a progress token yields no progress notifications
//!   ABRAS_SABOTAGE_MCP_ADVERTISE_BATCH_ERA=1        initialize advertises the unimplemented batch-era revisions
//!   ABRAS_SABOTAGE_MCP_VERSION_ECHO=1               initialize stops echoing the client's version
//!   ABRAS_SABOTAGE_MCP_STALE_HINTS=1                tool annotations revert to the pre-audit hints
//!   ABRAS_SABOTAGE_MCP_SKIP_WRITE_ALLOWLIST=1       capture paths escape the repo/prefix/cache roots

use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::{Duration, Instant};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

/// A scratch directory removed on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("abras-mcp-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create scratch dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn str(&self) -> String {
        self.path.display().to_string()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn write_exe(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    std::fs::write(path, body).expect("write fake tool");
    let mut permissions = std::fs::metadata(path).expect("meta").permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(path, permissions).expect("chmod");
}

/// A fake install tree: fake cargo/systemctl on PATH, fake binaries in
/// CARGO_TARGET_DIR/release, and every writable path under a temp dir, so the
/// mutating tools can run the real pipeline without building or touching the
/// live systemd session.
struct Sandbox {
    tmp: TempDir,
    prefix: PathBuf,
    envs: Vec<(&'static str, String)>,
}

impl Sandbox {
    fn new(tag: &str) -> Self {
        let tmp = TempDir::new(tag);
        let prefix = tmp.join("prefix");
        let config = tmp.join("config");
        let cache = tmp.join("cache");
        let logs = tmp.join("logs");
        let target = tmp.join("target").join("release");
        let fake_bin = tmp.join("fake-bin");
        write_exe(&fake_bin.join("cargo"), "#!/bin/sh\nexit 0\n");
        write_exe(
            &fake_bin.join("systemctl"),
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$ABRAS_TEST_SYSTEMCTL_LOG\"\n\
             [ \"$1\" = --user ] && [ \"$2\" = is-active ] && exit 3\nexit 0\n",
        );
        // The installed abras answers --version and writes the profile bundle.
        let abras = concat!(
            "#!/bin/sh\n",
            "for arg in \"$@\"; do [ \"$arg\" = --version ] && { echo 'abras 0.5.0-beta.1 (fake)'; exit 0; }; done\n",
            "prev=\n",
            "for arg in \"$@\"; do\n",
            "  [ \"$prev\" = --profile-save ] && { echo '{}' > \"$arg\"; exit 0; }\n",
            "  prev=$arg\n",
            "done\n",
            "exit 0\n",
        );
        for bin in [
            "abras",
            "abras-scan",
            "abras-gui",
            "abras-pipewire",
            "abras-mcp",
        ] {
            write_exe(
                &target.join(bin),
                if bin == "abras" {
                    abras
                } else {
                    "#!/bin/sh\nexit 0\n"
                },
            );
        }
        // master-setup gates the verifier on its `--help` advertising every
        // --require-all group; /bin/true is refused as a stub. The fake
        // verifier advertises the list and accepts the run.
        let verify = fake_bin.join("abras-verify");
        write_exe(
            &verify,
            "#!/bin/sh\nif [ \"$1\" = --help ]; then\n  echo \"groups: contraction asm \
             acoustics cochlea localization blackwell ntt bem scan mastering coloration \
             ballistic docs cuda\"\nfi\nexit 0\n",
        );
        let path = format!(
            "{}:{}",
            fake_bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        // The control socket is sandboxed too: a daemon tool must never reach
        // the developer's real host from a test. An empty ABRAS_DAEMON_SOCKET
        // means unset, so a value inherited from the runner cannot win.
        let runtime = tmp.join("run");
        std::fs::create_dir_all(&runtime).expect("runtime dir");
        let envs = vec![
            ("PATH", path),
            ("CARGO_TARGET_DIR", tmp.join("target").display().to_string()),
            ("XDG_CONFIG_HOME", config.display().to_string()),
            ("XDG_CACHE_HOME", cache.display().to_string()),
            ("PIPEWIRE_RUNTIME_DIR", runtime.display().to_string()),
            ("XDG_RUNTIME_DIR", runtime.display().to_string()),
            ("ABRAS_DAEMON_SOCKET", String::new()),
            ("ABRAS_MASTER_SETUP_LOG_DIR", logs.display().to_string()),
            (
                "ABRAS_MASTER_SETUP_VERIFY_BIN",
                verify.display().to_string(),
            ),
            (
                "ABRAS_TEST_SYSTEMCTL_LOG",
                tmp.join("systemctl.log").display().to_string(),
            ),
        ];
        Self { tmp, prefix, envs }
    }

    fn prefix(&self) -> &Path {
        &self.prefix
    }

    fn config(&self) -> PathBuf {
        self.tmp.join("config")
    }

    fn envs(&self) -> &[(&'static str, String)] {
        &self.envs
    }

    fn set(&mut self, key: &'static str, value: &str) {
        if let Some(entry) = self.envs.iter_mut().find(|(name, _)| *name == key) {
            entry.1 = value.to_string();
        } else {
            self.envs.push((key, value.to_string()));
        }
    }

    /// Copy the fake binaries into the install prefix, for tools that require
    /// an existing install (`profile_create`).
    fn install_fakes(&self) {
        std::fs::create_dir_all(&self.prefix).expect("prefix");
        let target = self.tmp.join("target").join("release");
        for bin in [
            "abras",
            "abras-scan",
            "abras-gui",
            "abras-pipewire",
            "abras-mcp",
        ] {
            std::fs::copy(target.join(bin), self.prefix.join(bin)).expect("copy fake");
        }
    }
}

fn write_unit(sandbox: &Sandbox) {
    let unit = sandbox.config().join("systemd/user/abras-pipewire.service");
    std::fs::create_dir_all(unit.parent().expect("unit dir")).expect("mkdir");
    std::fs::write(unit, "[Service]\n").expect("write unit");
}

/// The sandboxed control socket path the daemon and the MCP server derive.
#[cfg(unix)]
fn runtime_socket(sandbox: &Sandbox) -> PathBuf {
    sandbox.tmp.join("run/abras-pipewire.sock")
}

/// A one-connection stub daemon: reads one request line, records it decoded,
/// writes the scripted replies, then closes. An empty reply list is the
/// shutdown EOF case. No live daemon and no PipeWire are involved.
#[cfg(unix)]
fn spawn_stub_daemon(
    socket: PathBuf,
    replies: Vec<Value>,
) -> (std::thread::JoinHandle<()>, Arc<Mutex<Vec<Value>>>) {
    use std::io::{BufRead, BufReader};
    let listener = std::os::unix::net::UnixListener::bind(&socket)
        .unwrap_or_else(|error| panic!("bind stub control socket {}: {error}", socket.display()));
    listener
        .set_nonblocking(true)
        .expect("nonblocking stub listener");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorded = seen.clone();
    let handle = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("stub control accept: {error}"),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("stub read timeout");
        let mut reader = BufReader::new(stream.try_clone().expect("clone stub stream"));
        let mut line = String::new();
        reader.read_line(&mut line).expect("read one request line");
        let request: Value = serde_json::from_str(line.trim_end())
            .unwrap_or_else(|error| panic!("stub daemon got non-JSON {line:?}: {error}"));
        recorded.lock().unwrap().push(request);
        let mut stream = stream;
        for reply in replies {
            let mut line = reply.to_string();
            line.push('\n');
            // A client may hang up mid-reply on purpose: the line-cap test
            // reads exactly MAX_LINE_BYTES and refuses the rest. That early
            // close is the behavior under test, so a broken pipe here is not a
            // stub failure (and must not panic the join).
            match stream.write_all(line.as_bytes()) {
                Ok(()) => {}
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                    ) => {}
                Err(error) => panic!("write stub reply: {error}"),
            }
            let _ = stream.flush();
        }
        // Dropping the stream closes it: EOF when `replies` is empty.
    });
    (handle, seen)
}

/// The smallest `state` object the typed client accepts.
#[cfg(unix)]
fn stub_state() -> Value {
    json!({
        "ab_side": "a",
        "blocks": 7,
        "sample_rate": 48_000,
        "latency_samples": 1024,
        "playback_state": "streaming",
        "capture_state": "unconnected",
    })
}

/// Run one server process over the given messages, close stdin, and require
/// every stdout line to be a JSON-RPC message (the transport contract: stdout
/// carries the protocol and nothing else).
fn session_at(
    repo: &Path,
    prefix: &Path,
    extra_args: &[&str],
    envs: &[(&str, String)],
    messages: &[Value],
) -> (Vec<Value>, String) {
    session_at_with(repo, prefix, extra_args, envs, &[], messages)
}

/// Like [`session_at`], but also removes `removals` from the child's
/// environment. Sabotage matrix cells that mean "unset in the server" use this
/// so a value exported by the test runner cannot leak in.
fn session_at_with(
    repo: &Path,
    prefix: &Path,
    extra_args: &[&str],
    envs: &[(&str, String)],
    removals: &[&str],
    messages: &[Value],
) -> (Vec<Value>, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_abras-mcp"));
    command
        .arg("--repo")
        .arg(repo)
        .arg("--install-prefix")
        .arg(prefix)
        .args(extra_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in envs {
        command.env(key, value);
    }
    for key in removals {
        command.env_remove(key);
    }
    let mut child = command.spawn().expect("spawn abras-mcp");
    {
        let stdin = child.stdin.as_mut().expect("stdin piped");
        for message in messages {
            writeln!(stdin, "{message}").expect("write message");
        }
    }
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("wait for abras-mcp");
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        output.status.success(),
        "server exited {:?}; stderr: {stderr}",
        output.status
    );
    let responses = String::from_utf8(output.stdout)
        .expect("stdout is UTF-8")
        .lines()
        .map(|line| {
            serde_json::from_str(line)
                .unwrap_or_else(|error| panic!("non-JSON stdout line {line:?}: {error}"))
        })
        .collect();
    (responses, stderr)
}

fn session(messages: &[Value]) -> (Vec<Value>, String) {
    session_at(
        &repo_root(),
        &std::env::temp_dir().join("abras-mcp-test-prefix"),
        &[],
        &[],
        messages,
    )
}

fn initialize(id: u64, version: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": { "name": "abras-test", "version": "0" }
        }
    })
}

fn initialized_notification() -> Value {
    json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
}

fn tools_list(id: u64) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "method": "tools/list", "params": {} })
}

fn tools_call(id: u64, name: &str, arguments: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    })
}

fn tools_call_with_token(id: u64, name: &str, arguments: Value, token: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments,
            "_meta": { "progressToken": token }
        }
    })
}

/// A repo whose `scripts/master-setup.sh` is a local fake, so `setup_run` can
/// stream known stdout lines without building anything.
fn fake_setup_repo(tag: &str, body: &str) -> TempDir {
    let repo = TempDir::new(tag);
    let scripts = repo.path.join("scripts");
    std::fs::create_dir_all(&scripts).expect("create scripts dir");
    std::fs::write(scripts.join("master-setup.sh"), body).expect("write fake script");
    repo
}

#[test]
fn initialize_tools_list_and_status_follow_the_lifecycle() {
    let (responses, stderr) = session(&[
        initialize(1, "2025-06-18"),
        initialized_notification(),
        tools_list(2),
        tools_call(3, "setup_status", json!({})),
    ]);

    // The notification has no id and must produce no response.
    assert_eq!(responses.len(), 3, "responses: {responses:?}");
    assert!(stderr.contains("serving stdio"), "stderr: {stderr}");

    let initialize_response = &responses[0];
    assert_eq!(initialize_response["jsonrpc"], "2.0");
    assert_eq!(initialize_response["id"], 1);
    // Version negotiation: a supported requested version MUST be echoed.
    assert_eq!(
        initialize_response["result"]["protocolVersion"],
        "2025-06-18"
    );
    assert_eq!(
        initialize_response["result"]["capabilities"]["tools"]["listChanged"],
        false
    );
    assert_eq!(
        initialize_response["result"]["serverInfo"]["name"],
        "abras-mcp"
    );

    let list_response = &responses[1];
    let tools = list_response["result"]["tools"]
        .as_array()
        .expect("tools array");
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert_eq!(
        names,
        [
            "setup_status",
            "setup_plan",
            "setup_run",
            "scan_run",
            "render_demo",
            "verify_status",
            "daemon_start",
            "daemon_stop",
            "daemon_status",
            "daemon_shutdown",
            "daemon_set_xtc",
            "profile_create",
            "sofa_export",
            "hptf_bake",
            "hptf_sweep",
            "hesuvi_export",
            "downstream_eq",
            "headphone_eq",
            "peq_export",
            "bridge",
            "device_status",
            "monitor_run",
            "daemon_plan"
        ]
    );
    assert_eq!(
        tools[2]["inputSchema"]["properties"]["cuda"]["enum"],
        json!(["auto", "on", "off"])
    );
    assert_eq!(
        tools[11]["inputSchema"]["properties"]["capture"]["type"],
        "string"
    );
    assert_eq!(
        tools[10]["inputSchema"]["required"],
        json!(["span_deg", "dist_m", "reg_beta", "bass_hz"])
    );
    for tool in tools {
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
        assert_eq!(tool["inputSchema"]["additionalProperties"], false, "{tool}");
    }
    // (readOnly, destructive, idempotent, openWorld) per tool, in order.
    let hints = [
        (true, false, true, false),   // setup_status
        (true, false, true, false),   // setup_plan
        (false, true, false, true),   // setup_run
        (false, true, false, false),  // scan_run
        (false, true, false, false),  // render_demo
        (true, false, true, false),   // verify_status
        (false, false, true, false),  // daemon_start
        (false, true, true, false),   // daemon_stop
        (true, false, true, false),   // daemon_status
        (false, true, true, false),   // daemon_shutdown
        (false, false, true, false),  // daemon_set_xtc
        (false, true, false, false),  // profile_create
        (false, true, false, false),  // sofa_export
        (false, true, false, false),  // hptf_bake
        (false, true, false, false),  // hptf_sweep
        (false, true, false, false),  // hesuvi_export
        (false, true, false, false),  // downstream_eq
        (false, true, false, false),  // headphone_eq
        (false, true, false, false),  // peq_export
        (false, true, false, false),  // bridge
        (true, false, true, false),   // device_status
        (false, false, false, false), // monitor_run
        (true, false, true, false),   // daemon_plan
    ];
    for (tool, (read_only, destructive, idempotent, open_world)) in tools.iter().zip(hints) {
        assert_eq!(tool["annotations"]["readOnlyHint"], read_only, "{tool}");
        assert_eq!(
            tool["annotations"]["destructiveHint"], destructive,
            "{tool}"
        );
        assert_eq!(tool["annotations"]["idempotentHint"], idempotent, "{tool}");
        assert_eq!(tool["annotations"]["openWorldHint"], open_world, "{tool}");
    }

    let call_response = &responses[2];
    assert_eq!(call_response["result"]["isError"], false);
    let text = call_response["result"]["content"][0]["text"]
        .as_str()
        .expect("text content");
    let status: Value = serde_json::from_str(text).expect("status JSON");
    assert_eq!(status["server"]["name"], "abras-mcp");
    assert_eq!(status["repo"]["valid"], true);
    assert_eq!(
        status["repo"]["workspace_version"],
        env!("CARGO_PKG_VERSION")
    );
    assert!(
        status["repo"].get("git_head").is_some(),
        "status is missing repo.git_head: {status}"
    );
    // No --enable-writes: every mutating tool must stay refused.
    assert_eq!(status["writes_enabled"], false, "status: {status}");
}

#[test]
fn unsupported_version_falls_back_to_the_latest_supported() {
    let (responses, _) = session(&[initialize(1, "1.0.0")]);
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-11-25");
}

#[test]
fn batch_era_versions_negotiate_down_to_the_latest() {
    for requested in ["2024-11-05", "2025-03-26"] {
        let (responses, _) = session(&[initialize(1, requested)]);
        assert_eq!(responses.len(), 1, "requested {requested}");
        assert_eq!(
            responses[0]["result"]["protocolVersion"], "2025-11-25",
            "requested {requested}: batching is not implemented, so the batch-era revision must not be echoed"
        );
    }
}

#[test]
fn invalid_requests_batches_and_ping_are_handled_on_the_wire() {
    let (responses, _) = session(&[
        initialize(1, "2025-11-25"),
        // JSON-RPC 2.0 section 5's invalid-request example: answered -32600, id null.
        json!({ "jsonrpc": "2.0", "method": 1, "params": "bar" }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "ping" }),
        json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {} }),
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": { "name": "setup_status", "arguments": [] }
        }),
        // A batch is one invalid request object, never a partial answer.
        json!([{ "jsonrpc": "2.0", "id": 6, "method": "ping" }]),
    ]);
    assert_eq!(responses.len(), 6, "responses: {responses:?}");
    assert_eq!(responses[1]["error"]["code"], -32600);
    assert_eq!(responses[1]["id"], Value::Null);
    assert_eq!(responses[2]["result"], json!({}));
    assert_eq!(responses[3]["error"]["code"], -32602);
    assert_eq!(
        responses[3]["error"]["message"],
        "tools/call: params.name is required"
    );
    assert_eq!(responses[4]["error"]["code"], -32602);
    assert_eq!(
        responses[4]["error"]["message"],
        "tools/call: params.arguments must be an object"
    );
    assert_eq!(responses[5]["error"]["code"], -32600);
    assert_eq!(responses[5]["id"], Value::Null);
}

#[test]
fn requests_before_initialize_are_rejected() {
    let (responses, _) = session(&[tools_list(2)]);
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0]["error"]["code"], -32600);
}

#[test]
fn unknown_tools_are_invalid_params() {
    let (responses, _) = session(&[
        initialize(1, "2025-11-25"),
        tools_call(2, "no_such_tool", json!({})),
    ]);
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[1]["error"]["code"], -32602);
    assert!(
        responses[1]["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("Unknown tool"),
        "error: {}",
        responses[1]
    );
}

#[test]
fn setup_plan_returns_the_dry_run_plan() {
    let (responses, _) = session(&[
        initialize(1, "2025-11-25"),
        tools_call(2, "setup_plan", json!({})),
    ]);
    assert_eq!(responses.len(), 2);
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], false, "{result}");
    assert_eq!(result["structuredContent"]["ok"], true);
    let plan = result["structuredContent"]["plan"]
        .as_str()
        .expect("plan text");
    assert!(plan.contains("== [1/9] preflight"), "{plan}");
    assert!(plan.contains("WOULD cargo build --release"), "{plan}");
}

#[test]
fn setup_plan_reports_a_missing_script() {
    let empty = TempDir::new("empty-repo");
    let prefix = TempDir::new("empty-prefix");
    let (responses, _) = session_at(
        &empty.path,
        &prefix.path,
        &[],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_plan", json!({})),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "script_missing"
    );
}

#[test]
fn setup_run_executes_the_sandboxed_pipeline() {
    let sandbox = Sandbox::new("run-ok");
    let (responses, stderr) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({})),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(
        result["isError"], false,
        "stderr: {stderr}\nresult: {result}"
    );
    assert_eq!(result["structuredContent"]["ok"], true);
    assert_eq!(result["structuredContent"]["ready"], true, "{result}");
    for bin in [
        "abras",
        "abras-scan",
        "abras-gui",
        "abras-pipewire",
        "abras-mcp",
    ] {
        assert!(
            sandbox.prefix().join(bin).is_file(),
            "{bin} was not installed"
        );
    }
    assert!(
        sandbox
            .config()
            .join("systemd/user/abras-pipewire.service")
            .is_file()
    );
    assert!(sandbox.config().join("abras/profile.json").is_file());
}

#[test]
fn setup_run_reports_a_failed_verifier() {
    let mut sandbox = Sandbox::new("run-fail");
    sandbox.set("ABRAS_MASTER_SETUP_SKIP_BUILD", "1");
    sandbox.set("ABRAS_MASTER_SETUP_VERIFY_BIN", "/bin/false");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({})),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], true, "{result}");
    assert_eq!(result["structuredContent"]["code"], "command_failed");
    assert_eq!(result["structuredContent"]["detail"]["exit"], 1, "{result}");
    assert!(
        !sandbox.prefix().exists(),
        "install ran after a failed verify"
    );
}

#[test]
fn setup_run_streams_progress_notifications_with_a_token() {
    let repo = fake_setup_repo(
        "progress-repo",
        "#!/usr/bin/env bash\necho step-one\nsleep 0.2\necho step-two\nsleep 0.2\necho 'ready: fake'\n",
    );
    let prefix = TempDir::new("progress-prefix");
    let (lines, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call_with_token(2, "setup_run", json!({}), json!("tok-1")),
        ],
    );
    assert_eq!(lines.len(), 5, "lines: {lines:?}");
    assert_eq!(lines[0]["id"], 1);
    let progress: Vec<&Value> = lines
        .iter()
        .filter(|line| line["method"] == "notifications/progress")
        .collect();
    assert_eq!(progress.len(), 3, "lines: {lines:?}");
    for (index, notification) in progress.iter().enumerate() {
        assert_eq!(notification["jsonrpc"], "2.0");
        assert_eq!(notification["params"]["progressToken"], "tok-1");
        assert_eq!(notification["params"]["progress"], (index + 1) as u64);
        assert!(
            notification["params"].get("total").is_none(),
            "no total may be invented: {notification}"
        );
    }
    let messages: Vec<&str> = progress
        .iter()
        .filter_map(|notification| notification["params"]["message"].as_str())
        .collect();
    assert_eq!(messages, ["step-one", "step-two", "ready: fake"]);
    let result = lines.last().expect("result line");
    assert_eq!(result["id"], 2);
    assert_eq!(result["result"]["isError"], false, "{result}");
    assert_eq!(result["result"]["structuredContent"]["ready"], true);
}

#[test]
fn setup_run_without_a_token_emits_no_progress() {
    let repo = fake_setup_repo("progress-none", "echo only-line\n");
    let prefix = TempDir::new("progress-none-prefix");
    let (lines, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({})),
        ],
    );
    assert_eq!(lines.len(), 2, "lines: {lines:?}");
    assert!(
        lines
            .iter()
            .all(|line| line["method"] != "notifications/progress")
    );
    assert_eq!(lines[1]["result"]["isError"], false);
}

#[test]
fn setup_run_progress_survives_a_child_that_exits_mid_stream() {
    let repo = fake_setup_repo("progress-kill", "echo first-line\nsleep 0.2\nexit 3\n");
    let prefix = TempDir::new("progress-kill-prefix");
    let (lines, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call_with_token(2, "setup_run", json!({}), json!(7)),
        ],
    );
    assert_eq!(lines.len(), 3, "lines: {lines:?}");
    assert_eq!(lines[0]["id"], 1);
    let progress: Vec<&Value> = lines
        .iter()
        .filter(|line| line["method"] == "notifications/progress")
        .collect();
    assert_eq!(progress.len(), 1, "lines: {lines:?}");
    assert_eq!(progress[0]["params"]["progressToken"], 7);
    assert_eq!(progress[0]["params"]["progress"], 1);
    let result = lines.last().expect("result line");
    assert_eq!(result["id"], 2);
    assert_eq!(result["result"]["isError"], true);
    assert_eq!(
        result["result"]["structuredContent"]["code"],
        "command_failed"
    );
    assert_eq!(result["result"]["structuredContent"]["detail"]["exit"], 3);
}

#[test]
fn verify_status_reports_the_latest_result() {
    let logs = TempDir::new("verify-pass");
    std::fs::write(logs.join("verify.status"), "verify exit=0\n").expect("status");
    std::fs::write(logs.join("verify.log"), "first\nsecond\n").expect("log");
    let prefix = TempDir::new("verify-pass-prefix");
    let envs = vec![("ABRAS_MASTER_SETUP_LOG_DIR", logs.str())];
    let (responses, _) = session_at(
        &repo_root(),
        &prefix.path,
        &[],
        &envs,
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "verify_status", json!({})),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], false, "{result}");
    assert_eq!(result["structuredContent"]["state"], "pass");
    assert_eq!(result["structuredContent"]["exit"], 0);
    assert!(
        result["structuredContent"]["log_tail"]
            .as_str()
            .unwrap_or_default()
            .contains("second")
    );
}

#[test]
fn verify_status_reports_a_missing_result() {
    let logs = TempDir::new("verify-missing");
    let prefix = TempDir::new("verify-missing-prefix");
    let envs = vec![("ABRAS_MASTER_SETUP_LOG_DIR", logs.str())];
    let (responses, _) = session_at(
        &repo_root(),
        &prefix.path,
        &[],
        &envs,
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "verify_status", json!({})),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "verify_missing"
    );
}

#[test]
fn daemon_start_refuses_without_a_unit() {
    let sandbox = Sandbox::new("daemon-start-absent");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_start", json!({})),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "unit_absent"
    );
}

#[test]
fn daemon_stop_refuses_without_a_unit() {
    let sandbox = Sandbox::new("daemon-stop-absent");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_stop", json!({})),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "unit_absent"
    );
}

#[test]
fn daemon_start_and_stop_call_systemctl() {
    let sandbox = Sandbox::new("daemon-ok");
    write_unit(&sandbox);
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_start", json!({})),
            tools_call(3, "daemon_stop", json!({})),
        ],
    );
    for response in &responses[1..] {
        assert_eq!(response["result"]["isError"], false, "{response}");
        assert_eq!(response["result"]["structuredContent"]["ok"], true);
    }
    let calls = std::fs::read_to_string(sandbox.tmp.join("systemctl.log")).expect("systemctl log");
    assert!(
        calls.contains("--user start abras-pipewire.service"),
        "{calls}"
    );
    assert!(
        calls.contains("--user stop abras-pipewire.service"),
        "{calls}"
    );
}

/// The control verbs are proved over a temp-socket stub daemon: no live
/// daemon, no PipeWire, and the sandboxed `PIPEWIRE_RUNTIME_DIR` means a tool
/// can never reach the developer's host.
#[cfg(unix)]
#[test]
fn daemon_status_reads_a_stub_daemon_over_the_control_socket() {
    let sandbox = Sandbox::new("daemon-status-stub");
    let mut state = stub_state();
    state["xtc"] = json!({
        "span_deg": 20.0,
        "dist_m": 0.9,
        "reg_beta": 0.02,
        "bass_hz": 120.0,
        "latency_samples": 1024,
        "generation": 3,
    });
    let (handle, seen) = spawn_stub_daemon(
        runtime_socket(&sandbox),
        vec![json!({ "v": 1, "id": 1, "ok": true, "state": state })],
    );
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &[],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_status", json!({})),
        ],
    );
    handle.join().expect("stub daemon thread");
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], false, "{result}");
    let status = &result["structuredContent"];
    assert_eq!(status["connected"], true, "{status}");
    assert_eq!(status["socket_exists"], true, "{status}");
    assert_eq!(status["xtc"]["generation"], 3, "{status}");
    assert_eq!(
        status["lifecycle"]["playback_state"], "streaming",
        "{status}"
    );
    assert_eq!(status["lifecycle"]["idle_exit"], Value::Null, "{status}");
    assert_eq!(
        status["lifecycle"]["relay_session"],
        Value::Null,
        "{status}"
    );
    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({ "v": 1, "id": 1, "cmd": "state" })]
    );
}

#[cfg(unix)]
#[test]
fn daemon_shutdown_sends_the_verb_and_accepts_eof() {
    let sandbox = Sandbox::new("daemon-shutdown-eof");
    let (handle, seen) = spawn_stub_daemon(runtime_socket(&sandbox), Vec::new());
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_shutdown", json!({})),
        ],
    );
    handle.join().expect("stub daemon thread");
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], false, "{result}");
    let shutdown = &result["structuredContent"];
    assert_eq!(shutdown["requested"], true, "{shutdown}");
    assert_eq!(shutdown["replied"], false, "{shutdown}");
    assert_eq!(shutdown["closed"], true, "{shutdown}");
    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({ "v": 1, "id": 1, "cmd": "shutdown" })]
    );
}

#[cfg(unix)]
#[test]
fn daemon_stop_falls_back_to_the_control_socket_without_a_unit() {
    let sandbox = Sandbox::new("daemon-stop-socket");
    // No `write_unit`: the unit file is absent, as on a GUI-spawned host.
    let (handle, seen) = spawn_stub_daemon(
        runtime_socket(&sandbox),
        vec![json!({ "v": 1, "id": 1, "ok": true, "state": stub_state() })],
    );
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_stop", json!({})),
        ],
    );
    handle.join().expect("stub daemon thread");
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], false, "{result}");
    let stop = &result["structuredContent"];
    assert_eq!(stop["via"], "control_socket", "{stop}");
    assert_eq!(stop["action"], "stop", "{stop}");
    assert_eq!(stop["replied"], true, "{stop}");
    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({ "v": 1, "id": 1, "cmd": "shutdown" })]
    );
}

#[cfg(unix)]
#[test]
fn daemon_set_xtc_keeps_the_daemons_named_refusal_code() {
    let sandbox = Sandbox::new("daemon-set-xtc-stub");
    let refusal = json!({
        "v": 1,
        "id": 1,
        "ok": false,
        "error": "a relay session is open; the canceller history would be reset",
        "code": "session_busy",
    });
    let (handle, seen) = spawn_stub_daemon(runtime_socket(&sandbox), vec![refusal]);
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(
                2,
                "daemon_set_xtc",
                json!({ "span_deg": 20.0, "dist_m": 0.9, "reg_beta": 0.02, "bass_hz": 120.0 }),
            ),
        ],
    );
    handle.join().expect("stub daemon thread");
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], true, "{result}");
    let error = &result["structuredContent"];
    assert_eq!(error["code"], "session_busy", "{error}");
    assert_eq!(error["detail"]["daemon_code"], "session_busy", "{error}");
    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({
            "v": 1,
            "id": 1,
            "cmd": "set_xtc",
            "span_deg": 20.0,
            "dist_m": 0.9,
            "reg_beta": 0.02,
            "bass_hz": 120.0,
        })]
    );
}

#[cfg(unix)]
#[test]
fn daemon_set_xtc_maps_a_code_less_refusal_to_daemon_refused() {
    let sandbox = Sandbox::new("daemon-set-xtc-plain");
    let refusal = json!({
        "v": 1,
        "id": 1,
        "ok": false,
        "error": "the XTC canceller was not armed at startup",
    });
    let (handle, seen) = spawn_stub_daemon(runtime_socket(&sandbox), vec![refusal]);
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(
                2,
                "daemon_set_xtc",
                json!({ "span_deg": 20.0, "dist_m": 0.9, "reg_beta": 0.02, "bass_hz": 120.0 }),
            ),
        ],
    );
    handle.join().expect("stub daemon thread");
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], true, "{result}");
    let error = &result["structuredContent"];
    assert_eq!(error["code"], "daemon_refused", "{error}");
    assert_eq!(error["detail"]["daemon_code"], Value::Null, "{error}");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("not armed at startup"),
        "{error}"
    );
    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({
            "v": 1,
            "id": 1,
            "cmd": "set_xtc",
            "span_deg": 20.0,
            "dist_m": 0.9,
            "reg_beta": 0.02,
            "bass_hz": 120.0,
        })]
    );
}

#[test]
fn daemon_set_xtc_refuses_an_out_of_range_document_before_the_socket() {
    let sandbox = Sandbox::new("daemon-set-xtc-bounds");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(
                2,
                "daemon_set_xtc",
                json!({ "span_deg": 0.0, "dist_m": 0.9, "reg_beta": 0.02, "bass_hz": 120.0 }),
            ),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], true, "{result}");
    assert_eq!(
        result["structuredContent"]["code"], "invalid_argument",
        "{result}"
    );
    assert!(
        result["structuredContent"]["message"]
            .as_str()
            .unwrap()
            .contains("span_deg"),
        "{result}"
    );
}

#[cfg(unix)]
#[test]
fn daemon_status_refuses_a_reply_over_the_line_cap() {
    let sandbox = Sandbox::new("daemon-status-line-cap");
    let mut state = stub_state();
    state["padding"] = json!("x".repeat(1_100_000));
    let (handle, _) = spawn_stub_daemon(
        runtime_socket(&sandbox),
        vec![json!({ "v": 1, "id": 1, "ok": true, "state": state })],
    );
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &[],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_status", json!({})),
        ],
    );
    handle.join().expect("stub daemon thread");
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], true, "{result}");
    assert_eq!(
        result["structuredContent"]["code"], "control_protocol_error",
        "{result}"
    );
    assert!(
        result["structuredContent"]["message"]
            .as_str()
            .unwrap()
            .contains("exceeded"),
        "{result}"
    );
}

#[test]
fn profile_create_writes_the_default_profile() {
    let sandbox = Sandbox::new("profile-ok");
    sandbox.install_fakes();
    let (responses, stderr) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "profile_create", json!({})),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(
        result["isError"], false,
        "stderr: {stderr}\nresult: {result}"
    );
    assert_eq!(
        result["structuredContent"]["profile_exists"], true,
        "{result}"
    );
    assert!(sandbox.config().join("abras/profile.json").is_file());
}

#[test]
fn profile_create_with_a_missing_capture_is_loud() {
    let sandbox = Sandbox::new("profile-missing");
    sandbox.install_fakes();
    let missing = sandbox.tmp.join("cache").join("abras-missing");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(
                2,
                "profile_create",
                json!({ "capture": missing.display().to_string() }),
            ),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "capture_not_found"
    );
}

#[test]
fn profile_create_refuses_a_non_stereo_layout() {
    let sandbox = Sandbox::new("profile-layout");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "profile_create", json!({ "layout": "5.1" })),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "invalid_argument"
    );
}

#[test]
fn mutating_tools_refuse_without_enable_writes() {
    let repo = TempDir::new("readonly-repo");
    let prefix = TempDir::new("readonly-prefix");
    let fake_bin = TempDir::new("readonly-bin");
    write_exe(&fake_bin.join("systemctl"), "#!/bin/sh\nexit 0\n");
    let path = format!(
        "{}:{}",
        fake_bin.path.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let envs = vec![
        ("PATH", path),
        (
            "XDG_CONFIG_HOME",
            fake_bin.join("config").display().to_string(),
        ),
    ];
    let (responses, _) = session_at(
        &repo.path,
        &prefix.path,
        &[],
        &envs,
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({})),
            tools_call(3, "daemon_start", json!({})),
            tools_call(4, "daemon_stop", json!({})),
            tools_call(5, "profile_create", json!({})),
            tools_call(6, "scan_run", json!({})),
            tools_call(7, "render_demo", json!({})),
            tools_call(8, "daemon_shutdown", json!({})),
            tools_call(9, "daemon_set_xtc", json!({})),
            tools_call(10, "sofa_export", json!({})),
            tools_call(11, "hptf_bake", json!({})),
            tools_call(12, "hptf_sweep", json!({})),
            tools_call(13, "hesuvi_export", json!({})),
            tools_call(14, "downstream_eq", json!({})),
            tools_call(15, "headphone_eq", json!({})),
            tools_call(16, "peq_export", json!({})),
            tools_call(17, "bridge", json!({})),
            tools_call(18, "monitor_run", json!({})),
        ],
    );
    assert_eq!(responses.len(), 18, "{responses:?}");
    for response in &responses[1..] {
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"], "writes_disabled",
            "{response}"
        );
    }
}

#[test]
fn capture_outside_the_allowlist_is_refused() {
    let sandbox = Sandbox::new("path-refused");
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        sandbox.envs(),
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({ "capture": "/etc" })),
        ],
    );
    assert_eq!(responses[1]["result"]["isError"], true);
    assert_eq!(
        responses[1]["result"]["structuredContent"]["code"],
        "path_not_allowed"
    );
}

#[test]
fn capture_traversal_variants_and_symlinks_are_refused() {
    let repo = fake_setup_repo("sec-capture", "echo 'ready: fake'\n");
    let outside = TempDir::new("sec-outside");
    std::os::unix::fs::symlink(&outside.path, repo.join("escape")).expect("symlink");
    let prefix = TempDir::new("sec-capture-prefix");
    let (responses, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({ "capture": ".." })),
            tools_call(3, "setup_run", json!({ "capture": "../../.." })),
            tools_call(4, "setup_run", json!({ "capture": "scripts/../.." })),
            tools_call(5, "setup_run", json!({ "capture": "/etc" })),
            tools_call(6, "setup_run", json!({ "capture": "escape" })),
            tools_call(7, "setup_run", json!({ "capture": "" })),
            tools_call(8, "setup_run", json!({ "capture": "bad\u{0}path" })),
        ],
    );
    assert_eq!(responses.len(), 8, "{responses:?}");
    for response in &responses[1..6] {
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"], "path_not_allowed",
            "{response}"
        );
    }
    // An empty capture would silently mean the repo root, and a NUL byte makes
    // Command::arg fail at spawn time; both are argument errors.
    for response in &responses[6..] {
        assert_eq!(
            response["result"]["structuredContent"]["code"], "invalid_argument",
            "{response}"
        );
    }
}

#[test]
fn write_gate_blocks_side_effects_not_just_errors() {
    let repo = TempDir::new("sec-gate-repo");
    std::fs::create_dir_all(repo.join("scripts")).expect("scripts");
    std::fs::write(
        repo.join("scripts/master-setup.sh"),
        "#!/bin/sh\ntouch \"$ABRAS_TEST_MARKER\"\necho 'ready: fake'\n",
    )
    .expect("fake script");
    let fake_bin = TempDir::new("sec-gate-bin");
    write_exe(
        &fake_bin.join("systemctl"),
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$ABRAS_TEST_SYSTEMCTL_LOG\"\nexit 0\n",
    );
    let marker = repo.join("script-ran");
    let systemctl_log = repo.join("systemctl.log");
    let path = format!(
        "{}:{}",
        fake_bin.path.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let envs = vec![
        ("PATH", path),
        ("ABRAS_TEST_MARKER", marker.display().to_string()),
        (
            "ABRAS_TEST_SYSTEMCTL_LOG",
            systemctl_log.display().to_string(),
        ),
        ("XDG_CONFIG_HOME", repo.join("config").display().to_string()),
    ];
    let prefix = TempDir::new("sec-gate-prefix");
    let (responses, _) = session_at(
        &repo.path,
        &prefix.path,
        &[],
        &envs,
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({})),
            tools_call(3, "daemon_start", json!({})),
            tools_call(4, "daemon_stop", json!({})),
            tools_call(5, "profile_create", json!({})),
            tools_call(6, "scan_run", json!({})),
            tools_call(7, "render_demo", json!({})),
            tools_call(8, "daemon_shutdown", json!({})),
            tools_call(9, "daemon_set_xtc", json!({})),
            tools_call(10, "sofa_export", json!({})),
            tools_call(11, "hptf_bake", json!({})),
            tools_call(12, "hptf_sweep", json!({})),
            tools_call(13, "hesuvi_export", json!({})),
            tools_call(14, "downstream_eq", json!({})),
            tools_call(15, "headphone_eq", json!({})),
            tools_call(16, "peq_export", json!({})),
            tools_call(17, "bridge", json!({})),
            tools_call(18, "monitor_run", json!({})),
        ],
    );
    assert_eq!(responses.len(), 18, "{responses:?}");
    for response in &responses[1..] {
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"], "writes_disabled",
            "{response}"
        );
    }
    assert!(!marker.exists(), "setup script ran without --enable-writes");
    assert!(
        !systemctl_log.exists(),
        "systemctl ran without --enable-writes"
    );
}

#[test]
fn an_oversized_message_is_refused_and_the_next_request_still_runs() {
    let oversized = json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "ping",
        "params": { "pad": "x".repeat(2 * 1024 * 1024) }
    });
    let (responses, _) = session(&[oversized, initialize(1, "2025-11-25")]);
    assert_eq!(responses.len(), 2, "{responses:?}");
    assert_eq!(responses[0]["id"], Value::Null);
    assert_eq!(responses[0]["error"]["code"], -32700);
    let message = responses[0]["error"]["message"]
        .as_str()
        .unwrap_or_default();
    assert!(message.contains("1048576"), "{message}");
    assert_eq!(responses[1]["id"], 1);
    assert_eq!(responses[1]["result"]["protocolVersion"], "2025-11-25");
}

#[test]
fn a_progress_token_cannot_break_stdout_framing() {
    let repo = fake_setup_repo("sec-token", "echo step\n");
    let prefix = TempDir::new("sec-token-prefix");
    let token = "tok\n\"quoted\\ backslash";
    let (lines, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call_with_token(2, "setup_run", json!({}), json!(token)),
        ],
    );
    assert_eq!(lines.len(), 3, "lines: {lines:?}");
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["method"], "notifications/progress");
    assert_eq!(lines[1]["params"]["progressToken"], token);
    assert_eq!(lines[2]["id"], 2);
    assert_eq!(lines[2]["result"]["isError"], false, "{}", lines[2]);
}

#[test]
fn unknown_arguments_are_refused_instead_of_silently_ignored() {
    let repo = fake_setup_repo("sec-args", "echo 'ready: fake'\n");
    let prefix = TempDir::new("sec-args-prefix");
    let (responses, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_status", json!({ "enable_writes": true })),
            tools_call(
                3,
                "setup_run",
                json!({ "prefix": "/etc", "capture": repo.path.display().to_string() }),
            ),
            tools_call(4, "profile_create", json!({ "cuda": "off" })),
            tools_call(5, "setup_run", json!({ "cuda": "off" })),
        ],
    );
    assert_eq!(responses.len(), 5, "{responses:?}");
    for response in &responses[1..4] {
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"], "invalid_argument",
            "{response}"
        );
    }
    assert_eq!(responses[4]["result"]["isError"], false, "{}", responses[4]);
}

#[test]
fn client_capture_stays_one_argv_element_and_is_not_shell_evaluated() {
    let repo = TempDir::new("sec-argv");
    std::fs::create_dir_all(repo.join("scripts")).expect("scripts");
    std::fs::write(
        repo.join("scripts/master-setup.sh"),
        "#!/bin/sh\nprintf 'ARG<%s>\\n' \"$@\"\n",
    )
    .expect("fake script");
    let evil_name = "semi;colon $(id) `id`";
    std::fs::create_dir_all(repo.join(evil_name)).expect("evil dir");
    let prefix = TempDir::new("sec-argv-prefix");
    let (responses, _) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[],
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_run", json!({ "capture": evil_name })),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(result["isError"], false, "{result}");
    let stdout_tail = result["structuredContent"]["stdout_tail"]
        .as_str()
        .expect("stdout_tail");
    let canonical = std::fs::canonicalize(repo.join(evil_name)).expect("canonicalize");
    let expected = format!("ARG<{}>", canonical.display());
    assert!(
        stdout_tail.lines().any(|line| line == expected),
        "capture not passed as one argv element; stdout: {stdout_tail}"
    );
    assert!(
        stdout_tail.lines().any(|line| line == "ARG<--capture>"),
        "capture flag missing; stdout: {stdout_tail}"
    );
    assert!(
        !stdout_tail.contains("uid="),
        "command substitution ran; stdout: {stdout_tail}"
    );
}

/// The writes gate is affirmative-only: an explicit `1`/`true` opens it, while
/// `0`, `false`, an empty value, or unset leaves it closed.
///
/// This is the RED LEG for the affirmative-only policy. The pre-fix helper was
/// presence-only (`std::env::var(name).is_ok()`), so the `WRITES_GATE=0`,
/// `=false` and `=""` children would have answered `path_not_allowed` (gate
/// open) where this test requires `writes_disabled`. The affirmative half
/// proves `1`/`true` really opens the gate: the same mutating call passes the
/// writes check and is then refused by the path allowlist (`path_not_allowed`),
/// so the gate was the only thing that changed.
#[test]
fn writes_gate_sabotage_requires_an_explicit_affirmative() {
    let prefix = TempDir::new("sab-writes-prefix");
    let cases = [
        (Some(""), "writes_disabled"),
        (Some("0"), "writes_disabled"),
        (Some("false"), "writes_disabled"),
        (None, "writes_disabled"),
        (Some("1"), "path_not_allowed"),
        (Some("true"), "path_not_allowed"),
    ];
    for (value, expected) in cases {
        let mut envs: Vec<(&str, String)> = Vec::new();
        // The child must not inherit an ambient allowlist skip; `/etc` is a
        // real directory outside every write root, so with the gate open the
        // allowlist is the next refusal (and no script is ever executed).
        let mut removals = vec!["ABRAS_SABOTAGE_MCP_SKIP_WRITE_ALLOWLIST"];
        match value {
            Some(value) => envs.push(("ABRAS_SABOTAGE_MCP_WRITES_GATE", value.to_string())),
            None => removals.push("ABRAS_SABOTAGE_MCP_WRITES_GATE"),
        }
        let (responses, stderr) = session_at_with(
            &repo_root(),
            &prefix.path,
            &[],
            &envs,
            &removals,
            &[
                initialize(1, "2025-11-25"),
                tools_call(2, "setup_run", json!({ "capture": "/etc" })),
            ],
        );
        assert_eq!(responses.len(), 2, "{responses:?}");
        let result = &responses[1]["result"];
        assert_eq!(result["isError"], true, "WRITES_GATE={value:?}");
        assert_eq!(
            result["structuredContent"]["code"], expected,
            "WRITES_GATE={value:?}: stderr: {stderr}\nresult: {result}"
        );
    }
}

/// The capture root allowlist is affirmative-only too. With the writes gate
/// forced open, an out-of-root target must still be refused with
/// `path_not_allowed` unless `SKIP_WRITE_ALLOWLIST` is exactly `1`/`true`; when
/// it is, the same call passes the allowlist and fails at the next real check
/// (`capture_not_found`).
///
/// RED LEG: under the presence-only helper, `SKIP_WRITE_ALLOWLIST=0`/`false`
/// would have skipped the allowlist and produced `capture_not_found` here.
#[test]
fn skip_write_allowlist_sabotage_requires_an_explicit_affirmative() {
    let prefix = TempDir::new("sab-allowlist-prefix");
    // Absolute, outside repo/prefix/cache, and missing: past the allowlist the
    // next refusal is capture_not_found, before any script can run.
    let capture = "/nonexistent-abras-a15-capture";
    let cases = [
        (Some(""), "path_not_allowed"),
        (Some("0"), "path_not_allowed"),
        (Some("false"), "path_not_allowed"),
        (None, "path_not_allowed"),
        (Some("1"), "capture_not_found"),
        (Some("true"), "capture_not_found"),
    ];
    for (value, expected) in cases {
        let mut envs: Vec<(&str, String)> =
            vec![("ABRAS_SABOTAGE_MCP_WRITES_GATE", "1".to_string())];
        let mut removals: Vec<&str> = Vec::new();
        match value {
            Some(value) => {
                envs.push(("ABRAS_SABOTAGE_MCP_SKIP_WRITE_ALLOWLIST", value.to_string()))
            }
            None => removals.push("ABRAS_SABOTAGE_MCP_SKIP_WRITE_ALLOWLIST"),
        }
        let (responses, stderr) = session_at_with(
            &repo_root(),
            &prefix.path,
            &[],
            &envs,
            &removals,
            &[
                initialize(1, "2025-11-25"),
                tools_call(2, "setup_run", json!({ "capture": capture })),
            ],
        );
        assert_eq!(responses.len(), 2, "{responses:?}");
        let result = &responses[1]["result"];
        assert_eq!(result["isError"], true, "SKIP_WRITE_ALLOWLIST={value:?}");
        assert_eq!(
            result["structuredContent"]["code"], expected,
            "SKIP_WRITE_ALLOWLIST={value:?}: stderr: {stderr}\nresult: {result}"
        );
    }
}

/// Exercises the compiled `DROP_STATUS_FIELD` leg: with the switch on,
/// `setup_status` loses `repo.git_head` (the normal-mode presence of that field
/// is pinned by `initialize_tools_list_and_status_follow_the_lifecycle`).
#[test]
fn drop_status_field_sabotage_removes_git_head() {
    let prefix = TempDir::new("sab-status-prefix");
    let (responses, stderr) = session_at(
        &repo_root(),
        &prefix.path,
        &[],
        &[("ABRAS_SABOTAGE_MCP_DROP_STATUS_FIELD", "1".to_string())],
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "setup_status", json!({})),
        ],
    );
    let result = &responses[1]["result"];
    assert_eq!(
        result["isError"], false,
        "stderr: {stderr}\nresult: {result}"
    );
    let status = &result["structuredContent"];
    assert_eq!(status["repo"]["valid"], true, "{status}");
    assert!(
        status["repo"].get("git_head").is_none(),
        "git_head survived the sabotage: {status}"
    );
}

/// Exercises the compiled `DROP_PROGRESS_TOKEN` leg: a request that carries a
/// valid `_meta.progressToken` must yield no `notifications/progress` while the
/// switch is on, and the call itself must still succeed.
#[test]
fn drop_progress_token_sabotage_emits_no_progress_notifications() {
    let repo = fake_setup_repo("sab-token-repo", "echo step-one\necho 'ready: fake'\n");
    let prefix = TempDir::new("sab-token-prefix");
    let (lines, stderr) = session_at(
        &repo.path,
        &prefix.path,
        &["--enable-writes"],
        &[("ABRAS_SABOTAGE_MCP_DROP_PROGRESS_TOKEN", "1".to_string())],
        &[
            initialize(1, "2025-11-25"),
            tools_call_with_token(2, "setup_run", json!({}), json!("tok-1")),
        ],
    );
    assert_eq!(lines.len(), 2, "stderr: {stderr}\nlines: {lines:?}");
    assert!(
        lines
            .iter()
            .all(|line| line["method"] != "notifications/progress"),
        "progress was emitted despite the sabotage: {lines:?}"
    );
    assert_eq!(lines[1]["result"]["isError"], false, "{}", lines[1]);
}

/// `VERSION_ECHO`: initialize must echo `2024-11-05` regardless of the
/// requested revision; `0` must leave negotiation untouched.
#[test]
fn version_echo_sabotage_flips_the_negotiated_revision() {
    let prefix = TempDir::new("sab-echo-prefix");
    for (value, expected) in [("1", "2024-11-05"), ("0", "2025-06-18")] {
        let (responses, _) = session_at(
            &repo_root(),
            &prefix.path,
            &[],
            &[("ABRAS_SABOTAGE_MCP_VERSION_ECHO", value.to_string())],
            &[initialize(1, "2025-06-18")],
        );
        assert_eq!(responses.len(), 1);
        assert_eq!(
            responses[0]["result"]["protocolVersion"], expected,
            "VERSION_ECHO={value}"
        );
    }
}

/// `SILENT_INVALID_REQUEST`: a malformed request without an id (JSON-RPC 2.0
/// section 5's own example) gets no response at all; `0` still answers -32600
/// with a null id.
#[test]
fn silent_invalid_request_sabotage_suppresses_the_error_response() {
    let prefix = TempDir::new("sab-silent-prefix");
    let invalid = json!({ "jsonrpc": "2.0", "params": "bar" });
    for (value, expected_responses) in [("1", 1usize), ("0", 2usize)] {
        let (responses, _) = session_at(
            &repo_root(),
            &prefix.path,
            &[],
            &[(
                "ABRAS_SABOTAGE_MCP_SILENT_INVALID_REQUEST",
                value.to_string(),
            )],
            &[initialize(1, "2025-11-25"), invalid.clone()],
        );
        assert_eq!(
            responses.len(),
            expected_responses,
            "SILENT_INVALID_REQUEST={value}: {responses:?}"
        );
        if value == "0" {
            assert_eq!(responses[1]["error"]["code"], -32600);
            assert_eq!(responses[1]["id"], Value::Null);
        }
    }
}

/// `PLAN_NO_SCRIPT_CHECK`: with no `scripts/master-setup.sh`, the sabotage
/// skips the `script_missing` refusal and runs bash on the missing path (which
/// exits 127, surfacing as `command_failed`); `0` keeps `script_missing`.
#[test]
fn plan_no_script_check_sabotage_runs_the_missing_script() {
    let repo = TempDir::new("sab-plan-repo");
    let prefix = TempDir::new("sab-plan-prefix");
    for (value, expected) in [("1", "command_failed"), ("0", "script_missing")] {
        let (responses, _) = session_at(
            &repo.path,
            &prefix.path,
            &[],
            &[("ABRAS_SABOTAGE_MCP_PLAN_NO_SCRIPT_CHECK", value.to_string())],
            &[
                initialize(1, "2025-11-25"),
                tools_call(2, "setup_plan", json!({})),
            ],
        );
        let result = &responses[1]["result"];
        assert_eq!(result["isError"], true, "PLAN_NO_SCRIPT_CHECK={value}");
        assert_eq!(
            result["structuredContent"]["code"], expected,
            "PLAN_NO_SCRIPT_CHECK={value}: {result}"
        );
        if value == "1" {
            assert_eq!(
                result["structuredContent"]["detail"]["exit"], 127,
                "PLAN_NO_SCRIPT_CHECK={value}: {result}"
            );
        }
    }
}

/// `SETUP_RUN_IGNORE_EXIT`: a script that exits 3 is reported as ok; `0`
/// keeps `command_failed` with the same exit code.
#[test]
fn setup_run_ignore_exit_sabotage_reports_failure_as_ok() {
    let repo = fake_setup_repo("sab-ignore-exit", "#!/bin/sh\nexit 3\n");
    let prefix = TempDir::new("sab-ignore-exit-prefix");
    for (value, expected_error) in [("1", false), ("0", true)] {
        let (responses, _) = session_at(
            &repo.path,
            &prefix.path,
            &["--enable-writes"],
            &[(
                "ABRAS_SABOTAGE_MCP_SETUP_RUN_IGNORE_EXIT",
                value.to_string(),
            )],
            &[
                initialize(1, "2025-11-25"),
                tools_call(2, "setup_run", json!({})),
            ],
        );
        let result = &responses[1]["result"];
        assert_eq!(
            result["isError"], expected_error,
            "SETUP_RUN_IGNORE_EXIT={value}: {result}"
        );
        if value == "1" {
            assert_eq!(result["structuredContent"]["ok"], true);
            assert_eq!(result["structuredContent"]["exit"], 3);
        } else {
            assert_eq!(result["structuredContent"]["code"], "command_failed");
            assert_eq!(result["structuredContent"]["detail"]["exit"], 3);
        }
    }
}

/// `VERIFY_IGNORE_STATUS`: no status/log files yields `state: unknown` instead
/// of `verify_missing`; `0` keeps the refusal.
#[test]
fn verify_ignore_status_sabotage_reports_unknown_instead_of_refusing() {
    let logs = TempDir::new("sab-verify-logs");
    let prefix = TempDir::new("sab-verify-prefix");
    for (value, expected_error) in [("1", false), ("0", true)] {
        let (responses, _) = session_at(
            &repo_root(),
            &prefix.path,
            &[],
            &[
                ("ABRAS_MASTER_SETUP_LOG_DIR", logs.str()),
                ("ABRAS_SABOTAGE_MCP_VERIFY_IGNORE_STATUS", value.to_string()),
            ],
            &[
                initialize(1, "2025-11-25"),
                tools_call(2, "verify_status", json!({})),
            ],
        );
        let result = &responses[1]["result"];
        assert_eq!(
            result["isError"], expected_error,
            "VERIFY_IGNORE_STATUS={value}: {result}"
        );
        if value == "1" {
            assert_eq!(result["structuredContent"]["state"], "unknown");
            assert_eq!(result["structuredContent"]["log_exists"], false);
        } else {
            assert_eq!(result["structuredContent"]["code"], "verify_missing");
        }
    }
}

/// `DAEMON_START_IGNORE_UNIT` / `DAEMON_STOP_IGNORE_UNIT`: with no unit file,
/// the sabotage skips the `unit_absent` refusal and reaches systemctl; `0`
/// keeps the refusal and never runs systemctl. Nothing touches the live user
/// session: `systemctl` is the sandbox fake on PATH, and no unit is installed.
#[test]
fn daemon_ignore_unit_sabotage_reaches_systemctl() {
    let sandbox = Sandbox::new("sab-daemon");
    let mut envs = sandbox.envs().to_vec();
    envs.push((
        "ABRAS_SABOTAGE_MCP_DAEMON_START_IGNORE_UNIT",
        "0".to_string(),
    ));
    envs.push((
        "ABRAS_SABOTAGE_MCP_DAEMON_STOP_IGNORE_UNIT",
        "0".to_string(),
    ));
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        &envs,
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_start", json!({})),
            tools_call(3, "daemon_stop", json!({})),
        ],
    );
    for response in &responses[1..] {
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"], "unit_absent",
            "{response}"
        );
    }
    assert!(
        !sandbox.tmp.join("systemctl.log").exists(),
        "systemctl ran without the sabotage"
    );

    let mut envs = sandbox.envs().to_vec();
    envs.push((
        "ABRAS_SABOTAGE_MCP_DAEMON_START_IGNORE_UNIT",
        "1".to_string(),
    ));
    envs.push((
        "ABRAS_SABOTAGE_MCP_DAEMON_STOP_IGNORE_UNIT",
        "1".to_string(),
    ));
    let (responses, _) = session_at(
        &repo_root(),
        sandbox.prefix(),
        &["--enable-writes"],
        &envs,
        &[
            initialize(1, "2025-11-25"),
            tools_call(2, "daemon_start", json!({})),
            tools_call(3, "daemon_stop", json!({})),
        ],
    );
    for response in &responses[1..] {
        assert_eq!(response["result"]["isError"], false, "{response}");
        assert_eq!(response["result"]["structuredContent"]["ok"], true);
    }
    let calls = std::fs::read_to_string(sandbox.tmp.join("systemctl.log")).expect("systemctl log");
    assert!(
        calls.contains("--user start abras-pipewire.service"),
        "{calls}"
    );
    assert!(
        calls.contains("--user stop abras-pipewire.service"),
        "{calls}"
    );
}

/// `PROFILE_SKIP_CAPTURE_CHECK`: a missing capture inside the write roots is
/// accepted and reaches the profile script; `0` keeps `capture_not_found`.
/// The repo script is a local fake, so no build runs.
#[test]
fn profile_skip_capture_check_sabotage_accepts_a_missing_capture() {
    let repo = fake_setup_repo("sab-profile-repo", "echo 'ready: fake'\n");
    let prefix = TempDir::new("sab-profile-prefix");
    let config = TempDir::new("sab-profile-config");
    let missing = repo.join("missing-capture");
    for (value, expected_error) in [("1", false), ("0", true)] {
        let envs = vec![
            ("XDG_CONFIG_HOME", config.str()),
            (
                "ABRAS_SABOTAGE_MCP_PROFILE_SKIP_CAPTURE_CHECK",
                value.to_string(),
            ),
        ];
        let (responses, _) = session_at(
            &repo.path,
            &prefix.path,
            &["--enable-writes"],
            &envs,
            &[
                initialize(1, "2025-11-25"),
                tools_call(
                    2,
                    "profile_create",
                    json!({ "capture": missing.display().to_string() }),
                ),
            ],
        );
        let result = &responses[1]["result"];
        assert_eq!(
            result["isError"], expected_error,
            "PROFILE_SKIP_CAPTURE_CHECK={value}: {result}"
        );
        if value == "1" {
            assert_eq!(result["structuredContent"]["ok"], true);
            assert_eq!(
                result["structuredContent"]["capture"],
                missing.display().to_string()
            );
            assert_eq!(result["structuredContent"]["profile_exists"], false);
        } else {
            assert_eq!(result["structuredContent"]["code"], "capture_not_found");
        }
    }
}

/// `ADVERTISE_BATCH_ERA`: initialize advertises the batch-era revisions, so a
/// client requesting `2024-11-05` gets it echoed; `0` negotiates down to the
/// latest supported revision instead.
#[test]
fn advertise_batch_era_sabotage_echoes_a_batch_revision() {
    let prefix = TempDir::new("sab-batch-prefix");
    for (value, expected) in [("1", "2024-11-05"), ("0", "2025-11-25")] {
        let (responses, _) = session_at(
            &repo_root(),
            &prefix.path,
            &[],
            &[("ABRAS_SABOTAGE_MCP_ADVERTISE_BATCH_ERA", value.to_string())],
            &[initialize(1, "2024-11-05")],
        );
        assert_eq!(
            responses[0]["result"]["protocolVersion"], expected,
            "ADVERTISE_BATCH_ERA={value}"
        );
    }
}

/// `STALE_HINTS`: tool annotations revert to the pre-audit values (nothing is
/// destructive or non-idempotent); `0` keeps the audited hints, and the
/// sabotage never changes `readOnlyHint`.
#[test]
fn stale_hints_sabotage_reverts_the_annotations() {
    let prefix = TempDir::new("sab-hints-prefix");
    for (value, destructive, idempotent) in [("1", false, true), ("0", true, false)] {
        let (responses, _) = session_at(
            &repo_root(),
            &prefix.path,
            &[],
            &[("ABRAS_SABOTAGE_MCP_STALE_HINTS", value.to_string())],
            &[initialize(1, "2025-11-25"), tools_list(2)],
        );
        let tools = responses[1]["result"]["tools"]
            .as_array()
            .expect("tools array");
        let setup_run = tools
            .iter()
            .find(|tool| tool["name"] == "setup_run")
            .expect("setup_run");
        assert_eq!(
            setup_run["annotations"]["destructiveHint"], destructive,
            "STALE_HINTS={value}: {setup_run}"
        );
        assert_eq!(
            setup_run["annotations"]["idempotentHint"], idempotent,
            "STALE_HINTS={value}: {setup_run}"
        );
        let setup_status = tools
            .iter()
            .find(|tool| tool["name"] == "setup_status")
            .expect("setup_status");
        assert_eq!(setup_status["annotations"]["readOnlyHint"], true);
    }
}
