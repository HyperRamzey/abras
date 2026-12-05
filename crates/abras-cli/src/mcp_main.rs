//! `abras-mcp`: opt-in Model Context Protocol (MCP) stdio server for ABRAS setup.
//!
//! Wire format: JSON-RPC 2.0 over stdio, one UTF-8 message per line
//! (`modelcontextprotocol.io/specification/2025-11-25/basic/transports`).
//! Nothing but MCP messages is ever written to stdout; diagnostics go to
//! stderr. The server is never started by `abras-pipewire` or `abras-gui`: a
//! client (an MCP host) launches it explicitly.
//!
//! Implements `setup_status`, `setup_plan`, `setup_run`, `verify_status`,
//! `daemon_start`, `daemon_stop`, `daemon_status`, `daemon_shutdown`,
//! `daemon_set_xtc`, `daemon_plan`, `profile_create`, `scan_run`,
//! `render_demo`, `sofa_export`, `hptf_bake`, `hptf_sweep`, `hesuvi_export`,
//! `downstream_eq`, `headphone_eq`, `peq_export`, `bridge`, `device_status`
//! and `monitor_run`. The seventeen mutating tools sit behind
//! `--enable-writes` (`require_writes`).
//!
//! `setup_status` and `setup_plan` enumerate every user-facing feature as a
//! stage with a detect-only state (`done` / `ready` / `missing-input` /
//! `not-built` / `failed`), so a client can see what is left before running
//! anything; the stages name the tool or delegate that performs the work.
//!
//! The three live control verbs speak the `abras-pipewire` v1 control socket
//! through [`mcp_protocol`]: `daemon_status` reads the snapshot,
//! `daemon_shutdown` sends `{"cmd":"shutdown"}` and treats a connection that
//! closes after the write as success, and `daemon_set_xtc` stages the four
//! canceller knobs. `daemon_stop` still prefers the systemd unit; when no unit
//! is installed it falls back to the same socket `shutdown`.

// The tool table is one `json!` literal whose macro expansion nests past the
// default 128-level recursion limit now that `render_demo` carries the room,
// mastering, upmix, XTC, ambisonic, measured-head, enhancement and conversion
// flag groups.
#![recursion_limit = "1024"]

use clap::Parser;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

mod mcp_protocol;

/// Protocol revisions this server actually implements. 2025-03-26 is
/// deliberately absent: it made *receiving* JSON-RPC batches a MUST, and this
/// server answers a JSON array with one `-32600` (batching was removed in
/// 2025-06-18). A 2025-03-26 client is therefore negotiated down to LATEST
/// instead of being told a revision is spoken here that is not. When the
/// client names an implemented revision, the server MUST echo it
/// (`.../basic/lifecycle#version-negotiation`).
const IMPLEMENTED_PROTOCOLS: &[&str] = &["2025-06-18", "2025-11-25"];
const LATEST_PROTOCOL: &str = "2025-11-25";
const SERVER_NAME: &str = "abras-mcp";

/// Upper bound on one stdin JSON-RPC message. The transport is
/// newline-delimited and `BufRead::lines` grows without bound on a client that
/// never sends a newline; the largest legitimate message here is a tool call
/// with a path argument (a few KiB).
const MAX_MESSAGE_BYTES: usize = 1 << 20;

#[derive(Parser, Debug)]
#[command(
    name = "abras-mcp",
    version,
    about = "ABRAS setup/diagnostics MCP server (stdio JSON-RPC; opt-in, read-only by default)"
)]
struct Args {
    /// Allow the mutating tools (setup_run, scan_run, render_demo,
    /// profile_create, sofa_export, hptf_bake, hptf_sweep, hesuvi_export,
    /// downstream_eq, headphone_eq, peq_export, daemon_start, daemon_stop,
    /// daemon_shutdown, daemon_set_xtc). Off by default.
    #[arg(long)]
    enable_writes: bool,
    /// Repository root the tools operate on (default: $ABRAS_REPO_ROOT, else cwd).
    #[arg(long, value_name = "PATH")]
    repo: Option<PathBuf>,
    /// Install prefix (default: $ABRAS_INSTALL_DIR, else ~/.local/bin).
    #[arg(long, value_name = "PATH")]
    install_prefix: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct Config {
    enable_writes: bool,
    repo: PathBuf,
    install_prefix: PathBuf,
}

/// A present-but-empty path override means "unset": the in-tree `ABRAS_*` rule
/// (`abras_core::probe::resolve_override`) and the XDG base-directory spec both
/// say an empty value selects the default. Without the filter an empty
/// `$ABRAS_INSTALL_DIR` or `$XDG_CONFIG_HOME` would resolve against the current
/// directory instead of `~/.local/bin` / `~/.config`.
fn path_override(value: Option<std::ffi::OsString>) -> Option<PathBuf> {
    value.filter(|v| !v.is_empty()).map(PathBuf::from)
}

impl Config {
    fn resolve(args: &Args) -> Result<Self, String> {
        let repo = args
            .repo
            .clone()
            .or_else(|| path_override(std::env::var_os("ABRAS_REPO_ROOT")))
            .unwrap_or(std::env::current_dir().map_err(|e| format!("cwd: {e}"))?);
        // Absolute and symlink-resolved: the write-confinement roots are
        // prefix tests, and a relative "." would normalize to an empty path
        // that every target starts with.
        let repo = if repo.is_absolute() {
            repo
        } else {
            std::env::current_dir()
                .map_err(|e| format!("cwd: {e}"))?
                .join(repo)
        };
        let repo = std::fs::canonicalize(&repo).unwrap_or(repo);
        let install_prefix = match args.install_prefix.clone() {
            Some(path) => path,
            None => match path_override(std::env::var_os("ABRAS_INSTALL_DIR")) {
                Some(path) => path,
                None => path_override(std::env::var_os("HOME"))
                    .map(|home| home.join(".local/bin"))
                    .ok_or_else(|| {
                        "HOME is unset and --install-prefix was not given".to_string()
                    })?,
            },
        };
        let install_prefix = if install_prefix.is_absolute() {
            install_prefix
        } else {
            std::env::current_dir()
                .map_err(|e| format!("cwd: {e}"))?
                .join(install_prefix)
        };
        Ok(Self {
            enable_writes: args.enable_writes,
            repo,
            install_prefix,
        })
    }
}

/// Opens one control-socket transport. The binary uses the real Unix socket;
/// unit tests inject a scripted stub, so the tool logic is testable without a
/// daemon.
type ControlConnector = dyn Fn(&Path) -> io::Result<Box<dyn mcp_protocol::Transport>>;

/// Runs one child process under a wall-clock deadline, forwarding its stdout
/// lines as they arrive. Production is [`run_program_with_deadline`]; unit
/// tests inject a fake so `scan_run`/`render_demo`/`profile_create` never
/// build, scan or render for real.
type ProgramRunner = dyn Fn(
    &Path,
    &[String],
    std::time::Duration,
    &mut dyn FnMut(&str),
) -> Result<RunOutput, ToolError>;

struct Server {
    config: Config,
    /// Set once the `initialize` response has been sent; every other request
    /// is refused until then.
    initialized: bool,
    /// How `daemon_status`/`daemon_shutdown`/`daemon_set_xtc` reach the
    /// daemon. Production is [`mcp_protocol::connect`].
    control: Box<ControlConnector>,
    /// Test-only socket path, so unit tests never consult the process
    /// environment. `None` in the binary.
    control_socket_override: Option<PathBuf>,
    /// How the feature tools run a child. Production is
    /// [`run_program_with_deadline`]; tests inject a scripted fake.
    runner: Box<ProgramRunner>,
    /// Test-only config-directory override, so the profile tests never read
    /// or write the operator's `~/.config`. `None` in the binary.
    config_home_override: Option<PathBuf>,
    /// Test-only master-setup log-directory override, so the verify tests
    /// never depend on the operator's last run. `None` in the binary.
    log_dir_override: Option<PathBuf>,
}

impl Server {
    fn new(config: Config) -> Self {
        Self {
            config,
            initialized: false,
            control: Box::new(mcp_protocol::connect),
            control_socket_override: None,
            runner: Box::new(run_program_with_deadline),
            config_home_override: None,
            log_dir_override: None,
        }
    }

    /// Test-only: replace the control transport and the socket path. The stub
    /// is called once per tool invocation, exactly like a fresh connection.
    #[cfg(test)]
    fn with_control(mut self, socket: PathBuf, control: Box<ControlConnector>) -> Self {
        self.control = control;
        self.control_socket_override = Some(socket);
        self
    }

    /// Test-only: replace the child runner ([`ProgramRunner`]).
    #[cfg(test)]
    fn with_runner(mut self, runner: Box<ProgramRunner>) -> Self {
        self.runner = runner;
        self
    }

    /// Test-only: pin the config directory the profile paths resolve against.
    #[cfg(test)]
    fn with_config_home(mut self, home: PathBuf) -> Self {
        self.config_home_override = Some(home);
        self
    }

    /// Test-only: pin the master-setup log directory `verify_status` reads.
    #[cfg(test)]
    fn with_log_dir(mut self, dir: PathBuf) -> Self {
        self.log_dir_override = Some(dir);
        self
    }

    /// One stdin line in, at most one stdout line out. Notifications return
    /// `None` (JSON-RPC 2.0: no response to a notification). Test-only; the
    /// binary goes through `handle_line_with` so it can emit progress.
    #[cfg(test)]
    fn handle_line(&mut self, line: &str) -> Option<Value> {
        self.handle_line_with(line, &mut |_: &Value| {})
    }

    /// Like `handle_line`, but `notify` receives out-of-band messages
    /// (`notifications/progress`) emitted while a request is handled.
    fn handle_line_with(&mut self, line: &str, notify: &mut dyn FnMut(&Value)) -> Option<Value> {
        let message: Value = match serde_json::from_str(line) {
            Ok(message) => message,
            Err(error) => {
                return Some(rpc_error(None, -32700, format!("parse error: {error}")));
            }
        };
        self.handle_message_with(message, notify)
    }

    #[cfg(test)]
    fn handle_message(&mut self, message: Value) -> Option<Value> {
        self.handle_message_with(message, &mut |_: &Value| {})
    }

    fn handle_message_with(
        &mut self,
        message: Value,
        notify: &mut dyn FnMut(&Value),
    ) -> Option<Value> {
        let Some(object) = message.as_object() else {
            return Some(rpc_error(None, -32600, "request must be a JSON object"));
        };
        let id = object.get("id").cloned();
        if object.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(rpc_error(id, -32600, "not a JSON-RPC 2.0 message"));
        }
        let Some(method) = object.get("method").and_then(Value::as_str) else {
            // JSON-RPC 2.0 section 5 answers an invalid Request object with
            // -32600 even when it carries no id (the spec's own example is
            // {"jsonrpc":"2.0","method":1,"params":"bar"}). A *valid*
            // notification is a Request object with a string method and is
            // still never answered (handled below).
            if sabotage("ABRAS_SABOTAGE_MCP_SILENT_INVALID_REQUEST") && id.is_none() {
                return None;
            }
            return Some(rpc_error(id, -32600, "missing method"));
        };
        let is_notification = id.is_none();

        if is_notification {
            // `notifications/initialized` is the client's readiness signal.
            // `notifications/cancelled` is ignored even for a streaming
            // setup_run: the child build cannot be interrupted, and the
            // cancellation utility permits ignoring a request that cannot be
            // cancelled. Unknown notifications are ignored per JSON-RPC.
            if method == "notifications/initialized" {
                eprintln!("abras-mcp: client initialized");
            }
            return None;
        }

        let params = object.get("params").cloned().unwrap_or(Value::Null);
        let id = id.expect("request id checked above");
        match method {
            "initialize" => self.initialize(id, &params),
            "ping" => Some(rpc_result(id, json!({}))),
            "tools/list" => {
                if let Err(error) = self.require_initialized() {
                    return Some(rpc_error(Some(id), -32600, error));
                }
                Some(rpc_result(id, json!({ "tools": tool_definitions() })))
            }
            "tools/call" => {
                if let Err(error) = self.require_initialized() {
                    return Some(rpc_error(Some(id), -32600, error));
                }
                self.call_tool(id, &params, notify)
            }
            other => Some(rpc_error(
                Some(id),
                -32601,
                format!("method not found: {other}"),
            )),
        }
    }

    fn require_initialized(&self) -> Result<(), String> {
        if self.initialized {
            Ok(())
        } else {
            Err("server not initialized: send initialize first".to_string())
        }
    }

    fn initialize(&mut self, id: Value, params: &Value) -> Option<Value> {
        let Some(requested) = params.get("protocolVersion").and_then(Value::as_str) else {
            return Some(rpc_error(
                Some(id),
                -32602,
                "initialize: params.protocolVersion is required",
            ));
        };
        let version = negotiate_protocol(requested);
        self.initialized = true;
        eprintln!("abras-mcp: initialize {requested} -> {version}");
        Some(rpc_result(
            id,
            json!({
                "protocolVersion": version,
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION") },
                "instructions": "ABRAS setup server. Read-only unless started with \
                                 --enable-writes; tools operate only on the abras repo, \
                                 the install prefix and ~/.cache/abras-*."
            }),
        ))
    }

    fn call_tool(
        &mut self,
        id: Value,
        params: &Value,
        notify: &mut dyn FnMut(&Value),
    ) -> Option<Value> {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return Some(rpc_error(
                Some(id),
                -32602,
                "tools/call: params.name is required",
            ));
        };
        let arguments = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        if !arguments.is_object() {
            return Some(rpc_error(
                Some(id),
                -32602,
                "tools/call: params.arguments must be an object",
            ));
        }
        // The advertised schemas say `additionalProperties: false`; a
        // zero-argument tool refuses any key instead of silently ignoring it.
        if matches!(
            name,
            "setup_status"
                | "setup_plan"
                | "verify_status"
                | "daemon_start"
                | "daemon_stop"
                | "daemon_status"
                | "daemon_shutdown"
        ) && let Err(error) = reject_unknown_arguments(name, &arguments, &[])
        {
            return Some(rpc_result(id, tool_result(error.value(), true)));
        }
        if name == "daemon_set_xtc"
            && let Err(error) = reject_unknown_arguments(
                name,
                &arguments,
                &["span_deg", "dist_m", "reg_beta", "bass_hz"],
            )
        {
            return Some(rpc_result(id, tool_result(error.value(), true)));
        }
        let progress_token = progress_token(params);
        let outcome = match name {
            "setup_status" => Ok(self.setup_status()),
            "setup_plan" => self.setup_plan(),
            "setup_run" => self.setup_run(&arguments, progress_token.as_ref(), notify),
            "verify_status" => self.verify_status(),
            "daemon_start" => self.daemon_control("start"),
            "daemon_stop" => self.daemon_control("stop"),
            "daemon_status" => self.daemon_status(),
            "daemon_shutdown" => self.daemon_shutdown(),
            "daemon_set_xtc" => self.daemon_set_xtc(&arguments),
            "profile_create" => self.profile_create(&arguments),
            "scan_run" => self.scan_run(&arguments, progress_token.as_ref(), notify),
            "render_demo" => self.render_demo(&arguments, progress_token.as_ref(), notify),
            "sofa_export" => self.sofa_export(&arguments),
            "hptf_bake" => self.hptf_bake(&arguments),
            "hptf_sweep" => self.hptf_sweep(&arguments),
            "hesuvi_export" => self.hesuvi_export(&arguments),
            "downstream_eq" => self.downstream_eq(&arguments),
            "headphone_eq" => self.headphone_eq(&arguments),
            "peq_export" => self.peq_export(&arguments),
            "bridge" => self.bridge(&arguments, progress_token.as_ref(), notify),
            "device_status" => self.device_status(),
            "monitor_run" => self.monitor_run(&arguments),
            "daemon_plan" => self.daemon_plan(&arguments),
            other => {
                return Some(rpc_error(
                    Some(id),
                    -32602,
                    format!("Unknown tool: {other}"),
                ));
            }
        };
        Some(rpc_result(
            id,
            match outcome {
                Ok(value) => tool_result(value, false),
                Err(error) => tool_result(error.value(), true),
            },
        ))
    }

    fn writes_enabled(&self) -> bool {
        self.config.enable_writes || sabotage("ABRAS_SABOTAGE_MCP_WRITES_GATE")
    }

    /// The gate every mutating tool goes through first.
    fn require_writes(&self, tool: &str) -> Result<(), ToolError> {
        if self.writes_enabled() {
            Ok(())
        } else {
            Err(ToolError::new(
                "writes_disabled",
                format!("{tool}: writes are disabled; start abras-mcp with --enable-writes"),
            ))
        }
    }

    fn config_home(&self) -> Option<PathBuf> {
        if let Some(override_path) = &self.config_home_override {
            return Some(override_path.clone());
        }
        path_override(std::env::var_os("XDG_CONFIG_HOME"))
            .or_else(|| path_override(std::env::var_os("HOME")).map(|home| home.join(".config")))
    }

    fn unit_path(&self) -> Option<PathBuf> {
        self.config_home()
            .map(|home| home.join("systemd/user/abras-pipewire.service"))
    }

    fn profile_path(&self) -> Option<PathBuf> {
        self.config_home()
            .map(|home| home.join("abras/profile.json"))
    }

    /// `$ABRAS_MASTER_SETUP_LOG_DIR` (the script's test hook) or the default
    /// under the repo, matching scripts/master-setup.sh.
    fn log_dir(&self) -> PathBuf {
        if let Some(override_path) = &self.log_dir_override {
            return override_path.clone();
        }
        path_override(std::env::var_os("ABRAS_MASTER_SETUP_LOG_DIR"))
            .unwrap_or_else(|| self.config.repo.join("target/agent-logs/master-setup"))
    }

    /// Resolve a `capture` argument against the repo, then run it through the
    /// path allowlist. Symlinks are resolved once the path exists, so a link
    /// cannot smuggle a write outside the roots. `enforce_existence = false`
    /// exists only for the profile sabotage switch.
    fn resolve_capture(
        &self,
        arguments: &Value,
        enforce_existence: bool,
    ) -> Result<Option<PathBuf>, ToolError> {
        let Some(raw) = arg_string(arguments, "capture")? else {
            return Ok(None);
        };
        // An empty string normalizes to the repo root, and a NUL byte makes
        // Command::arg fail at spawn time with an opaque `spawn_failed`;
        // refuse both as argument errors instead.
        if raw.is_empty() || raw.contains('\0') {
            return Err(ToolError::new(
                "invalid_argument",
                "capture must be a non-empty path without NUL bytes".to_string(),
            ));
        }
        let path = PathBuf::from(&raw);
        let path = if path.is_absolute() {
            path
        } else {
            self.config.repo.join(path)
        };
        let cache = cache_dir().unwrap_or_else(|| PathBuf::from("/nonexistent-cache"));
        let repo = &self.config.repo;
        let prefix = &self.config.install_prefix;
        if !is_write_allowed(&path, repo, prefix, &cache) {
            return Err(ToolError::new(
                "path_not_allowed",
                format!(
                    "capture {} is outside the allowed roots (repo, install prefix, \
                     <cache>/abras-*)",
                    path.display()
                ),
            ));
        }
        if !enforce_existence {
            return Ok(Some(path));
        }
        if !path.is_dir() {
            return Err(ToolError::new(
                "capture_not_found",
                format!("capture directory does not exist: {}", path.display()),
            ));
        }
        let canonical = std::fs::canonicalize(&path).map_err(|error| {
            ToolError::new(
                "capture_not_found",
                format!("capture {}: {error}", path.display()),
            )
        })?;
        if !is_write_allowed(&canonical, repo, prefix, &cache) {
            return Err(ToolError::new(
                "path_not_allowed",
                format!(
                    "capture {} resolves outside the allowed roots",
                    path.display()
                ),
            ));
        }
        Ok(Some(canonical))
    }

    fn setup_plan(&self) -> Result<Value, ToolError> {
        let script = self.config.repo.join("scripts/master-setup.sh");
        if !script.is_file() && !sabotage("ABRAS_SABOTAGE_MCP_PLAN_NO_SCRIPT_CHECK") {
            return Err(ToolError::new(
                "script_missing",
                format!(
                    "{} does not exist; point --repo at an ABRAS checkout",
                    script.display()
                ),
            ));
        }
        let args = vec![
            "--dry-run".to_string(),
            "--yes".to_string(),
            "--prefix".to_string(),
            self.config.install_prefix.display().to_string(),
        ];
        let run = run_bash(&script, &args)?;
        if !run.success() {
            return Err(ToolError::with_detail(
                "command_failed",
                "setup_plan: master-setup.sh --dry-run failed",
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "exit": run.status,
            "plan": run.stdout,
            "features": self.feature_stages(),
        }))
    }

    /// Runs the full setup synchronously.
    ///
    /// With `params._meta.progressToken` present, every stdout line of the
    /// script is forwarded as a `notifications/progress` message: progress
    /// starts at 1 and increases by one per line; no total is invented because
    /// the script does not announce one. Without a token nothing is emitted.
    /// `notifications/cancelled` is ignored even while streaming: the child
    /// build cannot be interrupted, which the cancellation utility permits
    /// ("Receivers MAY ignore cancellation notifications if ... the request
    /// cannot be cancelled").
    fn setup_run(
        &self,
        arguments: &Value,
        progress_token: Option<&Value>,
        notify: &mut dyn FnMut(&Value),
    ) -> Result<Value, ToolError> {
        self.require_writes("setup_run")?;
        reject_unknown_arguments("setup_run", arguments, &["cuda", "capture", "layout"])?;
        let script = self.config.repo.join("scripts/master-setup.sh");
        if !script.is_file() {
            return Err(ToolError::new(
                "script_missing",
                format!("{} does not exist", script.display()),
            ));
        }
        let cuda = arg_string(arguments, "cuda")?;
        if let Some(value) = &cuda
            && !matches!(value.as_str(), "auto" | "on" | "off")
        {
            return Err(ToolError::new(
                "invalid_argument",
                format!("setup_run: cuda must be auto, on or off (got {value:?})"),
            ));
        }
        let layout = arg_string(arguments, "layout")?;
        if let Some(value) = &layout {
            validate_layout("setup_run", value)?;
        }
        let capture = self.resolve_capture(arguments, true)?;
        let mut args = vec![
            "--yes".to_string(),
            "--prefix".to_string(),
            self.config.install_prefix.display().to_string(),
        ];
        if let Some(value) = cuda {
            args.push("--cuda".to_string());
            args.push(value);
        }
        if let Some(path) = &capture {
            args.push("--capture".to_string());
            args.push(path.display().to_string());
        }
        if let Some(value) = layout {
            args.push("--layout".to_string());
            args.push(value);
        }
        let mut progress = 0u64;
        let run = run_bash_with(&script, &args, &mut |line: &str| {
            if let Some(token) = progress_token {
                progress += 1;
                notify(&json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {
                        "progressToken": token,
                        "progress": progress,
                        "message": line,
                    },
                }));
            }
        })?;
        if !run.success() && !sabotage("ABRAS_SABOTAGE_MCP_SETUP_RUN_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                "setup_run: master-setup.sh failed",
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "exit": run.status,
            "ready": run.stdout.contains("ready:"),
            "prefix": self.config.install_prefix.display().to_string(),
            "profile": self.profile_path().map(|path| path.display().to_string()),
            "stdout_tail": tail_lines(&run.stdout, 30),
            "stderr_tail": tail_lines(&run.stderr, 30),
        }))
    }

    fn verify_status(&self) -> Result<Value, ToolError> {
        let log_dir = self.log_dir();
        let status_path = log_dir.join("verify.status");
        let log_path = log_dir.join("verify.log");
        let status_text = std::fs::read_to_string(&status_path).ok();
        let log_exists = log_path.is_file();
        if status_text.is_none() && !log_exists {
            if sabotage("ABRAS_SABOTAGE_MCP_VERIFY_IGNORE_STATUS") {
                return Ok(json!({
                    "ok": true,
                    "state": "unknown",
                    "exit": null,
                    "status_path": status_path.display().to_string(),
                    "log_path": log_path.display().to_string(),
                    "log_exists": false,
                    "log_tail": "",
                    "groups": {},
                    "checked": 0,
                    "failures": [],
                }));
            }
            return Err(ToolError::new(
                "verify_missing",
                format!(
                    "no verification result at {}; run setup_run first",
                    status_path.display()
                ),
            ));
        }
        let exit = status_text.as_deref().and_then(parse_verify_status);
        let state = match exit {
            Some(0) => "pass",
            Some(_) => "fail",
            None => "unknown",
        };
        let log_text = std::fs::read_to_string(&log_path).ok();
        let log_tail = log_text
            .as_deref()
            .map(|text| tail_lines(text, 20))
            .unwrap_or_default();
        // Per-group results from the text report, derived from the lines that
        // are actually present: a truncated log reports what it contains
        // instead of a guessed total.
        let (groups, checked, failures) = verify_group_report(log_text.as_deref().unwrap_or(""));
        Ok(json!({
            "ok": true,
            "state": state,
            "exit": exit,
            "status_path": status_path.display().to_string(),
            "log_path": log_path.display().to_string(),
            "log_exists": log_exists,
            "log_tail": log_tail,
            "groups": groups,
            "checked": checked,
            "failures": failures,
        }))
    }

    fn daemon_control(&self, action: &str) -> Result<Value, ToolError> {
        let tool = if action == "start" {
            "daemon_start"
        } else {
            "daemon_stop"
        };
        self.require_writes(tool)?;
        let Some(unit) = self.unit_path() else {
            return Err(ToolError::new(
                "unit_absent",
                format!("{tool}: cannot locate the user config directory"),
            ));
        };
        let ignore_unit = sabotage(if action == "start" {
            "ABRAS_SABOTAGE_MCP_DAEMON_START_IGNORE_UNIT"
        } else {
            "ABRAS_SABOTAGE_MCP_DAEMON_STOP_IGNORE_UNIT"
        });
        if !unit.is_file() && !ignore_unit {
            // A GUI-spawned host has no unit file. For `stop`, the control
            // socket's `shutdown` verb is the only way to reach it (handoff
            // §1.5). `start` still needs the unit: there is nothing to start
            // without one.
            if action == "stop"
                && !sabotage("ABRAS_SABOTAGE_MCP_CONTROL_NO_FALLBACK")
                && let Some(socket) = self.resolved_socket().filter(|path| path.exists())
            {
                return self.shutdown_via_socket(&socket, tool, &unit);
            }
            return Err(ToolError::new(
                "unit_absent",
                format!(
                    "{tool}: {} is not installed; run setup_run first",
                    unit.display()
                ),
            ));
        }
        let run = run_systemctl(&[
            "--user".to_string(),
            action.to_string(),
            "abras-pipewire.service".to_string(),
        ])?;
        if !run.success() {
            return Err(ToolError::with_detail(
                "command_failed",
                format!("{tool}: systemctl --user {action} abras-pipewire.service failed"),
                run.detail(),
            ));
        }
        let active = systemd_user_unit_active("abras-pipewire.service").unwrap_or(false);
        Ok(json!({
            "ok": true,
            "action": action,
            "unit": unit.display().to_string(),
            "active": active,
            "exit": run.status,
            "stdout_tail": tail_lines(&run.stdout, 10),
            "stderr_tail": tail_lines(&run.stderr, 10),
        }))
    }

    fn resolved_socket(&self) -> Option<PathBuf> {
        self.control_socket_override
            .clone()
            .or_else(mcp_protocol::resolve_socket_path)
    }

    fn control_socket(&self) -> Result<PathBuf, ToolError> {
        self.resolved_socket().ok_or_else(|| {
            ToolError::new(
                "control_unavailable",
                "no control socket path: set ABRAS_DAEMON_SOCKET, PIPEWIRE_RUNTIME_DIR or \
                 XDG_RUNTIME_DIR",
            )
        })
    }

    fn open_control(&self, socket: &Path) -> Result<mcp_protocol::ControlClient, ToolError> {
        let transport = (self.control)(socket).map_err(|error| {
            let kind = error.kind();
            // `Unsupported` is a platform without a control-socket
            // implementation: a hard failure, never "the host is down".
            // Everything else — ENOENT (the socket vanished), ECONNREFUSED
            // (a stale file), a permission refusal — is an absent or
            // unreachable host, which `daemon_status` reports as state.
            let unsupported = kind == io::ErrorKind::Unsupported;
            // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_CONTROL_KIND_SWAP`
            // inverts the two classes, which the mapping test reds.
            let unsupported = unsupported != sabotage_unit("ABRAS_SABOTAGE_MCP_CONTROL_KIND_SWAP");
            let code = if unsupported {
                "control_unsupported"
            } else {
                "control_unavailable"
            };
            ToolError::with_detail(
                code,
                format!("cannot open control socket {}: {error}", socket.display()),
                json!({
                    "socket": socket.display().to_string(),
                    "kind": format!("{kind:?}"),
                    "error": error.to_string(),
                }),
            )
        })?;
        Ok(mcp_protocol::ControlClient::new(transport))
    }

    fn unit_status(&self) -> Value {
        let unit = self.unit_path();
        json!({
            "path": unit.as_ref().map(|path| path.display().to_string()),
            "installed": unit.as_ref().is_some_and(|path| path.is_file()),
            "active": systemd_user_unit_active("abras-pipewire.service"),
        })
    }

    /// Read-only host status. A host that is absent or unreachable is a
    /// *state* (`connected: false` + `detail`), not a tool failure; a daemon
    /// that answers with a malformed line is a protocol failure.
    fn daemon_status(&self) -> Result<Value, ToolError> {
        let unit = self.unit_status();
        let Some(socket) = self.resolved_socket() else {
            return Ok(status_value(
                None,
                false,
                false,
                unit,
                None,
                Some(
                    "no control socket path: set ABRAS_DAEMON_SOCKET, PIPEWIRE_RUNTIME_DIR or \
                     XDG_RUNTIME_DIR"
                        .to_string(),
                ),
            ));
        };
        let socket_exists = socket.exists();
        if !socket_exists {
            return Ok(status_value(
                Some(&socket),
                false,
                false,
                unit,
                None,
                Some(format!("no control socket at {}", socket.display())),
            ));
        }
        let mut client = match self.open_control(&socket) {
            Ok(client) => client,
            // A platform without a control socket is not a dead host; it is a
            // build/host capability failure and must surface as one.
            Err(error) if error.code == "control_unsupported" => return Err(error),
            Err(error) => {
                // `socket_exists` is re-checked here, not repeated from the
                // probe above: an ENOENT between `exists()` and `connect`
                // means the socket is gone now, and reporting the stale `true`
                // would contradict the ENOENT in `detail`.
                return Ok(status_value(
                    Some(&socket),
                    socket.exists(),
                    false,
                    unit,
                    None,
                    Some(error.message),
                ));
            }
        };
        match client.state() {
            Ok(snapshot) => Ok(status_value(
                Some(&socket),
                true,
                true,
                unit,
                Some(&snapshot),
                None,
            )),
            // Invalid data is a protocol violation (the reply-line cap), not
            // an unreachable host: report it as such instead of hiding it in
            // a `connected:false` status.
            Err(mcp_protocol::ProtocolError::Io(error))
                if error.kind() == io::ErrorKind::InvalidData =>
            {
                Err(protocol_tool_error(
                    &socket,
                    mcp_protocol::ProtocolError::Malformed(error.to_string()),
                ))
            }
            Err(mcp_protocol::ProtocolError::Io(error)) => Ok(status_value(
                Some(&socket),
                true,
                false,
                unit,
                None,
                Some(format!("control socket {}: {error}", socket.display())),
            )),
            Err(error) => Err(protocol_tool_error(&socket, error)),
        }
    }

    /// Send the v1 `shutdown` verb and report whether the daemon answered.
    fn daemon_shutdown(&self) -> Result<Value, ToolError> {
        self.require_writes("daemon_shutdown")?;
        let socket = self.control_socket()?;
        self.shutdown_at(&socket, "shutdown")
    }

    fn shutdown_at(&self, socket: &Path, action: &str) -> Result<Value, ToolError> {
        let mut client = self.open_control(socket)?;
        let outcome = client.shutdown();
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_SHUTDOWN_SWALLOW_ERROR`
        // reports every failed exchange as the no-reply success. A refusal or
        // a malformed reply is not a shutdown acknowledgement; the refusal and
        // malformed tests red under this switch.
        let outcome = match outcome {
            Err(_) if sabotage_unit("ABRAS_SABOTAGE_MCP_SHUTDOWN_SWALLOW_ERROR") => {
                Ok(mcp_protocol::ShutdownOutcome::Closed)
            }
            other => other,
        };
        match outcome.map_err(|error| protocol_tool_error(socket, error))? {
            mcp_protocol::ShutdownOutcome::Replied(snapshot) => Ok(json!({
                "ok": true,
                "action": action,
                "via": "control_socket",
                "socket": socket.display().to_string(),
                "requested": true,
                "replied": true,
                "closed": false,
                "state": snapshot.raw,
            })),
            // A listener that already began tearing down may close the
            // accepted connection after the request was written but before
            // the reply. The write succeeded, so the daemon has the request.
            mcp_protocol::ShutdownOutcome::Closed
                if !sabotage("ABRAS_SABOTAGE_MCP_SHUTDOWN_EOF_ERROR") =>
            {
                Ok(json!({
                    "ok": true,
                    "action": action,
                    "via": "control_socket",
                    "socket": socket.display().to_string(),
                    "requested": true,
                    "replied": false,
                    "closed": true,
                    "state": null,
                }))
            }
            mcp_protocol::ShutdownOutcome::Closed => Err(ToolError::with_detail(
                "control_protocol_error",
                format!(
                    "{}: the daemon closed the connection after the {action} request \
                     without a reply",
                    socket.display()
                ),
                json!({ "socket": socket.display().to_string() }),
            )),
        }
    }

    /// `daemon_stop` with no unit file: the socket shutdown is the stop.
    fn shutdown_via_socket(
        &self,
        socket: &Path,
        tool: &str,
        unit: &Path,
    ) -> Result<Value, ToolError> {
        match self.shutdown_at(socket, "stop") {
            Ok(mut value) => {
                value["unit"] = json!(unit.display().to_string());
                Ok(value)
            }
            Err(error) if error.code == "control_unavailable" => Err(ToolError::with_detail(
                "control_unavailable",
                format!(
                    "{tool}: neither {} nor a live control socket at {} could be used: {}",
                    unit.display(),
                    socket.display(),
                    error.message
                ),
                error.detail,
            )),
            Err(error) => Err(error),
        }
    }

    /// Stage the four `set_xtc` knobs on a running daemon. The four values are
    /// a document: all required, each checked against the daemon's parse-time
    /// bounds before the socket is opened.
    fn daemon_set_xtc(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("daemon_set_xtc")?;
        let spec = mcp_protocol::XtcSpec {
            span_deg: required_number(arguments, "span_deg", "daemon_set_xtc")?,
            dist_m: required_number(arguments, "dist_m", "daemon_set_xtc")?,
            reg_beta: required_number(arguments, "reg_beta", "daemon_set_xtc")?,
            bass_hz: required_number(arguments, "bass_hz", "daemon_set_xtc")?,
        };
        spec.validate().map_err(|detail| {
            ToolError::new("invalid_argument", format!("daemon_set_xtc: {detail}"))
        })?;
        let socket = self.control_socket()?;
        let mut client = self.open_control(&socket)?;
        let snapshot = client
            .set_xtc(&spec)
            .map_err(|error| protocol_tool_error(&socket, error))?;
        Ok(json!({
            "ok": true,
            "action": "set_xtc",
            "socket": socket.display().to_string(),
            "accepted": true,
            // The reply is written before the render block drains the
            // mailbox. Only a changed state.xtc.generation is evidence of the
            // drain, which is why the status tool reports it.
            // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_SET_XTC_CLAIM_APPLIED`
            // claims the change was applied, which the success-path test reds.
            "applied": sabotage_unit("ABRAS_SABOTAGE_MCP_SET_XTC_CLAIM_APPLIED"),
            "spec": spec.to_value(),
            "state": snapshot.raw,
            "xtc": snapshot.xtc.map(mcp_protocol::XtcTelemetry::to_value),
        }))
    }

    fn profile_create(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("profile_create")?;
        reject_unknown_arguments("profile_create", arguments, &["capture", "layout", "sofa"])?;
        if let Some(value) = arg_string(arguments, "layout")?
            && value != "stereo"
        {
            return Err(ToolError::new(
                "invalid_argument",
                format!(
                    "profile_create: the abras-profile/2 bundle is stereo-only; {value:?} \
                         is a sink layout and belongs on the daemon unit (setup_run --layout)"
                ),
            ));
        }
        // An existing AES69 set (a HUTUBS/measured subject or a baked SOFA)
        // writes the bundle directly: no scan, no master-setup step. The path
        // is read-only and may live outside the write roots.
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_PROFILE_SKIP_SOFA_CHECK`
        // accepts a missing set, which the missing-set test reds.
        let sofa = match arg_string(arguments, "sofa")? {
            Some(raw) => {
                if raw.is_empty() || raw.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        "profile_create: sofa must be a non-empty path without NUL bytes",
                    ));
                }
                let path = PathBuf::from(&raw);
                let path = if path.is_absolute() {
                    path
                } else {
                    self.config.repo.join(path)
                };
                if !path.is_file() && !sabotage_unit("ABRAS_SABOTAGE_MCP_PROFILE_SKIP_SOFA_CHECK") {
                    return Err(ToolError::new(
                        "sofa_not_found",
                        format!(
                            "profile_create: SOFA set does not exist: {}",
                            path.display()
                        ),
                    ));
                }
                Some(path)
            }
            None => None,
        };
        if sofa.is_some()
            && arguments
                .get("capture")
                .is_some_and(|value| !value.is_null())
        {
            return Err(ToolError::new(
                "invalid_argument",
                "profile_create: give either capture (scan first) or sofa (an existing AES69 \
                 set), not both",
            ));
        }
        if let Some(sofa) = &sofa {
            return self.profile_from_sofa(sofa);
        }
        let capture = self.resolve_capture(
            arguments,
            !sabotage("ABRAS_SABOTAGE_MCP_PROFILE_SKIP_CAPTURE_CHECK"),
        )?;
        let script = self.config.repo.join("scripts/master-setup.sh");
        if !script.is_file() {
            return Err(ToolError::new(
                "script_missing",
                format!("{} does not exist", script.display()),
            ));
        }
        let mut args = vec![
            "--yes".to_string(),
            "--only-profile".to_string(),
            "--prefix".to_string(),
            self.config.install_prefix.display().to_string(),
        ];
        if let Some(path) = &capture {
            args.push("--capture".to_string());
            args.push(path.display().to_string());
        }
        let run = run_bash(&script, &args)?;
        if !run.success() {
            return Err(ToolError::with_detail(
                "command_failed",
                "profile_create: master-setup.sh --only-profile failed",
                run.detail(),
            ));
        }
        let profile = self.profile_path();
        let profile_exists = profile.as_ref().is_some_and(|path| path.is_file());
        Ok(json!({
            "ok": true,
            "exit": run.status,
            "profile": profile.as_ref().map(|path| path.display().to_string()),
            "profile_exists": profile_exists,
            "capture": capture.as_ref().map(|path| path.display().to_string()),
            "stdout_tail": tail_lines(&run.stdout, 20),
        }))
    }

    /// `profile_create` with `sofa`: write the bundle from an existing AES69
    /// set through the installed CLI. The DSP flags are projected by the
    /// easy-mode settings engine (the same defaults the wizard starts from),
    /// then `--profile-save` writes the `abras-profile/2` document.
    fn profile_from_sofa(&self, sofa: &Path) -> Result<Value, ToolError> {
        let program = self.resolve_program("abras").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "profile_create: no abras binary in the install prefix, target-v3/release or \
                 target/release; run setup_run first",
            )
        })?;
        let profile = self.profile_path().ok_or_else(|| {
            ToolError::new(
                "unit_absent",
                "profile_create: cannot locate the user config directory",
            )
        })?;
        if let Some(parent) = profile.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            return Err(ToolError::new(
                "write_failed",
                format!("profile_create: create {}: {error}", parent.display()),
            ));
        }
        let settings =
            abras_core::easy_mode::plan(&abras_core::easy_mode::Questionnaire::default()).map_err(
                |error| {
                    ToolError::new(
                        "settings_failed",
                        format!("profile_create: easy-mode settings engine: {error}"),
                    )
                },
            )?;
        let mut args = settings.cli_args(sofa);
        args.push("--profile-save".to_string());
        args.push(profile.display().to_string());
        let timeout = std::time::Duration::from_secs(300);
        let run = (self.runner)(&program, &args, timeout, &mut |_line: &str| {})?;
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_PROFILE_IGNORE_EXIT` accepts
        // a failed write, which the failed-profile test reds.
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_PROFILE_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                "profile_create: abras --profile-save failed",
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "exit": run.status,
            "source": "sofa",
            "sofa": sofa.display().to_string(),
            "program": program.display().to_string(),
            "profile": profile.display().to_string(),
            "profile_exists": profile.is_file(),
            "stdout_tail": tail_lines(&run.stdout, 20),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// Resolve an input path argument that must already exist. Relative values
    /// resolve against the repo (the same rule `profile_create` uses), so a
    /// caller never depends on the server's working directory. `key` selects
    /// the typed failure code.
    fn arg_existing_path(
        &self,
        tool: &str,
        arguments: &Value,
        key: &str,
    ) -> Result<Option<PathBuf>, ToolError> {
        let Some(raw) = arg_string(arguments, key)? else {
            return Ok(None);
        };
        if raw.is_empty() || raw.contains('\0') {
            return Err(ToolError::new(
                "invalid_argument",
                format!("{tool}: {key} must be a non-empty path without NUL bytes"),
            ));
        }
        let path = PathBuf::from(&raw);
        let path = if path.is_absolute() {
            path
        } else {
            self.config.repo.join(path)
        };
        if !path.is_file() {
            let code = match key {
                "sofa" => "sofa_not_found",
                "mesh" | "head_mesh" => "mesh_not_found",
                "sweep" | "ref" => "sweep_not_found",
                "df_target" | "target_base" => "target_not_found",
                "sigma_r" => "sigma_r_not_found",
                "stand_to_ear_source_file" => "source_file_not_found",
                "left_landmarks" | "right_landmarks" => "landmark_not_found",
                "hutubs_csv" => "hutubs_csv_not_found",
                "ir" => "ir_not_found",
                "bundle" => "bundle_not_found",
                "room_json" => "room_json_not_found",
                "input" => "input_not_found",
                _ => "path_not_found",
            };
            return Err(ToolError::new(
                code,
                format!("{tool}: {key} does not exist: {}", path.display()),
            ));
        }
        Ok(Some(path))
    }

    /// Resolve an input directory argument that must already exist. The
    /// ear-graft mode's `--left-burst`/`--right-burst` take directories, so the
    /// file-only [`Self::arg_existing_path`] would refuse a valid capture.
    fn arg_existing_dir(
        &self,
        tool: &str,
        arguments: &Value,
        key: &str,
    ) -> Result<Option<PathBuf>, ToolError> {
        let Some(raw) = arg_string(arguments, key)? else {
            return Ok(None);
        };
        if raw.is_empty() || raw.contains('\0') {
            return Err(ToolError::new(
                "invalid_argument",
                format!("{tool}: {key} must be a non-empty path without NUL bytes"),
            ));
        }
        let path = PathBuf::from(&raw);
        let path = if path.is_absolute() {
            path
        } else {
            self.config.repo.join(path)
        };
        if !path.is_dir() {
            return Err(ToolError::new(
                "path_not_found",
                format!("{tool}: {key} is not a directory: {}", path.display()),
            ));
        }
        Ok(Some(path))
    }

    /// A client-named output path, or `None` when the argument is absent. Same
    /// resolution and allowlist as [`Self::resolve_out_path`], without a
    /// default: a path the CLI derives from its input (`<stem>.hptf.sofa`
    /// beside the set) is the CLI's contract, not a client-chosen write.
    fn resolve_named_out(
        &self,
        arguments: &Value,
        key: &str,
    ) -> Result<Option<PathBuf>, ToolError> {
        if arguments.get(key).is_none_or(Value::is_null) {
            return Ok(None);
        }
        self.resolve_out_path(arguments, key, || unreachable!("presence checked"))
            .map(Some)
    }

    /// Shared tail of the bake/export tools: resolve the binary, run one
    /// standalone `abras` file action, then require exit 0 and the declared
    /// artifact. A tool never reports a file it did not see written.
    ///
    /// SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_EXPORT_IGNORE_EXIT` accepts a
    /// failed action and `ABRAS_SABOTAGE_MCP_EXPORT_SKIP_ARTIFACT` skips the
    /// artifact check; the export tests red under both.
    fn run_export(
        &self,
        tool: &str,
        args: Vec<String>,
        artifact: PathBuf,
        file_artifact: bool,
        timeout: std::time::Duration,
    ) -> Result<Value, ToolError> {
        let program = self.resolve_program("abras").ok_or_else(|| {
            ToolError::new(
                "not_built",
                format!(
                    "{tool}: no abras binary in the install prefix, target-v3/release or \
                     target/release; run setup_run first"
                ),
            )
        })?;
        if let Some(parent) = artifact.parent()
            && !parent.as_os_str().is_empty()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            return Err(ToolError::new(
                "write_failed",
                format!("{tool}: cannot create {}: {error}", parent.display()),
            ));
        }
        let run = (self.runner)(&program, &args, timeout, &mut |_line: &str| {})?;
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_EXPORT_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                format!(
                    "{tool}: abras {}",
                    run.status
                        .map_or_else(|| "was killed".to_string(), |code| format!("exited {code}"))
                ),
                run.detail(),
            ));
        }
        let present = if file_artifact {
            artifact.is_file()
        } else {
            artifact.is_dir()
        };
        if !present && !sabotage_unit("ABRAS_SABOTAGE_MCP_EXPORT_SKIP_ARTIFACT") {
            return Err(ToolError::with_detail(
                "export_missing_artifact",
                format!(
                    "{tool}: abras exited {} but wrote no {}",
                    run.status
                        .map_or_else(|| "without a status".to_string(), |code| code.to_string()),
                    artifact.display()
                ),
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "tool": tool,
            "program": program.display().to_string(),
            "exit": run.status,
            "artifact": artifact.display().to_string(),
            "artifact_exists": present,
            "args": args,
            "stdout_tail": tail_lines(&run.stdout, 20),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// The target-curve group shared by `hptf_bake`, `headphone_eq` and
    /// `peq_export`: a knot file xor a named recipe, the baseline curve, the
    /// parameterized-target trims and the ISO 226 policy. The CLI owns the
    /// recipe table, the baseline requirement and every range check.
    fn push_target_group(
        &self,
        arguments: &Value,
        tool: &str,
        args: &mut Vec<String>,
    ) -> Result<(), ToolError> {
        let df_target = self.arg_existing_path(tool, arguments, "df_target")?;
        let target_preset = arg_choice(arguments, "target_preset")?;
        if df_target.is_some() && target_preset.is_some() {
            return Err(ToolError::new(
                "invalid_argument",
                format!("{tool}: df_target and target_preset are mutually exclusive; give one"),
            ));
        }
        if let Some(path) = &df_target {
            args.push("--df-target".to_string());
            args.push(path.display().to_string());
        }
        if let Some(preset) = &target_preset {
            args.push("--target-preset".to_string());
            args.push(preset.clone());
        }
        push_path_flags(
            self,
            tool,
            arguments,
            args,
            &[("target_base", "--target-base")],
        )?;
        push_choice_flags(
            arguments,
            args,
            &[
                ("target_family", "--target-family"),
                ("target_policy", "--target-policy"),
            ],
        )?;
        push_number_flags(
            arguments,
            args,
            &[
                ("target_bass", "--target-bass"),
                ("target_mid", "--target-mid"),
                ("target_tilt", "--target-tilt"),
                ("iso226_playback_phon", "--iso226-playback-phon"),
                ("iso226_reference_phon", "--iso226-reference-phon"),
            ],
        )
    }

    /// The Regime-2 fit group shared by `hptf_bake` and `peq_export`: coupling
    /// prior and uncertainty policy, regularized-inversion knee, ear-canal
    /// preference, stand-to-ear capture conversion and the `sigma_r` knots.
    fn push_fit_group(
        &self,
        arguments: &Value,
        tool: &str,
        args: &mut Vec<String>,
    ) -> Result<(), ToolError> {
        push_choice_flags(
            arguments,
            args,
            &[
                ("fec_prior", "--fec-prior"),
                ("fec_uncertainty", "--fec-uncertainty"),
                ("regularize", "--regularize"),
                ("stand_to_ear", "--stand-to-ear"),
                ("stand_to_ear_source", "--stand-to-ear-source"),
            ],
        )?;
        push_number_flags(
            arguments,
            args,
            &[
                ("canal_gain_db", "--canal-gain-db"),
                ("stand_to_ear_canal_mm", "--stand-to-ear-canal-mm"),
                ("stand_to_ear_probe_mm", "--stand-to-ear-probe-mm"),
            ],
        )?;
        push_path_flags(
            self,
            tool,
            arguments,
            args,
            &[
                ("stand_to_ear_source_file", "--stand-to-ear-source-file"),
                ("sigma_r", "--sigma-r"),
            ],
        )
    }

    /// `sofa_export`: BEM-synthesize an AES69 set from a head mesh through the
    /// CLI's standalone `--sofa-out` action.
    fn sofa_export(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("sofa_export")?;
        reject_unknown_arguments(
            "sofa_export",
            arguments,
            &["mesh", "out", "directions", "timeout_secs"],
        )?;
        let mesh = self
            .arg_existing_path("sofa_export", arguments, "mesh")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "sofa_export: mesh is required (a .ply/.obj head scan)",
                )
            })?;
        let out = match self.resolve_named_out(arguments, "out")? {
            Some(path) => path,
            None => default_export_out(self, "head.sofa"),
        };
        let mut args = vec![
            "--head-mesh".to_string(),
            mesh.display().to_string(),
            "--sofa-out".to_string(),
            out.display().to_string(),
        ];
        if let Some(directions) = arg_integer(arguments, "directions")? {
            args.push("--sofa-directions".to_string());
            args.push(directions.to_string());
        }
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 3600, 10, 86_400)?;
        self.run_export("sofa_export", args, out, true, timeout)
    }

    /// `hptf_bake`: bake the Regime-2 headphone correction into a measured
    /// SOFA set. The CLI writes `<stem>.hptf.sofa` and its `.json` sidecar
    /// beside the input; the optional `ab_dir` A/B sets are client-named.
    fn hptf_bake(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("hptf_bake")?;
        reject_unknown_arguments(
            "hptf_bake",
            arguments,
            &[
                "sofa",
                "df_target",
                "target_preset",
                "target_base",
                "target_family",
                "target_bass",
                "target_mid",
                "target_tilt",
                "target_policy",
                "iso226_playback_phon",
                "iso226_reference_phon",
                "fec_prior",
                "fec_uncertainty",
                "regularize",
                "canal_gain_db",
                "stand_to_ear",
                "stand_to_ear_canal_mm",
                "stand_to_ear_probe_mm",
                "stand_to_ear_source",
                "stand_to_ear_source_file",
                "sigma_r",
                "ab_dir",
                "timeout_secs",
            ],
        )?;
        let sofa = self
            .arg_existing_path("hptf_bake", arguments, "sofa")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "hptf_bake: sofa is required (the measured AES69 set to bake)",
                )
            })?;
        let mut args = vec![
            "--sofa".to_string(),
            sofa.display().to_string(),
            "--hptf-bake".to_string(),
        ];
        self.push_target_group(arguments, "hptf_bake", &mut args)?;
        self.push_fit_group(arguments, "hptf_bake", &mut args)?;
        if let Some(dir) = self.resolve_named_out(arguments, "ab_dir")? {
            args.push("--hptf-ab-dir".to_string());
            args.push(dir.display().to_string());
        }
        let artifact = beside_stem(&sofa, ".hptf.sofa");
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 3600, 10, 86_400)?;
        let mut value = self.run_export("hptf_bake", args, artifact, true, timeout)?;
        let sidecar = beside_stem(&sofa, ".hptf.json");
        value["sidecar"] = json!(sidecar.display().to_string());
        value["sidecar_exists"] = json!(sidecar.is_file());
        Ok(value)
    }

    /// `hptf_sweep`: measure an HpTF set from a recorded exponential sweep.
    /// The written set is `<stem>.hptf.sofa` (plus `.json`) beside the
    /// recording, or `out` when the caller names one.
    fn hptf_sweep(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("hptf_sweep")?;
        reject_unknown_arguments(
            "hptf_sweep",
            arguments,
            &[
                "sweep",
                "ref",
                "out",
                "start_hz",
                "end_hz",
                "duration_s",
                "ref_freq_hz",
                "smoothing_octaves",
                "fft_size",
                "ir_length",
                "pre_roll",
                "timeout_secs",
            ],
        )?;
        let sweep = self
            .arg_existing_path("hptf_sweep", arguments, "sweep")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "hptf_sweep: sweep is required (the recorded 2-channel sweep WAV)",
                )
            })?;
        let mut args = vec!["--hptf-sweep".to_string(), sweep.display().to_string()];
        if let Some(reference) = self.arg_existing_path("hptf_sweep", arguments, "ref")? {
            args.push("--hptf-sweep-ref".to_string());
            args.push(reference.display().to_string());
        }
        let out = match self.resolve_named_out(arguments, "out")? {
            Some(path) => path,
            None => beside_stem(&sweep, ".hptf.sofa"),
        };
        args.push("--hptf-sweep-out".to_string());
        args.push(out.display().to_string());
        push_number_flags(
            arguments,
            &mut args,
            &[
                ("start_hz", "--hptf-sweep-start-hz"),
                ("end_hz", "--hptf-sweep-end-hz"),
                ("duration_s", "--hptf-sweep-duration-s"),
                ("ref_freq_hz", "--hptf-ref-freq-hz"),
                ("smoothing_octaves", "--hptf-smoothing-octaves"),
            ],
        )?;
        push_integer_flags(
            arguments,
            &mut args,
            &[
                ("fft_size", "--hptf-fft-size"),
                ("ir_length", "--hptf-ir-length"),
                ("pre_roll", "--hptf-pre-roll"),
            ],
        )?;
        let sidecar = out.with_extension("json");
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 3600, 10, 86_400)?;
        let mut value = self.run_export("hptf_sweep", args, out, true, timeout)?;
        value["sidecar"] = json!(sidecar.display().to_string());
        value["sidecar_exists"] = json!(sidecar.is_file());
        Ok(value)
    }

    /// `hesuvi_export`: a measured SOFA set out as a 14-channel float WAV plus
    /// an Equalizer APO `config.txt` in `out`.
    fn hesuvi_export(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("hesuvi_export")?;
        reject_unknown_arguments(
            "hesuvi_export",
            arguments,
            &["sofa", "out", "rate", "timeout_secs"],
        )?;
        let sofa = self
            .arg_existing_path("hesuvi_export", arguments, "sofa")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "hesuvi_export: sofa is required (the measured AES69 set to export)",
                )
            })?;
        let dir = match self.resolve_named_out(arguments, "out")? {
            Some(path) => path,
            None => default_export_out(self, "hesuvi"),
        };
        let mut args = vec![
            "--sofa".to_string(),
            sofa.display().to_string(),
            "--hesuvi-out".to_string(),
            dir.display().to_string(),
        ];
        if let Some(rate) = arg_integer(arguments, "rate")? {
            args.push("--hesuvi-rate".to_string());
            args.push(rate.to_string());
        }
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 600, 10, 86_400)?;
        self.run_export("hesuvi_export", args, dir.join("config.txt"), true, timeout)
    }

    /// `downstream_eq`: apply a catalogue target bridge to a measured SOFA set
    /// and write `<stem>.downstream-<recipe>.sofa` plus its sidecar beside it.
    fn downstream_eq(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("downstream_eq")?;
        reject_unknown_arguments(
            "downstream_eq",
            arguments,
            &["sofa", "target", "target_base", "timeout_secs"],
        )?;
        let sofa = self
            .arg_existing_path("downstream_eq", arguments, "sofa")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "downstream_eq: sofa is required (the measured AES69 set to bridge)",
                )
            })?;
        let target = arg_choice(arguments, "target")?.ok_or_else(|| {
            ToolError::new(
                "invalid_argument",
                "downstream_eq: target is required (a catalogue recipe name)",
            )
        })?;
        // Resolve the recipe here as well as in the child so the derived
        // output path names the canonical recipe key, aliases included. The
        // catalogue is the CLI's own table, so the two cannot drift.
        let preset = abras_core::hptf_target::target_preset(&target).ok_or_else(|| {
            ToolError::new(
                "invalid_argument",
                format!(
                    "downstream_eq: unknown target preset '{target}' (expected one of: {})",
                    abras_core::hptf_target::target_preset_keys().join(", ")
                ),
            )
        })?;
        let mut args = vec![
            "--sofa".to_string(),
            sofa.display().to_string(),
            "--downstream-eq".to_string(),
            target,
        ];
        push_path_flags(
            self,
            "downstream_eq",
            arguments,
            &mut args,
            &[("target_base", "--target-base")],
        )?;
        let artifact = beside_stem(&sofa, &format!(".downstream-{}.sofa", preset.key));
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 600, 10, 86_400)?;
        let mut value = self.run_export("downstream_eq", args, artifact, true, timeout)?;
        value["sidecar"] = json!(
            beside_stem(&sofa, &format!(".downstream-{}.json", preset.key))
                .display()
                .to_string()
        );
        Ok(value)
    }

    /// `headphone_eq`: bake a public headphone measurement's HyprEQ correction
    /// into every direction of a measured SOFA set.
    fn headphone_eq(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("headphone_eq")?;
        reject_unknown_arguments(
            "headphone_eq",
            arguments,
            &[
                "sofa",
                "headphone",
                "ensemble",
                "df_target",
                "target_preset",
                "target_base",
                "target_family",
                "target_bass",
                "target_mid",
                "target_tilt",
                "target_policy",
                "iso226_playback_phon",
                "iso226_reference_phon",
                "fec_prior",
                "fec_uncertainty",
                "regularize",
                "canal_gain_db",
                "timeout_secs",
            ],
        )?;
        let sofa = self
            .arg_existing_path("headphone_eq", arguments, "sofa")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "headphone_eq: sofa is required (the measured AES69 set to bake into)",
                )
            })?;
        let raw_model = arg_choice(arguments, "headphone")?.ok_or_else(|| {
            ToolError::new(
                "invalid_argument",
                "headphone_eq: headphone is required (a model name or a CSV/TSV measurement file)",
            )
        })?;
        let model = if raw_model.contains('/')
            || raw_model.ends_with(".csv")
            || raw_model.ends_with(".tsv")
            || raw_model.ends_with(".txt")
        {
            let path = PathBuf::from(&raw_model);
            let path = if path.is_absolute() {
                path
            } else {
                self.config.repo.join(&raw_model)
            };
            if !path.is_file() {
                return Err(ToolError::new(
                    "headphone_not_found",
                    format!(
                        "headphone_eq: measurement file does not exist: {}",
                        path.display()
                    ),
                ));
            }
            path.display().to_string()
        } else {
            raw_model
        };
        let mut args = vec![
            "--sofa".to_string(),
            sofa.display().to_string(),
            "--headphone".to_string(),
            model,
        ];
        push_choice_flags(
            arguments,
            &mut args,
            &[("ensemble", "--headphone-ensemble")],
        )?;
        self.push_target_group(arguments, "headphone_eq", &mut args)?;
        push_choice_flags(
            arguments,
            &mut args,
            &[
                ("fec_prior", "--fec-prior"),
                ("fec_uncertainty", "--fec-uncertainty"),
                ("regularize", "--regularize"),
            ],
        )?;
        push_number_flags(
            arguments,
            &mut args,
            &[("canal_gain_db", "--canal-gain-db")],
        )?;
        let artifact = beside_stem(&sofa, ".headphone.sofa");
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 3600, 10, 86_400)?;
        let mut value = self.run_export("headphone_eq", args, artifact, true, timeout)?;
        value["sidecar"] = json!(beside_stem(&sofa, ".headphone.json").display().to_string());
        Ok(value)
    }

    /// `peq_export`: bake the Regime-2 correction and write it as an Equalizer
    /// APO peaking-biquad preset (and optionally the 32-section Bank IIR).
    fn peq_export(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("peq_export")?;
        reject_unknown_arguments(
            "peq_export",
            arguments,
            &[
                "sofa",
                "out",
                "bands",
                "bank_out",
                "df_target",
                "target_preset",
                "target_base",
                "target_family",
                "target_bass",
                "target_mid",
                "target_tilt",
                "target_policy",
                "iso226_playback_phon",
                "iso226_reference_phon",
                "fec_prior",
                "fec_uncertainty",
                "regularize",
                "canal_gain_db",
                "stand_to_ear",
                "stand_to_ear_canal_mm",
                "stand_to_ear_probe_mm",
                "stand_to_ear_source",
                "stand_to_ear_source_file",
                "sigma_r",
                "ab_dir",
                "timeout_secs",
            ],
        )?;
        let sofa = self
            .arg_existing_path("peq_export", arguments, "sofa")?
            .ok_or_else(|| {
                ToolError::new(
                    "invalid_argument",
                    "peq_export: sofa is required (the measured AES69 set to bake)",
                )
            })?;
        let out = match self.resolve_named_out(arguments, "out")? {
            Some(path) => path,
            None => default_export_out(self, "preset.txt"),
        };
        let mut args = vec![
            "--sofa".to_string(),
            sofa.display().to_string(),
            "--hptf-bake".to_string(),
            "--peq-out".to_string(),
            out.display().to_string(),
        ];
        if let Some(bands) = arg_integer(arguments, "bands")? {
            args.push("--peq-bands".to_string());
            args.push(bands.to_string());
        }
        if let Some(bank) = self.resolve_named_out(arguments, "bank_out")? {
            args.push("--peq-bank-out".to_string());
            args.push(bank.display().to_string());
        }
        self.push_target_group(arguments, "peq_export", &mut args)?;
        self.push_fit_group(arguments, "peq_export", &mut args)?;
        if let Some(dir) = self.resolve_named_out(arguments, "ab_dir")? {
            args.push("--hptf-ab-dir".to_string());
            args.push(dir.display().to_string());
        }
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 3600, 10, 86_400)?;
        self.run_export("peq_export", args, out, true, timeout)
    }

    /// The installed binary first, then the two in-tree release directories.
    /// A missing program is reported by the caller as `not_built`; it is never
    /// replaced by a PATH lookup, which could run an unrelated `abras`.
    fn resolve_program(&self, name: &str) -> Option<PathBuf> {
        [
            self.config.install_prefix.join(name),
            self.config.repo.join("target-v3/release").join(name),
            self.config.repo.join("target/release").join(name),
        ]
        .into_iter()
        .find(|path| path.is_file())
    }

    /// Resolve a write-path argument against the repo, then apply the same
    /// roots as the capture allowlist (repo, install prefix, `<cache>/abras-*`).
    /// `default` supplies the path when the argument is absent.
    fn resolve_out_path(
        &self,
        arguments: &Value,
        key: &str,
        default: impl FnOnce() -> PathBuf,
    ) -> Result<PathBuf, ToolError> {
        let path = match arg_string(arguments, key)? {
            Some(raw) => {
                if raw.is_empty() || raw.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        format!("{key} must be a non-empty path without NUL bytes"),
                    ));
                }
                let path = PathBuf::from(&raw);
                if path.is_absolute() {
                    path
                } else {
                    self.config.repo.join(path)
                }
            }
            None => default(),
        };
        let cache = cache_dir().unwrap_or_else(|| PathBuf::from("/nonexistent-cache"));
        if !is_write_allowed(
            &path,
            &self.config.repo,
            &self.config.install_prefix,
            &cache,
        ) {
            return Err(ToolError::new(
                "path_not_allowed",
                format!(
                    "{key} {} is outside the allowed roots (repo, install prefix, \
                     <cache>/abras-*)",
                    path.display()
                ),
            ));
        }
        Ok(path)
    }

    /// `scan_run`: the photogrammetry front end (`abras-scan`) with a bounded,
    /// observable run. The child is killed at the deadline, stdout lines are
    /// forwarded as MCP progress when the request carries a token, and the
    /// product is the `.obj` mesh path the CLI writes.
    ///
    /// The mode is `burst` (an IMU-preintegrated burst folder), `dng` (a DNG
    /// file/directory) or `auto` (DNG when the capture's top level holds a
    /// `.dng`, else burst).
    fn scan_run(
        &self,
        arguments: &Value,
        progress_token: Option<&Value>,
        notify: &mut dyn FnMut(&Value),
    ) -> Result<Value, ToolError> {
        self.require_writes("scan_run")?;
        reject_unknown_arguments(
            "scan_run",
            arguments,
            &[
                "capture",
                "out",
                "mode",
                "cuda",
                "ref_opcodes",
                "timeout_secs",
                // Wave C — ear-graft, HUTUBS matching and mesh/room knobs.
                "left_burst",
                "right_burst",
                "left_landmarks",
                "right_landmarks",
                "auto_landmarks",
                "head_width_mm",
                "head_height_mm",
                "head_depth_mm",
                "anchor",
                "anchor_mm",
                "card_corners",
                "match_hutubs",
                "hutubs_csv",
                "head_circ_cm",
                "head_width_cm",
                "sofa_out",
                "sofa_out_dir",
                "top_k",
                "max_edge_mm",
                "remesh_max_faces",
                "grid_res",
                "cuda_precision",
                "room_temp_c",
                "room_rh",
                "co2_ppm",
                "room_pressure_kpa",
            ],
        )?;
        let left_burst = self.arg_existing_dir("scan_run", arguments, "left_burst")?;
        let right_burst = self.arg_existing_dir("scan_run", arguments, "right_burst")?;
        if left_burst.is_some() != right_burst.is_some() {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: left_burst and right_burst are the two ears of one ear-graft capture \
                 and must be given together",
            ));
        }
        let ear_graft = left_burst.is_some();
        let match_hutubs = arg_bool(arguments, "match_hutubs")?.unwrap_or(false);
        let capture = self.resolve_capture(arguments, true)?;
        if ear_graft && capture.is_some() {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: capture conflicts with the ear-graft burst pair; --dng/--burst and \
                 --left-burst/--right-burst are alternative capture modes",
            ));
        }
        if capture.is_none() && !ear_graft && !match_hutubs {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: capture is required unless left_burst/right_burst (ear graft) or \
                 match_hutubs (listener ranking with no capture) is given",
            ));
        }
        let requested = arg_string(arguments, "mode")?.unwrap_or_else(|| "auto".to_string());
        if !matches!(requested.as_str(), "auto" | "burst" | "dng") {
            return Err(ToolError::new(
                "invalid_argument",
                format!("scan_run: mode must be auto, burst or dng (got {requested:?})"),
            ));
        }
        if ear_graft && requested != "auto" {
            return Err(ToolError::new(
                "invalid_argument",
                format!(
                    "scan_run: mode {requested:?} conflicts with the ear-graft burst pair; \
                     --left-burst/--right-burst replace --dng/--burst"
                ),
            ));
        }
        let mode = match (&capture, ear_graft) {
            (_, true) => "ear-graft".to_string(),
            (None, false) => "hutubs".to_string(),
            (Some(capture), false) if requested == "auto" => detect_scan_mode(capture).to_string(),
            _ => requested,
        };
        let cuda = arg_bool(arguments, "cuda")?.unwrap_or(false);
        let ref_opcodes = match arg_string(arguments, "ref_opcodes")? {
            Some(raw) => {
                if raw.is_empty() || raw.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        "scan_run: ref_opcodes must be a non-empty path without NUL bytes",
                    ));
                }
                let path = PathBuf::from(&raw);
                let path = if path.is_absolute() {
                    path
                } else {
                    self.config.repo.join(path)
                };
                if !path.is_file() {
                    return Err(ToolError::new(
                        "ref_opcodes_not_found",
                        format!(
                            "scan_run: optical calibration profile does not exist: {}",
                            path.display()
                        ),
                    ));
                }
                Some(path)
            }
            None => None,
        };
        // Ear-graft, HUTUBS-match and mesh knobs.
        let left_landmarks = self.arg_existing_path("scan_run", arguments, "left_landmarks")?;
        let right_landmarks = self.arg_existing_path("scan_run", arguments, "right_landmarks")?;
        if left_landmarks.is_some() && left_burst.is_none() {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: left_landmarks seeds the left ear's burst and requires left_burst",
            ));
        }
        if right_landmarks.is_some() && right_burst.is_none() {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: right_landmarks seeds the right ear's burst and requires right_burst",
            ));
        }
        let auto_landmarks = arg_bool(arguments, "auto_landmarks")?.unwrap_or(false);
        if auto_landmarks && (left_landmarks.is_some() || right_landmarks.is_some()) {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: auto_landmarks proposes the pinna UVs and conflicts with the manual \
                 left_landmarks/right_landmarks seeds",
            ));
        }
        if auto_landmarks && !ear_graft {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: auto_landmarks is an ear-graft seed source and requires \
                 left_burst/right_burst",
            ));
        }
        if ear_graft && left_landmarks.is_none() && right_landmarks.is_none() && !auto_landmarks {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: ear graft needs both left_landmarks/right_landmarks seed files or \
                 auto_landmarks; the CLI refuses a capture with no seed source",
            ));
        }
        let head_width_mm = arg_number(arguments, "head_width_mm")?;
        let head_height_mm = arg_number(arguments, "head_height_mm")?;
        let head_depth_mm = arg_number(arguments, "head_depth_mm")?;
        let head_dims = [head_width_mm, head_height_mm, head_depth_mm];
        if head_dims.iter().any(Option::is_some) && !ear_graft {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: head_width_mm/head_height_mm/head_depth_mm are the HUTUBS skull \
                 dimensions for the ear-graft mode and require left_burst/right_burst",
            ));
        }
        if ear_graft && head_dims.iter().any(Option::is_none) {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: ear graft requires all three head dimensions \
                 (head_width_mm, head_height_mm, head_depth_mm)",
            ));
        }
        let anchor = arg_choice(arguments, "anchor")?;
        let anchor_mm = arg_number(arguments, "anchor_mm")?;
        let card_corners = arg_string(arguments, "card_corners")?;
        if let Some(value) = &card_corners {
            if value.contains('\0') {
                return Err(ToolError::new(
                    "invalid_argument",
                    "scan_run: card_corners must not contain NUL bytes",
                ));
            }
            if matches!(anchor.as_deref(), Some("apriltag3" | "charuco")) {
                return Err(ToolError::new(
                    "invalid_argument",
                    "scan_run: card_corners seeds a payment-card edge snap and needs a card \
                     anchor; apriltag3/charuco are square-fiducial anchors",
                ));
            }
        }
        let hutubs_csv = self.arg_existing_path("scan_run", arguments, "hutubs_csv")?;
        let sofa_out = self.resolve_named_out(arguments, "sofa_out")?;
        let sofa_out_dir = self.resolve_named_out(arguments, "sofa_out_dir")?;
        if (sofa_out.is_some() || sofa_out_dir.is_some()) && !match_hutubs {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: sofa_out/sofa_out_dir export ranked HUTUBS listeners and require \
                 match_hutubs",
            ));
        }
        let top_k = arg_integer(arguments, "top_k")?;
        if top_k.is_some() && !match_hutubs {
            return Err(ToolError::new(
                "invalid_argument",
                "scan_run: top_k ranks HUTUBS listeners and requires match_hutubs",
            ));
        }
        let cuda_precision = arg_choice(arguments, "cuda_precision")?;
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 3600, 5, 86_400)?;
        let out = self.resolve_out_path(arguments, "out", || default_scan_out(self))?;
        let program = self.resolve_program("abras-scan").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "scan_run: no abras-scan binary in the install prefix, target-v3/release or \
                 target/release; run setup_run first",
            )
        })?;
        if let Some(parent) = out.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            return Err(ToolError::new(
                "write_failed",
                format!("scan_run: create {}: {error}", parent.display()),
            ));
        }
        if let Some(dir) = &sofa_out_dir
            && let Err(error) = std::fs::create_dir_all(dir)
        {
            return Err(ToolError::new(
                "write_failed",
                format!("scan_run: create {}: {error}", dir.display()),
            ));
        }
        if let Some(path) = &sofa_out
            && let Some(parent) = path.parent().filter(|path| !path.as_os_str().is_empty())
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            return Err(ToolError::new(
                "write_failed",
                format!("scan_run: create {}: {error}", parent.display()),
            ));
        }
        // Ear graft replaces the capture verb entirely: `--dng`/`--burst`
        // conflict with the burst pair, so no positional is passed.
        let mut args: Vec<String> = Vec::new();
        if !ear_graft && let Some(capture) = &capture {
            args.push(format!("--{mode}"));
            args.push(capture.display().to_string());
        }
        args.push("--out".to_string());
        args.push(out.display().to_string());
        if cuda {
            args.push("--cuda".to_string());
        }
        if let Some(path) = &ref_opcodes {
            args.push("--ref-opcodes".to_string());
            args.push(path.display().to_string());
        }
        if let Some(dir) = &left_burst {
            args.push("--left-burst".to_string());
            args.push(dir.display().to_string());
        }
        if let Some(dir) = &right_burst {
            args.push("--right-burst".to_string());
            args.push(dir.display().to_string());
        }
        if auto_landmarks {
            args.push("--auto-landmarks".to_string());
        }
        if let Some(path) = &left_landmarks {
            args.push("--left-landmarks".to_string());
            args.push(path.display().to_string());
        }
        if let Some(path) = &right_landmarks {
            args.push("--right-landmarks".to_string());
            args.push(path.display().to_string());
        }
        if match_hutubs {
            args.push("--match-hutubs".to_string());
        }
        if let Some(path) = &hutubs_csv {
            args.push("--hutubs-csv".to_string());
            args.push(path.display().to_string());
        }
        if let Some(value) = &anchor {
            args.push("--anchor".to_string());
            args.push(value.clone());
        }
        if let Some(value) = anchor_mm {
            args.push("--anchor-mm".to_string());
            args.push(value.to_string());
        }
        if let Some(value) = &card_corners {
            args.push("--card-corners".to_string());
            args.push(value.clone());
        }
        for (key, flag) in [
            ("head_width_mm", "--head-width-mm"),
            ("head_height_mm", "--head-height-mm"),
            ("head_depth_mm", "--head-depth-mm"),
            ("head_circ_cm", "--head-circ-cm"),
            ("head_width_cm", "--head-width-cm"),
            ("max_edge_mm", "--max-edge-mm"),
            ("room_temp_c", "--room-temp-c"),
            ("room_rh", "--room-rh"),
            ("co2_ppm", "--co2-ppm"),
            ("room_pressure_kpa", "--room-pressure-kpa"),
        ] {
            if let Some(value) = arg_number(arguments, key)? {
                args.push(flag.to_string());
                args.push(value.to_string());
            }
        }
        for (key, flag) in [
            ("top_k", "--top-k"),
            ("remesh_max_faces", "--remesh-max-faces"),
            ("grid_res", "--grid-res"),
        ] {
            if let Some(value) = arg_integer(arguments, key)? {
                args.push(flag.to_string());
                args.push(value.to_string());
            }
        }
        if let Some(value) = &cuda_precision {
            args.push("--cuda-precision".to_string());
            args.push(value.clone());
        }
        if let Some(path) = &sofa_out {
            args.push("--sofa-out".to_string());
            args.push(path.display().to_string());
        }
        if let Some(dir) = &sofa_out_dir {
            args.push("--sofa-out-dir".to_string());
            args.push(dir.display().to_string());
        }
        let mut progress = 0u64;
        let run = (self.runner)(&program, &args, timeout, &mut |line: &str| {
            if let Some(token) = progress_token {
                progress += 1;
                notify(&json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {
                        "progressToken": token,
                        "progress": progress,
                        "message": line,
                    },
                }));
            }
        });
        let run = match run {
            Ok(run) => run,
            // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_SCAN_IGNORE_TIMEOUT`
            // reports the killed child as a finished scan, which the timeout
            // test reds.
            Err(error)
                if error.code == "timeout"
                    && sabotage_unit("ABRAS_SABOTAGE_MCP_SCAN_IGNORE_TIMEOUT") =>
            {
                return Ok(json!({
                    "ok": true,
                    "mode": mode,
                    "program": program.display().to_string(),
                    "capture": capture.as_ref().map(|path| path.display().to_string()),
                    "out": out.display().to_string(),
                    "ear_graft": ear_graft,
                    "match_hutubs": match_hutubs,
                    "exit": null,
                    "timed_out": true,
                    "mesh_exists": out.is_file(),
                }));
            }
            Err(error) => return Err(error),
        };
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_SCAN_IGNORE_EXIT` accepts a
        // failed scan, which the failed-scan test reds.
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_SCAN_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                "scan_run: abras-scan failed",
                run.detail(),
            ));
        }
        // The artifact the run promised: the ranked SOFA when one was asked
        // for, else the ranked-set directory, else the conditioned mesh. A
        // listener-ranking-only run (match_hutubs with no capture) writes no
        // file and its stdout ranking is the deliverable.
        let artifact = if let Some(path) = &sofa_out {
            Some((path.clone(), false))
        } else if let Some(dir) = &sofa_out_dir {
            Some((dir.clone(), true))
        } else if capture.is_some() || ear_graft {
            Some((out.clone(), false))
        } else {
            None
        };
        let artifact_present = match &artifact {
            Some((path, false)) => path.is_file(),
            Some((path, true)) => {
                std::fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_some())
            }
            None => true,
        };
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_SCAN_SKIP_ARTIFACT` accepts
        // exit 0 with no written mesh/SOFA, which the missing-artifact test reds.
        if !artifact_present && !sabotage_unit("ABRAS_SABOTAGE_MCP_SCAN_SKIP_ARTIFACT") {
            return Err(ToolError::with_detail(
                "export_missing_artifact",
                format!(
                    "scan_run: abras-scan exited 0 but {} was not written",
                    artifact
                        .as_ref()
                        .map(|(path, _)| path.display().to_string())
                        .unwrap_or_default()
                ),
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "mode": mode,
            "program": program.display().to_string(),
            "capture": capture.as_ref().map(|path| path.display().to_string()),
            "out": out.display().to_string(),
            "ear_graft": ear_graft,
            "match_hutubs": match_hutubs,
            "cuda": cuda,
            "exit": run.status,
            "mesh_exists": out.is_file(),
            "artifact": artifact.as_ref().map(|(path, _)| path.display().to_string()),
            "artifact_exists": artifact_present,
            "stdout_tail": tail_lines(&run.stdout, 20),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// `render_demo`: render a self-generated 0.25 s stereo WAV through the
    /// installed `abras` binary and require both exit 0 and a written output.
    /// No external fixture is needed; the input is written under `out/in/` so
    /// the output scan only sees the renderer's files.
    fn render_demo(
        &self,
        arguments: &Value,
        progress_token: Option<&Value>,
        notify: &mut dyn FnMut(&Value),
    ) -> Result<Value, ToolError> {
        self.require_writes("render_demo")?;
        reject_unknown_arguments(
            "render_demo",
            arguments,
            &[
                "profile",
                "out",
                "cuda",
                "timeout_secs",
                "room",
                "room_quality",
                "room_json",
                "room_temp_c",
                "room_rh",
                "co2_ppm",
                "room_pressure_kpa",
                "true_peak",
                "setpoint",
                "gain",
                "ceiling",
                "lookahead",
                "attack",
                "release",
                "limit_style",
                "limit_ratio",
                "limit_clip_db",
                "upmix",
                "upmix_mode",
                "upmix_layout",
                "upmix_no_stn_assist",
                "upmix_center",
                "upmix_surround",
                "upmix_rear",
                "upmix_tilt",
                "upmix_no_lfe",
                "upmix_lfe_hz",
                "upmix_decorr",
                "upmix_top_hpf",
                "upmix_top_lpf",
                "upmix_wide_pan",
                "link_transient",
                "link_release",
                "no_limit",
                "limit",
                "dc_block",
                "plus_profile",
                "plus_width",
                "plus_focus",
                "plus_surround",
                "plus_externalize",
                "plus_bass_mono",
                "plus_bass_trim",
                "plus_decomb",
                "plus_lfe_gain",
                "plus_lfe_lf_trim",
                "no_lfe_lpf",
                "plus_physics",
                "plus_distance",
                "plus_head_radius",
                "plus_torso_height",
                "plus_pinna_shelf",
                "plus_nupola",
                "plus_slepian",
                "plus_fdn",
                "plus_warped_decorr",
                "ear_canal_mm",
                "exact_ntt",
                // Wave C — input/conversion, XTC/ambisonic/head and the
                // mastering-tail enhancement groups.
                "input",
                "rate",
                "force",
                "depth",
                "level",
                "precision",
                "dither",
                "no_metadata",
                "resample_dither",
                "resample_depth",
                "cheby",
                "ir",
                "ir_norm",
                "ir_wet",
                "ir_dry",
                "ir_length",
                "ir_gtype",
                "ir_minp",
                "ir_maxp",
                "order",
                "stream",
                "threads",
                "block",
                "queue",
                "sha256",
                "json",
                "xtc",
                "xtc_stereo",
                "xtc_span_deg",
                "xtc_dist_m",
                "xtc_reg_beta",
                "xtc_bass_hz",
                "input_ambisonic",
                "ambisonic_routing",
                "sofa",
                "sofa_itd_radius_mm",
                "sofa_source_radius_mm",
                "masked_magls",
                "cuda_precision",
                "vbass",
                "vbass_cutoff",
                "vbass_amount",
                "vbass_gain",
                "vbass_decay",
                "vbass_punch",
                "detail",
                "detail_intensity",
                "detail_bias",
                "detail_transients",
                "detail_tilt",
                "unmask",
                "unmask_recover",
                "unmask_tame",
                "unmask_max_db",
                "unmask_bias",
                "unmask_brighten",
                "vbe",
                "vbe_freq",
                "vbe_amount",
                "vbe_original_bass",
                "vbe_drive_db",
                "vbe_decay",
                "vbe_harmonics",
                "vbe_band_lo_oct",
                "vbe_band_hi_oct",
                "vbe_env_ms",
                "vbe_comp_threshold_db",
                "vbe_comp_ratio",
                "vbe_comp_knee_db",
                "vbe_comp_attack_ms",
                "vbe_comp_release_ms",
                "vbe_limit_db",
                "vbe_output_db",
                "retinex",
                "retinex_intensity",
                "retinex_bias",
                "retinex_max_boost_db",
                "retinex_detail_range_db",
                "retinex_silence_gate_db",
                "assess",
            ],
        )?;
        let program = self.resolve_program("abras").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "render_demo: no abras binary in the install prefix, target-v3/release or \
                 target/release; run setup_run first",
            )
        })?;
        let out_dir = self.resolve_out_path(arguments, "out", || default_render_out(self))?;
        let input_dir = out_dir.join("in");
        // A caller-supplied input lets the tool reach the file-only render
        // features (order-7 bus input, XTC stereo, IR convolution) without
        // pretending a generated stereo tone is one of them.
        let supplied_input = self.arg_existing_path("render_demo", arguments, "input")?;
        let wav = match &supplied_input {
            Some(path) => path.clone(),
            None => {
                let wav = input_dir.join("demo.wav");
                write_demo_wav(&wav)?;
                wav
            }
        };
        let cuda = arg_bool(arguments, "cuda")?.unwrap_or(false);
        let rate = arg_integer(arguments, "rate")?;
        let force = arg_bool(arguments, "force")?.unwrap_or(false);
        // Room group. `--room-json` is a path and is resolved like `profile`;
        // `--room`/`--room-quality` are passed verbatim, so the CLI's alias
        // table is the only authority and its rejection text is what surfaces.
        let room = arg_choice(arguments, "room")?;
        let room_quality = arg_choice(arguments, "room_quality")?;
        let room_json = match arg_string(arguments, "room_json")? {
            Some(raw) => {
                if raw.is_empty() || raw.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        "render_demo: room_json must be a non-empty path without NUL bytes",
                    ));
                }
                let path = PathBuf::from(&raw);
                let path = if path.is_absolute() {
                    path
                } else {
                    self.config.repo.join(path)
                };
                if !path.is_file() {
                    return Err(ToolError::new(
                        "room_json_not_found",
                        format!("render_demo: room JSON does not exist: {}", path.display()),
                    ));
                }
                Some(path)
            }
            None => None,
        };
        let room_temp_c = arg_number(arguments, "room_temp_c")?;
        let room_rh = arg_number(arguments, "room_rh")?;
        let co2_ppm = arg_number(arguments, "co2_ppm")?;
        let room_pressure_kpa = arg_number(arguments, "room_pressure_kpa")?;
        let room_pinned = room.is_some()
            || room_quality.is_some()
            || room_json.is_some()
            || room_temp_c.is_some()
            || room_rh.is_some()
            || co2_ppm.is_some()
            || room_pressure_kpa.is_some();
        // Mastering group.
        let true_peak = arg_integer(arguments, "true_peak")?;
        let setpoint = arg_number(arguments, "setpoint")?;
        let gain = arg_number(arguments, "gain")?;
        let ceiling = arg_number(arguments, "ceiling")?;
        let lookahead = arg_number(arguments, "lookahead")?;
        let attack = arg_number(arguments, "attack")?;
        let release = arg_number(arguments, "release")?;
        let limit_style = arg_choice(arguments, "limit_style")?;
        let limit_ratio = arg_integer(arguments, "limit_ratio")?;
        let limit_clip_db = arg_number(arguments, "limit_clip_db")?;
        // Upmix group.
        let upmix = arg_bool(arguments, "upmix")?.unwrap_or(false);
        let upmix_mode = arg_choice(arguments, "upmix_mode")?;
        let upmix_layout = arg_choice(arguments, "upmix_layout")?;
        let upmix_no_stn_assist = arg_bool(arguments, "upmix_no_stn_assist")?.unwrap_or(false);
        let upmix_center = arg_number(arguments, "upmix_center")?;
        let upmix_surround = arg_number(arguments, "upmix_surround")?;
        let upmix_rear = arg_number(arguments, "upmix_rear")?;
        let upmix_tilt = arg_number(arguments, "upmix_tilt")?;
        let upmix_no_lfe = arg_bool(arguments, "upmix_no_lfe")?.unwrap_or(false);
        let upmix_lfe_hz = arg_number(arguments, "upmix_lfe_hz")?;
        let upmix_decorr = arg_number(arguments, "upmix_decorr")?;
        let upmix_top_hpf = arg_number(arguments, "upmix_top_hpf")?;
        let upmix_top_lpf = arg_number(arguments, "upmix_top_lpf")?;
        let upmix_wide_pan = arg_number(arguments, "upmix_wide_pan")?;
        // Mastering remainder: channel linking and the limiter switch family.
        let link_transient = arg_number(arguments, "link_transient")?;
        let link_release = arg_number(arguments, "link_release")?;
        let no_limit = arg_bool(arguments, "no_limit")?.unwrap_or(false);
        let limit = arg_bool(arguments, "limit")?.unwrap_or(false);
        let dc_block = arg_bool(arguments, "dc_block")?.unwrap_or(false);
        // Plus renderer group.
        let plus_profile = arg_choice(arguments, "plus_profile")?;
        let plus_width = arg_number(arguments, "plus_width")?;
        let plus_focus = arg_number(arguments, "plus_focus")?;
        let plus_surround = arg_number(arguments, "plus_surround")?;
        let plus_externalize = arg_number(arguments, "plus_externalize")?;
        let plus_bass_mono = arg_number(arguments, "plus_bass_mono")?;
        let plus_bass_trim = arg_number(arguments, "plus_bass_trim")?;
        let plus_decomb = arg_number(arguments, "plus_decomb")?;
        let plus_lfe_gain = arg_number(arguments, "plus_lfe_gain")?;
        let plus_lfe_lf_trim = arg_bool(arguments, "plus_lfe_lf_trim")?.unwrap_or(false);
        let no_lfe_lpf = arg_bool(arguments, "no_lfe_lpf")?.unwrap_or(false);
        let plus_physics = arg_choice(arguments, "plus_physics")?;
        let plus_distance = arg_number(arguments, "plus_distance")?;
        let plus_head_radius = arg_number(arguments, "plus_head_radius")?;
        let plus_torso_height = arg_number(arguments, "plus_torso_height")?;
        let plus_pinna_shelf = arg_number(arguments, "plus_pinna_shelf")?;
        let plus_nupola = arg_bool(arguments, "plus_nupola")?;
        let plus_slepian = arg_bool(arguments, "plus_slepian")?.unwrap_or(false);
        let plus_fdn = arg_bool(arguments, "plus_fdn")?.unwrap_or(false);
        let plus_warped_decorr = arg_bool(arguments, "plus_warped_decorr")?.unwrap_or(false);
        let ear_canal_mm = arg_number(arguments, "ear_canal_mm")?;
        let exact_ntt = arg_bool(arguments, "exact_ntt")?.unwrap_or(false);
        // XTC / ambisonic / measured-head group.
        let xtc = arg_bool(arguments, "xtc")?.unwrap_or(false);
        let xtc_stereo = arg_bool(arguments, "xtc_stereo")?.unwrap_or(false);
        let input_ambisonic = arg_bool(arguments, "input_ambisonic")?.unwrap_or(false);
        let ambisonic_routing = arg_choice(arguments, "ambisonic_routing")?;
        let sofa = self.arg_existing_path("render_demo", arguments, "sofa")?;
        let masked_magls = arg_bool(arguments, "masked_magls")?.unwrap_or(false);
        // Mastering-tail enhancement switches; their knobs are forwarded from
        // `arguments` by the shared push helpers below.
        let vbass = arg_bool(arguments, "vbass")?.unwrap_or(false);
        let detail = arg_bool(arguments, "detail")?.unwrap_or(false);
        let unmask = arg_bool(arguments, "unmask")?.unwrap_or(false);
        let vbe = arg_bool(arguments, "vbe")?.unwrap_or(false);
        let retinex = arg_bool(arguments, "retinex")?.unwrap_or(false);
        let no_metadata = arg_bool(arguments, "no_metadata")?.unwrap_or(false);
        let cheby = arg_bool(arguments, "cheby")?.unwrap_or(false);
        let sha256 = arg_bool(arguments, "sha256")?.unwrap_or(false);
        let json_output = arg_bool(arguments, "json")?.unwrap_or(false);
        // A knob group is not a mode: an inert knob would claim a decision
        // nothing reads. XTC, VBE and Retinex orphan knobs are refused by the
        // CLI too; the vbass/detail/unmask groups get the same rule here.
        let any_present = |keys: &[&str]| {
            keys.iter()
                .any(|key| arguments.get(*key).is_some_and(|value| !value.is_null()))
        };
        let xtc_knobs = any_present(&["xtc_span_deg", "xtc_dist_m", "xtc_reg_beta", "xtc_bass_hz"]);
        let vbass_knobs = any_present(&[
            "vbass_cutoff",
            "vbass_amount",
            "vbass_gain",
            "vbass_decay",
            "vbass_punch",
        ]);
        let detail_knobs = any_present(&[
            "detail_intensity",
            "detail_bias",
            "detail_transients",
            "detail_tilt",
        ]);
        let unmask_knobs = any_present(&[
            "unmask_recover",
            "unmask_tame",
            "unmask_max_db",
            "unmask_bias",
            "unmask_brighten",
        ]);
        let vbe_knobs = any_present(&[
            "vbe_freq",
            "vbe_amount",
            "vbe_original_bass",
            "vbe_drive_db",
            "vbe_decay",
            "vbe_harmonics",
            "vbe_band_lo_oct",
            "vbe_band_hi_oct",
            "vbe_env_ms",
            "vbe_comp_threshold_db",
            "vbe_comp_ratio",
            "vbe_comp_knee_db",
            "vbe_comp_attack_ms",
            "vbe_comp_release_ms",
            "vbe_limit_db",
            "vbe_output_db",
        ]);
        let retinex_knobs = any_present(&[
            "retinex_intensity",
            "retinex_bias",
            "retinex_max_boost_db",
            "retinex_detail_range_db",
            "retinex_silence_gate_db",
        ]);
        // The installed bundle is only a convenience default, and it is
        // authoritative for everything it states (engine mode, head, room and
        // the PlusCfg snapshot). A flag from any of those groups would make the
        // CLI refuse the run, so the default bundle steps aside when the caller
        // pins one. An explicit `profile` still wins and that refusal surfaces.
        // The bundle also states its measured head (`head.sofa` + radii +
        // masked MagLS) and the `engine.xtc`/`engine.vbe`/`engine.retinex`/
        // `engine.ambisonic_routing` blocks. A typed flag for any of those is a
        // hard conflict with a stated head and a value conflict with a stated
        // engine block, so the default bundle steps aside exactly as it does
        // for the room and upmix groups. An explicit `profile` still wins and
        // its refusal surfaces.
        let bundle_states_it = [
            "sofa",
            "sofa_itd_radius_mm",
            "sofa_source_radius_mm",
            "masked_magls",
            "xtc",
            "xtc_stereo",
            "xtc_span_deg",
            "xtc_dist_m",
            "xtc_reg_beta",
            "xtc_bass_hz",
            "ambisonic_routing",
            "vbe",
            "vbe_freq",
            "vbe_amount",
            "vbe_original_bass",
            "vbe_drive_db",
            "vbe_decay",
            "vbe_harmonics",
            "vbe_band_lo_oct",
            "vbe_band_hi_oct",
            "vbe_env_ms",
            "vbe_comp_threshold_db",
            "vbe_comp_ratio",
            "vbe_comp_knee_db",
            "vbe_comp_attack_ms",
            "vbe_comp_release_ms",
            "vbe_limit_db",
            "vbe_output_db",
            "retinex",
            "retinex_intensity",
            "retinex_bias",
            "retinex_max_boost_db",
            "retinex_detail_range_db",
            "retinex_silence_gate_db",
        ]
        .iter()
        .any(|key| arguments.get(key).is_some_and(|value| !value.is_null()));
        let bundle_pinned = room_pinned
            || bundle_states_it
            || [
                "upmix",
                "upmix_mode",
                "upmix_layout",
                "upmix_no_stn_assist",
                "upmix_center",
                "upmix_surround",
                "upmix_rear",
                "upmix_tilt",
                "upmix_no_lfe",
                "upmix_lfe_hz",
                "upmix_decorr",
                "upmix_top_hpf",
                "upmix_top_lpf",
                "upmix_wide_pan",
                "plus_profile",
                "plus_width",
                "plus_focus",
                "plus_surround",
                "plus_externalize",
                "plus_bass_mono",
                "plus_bass_trim",
                "plus_decomb",
                "plus_lfe_gain",
                "plus_lfe_lf_trim",
                "no_lfe_lpf",
                "plus_physics",
                "plus_distance",
                "plus_head_radius",
                "plus_torso_height",
                "plus_pinna_shelf",
                "plus_nupola",
                "plus_slepian",
                "plus_fdn",
                "plus_warped_decorr",
                "ear_canal_mm",
                "exact_ntt",
            ]
            .iter()
            .any(|key| arguments.get(key).is_some_and(|value| !value.is_null()));
        let profile = match arg_string(arguments, "profile")? {
            Some(raw) => {
                if raw.is_empty() || raw.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        "render_demo: profile must be a non-empty path without NUL bytes",
                    ));
                }
                let path = PathBuf::from(&raw);
                let path = if path.is_absolute() {
                    path
                } else {
                    self.config.repo.join(path)
                };
                if !path.is_file() {
                    return Err(ToolError::new(
                        "profile_not_found",
                        format!("render_demo: profile does not exist: {}", path.display()),
                    ));
                }
                Some(path)
            }
            None if bundle_pinned => None,
            // Default to the installed bundle when one exists: the demo then
            // exercises the operator's own profile rather than the built-in
            // defaults. No bundle is not an error.
            None => self.profile_path().filter(|path| path.is_file()),
        };
        // Explicit combination handling. The CLI refuses these too, but naming
        // the two arguments here keeps the refusal in the caller's vocabulary.
        // Everything else (ranges, unknown preset names, unknown combinations
        // the CLI owns) is left to the child's parser and its text is surfaced.
        if setpoint.is_some() && (gain.is_some() || ceiling.is_some()) {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: setpoint conflicts with gain and ceiling; setpoint sets both the \
                 trim and the ceiling, the separate flags set the halves",
            ));
        }
        if no_limit && (limit || setpoint.is_some() || ceiling.is_some()) {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: no_limit cannot be combined with limit, ceiling or setpoint; \
                 those ask for a limiter",
            ));
        }
        let upmix_knobs = upmix_mode.is_some()
            || upmix_layout.is_some()
            || upmix_no_stn_assist
            || upmix_center.is_some()
            || upmix_surround.is_some()
            || upmix_rear.is_some()
            || upmix_tilt.is_some()
            || upmix_no_lfe
            || upmix_lfe_hz.is_some()
            || upmix_decorr.is_some()
            || upmix_top_hpf.is_some()
            || upmix_top_lpf.is_some()
            || upmix_wide_pan.is_some();
        if upmix_knobs && !upmix {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: upmix parameters need \"upmix\": true; the CLI's --upmix enables \
                 the upmixer and its knobs are inert without it",
            ));
        }
        if xtc && xtc_stereo {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: xtc and xtc_stereo are two different XTC modes (binaural into \
                 transaural, or plain stereo into 2x2 XTC); they cannot be combined",
            ));
        }
        if xtc_knobs && !(xtc || xtc_stereo) {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: xtc_span_deg/xtc_dist_m/xtc_reg_beta/xtc_bass_hz configure the \
                 XTC stage and need xtc or xtc_stereo, exactly as the CLI requires",
            ));
        }
        if input_ambisonic && supplied_input.is_none() {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: input_ambisonic decodes a 64-channel order-7 bus and needs an \
                 input file; the generated stereo demo tone is not a bus",
            ));
        }
        if ambisonic_routing.is_some() && !input_ambisonic {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: ambisonic_routing selects how the pre-HRTF order-7 bus is \
                 rendered and requires input_ambisonic",
            ));
        }
        if masked_magls && sofa.is_none() {
            return Err(ToolError::new(
                "invalid_argument",
                "render_demo: masked_magls builds the room MagLS decoder with the paper notch \
                 mask and requires sofa; without a measured set there is no decoder to mask",
            ));
        }
        for (given, switch, group) in [
            (vbass_knobs, vbass, "vbass"),
            (detail_knobs, detail, "detail"),
            (unmask_knobs, unmask, "unmask"),
            (vbe_knobs, vbe, "vbe"),
            (retinex_knobs, retinex, "retinex"),
        ] {
            if given && !switch {
                return Err(ToolError::new(
                    "invalid_argument",
                    format!(
                        "render_demo: {group} parameters need \"{group}\": true; without the \
                         switch the mastering tail never builds the stage and the knobs are inert"
                    ),
                ));
            }
        }
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 300, 5, 3600)?;
        let mut args = vec![
            wav.display().to_string(),
            "--out-dir".to_string(),
            out_dir.display().to_string(),
            "--format".to_string(),
            "wav".to_string(),
            "--quiet".to_string(),
        ];
        if let Some(path) = &profile {
            args.push("--profile-load".to_string());
            args.push(path.display().to_string());
        }
        if cuda {
            args.push("--cuda".to_string());
        }
        if let Some(value) = rate {
            args.push("--rate".to_string());
            args.push(value.to_string());
        }
        if force {
            args.push("--force".to_string());
        }
        let mut extra: Vec<String> = Vec::new();
        // Bare switches first, so the value-taking closure is the only later
        // writer and its mutable borrow ends at its last call.
        if upmix {
            extra.push("--upmix".to_string());
        }
        if upmix_no_stn_assist {
            extra.push("--upmix-no-stn-assist".to_string());
        }
        if upmix_no_lfe {
            extra.push("--upmix-no-lfe".to_string());
        }
        if no_limit {
            extra.push("--no-limit".to_string());
        }
        if limit {
            extra.push("--limit".to_string());
        }
        if dc_block {
            extra.push("--dc-block".to_string());
        }
        if plus_lfe_lf_trim {
            extra.push("--plus-lfe-lf-trim".to_string());
        }
        if no_lfe_lpf {
            extra.push("--no-lfe-lpf".to_string());
        }
        if plus_slepian {
            extra.push("--plus-slepian".to_string());
        }
        if plus_fdn {
            extra.push("--plus-fdn".to_string());
        }
        if plus_warped_decorr {
            extra.push("--plus-warped-decorr".to_string());
        }
        if exact_ntt {
            extra.push("--exact-ntt".to_string());
        }
        // Wave C bare switches.
        for (on, name) in [
            (xtc, "--xtc"),
            (xtc_stereo, "--xtc-stereo"),
            (input_ambisonic, "--input-ambisonic"),
            (masked_magls, "--masked-magls"),
            (vbass, "--vbass"),
            (detail, "--detail"),
            (unmask, "--unmask"),
            (vbe, "--vbe"),
            (retinex, "--retinex"),
            (no_metadata, "--no-metadata"),
            (cheby, "--cheby"),
            (sha256, "--sha256"),
            (json_output, "--json"),
        ] {
            if on {
                extra.push(name.to_string());
            }
        }
        // Wave C value-taking groups. The push helpers run before the `flag`
        // closure takes its mutable borrow of `extra`.
        push_choice_flags(
            arguments,
            &mut extra,
            &[
                ("depth", "--depth"),
                ("dither", "--dither"),
                ("resample_dither", "--resample-dither"),
                ("resample_depth", "--resample-depth"),
                ("ir_gtype", "--ir-gtype"),
                ("order", "--order"),
                ("cuda_precision", "--cuda-precision"),
                ("ambisonic_routing", "--ambisonic-routing"),
                ("assess", "--assess"),
            ],
        )?;
        push_path_flags(
            self,
            "render_demo",
            arguments,
            &mut extra,
            &[("ir", "--ir"), ("sofa", "--sofa")],
        )?;
        push_integer_flags(
            arguments,
            &mut extra,
            &[
                ("level", "--level"),
                ("stream", "--stream"),
                ("threads", "--threads"),
                ("block", "--block"),
                ("queue", "--queue"),
                ("ir_minp", "--ir-minp"),
                ("ir_maxp", "--ir-maxp"),
                ("vbe_harmonics", "--vbe-harmonics"),
            ],
        )?;
        push_number_flags(
            arguments,
            &mut extra,
            &[
                ("precision", "--precision"),
                ("ir_norm", "--ir-norm"),
                ("ir_wet", "--ir-wet"),
                ("ir_dry", "--ir-dry"),
                ("ir_length", "--ir-length"),
                ("xtc_span_deg", "--xtc-span-deg"),
                ("xtc_dist_m", "--xtc-dist-m"),
                ("xtc_reg_beta", "--xtc-reg-beta"),
                ("xtc_bass_hz", "--xtc-bass-hz"),
                ("sofa_itd_radius_mm", "--sofa-itd-radius-mm"),
                ("sofa_source_radius_mm", "--sofa-source-radius-mm"),
                ("vbass_cutoff", "--vbass-cutoff"),
                ("vbass_amount", "--vbass-amount"),
                ("vbass_gain", "--vbass-gain"),
                ("vbass_decay", "--vbass-decay"),
                ("vbass_punch", "--vbass-punch"),
                ("detail_intensity", "--detail-intensity"),
                ("detail_bias", "--detail-bias"),
                ("detail_transients", "--detail-transients"),
                ("detail_tilt", "--detail-tilt"),
                ("unmask_recover", "--unmask-recover"),
                ("unmask_tame", "--unmask-tame"),
                ("unmask_max_db", "--unmask-max-db"),
                ("unmask_bias", "--unmask-bias"),
                ("unmask_brighten", "--unmask-brighten"),
                ("vbe_freq", "--vbe-freq"),
                ("vbe_amount", "--vbe-amount"),
                ("vbe_original_bass", "--vbe-original-bass"),
                ("vbe_drive_db", "--vbe-drive-db"),
                ("vbe_decay", "--vbe-decay"),
                ("vbe_band_lo_oct", "--vbe-band-lo-oct"),
                ("vbe_band_hi_oct", "--vbe-band-hi-oct"),
                ("vbe_env_ms", "--vbe-env-ms"),
                ("vbe_comp_threshold_db", "--vbe-comp-threshold-db"),
                ("vbe_comp_ratio", "--vbe-comp-ratio"),
                ("vbe_comp_knee_db", "--vbe-comp-knee-db"),
                ("vbe_comp_attack_ms", "--vbe-comp-attack-ms"),
                ("vbe_comp_release_ms", "--vbe-comp-release-ms"),
                ("vbe_limit_db", "--vbe-limit-db"),
                ("vbe_output_db", "--vbe-output-db"),
                ("retinex_intensity", "--retinex-intensity"),
                ("retinex_bias", "--retinex-bias"),
                ("retinex_max_boost_db", "--retinex-max-boost-db"),
                ("retinex_detail_range_db", "--retinex-detail-range-db"),
                ("retinex_silence_gate_db", "--retinex-silence-gate-db"),
            ],
        )?;
        let mut flag = |name: &str, value: String| {
            extra.push(name.to_string());
            extra.push(value);
        };
        if let Some(value) = &room {
            flag("--room", value.clone());
        }
        if let Some(value) = &room_quality {
            flag("--room-quality", value.clone());
        }
        if let Some(path) = &room_json {
            flag("--room-json", path.display().to_string());
        }
        if let Some(value) = room_temp_c {
            flag("--room-temp-c", format!("{value}"));
        }
        if let Some(value) = room_rh {
            flag("--room-rh", format!("{value}"));
        }
        if let Some(value) = co2_ppm {
            flag("--co2-ppm", format!("{value}"));
        }
        if let Some(value) = room_pressure_kpa {
            flag("--room-pressure-kpa", format!("{value}"));
        }
        if let Some(value) = true_peak {
            flag("--true-peak", format!("{value}"));
        }
        if let Some(value) = setpoint {
            flag("--setpoint", format!("{value}"));
        }
        if let Some(value) = gain {
            flag("--gain", format!("{value}"));
        }
        if let Some(value) = ceiling {
            flag("--ceiling", format!("{value}"));
        }
        if let Some(value) = lookahead {
            flag("--lookahead", format!("{value}"));
        }
        if let Some(value) = attack {
            flag("--attack", format!("{value}"));
        }
        if let Some(value) = release {
            flag("--release", format!("{value}"));
        }
        if let Some(value) = &limit_style {
            flag("--limit-style", value.clone());
        }
        if let Some(value) = limit_ratio {
            flag("--limit-ratio", format!("{value}"));
        }
        if let Some(value) = limit_clip_db {
            flag("--limit-clip-db", format!("{value}"));
        }
        if let Some(value) = &upmix_mode {
            flag("--upmix-mode", value.clone());
        }
        if let Some(value) = &upmix_layout {
            flag("--upmix-layout", value.clone());
        }
        if let Some(value) = upmix_center {
            flag("--upmix-center", format!("{value}"));
        }
        if let Some(value) = upmix_surround {
            flag("--upmix-surround", format!("{value}"));
        }
        if let Some(value) = upmix_rear {
            flag("--upmix-rear", format!("{value}"));
        }
        if let Some(value) = upmix_tilt {
            flag("--upmix-tilt", format!("{value}"));
        }
        if let Some(value) = upmix_lfe_hz {
            flag("--upmix-lfe-hz", format!("{value}"));
        }
        if let Some(value) = upmix_decorr {
            flag("--upmix-decorr", format!("{value}"));
        }
        if let Some(value) = upmix_top_hpf {
            flag("--upmix-top-hpf", format!("{value}"));
        }
        if let Some(value) = upmix_top_lpf {
            flag("--upmix-top-lpf", format!("{value}"));
        }
        if let Some(value) = upmix_wide_pan {
            flag("--upmix-wide-pan", format!("{value}"));
        }
        if let Some(value) = link_transient {
            flag("--link-transient", format!("{value}"));
        }
        if let Some(value) = link_release {
            flag("--link-release", format!("{value}"));
        }
        if let Some(value) = &plus_profile {
            flag("--plus-profile", value.clone());
        }
        if let Some(value) = plus_width {
            flag("--plus-width", format!("{value}"));
        }
        if let Some(value) = plus_focus {
            flag("--plus-focus", format!("{value}"));
        }
        if let Some(value) = plus_surround {
            flag("--plus-surround", format!("{value}"));
        }
        if let Some(value) = plus_externalize {
            flag("--plus-externalize", format!("{value}"));
        }
        if let Some(value) = plus_bass_mono {
            flag("--plus-bass-mono", format!("{value}"));
        }
        if let Some(value) = plus_bass_trim {
            flag("--plus-bass-trim", format!("{value}"));
        }
        if let Some(value) = plus_decomb {
            flag("--plus-decomb", format!("{value}"));
        }
        if let Some(value) = plus_lfe_gain {
            flag("--plus-lfe-gain", format!("{value}"));
        }
        if let Some(value) = &plus_physics {
            flag("--plus-physics", value.clone());
        }
        if let Some(value) = plus_distance {
            flag("--plus-distance", format!("{value}"));
        }
        if let Some(value) = plus_head_radius {
            flag("--plus-head-radius", format!("{value}"));
        }
        if let Some(value) = plus_torso_height {
            flag("--plus-torso-height", format!("{value}"));
        }
        if let Some(value) = plus_pinna_shelf {
            flag("--plus-pinna-shelf", format!("{value}"));
        }
        if let Some(value) = plus_nupola {
            flag("--plus-nupola", value.to_string());
        }
        if let Some(value) = ear_canal_mm {
            flag("--ear-canal-mm", format!("{value}"));
        }
        // SABOTAGE (unit-only): drop every group flag, which the room,
        // mastering and upmix tests red.
        let dropped = sabotage_unit("ABRAS_SABOTAGE_MCP_RENDER_DROP_GROUPS");
        if !dropped {
            args.extend(extra.iter().cloned());
        }
        let mut progress = 0u64;
        let run = (self.runner)(&program, &args, timeout, &mut |line: &str| {
            if let Some(token) = progress_token {
                progress += 1;
                notify(&json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {
                        "progressToken": token,
                        "progress": progress,
                        "message": line,
                    },
                }));
            }
        })?;
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_RENDER_IGNORE_EXIT` accepts
        // a failed render, which the failed-render test reds.
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_RENDER_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                "render_demo: abras failed",
                run.detail(),
            ));
        }
        let outputs = rendered_outputs(&out_dir, &input_dir);
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_RENDER_ACCEPT_MISSING_OUTPUT`
        // accepts exit 0 with no file, which the output test reds.
        if outputs.is_empty() && !sabotage_unit("ABRAS_SABOTAGE_MCP_RENDER_ACCEPT_MISSING_OUTPUT") {
            return Err(ToolError::with_detail(
                "render_missing_output",
                format!(
                    "render_demo: abras exited 0 but wrote no WAV/FLAC under {}",
                    out_dir.display()
                ),
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "program": program.display().to_string(),
            "input": wav.display().to_string(),
            "out_dir": out_dir.display().to_string(),
            "profile": profile.as_ref().map(|path| path.display().to_string()),
            "cuda": cuda,
            "exit": run.status,
            "render_flags": if dropped { Vec::<String>::new() } else { extra },
            "outputs": outputs,
            "stdout_tail": tail_lines(&run.stdout, 20),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// `bridge`: drive the harletty/Omniphony decoder bridge verbs. `probe`
    /// reports the installed plugins and their codecs (`--bridge-probe`);
    /// `decode` writes `<stem>.bridge.wav` plus the OAMD sidecar per input;
    /// `render` pans OAMD objects onto `bridge_layout` (or the order-7 bus with
    /// `bridge_mode`) and writes `<stem>.bridge.<tag>.wav`. The write verbs
    /// require exit 0 and a discovered `.bridge.*.wav` under the output
    /// directory, so a silent no-op cannot report success.
    fn bridge(
        &self,
        arguments: &Value,
        progress_token: Option<&Value>,
        notify: &mut dyn FnMut(&Value),
    ) -> Result<Value, ToolError> {
        self.require_writes("bridge")?;
        reject_unknown_arguments(
            "bridge",
            arguments,
            &[
                "action",
                "input",
                "out",
                "bridge_path",
                "bridge_layout",
                "bridge_mode",
                "timeout_secs",
            ],
        )?;
        let action = arg_string(arguments, "action")?.ok_or_else(|| {
            ToolError::new(
                "invalid_argument",
                "bridge: action is required (probe, decode or render)",
            )
        })?;
        if !matches!(action.as_str(), "probe" | "decode" | "render") {
            return Err(ToolError::new(
                "invalid_argument",
                format!("bridge: action must be probe, decode or render (got {action:?})"),
            ));
        }
        let program = self.resolve_program("abras").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "bridge: no abras binary in the install prefix, target-v3/release or \
                 target/release; run setup_run first",
            )
        })?;
        let bridge_path = match arg_string(arguments, "bridge_path")? {
            Some(raw) => {
                if raw.is_empty() || raw.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        "bridge: bridge_path must be a non-empty path without NUL bytes",
                    ));
                }
                let path = PathBuf::from(&raw);
                let path = if path.is_absolute() {
                    path
                } else {
                    self.config.repo.join(path)
                };
                if !path.is_dir() {
                    return Err(ToolError::new(
                        "bridge_path_not_found",
                        format!(
                            "bridge: decoder-bridge directory does not exist: {}",
                            path.display()
                        ),
                    ));
                }
                Some(path)
            }
            None => None,
        };
        let input = self.arg_existing_path("bridge", arguments, "input")?;
        let bridge_layout = arg_choice(arguments, "bridge_layout")?;
        let bridge_mode = arg_choice(arguments, "bridge_mode")?;
        let out_dir = self.resolve_named_out(arguments, "out")?;
        if action == "probe" {
            if input.is_some() {
                return Err(ToolError::new(
                    "invalid_argument",
                    "bridge: probe lists plugins and takes no input; drop input or use decode",
                ));
            }
            if out_dir.is_some() {
                return Err(ToolError::new(
                    "invalid_argument",
                    "bridge: probe writes no file; drop out or use decode/render",
                ));
            }
        } else if input.is_none() {
            return Err(ToolError::new(
                "invalid_argument",
                format!("bridge: input is required for {action}"),
            ));
        }
        if action != "render" && (bridge_layout.is_some() || bridge_mode.is_some()) {
            return Err(ToolError::new(
                "invalid_argument",
                "bridge: bridge_layout and bridge_mode configure --bridge-render only; \
                 --bridge-decode writes the source channels unchanged",
            ));
        }
        let timeout = arg_timeout_secs(
            arguments,
            "timeout_secs",
            if action == "render" { 1800 } else { 600 },
            5,
            86_400,
        )?;
        if let Some(dir) = &out_dir
            && let Err(error) = std::fs::create_dir_all(dir)
        {
            return Err(ToolError::new(
                "write_failed",
                format!("bridge: create {}: {error}", dir.display()),
            ));
        }
        let verb = match action.as_str() {
            "probe" => "--bridge-probe",
            "decode" => "--bridge-decode",
            _ => "--bridge-render",
        };
        let mut args = vec![verb.to_string(), "--json".to_string()];
        if let Some(dir) = &bridge_path {
            args.push("--bridge-path".to_string());
            args.push(dir.display().to_string());
        }
        if let Some(value) = &bridge_layout {
            args.push("--bridge-layout".to_string());
            args.push(value.clone());
        }
        if let Some(value) = &bridge_mode {
            args.push("--bridge-mode".to_string());
            args.push(value.clone());
        }
        if let Some(path) = &input {
            args.push(path.display().to_string());
        }
        if let Some(dir) = &out_dir {
            args.push("--out-dir".to_string());
            args.push(dir.display().to_string());
        }
        let mut progress = 0u64;
        let run = (self.runner)(&program, &args, timeout, &mut |line: &str| {
            if let Some(token) = progress_token {
                progress += 1;
                notify(&json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {
                        "progressToken": token,
                        "progress": progress,
                        "message": line,
                    },
                }));
            }
        })?;
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_BRIDGE_IGNORE_EXIT` accepts
        // a failed verb, which the failed-bridge test reds.
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_BRIDGE_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                format!("bridge: abras {verb} failed"),
                run.detail(),
            ));
        }
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_BRIDGE_DROP_REPORTS` stops
        // parsing the CLI's JSON lines, which the report test reds.
        let reports: Vec<Value> = if sabotage_unit("ABRAS_SABOTAGE_MCP_BRIDGE_DROP_REPORTS") {
            Vec::new()
        } else {
            run.stdout
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
                .collect()
        };
        if action == "probe" {
            // `--bridge-probe --json` prints one pretty-printed object, but the
            // plugin host banners its loaded bridges on stdout first. Parse
            // from the first line that opens the object. A future CLI that
            // prints something else must not fail the tool, so an unparseable
            // report falls back to null plus the raw tail.
            let report: Value = run
                .stdout
                .lines()
                .position(|line| line.trim_start().starts_with('{'))
                .and_then(|start| {
                    let object = run
                        .stdout
                        .lines()
                        .skip(start)
                        .collect::<Vec<_>>()
                        .join("\n");
                    serde_json::from_str(object.trim()).ok()
                })
                .unwrap_or(Value::Null);
            return Ok(json!({
                "ok": true,
                "action": action,
                "program": program.display().to_string(),
                "bridge_path": bridge_path.as_ref().map(|path| path.display().to_string()),
                "exit": run.status,
                "report": report,
                "stdout_tail": tail_lines(&run.stdout, 40),
                "stderr_tail": tail_lines(&run.stderr, 20),
            }));
        }
        let scan_dir = out_dir
            .clone()
            .or_else(|| {
                input
                    .as_ref()
                    .and_then(|path| path.parent().map(Path::to_path_buf))
            })
            .unwrap_or_else(|| PathBuf::from("."));
        let skip = input.clone().unwrap_or_else(|| PathBuf::from("\0"));
        let artifacts: Vec<String> = rendered_outputs(&scan_dir, &skip)
            .into_iter()
            .filter(|path| {
                Path::new(path)
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().contains(".bridge."))
            })
            .collect();
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_BRIDGE_SKIP_ARTIFACT` accepts
        // exit 0 with no written bridge file, which the missing-artifact test reds.
        if artifacts.is_empty() && !sabotage_unit("ABRAS_SABOTAGE_MCP_BRIDGE_SKIP_ARTIFACT") {
            return Err(ToolError::with_detail(
                "export_missing_artifact",
                format!(
                    "bridge: abras {verb} exited 0 but wrote no .bridge.*.wav under {}",
                    scan_dir.display()
                ),
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "action": action,
            "program": program.display().to_string(),
            "bridge_path": bridge_path.as_ref().map(|path| path.display().to_string()),
            "input": input.as_ref().map(|path| path.display().to_string()),
            "out_dir": out_dir.as_ref().map(|path| path.display().to_string()),
            "exit": run.status,
            "args": args,
            "artifacts": artifacts,
            "reports": reports,
            "stdout_tail": tail_lines(&run.stdout, 40),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// `device_status`: read-only `abras --caps` and `abras --list-devices`.
    /// Both verbs print and exit; neither renders nor writes. A host with no
    /// output device reports `devices.succeeded: false` and the CLI's own text
    /// rather than failing the tool: the absence is the state being reported.
    fn device_status(&self) -> Result<Value, ToolError> {
        let program = self.resolve_program("abras").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "device_status: no abras binary in the install prefix, target-v3/release or \
                 target/release; run setup_run first",
            )
        })?;
        let timeout = std::time::Duration::from_secs(60);
        let caps = (self.runner)(&program, &["--caps".to_string()], timeout, &mut |_| {})?;
        let devices = (self.runner)(
            &program,
            &["--list-devices".to_string()],
            timeout,
            &mut |_| {},
        )?;
        Ok(json!({
            "ok": true,
            "program": program.display().to_string(),
            "caps": {
                "exit": caps.status,
                "succeeded": caps.success(),
                "text": caps.stdout,
                "stderr_tail": tail_lines(&caps.stderr, 20),
            },
            "devices": {
                "exit": devices.status,
                "succeeded": devices.success(),
                "text": devices.stdout,
                "stderr_tail": tail_lines(&devices.stderr, 20),
            },
        }))
    }

    /// `monitor_run`: play the generated demo tone (or a supplied file) through
    /// `--monitor` on a real output device. This makes sound, so it is a
    /// mutating tool behind `--enable-writes`. The child is killed at
    /// `timeout_secs` and that deadline is the contract: a killed child is
    /// reported as `timed_out: true`, not as a failure. A non-zero exit (no
    /// device, no monitor support) is a tool failure.
    fn monitor_run(&self, arguments: &Value) -> Result<Value, ToolError> {
        self.require_writes("monitor_run")?;
        reject_unknown_arguments(
            "monitor_run",
            arguments,
            &["input", "device", "out", "timeout_secs"],
        )?;
        let program = self.resolve_program("abras").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "monitor_run: no abras binary in the install prefix, target-v3/release or \
                 target/release; run setup_run first",
            )
        })?;
        let supplied = self.arg_existing_path("monitor_run", arguments, "input")?;
        let wav = match supplied {
            Some(path) => path,
            None => {
                let out_dir =
                    self.resolve_out_path(arguments, "out", || default_render_out(self))?;
                let input_dir = out_dir.join("in");
                if let Err(error) = std::fs::create_dir_all(&input_dir) {
                    return Err(ToolError::new(
                        "write_failed",
                        format!("monitor_run: create {}: {error}", input_dir.display()),
                    ));
                }
                let wav = input_dir.join("demo.wav");
                write_demo_wav(&wav)?;
                wav
            }
        };
        let device = arg_string(arguments, "device")?.unwrap_or_default();
        if device.contains('\0') {
            return Err(ToolError::new(
                "invalid_argument",
                "monitor_run: device must not contain NUL bytes",
            ));
        }
        let timeout = arg_timeout_secs(arguments, "timeout_secs", 30, 1, 3600)?;
        let mut args = vec![wav.display().to_string(), "--monitor".to_string()];
        if !device.is_empty() {
            args.push("--device".to_string());
            args.push(device.clone());
        }
        let run = (self.runner)(&program, &args, timeout, &mut |_| {});
        let run = match run {
            Ok(run) => run,
            // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_MONITOR_TIMEOUT_ERROR`
            // reports the expected deadline kill as a failure, which the
            // play-until-deadline test reds.
            Err(error)
                if error.code == "timeout"
                    && !sabotage_unit("ABRAS_SABOTAGE_MCP_MONITOR_TIMEOUT_ERROR") =>
            {
                return Ok(json!({
                    "ok": true,
                    "played": true,
                    "timed_out": true,
                    "program": program.display().to_string(),
                    "input": wav.display().to_string(),
                    "device": device,
                    "timeout_secs": timeout.as_secs(),
                    "exit": null,
                    "args": args,
                }));
            }
            Err(error) => return Err(error),
        };
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_MONITOR_IGNORE_EXIT` accepts
        // a failed playback, which the failed-monitor test reds.
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_MONITOR_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                "monitor_run: abras --monitor failed",
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "played": true,
            "timed_out": false,
            "program": program.display().to_string(),
            "input": wav.display().to_string(),
            "device": device,
            "timeout_secs": timeout.as_secs(),
            "exit": run.status,
            "args": args,
            "stdout_tail": tail_lines(&run.stdout, 20),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// `daemon_plan`: read-only `abras-pipewire --print-config`. Startup flags
    /// cannot be applied through `systemctl start` without rewriting the unit,
    /// so this tool renders the exact dry-run configuration text the daemon
    /// would use, with every startup flag (`--bundle`, layout/rate/quantum,
    /// node labels, room, head, XTC, unmask, tracking, limiter, assess).
    /// `--connect` is deliberately absent: it attaches to the live PipeWire
    /// graph, which `daemon_start` owns. A `.ply` head mesh is staged to a
    /// temporary `.obj` by the daemon's own dry-run path.
    fn daemon_plan(&self, arguments: &Value) -> Result<Value, ToolError> {
        reject_unknown_arguments(
            "daemon_plan",
            arguments,
            &[
                "bundle",
                "layout",
                "rate",
                "quantum",
                "node_name",
                "description",
                "target",
                "renderer",
                "profile",
                "room",
                "room_quality",
                "room_json",
                "sofa",
                "head_mesh",
                "sofa_itd_radius_mm",
                "sofa_source_radius_mm",
                "masked_magls",
                "tracking",
                "tracking_addr",
                "tracking_stale_ms",
                "idle_exit_secs",
                "ipc_socket",
                "limiter",
                "xtc",
                "xtc_span_deg",
                "xtc_dist_m",
                "xtc_reg_beta",
                "xtc_bass_hz",
                "unmask",
                "unmask_recover",
                "unmask_tame",
                "unmask_max_db",
                "unmask_bias",
                "unmask_brighten",
                "assess",
            ],
        )?;
        let program = self.resolve_program("abras-pipewire").ok_or_else(|| {
            ToolError::new(
                "not_built",
                "daemon_plan: no abras-pipewire binary in the install prefix, \
                 target-v3/release or target/release; run setup_run first",
            )
        })?;
        let timeout = std::time::Duration::from_secs(120);
        let mut args = vec!["--print-config".to_string()];
        push_path_flags(
            self,
            "daemon_plan",
            arguments,
            &mut args,
            &[
                ("bundle", "--bundle"),
                ("room_json", "--room-json"),
                ("sofa", "--sofa"),
                ("head_mesh", "--head-mesh"),
            ],
        )?;
        push_choice_flags(
            arguments,
            &mut args,
            &[
                ("layout", "--layout"),
                ("renderer", "--renderer"),
                ("profile", "--profile"),
                ("room", "--room"),
                ("room_quality", "--room-quality"),
                ("assess", "--assess"),
            ],
        )?;
        // String-valued flags with no shared helper: each is passed verbatim,
        // and every reviewer-visible label refuses NUL bytes.
        for (key, flag) in [
            ("node_name", "--node-name"),
            ("description", "--description"),
            ("target", "--target"),
            ("tracking_addr", "--tracking-addr"),
            ("ipc_socket", "--ipc-socket"),
        ] {
            if let Some(value) = arg_string(arguments, key)? {
                if value.contains('\0') {
                    return Err(ToolError::new(
                        "invalid_argument",
                        format!("daemon_plan: {key} must not contain NUL bytes"),
                    ));
                }
                args.push(flag.to_string());
                args.push(value);
            }
        }
        for (key, flag) in [
            ("masked_magls", "--masked-magls"),
            ("tracking", "--tracking"),
            ("limiter", "--limiter"),
            ("xtc", "--xtc"),
            ("unmask", "--unmask"),
        ] {
            if arg_bool(arguments, key)?.unwrap_or(false) {
                args.push(flag.to_string());
            }
        }
        push_integer_flags(
            arguments,
            &mut args,
            &[
                ("rate", "--rate"),
                ("quantum", "--quantum"),
                ("tracking_stale_ms", "--tracking-stale-ms"),
                ("idle_exit_secs", "--idle-exit-secs"),
            ],
        )?;
        push_number_flags(
            arguments,
            &mut args,
            &[
                ("sofa_itd_radius_mm", "--sofa-itd-radius-mm"),
                ("sofa_source_radius_mm", "--sofa-source-radius-mm"),
                ("xtc_span_deg", "--xtc-span-deg"),
                ("xtc_dist_m", "--xtc-dist-m"),
                ("xtc_reg_beta", "--xtc-reg-beta"),
                ("xtc_bass_hz", "--xtc-bass-hz"),
                ("unmask_recover", "--unmask-recover"),
                ("unmask_tame", "--unmask-tame"),
                ("unmask_max_db", "--unmask-max-db"),
                ("unmask_bias", "--unmask-bias"),
                ("unmask_brighten", "--unmask-brighten"),
            ],
        )?;
        let run = (self.runner)(&program, &args, timeout, &mut |_| {})?;
        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_DAEMON_PLAN_IGNORE_EXIT`
        // accepts a refused startup configuration, which the refusal test reds.
        if !run.success() && !sabotage_unit("ABRAS_SABOTAGE_MCP_DAEMON_PLAN_IGNORE_EXIT") {
            return Err(ToolError::with_detail(
                "command_failed",
                "daemon_plan: abras-pipewire --print-config failed",
                run.detail(),
            ));
        }
        Ok(json!({
            "ok": true,
            "program": program.display().to_string(),
            "args": args,
            "exit": run.status,
            // The dry run prints human-readable text, not JSON; the full text
            // is the deliverable, and `lines` is its measured size.
            "plan": run.stdout,
            "lines": run.stdout.lines().count(),
            "stderr_tail": tail_lines(&run.stderr, 20),
        }))
    }

    /// Every user-facing feature with a detect-only state. Nothing here
    /// executes a child: the state comes from files on disk, and each stage
    /// names the tool or delegate that performs the work. Settings defaults
    /// come from the easy-mode engine so the status, the plan and the CLI agree.
    fn feature_stages(&self) -> Value {
        fn stage(
            id: &str,
            title: &str,
            state: &str,
            tool: Option<&str>,
            detail: String,
            artifact: Option<PathBuf>,
        ) -> Value {
            json!({
                "id": id,
                "title": title,
                "state": state,
                "tool": tool,
                "detail": detail,
                "artifact": artifact.map(|path| path.display().to_string()),
            })
        }

        let repo = &self.config.repo;
        let prefix = &self.config.install_prefix;
        let installed = |name: &str| prefix.join(name).is_file();
        let built_file = |name: &str| {
            [
                repo.join("target-v3/release").join(name),
                repo.join("target/release").join(name),
            ]
            .into_iter()
            .find(|path| path.is_file())
        };
        let built = |name: &str| built_file(name).is_some();
        let installable = [
            "abras",
            "abras-scan",
            "abras-gui",
            "abras-pipewire",
            "abras-mcp",
        ];
        let buildable = [
            "abras",
            "abras-scan",
            "abras-gui",
            "abras-pipewire",
            "abras-mcp",
            "abras-verify",
        ];
        let built_count = buildable.iter().filter(|name| built(name)).count();
        let install_count = installable.iter().filter(|name| installed(name)).count();
        let verify_exit = std::fs::read_to_string(self.log_dir().join("verify.status"))
            .ok()
            .and_then(|text| parse_verify_status(&text));

        let defaults =
            abras_core::easy_mode::plan(&abras_core::easy_mode::Questionnaire::default());
        let (settings_json, hrtf_detail, room_detail, upmix_detail) = match &defaults {
            Ok(settings) => (
                json!({
                    "engine": "abras_core::easy_mode::plan(Questionnaire::default())",
                    "plus_profile": format!("{:?}", settings.plus_profile.value),
                    "hrtf_source": settings.hrtf_source.value.label(),
                    "room_preset": settings.room_preset.value.as_str(),
                    "renderer_chain": format!("{:?}", settings.renderer_chain.value),
                    "room_quality": settings.room_quality.value.as_str(),
                    "upmix_enabled": settings.upmix_enable.value,
                    "upmix_mode": format!("{:?}", settings.upmix_mode.value),
                    "upmix_layout": format!("{:?}", settings.upmix_layout.value),
                    "xtc_enabled": settings.xtc.value.enabled,
                }),
                format!(
                    "default source {}; personalize with profile_create --sofa or \
                     scan_run + profile_create",
                    settings.hrtf_source.value.label()
                ),
                format!(
                    "preset {} / chain {:?} / quality {} (delegated to the abras \
                     --room/--room-quality flags)",
                    settings.room_preset.value.as_str(),
                    settings.renderer_chain.value,
                    settings.room_quality.value.as_str()
                ),
                format!(
                    "{} -> mode {:?} on layout {:?} (delegated to the abras --upmix* flags)",
                    if settings.upmix_enable.value {
                        "enabled"
                    } else {
                        "disabled"
                    },
                    settings.upmix_mode.value,
                    settings.upmix_layout.value
                ),
            ),
            Err(error) => (
                json!({
                    "engine": "abras_core::easy_mode::plan(Questionnaire::default())",
                    "error": error.to_string(),
                }),
                "settings engine refused the defaults".to_string(),
                "settings engine refused the defaults".to_string(),
                "settings engine refused the defaults".to_string(),
            ),
        };

        let profile = self.profile_path();
        let unit = self.unit_path();
        let relay_vst3 = built_file("libabras_relay_vst3.so");
        let relay_clap = built_file("libabras_relay_clap.so");
        let has_nvidia = Path::new("/dev/nvidia0").exists() || Path::new("/dev/nvidiactl").exists();

        let mut stages: Vec<Value> = Vec::new();
        stages.push(stage(
            "build",
            "Workspace build",
            if built_count == buildable.len() {
                "done"
            } else if repo.join("Cargo.toml").is_file() {
                "ready"
            } else {
                "not-built"
            },
            Some("setup_run"),
            format!(
                "{built_count}/{} binaries in target-v3/release or target/release",
                buildable.len()
            ),
            None,
        ));
        stages.push(stage(
            "install",
            "Install the binaries",
            if install_count == installable.len() {
                "done"
            } else if built("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("setup_run"),
            format!(
                "{install_count}/{} binaries in {}",
                installable.len(),
                prefix.display()
            ),
            Some(prefix.clone()),
        ));
        stages.push(stage(
            "verify",
            "Verification harness",
            match verify_exit {
                Some(0) => "done",
                Some(_) => "failed",
                None if built("abras-verify") => "ready",
                None => "not-built",
            },
            Some("verify_status"),
            match verify_exit {
                Some(exit) => format!(
                    "last abras-verify --require-all exited {exit}; verify_status reports the \
                     per-group results"
                ),
                None => "no verify.status yet; setup_run runs the harness".to_string(),
            },
            Some(self.log_dir().join("verify.log")),
        ));
        stages.push(stage(
            "scan",
            "Photogrammetry scan (photo/DNG -> mesh)",
            "missing-input",
            Some("scan_run"),
            "no capture path in the server state; scan_run takes a photo/DNG capture \
             directory, is bounded by its deadline and forwards child output as progress"
                .to_string(),
            None,
        ));
        stages.push(stage(
            "profile",
            "Personalized profile bundle",
            if profile.as_ref().is_some_and(|path| path.is_file()) {
                "done"
            } else if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("profile_create"),
            match &profile {
                Some(path) if path.is_file() => {
                    format!("abras-profile/2 bundle at {}", path.display())
                }
                _ => "no bundle yet; profile_create writes one from a capture or an AES69 sofa"
                    .to_string(),
            },
            profile.clone(),
        ));
        stages.push(stage(
            "hrtf",
            "Personalized HRTF source",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("profile_create"),
            hrtf_detail,
            None,
        ));
        stages.push(stage(
            "room",
            "Room bake / presets",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("render_demo"),
            room_detail,
            None,
        ));
        stages.push(stage(
            "render",
            "Render through the installed abras binary",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("render_demo"),
            "render_demo writes a demo WAV and requires exit 0 plus a written output; \
             --profile-load is added when a bundle exists"
                .to_string(),
            None,
        ));
        stages.push(stage(
            "render_cuda",
            "GPU render (--cuda)",
            if !has_nvidia {
                "missing-input"
            } else if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("render_demo"),
            if has_nvidia {
                "NVIDIA device present; render_demo cuda:true refuses typed when the binary \
                 was built without --features cuda"
                    .to_string()
            } else {
                "no /dev/nvidia* device on this host".to_string()
            },
            None,
        ));
        stages.push(stage(
            "mastering",
            "Mastering",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            None,
            "delegated to the abras mastering flags; the verify group `mastering` gates it"
                .to_string(),
            None,
        ));
        stages.push(stage(
            "metering",
            "Metering / true peak",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            None,
            "delegated to the abras render report; the verify groups mastering/ballistic \
             gate the meters"
                .to_string(),
            None,
        ));
        stages.push(stage(
            "upmix",
            "Upmix",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            None,
            upmix_detail,
            None,
        ));
        stages.push(stage(
            "daemon",
            "PipeWire daemon / live playback",
            if systemd_user_unit_active("abras-pipewire.service").unwrap_or(false) {
                "done"
            } else if unit.as_ref().is_some_and(|path| path.is_file())
                || installed("abras-pipewire")
            {
                "ready"
            } else {
                "not-built"
            },
            Some("daemon_start"),
            match &unit {
                Some(path) => format!("unit {} (installed: {})", path.display(), path.is_file()),
                None => "cannot locate the user config directory".to_string(),
            },
            unit.clone(),
        ));
        stages.push(stage(
            "relay_vst3",
            "VST3/CLAP relay plugins",
            if relay_vst3.is_some() && relay_clap.is_some() {
                "done"
            } else {
                "not-built"
            },
            None,
            match (&relay_vst3, &relay_clap) {
                (Some(vst3), Some(clap)) => {
                    format!("{} and {}", vst3.display(), clap.display())
                }
                _ => "build with `cargo build -p abras-relay-vst3 -p abras-relay-clap`; the \
                      MCP server does not build crates"
                    .to_string(),
            },
            relay_vst3.clone(),
        ));
        stages.push(stage(
            "bridge",
            "Omniphony bridge probe",
            if installed("abras") {
                "ready"
            } else {
                "not-built"
            },
            Some("render_demo"),
            "delegated to `abras --bridge-probe`".to_string(),
            None,
        ));
        stages.push(stage(
            "wasapi",
            "Windows WASAPI daemon",
            if cfg!(windows) && installed("abras-wasapi-daemon") {
                "done"
            } else if cfg!(windows) && built("abras-wasapi-daemon") {
                "ready"
            } else {
                "not-built"
            },
            None,
            if cfg!(windows) {
                "Windows-only crate; build with `cargo build -p abras-wasapi`".to_string()
            } else {
                "Windows-only: not buildable on this host".to_string()
            },
            None,
        ));
        stages.push(stage(
            "android",
            "Android head-tracking client",
            if repo
                .join("crates/abras-track-android/app/build/outputs/apk")
                .is_dir()
            {
                "done"
            } else {
                "not-built"
            },
            None,
            "Gradle project under crates/abras-track-android; built with ./gradlew, not by \
             the MCP server"
                .to_string(),
            None,
        ));

        // SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_FEATURES_DROP` empties the
        // stage list, which the every-feature test reds.
        if sabotage_unit("ABRAS_SABOTAGE_MCP_FEATURES_DROP") {
            return json!({ "settings": settings_json, "stages": [] });
        }
        json!({ "settings": settings_json, "stages": stages })
    }

    fn setup_status(&self) -> Value {
        let repo = &self.config.repo;
        let repo_valid =
            repo.join("Cargo.toml").is_file() && repo.join("scripts/master-setup.sh").is_file();
        let manifest = std::fs::read_to_string(repo.join("Cargo.toml")).ok();
        let workspace_version = manifest.as_deref().and_then(workspace_version);
        let git_head = git_head(repo);
        let prefix = &self.config.install_prefix;
        let installable = [
            "abras",
            "abras-scan",
            "abras-gui",
            "abras-pipewire",
            "abras-mcp",
        ];
        let buildable = [
            "abras",
            "abras-scan",
            "abras-gui",
            "abras-pipewire",
            "abras-mcp",
            "abras-verify",
        ];
        let unit = self.unit_path();
        let log_dir = self.log_dir();
        let verify_log = log_dir.join("verify.log");
        let verify_exit = std::fs::read_to_string(log_dir.join("verify.status"))
            .ok()
            .and_then(|text| parse_verify_status(&text));
        let mut status = json!({
            "ok": true,
            "server": {
                "name": SERVER_NAME,
                "version": env!("CARGO_PKG_VERSION"),
                "latest_protocol": LATEST_PROTOCOL,
            },
            "writes_enabled": self.writes_enabled(),
            "repo": {
                "path": repo.display().to_string(),
                "valid": repo_valid,
                "workspace_version": workspace_version,
                "git_head": git_head,
            },
            "install_prefix": {
                "path": prefix.display().to_string(),
                "binaries": presence(prefix, &installable),
            },
            "build": {
                "target_v3": presence(&repo.join("target-v3/release"), &buildable),
                "target": presence(&repo.join("target/release"), &buildable),
            },
            "daemon": {
                "unit": unit.as_ref().map(|path| path.display().to_string()),
                "unit_installed": unit.as_ref().is_some_and(|path| path.is_file()),
                "unit_active": systemd_user_unit_active("abras-pipewire.service"),
                "pipewire_active": systemd_user_unit_active("pipewire.service"),
            },
            "verify": {
                "log": verify_log.display().to_string(),
                "log_exists": verify_log.is_file(),
                "exit": verify_exit,
            },
            "features": self.feature_stages(),
            "write_roots": write_roots(repo, prefix),
        });
        if sabotage("ABRAS_SABOTAGE_MCP_DROP_STATUS_FIELD")
            && let Some(repo_object) = status.get_mut("repo").and_then(Value::as_object_mut)
        {
            repo_object.remove("git_head");
        }
        status
    }
}

/// Test-only sabotage switches read from the environment.
///
/// Only an explicit affirmative (`1` or `true`) enables a switch; `0`, `false`,
/// an empty string, or an unset variable leaves the invariant in force. A gate
/// or profiling matrix that exports every flag as `0` must not perturb a run
/// (see the policy note in `abras-verify`'s `sabotage_flag_value`).
fn sabotage(name: &str) -> bool {
    sabotage_affirmative(std::env::var(name).ok().as_deref())
}

/// The affirmative-only decision, separated from the process environment so a
/// unit test can exercise it without writing `set_var`.
///
/// Writing the process environment is `unsafe` under edition 2024 semantics
/// because another thread may call `getenv` concurrently, and `cargo test`
/// runs tests in parallel in one process: a "single-threaded test setup"
/// SAFETY comment would be false. Production code here only ever reads the
/// environment, and the unit test calls this function directly.
fn sabotage_affirmative(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// A unit-test-only perturbation switch. The environment is read only in the
/// test build, so the shipped binary has no live knob (the argument string
/// remains as a literal). Integration hooks that a separate test process must
/// drive use [`sabotage`] instead.
#[cfg(test)]
fn sabotage_unit(name: &str) -> bool {
    sabotage(name)
}

#[cfg(not(test))]
fn sabotage_unit(_name: &str) -> bool {
    false
}

/// A tool execution failure. `code` is the stable machine-readable identifier;
/// `message` is human-readable; `detail` carries structured context.
///
/// Stable codes: `writes_disabled`, `script_missing`, `invalid_argument`,
/// `path_not_allowed`, `capture_not_found`, `verify_missing`, `unit_absent`,
/// `systemctl_missing`, `spawn_failed`, `command_failed`,
/// `control_unavailable`, `control_unsupported`, `control_protocol_error`,
/// `daemon_refused`, plus the daemon's own named codes passthrough
/// (`session_busy`, `latency_change_requires_reactivate`,
/// `rate_unsupported`, `unknown_room`, `unknown_head`, `not_negotiated`,
/// `protocol_error`).
#[derive(Debug)]
struct ToolError {
    code: &'static str,
    message: String,
    detail: Value,
}

impl ToolError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: Value::Null,
        }
    }

    fn with_detail(code: &'static str, message: impl Into<String>, detail: Value) -> Self {
        Self {
            code,
            message: message.into(),
            detail,
        }
    }

    fn value(&self) -> Value {
        let mut value = json!({ "ok": false, "code": self.code, "message": self.message });
        if !self.detail.is_null() {
            value["detail"] = self.detail.clone();
        }
        value
    }
}

#[derive(Debug)]
struct RunOutput {
    status: Option<i32>,
    stdout: String,
    stderr: String,
}

impl RunOutput {
    fn success(&self) -> bool {
        self.status == Some(0)
    }

    fn detail(&self) -> Value {
        json!({
            "exit": self.status,
            "stdout_tail": tail_lines(&self.stdout, 20),
            "stderr_tail": tail_lines(&self.stderr, 20),
        })
    }
}

fn run_program(program: &Path, args: &[String]) -> Result<RunOutput, ToolError> {
    run_program_with(program, args, &mut |_| {})
}

/// Spawn with piped stdio. `ETXTBSY` ("text file busy") is a transient race:
/// the kernel returns it when the executable was open for writing during
/// execve, which happens when a script is executed just after it was written.
/// Retry briefly instead of turning that into a tool failure.
fn spawn_child(program: &Path, args: &[String]) -> io::Result<std::process::Child> {
    let mut attempts = 0;
    loop {
        match Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Err(error) if error.kind() == io::ErrorKind::ExecutableFileBusy && attempts < 3 => {
                attempts += 1;
                std::thread::sleep(std::time::Duration::from_millis(10 * attempts));
            }
            result => return result,
        }
    }
}

/// Drain `reader` line by line into `collected`, calling `on_line` for every
/// line as it arrives. A read error is returned, never swallowed: reporting the
/// bytes read so far as the complete stdout lets a tool answer `ok` from a
/// truncated stream (a `ready:` marker that never arrived, a JSON body cut in
/// half).
///
/// SABOTAGE (env-gated, test-only): `ABRAS_SABOTAGE_MCP_IGNORE_READ_ERRORS`
/// breaks out and reports success, restoring the old silent truncation so the
/// read-error test can be shown red.
fn pump_stdout<R: BufRead>(
    mut reader: R,
    on_line: &mut dyn FnMut(&str),
    collected: &mut String,
) -> io::Result<()> {
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        match reader.read_until(b'\n', &mut buffer) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(error) => {
                if sabotage("ABRAS_SABOTAGE_MCP_IGNORE_READ_ERRORS") {
                    return Ok(());
                }
                return Err(error);
            }
        }
        let raw = String::from_utf8_lossy(&buffer);
        let line = raw.trim_end_matches(['\r', '\n']);
        on_line(line);
        collected.push_str(line);
        collected.push('\n');
    }
}

/// Run `program` and call `on_stdout` for every stdout line as it arrives.
/// The full stdout and stderr are still collected, so the caller's result
/// shape is unchanged; stderr is drained on its own thread so a chatty child
/// cannot block on a full pipe while stdout is being read.
fn run_program_with(
    program: &Path,
    args: &[String],
    on_stdout: &mut dyn FnMut(&str),
) -> Result<RunOutput, ToolError> {
    let mut child = spawn_child(program, args).map_err(|error| {
        ToolError::new("spawn_failed", format!("{}: {error}", program.display()))
    })?;
    let stderr = child.stderr.take().expect("stderr piped");
    let stderr_thread = std::thread::spawn(move || -> io::Result<Vec<u8>> {
        let mut buffer = Vec::new();
        let mut reader = stderr;
        reader.read_to_end(&mut buffer)?;
        Ok(buffer)
    });
    let stdout = child.stdout.take().expect("stdout piped");
    let mut collected = String::new();
    // A failed read still leaves the child writing into a pipe: the reader is
    // dropped here (closing it, so the child sees EPIPE), and the error is
    // reported after the child has been reaped rather than instead of reaping it.
    let pumped = pump_stdout(BufReader::new(stdout), on_stdout, &mut collected);
    let status = child.wait().map_err(|error| {
        ToolError::new("spawn_failed", format!("{}: {error}", program.display()))
    })?;
    let stderr = stderr_thread
        .join()
        .map_err(|_| {
            ToolError::new(
                "read_failed",
                format!(
                    "the stderr reader thread for {} panicked",
                    program.display()
                ),
            )
        })?
        .map_err(|error| {
            ToolError::new(
                "read_failed",
                format!("reading stderr of {}: {error}", program.display()),
            )
        })?;
    pumped.map_err(|error| {
        ToolError::new(
            "read_failed",
            format!("reading stdout of {}: {error}", program.display()),
        )
    })?;
    Ok(RunOutput {
        status: status.code(),
        stdout: collected,
        stderr: String::from_utf8_lossy(&stderr).to_string(),
    })
}

/// [`run_program_with`] under a wall-clock deadline. Stdout is drained on its
/// own thread and forwarded line by line; the deadline bounds both the wait
/// for output and the wait for exit. A child that overruns is killed and
/// reaped, and the call fails with the stable `timeout` code — never with a
/// partial success.
///
/// SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_RUNNER_IGNORE_DEADLINE` replaces
/// the deadline with an hour, which the deadline test reds.
fn run_program_with_deadline(
    program: &Path,
    args: &[String],
    timeout: std::time::Duration,
    on_stdout: &mut dyn FnMut(&str),
) -> Result<RunOutput, ToolError> {
    use std::sync::mpsc;
    let timeout = if sabotage_unit("ABRAS_SABOTAGE_MCP_RUNNER_IGNORE_DEADLINE") {
        std::time::Duration::from_secs(3600)
    } else {
        timeout
    };
    let started = std::time::Instant::now();
    let mut child = spawn_child(program, args).map_err(|error| {
        ToolError::new("spawn_failed", format!("{}: {error}", program.display()))
    })?;
    let stderr = child.stderr.take().expect("stderr piped");
    let stderr_thread = std::thread::spawn(move || -> io::Result<Vec<u8>> {
        let mut buffer = Vec::new();
        let mut reader = stderr;
        reader.read_to_end(&mut buffer)?;
        Ok(buffer)
    });
    let stdout = child.stdout.take().expect("stdout piped");
    let (sender, receiver) = mpsc::channel::<io::Result<Option<String>>>();
    let reader_thread = std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut buffer = Vec::new();
        loop {
            buffer.clear();
            match reader.read_until(b'\n', &mut buffer) {
                Ok(0) => {
                    let _ = sender.send(Ok(None));
                    return;
                }
                Ok(_) => {
                    let raw = String::from_utf8_lossy(&buffer);
                    let line = raw.trim_end_matches(['\r', '\n']).to_string();
                    if sender.send(Ok(Some(line))).is_err() {
                        return;
                    }
                }
                Err(error) => {
                    let _ = sender.send(Err(error));
                    return;
                }
            }
        }
    });

    let mut collected = String::new();
    let mut read_error: Option<io::Error> = None;
    let kill = |child: &mut std::process::Child| {
        let _ = child.kill();
        let _ = child.wait();
    };
    loop {
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            kill(&mut child);
            return Err(deadline_error(program, timeout, &collected));
        }
        match receiver.recv_timeout(remaining) {
            Ok(Ok(Some(line))) => {
                on_stdout(&line);
                collected.push_str(&line);
                collected.push('\n');
            }
            Ok(Ok(None)) => break,
            Ok(Err(error)) => {
                read_error = Some(error);
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                kill(&mut child);
                return Err(deadline_error(program, timeout, &collected));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= timeout {
                    kill(&mut child);
                    return Err(deadline_error(program, timeout, &collected));
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(error) => {
                return Err(ToolError::new(
                    "spawn_failed",
                    format!("{}: {error}", program.display()),
                ));
            }
        }
    };
    let _ = reader_thread.join();
    let stderr = stderr_thread
        .join()
        .map_err(|_| {
            ToolError::new(
                "read_failed",
                format!(
                    "the stderr reader thread for {} panicked",
                    program.display()
                ),
            )
        })?
        .map_err(|error| {
            ToolError::new(
                "read_failed",
                format!("reading stderr of {}: {error}", program.display()),
            )
        })?;
    if let Some(error) = read_error {
        return Err(ToolError::new(
            "read_failed",
            format!("reading stdout of {}: {error}", program.display()),
        ));
    }
    Ok(RunOutput {
        status: status.code(),
        stdout: collected,
        stderr: String::from_utf8_lossy(&stderr).to_string(),
    })
}

fn deadline_error(program: &Path, timeout: std::time::Duration, stdout: &str) -> ToolError {
    ToolError::with_detail(
        "timeout",
        format!(
            "{}: exceeded its {} s deadline and was killed",
            program.display(),
            timeout.as_secs_f64()
        ),
        json!({
            "timeout_secs": timeout.as_secs_f64(),
            "stdout_tail": tail_lines(stdout, 10),
        }),
    )
}

fn run_bash(script: &Path, args: &[String]) -> Result<RunOutput, ToolError> {
    run_bash_with(script, args, &mut |_| {})
}

fn run_bash_with(
    script: &Path,
    args: &[String],
    on_stdout: &mut dyn FnMut(&str),
) -> Result<RunOutput, ToolError> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push(script.display().to_string());
    argv.extend(args.iter().cloned());
    run_program_with(Path::new("bash"), &argv, on_stdout)
}

/// Map a `systemctl` spawn failure to the stable `systemctl_missing` code.
/// `spawn_failed` already prefixes the program name
/// (`systemctl: No such file or directory (os error 2)`), so the message is
/// passed through instead of becoming `systemctl: systemctl: ...`.
fn systemctl_error(error: ToolError) -> ToolError {
    if error.code == "spawn_failed" {
        ToolError::new("systemctl_missing", error.message)
    } else {
        error
    }
}

fn run_systemctl(args: &[String]) -> Result<RunOutput, ToolError> {
    run_program(Path::new("systemctl"), args).map_err(systemctl_error)
}

fn tail_lines(text: &str, count: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(count)..].join("\n")
}

/// Pick the scan front end from the capture's contents: a `.dng` at the top
/// level selects the DNG path, otherwise the burst-folder path.
///
/// SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_SCAN_DEFAULT_MODE` always answers
/// `burst`, which the auto-mode test reds.
fn detect_scan_mode(capture: &Path) -> &'static str {
    if sabotage_unit("ABRAS_SABOTAGE_MCP_SCAN_DEFAULT_MODE") {
        return "burst";
    }
    let has_dng = std::fs::read_dir(capture)
        .map(|entries| {
            entries.flatten().any(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("dng"))
            })
        })
        .unwrap_or(false);
    if has_dng { "dng" } else { "burst" }
}

fn stamp_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// `<cache>/abras-scans/<stamp>/head.obj`, or the repo's target directory when
/// no cache directory resolves. The first cache component starts with
/// `abras-`, so the path passes the write allowlist.
fn default_scan_out(server: &Server) -> PathBuf {
    cache_dir()
        .unwrap_or_else(|| server.config.repo.join("target"))
        .join(format!("abras-scans/{}/head.obj", stamp_now()))
}

/// `<cache>/abras-render-demo/<stamp>`, with the same fallback and allowlist
/// property as [`default_scan_out`].
fn default_render_out(server: &Server) -> PathBuf {
    cache_dir()
        .unwrap_or_else(|| server.config.repo.join("target"))
        .join(format!("abras-render-demo/{}", stamp_now()))
}

/// `<cache>/abras-exports/<stamp>/<file>`, with the same fallback and
/// allowlist property as [`default_scan_out`].
fn default_export_out(server: &Server, file: &str) -> PathBuf {
    cache_dir()
        .unwrap_or_else(|| server.config.repo.join("target"))
        .join(format!("abras-exports/{}/{}", stamp_now(), file))
}

/// `<stem><suffix>` beside `source`, the naming contract the CLI's bake
/// actions use for their companion outputs.
fn beside_stem(source: &Path, suffix: &str) -> PathBuf {
    let stem = source
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "head".to_string());
    source.with_file_name(format!("{stem}{suffix}"))
}

/// A deterministic 0.25 s 48 kHz stereo PCM16 WAV: 440 Hz left, 554.37 Hz
/// right at -12 dBFS. Written by `render_demo` so the acceptance path needs no
/// external fixture; the two tones make a channel swap audible.
fn write_demo_wav(path: &Path) -> Result<(), ToolError> {
    const SAMPLE_RATE: u32 = 48_000;
    const FRAMES: u32 = 12_000;
    const CHANNELS: u16 = 2;
    const BITS: u16 = 16;
    let block_align = CHANNELS * BITS.div_ceil(8);
    let byte_rate = SAMPLE_RATE * u32::from(block_align);
    let data_bytes = FRAMES * u32::from(block_align);
    let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&CHANNELS.to_le_bytes());
    bytes.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&BITS.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    let scale = f64::from(i16::MAX) * 0.25;
    for frame in 0..FRAMES {
        let t = f64::from(frame) / f64::from(SAMPLE_RATE);
        let left = (scale * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16;
        let right = (scale * (2.0 * std::f64::consts::PI * 554.37 * t).sin()) as i16;
        bytes.extend_from_slice(&left.to_le_bytes());
        bytes.extend_from_slice(&right.to_le_bytes());
    }
    if let Some(parent) = path.parent()
        && let Err(error) = std::fs::create_dir_all(parent)
    {
        return Err(ToolError::new(
            "write_failed",
            format!("create {}: {error}", parent.display()),
        ));
    }
    std::fs::write(path, bytes).map_err(|error| {
        ToolError::new(
            "write_failed",
            format!("write demo WAV {}: {error}", path.display()),
        )
    })
}

/// WAV/FLAC files under `dir`, recursively. `abras` mirrors an input file's path
/// relative to its working directory into `--out-dir`, so a demo input that sits
/// under the server's working directory renders to
/// `dir/<mirrored input path>/demo.wav` and not to `dir/demo.wav`; a
/// top-level-only scan would report that successful render as a missing output.
/// The `skip` subtree holds the demo input and is never a render product.
/// Symlinked directories are not descended into (`file_type` is the link
/// itself), which bounds the walk.
fn rendered_outputs(dir: &Path, skip: &Path) -> Vec<String> {
    fn walk(dir: &Path, skip: &Path, depth: u32, max_depth: u32, files: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path == skip {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() {
                if depth < max_depth {
                    walk(&path, skip, depth + 1, max_depth, files);
                }
            } else if path.is_file()
                && path.extension().is_some_and(|extension| {
                    extension.eq_ignore_ascii_case("wav") || extension.eq_ignore_ascii_case("flac")
                })
            {
                files.push(path.display().to_string());
            }
        }
    }
    // SABOTAGE (unit-only): scan only the top level, which the mirrored-output
    // test reds.
    let max_depth = if sabotage_unit("ABRAS_SABOTAGE_MCP_RENDER_TOP_LEVEL_ONLY") {
        0
    } else {
        16
    };
    let mut files = Vec::new();
    walk(dir, skip, 0, max_depth, &mut files);
    files.sort();
    files
}

/// MCP progress tokens are a string or an integer (progress utility). Any
/// other JSON type is treated as absent: the request already violates the
/// utility's rules, and a receiver MAY choose not to send progress.
fn progress_token(params: &Value) -> Option<Value> {
    if sabotage("ABRAS_SABOTAGE_MCP_DROP_PROGRESS_TOKEN") {
        return None;
    }
    let token = params.get("_meta")?.get("progressToken")?;
    match token {
        Value::String(_) => Some(token.clone()),
        Value::Number(number) if number.is_i64() || number.is_u64() => Some(token.clone()),
        _ => None,
    }
}

fn arg_string(arguments: &Value, key: &str) -> Result<Option<String>, ToolError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(ToolError::new(
            "invalid_argument",
            format!("{key} must be a string"),
        )),
    }
}

/// One required numeric argument. JSON has no NaN/Inf, so a parsed number is
/// finite; the finite check still runs in `XtcSpec::validate` for callers that
/// construct a spec in code.
fn required_number(arguments: &Value, key: &str, tool: &str) -> Result<f64, ToolError> {
    match arguments.get(key) {
        Some(Value::Number(number)) => number.as_f64().ok_or_else(|| {
            ToolError::new(
                "invalid_argument",
                format!("{tool}: `{key}` must be a finite number"),
            )
        }),
        Some(_) => Err(ToolError::new(
            "invalid_argument",
            format!("{tool}: `{key}` must be a number"),
        )),
        None => Err(ToolError::new(
            "invalid_argument",
            format!("{tool}: `{key}` is required (set_xtc is a four-value document)"),
        )),
    }
}

fn arg_bool(arguments: &Value, key: &str) -> Result<Option<bool>, ToolError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(ToolError::new(
            "invalid_argument",
            format!("{key} must be a boolean"),
        )),
    }
}

/// A whole-second child deadline, clamped to `[minimum, maximum]` by refusal,
/// never by silently substituting a different number. JSON `60.5` is refused:
/// the client must send whole seconds.
/// An optional JSON number for a CLI flag that takes a dB/Hz/ms value. The
/// range and finiteness checks stay in the CLI (its parser prints the
/// rejection); this only guarantees a number and not a bool or a string.
fn arg_number(arguments: &Value, key: &str) -> Result<Option<f64>, ToolError> {
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| ToolError::new("invalid_argument", format!("{key} must be a number"))),
        Some(_) => Err(ToolError::new(
            "invalid_argument",
            format!("{key} must be a number"),
        )),
    }
}

/// An optional JSON whole number for a CLI flag whose parser takes an integer
/// (`--true-peak 4`, `--limit-ratio 8`). `4.0` is a whole number; `4.5` is
/// refused here rather than by the child.
fn arg_integer(arguments: &Value, key: &str) -> Result<Option<i64>, ToolError> {
    let whole = || ToolError::new("invalid_argument", format!("{key} must be a whole number"));
    match arguments.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_i64() {
                return Ok(Some(value));
            }
            match number.as_f64() {
                Some(value) if value.fract() == 0.0 && value.abs() <= i64::MAX as f64 => {
                    Ok(Some(value as i64))
                }
                _ => Err(whole()),
            }
        }
        Some(_) => Err(whole()),
    }
}

/// An optional enum/preset argument. The value is deliberately not matched
/// against the CLI's alias tables: the child's parser is the single authority
/// and its rejection text is surfaced. The guards keep the token from being
/// read as a flag (`-x`) and from ending the argument at a NUL byte.
fn arg_choice(arguments: &Value, key: &str) -> Result<Option<String>, ToolError> {
    let Some(value) = arg_string(arguments, key)? else {
        return Ok(None);
    };
    if value.is_empty() || value.starts_with('-') || value.contains('\0') {
        return Err(ToolError::new(
            "invalid_argument",
            format!("{key} must be a non-empty value that does not start with '-'"),
        ));
    }
    Ok(Some(value))
}

fn arg_timeout_secs(
    arguments: &Value,
    key: &str,
    default: u64,
    minimum: u64,
    maximum: u64,
) -> Result<std::time::Duration, ToolError> {
    let seconds = match arguments.get(key) {
        None | Some(Value::Null) => default,
        Some(Value::Number(number)) => number.as_u64().ok_or_else(|| {
            ToolError::new(
                "invalid_argument",
                format!("{key} must be a whole number of seconds"),
            )
        })?,
        Some(_) => {
            return Err(ToolError::new(
                "invalid_argument",
                format!("{key} must be a whole number of seconds"),
            ));
        }
    };
    if !(minimum..=maximum).contains(&seconds) {
        return Err(ToolError::new(
            "invalid_argument",
            format!("{key} must be {minimum}..={maximum} seconds (got {seconds})"),
        ));
    }
    Ok(std::time::Duration::from_secs(seconds))
}

/// Append `--flag value` for every optional numeric argument present, in the
/// order the spec lists. The CLI owns every range and finiteness check.
fn push_number_flags(
    arguments: &Value,
    args: &mut Vec<String>,
    spec: &[(&str, &str)],
) -> Result<(), ToolError> {
    for (key, flag) in spec {
        if let Some(value) = arg_number(arguments, key)? {
            args.push((*flag).to_string());
            args.push(value.to_string());
        }
    }
    Ok(())
}

/// Append `--flag value` for every optional whole-number argument present.
fn push_integer_flags(
    arguments: &Value,
    args: &mut Vec<String>,
    spec: &[(&str, &str)],
) -> Result<(), ToolError> {
    for (key, flag) in spec {
        if let Some(value) = arg_integer(arguments, key)? {
            args.push((*flag).to_string());
            args.push(value.to_string());
        }
    }
    Ok(())
}

/// Append `--flag value` for every optional enum/preset argument present.
fn push_choice_flags(
    arguments: &Value,
    args: &mut Vec<String>,
    spec: &[(&str, &str)],
) -> Result<(), ToolError> {
    for (key, flag) in spec {
        if let Some(value) = arg_choice(arguments, key)? {
            args.push((*flag).to_string());
            args.push(value);
        }
    }
    Ok(())
}

/// Append `--flag path` for every optional existing-file argument present.
fn push_path_flags(
    server: &Server,
    tool: &str,
    arguments: &Value,
    args: &mut Vec<String>,
    spec: &[(&str, &str)],
) -> Result<(), ToolError> {
    for (key, flag) in spec {
        if let Some(path) = server.arg_existing_path(tool, arguments, key)? {
            args.push((*flag).to_string());
            args.push(path.display().to_string());
        }
    }
    Ok(())
}

/// Map one transport/protocol failure onto the MCP tool error surface. A
/// daemon refusal keeps its named code verbatim (`session_busy`,
/// `latency_change_requires_reactivate`, ...); an unrecognized future code is
/// `daemon_refused` with the original string in `detail.daemon_code`.
fn protocol_tool_error(socket: &Path, error: mcp_protocol::ProtocolError) -> ToolError {
    use mcp_protocol::ProtocolError as P;
    match error {
        P::Refused { code, message } => {
            let tool_code = if sabotage("ABRAS_SABOTAGE_MCP_SET_XTC_DROP_CODE") {
                "daemon_refused"
            } else {
                code.as_ref().map_or("daemon_refused", daemon_tool_code)
            };
            ToolError::with_detail(
                tool_code,
                message,
                json!({
                    "socket": socket.display().to_string(),
                    "daemon_code": code.as_ref().map(mcp_protocol::DaemonErrorCode::as_str),
                }),
            )
        }
        P::InvalidSpec(detail) => {
            ToolError::new("invalid_argument", format!("daemon_set_xtc: {detail}"))
        }
        P::Io(error) => ToolError::with_detail(
            "control_unavailable",
            format!("control socket {}: {error}", socket.display()),
            json!({ "socket": socket.display().to_string() }),
        ),
        other => ToolError::with_detail(
            "control_protocol_error",
            format!("control socket {}: {other}", socket.display()),
            json!({ "socket": socket.display().to_string() }),
        ),
    }
}

/// A `&'static str` for the tool error code. Only named codes can be static;
/// `Unknown` is reported as `daemon_refused` with the wire string in `detail`.
fn daemon_tool_code(code: &mcp_protocol::DaemonErrorCode) -> &'static str {
    use mcp_protocol::DaemonErrorCode as C;
    match code {
        C::RateUnsupported => "rate_unsupported",
        C::UnknownRoom => "unknown_room",
        C::UnknownHead => "unknown_head",
        C::SessionBusy => "session_busy",
        C::NotNegotiated => "not_negotiated",
        C::LatencyChangeRequiresReactivate => "latency_change_requires_reactivate",
        C::ProtocolError => "protocol_error",
        C::Unknown(_) => "daemon_refused",
    }
}

/// The `daemon_status` result. `detail` is set for an absent/unreachable host
/// (a state, never a tool failure); a malformed reply is raised by the caller.
fn status_value(
    socket: Option<&Path>,
    socket_exists: bool,
    connected: bool,
    unit: Value,
    snapshot: Option<&mcp_protocol::DaemonSnapshot>,
    detail: Option<String>,
) -> Value {
    let xtc = match snapshot.and_then(|snapshot| snapshot.xtc) {
        Some(telemetry) if !sabotage("ABRAS_SABOTAGE_MCP_STATUS_DROP_XTC") => telemetry.to_value(),
        _ => Value::Null,
    };
    json!({
        "ok": true,
        "socket": socket.map(|path| path.display().to_string()),
        "socket_exists": socket_exists,
        "connected": connected,
        "unit": unit,
        "state": snapshot.map(|snapshot| snapshot.raw.clone()),
        "lifecycle": snapshot.map(lifecycle_value),
        "xtc": xtc,
        "detail": detail,
    })
}

/// The lease/idle dimensions the v1 snapshot actually carries. `idle_exit` and
/// `relay_session` are null because the daemon does not publish them: null is
/// "not published", never "false", and the tool does not guess whether the
/// idle reaper or a relay session keeps the host alive.
fn lifecycle_value(snapshot: &mcp_protocol::DaemonSnapshot) -> Value {
    json!({
        "idle_exit": Value::Null,
        "relay_session": Value::Null,
        "playback_state": snapshot.playback_state,
        "capture_state": snapshot.capture_state,
        "playback_connected": snapshot.playback_connected(),
        "capture_connected": snapshot.capture_connected(),
        "blocks": snapshot.blocks,
        "sample_rate": snapshot.sample_rate,
        "latency_samples": snapshot.latency_samples,
    })
}

/// Enforce the advertised `inputSchema.additionalProperties = false`. A key
/// the tool does not know is refused instead of silently dropped, so a client
/// cannot believe it changed a setting the server never read.
fn reject_unknown_arguments(
    tool: &str,
    arguments: &Value,
    allowed: &[&str],
) -> Result<(), ToolError> {
    let Some(object) = arguments.as_object() else {
        return Err(ToolError::new(
            "invalid_argument",
            format!("{tool}: arguments must be an object"),
        ));
    };
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ToolError::new(
                "invalid_argument",
                format!("{tool}: unknown argument: {key}"),
            ));
        }
    }
    Ok(())
}

fn validate_layout(tool: &str, layout: &str) -> Result<(), ToolError> {
    // First character alphanumeric: a leading '-' could be read as an option
    // downstream, and the value is also written into a systemd unit's
    // ExecStart line. No real layout name approaches the length cap.
    let mut characters = layout.chars();
    let valid = layout.len() <= 64
        && characters
            .next()
            .is_some_and(|first| first.is_ascii_alphanumeric())
        && characters.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-')
        });
    if valid {
        Ok(())
    } else {
        Err(ToolError::new(
            "invalid_argument",
            format!("{tool}: invalid layout name: {layout:?}"),
        ))
    }
}

/// The revisions this process advertises. Batch-era revisions (2024-11-05,
/// 2025-03-26) are not advertised because their batch-receive requirement is
/// not implemented; those clients negotiate LATEST instead.
fn advertised_protocols() -> &'static [&'static str] {
    if sabotage("ABRAS_SABOTAGE_MCP_ADVERTISE_BATCH_ERA") {
        return &["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
    }
    IMPLEMENTED_PROTOCOLS
}

fn negotiate_protocol(requested: &str) -> &'static str {
    if sabotage("ABRAS_SABOTAGE_MCP_VERSION_ECHO") {
        return "2024-11-05";
    }
    advertised_protocols()
        .iter()
        .find(|version| **version == requested)
        .copied()
        .unwrap_or(LATEST_PROTOCOL)
}

/// Tool annotations. `destructive`/`idempotent` are claims about the tool's
/// effect (schema `ToolAnnotations`): a rerun of setup_run/profile_create
/// replaces files and leaves a new `*.pre-<stamp>.bak`, so they are
/// destructive and not strictly idempotent.
fn annotations(read_only: bool, destructive: bool, idempotent: bool, open_world: bool) -> Value {
    if sabotage("ABRAS_SABOTAGE_MCP_STALE_HINTS") {
        // Pre-audit values: everything additive and idempotent.
        return json!({
            "readOnlyHint": read_only,
            "destructiveHint": false,
            "idempotentHint": true,
            "openWorldHint": open_world,
        });
    }
    json!({
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": open_world,
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "setup_status",
            "title": "ABRAS setup status",
            "description": "Read-only report: repo HEAD and version, built and installed \
                            binaries, daemon unit/session state, and the last master-setup \
                            verification result.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(true, false, true, false),
        },
        {
            "name": "setup_plan",
            "title": "Plan the master setup",
            "description": "Read-only: runs scripts/master-setup.sh --dry-run and returns the \
                            exact commands the setup would execute. Touches nothing.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(true, false, true, false),
        },
        {
            "name": "setup_run",
            "title": "Run the master setup",
            "description": "Build, verify, install, write the daemon unit and first-run \
                            profile, then start the daemon. Refused unless the server was \
                            started with --enable-writes. Replaced files are backed up as \
                            <name>.pre-<stamp>.bak. capture, when given, must be a directory \
                            under the repo, the install prefix or <cache>/abras-*.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "cuda": { "type": "string", "enum": ["auto", "on", "off"] },
                    "capture": { "type": "string" },
                    "layout": { "type": "string" },
                },
            },
            "annotations": annotations(false, true, false, true),
        },
        {
            "name": "scan_run",
            "title": "Run a photogrammetry scan",
            "description": "Runs the installed abras-scan and writes the head/pinna .obj mesh \
                            (or the ranked HUTUBS SOFA sets). Refused unless the server was \
                            started with --enable-writes. Three input shapes: capture (a \
                            photo/DNG directory; mode auto picks dng when its top level holds a \
                            .dng, else burst), the ear-graft pair left_burst/right_burst (a v7.0 \
                            RAW10 burst per ear, with the three head_*_mm HUTUBS dimensions and \
                            either both landmark seed files or auto_landmarks), or match_hutubs \
                            alone (rank listeners; no capture). capture and the burst pair are \
                            exclusive, as the CLI's own flags are. A run that writes a file must \
                            leave it on disk: the SOFA when sofa_out/sofa_out_dir is given, else \
                            the mesh at out. capture and out must be under the repo, the install \
                            prefix or <cache>/abras-*. The child runs under timeout_secs \
                            (5..=86400, default 3600) and is killed at the deadline; with \
                            params._meta.progressToken every stdout line is forwarded as \
                            notifications/progress.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "capture": {
                        "type": "string",
                        "description": "Photo/DNG capture directory.",
                    },
                    "out": {
                        "type": "string",
                        "description": "Output .obj mesh path; defaults to \
                                        <cache>/abras-scans/<stamp>/head.obj.",
                    },
                    "mode": { "type": "string", "enum": ["auto", "burst", "dng"] },
                    "cuda": { "type": "boolean" },
                    "ref_opcodes": {
                        "type": "string",
                        "description": "Optional factory optical calibration profile \
                                        (`abras-scan --ref-opcodes`).",
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 86400,
                    },
                    "left_burst": {
                        "type": "string",
                        "description": "Left ear's v7.0 RAW10 burst directory (ear graft).",
                    },
                    "right_burst": {
                        "type": "string",
                        "description": "Right ear's v7.0 RAW10 burst directory (ear graft).",
                    },
                    "left_landmarks": {
                        "type": "string",
                        "description": "Left ear's frame-0 landmark seed JSON.",
                    },
                    "right_landmarks": {
                        "type": "string",
                        "description": "Right ear's frame-0 landmark seed JSON.",
                    },
                    "auto_landmarks": {
                        "type": "boolean",
                        "description": "Propose the pinna UVs from each burst instead of the \
                                        manual seed files.",
                    },
                    "head_width_mm": { "type": "number" },
                    "head_height_mm": { "type": "number" },
                    "head_depth_mm": { "type": "number" },
                    "anchor": {
                        "type": "string",
                        "enum": ["russian-card", "russian-card-vertical", "us-card",
                                 "us-card-vertical", "eu-card", "eu-card-vertical",
                                 "apriltag3", "charuco"],
                    },
                    "anchor_mm": { "type": "number" },
                    "card_corners": {
                        "type": "string",
                        "description": "Four coarse TL,TR,BR,BL clicks as \
                                        x0,y0,x1,y1,x2,y2,x3,y3.",
                    },
                    "match_hutubs": { "type": "boolean" },
                    "hutubs_csv": {
                        "type": "string",
                        "description": "HUTUBS AnthropometricMeasures.csv path.",
                    },
                    "head_circ_cm": { "type": "number" },
                    "head_width_cm": { "type": "number" },
                    "sofa_out": {
                        "type": "string",
                        "description": "Write the top-1 ranked HUTUBS subject's SOFA here.",
                    },
                    "sofa_out_dir": {
                        "type": "string",
                        "description": "Write the top-k ranked HUTUBS subjects' SOFAs here.",
                    },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 96 },
                    "max_edge_mm": { "type": "number" },
                    "remesh_max_faces": { "type": "integer" },
                    "grid_res": { "type": "integer", "minimum": 10, "maximum": 192 },
                    "cuda_precision": {
                        "type": "string",
                        "enum": ["auto", "nvfp4", "fp4", "nvfp4-e2m1", "e2m1", "fp8",
                                 "fp8-e4m3", "e4m3", "int8", "s8", "fp16"],
                    },
                    "room_temp_c": { "type": "number" },
                    "room_rh": { "type": "number" },
                    "co2_ppm": { "type": "number" },
                    "room_pressure_kpa": { "type": "number" },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "render_demo",
            "title": "Render a demo through the installed abras binary",
            "description": "Writes a 0.25 s stereo 48 kHz WAV, renders it with the installed \
                            abras binary (or the in-tree release build) and requires exit 0 \
                            and a written WAV/FLAC. Refused unless the server was started with \
                            --enable-writes. profile, when given, must exist and is passed as \
                            --profile-load; without it the installed bundle is used when one \
                            exists. The child runs under timeout_secs (5..=3600, default 300) \
                            and is killed at the deadline. Three optional flag groups are \
                            forwarded verbatim to the CLI: room (--room/--room-quality/\
                            --room-json + atmosphere), mastering (--true-peak/--setpoint/\
                            --gain/--ceiling/--lookahead/--attack/--release/--limit-*) and \
                            upmix (--upmix/--upmix-mode/--upmix-layout/--upmix-no-stn-assist/\
                            --upmix-center/--upmix-surround/--upmix-rear/--upmix-tilt). Values \
                            are range-checked and unknown names are refused by the CLI itself, \
                            whose stderr is returned in the error detail. setpoint conflicts \
                            with gain/ceiling, and upmix knobs require upmix:true. Any room \
                            parameter suppresses the default profile bundle (a loaded bundle \
                            is authoritative for the room it states and would refuse the \
                            flag); an explicit profile is still loaded and its refusal is \
                            surfaced. Wave C adds five more groups, all forwarded verbatim: XTC \
                            (--xtc or --xtc-stereo plus --xtc-span-deg/--xtc-dist-m/\
                            --xtc-reg-beta/--xtc-bass-hz), ambisonic bus (--input-ambisonic + \
                            --ambisonic-routing), measured head (--sofa/--sofa-itd-radius-mm/\
                            --sofa-source-radius-mm/--masked-magls), mastering-tail enhancement \
                            (--vbass*, --detail*, --unmask*, --vbe*, --retinex*, --assess) and \
                            conversion (--depth/--dither/--ir*/--order/--rate/--sha256/--json). \
                            A knob group requires its switch, masked_magls requires sofa, \
                            ambisonic_routing requires input_ambisonic, and the two XTC modes \
                            are exclusive. input renders an existing file instead of the \
                            generated tone.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "profile": {
                        "type": "string",
                        "description": "Profile bundle to load with --profile-load.",
                    },
                    "out": {
                        "type": "string",
                        "description": "Output directory; defaults to \
                                        <cache>/abras-render-demo/<stamp>.",
                    },
                    "cuda": { "type": "boolean" },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 3600,
                    },
                    "room": {
                        "type": "string",
                        "description": "Room preset for --room; aliases and unknown names are \
                                        decided by the CLI, whose rejection text is surfaced.",
                    },
                    "room_quality": {
                        "type": "string",
                        "enum": ["preview", "production"],
                    },
                    "room_json": {
                        "type": "string",
                        "description": "Custom room JSON path for --room-json; must exist.",
                    },
                    "room_temp_c": { "type": "number" },
                    "room_rh": { "type": "number" },
                    "co2_ppm": { "type": "number" },
                    "room_pressure_kpa": { "type": "number" },
                    "true_peak": {
                        "type": "integer",
                        "description": "--true-peak over-sampling ratio (the CLI accepts 2, 4, \
                                        8, 16, 32).",
                    },
                    "setpoint": { "type": "number" },
                    "gain": { "type": "number" },
                    "ceiling": { "type": "number" },
                    "lookahead": { "type": "number" },
                    "attack": { "type": "number" },
                    "release": { "type": "number" },
                    "limit_style": {
                        "type": "string",
                        "enum": ["transparent", "punchy"],
                    },
                    "limit_ratio": { "type": "integer" },
                    "limit_clip_db": { "type": "number" },
                    "upmix": { "type": "boolean" },
                    "upmix_mode": {
                        "type": "string",
                        "enum": ["legacy", "exact-itu", "immersive-3d"],
                    },
                    "upmix_layout": {
                        "type": "string",
                        "enum": ["7.1.4", "9.1.6", "hoa7"],
                    },
                    "upmix_no_stn_assist": { "type": "boolean" },
                    "upmix_center": { "type": "number" },
                    "upmix_surround": { "type": "number" },
                    "upmix_rear": { "type": "number" },
                    "upmix_tilt": { "type": "number" },
                    "upmix_no_lfe": { "type": "boolean" },
                    "upmix_lfe_hz": { "type": "number" },
                    "upmix_decorr": { "type": "number" },
                    "upmix_top_hpf": { "type": "number" },
                    "upmix_top_lpf": { "type": "number" },
                    "upmix_wide_pan": { "type": "number" },
                    "link_transient": { "type": "number" },
                    "link_release": { "type": "number" },
                    "no_limit": { "type": "boolean" },
                    "limit": { "type": "boolean" },
                    "dc_block": { "type": "boolean" },
                    "plus_profile": { "type": "string" },
                    "plus_width": { "type": "number" },
                    "plus_focus": { "type": "number" },
                    "plus_surround": { "type": "number" },
                    "plus_externalize": { "type": "number" },
                    "plus_bass_mono": { "type": "number" },
                    "plus_bass_trim": { "type": "number" },
                    "plus_decomb": { "type": "number" },
                    "plus_lfe_gain": { "type": "number" },
                    "plus_lfe_lf_trim": { "type": "boolean" },
                    "no_lfe_lpf": { "type": "boolean" },
                    "plus_physics": {
                        "type": "string",
                        "enum": ["brown-duda", "hankel-magls"],
                    },
                    "plus_distance": { "type": "number" },
                    "plus_head_radius": { "type": "number" },
                    "plus_torso_height": { "type": "number" },
                    "plus_pinna_shelf": { "type": "number" },
                    "plus_nupola": { "type": "boolean" },
                    "plus_slepian": { "type": "boolean" },
                    "plus_fdn": { "type": "boolean" },
                    "plus_warped_decorr": { "type": "boolean" },
                    "ear_canal_mm": { "type": "number" },
                    "exact_ntt": { "type": "boolean" },
                    "input": {
                        "type": "string",
                        "description": "Existing audio file to render instead of the generated \
                                        0.25 s stereo demo tone.",
                    },
                    "rate": {
                        "type": "integer",
                        "description": "--rate: resample to this rate before the downmix.",
                    },
                    "force": {
                        "type": "boolean",
                        "description": "--force: overwrite existing outputs (never the input).",
                    },
                    "depth": {
                        "type": "string",
                        "enum": ["16", "s16", "int16", "24", "s24", "int24", "32", "s32", "int32",
                                 "32f", "f32", "float", "64f", "f64", "double"],
                    },
                    "level": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 12,
                        "description": "FLAC compression level (0..=12).",
                    },
                    "precision": {
                        "type": "number",
                        "minimum": 15,
                        "maximum": 33,
                        "description": "libsoxr precision in bits, 15..=33.",
                    },
                    "dither": {
                        "type": "string",
                        "description": "Dither for the output depth reduction; the CLI's \
                                        spelling table is the authority.",
                    },
                    "no_metadata": { "type": "boolean" },
                    "resample_dither": { "type": "string" },
                    "resample_depth": {
                        "type": "string",
                        "enum": ["16", "s16", "int16", "32", "s32", "int32", "32f", "f32",
                                 "float", "64f", "f64", "double"],
                    },
                    "cheby": { "type": "boolean" },
                    "ir": {
                        "type": "string",
                        "description": "Existing mono headphone-calibration impulse response.",
                    },
                    "ir_norm": { "type": "number" },
                    "ir_wet": { "type": "number" },
                    "ir_dry": { "type": "number" },
                    "ir_length": { "type": "number" },
                    "ir_gtype": {
                        "type": "string",
                        "enum": ["none", "peak", "dc", "gn", "ac", "rms"],
                    },
                    "ir_minp": { "type": "integer" },
                    "ir_maxp": { "type": "integer" },
                    "order": {
                        "type": "string",
                        "description": "Interleaved channel order, e.g. \
                                        \"FL,FR,FC,LFE,BL,BR,SL,SR\".",
                    },
                    "stream": { "type": "integer", "minimum": 0 },
                    "threads": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1024,
                        "description": "Files rendered at once (--threads, -j); the CLI \
                                        clamps to the logical CPU count.",
                    },
                    "block": {
                        "type": "integer",
                        "minimum": 64,
                        "maximum": 1048576,
                        "description": "Frames per processing block (--block, default 4096).",
                    },
                    "queue": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1024,
                        "description": "Blocks in flight between decode, DSP and encode \
                                        (--queue, default 16).",
                    },
                    "sha256": { "type": "boolean" },
                    "json": {
                        "type": "boolean",
                        "description": "Ask the CLI for one JSON object per rendered file.",
                    },
                    "xtc": {
                        "type": "boolean",
                        "description": "Transaural crosstalk cancellation on the binaural render.",
                    },
                    "xtc_stereo": {
                        "type": "boolean",
                        "description": "Plain 2.0 -> 2x2 XTC; needs a two-channel input.",
                    },
                    "xtc_span_deg": { "type": "number" },
                    "xtc_dist_m": { "type": "number" },
                    "xtc_reg_beta": { "type": "number" },
                    "xtc_bass_hz": { "type": "number" },
                    "input_ambisonic": {
                        "type": "boolean",
                        "description": "Decode the input as the pre-HRTF order-7 bus; needs an \
                                        input file.",
                    },
                    "ambisonic_routing": {
                        "type": "string",
                        "enum": ["auto", "hoa7", "bed-auto"],
                    },
                    "sofa": {
                        "type": "string",
                        "description": "Existing AES69 measured head to render through.",
                    },
                    "sofa_itd_radius_mm": { "type": "number" },
                    "sofa_source_radius_mm": { "type": "number" },
                    "masked_magls": {
                        "type": "boolean",
                        "description": "Paper notch mask for the room MagLS decoder; needs sofa.",
                    },
                    "cuda_precision": {
                        "type": "string",
                        "enum": ["auto", "nvfp4", "fp4", "nvfp4-e2m1", "e2m1", "fp8",
                                 "fp8-e4m3", "e4m3", "int8", "s8", "fp16"],
                    },
                    "vbass": { "type": "boolean" },
                    "vbass_cutoff": { "type": "number" },
                    "vbass_amount": { "type": "number" },
                    "vbass_gain": { "type": "number" },
                    "vbass_decay": { "type": "number" },
                    "vbass_punch": { "type": "number" },
                    "detail": { "type": "boolean" },
                    "detail_intensity": { "type": "number" },
                    "detail_bias": { "type": "number" },
                    "detail_transients": { "type": "number" },
                    "detail_tilt": { "type": "number" },
                    "unmask": { "type": "boolean" },
                    "unmask_recover": { "type": "number" },
                    "unmask_tame": { "type": "number" },
                    "unmask_max_db": { "type": "number" },
                    "unmask_bias": { "type": "number" },
                    "unmask_brighten": { "type": "number" },
                    "vbe": { "type": "boolean" },
                    "vbe_freq": { "type": "number" },
                    "vbe_amount": { "type": "number" },
                    "vbe_original_bass": { "type": "number" },
                    "vbe_drive_db": { "type": "number" },
                    "vbe_decay": { "type": "number" },
                    "vbe_harmonics": { "type": "integer", "minimum": 4, "maximum": 8 },
                    "vbe_band_lo_oct": { "type": "number" },
                    "vbe_band_hi_oct": { "type": "number" },
                    "vbe_env_ms": { "type": "number" },
                    "vbe_comp_threshold_db": { "type": "number" },
                    "vbe_comp_ratio": { "type": "number" },
                    "vbe_comp_knee_db": { "type": "number" },
                    "vbe_comp_attack_ms": { "type": "number" },
                    "vbe_comp_release_ms": { "type": "number" },
                    "vbe_limit_db": { "type": "number" },
                    "vbe_output_db": { "type": "number" },
                    "retinex": { "type": "boolean" },
                    "retinex_intensity": { "type": "number" },
                    "retinex_bias": { "type": "number" },
                    "retinex_max_boost_db": { "type": "number" },
                    "retinex_detail_range_db": { "type": "number" },
                    "retinex_silence_gate_db": { "type": "number" },
                    "assess": {
                        "type": "string",
                        "enum": ["none", "headphone-dynamic", "headphone-planar",
                                 "studio-monitor"],
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "verify_status",
            "title": "Latest verification result",
            "description": "Read-only: returns the exit status and log tail of the latest \
                            scripts/master-setup.sh verification. Fails with verify_missing \
                            when no result exists.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(true, false, true, false),
        },
        {
            "name": "daemon_start",
            "title": "Start the ABRAS PipeWire daemon",
            "description": "systemctl --user start abras-pipewire.service. Refused unless the \
                            server was started with --enable-writes; fails with unit_absent \
                            when the unit is not installed.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(false, false, true, false),
        },
        {
            "name": "daemon_stop",
            "title": "Stop the ABRAS PipeWire daemon",
            "description": "systemctl --user stop abras-pipewire.service. Refused unless the \
                            server was started with --enable-writes; fails with unit_absent \
                            when the unit is not installed. Stopping interrupts the audio \
                            path, so the annotation reports destructive.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(false, true, true, false),
        },
        {
            "name": "daemon_status",
            "title": "Live ABRAS daemon status",
            "description": "Read-only: reads the control socket's v1 snapshot and reports the \
                            socket and unit state, the node labels, and the optional XTC \
                            telemetry block. An absent or unreachable host is reported as \
                            connected:false with a detail string, not as an error. \
                            lifecycle.idle_exit and lifecycle.relay_session are null because \
                            the v1 snapshot does not publish them; null is not false.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(true, false, true, false),
        },
        {
            "name": "daemon_shutdown",
            "title": "Shut down a running ABRAS daemon",
            "description": "Sends the v1 {\"cmd\":\"shutdown\"} control verb to the daemon on the \
                            control socket and exits it cleanly (exit 0). Refused unless the \
                            server was started with --enable-writes. A connection that closes \
                            after the request was written counts as success. This reaches a \
                            GUI-spawned host that has no systemd unit; daemon_stop is the \
                            unit-aware form.",
            "inputSchema": { "type": "object", "additionalProperties": false },
            "annotations": annotations(false, true, true, false),
        },
        {
            "name": "daemon_set_xtc",
            "title": "Apply live XTC knobs to the running daemon",
            "description": "Stages one set_xtc document (all four fields required) on a daemon \
                            whose canceller was armed at startup. Accepted values: span_deg \
                            1..=60, dist_m 0.2..=4.0, reg_beta 0..=10, bass_hz >= 0. Refused \
                            unless the server was started with --enable-writes. A refusal keeps \
                            the daemon's named code: session_busy while a relay session is open, \
                            latency_change_requires_reactivate when the rebuild would move the \
                            latency, and daemon_refused for the typed-flag or unarmed cases. \
                            The reply means accepted for the next render block, not rendered; \
                            watch state.xtc.generation for the drain.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["span_deg", "dist_m", "reg_beta", "bass_hz"],
                "properties": {
                    "span_deg": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 60.0,
                        "description": "Speaker span in degrees, 1..=60.",
                    },
                    "dist_m": {
                        "type": "number",
                        "minimum": 0.2,
                        "maximum": 4.0,
                        "description": "Listener-to-speaker distance in metres, 0.2..=4.0.",
                    },
                    "reg_beta": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 10.0,
                        "description": "Regularization beta, 0..=10.",
                    },
                    "bass_hz": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": "Bass crossover in Hz, >= 0; the daemon's builder also \
                                        requires it below 0.45 * sample_rate.",
                    },
                },
            },
            "annotations": annotations(false, false, true, false),
        },
        {
            "name": "profile_create",
            "title": "Create the first-run profile",
            "description": "Writes the abras-profile/2 bundle. Refused unless the server was \
                            started with --enable-writes. With capture it runs the profile \
                            step only: scans --capture, then writes the bundle. With sofa it \
                            writes the bundle from an existing AES69 set (a HUTUBS/measured \
                            subject or a baked SOFA) through the installed abras binary; the \
                            DSP flags come from the easy-mode settings engine. Give one or \
                            neither, never both. A given capture or sofa path must exist; it \
                            never falls back to the default profile silently. layout is \
                            accepted only as \"stereo\": the bundle is stereo-only.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "capture": { "type": "string" },
                    "sofa": {
                        "type": "string",
                        "description": "Existing AES69 SOFA set to build the bundle from.",
                    },
                    "layout": { "type": "string" },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "sofa_export",
            "title": "Export a BEM SOFA set",
            "description": "Runs the CLI's standalone --sofa-out action: BEM-synthesize an \
                            AES69 SimpleFreeFieldHRIR set from a .ply/.obj head mesh and write \
                            it to out (default <cache>/abras-exports/<stamp>/head.sofa). \
                            Refused unless the server was started with --enable-writes. No \
                            audio is rendered and no ffmpeg is needed. The tool reports the \
                            artifact only after abras exited 0 and the file exists.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["mesh"],
                "properties": {
                    "mesh": {
                        "type": "string",
                        "description": "Head mesh (.ply or .obj); relative paths resolve \
                                        against the repo.",
                    },
                    "out": {
                        "type": "string",
                        "description": "Output .sofa path under the allowed roots.",
                    },
                    "directions": {
                        "type": "integer",
                        "minimum": 256,
                        "maximum": 1200,
                        "description": "Directions in the BEM grid (CLI default 512).",
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 3600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "hptf_bake",
            "title": "Bake a headphone correction into a SOFA set",
            "description": "Runs the CLI's --hptf-bake action: fit the Regime-2 correction for \
                            the measured sofa set against a target and write <stem>.hptf.sofa \
                            plus a .hptf.json sidecar beside it. Refused unless the server was \
                            started with --enable-writes. Give exactly one of df_target (a \
                            frequency_hz,level_db knot file) or target_preset (a catalogue \
                            recipe); every recipe except flat also needs target_base with the \
                            operator's own copy of the published curve. The optional ab_dir \
                            writes the identity/bridge/regime2 A/B sets. abras owns every \
                            range and compatibility check and its rejection text is surfaced.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["sofa"],
                "properties": {
                    "sofa": {
                        "type": "string",
                        "description": "Measured AES69 set to bake; relative paths resolve \
                                        against the repo.",
                    },
                    "df_target": {
                        "type": "string",
                        "description": "Diffuse-field target knot file (mutually exclusive \
                                        with target_preset).",
                    },
                    "target_preset": {
                        "type": "string",
                        "description": "Named target recipe (flat, harman-2018, beta-2024, \
                                        kb5000-7, or a catalogue autoeq key).",
                    },
                    "target_base": {
                        "type": "string",
                        "description": "Operator-supplied baseline curve for a recipe.",
                    },
                    "target_family": {
                        "type": "string",
                        "enum": ["harman", "diffuse", "spatial"],
                    },
                    "target_bass": { "type": "number" },
                    "target_mid": { "type": "number" },
                    "target_tilt": { "type": "number" },
                    "target_policy": {
                        "type": "string",
                        "enum": ["flat", "iso226"],
                    },
                    "iso226_playback_phon": { "type": "number" },
                    "iso226_reference_phon": { "type": "number" },
                    "fec_prior": {
                        "type": "string",
                        "enum": ["open", "closed", "iem"],
                    },
                    "fec_uncertainty": {
                        "type": "string",
                        "enum": ["auto", "off"],
                    },
                    "regularize": {
                        "type": "string",
                        "enum": ["auto", "on", "off"],
                    },
                    "canal_gain_db": { "type": "number" },
                    "stand_to_ear": {
                        "type": "string",
                        "enum": ["off", "blocked", "in-ear"],
                        "description": "Capture reference of the measured set.",
                    },
                    "stand_to_ear_canal_mm": { "type": "number" },
                    "stand_to_ear_probe_mm": { "type": "number" },
                    "stand_to_ear_source": {
                        "type": "string",
                        "enum": ["free-field", "ideal", "measured"],
                    },
                    "stand_to_ear_source_file": { "type": "string" },
                    "sigma_r": {
                        "type": "string",
                        "description": "Optional sigma_r(f) uncertainty knots.",
                    },
                    "ab_dir": {
                        "type": "string",
                        "description": "Directory for the identity/bridge/regime2 A/B sets.",
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 3600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "hptf_sweep",
            "title": "Measure an HpTF set from a sweep recording",
            "description": "Runs the CLI's --hptf-sweep action: process a recorded 2-channel \
                            exponential-sweep WAV through the Farina inverse filter and write \
                            <stem>.hptf.sofa plus a .json sidecar beside it (or out when \
                            given). Refused unless the server was started with \
                            --enable-writes. Without ref the ideal sweep is generated from \
                            start_hz/end_hz/duration_s; with ref the played sweep must match \
                            them. The written set is SimpleFreeFieldHRIR (M=1, R=2), which \
                            hptf_bake and the renderer both read.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["sweep"],
                "properties": {
                    "sweep": {
                        "type": "string",
                        "description": "Recorded measurement WAV (left ear, right ear).",
                    },
                    "ref": {
                        "type": "string",
                        "description": "Optional reference-sweep WAV as actually played.",
                    },
                    "out": {
                        "type": "string",
                        "description": "Output .sofa path; default <stem>.hptf.sofa beside \
                                        the recording.",
                    },
                    "start_hz": { "type": "number" },
                    "end_hz": { "type": "number" },
                    "duration_s": { "type": "number" },
                    "ref_freq_hz": { "type": "number" },
                    "smoothing_octaves": { "type": "number" },
                    "fft_size": { "type": "integer" },
                    "ir_length": { "type": "integer" },
                    "pre_roll": { "type": "integer" },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 3600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "hesuvi_export",
            "title": "Export a SOFA set for HeSuVi / Equalizer APO",
            "description": "Runs the CLI's --hesuvi-out action: export the measured sofa set \
                            as a 14-channel 32-bit-float WAV plus an Equalizer APO config.txt \
                            in out (default <cache>/abras-exports/<stamp>/hesuvi). Refused \
                            unless the server was started with --enable-writes. The export is \
                            48 kHz; rate must equal it and any other value is refused by the \
                            CLI. The artifact reported is config.txt.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["sofa"],
                "properties": {
                    "sofa": { "type": "string" },
                    "out": {
                        "type": "string",
                        "description": "Output directory under the allowed roots.",
                    },
                    "rate": {
                        "type": "integer",
                        "description": "Device sample rate the APO config targets; must be \
                                        48000.",
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "downstream_eq",
            "title": "Bridge a SOFA set to a downstream EQ target",
            "description": "Runs the CLI's --downstream-eq action: divide out the measured \
                            set's diffuse field and apply the regularized (+/-3.5 dB) target \
                            ratio, then write <stem>.downstream-<recipe>.sofa plus a .json \
                            sidecar beside it. Refused unless the server was started with \
                            --enable-writes. target names a catalogue recipe (kb5000_7, flat, \
                            harman-2018, beta-2024, ...); a recipe without an embedded curve \
                            needs target_base.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["sofa", "target"],
                "properties": {
                    "sofa": { "type": "string" },
                    "target": {
                        "type": "string",
                        "description": "Catalogue recipe name; aliases resolve to the same \
                                        canonical key in the output name.",
                    },
                    "target_base": { "type": "string" },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "headphone_eq",
            "title": "Bake a headphone measurement into a SOFA set",
            "description": "Runs the CLI's --headphone action: fit the HyprEQ correction for a \
                            public headphone measurement against the target and convolve one \
                            common minimum-phase FIR into every direction of the measured sofa \
                            set, writing <stem>.headphone.sofa plus a .headphone.json sidecar \
                            beside it. Refused unless the server was started with \
                            --enable-writes. headphone is a model name resolved under \
                            $ABRAS_HEADPHONE_MEASUREMENTS and the XDG abras/headphones \
                            directories, or a path to a CSV/TSV export (relative paths \
                            resolve against the repo and must exist).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["sofa", "headphone"],
                "properties": {
                    "sofa": { "type": "string" },
                    "headphone": {
                        "type": "string",
                        "description": "Model name or measurement CSV/TSV path.",
                    },
                    "ensemble": {
                        "type": "string",
                        "enum": ["median", "rms", "upper-variance", "average"],
                        "description": "How the measurement ensemble collapses (CLI default \
                                        rms).",
                    },
                    "df_target": { "type": "string" },
                    "target_preset": { "type": "string" },
                    "target_base": { "type": "string" },
                    "target_family": {
                        "type": "string",
                        "enum": ["harman", "diffuse", "spatial"],
                    },
                    "target_bass": { "type": "number" },
                    "target_mid": { "type": "number" },
                    "target_tilt": { "type": "number" },
                    "target_policy": {
                        "type": "string",
                        "enum": ["flat", "iso226"],
                    },
                    "iso226_playback_phon": { "type": "number" },
                    "iso226_reference_phon": { "type": "number" },
                    "fec_prior": {
                        "type": "string",
                        "enum": ["open", "closed", "iem"],
                    },
                    "fec_uncertainty": {
                        "type": "string",
                        "enum": ["auto", "off"],
                    },
                    "regularize": {
                        "type": "string",
                        "enum": ["auto", "on", "off"],
                    },
                    "canal_gain_db": { "type": "number" },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 3600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "peq_export",
            "title": "Export the baked correction as an APO PEQ preset",
            "description": "Runs the CLI's --hptf-bake with --peq-out: fit the Regime-2 \
                            correction and write it as an Equalizer APO peaking-biquad preset \
                            (bands 1..=32, default 8) to out, optionally also the 32-section \
                            Bank fixed-pole IIR to bank_out. Refused unless the server was \
                            started with --enable-writes. The target group is the same as \
                            hptf_bake's; the block is guarded by the set's sample rate, so \
                            another device rate is a no-op rather than a different filter.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["sofa"],
                "properties": {
                    "sofa": { "type": "string" },
                    "out": {
                        "type": "string",
                        "description": "Output preset file; default \
                                        <cache>/abras-exports/<stamp>/preset.txt.",
                    },
                    "bands": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 32,
                        "description": "Peaking bands (CLI default 8).",
                    },
                    "bank_out": {
                        "type": "string",
                        "description": "Optional path for the 32-section Bank IIR export.",
                    },
                    "df_target": { "type": "string" },
                    "target_preset": { "type": "string" },
                    "target_base": { "type": "string" },
                    "target_family": {
                        "type": "string",
                        "enum": ["harman", "diffuse", "spatial"],
                    },
                    "target_bass": { "type": "number" },
                    "target_mid": { "type": "number" },
                    "target_tilt": { "type": "number" },
                    "target_policy": {
                        "type": "string",
                        "enum": ["flat", "iso226"],
                    },
                    "iso226_playback_phon": { "type": "number" },
                    "iso226_reference_phon": { "type": "number" },
                    "fec_prior": {
                        "type": "string",
                        "enum": ["open", "closed", "iem"],
                    },
                    "fec_uncertainty": {
                        "type": "string",
                        "enum": ["auto", "off"],
                    },
                    "regularize": {
                        "type": "string",
                        "enum": ["auto", "on", "off"],
                    },
                    "canal_gain_db": { "type": "number" },
                    "stand_to_ear": {
                        "type": "string",
                        "enum": ["off", "blocked", "in-ear"],
                    },
                    "stand_to_ear_canal_mm": { "type": "number" },
                    "stand_to_ear_probe_mm": { "type": "number" },
                    "stand_to_ear_source": {
                        "type": "string",
                        "enum": ["free-field", "ideal", "measured"],
                    },
                    "stand_to_ear_source_file": { "type": "string" },
                    "sigma_r": { "type": "string" },
                    "ab_dir": { "type": "string" },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 3600).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "bridge",
            "title": "Run the object-audio decoder bridge verbs",
            "description": "Drives the harletty/Omniphony decoder bridge. probe lists the \
                            installed plugins, their families and the codecs each declares \
                            (--bridge-probe + --json) and takes no input. decode writes \
                            <stem>.bridge.wav (24-bit PCM) plus the <stem>.bridge.oamd.json \
                            sidecar per input; render pans the OAMD objects onto bridge_layout \
                            (7.1.4 by default, or the exact BS.2051 9.1.6 / WFX 9.1.6 set) or, \
                            with bridge_mode hoa7/hoa7-bus, into order-7 HOA, and writes \
                            <stem>.bridge.<tag>.wav. Refused unless the server was started with \
                            --enable-writes. bridge_path must be an existing directory. The \
                            write verbs require exit 0 and a discovered .bridge.*.wav under out \
                            (default: beside the input), so a silent no-op cannot report \
                            success; the CLI's per-file JSON reports are returned in reports.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["probe", "decode", "render"] },
                    "input": {
                        "type": "string",
                        "description": "Object-audio input for decode/render.",
                    },
                    "out": {
                        "type": "string",
                        "description": "Output directory for decode/render; default beside the \
                                        input.",
                    },
                    "bridge_path": {
                        "type": "string",
                        "description": "Directory holding the decoder bridge plugins.",
                    },
                    "bridge_layout": {
                        "type": "string",
                        "enum": ["7.1.4", "9.1.6", "9.1.6-wfx"],
                        "description": "Speaker bed for render with bridge_mode bed.",
                    },
                    "bridge_mode": {
                        "type": "string",
                        "enum": ["bed", "hoa7", "hoa7-bus"],
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 86400,
                        "description": "Wall-clock deadline (default 600, render 1800).",
                    },
                },
            },
            "annotations": annotations(false, true, false, false),
        },
        {
            "name": "device_status",
            "title": "Report ffmpeg capabilities and output devices",
            "description": "Read-only: runs `abras --caps` and `abras --list-devices` and returns \
                            each verb's exit, text and stderr tail. Neither renders nor writes. \
                            A host with no output device reports devices.succeeded:false with the \
                            CLI's own message; the absence is the state being reported, not a \
                            tool failure.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            },
            "annotations": annotations(true, false, true, false),
        },
        {
            "name": "monitor_run",
            "title": "Play the demo through an output device",
            "description": "Writes the 0.25 s stereo demo tone (or plays an existing input) \
                            through `abras --monitor --device`. This makes sound, so it is a \
                            mutating tool behind --enable-writes. The child is killed at \
                            timeout_secs (1..=3600, default 30) and that deadline is the \
                            contract: a killed child is reported as timed_out:true, not as a \
                            failure. A non-zero exit (unknown device, build without monitor \
                            support) is command_failed with the CLI's stderr in the detail.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Existing audio file to play instead of the demo tone.",
                    },
                    "device": {
                        "type": "string",
                        "description": "Device id or case-insensitive name substring; empty is \
                                        the default device.",
                    },
                    "out": {
                        "type": "string",
                        "description": "Where the generated demo tone is written; default \
                                        <cache>/abras-render-demo/<stamp>.",
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 3600,
                    },
                },
            },
            "annotations": annotations(false, false, false, false),
        },
        {
            "name": "daemon_plan",
            "title": "Render the daemon's startup configuration",
            "description": "Read-only: runs `abras-pipewire --print-config` with the requested \
                            startup flags and returns the full dry-run text the daemon would \
                            use. Startup flags cannot be applied through `systemctl start` \
                            without rewriting the unit, so this is how a client checks a \
                            planned daemon configuration (--bundle, layout/rate/quantum, node \
                            labels, room, measured head, XTC, unmask, tracking, limiter, \
                            assess) before installing it. No server is contacted; a .ply head \
                            mesh is staged to a temporary .obj by the daemon's own dry-run \
                            path. --connect is deliberately absent (daemon_start owns the live \
                            graph). A refused configuration is command_failed with the CLI's \
                            stderr in the detail.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "bundle": { "type": "string" },
                    "layout": { "type": "string" },
                    "rate": { "type": "integer" },
                    "quantum": { "type": "integer" },
                    "node_name": { "type": "string" },
                    "description": { "type": "string" },
                    "target": { "type": "string" },
                    "renderer": { "type": "string" },
                    "profile": { "type": "string" },
                    "room": { "type": "string" },
                    "room_quality": { "type": "string", "enum": ["preview", "production"] },
                    "room_json": { "type": "string" },
                    "sofa": { "type": "string" },
                    "head_mesh": { "type": "string" },
                    "sofa_itd_radius_mm": { "type": "number" },
                    "sofa_source_radius_mm": { "type": "number" },
                    "masked_magls": { "type": "boolean" },
                    "tracking": { "type": "boolean" },
                    "tracking_addr": { "type": "string" },
                    "tracking_stale_ms": { "type": "integer", "minimum": 10, "maximum": 5000 },
                    "idle_exit_secs": { "type": "integer", "minimum": 0, "maximum": 86400 },
                    "ipc_socket": { "type": "string" },
                    "limiter": { "type": "boolean" },
                    "xtc": { "type": "boolean" },
                    "xtc_span_deg": { "type": "number" },
                    "xtc_dist_m": { "type": "number" },
                    "xtc_reg_beta": { "type": "number" },
                    "xtc_bass_hz": { "type": "number" },
                    "unmask": { "type": "boolean" },
                    "unmask_recover": { "type": "number" },
                    "unmask_tame": { "type": "number" },
                    "unmask_max_db": { "type": "number" },
                    "unmask_bias": { "type": "number" },
                    "unmask_brighten": { "type": "number" },
                    "assess": {
                        "type": "string",
                        "enum": ["none", "headphone-dynamic", "headphone-planar",
                                 "studio-monitor"],
                    },
                },
            },
            "annotations": annotations(true, false, true, false),
        }
    ])
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn rpc_error(id: Option<Value>, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id.unwrap_or(Value::Null),
        "error": { "code": code, "message": message.into() },
    })
}

/// Tool results carry the same object twice: `structuredContent` for clients
/// that consume JSON and a serialized text block for compatibility.
/// `isError` distinguishes a tool execution failure from a protocol error
/// (`.../server/tools#error-handling`).
fn tool_result(value: Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(&value).unwrap_or_else(|error| error.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": value,
        "isError": is_error,
    })
}

/// Parse the `verify exit=<n>` line that `scripts/master-setup.sh` writes to
/// `verify.status` (line 280: `printf 'verify exit=%d\n'`). Anything else is
/// `None` — an unknown state, never a guessed one.
fn parse_verify_status(text: &str) -> Option<i32> {
    text.trim()
        .strip_prefix("verify exit=")
        .and_then(|value| value.trim().parse::<i32>().ok())
}

/// Per-group results from an `abras-verify` text report. Each check line is
/// `  [PASS] group / name  detail` (`abras-verify`'s `report`); group headers,
/// blank lines and the final summary are ignored. Counts are derived from the
/// lines actually present, so a truncated log reports what it contains rather
/// than a guessed total. Returns `(groups, checked, failures)`.
///
/// SABOTAGE (unit-only): `ABRAS_SABOTAGE_MCP_VERIFY_DROP_GROUPS` returns an
/// empty report, which the per-group test reds.
fn verify_group_report(log: &str) -> (Value, usize, Value) {
    if sabotage_unit("ABRAS_SABOTAGE_MCP_VERIFY_DROP_GROUPS") {
        return (json!({}), 0, json!([]));
    }
    let mut groups = serde_json::Map::new();
    let mut checked = 0usize;
    let mut failures: Vec<Value> = Vec::new();
    for line in log.lines() {
        let line = line.trim_start();
        let Some(rest) = line.strip_prefix('[') else {
            continue;
        };
        let Some((status, rest)) = rest.split_once(']') else {
            continue;
        };
        let counter = match status.trim() {
            "PASS" => "pass",
            "FAIL" => "fail",
            "SKIP" => "skip",
            "INFO" => "info",
            _ => continue,
        };
        let rest = rest.trim_start();
        let Some((group, _)) = rest.split_once(" / ") else {
            continue;
        };
        let group = group.trim();
        if group.is_empty() {
            continue;
        }
        let entry = groups
            .entry(group.to_string())
            .or_insert_with(|| json!({ "pass": 0, "fail": 0, "skip": 0, "info": 0 }));
        if let Some(object) = entry.as_object_mut() {
            let count = object.get(counter).and_then(Value::as_u64).unwrap_or(0);
            object.insert(counter.to_string(), json!(count + 1));
        }
        checked += 1;
        if counter == "fail" && failures.len() < 20 {
            failures.push(json!({ "group": group, "check": rest.trim() }));
        }
    }
    (Value::Object(groups), checked, Value::Array(failures))
}

fn workspace_version(manifest: &str) -> Option<String> {
    let mut in_workspace_package = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_workspace_package = line == "[workspace.package]";
            continue;
        }
        if in_workspace_package
            && let Some(rest) = line.strip_prefix("version")
            && let Some(value) = rest.trim_start().strip_prefix('=')
        {
            let value = value.trim().trim_matches('"');
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn git_head(repo: &Path) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let head = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!head.is_empty()).then_some(head)
}

fn systemd_user_unit_active(unit: &str) -> Option<bool> {
    let output = Command::new("systemctl")
        .args(["--user", "is-active", unit])
        .output()
        .ok()?;
    Some(output.status.success() && String::from_utf8_lossy(&output.stdout).trim() == "active")
}

/// `{ name: is_file }` for each binary: which build and install artefacts
/// exist, without executing anything.
fn presence(directory: &Path, names: &[&str]) -> Value {
    let mut map = serde_json::Map::new();
    for name in names {
        map.insert(
            (*name).to_string(),
            Value::Bool(directory.join(name).is_file()),
        );
    }
    Value::Object(map)
}

fn write_roots(repo: &Path, prefix: &Path) -> Value {
    let mut roots = vec![
        normalize(repo).display().to_string(),
        normalize(prefix).display().to_string(),
    ];
    if let Some(cache) = cache_dir() {
        roots.push(normalize(&cache).join("abras-*").display().to_string());
    }
    json!(roots)
}

fn cache_dir() -> Option<PathBuf> {
    path_override(std::env::var_os("XDG_CACHE_HOME"))
        .or_else(|| path_override(std::env::var_os("HOME")).map(|home| home.join(".cache")))
}

/// Lexically normalize `.` and `..` without touching the filesystem (the
/// target may not exist yet). This is the first gate for mutating tools; the
/// tools themselves also canonicalize existing parents before writing.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                out.push(component.as_os_str());
            }
        }
    }
    out
}

/// Path allowlist for the mutating tools: the repo, the install prefix, or an
/// entry under the cache directory whose first component starts with `abras-`.
/// `..` traversal is normalized away before the prefix test.
fn is_write_allowed(path: &Path, repo: &Path, prefix: &Path, cache_root: &Path) -> bool {
    if sabotage("ABRAS_SABOTAGE_MCP_SKIP_WRITE_ALLOWLIST") {
        return true;
    }
    let path = normalize(path);
    if path.starts_with(normalize(repo)) || path.starts_with(normalize(prefix)) {
        return true;
    }
    match path.strip_prefix(normalize(cache_root)) {
        Ok(relative) => matches!(
            relative.components().next(),
            Some(Component::Normal(first)) if first.to_string_lossy().starts_with("abras-")
        ),
        Err(_) => false,
    }
}

/// One newline-delimited stdin message, bounded by `limit` bytes.
#[derive(Debug)]
enum MessageLine {
    Eof,
    Line(String),
    /// The line exceeded the bound; it has been discarded through its newline,
    /// so the next read starts at the next message.
    TooLong,
}

/// Read one line without ever holding more than `limit` bytes. `BufRead::lines`
/// (what this replaced) grows a String until the newline arrives, so a client
/// that streams without a newline can exhaust memory.
fn read_message_line(reader: &mut impl BufRead, limit: usize) -> io::Result<MessageLine> {
    let mut buffer: Vec<u8> = Vec::new();
    loop {
        let (chunk_len, found_newline, eof) = {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                (0, false, true)
            } else {
                match available.iter().position(|byte| *byte == b'\n') {
                    Some(index) => (index, true, false),
                    None => (available.len(), false, false),
                }
            }
        };
        if eof {
            return Ok(if buffer.is_empty() {
                MessageLine::Eof
            } else {
                MessageLine::Line(String::from_utf8_lossy(&buffer).into_owned())
            });
        }
        if buffer.len() + chunk_len > limit {
            reader.consume(chunk_len + usize::from(found_newline));
            if !found_newline {
                discard_line(reader)?;
            }
            return Ok(MessageLine::TooLong);
        }
        {
            let available = reader.fill_buf()?;
            buffer.extend_from_slice(&available[..chunk_len]);
        }
        reader.consume(chunk_len + usize::from(found_newline));
        if found_newline {
            return Ok(MessageLine::Line(
                String::from_utf8_lossy(&buffer).into_owned(),
            ));
        }
    }
}

/// Drop bytes through the next newline using a fixed-size window.
fn discard_line(reader: &mut impl BufRead) -> io::Result<()> {
    loop {
        let (chunk_len, found_newline, eof) = {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                (0, false, true)
            } else {
                match available.iter().position(|byte| *byte == b'\n') {
                    Some(index) => (index + 1, true, false),
                    None => (available.len(), false, false),
                }
            }
        };
        if eof {
            return Ok(());
        }
        reader.consume(chunk_len);
        if found_newline {
            return Ok(());
        }
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    let config = match Config::resolve(&args) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("abras-mcp: {error}");
            return ExitCode::from(2);
        }
    };
    eprintln!(
        "abras-mcp {}: serving stdio (repo={}, prefix={}, writes={})",
        env!("CARGO_PKG_VERSION"),
        config.repo.display(),
        config.install_prefix.display(),
        config.enable_writes
    );
    let mut server = Server::new(config);
    let stdin = io::stdin();
    let mut messages = stdin.lock();
    let mut stdout = io::stdout().lock();
    loop {
        let line = match read_message_line(&mut messages, MAX_MESSAGE_BYTES) {
            Ok(MessageLine::Eof) => break,
            Ok(MessageLine::Line(line)) => line,
            Ok(MessageLine::TooLong) => {
                // The transport is line-delimited, so the overlong line was
                // dropped through its newline and the next message can still
                // be served. There is no JSON to parse, hence id null.
                let response = rpc_error(
                    None,
                    -32700,
                    format!("parse error: message exceeds {MAX_MESSAGE_BYTES} bytes"),
                );
                if let Err(error) = write_message(&mut stdout, &response) {
                    eprintln!("abras-mcp: stdout: {error}");
                    break;
                }
                continue;
            }
            Err(error) => {
                eprintln!("abras-mcp: stdin: {error}");
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        // Progress notifications are written as the child produces them, then
        // the final response; both go through the same line writer, so stdout
        // stays one JSON message per line with no interleaving.
        let mut write_failed = false;
        let response = {
            let mut notify = |value: &Value| {
                if !write_failed && let Err(error) = write_message(&mut stdout, value) {
                    eprintln!("abras-mcp: stdout: {error}");
                    write_failed = true;
                }
            };
            server.handle_line_with(&line, &mut notify)
        };
        if write_failed {
            break;
        }
        if let Some(response) = response
            && let Err(error) = write_message(&mut stdout, &response)
        {
            eprintln!("abras-mcp: stdout: {error}");
            break;
        }
    }
    ExitCode::SUCCESS
}

/// One UTF-8 JSON message per line, flushed before the next message is
/// produced (the stdio transport requires newline-delimited messages).
fn write_message(stdout: &mut impl Write, value: &Value) -> io::Result<()> {
    let text = serde_json::to_string(value).map_err(io::Error::other)?;
    writeln!(stdout, "{text}")?;
    stdout.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/")
            .parent()
            .expect("repo root")
            .to_path_buf()
    }

    fn server(writes: bool) -> Server {
        Server::new(Config {
            enable_writes: writes,
            repo: repo_root(),
            install_prefix: std::env::temp_dir().join("abras-mcp-test-prefix"),
        })
    }

    fn server_in(repo: PathBuf, writes: bool) -> Server {
        Server::new(Config {
            enable_writes: writes,
            repo,
            install_prefix: std::env::temp_dir().join("abras-mcp-test-prefix"),
        })
    }

    fn initialized_server() -> Server {
        let mut server = server(false);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "test", "version": "0" } }
            }))
            .expect("initialize response");
        assert_eq!(response["result"]["protocolVersion"], "2025-06-18");
        server
    }

    fn init_session(server: &mut Server) {
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {} }
            }))
            .expect("initialize response");
        assert_eq!(response["result"]["protocolVersion"], "2025-11-25");
    }

    /// A stdout read error must fail the tool call instead of reporting the
    /// bytes read so far as the complete output: a truncated stream lets a tool
    /// answer `ok` from output that was cut in half.
    /// `ABRAS_SABOTAGE_MCP_IGNORE_READ_ERRORS=1` restores the silent stop,
    /// which this test must catch.
    #[test]
    fn stdout_read_errors_are_not_reported_as_success() {
        struct FailingReader {
            served: bool,
        }
        impl Read for FailingReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.served {
                    return Err(io::Error::other("injected pipe failure"));
                }
                self.served = true;
                buf[..5].copy_from_slice(b"one:\n");
                Ok(5)
            }
        }
        let mut lines: Vec<String> = Vec::new();
        let mut collected = String::new();
        let mut on_line = |line: &str| lines.push(line.to_string());
        let result = pump_stdout(
            BufReader::new(FailingReader { served: false }),
            &mut on_line,
            &mut collected,
        );
        let err = result.expect_err("a stdout read error must be returned");
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(err.to_string().contains("injected pipe failure"), "{err}");
        assert_eq!(lines, vec!["one:".to_string()]);
        assert_eq!(collected, "one:\n");
    }

    fn initialized_writer() -> Server {
        let mut server = server(true);
        init_session(&mut server);
        server
    }

    #[test]
    fn workspace_version_parses_the_frozen_workspace_table() {
        let manifest = std::fs::read_to_string(repo_root().join("Cargo.toml")).unwrap();
        let version = workspace_version(&manifest).expect("workspace version");
        assert_eq!(version, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn normalize_removes_dot_and_parent_components() {
        assert_eq!(
            normalize(Path::new("/repo/./scripts/../Cargo.toml")),
            PathBuf::from("/repo/Cargo.toml")
        );
        assert_eq!(
            normalize(Path::new("relative/./x")),
            PathBuf::from("relative/x")
        );
    }

    #[test]
    fn write_confinement_accepts_repo_prefix_and_abras_cache() {
        let cache = Path::new("/home/u/.cache");
        assert!(is_write_allowed(
            Path::new("/repo/target/x"),
            Path::new("/repo"),
            Path::new("/home/u/.local/bin"),
            cache
        ));
        assert!(is_write_allowed(
            Path::new("/home/u/.local/bin/abras"),
            Path::new("/repo"),
            Path::new("/home/u/.local/bin"),
            cache
        ));
        assert!(is_write_allowed(
            Path::new("/home/u/.cache/abras-heads/pp1.sofa"),
            Path::new("/repo"),
            Path::new("/home/u/.local/bin"),
            cache
        ));
    }

    #[test]
    fn write_confinement_rejects_traversal_and_other_cache_entries() {
        let cache = Path::new("/home/u/.cache");
        assert!(!is_write_allowed(
            Path::new("/repo/../etc/passwd"),
            Path::new("/repo"),
            Path::new("/home/u/.local/bin"),
            cache
        ));
        assert!(!is_write_allowed(
            Path::new("/home/u/.cache/other/x"),
            Path::new("/repo"),
            Path::new("/home/u/.local/bin"),
            cache
        ));
        assert!(!is_write_allowed(
            Path::new("/tmp/x"),
            Path::new("/repo"),
            Path::new("/home/u/.local/bin"),
            cache
        ));
    }

    #[test]
    fn spawn_child_retries_text_file_busy_and_reports_it_when_it_persists() {
        use std::os::unix::fs::PermissionsExt;
        let path = std::env::temp_dir().join(format!(
            "abras-mcp-etxtbsy-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, "#!/bin/sh\nexit 0\n").expect("write busy script");
        let mut permissions = std::fs::metadata(&path).expect("meta").permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).expect("chmod");
        // Holding the file open for writing makes execve return ETXTBSY; the
        // helper retries a few times and then surfaces the same error.
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("hold for write");
        let error = spawn_child(&path, &[]).expect_err("busy executable must not spawn");
        drop(writer);
        let _ = std::fs::remove_file(&path);
        assert_eq!(error.kind(), io::ErrorKind::ExecutableFileBusy);
    }

    #[test]
    fn read_message_line_caps_the_buffer_and_resynchronizes() {
        let mut input = io::Cursor::new(b"0123456789\nok\n".to_vec());
        assert!(matches!(
            read_message_line(&mut input, 4),
            Ok(MessageLine::TooLong)
        ));
        match read_message_line(&mut input, 4) {
            Ok(MessageLine::Line(line)) => assert_eq!(line, "ok"),
            other => panic!("expected the next line, got {other:?}"),
        }
        assert!(matches!(
            read_message_line(&mut input, 4),
            Ok(MessageLine::Eof)
        ));
        // The bound is inclusive: a line of exactly `limit` bytes is read.
        let mut exact = io::Cursor::new(b"abcd\n".to_vec());
        match read_message_line(&mut exact, 4) {
            Ok(MessageLine::Line(line)) => assert_eq!(line, "abcd"),
            other => panic!("expected an exact-length line, got {other:?}"),
        }
    }

    #[test]
    fn validate_layout_requires_a_leading_alphanumeric_and_a_length_bound() {
        assert!(validate_layout("setup_run", "7.1.4").is_ok());
        assert!(validate_layout("setup_run", "stereo_2").is_ok());
        for bad in ["", "-c", "..", ".hidden", "--layout", "a b"] {
            assert!(
                validate_layout("setup_run", bad).is_err(),
                "accepted {bad:?}"
            );
        }
        let too_long = "a".repeat(65);
        assert!(validate_layout("setup_run", &too_long).is_err());
    }

    #[test]
    fn unknown_arguments_are_rejected() {
        let allowed = ["cuda", "capture", "layout"];
        let error = reject_unknown_arguments("setup_run", &json!({ "prefix": "/etc" }), &allowed)
            .unwrap_err();
        assert_eq!(error.code, "invalid_argument");
        assert!(
            error.message.contains("unknown argument: prefix"),
            "{}",
            error.message
        );
        assert!(reject_unknown_arguments("setup_run", &json!({ "cuda": "off" }), &allowed).is_ok());
        assert!(reject_unknown_arguments("setup_status", &json!({}), &[]).is_ok());
    }

    #[test]
    fn initialize_falls_back_to_latest_for_an_unknown_version() {
        let mut server = server(false);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "1.0.0", "capabilities": {}, "clientInfo": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["protocolVersion"], LATEST_PROTOCOL);
        assert_eq!(
            response["result"]["capabilities"]["tools"]["listChanged"],
            false
        );
    }

    #[test]
    fn only_implemented_protocol_revisions_are_advertised() {
        assert_eq!(advertised_protocols(), ["2025-06-18", "2025-11-25"]);
        // Batch-era clients negotiate down to LATEST, whose revision has no
        // batching, instead of being told 2025-03-26 is spoken here.
        assert_eq!(negotiate_protocol("2024-11-05"), LATEST_PROTOCOL);
        assert_eq!(negotiate_protocol("2025-03-26"), LATEST_PROTOCOL);
        assert_eq!(negotiate_protocol("2025-06-18"), "2025-06-18");
        assert_eq!(negotiate_protocol("2025-11-25"), "2025-11-25");
    }

    #[test]
    fn a_batch_is_one_invalid_request_not_a_partial_answer() {
        let mut server = server(false);
        let response = server
            .handle_line(
                r#"[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","id":2,"method":"ping"}]"#,
            )
            .expect("one response object");
        assert_eq!(response["error"]["code"], -32600);
        assert_eq!(response["id"], Value::Null);
    }

    #[test]
    fn invalid_request_without_an_id_is_answered_with_minus_32600() {
        // JSON-RPC 2.0 section 5's own example.
        let mut server = server(false);
        let response = server
            .handle_message(json!({"jsonrpc": "2.0", "method": 1, "params": "bar"}))
            .expect("invalid request must be answered");
        assert_eq!(response["error"]["code"], -32600);
        assert_eq!(response["id"], Value::Null);
        // A valid notification is still never answered.
        assert!(
            server
                .handle_message(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
                .is_none()
        );
    }

    #[test]
    fn requests_before_initialize_are_rejected() {
        let mut server = server(false);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {}
            }))
            .unwrap();
        assert_eq!(response["error"]["code"], -32600);
    }

    #[test]
    fn tools_list_advertises_every_tool_with_schemas() {
        let mut server = initialized_server();
        let response = server
            .handle_message(json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }))
            .unwrap();
        let tools = response["result"]["tools"].as_array().unwrap();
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
        for tool in tools {
            assert_eq!(tool["inputSchema"]["type"], "object");
            assert_eq!(tool["inputSchema"]["additionalProperties"], false);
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
        assert_eq!(
            tools[2]["inputSchema"]["properties"]["cuda"]["enum"],
            json!(["auto", "on", "off"])
        );
        assert_eq!(
            tools[2]["inputSchema"]["properties"]["capture"]["type"],
            "string"
        );
        assert_eq!(
            tools[11]["inputSchema"]["properties"]["layout"]["type"],
            "string"
        );
        // The set_xtc document is four required numbers, and the schema says so.
        assert_eq!(
            tools[10]["inputSchema"]["required"],
            json!(["span_deg", "dist_m", "reg_beta", "bass_hz"])
        );
        assert_eq!(
            tools[10]["inputSchema"]["properties"]["span_deg"]["minimum"],
            json!(1.0)
        );
        // The export tools name their required input in the schema.
        assert_eq!(tools[12]["inputSchema"]["required"], json!(["mesh"]));
        assert_eq!(tools[13]["inputSchema"]["required"], json!(["sofa"]));
        assert_eq!(
            tools[16]["inputSchema"]["required"],
            json!(["sofa", "target"])
        );
        // scan_run's input shape is a three-way choice now, so it names no
        // single required argument; bridge names its action.
        assert!(tools[3]["inputSchema"].get("required").is_none());
        assert!(tools[3]["inputSchema"]["properties"]["left_burst"].is_object());
        assert_eq!(tools[19]["inputSchema"]["required"], json!(["action"]));
        assert_eq!(
            tools[19]["inputSchema"]["properties"]["action"]["enum"],
            json!(["probe", "decode", "render"])
        );
        assert_eq!(
            tools[20]["inputSchema"]["properties"],
            serde_json::json!({})
        );
        assert_eq!(
            tools[22]["inputSchema"]["properties"]["tracking"]["type"],
            "boolean"
        );
        // render_demo's Wave C groups are typed, not opaque objects.
        assert_eq!(
            tools[4]["inputSchema"]["properties"]["ambisonic_routing"]["enum"],
            json!(["auto", "hoa7", "bed-auto"])
        );
        assert_eq!(
            tools[4]["inputSchema"]["properties"]["vbe_harmonics"]["maximum"],
            json!(8)
        );
    }

    #[test]
    fn setup_status_returns_parseable_json_with_the_repo_head_field() {
        let mut server = initialized_server();
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "setup_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false);
        let text = response["result"]["content"][0]["text"].as_str().unwrap();
        let status: Value = serde_json::from_str(text).expect("status JSON");
        assert!(status["repo"]["path"].is_string());
        assert!(status["repo"].get("git_head").is_some());
        assert_eq!(status["writes_enabled"], false);
        assert_eq!(status["server"]["name"], SERVER_NAME);
    }

    #[test]
    fn verify_status_parser_reads_the_master_setup_format() {
        assert_eq!(parse_verify_status("verify exit=0\n"), Some(0));
        assert_eq!(parse_verify_status("verify exit=3"), Some(3));
        assert_eq!(parse_verify_status("  verify exit=-1 \n"), Some(-1));
        for noise in [
            "",
            "verify exit=",
            "verify exit=abc",
            "verify exited=0",
            "verify exit=0 1",
            "exit=0",
        ] {
            assert_eq!(parse_verify_status(noise), None, "accepted {noise:?}");
        }
    }

    #[test]
    fn setup_status_reports_the_verify_exit_as_a_number() {
        let repo =
            std::env::temp_dir().join(format!("abras-mcp-status-verify-{}", std::process::id()));
        let logs = repo.join("target/agent-logs/master-setup");
        std::fs::create_dir_all(&logs).expect("log dir");
        std::fs::write(logs.join("verify.status"), "verify exit=7\n").expect("status");
        let status = server_in(repo.clone(), false).setup_status();
        let _ = std::fs::remove_dir_all(&repo);
        // The same JSON type as `verify_status`'s `exit`, not the raw string.
        assert_eq!(status["verify"]["exit"], json!(7), "{status}");
    }

    #[test]
    fn systemctl_spawn_failure_is_mapped_without_a_duplicated_prefix() {
        let spawned = ToolError::new(
            "spawn_failed",
            "systemctl: No such file or directory (os error 2)",
        );
        let mapped = systemctl_error(spawned);
        assert_eq!(mapped.code, "systemctl_missing");
        assert_eq!(
            mapped.message,
            "systemctl: No such file or directory (os error 2)"
        );
        // A non-spawn failure keeps its own code and message.
        let failed = systemctl_error(ToolError::new("command_failed", "exit 1"));
        assert_eq!(failed.code, "command_failed");
        assert_eq!(failed.message, "exit 1");
    }

    #[test]
    fn unknown_method_and_unknown_tool_are_protocol_errors() {
        let mut server = initialized_server();
        let method = server
            .handle_message(json!({ "jsonrpc": "2.0", "id": 4, "method": "resources/list" }))
            .unwrap();
        assert_eq!(method["error"]["code"], -32601);
        let tool = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": { "name": "nope" }
            }))
            .unwrap();
        assert_eq!(tool["error"]["code"], -32602);
    }

    #[test]
    fn parse_error_is_minus_32700_with_a_null_id() {
        let mut server = server(false);
        let response = server.handle_line("{not json").unwrap();
        assert_eq!(response["error"]["code"], -32700);
        assert_eq!(response["id"], Value::Null);
    }

    #[test]
    fn require_writes_blocks_mutations_without_the_flag() {
        let disabled = server(false);
        let error = disabled.require_writes("setup_run").unwrap_err();
        assert_eq!(error.code, "writes_disabled");
        assert!(
            error.message.contains("--enable-writes"),
            "{}",
            error.message
        );
        assert!(server(true).require_writes("setup_run").is_ok());
    }

    #[test]
    fn read_only_server_refuses_every_mutating_tool() {
        let mut server = initialized_server();
        for tool in [
            "setup_run",
            "daemon_start",
            "daemon_stop",
            "daemon_shutdown",
            "daemon_set_xtc",
            "profile_create",
        ] {
            let response = server
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": { "name": tool, "arguments": {} }
                }))
                .unwrap();
            assert_eq!(response["result"]["isError"], true, "tool {tool}");
            assert_eq!(
                response["result"]["structuredContent"]["code"], "writes_disabled",
                "tool {tool}"
            );
        }
    }

    /// A stub transport: each connection is scripted with its exchange
    /// replies (`None` = the peer closed without a line), and every request is
    /// decoded and recorded, so the tool tests assert the wire document, not
    /// only the tool's own JSON.
    struct StubTransport {
        replies: std::collections::VecDeque<Option<String>>,
        requests: Arc<Mutex<Vec<Value>>>,
    }

    impl mcp_protocol::Transport for StubTransport {
        fn exchange(&mut self, request: &str) -> io::Result<Option<String>> {
            self.requests.lock().unwrap().push(
                serde_json::from_str(request)
                    .unwrap_or_else(|error| panic!("non-JSON request {request:?}: {error}")),
            );
            Ok(self.replies.pop_front().expect("scripted reply"))
        }
    }

    /// A server whose control socket is a plain temp file (only `exists()` is
    /// consulted before the stub connector runs) and whose connections are
    /// scripted per invocation.
    /// Removes the placeholder socket file when the test ends.
    struct StubSocket(PathBuf);

    impl Drop for StubSocket {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn scripted_server(
        connections: Vec<Vec<Option<&str>>>,
    ) -> (Server, StubSocket, Arc<Mutex<Vec<Value>>>) {
        let socket = std::env::temp_dir().join(format!(
            "abras-mcp-stub-{}-{:?}.sock",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&socket, b"stub").expect("touch the stub socket path");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let queue: std::collections::VecDeque<std::collections::VecDeque<Option<String>>> =
            connections
                .into_iter()
                .map(|replies| {
                    replies
                        .into_iter()
                        .map(|reply| reply.map(str::to_string))
                        .collect::<std::collections::VecDeque<_>>()
                })
                .collect();
        let queue = Arc::new(Mutex::new(queue));
        let recorded = requests.clone();
        let connector: Box<ControlConnector> = Box::new(move |_socket: &Path| {
            let replies = queue
                .lock()
                .unwrap()
                .pop_front()
                .expect("one scripted connection per tool call");
            let transport: Box<dyn mcp_protocol::Transport> = Box::new(StubTransport {
                replies,
                requests: recorded.clone(),
            });
            Ok(transport)
        });
        let mut server = Server::new(Config {
            enable_writes: true,
            repo: repo_root(),
            install_prefix: std::env::temp_dir().join("abras-mcp-test-prefix"),
        })
        .with_control(socket.clone(), connector);
        init_session(&mut server);
        (server, StubSocket(socket), requests)
    }

    /// A server whose connector fails with the given `io::ErrorKind`, so the
    /// open-time classification (`control_unsupported` vs
    /// `control_unavailable`) is exercised without a live socket. `remove`
    /// deletes the placeholder socket inside the connector, reproducing the
    /// real ENOENT race: it existed for the `daemon_status` probe and vanished
    /// before `connect`.
    fn failing_control_server(
        kind: io::ErrorKind,
        message: &'static str,
        remove: bool,
    ) -> (Server, StubSocket) {
        let socket = std::env::temp_dir().join(format!(
            "abras-mcp-open-fail-{}-{:?}.sock",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&socket, b"stub").expect("touch the stub socket path");
        let connector_path = socket.clone();
        let connector: Box<ControlConnector> = Box::new(move |_socket: &Path| {
            if remove {
                let _ = std::fs::remove_file(&connector_path);
            }
            Err::<Box<dyn mcp_protocol::Transport>, _>(io::Error::new(kind, message))
        });
        let mut server = Server::new(Config {
            enable_writes: true,
            repo: repo_root(),
            install_prefix: std::env::temp_dir().join("abras-mcp-test-prefix"),
        })
        .with_control(socket.clone(), connector);
        init_session(&mut server);
        (server, StubSocket(socket))
    }

    fn ok_state_reply(id: u64, xtc: Option<Value>) -> String {
        let mut state = json!({
            "ab_side": "a",
            "blocks": 7,
            "sample_rate": 48_000,
            "latency_samples": 1024,
            "playback_state": "streaming",
            "capture_state": "unconnected",
        });
        if let Some(xtc) = xtc {
            state["xtc"] = xtc;
        }
        json!({ "v": 1, "id": id, "ok": true, "state": state }).to_string()
    }

    #[test]
    fn daemon_status_reads_the_snapshot_through_the_stub_transport() {
        let reply = ok_state_reply(
            1,
            Some(json!({
                "span_deg": 20.0,
                "dist_m": 0.9,
                "reg_beta": 0.02,
                "bass_hz": 120.0,
                "latency_samples": 1024,
                "generation": 3,
            })),
        );
        let (mut server, _socket, requests) = scripted_server(vec![vec![Some(&reply)]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": { "name": "daemon_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false, "{response}");
        let status = &response["result"]["structuredContent"];
        assert_eq!(status["connected"], true);
        assert_eq!(status["socket_exists"], true);
        assert_eq!(status["lifecycle"]["playback_state"], "streaming");
        assert_eq!(status["lifecycle"]["playback_connected"], true);
        assert_eq!(status["lifecycle"]["capture_connected"], false);
        assert_eq!(status["lifecycle"]["idle_exit"], Value::Null);
        assert_eq!(status["lifecycle"]["relay_session"], Value::Null);
        assert_eq!(status["xtc"]["generation"], 3);
        assert_eq!(status["xtc"]["span_deg"], 20.0);
        assert_eq!(
            *requests.lock().unwrap(),
            vec![json!({ "v": 1, "id": 1, "cmd": "state" })]
        );
    }

    #[test]
    fn daemon_status_reports_an_unreachable_host_as_state_not_error() {
        // No connection is scripted: an absent socket must never open one.
        let (mut server, socket, requests) = scripted_server(vec![]);
        std::fs::remove_file(&socket.0).expect("remove the stub socket path");
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": { "name": "daemon_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false, "{response}");
        let status = &response["result"]["structuredContent"];
        assert_eq!(status["connected"], false);
        assert_eq!(status["socket_exists"], false);
        assert_eq!(status["state"], Value::Null);
        assert!(
            status["detail"]
                .as_str()
                .unwrap()
                .contains("no control socket")
        );
        assert!(requests.lock().unwrap().is_empty());
    }

    #[test]
    fn daemon_status_refuses_a_malformed_reply_as_a_protocol_error() {
        let (mut server, _socket, _) = scripted_server(vec![vec![Some("not json")]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 32,
                "method": "tools/call",
                "params": { "name": "daemon_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"],
            "control_protocol_error"
        );
    }

    /// The open-time mapping is two different facts, not one error bucket:
    /// `Unsupported` means this platform has no control-socket implementation
    /// (a hard tool failure), while ENOENT means the socket was there for the
    /// probe and vanished (an absent host, reported as state). The mutating
    /// tools map the same ENOENT to `control_unavailable`.
    /// `ABRAS_SABOTAGE_MCP_CONTROL_KIND_SWAP=1` inverts the two classes,
    /// which this test must red.
    #[test]
    fn control_open_errors_map_unsupported_to_platform_and_enoent_to_host_state() {
        let unsupported = "the abras-pipewire control socket is only implemented on Unix";
        let (mut server, _socket) =
            failing_control_server(io::ErrorKind::Unsupported, unsupported, false);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 39,
                "method": "tools/call",
                "params": { "name": "daemon_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        let error = &response["result"]["structuredContent"];
        assert_eq!(error["code"], "control_unsupported");
        assert_eq!(error["detail"]["kind"], "Unsupported");
        assert!(
            error["message"].as_str().unwrap().contains(unsupported),
            "{error}"
        );

        // ENOENT after the existence probe: the socket is gone now, so the
        // status must not repeat the stale `socket_exists: true`.
        let (mut server, _socket) =
            failing_control_server(io::ErrorKind::NotFound, "No such file or directory", true);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 40,
                "method": "tools/call",
                "params": { "name": "daemon_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false, "{response}");
        let status = &response["result"]["structuredContent"];
        assert_eq!(status["socket_exists"], false);
        assert_eq!(status["connected"], false);
        assert!(
            status["detail"]
                .as_str()
                .unwrap()
                .contains("No such file or directory"),
            "{status}"
        );
        // A mutating tool cannot reach the host either, and says why.
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 41,
                "method": "tools/call",
                "params": { "name": "daemon_shutdown", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"],
            "control_unavailable"
        );
    }

    #[test]
    fn daemon_shutdown_treats_a_closed_listener_as_success() {
        let (mut server, _socket, requests) = scripted_server(vec![vec![None]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 33,
                "method": "tools/call",
                "params": { "name": "daemon_shutdown", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false, "{response}");
        let result = &response["result"]["structuredContent"];
        assert_eq!(result["requested"], true);
        assert_eq!(result["replied"], false);
        assert_eq!(result["closed"], true);
        assert_eq!(
            *requests.lock().unwrap(),
            vec![json!({ "v": 1, "id": 1, "cmd": "shutdown" })]
        );
    }

    #[test]
    fn daemon_shutdown_reports_the_snapshot_when_the_daemon_replies() {
        let reply = ok_state_reply(1, None);
        let (mut server, _socket, _) = scripted_server(vec![vec![Some(&reply)]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 34,
                "method": "tools/call",
                "params": { "name": "daemon_shutdown", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false, "{response}");
        let result = &response["result"]["structuredContent"];
        assert_eq!(result["replied"], true);
        assert_eq!(result["closed"], false);
        assert_eq!(result["state"]["sample_rate"], 48_000);
    }

    /// A refusal is an answer, not an exit: the tool must keep the daemon's
    /// named code and report an error. `ABRAS_SABOTAGE_MCP_SHUTDOWN_SWALLOW_ERROR=1`
    /// turns every failed exchange into the no-reply success, which this test
    /// must red.
    #[test]
    fn daemon_shutdown_reports_a_refusal_instead_of_success() {
        let refusal = json!({
            "v": 1,
            "id": 1,
            "ok": false,
            "error": "a relay session is open",
            "code": "session_busy",
        })
        .to_string();
        let (mut server, _socket, requests) = scripted_server(vec![vec![Some(&refusal)]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": { "name": "daemon_shutdown", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        let error = &response["result"]["structuredContent"];
        assert_eq!(error["code"], "session_busy");
        assert_eq!(error["detail"]["daemon_code"], "session_busy");
        assert_eq!(
            *requests.lock().unwrap(),
            vec![json!({ "v": 1, "id": 1, "cmd": "shutdown" })]
        );
    }

    /// A malformed reply is a protocol failure, never a silent shutdown
    /// success. Same switch as the refusal test.
    #[test]
    fn daemon_shutdown_reports_a_malformed_reply_as_a_protocol_error() {
        // Not JSON at all, and a well-formed `ok` reply that omits the
        // mandatory snapshot.
        for reply in ["not json", r#"{"v":1,"id":1,"ok":true}"#] {
            let (mut server, _socket, _) = scripted_server(vec![vec![Some(reply)]]);
            let response = server
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 43,
                    "method": "tools/call",
                    "params": { "name": "daemon_shutdown", "arguments": {} }
                }))
                .unwrap();
            assert_eq!(response["result"]["isError"], true, "{reply:?}: {response}");
            assert_eq!(
                response["result"]["structuredContent"]["code"], "control_protocol_error",
                "{reply:?}"
            );
        }
    }

    #[test]
    fn daemon_set_xtc_sends_the_four_value_document_and_keeps_the_named_code() {
        let refusal = json!({
            "v": 1,
            "id": 1,
            "ok": false,
            "error": "a relay session is open; the canceller history would be reset",
            "code": "session_busy",
        })
        .to_string();
        let (mut server, _socket, requests) = scripted_server(vec![vec![Some(&refusal)]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 35,
                "method": "tools/call",
                "params": {
                    "name": "daemon_set_xtc",
                    "arguments": {
                        "span_deg": 20.0,
                        "dist_m": 0.9,
                        "reg_beta": 0.02,
                        "bass_hz": 120.0
                    }
                }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        let error = &response["result"]["structuredContent"];
        assert_eq!(error["code"], "session_busy");
        assert_eq!(error["detail"]["daemon_code"], "session_busy");
        assert_eq!(
            *requests.lock().unwrap(),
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
    fn daemon_set_xtc_maps_an_unknown_code_to_daemon_refused() {
        let refusal = json!({
            "v": 1,
            "id": 1,
            "ok": false,
            "error": "future refusal",
            "code": "future_code",
        })
        .to_string();
        let (mut server, _socket, _) = scripted_server(vec![vec![Some(&refusal)]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 36,
                "method": "tools/call",
                "params": {
                    "name": "daemon_set_xtc",
                    "arguments": {
                        "span_deg": 20.0,
                        "dist_m": 0.9,
                        "reg_beta": 0.02,
                        "bass_hz": 120.0
                    }
                }
            }))
            .unwrap();
        let error = &response["result"]["structuredContent"];
        assert_eq!(error["code"], "daemon_refused");
        assert_eq!(error["detail"]["daemon_code"], "future_code");
    }

    #[test]
    fn daemon_set_xtc_refuses_out_of_range_values_without_opening_the_socket() {
        // No connection is scripted: validation must fail before the connector.
        let (mut server, _socket, requests) = scripted_server(vec![]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 37,
                "method": "tools/call",
                "params": {
                    "name": "daemon_set_xtc",
                    "arguments": {
                        "span_deg": 0.0,
                        "dist_m": 0.9,
                        "reg_beta": 0.02,
                        "bass_hz": 120.0
                    }
                }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        assert_eq!(
            response["result"]["structuredContent"]["code"],
            "invalid_argument"
        );
        assert!(requests.lock().unwrap().is_empty());
    }

    #[test]
    fn daemon_set_xtc_requires_all_four_fields() {
        let (mut server, _socket, requests) = scripted_server(vec![]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 38,
                "method": "tools/call",
                "params": {
                    "name": "daemon_set_xtc",
                    "arguments": { "span_deg": 20.0, "dist_m": 0.9, "reg_beta": 0.02 }
                }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true, "{response}");
        let error = &response["result"]["structuredContent"];
        assert_eq!(error["code"], "invalid_argument");
        assert!(
            error["message"].as_str().unwrap().contains("bass_hz"),
            "{error}"
        );
        assert!(requests.lock().unwrap().is_empty());
    }

    /// The accepted path: the reply carries the staged document and the full
    /// snapshot; `applied` stays false because the daemon writes the reply
    /// before the render block drains the mailbox (only a changed
    /// `state.xtc.generation` evidences the drain).
    /// `ABRAS_SABOTAGE_MCP_SET_XTC_CLAIM_APPLIED=1` claims the change was
    /// applied, which this test must red.
    #[test]
    fn daemon_set_xtc_reports_the_staged_spec_and_the_reply_snapshot() {
        let reply = ok_state_reply(
            1,
            Some(json!({
                "span_deg": 20.0,
                "dist_m": 0.9,
                "reg_beta": 0.02,
                "bass_hz": 120.0,
                "latency_samples": 512,
                "generation": 4,
            })),
        );
        let (mut server, _socket, requests) = scripted_server(vec![vec![Some(&reply)]]);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 44,
                "method": "tools/call",
                "params": {
                    "name": "daemon_set_xtc",
                    "arguments": {
                        "span_deg": 20.0,
                        "dist_m": 0.9,
                        "reg_beta": 0.02,
                        "bass_hz": 120.0
                    }
                }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], false, "{response}");
        let result = &response["result"]["structuredContent"];
        assert_eq!(result["ok"], true);
        assert_eq!(result["action"], "set_xtc");
        assert_eq!(result["accepted"], true);
        assert_eq!(
            result["applied"], false,
            "the reply is written before the render block drains the mailbox"
        );
        assert_eq!(
            result["spec"],
            json!({
                "span_deg": 20.0,
                "dist_m": 0.9,
                "reg_beta": 0.02,
                "bass_hz": 120.0,
            })
        );
        assert_eq!(result["state"]["sample_rate"], 48_000);
        assert_eq!(result["xtc"]["generation"], 4);
        assert_eq!(result["xtc"]["latency_samples"], 512);
        assert_eq!(
            *requests.lock().unwrap(),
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
    fn capture_outside_the_allowlist_is_refused() {
        let mut server = initialized_writer();
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": { "name": "setup_run", "arguments": { "capture": "/etc" } }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true);
        assert_eq!(
            response["result"]["structuredContent"]["code"],
            "path_not_allowed"
        );
    }

    #[test]
    fn profile_create_with_a_missing_capture_is_loud() {
        let missing = repo_root()
            .join("target")
            .join(format!("abras-mcp-missing-capture-{}", std::process::id()));
        let mut server = initialized_writer();
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": { "name": "profile_create", "arguments": { "capture": missing.display().to_string() } }
            }))
            .unwrap();
        assert_eq!(response["result"]["isError"], true);
        assert_eq!(
            response["result"]["structuredContent"]["code"],
            "capture_not_found"
        );
    }

    #[test]
    fn setup_plan_and_verify_status_fail_on_a_non_checkout() {
        let empty =
            std::env::temp_dir().join(format!("abras-mcp-empty-repo-{}", std::process::id()));
        std::fs::create_dir_all(&empty).expect("empty repo");
        let mut server = server_in(empty.clone(), false);
        init_session(&mut server);
        let plan = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": { "name": "setup_plan", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(
            plan["result"]["structuredContent"]["code"],
            "script_missing"
        );
        let verify = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": { "name": "verify_status", "arguments": {} }
            }))
            .unwrap();
        assert_eq!(
            verify["result"]["structuredContent"]["code"],
            "verify_missing"
        );
        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn notifications_get_no_response() {
        let mut server = initialized_server();
        assert!(
            server
                .handle_message(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
                .is_none()
        );
        assert!(
            server
                .handle_message(json!({ "jsonrpc": "2.0", "method": "notifications/cancelled" }))
                .is_none()
        );
    }

    #[test]
    fn progress_tokens_are_strings_or_integers_only() {
        assert_eq!(
            progress_token(&json!({ "_meta": { "progressToken": "abc" } })),
            Some(json!("abc"))
        );
        assert_eq!(
            progress_token(&json!({ "_meta": { "progressToken": 7 } })),
            Some(json!(7))
        );
        assert_eq!(
            progress_token(&json!({ "_meta": { "progressToken": 1.5 } })),
            None
        );
        assert_eq!(
            progress_token(&json!({ "_meta": { "progressToken": true } })),
            None
        );
        assert_eq!(
            progress_token(&json!({ "_meta": { "progressToken": null } })),
            None
        );
        assert_eq!(progress_token(&json!({ "_meta": {} })), None);
        assert_eq!(progress_token(&json!({})), None);
    }

    #[test]
    fn only_setup_run_emits_progress() {
        let mut server = initialized_server();
        let mut notifications = Vec::new();
        let mut notify = |value: &Value| notifications.push(value.clone());
        let response = server
            .handle_message_with(
                json!({
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": {
                        "name": "setup_status",
                        "arguments": {},
                        "_meta": { "progressToken": "tok" }
                    }
                }),
                &mut notify,
            )
            .expect("response");
        assert_eq!(response["result"]["isError"], false);
        assert!(notifications.is_empty(), "notifications: {notifications:?}");
    }

    #[test]
    fn sabotage_requires_explicit_affirmative() {
        // Exercise the decision rule directly, never `set_var`: tests run on
        // parallel threads in one process, so writing the environment would
        // race every other thread's `getenv` (which is exactly why the
        // standard library marks the write unsafe).
        for on in ["1", "true"] {
            assert!(sabotage_affirmative(Some(on)), "{on:?} must enable a leg");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some(" 1"),
        ] {
            assert!(!sabotage_affirmative(off), "{off:?} must not enable a leg");
        }
    }

    /// A present-but-empty path override must mean unset, so `$ABRAS_INSTALL_DIR=` and
    /// `$XDG_CONFIG_HOME=` select the documented defaults instead of the current directory.
    /// This is the same rule `abras_core::probe::resolve_override` applies to `$ABRAS_FFMPEG`.
    #[test]
    fn empty_path_overrides_mean_unset() {
        use std::ffi::OsString;
        assert_eq!(path_override(None), None);
        assert_eq!(path_override(Some(OsString::new())), None);
        assert_eq!(
            path_override(Some(OsString::from("/opt/abras"))),
            Some(PathBuf::from("/opt/abras"))
        );
    }

    #[test]
    fn run_program_streams_stdout_lines() {
        let dir = std::env::temp_dir().join(format!("abras-mcp-stream-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let script = dir.join("fake.sh");
        std::fs::write(&script, "echo one\necho two\n").expect("write script");
        let mut seen = Vec::new();
        let run =
            run_bash_with(&script, &[], &mut |line| seen.push(line.to_string())).expect("run");
        assert_eq!(seen, ["one", "two"]);
        assert!(run.success());
        assert!(run.stdout.contains("one\ntwo"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---------------------------------------------------------------------
    // Feature tools: scan_run, render_demo, profile_create --sofa, the
    // feature stage list and the per-group verify report. Every child is a
    // scripted fake; no test builds, scans or renders for real.
    // ---------------------------------------------------------------------

    type RecordedCalls = Arc<Mutex<Vec<(String, Vec<String>)>>>;

    /// A fresh scratch directory unique to one test in this process.
    fn scratch(tag: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("abras-mcp-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// A repo with fake `abras`/`abras-scan` release binaries so program
    /// resolution succeeds without a build. The files are never executed: the
    /// server's runner is replaced in every test that uses this.
    fn installed_repo(tag: &str) -> PathBuf {
        let root = scratch(tag);
        let repo = root.join("repo");
        std::fs::create_dir_all(repo.join("target-v3/release")).expect("release dir");
        std::fs::write(repo.join("target-v3/release/abras"), b"fake").expect("fake abras");
        std::fs::write(repo.join("target-v3/release/abras-scan"), b"fake").expect("fake scan");
        std::fs::write(repo.join("target-v3/release/abras-pipewire"), b"fake")
            .expect("fake pipewire daemon");
        repo
    }

    fn recording_runner(
        calls: RecordedCalls,
        run: impl Fn(&Path, &[String]) -> Result<RunOutput, ToolError> + 'static,
    ) -> Box<ProgramRunner> {
        Box::new(move |program, args, _timeout, _on_stdout| {
            calls
                .lock()
                .expect("call record")
                .push((program.display().to_string(), args.to_vec()));
            run(program, args)
        })
    }

    /// The value after `flag` in a recorded argv, if the flag is present.
    fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.windows(2)
            .find(|pair| pair[0] == flag)
            .map(|pair| pair[1].as_str())
    }

    /// `scan_run` with mode auto must select the DNG front end from the
    /// capture's contents and report the mesh it wrote.
    /// `ABRAS_SABOTAGE_MCP_SCAN_DEFAULT_MODE=1` always answers burst and must
    /// turn this test red.
    #[test]
    fn scan_run_auto_selects_dng_and_reports_the_mesh() {
        let repo = installed_repo("scan-auto");
        let capture = repo.join("capture");
        std::fs::create_dir_all(&capture).expect("capture");
        std::fs::write(capture.join("frame.dng"), b"dng").expect("dng frame");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let out = args
                .windows(2)
                .find(|pair| pair[0] == "--out")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--out");
            std::fs::write(&out, b"obj").expect("mesh");
            Ok(RunOutput {
                status: Some(0),
                stdout: "scan complete\n".to_string(),
                stderr: String::new(),
            })
        });
        let mut server = server_in(repo, true).with_runner(runner);
        init_session(&mut server);
        let response = server
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "scan_run",
                    "arguments": { "capture": "capture", "out": "scan/head.obj" }
                }
            }))
            .expect("scan_run response");
        let result = &response["result"];
        assert!(!result["isError"].as_bool().unwrap_or(true), "{result}");
        let value = &result["structuredContent"];
        assert_eq!(value["ok"], json!(true));
        assert_eq!(value["mode"], "dng");
        assert_eq!(value["mesh_exists"], json!(true));
        let calls = calls.lock().expect("calls");
        assert_eq!(calls.len(), 1);
        assert!(
            calls[0].1.iter().any(|arg| arg == "--dng"),
            "{:?}",
            calls[0].1
        );
        assert!(
            calls[0].1.iter().any(|arg| arg == "--out"),
            "{:?}",
            calls[0].1
        );
    }

    /// A non-zero scan exit is a tool failure, never `ok`.
    /// `ABRAS_SABOTAGE_MCP_SCAN_IGNORE_EXIT=1` accepts it and must turn this
    /// test red.
    #[test]
    fn scan_run_reports_a_failed_scan() {
        let repo = installed_repo("scan-fail");
        std::fs::create_dir_all(repo.join("capture")).expect("capture");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(2),
                stdout: String::new(),
                stderr: "boom\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .scan_run(&json!({ "capture": "capture" }), None, &mut |_| {})
            .expect_err("a failed scan must be an error");
        assert_eq!(error.code, "command_failed");
        assert!(error.message.contains("abras-scan"), "{error:?}");
    }

    /// A scan killed at its deadline is reported as the stable `timeout`
    /// code, never as a finished scan.
    /// `ABRAS_SABOTAGE_MCP_SCAN_IGNORE_TIMEOUT=1` reports success and must
    /// turn this test red.
    #[test]
    fn scan_run_reports_a_deadline_as_a_timeout() {
        let repo = installed_repo("scan-timeout");
        std::fs::create_dir_all(repo.join("capture")).expect("capture");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Err(ToolError::new(
                "timeout",
                "abras-scan: exceeded its 5 s deadline and was killed",
            ))
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .scan_run(
                &json!({ "capture": "capture", "timeout_secs": 5 }),
                None,
                &mut |_| {},
            )
            .expect_err("a killed scan must be an error");
        assert_eq!(error.code, "timeout");
    }

    /// The real runner enforces the deadline: an overrunning child is killed
    /// and reaped, and the call fails within the bound.
    /// `ABRAS_SABOTAGE_MCP_RUNNER_IGNORE_DEADLINE=1` waits for the child and
    /// must turn this test red.
    #[test]
    fn run_program_with_deadline_kills_an_overrunning_child() {
        let started = std::time::Instant::now();
        let error = run_program_with_deadline(
            Path::new("sleep"),
            &["2".to_string()],
            std::time::Duration::from_millis(150),
            &mut |_| {},
        )
        .expect_err("an overrunning child must time out");
        assert_eq!(error.code, "timeout");
        assert!(
            started.elapsed() < std::time::Duration::from_millis(1500),
            "deadline did not bound the call: {:?}",
            started.elapsed()
        );
    }

    /// `render_demo` writes its input, runs the installed binary with the
    /// profile when one is given, and lists the output it wrote.
    #[test]
    fn render_demo_lists_the_output_and_loads_the_profile() {
        let repo = installed_repo("render-ok");
        std::fs::write(repo.join("bundle.json"), b"{}").expect("profile");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let out = args
                .windows(2)
                .find(|pair| pair[0] == "--out-dir")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--out-dir");
            std::fs::write(out.join("demo.render.wav"), b"wav").expect("output");
            Ok(RunOutput {
                status: Some(0),
                stdout: "rendered\n".to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .render_demo(
                &json!({ "profile": "bundle.json", "out": "render-out" }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["exit"], json!(0));
        let input = PathBuf::from(value["input"].as_str().expect("input"));
        let wav = std::fs::read(&input).expect("demo wav");
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 12_000 * 4);
        let outputs = value["outputs"].as_array().expect("outputs");
        assert_eq!(outputs.len(), 1, "{outputs:?}");
        assert!(Path::new(outputs[0].as_str().expect("output path")).is_file());
        let calls = calls.lock().expect("calls");
        assert!(
            calls[0].1.iter().any(|arg| arg == "--profile-load"),
            "{:?}",
            calls[0].1
        );
    }

    /// `abras` mirrors an input file's path relative to its working directory
    /// into `--out-dir`, so the render product can sit below `dir/` instead of
    /// at its top level (the acceptance run measured exactly that). The scan
    /// must find the mirrored product and must not count the demo input.
    /// `ABRAS_SABOTAGE_MCP_RENDER_TOP_LEVEL_ONLY=1` reds this test.
    #[test]
    fn render_demo_finds_a_mirrored_output_and_ignores_the_input() {
        let repo = installed_repo("render-mirror");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, args| {
            let out = args
                .windows(2)
                .find(|pair| pair[0] == "--out-dir")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--out-dir");
            let mirrored = out.join("mirror").join("in");
            std::fs::create_dir_all(&mirrored).expect("mirror dir");
            std::fs::write(mirrored.join("demo.wav"), b"rendered").expect("output");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .render_demo(&json!({ "out": "render-mirror" }), None, &mut |_| {})
            .expect("render");
        let outputs = value["outputs"].as_array().expect("outputs");
        assert_eq!(outputs.len(), 1, "{outputs:?}");
        let listed = Path::new(outputs[0].as_str().expect("output path"));
        assert!(listed.ends_with("mirror/in/demo.wav"), "{listed:?}");
        assert_ne!(listed, Path::new(value["input"].as_str().expect("input")));
    }

    /// A fake render that writes the output the handler then discovers.
    fn writing_runner(calls: RecordedCalls) -> Box<ProgramRunner> {
        recording_runner(calls, |_program, args| {
            let out = args
                .windows(2)
                .find(|pair| pair[0] == "--out-dir")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--out-dir");
            std::fs::write(out.join("demo.render.wav"), b"wav").expect("output");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        })
    }

    /// The room group is forwarded verbatim: preset and quality as names (the
    /// CLI's alias table is the only authority), the JSON as a resolved
    /// absolute path, and the four atmosphere values as numbers.
    /// `ABRAS_SABOTAGE_MCP_RENDER_DROP_GROUPS=1` reds this test.
    #[test]
    fn render_demo_forwards_the_room_group() {
        let repo = installed_repo("render-room");
        std::fs::write(repo.join("room.json"), b"{}").expect("room json");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-room",
                    "room": "concertgebouw",
                    "room_quality": "production",
                    "room_json": "room.json",
                    "room_temp_c": 19.5,
                    "room_rh": 50.0,
                    "co2_ppm": 800,
                    "room_pressure_kpa": 99.5,
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert_eq!(flag_value(args, "--room"), Some("concertgebouw"));
        assert_eq!(flag_value(args, "--room-quality"), Some("production"));
        let room_json = flag_value(args, "--room-json").expect("room json flag");
        assert!(
            room_json.ends_with("room.json") && Path::new(room_json).is_absolute(),
            "{room_json}"
        );
        assert_eq!(flag_value(args, "--room-temp-c"), Some("19.5"));
        assert_eq!(flag_value(args, "--room-rh"), Some("50"));
        assert_eq!(flag_value(args, "--co2-ppm"), Some("800"));
        assert_eq!(flag_value(args, "--room-pressure-kpa"), Some("99.5"));
    }

    /// The installed bundle states the room, atmosphere and PlusCfg itself and
    /// the CLI refuses a flag that disagrees with a loaded bundle, so pinning
    /// any of those groups must skip the convenience default; without them the
    /// bundle is still loaded.
    #[test]
    fn render_demo_skips_the_default_bundle_when_a_bundle_field_is_pinned() {
        let repo = installed_repo("render-bundle-skip");
        let home = scratch("render-bundle-home");
        std::fs::create_dir_all(home.join("abras")).expect("config dir");
        std::fs::write(home.join("abras/profile.json"), b"{}").expect("bundle");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true)
            .with_config_home(home)
            .with_runner(writing_runner(calls.clone()));
        server
            .render_demo(
                &json!({ "out": "render-bundle-skip", "room_temp_c": 19.5 }),
                None,
                &mut |_| {},
            )
            .expect("render with the room group");
        server
            .render_demo(
                &json!({ "out": "render-bundle-skip", "plus_width": 1.2 }),
                None,
                &mut |_| {},
            )
            .expect("render with a Plus parameter");
        server
            .render_demo(&json!({ "out": "render-bundle-skip" }), None, &mut |_| {})
            .expect("render without a group");
        let calls = calls.lock().expect("calls");
        for index in [0, 1] {
            assert!(
                !calls[index].1.iter().any(|arg| arg == "--profile-load"),
                "call {index}: {:?}",
                calls[index].1
            );
        }
        assert!(
            calls[2].1.iter().any(|arg| arg == "--profile-load"),
            "{:?}",
            calls[2].1
        );
    }

    /// The mastering group is forwarded: whole numbers stay whole, negative
    /// dB values are passed as separate argv tokens (the CLI's own
    /// `allow_negative_numbers` admits them), and the limiter family maps to
    /// the flags that exist.
    /// `ABRAS_SABOTAGE_MCP_RENDER_DROP_GROUPS=1` reds this test.
    #[test]
    fn render_demo_forwards_the_mastering_group() {
        let repo = installed_repo("render-mastering");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-mastering",
                    "true_peak": 8,
                    "setpoint": -4,
                    "lookahead": 1.5,
                    "attack": 20,
                    "release": 400,
                    "limit_style": "punchy",
                    "limit_ratio": 8,
                    "limit_clip_db": 1.5,
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert_eq!(flag_value(args, "--true-peak"), Some("8"));
        assert_eq!(flag_value(args, "--setpoint"), Some("-4"));
        assert_eq!(flag_value(args, "--lookahead"), Some("1.5"));
        assert_eq!(flag_value(args, "--attack"), Some("20"));
        assert_eq!(flag_value(args, "--release"), Some("400"));
        assert_eq!(flag_value(args, "--limit-style"), Some("punchy"));
        assert_eq!(flag_value(args, "--limit-ratio"), Some("8"));
        assert_eq!(flag_value(args, "--limit-clip-db"), Some("1.5"));
    }

    /// The upmix group is forwarded, `--upmix` included, and the two boolean
    /// switches become bare flags.
    /// `ABRAS_SABOTAGE_MCP_RENDER_DROP_GROUPS=1` reds this test.
    #[test]
    fn render_demo_forwards_the_upmix_group() {
        let repo = installed_repo("render-upmix");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-upmix",
                    "upmix": true,
                    "upmix_mode": "exact-itu",
                    "upmix_layout": "9.1.6",
                    "upmix_no_stn_assist": true,
                    "upmix_center": 0.9,
                    "upmix_surround": 1.1,
                    "upmix_rear": 0.6,
                    "upmix_tilt": 2.5,
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert!(args.iter().any(|arg| arg == "--upmix"), "{args:?}");
        assert!(
            args.iter().any(|arg| arg == "--upmix-no-stn-assist"),
            "{args:?}"
        );
        assert_eq!(flag_value(args, "--upmix-mode"), Some("exact-itu"));
        assert_eq!(flag_value(args, "--upmix-layout"), Some("9.1.6"));
        assert_eq!(flag_value(args, "--upmix-center"), Some("0.9"));
        assert_eq!(flag_value(args, "--upmix-surround"), Some("1.1"));
        assert_eq!(flag_value(args, "--upmix-rear"), Some("0.6"));
        assert_eq!(flag_value(args, "--upmix-tilt"), Some("2.5"));
    }

    /// The Plus renderer group is forwarded in full: names for the enum-like
    /// flags, numbers for the tuning knobs, bare switches for the booleans and
    /// an explicit `true`/`false` for `--plus-nupola` (the CLI takes a value).
    /// `ABRAS_SABOTAGE_MCP_RENDER_DROP_GROUPS=1` reds this test.
    #[test]
    fn render_demo_forwards_the_plus_group() {
        let repo = installed_repo("render-plus");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-plus",
                    "plus_profile": "cinema",
                    "plus_width": 1.2,
                    "plus_focus": 0.7,
                    "plus_surround": 1.1,
                    "plus_externalize": 0.5,
                    "plus_bass_mono": 120,
                    "plus_bass_trim": -2.5,
                    "plus_decomb": 0.4,
                    "plus_lfe_gain": 3,
                    "plus_lfe_lf_trim": true,
                    "no_lfe_lpf": true,
                    "plus_physics": "hankel-magls",
                    "plus_distance": 2.5,
                    "plus_head_radius": 0.09,
                    "plus_torso_height": 0.27,
                    "plus_pinna_shelf": 1.5,
                    "plus_nupola": false,
                    "plus_slepian": true,
                    "plus_fdn": true,
                    "plus_warped_decorr": true,
                    "ear_canal_mm": 27.5,
                    "exact_ntt": true,
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert_eq!(flag_value(args, "--plus-profile"), Some("cinema"));
        assert_eq!(flag_value(args, "--plus-width"), Some("1.2"));
        assert_eq!(flag_value(args, "--plus-focus"), Some("0.7"));
        assert_eq!(flag_value(args, "--plus-surround"), Some("1.1"));
        assert_eq!(flag_value(args, "--plus-externalize"), Some("0.5"));
        assert_eq!(flag_value(args, "--plus-bass-mono"), Some("120"));
        assert_eq!(flag_value(args, "--plus-bass-trim"), Some("-2.5"));
        assert_eq!(flag_value(args, "--plus-decomb"), Some("0.4"));
        assert_eq!(flag_value(args, "--plus-lfe-gain"), Some("3"));
        assert_eq!(flag_value(args, "--plus-physics"), Some("hankel-magls"));
        assert_eq!(flag_value(args, "--plus-distance"), Some("2.5"));
        assert_eq!(flag_value(args, "--plus-head-radius"), Some("0.09"));
        assert_eq!(flag_value(args, "--plus-torso-height"), Some("0.27"));
        assert_eq!(flag_value(args, "--plus-pinna-shelf"), Some("1.5"));
        assert_eq!(flag_value(args, "--plus-nupola"), Some("false"));
        assert_eq!(flag_value(args, "--ear-canal-mm"), Some("27.5"));
        for bare in [
            "--plus-lfe-lf-trim",
            "--no-lfe-lpf",
            "--plus-slepian",
            "--plus-fdn",
            "--plus-warped-decorr",
            "--exact-ntt",
        ] {
            assert!(
                args.iter().any(|arg| arg == bare),
                "missing {bare}: {args:?}"
            );
        }
    }

    /// The upmix remainder is forwarded, and the six new knobs count as upmix
    /// knobs for the `"upmix": true` requirement.
    /// `ABRAS_SABOTAGE_MCP_RENDER_DROP_GROUPS=1` reds this test.
    #[test]
    fn render_demo_forwards_the_upmix_remainder() {
        let repo = installed_repo("render-upmix-rest");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-upmix-rest",
                    "upmix": true,
                    "upmix_no_lfe": true,
                    "upmix_lfe_hz": 100,
                    "upmix_decorr": 0.5,
                    "upmix_top_hpf": 190,
                    "upmix_top_lpf": 12000,
                    "upmix_wide_pan": 0.3,
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert!(args.iter().any(|arg| arg == "--upmix-no-lfe"), "{args:?}");
        assert_eq!(flag_value(args, "--upmix-lfe-hz"), Some("100"));
        assert_eq!(flag_value(args, "--upmix-decorr"), Some("0.5"));
        assert_eq!(flag_value(args, "--upmix-top-hpf"), Some("190"));
        assert_eq!(flag_value(args, "--upmix-top-lpf"), Some("12000"));
        assert_eq!(flag_value(args, "--upmix-wide-pan"), Some("0.3"));
    }

    /// The mastering remainder: the channel-link knobs take values, while
    /// `--limit` and `--dc-block` are bare switches.
    #[test]
    fn render_demo_forwards_the_mastering_switches() {
        let repo = installed_repo("render-mastering-switches");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        server
            .render_demo(
                &json!({
                    "out": "render-mastering-switches",
                    "link_transient": 40,
                    "link_release": 700,
                    "limit": true,
                    "dc_block": true,
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert_eq!(flag_value(args, "--link-transient"), Some("40"));
        assert_eq!(flag_value(args, "--link-release"), Some("700"));
        assert!(args.iter().any(|arg| arg == "--limit"), "{args:?}");
        assert!(args.iter().any(|arg| arg == "--dc-block"), "{args:?}");
    }

    /// `--no-limit` is the only way to get a meter-only render, so it is its
    /// own bare switch when nothing else asks for a limiter.
    #[test]
    fn render_demo_switches_the_limiter_off_explicitly() {
        let repo = installed_repo("render-no-limit");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        server
            .render_demo(
                &json!({ "out": "render-no-limit", "no_limit": true }),
                None,
                &mut |_| {},
            )
            .expect("render");
        let calls = calls.lock().expect("calls");
        assert!(
            calls[0].1.iter().any(|arg| arg == "--no-limit"),
            "{:?}",
            calls[0].1
        );
    }

    /// `no_limit` with anything that asks for a limiter is the CLI's refusal
    /// (main.rs validate), named here before the spawn.
    #[test]
    fn render_demo_refuses_no_limit_with_a_limiter_request() {
        let repo = installed_repo("render-no-limit-conflict");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let error = server
            .render_demo(
                &json!({ "out": "render-no-limit-conflict", "no_limit": true, "ceiling": -1 }),
                None,
                &mut |_| {},
            )
            .expect_err("no_limit with ceiling must be refused");
        assert_eq!(error.code, "invalid_argument");
        assert!(error.message.contains("no_limit"), "{}", error.message);
        assert!(calls.lock().expect("calls").is_empty(), "no child may run");
    }

    /// A preset name the CLI does not know is refused by the CLI, and its own
    /// rejection text reaches the caller instead of a duplicated alias table
    /// in the server.
    #[test]
    fn render_demo_surfaces_the_cli_rejection_text() {
        let repo = installed_repo("render-reject");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(2),
                stdout: String::new(),
                stderr: "error: invalid value 'concert' for '--room <ROOM>'\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .render_demo(
                &json!({ "out": "render-reject", "room": "concert" }),
                None,
                &mut |_| {},
            )
            .expect_err("a CLI refusal must be a tool error");
        assert_eq!(error.code, "command_failed");
        let tail = error.detail["stderr_tail"].as_str().expect("stderr tail");
        assert!(tail.contains("invalid value 'concert'"), "{tail}");
    }

    /// A value that starts with `-` would be read as a flag by the child's
    /// parser, so it is refused before the spawn.
    #[test]
    fn render_demo_refuses_a_flag_shaped_room_name() {
        let repo = installed_repo("render-flagshape");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let error = server
            .render_demo(
                &json!({ "out": "render-flagshape", "room": "-rf" }),
                None,
                &mut |_| {},
            )
            .expect_err("a flag-shaped value must be refused");
        assert_eq!(error.code, "invalid_argument");
        assert!(calls.lock().expect("calls").is_empty(), "no child may run");
    }

    /// Upmix knobs without `"upmix": true` would be inert in the CLI; the
    /// server refuses the combination instead of rendering without it.
    #[test]
    fn render_demo_refuses_upmix_knobs_without_upmix() {
        let repo = installed_repo("render-upmix-off");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let error = server
            .render_demo(
                &json!({ "out": "render-upmix-off", "upmix_center": 0.9 }),
                None,
                &mut |_| {},
            )
            .expect_err("upmix knobs without upmix must be refused");
        assert_eq!(error.code, "invalid_argument");
        assert!(error.message.contains("upmix"), "{}", error.message);
        assert!(calls.lock().expect("calls").is_empty(), "no child may run");
    }

    /// setpoint already sets both the trim and the ceiling; the CLI refuses
    /// the combination, and the server names it before the spawn.
    #[test]
    fn render_demo_refuses_setpoint_with_gain_or_ceiling() {
        let repo = installed_repo("render-setpoint-conflict");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(writing_runner(calls.clone()));
        let error = server
            .render_demo(
                &json!({ "out": "render-setpoint-conflict", "setpoint": -4, "ceiling": -1 }),
                None,
                &mut |_| {},
            )
            .expect_err("setpoint with ceiling must be refused");
        assert_eq!(error.code, "invalid_argument");
        assert!(error.message.contains("setpoint"), "{}", error.message);
        assert!(calls.lock().expect("calls").is_empty(), "no child may run");
    }

    /// A non-zero render exit is a tool failure even when a file was written.
    /// `ABRAS_SABOTAGE_MCP_RENDER_IGNORE_EXIT=1` accepts it and must turn this
    /// test red.
    #[test]
    fn render_demo_reports_a_failed_render() {
        let repo = installed_repo("render-fail");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, args| {
            let out = args
                .windows(2)
                .find(|pair| pair[0] == "--out-dir")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--out-dir");
            std::fs::write(out.join("demo.wav"), b"wav").expect("output");
            Ok(RunOutput {
                status: Some(3),
                stdout: String::new(),
                stderr: "render failed\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .render_demo(&json!({ "out": "render-fail" }), None, &mut |_| {})
            .expect_err("a failed render must be an error");
        assert_eq!(error.code, "command_failed");
    }

    /// Exit 0 with no written output is a failure: the tool must not claim a
    /// render that produced nothing.
    /// `ABRAS_SABOTAGE_MCP_RENDER_ACCEPT_MISSING_OUTPUT=1` accepts it and must
    /// turn this test red.
    #[test]
    fn render_demo_requires_an_output_file() {
        let repo = installed_repo("render-empty");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: "ok\n".to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .render_demo(&json!({ "out": "render-empty" }), None, &mut |_| {})
            .expect_err("a render with no output must be an error");
        assert_eq!(error.code, "render_missing_output");
    }

    /// `profile_create --sofa` projects the easy-mode settings onto the
    /// installed CLI and writes the bundle at the config path.
    #[test]
    fn profile_create_from_a_sofa_writes_the_bundle() {
        let repo = installed_repo("profile-sofa");
        std::fs::write(repo.join("pp52.sofa"), b"sofa").expect("sofa");
        let home = scratch("profile-home");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let profile = args
                .windows(2)
                .find(|pair| pair[0] == "--profile-save")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--profile-save");
            std::fs::create_dir_all(profile.parent().expect("parent")).expect("profile dir");
            std::fs::write(&profile, b"{}").expect("profile");
            Ok(RunOutput {
                status: Some(0),
                stdout: "wrote profile\n".to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true)
            .with_runner(runner)
            .with_config_home(home.clone());
        let value = server
            .profile_create(&json!({ "sofa": "pp52.sofa" }))
            .expect("profile from sofa");
        assert_eq!(value["source"], "sofa");
        assert_eq!(value["profile_exists"], json!(true));
        assert!(home.join("abras/profile.json").is_file());
        let calls = calls.lock().expect("calls");
        for flag in ["--mode", "--sofa", "--room", "--profile-save"] {
            assert!(
                calls[0].1.iter().any(|arg| arg == flag),
                "missing {flag}: {:?}",
                calls[0].1
            );
        }
    }

    /// A missing SOFA set is refused before any child runs.
    /// `ABRAS_SABOTAGE_MCP_PROFILE_SKIP_SOFA_CHECK=1` accepts it and must turn
    /// this test red.
    #[test]
    fn profile_create_refuses_a_missing_sofa() {
        let repo = installed_repo("profile-missing-sofa");
        let home = scratch("profile-missing-home");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, args| {
            let profile = args
                .windows(2)
                .find(|pair| pair[0] == "--profile-save")
                .map(|pair| PathBuf::from(&pair[1]))
                .expect("--profile-save");
            std::fs::create_dir_all(profile.parent().expect("parent")).expect("profile dir");
            std::fs::write(&profile, b"{}").expect("profile");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true)
            .with_runner(runner)
            .with_config_home(home);
        let error = server
            .profile_create(&json!({ "sofa": "absent.sofa" }))
            .expect_err("a missing SOFA set must be refused");
        assert_eq!(error.code, "sofa_not_found");
    }

    /// A failed `--profile-save` is a tool failure, not a written bundle.
    /// `ABRAS_SABOTAGE_MCP_PROFILE_IGNORE_EXIT=1` accepts it and must turn
    /// this test red.
    #[test]
    fn profile_create_reports_a_failed_sofa_write() {
        let repo = installed_repo("profile-fail");
        std::fs::write(repo.join("pp52.sofa"), b"sofa").expect("sofa");
        let home = scratch("profile-fail-home");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(1),
                stdout: String::new(),
                stderr: "profile failed\n".to_string(),
            })
        });
        let server = server_in(repo, true)
            .with_runner(runner)
            .with_config_home(home);
        let error = server
            .profile_create(&json!({ "sofa": "pp52.sofa" }))
            .expect_err("a failed profile write must be an error");
        assert_eq!(error.code, "command_failed");
    }

    /// A fake export that writes the file named by `flag` (creating its parent
    /// directory) after the call is recorded.
    fn flag_export_runner(calls: RecordedCalls, flag: &'static str) -> Box<ProgramRunner> {
        recording_runner(calls, move |_program, args| {
            let path = PathBuf::from(flag_value(args, flag).expect("export output flag"));
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("export dir");
            }
            std::fs::write(&path, b"export").expect("export artifact");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        })
    }

    /// A fake render that writes one WAV into the `--out-dir` directory, so
    /// `render_demo`'s artifact check is satisfied without a real renderer.
    fn render_output_runner(calls: RecordedCalls) -> Box<ProgramRunner> {
        recording_runner(calls, |_program, args| {
            let dir = PathBuf::from(flag_value(args, "--out-dir").expect("--out-dir"));
            std::fs::create_dir_all(&dir).expect("render out dir");
            std::fs::write(dir.join("render.wav"), b"wav").expect("render output");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        })
    }

    /// `sofa_export` forwards the mesh (absolute), the output and the grid
    /// size, and reports the file the action wrote.
    #[test]
    fn sofa_export_forwards_the_mesh_and_directions() {
        let repo = installed_repo("sofa-export");
        std::fs::write(repo.join("scan.ply"), b"ply").expect("mesh");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo.clone(), true)
            .with_runner(flag_export_runner(calls.clone(), "--sofa-out"));
        let value = server
            .sofa_export(&json!({
                "mesh": "scan.ply",
                "out": "exports/head.sofa",
                "directions": 768,
            }))
            .expect("sofa export");
        assert_eq!(value["exit"], json!(0));
        assert_eq!(value["artifact_exists"], json!(true));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        let mesh = flag_value(args, "--head-mesh").expect("mesh flag");
        assert!(
            Path::new(mesh).is_absolute() && mesh.ends_with("scan.ply"),
            "{mesh}"
        );
        assert_eq!(flag_value(args, "--sofa-directions"), Some("768"));
        let out = flag_value(args, "--sofa-out").expect("out flag");
        assert_eq!(Path::new(out), repo.join("exports/head.sofa"), "{out}");
    }

    /// The bake target and fit groups are forwarded verbatim, and the artifact
    /// is the CLI's `<stem>.hptf.sofa` beside the input set.
    #[test]
    fn hptf_bake_forwards_the_target_and_fit_groups() {
        let repo = installed_repo("hptf-bake");
        for file in ["set.sofa", "base.csv", "sigma.csv", "source.csv"] {
            std::fs::write(repo.join(file), b"data").expect("fixture");
        }
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let sofa = PathBuf::from(flag_value(args, "--sofa").expect("sofa"));
            std::fs::write(beside_stem(&sofa, ".hptf.sofa"), b"sofa").expect("artifact");
            std::fs::write(beside_stem(&sofa, ".hptf.json"), b"{}").expect("sidecar");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo.clone(), true).with_runner(runner);
        let value = server
            .hptf_bake(&json!({
                "sofa": "set.sofa",
                "target_preset": "harman-2018",
                "target_base": "base.csv",
                "target_family": "diffuse",
                "target_bass": 3.5,
                "target_policy": "iso226",
                "iso226_playback_phon": 65.0,
                "fec_prior": "open",
                "fec_uncertainty": "off",
                "regularize": "on",
                "canal_gain_db": 2.0,
                "stand_to_ear": "blocked",
                "stand_to_ear_source": "measured",
                "stand_to_ear_source_file": "source.csv",
                "sigma_r": "sigma.csv",
                "ab_dir": "ab-sets",
            }))
            .expect("bake");
        assert_eq!(value["exit"], json!(0));
        assert_eq!(value["sidecar_exists"], json!(true));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert!(args.iter().any(|arg| arg == "--hptf-bake"), "{args:?}");
        assert_eq!(flag_value(args, "--target-preset"), Some("harman-2018"));
        assert_eq!(flag_value(args, "--target-family"), Some("diffuse"));
        assert_eq!(flag_value(args, "--target-bass"), Some("3.5"));
        assert_eq!(flag_value(args, "--target-policy"), Some("iso226"));
        assert_eq!(flag_value(args, "--iso226-playback-phon"), Some("65"));
        assert_eq!(flag_value(args, "--fec-prior"), Some("open"));
        assert_eq!(flag_value(args, "--fec-uncertainty"), Some("off"));
        assert_eq!(flag_value(args, "--regularize"), Some("on"));
        assert_eq!(flag_value(args, "--canal-gain-db"), Some("2"));
        assert_eq!(flag_value(args, "--stand-to-ear"), Some("blocked"));
        assert_eq!(flag_value(args, "--stand-to-ear-source"), Some("measured"));
        let source = flag_value(args, "--stand-to-ear-source-file").expect("source file");
        assert!(
            Path::new(source).is_absolute() && source.ends_with("source.csv"),
            "{source}"
        );
        let sigma = flag_value(args, "--sigma-r").expect("sigma");
        assert!(sigma.ends_with("sigma.csv"), "{sigma}");
        let ab = flag_value(args, "--hptf-ab-dir").expect("ab dir");
        assert_eq!(Path::new(ab), repo.join("ab-sets"));
    }

    /// `hptf_sweep` forwards the sweep, the reference, the analysis shape and
    /// the output path, and reports the written set.
    #[test]
    fn hptf_sweep_forwards_the_measurement_group() {
        let repo = installed_repo("hptf-sweep");
        std::fs::write(repo.join("sweep.wav"), b"wav").expect("sweep");
        std::fs::write(repo.join("ref.wav"), b"wav").expect("ref");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo.clone(), true)
            .with_runner(flag_export_runner(calls.clone(), "--hptf-sweep-out"));
        let value = server
            .hptf_sweep(&json!({
                "sweep": "sweep.wav",
                "ref": "ref.wav",
                "out": "exports/measured.sofa",
                "start_hz": 30.0,
                "end_hz": 18000.0,
                "duration_s": 7.5,
                "ref_freq_hz": 900.0,
                "smoothing_octaves": 0.0833333,
                "fft_size": 32768,
                "ir_length": 8192,
                "pre_roll": 32,
            }))
            .expect("sweep");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        let sweep = flag_value(args, "--hptf-sweep").expect("sweep flag");
        assert!(
            Path::new(sweep).is_absolute() && sweep.ends_with("sweep.wav"),
            "{sweep}"
        );
        assert_eq!(flag_value(args, "--hptf-sweep-start-hz"), Some("30"));
        assert_eq!(flag_value(args, "--hptf-sweep-end-hz"), Some("18000"));
        assert_eq!(flag_value(args, "--hptf-sweep-duration-s"), Some("7.5"));
        assert_eq!(flag_value(args, "--hptf-ref-freq-hz"), Some("900"));
        assert_eq!(
            flag_value(args, "--hptf-smoothing-octaves"),
            Some("0.0833333")
        );
        assert_eq!(flag_value(args, "--hptf-fft-size"), Some("32768"));
        assert_eq!(flag_value(args, "--hptf-ir-length"), Some("8192"));
        assert_eq!(flag_value(args, "--hptf-pre-roll"), Some("32"));
        let reference = flag_value(args, "--hptf-sweep-ref").expect("ref flag");
        assert!(reference.ends_with("ref.wav"), "{reference}");
    }

    /// The HeSuVi export reports the APO `config.txt` as its artifact and
    /// forwards the device rate.
    #[test]
    fn hesuvi_export_reports_the_apo_config() {
        let repo = installed_repo("hesuvi");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let dir = PathBuf::from(flag_value(args, "--hesuvi-out").expect("hesuvi dir"));
            std::fs::create_dir_all(&dir).expect("hesuvi dir");
            std::fs::write(dir.join("config.txt"), b"Include: hr.wav\n").expect("config");
            std::fs::write(dir.join("hr.wav"), b"wav").expect("wav");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo.clone(), true).with_runner(runner);
        let value = server
            .hesuvi_export(&json!({
                "sofa": "set.sofa",
                "out": "hesuvi-out",
                "rate": 48000,
            }))
            .expect("hesuvi export");
        assert_eq!(value["exit"], json!(0));
        let artifact = Path::new(value["artifact"].as_str().expect("artifact"));
        assert!(artifact.ends_with("hesuvi-out/config.txt"), "{artifact:?}");
        let calls = calls.lock().expect("calls");
        assert_eq!(flag_value(&calls[0].1, "--hesuvi-rate"), Some("48000"));
    }

    /// The downstream bridge derives its output from the canonical recipe key,
    /// while the caller's spelling is forwarded unchanged.
    #[test]
    fn downstream_eq_derives_the_output_from_the_canonical_recipe() {
        let repo = installed_repo("downstream");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        std::fs::write(repo.join("base.csv"), b"knots").expect("base");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let sofa = PathBuf::from(flag_value(args, "--sofa").expect("sofa"));
            std::fs::write(beside_stem(&sofa, ".downstream-kb5000-7.sofa"), b"sofa")
                .expect("artifact");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo.clone(), true).with_runner(runner);
        let value = server
            .downstream_eq(&json!({
                "sofa": "set.sofa",
                "target": "kb5000_7",
                "target_base": "base.csv",
            }))
            .expect("downstream eq");
        assert_eq!(value["exit"], json!(0));
        let artifact = Path::new(value["artifact"].as_str().expect("artifact"));
        assert_eq!(
            artifact,
            repo.join("set.downstream-kb5000-7.sofa"),
            "{artifact:?}"
        );
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert_eq!(flag_value(args, "--downstream-eq"), Some("kb5000_7"));
        assert!(flag_value(args, "--target-base").is_some(), "{args:?}");
    }

    /// A recipe outside the CLI's own catalogue is refused before any run, so
    /// the derived artifact path is never guessed.
    #[test]
    fn downstream_eq_refuses_an_unknown_recipe() {
        let repo = installed_repo("downstream-unknown");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .downstream_eq(&json!({ "sofa": "set.sofa", "target": "no-such-recipe" }))
            .expect_err("an unknown recipe must be refused");
        assert_eq!(error.code, "invalid_argument");
    }

    /// A CSV measurement file is resolved to an absolute path, and the model
    /// name, ensemble mode and target are forwarded.
    #[test]
    fn headphone_eq_forwards_the_model_and_ensemble() {
        let repo = installed_repo("headphone");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        std::fs::create_dir_all(repo.join("models")).expect("models");
        std::fs::write(repo.join("models/phone.csv"), b"frequency,raw\n").expect("csv");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let sofa = PathBuf::from(flag_value(args, "--sofa").expect("sofa"));
            std::fs::write(beside_stem(&sofa, ".headphone.sofa"), b"sofa").expect("artifact");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .headphone_eq(&json!({
                "sofa": "set.sofa",
                "headphone": "models/phone.csv",
                "ensemble": "median",
                "target_preset": "flat",
            }))
            .expect("headphone eq");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        let model = flag_value(args, "--headphone").expect("model");
        assert!(
            Path::new(model).is_absolute() && model.ends_with("models/phone.csv"),
            "{model}"
        );
        assert_eq!(flag_value(args, "--headphone-ensemble"), Some("median"));
        assert_eq!(flag_value(args, "--target-preset"), Some("flat"));
    }

    /// The PEQ export runs a bake and forwards the band count, the Bank IIR
    /// output and the target group.
    #[test]
    fn peq_export_forwards_the_filter_bank_flags() {
        let repo = installed_repo("peq");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        std::fs::write(repo.join("base.csv"), b"knots").expect("base");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo.clone(), true)
            .with_runner(flag_export_runner(calls.clone(), "--peq-out"));
        let value = server
            .peq_export(&json!({
                "sofa": "set.sofa",
                "out": "eq/preset.txt",
                "bands": 12,
                "bank_out": "eq/bank.txt",
                "target_preset": "harman-2018",
                "target_base": "base.csv",
            }))
            .expect("peq export");
        assert_eq!(value["exit"], json!(0));
        let calls = calls.lock().expect("calls");
        let args = &calls[0].1;
        assert!(args.iter().any(|arg| arg == "--hptf-bake"), "{args:?}");
        assert_eq!(flag_value(args, "--peq-bands"), Some("12"));
        let bank = flag_value(args, "--peq-bank-out").expect("bank");
        assert_eq!(Path::new(bank), repo.join("eq/bank.txt"));
        assert_eq!(flag_value(args, "--target-preset"), Some("harman-2018"));
    }

    /// The export tools refuse an absent required input before running.
    #[test]
    fn export_tools_require_their_input_set() {
        let repo = installed_repo("export-required");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .hptf_bake(&json!({}))
            .expect_err("hptf_bake needs a sofa set");
        assert_eq!(error.code, "invalid_argument");
        let error = server
            .sofa_export(&json!({}))
            .expect_err("sofa_export needs a mesh");
        assert_eq!(error.code, "invalid_argument");
        let error = server
            .peq_export(&json!({}))
            .expect_err("peq_export needs a sofa set");
        assert_eq!(error.code, "invalid_argument");
    }

    /// An action that exits 0 without writing its declared artifact is a tool
    /// failure, never a reported file.
    /// `ABRAS_SABOTAGE_MCP_EXPORT_SKIP_ARTIFACT=1` accepts it and must turn
    /// this test red.
    #[test]
    fn export_tools_report_a_missing_artifact() {
        let repo = installed_repo("export-missing");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .hesuvi_export(&json!({ "sofa": "set.sofa", "out": "empty-hesuvi" }))
            .expect_err("a missing artifact must be an error");
        assert_eq!(error.code, "export_missing_artifact");
    }

    /// A non-zero export is `command_failed` with the child's stderr.
    /// `ABRAS_SABOTAGE_MCP_EXPORT_IGNORE_EXIT=1` moves the failure to the
    /// artifact check and must turn this test red.
    #[test]
    fn export_tools_surface_a_failed_action() {
        let repo = installed_repo("export-fail");
        std::fs::write(repo.join("set.sofa"), b"sofa").expect("set");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(2),
                stdout: String::new(),
                stderr: "target refused\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .hesuvi_export(&json!({ "sofa": "set.sofa", "out": "fail-hesuvi" }))
            .expect_err("a failed export must be an error");
        assert_eq!(error.code, "command_failed");
        assert_eq!(error.detail["stderr_tail"], json!("target refused"));
    }

    // ---------------------------------------------------------------------
    // Wave C: render_demo's XTC/ambisonic/head, enhancement and conversion
    // groups; the bridge, device_status, monitor_run and daemon_plan tools;
    // scan_run's ear-graft and HUTUBS groups. Every child is scripted.
    // ---------------------------------------------------------------------

    /// The XTC group reaches the CLI verbatim, and `render_flags` returns it.
    #[test]
    fn render_demo_forwards_the_xtc_group() {
        let repo = installed_repo("render-xtc");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(render_output_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-xtc-out",
                    "xtc": true,
                    "xtc_span_deg": 18.0,
                    "xtc_dist_m": 1.1,
                    "xtc_reg_beta": 0.03,
                    "xtc_bass_hz": 140.0
                }),
                None,
                &mut |_| {},
            )
            .expect("xtc render");
        assert_eq!(value["ok"], json!(true), "{value}");
        let args = &calls.lock().expect("calls")[0].1;
        assert!(args.iter().any(|arg| arg == "--xtc"), "{args:?}");
        assert_eq!(flag_value(args, "--xtc-span-deg"), Some("18"));
        assert_eq!(flag_value(args, "--xtc-dist-m"), Some("1.1"));
        assert_eq!(flag_value(args, "--xtc-reg-beta"), Some("0.03"));
        assert_eq!(flag_value(args, "--xtc-bass-hz"), Some("140"));
    }

    /// A supplied input renders instead of the demo tone, and the ambisonic,
    /// measured-head and GPU-precision flags are forwarded.
    #[test]
    fn render_demo_forwards_the_bus_head_and_precision_group() {
        let repo = installed_repo("render-head");
        std::fs::write(repo.join("bus.wav"), b"bus").expect("bus input");
        std::fs::write(repo.join("head.sofa"), b"sofa").expect("head");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo.clone(), true).with_runner(render_output_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-head-out",
                    "input": "bus.wav",
                    "input_ambisonic": true,
                    "ambisonic_routing": "hoa7",
                    "sofa": "head.sofa",
                    "sofa_itd_radius_mm": 92.5,
                    "sofa_source_radius_mm": 90.0,
                    "masked_magls": true,
                    "cuda_precision": "fp8"
                }),
                None,
                &mut |_| {},
            )
            .expect("bus render");
        assert_eq!(value["ok"], json!(true), "{value}");
        assert_eq!(
            value["input"],
            json!(repo.join("bus.wav").display().to_string())
        );
        let args = &calls.lock().expect("calls")[0].1;
        assert_eq!(args[0], repo.join("bus.wav").display().to_string());
        assert!(
            args.iter().any(|arg| arg == "--input-ambisonic"),
            "{args:?}"
        );
        assert_eq!(flag_value(args, "--ambisonic-routing"), Some("hoa7"));
        assert_eq!(
            flag_value(args, "--sofa"),
            Some(repo.join("head.sofa").display().to_string().as_str())
        );
        assert_eq!(flag_value(args, "--sofa-itd-radius-mm"), Some("92.5"));
        assert_eq!(flag_value(args, "--sofa-source-radius-mm"), Some("90"));
        assert!(args.iter().any(|arg| arg == "--masked-magls"), "{args:?}");
        assert_eq!(flag_value(args, "--cuda-precision"), Some("fp8"));
    }

    /// Every mastering-tail enhancement group is forwarded, knob by knob.
    #[test]
    fn render_demo_forwards_the_enhancement_groups() {
        let repo = installed_repo("render-enhance");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(render_output_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-enh-out",
                    "vbass": true,
                    "vbass_cutoff": 90.0,
                    "vbass_amount": 0.5,
                    "detail": true,
                    "detail_tilt": 2.5,
                    "unmask": true,
                    "unmask_max_db": 5.0,
                    "vbe": true,
                    "vbe_harmonics": 5,
                    "vbe_comp_ratio": 4.0,
                    "retinex": true,
                    "retinex_intensity": 0.4,
                    "assess": "studio-monitor"
                }),
                None,
                &mut |_| {},
            )
            .expect("enhancement render");
        assert_eq!(value["ok"], json!(true), "{value}");
        let args = &calls.lock().expect("calls")[0].1;
        for flag in ["--vbass", "--detail", "--unmask", "--vbe", "--retinex"] {
            assert!(
                args.iter().any(|arg| arg == flag),
                "{flag} missing: {args:?}"
            );
        }
        assert_eq!(flag_value(args, "--vbass-cutoff"), Some("90"));
        assert_eq!(flag_value(args, "--vbass-amount"), Some("0.5"));
        assert_eq!(flag_value(args, "--detail-tilt"), Some("2.5"));
        assert_eq!(flag_value(args, "--unmask-max-db"), Some("5"));
        assert_eq!(flag_value(args, "--vbe-harmonics"), Some("5"));
        assert_eq!(flag_value(args, "--vbe-comp-ratio"), Some("4"));
        assert_eq!(flag_value(args, "--retinex-intensity"), Some("0.4"));
        assert_eq!(flag_value(args, "--assess"), Some("studio-monitor"));
    }

    /// The conversion/IO group is forwarded: depth, dither, IR convolution,
    /// channel order, rate, hashing and the JSON report.
    #[test]
    fn render_demo_forwards_the_conversion_group() {
        let repo = installed_repo("render-io");
        std::fs::write(repo.join("ir.wav"), b"ir").expect("ir");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let server = server_in(repo, true).with_runner(render_output_runner(calls.clone()));
        let value = server
            .render_demo(
                &json!({
                    "out": "render-io-out",
                    "rate": 44100,
                    "depth": "32f",
                    "precision": 28.0,
                    "dither": "shibata",
                    "no_metadata": true,
                    "resample_dither": "triangular",
                    "resample_depth": "32f",
                    "cheby": true,
                    "ir": "ir.wav",
                    "ir_norm": 2.0,
                    "ir_wet": 1.0,
                    "ir_dry": 0.1,
                    "ir_length": 0.5,
                    "ir_gtype": "rms",
                    "ir_minp": 512,
                    "ir_maxp": 4096,
                    "order": "FL,FR",
                    "threads": 4,
                    "block": 8192,
                    "queue": 32,
                    "sha256": true,
                    "json": true
                }),
                None,
                &mut |_| {},
            )
            .expect("conversion render");
        assert_eq!(value["ok"], json!(true), "{value}");
        let args = &calls.lock().expect("calls")[0].1;
        assert_eq!(flag_value(args, "--rate"), Some("44100"));
        assert_eq!(flag_value(args, "--depth"), Some("32f"));
        assert_eq!(flag_value(args, "--precision"), Some("28"));
        assert_eq!(flag_value(args, "--dither"), Some("shibata"));
        assert_eq!(flag_value(args, "--resample-dither"), Some("triangular"));
        assert_eq!(flag_value(args, "--resample-depth"), Some("32f"));
        assert_eq!(flag_value(args, "--ir-gtype"), Some("rms"));
        assert_eq!(flag_value(args, "--ir-minp"), Some("512"));
        assert_eq!(flag_value(args, "--order"), Some("FL,FR"));
        assert_eq!(flag_value(args, "--threads"), Some("4"));
        assert_eq!(flag_value(args, "--block"), Some("8192"));
        assert_eq!(flag_value(args, "--queue"), Some("32"));
        for flag in ["--no-metadata", "--cheby", "--sha256", "--json"] {
            assert!(
                args.iter().any(|arg| arg == flag),
                "{flag} missing: {args:?}"
            );
        }
    }

    /// The new groups refuse their own contradictions in the caller's
    /// vocabulary instead of surfacing a clap error from the child.
    #[test]
    fn render_demo_refuses_conflicting_and_orphan_groups() {
        let repo = installed_repo("render-refuse");
        let server = server_in(repo, true);
        for (arguments, fragment) in [
            (
                json!({ "xtc": true, "xtc_stereo": true }),
                "two different XTC modes",
            ),
            (json!({ "xtc_span_deg": 20.0 }), "need xtc or xtc_stereo"),
            (json!({ "masked_magls": true }), "requires sofa"),
            (json!({ "vbe_amount": 0.4 }), "parameters need"),
            (
                json!({ "ambisonic_routing": "hoa7" }),
                "requires input_ambisonic",
            ),
            (json!({ "input_ambisonic": true }), "needs an input file"),
        ] {
            let error = server
                .render_demo(&arguments, None, &mut |_| {})
                .expect_err("a conflict must be refused");
            assert_eq!(error.code, "invalid_argument", "{arguments}");
            assert!(
                error.message.contains(fragment),
                "{arguments}: {}",
                error.message
            );
        }
    }

    /// `bridge probe` parses the CLI's JSON report and forwards `--json`.
    #[test]
    fn bridge_probe_returns_the_plugin_report() {
        let repo = installed_repo("bridge-probe");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                // The plugin host banners its bridges on stdout before the
                // pretty-printed report, exactly as the real CLI does.
                stdout: "harletty-dolby-bridge 0.9.0\n\n{\n  \"dir\": \"/plugins\",\n  \
                         \"usable\": true,\n  \"plugins\": [],\n  \"codecs\": []\n}\n"
                    .to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .bridge(&json!({ "action": "probe" }), None, &mut |_| {})
            .expect("probe");
        assert_eq!(value["ok"], json!(true), "{value}");
        assert_eq!(value["report"]["usable"], json!(true));
        let args = &calls.lock().expect("calls")[0].1;
        assert!(args.iter().any(|arg| arg == "--bridge-probe"), "{args:?}");
        assert!(args.iter().any(|arg| arg == "--json"), "{args:?}");
    }

    /// `bridge decode` requires exit 0 and a discovered `.bridge.wav`, and
    /// returns the CLI's per-file report.
    /// `ABRAS_SABOTAGE_MCP_BRIDGE_SKIP_ARTIFACT=1` accepts the missing file
    /// and must turn this test red.
    #[test]
    fn bridge_decode_reports_the_written_artifact() {
        let repo = installed_repo("bridge-decode");
        std::fs::write(repo.join("take.thd"), b"thd").expect("take");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let dir = PathBuf::from(flag_value(args, "--out-dir").expect("--out-dir"));
            std::fs::create_dir_all(&dir).expect("bridge out");
            std::fs::write(dir.join("take.bridge.wav"), b"wav").expect("bridge wav");
            std::fs::write(dir.join("take.bridge.oamd.json"), b"{}").expect("sidecar");
            Ok(RunOutput {
                status: Some(0),
                stdout: "{\"source\":\"take.thd\",\"codec\":\"truehd\",\"frames\":3}\n".to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .bridge(
                &json!({ "action": "decode", "input": "take.thd", "out": "bridge-dec" }),
                None,
                &mut |_| {},
            )
            .expect("decode");
        assert_eq!(value["ok"], json!(true), "{value}");
        let artifacts = value["artifacts"].as_array().expect("artifacts");
        assert_eq!(artifacts.len(), 1, "{value}");
        assert!(
            artifacts[0].as_str().unwrap().ends_with("take.bridge.wav"),
            "{value}"
        );
        assert_eq!(value["reports"][0]["codec"], json!("truehd"));
    }

    /// A decode that exits 0 without writing a bridge file is an error.
    #[test]
    fn bridge_decode_requires_the_artifact() {
        let repo = installed_repo("bridge-missing");
        std::fs::write(repo.join("take.thd"), b"thd").expect("take");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .bridge(
                &json!({ "action": "decode", "input": "take.thd", "out": "bridge-empty" }),
                None,
                &mut |_| {},
            )
            .expect_err("a missing bridge file must be an error");
        assert_eq!(error.code, "export_missing_artifact");
    }

    /// A bridge action that exits non-zero is `command_failed` with the child's
    /// stderr. `ABRAS_SABOTAGE_MCP_BRIDGE_IGNORE_EXIT=1` accepts it and must
    /// turn this test red.
    #[test]
    fn bridge_surfaces_a_failed_action() {
        let repo = installed_repo("bridge-fail");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(3),
                stdout: String::new(),
                stderr: "error: no decodable audio in take.thd\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .bridge(&json!({ "action": "probe" }), None, &mut |_| {})
            .expect_err("a failed bridge action must be an error");
        assert_eq!(error.code, "command_failed");
        assert_eq!(
            error.detail["stderr_tail"],
            json!("error: no decodable audio in take.thd")
        );
    }

    /// `bridge render` forwards the bed layout and mode, and only render may
    /// name them.
    #[test]
    fn bridge_render_forwards_the_layout_and_mode() {
        let repo = installed_repo("bridge-render");
        std::fs::write(repo.join("take.thd"), b"thd").expect("take");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let dir = PathBuf::from(flag_value(args, "--out-dir").expect("--out-dir"));
            std::fs::create_dir_all(&dir).expect("bridge out");
            std::fs::write(dir.join("take.bridge.9.1.6.wav"), b"wav").expect("bed wav");
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo.clone(), true).with_runner(runner);
        let value = server
            .bridge(
                &json!({
                    "action": "render",
                    "input": "take.thd",
                    "out": "bridge-render-out",
                    "bridge_layout": "9.1.6",
                    "bridge_mode": "bed"
                }),
                None,
                &mut |_| {},
            )
            .expect("render");
        assert_eq!(value["ok"], json!(true), "{value}");
        let args = &calls.lock().expect("calls")[0].1;
        assert!(args.iter().any(|arg| arg == "--bridge-render"), "{args:?}");
        assert_eq!(flag_value(args, "--bridge-layout"), Some("9.1.6"));
        assert_eq!(flag_value(args, "--bridge-mode"), Some("bed"));
        // The layout/mode pair is render-only.
        let error = server
            .bridge(
                &json!({
                    "action": "decode",
                    "input": "take.thd",
                    "bridge_layout": "7.1.4"
                }),
                None,
                &mut |_| {},
            )
            .expect_err("layout without render must be refused");
        assert_eq!(error.code, "invalid_argument");
    }

    /// `device_status` reports both verbs, including a host with no device.
    #[test]
    fn device_status_reports_caps_and_devices() {
        let repo = installed_repo("device-status");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, args| {
            if args.first().is_some_and(|arg| arg == "--caps") {
                Ok(RunOutput {
                    status: Some(0),
                    stdout: "ffmpeg 7.1 with libsoxr\n".to_string(),
                    stderr: String::new(),
                })
            } else {
                Ok(RunOutput {
                    status: Some(1),
                    stdout: String::new(),
                    stderr: "no output devices found\n".to_string(),
                })
            }
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server.device_status().expect("device status");
        assert_eq!(value["caps"]["succeeded"], json!(true));
        assert_eq!(value["caps"]["text"], json!("ffmpeg 7.1 with libsoxr\n"));
        assert_eq!(value["devices"]["succeeded"], json!(false));
        assert_eq!(value["devices"]["exit"], json!(1));
        assert_eq!(
            value["devices"]["stderr_tail"],
            json!("no output devices found")
        );
    }

    /// `monitor_run` treats the deadline kill as the contract, not a failure.
    /// `ABRAS_SABOTAGE_MCP_MONITOR_TIMEOUT_ERROR=1` reports it as an error and
    /// must turn this test red.
    #[test]
    fn monitor_run_reports_the_deadline_as_success() {
        let repo = installed_repo("monitor-timeout");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, _args| {
            Err(ToolError::new(
                "timeout",
                "abras --monitor: exceeded its 2 s deadline and was killed",
            ))
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .monitor_run(&json!({ "device": "speakers", "timeout_secs": 2 }))
            .expect("monitor deadline");
        assert_eq!(value["ok"], json!(true), "{value}");
        assert_eq!(value["timed_out"], json!(true));
        assert_eq!(value["device"], json!("speakers"));
        let args = &calls.lock().expect("calls")[0].1;
        assert!(args.iter().any(|arg| arg == "--monitor"), "{args:?}");
        assert_eq!(flag_value(args, "--device"), Some("speakers"));
    }

    /// A device refusal is `command_failed` with the child's stderr.
    #[test]
    fn monitor_run_surfaces_a_refused_device() {
        let repo = installed_repo("monitor-fail");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(2),
                stdout: String::new(),
                stderr: "error: no such device\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .monitor_run(&json!({ "device": "missing", "timeout_secs": 2 }))
            .expect_err("a refused device must be an error");
        assert_eq!(error.code, "command_failed");
        assert_eq!(error.detail["stderr_tail"], json!("error: no such device"));
    }

    /// The ear-graft pair replaces the capture verb and forwards every skull
    /// and seed flag.
    #[test]
    fn scan_run_ear_graft_forwards_the_burst_pair() {
        let repo = installed_repo("scan-ear");
        std::fs::create_dir_all(repo.join("left")).expect("left burst");
        std::fs::create_dir_all(repo.join("right")).expect("right burst");
        std::fs::write(repo.join("left.json"), b"{}").expect("left seeds");
        std::fs::write(repo.join("right.json"), b"{}").expect("right seeds");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let out = PathBuf::from(flag_value(args, "--out").expect("--out"));
            std::fs::write(&out, b"obj").expect("mesh");
            Ok(RunOutput {
                status: Some(0),
                stdout: "graft complete\n".to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo.clone(), true).with_runner(runner);
        let value = server
            .scan_run(
                &json!({
                    "left_burst": "left",
                    "right_burst": "right",
                    "left_landmarks": "left.json",
                    "right_landmarks": "right.json",
                    "head_width_mm": 150.0,
                    "head_height_mm": 210.0,
                    "head_depth_mm": 200.0,
                    "out": "scan-ear/head.obj"
                }),
                None,
                &mut |_| {},
            )
            .expect("ear graft");
        assert_eq!(value["ok"], json!(true), "{value}");
        assert_eq!(value["mode"], json!("ear-graft"));
        assert_eq!(value["artifact_exists"], json!(true));
        let args = &calls.lock().expect("calls")[0].1;
        assert!(
            !args.iter().any(|arg| arg == "--dng" || arg == "--burst"),
            "{args:?}"
        );
        assert_eq!(
            flag_value(args, "--left-burst"),
            Some(repo.join("left").display().to_string().as_str())
        );
        assert_eq!(flag_value(args, "--head-width-mm"), Some("150"));
        assert_eq!(flag_value(args, "--head-depth-mm"), Some("200"));
        assert_eq!(
            flag_value(args, "--left-landmarks"),
            Some(repo.join("left.json").display().to_string().as_str())
        );
    }

    /// The ear-graft shape is validated as one document: both bursts, all
    /// three skull dimensions, and one seed source.
    #[test]
    fn scan_run_ear_graft_refuses_incomplete_documents() {
        let repo = installed_repo("scan-ear-refuse");
        std::fs::create_dir_all(repo.join("left")).expect("left burst");
        std::fs::create_dir_all(repo.join("right")).expect("right burst");
        std::fs::create_dir_all(repo.join("capture")).expect("capture");
        std::fs::write(repo.join("capture/frame.dng"), b"dng").expect("frame");
        let server = server_in(repo, true);
        for (arguments, fragment) in [
            (json!({ "left_burst": "left" }), "must be given together"),
            (
                json!({
                    "left_burst": "left",
                    "right_burst": "right",
                    "head_width_mm": 150.0,
                    "head_height_mm": 210.0,
                    "head_depth_mm": 200.0
                }),
                "seed files or auto_landmarks",
            ),
            (
                json!({ "capture": "capture", "head_width_mm": 150.0 }),
                "require left_burst/right_burst",
            ),
            (
                json!({ "capture": "capture", "left_burst": "left", "right_burst": "right" }),
                "conflicts with the ear-graft burst pair",
            ),
        ] {
            let error = server
                .scan_run(&arguments, None, &mut |_| {})
                .expect_err("an incomplete ear graft must be refused");
            assert_eq!(error.code, "invalid_argument", "{arguments}");
            assert!(
                error.message.contains(fragment),
                "{arguments}: {}",
                error.message
            );
        }
    }

    /// `match_hutubs` alone ranks listeners and exports the ranked SOFA; the
    /// exported file is the run's artifact.
    #[test]
    fn scan_run_match_hutubs_exports_the_ranked_sofa() {
        let repo = installed_repo("scan-hutubs");
        std::fs::write(repo.join("hutubs.csv"), b"x1,x2\n").expect("csv");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, args| {
            let sofa = PathBuf::from(flag_value(args, "--sofa-out").expect("--sofa-out"));
            std::fs::write(&sofa, b"sofa").expect("ranked sofa");
            Ok(RunOutput {
                status: Some(0),
                stdout: "1 pp52 12.3\n".to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo.clone(), true).with_runner(runner);
        let value = server
            .scan_run(
                &json!({
                    "match_hutubs": true,
                    "hutubs_csv": "hutubs.csv",
                    "sofa_out": "scan-h/pp52.sofa",
                    "top_k": 3
                }),
                None,
                &mut |_| {},
            )
            .expect("hutubs match");
        assert_eq!(value["ok"], json!(true), "{value}");
        assert_eq!(value["mode"], json!("hutubs"));
        assert!(
            value["artifact"].as_str().unwrap().ends_with("pp52.sofa"),
            "{value}"
        );
        assert_eq!(value["artifact_exists"], json!(true));
        let args = &calls.lock().expect("calls")[0].1;
        assert!(args.iter().any(|arg| arg == "--match-hutubs"), "{args:?}");
        assert_eq!(flag_value(args, "--top-k"), Some("3"));
        assert_eq!(
            flag_value(args, "--hutubs-csv"),
            Some(repo.join("hutubs.csv").display().to_string().as_str())
        );
    }

    /// A scan that exits 0 without writing the mesh it promised is an error.
    /// `ABRAS_SABOTAGE_MCP_SCAN_SKIP_ARTIFACT=1` accepts it and must turn this
    /// test red.
    #[test]
    fn scan_run_requires_the_mesh_artifact() {
        let repo = installed_repo("scan-artifact");
        std::fs::create_dir_all(repo.join("capture")).expect("capture");
        std::fs::write(repo.join("capture/frame.dng"), b"dng").expect("frame");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: String::new(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .scan_run(&json!({ "capture": "capture" }), None, &mut |_| {})
            .expect_err("a missing mesh must be an error");
        assert_eq!(error.code, "export_missing_artifact");
    }

    /// `daemon_plan` returns the dry-run text and forwards the startup flags.
    #[test]
    fn daemon_plan_returns_the_dry_run_text() {
        let repo = installed_repo("daemon-plan");
        let calls: RecordedCalls = Arc::new(Mutex::new(Vec::new()));
        let runner = recording_runner(calls.clone(), |_program, _args| {
            Ok(RunOutput {
                status: Some(0),
                stdout: "abras-pipewire configuration (dry run: no server contacted)\n  node name:      abras\n"
                    .to_string(),
                stderr: String::new(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let value = server
            .daemon_plan(&json!({
                "rate": 48000,
                "quantum": 256,
                "xtc": true,
                "xtc_span_deg": 18.0,
                "unmask": true,
                "assess": "studio-monitor",
                "node_name": "abras"
            }))
            .expect("daemon plan");
        assert_eq!(value["ok"], json!(true), "{value}");
        assert_eq!(value["lines"], json!(2));
        let args = &calls.lock().expect("calls")[0].1;
        assert!(args.iter().any(|arg| arg == "--print-config"), "{args:?}");
        assert_eq!(flag_value(args, "--rate"), Some("48000"));
        assert_eq!(flag_value(args, "--quantum"), Some("256"));
        assert_eq!(flag_value(args, "--xtc-span-deg"), Some("18"));
        assert_eq!(flag_value(args, "--node-name"), Some("abras"));
        assert!(args.iter().any(|arg| arg == "--unmask"), "{args:?}");
        assert_eq!(flag_value(args, "--assess"), Some("studio-monitor"));
    }

    /// A refused startup configuration is `command_failed` with the daemon's
    /// stderr, never an empty plan.
    #[test]
    fn daemon_plan_surfaces_a_refused_configuration() {
        let repo = installed_repo("daemon-plan-fail");
        let runner = recording_runner(Arc::new(Mutex::new(Vec::new())), |_program, _args| {
            Ok(RunOutput {
                status: Some(2),
                stdout: String::new(),
                stderr: "config: --xtc is refused with --tracking\n".to_string(),
            })
        });
        let server = server_in(repo, true).with_runner(runner);
        let error = server
            .daemon_plan(&json!({ "xtc": true, "tracking": true }))
            .expect_err("a refused configuration must be an error");
        assert_eq!(error.code, "command_failed");
        assert_eq!(
            error.detail["stderr_tail"],
            json!("config: --xtc is refused with --tracking")
        );
    }

    /// Every user-facing feature appears with one of the four detectable
    /// states. `ABRAS_SABOTAGE_MCP_FEATURES_DROP=1` empties the list and must
    /// turn this test red.
    #[test]
    fn setup_status_lists_every_feature_with_a_state() {
        let status = server(false).setup_status();
        let stages = status["features"]["stages"]
            .as_array()
            .expect("feature stages");
        let expected = [
            "build",
            "install",
            "verify",
            "scan",
            "profile",
            "hrtf",
            "room",
            "render",
            "render_cuda",
            "mastering",
            "metering",
            "upmix",
            "daemon",
            "relay_vst3",
            "bridge",
            "wasapi",
            "android",
        ];
        for id in expected {
            let stage = stages
                .iter()
                .find(|stage| stage["id"] == id)
                .unwrap_or_else(|| panic!("missing stage {id}: {stages:?}"));
            let state = stage["state"].as_str().unwrap_or("");
            assert!(
                ["done", "ready", "missing-input", "not-built", "failed"].contains(&state),
                "{stage}"
            );
        }
        assert!(status["features"]["settings"]["engine"].is_string());
    }

    /// The verify report carries per-group counts and the failing checks, not
    /// only an exit code. `ABRAS_SABOTAGE_MCP_VERIFY_DROP_GROUPS=1` returns an
    /// empty report and must turn this test red.
    #[test]
    fn verify_status_reports_each_group() {
        let dir = scratch("verify-groups");
        std::fs::write(dir.join("verify.status"), "verify exit=1\n").expect("status");
        std::fs::write(
            dir.join("verify.log"),
            "mastering\n---------\n  [PASS] mastering / loudness  -14.0 LUFS\n  \
             [FAIL] mastering / true-peak  0.3 dB over\n  [SKIP] mastering / dab  no fixture\n\n\
             ntt\n---\n  [PASS] ntt / goldilocks  3 primes\n",
        )
        .expect("log");
        let server = server(false).with_log_dir(dir);
        let value = server.verify_status().expect("verify status");
        assert_eq!(value["state"], "fail");
        assert_eq!(value["checked"], json!(4));
        assert_eq!(value["groups"]["mastering"]["pass"], json!(1));
        assert_eq!(value["groups"]["mastering"]["fail"], json!(1));
        assert_eq!(value["groups"]["mastering"]["skip"], json!(1));
        assert_eq!(value["groups"]["ntt"]["pass"], json!(1));
        assert_eq!(value["failures"].as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn timeout_arguments_are_bounded_and_whole_seconds() {
        assert!(
            arg_timeout_secs(
                &json!({ "timeout_secs": 4 }),
                "timeout_secs",
                3600,
                5,
                86_400
            )
            .is_err()
        );
        assert!(
            arg_timeout_secs(
                &json!({ "timeout_secs": 1.5 }),
                "timeout_secs",
                3600,
                5,
                86_400
            )
            .is_err()
        );
        assert_eq!(
            arg_timeout_secs(
                &json!({ "timeout_secs": 30 }),
                "timeout_secs",
                3600,
                5,
                86_400
            )
            .expect("30 s")
            .as_secs(),
            30
        );
        assert_eq!(
            arg_timeout_secs(&json!({}), "timeout_secs", 3600, 5, 86_400)
                .expect("default")
                .as_secs(),
            3600
        );
    }
}
