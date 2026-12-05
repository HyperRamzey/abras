# GUI MCP button + Easy-mode handoff seam

Date: 2026-12-02. Documentation only; no product source edited for this doc.

**Ownership.** The Easy-mode wizard is closure-fix's module:
`crates/abras-gui/src/easy_ui.rs`. The design source is scan-cli's plan at
`target/agent-logs/scan-cli/easy-mode-gui-plan.md` (read in full for this doc). scan-cli
wires that module and does not build a second wizard. Note: that plan chose a `Tab::Easy`;
the lead's current direction is a top-bar button + window, so the integration seam below
is a window, and the tab part of that plan is superseded. Everything else in that plan
(pages, executor, cancel, artifacts, tests) stays its own.

This doc covers exactly two things: the MCP button, and the `easy_ui.rs` public surface
scan-cli wires. Line numbers are current-tree anchors and move as `main.rs` is edited.

## Sources read

- `target/agent-logs/scan-cli/easy-mode-gui-plan.md` (335 lines; wizard pages §1, executor
  §2, artifacts §3, tests §4, open dependencies §5).
- `crates/abras-cli/src/mcp_main.rs`: stdio transport `:1-13`, args `:40-57`,
  `initialize:216-238`, `fn tool_definitions:1034-1118`, `main:1337-1409`,
  `MAX_MESSAGE_BYTES:34`.
- `crates/abras-cli/Cargo.toml:18-23`: `[[bin]] abras-mcp`, "never launched by the daemon
  or the GUI" `:19-20`.
- `crates/abras-gui/src/main.rs` (current tree): module decls `:25-34`, `App:474`,
  `App::new:812` (`settings`), `BakeState:461` (`running` field), `top_panel:942`,
  Playback button ending at `self.player_open = true` `:1008`, `windows:5636`,
  `update:8549`, `self.windows(ctx)` `:8627`, `method_source:8782`.
- `crates/abras-gui/src/settings.rs`: `default_profile_dir:424-431`, field
  `profile_dir:484`, `scan_command_preview:2478-2486`, `shell_quote:2892`.
- `crates/abras-core/src/probe.rs`: `Tools:20-75`, `which:76-99`.
- `scripts/master-setup.sh:127-145` (`--mcp-hint` prints the canonical client config).

## 1. MCP button

### 1.1 The honest options

`abras-mcp` is a newline-delimited JSON-RPC server on stdio (`mcp_main.rs:1-13`,
`:1337-1409`). Its client must own the child's stdin/stdout.

- **(a) Config panel (recommended).** Show the exact launch command and a sample MCP
  client JSON, with Copy buttons and a PATH status line. The user points their MCP host
  at `abras-mcp`; the GUI never owns the transport.
- **(b) Spawn it with piped stdio.** Useless: the pipes would be owned by the GUI
  process, which runs no MCP client and has no proxy channel to one; the spawned server
  would block on stdin forever. It also contradicts `crates/abras-cli/Cargo.toml:19-20`
  ("Never launched by the daemon or the GUI: it is a separate binary a client starts
  explicitly").

Recommendation: (a). No spawn, no socket, no port.

### 1.2 Panel contents (exact strings)

`egui::Window::new("MCP server — abras-mcp")`:

```text
Status: found /home/sanzjz/.local/bin/abras-mcp
   or: abras-mcp is not on PATH — install it with scripts/master-setup.sh, or build it
       with `cargo build -p abras-cli --bin abras-mcp`

Command (read-only, the default):
  abras-mcp --repo /mnt/aosp/Projects/g6me

Client config (claude_desktop_config.json or any MCP host):
  {
    "mcpServers": {
      "abras": {
        "command": "/home/sanzjz/.local/bin/abras-mcp",
        "args": ["--repo", "/mnt/aosp/Projects/g6me/"]
      }
    }
  }
```

- `<repo>` is `mcp_repo_text`, defaulted to `std::env::current_dir()`.
- When the binary resolves on PATH, both the command and the JSON use the resolved
  absolute path; otherwise they use `abras-mcp` and the status line carries the hint.
- `--enable-writes` checkbox: when ticked, the command and the JSON `args` gain
  `--enable-writes`. Read-only is the default; the mutating tools are `setup_run`,
  `daemon_start`, `daemon_stop`, `profile_create` (`mcp_main.rs:42-44`, `:1034-1118`).
- Build the command line with `settings::shell_quote` (`settings.rs:2892`) and the JSON
  with `serde_json::to_string_pretty`; do not hand-roll quoting.
- Copy buttons: `ui.ctx().copy_text(text)` (same call as the scan preview,
  `main.rs:3201`).
- Footer, small text: "stdio transport, one JSON message per line. Your MCP client
  launches this process; the GUI cannot serve external clients."

The strings agree with `scripts/master-setup.sh:127-145` (`--mcp-hint`), which prints the
same config shape.

### 1.3 Presence check without blocking

`mcp_refresh()` sets `self.mcp_bin = abras_core::probe::which("abras-mcp")` and
`mcp_bin_checked = true`. `probe::which` (`probe.rs:76-99`) is a pure PATH walk with
`is_executable`, no child process, and handles `PATHEXT` on Windows. Run it on first open
and on the `Recheck` button only — never per frame. Do not probe with
`abras-mcp --version`: `Command::output()` blocks the UI and spawns a process per check.

### 1.4 MCP change list

Add to `App`: `mcp_open: bool`, `mcp_bin: Option<PathBuf>`, `mcp_bin_checked: bool`,
`mcp_repo_text: String`, `mcp_enable_writes: bool`.
New methods in `main.rs`: `mcp_window(&mut self, ctx)`, `mcp_refresh(&mut self)`,
`mcp_command_text(&self) -> String`, `mcp_config_json(&self) -> String`. Add
`Settings::mcp_command_preview(&self, repo: &Path, writes: bool) -> String` beside
`scan_command_preview` (`settings.rs:2478`) so the string is testable without the GUI.
Add the `MCP…` top-bar button after the Easy-mode button and call `self.mcp_window(ctx)`
from `windows()` (`:5636`).

## 2. `easy_ui.rs` handoff seam

### 2.1 Required public surface

```rust
pub struct EasyUi { /* private */ }

impl EasyUi {
    /// No I/O, no threads. Reads `settings.profile_dir` for the work root and
    /// keeps whatever initial settings it needs; constructing must not block
    /// `App::new`.
    pub fn new(settings: &mut Settings) -> Self;

    /// Top-bar hook: open the window. Idempotent.
    pub fn open(&mut self);

    /// Visibility, so the top-bar toggle can render its selected state and a
    /// close via the window's own × is reflected on the next frame.
    pub fn is_open(&self) -> bool;

    /// Draws the window when open; safe to call every frame.
    /// `running` is true while a render (`Runner`) or a profile bake is in
    /// flight; the wizard disables its build actions but stays readable.
    pub fn show(&mut self, ctx: &egui::Context, settings: &mut Settings, running: bool);
}
```

Fixed by this seam: the struct is `pub`, the constructor takes `&mut Settings`, the
window title is `"Easy mode — guided setup"`, visibility is owned by the struct, and
`show` is the only draw entry point. Everything inside — pages, `Questionnaire` state,
the `run_plan` worker, the executor, cancel, artifacts, error surfaces, tests — is
closure-fix's per the plan. `show` must be safe to call while closed and must not write
`settings` until the user finishes the wizard.

### 2.2 The three `main.rs` changes

1. **Module declaration** (module block `main.rs:25-34`): add `mod easy_ui;` after
   `mod channels;`.
2. **App field + constructor** (`App:474`; `App::new:812`):
   field `easy_ui: easy_ui::EasyUi`; in `App::new`,
   `let mut settings = Settings::default();`
   `let mut easy_ui = easy_ui::EasyUi::new(&mut settings);`
   then `easy_ui,` in the `Self { ... }` literal (`settings` is moved into the literal,
   so construct `easy_ui` first).
3. **Top-bar button + draw call** (`top_panel:942`, after the Playback button block
   `:999-1008`; `windows:5636`):

```rust
if ui
    .selectable_label(self.easy_ui.is_open(), "Easy mode…")
    .on_hover_text("Guided setup: answer five questions, review the plan, build the profile.")
    .clicked()
{
    self.easy_ui.open();
}
```

```rust
// windows(), next to the other windows
let running = self.runner.is_running()
    || self.bake.lock().map(|b| b.running).unwrap_or(false);
self.easy_ui.show(ctx, &mut self.settings, running);
```

`running` is computed before the call; `self.easy_ui` and `self.settings` are disjoint
fields, so the two mutable borrows are fine. `main.rs` does not gate render `Start` on the
wizard; the wizard gates its own build actions on `running`.

### 2.3 Wiring tests scan-cli pins

Using the existing `method_source` helper (`main.rs:8782`):

- `method_source("top_panel")` contains `"Easy mode"` and `easy_ui.is_open()`;
- `method_source("windows")` contains `.show(ctx, &mut self.settings`;
- the module declaration compiles (`mod easy_ui;`), which is the compile-time check that
  the surface above matches.

The wizard's own tests (pages, executor, sabotage legs) live with `easy_ui.rs` and are
closure-fix's, per plan §4.

## 3. Limits

- The GUI cannot host an MCP server for external clients: stdio servers are owned by
  whoever spawns them, and this app has no MCP proxy. The panel shows configuration.
- The MCP presence check is PATH-only; a binary installed outside PATH reports missing
  and the hint names the fix.
- The seam above fixes only the module boundary; the wizard's behaviour, and the open
  dependencies in the plan (§5: room vocabulary, `FecPrior` migration, DTF target curve,
  verify semantics, bundle writer), remain with their owners.
