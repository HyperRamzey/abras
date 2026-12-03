# CLI ↔ GUI feature parity — 2026-12-02

Read-only audit. No source edits, no commits.

## Snapshot

Line numbers below are pinned to this tree state (the GUI files are being edited by
other lanes; later reads may drift):

| file | sha256 | size | mtime |
|---|---|---|---|
| `crates/abras-gui/src/main.rs` | `f40cab53b8dd7bf93b0180fdfdc5dad6f1d86e823d474f12b452331be4cae183` | 440,639 B | 2026-12-02 08:25:22 +0300 |
| `crates/abras-gui/src/main.rs` (later, same audit window) | `b702cb5f45e15a21f46f3b4463703f5d09996eefc09cbdc1b9f841af4c1fd918` | 451,350 B | 2026-12-02 08:37:06 +0300 |
| `crates/abras-gui/src/settings.rs` | `66bbe47cb175e350146a3a766f7c95d4cf10b4627e840aa12833cfbe807fe435` | 263,634 B | 2026-12-02 08:03:45 +0300 |
| `crates/abras-gui/src/easy_ui.rs` | `a382ec3381a94fe3007f43315e3a914ee2b2bf92f04b42f0a61d9cbbc1199101` | — | — |

CLI surface: `target/agent-logs/master-setup/cli-help.txt` (539 lines, complete flag
inventory). GUI surface: `Settings` (`settings.rs:442`), `Settings::render_cfg`
(`settings.rs:874`), `Settings::batch_cfg` (`settings.rs:1001`), the panel functions in
`main.rs`, and the Easy-mode executor (`easy_ui.rs`).

## Headline

Both front ends compile the same `abras_core::stages::RenderCfg` / `BatchCfg`, so the
entire render-setting surface (engine, Plus, room, head, mastering, limiter, true peak,
upmix, HOA, resample, IR, CUDA, block/queue, order, stream) is at parity: every CLI flag
in those groups has a bound GUI control, and every render field is consumed by
`render_cfg()` (scan/profile fields feed their own pages).

The real gaps are four subsystems the GUI does not carry, plus one that exists only as a
refusing placeholder:

1. Harletty/Omniphony bridge object decode/render (`--bridge-*`) — **CLI only**.
2. HeSuVi / Equalizer APO export (`--hesuvi-out`, `--hesuvi-rate`) — **CLI only**.
3. Standalone BEM SOFA export from an imported head mesh (`--sofa-out`,
   `--sofa-directions`) — **CLI only** (GUI exports only scan- or HUTUBS-derived SOFAs).
4. Device monitoring / enumeration (`--monitor`, `--device`, `--list-devices`) — **CLI
   only**; GUI substitutes a PipeWire-daemon streaming path.
5. Atmos objects → HOA7 in the queue — **placeholder**: the button exists, but the
   `abras-atmos` seam is compiled out (`ATMOS_OBJECTS_LIBRARY = false`) and the render is
   refused rather than downgraded to the ffmpeg bed.

GUI-only (not CLI gaps): Easy-mode wizard/executor, integrated scan page, Bake/Profiles
management, MCP setup panel, A/B, daemon Playback + Live Test, meters/history/HUD, and
`abras-config/1` session persistence.

## Ranked gaps

| # | feature | CLI | GUI today | status | impact |
|---|---|---|---|---|---|
| G1 | Atmos / bridge objects | `--bridge-probe`, `--bridge-decode`, `--bridge-render`, `--bridge-layout` (7.1.4/9.1.6), `--bridge-mode` (bed/hoa7), `--bridge-path` (help 507-533) | no bridge loader anywhere; queue detects TrueHD (`probe_truehd`, main.rs:483) and tags rows "Atmos (TrueHD)" (main.rs:435, 9795); object mode button at main.rs:1786-1804 is disabled/refusing (`ATMOS_OBJECTS_LIBRARY = false`, main.rs:533; `atmos_route`, main.rs:548; start guard, main.rs:7745-7752) | **MISSING** (objects) / PARTIAL (detection + 7.1 bed) | Atmos objects (7.1.4, 9.1.6, hoa7) can only be rendered from the CLI. The current placeholder waits on an in-process `abras-atmos` seam; the proposed GUI seam is a child-process `abras --bridge-*` call (docs/handoffs/gui-atmos-hoa7-2026-12-02.md), not yet implemented in either revision above. |
| G2 | HeSuVi / APO export | `--hesuvi-out <DIR>`, `--hesuvi-rate` (help 154-162) | zero `hesuvi` hits in `crates/abras-gui/src/` | **MISSING** | Cannot produce the 14-ch float WAV + APO `config.txt` from the GUI, even with a SOFA selected on Head & Ears. |
| G3 | BEM SOFA export | `--sofa-out <SOFA>` + `--sofa-directions` (help 144-152), writes the bilateral FMM-BEM HRIR set for `--head-mesh` and exits | Head & Ears loads a mesh (main.rs:2985) but has no export; Scan writes a HUTUBS-matched SOFA (`scan_sofa_out`, main.rs:3411); Bake writes the HUTUBS-matched SOFA (main.rs:3872); Easy mode runs `abras-scan … --sofa-out` for scanned meshes (easy_ui.rs:1069, 2442) | **MISSING** for imported meshes / PARTIAL overall | An imported `.obj/.ply` head cannot be turned into a SOFA from the render app without going through a scan or Easy-mode run. |
| G4 | device monitor | `--monitor`, `--device`, `--list-devices` (help 493-505) | no device enumeration; "Playback" (main.rs:1172) streams a FLAC through the running `abras-pipewire` daemon; Live Test (main.rs:4043) auditions through the daemon | **MISSING** as CLI equivalent / PARTIAL substitute | No in-app output-device choice; auditioning requires the daemon. |
| G5 | profile bundle paths | `--profile-load FILE` / `--profile-save FILE` (help 176-180): any path, hash-verified load, save after a successful render | Bake writes `<profile_dir>/<name>.json` (main.rs:3813-3890; `profile_json`, settings.rs:1105); Profiles lists/loads only `profile_dir` via `read_dir` (main.rs:7675; `load_profile`, main.rs:7616), same `abras-profile/2` schema and asset hashes (settings.rs:1420, 1856, 1893, 2073); "Render queue" = load + start (main.rs:3997) | **PARTIAL** | Portability needs a manual copy into the profiles folder first. |
| G-6 | report modes | `--json`, `-q/--quiet`; `--caps` prints and exits | log + per-file report + history + HUD; capabilities line in the top bar with a details toggle (main.rs:1113) | **N/A** | Command-line I/O modes have no GUI analogue; not a defect. |
| G7 | XTC | not in the captured help; no `xtc` symbol in `abras-core`, `abras-cli`, or `abras-gui` | none | **NEITHER** | When the XTC lane lands a CLI flag + core API, the GUI needs a control; add a row then. |

## Full matrix

Status: IMPLEMENTED = control exists and feeds `render_cfg()`/`batch_cfg()` (or the
equivalent GUI path); PARTIAL = narrower than the CLI; MISSING = no GUI path; N/A = CLI I/O
mode with no GUI counterpart.

### Queue, I/O, batch

| feature / flag | CLI | GUI control | status | pointer | notes |
|---|---|---|---|---|---|
| inputs, folders, recursion | positional `[INPUT]...`, folders scanned recursively | queue panel; add folder; recursive checkbox; drag-and-drop | IMPLEMENTED | `main.rs:1637`, `1693`, `1710`; drop handler ~`7150` | — |
| `-o/--out-dir` (mirror tree) | yes | "write outputs to" + path row + recents | IMPLEMENTED | `main.rs:1717-1748` | Output folder is session-only in config. |
| `-f/--format`, `--level`, `--depth` | flac/wav, 0-12, 16/24/32/f32/f64 | format radio, level drag, depth combo with FLAC validity note | IMPLEMENTED | `main.rs:4159`, `4172`, `4185` | — |
| output dither | `--dither` | combo with 24-bit legality note | IMPLEMENTED | `main.rs:4228` | — |
| `--no-metadata` | strips source tags | "copy source metadata" checkbox (inverted) | IMPLEMENTED | `main.rs:4262` | — |
| `-y/--force` | overwrite, never the input | overwrite checkbox | IMPLEMENTED | `main.rs:4268` | — |
| `--sha256` | sample-stream + file hash in `--json` | hash checkbox; report carries both | IMPLEMENTED | `main.rs:4277` | — |
| `-j/--threads` | files at once | top-bar "files at once" slider | IMPLEMENTED | `main.rs:1221` | Clamped by shared `Settings::max_threads`. |
| `--block`, `--queue` | stride, in-flight blocks | drag values + default button + memory estimate | IMPLEMENTED | `main.rs:5785`, `5799` | Ranges are the core's own constants. |
| `--order` | legacy 8-slot order | free-text order + 18-slot map/validation | IMPLEMENTED | `main.rs:5731` | GUI is a superset: height slots supported. |
| `--stream` | 0-based audio stream | drag value 0..=31 | IMPLEMENTED | `main.rs:5827` | — |
| `--dry-run` | print plan + exact ffmpeg commands | "dry run" button, worker-thread plan, writes nothing | IMPLEMENTED | `main.rs:1945`, `7756` | — |
| `--caps` | print and exit | top-bar caps line + "details" | IMPLEMENTED | `main.rs:1113` | Display-only equivalent. |
| `--list-devices` | list and exit | — | **MISSING** | — | See G4. |
| `--monitor`, `--device` | play result to a device instead of writing | Playback panel: stream a FLAC through `abras-pipewire` | **MISSING / PARTIAL** | `main.rs:1172` | Different mechanism: daemon IPC, not render-to-device. |
| `--json`, `-q/--quiet` | machine-readable / silent | log, status line, history rows, HUD | N/A | — | — |
| config save/load | none (GUI-only) | Save/Load config, `abras-config/1` | GUI-ONLY | `main.rs:1961`, `1984`; `settings.rs:2214`, `2321` | Queue/out-dir/threads stay session-only. |
| profile load/save | `--profile-load/--profile-save FILE` | Bake + Profiles pages, `abras-profile/2` | PARTIAL | `main.rs:3813`, `3939`, `7616`; `settings.rs:1105`, `1420` | Folder-scoped paths (G5). |

### Engine (Reference / Plus / 3D)

| feature / flag | CLI | GUI control | status | pointer | notes |
|---|---|---|---|---|---|
| `--mode reference/plus` (+ GUI 3D) | reference/plus | engine selector; 3D is a third mode | IMPLEMENTED | `main.rs:2131`, `2159` | CLI reaches 3D through head/room flags; GUI makes it explicit. |
| `--plus-profile` | pure/studio/cinema | three preset buttons + Custom badge | IMPLEMENTED | `main.rs:2580` | Preset click assigns `PlusCfg::from_profile`. |
| `--plus-width/focus/surround/externalize/bass-mono/bass-trim/decomb/lfe-gain` | 8 flags | 8 sliders with numeric readout | IMPLEMENTED | `main.rs:2660-2789` | — |
| `--plus-lfe-lf-trim`, `--no-lfe-lpf` | two flags | two checkboxes | IMPLEMENTED | `main.rs:2806`, `2819` | — |
| `--plus-physics` | brown-duda / hankel-magls | "wave solver" selectable values | IMPLEMENTED | `body_physics_controls`, `main.rs:7911` | Shared by Plus page and 3D Spatial. |
| `--plus-distance`, `--plus-head-radius`, `--plus-torso-height`, `--plus-pinna-shelf` | 4 flags | distance control, head radius, torso spacing, pinna shelf sliders | IMPLEMENTED | `main.rs:7911`+ | Tooltips state when a measured head overrides them. |
| `--ear-canal-mm` | 15..38 mm | ear-canal slider | IMPLEMENTED | `main.rs:7949` | — |
| `--plus-slepian`, `--plus-fdn`, `--plus-warped-decorr` | 3 flags | 3 checkboxes | IMPLEMENTED | `main.rs:8037`, `8048`, `8059` | — |
| `--exact-ntt` | Goldilocks NTT | checkbox "Goldilocks NTT (0 ULP)" | IMPLEMENTED | `main.rs:8070` | Lives in Body & physics (Plus page + 3D Spatial), not Advanced; discoverability note only. |
| `--cuda`, `--cuda-precision` | offload + precision | checkbox + precision combo + resolved-path readout | IMPLEMENTED | `main.rs:2084`, `2094` | Same `PlusCfg` fields consumed by 3D too. |
| `--room-temp-c`, `--room-rh`, `--co2-ppm`, `--room-pressure-kpa` | 4 flags | Atmosphere section, 4 sliders | IMPLEMENTED | `main.rs:2413-2448` | Under Engine. |
| `--assess` | none/dynamic/planar/studio-monitor | transducer profile combo | IMPLEMENTED | `main.rs:4933` | On True Peak tab. |

### Room, head, 3D

| feature / flag | CLI | GUI control | status | pointer | notes |
|---|---|---|---|---|---|
| `--room` (11 presets + anechoic) | preset names/aliases | room preset selector | IMPLEMENTED | `room_controls`, `main.rs:3626`, `3655` | All Tier-A presets per `Settings` docs. |
| `--room-quality` | preview/production | quality selector | IMPLEMENTED | `main.rs:3676` | — |
| `--room-json` | custom geometry JSON | checkbox + path row | IMPLEMENTED | `main.rs:3684`, `3707` | — |
| `--sofa` | measured AES69 set | checkbox + SOFA path row | IMPLEMENTED | `main.rs:2875-2900` | 3D only; mode gate enforced in `render_cfg`. |
| `--sofa-itd-radius-mm`, `--sofa-source-radius-mm` | rescale/override | two checkboxes + mm sliders (30-150) | IMPLEMENTED | `main.rs:2908-2965` | — |
| `--masked-magls` | paper notch mask | checkbox, requires SOFA | IMPLEMENTED | `main.rs:2970` | — |
| `--head-mesh` | .obj/.ply BEM mesh | checkbox + mesh path row | IMPLEMENTED | `main.rs:2985-3010` | — |
| `--sofa-out`, `--sofa-directions` | export BEM HRIR set and exit | no standalone export | **MISSING** | — | See G3; scan/Easy produce SOFAs from scans/HUTUBS, not from an imported mesh. |
| `--hesuvi-out`, `--hesuvi-rate` | 14-ch WAV + APO config | none | **MISSING** | — | See G2. |
| scan lane (`abras-scan`) | separate binary, not in this help | integrated Scan page: DNG list, anchor, card corners, remesh budget, CUDA, HUTUBS SOFA | GUI-AHEAD | `main.rs:3138` | Scanner flags are outside the captured `abras --help`. |
| ear graft | `abras-scan` lane | Ear & burst graft controls, landmark seed validate/export | GUI-AHEAD | `main.rs:3452` | — |
| Bake | `--profile-save` (adjacent) | writes `abras-profile/2` + optional HUTUBS SOFA | IMPLEMENTED (GUI superset) | `main.rs:3813` | — |
| Profiles | `--profile-load` (adjacent) | list/load/render/delete sidecars | IMPLEMENTED (GUI superset) | `main.rs:3939` | Delete is armed two-step. |
| Live Test | — | daemon-based audition of baked profiles | GUI-ONLY | `main.rs:4043` | — |

### Mastering / true peak / upmix / enhance

| feature / flag | CLI | GUI control | status | pointer | notes |
|---|---|---|---|---|---|
| `--true-peak` | 2/4/8/16/32 | ratio combo | IMPLEMENTED | `main.rs:5270` | — |
| `--limit` / `--no-limit` | on by default / opt-out | limiter checkbox | IMPLEMENTED | `main.rs:4865` | Off = measure only (+ DC block/gain trim). |
| `--setpoint`, `--gain` | one-number or separate halves | setpoint drag + "separate" button + gain trim | IMPLEMENTED | `main.rs:5041-5110` | Same coupling semantics. |
| `--ceiling`, `--lookahead`, `--attack`, `--release` | 4 flags | 4 drag values | IMPLEMENTED | `main.rs:5120-5190` | — |
| `--link-transient`, `--link-release` | percent | 2 drag values | IMPLEMENTED | `main.rs:5201`, `5217` | — |
| `--limit-style`, `--limit-clip-db` | transparent/punchy + drive | style buttons + clip drag | IMPLEMENTED | `main.rs:5233`, `5239`, `5251` | — |
| `--limit-ratio` | detector ratio | combo with "default X8" | IMPLEMENTED | `main.rs:5294` | — |
| `--dc-block` | 5 Hz blocker | checkbox | IMPLEMENTED | `main.rs:4926` | — |
| `--upmix`, `--upmix-center/surround/rear/decorr/lfe-hz`, `--upmix-no-lfe` | PAE 2.0→7.1 | enable + 6 controls | IMPLEMENTED | `main.rs:4309-4445` | — |
| `--upmix-mode`, `--upmix-layout` | legacy / exact-itu / immersive-3d; 7.1.4 / 9.1.6 / hoa7 | mode combo + layout combo (incl. Hoa7) | IMPLEMENTED | `main.rs:4322`, `4360` | This is the *2.0 upmixer*, not the bridge object renderer. |
| `--upmix-top-hpf/lpf/tilt/wide-pan/no-stn-assist` | 5 flags | ceiling HPF/LPF, tilt, wide-pan, STN assist | IMPLEMENTED | `main.rs:4453-4515` | — |
| `--vbass`, `--vbass-cutoff/amount/gain/decay/punch` | 6 flags | enable + 5 controls | IMPLEMENTED | `main.rs:4596-4650` | — |
| `--detail`, `--detail-intensity/bias/transients/tilt` | 5 flags | enable + 4 controls | IMPLEMENTED | `main.rs:4703-4745` | — |
| `--unmask`, `--unmask-recover/tame/max-db/bias/brighten` | 6 flags | enable + 5 controls | IMPLEMENTED | `main.rs:4753-4800` | — |

### Resample / IR / advanced

| feature / flag | CLI | GUI control | status | pointer | notes |
|---|---|---|---|---|---|
| `-r/--rate` | resample before downmix | resample checkbox + rate | IMPLEMENTED | `main.rs:5417`, `5436` | — |
| `--resample-depth`, `--precision`, `--resample-dither`, `--cheby` | 4 flags | quantize toggle + depth combo, precision slider, dither combo, Chebyshev checkbox | IMPLEMENTED | `main.rs:5459-5505` | — |
| `--ir`, `--ir-norm/wet/dry/length/gtype/minp/maxp` | afir-style chain | enable, file row, norm, wet, dry, gtype, minp/maxp, length | IMPLEMENTED | `ir` tab `main.rs:5523-5698` | Reached through EQ → IR calibration (`main.rs:5501`). |
| HPTF / headphone compensation | — | `hptf_ui` section on EQ page | GUI-ONLY | `main.rs:5699` | — |

### Bridge / Atmos

| feature / flag | CLI | GUI control | status | pointer | notes |
|---|---|---|---|---|---|
| `--bridge-path`, `--bridge-probe` | plugin dir / probe | none | **MISSING** | — | No harletty/Omniphony loader in `abras-gui` (grep: 0 hits; the only "bridge" strings are the unrelated KB5000_7 note in `easy_ui.rs:56,841,862,1074,1563`). |
| `--bridge-decode` | OAMD objects → 24-bit WAV + sidecar | none | **MISSING** | — | GUI has no bridge; current plan is to spawn `abras --bridge-decode/--bridge-render` from an Atmos window (docs/handoffs/gui-atmos-hoa7-2026-12-02.md). |
| `--bridge-render`, `--bridge-layout`, `--bridge-mode` | objects → 7.1.4/9.1.6 bed or hoa7 | none | **MISSING** | — | GUI has no OAMD renderer. |
| TrueHD/Atmos detection in queue | implicit | ffprobe probe + "Atmos (TrueHD)" row tag | IMPLEMENTED | `main.rs:435`, `483`, `7400-7440`, test `9795` | Detection only; render takes the ordinary ffmpeg 7.1 bed. |
| Atmos objects → HOA7 | `--bridge-mode hoa7` (works) | button exists but disabled + refuses; `ATMOS_OBJECTS_LIBRARY = false` | **PARTIAL (placeholder)** | `main.rs:1786-1804`, `533`, `548`, `7745-7752` | Never silently falls back to the bed; renders are refused until `abras-atmos` lands. |
| XTC | none in captured help | none | **NEITHER** | — | Add when the XTC lane exposes a CLI flag/core API. |

## GUI-only surface (inverse parity)

Easy mode wizard + production executor (`easy_ui.rs`; wired at `main.rs:27`, `741`,
`1044`, `1182`, `5995`; it spawns `abras-scan`, `abras`, `abras-verify`), integrated scan
workflow, Bake/Profiles, MCP setup panel (`main.rs:1191`), A/B at matched loudness
(`main.rs:1162`), PipeWire Playback (`main.rs:1172`), Live Test, meters/history/HUD,
theme, drag-and-drop, native file dialogs, and `abras-config/1` persistence.

## Evidence

- CLI inventory: `target/agent-logs/master-setup/cli-help.txt` read in full (539 lines).
- GUI consumption: `Settings::render_cfg` (`settings.rs:874-999`) maps every `Settings`
  field to `RenderCfg`; `batch_cfg` (`settings.rs:1001`) feeds the queue/worker/out-dir.
- Absence checks (snapshot above): `grep -rn "hesuvi" crates/abras-gui/src/` → 0;
  `grep -rin "xtc" crates/abras-core/src crates/abras-cli/src crates/abras-gui/src` → 0;
  `grep -rn "bridge" crates/abras-gui/src/` → only the KB5000_7 strings in `easy_ui.rs`.
- Atmos placeholder: `ATMOS_OBJECTS_LIBRARY` (`main.rs:533`), `atmos_route`
  (`main.rs:548`), start guard (`main.rs:7747`), tests `9844-9852`, `9867`.
- Profile parity: `abras-profile/2` writer `settings.rs:1105`, loader `settings.rs:1420`
  with asset hash checks at `1856`, `1893`, `2073`; GUI list/load is folder-scoped
  (`main.rs:7675`, `7616`).
- No file under `crates/` was modified by this audit; only this handoff was written.

## Residual risk

`main.rs` was edited during the audit (Easy mode became wired, then the file grew to
`b702cb5f…`, 451,350 B, 08:37:06). No Atmos window is present in that later revision
either (`grep -n "AtmosState\|atmos_window\|bridge-mode"` → none). If the line numbers
matter later, re-anchor on the function names with
`grep -n "fn top_panel\|fn tab_\|fn body_physics_controls" crates/abras-gui/src/main.rs`
and the sha256 above rather than on the numbers alone.
