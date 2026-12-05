# EQ tab — measurement-ensemble import and database sources (2026-12-02)

Lane: `spec-audit`. Files changed: `crates/abras-gui/src/hptf_ui.rs`,
`crates/abras-core/src/hptf.rs`, the new fixture
`crates/abras-gui/tests/fixtures/squiglink-export-sample.txt`, and this document.
Hosting: `main.rs` (owned by scan-cli) already nests **IR calibration** and
**Headphone compensation** inside `Tab::Eq`; the new section renders inside the
existing `HpftUi → PresetPanel` stack, so no `main.rs` change was needed.

## What the EQ tab now shows

Inside **EQ → Headphone compensation → Preset**, below the preset table:

1. **Measurement ensemble** heading and a one-paragraph explanation.
2. **Database-source ComboBox** (`hptf_ensemble_source`) over
   [`DatabaseSource`], with a one-line format hint under it.
3. **File row**: path `TextEdit` (hint follows the source, e.g.
   `/path/to/measurements.csv` or `/path/to/HD 600 [1].txt`) + `Import`.
4. **Collapse selector**: `Average` / `Median` / `RMS` selectable labels plus a
   one-line meaning. Changing it recomputes immediately from the stored ensemble.
5. **Status line**: `Import failed: …` in the error colour with the typed
   `HptfError` text, else the measured summary
   `N curves × M rows · f_min–f_max Hz · σ_r mean/median/max … · <mode> collapse
   range …`, else `No measurement ensemble loaded`.
6. **Collapsed-curve plot**, drawn by the existing `draw_curve` (same 20 Hz–20 kHz
   log axis, canal band, dB axis).

Plain-data state (all testable without an egui context): `PresetPanel::ensemble`
is an `EnsemblePanel { source, path_text, mode, ensemble, stats, curve, error,
note }`. Pure helpers: `log_grid`, `ensemble_grid`, `ensemble_summary`,
`mode_label`, `DatabaseSource::{label, format_hint, parser}`. `plot_curve` now
builds its axis with `log_grid`; a test asserts the arrays are identical to the
previous construction.

## Source → format → parser

| Source | Export checked | Our route | Status |
|---|---|---|---|
| AutoEq results tree | `ParametricEQ.txt`: `Preamp: …` + `Filter N: ON PK Fc … Hz Gain … dB Q …` | `ParametricEq::parse` → Preset section | supported |
| AutoEq measurements tree | CSV with header `frequency,raw`, comma separated, one dB column per measurement | `parse_measurement_ensemble_csv` → ensemble statistics | supported |
| Oratory1990 | numeric FR redistributed by AutoEq as the same `frequency,raw` CSV; oratory1990's own presets are PDFs | CSV → ensemble; PDF → none | partial |
| Squiglink | measurement "Export graph": tab-separated `.txt`, no header, `f<TAB>dB` rows, one file per channel; EQ tool "Export filters": `Preamp:` + `Filter N:` text | `parse_squiglink_tsv` → ensemble statistics (one channel = one curve); EQ text → `ParametricEq::parse` | supported |
| Fiik | no public measurement database found (see below) | — | not listed |

The CSV importer's documented input rules (`hptf.rs`, `ensemble` module): the
first non-empty line is a header; the frequency column is the first name
containing `freq` or `hz`, else column 0; comma or semicolon separator; quoted
cells, `#` comments and blank lines accepted; at least two rows; all values
finite; frequencies > 0; rows sorted and duplicate frequencies last-write-wins.

The Squiglink parser accepts the export shape exactly: headerless, exactly two
tab-separated columns per line, `frequency<TAB>magnitude`; `#` comments and blank
lines are skipped; at least two rows; duplicate frequencies last-write-wins; one
file yields one curve. The frontend writes
`Object.values(point).join('\t')` where every point is a `[frequency, level]`
pair, which pins the column order and units (Hz, measured dB SPL).

Curves are PCHIP-resampled onto `ensemble_grid()` (480 log bins, 20 Hz–20 kHz);
PCHIP **clamps** outside a curve's knot span (`pchip.rs:196-205`), so bins
outside the measured range hold the edge value rather than extrapolating.
`σ_r(f) = 1.4826 · MAD` across measurements at each bin
(`hptf.rs`, `analyze_ensemble`), i.e. the same robust spread the global fit uses.

## Core changes made for the follow-ups

1. `HptfError::InvalidFrequency` now renders
   `invalid frequency {hz} Hz: must be finite and > 0`, matching the zero-row
   rejection in `parse_measurement_ensemble_csv`; a core test covers a CSV row at
   0 Hz. Note: two call sites (`Biquad::response`, `FecPrior::response_db`)
   deliberately accept 0 Hz (DC) and never produce this error at 0, so the
   stricter wording is accurate wherever the error is actually emitted.
2. The `parse_measurement_ensemble_csv` docstring no longer says "AutoEQ /
   Fiik-style". It now names the verified sources: AutoEq `frequency,raw` CSVs
   and the Oratory1990 data AutoEq redistributes (Oratory1990's own presets are
   PDFs), with a pointer to the Squiglink TSV parser. The stale comment in the
   CSV import test was corrected too.
3. New `parse_squiglink_tsv` in the same module, and the `DatabaseSource`
   selector routes Squiglink's text to it instead of refusing it. A checked-in
   fixture (`crates/abras-gui/tests/fixtures/squiglink-export-sample.txt`, 11
   headerless tab-separated points from 20 Hz to 20 kHz) is compiled into the GUI
   test with `include_str!`, so a missing fixture fails at compile time.

## Sources verified (accessed 2026-12-02)

- AutoEq repository and README: <https://github.com/jaakkopasanen/AutoEq>
- AutoEq raw `ParametricEQ.txt` (HD 600):
  <https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/results/oratory1990/over-ear/Sennheiser%20HD%20600/Sennheiser%20HD%20600%20ParametricEQ.txt>
- AutoEq raw measurement CSV (HD 600, header `frequency,raw`):
  <https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/measurements/oratory1990/data/over-ear/Sennheiser%20HD%20600.csv>
- AutoEq format detection code:
  <https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/autoeq/csv.py>
- Squiglink official frontend (`squiglink/lab`, a CrinGraph fork):
  <https://github.com/squiglink/lab>
  - measurement export block (`Export graph` → `phone [n].txt`, `Object.values(c).join('\t')`, no header):
    <https://raw.githubusercontent.com/squiglink/lab/main/graphtool.js>
  - EQ math and filter model: <https://raw.githubusercontent.com/squiglink/lab/main/equalizer.js>
  - the repository's `data/` and `data_hp/` trees contain only `.txt` measurement files
- Squiglink database documentation (REW "Export measurement as text", tab delimiter,
  48 PPO, 20–20,000 Hz):
  <https://raw.githubusercontent.com/squiglink/documentation/main/source/squigglers/managing-a-database.md>
- oratory1990 presets are PDFs on the Reddit wiki, separate from the AutoEq presets
  generated from the measurements — corroborated by two independent extractors:
  <https://raw.githubusercontent.com/sclevine/oratory-dl/master/README.md> and
  <https://raw.githubusercontent.com/thewhitegoatcb/oratory1990_eqextract/master/README.md>

## Unsupported, and corrections to the dispatch premise

- **"Squiglink CSV" does not exist as a CSV.** The official frontend exports
  measurements as tab-separated, headerless `.txt`; its file input even accepts
  `.csv` but parses with `tsvParse`. That format is now supported directly by
  `parse_squiglink_tsv`; a comma CSV selected under the Squiglink source is
  refused with the shape message.
- **"Fiik" could not be verified as a measurement source.** The name appears only
  in the roadmap's HyprEQ port note (2026-11-28 working record, line 2467) and used
  to appear in the core docstring. Web searches return an electric-scooter
  manufacturer and unrelated projects; no public FR database was found. The
  selector therefore does not name it. The CSV parser is format-driven and
  accepts any conforming CSV regardless of vendor.
- **Oratory1990's own publications are PDFs**, so they cannot be imported
  directly; the supported route is AutoEq's CSV/ParametricEQ redistribution.
- **Network limitation:** this GUI is offline by design and links no HTTP client.
  Files are downloaded by the user in a browser and imported by path. From this
  host `squig.link` did not respond within 60 s (plain HTTP and headless browser),
  so the frontend repository was used as the primary source for its export
  formats.
- **One Squiglink file is one channel.** The ensemble panel imports one file at a
  time, so a single Squiglink channel shows one curve and `σ_r = 0`; combining
  left/right or multiple samples into one ensemble is not implemented.

## Evidence (commands run from the repo root)

| Command | Result | Log |
|---|---|---|
| `cargo test -p abras-core --lib ensemble` | 4 passed, exit 0 | `target/agent-logs/spec-audit/gui-eq/core-ensemble-tests.log` |
| `cargo test -p abras-core --lib squiglink` | 2 passed, exit 0 | `…/core-squiglink-tests.log` |
| `cargo test -p abras-gui --bin abras-gui hptf_ui` | 20 passed, exit 0 | `…/hptf-ui-tests.log` |
| `ABRAS_SABOTAGE_HPTF_SQUIGLINK_DELIMITER=1 cargo test … the_squiglink_export_fixture_loads_through_the_selector` | **failed**, exit 101 | `…/sabotage-squiglink-red.log` |
| same test, switch unset | passed, exit 0 | `…/sabotage-squiglink-restored.log` |
| `ABRAS_SABOTAGE_GUI_ENSEMBLE_MODE=1 cargo test … ensemble_modes_collapse_curves_differently` | **failed**, exit 101 | `…/sabotage-mode-red.log` |
| same test, switch unset | passed, exit 0 | `…/sabotage-mode-restored.log` |
| `cargo test -p abras-gui --bin abras-gui` | 218 passed, 0 failed, 1 ignored, exit 0 (rerun) | `…/full-gui-tests-rerun.log` |
| same, `-- --test-threads=1` | 218 passed, exit 0 | `…/full-gui-tests-serial.log` |
| `rustfmt --check --edition 2021` on both edited files | exit 0 | `…/rustfmt-gui.log`, `…/rustfmt-core.log` |
| `cargo clippy -p abras-core --lib -- -D warnings` | exit 0 | `…/clippy-core.log` |
| `cargo clippy -p abras-gui --bin abras-gui -- -D warnings` | exit 0 | `…/clippy-gui.log` |

One transient full-suite failure was observed first in
`tests::the_atmos_object_mode_is_disabled_with_a_reason_and_never_falls_back`
(`main.rs:9849`, "must refuse, not downgrade: Bed", log
`…/full-gui-tests.log`). That test belongs to scan-cli's lane, passes in
isolation (`…/atmos-failure-isolated.log`) and passed on both full reruns, so it
is an intermittent main.rs test, not this module.

The delimiter sabotage switch is read at call time in `parse_squiglink_tsv`
(replacing the tab with a comma); the mode switch is read in
`EnsemblePanel::effective_mode` (forcing `Average`). Both are unset in normal
runs.

## Open items

1. The Squiglink TSV fixture is shape-exact but synthetic; a real download was
   impossible from this host. One end-to-end import of a real `[1].txt` export
   would close that gap.
2. Multi-file ensembles (e.g. Squiglink L + R as two curves) are not supported;
   each import replaces the previous ensemble.
3. The core fixture tree (`crates/abras-core/tests/fixtures/`) was not touched;
   the Squiglink fixture lives in the GUI crate because the test that consumes it
   does.
