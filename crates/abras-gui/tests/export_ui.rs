//! Integration harness for the GUI export module.
//!
//! `main.rs` now declares `mod export_ui;` and draws the window, so the panel
//! also runs in the real app. This target keeps the module's own `#[cfg(test)]`
//! tests runnable without a windowed `main`: it pulls the source file in by
//! path, exactly like `tests/playback.rs` does for `playback.rs`. A move of the
//! file fails the build.
//!
//! The harness never constructs `App`, so the `ExportUi` fields and helpers the
//! window alone uses look unreferenced in this second copy; the allow keeps
//! that expected noise out of the test build.
#[allow(dead_code)]
#[path = "../src/export_ui.rs"]
mod export_ui;
