//! Integration harness for the GUI playback module.
//!
//! `src/main.rs` belongs to the GUI-panel lane, so this lane cannot register
//! `mod playback;` there. The test target pulls both source files in by path;
//! `playback.rs` refers to `crate::ipc`, which this crate root provides. The
//! module's own `#[cfg(test)]` tests run here, and the harness keeps the
//! relative-path resolution honest: a move of either file fails the build.

// The harness is not the GUI: most of the public surface is exercised by the
// panel lane from `main.rs`, so unreferenced-API warnings here are expected.
//
// ipc.rs carries its own `#![cfg_attr(not(unix), allow(dead_code))]` for the
// Windows binary, and playback.rs allows dead code in a Windows test build
// (where its Unix transport cannot run). A second allowance on the same module
// is a duplicate attribute there, so the harness supplies outer allowances
// only on Unix; each module's own gated attribute covers Windows.
#[cfg_attr(unix, allow(dead_code))]
#[path = "../src/ipc.rs"]
mod ipc;

#[cfg_attr(unix, allow(dead_code))]
#[path = "../src/playback.rs"]
mod playback;
