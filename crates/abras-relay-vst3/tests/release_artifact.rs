//! Release-artifact audit: the shipped VST 3 plugin must not carry a live
//! `ABRAS_SABOTAGE_*` environment reader.
//!
//! The shell's own reader is compiled only under `cfg(any(test,
//! debug_assertions))` (see `src/lib.rs::flag`). This audit checks the built
//! shared object, not the source: it scans the release `cdylib` for every
//! `ABRAS_SABOTAGE_` name and fails on any hit. A missing artifact is a hard
//! failure, never a skip.
//!
//! ```sh
//! cargo build --release -p abras-relay-vst3
//! cargo test --release -p abras-relay-vst3 --test release_artifact -- --ignored
//! ```
//!
//! Sabotage: delete the `#[cfg(any(test, debug_assertions))]` line above
//! `fn flag` in `src/lib.rs` and rebuild release — the fifteen
//! `ABRAS_SABOTAGE_VST3_*` names appear in the artifact (debug builds carry
//! them by design and are the positive control) and this test goes red.

use std::collections::BTreeSet;
use std::path::PathBuf;

const NEEDLE: &[u8] = b"ABRAS_SABOTAGE_";

/// The release cdylib, resolved the same way `host_smoke.rs` resolves the
/// debug one: `CARGO_TARGET_DIR` first, then walking up from the test binary.
fn cdylib_path() -> PathBuf {
    let name = format!(
        "{}abras_relay_vst3{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    if let Some(target) = std::env::var_os("CARGO_TARGET_DIR") {
        let candidate = PathBuf::from(target).join("release").join(&name);
        if candidate.exists() {
            return candidate;
        }
    }
    let mut directory = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(PathBuf::from));
    while let Some(current) = directory {
        let candidate = current.join(&name);
        if candidate.exists() {
            return candidate;
        }
        directory = current.parent().map(PathBuf::from);
    }
    panic!(
        "`{name}` not found; run `cargo build --release -p abras-relay-vst3` first \
         (a missing artifact is a failure, not a skip)"
    );
}

/// Every `ABRAS_SABOTAGE_<NAME>` run in `bytes`. Rust concatenates string
/// literals in `.rodata` without separators, so a name ends at the next
/// occurrence of the needle or the first byte outside `[A-Z0-9_]`.
fn switch_names(bytes: &[u8]) -> BTreeSet<String> {
    let starts: Vec<usize> = bytes
        .windows(NEEDLE.len())
        .enumerate()
        .filter(|(_, window)| *window == NEEDLE)
        .map(|(index, _)| index)
        .collect();
    let mut names = BTreeSet::new();
    for (position, &start) in starts.iter().enumerate() {
        let limit = starts.get(position + 1).copied().unwrap_or(bytes.len());
        let mut end = start + NEEDLE.len();
        while end < limit
            && (bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit()
                || bytes[end] == b'_')
        {
            end += 1;
        }
        names.insert(String::from_utf8_lossy(&bytes[start..end]).into_owned());
    }
    names
}

#[test]
#[ignore = "release-artifact audit: build release first, then run with --ignored"]
fn release_cdylib_carries_no_sabotage_switch_names() {
    if cfg!(debug_assertions) {
        panic!(
            "this audit must run against the release profile: \
             cargo test --release -p abras-relay-vst3 --test release_artifact -- --ignored"
        );
    }
    let path = cdylib_path();
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    assert!(
        bytes.len() > 64 * 1024,
        "{} is only {} bytes, not the built plugin",
        path.display(),
        bytes.len()
    );

    let names = switch_names(&bytes);
    let vst3: Vec<&str> = names
        .iter()
        .filter(|name| name.starts_with("ABRAS_SABOTAGE_VST3_"))
        .map(String::as_str)
        .collect();
    let other: Vec<&str> = names
        .iter()
        .filter(|name| !name.starts_with("ABRAS_SABOTAGE_VST3_"))
        .map(String::as_str)
        .collect();

    // The shell's reader is the switch family this crate owns: its absence is
    // the operator-audit fix. The debug artifact carries all seven names, so a
    // hit here cannot be a false positive of the scan.
    assert!(
        vst3.is_empty(),
        "the VST 3 shell's env reader leaked into the release artifact: {vst3:?}; \
         keep `flag` under `cfg(any(test, debug_assertions))`"
    );
    // The strict operator contract: no reader at all may survive into the
    // shipped plugin. Hits here come from linked crates whose readers are not
    // yet gated; gate them exactly like the shell's.
    assert!(
        other.is_empty(),
        "the release artifact still carries sabotage switch names from linked \
         crates: {other:?}; every env reader in the link line must be \
         cfg-gated like the shell's"
    );
}
