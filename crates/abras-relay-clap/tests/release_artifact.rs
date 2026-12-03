//! Release-artifact audit: the shipped CLAP plugin must not carry a live
//! `ABRAS_SABOTAGE_*` environment reader, any switch name, or the word
//! "sabotage" in any casing.
//!
//! The shell's switches (`src/lib.rs`) and the parameter switch
//! (`src/params.rs`) exist only under `cfg(any(test, debug_assertions))`; a
//! release build compiles constant-`false` stubs instead, with no env read and
//! no name. This audit checks the built shared object, not the source.
//!
//! ```sh
//! cargo build --release -p abras-relay-clap
//! cargo test --release -p abras-relay-clap --test release_artifact -- --ignored
//! ```
//!
//! Discrimination is by artifact: the debug cdylib carries every switch name
//! (positive control). Point `CARGO_TARGET_DIR` at a tree whose
//! `release/libabras_relay_clap.so` is the debug copy and this test goes red,
//! listing the leaked names — which is how the audit was shown to bite.

use std::collections::BTreeSet;
use std::path::PathBuf;

const NEEDLE: &[u8] = b"ABRAS_SABOTAGE_";
const WORD: &[u8] = b"sabotage";

/// The release cdylib, resolved the way `abras-relay-vst3/tests/
/// release_artifact.rs` resolves its plugin: `CARGO_TARGET_DIR` first, then
/// walking up from the test binary.
fn cdylib_path() -> PathBuf {
    let name = format!(
        "{}abras_relay_clap{}",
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
        "`{name}` not found; run `cargo build --release -p abras-relay-clap` first \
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

/// Case-insensitive scan for the bare word; catches a lowercased mention that
/// the uppercase name scan cannot see.
fn mentions_sabotage(bytes: &[u8]) -> bool {
    bytes
        .windows(WORD.len())
        .any(|window| window.eq_ignore_ascii_case(WORD))
}

#[test]
#[ignore = "release-artifact audit: build release first, then run with --ignored"]
fn release_cdylib_carries_no_sabotage_switch_names() {
    if cfg!(debug_assertions) {
        panic!(
            "this audit must run against the release profile: \
             cargo test --release -p abras-relay-clap --test release_artifact -- --ignored"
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
    let clap: Vec<&str> = names
        .iter()
        .filter(|name| name.starts_with("ABRAS_SABOTAGE_CLAP_"))
        .map(String::as_str)
        .collect();
    let plugin: Vec<&str> = names
        .iter()
        .filter(|name| name.starts_with("ABRAS_SABOTAGE_PLUGIN_"))
        .map(String::as_str)
        .collect();
    let other: Vec<&str> = names
        .iter()
        .filter(|name| {
            !name.starts_with("ABRAS_SABOTAGE_CLAP_") && !name.starts_with("ABRAS_SABOTAGE_PLUGIN_")
        })
        .map(String::as_str)
        .collect();

    assert!(
        clap.is_empty(),
        "the CLAP shell's switch names leaked into the release artifact: {clap:?}; \
         keep every `SABOTAGE_CLAP_*` const and reader under \
         `cfg(any(test, debug_assertions))`"
    );
    assert!(
        plugin.is_empty(),
        "the relay core's switch names leaked into the release artifact: {plugin:?}; \
         gate them like the shell's"
    );
    assert!(
        other.is_empty(),
        "the release artifact still carries sabotage switch names from linked \
         crates: {other:?}; every env reader in the link line must be \
         cfg-gated like the shell's"
    );
    assert!(
        !mentions_sabotage(&bytes),
        "{} contains the word \"sabotage\" (any casing): a switch mention survived \
         into the shipped plugin",
        path.display()
    );
}
