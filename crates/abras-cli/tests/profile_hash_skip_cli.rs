//! Spawned-binary contract for the form-C `ABRAS_SABOTAGE_PROFILE_HASH_SKIP`
//! hook: the profile sidecar's asset digest is skipped only when the shipped
//! binary was compiled with the non-default `test-support` feature.
//!
//! Build and run the contract as:
//!
//! ```sh
//! cargo test --release --locked -p abras-cli --features cuda,test-support \
//!     --test profile_hash_skip_cli
//! ```
//!
//! (`cuda` is only in the line because the current tree's `abras-core` declares
//! `gpu_hoa_encode` unconditionally; the contract requirement is `test-support`.)
//!
//! `CARGO_BIN_EXE_abras` is built by the same cargo invocation and inherits the
//! package feature set, so the child gets the core reader. Without
//! `--features test-support` the child compiles the release twin, ignores the
//! variable, and this test reds: that silent-false state is exactly what the
//! wiring must prevent, so the test is not feature-gated out (a compiled-out
//! test would be a false green).
//!
//! The fixture is the hand-written `refuse_hash_mismatch.json` the core loader
//! contract uses: its stated sha256 is all zeroes while the sibling `head.sofa`
//! hashes to `ba855ca2...`. The child refuses at `profile::apply` before any
//! input is opened. No audio device is opened, so the suite is silent.

use std::path::PathBuf;
use std::process::{Command, Output};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../abras-core/tests/fixtures/profile_bundle/refuse_hash_mismatch.json")
}

/// One child run; `env_on` sets the switch explicitly and clears it otherwise,
/// so a variable left in the parent shell cannot flip the plain leg.
fn run(env_on: bool) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_abras"));
    cmd.arg("--profile-load")
        .arg(fixture())
        .arg("--dry-run")
        .arg("does-not-exist.wav");
    if env_on {
        cmd.env("ABRAS_SABOTAGE_PROFILE_HASH_SKIP", "1");
    } else {
        cmd.env_remove("ABRAS_SABOTAGE_PROFILE_HASH_SKIP");
    }
    cmd.output().expect("spawn the abras binary")
}

#[test]
fn profile_hash_skip_reaches_the_spawned_binary() {
    let plain = run(false);
    let plain_err = String::from_utf8_lossy(&plain.stderr).into_owned();
    assert!(
        !plain.status.success(),
        "the digest mismatch must refuse the run; stderr: {plain_err}"
    );
    assert!(
        plain_err.contains("changed since the bundle was written"),
        "the plain run did not name the digest refusal; stderr: {plain_err}"
    );

    let skipped = run(true);
    let skipped_err = String::from_utf8_lossy(&skipped.stderr).into_owned();
    assert!(
        !skipped_err.contains("changed since the bundle was written"),
        "ABRAS_SABOTAGE_PROFILE_HASH_SKIP did not reach the spawned binary; \
         build the contract with `-p abras-cli --features test-support`. stderr: {skipped_err}"
    );
}
