//! Byte pin for the wired `three_d_room.json` profile fixture.
//!
//! The staged proposal under `target/agent-logs/proposed-profile-fixtures/`
//! (499 B, absolute `head.sofa` path, `b7e075d6…`) is a superseded pre-wire
//! artifact: at wire-in time it was rewritten to the relative-path form the
//! loader resolves against the sidecar's directory. The wired fixture is that
//! 429 B form (`ddb3028f…`; 428 B before the `abras-profile/2` schema-token
//! rename added one byte), loaded by the core contract
//! (`profile_bundle_contract.rs::three_d_room_bundle_loads`) and by the GUI
//! profile reader. This test pins the wired bytes so a regeneration with
//! machine-specific absolute paths cannot land silently.
//!
//! Sabotage: `ABRAS_SABOTAGE_FIXTURE_HASH=1` applies the same pin to a
//! one-byte-different copy, so the hash assertion can be shown red without
//! editing the tree.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The wired fixture: 429 bytes, sha256 `ddb3028f…`.
const FIXTURE_SHA256: &str = "ddb3028fedf7255bbdbec1ce3172eb94f053c94c8236cab9e1dbb2cde1e0b514";
const FIXTURE_BYTES: usize = 429;

/// Sabotage switches accept only an explicit affirmative: exactly `1` or `true`
/// enables the leg. `0`, `false`, empty, or any other value is disabled.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../abras-core/tests/fixtures/profile_bundle")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

#[test]
fn wired_three_d_room_fixture_is_the_pinned_relative_path_form() {
    let path = fixture_dir().join("three_d_room.json");
    let mut bytes =
        std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()));

    let what =
        if sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_FIXTURE_HASH").ok().as_deref()) {
            // One flipped byte in the middle: same length, different bytes, so the
            // pin must be what refuses it rather than the size check.
            let mid = bytes.len() / 2;
            bytes[mid] ^= 0x01;
            "the one-byte-different copy"
        } else {
            "the wired fixture"
        };

    assert_eq!(
        bytes.len(),
        FIXTURE_BYTES,
        "{what} is not the 429 B relative-path form; the staged 499 B proposal embeds a \
         machine-specific absolute head.sofa path"
    );
    assert_eq!(
        sha256_hex(&bytes),
        FIXTURE_SHA256,
        "{what} does not hash to the pinned fixture"
    );

    let text = std::str::from_utf8(&bytes).expect("the fixture is UTF-8 JSON");
    let doc: serde_json::Value = serde_json::from_str(text).expect("the fixture is JSON");
    assert_eq!(doc["engine"]["mode"], "3d");
    assert_eq!(doc["engine"]["plus_cfg"], serde_json::json!({}));
    assert_eq!(
        doc["head"]["sofa"]["path"], "head.sofa",
        "the wired fixture must stay relative: the loader resolves it against the sidecar's \
         directory, and an absolute path only runs on the machine that baked it"
    );
    assert_eq!(doc["room"]["preset"], "musikverein");
}

/// Sabotage switches are affirmative-only: a gate matrix that exports every
/// flag as `0`, `false`, or empty must not perturb the pin. Pure predicate, so
/// this never mutates the shared process environment.
#[test]
fn sabotage_switches_require_an_explicit_affirmative() {
    for on in [Some("1"), Some("true")] {
        assert!(sabotage_flag_enabled(on), "{on:?} must enable the leg");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some(" 1"),
    ] {
        assert!(!sabotage_flag_enabled(off), "{off:?} must disable the leg");
    }
}
