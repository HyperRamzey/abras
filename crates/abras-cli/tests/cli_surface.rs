//! CLI-surface contract for the flags the 2026-12-05 wiring audit found with no
//! test invoking them. Each flag must be listed by clap-generated `--help` and
//! accepted by the parser: an invocation naming only the flag reaches clap's
//! missing-input path, while an unregistered flag fails earlier with
//! "unexpected argument" and a bad value with "invalid value".
//!
//! No audio is opened and no render starts: every command here stops at
//! argument parsing (or, for `abras-scan`, at its no-input usage message).

use std::process::{Command, Output};

/// `abras` flags the audit found untested, with the smallest accepted value.
const ABRAS_CASES: &[&[&str]] = &[
    &["--exact-ntt"],
    &["--true-peak", "4"],
    &["--upmix-no-lfe"],
    &["--hesuvi-rate", "48000"],
    &["--hptf-ref-freq-hz", "1000"],
    &["--hptf-smoothing-octaves", "1"],
    &["--target-tilt", "0"],
    &["--sha256"],
    &["--no-metadata"],
    &["--precision", "24"],
    &["--device", "none"],
    &["--ir-gtype", "peak"],
    &["--quiet"],
    &["--plus-focus", "0.5"],
    &["--plus-surround", "1.0"],
    &["--plus-bass-mono", "80"],
    &["--plus-head-radius", "0.0875"],
    &["--plus-torso-height", "0.26"],
    &["--plus-pinna-shelf", "0"],
    &["--plus-slepian"],
    &["--plus-fdn"],
    &["--plus-warped-decorr"],
];

/// `abras-scan` flags the audit found untested.
const SCAN_CASES: &[&[&str]] = &[&["--anchor-mm", "100"], &["--remesh-max-faces", "200000"]];

fn run(bin: &str, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("spawn {bin}: {e}"))
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn previously_untested_abras_flags_are_documented_and_accepted() {
    let help = stdout_of(&run(env!("CARGO_BIN_EXE_abras"), &["--help"]));
    for case in ABRAS_CASES.iter().copied() {
        let flag = case[0];
        assert!(help.contains(flag), "--help does not list {flag}");
        let out = run(env!("CARGO_BIN_EXE_abras"), case);
        let err = stderr_of(&out);
        assert!(
            !err.contains("unexpected argument") && !err.contains("invalid value"),
            "{flag} was rejected by the parser:\n{err}"
        );
        assert!(
            err.contains("required arguments were not provided"),
            "{flag} did not reach the missing-input check:\n{err}"
        );
    }
}

#[test]
fn previously_untested_scan_flags_are_documented_and_accepted() {
    let help = stdout_of(&run(env!("CARGO_BIN_EXE_abras-scan"), &["--help"]));
    for case in SCAN_CASES.iter().copied() {
        let flag = case[0];
        assert!(help.contains(flag), "--help does not list {flag}");
        let out = run(env!("CARGO_BIN_EXE_abras-scan"), case);
        assert!(
            out.status.success(),
            "{flag} did not parse: {}",
            stderr_of(&out)
        );
        assert!(
            stdout_of(&out).contains("Pass `--dng"),
            "{flag} did not reach the no-input usage message"
        );
    }
}

/// The help text itself is part of the surface: `--bridge-layout` used to
/// describe only the WFX mask, and `--ir-dry`/`--ir-maxp` had no description.
#[test]
fn help_describes_both_916_beds_and_the_ir_partition_knobs() {
    let help = stdout_of(&run(env!("CARGO_BIN_EXE_abras"), &["--help"]));
    assert!(
        help.contains("BS.2051") && help.contains("22-slot"),
        "--bridge-layout help does not describe the exact 22-slot 9.1.6 bed"
    );
    assert!(
        help.contains("9.1.6-wfx"),
        "--bridge-layout help does not document the accepted 9.1.6-wfx value"
    );
    assert!(
        help.contains("Dry (unprocessed) gain"),
        "--ir-dry help is blank"
    );
    assert!(
        help.contains("Largest FFT partition size"),
        "--ir-maxp help is blank"
    );
}
