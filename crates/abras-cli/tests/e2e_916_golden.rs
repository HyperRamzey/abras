//! End-to-end contract for the exact BS.2051 9.1.6 bed (design §8.4).
//!
//! The source is a **host fixture**, not a repo fixture:
//! `$HOME/.cache/abras-papers/validation/9.1.6/sample.916.caf`, overridable with
//! `ABRAS_916_GOLDEN_CAF`. It is generated deterministically and pinned in
//! `tests/fixtures/e2e-916-golden.sha256`:
//!
//! ```sh
//! python3 -I scripts/gen_916_golden_caf.py            # default host path
//! python3 -I scripts/gen_916_golden_caf.py --out P    # explicit path
//! ```
//!
//! The original orender 16-ch CAF from the first run
//! (`/tmp/abras-916-test/sample.916.caf`) was lost with a reboot and is not
//! recoverable: orender 0.7.0 has no signal generator and the Omniphony
//! repository ships only a 12-ch 7.1.4 demo. The regenerated fixture keeps the
//! §8.4 identities checkable; the old DBTP/byte baselines no longer apply and
//! the measured values are printed for the ledger.
//!
//! Like the other host-fixture tests (`tests/spatial_container.rs`), this test
//! is `#[ignore]`d because the fixture and the render are host-side and slow:
//! run it with `--ignored`. When it runs, a missing fixture or a digest
//! mismatch **panics** — never a silent skip. The 6 MB CAF is deliberately not
//! committed; the generator is its source of truth.
//!
//! Golden identities asserted here:
//! * exit 0 and one written output;
//! * `report.mask == 4118079` (`0x3ed63f`), not the WFX 259839 (`0x3f6ff`);
//! * `report.order_speakers` is the yaml order, FWL/FWR/TSL/TSR on slots 18-21;
//! * the ffmpeg input declares the composite layout
//!   `FL+FR+FC+LFE+WL+WR+SL+SR+BL+BR+TFL+TFR+TSL+TSR+TBL+TBR`, because the
//!   exact bed cannot fit in a 32-bit WAV channel mask (design §2.3);
//! * two runs write byte-identical output (fixture and renderer deterministic).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The exact yaml order; FWL/FWR/TSL/TSR are real names, not aliases.
const ORDER: &str = "FL,FR,FC,LFE,FWL,FWR,SL,SR,BL,BR,TFL,TFR,TSL,TSR,TBL,TBR";

/// ffmpeg's composite spelling of the same bed: its wide pair is `WL/WR`.
const COMPOSITE: &str = "FL+FR+FC+LFE+WL+WR+SL+SR+BL+BR+TFL+TFR+TSL+TSR+TBL+TBR";

/// `MASK_9_1_6_BS2051`: the 16 exact slots, decimal 4118079.
const MASK: u64 = 4_118_079;

/// The speaker order the batch report must show (Rust `Debug` names).
const ORDER_SPEAKERS: [&str; 16] = [
    "Fl", "Fr", "Fc", "Lfe", "Fwl", "Fwr", "Sl", "Sr", "Bl", "Br", "Tfl", "Tfr", "Tsl", "Tsr",
    "Tbl", "Tbr",
];

fn fixture() -> PathBuf {
    let path = std::env::var_os("ABRAS_916_GOLDEN_CAF")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME is set"))
                .join(".cache/abras-papers/validation/9.1.6/sample.916.caf")
        });
    if !path.is_file() {
        panic!(
            "9.1.6 golden CAF missing at {}; regenerate it with \
             `python3 -I scripts/gen_916_golden_caf.py` (or set \
             ABRAS_916_GOLDEN_CAF), then compare its digest with \
             crates/abras-cli/tests/fixtures/e2e-916-golden.sha256",
            path.display()
        );
    }
    path
}

/// The digest pinned in `tests/fixtures/e2e-916-golden.sha256`.
fn pinned_digest() -> String {
    let manifest =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/e2e-916-golden.sha256");
    let text = std::fs::read_to_string(&manifest)
        .unwrap_or_else(|e| panic!("read {}: {e}", manifest.display()));
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .and_then(|line| line.split_whitespace().next())
        .unwrap_or_else(|| panic!("no digest line in {}", manifest.display()))
        .to_owned()
}

fn sha256(path: &Path) -> String {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .expect("run sha256sum");
    assert!(
        out.status.success(),
        "sha256sum failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .expect("sha256sum prints a digest")
        .to_owned()
}

fn render(src: &Path, out_dir: &Path) -> Output {
    std::fs::create_dir_all(out_dir).expect("create output dir");
    Command::new(env!("CARGO_BIN_EXE_abras"))
        .arg(src)
        .arg("-o")
        .arg(out_dir)
        .arg("-f")
        .arg("flac")
        .arg("--order")
        .arg(ORDER)
        .arg("--json")
        .output()
        .expect("run the abras binary")
}

/// The per-item report the batch prints under `--json`.
fn item_report(out: &Output) -> serde_json::Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find_map(|v| v.get("report").filter(|r| r.is_object()).cloned())
        .unwrap_or_else(|| {
            panic!(
                "no item report in stdout: status {}\nstdout:\n{}\nstderr:\n{}",
                out.status,
                stdout,
                String::from_utf8_lossy(&out.stderr)
            )
        })
}

fn flac_files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in entries {
            let path = entry.expect("read dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("flac") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

#[test]
#[ignore = "host fixture (6 MB, regenerated by scripts/gen_916_golden_caf.py) and a slow render; run with --ignored"]
fn exact_916_bed_renders_with_the_bs2051_identity() {
    let src = fixture();
    let want = pinned_digest();
    let got = sha256(&src);
    assert_eq!(
        got,
        want,
        "the 9.1.6 golden CAF at {} does not match its pinned digest; \
         regenerate with `python3 -I scripts/gen_916_golden_caf.py`",
        src.display()
    );

    let work = Path::new(env!("CARGO_TARGET_TMPDIR")).join("e2e-916-golden");
    let _ = std::fs::remove_dir_all(&work);
    let out_a = work.join("a");
    let out = render(&src, &out_a);
    assert!(
        out.status.success(),
        "abras failed: status {}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report = item_report(&out);

    assert_eq!(
        report["mask"].as_u64(),
        Some(MASK),
        "the exact bed must carry MASK_9_1_6_BS2051 (4118079), not the WFX mask: {report}"
    );
    let speakers: Vec<&str> = report["order_speakers"]
        .as_array()
        .unwrap_or_else(|| panic!("no order_speakers in {report}"))
        .iter()
        .map(|v| v.as_str().expect("speaker names are strings"))
        .collect();
    assert_eq!(
        speakers, ORDER_SPEAKERS,
        "the exact bed must be the yaml order with FWL/FWR/TSL/TSR on 18-21"
    );

    let input_cmd = report["input_cmd"].to_string();
    assert!(
        input_cmd.contains(COMPOSITE),
        "the ffmpeg input must declare the composite layout ({COMPOSITE}): {input_cmd}"
    );
    assert!(
        !input_cmd.contains("0x3ed63f"),
        "a 32-bit WAV mask cannot identify the exact bed, so the hex form must \
         not reach ffmpeg: {input_cmd}"
    );

    let files = flac_files(&out_a);
    assert_eq!(files.len(), 1, "expected one FLAC, found {files:?}");
    let bytes = std::fs::metadata(&files[0]).expect("stat output").len();
    assert!(bytes > 0, "the render wrote an empty FLAC");
    println!(
        "measured: mask {} dbtp {:?} bytes {} file {}",
        report["mask"],
        report["true_peak_dbtp"],
        bytes,
        files[0].display()
    );

    // Determinism: the fixture and the renderer are both deterministic, so a
    // second run must write identical bytes.
    let out_b = work.join("b");
    let out_b_run = render(&src, &out_b);
    assert!(
        out_b_run.status.success(),
        "second abras run failed: {}",
        String::from_utf8_lossy(&out_b_run.stderr)
    );
    let files_b = flac_files(&out_b);
    assert_eq!(files_b.len(), 1, "expected one FLAC on the rerun");
    let a = std::fs::read(&files[0]).expect("read first FLAC");
    let b = std::fs::read(&files_b[0]).expect("read second FLAC");
    assert_eq!(a, b, "two identical renders must be byte-identical");

    let _ = std::fs::remove_dir_all(&work);
}
