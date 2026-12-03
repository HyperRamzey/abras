//! `validate_room` — measured RT60 conformance harness for OpenAIR impulse responses.
//!
//! This harness does not implement room acoustics itself: it feeds each measured
//! RIR through the existing ISO 3382-1 code path in `src/bin/iso3382/`
//! (`wavread` → `metrics::analyze` → per-octave T20/T30/EDT) and compares the
//! decoded 500 Hz octave T30 against the RT60 value published with the dataset.
//!
//! The reference used here is the `openair` database, version 1.0.0, as
//! distributed by audEERING (`audb`); its `rir` table carries one measured RT60
//! per file, at 500 Hz, under CC BY 4.0. The original OpenAIR site
//! (`openairlib.net`, University of York) is offline (hosting suspended,
//! expired certificate), so the audb distribution is used and its per-file MD5
//! checksums are recorded next to the cached WAVs.
//!
//! Output is CSV on stdout, one row per file and octave band:
//!
//! ```text
//! file,room,band_hz,t30_s,t20_s,edt_s,reference_s,delta_s,delta_pct
//! ```
//!
//! `reference_s` is empty for bands the dataset does not publish (everything
//! except 500 Hz); those rows are the measured per-band profile, not deltas.
//! A summary goes to stderr so stdout stays parseable.
//!
//! Usage:
//! ```text
//! validate_room --rir-dir DIR --reference CSV [--limit N] [--json]
//! validate_room --selftest [--sabotage-pct P]
//! ```
//!
//! Exit status: 0 all comparisons ran, 1 an entry failed or the self-test
//! failed, 2 usage error.

// The ISO 3382 modules are shared verbatim with the `iso3382` bin; each bin is
// its own crate root, so items this harness does not call read as dead code.
#[allow(dead_code)]
#[path = "iso3382/filterbank.rs"]
mod filterbank;
#[allow(dead_code)]
#[path = "iso3382/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "iso3382/wavread.rs"]
mod wavread;
// `wavread`'s unit tests use the iso3382 bin's fixtures through `crate::testutil`;
// this bin is its own crate root, so the same file is included here under
// `cfg(test)` to keep `cargo test -p abras-verify` compiling.
#[cfg(test)]
#[allow(dead_code)]
#[path = "iso3382/testutil.rs"]
mod testutil;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const REFERENCE_BAND_HZ: f64 = 500.0;
/// ISO 3382-1 inter-comparison tolerance used by the self-test. T30 estimation
/// from a finite, no-noise-floor-corrected response carries a few percent of
/// bias; 5 % is the acceptance band for the synthetic known-answer case.
const SELFTEST_TOL_PCT: f64 = 5.0;

#[derive(Clone, Debug)]
struct Reference {
    file: String,
    room: String,
    band_hz: f64,
    rt60_s: f64,
    source: String,
}

struct Args {
    rir_dir: PathBuf,
    reference: PathBuf,
    limit: Option<usize>,
    json: bool,
    selftest: bool,
    sabotage_pct: f64,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            rir_dir: PathBuf::new(),
            reference: PathBuf::new(),
            limit: None,
            json: false,
            selftest: false,
            sabotage_pct: 10.0,
        }
    }
}

fn usage() -> &'static str {
    "usage: validate_room --rir-dir DIR --reference CSV [--limit N] [--json]\n\
     \x20      validate_room --selftest [--sabotage-pct P]\n\
     \n\
     Compares ISO 3382-1 T30 (existing iso3382 code path) with published OpenAIR\n\
     RT60 values (audb `openair` 1.0.0, CC BY 4.0; the dataset publishes 500 Hz).\n\
     --selftest       synthetic exponential decay with a known T60, plus a\n\
     \x20                sabotaged reference that must fail the same check\n\
     --sabotage-pct P reference perturbation for the self-test (default 10)\n"
}

fn parse_args() -> Result<Option<Args>, String> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I>(argv: I) -> Result<Option<Args>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut a = Args::default();
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--rir-dir" => a.rir_dir = PathBuf::from(it.next().ok_or("--rir-dir needs a value")?),
            "--reference" => {
                a.reference = PathBuf::from(it.next().ok_or("--reference needs a value")?)
            }
            "--limit" => {
                let n = it.next().ok_or("--limit needs a value")?;
                let n: usize = n
                    .parse()
                    .map_err(|_| "--limit must be a positive integer")?;
                if n == 0 {
                    return Err("--limit must be a positive integer".into());
                }
                a.limit = Some(n);
            }
            "--json" => a.json = true,
            "--selftest" => a.selftest = true,
            "--sabotage-pct" => {
                let v = it.next().ok_or("--sabotage-pct needs a value")?;
                let v: f64 = v.parse().map_err(|_| "--sabotage-pct must be a number")?;
                // A non-finite perturbation makes the self-test's
                // `bad_pct <= tolerance` guard compare against NaN, which is
                // always false, so the sabotage leg would pass vacuously.
                if !v.is_finite() || v <= 0.0 {
                    return Err("--sabotage-pct must be a positive finite number".into());
                }
                a.sabotage_pct = v;
            }
            "-h" | "--help" => {
                print!("{}", usage());
                return Ok(None);
            }
            other => return Err(format!("unknown argument {other:?}\n{}", usage())),
        }
    }
    Ok(Some(a))
}

fn parse_reference(path: &Path) -> Result<Vec<Reference>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: cannot read reference CSV: {e}", path.display()))?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("reference CSV is empty")?;
    let cols: Vec<&str> = header.split(',').map(str::trim).collect();
    let idx = |name: &str| {
        cols.iter()
            .position(|c| *c == name)
            .ok_or_else(|| format!("reference CSV lacks a {name:?} column: {header:?}"))
    };
    let (fi, ri, bi, ti, si) = (
        idx("file")?,
        idx("room")?,
        idx("band_hz")?,
        idx("rt60_s")?,
        idx("source")?,
    );
    let mut out = Vec::new();
    for (lineno, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let get = |i: usize| {
            fields
                .get(i)
                .copied()
                .ok_or_else(|| format!("line {}: only {} fields", lineno + 2, fields.len()))
        };
        // `f64::from_str` accepts `NaN`, `inf` and negatives. A NaN or zero
        // `rt60_s` makes `delta_pct` NaN/infinite while the run still exits 0,
        // so the reference is validated here, before any comparison runs.
        let band_hz: f64 = get(bi)?
            .parse()
            .map_err(|_| format!("line {}: bad band_hz", lineno + 2))?;
        let rt60_s: f64 = get(ti)?
            .parse()
            .map_err(|_| format!("line {}: bad rt60_s", lineno + 2))?;
        if !band_hz.is_finite() || band_hz <= 0.0 {
            return Err(format!(
                "line {}: band_hz must be a positive finite number, got {band_hz}",
                lineno + 2
            ));
        }
        if !rt60_s.is_finite() || rt60_s <= 0.0 {
            return Err(format!(
                "line {}: rt60_s must be a positive finite number, got {rt60_s}",
                lineno + 2
            ));
        }
        out.push(Reference {
            file: get(fi)?.to_string(),
            room: get(ri)?.to_string(),
            band_hz,
            rt60_s,
            source: get(si)?.to_string(),
        });
    }
    if out.is_empty() {
        return Err("reference CSV has no data rows".into());
    }
    Ok(out)
}

fn find_band(rows: &[metrics::BandRow], hz: f64) -> Option<&metrics::BandRow> {
    rows.iter()
        .find(|r| r.supported && (r.band_hz - hz).abs() < 1e-9)
}

fn run(a: &Args) -> Result<bool, String> {
    let refs = parse_reference(&a.reference)?;
    let mut by_file: BTreeMap<&str, Vec<&Reference>> = BTreeMap::new();
    for r in &refs {
        by_file.entry(r.file.as_str()).or_default().push(r);
    }
    let mut analyzed = 0usize;
    let mut failed = 0usize;
    let mut deltas: Vec<f64> = Vec::new();
    let mut json_rows = Vec::new();
    let mut rows_out =
        String::from("file,room,band_hz,t30_s,t20_s,edt_s,reference_s,delta_s,delta_pct\n");
    let limit = a.limit.unwrap_or(usize::MAX);

    for (file, file_refs) in by_file.iter().take(limit) {
        let path = a.rir_dir.join(file);
        let rir = match wavread::read_wav(&path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: {e}");
                failed += 1;
                continue;
            }
        };
        let analysis = match metrics::analyze(&rir, true) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("error: {file}: {e}");
                failed += 1;
                continue;
            }
        };
        analyzed += 1;
        // One reference row per file per published band. Bands without a
        // published value still get a row: they are the measured profile.
        let mut published: BTreeMap<u64, &Reference> = BTreeMap::new();
        for r in file_refs {
            published.insert((r.band_hz * 1000.0).round() as u64, r);
        }
        for band in &analysis.bands {
            if !band.supported {
                continue;
            }
            let key = (band.band_hz * 1000.0).round() as u64;
            let reference = published.get(&key).copied();
            let t30 = band.metrics.t30_s;
            let t20 = band.metrics.t20_s;
            let edt = band.metrics.edt_s;
            let (ref_s, delta_s, delta_pct) = match reference {
                Some(r) => match t30 {
                    Some(m) => {
                        let d = m - r.rt60_s;
                        let pct = 100.0 * d / r.rt60_s;
                        deltas.push(d.abs());
                        (Some(r.rt60_s), Some(d), Some(pct))
                    }
                    None => (Some(r.rt60_s), None, None),
                },
                None => (None, None, None),
            };
            let fmt = |v: Option<f64>| v.map(|x| format!("{x:.6}")).unwrap_or_default();
            rows_out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{}\n",
                file,
                file_refs[0].room,
                band.band_hz,
                fmt(t30),
                fmt(t20),
                fmt(edt),
                fmt(ref_s),
                fmt(delta_s),
                delta_pct.map(|x| format!("{x:.3}")).unwrap_or_default()
            ));
            if a.json {
                json_rows.push(serde_json::json!({
                    "file": file,
                    "room": file_refs[0].room,
                    "band_hz": band.band_hz,
                    "t30_s": t30,
                    "t20_s": t20,
                    "edt_s": edt,
                    "reference_s": ref_s,
                    "reference_source": reference.map(|r| r.source.clone()),
                    "delta_s": delta_s,
                    "delta_pct": delta_pct,
                }));
            }
        }
        for hz in published.keys() {
            let row = find_band(&analysis.bands, *hz as f64 / 1000.0);
            if row.and_then(|b| b.metrics.t30_s).is_none() {
                eprintln!(
                    "error: {file}: no T30 for published band {hz} (layout {:?}, {} s)",
                    analysis.layout, analysis.duration_s
                );
                failed += 1;
            }
        }
    }

    if a.json {
        let summary = serde_json::json!({
            "files_analyzed": analyzed,
            "files_failed": failed,
            "published_band_hz": REFERENCE_BAND_HZ,
            "mean_abs_delta_s": deltas.iter().sum::<f64>() / deltas.len().max(1) as f64,
            "max_abs_delta_s": deltas.iter().copied().fold(0.0_f64, f64::max),
            "rows": json_rows,
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        print!("{rows_out}");
        eprintln!(
            "# analyzed={analyzed} failed={failed} published-band={REFERENCE_BAND_HZ} Hz \
             mean|delta|={:.4} s max|delta|={:.4} s",
            deltas.iter().sum::<f64>() / deltas.len().max(1) as f64,
            deltas.iter().copied().fold(0.0_f64, f64::max)
        );
    }
    Ok(failed == 0 && analyzed > 0)
}

/// Deterministic white noise shaped by a known exponential decay.
fn synthetic_rir(fs: u32, t60_s: f64, seconds: f64) -> metrics::Rir {
    let n = (fs as f64 * seconds).round() as usize;
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut ch = Vec::with_capacity(n);
    let decay = 1000.0_f64.ln() / t60_s;
    for i in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        let x = 2.0 * u - 1.0;
        let t = i as f64 / fs as f64;
        ch.push(x * (-decay * t).exp());
    }
    metrics::Rir {
        sample_rate: fs,
        channels: vec![ch],
    }
}

fn selftest(sabotage_pct: f64) -> Result<(), String> {
    let fs = 48_000u32;
    let t60 = 0.8_f64;
    // Long enough that the -35 dB T30 window and the Schroeder tail fit inside
    // the response (5.1 * T60 would reach -35 dB; 7.5 * T60 gives margin).
    let rir = synthetic_rir(fs, t60, 7.5 * t60);
    let analysis = metrics::analyze(&rir, true)?;
    let band = find_band(&analysis.bands, REFERENCE_BAND_HZ)
        .ok_or("synthetic RIR: 500 Hz band not supported")?;
    let measured = band
        .metrics
        .t30_s
        .ok_or("synthetic RIR: no T30 at 500 Hz")?;
    let pct = 100.0 * (measured - t60).abs() / t60;
    println!(
        "SELFTEST known-answer: synthetic T60={t60:.3} s measured T30={measured:.4} s \
         delta={:.3} % (tol {SELFTEST_TOL_PCT:.1} %)",
        100.0 * (measured - t60) / t60
    );
    if pct > SELFTEST_TOL_PCT {
        return Err(format!(
            "known-answer T30 {measured:.4} s is {pct:.2} % from {t60:.3} s"
        ));
    }

    // Sabotage: perturb the reference by +P %. The identical comparison must
    // now report a deviation of about P % and fail the tolerance.
    let bad = t60 * (1.0 + sabotage_pct / 100.0);
    let bad_pct = 100.0 * (measured - bad).abs() / bad;
    println!(
        "SELFTEST sabotage: reference {t60:.3} s -> {bad:.3} s (+{sabotage_pct:.1} %) \
         measured T30 delta={bad_pct:.3} % (must exceed {SELFTEST_TOL_PCT:.1} %)"
    );
    if bad_pct <= SELFTEST_TOL_PCT {
        return Err(format!(
            "sabotaged reference moved the metric only {bad_pct:.2} %; the check does not discriminate"
        ));
    }

    // The measured profile should be present at every supported octave band,
    // not just 500 Hz.
    let supported = analysis.bands.iter().filter(|b| b.supported).count();
    println!("SELFTEST bands: {supported} supported octave bands reported");
    if supported < 8 {
        return Err(format!("only {supported} octave bands supported"));
    }
    println!("SELFTEST PASS");
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let result = if args.selftest {
        selftest(args.sabotage_pct).map(|()| true)
    } else if args.rir_dir.as_os_str().is_empty() || args.reference.as_os_str().is_empty() {
        Err(format!(
            "--rir-dir and --reference are required (or use --selftest)\n{}",
            usage()
        ))
    } else {
        run(&args)
    };
    match result {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_with(extra: &[&str]) -> Result<Option<Args>, String> {
        let mut argv = vec!["--rir-dir", "rirs", "--reference", "ref.csv"];
        argv.extend_from_slice(extra);
        parse_args_from(argv.into_iter().map(str::to_string))
    }

    #[test]
    fn limit_must_be_a_positive_integer() {
        assert!(parse_with(&["--limit", "0"]).is_err(), "--limit 0");
        assert!(parse_with(&["--limit", "-1"]).is_err(), "--limit -1");
        let a = parse_with(&["--limit", "2"]).expect("valid").expect("args");
        assert_eq!(a.limit, Some(2));
    }

    #[test]
    fn sabotage_pct_must_be_positive_and_finite() {
        for bad in ["NaN", "inf", "-inf", "-5", "0"] {
            assert!(
                parse_with(&["--selftest", "--sabotage-pct", bad]).is_err(),
                "--sabotage-pct {bad} must be refused"
            );
        }
        let a = parse_with(&["--selftest", "--sabotage-pct", "10"])
            .expect("valid")
            .expect("args");
        assert_eq!(a.sabotage_pct, 10.0);
    }

    #[test]
    fn reference_rejects_non_finite_or_non_positive_numbers() {
        let dir = testutil::TempDir::new("room-ref");
        let path = dir.path().join("ref.csv");
        for (band, rt60) in [
            ("NaN", "0.5"),
            ("inf", "0.5"),
            ("-500", "0.5"),
            ("500", "NaN"),
            ("500", "inf"),
            ("500", "0"),
            ("500", "-1"),
        ] {
            testutil::write_text(
                &path,
                &format!("file,room,band_hz,rt60_s,source\nrir.wav,test,{band},{rt60},test\n"),
            );
            let err = parse_reference(&path).expect_err("invalid number must be refused");
            assert!(err.contains("line 2"), "band {band} rt60 {rt60}: {err}");
        }
        testutil::write_text(
            &path,
            "file,room,band_hz,rt60_s,source\nrir.wav,test,500,0.3,test\n",
        );
        let ok = parse_reference(&path).expect("valid reference");
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].band_hz, 500.0);
        assert_eq!(ok[0].rt60_s, 0.3);
    }

    #[test]
    fn nan_reference_fails_the_run_instead_of_reporting_a_nan_delta() {
        let dir = testutil::TempDir::new("room-nan");
        let rir = synthetic_rir(48_000, 0.3, 2.0);
        testutil::write_wav_f32(&dir.path().join("rir.wav"), 48_000, &rir.channels);
        let csv = dir.path().join("ref.csv");
        testutil::write_text(
            &csv,
            "file,room,band_hz,rt60_s,source\nrir.wav,test,500,NaN,test\n",
        );
        let a = Args {
            rir_dir: dir.path().to_path_buf(),
            reference: csv,
            ..Args::default()
        };
        let err = run(&a).expect_err("a NaN rt60 must fail the run");
        assert!(err.contains("rt60_s"), "{err}");
    }

    #[test]
    fn valid_reference_runs_green() {
        let dir = testutil::TempDir::new("room-ok");
        let rir = synthetic_rir(48_000, 0.3, 2.0);
        testutil::write_wav_f32(&dir.path().join("rir.wav"), 48_000, &rir.channels);
        let csv = dir.path().join("ref.csv");
        testutil::write_text(
            &csv,
            "file,room,band_hz,rt60_s,source\nrir.wav,test,500,0.3,test\n",
        );
        let a = Args {
            rir_dir: dir.path().to_path_buf(),
            reference: csv,
            ..Args::default()
        };
        assert_eq!(run(&a), Ok(true));
    }
}
