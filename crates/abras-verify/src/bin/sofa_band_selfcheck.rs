//! Octave-sampling self-check for a SOFA HRIR set.
//!
//! `validate_hrtf` compares a BEM HRTF evaluated at `--subfreqs` monochromatic
//! frequencies against a measured reference integrated over every FFT bin of
//! the octave (`fc/√2 … fc·√2`: 525 bins at 8 kHz, 998 at 16 kHz). When the BEM
//! side is a single frequency at the octave centre, that comparison charges the
//! BEM with the full within-octave variation of the reference — pinna notches
//! 1–2 kHz wide at 16 kHz, and the measurement chain's high-frequency rolloff.
//!
//! This probe measures that penalty with no BEM involved: it reads one SOFA,
//! takes its own octave-band level as the reference, and compares it against
//! the same IR sampled at the `--subfreqs` frequencies the BEM would use. A
//! perfect model would score exactly these numbers if its only error were the
//! frequency-sampling mismatch.
//!
//! Output columns match `validate_hrtf`'s comparison rows (`offset_db`,
//! `mean_db`, `rms_db`, `shape_rms_db`, …) and use the same offset convention:
//! one constant per ear fitted across every band in the run, then per-band
//! residual statistics. `shape_rms_db` is the offset- and mean-invariant shape
//! error.
//!
//! ```text
//! sofa_band_selfcheck --sofa FILE [--bands 8000,16000] [--subfreqs 1] [--dirs N]
//! ```

#[path = "validate_hrtf/bands.rs"]
#[allow(dead_code)] // shared module: only the band-level and Stats halves are used here
mod bands;

use abras_core::fft::{Complex, FftPlan};
use abras_core::sofa::{SimpleFreeFieldHrir, read_sofa_file};
use bands::{ANALYSIS_FFT, Stats, band_edges, band_subfreqs, ir_band_level};
use std::path::PathBuf;

const DEFAULT_BANDS: [f64; 2] = [8000.0, 16000.0];

struct Args {
    sofa: PathBuf,
    bands: Vec<f64>,
    subfreqs: usize,
    dirs: Option<usize>,
}

fn usage() -> &'static str {
    "usage: sofa_band_selfcheck --sofa FILE [--bands 8000,16000] [--subfreqs 1] [--dirs N]\n"
}

fn parse_args() -> Result<Args, String> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I>(argv: I) -> Result<Args, String>
where
    I: IntoIterator<Item = String>,
{
    let mut a = Args {
        sofa: PathBuf::new(),
        bands: DEFAULT_BANDS.to_vec(),
        subfreqs: 1,
        dirs: None,
    };
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--sofa" => a.sofa = PathBuf::from(val("--sofa")?),
            "--bands" => {
                let s = val("--bands")?;
                a.bands = s
                    .split(',')
                    .map(|x| x.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--bands must be comma-separated numbers")?;
                // `f64::from_str` accepts NaN, infinities and negatives; every
                // one of them yields a band with no bin the analysis can use.
                if let Some(bad) = a.bands.iter().find(|v| !v.is_finite() || **v <= 0.0) {
                    return Err(format!(
                        "--bands values must be positive finite numbers, got {bad}"
                    ));
                }
            }
            "--subfreqs" => {
                a.subfreqs = val("--subfreqs")?
                    .parse()
                    .map_err(|_| "--subfreqs must be a positive integer")?;
                if a.subfreqs == 0 {
                    return Err("--subfreqs must be positive".into());
                }
            }
            "--dirs" => {
                let n = val("--dirs")?
                    .parse::<usize>()
                    .map_err(|_| "--dirs must be a positive integer")?;
                if n == 0 {
                    return Err("--dirs must be positive".into());
                }
                a.dirs = Some(n);
            }
            "-h" | "--help" => {
                print!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}\n{}", usage())),
        }
    }
    if a.sofa.as_os_str().is_empty() {
        return Err(format!("--sofa is required\n{}", usage()));
    }
    Ok(a)
}

/// Mean power in dB of the IR sampled at `sub` frequencies, using the same
/// FFT the octave reference uses (nearest bin to each frequency).
fn sampled_level_db(ir: &[f64], fs: f64, sub: &[f64], plan: &FftPlan) -> (Option<f64>, usize) {
    let n = plan.len();
    let mut input = vec![0.0_f64; n];
    let m = ir.len().min(n);
    input[..m].copy_from_slice(&ir[..m]);
    let mut scratch = vec![Complex::ZERO; n];
    let mut out = vec![Complex::ZERO; n / 2 + 1];
    plan.rfft(&input, &mut scratch, &mut out);
    let bin_hz = fs / n as f64;
    let mut sum = 0.0_f64;
    let mut used = 0usize;
    for &f in sub {
        let k = (f / bin_hz).round() as usize;
        if k < out.len() {
            sum += out[k].norm_sq();
            used += 1;
        }
    }
    (
        (used > 0).then(|| 10.0 * (sum / used as f64).max(1e-300).log10()),
        used,
    )
}

/// One band/ear comparison: the per-direction sampled-minus-octave deltas plus
/// the evidence counts the row reports.
struct Row {
    fc: f64,
    ear: usize,
    deltas: Vec<f64>,
    support_bins: usize,
    used_subs: usize,
}

fn ear_label(ear: usize) -> &'static str {
    ["left", "right"].get(ear).copied().unwrap_or("rx")
}

/// Every requested (band, ear) must carry one delta per direction. An empty or
/// short row would print `n=0` and all-zero statistics, which reads as a
/// perfect score; refuse to report it.
fn require_evidence(rows: &[Row], dirs: usize) -> Result<(), String> {
    for r in rows {
        if r.deltas.len() != dirs {
            return Err(format!(
                "band {} Hz ear {}: {} of {dirs} directions produced a comparison \
                 (support_bins={}, subfreqs_used={}); refusing an incomplete row",
                r.fc,
                ear_label(r.ear),
                r.deltas.len(),
                r.support_bins,
                r.used_subs
            ));
        }
    }
    Ok(())
}

fn run(a: &Args) -> Result<(), String> {
    let sofa: SimpleFreeFieldHrir = read_sofa_file(&a.sofa).map_err(|e| e.to_string())?;
    run_with_sofa(a, &sofa)
}

fn run_with_sofa(a: &Args, sofa: &SimpleFreeFieldHrir) -> Result<(), String> {
    let fs = sofa.sampling_rate_hz;
    let dirs = a.dirs.unwrap_or(sofa.m).min(sofa.m);
    let plan = FftPlan::new(ANALYSIS_FFT);
    println!(
        "# sofa {}: m={} r={} n={} fs={} Hz, {} directions, {} subfreqs",
        a.sofa.display(),
        sofa.m,
        sofa.r,
        sofa.n,
        fs,
        dirs,
        a.subfreqs
    );
    println!(
        "selfcheck,ear,band_hz,n,offset_db,mean_db,rms_db,shape_rms_db,median_abs_db,\
         p95_abs_db,max_abs_db,support_bins,subfreqs"
    );

    // Per (band, ear) delta vectors, exactly the harness's reference-vs-sampled
    // difference: delta = sampled_db - octave_reference_db.
    let mut rows: Vec<Row> = Vec::new();
    for &fc in &a.bands {
        let (lo, hi) = band_edges(fc);
        let sub: Vec<f64> = band_subfreqs(fc, a.subfreqs)
            .into_iter()
            .filter(|f| *f >= lo && *f < hi && *f <= 0.5 * fs)
            .collect();
        // The previous fallback `sub = vec![fc]` sampled a frequency with no
        // bin below Nyquist, so `sampled_level_db` reported nothing and the
        // row printed as an all-zero perfect score. A band the run cannot
        // sample is an error, not a silent row.
        if sub.is_empty() {
            return Err(format!(
                "band {fc} Hz: no --subfreqs frequency in [{lo}, {hi}) lies at or below \
                 Nyquist ({} Hz); there is nothing to sample",
                0.5 * fs
            ));
        }
        for ear in 0..sofa.r {
            let mut deltas = Vec::with_capacity(dirs);
            let mut support_bins = 0usize;
            let mut used_subs = 0usize;
            for m in 0..dirs {
                let ir = sofa
                    .response(m, ear)
                    .ok_or_else(|| format!("response missing for m={m} ear={ear}"))?;
                let reference = ir_band_level(ir, fs, fc, &plan);
                support_bins = reference.support;
                let (sampled, used) = sampled_level_db(ir, fs, &sub, &plan);
                used_subs = used;
                if let Some(level) = sampled
                    && let Some(ref_db) = reference.level_db
                {
                    deltas.push(level - ref_db);
                }
            }
            rows.push(Row {
                fc,
                ear,
                deltas,
                support_bins,
                used_subs,
            });
        }
    }
    require_evidence(&rows, dirs)?;

    // Shared per-ear offset across every band in the run (harness convention).
    let offsets: Vec<f64> = (0..sofa.r)
        .map(|ear| {
            let mut sum = 0.0;
            let mut n = 0usize;
            for r in rows.iter().filter(|r| r.ear == ear) {
                for &d in &r.deltas {
                    sum += d;
                    n += 1;
                }
            }
            if n > 0 { sum / n as f64 } else { 0.0 }
        })
        .collect();

    for r in &rows {
        let off = offsets[r.ear];
        let residual: Vec<f64> = r.deltas.iter().map(|d| d - off).collect();
        let stats = Stats::from_deltas(&residual);
        let shape = (stats.rms_db * stats.rms_db - stats.mean_db * stats.mean_db)
            .max(0.0)
            .sqrt();
        println!(
            "selfcheck,{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{}",
            ear_label(r.ear),
            r.fc,
            stats.n,
            off,
            stats.mean_db,
            stats.rms_db,
            shape,
            stats.median_abs_db,
            stats.p95_abs_db,
            stats.max_abs_db,
            r.support_bins,
            r.used_subs
        );
    }
    Ok(())
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&a) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::sofa::{PositionMetadata, SofaMetadata};

    fn parse(argv: &[&str]) -> Result<Args, String> {
        parse_args_from(argv.iter().map(|s| s.to_string()))
    }

    /// A synthetic SOFA with a unit impulse in every response.
    fn synthetic_sofa(fs: f64, m: usize, r: usize, n: usize) -> SimpleFreeFieldHrir {
        let mut ir = vec![0.0_f64; m * r * n];
        for block in 0..m * r {
            ir[block * n] = 1.0;
        }
        SimpleFreeFieldHrir {
            metadata: SofaMetadata::default(),
            m,
            r,
            n,
            sampling_rate_hz: fs,
            ir,
            delay_samples: vec![0.0; m * r],
            source_position: vec![[0.0, 0.0, 1.0]; m],
            receiver_position: vec![[0.0, 0.0, 0.0]; r],
            listener_position: vec![[0.0, 0.0, 0.0]],
            listener_view: vec![[1.0, 0.0, 0.0]],
            listener_up: vec![[0.0, 0.0, 1.0]],
            source_view: None,
            source_up: None,
            emitter_position: None,
            position_metadata: PositionMetadata::default(),
            normalization: None,
        }
    }

    fn args(bands: Vec<f64>, dirs: Option<usize>) -> Args {
        Args {
            sofa: PathBuf::from("synthetic.sofa"),
            bands,
            subfreqs: 1,
            dirs,
        }
    }

    #[test]
    fn bands_must_be_positive_and_finite() {
        for bad in ["NaN", "inf", "-inf", "0", "-8000", "8000,NaN"] {
            assert!(
                parse(&["--sofa", "x.sofa", "--bands", bad]).is_err(),
                "--bands {bad} must be refused"
            );
        }
        let a = parse(&["--sofa", "x.sofa"]).expect("defaults parse");
        assert_eq!(a.bands, DEFAULT_BANDS.to_vec());
        let a = parse(&["--sofa", "x.sofa", "--bands", "8000,16000"]).expect("explicit bands");
        assert_eq!(a.bands, vec![8000.0, 16000.0]);
    }

    #[test]
    fn subfreqs_and_dirs_stay_positive() {
        assert!(parse(&["--sofa", "x.sofa", "--subfreqs", "0"]).is_err());
        assert!(parse(&["--sofa", "x.sofa", "--dirs", "0"]).is_err());
    }

    #[test]
    fn band_with_no_sampling_frequency_is_an_error() {
        let sofa = synthetic_sofa(44_100.0, 2, 2, 64);
        let err = run_with_sofa(&args(vec![30_000.0], Some(2)), &sofa)
            .expect_err("a band above Nyquist has nothing to sample");
        assert!(err.contains("Nyquist"), "{err}");
    }

    #[test]
    fn nan_band_is_rejected_end_to_end() {
        let sofa = synthetic_sofa(48_000.0, 1, 2, 64);
        assert!(run_with_sofa(&args(vec![f64::NAN], None), &sofa).is_err());
    }

    #[test]
    fn zero_evidence_rows_are_refused() {
        let full = Row {
            fc: 8000.0,
            ear: 0,
            deltas: vec![0.1, 0.2],
            support_bins: 525,
            used_subs: 1,
        };
        assert!(require_evidence(std::slice::from_ref(&full), 2).is_ok());
        let empty = Row {
            fc: 8000.0,
            ear: 0,
            deltas: Vec::new(),
            support_bins: 0,
            used_subs: 0,
        };
        let err = require_evidence(std::slice::from_ref(&empty), 2)
            .expect_err("an empty row must be refused");
        assert!(err.contains("0 of 2"), "{err}");
    }

    #[test]
    fn supported_band_reports_a_full_row() {
        let sofa = synthetic_sofa(44_100.0, 2, 2, 256);
        run_with_sofa(&args(vec![8000.0], Some(2)), &sofa)
            .expect("8 kHz is representable at 44.1 kHz");
    }
}
