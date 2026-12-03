//! `validate_hrtf` — measured-HRTF conformance harness for the FMM-BEM path.
//!
//! Runs the existing public `abras_core::bem::FmmBemSolver` on the HUTUBS pp1
//! (FABIAN head-and-torso simulator) head mesh and compares the resulting
//! magnitude responses, per ear and per octave band, against the measured
//! HUTUBS pp1 HRIRs (SOFA `SimpleFreeFieldHRIR`, 440 directions, CC BY 4.0).
//! When the simulated HUTUBS set is present it is compared on its own 1730
//! directions as a solver-to-solver cross-check.
//!
//! Data provenance is recorded next to the cached files; the harness validates
//! the SOFA metadata (database, listener, license, dimensions, sampling rate)
//! before using them and refuses a mismatched file unless `--skip-provenance`
//! is given.
//!
//! Output is CSV on stdout, one row per comparison, ear and octave band:
//!
//! ```text
//! comparison,ear,band_hz,n,offset_db,mean_db,rms_db,shape_rms_db,median_abs_db,p95_abs_db,max_abs_db,support
//! ```
//!
//! `offset_db` is the constant per-ear calibration offset removed before the
//! residual statistics (BEM free-field normalisation vs measurement chain).
//! `support` is the number of FFT bins (measured path) or BEM subfrequencies.
//! `--per-direction FILE` writes the un-aggregated rows for plotting.
//!
//! Self-test: `validate_hrtf --selftest` checks the same statistic against the
//! analytic rigid-sphere (Mie) solution and sabotages the reference.

mod bands;
mod mesh;
mod selftest;

use abras_core::bem::{
    AdaptiveRemeshParams, BemMeshRefusal, BemOperator, BemOperatorChoice, BemOperatorPolicy,
    BemPreconditioner, DEFAULT_BEM_MAX_GMRES_ITERS, FmmBemSolver, FmmOctree, GmresReport,
    MEASURED_HEAD_MAX_KH, TriangleMesh, check_measured_head_mesh, max_edge_for_kh,
    try_adaptive_acoustic_remesh_with_budget,
};
use abras_core::fft::{Complex, FftPlan};
use abras_core::scattering::sph_to_cart;
use abras_core::sofa::{SimpleFreeFieldHrir, read_sofa_file};
use bands::{ANALYSIS_FFT, Stats, band_subfreqs, ir_band_level};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SPEED_OF_SOUND: f64 = 343.0;
const DEFAULT_BANDS: [f64; 8] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];

struct Args {
    data_dir: PathBuf,
    mesh: Option<PathBuf>,
    measured: Option<PathBuf>,
    simulated: Option<PathBuf>,
    bands: Vec<f64>,
    subfreqs: usize,
    operator: String,
    require_operator: Option<BemOperator>,
    chief_alpha: Option<f64>,
    restart: Option<usize>,
    max_iters: Option<usize>,
    max_aca_bytes: Option<usize>,
    precond: Option<String>,
    jobs: usize,
    ear_elems: Option<(usize, usize)>,
    theta: f64,
    leaf: usize,
    max_freq: Option<f64>,
    mesh_fmax: Option<f64>,
    no_mesh_refine: bool,
    limit_dirs: Option<usize>,
    per_direction: Option<PathBuf>,
    json: bool,
    selftest: bool,
    sabotage_db: f64,
    skip_provenance: bool,
    cuda: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::new(),
            mesh: None,
            measured: None,
            simulated: None,
            bands: DEFAULT_BANDS.to_vec(),
            subfreqs: 3,
            operator: "auto".to_string(),
            require_operator: None,
            chief_alpha: None,
            restart: None,
            max_iters: None,
            max_aca_bytes: None,
            precond: None,
            jobs: 1,
            ear_elems: None,
            theta: 0.35,
            leaf: 16,
            max_freq: None,
            mesh_fmax: None,
            no_mesh_refine: false,
            limit_dirs: None,
            per_direction: None,
            json: false,
            selftest: false,
            sabotage_db: 2.0,
            skip_provenance: false,
            cuda: false,
        }
    }
}

fn usage() -> &'static str {
    "usage: validate_hrtf --data-dir DIR [options]\n\
     \x20      validate_hrtf --selftest [--sabotage-db D]\n\
     \n\
     DIR holds pp1_HRIRs_measured[_uncompressed].sofa,\n\
     pp1_HRIRs_simulated[_uncompressed].sofa and the BEM mesh\n\
     pp1_bem_h3p5mm.ply (see the README next to them; the _uncompressed copy\n\
     is preferred when present because the core reader cannot decode HDF5\n\
     deflate chunks).\n\
     --mesh FILE            override the decimated BEM mesh\n\
     --measured FILE        override the measured SOFA\n\
     --simulated FILE       override the simulated SOFA (absent: skip)\n\
     --bands LIST           comma-separated octave centres (default 125..16000)\n\
     --subfreqs N           BEM evaluations per octave band (default 3)\n\
     --operator NAME        auto|dense|fmm|aca (default auto: policy choice)\n\
     --require-operator N   fail unless every auto solve's policy choice is N\n\
     \x20                    (dense|fmm|aca); asserts the operator string\n\
     --chief-alpha F        override the CHIEF penalty weight (0 disables it);\n\
     \x20                    diagnostic control, printed with every solve\n\
     --restart N            inner GMRES restart length (default: policy, 500);\n\
     \x20                    diagnostic for restarted-GMRES stagnation\n\
     --max-iters N          GMRES iteration cap (default: policy, 500); a\n\
     \x20                    diagnostic override, the loud final-residual gate\n\
     \x20                    still fires above 1e-4\n\
     --precond NAME         diagonal|block (default diagonal); block Jacobi\n\
     \x20                    from the ACA near-field leaf blocks\n\
     --max-aca-bytes N      ACA storage cap in bytes, or with a GiB/MiB suffix\n\
     \x20                    (e.g. 20GiB); run-only override of the 16 GiB default\n\
     --jobs N               run N (subfrequency, ear) solves concurrently\n\
     \x20                    (default 1 = the serial harness unchanged); output\n\
     \x20                    order is still subfrequency-then-ear\n\
     --theta F              p=1 FMM admissibility theta (default 0.35)\n\
     --leaf N               p=1 FMM octree leaf capacity (default 16)\n\
     --max-freq HZ          skip bands above HZ\n\
     --mesh-fmax HZ         override the global max-edge validity bound\n\
     \x20                    (graded meshes are coarse away from the ear); the\n\
     \x20                    global bound and the override are both printed\n\
     --no-mesh-refine       refuse a measured head that exceeds k*h <= 3 at the\n\
     \x20                    highest solved subfrequency instead of remeshing it\n\
     \x20                    to the required edge (the default auto-refines)\n\
     --limit-dirs N         use only the first N measured directions\n\
     --ear-elem L,R         override the detected left/right reciprocal source element\n\
     --per-direction FILE   write per-direction deltas to FILE\n\
     --json                 emit a JSON summary instead of CSV rows\n\
     --skip-provenance      do not reject mismatched SOFA metadata\n\
     --cuda                 offload BEM matvec + solid angles to the GPU\n\
     \x20                    (needs a `--features cuda` build; falls back to CPU)\n\
     --selftest             rigid-sphere Mie known-answer + sabotage check\n"
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--data-dir" => a.data_dir = PathBuf::from(val("--data-dir")?),
            "--mesh" => a.mesh = Some(PathBuf::from(val("--mesh")?)),
            "--measured" => a.measured = Some(PathBuf::from(val("--measured")?)),
            "--simulated" => a.simulated = Some(PathBuf::from(val("--simulated")?)),
            "--bands" => {
                let s = val("--bands")?;
                let list: Vec<f64> = s
                    .split(',')
                    .map(|x| x.trim().parse::<f64>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| "--bands must be comma-separated numbers")?;
                if list.is_empty() {
                    return Err("--bands is empty".into());
                }
                a.bands = list;
            }
            "--subfreqs" => {
                a.subfreqs = val("--subfreqs")?
                    .parse()
                    .map_err(|_| "--subfreqs must be a positive integer")?;
                if a.subfreqs == 0 {
                    return Err("--subfreqs must be positive".into());
                }
            }
            "--operator" => {
                let v = val("--operator")?;
                if !matches!(v.as_str(), "auto" | "dense" | "fmm" | "aca") {
                    return Err(format!(
                        "--operator must be auto, dense, fmm or aca, got {v:?}"
                    ));
                }
                a.operator = v;
            }
            "--restart" => {
                a.restart = Some(
                    val("--restart")?
                        .parse()
                        .map_err(|_| "--restart must be a positive integer")?,
                );
            }
            "--precond" => {
                let v = val("--precond")?;
                if !matches!(v.as_str(), "diagonal" | "block") {
                    return Err(format!("--precond must be diagonal or block, got {v:?}"));
                }
                a.precond = Some(v);
            }
            "--max-iters" => {
                a.max_iters = Some(
                    val("--max-iters")?
                        .parse()
                        .map_err(|_| "--max-iters must be a positive integer")?,
                );
            }
            "--max-aca-bytes" => {
                // Run-only override of the ACA storage policy cap. Accepts raw
                // bytes or a `GiB`/`MiB` suffix (e.g. `20GiB`). The default stays
                // BemOperatorPolicy::default(); this flag exists so a mesh whose
                // projected storage exceeds 16 GiB can be measured explicitly
                // instead of being silently refused.
                let s = val("--max-aca-bytes")?;
                let (num, mult) = if let Some(x) = s.strip_suffix("GiB") {
                    (x, 1024.0 * 1024.0 * 1024.0)
                } else if let Some(x) = s.strip_suffix("MiB") {
                    (x, 1024.0 * 1024.0)
                } else {
                    (s.as_str(), 1.0)
                };
                let g: f64 = num
                    .trim()
                    .parse()
                    .map_err(|_| "--max-aca-bytes must be bytes or end in GiB/MiB")?;
                let bytes = g * mult;
                if !(bytes.is_finite() && bytes >= 1.0) {
                    return Err("--max-aca-bytes must be positive".into());
                }
                a.max_aca_bytes = Some(bytes as usize);
            }
            "--jobs" => {
                a.jobs = val("--jobs")?
                    .parse()
                    .map_err(|_| "--jobs must be a positive integer")?;
                if a.jobs == 0 {
                    return Err("--jobs must be positive".into());
                }
            }
            "--chief-alpha" => {
                a.chief_alpha = Some(
                    val("--chief-alpha")?
                        .parse()
                        .map_err(|_| "--chief-alpha must be a number")?,
                );
            }
            "--require-operator" => {
                let v = val("--require-operator")?;
                a.require_operator = Some(match v.as_str() {
                    "dense" => BemOperator::DenseExact,
                    "fmm" => BemOperator::FmmDipoleP1,
                    "aca" => BemOperator::AcaHMatrix,
                    other => {
                        return Err(format!(
                            "--require-operator must be dense, fmm or aca, got {other:?}"
                        ));
                    }
                });
            }
            "--theta" => {
                a.theta = val("--theta")?
                    .parse()
                    .map_err(|_| "--theta must be a number")?;
                if !(a.theta.is_finite() && a.theta > 0.0) {
                    return Err("--theta must be positive and finite".into());
                }
            }
            "--leaf" => {
                a.leaf = val("--leaf")?
                    .parse()
                    .map_err(|_| "--leaf must be an integer")?;
                if a.leaf < 8 {
                    return Err("--leaf must be >= 8 (FmmOctree clamps smaller values)".into());
                }
            }
            "--mesh-fmax" => {
                a.mesh_fmax = Some(
                    val("--mesh-fmax")?
                        .parse()
                        .map_err(|_| "--mesh-fmax must be a number")?,
                );
            }
            "--no-mesh-refine" => a.no_mesh_refine = true,
            "--max-freq" => {
                a.max_freq = Some(
                    val("--max-freq")?
                        .parse()
                        .map_err(|_| "--max-freq must be a number")?,
                )
            }
            "--limit-dirs" => {
                let n: usize = val("--limit-dirs")?
                    .parse()
                    .map_err(|_| "--limit-dirs must be an integer")?;
                if n == 0 {
                    return Err("--limit-dirs must be positive".into());
                }
                a.limit_dirs = Some(n);
            }
            "--ear-elem" => {
                let s = val("--ear-elem")?;
                let (l, r) = s
                    .split_once(',')
                    .ok_or("--ear-elem must be LEFT,RIGHT element indices")?;
                a.ear_elems = Some((
                    l.trim()
                        .parse()
                        .map_err(|_| "--ear-elem left index must be an integer")?,
                    r.trim()
                        .parse()
                        .map_err(|_| "--ear-elem right index must be an integer")?,
                ));
            }
            "--per-direction" => a.per_direction = Some(PathBuf::from(val("--per-direction")?)),
            "--json" => a.json = true,
            "--selftest" => a.selftest = true,
            "--sabotage-db" => {
                let db: f64 = val("--sabotage-db")?
                    .parse()
                    .map_err(|_| "--sabotage-db must be a number")?;
                // A NaN perturbation makes every comparison in the sabotage
                // check false, so the self-test would print PASS without
                // proving that the statistic discriminates.
                if !db.is_finite() || db <= 0.0 {
                    return Err("--sabotage-db must be a positive finite number".into());
                }
                a.sabotage_db = db;
            }
            "--skip-provenance" => a.skip_provenance = true,
            "--cuda" => a.cuda = true,
            "-h" | "--help" => {
                print!("{}", usage());
                return Ok(None);
            }
            other => return Err(format!("unknown argument {other:?}\n{}", usage())),
        }
    }
    Ok(Some(a))
}

fn check_sofa(
    sofa: &SimpleFreeFieldHrir,
    expected_m: usize,
    label: &str,
    skip: bool,
) -> Result<(), String> {
    let md = &sofa.metadata;
    println!(
        "# {label}: HUTUBS listener={} m={} r={} n={} fs={} Hz license={:?}",
        md.listener_short_name, sofa.m, sofa.r, sofa.n, sofa.sampling_rate_hz, md.license
    );
    if skip {
        return Ok(());
    }
    let mut problems = Vec::new();
    if !md.database_name.eq_ignore_ascii_case("HUTUBS") {
        problems.push(format!(
            "DatabaseName is {:?}, expected \"HUTUBS\"",
            md.database_name
        ));
    }
    if md.listener_short_name != "pp1" {
        problems.push(format!(
            "ListenerShortName is {:?}, expected \"pp1\"",
            md.listener_short_name
        ));
    }
    if !md.license.to_ascii_lowercase().contains("cc-by") {
        problems.push(format!("License is {:?}, expected CC BY 4.0", md.license));
    }
    if sofa.m != expected_m {
        problems.push(format!("M={} directions, expected {expected_m}", sofa.m));
    }
    if sofa.r != 2 || sofa.n != 256 {
        problems.push(format!("R,N = {},{}; expected 2,256", sofa.r, sofa.n));
    }
    if (sofa.sampling_rate_hz - 44_100.0).abs() > 1e-6 {
        problems.push(format!(
            "sampling rate {} Hz, expected 44100",
            sofa.sampling_rate_hz
        ));
    }
    if !sofa
        .position_metadata
        .source_type
        .eq_ignore_ascii_case("spherical")
        || !sofa.position_metadata.source_units.contains("degree")
    {
        problems.push(format!(
            "SourcePosition is {:?} ({}), expected spherical degrees",
            sofa.position_metadata.source_type, sofa.position_metadata.source_units
        ));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{label} provenance check failed: {}",
            problems.join("; ")
        ))
    }
}

fn directions(sofa: &SimpleFreeFieldHrir, limit: Option<usize>) -> Vec<[f64; 3]> {
    let n = limit.unwrap_or(sofa.m).min(sofa.m);
    sofa.source_position[..n]
        .iter()
        .map(|p| sph_to_cart(p[0], p[1], p[2]))
        .collect()
}

fn az_el(sofa: &SimpleFreeFieldHrir, limit: Option<usize>) -> Vec<(f64, f64)> {
    let n = limit.unwrap_or(sofa.m).min(sofa.m);
    sofa.source_position[..n]
        .iter()
        .map(|p| (p[0], p[1]))
        .collect()
}

/// Receiver convention sanity check: with a source at +90° azimuth (left) the
/// measured left receiver must be louder than the right at 2 kHz, otherwise the
/// SOFA channel order is not the assumed left-then-right.
fn check_receiver_convention(sofa: &SimpleFreeFieldHrir) -> Result<(), String> {
    let plan = FftPlan::new(ANALYSIS_FFT);
    // `--skip-provenance` admits SOFA files whose dimensions were never
    // validated, so a missing source position or a single-receiver set is a
    // clean error here, not an unwrap panic.
    let Some((idx, dist)) = sofa
        .source_position
        .iter()
        .enumerate()
        .map(|(i, p)| (i, (p[0] - 90.0).abs() + p[1].abs()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
    else {
        return Err("receiver-convention check needs at least one source position".into());
    };
    let left = ir_band_level(
        sofa.response(idx, 0)
            .ok_or("receiver-convention check: no left receiver response")?,
        sofa.sampling_rate_hz,
        2000.0,
        &plan,
    );
    let right = ir_band_level(
        sofa.response(idx, 1)
            .ok_or("receiver-convention check: no right receiver response")?,
        sofa.sampling_rate_hz,
        2000.0,
        &plan,
    );
    match (left.level_db, right.level_db) {
        (Some(l), Some(r)) if l > r => {
            println!(
                "# receiver convention: az={:.0} el={:.0} (dir {idx}, d={dist:.2}) \
                 2 kHz L-R = {:+.2} dB",
                sofa.source_position[idx][0],
                sofa.source_position[idx][1],
                l - r
            );
            Ok(())
        }
        (Some(l), Some(r)) => Err(format!(
            "left receiver is {:.2} dB below right for a +90° source; SOFA channel order is not L,R",
            l - r
        )),
        _ => Err("could not evaluate the 2 kHz receiver-convention check".into()),
    }
}

struct BandRow {
    comparison: &'static str,
    ear: usize,
    band_hz: f64,
    bem_db: Vec<f64>,
    ref_db: Vec<f64>,
    /// FFT bins inside the octave band on the measured/ simulated path.
    support_bins: usize,
    /// BEM evaluations averaged inside the band.
    subfreqs: usize,
}

/// `--cuda` on a binary built without the `cuda` feature would otherwise read
/// as "GPU work happened" while every stage silently ran on the CPU. Returns
/// the loud warning text for exactly that case.
fn cuda_feature_warning(cuda_requested: bool) -> Option<&'static str> {
    if cuda_requested && !cfg!(feature = "cuda") {
        Some(
            "WARNING: --cuda was given but this binary was built WITHOUT the cuda feature; \
             all BEM stages run on the CPU. Rebuild with `--features cuda` to use the GPU.",
        )
    } else {
        None
    }
}

/// Reject a run that produced nothing to compare. Without this, a sweep whose
/// every band was skipped (or a direction set that decoded to zero rows) prints
/// `worst per-band rms = 0.000 dB (target <= 1.5 dB)` and exits 0 — a pass on
/// an empty table.
fn check_evidence(rows: &[BandRow]) -> Result<(), String> {
    if allow_empty_sabotage() {
        return Ok(());
    }
    if rows.is_empty() {
        return Err("no band produced a comparison row; nothing was validated".into());
    }
    for row in rows {
        if row.bem_db.is_empty() || row.ref_db.is_empty() {
            return Err(format!(
                "{} ear {} at {:.0} Hz: no compared directions ({} BEM vs {} reference values)",
                row.comparison,
                if row.ear == 0 { "left" } else { "right" },
                row.band_hz,
                row.bem_db.len(),
                row.ref_db.len()
            ));
        }
        if row.bem_db.len() != row.ref_db.len() {
            return Err(format!(
                "{} ear {} at {:.0} Hz: {} BEM values vs {} reference values",
                row.comparison,
                if row.ear == 0 { "left" } else { "right" },
                row.band_hz,
                row.bem_db.len(),
                row.ref_db.len()
            ));
        }
    }
    Ok(())
}

/// Test-only switch that disables the no-evidence guard so its test can be
/// shown to discriminate. Only the explicit values `1`/`true` enable it.
#[cfg(test)]
fn allow_empty_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_VERIFY_ALLOW_EMPTY").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn allow_empty_sabotage() -> bool {
    false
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
    if let Some(warning) = cuda_feature_warning(args.cuda) {
        eprintln!("# {warning}");
    }
    if args.selftest {
        match selftest::run(args.sabotage_db, args.cuda) {
            Ok(()) => return,
            Err(e) => {
                eprintln!("SELFTEST FAIL: {e}");
                std::process::exit(1);
            }
        }
    }
    if args.data_dir.as_os_str().is_empty() {
        eprintln!("--data-dir is required (or use --selftest)\n{}", usage());
        std::process::exit(2);
    }
    if let Err(e) = run(&args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Prefer the `h5repack -f NONE` copy when it exists: the distributed HUTUBS
/// SOFA files store `Data.IR` with the HDF5 deflate filter, which the core
/// reader does not decode. The repack is lossless and documented in the README
/// next to the data.
fn default_sofa(dir: &Path, stem: &str) -> PathBuf {
    let decompressed = dir.join(format!("{stem}_uncompressed.sofa"));
    if decompressed.is_file() {
        decompressed
    } else {
        dir.join(format!("{stem}.sofa"))
    }
}

/// One completed `(subfrequency, ear)` solve. Parallel workers return this so
/// the band loop can print the `# solve`/`# operator` lines and accumulate the
/// band power strictly in serial subfrequency-then-ear order.
struct SolveItem {
    h: Vec<Complex>,
    auto: Option<(BemOperatorChoice, GmresReport)>,
}

/// The `# solve` and `# operator` lines, moved verbatim out of the serial loop
/// so both the `--jobs 1` and the parallel path print identical text.
fn print_auto_lines(
    f: f64,
    ear: usize,
    choice: &BemOperatorChoice,
    gmres: &GmresReport,
    chief_alpha: Option<f64>,
) {
    println!(
        "# solve f={f:.1} Hz ear={}: operator={} ka_leaf={:.3} \
         predicted_error={:.3} dB target={:.2} dB meets_target={} \
         iters={}/{} true_res_final={:.3e} unpre_res={:.3e} est_last={:.3e} \
         restarts={} chief_alpha_override={:?}",
        ["left", "right"][ear],
        choice.operator.label(),
        choice.ka_leaf,
        choice.predicted_operator_error_db,
        choice.target_operator_error_db,
        choice.meets_target,
        gmres.iterations,
        gmres.max_iters,
        gmres.final_true_residual.unwrap_or(f64::NAN),
        gmres.final_unpreconditioned_residual.unwrap_or(f64::NAN),
        gmres.estimates.last().copied().unwrap_or(f64::NAN),
        gmres.restart_residuals.len(),
        chief_alpha,
    );
    println!(
        "# operator f={f:.1} Hz ear={}: {}",
        ["left", "right"][ear],
        choice.justification
    );
}

fn check_required_operator(
    f: f64,
    ear: usize,
    choice: &BemOperatorChoice,
    required: Option<BemOperator>,
) -> Result<(), String> {
    if let Some(required) = required
        && choice.operator != required
    {
        return Err(format!(
            "f={f} Hz ear {}: policy selected {} ({}), but \
             --require-operator {} was given",
            ["left", "right"][ear],
            choice.operator.label(),
            choice.justification,
            required.label()
        ));
    }
    Ok(())
}

/// Highest BEM subfrequency the band loop will actually solve, or `None` when
/// every requested band is skipped by `--max-freq`, the mesh's `f_max` bound or
/// Nyquist. This is the frequency the measured-head `k*h` gate must admit.
fn highest_solved_frequency(
    bands: &[f64],
    subfreqs: usize,
    max_freq: Option<f64>,
    mesh_fmax: f64,
    fs: f64,
) -> Option<f64> {
    bands
        .iter()
        .filter(|&&fc| max_freq.is_none_or(|limit| fc <= limit))
        .flat_map(|&fc| band_subfreqs(fc, subfreqs))
        .filter(|&f| f <= mesh_fmax && f < 0.5 * fs)
        .fold(None, |acc: Option<f64>, f| {
            Some(acc.map_or(f, |m| m.max(f)))
        })
}

/// Wrap a typed mesh refusal with the file and face count, so the log names the
/// mesh that must be remeshed or replaced.
fn mesh_refusal_error(mesh_path: &Path, faces: usize, refusal: &BemMeshRefusal) -> String {
    format!(
        "mesh {} ({faces} triangles): {refusal}",
        mesh_path.display()
    )
}

/// Remesh a measured head to the edge that satisfies `k*h <= 3` at `f_hz`,
/// then re-check the gate on the achieved surface. A remesh that misses the
/// bound returns an error carrying the achieved edge (never a silent pass).
fn refine_head_mesh_with_params(
    mesh: &TriangleMesh,
    f_hz: f64,
    c_m_s: f64,
    mut params: AdaptiveRemeshParams,
) -> Result<TriangleMesh, String> {
    let required = max_edge_for_kh(f_hz, c_m_s, MEASURED_HEAD_MAX_KH);
    if !required.is_finite() || required <= 0.0 {
        return Err(format!(
            "cannot derive a finite k*h edge bound at {f_hz} Hz"
        ));
    }
    if params.min_edge_m > required {
        return Err(format!(
            "remesh min_edge {:.6} m exceeds the {:.6} m k*h bound; the sizing band \
             would be empty",
            params.min_edge_m, required
        ));
    }
    params.max_edge_m = required;
    let (refined, report) = try_adaptive_acoustic_remesh_with_budget(mesh, required, params)
        .map_err(|e| {
            format!(
                "auto-refinement to {:.3} mm did not reach the bound: {e}",
                required * 1e3
            )
        })?;
    if !report.target_met {
        return Err(format!(
            "auto-refinement to {:.3} mm reported target_met=false after {} faces",
            required * 1e3,
            report.achieved_faces
        ));
    }
    let stats = refined.stats(c_m_s);
    check_measured_head_mesh(&refined, f_hz, c_m_s, MEASURED_HEAD_MAX_KH).map_err(|r| {
        format!(
            "auto-refinement to {:.3} mm left a mesh that still fails the gate \
             (achieved max edge {:.3} mm): {r}",
            required * 1e3,
            stats.max_edge_m * 1e3
        )
    })?;
    Ok(refined)
}

fn refine_head_mesh(mesh: &TriangleMesh, f_hz: f64, c_m_s: f64) -> Result<TriangleMesh, String> {
    refine_head_mesh_with_params(mesh, f_hz, c_m_s, AdaptiveRemeshParams::default())
}

fn run(a: &Args) -> Result<(), String> {
    let mesh_path = a
        .mesh
        .clone()
        .unwrap_or_else(|| a.data_dir.join("pp1_bem_h3p5mm.ply"));
    let meas_path = a
        .measured
        .clone()
        .unwrap_or_else(|| default_sofa(&a.data_dir, "pp1_HRIRs_measured"));
    let sim_path = a
        .simulated
        .clone()
        .unwrap_or_else(|| default_sofa(&a.data_dir, "pp1_HRIRs_simulated"));

    let mut mesh = mesh::read_ply(&mesh_path)?;
    let report = mesh::report(&mut mesh, SPEED_OF_SOUND);
    let mut st = report.stats;
    let original_max_edge_m = st.max_edge_m;
    println!(
        "# mesh {}: vertices={} faces={} watertight={} boundary_edges={} \
         mean_edge={:.4} mm max_edge={:.4} mm f_max={:.0} Hz oriented={}",
        mesh_path.display(),
        st.vertices,
        st.faces,
        st.is_watertight,
        st.boundary_edges,
        st.mean_edge_m * 1e3,
        st.max_edge_m * 1e3,
        st.max_valid_freq_hz,
        report.oriented
    );
    mesh::require_watertight(&st)?;

    // The global lambda/6 validity bound (or the explicit diagnostic override).
    // This is read here, before the solver, because the measured-head k*h gate
    // needs the highest frequency the band loop will actually solve.
    let mut mesh_fmax = match a.mesh_fmax {
        Some(hz) => {
            println!(
                "# mesh f_max override: global max-edge bound {:.0} Hz (max_edge {:.3} mm) -> \
                 {:.0} Hz; a graded mesh is intentionally coarse away from the ear, so the \
                 global lambda/6 max-edge bound does not describe its acoustic resolution",
                st.max_valid_freq_hz,
                st.max_edge_m * 1e3,
                hz
            );
            hz
        }
        None => st.max_valid_freq_hz,
    };

    let measured = read_sofa_file(&meas_path).map_err(|e| e.to_string())?;
    check_sofa(&measured, 440, "measured", a.skip_provenance)?;
    check_receiver_convention(&measured)?;
    let simulated = if sim_path.is_file() {
        let s = read_sofa_file(&sim_path).map_err(|e| e.to_string())?;
        check_sofa(&s, 1730, "simulated", a.skip_provenance)?;
        Some(s)
    } else {
        println!(
            "# simulated SOFA absent at {}; skipping cross-check",
            sim_path.display()
        );
        None
    };

    let dirs_meas = directions(&measured, a.limit_dirs);
    let az_el_meas = az_el(&measured, a.limit_dirs);
    let dirs_sim = simulated
        .as_ref()
        .map(|s| directions(s, a.limit_dirs))
        .unwrap_or_default();
    let az_el_sim = simulated
        .as_ref()
        .map(|s| az_el(s, a.limit_dirs))
        .unwrap_or_default();
    let n_meas = dirs_meas.len();
    let mut all_dirs = dirs_meas;
    all_dirs.extend_from_slice(&dirs_sim);
    let n_sim = dirs_sim.len();
    if n_meas == 0 {
        return Err(format!(
            "{}: measured SOFA lists no source directions; nothing to compare",
            meas_path.display()
        ));
    }
    if simulated.is_some() && n_sim == 0 {
        return Err(format!(
            "{}: simulated SOFA lists no source directions",
            sim_path.display()
        ));
    }

    // Measured-head mesh-resolution gate: `k*h <= 3` at the highest
    // subfrequency the band loop will actually solve. A mesh over the bound is
    // remeshed to the required edge (loudly) unless `--no-mesh-refine` asks for
    // the typed refusal. The analytical-sphere self-test never enters `run`.
    let fs = measured.sampling_rate_hz;
    let mut mesh_refined = false;
    if let Some(f_hi) = highest_solved_frequency(&a.bands, a.subfreqs, a.max_freq, mesh_fmax, fs) {
        match check_measured_head_mesh(&mesh, f_hi, SPEED_OF_SOUND, MEASURED_HEAD_MAX_KH) {
            Ok(()) => {}
            Err(refusal) => {
                println!("# measured-head k*h gate: {refusal}");
                if a.no_mesh_refine {
                    return Err(format!(
                        "{}; rerun without --no-mesh-refine to auto-refine the mesh",
                        mesh_refusal_error(&mesh_path, mesh.faces.len(), &refusal)
                    ));
                }
                let before_faces = mesh.faces.len();
                let before_edge = st.max_edge_m;
                let before_kh = 2.0 * std::f64::consts::PI * f_hi / SPEED_OF_SOUND * before_edge;
                let refined = refine_head_mesh(&mesh, f_hi, SPEED_OF_SOUND).map_err(|e| {
                    format!(
                        "{}; {e}",
                        mesh_refusal_error(&mesh_path, mesh.faces.len(), &refusal)
                    )
                })?;
                mesh = refined;
                st = mesh.stats(SPEED_OF_SOUND);
                mesh_refined = true;
                if a.mesh_fmax.is_none() {
                    // The refined mesh supports a higher lambda/6 bound; do not
                    // keep skipping bands the coarse mesh made unsolvable.
                    mesh_fmax = st.max_valid_freq_hz;
                }
                let after_kh = 2.0 * std::f64::consts::PI * f_hi / SPEED_OF_SOUND * st.max_edge_m;
                println!(
                    "# mesh auto-refined for k*h <= {:.1}: faces {} -> {}, max edge {:.3} -> \
                     {:.3} mm, k*h {:.2} -> {:.2} at {:.0} Hz",
                    MEASURED_HEAD_MAX_KH,
                    before_faces,
                    st.faces,
                    before_edge * 1e3,
                    st.max_edge_m * 1e3,
                    before_kh,
                    after_kh,
                    f_hi
                );
            }
        }
    }

    println!(
        "# building FMM-BEM solver on {} elements ...",
        mesh.faces.len()
    );
    let t0 = Instant::now();
    let mut solver = FmmBemSolver::new_with_cuda(&mesh, a.cuda).map_err(|e| e.to_string())?;
    println!("# solver ready in {:.1} s", t0.elapsed().as_secs_f64());
    solver.octree = FmmOctree::build(&solver.elements, a.leaf, a.theta);
    println!(
        "# operator: requested={} octree_leaf_cap={} octree_theta={}",
        a.operator, a.leaf, a.theta
    );
    if a.operator == "dense" && a.cuda {
        let n = solver.elements.len();
        let gib = 16.0 * (n as f64) * (n as f64) / (1u64 << 30) as f64;
        if gib > 8.0 {
            return Err(format!(
                "--operator dense with --cuda assembles the full n x n complex matrix on the \
                 host: n={n}, 16*n^2 = {gib:.1} GiB; refusing before the allocation. Use \
                 --operator fmm --leaf N for the reachable near-dense operator, or the CPU \
                 dense path without --cuda (serial O(n^2) matvec)."
            ));
        }
    }
    if a.operator == "dense" && !a.cuda {
        println!(
            "# warning: CPU dense operator is serial O(n^2) per matvec; n={}",
            solver.elements.len()
        );
    }
    // The frame sanity check and every solve use the *effective* ear elements:
    // `--ear-elem` exists to replace a bad detection, so gating on the detected
    // values would make the documented override useless on exactly the meshes
    // it is meant for.
    let (ear_left, ear_right) = match a.ear_elems {
        Some((l, r)) => {
            if l >= solver.elements.len() || r >= solver.elements.len() {
                return Err(format!(
                    "--ear-elem {l},{r} is out of range for {} elements",
                    solver.elements.len()
                ));
            }
            println!(
                "# ear element override: left={l} right={r} (diagnostic; the default is the \
                 detected concha element)"
            );
            (l, r)
        }
        None => (solver.left_ear_elem, solver.right_ear_elem),
    };
    for (ear, name) in [(ear_left, "left"), (ear_right, "right")] {
        let e = &solver.elements[ear];
        println!(
            "# {name} ear element {ear}: centroid=[{:.4},{:.4},{:.4}] normal=[{:.3},{:.3},{:.3}] area={:.3e} m²",
            e.centroid[0],
            e.centroid[1],
            e.centroid[2],
            e.normal[0],
            e.normal[1],
            e.normal[2],
            e.area
        );
    }
    let ep = &solver.elements[ear_left].centroid;
    let er = &solver.elements[ear_right].centroid;
    if ep[1] <= 0.05 || er[1] >= -0.05 || ep[2].abs() > 0.04 || er[2].abs() > 0.04 {
        return Err(format!(
            "ear elements are not at the expected lateral ear positions \
             (left y={:.4}, right y={:.4}); check the mesh frame",
            ep[1], er[1]
        ));
    }

    let plan = FftPlan::new(ANALYSIS_FFT);

    let mut policy = BemOperatorPolicy {
        max_gmres_iters: DEFAULT_BEM_MAX_GMRES_ITERS,
        ..BemOperatorPolicy::default()
    };
    if let Some(m) = a.max_iters {
        policy.max_gmres_iters = m.max(8);
    }
    if let Some(r) = a.restart {
        policy.gmres_restart = r.max(8);
    }
    if let Some(b) = a.max_aca_bytes {
        policy.max_aca_bytes = b;
    }
    if a.precond.as_deref() == Some("block") {
        policy.preconditioner = BemPreconditioner::BlockJacobi;
    }
    println!(
        "# policy: max_gmres_iters={} gmres_restart={} precond={:?} max_aca_bytes={}",
        policy.max_gmres_iters, policy.gmres_restart, policy.preconditioner, policy.max_aca_bytes
    );

    let mut rows: Vec<BandRow> = Vec::new();
    let mut skipped: Vec<f64> = Vec::new();
    for &fc in &a.bands {
        if !bands::OCTAVE_CENTERS_HZ.contains(&fc) {
            println!("# note: {fc} Hz is not an ISO 266 octave centre; reporting it anyway");
        }
        if let Some(limit) = a.max_freq
            && fc > limit
        {
            skipped.push(fc);
            continue;
        }
        let sub: Vec<f64> = band_subfreqs(fc, a.subfreqs)
            .into_iter()
            .filter(|f| *f <= mesh_fmax && *f < 0.5 * fs)
            .collect();
        if sub.is_empty() {
            skipped.push(fc);
            continue;
        }
        // Collocation validity: k*h (radians per global max edge) governs the
        // discrete error. Measured on HUTUBS pp1: a 13.3 mm mesh (k*h 3.9 at
        // 16 kHz) overshot the HUTUBS simulated HRTF by +9..11 dB, while the
        // 8.0 mm graded mesh (k*h 2.3 at 16 kHz) is within +1.0/+2.5 dB.
        // Above k*h ~3 the answer is numerically converged but physically
        // wrong. The upfront gate has already admitted or refined the mesh;
        // this per-band check is the invariant that a `--mesh-fmax` override
        // can never let an under-resolved band solve again.
        let f_band_hi = sub.iter().copied().fold(0.0_f64, f64::max);
        if let Err(refusal) =
            check_measured_head_mesh(&mesh, f_band_hi, SPEED_OF_SOUND, MEASURED_HEAD_MAX_KH)
        {
            return Err(format!(
                "{}: band {fc:.0} Hz",
                mesh_refusal_error(&mesh_path, mesh.faces.len(), &refusal)
            ));
        }
        let t = Instant::now();
        let mut power = [vec![0.0_f64; all_dirs.len()], vec![0.0_f64; all_dirs.len()]];
        // The 2 * sub.len() solves of a band are independent; `--jobs N` runs
        // them on N workers but re-prints and accumulates in the exact serial
        // (subfrequency, ear) order, so `--jobs 1` and `--jobs N` produce
        // byte-identical `# solve`/operator/band rows.
        let items: Vec<(f64, usize)> = sub
            .iter()
            .flat_map(|&f| [(f, 0usize), (f, 1usize)])
            .collect();
        let solve_one = |f: f64, ear: usize| -> Result<SolveItem, String> {
            let elem = match a.ear_elems {
                Some((l, _)) if ear == 0 => l,
                Some((_, r)) if ear == 1 => r,
                _ if ear == 0 => solver.left_ear_elem,
                _ => solver.right_ear_elem,
            };
            match a.operator.as_str() {
                "auto" => {
                    let mut gmres = GmresReport::default();
                    let (h, choice) = solver.solve_reciprocal_hrtfs_with_policy_limits(
                        f,
                        SPEED_OF_SOUND,
                        &all_dirs,
                        elem,
                        true,
                        &policy,
                        1e-12,
                        policy.max_gmres_iters,
                        a.chief_alpha,
                        a.cuda,
                        Some(&mut gmres),
                    );
                    Ok(SolveItem {
                        h,
                        auto: Some((choice, gmres)),
                    })
                }
                name => {
                    let operator = match name {
                        "dense" => BemOperator::DenseExact,
                        "fmm" => BemOperator::FmmDipoleP1,
                        "aca" => BemOperator::AcaHMatrix,
                        other => unreachable!("--operator {other} was validated by parse_args"),
                    };
                    let mut gmres = GmresReport::default();
                    let (h, choice) = solver.solve_reciprocal_hrtfs_with_operator_limits(
                        f,
                        SPEED_OF_SOUND,
                        &all_dirs,
                        elem,
                        operator,
                        true,
                        &policy,
                        1e-12,
                        policy.max_gmres_iters,
                        a.chief_alpha,
                        a.cuda,
                        Some(&mut gmres),
                    );
                    Ok(SolveItem {
                        h,
                        auto: Some((choice, gmres)),
                    })
                }
            }
        };
        let results: Vec<SolveItem> = if a.jobs <= 1 || items.len() == 1 {
            let mut out = Vec::with_capacity(items.len());
            for &(f, ear) in &items {
                let item = solve_one(f, ear)?;
                if let Some((choice, gmres)) = &item.auto {
                    check_required_operator(f, ear, choice, a.require_operator)?;
                    print_auto_lines(f, ear, choice, gmres, a.chief_alpha);
                }
                out.push(item);
            }
            out
        } else {
            let workers = a.jobs.min(items.len());
            let next = std::sync::atomic::AtomicUsize::new(0);
            let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<SolveItem, String>)>();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let tx = tx.clone();
                    let solve_one = &solve_one;
                    let next = &next;
                    let items = &items;
                    scope.spawn(move || {
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= items.len() {
                                break;
                            }
                            let (f, ear) = items[i];
                            let r = solve_one(f, ear);
                            let stop = r.is_err();
                            if tx.send((i, r)).is_err() || stop {
                                break;
                            }
                        }
                    });
                }
                drop(tx);
            });
            let mut slots: Vec<Option<Result<SolveItem, String>>> =
                (0..items.len()).map(|_| None).collect();
            for (i, r) in rx {
                slots[i] = Some(r);
            }
            let mut out = Vec::with_capacity(items.len());
            for (i, slot) in slots.into_iter().enumerate() {
                let r =
                    slot.ok_or_else(|| format!("worker for item {i} exited without a result"))?;
                let item = r?;
                let (f, ear) = items[i];
                if let Some((choice, gmres)) = &item.auto {
                    check_required_operator(f, ear, choice, a.require_operator)?;
                    print_auto_lines(f, ear, choice, gmres, a.chief_alpha);
                }
                out.push(item);
            }
            out
        };
        // Per-subfrequency BEM level (mean |H|^2 over all directions, dB). Off by
        // default so run output is unchanged; ABRAS_PER_SUBFREQ_LEVEL=1 prints one
        // line per solve, in serial (subfrequency, ear) order.
        if std::env::var_os("ABRAS_PER_SUBFREQ_LEVEL").is_some() {
            for (i, item) in results.iter().enumerate() {
                let (f, ear) = items[i];
                let mean_p =
                    item.h.iter().map(|v| v.norm_sq()).sum::<f64>() / item.h.len().max(1) as f64;
                println!(
                    "# level f={f:.1} ear={ear} mean_db={:.4}",
                    10.0 * mean_p.max(1e-300).log10()
                );
            }
        }
        for (i, item) in results.iter().enumerate() {
            let (f, ear) = items[i];
            // `zip` would silently drop directions on a length mismatch and the
            // band statistics would look green on a short solve.
            if item.h.len() != all_dirs.len() {
                return Err(format!(
                    "solve at {f:.1} Hz ear {} returned {} values for {} directions",
                    ["left", "right"][ear],
                    item.h.len(),
                    all_dirs.len()
                ));
            }
            for (slot, v) in power[ear].iter_mut().zip(item.h.iter()) {
                *slot += v.norm_sq();
            }
        }
        for p in &mut power {
            for v in p.iter_mut() {
                *v /= sub.len() as f64;
            }
        }
        for (ear, ear_power) in power.iter().enumerate() {
            let mut bem_db = Vec::with_capacity(all_dirs.len());
            for &p in ear_power {
                bem_db.push(10.0 * p.max(1e-300).log10());
            }
            // measured comparison
            let mut ref_db = Vec::with_capacity(n_meas);
            let mut support_bins = 0usize;
            for m in 0..n_meas {
                let ir = measured
                    .response(m, ear)
                    .ok_or("measured response missing")?;
                let lv = ir_band_level(ir, fs, fc, &plan);
                support_bins = lv.support;
                ref_db.push(
                    lv.level_db
                        .ok_or_else(|| format!("{fc} Hz band has no FFT bins"))?,
                );
            }
            rows.push(BandRow {
                comparison: "measured",
                ear,
                band_hz: fc,
                bem_db: bem_db[..n_meas].to_vec(),
                ref_db,
                support_bins,
                subfreqs: sub.len(),
            });
            // simulated comparison on the HUTUBS simulation's own grid
            if let Some(sim) = &simulated {
                let mut sref = Vec::with_capacity(n_sim);
                let mut sbin = 0usize;
                for m in 0..n_sim {
                    let ir = sim.response(m, ear).ok_or("simulated response missing")?;
                    let lv = ir_band_level(ir, sim.sampling_rate_hz, fc, &plan);
                    sbin = lv.support;
                    sref.push(
                        lv.level_db
                            .ok_or_else(|| format!("sim {fc} Hz band has no bins"))?,
                    );
                }
                rows.push(BandRow {
                    comparison: "simulated",
                    ear,
                    band_hz: fc,
                    bem_db: bem_db[n_meas..].to_vec(),
                    ref_db: sref,
                    support_bins: sbin,
                    subfreqs: sub.len(),
                });
            }
        }
        eprintln!(
            "# band {:>7.0} Hz: {} subfreqs [{:.0}..{:.0}] solved in {:.1} s",
            fc,
            sub.len(),
            sub[0],
            sub[sub.len() - 1],
            t.elapsed().as_secs_f64()
        );
    }
    check_evidence(&rows)
        .map_err(|e| format!("{e} (skipped bands above mesh/fs limit: {skipped:?})"))?;
    if !skipped.is_empty() {
        println!("# skipped bands above mesh/fs limit: {skipped:?}");
    }

    // Per-(comparison,ear) constant offset, then residual statistics.
    let offsets: Vec<(usize, usize, f64)> = {
        let mut out = Vec::new();
        for comp in 0..2 {
            for ear in 0..2 {
                let mut sum = 0.0;
                let mut n = 0usize;
                for row in rows
                    .iter()
                    .filter(|r| r.ear == ear && comp_label(r.comparison) == comp)
                {
                    for (b, r) in row.bem_db.iter().zip(row.ref_db.iter()) {
                        sum += b - r;
                        n += 1;
                    }
                }
                out.push((comp, ear, if n > 0 { sum / n as f64 } else { 0.0 }));
            }
        }
        out
    };
    let offset_of = |comp: usize, ear: usize| {
        offsets
            .iter()
            .find(|&&(c, e, _)| c == comp && e == ear)
            .map(|&(_, _, o)| o)
            .unwrap_or(0.0)
    };

    let mut csv = String::from(
        "comparison,ear,band_hz,n,offset_db,mean_db,rms_db,shape_rms_db,median_abs_db,p95_abs_db,max_abs_db,support_bins,bem_subfreqs\n",
    );
    let mut json_rows = Vec::new();
    let mut per_dir = String::from(
        "comparison,ear,dir,az_deg,el_deg,band_hz,bem_db,reference_db,delta_db,delta_offset_removed_db\n",
    );
    for row in &rows {
        let comp = comp_label(row.comparison);
        let off = offset_of(comp, row.ear);
        let deltas: Vec<f64> = row
            .bem_db
            .iter()
            .zip(row.ref_db.iter())
            .map(|(b, r)| (b - r) - off)
            .collect();
        let stats = Stats::from_deltas(&deltas);
        // RMS after removing this band's own mean: the directional-shape error,
        // separate from the band-level bias that `mean_db` reports.
        let shape_rms_db = (stats.rms_db * stats.rms_db - stats.mean_db * stats.mean_db)
            .max(0.0)
            .sqrt();
        let ear_name = if row.ear == 0 { "left" } else { "right" };
        csv.push_str(&format!(
            "{},{},{:.0},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{}\n",
            row.comparison,
            ear_name,
            row.band_hz,
            stats.n,
            off,
            stats.mean_db,
            stats.rms_db,
            shape_rms_db,
            stats.median_abs_db,
            stats.p95_abs_db,
            stats.max_abs_db,
            row.support_bins,
            row.subfreqs
        ));
        json_rows.push(serde_json::json!({
            "comparison": row.comparison,
            "ear": ear_name,
            "band_hz": row.band_hz,
            "n": stats.n,
            "offset_db": off,
            "mean_db": stats.mean_db,
            "rms_db": stats.rms_db,
            "shape_rms_db": shape_rms_db,
            "median_abs_db": stats.median_abs_db,
            "p95_abs_db": stats.p95_abs_db,
            "max_abs_db": stats.max_abs_db,
            "support_bins": row.support_bins,
            "bem_subfreqs": row.subfreqs,
        }));
        if a.per_direction.is_some() {
            let (azs, els) = if row.comparison == "measured" {
                (&az_el_meas, &az_el_meas)
            } else {
                (&az_el_sim, &az_el_sim)
            };
            for i in 0..deltas.len() {
                per_dir.push_str(&format!(
                    "{},{},{},{:.2},{:.2},{:.0},{:.4},{:.4},{:.4},{:.4}\n",
                    row.comparison,
                    ear_name,
                    i,
                    azs[i].0,
                    els[i].1,
                    row.band_hz,
                    row.bem_db[i],
                    row.ref_db[i],
                    row.bem_db[i] - row.ref_db[i],
                    deltas[i]
                ));
            }
        }
    }

    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mesh": mesh_path.display().to_string(),
                "mesh_faces": st.faces,
                "mesh_max_edge_m": st.max_edge_m,
                "mesh_max_edge_before_refine_m": original_max_edge_m,
                "mesh_refined": mesh_refined,
                "mesh_fmax_hz": st.max_valid_freq_hz,
                "measured": meas_path.display().to_string(),
                "measured_directions": n_meas,
                "simulated_directions": n_sim,
                "speed_of_sound_m_s": SPEED_OF_SOUND,
                "rows": json_rows,
            }))
            .unwrap()
        );
    } else {
        print!("{csv}");
        let mut worst = 0.0_f64;
        for r in &json_rows {
            if r["comparison"] == "measured" {
                worst = worst.max(r["rms_db"].as_f64().unwrap_or(0.0));
            }
        }
        eprintln!("# measured-vs-BEM worst per-band rms = {worst:.3} dB (target <= 1.5 dB)");
    }
    if let Some(path) = &a.per_direction {
        std::fs::write(path, per_dir)
            .map_err(|e| format!("{}: cannot write per-direction CSV: {e}", path.display()))?;
        eprintln!(
            "# per-direction rows written to {}",
            Path::new(path).display()
        );
    }
    abras_core::cuda_report::print_summary(a.cuda);
    Ok(())
}

fn comp_label(c: &str) -> usize {
    if c == "measured" { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::{
        BandRow, check_evidence, cuda_feature_warning, highest_solved_frequency,
        mesh_refusal_error, refine_head_mesh, refine_head_mesh_with_params,
    };
    use abras_core::bem::{
        AdaptiveRemeshParams, MEASURED_HEAD_MAX_KH, TriangleMesh, check_measured_head_mesh,
    };
    use std::path::Path;

    fn row(bem_db: Vec<f64>, ref_db: Vec<f64>) -> BandRow {
        BandRow {
            comparison: "measured",
            ear: 0,
            band_hz: 1_000.0,
            bem_db,
            ref_db,
            support_bins: 1,
            subfreqs: 1,
        }
    }

    /// A sweep with no comparison rows must be an error: the text summary would
    /// otherwise print `worst per-band rms = 0.000 dB (target <= 1.5 dB)` and
    /// exit 0, i.e. a pass on an empty table.
    /// Sabotage: `ABRAS_SABOTAGE_VERIFY_ALLOW_EMPTY=1` disables the guard, the
    /// empty-table `is_err` assertion fails, and the run goes green again.
    #[test]
    fn a_run_with_no_evidence_is_an_error_not_a_zero_db_pass() {
        assert!(
            check_evidence(&[]).is_err(),
            "an empty comparison table must not summarize as 0.000 dB"
        );
        assert!(
            check_evidence(&[row(Vec::new(), Vec::new())]).is_err(),
            "a row with zero compared directions is not evidence"
        );
        assert!(
            check_evidence(&[row(vec![1.0], vec![1.0, 2.0])]).is_err(),
            "a BEM/reference length mismatch must be rejected"
        );
        assert!(
            check_evidence(&[row(vec![1.0], vec![1.0])]).is_ok(),
            "a complete row is evidence"
        );
    }

    /// The k*h gate must use the highest subfrequency the band loop actually
    /// solves, not the octave centre: the 16 kHz band's 3 subfrequencies reach
    /// 20.16 kHz, so a mesh that passes at 16.0 kHz can still be invalid there.
    #[test]
    fn mesh_gate_uses_the_highest_solved_subfrequency() {
        let f = highest_solved_frequency(&[1_000.0, 16_000.0], 3, None, 22_050.0, 44_100.0)
            .expect("the 16 kHz band is solvable");
        assert!(
            (f - 16_000.0 * 2.0_f64.powf(1.0 / 3.0)).abs() < 1e-6,
            "highest subfrequency {f}"
        );
        assert!(f > 16_000.0 && f < 22_050.0);
        // --max-freq 1000 removes the 16 kHz band.
        let f =
            highest_solved_frequency(&[1_000.0, 16_000.0], 3, Some(1_000.0), 22_050.0, 44_100.0)
                .expect("the 1 kHz band is solvable");
        assert!((f - 1_000.0 * 2.0_f64.powf(1.0 / 3.0)).abs() < 1e-6);
        // The mesh's own f_max and Nyquist both filter the subfrequencies.
        assert_eq!(
            highest_solved_frequency(&[1_000.0, 16_000.0], 3, None, 1_500.0, 44_100.0),
            Some(1_000.0 * 2.0_f64.powf(1.0 / 3.0))
        );
        assert_eq!(
            highest_solved_frequency(&[16_000.0], 3, None, 22_050.0, 40_000.0),
            Some(16_000.0)
        );
        // Nyquist 12.5 kHz filters the band's 12.70 kHz bottom subfrequency too.
        assert_eq!(
            highest_solved_frequency(&[16_000.0], 3, None, 22_050.0, 25_000.0),
            None
        );
    }

    /// A typed refusal must reach the log with the mesh path, the face count
    /// and the measured numbers (k*h, required edge, HUTUBS overshoot range).
    #[test]
    fn mesh_refusal_names_the_file_and_the_measured_kh() {
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let refusal = check_measured_head_mesh(&head, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH)
            .expect_err("coarse head must be refused");
        let text = mesh_refusal_error(
            Path::new("/data/pp1_coarse.ply"),
            head.faces.len(),
            &refusal,
        );
        println!("{text}");
        for needle in [
            "/data/pp1_coarse.ply",
            "(512 triangles)",
            "k*h",
            "max edge 32.6",
            "10.236",
            "+4.5 to +11 dB",
        ] {
            assert!(
                text.contains(needle),
                "refusal must carry {needle:?}, got {text:?}"
            );
        }
    }

    /// Auto-refinement must actually reach the k*h bound and pass the same gate
    /// on the achieved mesh; this is the "refined to meet it" leg.
    #[test]
    fn auto_refinement_reaches_the_kh_bound() {
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let before_edge = head.stats(343.0).max_edge_m;
        assert!(
            check_measured_head_mesh(&head, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH).is_err(),
            "the fixture must start over the bound"
        );
        let refined = refine_head_mesh(&head, 16_000.0, 343.0)
            .expect("refining a 32.6 mm head to 10.236 mm must succeed within the 35k-face budget");
        let after = refined.stats(343.0);
        println!(
            "auto-refined: faces {} -> {}, max edge {:.3} -> {:.3} mm, k*h {:.2} -> {:.2}",
            head.faces.len(),
            after.faces,
            before_edge * 1e3,
            after.max_edge_m * 1e3,
            2.0 * std::f64::consts::PI * 16_000.0 / 343.0 * before_edge,
            2.0 * std::f64::consts::PI * 16_000.0 / 343.0 * after.max_edge_m
        );
        assert!(after.faces > head.faces.len());
        assert!(
            after.max_edge_m * 1e3 <= 10.2359 + 1e-3,
            "refined max edge {} mm must meet the k*h 3 bound",
            after.max_edge_m * 1e3
        );
        check_measured_head_mesh(&refined, 16_000.0, 343.0, MEASURED_HEAD_MAX_KH)
            .expect("the refined mesh must pass the gate that refused its input");
    }

    /// A remesh that runs out of face budget must return the measured miss, not
    /// a pass: this is the "do not fake a pass" leg of the auto-refine path.
    #[test]
    fn auto_refinement_that_cannot_reach_the_bound_is_an_error() {
        let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        let starved = AdaptiveRemeshParams {
            max_faces: 200,
            ..AdaptiveRemeshParams::default()
        };
        let err = refine_head_mesh_with_params(&head, 16_000.0, 343.0, starved)
            .expect_err("a 200-face budget cannot refine a 512-face head to 10.236 mm");
        println!("refused refinement: {err}");
        assert!(
            err.contains("auto-refinement"),
            "the error must name the refinement, got {err:?}"
        );
        assert!(
            err.contains("budget") || err.contains("target_met=false"),
            "the error must carry the measured miss, got {err:?}"
        );
    }

    /// Gate integrity: `--cuda` must never be silently ignored. On a build
    /// without the `cuda` feature the harness has no GPU stages compiled in,
    /// so the flag must produce a loud warning; on a cuda build it must not.
    #[test]
    fn cuda_flag_on_a_non_cuda_build_is_loud() {
        assert!(
            cuda_feature_warning(false).is_none(),
            "no warning without --cuda"
        );
        match (cfg!(feature = "cuda"), cuda_feature_warning(true)) {
            (true, warning) => {
                assert!(warning.is_none(), "a cuda build must not warn: {warning:?}");
            }
            (false, warning) => {
                let text = warning.expect("--cuda on a non-cuda build must produce a warning");
                assert!(
                    text.contains("WITHOUT the cuda feature"),
                    "warning must name the missing feature, got {text:?}"
                );
            }
        }
    }
}
