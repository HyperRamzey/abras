//! `abras-verify` — the engine's numerical, structural and acoustics
//! verification suite.
//!
//! Run with no arguments for the full suite. Exit status is non-zero if any check
//! fails, so CI can gate on it. `--require-all` additionally fails on skipped
//! checks and on informational verification rows (the `env` build-profile row is
//! run metadata, not verification, and stays exempt), which is what a release job
//! should use.
//!
//! ```text
//! abras-verify                  # everything, human-readable
//! abras-verify --json           # machine-readable
//! abras-verify --group asm      # one family
//! abras-verify --require-all    # treat SKIP and info as failure
//! abras-verify --require-cuda   # no toolkit/GPU is a failure
//! ```
//!
//! `--require-all` also implies `--require-cuda` in every build: a release gate
//! must not stay green on a host that never compiled or ran a kernel. A
//! default-features build therefore fails the `cuda` group (naming the missing
//! `--features cuda`) instead of passing it on the single-kernel audit alone.

mod checks;
// Mastering conformance gate (ITU-R BS.1770-5 / EBU R128 / ISO 532-2 /
// Avendano-Jot / US5930373A). A separate module so concurrent lanes can keep
// editing `checks.rs` without touching this gate.
mod mastering_checks;

use checks::{Check, Status};
use serde_json::json;
use std::io::Write;

#[derive(Default, Debug)]
struct Args {
    json: bool,
    require_all: bool,
    /// Selected groups; empty means every group. Repeatable: `--group a --group b` runs
    /// both. Validated against [`GROUPS`] so a typo cannot silently run nothing.
    groups: Vec<String>,
    audit_cochlea: bool,
    audit_wav: Option<std::path::PathBuf>,
    require_cuda: bool,
}

fn main() {
    let args = match parse() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("abras-verify: {msg}");
            std::process::exit(2);
        }
    };

    if args.audit_cochlea {
        match checks::audit_cochlea(args.audit_wav.as_deref(), args.json) {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("abras-verify --audit-cochlea: {e}");
                std::process::exit(1);
            }
        }
    }

    let mut all: Vec<Check> = Vec::new();
    // A build under `--require-all` must not pass the cuda group by reporting that it
    // had no toolkit or GPU; `--require-cuda` asks for the same strictness directly.
    // `ABRAS_REQUIRE_CUDA_TESTS` (the unit-test gate's flag) means the same thing here:
    // under it a missing live GPU must fail the group, never skip with an [info] line.
    // `--require-all` implies the CUDA strictness in every build, including a
    // default-features one: there the non-cuda branch fails the group and names the
    // missing `--features cuda`, instead of passing on the single-kernel audit alone.
    let env_require_cuda = std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);
    let require_cuda = args.require_cuda || args.require_all || env_require_cuda;

    // Environment first: a report that does not say what it was measured on is
    // not reproducible, so this is part of the output rather than a debug line.
    all.push(Check {
        group: "env",
        name: "build profile".into(),
        status: Status::Info,
        detail: format!(
            "target={}-{} profile={} cuda={}",
            std::env::consts::ARCH,
            std::env::consts::OS,
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
            cfg!(feature = "cuda"),
        ),
        metric: Some(json!({
            "target_arch": std::env::consts::ARCH,
            "target_os": std::env::consts::OS,
            "debug_assertions": cfg!(debug_assertions),
            "cuda": cfg!(feature = "cuda"),
        })),
    });

    let precision = <f64 as abras_core::dsp::Real>::PRECISION;
    all.push(Check {
        group: "env",
        name: "dsp precision invariant".into(),
        status: if_false_then_fail(precision == "float64"),
        detail: format!(
            "the engine works in {precision}; the f64 invariant keeps renders \
             deterministic across builds and runs"
        ),
        metric: Some(json!({ "precision": precision })),
    });

    if wanted(&args, "contraction") {
        all.extend(checks::contraction());
    }
    if wanted(&args, "asm") {
        all.extend(checks::asm_guard(args.require_all));
    }
    if wanted(&args, "acoustics") {
        all.extend(checks::acoustics());
    }
    if wanted(&args, "cochlea") {
        all.extend(checks::cochlea());
    }
    if wanted(&args, "localization") {
        all.extend(checks::localization());
    }
    if wanted(&args, "blackwell") {
        all.extend(checks::blackwell());
    }
    if wanted(&args, "ntt") {
        all.extend(checks::ntt());
    }
    if wanted(&args, "bem") {
        all.extend(checks::bem());
    }
    if wanted(&args, "scan") {
        all.extend(checks::scan());
    }
    if wanted(&args, "mastering") {
        all.extend(checks::mastering());
        all.extend(mastering_checks::mastering());
    }
    if wanted(&args, "coloration") {
        all.extend(checks::coloration());
    }
    if wanted(&args, "ballistic") {
        all.extend(checks::ballistic());
    }
    if wanted(&args, "docs") {
        all.extend(checks::docs());
    }
    if wanted(&args, "cuda") {
        all.extend(checks::cuda(require_cuda));
    }

    // SABOTAGE (env-gated): inject an informational verification row so the
    // strict-mode red leg (`--require-all` with this switch) is visible on a real
    // binary without a skipped or failed check. This switch only adds the row;
    // `ABRAS_SABOTAGE_VERIFY_INFO_EXEMPT` separately restores the pre-fix
    // info-exempt verdict for the tracking test's red leg.
    if sabotage("ABRAS_SABOTAGE_VERIFY_FORCE_INFO") {
        all.push(Check {
            group: "sabotage",
            name: "forced info row".into(),
            status: Status::Info,
            detail: "ABRAS_SABOTAGE_VERIFY_FORCE_INFO: --require-all must reject this row".into(),
            metric: None,
        });
    }

    // `Info` rows are counted and printed. Under `--require-all` an informational
    // verification row is a failure (the check produced no evidence); the `env`
    // build-profile row is metadata emitted by every run, so counting it would
    // make strict mode unconditionally red, and it stays exempt (F16).
    let counts = status_counts(&all);

    if args.json {
        let v = json!({
            "summary": {
                "pass": counts.pass,
                "fail": counts.fail,
                "skip": counts.skip,
                "info": counts.info,
            },
            "checks": all.iter().map(|c| json!({
                "group": c.group, "name": c.name,
                "status": c.status.label(), "detail": c.detail,
                "metric": c.metric,
            })).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
    } else {
        report(&all, &counts);
    }

    // A require-cuda gate must not stay green on a cuda check that never ran: every Skip
    // in the cuda group counts as a failure under --require-cuda / ABRAS_REQUIRE_CUDA_TESTS.
    let cuda_skips = all
        .iter()
        .filter(|c| c.group == "cuda" && c.status == Status::Skip)
        .count();
    let gating_infos = gating_info_count(&all);
    let bad = gate_failed(
        counts.fail,
        counts.skip,
        cuda_skips,
        gating_infos,
        args.require_all,
        require_cuda,
    );
    if bad && !args.json {
        let mut err = std::io::stderr();
        let note = if args.require_all && counts.skip > 0 {
            " (--require-all: skipped counts as failure)"
        } else if args.require_all && gating_infos > 0 {
            " (--require-all: informational row counts as failure)"
        } else if require_cuda && cuda_skips > 0 {
            " (require-cuda: a skipped cuda check counts as failure)"
        } else {
            ""
        };
        let _ = writeln!(
            err,
            "\nabras-verify: {} failed, {} skipped{note}",
            counts.fail, counts.skip
        );
    }
    std::process::exit(if bad { 1 } else { 0 });
}

/// Env-gated sabotage switch: an explicit affirmative restores the pre-fix
/// behaviour named by the caller, so the invariant tests can be shown red.
/// Same semantics as the `ABRAS_SABOTAGE_*` switches in `checks.rs`.
///
/// Form C is applied per switch: each reader that can weaken a verdict is
/// cfg-gated (see [`info_exempt_sabotage`]). The readers left here only inject a
/// display row, alter `--help`, change the informational count line, or relax
/// duplicate-flag rejection; none can turn a red verification gate green.
fn sabotage(name: &str) -> bool {
    std::env::var(name)
        .map(|value| !value.is_empty() && value != "0")
        .unwrap_or(false)
}

/// The sabotage switch that could weaken a verdict: it exempts gating `Info`
/// rows from `--require-all`. Form C (policy §1.3): the read and the literal
/// exist only in unit-test builds and in the non-default `test-support` build; a
/// release binary compiles the constant-false twin, so exporting the variable
/// cannot mask a missing-device/missing-toolkit `Info` row.
#[cfg(any(test, feature = "test-support"))]
fn info_exempt_sabotage() -> bool {
    sabotage("ABRAS_SABOTAGE_VERIFY_INFO_EXEMPT")
}

/// Release twin: a gating `Info` row is never exempted from the environment.
#[cfg(not(any(test, feature = "test-support")))]
fn info_exempt_sabotage() -> bool {
    false
}

/// One helper for the `status:` field of a literal Check, to keep the env check
/// readable.
fn if_false_then_fail(ok: bool) -> Status {
    if ok { Status::Pass } else { Status::Fail }
}

/// The argument following position `i`.
fn value_at(argv: &[String], i: usize, what: &str) -> Result<String, String> {
    argv.get(i + 1)
        .cloned()
        .ok_or_else(|| format!("{what} needs a value"))
}

/// Every selectable group. `env` is not listed: it is always emitted and is not a
/// selectable family, so `--group env` is a typo, not an empty run.
const GROUPS: [&str; 14] = [
    "contraction",
    "asm",
    "acoustics",
    "cochlea",
    "localization",
    "blackwell",
    "ntt",
    "bem",
    "scan",
    "mastering",
    "coloration",
    "ballistic",
    "docs",
    "cuda",
];

/// Validate a `--group` value before it is stored: an unknown name must be an error,
/// never a run that selects zero checks and exits 0.
fn validate_group(name: &str) -> Result<String, String> {
    if GROUPS.contains(&name) {
        Ok(name.to_string())
    } else {
        Err(format!(
            "unknown --group `{name}`; groups: {}",
            GROUPS.join(" ")
        ))
    }
}

fn wanted(a: &Args, g: &str) -> bool {
    a.groups.is_empty() || a.groups.iter().any(|w| w == g)
}

/// Gate verdict: skips pass only when no require flag demands them. Under
/// `--require-cuda` / `ABRAS_REQUIRE_CUDA_TESTS` a skipped cuda check is a failure, so the
/// gate can never exit green on a CUDA measurement that never ran.
///
/// `--require-all` also fails on every informational *verification* row (`infos`,
/// from [`gating_info_count`]): a check that could only report `Info` produced no
/// evidence. Sabotage: `ABRAS_SABOTAGE_VERIFY_INFO_EXEMPT` restores the pre-fix
/// info-exempt verdict in test builds only (Form C, [`info_exempt_sabotage`]), so
/// the strict-mode test goes red while a release gate stays immune to the
/// variable.
fn gate_failed(
    fails: usize,
    skips: usize,
    cuda_skips: usize,
    infos: usize,
    require_all: bool,
    require_cuda: bool,
) -> bool {
    let strict_infos = if info_exempt_sabotage() { 0 } else { infos };
    fails > 0 || (require_all && (skips + strict_infos) > 0) || (require_cuda && cuda_skips > 0)
}

/// Informational rows that strict mode rejects: every verification group, but not
/// the `env` build-profile row, which is run metadata (reported on every run, so
/// counting it would make `--require-all` unconditionally red).
fn gating_info_count(all: &[Check]) -> usize {
    all.iter()
        .filter(|c| c.status == Status::Info && c.group != "env")
        .count()
}

/// Per-status totals. `Info` is tracked separately so the summary can print it
/// instead of hiding the only evidence a default-features build produced (F16).
#[derive(Debug, PartialEq, Eq)]
struct Counts {
    pass: usize,
    fail: usize,
    skip: usize,
    info: usize,
}

fn status_counts(all: &[Check]) -> Counts {
    let count = |status: Status| all.iter().filter(|c| c.status == status).count();
    Counts {
        pass: count(Status::Pass),
        fail: count(Status::Fail),
        skip: count(Status::Skip),
        // SABOTAGE (env-gated, test-only): hide Info again, so the summary
        // count test is shown red.
        info: if sabotage("ABRAS_SABOTAGE_VERIFY_INFO_COUNT") {
            0
        } else {
            count(Status::Info)
        },
    }
}

fn report(all: &[Check], counts: &Counts) {
    let width = all
        .iter()
        .map(|c| c.group.len() + c.name.len() + 1)
        .max()
        .unwrap_or(20)
        .min(58);
    let mut group: Option<&str> = None;
    for c in all {
        if group != Some(c.group) {
            group = Some(c.group);
            println!("\n{}", c.group);
            println!("{}", "-".repeat(c.group.len()));
        }
        let label = format!("{} / {}", c.group, c.name);
        let pad = width.saturating_sub(label.len());
        println!(
            "  [{}] {label}{}  {}",
            c.status.label(),
            " ".repeat(pad),
            wrap_detail(&c.detail, width + 8)
        );
    }
    println!(
        "\n{} passed, {} failed, {} skipped, {} info",
        counts.pass, counts.fail, counts.skip, counts.info
    );
}

/// Keep long evidence lines readable by indenting continuations.
fn wrap_detail(s: &str, indent: usize) -> String {
    let mut line = String::new();
    let mut out = String::new();
    let pad = " ".repeat(indent);
    for w in s.split(' ') {
        if line.len() + w.len() > 96 && !line.is_empty() {
            out.push_str(&line);
            out.push('\n');
            out.push_str(&pad);
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(w);
    }
    if !out.is_empty() && !line.is_empty() {
        out.push_str(&line);
        out
    } else if line.is_empty() {
        out
    } else {
        line
    }
}

/// The `--help` text. The group list is generated from [`GROUPS`], so a group
/// the parser accepts cannot be missing from the help (F14: `coloration` was
/// accepted but unlisted).
fn help_text() -> String {
    // SABOTAGE (env-gated, test-only): restore the stale pre-fix list that
    // omitted `coloration`, so the group-listing test can be shown red.
    if sabotage("ABRAS_SABOTAGE_VERIFY_HELP") {
        return "usage: abras-verify [--json] [--group NAME]... \
                [--require-all] [--require-cuda] [--audit-cochlea [WAV]]\ngroups: \
                contraction asm acoustics cochlea localization blackwell ntt bem scan \
                mastering cuda\n\
                --group is repeatable and must name a listed group; \
                --require-all fails on SKIP, and (when built with --features cuda) on a \
                missing CUDA toolkit or GPU; --require-cuda requests that independently"
            .to_string();
    }
    format!(
        "usage: abras-verify [--json] [--group NAME]... \
         [--require-all] [--require-cuda] [--audit-cochlea [WAV]]\ngroups: {}\n\
         --group is repeatable and must name a listed group; \
         --require-all fails on SKIP and on informational verification rows \
         (`env` metadata excepted), and requires CUDA in every build: without \
         --features cuda the cuda group fails, and a missing toolkit or GPU is \
         fatal; --require-cuda requests that CUDA strictness independently",
        GROUPS.join(" ")
    )
}

fn parse() -> Result<Args, String> {
    parse_from(std::env::args().skip(1).collect())
}

/// Pure body of [`parse`], so the argument table is testable without a process
/// environment.
fn parse_from(argv: Vec<String>) -> Result<Args, String> {
    let mut a = Args::default();
    // Index-based walking, with the value consumed in the same arm that read the
    // flag, so no closure has to borrow the cursor.
    let mut i = 0usize;
    while i < argv.len() {
        let flag = argv[i].as_str();
        match flag {
            "--json" => a.json = true,
            "--require-all" => a.require_all = true,
            "--require-cuda" => a.require_cuda = true,
            "--group" => {
                let name = value_at(&argv, i, "--group")?;
                a.groups.push(validate_group(&name)?);
                i += 1;
            }
            "--audit-cochlea" => {
                // SABOTAGE (env-gated, test-only): accept a repeated flag and
                // silently keep the last path.
                if !sabotage("ABRAS_SABOTAGE_VERIFY_AUDIT_PARSE") && a.audit_cochlea {
                    return Err(
                        "--audit-cochlea given more than once; it takes at most one WAV path"
                            .to_string(),
                    );
                }
                a.audit_cochlea = true;
                if let Some(next) = argv.get(i + 1)
                    && !next.starts_with('-')
                {
                    a.audit_wav = Some(std::path::PathBuf::from(next));
                    i += 1;
                }
            }
            "-h" | "--help" => {
                println!("{}", help_text());
                std::process::exit(0);
            }
            other => {
                // SABOTAGE (env-gated, test-only): fall back to the generic
                // error, so the second-positional red leg is shown.
                if !sabotage("ABRAS_SABOTAGE_VERIFY_AUDIT_PARSE")
                    && a.audit_cochlea
                    && a.audit_wav.is_some()
                {
                    return Err(format!(
                        "--audit-cochlea takes at most one WAV path; unexpected extra \
                         argument `{other}`"
                    ));
                }
                return Err(format!("unknown argument {other}"));
            }
        }
        i += 1;
    }
    Ok(a)
}

#[cfg(test)]
mod suite {
    //! The verification suite, split into a fast `cargo test` gate and an
    //! explicitly ignored heavy case.
    //!
    //! `verification_suite_passes` keeps the part that is small enough to run on
    //! every `cargo test` (the zero-FMA/asm guard plus the acoustics, blackwell,
    //! NTT and BEM checks). The four feature groups that dominate wall-clock
    //! time — measured on this host: `cochlea` 58.5 s, `localization` 49.4 s (load
    //! avg 19; the production ControlRoom bank dominates it), `scan` 120.2 s (its
    //! GMRES burns the production 120-iteration cap on a 16 270-element mesh) and
    //! `mastering` 58.0 s (the three older groups were measured idle), plus the
    //! CUDA kernel/CLI audit when built with
    //! `--features cuda` — live in [`heavy_feature_groups_pass`], which is
    //! `#[ignore]`d so a loaded host running several `cargo test` jobs in parallel
    //! cannot turn the suite into a bare timeout. The `abras-verify` binary always
    //! runs every group and stays the thorough CI/release gate.
    use super::*;

    /// `--group` must reject a typo (which would otherwise select zero checks and exit 0)
    /// and must run every repeated group. Sabotage leg: make `validate_group` always
    /// `Ok` and the typo assertion goes red.
    #[test]
    fn group_selection_rejects_typos_and_accepts_repeats() {
        assert!(validate_group("cuda").is_ok());
        assert!(validate_group("acoustics").is_ok());
        let err = validate_group("cud").expect_err("a typo must be rejected, not select nothing");
        assert!(err.contains("unknown --group"), "{err}");
        assert!(
            err.contains("cuda"),
            "the error must list the valid groups: {err}"
        );
        assert!(
            validate_group("env").is_err(),
            "`env` is always emitted and is not a selectable family"
        );

        let repeated = Args {
            groups: vec!["acoustics".into(), "cochlea".into()],
            ..Default::default()
        };
        assert!(
            wanted(&repeated, "acoustics"),
            "the first repeated group must run"
        );
        assert!(
            wanted(&repeated, "cochlea"),
            "the second repeated group must run"
        );
        assert!(!wanted(&repeated, "cuda"));
        assert!(
            wanted(&Args::default(), "cuda"),
            "no --group means every group"
        );

        // The help list is generated from GROUPS, so every selectable family
        // appears in `--help` (F14: `coloration` was accepted but unlisted).
        let help = help_text();
        let listed = GROUPS.join(" ");
        assert!(
            help.contains(&listed),
            "--help must list every group; expected `{listed}` in: {help}"
        );
        for group in GROUPS {
            assert!(help.contains(group), "--help is missing `{group}`: {help}");
        }
    }

    /// A require-cuda run must not exit green on a skipped cuda check, while a skip in
    /// another group stays tolerable. Sabotage leg: drop the `require_cuda` clause and
    /// the cuda-skip assertion goes red.
    #[test]
    fn gate_verdict_counts_cuda_skips_only_under_require_cuda() {
        assert!(!gate_failed(0, 0, 0, 0, false, false));
        assert!(gate_failed(1, 0, 0, 0, false, false));
        assert!(
            gate_failed(0, 1, 0, 0, true, false),
            "--require-all fails on any skip"
        );
        assert!(
            !gate_failed(0, 1, 0, 0, false, true),
            "a non-cuda skip is not a cuda gate failure"
        );
        assert!(
            gate_failed(0, 1, 1, 0, false, true),
            "a skipped cuda check fails a require-cuda gate"
        );
        assert!(
            !gate_failed(0, 1, 1, 0, false, false),
            "without require, skips pass"
        );
    }

    /// Strict mode: an informational verification row is a failure under
    /// `--require-all`, while the default verdict ignores it. The `env`
    /// build-profile row is metadata and never gates. Sabotage leg:
    /// `ABRAS_SABOTAGE_VERIFY_INFO_EXEMPT=1` restores the pre-fix info-exempt
    /// verdict, so the strict assertion reds.
    #[test]
    fn require_all_strict_mode_fails_on_an_info_row() {
        fn info(group: &'static str) -> Check {
            Check {
                group,
                name: "crafted info".into(),
                status: Status::Info,
                detail: String::new(),
                metric: None,
            }
        }
        let verification = vec![info("docs")];
        let metadata = vec![info("env")];
        assert_eq!(
            gating_info_count(&verification),
            1,
            "a verification group's info row gates"
        );
        assert_eq!(
            gating_info_count(&metadata),
            0,
            "env build-profile metadata must never gate"
        );
        assert!(
            !gate_failed(0, 0, 0, gating_info_count(&verification), false, false),
            "the default run ignores informational rows"
        );
        assert!(
            gate_failed(0, 0, 0, gating_info_count(&verification), true, false),
            "--require-all fails on an informational verification row"
        );
        assert!(
            !gate_failed(0, 0, 0, gating_info_count(&metadata), true, false),
            "--require-all stays green on env metadata alone"
        );
        // Ruling: the GPU runtime-identity row is emitted into `env`, but an
        // ordinary informational row in the `cuda` group (or any other
        // verification group) must still gate strict mode.
        let cuda_info = vec![info("cuda")];
        assert_eq!(
            gating_info_count(&cuda_info),
            1,
            "moving the runtime row to env must not exempt cuda-group info rows"
        );
        assert!(
            gate_failed(0, 0, 0, gating_info_count(&cuda_info), true, false),
            "--require-all still fails on an ordinary non-env info row"
        );
    }

    /// Run one group, naming it before and after, so a slow or blocked run is
    /// diagnosable from the test log (`--nocapture`) instead of a bare timeout.
    fn run_group(all: &mut Vec<Check>, label: &str, run: impl FnOnce() -> Vec<Check>) {
        let started = std::time::Instant::now();
        eprintln!("verify: {label} ...");
        let checks = run();
        eprintln!("verify: {label} finished in {:.2?}", started.elapsed());
        all.extend(checks);
    }

    fn assert_all_passed(all: &[Check]) {
        let failed: Vec<&Check> = all.iter().filter(|c| c.status == Status::Fail).collect();
        let skipped: Vec<&Check> = all.iter().filter(|c| c.status == Status::Skip).collect();
        for c in &skipped {
            eprintln!("SKIP {}/{}: {}", c.group, c.name, c.detail);
        }
        for c in &failed {
            eprintln!("FAIL {}/{}: {}", c.group, c.name, c.detail);
        }
        assert!(
            failed.is_empty(),
            "{} of {} verification checks failed",
            failed.len(),
            all.len()
        );
        assert!(!all.is_empty(), "the suite ran no checks at all");
    }

    /// Every named group must have contributed at least one check and the
    /// suite must have run `floor` non-skip checks. Extracted from the fast
    /// gate so the ignored heavy gate applies the same rule: a `cochlea()` /
    /// `localization()` / `scan()` / `mastering()` that silently returned
    /// `vec![]` cannot leave a "green" release mirror that never measured
    /// anything (F4).
    fn assert_groups_ran(all: &[Check], groups: &[&str], floor: usize) {
        // SABOTAGE (env-gated, test-only): drop the presence loop, so a
        // crafted set missing a group passes and the red leg is shown.
        if !sabotage("ABRAS_SABOTAGE_VERIFY_GROUPS_RAN") {
            for group in groups {
                assert!(
                    all.iter().any(|c| c.group == *group),
                    "group `{group}` produced no checks"
                );
            }
        }
        let run = all.iter().filter(|c| c.status != Status::Skip).count();
        assert!(
            run >= floor,
            "only {run} non-skip checks ran, expected at least {floor} ({} checks total)",
            all.len()
        );
    }

    /// A default-build CUDA group must never emit `Skip`: the missing-toolkit
    /// arm is `Info`, which is reported and (under `--require-all`) still counts
    /// as an informational verification row, but is not a skip. Pinning it here
    /// means moving that arm to `Skip` is a deliberate, test-visible decision.
    fn assert_default_cuda_not_skip(checks: &[Check]) {
        for c in checks {
            // SABOTAGE (env-gated, test-only): stop pinning Skip, so the
            // crafted-Skip red leg is shown.
            if !sabotage("ABRAS_SABOTAGE_VERIFY_CUDA_INFO") {
                assert_ne!(
                    c.status,
                    Status::Skip,
                    "default-build cuda check `{}` is Skip; a missing toolkit must stay Info: {}",
                    c.name,
                    c.detail
                );
            }
            if c.detail.contains("nvcc/cuobjdump not installed") {
                assert_eq!(
                    c.status,
                    Status::Info,
                    "the missing-toolkit arm must be Info, not Skip: {}",
                    c.detail
                );
            }
        }
    }

    #[test]
    fn verification_suite_passes() {
        let mut all = Vec::new();
        run_group(&mut all, "contraction", checks::contraction);
        run_group(&mut all, "asm_guard", || checks::asm_guard(false));
        run_group(&mut all, "acoustics", checks::acoustics);
        run_group(&mut all, "blackwell", checks::blackwell);
        run_group(&mut all, "ntt", checks::ntt);
        run_group(&mut all, "bem", checks::bem);
        run_group(&mut all, "ballistic", checks::ballistic);
        assert_all_passed(&all);
        // A group that silently stopped running must fail here, not shrink the
        // suite quietly. The asm checks also need objdump and the sibling CLI,
        // so the floor allows those environment skips (measured on this host
        // without the sibling CLI: 24 checks, 3 skipped; ballistic adds 4).
        assert_groups_ran(
            &all,
            &[
                "contraction",
                "asm",
                "acoustics",
                "blackwell",
                "ntt",
                "bem",
                "ballistic",
            ],
            22,
        );
    }

    /// The CPU-heavy feature groups, `#[ignore]`d so a parallel `cargo test` on
    /// a loaded host cannot hit its timeout. Measured on this host, default
    /// features: cochlea 58.5 s, localization 49.4 s (load avg 19), scan 120.2 s,
    /// mastering 58.0 s, cuda 0.5 s (skips without `--features cuda`). Run with
    /// `cargo test -p abras-verify --bin abras-verify -- --ignored`, or run the
    /// `abras-verify` binary, which always executes every group.
    #[test]
    #[ignore = "≈5 min CPU: cochlea 58 s + localization 49 s + scan 120 s + mastering 58 s (+ CUDA audit with --features cuda); run with --ignored"]
    fn heavy_feature_groups_pass() {
        let mut all = Vec::new();
        run_group(&mut all, "cochlea", checks::cochlea);
        run_group(&mut all, "localization", checks::localization);
        run_group(&mut all, "scan", checks::scan);
        run_group(&mut all, "mastering", checks::mastering);
        run_group(&mut all, "cuda", || checks::cuda(false));
        assert_all_passed(&all);
        // The same presence/floor rule as the fast gate: a heavy group that
        // silently returned no checks, or a set that collapsed to skips, must
        // fail the ignored release mirror instead of passing it (F4).
        assert_groups_ran(
            &all,
            &["cochlea", "localization", "scan", "mastering", "cuda"],
            12,
        );
    }

    /// Sabotage legs for [`assert_groups_ran`]: dropping the presence loop or
    /// the non-skip floor makes one of these crafted-input assertions go red.
    #[test]
    fn groups_ran_rejects_a_missing_group_and_a_short_floor() {
        fn check(group: &'static str, status: Status) -> Check {
            Check {
                group,
                name: "crafted".into(),
                status,
                detail: String::new(),
                metric: None,
            }
        }
        let all = vec![
            check("cochlea", Status::Pass),
            check("localization", Status::Pass),
            check("scan", Status::Skip),
        ];
        // Positive control: every group present and the floor met.
        assert_groups_ran(&all, &["cochlea", "localization", "scan"], 2);

        // A group that produced no checks must panic, not pass silently.
        let missing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_groups_ran(&all, &["cochlea", "localization", "scan", "mastering"], 1);
        }));
        assert!(
            missing.is_err(),
            "a group that produced no checks must fail the gate"
        );

        // The floor counts non-skip checks, not vector length: 3 entries but
        // only 2 non-skip, so a floor of 3 must panic.
        let short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_groups_ran(&all, &["cochlea", "localization"], 3);
        }));
        assert!(
            short.is_err(),
            "a floor the non-skip checks do not meet must fail the gate"
        );
    }

    /// Both added families are selectable and produce checks: `--group
    /// ballistic` and `--group docs` must run a real group, not select nothing.
    #[test]
    fn ballistic_and_docs_are_selectable_groups() {
        for group in ["ballistic", "docs"] {
            assert!(
                validate_group(group).is_ok(),
                "`{group}` must be a registered group"
            );
        }
        assert_eq!(checks::ballistic().len(), 4);
        let docs = checks::docs();
        assert!(!docs.is_empty(), "the docs group emitted no checks");
        assert!(docs.iter().all(|c| c.group == "docs"));
    }

    /// `--audit-cochlea` takes at most one WAV path; `--json` stays a mode
    /// flag and is never consumed as that path (F15).
    #[test]
    fn audit_cochlea_parsing_takes_at_most_one_wav_path() {
        fn parse_args(args: &[&str]) -> Result<Args, String> {
            parse_from(args.iter().map(|s| (*s).to_string()).collect())
        }

        let one = parse_args(&["--audit-cochlea", "wav"]).expect("one WAV path is accepted");
        assert!(one.audit_cochlea);
        assert_eq!(one.audit_wav, Some(std::path::PathBuf::from("wav")));
        assert!(!one.json);

        let flag = parse_args(&["--audit-cochlea", "--json"])
            .expect("--json is a mode flag, not a WAV path");
        assert!(flag.audit_cochlea && flag.json);
        assert!(
            flag.audit_wav.is_none(),
            "--json must be rejected as the WAV path"
        );

        let second = parse_args(&["--audit-cochlea", "a.wav", "b.wav"])
            .expect_err("a second positional path must be rejected");
        assert!(second.contains("at most one WAV path"), "{second}");

        let repeated = parse_args(&["--audit-cochlea", "a.wav", "--audit-cochlea", "b.wav"])
            .expect_err("a repeated flag must not silently overwrite its path");
        assert!(repeated.contains("more than once"), "{repeated}");
    }

    /// `Info` statuses are counted and printed, so a run whose only evidence
    /// is informational cannot read as "0 passed, 0 failed, 0 skipped" (F16).
    #[test]
    fn summary_counts_include_info() {
        fn check(status: Status) -> Check {
            Check {
                group: "env",
                name: "crafted".into(),
                status,
                detail: String::new(),
                metric: None,
            }
        }
        let all = vec![
            check(Status::Pass),
            check(Status::Fail),
            check(Status::Skip),
            check(Status::Info),
            check(Status::Info),
        ];
        assert_eq!(
            status_counts(&all),
            Counts {
                pass: 1,
                fail: 1,
                skip: 1,
                info: 2,
            }
        );
    }

    /// Sabotage leg for [`assert_default_cuda_not_skip`]: a `Skip` in the
    /// default-build cuda group must be caught even though the missing-toolkit
    /// arm is `Info` (which strict mode already treats as an unverified row).
    #[test]
    fn default_cuda_info_pin_rejects_a_skip() {
        // The detail deliberately omits the missing-toolkit text: otherwise the
        // toolkit arm of `assert_default_cuda_not_skip` panics even under
        // `ABRAS_SABOTAGE_VERIFY_CUDA_INFO` and masks the Skip pin's red leg.
        let bad = vec![Check {
            group: "cuda",
            name: "CUDA SASS zero-FMA audit".into(),
            status: Status::Skip,
            detail: "crafted skip".into(),
            metric: None,
        }];
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_default_cuda_not_skip(&bad);
        }));
        assert!(
            panicked.is_err(),
            "a Skip in a default-build cuda group must fail the Info pin"
        );
    }

    /// Pins the deliberate choice the module docs describe: even with the CUDA
    /// strictness off, a missing CUDA toolkit is `Info` (reported, and gating
    /// under `--require-all` like every non-`env` info row), not `Skip` — the
    /// group must record the probe, and `--require-all` supplies the strictness
    /// in every build.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn default_build_missing_cuda_toolkit_is_info_not_skip() {
        let cuda = checks::cuda(false);
        assert!(
            !cuda.is_empty(),
            "the cuda group must always emit its probe check"
        );
        assert_default_cuda_not_skip(&cuda);
    }

    #[test]
    fn rust_dsp_works_in_double() {
        // The f64 invariant, asserted where a regression would be caught: every
        // render is deterministic only if this stays true.
        assert_eq!(<f64 as abras_core::dsp::Real>::PRECISION, "float64");
    }
}
