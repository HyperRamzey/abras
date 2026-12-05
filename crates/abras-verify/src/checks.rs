//! The checks themselves.
//!
//! Every check answers one question with bytes rather than adjectives:
//!
//! | check | question |
//! |---|---|
//! | `contraction` | is this binary's mul+add being contracted into FMA by the compiler? |
//! | `asm` | does the disassembler agree, is every required DSP module present, and is a deliberately FMA-contracted Rust binary caught? |

use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    Skip,
    /// Informational: measured and reported, not pass/fail (toolchain-dependent).
    Info,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::Fail => "FAIL",
            Status::Skip => "SKIP",
            Status::Info => "info",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Check {
    pub group: &'static str,
    pub name: String,
    pub status: Status,
    /// One-line evidence: counts, delays, dB figures, the first differing frame.
    pub detail: String,
    pub metric: Option<Value>,
}

pub fn pass(group: &'static str, name: impl Into<String>, detail: impl Into<String>) -> Check {
    Check {
        group,
        name: name.into(),
        status: Status::Pass,
        detail: detail.into(),
        metric: None,
    }
}

pub fn fail(group: &'static str, name: impl Into<String>, detail: impl Into<String>) -> Check {
    Check {
        group,
        name: name.into(),
        status: Status::Fail,
        detail: detail.into(),
        metric: None,
    }
}

pub fn skip(group: &'static str, name: impl Into<String>, detail: impl Into<String>) -> Check {
    Check {
        group,
        name: name.into(),
        status: Status::Skip,
        detail: detail.into(),
        metric: None,
    }
}

pub fn info(group: &'static str, name: impl Into<String>, detail: impl Into<String>) -> Check {
    Check {
        group,
        name: name.into(),
        status: Status::Info,
        detail: detail.into(),
        metric: None,
    }
}

/// Behavioural FMA detector: no disassembler needed, and it tests the code the
/// verifier is actually running in.
///
/// `(1+2^-52)^2 - (1+2^-51)` is exactly `2^-104`. Separately rounded mul then add
/// gives exactly zero; a fused multiply-add keeps the unrounded product and gives
/// `2^-104`. So a non-zero answer means the compiler contracted — which in a
/// recursive IIR is a different filter, not a faster one of the same filter.
///
/// Scope: this is a check on the *compiler and build flags* for this binary, not
/// on the DSP algorithm. It proves LLVM did not contract this expression here; the
/// per-module disassembly in `asm` covers the shipped code.
pub fn contraction() -> Vec<Check> {
    let out = vec![check_f64_contraction()];
    out
}

fn check_f64_contraction() -> Check {
    let a = 1.0f64 + f64::EPSILON;
    let b = 1.0f64 + f64::EPSILON;
    let c = -(1.0f64 + 2.0 * f64::EPSILON);
    // Written so the compiler cannot fold it at compile time: the values come from
    // a black_box and the result is read back.
    let (a, b, c) = (
        std::hint::black_box(a),
        std::hint::black_box(b),
        std::hint::black_box(c),
    );
    let sep = std::hint::black_box(a * b + c);
    // The exact answer is 2^-104; anything else means contraction happened.
    let fused = 1.0f64 / (1u128 << 104) as f64;
    if sep == 0.0 {
        pass(
            "contraction",
            "no FMA in this binary's f64 arithmetic",
            format!(
                "(1+2^-52)^2-(1+2^-51) = {sep}, as separate rounding requires; a fused \
                 multiply-add would give {fused:e}"
            ),
        )
    } else {
        fail(
            "contraction",
            "no FMA in this binary's f64 arithmetic",
            format!(
                "got {sep:e} instead of 0 — mul+add is being contracted, which changes the \
                 recursive filter's coefficients (build without -C fp-contract=fast)"
            ),
        )
    }
}

/// `asm`: agree with the disassembler, cover every required DSP module, and prove
/// the scanner is not vacuous.
///
/// The per-module allowlist is what stops a module silently dropping out of the
/// binary: a required module with no symbol blocks is a FAIL, not a SKIP, because
/// "0 FMA" means nothing if the code was never scanned. The sibling `fma_probe`
/// binary is the Rust-side sabotage control — it really contains a fused
/// multiply-add — so a green result here proves the mnemonic matcher can see one.
/// Under `--require-all`, the sibling CLI and the probe must both exist.
pub fn asm_guard(require_all: bool) -> Vec<Check> {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return vec![skip("asm", "current executable", e.to_string())],
    };
    let mut out = Vec::new();
    out.push(scan_binary(
        "rust dsp (verify)",
        &exe,
        &["abras"],
        ExpectFma::No,
    ));
    // Also scan the shipped sibling `abras` binary when built in the same profile directory
    // so every production DSP module (stn, enhance, unmask, upmix, plus, limiter,
    // room, scattering, ntt, hoa, bem, pcm, transducer) is audited end-to-end.
    let mut bins: Vec<(&'static str, PathBuf)> = vec![("verify", exe.clone())];
    let cli_bin = exe
        .parent()
        .map(|dir| dir.join(if cfg!(windows) { "abras.exe" } else { "abras" }));
    let cli_present = cli_bin.as_ref().map(|p| p.is_file()).unwrap_or(false);
    if let Some(cli) = &cli_bin {
        if cli_present {
            out.push(scan_binary(
                "rust dsp (abras cli)",
                cli,
                &["abras"],
                ExpectFma::No,
            ));
            bins.push(("abras cli", cli.clone()));
        } else if require_all {
            out.push(fail(
                "asm",
                "rust dsp (abras cli)",
                format!(
                    "--require-all: sibling CLI not found next to {}; build the workspace first",
                    exe.display()
                ),
            ));
        } else {
            out.push(skip(
                "asm",
                "rust dsp (abras cli)",
                "sibling `abras` binary not present; build the workspace to audit the shipped CLI",
            ));
        }
    }

    if cli_present {
        out.extend(module_guard(&bins));
    } else {
        out.push(skip(
            "asm",
            "module coverage (required DSP modules)",
            "needs the sibling `abras` CLI to define the production module set",
        ));
    }

    // Sabotage control: this Rust binary is built with a real fused multiply-add.
    let probe = exe.parent().map(|dir| {
        dir.join(if cfg!(windows) {
            "fma_probe.exe"
        } else {
            "fma_probe"
        })
    });
    match probe.as_ref().filter(|p| p.is_file()) {
        Some(p) => out.push(scan_binary(
            "rust fma probe (sabotage control)",
            p,
            &["fma_probe"],
            ExpectFma::Expected,
        )),
        None if require_all => out.push(fail(
            "asm",
            "rust fma probe (sabotage control)",
            format!(
                "--require-all: `fma_probe` not found next to {}; `cargo build --workspace` builds it",
                exe.display()
            ),
        )),
        None => out.push(skip(
            "asm",
            "rust fma probe (sabotage control)",
            "`fma_probe` not built; `cargo build --workspace` builds the deliberately contracted control",
        )),
    }
    out
}

/// Production DSP modules that must have generated code in a release build, with
/// the minimum instruction count expected across the scanned binaries. The floors
/// are roughly 40-50% of the counts observed on the x86-64 release build, so
/// ordinary codegen drift passes while a module that vanished, was renamed, or
/// became a stub fails.
const REQUIRED_MODULES: &[(&str, usize)] = &[
    ("stn", 1_500),
    ("enhance", 1_200),
    ("unmask", 1_000),
    ("upmix", 250),
    ("plus", 7_000),
    ("limiter", 800),
    ("room", 5_000),
    ("scattering", 500),
    ("ntt", 80),
];

const FMA_MNEMONICS: &[&str] = &[
    "vfmadd", "vfmsub", "vfnmadd", "vfnmsub", // x86 AVX-FMA
    "fmadd", "fmsub", "fnmadd", "fnmsub", // aarch64
    "fma.",   // ppc
];

/// The template-vs-dry externalization margin shared by the `cochlea` check and
/// `--audit-cochlea`, so the two cannot drift apart.
const EXT_TEMPLATE_MARGIN: f64 = 0.30;

/// The dry-in-head half of the Baumgartner-Majdak gate, shared by the `cochlea`
/// group, `--audit-cochlea`, and their tests.
///
/// It must be the shipped `EXT_TEMPLATE_LIMITED_DRY_GATE` (0.68), never a local
/// literal: the measured dry in-head score is 0.652, and the stale 0.60 literal
/// that used to live here rejected it (roadmap row 6).
///
/// Sabotage: `ABRAS_SABOTAGE_DRY_GATE_LITERAL=1|true` restores the stale 0.60
/// literal in test builds, so `dry_gate_consumes_the_shared_constant` reds and
/// proves it discriminates. Non-test builds never read the variable.
fn externalization_dry_gate() -> f64 {
    if dry_gate_literal_sabotage() {
        return 0.60;
    }
    abras_core::externalization::EXT_TEMPLATE_LIMITED_DRY_GATE
}

/// Test-only switch that restores the stale 0.60 dry gate. Only the explicit
/// values `1`/`true` enable it.
#[cfg(test)]
fn dry_gate_literal_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_DRY_GATE_LITERAL").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn dry_gate_literal_sabotage() -> bool {
    false
}

/// The Baumgartner-Majdak externalization acceptance gate, used by both the
/// `cochlea` group and the standalone `--audit-cochlea` report.
fn externalization_gate_passes(template: f64, dry: f64) -> bool {
    template > 0.90 && dry < externalization_dry_gate() && template > dry + EXT_TEMPLATE_MARGIN
}

/// Strip `//` line comments before a source-substring gate inspects embedded
/// kernel source: a token that survives only in prose is not compiled code.
fn strip_line_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        match line.find("//") {
            Some(index) => out.push_str(&line[..index]),
            None => out.push_str(line),
        }
        out.push('\n');
    }
    out
}

/// A SASS audit report set is evidence only when it is non-empty and every
/// target report carries at least one instruction.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn sass_reports_gate(counts: &[usize]) -> bool {
    !counts.is_empty() && counts.iter().all(|&count| count > 0)
}

/// The `--fmad=true` sabotage control counts only when it caught at least one
/// fused mnemonic.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn sabotage_hits_gate(hits: usize) -> bool {
    hits > 0
}

/// The 1.2 kHz low-pass biquad used by the IIR parity check.
fn iir_test_biquad() -> abras_core::blackwell::BiquadCoeffs {
    let k_lp = (std::f64::consts::PI * 1_200.0 / 48_000.0).tan();
    let k2 = k_lp * k_lp;
    let sq2 = std::f64::consts::SQRT_2;
    let inv_n = 1.0 / (1.0 + sq2 * k_lp + k2);
    abras_core::blackwell::BiquadCoeffs {
        b0: k2 * inv_n,
        b1: 2.0 * k2 * inv_n,
        b2: k2 * inv_n,
        a1: 2.0 * (k2 - 1.0) * inv_n,
        a2: (1.0 - sq2 * k_lp + k2) * inv_n,
    }
}

/// The 1024-sample dual-tone input used by the IIR parity check.
fn iir_test_signal() -> Vec<f64> {
    (0..1024)
        .map(|i| ((i as f64) * 0.08).sin() + 0.4 * ((i as f64) * 0.31).cos())
        .collect()
}

/// Sequential reference output. `ABRAS_SABOTAGE_IIR_ZERO=1|true` zeroes it, so
/// the non-silence gate is shown red in the unit test.
fn iir_sequential_reference(bq: &abras_core::blackwell::BiquadCoeffs, sig: &[f64]) -> Vec<f64> {
    if iir_zero_sabotage() {
        vec![0.0; sig.len()]
    } else {
        bq.process_sequential(sig)
    }
}

#[cfg(test)]
fn iir_zero_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_IIR_ZERO").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn iir_zero_sabotage() -> bool {
    false
}

/// A parity pass needs both implementations to match **and** the reference to be
/// non-silent: three zeroed buffers are not evidence of a filter.
fn iir_parity_gate(e_ols: f64, e_ble: f64, seq_peak: f64) -> bool {
    e_ols < 1e-13 && e_ble < 1e-13 && seq_peak > 1e-3
}

#[derive(Clone, Copy, Default)]
struct ModuleStat {
    blocks: usize,
    instrs: usize,
    fma: usize,
}

/// The module-presence gate is per-binary: the verifier binary links every
/// required module on its own, so a summed total can hide a module dropped from
/// the shipped `abras` CLI. `ABRAS_SABOTAGE_MODULE_PER_BINARY=1|true` disables
/// the per-binary clause so the unit test can be shown red.
#[cfg(test)]
fn module_per_binary_gate() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_MODULE_PER_BINARY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn module_per_binary_gate() -> bool {
    true
}

/// Whether `index` has symbol blocks in the verify binary's scan but none in the
/// shipped `abras` CLI scan.
fn module_missing_from_cli(
    per_binary: bool,
    scans: &[(&'static str, Vec<ModuleStat>)],
    index: usize,
) -> bool {
    per_binary
        && scans.iter().any(|(label, stats)| {
            *label == "abras cli" && stats.get(index).is_some_and(|s| s.blocks == 0)
        })
}

/// The crate whose generated code the module guard looks for. Its name length is the
/// mangling prefix that precedes it.
const CRATE: &str = "abras_core";

/// Rust v0 and legacy mangling both carry the crate name and the module path as
/// length-prefixed components: v0 emits `_RNvCs123_10abras_core3stn...` and legacy
/// emits `_ZN10abras_core3stn...`. The prefix length must be the crate name's actual
/// length (10, not the 9 this used to hard-code for the old 9-character crate name).
fn module_pattern(module: &str) -> String {
    format!("{}{}{}{}", CRATE.len(), CRATE, module.len(), module)
}

/// One check per required module: zero blocks is a failure, an instruction count
/// below the floor is a failure, and any FMA in the module's own symbols is a
/// failure.
fn module_guard(bins: &[(&'static str, PathBuf)]) -> Vec<Check> {
    let Some(tool) = find_objdump() else {
        return vec![skip(
            "asm",
            "module coverage",
            "no objdump available to inspect codegen",
        )];
    };
    let mut totals = vec![ModuleStat::default(); REQUIRED_MODULES.len()];
    let mut per_binary_scans: Vec<(&'static str, Vec<ModuleStat>)> = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    let mut scanned = 0usize;
    for (label, path) in bins {
        match scan_modules(&tool, path) {
            Ok(stats) => {
                scanned += 1;
                for (total, s) in totals.iter_mut().zip(stats.iter()) {
                    total.blocks += s.blocks;
                    total.instrs += s.instrs;
                    total.fma += s.fma;
                }
                per_binary_scans.push((*label, stats));
            }
            Err(e) => unreadable.push(format!("{label}: {e}")),
        }
    }
    if scanned == 0 {
        return vec![skip(
            "asm",
            "module coverage",
            format!(
                "no binary could be disassembled ({})",
                unreadable.join("; ")
            ),
        )];
    }
    let mut out = Vec::new();
    for (i, (module, floor)) in REQUIRED_MODULES.iter().enumerate() {
        let s = totals[i];
        let name = format!("module coverage: {module}");
        if s.blocks == 0 {
            out.push(fail(
                "asm",
                name,
                format!(
                    "0 symbol blocks across {scanned} scanned binaries — module missing from the build"
                ),
            ));
        } else if module_missing_from_cli(module_per_binary_gate(), &per_binary_scans, i) {
            out.push(fail(
                "asm",
                name,
                format!(
                    "module present in the verify binary but 0 symbol blocks in the shipped \
                     `abras` CLI — {module} was dropped from the production build"
                ),
            ));
        } else if s.instrs < *floor {
            out.push(fail(
                "asm",
                name,
                format!(
                    "{} block(s) but only {} instruction(s), below the {floor}-instruction floor",
                    s.blocks, s.instrs
                ),
            ));
        } else if s.fma > 0 {
            out.push(fail(
                "asm",
                name,
                format!(
                    "{} FMA instruction(s) in {module} code — bit-exactness is void",
                    s.fma
                ),
            ));
        } else {
            out.push(pass(
                "asm",
                name,
                format!(
                    "{} block(s), {} instruction(s) >= {floor}, 0 FMA",
                    s.blocks, s.instrs
                ),
            ));
        }
    }
    if !unreadable.is_empty() {
        // Not evidence either way: surface it so `--require-all` (which makes SKIP
        // fatal) still gates a binary the disassembler could not read.
        out.push(skip(
            "asm",
            "module coverage: unreadable binary",
            unreadable.join("; "),
        ));
    }
    out
}

fn scan_modules(tool: &str, path: &PathBuf) -> Result<Vec<ModuleStat>, String> {
    let o = std::process::Command::new(tool)
        .arg("-d")
        .arg("--no-show-raw-insn")
        .arg(path)
        .output()
        .map_err(|e| format!("{tool} could not read {}: {e}", path.display()))?;
    let txt = String::from_utf8_lossy(&o.stdout);
    if txt.trim().is_empty() {
        return Err(format!(
            "{tool} produced no disassembly for {}",
            path.display()
        ));
    }
    Ok(parse_module_stats(&txt))
}

/// Count module blocks, instructions and FMA mnemonics from objdump text. Split
/// out from `scan_modules` so the classification can be unit-tested against a
/// synthetic disassembly without needing a real binary.
fn parse_module_stats(txt: &str) -> Vec<ModuleStat> {
    let patterns: Vec<String> = REQUIRED_MODULES
        .iter()
        .map(|(m, _)| module_pattern(m))
        .collect();
    let mut stats = vec![ModuleStat::default(); REQUIRED_MODULES.len()];
    let mut current: Option<usize> = None;
    for line in txt.lines() {
        if let Some(sym) = symbol_header(line) {
            current = patterns.iter().position(|p| sym.contains(p.as_str()));
            if let Some(i) = current {
                stats[i].blocks += 1;
            }
            continue;
        }
        let Some(i) = current else { continue };
        if !is_instruction(line) {
            continue;
        }
        stats[i].instrs += 1;
        if FMA_MNEMONICS.iter().any(|m| mnemonic(line).starts_with(m)) {
            stats[i].fma += 1;
        }
    }
    stats
}

/// `  1194:\tmovsd ...` is an instruction line; `<sym>:` headers are handled
/// before this is called.
fn is_instruction(line: &str) -> bool {
    let t = line.trim_start();
    let Some((addr, _)) = t.split_once(':') else {
        return false;
    };
    !addr.is_empty() && addr.chars().all(|c| c.is_ascii_hexdigit())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpectFma {
    /// A DSP path that must stay unfused.
    No,
    /// The deliberate counter-example.
    Expected,
}

/// Look for fused multiply/add mnemonics inside the interesting functions.
fn scan_binary(what: &str, path: &PathBuf, want_symbols: &[&str], expect: ExpectFma) -> Check {
    let Some(tool) = find_objdump() else {
        return skip(
            "asm",
            format!("{what} disassembly"),
            "no objdump available to inspect codegen",
        );
    };
    let o = std::process::Command::new(&tool)
        .arg("-d")
        .arg("--no-show-raw-insn")
        .arg(path)
        .output();
    let Ok(o) = o else {
        return skip(
            "asm",
            format!("{what} disassembly"),
            format!("{tool} could not read {}", path.display()),
        );
    };
    let txt = String::from_utf8_lossy(&o.stdout).to_string();
    if txt.trim().is_empty() {
        return skip(
            "asm",
            format!("{what} disassembly"),
            format!("{tool} produced no disassembly for {}", path.display()),
        );
    }
    // objdump prints one block per symbol:
    //   0000000000001160 <some_module_symbol>:
    //   1160:  f2 0f 10 05 …   movsd 0x…(%rip),%xmm1
    // so a symbol boundary is any line containing `<name>`.
    let fma_mnemonics = FMA_MNEMONICS;
    let mut inside = false;
    let mut hits = 0usize;
    let mut inspected = 0usize;
    let mut insides = 0usize;
    for line in txt.lines() {
        // A symbol header is `<address> <name>:` and nothing else. Instruction lines
        // carry `<sym+off>` annotations too (rip-relative loads, call targets); treating
        // those as headers skipped exactly the FMA lines that load a constant.
        if let Some(sym) = symbol_header(line) {
            inside = want_symbols.iter().any(|w| sym.contains(w));
            if inside {
                inspected += 1;
            }
            continue;
        }
        if !inside {
            continue;
        }
        insides += 1;
        if fma_mnemonics.iter().any(|m| mnemonic(line).starts_with(m)) {
            hits += 1;
        }
    }
    if inspected == 0 {
        return skip(
            "asm",
            format!("{what} disassembly"),
            format!(
                "no symbols matching {:?} in {} (stripped?)",
                want_symbols,
                path.display()
            ),
        );
    }
    match (expect, hits) {
        (ExpectFma::No, 0) => pass(
            "asm",
            format!("{what}: no fused mul-add"),
            format!(
                "{inspected} symbol block(s), {insides} instruction(s) scanned, no FMA mnemonic"
            ),
        ),
        (ExpectFma::No, n) => fail(
            "asm",
            format!("{what}: no fused mul-add"),
            format!("{n} FMA instruction(s) inside the DSP code — bit-exactness is void"),
        ),
        (ExpectFma::Expected, n) if n > 0 => pass(
            "asm",
            format!("{what}: fma present as expected"),
            format!(
                "{n} FMA instruction(s) — this is the counter-example build, so the \
                 divergence measured against it really is fusion"
            ),
        ),
        (ExpectFma::Expected, _) => info(
            "asm",
            format!("{what}: fma expected but absent"),
            "the compiler chose not to fuse here, so any divergence it caused came from a \
             different transformation",
        ),
    }
}

/// `    1194:\tvfmadd132sd 0xe6b(%rip),...` -> `vfmadd132sd`: the first word after the
/// address. (GNU objdump separates mnemonic and operands with a space, llvm-objdump
/// with a tab, so "the last tab-separated field" is the operands for one of them.)
fn mnemonic(line: &str) -> &str {
    line.split_once(':')
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .unwrap_or("")
}

/// `0000000000001190 <some_module_symbol>:` -> `some_module_symbol`.
fn symbol_header(line: &str) -> Option<&str> {
    let (addr, rest) = line.trim_end().split_once(' ')?;
    if addr.is_empty() || !addr.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    rest.strip_prefix('<')?.strip_suffix(">:")
}

fn find_objdump() -> Option<String> {
    for t in ["objdump", "llvm-objdump", "gobjdump"] {
        if std::process::Command::new(t)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Some(t.to_string());
        }
    }
    None
}

fn with_metric(mut c: Check, m: Value) -> Check {
    c.metric = Some(m);
    c
}

/// A GPU parity arm must compare a result of the same shape as its CPU reference.
/// Zipping a short or empty result scores only the common prefix, which is how a
/// failed launch that returned nothing used to pass a "max |gpu - cpu|" gate.
#[cfg(feature = "cuda")]
fn same_shape<T>(cpu: &[Vec<T>], gpu: &[Vec<T>]) -> bool {
    cpu.len() == gpu.len() && cpu.iter().zip(gpu).all(|(c, g)| c.len() == g.len())
}

/// Independently rotate a world direction by a listener pose, matching the convention
/// `HeadTrackedRoomDecoder` documents (`g = Rz(yaw) Ry(pitch) Rx(roll)`, apparent
/// direction `g * d`). This is the reference computation for the pose-decode check and
/// is deliberately independent of `hoa::HoARotation`.
fn pose_rotated_direction(
    az_deg: f64,
    el_deg: f64,
    pose: &abras_core::tracking::Pose,
) -> (f64, f64) {
    let az = az_deg.to_radians();
    let el = el_deg.to_radians();
    let d = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
    let (sy, cy) = pose.yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pose.pitch_deg.to_radians().sin_cos();
    let (sr, cr) = pose.roll_deg.to_radians().sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
    let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
    let rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
    let mul = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| {
        let mut m = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        m
    };
    let g = mul(&rz, &mul(&ry, &rx));
    let out = [
        g[0][0] * d[0] + g[0][1] * d[1] + g[0][2] * d[2],
        g[1][0] * d[0] + g[1][1] * d[1] + g[1][2] * d[2],
        g[2][0] * d[0] + g[2][1] * d[1] + g[2][2] * d[2],
    ];
    (
        out[1].atan2(out[0]).to_degrees(),
        out[2].clamp(-1.0, 1.0).asin().to_degrees(),
    )
}

/// `acoustics`: exact 3D Helmholtz/Snowman wave-scattering reciprocity, 3D FDTD PDE
/// reciprocity, Slepian DPSS Heisenberg-Gabor optimality, Paraunitary FDN exact
/// orthogonality and lossless recirculation (against a damped control), Order-7 HOA
/// quadrature orthonormality, Bark-warped AP ripple, and the head-tracked HOA pose
/// decode reference.
pub fn acoustics() -> Vec<Check> {
    use abras_core::atmosphere::AtmosphereCfg;
    use abras_core::fft::{Complex, FftPlan, i0, kaiser_beta, slepian_dpss};
    use abras_core::hoa::{
        HOA_CH, MagLsDecoder, eval_sh_order7, kermit_canfield_warped_allpass,
        sphere_quadrature_order7,
    };
    use abras_core::plus::HeadTrackedRoomDecoder;
    use abras_core::room::{FdtdSolver3d, RoomGeometry, RoomPreset, ScatteringFdn};
    use abras_core::scattering::{SnowmanGeom, rigid_sphere_green, snowman_green};
    use abras_core::tracking::Pose;
    use std::f64::consts::PI;

    let mut out = Vec::new();

    // 1. Acoustic reciprocity of 3D Helmholtz rigid sphere & coupled Snowman head+torso (< 1e-13).
    let atmo = AtmosphereCfg::default();
    let c_air = atmo.speed_of_sound_m_s();
    let geom = SnowmanGeom::default();
    let p1 = [1.4, 0.7, 0.25];
    let p2 = [-0.6, 1.1, 0.45];
    let mut max_recip_err = 0.0_f64;
    for &f in &[300.0, 1_200.0, 3_600.0, 8_000.0] {
        let k = 2.0 * PI * f / c_air;
        let g12 = rigid_sphere_green(k, geom.head_radius_m, 0.45, 2.1, 0.35);
        let g21 = rigid_sphere_green(k, geom.head_radius_m, 2.1, 0.45, 0.35);
        let r_sphere = g12.sub(g21).norm() / g12.norm().max(1e-30);
        let s12 = snowman_green(k, geom, p1, p2);
        let s21 = snowman_green(k, geom, p2, p1);
        let r_snow = s12.sub(s21).norm() / s12.norm().max(1e-30);
        max_recip_err = max_recip_err.max(r_sphere).max(r_snow);
    }
    out.push(with_metric(
        if max_recip_err < 1e-13 {
            pass(
                "acoustics",
                "Helmholtz + Snowman acoustic reciprocity",
                format!(
                    "max |H(r1->r2)-H(r2->r1)|/|H| = {max_recip_err:.3e} (< 1e-13) at c = {c_air:.3} m/s"
                ),
            )
        } else {
            fail(
                "acoustics",
                "Helmholtz + Snowman acoustic reciprocity",
                format!("reciprocity error {max_recip_err:.3e} >= 1e-13"),
            )
        },
        json!({ "max_rel_err": max_recip_err, "speed_of_sound_m_s": c_air }),
    ));

    // 2. 3D Wave-Equation FDTD PDE reciprocity (< 1e-13).
    let room = RoomGeometry::from_preset(RoomPreset::ControlRoom);
    let fdtd = FdtdSolver3d::new(&room, c_air, 0.35);
    let va = fdtd.coord_to_voxel([1.5, 1.4, 1.2]);
    let vb = fdtd.coord_to_voxel([3.9, 3.2, 1.5]);
    let p_ab = &fdtd.simulate(va, &[vb], 90)[0];
    let p_ba = &fdtd.simulate(vb, &[va], 90)[0];
    let max_fdtd_err = p_ab
        .iter()
        .zip(p_ba.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let peak_fdtd = p_ab.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    out.push(with_metric(
        if peak_fdtd > 1e-5 && max_fdtd_err < 1e-13 {
            pass(
                "acoustics",
                "3D FDTD PDE acoustic reciprocity",
                format!(
                    "max |p(a->b)-p(b->a)| = {max_fdtd_err:.3e} (< 1e-13), peak = {peak_fdtd:.3e}"
                ),
            )
        } else {
            fail(
                "acoustics",
                "3D FDTD PDE acoustic reciprocity",
                format!("FDTD reciprocity error {max_fdtd_err:.3e}, peak {peak_fdtd:.3e}"),
            )
        },
        json!({ "max_abs_err": max_fdtd_err, "peak": peak_fdtd }),
    ));

    // 3. Exact Slepian DPSS Heisenberg-Gabor energy concentration beats Kaiser.
    let n_win = 128usize;
    let nw = 4.0_f64;
    let dp = slepian_dpss(n_win, nw);
    let beta = kaiser_beta(96.0);
    let i0b = i0(beta);
    let mut kw: Vec<f64> = (0..n_win)
        .map(|i| {
            let r = 2.0 * (i as f64) / ((n_win - 1) as f64) - 1.0;
            i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect();
    let kn = kw.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut kw {
        *v /= kn;
    }
    let n_fft = 4096usize;
    let plan = FftPlan::new(n_fft);
    let mut scr = vec![Complex::ZERO; n_fft];
    let mut pad = vec![0.0_f64; n_fft];
    let mut bins = vec![Complex::ZERO; n_fft / 2 + 1];
    let w_cut = nw / (n_win as f64);
    let k_cut = (w_cut * (n_fft as f64)).round() as usize;
    let band_leak =
        |w: &[f64], pad: &mut [f64], scr: &mut [Complex], bins: &mut [Complex]| -> f64 {
            pad.fill(0.0);
            pad[..w.len()].copy_from_slice(w);
            plan.rfft(pad, scr, bins);
            let mut tot = bins[0].norm_sq() + bins[n_fft / 2].norm_sq();
            let mut out_e = bins[n_fft / 2].norm_sq();
            for (k, c) in bins.iter().enumerate().take(n_fft / 2).skip(1) {
                let e = 2.0 * c.norm_sq();
                tot += e;
                if k > k_cut {
                    out_e += e;
                }
            }
            out_e / tot.max(1e-30)
        };
    let leak_slep = band_leak(&dp, &mut pad, &mut scr, &mut bins);
    let leak_kais = band_leak(&kw, &mut pad, &mut scr, &mut bins);
    out.push(with_metric(
        if leak_slep < leak_kais && leak_slep < 1e-9 {
            pass(
                "acoustics",
                "Slepian DPSS Heisenberg optimality",
                format!(
                    "out-of-band leakage Slepian={leak_slep:.3e} < Kaiser={leak_kais:.3e} (NW={nw})"
                ),
            )
        } else {
            fail(
                "acoustics",
                "Slepian DPSS Heisenberg optimality",
                format!("Slepian leakage {leak_slep:.3e} did not beat Kaiser {leak_kais:.3e}"),
            )
        },
        json!({ "slepian_leakage": leak_slep, "kaiser_leakage": leak_kais }),
    ));

    // 4. Paraunitary Scattering FDN exact orthogonality (M^T M == I) and lossless
    //    recirculation. The delay-line state is private to `abras-core`, so the
    //    public-API observable is `tick`'s readout: on the documented lossless
    //    prototype (`RT60 = inf` -> `g_line == 1`, no damping) the recirculating
    //    readout power must stay flat, while a strongly damped control
    //    (`RT60 = 0.05 s`) must decay — otherwise the measurement could not see
    //    loss at all. (The previous version passed `1e12`, which the constructor
    //    clamps to a lossy `T60 = 5 s`, and asserted only `energy > 0`, so the
    //    "lossless" claim was never measured.)
    let m = ScatteringFdn::paraunitary_matrix();
    let mut max_orth_err = 0.0_f64;
    for i in 0..8 {
        for j in 0..8 {
            let mut dot = 0.0_f64;
            for row in &m {
                dot += row[i] * row[j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_orth_err = max_orth_err.max((dot - target).abs());
        }
    }
    // Readout energy in three windows of a 20 000-tick (0.417 s) run: early (the
    // impulse is still spreading through the delay lines), mid and late (steady
    // recirculation). Windows, not totals: a constant readout projection is not
    // guaranteed, but its power is stationary once the state has mixed.
    let readout_windows = |fdn: &mut ScatteringFdn| -> [f64; 3] {
        let mut inp = [0.0_f64; 8];
        inp[0] = 1.0;
        let mut w = [0.0_f64; 3];
        for step in 0..20_000usize {
            let y = fdn.tick(if step == 0 { inp } else { [0.0; 8] });
            let e: f64 = y.iter().map(|v| v * v).sum();
            if step < 2_000 {
                w[0] += e;
            } else if (4_000..6_000).contains(&step) {
                w[1] += e;
            } else if step >= 18_000 {
                w[2] += e;
            }
        }
        w
    };
    let [lossless_early, lossless_mid, lossless_late] = readout_windows(&mut ScatteringFdn::new(
        48_000,
        f64::INFINITY,
        f64::INFINITY,
    ));
    let lossless_ratio = lossless_late / lossless_mid.max(f64::MIN_POSITIVE);
    let [damped_early, _damped_mid, damped_late] =
        readout_windows(&mut ScatteringFdn::new(48_000, 0.05, 0.05));
    let damped_ratio = damped_late / damped_early.max(f64::MIN_POSITIVE);
    let lossless_ok =
        lossless_mid > 1e-3 && lossless_early.is_finite() && (lossless_ratio - 1.0).abs() < 0.05;
    let damped_ok = damped_early > 1e-3 && damped_ratio < 0.01;
    out.push(with_metric(
        if max_orth_err < 1e-13 && lossless_ok && damped_ok {
            pass(
                "acoustics",
                "Paraunitary FDN exact orthogonality & lossless recirculation",
                format!(
                    "max |M^T M - I| = {max_orth_err:.3e} (< 1e-13), lossless readout \
                     late/mid = {lossless_ratio:.4} (|r-1| < 0.05), damped control \
                     (T60=0.05 s) late/early = {damped_ratio:.3e} (< 0.01)"
                ),
            )
        } else {
            fail(
                "acoustics",
                "Paraunitary FDN exact orthogonality & lossless recirculation",
                format!(
                    "FDN orthogonality err {max_orth_err:.3e}, lossless late/mid \
                     {lossless_ratio:.4} (mid {lossless_mid:.3e}), damped late/early \
                     {damped_ratio:.3e} (early {damped_early:.3e})"
                ),
            )
        },
        json!({
            "max_orth_err": max_orth_err,
            "lossless_early_energy": lossless_early,
            "lossless_mid_energy": lossless_mid,
            "lossless_late_energy": lossless_late,
            "lossless_late_over_mid": lossless_ratio,
            "damped_early_energy": damped_early,
            "damped_late_energy": damped_late,
            "damped_late_over_early": damped_ratio,
        }),
    ));

    // 5. Order-7 HOA (64 SH) Gauss-Legendre spherical quadrature orthonormality.
    let nodes = sphere_quadrature_order7();
    let mut max_gram_err = 0.0_f64;
    let ys: Vec<[f64; HOA_CH]> = nodes
        .iter()
        .map(|nd| eval_sh_order7(nd.az_rad, nd.el_rad))
        .collect();
    for i in 0..HOA_CH {
        for j in 0..HOA_CH {
            let mut g = 0.0_f64;
            for (k, nd) in nodes.iter().enumerate() {
                g += nd.weight * ys[k][i] * ys[k][j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_gram_err = max_gram_err.max((g - target).abs());
        }
    }
    out.push(with_metric(
        if max_gram_err < 1e-13 {
            pass(
                "acoustics",
                "Order-7 HOA SH quadrature orthonormality",
                format!(
                    "64x64 Gram max error = {max_gram_err:.3e} (< 1e-13) on {} Gauss-Legendre nodes",
                    nodes.len()
                ),
            )
        } else {
            fail(
                "acoustics",
                "Order-7 HOA SH quadrature orthonormality",
                format!("64x64 Gram error {max_gram_err:.3e} >= 1e-13"),
            )
        },
        json!({ "max_gram_err": max_gram_err, "nodes": nodes.len() }),
    ));

    // 6. Kermit-Canfield & Abel Bark-warped all-pass 0.000000 dB magnitude ripple.
    let freqs: Vec<f64> = (0..513).map(|k| k as f64 * 48_000.0 / 1024.0).collect();
    let ap_l = kermit_canfield_warped_allpass(&freqs, 48_000.0, 1.0);
    let max_ap_ripple = ap_l
        .iter()
        .map(|c| (c.norm() - 1.0).abs())
        .fold(0.0_f64, f64::max);
    out.push(with_metric(
        if max_ap_ripple < 1e-13 {
            pass(
                "acoustics",
                "Bark-warped all-pass zero-ripple",
                format!("max ||H(f)| - 1| = {max_ap_ripple:.3e} (< 1e-13)"),
            )
        } else {
            fail(
                "acoustics",
                "Bark-warped all-pass zero-ripple",
                format!("all-pass magnitude ripple {max_ap_ripple:.3e} >= 1e-13"),
            )
        },
        json!({ "max_ripple": max_ap_ripple }),
    ));

    // 7. Head-tracked HOA pose decode (verification-only reference, design §I-5):
    //    ZERO reproduces the unrotated decode, a nonzero pose equals the fixed decoder
    //    at the independently rotated direction, and a second pose moves the ears.
    let ht_n_fft = 4_096usize;
    let ht_freqs: Vec<f64> = (0..ht_n_fft / 2 + 1)
        .map(|k| k as f64 * 48_000.0 / ht_n_fft as f64)
        .collect();
    let ht_decoder = MagLsDecoder::build(&ht_freqs, SnowmanGeom::default(), 2.0, c_air, true, 0.35);
    let mut stage = HeadTrackedRoomDecoder::new(ht_decoder);
    let (src_az, src_el) = (30.0_f64, 10.0_f64);
    let source = eval_sh_order7(src_az.to_radians(), src_el.to_radians());
    let max_abs = |a: &[Complex], b: &[Complex]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
            .fold(0.0_f64, f64::max)
    };
    let (id_l, id_r) = stage.decode_zone(&source);
    let (ref_l, ref_r) = stage.decoder().decode_sh_spectrum(&source);
    let identity_diff = max_abs(&id_l, &ref_l).max(max_abs(&id_r, &ref_r));
    let pose = Pose {
        x_cm: 0.0,
        y_cm: 0.0,
        z_cm: 0.0,
        yaw_deg: 45.0,
        pitch_deg: -20.0,
        roll_deg: 10.0,
    };
    stage.set_pose(pose);
    let (got_l, got_r) = stage.decode_zone(&source);
    let (az2, el2) = pose_rotated_direction(src_az, src_el, &pose);
    let (want_l, want_r) = stage.decoder().decode_direction(az2, el2);
    let pose_diff = max_abs(&got_l, &want_l).max(max_abs(&got_r, &want_r));
    let first_energy: f64 = got_l.iter().chain(got_r.iter()).map(|c| c.norm_sq()).sum();
    stage.set_pose(Pose {
        yaw_deg: -60.0,
        ..pose
    });
    let (other_l, other_r) = stage.decode_zone(&source);
    let second_energy: f64 = other_l
        .iter()
        .chain(other_r.iter())
        .map(|c| c.norm_sq())
        .sum();
    let energy_delta = (second_energy - first_energy).abs();
    out.push(with_metric(
        if identity_diff < 1e-12 && pose_diff < 1e-9 && energy_delta > 1e-3 {
            pass(
                "acoustics",
                "Head-tracked HOA pose decode",
                format!(
                    "ZERO |d| = {identity_diff:.3e}, pose |d| = {pose_diff:.3e} (< 1e-9) at \
                     az' = {az2:.2} el' = {el2:.2}, pose-change energy = {energy_delta:.3e} (> 1e-3)"
                ),
            )
        } else {
            fail(
                "acoustics",
                "Head-tracked HOA pose decode",
                format!(
                    "HEAD-DECODER identity {identity_diff:.3e}, pose {pose_diff:.3e}, \
                     energy {energy_delta:.3e}: rotated decode does not follow the pose"
                ),
            )
        },
        json!({
            "identity_max_abs": identity_diff,
            "pose_max_abs": pose_diff,
            "rotated_az_deg": az2,
            "rotated_el_deg": el2,
            "energy_delta": energy_delta,
            "pose": {
                "yaw_deg": pose.yaw_deg,
                "pitch_deg": pose.pitch_deg,
                "roll_deg": pose.roll_deg,
            },
        }),
    ));

    out
}

/// `cochlea`: Zilany-Bruce-Carney biophysical auditory-nerve neurogram NSIM,
/// Baumgartner-Majdak Bayesian Auditory Externalization, and BALD personalization over
/// three anatomy scalars.
pub fn cochlea() -> Vec<Check> {
    use abras_core::cochlea::{
        AnatomyParams, PersonalizationSession, baumgartner_majdak_externalization,
        compute_neurogram, nsim,
    };
    use abras_core::plus::{KernelBank, PhysicsEngine, PlusCfg, PlusProfile};
    use abras_core::room::RoomPreset;
    use std::f64::consts::PI;

    let mut out = Vec::new();
    let fs = 48_000u32;
    const SLOT_FL: usize = 0;

    // 1. Zilany-Bruce-Carney biophysical neurogram NSIM unity & distortion sensitivity.
    let n = 4800usize;
    let mut clean = vec![0.0_f64; n];
    let mut clipped = vec![0.0_f64; n];
    for i in 0..n {
        let t = (i as f64) / (fs as f64);
        let s = 0.25 * (2.0 * PI * 440.0 * t).sin()
            + 0.18 * (2.0 * PI * 1_650.0 * t).sin()
            + 0.12 * (2.0 * PI * 4_200.0 * t).sin();
        clean[i] = s;
        clipped[i] = (s * 4.0).tanh() * 0.25 - 0.12 * (2.0 * PI * 4_200.0 * t).sin();
    }
    let ng_clean = compute_neurogram(&clean, fs, 24);
    let ng_same = compute_neurogram(&clean, fs, 24);
    let ng_clip = compute_neurogram(&clipped, fs, 24);
    let s_same = nsim(&ng_clean, &ng_same);
    let s_clip = nsim(&ng_clean, &ng_clip);
    out.push(with_metric(
        if (s_same - 1.0).abs() < 1e-12 && s_clip < 0.92 {
            pass(
                "cochlea",
                "Zilany-Bruce-Carney neurogram NSIM",
                format!("NSIM(ref,ref)={s_same:.6}, NSIM(ref,distorted)={s_clip:.4} (< 0.92)"),
            )
        } else {
            fail(
                "cochlea",
                "Zilany-Bruce-Carney neurogram NSIM",
                format!("NSIM unity={s_same:.6}, distorted={s_clip:.4}"),
            )
        },
        json!({ "nsim_same": s_same, "nsim_distorted": s_clip }),
    ));

    // 2. Baumgartner-Majdak Externalization: the model's own externalized DTF template
    // must sit at the top of the Eq. 10 scale while a dry in-head diotic impulse scores
    // low. The production tiers are reported as metrics; the paper's model predicts cue
    // match against a listener template, not a monotone room-tier ordering.
    let bank_pure = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Pure), fs);
    let bank_studio = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), fs);
    let mut ctrl_cfg = PlusCfg::from_profile(PlusProfile::Studio);
    ctrl_cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
    ctrl_cfg.room_preset = RoomPreset::ControlRoom;
    ctrl_cfg.use_slepian_tail = true;
    ctrl_cfg.use_fdn_velvet = true;
    let bank_ctrl = KernelBank::synthesize(ctrl_cfg, fs);

    let (tpl_l, tpl_r) =
        abras_core::externalization::externalization_template_ir(4096, fs as f64, 30.0);
    let e_tpl = baumgartner_majdak_externalization(&tpl_l, &tpl_r, fs);
    let mut dry_l = vec![0.0_f64; 4096];
    let mut dry_r = vec![0.0_f64; 4096];
    dry_l[240] = 1.0;
    dry_r[240] = 1.0;
    let e_dry = baumgartner_majdak_externalization(&dry_l, &dry_r, fs);

    let e_pure =
        baumgartner_majdak_externalization(&bank_pure.ir_l[SLOT_FL], &bank_pure.ir_r[SLOT_FL], fs);
    let e_studio = baumgartner_majdak_externalization(
        &bank_studio.ir_l[SLOT_FL],
        &bank_studio.ir_r[SLOT_FL],
        fs,
    );
    let e_ctrl =
        baumgartner_majdak_externalization(&bank_ctrl.ir_l[SLOT_FL], &bank_ctrl.ir_r[SLOT_FL], fs);

    out.push(with_metric(
        if externalization_gate_passes(e_tpl.score, e_dry.score) {
            pass(
                "cochlea",
                "Baumgartner-Majdak Bayesian externalization",
                format!(
                    "E(template)={:.3} > E(dry in-head)={:.3}; tiers Pure={:.3}, Studio={:.3}, 3D ControlRoom={:.3}",
                    e_tpl.score, e_dry.score, e_pure.score, e_studio.score, e_ctrl.score
                ),
            )
        } else {
            fail(
                "cochlea",
                "Baumgartner-Majdak Bayesian externalization",
                format!(
                    "expected template ({:.3}) > 0.90 and dry ({:.3}) < {:.2} by {EXT_TEMPLATE_MARGIN:.2}",
                    e_tpl.score,
                    e_dry.score,
                    externalization_dry_gate()
                ),
            )
        },
        json!({
            "template": e_tpl.score,
            "dry_in_head": e_dry.score,
            "pure": e_pure.score,
            "studio": e_studio.score,
            "control_room": e_ctrl.score,
        }),
    ));

    // 3. BALD personalization over 3 anatomy scalars: convergence in 12 clicks with an
    // independent L1 oracle that does not share the session's likelihood geometry.
    let truth = AnatomyParams {
        head_radius_m: 0.093,
        torso_height_m: 0.29,
        pinna_shelf_db: 1.25,
    };
    let mut sess = PersonalizationSession::new();
    let h0 = sess.entropy_bits();
    for _ in 0..12 {
        let (a, b) = sess.pair_params();
        let err = |x: AnatomyParams| -> f64 {
            (x.head_radius_m - truth.head_radius_m).abs() / 0.010
                + (x.torso_height_m - truth.torso_height_m).abs() / 0.045
                + 0.5 * (x.pinna_shelf_db - truth.pinna_shelf_db).abs() / 1.8
        };
        sess.record_choice(err(a) < err(b));
    }
    let h12 = sess.entropy_bits();
    let est = sess.posterior_mean();
    let ok_p = h12 < h0 * 0.45
        && (est.head_radius_m - truth.head_radius_m).abs() < 0.005
        && (est.torso_height_m - truth.torso_height_m).abs() < 0.025
        && (est.pinna_shelf_db - truth.pinna_shelf_db).abs() < 0.8;
    out.push(with_metric(
        if ok_p {
            pass(
                "cochlea",
                "BALD personalization over 3 anatomy scalars (12 clicks)",
                format!(
                    "entropy {h0:.2} -> {h12:.2} bits; head={:.4}m torso={:.3}m pinna={:+.2}dB",
                    est.head_radius_m, est.torso_height_m, est.pinna_shelf_db
                ),
            )
        } else {
            fail(
                "cochlea",
                "BALD personalization over 3 anatomy scalars (12 clicks)",
                format!(
                    "did not converge: H {h0:.2}->{h12:.2}, est=({:.4}, {:.3}, {:+.2})",
                    est.head_radius_m, est.torso_height_m, est.pinna_shelf_db
                ),
            )
        },
        json!({
            "h0_bits": h0,
            "h12_bits": h12,
            "est_head_m": est.head_radius_m,
            "est_torso_m": est.torso_height_m,
            "est_pinna_db": est.pinna_shelf_db,
        }),
    ));

    out
}

// ---------------------------------------------------------------------------
// localization: Barumerli observer + li2020 externalization, on a synthetic set
// ---------------------------------------------------------------------------

/// Sample rate of the synthetic binaural set.
const LOCALIZATION_FS_HZ: f64 = 48_000.0;
/// HRIR length in samples (512 taps = 10.7 ms at 48 kHz).
const LOCALIZATION_IR_TAPS: usize = 512;
/// Source distance of the snowman HRTF synthesis, m.
const LOCALIZATION_DISTANCE_M: f64 = 2.0;
/// Speed of sound used by the snowman model, m/s.
const LOCALIZATION_SPEED_OF_SOUND_M_S: f64 = 343.0;
/// Lateral angles of the template grid, degrees (left positive). The set is
/// symmetric about zero so the odd-symmetry assertion has a mirror for every row.
const LOCALIZATION_LATERALS_DEG: [f64; 11] = [
    -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0,
];
/// Polar angles of the template grid, degrees (0 front, 90 top, 270 bottom).
///
/// The snowman is rotationally symmetric about the vertical axis, so a polar
/// angle `phi` and `180 - phi` produce the same two-ear response (verified by
/// [`localization_duplicate_rows`]): the full 0..315 step-45 ring would put
/// bit-identical cue rows into the template set and make exact MAP recovery
/// unsatisfiable. The front half keeps five of the eight specified angles and
/// every template row cue-distinct.
const LOCALIZATION_POLARS_DEG: [f64; 5] = [0.0, 45.0, 90.0, 270.0, 315.0];

/// The synthetic set shared by checks 1-4.
struct LocalizationInput {
    features: abras_core::localization::SpatialFeatures,
}

/// Circularly delay an impulse response so the normalised HRTF's advanced
/// near-ear path (a negative delay) lands inside the buffer, exactly as
/// `externalization::externalization_template_ir` does for its template pair.
fn localization_circular_delay(signal: &[f64], shift: usize) -> Vec<f64> {
    let n = signal.len();
    let mut out = vec![0.0; n];
    for (i, &value) in signal.iter().enumerate() {
        out[(i + shift) % n] = value;
    }
    out
}

/// Synthesise the snowman HRIR set and run the production feature extraction.
///
/// `reverse_lateral` is the sabotage switch of the feature check: it keeps the
/// nominal lateral labels in the checks but synthesises the grid with the sign
/// of every lateral flipped, so the measured ITD decreases where the check
/// requires it to increase.
fn localization_input(reverse_lateral: bool) -> Result<LocalizationInput, String> {
    use abras_core::fft::{Complex, irfft};
    use abras_core::localization::{
        BinauralHrirSet, FeatureConfig, SpatialFeatures, spherical_elevation_deg,
        unit_from_interaural_polar,
    };
    use abras_core::scattering::{SnowmanGeom, snowman_hrtf};

    let geom = SnowmanGeom::default();
    let n_bins = LOCALIZATION_IR_TAPS / 2 + 1;
    let shift = (0.002 * LOCALIZATION_FS_HZ).round() as usize;
    let n_lat = LOCALIZATION_LATERALS_DEG.len();
    let n_pol = LOCALIZATION_POLARS_DEG.len();
    let mut directions = Vec::with_capacity(n_lat * n_pol);
    let mut left = Vec::with_capacity(n_lat * n_pol);
    let mut right = Vec::with_capacity(n_lat * n_pol);
    for &nominal in &LOCALIZATION_LATERALS_DEG {
        let lateral = if reverse_lateral { -nominal } else { nominal };
        for &polar in &LOCALIZATION_POLARS_DEG {
            let direction = unit_from_interaural_polar(lateral, polar);
            directions.push(direction);
            // Snowman spherical angles from the interaural-polar direction.
            let az_deg = direction[1].atan2(direction[0]).to_degrees();
            let el_deg = spherical_elevation_deg(direction);
            let mut bins_l = vec![Complex::ZERO; n_bins];
            let mut bins_r = vec![Complex::ZERO; n_bins];
            for k in 0..n_bins {
                let f_hz = k as f64 * LOCALIZATION_FS_HZ / LOCALIZATION_IR_TAPS as f64;
                bins_l[k] = snowman_hrtf(
                    f_hz,
                    geom,
                    az_deg,
                    el_deg,
                    LOCALIZATION_DISTANCE_M,
                    1.0,
                    LOCALIZATION_SPEED_OF_SOUND_M_S,
                    true,
                );
                bins_r[k] = snowman_hrtf(
                    f_hz,
                    geom,
                    az_deg,
                    el_deg,
                    LOCALIZATION_DISTANCE_M,
                    -1.0,
                    LOCALIZATION_SPEED_OF_SOUND_M_S,
                    true,
                );
            }
            left.push(localization_circular_delay(&irfft(&bins_l), shift));
            right.push(localization_circular_delay(&irfft(&bins_r), shift));
        }
    }
    let hrirs = BinauralHrirSet::new(LOCALIZATION_FS_HZ, directions, left, right)
        .map_err(|error| error.to_string())?;
    let features = SpatialFeatures::from_hrirs(&hrirs, &FeatureConfig::default())
        .map_err(|error| error.to_string())?;
    Ok(LocalizationInput { features })
}

/// Row-permuted copy of a cue set (`F'[i] = F[(i + shift) % n]`), used as the
/// sabotaged template set of the MAP check.
fn localization_shifted_features(
    features: &abras_core::localization::SpatialFeatures,
    shift: usize,
) -> Result<abras_core::localization::SpatialFeatures, String> {
    use abras_core::localization::SpatialFeatures;

    let n = features.n_directions();
    let mut itd = Vec::with_capacity(n);
    let mut ild = Vec::with_capacity(n);
    let mut monaural = Vec::with_capacity(n);
    for i in 0..n {
        let source = (i + shift) % n;
        itd.push(features.itd()[source]);
        ild.push(features.ild_db()[source]);
        monaural.push(features.row(source)[2..].to_vec());
    }
    SpatialFeatures::from_cues(
        features.directions().to_vec(),
        itd,
        ild,
        monaural,
        features.cue(),
    )
    .map_err(|error| error.to_string())
}

/// Number of template row pairs whose cue vectors agree to `tolerance`.
fn localization_duplicate_rows(
    features: &abras_core::localization::SpatialFeatures,
    tolerance: f64,
) -> usize {
    let n = features.n_directions();
    let mut duplicates = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let max_diff = features
                .row(i)
                .iter()
                .zip(features.row(j))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if max_diff <= tolerance {
                duplicates += 1;
            }
        }
    }
    duplicates
}

fn localization_model(
    features: &abras_core::localization::SpatialFeatures,
) -> Result<abras_core::localization::LocalizationModel, String> {
    use abras_core::localization::{LocalizationModel, ModelParameters, Prior};

    let parameters = ModelParameters::barumerli2023_nh16_gp();
    LocalizationModel::new(
        features.clone(),
        parameters,
        Prior::from_parameters(&parameters),
    )
    .map_err(|error| error.to_string())
}

/// Check 1: the production cue front end on the snowman grid.
fn localization_feature_check(input: &LocalizationInput) -> Check {
    let features = &input.features;
    let n_lat = LOCALIZATION_LATERALS_DEG.len();
    let n_pol = LOCALIZATION_POLARS_DEG.len();
    let mut max_step = f64::NEG_INFINITY;
    let mut symmetry_error = 0.0_f64;
    let mut zero_itd = 0.0_f64;
    let mut left_edge_ild = f64::INFINITY;
    let mut right_edge_ild = f64::NEG_INFINITY;
    let mut finite = true;
    for polar in 0..n_pol {
        for lat in 0..n_lat {
            let index = lat * n_pol + polar;
            let mirror = (n_lat - 1 - lat) * n_pol + polar;
            let itd = features.itd()[index];
            let ild = features.ild_db()[index];
            finite &= itd.is_finite() && ild.is_finite();
            symmetry_error = symmetry_error
                .max((features.itd()[mirror] + itd).abs())
                .max((features.ild_db()[mirror] + ild).abs());
            if lat + 1 < n_lat {
                // Every step must be negative: the production envelope lag is
                // negative when the left ear leads, so a left-positive lateral
                // sweep gives strictly decreasing warped ITD.
                max_step = max_step.max(features.itd()[(lat + 1) * n_pol + polar] - itd);
            }
            if lat == n_lat / 2 {
                zero_itd = zero_itd.max(itd.abs());
            }
            if lat == n_lat - 1 {
                left_edge_ild = left_edge_ild.min(ild);
            }
            if lat == 0 {
                right_edge_ild = right_edge_ild.max(ild);
            }
        }
    }
    let ok = finite
        && max_step < 0.0
        && symmetry_error < 1e-9
        && zero_itd < 1e-6
        && left_edge_ild > 0.0
        && right_edge_ild < 0.0;
    let detail = format!(
        "ITD max lateral step {max_step:.3} (strictly decreasing; negative lag = left ear \
         leads), odd-symmetry error {symmetry_error:.2e}, |ITD(0)| {zero_itd:.2e}; ILD at \
         +75 deg min {left_edge_ild:+.2} dB and at -75 deg max {right_edge_ild:+.2} dB over \
         {n_pol} polars"
    );
    with_metric(
        if ok {
            pass(
                "localization",
                "snowman-grid ITD/ILD feature extraction",
                detail,
            )
        } else {
            fail(
                "localization",
                "snowman-grid ITD/ILD feature extraction",
                detail,
            )
        },
        json!({
            "itd_max_step": max_step,
            "odd_symmetry_error": symmetry_error,
            "itd_at_zero_lateral": zero_itd,
            "ild_left_edge_db": left_edge_ild,
            "ild_right_edge_db": right_edge_ild,
            "n_directions": features.n_directions(),
        }),
    )
}

/// Check 2: the posterior's MAP recovers the template rows exactly.
fn localization_map_check(input: &LocalizationInput, shuffle: bool) -> Check {
    use abras_core::localization::{LocalizationModel, ModelParameters, Prior};

    let features = &input.features;
    let template_features = if shuffle {
        match localization_shifted_features(features, 1) {
            Ok(shifted) => shifted,
            Err(error) => {
                return fail(
                    "localization",
                    "exact MAP recovery of the snowman templates",
                    error,
                );
            }
        }
    } else {
        features.clone()
    };
    let parameters = ModelParameters::barumerli2023_nh16_gp();
    // Exact recovery is a property of the likelihood. The production horizontal
    // prior deliberately pulls high-elevation percepts toward the horizon (13 of
    // these 55 templates map frontal under it), so the identity gate uses the
    // flat prior; the simulation and fit checks keep the production prior.
    let model = match LocalizationModel::new(template_features, parameters, Prior::Uniform) {
        Ok(model) => model,
        Err(error) => {
            return fail(
                "localization",
                "exact MAP recovery of the snowman templates",
                error.to_string(),
            );
        }
    };
    let n = features.n_directions();
    let mut posterior = vec![0.0_f64; n];
    let mut identity_mismatches = 0usize;
    let mut argmax_mismatches = 0usize;
    let mut finite = true;
    let mut max_probability_error = 0.0_f64;
    for i in 0..n {
        let row = features.row(i);
        let map = match model.map_index(row) {
            Ok(map) => map,
            Err(error) => {
                return fail(
                    "localization",
                    "exact MAP recovery of the snowman templates",
                    error.to_string(),
                );
            }
        };
        if map != i {
            identity_mismatches += 1;
        }
        if let Err(error) = model.log_posterior(row, &mut posterior) {
            return fail(
                "localization",
                "exact MAP recovery of the snowman templates",
                error.to_string(),
            );
        }
        finite &= posterior.iter().all(|value| value.is_finite());
        let probability: f64 = posterior.iter().map(|value| value.exp()).sum();
        max_probability_error = max_probability_error.max((probability - 1.0).abs());
        let argmax = posterior
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .unwrap_or(0);
        if argmax != map {
            argmax_mismatches += 1;
        }
    }
    let duplicates = localization_duplicate_rows(features, 1e-9);
    let ok = identity_mismatches == 0
        && argmax_mismatches == 0
        && finite
        && max_probability_error <= 1e-12
        && duplicates == 0;
    let detail = format!(
        "flat prior: map_index(row(i)) == i for {identity_ok}/{n} rows, argmax(posterior) \
         == map_index for {argmax_ok}/{n}, |sum(exp(log_posterior)) - 1| <= \
         {max_probability_error:.2e}, duplicate template rows {duplicates}",
        identity_ok = n - identity_mismatches,
        argmax_ok = n - argmax_mismatches,
    );
    with_metric(
        if ok {
            pass(
                "localization",
                "exact MAP recovery of the snowman templates",
                detail,
            )
        } else {
            fail(
                "localization",
                "exact MAP recovery of the snowman templates",
                detail,
            )
        },
        json!({
            "n_directions": n,
            "identity_mismatches": identity_mismatches,
            "argmax_mismatches": argmax_mismatches,
            "max_probability_error": max_probability_error,
            "duplicate_rows": duplicates,
        }),
    )
}

/// Median of per-pair angular errors.
fn localization_median_error(mut errors: Vec<f64>) -> f64 {
    errors.sort_by(f64::total_cmp);
    let n = errors.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        errors[n / 2]
    } else {
        0.5 * (errors[n / 2 - 1] + errors[n / 2])
    }
}

/// The quadrant-error clause: the metric must be defined for **both** pairings
/// (`None` means no response fell inside |lateral| <= 30 deg, so no measurement
/// exists) and the true pairing must not exceed the control.
fn quadrant_gate(true_pct: Option<f64>, control_pct: Option<f64>) -> bool {
    matches!((true_pct, control_pct), (Some(true_pct), Some(control_pct)) if true_pct <= control_pct)
}

/// Check 3: simulated localisation beats the shuffled control.
fn localization_simulation_check(input: &LocalizationInput, identity_control: bool) -> Check {
    use abras_core::localization::{angular_distance_deg, quadrant_error_percent};

    let features = &input.features;
    let model = match localization_model(features) {
        Ok(model) => model,
        Err(error) => {
            return fail(
                "localization",
                "observer simulation vs shuffled control",
                error,
            );
        }
    };
    let first = match model.simulate(features, 3, true, 7) {
        Ok(responses) => responses,
        Err(error) => {
            return fail(
                "localization",
                "observer simulation vs shuffled control",
                error.to_string(),
            );
        }
    };
    let second = match model.simulate(features, 3, true, 7) {
        Ok(responses) => responses,
        Err(error) => {
            return fail(
                "localization",
                "observer simulation vs shuffled control",
                error.to_string(),
            );
        }
    };
    let deterministic = first == second;
    let n = features.n_directions();
    let targets = features.directions();
    let true_targets: Vec<[f64; 3]> = first
        .iter()
        .map(|response| targets[response.target_index])
        .collect();
    let responses: Vec<[f64; 3]> = first.iter().map(|response| response.response).collect();
    // The shuffled control pairs each response with the target half a grid away
    // (an intrinsic permutation), not the adjacent target: adjacent templates can
    // be only 15-45 deg apart, which makes the 0.5x discrimination gate a
    // near-tie (measured: next-target control 36.3 deg vs true 18.6 deg).
    let control_targets: Vec<[f64; 3]> = first
        .iter()
        .map(|response| {
            let index = if identity_control {
                response.target_index
            } else {
                (response.target_index + n / 2) % n
            };
            targets[index]
        })
        .collect();
    let true_errors: Vec<f64> = true_targets
        .iter()
        .zip(responses.iter())
        .map(|(target, response)| angular_distance_deg(*target, *response))
        .collect();
    let control_errors: Vec<f64> = control_targets
        .iter()
        .zip(responses.iter())
        .map(|(target, response)| angular_distance_deg(*target, *response))
        .collect();
    let median_true = localization_median_error(true_errors);
    let median_control = localization_median_error(control_errors);
    let quadrant_true = quadrant_error_percent(&true_targets, &responses);
    let quadrant_control = quadrant_error_percent(&control_targets, &responses);
    let ok = deterministic
        && median_true <= 0.5 * median_control
        && quadrant_gate(quadrant_true, quadrant_control);
    let detail = match (quadrant_true, quadrant_control) {
        (Some(true_pct), Some(control_pct)) => format!(
            "median true error {median_true:.2} deg <= 0.5 x control {median_control:.2} deg; \
             quadrant error true {true_pct:.1}% <= control {control_pct:.1}%; \
             same-seed determinism {deterministic}"
        ),
        _ => format!(
            "quadrant error undefined: no response with |lateral| <= 30 deg (true={quadrant_true:?}, \
             control={quadrant_control:?}); median true error {median_true:.2} deg vs control \
             {median_control:.2} deg; same-seed determinism {deterministic}"
        ),
    };
    with_metric(
        if ok {
            pass(
                "localization",
                "observer simulation vs shuffled control",
                detail,
            )
        } else {
            fail(
                "localization",
                "observer simulation vs shuffled control",
                detail,
            )
        },
        json!({
            "median_true_deg": median_true,
            "median_control_deg": median_control,
            "quadrant_true_percent": quadrant_true,
            "quadrant_control_percent": quadrant_control,
            "deterministic": deterministic,
        }),
    )
}

/// Check 4: the two-stage fit improves on the reference defaults.
fn localization_fit_check(input: &LocalizationInput, default_trials: bool) -> Check {
    use abras_core::localization::{
        DEFAULT_FIT_SIGMA_ILD_DB, DEFAULT_FIT_SIGMA_MON_DB, DEFAULT_FIT_SIGMA_PRIOR_DEG, FitConfig,
        FitParameter, LocalizationModel, LocalizationTrial, ModelParameters, MotorNoiseConfig,
        Prior, default_kappa_motor, fit_listener, full_sphere_negloglik, interaural_polar_deg,
    };

    let features = &input.features;
    let nh16 = ModelParameters::barumerli2023_nh16_gp();
    // Sabotage: generate trials from the reference defaults but keep the NH16 fit gate.
    let trial_parameters = if default_trials {
        ModelParameters {
            sigma_itd: ModelParameters::SIGMA_ITD,
            sigma_ild_db: DEFAULT_FIT_SIGMA_ILD_DB,
            sigma_mon_db: DEFAULT_FIT_SIGMA_MON_DB,
            sigma_prior_deg: DEFAULT_FIT_SIGMA_PRIOR_DEG,
            sigma_motor_deg: 15.0,
        }
    } else {
        nh16
    };
    let simulator = match LocalizationModel::new(
        features.clone(),
        trial_parameters,
        Prior::from_parameters(&trial_parameters),
    ) {
        Ok(model) => model,
        Err(error) => {
            return fail(
                "localization",
                "two-stage fit improves on the reference defaults",
                error.to_string(),
            );
        }
    };
    let simulations = match simulator.simulate(features, 1, true, 11) {
        Ok(responses) => responses,
        Err(error) => {
            return fail(
                "localization",
                "two-stage fit improves on the reference defaults",
                error.to_string(),
            );
        }
    };
    let trials: Vec<LocalizationTrial> = simulations
        .iter()
        .filter(|response| {
            let (lateral, _) = interaural_polar_deg(features.directions()[response.target_index]);
            lateral.abs() <= 30.0
        })
        .map(|response| LocalizationTrial {
            target_index: response.target_index,
            response: response.response,
        })
        .collect();
    // 64 likelihood repetitions is the measured discrimination point: at 16 the
    // BIC penalty (k/2) ln N exceeds the fit margin even on NH16 trials, and the
    // reference-default sabotage also passed; at 64 the NH16 margin is 3.47 nats
    // against the 3.22 required, while default-generated trials reach only 0.97.
    let config = FitConfig {
        repetitions: 64,
        grid_points: 1,
        fix_sigma_ild: true,
        tol_mesh: 1e-2,
        max_evaluations: 120,
        seed: 0,
        motor: MotorNoiseConfig::default(),
    };
    let fitted = match fit_listener(features, features, &trials, &config) {
        Ok(fitted) => fitted,
        Err(error) => {
            return fail(
                "localization",
                "two-stage fit improves on the reference defaults",
                error.to_string(),
            );
        }
    };
    let default_sigmas_log = [
        DEFAULT_FIT_SIGMA_ILD_DB.ln(),
        DEFAULT_FIT_SIGMA_MON_DB.ln(),
        default_kappa_motor().ln(),
        (1.0 / (DEFAULT_FIT_SIGMA_PRIOR_DEG * DEFAULT_FIT_SIGMA_PRIOR_DEG)).ln(),
    ];
    let nll_default = match full_sphere_negloglik(
        features,
        features,
        &trials,
        default_sigmas_log,
        config.repetitions,
        config.seed,
    ) {
        Ok(nll) => nll,
        Err(error) => {
            return fail(
                "localization",
                "two-stage fit improves on the reference defaults",
                error.to_string(),
            );
        }
    };
    let spectral_bounds = FitParameter::SigmaSpectral.bounds();
    let prior_bounds = FitParameter::SigmaPrior.bounds();
    let tau = 1.0 / (fitted.parameters.sigma_prior_deg * fitted.parameters.sigma_prior_deg);
    let parameters = fitted.parameters;
    let finite = [
        parameters.sigma_ild_db,
        parameters.sigma_mon_db,
        parameters.sigma_prior_deg,
        parameters.sigma_motor_deg,
    ]
    .iter()
    .all(|value| value.is_finite());
    let inside_bounds = parameters.sigma_mon_db >= spectral_bounds.lower
        && parameters.sigma_mon_db <= spectral_bounds.upper
        && tau >= prior_bounds.lower
        && tau <= prior_bounds.upper;
    let improved = fitted.nll < nll_default;
    let bic_ok = fitted.bic() < 2.0 * nll_default;
    let margin = nll_default - fitted.nll;
    let required_margin = 0.5 * fitted.params_fitted.len() as f64 * (fitted.n_trials as f64).ln();
    let ok = improved && bic_ok && finite && inside_bounds && margin > required_margin;
    let detail = format!(
        "NLL {nll_default:.4} -> {nll_fitted:.4} ({verdict}, margin {margin:.4} nats, \
         required > {required_margin:.4}), BIC {bic:.4} < 2*NLL_default {twice:.4}; sigma_mon \
         {sigma_mon:.3} dB in [{sm_lo:.2}, {sm_hi:.2}], tau {tau:.6} in [{tau_lo:.4}, \
         {tau_hi:.4}], sigma_motor {sigma_motor:.2} deg; {n_trials} trials",
        nll_fitted = fitted.nll,
        verdict = if improved { "beaten" } else { "NOT beaten" },
        bic = fitted.bic(),
        twice = 2.0 * nll_default,
        sigma_mon = parameters.sigma_mon_db,
        sm_lo = spectral_bounds.lower,
        sm_hi = spectral_bounds.upper,
        tau_lo = prior_bounds.lower,
        tau_hi = prior_bounds.upper,
        sigma_motor = parameters.sigma_motor_deg,
        n_trials = fitted.n_trials,
    );
    with_metric(
        if ok {
            pass(
                "localization",
                "two-stage fit improves on the reference defaults",
                detail,
            )
        } else {
            fail(
                "localization",
                "two-stage fit improves on the reference defaults",
                detail,
            )
        },
        json!({
            "nll_default": nll_default,
            "nll_fitted": fitted.nll,
            "nll_initial": fitted.nll_initial,
            "bic": fitted.bic(),
            "sigma_ild_db": parameters.sigma_ild_db,
            "sigma_mon_db": parameters.sigma_mon_db,
            "sigma_prior_deg": parameters.sigma_prior_deg,
            "tau_prior": tau,
            "sigma_motor_deg": parameters.sigma_motor_deg,
            "n_trials": fitted.n_trials,
            "n_evaluations": fitted.n_evaluations,
        }),
    )
}

/// Check 5: li2020 Eq. 1-9 JND and rating endpoints.
fn localization_li2020_check(swap_target_template: bool) -> Check {
    use abras_core::externalization::externalization_template_ir;
    use abras_core::externalization::li2020::{
        CueSet, Mapping, OwnedCueSet, PAPER_JND_DB, Weights, band_center_frequencies,
        direct_part_window, echo_suppression_window, reverberation_weight, windowed,
    };
    use abras_core::plus::{KernelBank, PhysicsEngine, PlusCfg, PlusProfile};
    use abras_core::room::RoomPreset;

    const IR_LEN: usize = 4096;
    let fs = LOCALIZATION_FS_HZ;
    let direct_window = direct_part_window(IR_LEN, fs);
    let echo_window = echo_suppression_window(IR_LEN, fs);
    let cue_set = |left: &[f64], right: &[f64]| {
        OwnedCueSet::analyze(
            &windowed(left, &direct_window),
            &windowed(right, &direct_window),
            &windowed(left, &echo_window),
            &windowed(right, &echo_window),
            fs,
        )
    };
    let predict_pair = |target: &OwnedCueSet, template: &OwnedCueSet, reference: f64| {
        let (target_cues, template_cues): (CueSet<'_>, CueSet<'_>) = if swap_target_template {
            (template.as_cue_set(), target.as_cue_set())
        } else {
            (target.as_cue_set(), template.as_cue_set())
        };
        abras_core::externalization::li2020::predict(
            target_cues,
            template_cues,
            &Weights::PAPER_MEANS,
            &Mapping::PAPER,
            reference,
        )
    };

    // (a) Anechoic template pair, (b) dry in-head dirac pair.
    let (template_left, template_right) = externalization_template_ir(IR_LEN, fs, 30.0);
    let template = cue_set(&template_left, &template_right);
    let mut dry_left = vec![0.0_f64; IR_LEN];
    let mut dry_right = vec![0.0_f64; IR_LEN];
    dry_left[240] = 1.0;
    dry_right[240] = 1.0;
    let dry = cue_set(&dry_left, &dry_right);

    // (c) The production ControlRoom BRIR: the Stage-2 direct+early bank the pose bus
    // switches to (same FDTD/ISM early field as the full bank, late FDN layer omitted).
    // Measured on this host: the full 12-slot late-field bank costs 52-64 s on its own,
    // which with the other four checks exceeds the 60 s group budget; this path keeps
    // the group at 47.6-49.4 s (load avg 14-19 at measurement). See the design ledger.
    let mut control_cfg = PlusCfg::from_profile(PlusProfile::Studio);
    control_cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
    control_cfg.room_preset = RoomPreset::ControlRoom;
    control_cfg.use_slepian_tail = true;
    control_cfg.use_fdn_velvet = true;
    let bank = KernelBank::synthesize_direct_early_cached_with_heights(
        control_cfg,
        fs as u32,
        None,
        None,
        false,
    );
    let control_left = &bank.ir_l[0];
    let control_right = &bank.ir_r[0];
    let control = OwnedCueSet::analyze(
        &windowed(control_left, &direct_part_window(control_left.len(), fs)),
        &windowed(control_right, &direct_part_window(control_right.len(), fs)),
        &windowed(
            control_left,
            &echo_suppression_window(control_left.len(), fs),
        ),
        &windowed(
            control_right,
            &echo_suppression_window(control_right.len(), fs),
        ),
        fs,
    );

    let mapping = Mapping::PAPER;
    let weights = Weights::PAPER_MEANS;
    let template_reference = if template.ild_tsd_db.is_empty() {
        0.0
    } else {
        template.ild_tsd_db.iter().sum::<f64>() / template.ild_tsd_db.len() as f64
    };
    let self_prediction = predict_pair(&template, &template, template_reference);
    let dry_prediction = predict_pair(&dry, &template, template_reference);
    let control_prediction = predict_pair(&control, &template, template_reference);

    // Exact JND ladder on a cue set whose per-band template ILD is |1| dB, so a
    // +2 dB right-ear shift is exactly a 2.0 relative ILD deviation and a
    // +0.5 dB shift is exactly below the 1 dB JND.
    let n_bands = band_center_frequencies(fs).len();
    let base = OwnedCueSet {
        direct_left_db: vec![0.0; n_bands],
        direct_right_db: vec![1.0; n_bands],
        ild_tsd_db: vec![2.0; n_bands],
    };
    let mut shifted_half = base.clone();
    for value in &mut shifted_half.direct_right_db {
        *value += 0.5;
    }
    let mut shifted_two = base.clone();
    for value in &mut shifted_two.direct_right_db {
        *value += 2.0;
    }
    let base_reference = 2.0;
    let base_self = predict_pair(&base, &base, base_reference);
    let half_prediction = predict_pair(&shifted_half, &base, base_reference);
    let two_prediction = predict_pair(&shifted_two, &base, base_reference);
    let reverberation_c = reverberation_weight(2.0, base_reference, weights.b_c);
    let expected_drop = mapping.a * ((-reverberation_c * weights.b_ild * 2.0).exp() - 1.0);

    let self_identity = (self_prediction.rating - (mapping.a + mapping.c)).abs() <= 1e-12
        && self_prediction.delta_m == 0.0;
    let jnd_gate = half_prediction.rating == base_self.rating;
    let jnd_drop = (two_prediction.rating - (base_self.rating + expected_drop)).abs() <= 1e-12;
    let dry_margin = self_prediction.rating - dry_prediction.rating;
    let dry_ordering = dry_margin >= 0.5;
    let control_in_range = control_prediction.rating.is_finite()
        && control_prediction.rating >= mapping.c
        && control_prediction.rating <= mapping.a + mapping.c;
    let ok = self_identity && jnd_gate && jnd_drop && dry_ordering && control_in_range;
    let detail = format!(
        "self rating {:.6} (= a+c) with delta_m {:.1e}; +{:.0} dB shift (JND {:.0} dB) \
         rating {:.6} unchanged={}, +2 dB rating {:.6} (drop {:.6}, expected {:.6}, \
         c={reverberation_c:.3}); dry in-head {:.3} ({:.2} below self >= 0.5); \
         ControlRoom {:.3} in [{:.1}, {:.1}]",
        self_prediction.rating,
        self_prediction.delta_m,
        PAPER_JND_DB / 2.0,
        PAPER_JND_DB,
        half_prediction.rating,
        jnd_gate,
        two_prediction.rating,
        two_prediction.rating - base_self.rating,
        expected_drop,
        dry_prediction.rating,
        dry_margin,
        control_prediction.rating,
        mapping.c,
        mapping.a + mapping.c,
    );
    with_metric(
        if ok {
            pass("localization", "li2020 JND and rating endpoints", detail)
        } else {
            fail("localization", "li2020 JND and rating endpoints", detail)
        },
        json!({
            "self_rating": self_prediction.rating,
            "self_delta_m": self_prediction.delta_m,
            "half_db_rating": half_prediction.rating,
            "two_db_rating": two_prediction.rating,
            "two_db_expected_drop": expected_drop,
            "reverberation_c": reverberation_c,
            "dry_rating": dry_prediction.rating,
            "dry_margin": dry_margin,
            "control_room_rating": control_prediction.rating,
        }),
    )
}

/// `localization`: the Barumerli observer (cue extraction, exact MAP, simulation
/// discrimination, two-stage fit) and the li2020 externalization JND/rating
/// endpoints, all on a synthetic snowman HRIR set. No external fixture exists, so
/// the group cannot skip.
pub fn localization() -> Vec<Check> {
    match localization_input(false) {
        Ok(input) => vec![
            localization_feature_check(&input),
            localization_map_check(&input, false),
            localization_simulation_check(&input, false),
            localization_fit_check(&input, false),
            localization_li2020_check(false),
        ],
        Err(error) => vec![fail(
            "localization",
            "synthetic snowman binaural set",
            error,
        )],
    }
}

/// `blackwell`: Kulisch superaccumulator, Ozaki-I INT8, Ozaki-II CRT across INT8 / FP8 E4M3 /
/// Blackwell FP4 E2M1 Base-13 (bit-identical), Matsuoka Bailey 4-Step Full-FP64 FFT on FP4,
/// Overlap-Save & Blelloch 2x2 parallel-prefix IIR, and Blackwell `sm_120` zero-FMA PTX audit.
pub fn blackwell() -> Vec<Check> {
    use abras_core::blackwell::{
        BLACKWELL_ZERO_FMA_PTX, KulischAcc, TensorBackend, audit_gpu_asm_zero_fma,
        bailey_ozaki_fft, ozaki1_int8_gemm, ozaki2_crt_gemm,
    };
    use abras_core::fft::{Complex, FftPlan};

    let mut out = Vec::new();

    // 1. Kulisch exact fixed-point superaccumulator.
    let mut acc = KulischAcc::new();
    acc.add(1.0e16);
    acc.add(1.0);
    acc.add(-1.0e16);
    acc.add(1.0e-12);
    let k_val = acc.finalize();
    let k_err = (k_val - (1.0 + 1.0e-12)).abs();
    out.push(with_metric(
        if k_err == 0.0 {
            pass(
                "blackwell",
                "Kulisch 2304-bit exact superaccumulator",
                format!("1e16 + 1.0 - 1e16 + 1e-12 = {k_val:.15} (err = 0.0)"),
            )
        } else {
            fail(
                "blackwell",
                "Kulisch 2304-bit exact superaccumulator",
                format!("Kulisch cancellation error {k_err:.3e}"),
            )
        },
        json!({ "abs_err": k_err }),
    ));

    // 1b. Randomized catastrophic cancellation against an exact integer reference.
    // Every value is `m * 2^-30` with `|m| <= 2^53`, so the exact sum is an i128
    // integer sum scaled by a power of two and converts to f64 without rounding.
    // Each case holds +2^53, then many +1 terms, then -2^53: a naive left-to-right
    // f64 sum must lose the +1s (they are below the ulp at 2^53), while the
    // Kulisch accumulator must return them exactly. `naive_wrong > 0` is asserted
    // so the corpus cannot silently stop being adversarial.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    const SCALE_BITS: i32 = 30;
    let scale = 2f64.powi(-SCALE_BITS);
    let mut cases = 0usize;
    let mut wrong = 0usize;
    let mut naive_wrong = 0usize;
    let mut max_err = 0.0_f64;
    for _ in 0..64 {
        let tiny = 2 + (next() % 19) as i64; // 2..=20 unit terms
        let n = (tiny + 2) as usize;
        // Even offsets keep `huge` exactly representable above 2^53 (spacing 2),
        // while +1 remains below the ulp.
        let huge = (1i64 << 53) + 2 * (next() % 256) as i64;
        let mut ms = vec![1i64; n];
        ms[0] = huge;
        ms[n - 1] = -huge;
        let exact_sum: i128 = ms.iter().map(|&m| m as i128).sum();
        let exact = (exact_sum as f64) * scale;
        let values: Vec<f64> = ms.iter().map(|&m| (m as f64) * scale).collect();
        let mut acc = KulischAcc::new();
        for v in &values {
            acc.add(*v);
        }
        let got = acc.finalize();
        if got.to_bits() != exact.to_bits() {
            wrong += 1;
            max_err = max_err.max((got - exact).abs());
        }
        let mut naive = 0.0_f64;
        for v in &values {
            naive += *v;
        }
        if naive.to_bits() != exact.to_bits() {
            naive_wrong += 1;
        }
        cases += 1;
    }
    out.push(with_metric(
        if wrong == 0 && naive_wrong > 0 {
            pass(
                "blackwell",
                "Kulisch randomized catastrophic cancellation (exact reference)",
                format!(
                    "{cases} cases (2^53 +/- unit terms at 2^-{SCALE_BITS}): 0 Kulisch mismatches; \
                     naive f64 sum wrong on {naive_wrong}/{cases}"
                ),
            )
        } else if wrong > 0 {
            fail(
                "blackwell",
                "Kulisch randomized catastrophic cancellation (exact reference)",
                format!("{wrong}/{cases} Kulisch mismatches, max |err| = {max_err:.3e}"),
            )
        } else {
            fail(
                "blackwell",
                "Kulisch randomized catastrophic cancellation (exact reference)",
                "corpus did not discriminate: the naive f64 sum matched every exact reference",
            )
        },
        json!({
            "cases": cases,
            "kulisch_mismatches": wrong,
            "max_abs_err": max_err,
            "naive_wrong": naive_wrong,
        }),
    ));

    // 2. Ozaki-I INT8 + Ozaki-II CRT across INT8, FP8 E4M3, and Blackwell FP4 E2M1 Base-13.
    let mut a = vec![vec![0.0_f64; 8]; 6];
    let mut b = vec![vec![0.0_f64; 5]; 8];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((i * 7 + j * 13 + 1) as f64 * 0.371).sin() * 1.35;
        }
    }
    for (i, row) in b.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = ((i * 11 + j * 5 + 2) as f64 * 0.519).cos() * 1.15;
        }
    }
    let mut c_ref = vec![vec![0.0_f64; 5]; 6];
    for i in 0..6 {
        for j in 0..5 {
            let mut s = 0.0_f64;
            for k in 0..8 {
                s += a[i][k] * b[k][j];
            }
            c_ref[i][j] = s;
        }
    }
    let c_oz1 = ozaki1_int8_gemm(&a, &b, 9);
    let c_int8 = ozaki2_crt_gemm(&a, &b, TensorBackend::Int8);
    let c_fp8 = ozaki2_crt_gemm(&a, &b, TensorBackend::Fp8E4m3);
    let c_fp4 = ozaki2_crt_gemm(&a, &b, TensorBackend::Fp4E2m1Base13);

    let max_diff = |x: &[Vec<f64>], y: &[Vec<f64>]| -> f64 {
        x.iter()
            .zip(y.iter())
            .flat_map(|(rx, ry)| rx.iter().zip(ry.iter()).map(|(u, v)| (u - v).abs()))
            .fold(0.0_f64, f64::max)
    };
    let e_oz1 = max_diff(&c_oz1, &c_ref);
    let e_int8 = max_diff(&c_int8, &c_ref);
    let e_fp8 = max_diff(&c_fp8, &c_ref);
    let e_fp4 = max_diff(&c_fp4, &c_ref);
    let bit_diff_fp8 = max_diff(&c_int8, &c_fp8);
    let bit_diff_fp4 = max_diff(&c_int8, &c_fp4);

    out.push(with_metric(
        if e_oz1 < 1e-13
            && e_int8 < 1e-13
            && e_fp8 < 1e-13
            && e_fp4 < 1e-13
            && bit_diff_fp8 == 0.0
            && bit_diff_fp4 == 0.0
        {
            pass(
                "blackwell",
                "Ozaki-I & Ozaki-II CRT (INT8/FP8/FP4 E2M1)",
                format!(
                    "Oz1={e_oz1:.2e}, Oz2(INT8/FP8/FP4)={e_fp4:.2e} (< 1e-13), INT8==FP8==FP4 bit-diff=0.0"
                ),
            )
        } else {
            fail(
                "blackwell",
                "Ozaki-I & Ozaki-II CRT (INT8/FP8/FP4 E2M1)",
                format!(
                    "Oz1={e_oz1:.2e} INT8={e_int8:.2e} FP8={e_fp8:.2e} FP4={e_fp4:.2e} bit_diff=({bit_diff_fp8:.2e},{bit_diff_fp4:.2e})"
                ),
            )
        },
        json!({
            "ozaki1_err": e_oz1,
            "ozaki2_int8_err": e_int8,
            "ozaki2_fp8_err": e_fp8,
            "ozaki2_fp4_err": e_fp4,
            "backend_bit_diff": bit_diff_fp8.max(bit_diff_fp4),
        }),
    ));

    // 3. Matsuoka (Sept 2026) Full-FP64 Bailey 4-Step FFT on Blackwell FP4 E2M1 Tensor Cores.
    let n1 = 8usize;
    let n2 = 8usize;
    let x: Vec<Complex> = (0..(n1 * n2))
        .map(|k| Complex::new(((k as f64) * 0.23).sin(), ((k as f64) * 0.41).cos() * 0.7))
        .collect();
    let y_fp4 = bailey_ozaki_fft(&x, n1, n2, TensorBackend::Fp4E2m1Base13);
    let plan = FftPlan::new(n1 * n2);
    let mut y_ref = x.clone();
    plan.forward(&mut y_ref);
    let max_fft_err = y_fp4
        .iter()
        .zip(y_ref.iter())
        .map(|(u, v)| u.sub(*v).norm())
        .fold(0.0_f64, f64::max);
    out.push(with_metric(
        if max_fft_err < 1e-12 {
            pass(
                "blackwell",
                "Matsuoka Bailey 4-step FP64 FFT on FP4",
                format!(
                    "64-pt complex FFT via FP4 E2M1 Ozaki-II CRT + Kulisch: max err = {max_fft_err:.3e} (< 1e-12)"
                ),
            )
        } else {
            fail(
                "blackwell",
                "Matsuoka Bailey 4-step FP64 FFT on FP4",
                format!("Bailey FP4 FFT error {max_fft_err:.3e} >= 1e-12"),
            )
        },
        json!({ "max_abs_err": max_fft_err }),
    ));

    // 4. Phase-Exact GPU IIR: Overlap-Save (-320 dBFS settling) + Blelloch 2x2 parallel prefix scan.
    let bq = iir_test_biquad();
    let sig = iir_test_signal();
    let y_seq = iir_sequential_reference(&bq, &sig);
    let y_ols = bq.process_overlap_save(&sig, 256);
    let y_ble = bq.process_blelloch_scan(&sig);
    let e_ols = y_seq
        .iter()
        .zip(y_ols.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let e_ble = y_seq
        .iter()
        .zip(y_ble.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let seq_peak = y_seq.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    out.push(with_metric(
        if iir_parity_gate(e_ols, e_ble, seq_peak) {
            pass(
                "blackwell",
                "GPU IIR Overlap-Save & Blelloch 2x2 scan",
                format!(
                    "max |OLS - seq| = {e_ols:.3e}, max |Blelloch - seq| = {e_ble:.3e} (< 1e-13), |seq| peak = {seq_peak:.3} (> 1e-3)"
                ),
            )
        } else {
            fail(
                "blackwell",
                "GPU IIR Overlap-Save & Blelloch 2x2 scan",
                format!(
                    "OLS err {e_ols:.3e}, Blelloch err {e_ble:.3e}, |seq| peak {seq_peak:.3e} (needs > 1e-3)"
                ),
            )
        },
        json!({ "ols_err": e_ols, "blelloch_err": e_ble, "seq_peak": seq_peak }),
    ));

    // 5. Blackwell sm_120 PTX/SASS zero-FMA audit + negative-control rejection.
    let clean_audit = audit_gpu_asm_zero_fma(BLACKWELL_ZERO_FMA_PTX);
    let poisoned = format!("{BLACKWELL_ZERO_FMA_PTX}\n    fma.rn.f64 %fd9, %fd1, %fd2, %fd3;\n");
    let bad_audit = audit_gpu_asm_zero_fma(&poisoned);
    let nvcc_present = std::process::Command::new("nvcc")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    out.push(with_metric(
        match (&clean_audit, &bad_audit) {
            (Ok(n_lines), Err(hits)) if *n_lines > 5 && !hits.is_empty() => pass(
                "blackwell",
                "sm_120 PTX/SASS zero-FMA audit",
                format!(
                    "verified {n_lines} PTX instructions with 0 FMA; negative control caught {} FMA hit(s) (nvcc={nvcc_present})",
                    hits.len()
                ),
            ),
            _ => fail(
                "blackwell",
                "sm_120 PTX/SASS zero-FMA audit",
                format!("unexpected PTX audit result: clean={clean_audit:?}, poison={bad_audit:?}"),
            ),
        },
        json!({ "nvcc_present": nvcc_present }),
    ));

    out
}

/// Sample encodings the `--audit-cochlea` WAV path can decode.
///
/// Anything else must be rejected by name: the decoder's old `_ => 0.0` arm turned
/// an unsupported file into silence and still printed a full externalization
/// report, which reads as a measurement of the file rather than of nothing.
fn cochlea_wav_encoding_supported(float: bool, bits: u32) -> bool {
    if cochlea_wav_encoding_sabotage() {
        return true;
    }
    matches!(
        (float, bits),
        (true, 32) | (true, 64) | (false, 16) | (false, 24) | (false, 32)
    )
}

/// Test-only switch that disables the encoding guard so its test can be shown to
/// discriminate. Only the explicit values `1`/`true` enable it.
#[cfg(test)]
fn cochlea_wav_encoding_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_COCHLEA_WAV_ENC").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn cochlea_wav_encoding_sabotage() -> bool {
    false
}

/// Standalone `--audit-cochlea [WAV]` nuclear perceptual report:
/// runs Zilany-Bruce-Carney biophysical neurogram NSIM + Baumgartner-Majdak Bayesian
/// Auditory Externalization across Plus acoustic engines (or an optional user stereo WAV).
pub fn audit_cochlea(wav_path: Option<&std::path::Path>, as_json: bool) -> Result<(), String> {
    use abras_core::cochlea::{baumgartner_majdak_externalization, compute_neurogram, nsim};
    use abras_core::plus::{KernelBank, PhysicsEngine, PlusCfg, PlusProfile};
    use abras_core::room::RoomPreset;
    use std::io::{Read, Seek, SeekFrom};

    const SLOT_FL: usize = 0;
    let fs = 48_000u32;
    let bank_pure = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Pure), fs);
    let bank_studio = KernelBank::synthesize(PlusCfg::from_profile(PlusProfile::Studio), fs);
    let mut ctrl_cfg = PlusCfg::from_profile(PlusProfile::Studio);
    ctrl_cfg.physics_engine = PhysicsEngine::HankelSnowmanMagLs;
    ctrl_cfg.room_preset = RoomPreset::ControlRoom;
    ctrl_cfg.use_slepian_tail = true;
    ctrl_cfg.use_fdn_velvet = true;
    let bank_ctrl = KernelBank::synthesize(ctrl_cfg, fs);

    let e_pure =
        baumgartner_majdak_externalization(&bank_pure.ir_l[SLOT_FL], &bank_pure.ir_r[SLOT_FL], fs);
    let e_studio = baumgartner_majdak_externalization(
        &bank_studio.ir_l[SLOT_FL],
        &bank_studio.ir_r[SLOT_FL],
        fs,
    );
    let e_ctrl =
        baumgartner_majdak_externalization(&bank_ctrl.ir_l[SLOT_FL], &bank_ctrl.ir_r[SLOT_FL], fs);

    // Model validation uses the published construct: the externalized DTF template must
    // receive the maximum Eq. 10 rating and a dry in-head diotic impulse a low one. The
    // per-profile scores below measure cue match against that template; the paper does
    // not predict a monotone room-tier ordering.
    let (tpl_l, tpl_r) =
        abras_core::externalization::externalization_template_ir(4096, fs as f64, 30.0);
    let e_tpl = baumgartner_majdak_externalization(&tpl_l, &tpl_r, fs);
    let mut dry_audit_l = vec![0.0_f64; 4096];
    let mut dry_audit_r = vec![0.0_f64; 4096];
    dry_audit_l[240] = 1.0;
    dry_audit_r[240] = 1.0;
    let e_dry = baumgartner_majdak_externalization(&dry_audit_l, &dry_audit_r, fs);

    // No synthetic self-comparison is reported: `nsim(x, x) == 1` by construction
    // and says nothing about the model. The WAV path below compares two real channels.

    let wav_audit = if let Some(path) = wav_path {
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (info, data_off) = abras_core::wav::read_info_file(&mut f)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if info.channels < 2 {
            return Err(format!(
                "{} has {} channel(s); --audit-cochlea requires stereo (2+ channels)",
                path.display(),
                info.channels
            ));
        }
        if !cochlea_wav_encoding_supported(info.float, info.bits) {
            return Err(format!(
                "{}: unsupported sample encoding: {}{}-bit (need PCM 16/24/32 or IEEE float 32/64)",
                path.display(),
                if info.float { "float " } else { "PCM " },
                info.bits
            ));
        }
        f.seek(SeekFrom::Start(data_off))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let ch = info.channels as usize;
        let bps = (info.bits / 8) as usize;
        let frames = (info.frames() as usize).min(info.rate as usize / 2);
        if frames == 0 {
            // An empty analysis would run the externalization model on no samples
            // and still print a score.
            return Err(format!(
                "{}: no complete audio frames in the data chunk ({} channels, {}-bit)",
                path.display(),
                info.channels,
                info.bits
            ));
        }
        let mut raw = vec![0u8; frames * ch * bps];
        f.read_exact(&mut raw)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut l = Vec::with_capacity(frames);
        let mut r = Vec::with_capacity(frames);
        let decode_one = |bytes: &[u8]| -> f64 {
            match (info.float, info.bits) {
                (true, 32) => f32::from_le_bytes(bytes.try_into().unwrap()) as f64,
                (true, 64) => f64::from_le_bytes(bytes.try_into().unwrap()),
                (false, 16) => i16::from_le_bytes(bytes.try_into().unwrap()) as f64 / 32768.0,
                (false, 24) => {
                    let v = ((bytes[2] as i8 as i32) << 16)
                        | ((bytes[1] as i32) << 8)
                        | (bytes[0] as i32);
                    (v as f64) / 8_388_608.0
                }
                (false, 32) => {
                    i32::from_le_bytes(bytes.try_into().unwrap()) as f64 / 2_147_483_648.0
                }
                _ => unreachable!("sample encoding was validated before decoding"),
            }
        };
        for i in 0..frames {
            let off_l = (i * ch) * bps;
            let off_r = (i * ch + 1) * bps;
            l.push(decode_one(&raw[off_l..off_l + bps]));
            r.push(decode_one(&raw[off_r..off_r + bps]));
        }
        let ext = baumgartner_majdak_externalization(&l, &r, info.rate);
        let ng_l = compute_neurogram(&l, info.rate, 24);
        let ng_r = compute_neurogram(&r, info.rate, 24);
        let lr_nsim = nsim(&ng_l, &ng_r);
        Some(json!({
            "path": path.display().to_string(),
            "sample_rate": info.rate,
            "frames_analyzed": frames,
            "externalization_score": ext.score,
            "monaural_cue": ext.monaural_cue,
            "binaural_cue": ext.binaural_cue,
            "iacc": ext.iacc,
            "early_refl_db": ext.early_refl_db,
            "lr_neurogram_nsim": lr_nsim,
        }))
    } else {
        None
    };

    let report = json!({
        "cochlea_model": "Zilany-Bruce-Carney (JASA 2014 / 2018) 24-CF IHC/ANF Neurogram",
        "externalization_model": "Baumgartner & Majdak (2021) Bayesian Auditory Externalization",
        "externalization_template": e_tpl.score,
        "externalization_dry_in_head": e_dry.score,
        "profiles": {
            "pure": {
                "externalization": e_pure.score,
                "monaural_cue": e_pure.monaural_cue,
                "binaural_cue": e_pure.binaural_cue,
                "iacc": e_pure.iacc,
                "early_refl_db": e_pure.early_refl_db,
            },
            "studio": {
                "externalization": e_studio.score,
                "monaural_cue": e_studio.monaural_cue,
                "binaural_cue": e_studio.binaural_cue,
                "iacc": e_studio.iacc,
                "early_refl_db": e_studio.early_refl_db,
            },
            "control_room_3d": {
                "externalization": e_ctrl.score,
                "monaural_cue": e_ctrl.monaural_cue,
                "binaural_cue": e_ctrl.binaural_cue,
                "iacc": e_ctrl.iacc,
                "early_refl_db": e_ctrl.early_refl_db,
            }
        },
        "wav_audit": wav_audit,
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("Biophysical Cochlea & Bayesian Externalization Audit");
        println!("----------------------------------------------------");
        println!(
            "  Plus Pure          : E = {:.3} (monaural={:.3}, binaural={:.3}, IACC={:.3}, ER={:+.1} dB)",
            e_pure.score,
            e_pure.monaural_cue,
            e_pure.binaural_cue,
            e_pure.iacc,
            e_pure.early_refl_db
        );
        println!(
            "  Plus Studio        : E = {:.3} (monaural={:.3}, binaural={:.3}, IACC={:.3}, ER={:+.1} dB)",
            e_studio.score,
            e_studio.monaural_cue,
            e_studio.binaural_cue,
            e_studio.iacc,
            e_studio.early_refl_db
        );
        println!(
            "  Plus ControlRoom3D : E = {:.3} (monaural={:.3}, binaural={:.3}, IACC={:.3}, ER={:+.1} dB)",
            e_ctrl.score,
            e_ctrl.monaural_cue,
            e_ctrl.binaural_cue,
            e_ctrl.iacc,
            e_ctrl.early_refl_db
        );
        if let Some(wa) = &wav_audit {
            println!("  WAV File Audit   : {}", wa);
        }
    }

    if !externalization_gate_passes(e_tpl.score, e_dry.score) {
        return Err(format!(
            "externalization gate failed: template={:.3}, dry in-head={:.3} (needs template > 0.90, dry < {:.2} and template > dry + {EXT_TEMPLATE_MARGIN:.2}), Pure={:.3}, Studio={:.3}, ControlRoom={:.3}",
            e_tpl.score,
            e_dry.score,
            externalization_dry_gate(),
            e_pure.score,
            e_studio.score,
            e_ctrl.score
        ));
    }
    Ok(())
}

/// `ntt`: Goldilocks prime-field (`p = 2^64 - 2^32 + 1`) Number-Theoretic Transform
/// convolution with 0 ULPs of intermediate floating-point rounding error.
pub fn ntt() -> Vec<Check> {
    use abras_core::ntt::{
        BLACKWELL_GOLDILOCKS_NTT_CUDA, GOLDILOCKS_P, NttOverlapAddConvolver, NttPlan,
        exact_int_convolve,
    };
    use abras_core::plus::{BinauralPlus, PlusCfg, PlusProfile};

    let mut out = Vec::new();

    // 1. Goldilocks field radix-2 NTT invertibility (0 ULP exact integer round-trip).
    let n = 1024usize;
    let plan = NttPlan::new(n);
    let orig: Vec<u64> = (0..n)
        .map(|i| ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A) % GOLDILOCKS_P)
        .collect();
    let mut buf = orig.clone();
    plan.forward(&mut buf);
    plan.inverse(&mut buf);
    let exact_rt = buf == orig;
    out.push(with_metric(
        if exact_rt {
            pass(
                "ntt",
                "Goldilocks Z/pZ radix-2 NTT invertibility",
                format!(
                    "N={n} forward+inverse NTT matches input bit-for-bit (0 ULP) mod p=2^64-2^32+1"
                ),
            )
        } else {
            fail(
                "ntt",
                "Goldilocks Z/pZ radix-2 NTT invertibility",
                "NTT forward+inverse round-trip did not match input exactly",
            )
        },
        json!({ "n": n, "p": GOLDILOCKS_P, "exact": exact_rt }),
    ));

    // 2. 0-ULP exact integer convolution vs direct i128 schoolbook convolution.
    let mut sig = vec![0i64; 512];
    let mut ker = vec![0i64; 257];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for s in &mut sig {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s = ((state >> 40) as i64) - (1 << 23);
    }
    for k in &mut ker {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *k = ((state >> 36) as i64) - (1 << 27);
    }
    let got = exact_int_convolve(&sig, &ker);
    let mut max_int_err = 0i128;
    for (i, &gv) in got.iter().enumerate() {
        let mut acc = 0i128;
        let j_lo = i.saturating_sub(ker.len() - 1);
        let j_hi = i.min(sig.len() - 1);
        for j in j_lo..=j_hi {
            acc += (sig[j] as i128) * (ker[i - j] as i128);
        }
        max_int_err = max_int_err.max((gv - acc).abs());
    }
    out.push(with_metric(
        if max_int_err == 0 {
            pass(
                "ntt",
                "0-ULP exact integer linear convolution",
                format!(
                    "512x257 24-bit PCM * Q28 FIR convolution max integer error = {max_int_err} (exact i128 match)"
                ),
            )
        } else {
            fail(
                "ntt",
                "0-ULP exact integer linear convolution",
                format!("max integer error = {max_int_err} (expected 0)"),
            )
        },
        json!({ "max_int_err": max_int_err.to_string(), "out_len": got.len() }),
    ));

    // 3. Streaming NttOverlapAddConvolver & BinauralPlus --exact-ntt parity.
    let ir_f64: Vec<f64> = (0..192)
        .map(|i| (-0.025 * i as f64).exp() * (0.19 * i as f64).cos() * 0.25)
        .collect();
    let mut conv = NttOverlapAddConvolver::new(&ir_f64);
    let pcm: Vec<f64> = (0..640)
        .map(|i| 0.4 * (2.0 * std::f64::consts::PI * 997.0 * i as f64 / 48_000.0).sin())
        .collect();
    let lat = conv.latency();
    let mut streamed = Vec::with_capacity(pcm.len() + lat);
    for &s in &pcm {
        streamed.push(conv.process_sample(s));
    }
    for _ in 0..lat {
        streamed.push(conv.process_sample(0.0));
    }
    let mut max_ola_diff = 0.0_f64;
    for i in 0..pcm.len() {
        let mut ref_v = 0.0_f64;
        for (j, &h) in ir_f64.iter().enumerate() {
            if i >= j {
                ref_v += pcm[i - j] * h;
            }
        }
        max_ola_diff = max_ola_diff.max((streamed[i + lat] - ref_v).abs());
    }

    let mut cfg_ntt = PlusCfg::from_profile(PlusProfile::Pure);
    cfg_ntt.exact_ntt = true;
    let mut plus_ntt = BinauralPlus::new(abras_core::dsp::MASK_5_1, cfg_ntt, 48_000);
    let fl: Vec<f64> = (0..1024)
        .map(|t| 0.25 * (2.0 * std::f64::consts::PI * 440.0 * t as f64 / 48_000.0).sin())
        .collect();
    let mut slots: [Option<&[f64]>; abras_core::dsp::SLOTS] = [None; abras_core::dsp::SLOTS];
    slots[0] = Some(&fl);
    let mut out_l = vec![0.0_f64; 1024];
    let mut out_r = vec![0.0_f64; 1024];
    plus_ntt.process(&slots, &mut out_l, &mut out_r, 1024);
    let (tail_l, tail_r) = plus_ntt.flush();
    out_l.extend_from_slice(&tail_l);
    out_r.extend_from_slice(&tail_r);
    let plus_ok = plus_ntt.is_finite()
        && out_l.iter().chain(&out_r).all(|s| s.is_finite())
        && out_l
            .iter()
            .chain(&out_r)
            .map(|s| s.abs())
            .fold(0.0_f64, f64::max)
            > 0.01;
    let ntt_source = strip_line_comments(BLACKWELL_GOLDILOCKS_NTT_CUDA);
    let cuda_ok =
        ntt_source.contains("GOLDILOCKS_P") && ntt_source.contains("goldilocks_ntt_stage");

    out.push(with_metric(
        if max_ola_diff < 5e-7 && plus_ok && cuda_ok {
            pass(
                "ntt",
                "Streaming Goldilocks OLA + BinauralPlus --exact-ntt",
                format!(
                    "streaming OLA max diff vs f64 = {max_ola_diff:.3e} (< 5e-7), BinauralPlus --exact-ntt finite & non-zero"
                ),
            )
        } else {
            fail(
                "ntt",
                "Streaming Goldilocks OLA + BinauralPlus --exact-ntt",
                format!("max_ola_diff={max_ola_diff:.3e}, plus_ok={plus_ok}, cuda_ok={cuda_ok}"),
            )
        },
        json!({ "max_ola_diff": max_ola_diff, "plus_ok": plus_ok, "cuda_ok": cuda_ok }),
    ));

    out
}

/// `bem`: 3D Helmholtz FMM-BEM solver (`--head-mesh`), Generalized Winding Number
/// watertight repair, isotropic acoustic remeshing (`h <= lambda_min/6`), Gumerov
/// acoustic reciprocity, and analytical Mie sphere validation.
pub fn bem() -> Vec<Check> {
    use abras_core::bem::{
        BLACKWELL_FMM_BEM_CUDA, FmmBemSolver, TriangleMesh, helmholtz_green,
        isotropic_acoustic_remesh, watertight_winding_repair,
    };
    use abras_core::scattering::{rigid_sphere_green, sph_to_cart};
    use std::f64::consts::PI;

    let mut out = Vec::new();

    // 1. Generalized Winding Number open-hole watertight repair (Jacobson et al., SIGGRAPH 2013).
    let mut broken = TriangleMesh::sphere(0.0875, 2);
    broken.faces.retain(|&[a, b, c]| {
        let cz = (broken.vertices[a][2] + broken.vertices[b][2] + broken.vertices[c][2]) / 3.0;
        cz < 0.06
    });
    let broken_wt = broken.stats(344.8).is_watertight;
    let repaired = watertight_winding_repair(&broken, 18);
    let rep_st = repaired.stats(344.8);
    out.push(with_metric(
        if !broken_wt && rep_st.is_watertight && (rep_st.center_winding - 1.0).abs() < 1e-6 {
            pass(
                "bem",
                "Generalized Winding Number watertight repair",
                format!(
                    "open hole closed: boundary_edges={} (0), center_winding={:.6} (1.0), faces={}",
                    rep_st.boundary_edges, rep_st.center_winding, rep_st.faces
                ),
            )
        } else {
            fail(
                "bem",
                "Generalized Winding Number watertight repair",
                format!(
                    "broken_wt={broken_wt}, repaired_wt={}, boundary={}, winding={:.6}",
                    rep_st.is_watertight, rep_st.boundary_edges, rep_st.center_winding
                ),
            )
        },
        json!({
            "boundary_edges": rep_st.boundary_edges,
            "center_winding": rep_st.center_winding,
            "faces": rep_st.faces,
        }),
    ));

    // 2. Isotropic acoustic remeshing (h <= h_target, watertightness preserved).
    let coarse = TriangleMesh::sphere(0.0875, 1);
    let h_target = 0.025;
    let remeshed = isotropic_acoustic_remesh(&coarse, h_target, 4);
    let rem_st = remeshed.stats(344.8);
    out.push(with_metric(
        if rem_st.is_watertight && rem_st.max_edge_m <= h_target {
            pass(
                "bem",
                "Isotropic acoustic remeshing (h <= lambda/6)",
                format!(
                    "watertight={}, max_edge={:.4} m <= {:.4} m, f_max_acoustic={:.0} Hz",
                    rem_st.is_watertight, rem_st.max_edge_m, h_target, rem_st.max_valid_freq_hz
                ),
            )
        } else {
            fail(
                "bem",
                "Isotropic acoustic remeshing (h <= lambda/6)",
                format!(
                    "watertight={}, max_edge={:.4} m > {:.4} m",
                    rem_st.is_watertight, rem_st.max_edge_m, h_target
                ),
            )
        },
        json!({
            "max_edge_m": rem_st.max_edge_m,
            "h_target_m": h_target,
            "max_valid_freq_hz": rem_st.max_valid_freq_hz,
        }),
    ));

    // 3. Exact BEM + FMM Octree Gumerov reciprocity & analytical Mie sphere ILD validation.
    let sphere = TriangleMesh::sphere(0.0875, 2);
    let solver = match FmmBemSolver::new(&sphere) {
        Ok(solver) => solver,
        Err(error) => {
            out.push(fail(
                "bem",
                "3D FMM-BEM Gumerov reciprocity",
                format!("FmmBemSolver::new(sphere) failed: {error}"),
            ));
            return out;
        }
    };
    let f_hz = 1200.0;
    let c = 344.0;
    let r_src = sph_to_cart(45.0, 10.0, 2.0);
    let h_direct = solver.solve_direct_hrtf(f_hz, c, r_src, solver.left_ear_elem, false);
    let h_recip = solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.left_ear_elem, false)[0];
    let recip_rel = h_direct.sub(h_recip).norm() / h_direct.norm().max(1e-12);

    let k = 2.0 * PI * f_hz / c;
    let ear_l = solver.elements[solver.left_ear_elem].centroid;
    let ear_r = solver.elements[solver.right_ear_elem].centroid;
    let h_bem_l = solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.left_ear_elem, false)[0];
    let h_bem_r = solver.solve_reciprocal_hrtfs(f_hz, c, &[r_src], solver.right_ear_elem, false)[0];
    let g_ref = helmholtz_green(k, [0.0, 0.0, 0.0], r_src);
    let norm3 = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let r_s = norm3(r_src);
    let cos_l = dot3(r_src, ear_l) / (r_s * norm3(ear_l));
    let cos_r = dot3(r_src, ear_r) / (r_s * norm3(ear_r));
    let h_mie_l = rigid_sphere_green(k, 0.0875, r_s, norm3(ear_l), cos_l).div(g_ref);
    let h_mie_r = rigid_sphere_green(k, 0.0875, r_s, norm3(ear_r), cos_r).div(g_ref);
    let ild_bem_db = 20.0 * (h_bem_l.norm() / h_bem_r.norm()).log10();
    let ild_mie_db = 20.0 * (h_mie_l.norm() / h_mie_r.norm()).log10();
    let ild_err_db = (ild_bem_db - ild_mie_db).abs();

    let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
    let fmm_solver = match FmmBemSolver::new(&head) {
        Ok(solver) => solver,
        Err(error) => {
            out.push(fail(
                "bem",
                "3D FMM-BEM Gumerov reciprocity",
                format!("FmmBemSolver::new(head) failed: {error}"),
            ));
            return out;
        }
    };
    let h_fmm_d =
        fmm_solver.solve_direct_hrtf(2500.0, 344.85, r_src, fmm_solver.left_ear_elem, true);
    let h_fmm_r =
        fmm_solver.solve_reciprocal_hrtfs(2500.0, 344.85, &[r_src], fmm_solver.left_ear_elem, true)
            [0];
    let fmm_rel = h_fmm_d.sub(h_fmm_r).norm() / h_fmm_d.norm().max(1e-12);
    let bem_source = strip_line_comments(BLACKWELL_FMM_BEM_CUDA);
    let cuda_zero_fma = bem_source.contains("__dmul_rn")
        && bem_source.contains("__dadd_rn")
        && !bem_source.contains("fma(");

    out.push(with_metric(
        if recip_rel < 1e-11 && fmm_rel < 1e-10 && ild_err_db < 0.75 && cuda_zero_fma {
            pass(
                "bem",
                "3D FMM-BEM Gumerov reciprocity & Mie sphere validation",
                format!(
                    "BEM recip={recip_rel:.2e}, FMM recip={fmm_rel:.2e} ({} octree nodes), ILD={ild_bem_db:.2} vs Mie {ild_mie_db:.2} dB (err {ild_err_db:.2} dB)",
                    fmm_solver.octree.node_count()
                ),
            )
        } else {
            fail(
                "bem",
                "3D FMM-BEM Gumerov reciprocity & Mie sphere validation",
                format!(
                    "recip={recip_rel:.2e}, fmm_recip={fmm_rel:.2e}, ild_err={ild_err_db:.2} dB, cuda_zero_fma={cuda_zero_fma}"
                ),
            )
        },
        json!({
            "bem_recip_rel": recip_rel,
            "fmm_recip_rel": fmm_rel,
            "octree_nodes": fmm_solver.octree.node_count(),
            "ild_bem_db": ild_bem_db,
            "ild_mie_db": ild_mie_db,
            "ild_err_db": ild_err_db,
        }),
    ));

    // 4. Schenck (JASA 1968) CHIEF interior-point regularization at exact ka = pi irregular frequency.
    let f_irreg = c / (2.0 * 0.0875); // ka = pi (~1965.7 Hz)
    let h_chief_d = solver.solve_direct_hrtf(f_irreg, c, r_src, solver.left_ear_elem, false);
    let h_chief_r =
        solver.solve_reciprocal_hrtfs(f_irreg, c, &[r_src], solver.left_ear_elem, false)[0];
    let chief_recip = h_chief_d.sub(h_chief_r).norm() / h_chief_d.norm().max(1e-12);
    let k_irreg = 2.0 * PI * f_irreg / c;
    let g_ref_irreg = helmholtz_green(k_irreg, [0.0, 0.0, 0.0], r_src);
    let h_mie_irreg =
        rigid_sphere_green(k_irreg, 0.0875, r_s, norm3(ear_l), cos_l).div(g_ref_irreg);
    let chief_mie_db = (20.0 * (h_chief_r.norm() / h_mie_irreg.norm()).log10()).abs();
    out.push(with_metric(
        if chief_recip < 1e-11 && chief_mie_db < 1.5 && h_chief_r.norm().is_finite() {
            pass(
                "bem",
                "CHIEF interior-point irregular-frequency suppression (ka = pi)",
                format!(
                    "f={f_irreg:.1} Hz (ka=pi): recip={chief_recip:.2e}, |H_CHIEF| vs Mie err={chief_mie_db:.2} dB"
                ),
            )
        } else {
            fail(
                "bem",
                "CHIEF interior-point irregular-frequency suppression (ka = pi)",
                format!("chief_recip={chief_recip:.2e}, chief_mie_db={chief_mie_db:.2} dB"),
            )
        },
        json!({
            "f_irreg_hz": f_irreg,
            "chief_recip_rel": chief_recip,
            "chief_mie_err_db": chief_mie_db,
        }),
    ));

    out
}

/// Map a DNG parse failure to one Fail check instead of panicking the whole
/// verifier, so later groups (including cuda) still run and `--json` still emits
/// a report.
fn dng_parse_or_fail(bytes: &[u8]) -> Result<abras_core::dng::DngMetadata, Check> {
    abras_core::dng::parse_dng_bytes(bytes).map_err(|error| {
        fail(
            "scan",
            "DNG 1.7 parse",
            format!("parse_dng_bytes failed: {error}"),
        )
    })
}

/// `scan`: 4-stage `abras-scan` photogrammetry-to-FMM-BEM pipeline (DNG 1.7 SubIFD &
/// analytical `OpcodeList2/3` zero-resampling, v7.0 MIPI `RAW10` Distinct-Frame &
/// Clock-Bracket gates, ISO/IEC 7810 ID-1 payment-card tangent-extrapolated metric anchor
/// and privacy mask, Forster `SO(3)` IMU preintegration, OISSR, Chugunov glare separation,
/// GLOMAP, Ozaki-II FP4->FP64 Rolling-Shutter BA, and 2DGS/PGSR -> FMM-BEM handoff).
pub fn scan() -> Vec<Check> {
    use abras_core::bem::TriangleMesh;
    use abras_core::blackwell::TensorBackend;
    use abras_core::burst3d::{
        MAT3_ID, mat3_mul, mat3_transpose, preintegrate_imu_manifold,
        separate_specular_and_micro_depth, so3_exp, so3_log, wronski_oissr_zero_demosaic_fuse,
    };
    use abras_core::dng::{
        BurstFrameMeta, BurstMetaSidecar, COMPRESSION_JPEG_XL, CfaPattern, DngMetadata,
        FixVignetteRadialOpcode, GainMapOpcode, ImuAccelSample, ImuGyroSample, OisSample,
        PHOTOMETRIC_LINEAR_RAW, WarpPlaneCoeffs, WarpRectilinearOpcode, build_synthetic_dng_17,
        demosaic_malvar_he_cutler, pack_mipi_raw10, unpack_mipi_raw10_to_f64, verify_burst_gates,
    };
    use abras_core::scan::{
        BaObservation, CardRegion, ID1_CORNER_RADIUS_MM, ID1_HEIGHT_MM, ID1_WIDTH_MM,
        ISO7816_CHIP_CENTER_X_MM, ISO7816_CHIP_CENTER_Y_MM, MetricGaugeConstraint,
        RelativeRotationEdge, RollingShutterCamera, bundle_adjust_ozaki2_fp4_schur,
        calibrate_payment_card_id1, glomap_so3_rotation_averaging, is_inside_card_privacy_mask,
        run_stage3_to_stage4_to_fmm_bem, sample_surfels_from_mesh,
    };

    let mut out = Vec::new();

    // 1. DNG 1.7 SubIFD + OpcodeList2/3 zero-resampling analytical ray inversion (CA < 0.008 px).
    let synth_meta = DngMetadata {
        dng_version: [1, 7, 0, 0],
        preview_width: 1024,
        preview_height: 768,
        main_width: 8160,
        main_height: 6120,
        bits_per_sample: 16,
        compression: COMPRESSION_JPEG_XL,
        photometric: PHOTOMETRIC_LINEAR_RAW,
        new_subfile_type: 16,
        subifd_routed: true,
        cfa_pattern: Some(CfaPattern::Gbrg),
        black_level: 256.0,
        white_level: 4095.0,
        gain_maps: vec![GainMapOpcode {
            top: 0,
            left: 0,
            bottom: 6120,
            right: 8160,
            plane: 0,
            planes: 4,
            row_pitch: 2,
            col_pitch: 2,
            map_points_v: 2,
            map_points_h: 2,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.25, 1.25, 1.25, 1.25],
        }],
        vignette: Some(FixVignetteRadialOpcode {
            k: [0.22, -0.05, 0.01, 0.0, 0.0],
            cx_hat: 0.5,
            cy_hat: 0.5,
        }),
        warp_rectilinear: Some(WarpRectilinearOpcode {
            planes: vec![
                WarpPlaneCoeffs {
                    k: [1.0005, -0.022, 0.006, 0.0],
                    m: [1e-4, -1e-4],
                },
                WarpPlaneCoeffs {
                    k: [1.0000, -0.020, 0.005, 0.0],
                    m: [1e-4, -1e-4],
                },
                WarpPlaneCoeffs {
                    k: [0.9994, -0.018, 0.004, 0.0],
                    m: [1e-4, -1e-4],
                },
            ],
            cx_hat: 0.5,
            cy_hat: 0.5,
        }),
        // EXIF focal metadata: unused by this CA-cancellation check.
        focal_length_mm: None,
        focal_length_35mm: None,
        focal_plane_x_resolution: None,
        focal_plane_y_resolution: None,
        focal_plane_resolution_unit: None,
    };
    let dng_bytes = build_synthetic_dng_17(&synth_meta);
    let parsed = match dng_parse_or_fail(&dng_bytes) {
        Ok(parsed) => parsed,
        Err(check) => {
            out.push(check);
            return out;
        }
    };
    let Some(w_parsed) = parsed.warp_rectilinear.as_ref() else {
        out.push(fail(
            "scan",
            "DNG 1.7 parse",
            "parsed DNG carries no WarpRectilinear opcode",
        ));
        return out;
    };
    let mut max_ca_px = 0.0_f64;
    let m_diag = 4080.0_f64.hypot(3060.0);
    let (g_xd, g_yd) = w_parsed.distort_norm(0.35, -0.25, 1);
    let g_px = (4080.0 + g_xd * m_diag, 3060.0 + g_yd * m_diag);
    for plane in [0usize, 2usize] {
        let (p_xd, p_yd) = w_parsed.distort_norm(0.35, -0.25, plane);
        let p_px = (4080.0 + p_xd * m_diag, 3060.0 + p_yd * m_diag);
        let (cx, cy) = w_parsed.cancel_lateral_ca_px(p_px.0, p_px.1, 8160.0, 6120.0, plane);
        max_ca_px = max_ca_px.max((cx - g_px.0).hypot(cy - g_px.1));
    }
    let honesty = parsed.honesty_report(64, 0.31, max_ca_px);

    // MIPI RAW10 round-trip + v7.0 Distinct-Frame & Clock-Bracket gates (positive & negative).
    let w_r = 32usize;
    let h_r = 16usize;
    let stride = (w_r / 4) * 5;
    let mut frames = Vec::new();
    let mut frame_metas = Vec::new();
    for f in 0..6usize {
        let vals: Vec<u16> = (0..(w_r * h_r))
            .map(|i| (256 + ((i * 7 + f * 37) % 700)) as u16)
            .collect();
        frames.push(pack_mipi_raw10(&vals, w_r, h_r, stride));
        let t0 = 1_000_000_000i64 + (f as i64) * 40_000_000;
        frame_metas.push(BurstFrameMeta {
            frame_index: f,
            file_name: format!("frame_{f}.raw10"),
            byte_length: stride * h_r,
            row_stride: stride,
            width: w_r,
            height: h_r,
            sensor_timestamp_ns: t0,
            sensor_exposure_time_ns: 4_000_000,
            sensor_sensitivity_iso: 100,
            sensor_rolling_shutter_skew_ns: 36_000_000,
            lens_focus_distance_diopters: 4.5,
            ois_samples: vec![OisSample {
                t_ns: t0 + 10_000_000,
                dx_px: 1.5 * (f as f64).sin(),
                dy_px: 1.2 * (f as f64).cos(),
            }],
        });
    }
    let unpacked = match unpack_mipi_raw10_to_f64(&frames[0], w_r, h_r, stride, 256.0, 1023.0) {
        Ok(unpacked) => unpacked,
        Err(error) => {
            out.push(fail(
                "scan",
                "v7.0 MIPI RAW10 gates",
                format!("unpack_mipi_raw10_to_f64 failed: {error}"),
            ));
            return out;
        }
    };
    let rgb = demosaic_malvar_he_cutler(&unpacked, w_r, h_r, CfaPattern::Gbrg);
    let mut imu_gyro = Vec::new();
    let mut imu_accel = Vec::new();
    for k in 0..200i64 {
        let t = 950_000_000i64 + k * 2_000_000;
        imu_gyro.push(ImuGyroSample {
            t_ns: t,
            wx: 0.05 * ((k as f64) * 0.1).sin(),
            wy: -0.03 * ((k as f64) * 0.13).cos(),
            wz: 0.01,
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
        imu_accel.push(ImuAccelSample {
            t_ns: t,
            ax: 0.0,
            ay: 0.0,
            az: 9.81,
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
    }
    let sidecar = BurstMetaSidecar {
        cfa: "GBRG".into(),
        black_level: 256.0,
        white_level: 4095.0,
        sensor_info_timestamp_source: 1,
        lens_intrinsic_calibration: [6000.0, 6000.0, 4080.0, 3060.0, 0.0],
        frames: frame_metas,
        imu_gyro_uncal: imu_gyro,
        imu_accel_uncal: imu_accel,
    };
    let refs: Vec<&[u8]> = frames.iter().map(|v| v.as_slice()).collect();
    let gate_ok = match verify_burst_gates(&sidecar, &refs) {
        Ok(report) => report,
        Err(error) => {
            out.push(fail(
                "scan",
                "v7.0 MIPI RAW10 gates",
                format!("verify_burst_gates failed: {error}"),
            ));
            return out;
        }
    };
    let mut aliased = refs.clone();
    aliased[4] = aliased[3];
    let gate_bad = match verify_burst_gates(&sidecar, &aliased) {
        Ok(report) => report,
        Err(error) => {
            out.push(fail(
                "scan",
                "v7.0 MIPI RAW10 gates",
                format!("aliased verify_burst_gates failed: {error}"),
            ));
            return out;
        }
    };

    out.push(with_metric(
        if parsed.main_width == 8160
            && parsed.main_height == 6120
            && parsed.subifd_routed
            && max_ca_px < 0.008
            && rgb.len() == w_r * h_r
            && gate_ok.distinct_frames_ok
            && gate_ok.clock_bracket_ok
            && !gate_bad.distinct_frames_ok
        {
            pass(
                "scan",
                "DNG 1.7 OpcodeList2/3 + v7.0 MIPI RAW10 gates",
                format!(
                    "SubIFD={}x{}, analytical 3-plane CA err={max_ca_px:.3e} px (<0.008), 6/6 distinct RAW10 gates pass & alias caught",
                    parsed.main_width, parsed.main_height
                ),
            )
        } else {
            fail(
                "scan",
                "DNG 1.7 OpcodeList2/3 + v7.0 MIPI RAW10 gates",
                format!(
                    "dims={}x{}, ca_err={max_ca_px:.3e}, distinct_ok={}, alias_caught={}",
                    parsed.main_width,
                    parsed.main_height,
                    gate_ok.distinct_frames_ok,
                    !gate_bad.distinct_frames_ok
                ),
            )
        },
        json!({
            "subifd_w": parsed.main_width,
            "subifd_h": parsed.main_height,
            "max_ca_err_px": max_ca_px,
            "distinct_ok": gate_ok.distinct_frames_ok,
            "alias_caught": !gate_bad.distinct_frames_ok,
            "honesty_report": honesty,
        }),
    ));

    // 2. ISO/IEC 7810 ID-1 payment card horizontal & vertical tangent calibration + privacy mask.
    let s = 10.0_f64;
    let x0 = 500.0;
    let y0 = 400.0;
    let w_px = ID1_WIDTH_MM * s;
    let h_px = ID1_HEIGHT_MM * s;
    let margin = ID1_CORNER_RADIUS_MM * s * 1.5;
    let mk_edge = |p0: [f64; 2], p1: [f64; 2]| -> Vec<[f64; 2]> {
        (0..12)
            .map(|i| {
                let t = i as f64 / 11.0;
                [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])]
            })
            .collect()
    };
    let h_top = mk_edge([x0 + margin, y0], [x0 + w_px - margin, y0]);
    let h_right = mk_edge([x0 + w_px, y0 + margin], [x0 + w_px, y0 + h_px - margin]);
    let h_bot = mk_edge([x0 + margin, y0 + h_px], [x0 + w_px - margin, y0 + h_px]);
    let h_left = mk_edge([x0, y0 + margin], [x0, y0 + h_px - margin]);
    let chip = [
        x0 + ISO7816_CHIP_CENTER_X_MM * s,
        y0 + ISO7816_CHIP_CENTER_Y_MM * s,
    ];
    let h_anchor = match calibrate_payment_card_id1(
        [&h_top, &h_right, &h_bot, &h_left],
        Some(chip),
        false,
        CardRegion::Russia,
    ) {
        Ok(anchor) => anchor,
        Err(error) => {
            out.push(fail(
                "scan",
                "ISO/IEC 7810 ID-1 payment card metric anchor + privacy mask",
                format!("horizontal calibrate_payment_card_id1 failed: {error}"),
            ));
            return out;
        }
    };

    let v_top = mk_edge([x0 + margin, y0], [x0 + h_px - margin, y0]);
    let v_right = mk_edge([x0 + h_px, y0 + margin], [x0 + h_px, y0 + w_px - margin]);
    let v_bot = mk_edge([x0 + margin, y0 + w_px], [x0 + h_px - margin, y0 + w_px]);
    let v_left = mk_edge([x0, y0 + margin], [x0, y0 + w_px - margin]);
    let v_anchor = match calibrate_payment_card_id1(
        [&v_top, &v_right, &v_bot, &v_left],
        None,
        true,
        CardRegion::Russia,
    ) {
        Ok(anchor) => anchor,
        Err(error) => {
            out.push(fail(
                "scan",
                "ISO/IEC 7810 ID-1 payment card metric anchor + privacy mask",
                format!("vertical calibrate_payment_card_id1 failed: {error}"),
            ));
            return out;
        }
    };

    let inside_masked = is_inside_card_privacy_mask(&h_anchor, x0 + w_px * 0.5, y0 + h_px * 0.5);
    let outside_clear = !is_inside_card_privacy_mask(&h_anchor, x0 - 40.0, y0 - 40.0);
    let h_err = (h_anchor.meters_per_pixel - 1e-4).abs();
    let v_err = (v_anchor.meters_per_pixel - 1e-4).abs();
    out.push(with_metric(
        if h_err < 1e-10 && v_err < 1e-10 && h_anchor.privacy_masked && inside_masked && outside_clear
        {
            pass(
                "scan",
                "ISO/IEC 7810 ID-1 payment card metric anchor + privacy mask",
                format!(
                    "H/V scale err={h_err:.2e}/{v_err:.2e} m/px (0% corner bias), ISO 7816-2 chip & PAN/CVV mask active"
                ),
            )
        } else {
            fail(
                "scan",
                "ISO/IEC 7810 ID-1 payment card metric anchor + privacy mask",
                format!(
                    "h_err={h_err:.2e}, v_err={v_err:.2e}, inside={inside_masked}, outside_clear={outside_clear}"
                ),
            )
        },
        json!({
            "h_scale_err_m_px": h_err,
            "v_scale_err_m_px": v_err,
            "privacy_masked": h_anchor.privacy_masked,
        }),
    ));

    // 3. Handheld burst 3D physics (Forster SO(3) IMU + Wronski/OISSR + Chugunov glare + micro-baseline depth).
    let mut gyro = Vec::new();
    let mut accel = Vec::new();
    for k in 0..=100i64 {
        let t = k * 5_000_000;
        gyro.push(ImuGyroSample {
            t_ns: t,
            wx: 0.01,
            wy: -0.02,
            wz: 1.03,
            bx: 0.01,
            by: -0.02,
            bz: 0.03,
        });
        accel.push(ImuAccelSample {
            t_ns: t,
            ax: 0.0,
            ay: 0.0,
            az: 0.0,
            bx: 0.0,
            by: 0.0,
            bz: 0.0,
        });
    }
    let pre = preintegrate_imu_manifold(&gyro, &accel, 0, 500_000_000);
    let phi = so3_log(&pre.delta_r);
    let imu_err = (phi[2] - 0.5).abs();

    let bw = 24usize;
    let bh = 24usize;
    let pat = CfaPattern::Gbrg;
    let shifts = [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.0, 0.5),
        (0.5, 0.5),
        (1.0, 0.25),
        (0.25, 1.0),
    ];
    let gt_rgb = |x: f64, y: f64| -> [f64; 3] {
        [
            0.55 + 0.15 * (x * 0.2).sin(),
            0.38 + 0.10 * (y * 0.25).cos(),
            0.26 + 0.08 * ((x + y) * 0.15).sin(),
        ]
    };
    let cfa_frames: Vec<Vec<f64>> = shifts
        .iter()
        .enumerate()
        .map(|(fi, &(dx, dy))| {
            let mut cfa = vec![0.0_f64; bw * bh];
            for y in 0..bh {
                for x in 0..bw {
                    let ch = pat.color_at(x, y);
                    let noise = 0.015 * (((x * 31 + y * 17 + fi * 97) as f64).sin());
                    cfa[y * bw + x] = gt_rgb((x as f64) - dx, (y as f64) - dy)[ch] + noise;
                }
            }
            cfa
        })
        .collect();
    let cfa_refs: Vec<&[f64]> = cfa_frames.iter().map(|v| v.as_slice()).collect();
    let fused = wronski_oissr_zero_demosaic_fuse(&cfa_refs, &shifts, bw, bh, pat, 0.65);
    let mut oissr_mse = 0.0_f64;
    let mut oissr_cnt = 0usize;
    for y in 3..(bh - 3) {
        for x in 3..(bw - 3) {
            let g = gt_rgb(x as f64, y as f64);
            let p = fused[y * bw + x];
            for c in 0..3 {
                oissr_mse += (p[c] - g[c]).powi(2);
                oissr_cnt += 1;
            }
        }
    }
    let oissr_rmse = (oissr_mse / (oissr_cnt as f64)).sqrt();

    let focal_px = 400.0;
    let true_z_m = 0.25;
    let baselines = [
        (0.0000, 0.0000),
        (0.0008, 0.0002),
        (0.0016, -0.0003),
        (0.0024, 0.0004),
        (-0.0012, 0.0006),
        (-0.0020, -0.0005),
    ];
    let diffuse_tex = |x: f64, y: f64| -> f64 {
        0.35 + 0.15 * (x * 0.55).sin() * (y * 0.48).cos() + 0.08 * ((x - y) * 0.35).cos()
    };
    let glare_frames: Vec<Vec<f64>> = baselines
        .iter()
        .map(|&(bx, by)| {
            let mut img = vec![0.0_f64; bw * bh];
            let disp_x = focal_px * bx / true_z_m;
            let disp_y = focal_px * by / true_z_m;
            let spec_cx = 12.0 + 3.2 * disp_x;
            let spec_cy = 12.0 + 3.2 * disp_y;
            for y in 0..bh {
                for x in 0..bw {
                    let d = diffuse_tex((x as f64) + disp_x, (y as f64) + disp_y);
                    let r2 = ((x as f64) - spec_cx).powi(2) + ((y as f64) - spec_cy).powi(2);
                    img[y * bw + x] = d + 0.55 * (-r2 / 2.2).exp();
                }
            }
            img
        })
        .collect();
    let g_refs: Vec<&[f64]> = glare_frames.iter().map(|v| v.as_slice()).collect();
    let sep =
        separate_specular_and_micro_depth(&g_refs, &baselines, bw, bh, focal_px, 0.15, 0.50, 24);
    let glare_err = (sep.diffuse[12 * bw + 12] - diffuse_tex(12.0, 12.0)).abs();
    let mut zs = Vec::new();
    for y in 5..(bh - 5) {
        for x in 5..(bw - 5) {
            zs.push(sep.depth_m[y * bw + x]);
        }
    }
    zs.sort_by(|a, b| a.total_cmp(b));
    let med_z = zs[zs.len() / 2];
    let z_err = (med_z - true_z_m).abs();

    out.push(with_metric(
        if imu_err < 1e-12 && oissr_rmse < 0.02 && glare_err < 0.06 && z_err < 0.035 {
            pass(
                "scan",
                "Forster SO(3) IMU + Wronski/OISSR + Chugunov glare & micro-depth",
                format!(
                    "SO(3) err={imu_err:.2e}, OISSR RMSE={oissr_rmse:.4} (<0.02), glare err={glare_err:.4}, z={med_z:.3}m (true 0.250m)"
                ),
            )
        } else {
            fail(
                "scan",
                "Forster SO(3) IMU + Wronski/OISSR + Chugunov glare & micro-depth",
                format!(
                    "imu_err={imu_err:.2e}, oissr_rmse={oissr_rmse:.4}, glare_err={glare_err:.4}, z_err={z_err:.4}"
                ),
            )
        },
        json!({
            "imu_err_rad": imu_err,
            "oissr_rmse": oissr_rmse,
            "glare_err": glare_err,
            "median_depth_m": med_z,
        }),
    ));

    // 4. GLOMAP SO(3) + Ozaki-II FP4->FP64 Rolling-Shutter Schur BA + 2DGS/PGSR -> FMM-BEM handoff.
    let gt_rots = [
        MAT3_ID,
        so3_exp([0.04, 0.22, -0.03]),
        so3_exp([-0.05, -0.20, 0.02]),
    ];
    let gt_trans = [[0.0, 0.0, 0.35], [-0.08, 0.01, 0.36], [0.08, -0.01, 0.34]];
    let edges = vec![
        RelativeRotationEdge {
            cam_i: 0,
            cam_j: 1,
            r_ij: mat3_mul(&gt_rots[1], &mat3_transpose(&gt_rots[0])),
            weight: 1.0,
        },
        RelativeRotationEdge {
            cam_i: 0,
            cam_j: 2,
            r_ij: mat3_mul(&gt_rots[2], &mat3_transpose(&gt_rots[0])),
            weight: 1.0,
        },
        RelativeRotationEdge {
            cam_i: 1,
            cam_j: 2,
            r_ij: mat3_mul(&gt_rots[2], &mat3_transpose(&gt_rots[1])),
            weight: 1.0,
        },
    ];
    let noisy_init = [
        MAT3_ID,
        mat3_mul(&so3_exp([0.08, -0.06, 0.05]), &gt_rots[1]),
        mat3_mul(&so3_exp([-0.07, 0.09, -0.04]), &gt_rots[2]),
    ];
    let avg_rots = glomap_so3_rotation_averaging(3, &edges, &noisy_init, 40);
    let mut max_glomap_rad = 0.0_f64;
    for c in 0..3 {
        let e = so3_log(&mat3_mul(&avg_rots[c], &mat3_transpose(&gt_rots[c])));
        max_glomap_rad = max_glomap_rad.max((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt());
    }

    let gt_pts = vec![
        [0.0, 0.0, 0.0],
        [0.08560, 0.0, 0.0],
        [0.08560, 0.05398, 0.0],
        [0.0, 0.05398, 0.0],
        [-0.04, -0.03, 0.02],
        [0.03, -0.04, -0.02],
        [-0.03, 0.06, 0.03],
        [0.06, 0.07, -0.03],
    ];
    let mut gt_cams = Vec::new();
    for c in 0..3 {
        gt_cams.push(RollingShutterCamera {
            rot: gt_rots[c],
            trans: gt_trans[c],
            omega_rad_s: [0.05, -0.08, 0.02],
            vel_m_s: [0.01, -0.005, 0.0],
            fx: 3000.0,
            fy: 3000.0,
            cx: 2040.0,
            cy: 1530.0,
            width: 4080.0,
            height: 3060.0,
            vcm_focal_scale: if c == 1 { 1.003 } else { 1.0 },
            rolling_shutter_skew_s: 0.038,
            ois_shift_px: [1.2 * (c as f64), -0.8 * (c as f64)],
        });
    }
    let mut obs = Vec::new();
    for (ci, cam) in gt_cams.iter().enumerate() {
        for (pi, &pt) in gt_pts.iter().enumerate() {
            let rough = cam.project_at_row(pt, 1530.0, None);
            let exact = cam.project_at_row(pt, rough[1], None);
            obs.push(BaObservation {
                cam_idx: ci,
                pt_idx: pi,
                u_px: exact[0],
                v_px: exact[1],
            });
        }
    }
    let mut cams = gt_cams.clone();
    cams[1].trans[0] += 0.004;
    cams[1].rot = mat3_mul(&so3_exp([0.012, -0.010, 0.008]), &cams[1].rot);
    cams[1].vcm_focal_scale = 1.0;
    cams[2].trans[1] -= 0.003;
    let mut pts = gt_pts.clone();
    for (i, p) in pts.iter_mut().enumerate().skip(2) {
        p[0] += 0.0015 * (i as f64).sin();
        p[2] -= 0.0020 * (i as f64).cos();
    }
    let gauges = vec![MetricGaugeConstraint {
        pt_a: 0,
        pt_b: 1,
        target_dist_m: ID1_WIDTH_MM * 1e-3,
        weight: 1e5,
    }];
    eprintln!("scan: bundle adjust ...");
    let ba = bundle_adjust_ozaki2_fp4_schur(&mut cams, &mut pts, &obs, &gauges, None, 10.0, 14);
    eprintln!("scan: bundle adjust done");

    eprintln!("scan: procedural head ...");
    let head = TriangleMesh::procedural_head_with_pinnae(0.0875, 2);
    eprintln!("scan: procedural head done");
    eprintln!("scan: surfels ...");
    let surfels = sample_surfels_from_mesh(&head);
    eprintln!("scan: surfels done ({})", surfels.len());
    eprintln!("scan: stage3->4->FMM-BEM ...");
    let pipe = match run_stage3_to_stage4_to_fmm_bem(
        h_anchor, ba, &surfels, 12, 12, 0.06, 344.85, false,
    ) {
        Ok(pipe) => pipe,
        Err(error) => {
            out.push(fail(
                "scan",
                "Stage 3->4->FMM-BEM",
                format!("run_stage3_to_stage4_to_fmm_bem failed: {error}"),
            ));
            return out;
        }
    };
    eprintln!(
        "scan: stage3->4->FMM-BEM done ({} faces)",
        pipe.mesh_stats.faces
    );
    eprintln!(
        "scan: reciprocal HRTFs ({} elements, accelerated) ...",
        pipe.solver.elements.len()
    );
    let h_l = pipe.solver.solve_reciprocal_hrtfs(
        1000.0,
        344.85,
        &[[0.0, 2.0, 0.0]],
        pipe.solver.left_ear_elem,
        true,
    )[0];
    eprintln!("scan: reciprocal HRTFs done");

    out.push(with_metric(
        if max_glomap_rad < 1e-6
            && ba.schur_backend == TensorBackend::Fp4E2m1Base13
            && ba.final_rms_px < 0.05
            && ba.final_rms_px < ba.initial_rms_px * 0.05
            && ba.metric_scale_error_mm < 0.5
            && pipe.mesh_stats.is_watertight
            && h_l.norm().is_finite()
            && h_l.norm() > 0.5
        {
            pass(
                "scan",
                "GLOMAP + Ozaki-II FP4->FP64 RS-BA + 2DGS->FMM-BEM handoff",
                format!(
                    "GLOMAP err={max_glomap_rad:.2e} rad, BA RMS {:.2}->{:.4} px (FP4 Schur), watertight={} ({} tris), |H_L(1kHz)|={:.3}",
                    ba.initial_rms_px,
                    ba.final_rms_px,
                    pipe.mesh_stats.is_watertight,
                    pipe.mesh_stats.faces,
                    h_l.norm()
                ),
            )
        } else {
            fail(
                "scan",
                "GLOMAP + Ozaki-II FP4->FP64 RS-BA + 2DGS->FMM-BEM handoff",
                format!(
                    "glomap={max_glomap_rad:.2e}, BA {:.2}->{:.4}, scale_err={:.3}mm, watertight={}, |H_L|={:.3}",
                    ba.initial_rms_px,
                    ba.final_rms_px,
                    ba.metric_scale_error_mm,
                    pipe.mesh_stats.is_watertight,
                    h_l.norm()
                ),
            )
        },
        json!({
            "glomap_err_rad": max_glomap_rad,
            "ba_initial_rms_px": ba.initial_rms_px,
            "ba_final_rms_px": ba.final_rms_px,
            "metric_scale_error_mm": ba.metric_scale_error_mm,
            "watertight": pipe.mesh_stats.is_watertight,
            "faces": pipe.mesh_stats.faces,
            "hl_1khz_mag": h_l.norm(),
        }),
    ));

    out
}

/// `mastering`: Wannamaker (1992) / Levinson–Durbin psychoacoustic noise shaping,
/// Klippel (2006) + King–Agerkvist (JAES 2018) transducer assessment, PAE upmixer,
/// Shared-STN Virtual Bass + Micro-Detail, Moore 2016 Unmasking EQ, Punchy ADAA2
/// limiter, parallel raytrace determinism, and UPOLA SHA-256 kernel caching.
///
/// Running every DSP stage here also guarantees their symbols are linked into
/// `abras-verify` and audited for zero FMA by `asm_guard`.
pub fn mastering() -> Vec<Check> {
    use abras_core::atmosphere::AtmosphereCfg;
    use abras_core::enhance::{DetailCfg, EnhanceCfg, EnhanceProcessor, VirtualBassCfg};
    use abras_core::limiter::{Cfg as LimiterCfg, Limiter, LimiterStyle};
    use abras_core::pcm::{BitDepth, Dither, PcmQuantizer};
    use abras_core::plus::{KernelBank, N_IR_ROOM, PlusCfg, PlusProfile};
    use abras_core::room::{
        RoomGeometry, RoomPreset, RoomQuality, raytrace_hoa_histogram,
        raytrace_hoa_histogram_serial, raytrace_hoa_histogram_with_cuda,
    };
    use abras_core::tp::Ratio;
    use abras_core::transducer::{TransducerMonitor, TransducerProfile};
    use abras_core::unmask::{UnmaskCfg, UnmaskEq};
    use abras_core::upmix::{UpmixCfg, Upmixer};
    use std::f64::consts::PI;
    use std::sync::Arc;

    let mut out = Vec::new();
    let sr = 48_000u32;

    // 1. Wannamaker (1992) & Levinson–Durbin ISO-226 psychoacoustic noise shaping (48/96/192 kHz).
    let band_power_db = |err: &[f64], rate: u32| -> f64 {
        let start = 4096usize;
        let len = 4096usize;
        let mut sum_p = 0.0;
        let mut cnt = 0usize;
        for f in (1100..5000).step_by(100) {
            let w = 2.0 * PI * (f as f64) / (rate as f64);
            let mut re = 0.0;
            let mut im = 0.0;
            for (k, &v) in err[start..start + len].iter().enumerate() {
                let ang = w * (k as f64);
                re += v * ang.cos();
                im += v * ang.sin();
            }
            sum_p += (re * re + im * im) / ((len as f64) * (len as f64));
            cnt += 1;
        }
        10.0 * (sum_p / (cnt as f64) + 1e-30).log10()
    };
    let mut drops = Vec::new();
    let mut wan_ok = true;
    for &(rate, min_drop) in &[(48_000u32, 15.0f64), (96_000, 18.0), (192_000, 20.0)] {
        let n = 12_288usize;
        let amp = 10.0_f64.powf(-90.0 / 20.0);
        let src: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * PI * 1000.0 * (i as f64) / (rate as f64)).sin())
            .collect();
        let (mut lw, mut rw) = (src.clone(), src.clone());
        PcmQuantizer::new(BitDepth::S16, Dither::Wannamaker, rate)
            .unwrap()
            .process(&mut lw, &mut rw);
        let (mut lt, mut rt) = (src.clone(), src.clone());
        PcmQuantizer::new(BitDepth::S16, Dither::Triangular, rate)
            .unwrap()
            .process(&mut lt, &mut rt);
        let ew: Vec<f64> = lw
            .iter()
            .zip(&src)
            .map(|(&q, &x)| (q - x) * 32_768.0)
            .collect();
        let et: Vec<f64> = lt
            .iter()
            .zip(&src)
            .map(|(&q, &x)| (q - x) * 32_768.0)
            .collect();
        let drop = band_power_db(&et, rate) - band_power_db(&ew, rate);
        drops.push((rate, drop));
        if drop < min_drop {
            wan_ok = false;
        }
    }
    out.push(with_metric(
        if wan_ok {
            pass(
                "mastering",
                "Wannamaker & Levinson-Durbin psychoacoustic noise shaping",
                format!(
                    "1-5 kHz floor drop vs TPDF: 48k={:.1} dB, 96k={:.1} dB, 192k={:.1} dB",
                    drops[0].1, drops[1].1, drops[2].1
                ),
            )
        } else {
            fail(
                "mastering",
                "Wannamaker & Levinson-Durbin psychoacoustic noise shaping",
                format!("noise floor drop below spec: {drops:?}"),
            )
        },
        json!({ "drop_48k_db": drops[0].1, "drop_96k_db": drops[1].1, "drop_192k_db": drops[2].1 }),
    ));

    // 2. Klippel (2006) + King–Agerkvist (JAES 2018) electro-mechanical-thermal transducer ODE.
    let mut mon_lo = TransducerMonitor::new(TransducerProfile::StudioMonitor5In, sr).unwrap();
    let mut mon_hi = TransducerMonitor::new(TransducerProfile::StudioMonitor5In, sr).unwrap();
    let n_tr = 48_000usize;
    let tone_lo: Vec<f64> = (0..n_tr)
        .map(|i| 0.05 * (2.0 * PI * 55.0 * (i as f64) / (sr as f64)).sin())
        .collect();
    let tone_hi: Vec<f64> = (0..n_tr)
        .map(|i| 0.85 * (2.0 * PI * 55.0 * (i as f64) / (sr as f64)).sin())
        .collect();
    mon_lo.push(&tone_lo, &tone_lo);
    mon_hi.push(&tone_hi, &tone_hi);
    let r_lo = mon_lo.summarize();
    let r_hi = mon_hi.summarize();
    let tr_ok = r_hi.peak_excursion_mm > r_lo.peak_excursion_mm * 5.0
        && r_hi.thermal_rise_c > r_lo.thermal_rise_c * 10.0
        && r_hi.est_thd_pct > r_lo.est_thd_pct * 3.0;
    out.push(with_metric(
        if tr_ok {
            pass(
                "mastering",
                "Klippel + King-Agerkvist nonlinear transducer assessment",
                format!(
                    "55 Hz drive: excursion {:.2}->{:.2} mm ({:.0}% Xmax), dT={:.2} C, THD {:.2}%->{:.2}%",
                    r_lo.peak_excursion_mm,
                    r_hi.peak_excursion_mm,
                    r_hi.peak_excursion_pct_xmax,
                    r_hi.thermal_rise_c,
                    r_lo.est_thd_pct,
                    r_hi.est_thd_pct
                ),
            )
        } else {
            fail(
                "mastering",
                "Klippel + King-Agerkvist nonlinear transducer assessment",
                format!("unexpected response: lo={r_lo:?} hi={r_hi:?}"),
            )
        },
        json!({
            "peak_excursion_mm": r_hi.peak_excursion_mm,
            "thermal_rise_c": r_hi.thermal_rise_c,
            "thd_pct": r_hi.est_thd_pct,
        }),
    ));

    // 3. Full opt-in mastering chain (PAE upmix + Shared-STN VBass/Detail + Moore Unmask + Punchy ADAA2 Limiter).
    let n_sig = 8192usize;
    let mut l: Vec<f64> = (0..n_sig)
        .map(|i| {
            let t = (i as f64) / (sr as f64);
            0.45 * (2.0 * PI * 65.0 * t).sin()
                + 0.35 * (2.0 * PI * 440.0 * t).sin()
                + 0.30 * (2.0 * PI * 2800.0 * t).sin()
        })
        .collect();
    let mut r: Vec<f64> = (0..n_sig)
        .map(|i| {
            let t = (i as f64) / (sr as f64);
            0.45 * (2.0 * PI * 65.0 * t).sin()
                + 0.35 * (2.0 * PI * 440.0 * t + 0.25).sin()
                + 0.28 * (2.0 * PI * 3100.0 * t).sin()
        })
        .collect();
    let mut upmix = Upmixer::new(
        UpmixCfg {
            enable: true,
            ..UpmixCfg::default()
        },
        sr,
    );
    let mut up_out = [
        vec![0.0; n_sig],
        vec![0.0; n_sig],
        vec![0.0; n_sig],
        vec![0.0; n_sig],
        vec![0.0; n_sig],
        vec![0.0; n_sig],
        vec![0.0; n_sig],
        vec![0.0; n_sig],
    ];
    upmix.process(&l, &r, &mut up_out);
    let up_ok = up_out.iter().all(|ch| ch.iter().all(|v| v.is_finite()));

    let enh_cfg = EnhanceCfg {
        vbass: VirtualBassCfg {
            enable: true,
            ..VirtualBassCfg::default()
        },
        detail: DetailCfg {
            enable: true,
            ..DetailCfg::default()
        },
    };
    let mut stn_enh = EnhanceProcessor::new(sr, enh_cfg);
    stn_enh.process(&mut l, &mut r);
    // Shared-STN is causal with 13,310 samples (~13.3 k) of STN latency at 48 kHz; drain the
    // pipeline so the check sees the signal rather than the pre-roll. Core uses the same
    // process+flush pattern.
    let (stn_tail_l, stn_tail_r) = stn_enh.flush();
    l.extend_from_slice(&stn_tail_l);
    r.extend_from_slice(&stn_tail_r);

    let mut unmask = UnmaskEq::new(
        UnmaskCfg {
            enable: true,
            ..UnmaskCfg::default()
        },
        sr,
    );
    let mut unm_l = Vec::with_capacity(n_sig);
    let mut unm_r = Vec::with_capacity(n_sig);
    unmask.process(&l, &r, &mut unm_l, &mut unm_r);
    unmask.flush(&mut unm_l, &mut unm_r);

    let lim_cfg = LimiterCfg {
        enable: true,
        ceiling_db: -1.0,
        ratio: Ratio::X8,
        style: LimiterStyle::Punchy,
        clip_drive_db: 2.0,
        ..LimiterCfg::default()
    };
    let mut lim = Limiter::enabled(lim_cfg, sr, 2);
    lim.process(&mut [&mut unm_l[..], &mut unm_r[..]]);
    let tail = lim.flush();
    let peak = unm_l
        .iter()
        .chain(&unm_r)
        .chain(tail[0].iter())
        .chain(tail[1].iter())
        .fold(0.0f64, |m, &v| m.max(v.abs()));
    let ceiling_lin = 10.0_f64.powf(-1.0 / 20.0);
    let chain_ok = up_ok
        && unm_l.iter().chain(&unm_r).all(|v| v.is_finite())
        && tail[0].iter().chain(&tail[1]).all(|v| v.is_finite())
        && peak > 0.05
        && peak <= ceiling_lin + 1e-3;
    out.push(with_metric(
        if chain_ok {
            pass(
                "mastering",
                "PAE Upmix + Shared-STN + Moore Unmask + Punchy ADAA2",
                format!("all stages finite, sample peak={peak:.4} <= -1.0 dBTP ceiling ({ceiling_lin:.4})"),
            )
        } else {
            fail(
                "mastering",
                "PAE Upmix + Shared-STN + Moore Unmask + Punchy ADAA2",
                format!("up_ok={up_ok}, peak={peak:.4} vs ceiling {ceiling_lin:.4}"),
            )
        },
        json!({ "peak": peak, "ceiling_lin": ceiling_lin }),
    ));

    // 4. Parallel native HOA raytracing thread-invariance + UPOLA room tail + SHA-256
    //    KernelBank cache.
    let geom = RoomGeometry::from_preset(RoomPreset::ControlRoom);
    let atm = AtmosphereCfg::default();
    let src = [4.2, 3.6, 1.35];
    let h_par = raytrace_hoa_histogram(&geom, &atm, src, 256, 24, 128, 0.002, 0xCAFE_BABE);
    let h_ser = raytrace_hoa_histogram_serial(&geom, &atm, src, 256, 24, 128, 0.002, 0xCAFE_BABE);
    let rt_exact = h_par.len() == h_ser.len()
        && h_par.iter().zip(&h_ser).all(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        });
    // 4a. The CUDA-dispatched histogram entry point (`use_cuda=false`) must be the
    //     native tracer bit-for-bit. This is its named verifier consumer: production
    //     has no caller, so without it the dispatcher is silently dead code.
    let h_dispatch =
        raytrace_hoa_histogram_with_cuda(&geom, &atm, src, 256, 24, 128, 0.002, 0xCAFE_BABE, false);
    let dispatch_exact = h_dispatch.len() == h_par.len()
        && h_dispatch.iter().zip(&h_par).all(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        });

    let mut cfg_room = PlusCfg::from_profile(PlusProfile::Studio);
    cfg_room.room_preset = RoomPreset::ControlRoom;
    cfg_room.room_quality = RoomQuality::Preview;
    let b1 = KernelBank::synthesize_cached(cfg_room.clone(), sr, None, None);
    let b2 = KernelBank::synthesize_cached(cfg_room, sr, None, None);
    let n_ir = b1.ir_l[0].len();
    let cache_hit = Arc::ptr_eq(&b1, &b2) && n_ir == N_IR_ROOM;
    out.push(with_metric(
        if rt_exact && cache_hit {
            pass(
                "mastering",
                "Parallel native raytracing + UPOLA SHA-256 KernelBank cache",
                format!(
                    "parallel vs serial raytrace 0-bit diff, ControlRoom N_IR={} ({:.1} ms), Arc::ptr_eq cache hit",
                    n_ir,
                    (n_ir as f64) * 1000.0 / (sr as f64)
                ),
            )
        } else {
            fail(
                "mastering",
                "Parallel native raytracing + UPOLA SHA-256 KernelBank cache",
                format!("rt_exact={rt_exact}, cache_hit={cache_hit}, n_ir={n_ir}"),
            )
        },
        json!({ "rt_bit_exact": rt_exact, "cache_hit": cache_hit, "n_ir": n_ir }),
    ));

    out.push(with_metric(
        if dispatch_exact {
            pass(
                "mastering",
                "Raytrace HOA histogram CUDA dispatcher CPU fallback is bit-exact",
                format!(
                    "raytrace_hoa_histogram_with_cuda(use_cuda=false) vs native tracer: \
                     0-bit diff over {} time bins x {} HOA channels",
                    h_par.len(),
                    h_par.first().map(|bin| bin.len()).unwrap_or(0)
                ),
            )
        } else {
            fail(
                "mastering",
                "Raytrace HOA histogram CUDA dispatcher CPU fallback is bit-exact",
                format!(
                    "dispatcher returned {} bins for {} native bins, or a sample differs",
                    h_dispatch.len(),
                    h_par.len()
                ),
            )
        },
        json!({
            "bins": h_par.len(),
            "channels": h_par.first().map(|bin| bin.len()).unwrap_or(0),
            "bit_exact": dispatch_exact,
        }),
    ));

    out
}

/// Read interleaved `f32` samples from a RIFF/WAVE file (the CLI's `--format wav
/// --depth f32` output). Chunk sizes are honoured, not assumed to be 44 bytes.
#[cfg(feature = "cuda")]
fn read_wav_f32(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    parse_wav_f32(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Test-only switch that disables the truncated-data-chunk guard so its test can
/// be shown to discriminate. Only the explicit values `1`/`true` enable it.
#[cfg(all(feature = "cuda", test))]
fn wav_truncation_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_WAV_TRUNCATED").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(all(feature = "cuda", not(test)))]
fn wav_truncation_sabotage() -> bool {
    false
}

/// Parse an interleaved little-endian `f32` RIFF/WAVE payload. A `data` chunk
/// that claims more bytes than the file holds is a truncated render, not a short
/// one: clamping it to EOF would let two equally truncated CPU/GPU outputs
/// compare equal and pass the parity gate.
#[cfg(feature = "cuda")]
fn parse_wav_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = pos + 8;
        if id == b"data" {
            let end = body
                .checked_add(size)
                .ok_or_else(|| format!("data chunk size {size} overflows the address space"))?;
            if end > bytes.len() && !wav_truncation_sabotage() {
                return Err(format!(
                    "data chunk claims {size} bytes but only {} remain in the file",
                    bytes.len() - body
                ));
            }
            let end = end.min(bytes.len());
            let mut out = Vec::with_capacity((end - body) / 4);
            for chunk in bytes[body..end].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            return Ok(out);
        }
        pos = body.saturating_add(size).saturating_add(size & 1);
    }
    Err("no data chunk".into())
}

/// CUDA stages the end-to-end CLI gate must see on the GPU, as bare
/// `cuda_report` stage names. The e2e runs three invocations and aggregates
/// their reports, because no single plus-render configuration reaches all of
/// these stages:
///
/// * `--room control-room --room-quality preview`:
///   `fdtd-beta`, `raytrace-hoa-bands`, `fft`
/// * the same plus `--exact-ntt`: `fdtd-beta`, `raytrace-hoa-bands`, `ntt`
/// * anechoic plus `--head-mesh <procedural.obj>`:
///   `bem-head-mesh`, `bem-solid-angle`, `bem-matvec`, `fft`
///
/// The room render drives the per-wall admittance solver and records
/// `fdtd-beta` (bit-identical to `FdtdSolver3d::simulate_with_beta_map`); the
/// uniform `fdtd` and parallel-RLC `fdtd-rlc` stages are the other production
/// spellings of the same device solve, so any one of them satisfies the FDTD
/// family. Requiring the literal `fdtd` would fail a healthy all-GPU render.
///
/// `raytrace-hoa` (the single-band tracer) is a different production stage
/// that this render path never runs, and `ozaki2` has no CLI plus-render
/// entry; both have their own live parity checks below, but requiring them
/// here would fail a healthy all-GPU run.
#[cfg(feature = "cuda")]
const CUDA_E2E_REQUIRED_STAGES: [(&str, &[&str]); 7] = [
    ("bem-head-mesh", &["bem-head-mesh"]),
    ("bem-matvec", &["bem-matvec"]),
    ("bem-solid-angle", &["bem-solid-angle"]),
    ("fdtd", &["fdtd", "fdtd-beta", "fdtd-rlc"]),
    ("fft", &["fft"]),
    ("ntt", &["ntt"]),
    ("raytrace-hoa-bands", &["raytrace-hoa-bands"]),
];

/// Test-only switch that disables the alternative production spellings of a
/// required stage, restoring the literal-only match. Only `1`/`true` enables it.
#[cfg(all(feature = "cuda", test))]
fn e2e_stage_alias_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_E2E_STAGE_ALIAS").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(all(feature = "cuda", not(test)))]
fn e2e_stage_alias_sabotage() -> bool {
    false
}

/// Test-only switch that injects one required-stage CPU fallback line (`fft`)
/// into the aggregated e2e reports, so the required-stage fallback rule is
/// shown red before it counts. Production builds return `false`: a shipped
/// binary must not let an environment variable change its verdict (the same
/// convention as `ABRAS_SABOTAGE_E2E_STAGE_ALIAS`).
#[cfg(all(feature = "cuda", test))]
fn e2e_required_fallback_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_E2E_REQUIRED_FALLBACK").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(all(feature = "cuda", not(test)))]
fn e2e_required_fallback_sabotage() -> bool {
    false
}

/// Whether a required stage family saw the GPU: either its canonical label or,
/// unless the test-only alias ablation is armed, any accepted production spelling.
#[cfg(feature = "cuda")]
fn stage_family_satisfied(label: &str, accepted: &[&str], seen: &[&str]) -> bool {
    if seen.contains(&label) {
        return true;
    }
    !e2e_stage_alias_sabotage() && accepted.iter().any(|name| seen.contains(name))
}

/// The stage name on a strict `[cuda] stage <name>: GPU …` line. Any other
/// line is `None`. A line that also carries `CPU fallback` is deliberately not
/// a GPU sighting: a stage reports that shape when one call succeeded on the
/// device and a later call fell back, and the gate must not pass on it.
#[cfg(feature = "cuda")]
fn gpu_stage_name(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("[cuda] stage ")?;
    let (name, state) = rest.split_once(':')?;
    (state.trim_start().starts_with("GPU") && !line.contains("CPU fallback")).then_some(name)
}

/// Distinct stage names that reached the GPU in any invocation's report.
#[cfg(feature = "cuda")]
fn gpu_stage_names(reports: &[String]) -> Vec<&str> {
    let mut seen: Vec<&str> = reports
        .iter()
        .flat_map(|r| r.lines())
        .filter_map(gpu_stage_name)
        .collect();
    seen.sort_unstable();
    seen.dedup();
    seen
}

/// The stage name on a `[cuda] stage <name>: … CPU fallback` line: either the
/// pure fallback shape or the mixed GPU + fallback line (a stage that ran on
/// the device once and fell back later). `None` for every other line.
#[cfg(feature = "cuda")]
fn cpu_fallback_stage_name(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("[cuda] stage ")?;
    let (name, state) = rest.split_once(':')?;
    state.contains("CPU fallback").then_some(name)
}

/// Required stages the aggregated reports never showed on the GPU. A stage
/// that fell back appears only as `stage <name>: CPU fallback (…)` (or in the
/// mixed GPU + fallback line, which `gpu_stage_name` rejects), so it is
/// reported missing here.
#[cfg(feature = "cuda")]
fn missing_gpu_stages(reports: &[String]) -> Vec<&'static str> {
    let seen = gpu_stage_names(reports);
    CUDA_E2E_REQUIRED_STAGES
        .iter()
        .filter(|(label, accepted)| !stage_family_satisfied(label, accepted, &seen))
        .map(|(label, _)| *label)
        .collect()
}

/// Required-stage families whose accepted spelling appears on a `CPU
/// fallback` line. A fallback of a stage outside [`CUDA_E2E_REQUIRED_STAGES`]
/// (e.g. `magls-diffuse` below its measured GPU crossover) is documented
/// behavior and must not fail the gate: every required stage still ran on the
/// device, and the size gate chose the CPU path deliberately.
#[cfg(feature = "cuda")]
fn required_stage_fallbacks(reports: &[String]) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = reports
        .iter()
        .flat_map(|r| r.lines())
        .filter_map(cpu_fallback_stage_name)
        .flat_map(|name| {
            let seen = [name];
            CUDA_E2E_REQUIRED_STAGES
                .iter()
                .filter(|(label, accepted)| stage_family_satisfied(label, accepted, &seen))
                .map(|(label, _)| *label)
                .collect::<Vec<_>>()
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Every `[cuda] stage …: CPU fallback` line in every invocation, including
/// mixed GPU + fallback lines. Counted for the report; only fallbacks of
/// required stages fail the gate ([`required_stage_fallbacks`]).
#[cfg(feature = "cuda")]
fn cpu_fallback_lines(reports: &[String]) -> usize {
    reports
        .iter()
        .map(|r| {
            r.lines()
                .filter(|l| l.starts_with("[cuda] stage ") && l.contains("CPU fallback"))
                .count()
        })
        .sum()
}

/// The reports the end-to-end gate evaluates. The test-only sabotage switch
/// appends one required-stage (`fft`) fallback line; production builds never
/// inject, so the shipped verdict is unchanged.
#[cfg(feature = "cuda")]
fn e2e_gate_reports(mut reports: Vec<String>) -> Vec<String> {
    if e2e_required_fallback_sabotage() {
        reports.push(
            "[cuda] stage fft: CPU fallback (1 call(s); \
             ABRAS_SABOTAGE_E2E_REQUIRED_FALLBACK)"
                .to_string(),
        );
    }
    reports
}

/// End-to-end CLI render: one short programme through three `abras --mode plus`
/// invocations, aggregating their `cuda_report` output. No single configuration
/// reaches every stage, so the gate requires the union:
///
/// 1. room render, CPU and `--cuda`, whose float samples must agree at the
///    tolerance the in-tree synthesis note measured (~1.4e-4);
/// 2. the same room render with `--exact-ntt`, to exercise the device-resident
///    Goldilocks NTT;
/// 3. an anechoic render with `--head-mesh`, to exercise the FMM BEM head.
///
/// Every required stage must appear as `GPU` in at least one invocation. A
/// required stage that reports `CPU fallback` — alone or mixed into a line
/// with a GPU sighting — fails the gate. Fallbacks of stages outside the
/// required set (e.g. `magls-diffuse` below its measured GPU crossover) are
/// documented in the pass detail and do not fail: the required device work
/// still ran, and the size gate chose the CPU path deliberately.
/// Missing prerequisite for the end-to-end check: a Skip normally, but a FAIL when the
/// gate demanded CUDA explicitly. A require-mode gate must never exit green on a check
/// that never ran. Pure over its inputs so both arms are testable without a device.
#[cfg(feature = "cuda")]
fn cuda_prerequisite(require_cuda: bool, name: &str, detail: String) -> Check {
    if require_cuda {
        fail("cuda", name, detail)
    } else {
        skip("cuda", name, detail)
    }
}

#[cfg(feature = "cuda")]
fn cuda_cli_end_to_end(require_cuda: bool) -> Check {
    use std::process::{Command, Stdio};

    const NAME: &str = "Live CLI end-to-end --cuda room render parity";
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return cuda_prerequisite(require_cuda, NAME, e.to_string()),
    };
    let Some(dir) = exe.parent() else {
        return cuda_prerequisite(
            require_cuda,
            NAME,
            "verifier has no parent directory".to_string(),
        );
    };
    // The binary runs from target/debug; a unit-test binary runs from
    // target/debug/build/<pkg>/<hash>/out. Walk up so both find the same CLI.
    let cli_name = if cfg!(windows) { "abras.exe" } else { "abras" };
    let Some(cli) = dir
        .ancestors()
        .take(5)
        .map(|d| d.join(cli_name))
        .find(|p| p.is_file())
    else {
        return cuda_prerequisite(
            require_cuda,
            NAME,
            "sibling `abras` binary not built; build the workspace to run the end-to-end check"
                .to_string(),
        );
    };
    let ffmpeg = std::env::var("ABRAS_FFMPEG").unwrap_or_else(|_| "ffmpeg".to_string());
    let ffmpeg_ok = Command::new(&ffmpeg)
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ffmpeg_ok {
        return cuda_prerequisite(require_cuda, NAME, format!("{ffmpeg} not available"));
    }

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!("abras-cuda-e2e-{}-{stamp}", std::process::id()));
    let input = root.join("e2e_input.wav");
    let head_obj = root.join("procedural-head.obj");
    let cpu_dir = root.join("cpu");
    let gpu_dir = root.join("gpu");
    let gpu_ntt_dir = root.join("gpu-ntt");
    let gpu_mesh_dir = root.join("gpu-mesh");
    let setup = (|| -> Result<(), String> {
        for dir in [&cpu_dir, &gpu_dir, &gpu_ntt_dir, &gpu_mesh_dir] {
            std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        // The CLI takes a path, not a built-in mesh. Write a procedural head
        // with 512 elements (> the 192-element FMM cutoff) so the invocation
        // exercises the FMM operator, not only the small dense fallback.
        let mesh = abras_core::bem::TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
        std::fs::write(&head_obj, mesh.to_obj_string())
            .map_err(|e| format!("write {}: {e}", head_obj.display()))?;
        // 5.1, not stereo: `BinauralPlus::process` passes `MASK_STEREO` through
        // untouched, so a stereo input would exercise the room synthesis but never
        // convolve it. Six channels force the UPOLA FFT path that is under test.
        let mut wav = abras_core::wav::WavWriter::create(&input, 48_000, 6, 32, true, Some(0x3F))
            .map_err(|e| format!("create input wav: {e}"))?;
        let frames = 19_200usize; // 0.4 s
        let tones = [440.0_f64, 554.0, 659.0, 80.0, 880.0, 988.0];
        let mut pcm = Vec::with_capacity(frames * tones.len() * 4);
        for n in 0..frames {
            let t = n as f64 / 48_000.0;
            for tone in tones {
                let s = 0.2 * (2.0 * std::f64::consts::PI * tone * t).sin();
                pcm.extend_from_slice(&(s as f32).to_le_bytes());
            }
        }
        wav.write(&pcm)
            .map_err(|e| format!("write input wav: {e}"))?;
        wav.finish().map_err(|e| format!("finish input wav: {e}"))?;
        Ok(())
    })();
    if let Err(e) = setup {
        let _ = std::fs::remove_dir_all(&root);
        return fail("cuda", NAME, e);
    }

    let run = |extra: &[&str], out_dir: &std::path::Path| -> Result<String, String> {
        let mut cmd = Command::new(&cli);
        cmd.arg("--mode")
            .arg("plus")
            .arg("--format")
            .arg("wav")
            .arg("--depth")
            .arg("f32")
            .args(extra)
            .arg("-o")
            .arg(out_dir)
            .arg(&input);
        let out = cmd
            .output()
            .map_err(|e| format!("spawn {}: {e}", cli.display()))?;
        if !out.status.success() {
            return Err(format!(
                "{} exited {:?}: {}",
                cli.display(),
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(String::from_utf8_lossy(&out.stderr).into_owned())
    };

    let result = (|| -> Result<(f64, f64, f64, Vec<String>), String> {
        let room = ["--room", "control-room", "--room-quality", "preview"];
        let _cpu_err = run(&room, &cpu_dir)?;

        let mut room_gpu = room.to_vec();
        room_gpu.push("--cuda");
        let gpu_err = run(&room_gpu, &gpu_dir)?;

        // The exact NTT is a different convolution path; the room render is
        // kept so `fdtd` and `raytrace-hoa-bands` are exercised alongside it.
        let mut room_ntt = room.to_vec();
        room_ntt.push("--cuda");
        room_ntt.push("--exact-ntt");
        let ntt_err = run(&room_ntt, &gpu_ntt_dir)?;

        // Anechoic (the CLI default) plus a generated head mesh. Deliberately
        // no `--room`: the room and BEM-head paths are orthogonal, and the
        // room + custom-mesh configuration is refused elsewhere.
        let head_path = head_obj
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 mesh path: {}", head_obj.display()))?;
        let mesh_gpu = ["--cuda", "--head-mesh", head_path];
        let mesh_err = run(&mesh_gpu, &gpu_mesh_dir)?;

        let reports = e2e_gate_reports(vec![gpu_err, ntt_err, mesh_err]);
        let name = input.file_name().unwrap();
        for dir in [&gpu_dir, &gpu_ntt_dir, &gpu_mesh_dir] {
            if !dir.join(name).is_file() {
                return Err(format!("{} produced no output wav", dir.display()));
            }
        }
        let cpu = read_wav_f32(&cpu_dir.join(name))?;
        let gpu = read_wav_f32(&gpu_dir.join(name))?;
        if cpu.len() != gpu.len() {
            return Err(format!(
                "sample counts differ: cpu {} vs gpu {}",
                cpu.len(),
                gpu.len()
            ));
        }
        let mut max_diff = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f64;
        for (&a, &b) in cpu.iter().zip(&gpu) {
            if !a.is_finite() || !b.is_finite() {
                return Err("non-finite sample in CPU or GPU render".into());
            }
            peak = peak.max(a.abs() as f64);
            let d = (a as f64 - b as f64).abs();
            max_diff = max_diff.max(d);
            sum_sq += d * d;
        }
        let rms = (sum_sq / cpu.len().max(1) as f64).sqrt();
        Ok((max_diff, peak, rms, reports))
    })();
    let _ = std::fs::remove_dir_all(&root);

    match result {
        Err(e) => fail("cuda", NAME, e),
        Ok((max_diff, peak, rms, reports)) => {
            let seen = gpu_stage_names(&reports);
            let missing = missing_gpu_stages(&reports);
            let required_fallbacks = required_stage_fallbacks(&reports);
            let fallbacks = cpu_fallback_lines(&reports);
            let gpu_report = reports
                .iter()
                .flat_map(|r| r.lines())
                .filter(|l| l.starts_with("[cuda]"))
                .collect::<Vec<_>>()
                .join(" | ");
            if !missing.is_empty() || !required_fallbacks.is_empty() {
                return fail(
                    "cuda",
                    NAME,
                    format!(
                        "GPU invocations did not use every required stage (GPU stages: {}/{} {:?}; missing: {:?}; required-stage fallback(s): {required_fallbacks:?}; fallback lines: {fallbacks}); report: {gpu_report}",
                        seen.len(),
                        CUDA_E2E_REQUIRED_STAGES.len(),
                        seen,
                        missing
                    ),
                );
            }
            // 1e-3 leaves ~7x headroom over the ~1.4e-4 synthesis-order delta recorded
            // in the in-tree parity test, and still rejects a CPU/GPU render mismatch
            // an order of magnitude smaller than the programme's own peak. The peak
            // floor keeps an empty or silent render from passing: 0 samples compare
            // equal, and silence on both sides is not parity.
            const MAX_ABS: f64 = 1e-3;
            const MIN_PEAK: f64 = 1e-4;
            let ok = max_diff <= MAX_ABS && peak > MIN_PEAK;
            with_metric(
                if ok {
                    pass(
                        "cuda",
                        NAME,
                        format!(
                            "max |gpu - cpu| = {max_diff:.3e} (<= 1e-3), peak = {peak:.4}, rms = {rms:.3e}; {}/{} required stages GPU across 3 invocations, {fallbacks} documented non-required fallback line(s)",
                            seen.len(),
                            CUDA_E2E_REQUIRED_STAGES.len()
                        ),
                    )
                } else {
                    fail(
                        "cuda",
                        NAME,
                        format!(
                            "max |gpu - cpu| = {max_diff:.3e} (<= {MAX_ABS:.0e} required), \
                             peak = {peak:.4} (> {MIN_PEAK:.0e} required), rms = {rms:.3e}; \
                             report: {gpu_report}"
                        ),
                    )
                },
                json!({
                    "max_abs_diff": max_diff,
                    "peak": peak,
                    "rms_diff": rms,
                    "tolerance": MAX_ABS,
                    "gpu_stages": seen.len(),
                    "required_stages": CUDA_E2E_REQUIRED_STAGES.len(),
                    "stage_names": seen,
                    "invocations": 3,
                    "required_stage_fallbacks": required_fallbacks,
                    "fallback_lines": fallbacks,
                }),
            )
        }
    }
}

/// Live parity for the real-input and real-output Stockham entry points the
/// plus renderer drives (`rfft_buf`/`irfft_buf` in plus.rs). The complex
/// checks above call `run_stockham_fft_f64` with an explicit imaginary lane;
/// these wrappers are separate device code and get their own CPU reference.
#[cfg(feature = "cuda")]
fn stockham_real_fft_checks(rt: &abras_cuda::AbrasCudaRuntime) -> Vec<Check> {
    let mut out = Vec::new();
    let n = 256usize;
    let plan = abras_core::fft::FftPlan::new(n);
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64;
            0.6 * (t * 0.11).sin() + 0.25 * (t * 0.37).cos() - 0.1 * (t * 0.03).sin()
        })
        .collect();
    let mut scratch = vec![abras_core::fft::Complex::new(0.0, 0.0); n];
    let mut cpu_bins = vec![abras_core::fft::Complex::new(0.0, 0.0); n / 2 + 1];
    plan.rfft(&x, &mut scratch, &mut cpu_bins);

    match rt.run_stockham_fft_f64_real_input(&x, false) {
        // The wrapper returns the full `n`-point complex transform (the caller keeps
        // `n/2 + 1` bins), not the half spectrum.
        Ok((re, im)) if re.len() != n || im.len() != n => out.push(fail(
            "cuda",
            "Live GPU Stockham real-input FFT parity",
            format!(
                "GPU returned {} re / {} im values, expected the full {n}-point transform",
                re.len(),
                im.len()
            ),
        )),
        Ok((re, im)) => {
            let max_diff = cpu_bins
                .iter()
                .enumerate()
                .map(|(k, c)| (c.re - re[k]).hypot(c.im - im[k]))
                .fold(0.0_f64, f64::max);
            out.push(with_metric(
                if max_diff < 1e-11 {
                    pass(
                        "cuda",
                        "Live GPU Stockham real-input FFT parity",
                        format!(
                            "max |gpu - cpu| = {max_diff:.3e} (< 1e-11) over {} bins",
                            n / 2 + 1
                        ),
                    )
                } else {
                    fail(
                        "cuda",
                        "Live GPU Stockham real-input FFT parity",
                        format!(
                            "max |gpu - cpu| = {max_diff:.3e} >= 1e-11 over {} bins",
                            n / 2 + 1
                        ),
                    )
                },
                json!({ "max_abs_diff": max_diff, "bins": n / 2 + 1 }),
            ));

            // Rebuild the full conjugate-symmetric spectrum exactly as
            // `irfft_buf` does, then drive the real-output wrapper with the
            // inverse transform. The CPU `irfft` is the reference.
            let mut full_re = vec![0.0_f64; n];
            let mut full_im = vec![0.0_f64; n];
            for (k, c) in cpu_bins.iter().enumerate() {
                full_re[k] = c.re;
                full_im[k] = c.im;
            }
            for k in 1..(n / 2) {
                full_re[n - k] = cpu_bins[k].re;
                full_im[n - k] = -cpu_bins[k].im;
            }
            match rt.run_stockham_fft_f64_real_output(&full_re, &full_im, true) {
                Ok(out_re) => {
                    let mut cpu_out = vec![0.0_f64; n];
                    plan.irfft(&cpu_bins, &mut scratch, &mut cpu_out);
                    let shape_ok = out_re.len() == cpu_out.len();
                    let max_diff = if shape_ok {
                        cpu_out
                            .iter()
                            .zip(&out_re)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max)
                    } else {
                        f64::INFINITY
                    };
                    out.push(with_metric(
                        if shape_ok && max_diff < 1e-11 {
                            pass(
                                "cuda",
                                "Live GPU Stockham real-output IFFT parity",
                                format!("max |gpu - cpu| = {max_diff:.3e} (< 1e-11)"),
                            )
                        } else {
                            fail(
                                "cuda",
                                "Live GPU Stockham real-output IFFT parity",
                                format!(
                                    "max |gpu - cpu| = {max_diff:.3e} (>= 1e-11), GPU returned \
                                     {} values for {} samples",
                                    out_re.len(),
                                    cpu_out.len()
                                ),
                            )
                        },
                        json!({ "max_abs_diff": max_diff, "expected_samples": n }),
                    ));
                }
                Err(e) => out.push(fail("cuda", "Live GPU Stockham real-output IFFT parity", e)),
            }
        }
        Err(e) => out.push(fail("cuda", "Live GPU Stockham real-input FFT parity", e)),
    }
    out
}

/// True when the SASS audit reported on every kernel in
/// `abras_cuda::ALL_CUDA_KERNELS`, the single source of truth for the registered set.
#[cfg(feature = "cuda")]
fn cuda_kernel_audit_complete(reports: usize) -> bool {
    reports == abras_cuda::ALL_CUDA_KERNELS.len()
}

/// The kernels that ship a `.cu` file and their own `audit_multi_arch_*_sass`
/// entry point, but are deliberately not members of `ALL_CUDA_KERNELS`: the
/// registered set stays at the shared-runtime count (23), while the cuda gate
/// pushes these seven audits as their own multi-arch rows. The union guard
/// below ties both halves to the on-disk `kernels/*.cu` set.
#[cfg(feature = "cuda")]
const CUDA_STANDALONE_KERNELS: [&str; 7] = [
    "bem_rhs",
    "hoa_bed_encode",
    "hoa_encode",
    "hoa_sh",
    "pae_upmix",
    "pan_mix",
    "stn",
];

/// The `.cu` basenames under `crates/abras-cuda/kernels`, sorted. A missing
/// directory is an error: the cuda gate must run against the source tree, never
/// silently pass with an empty inventory.
#[cfg(feature = "cuda")]
fn cuda_kernel_files_on_disk() -> Result<Vec<String>, String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../abras-cuda/kernels");
    let entries = std::fs::read_dir(&dir).map_err(|e| {
        format!(
            "kernel inventory: cannot read {} ({e}); the cuda gate needs the source tree",
            dir.display()
        )
    })?;
    let mut stems = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("kernel inventory: {e}"))?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("cu")
            && let Some(stem) = path.file_stem().and_then(|stem| stem.to_str())
        {
            stems.push(stem.to_owned());
        }
    }
    stems.sort_unstable();
    Ok(stems)
}

/// Staleness guard for the kernel inventory: the on-disk `.cu` stems must equal
/// the union of the registered and standalone sets exactly — a new, removed, or
/// renamed kernel file fails here until the gate is updated.
#[cfg(feature = "cuda")]
fn cuda_kernel_inventory_check(
    registered: &[&str],
    standalone: &[&str],
    disk: &[String],
) -> Result<(usize, usize, usize), String> {
    let mut union: Vec<&str> = registered
        .iter()
        .chain(standalone.iter())
        .copied()
        .collect();
    union.sort_unstable();
    union.dedup();
    if union.len() != registered.len() + standalone.len() {
        return Err(format!(
            "kernel inventory: a kernel name appears twice across the {} registered + {} \
             standalone sets",
            registered.len(),
            standalone.len()
        ));
    }
    let mut missing: Vec<&str> = union
        .iter()
        .copied()
        .filter(|name| !disk.iter().any(|stem| stem == name))
        .collect();
    let mut extra: Vec<&str> = disk
        .iter()
        .map(String::as_str)
        .filter(|stem| !union.contains(stem))
        .collect();
    missing.sort_unstable();
    extra.sort_unstable();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(format!(
            "kernel inventory: {} registered + {} standalone = {} kernel(s), but \
             `crates/abras-cuda/kernels` holds {} .cu file(s); missing {missing:?}, \
             unaccounted {extra:?}",
            registered.len(),
            standalone.len(),
            union.len(),
            disk.len()
        ));
    }
    Ok((registered.len(), standalone.len(), disk.len()))
}

/// The live kernel inventory: `ALL_CUDA_KERNELS` plus the standalone set,
/// checked against the tracked `kernels/*.cu` files. Returns
/// `(registered, standalone, on_disk)`.
#[cfg(feature = "cuda")]
fn cuda_kernel_inventory() -> Result<(usize, usize, usize), String> {
    let registered: Vec<&str> = abras_cuda::ALL_CUDA_KERNELS
        .iter()
        .map(|kernel| kernel.name)
        .collect();
    let disk = cuda_kernel_files_on_disk()?;
    cuda_kernel_inventory_check(&registered, &CUDA_STANDALONE_KERNELS, &disk)
}

/// One multi-arch SASS audit as gate output: the audited targets pass with their
/// instruction counts, and every target the installed nvcc rejected becomes a named
/// SKIP line carrying the compiler's own rejection message. A SKIP in the cuda group
/// is a hard failure under `--require-cuda` / `ABRAS_REQUIRE_CUDA_TESTS`, so a coverage
/// claim can never silently shrink to "every accepted target".
#[cfg(feature = "cuda")]
fn push_multi_arch_audit(
    out: &mut Vec<Check>,
    label: &str,
    result: Result<abras_cuda::MultiArchSassAudit, String>,
) {
    match result {
        Ok(audit) => {
            let summary: Vec<String> = audit
                .reports
                .iter()
                .map(|r| {
                    format!(
                        "{}({} instrs, [{}])",
                        r.arch,
                        r.sass_instructions,
                        r.mma_opcodes.join("/")
                    )
                })
                .collect();
            let audited = audit.audited_arches();
            let skipped = audit.skipped_arches();
            let counts: Vec<usize> = audit.reports.iter().map(|r| r.sass_instructions).collect();
            let check = if sass_reports_gate(&counts) {
                pass(
                    "cuda",
                    label,
                    format!(
                        "{} target report(s) 0 FMA: {}; {}",
                        audit.reports.len(),
                        summary.join("; "),
                        audit.coverage_summary()
                    ),
                )
            } else {
                fail(
                    "cuda",
                    label,
                    format!(
                        "no per-target SASS evidence: {} report(s) with instruction counts \
                         {counts:?}; a green audit needs at least one target and more than 0 \
                         instructions on every target",
                        counts.len()
                    ),
                )
            };
            out.push(with_metric(
                check,
                json!({
                    "reports": audit.reports.len(),
                    "audited_arches": audited,
                    "skipped_arches": skipped.iter().map(|s| s.arch.clone()).collect::<Vec<_>>(),
                    "targets": audit.reports.iter().map(|r| json!({
                        "arch": r.arch,
                        "sass_instructions": r.sass_instructions,
                        "mma_opcodes": r.mma_opcodes,
                    })).collect::<Vec<_>>(),
                }),
            ));
            for target in skipped {
                out.push(skip(
                    "cuda",
                    format!("SASS audit target {}", target.arch),
                    format!(
                        "{label}: the installed nvcc rejected -arch={} ({}); this target was \
                         not audited and no coverage claim may include it",
                        target.arch, target.reason
                    ),
                ));
            }
        }
        Err(e) => out.push(fail("cuda", label, e)),
    }
}

/// `true` only for an explicit `1`/`true`: the verification-binary sabotage
/// levers for the live mastering-stage parity checks. Each one perturbs the
/// GPU-side plan (the object the backend is handed) and nothing else, so a
/// shipped render never sees it — the same construction as
/// `mastering_checks::mastering_gate_sabotage`.
#[cfg(feature = "cuda")]
fn mastering_parity_sabotage(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// Build the GPU true-peak plan from the public `tp::Ratio` accessors: the same
/// coefficients, tap count, group delay and refinement the CPU detector runs.
#[cfg(feature = "cuda")]
fn mastering_true_peak_plan(ratio: abras_core::tp::Ratio) -> abras_cuda::mastering::TruePeakPlan {
    let taps = ratio.taps();
    let phases = ratio.n();
    let mut coeffs = Vec::with_capacity(taps * phases);
    for row in ratio.branches() {
        coeffs.extend_from_slice(&row);
    }
    abras_cuda::mastering::TruePeakPlan {
        taps,
        phases,
        lag: ratio.group_delay().round() as usize,
        refine: ratio.refines(),
        floor_sample: true,
        taps_even: taps.is_multiple_of(2),
        coeffs,
    }
}

/// Build the GPU limiter plan from the public `Cfg` accessors, mirroring the
/// dimensions `Limiter::enabled` derives.
#[cfg(feature = "cuda")]
fn mastering_limiter_plan(
    cfg: abras_core::limiter::Cfg,
    rate: u32,
    channels: usize,
) -> Result<abras_cuda::mastering::LimiterPlan, String> {
    use abras_cuda::mastering::link_weight_code;
    if cfg.style != abras_core::limiter::LimiterStyle::Transparent {
        return Err(format!(
            "the CUDA limiter is the Transparent path only (plan style {:?})",
            cfg.style
        ));
    }
    let delta = cfg.ratio.report_delay();
    let delay_len = cfg.lookahead_samples(rate) + delta;
    let ramp = cfg.ramp_frames(rate);
    let link_transient_code = link_weight_code(cfg.link_transient).ok_or_else(|| {
        format!(
            "transient link weight {} has no exact sqrt form on the GPU",
            cfg.link_transient
        )
    })?;
    let link_release_code = link_weight_code(cfg.link_release).ok_or_else(|| {
        format!(
            "release link weight {} has no exact sqrt form on the GPU",
            cfg.link_release
        )
    })?;
    Ok(abras_cuda::mastering::LimiterPlan {
        channels,
        ceiling_lin: 10f64.powf((cfg.ceiling_db - cfg.guard_db()) / 20.0),
        atk_coef: cfg.coef(cfg.attack_ms, rate),
        slow_rel_coef: cfg.coef(cfg.release_ms, rate),
        release_coef: cfg.coef(abras_core::limiter::TRANSIENT_RELEASE_MS, rate),
        slope: 1.0 / ramp as f64,
        delta,
        delay_len,
        latency: delay_len,
        ramp,
        ring_len: (delay_len + 2 * delta + ramp + 8).max(16),
        release_window: cfg.release_window(rate).max(1),
        link_transient_code,
        link_release_code,
        side: mastering_true_peak_plan(cfg.ratio),
    })
}

/// Live GPU-vs-CPU parity for the three mastering stages. Called from [`cuda`]
/// and by the `live_mastering_stage_gpu_parity` gate test, so each env-gated
/// sabotage lever can be exercised without paying for the whole cuda group.
#[cfg(feature = "cuda")]
fn mastering_stage_gpu_parity_checks(rt: &abras_cuda::AbrasCudaRuntime) -> Vec<Check> {
    let mut out = Vec::new();
    // 4i. Mastering true-peak detector: live GPU-vs-CPU bit-exact parity.
    // `Detector::push` is pure f64 with a fixed accumulation order, so the
    // GPU copy has no tolerance: every per-sample reading and the accumulated
    // peak must match bit for bit, across block cuts that do not align with
    // the phase grid.
    let tp_sabotage = mastering_parity_sabotage("ABRAS_SABOTAGE_MASTERING_TP");
    let mut tp_plan = mastering_true_peak_plan(abras_core::tp::Ratio::X8);
    if tp_sabotage {
        // Sabotage leg: mistune the first branch coefficient. The kernel
        // runs unchanged, so a check that is not really comparing GPU
        // output against the CPU detector cannot notice.
        tp_plan.coeffs[0] += 1e-3;
    }
    let tp_name = "Mastering true-peak detector GPU parity (x8, bit-exact)";
    match tp_plan.validate() {
        Err(e) => out.push(fail("cuda", tp_name, e)),
        Ok(()) => match abras_cuda::mastering::CudaTruePeak::new(rt, tp_plan, 1) {
            Err(e) => out.push(fail("cuda", tp_name, e)),
            Ok(mut gpu) => {
                let rate = 48_000.0f64;
                let n = 6_000usize;
                let sig: Vec<f64> = (0..n)
                    .map(|i| {
                        let t = i as f64 / rate;
                        0.62 * (2.0 * std::f64::consts::PI * rate / 4.0 * t
                            + std::f64::consts::FRAC_PI_4)
                            .sin()
                            + 0.31 * (2.0 * std::f64::consts::PI * 11_700.0 * t + 0.3).sin()
                            + if i % 997 == 0 { 0.9 } else { 0.0 }
                    })
                    .collect();
                let mut cpu = abras_core::tp::Detector::new_floored(abras_core::tp::Ratio::X8);
                let cpu_per: Vec<f64> = sig.iter().map(|&x| cpu.push(x)).collect();
                let mut gpu_per = Vec::with_capacity(n);
                let mut push_err = None;
                for chunk in sig.chunks(333) {
                    match gpu.push(rt, 0, chunk) {
                        Ok(v) => gpu_per.extend(v),
                        Err(e) => {
                            push_err = Some(e);
                            break;
                        }
                    }
                }
                match push_err {
                    Some(e) => out.push(fail("cuda", tp_name, e)),
                    None => {
                        let sample_diff = cpu_per
                            .iter()
                            .zip(&gpu_per)
                            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                        let peak_diff = (cpu.peak() - gpu.peak()).abs();
                        let ok = cpu_per.len() == gpu_per.len()
                            && sample_diff == 0.0
                            && peak_diff == 0.0;
                        let detail = format!(
                            "{n} samples in 333-sample blocks (history and refine \
                             pair cross every cut): per-sample max |gpu-cpu| = \
                             {sample_diff:e}; peak cpu {:.12e} vs gpu {:.12e} \
                             (diff {peak_diff:e})",
                            cpu.peak(),
                            gpu.peak()
                        );
                        let detail = if tp_sabotage {
                            format!(
                                "SABOTAGE ABRAS_SABOTAGE_MASTERING_TP \
                                 (first coefficient mistuned): {detail}"
                            )
                        } else {
                            detail
                        };
                        out.push(with_metric(
                            if ok {
                                pass("cuda", tp_name, detail)
                            } else {
                                fail("cuda", tp_name, detail)
                            },
                            json!({
                                "samples": n,
                                "block": 333,
                                "per_sample_max_abs_diff": sample_diff,
                                "cpu_peak": cpu.peak(),
                                "gpu_peak": gpu.peak(),
                                "peak_abs_diff": peak_diff,
                                "sabotage": tp_sabotage,
                            }),
                        ));
                    }
                }
            }
        },
    }

    // 4j. Mastering loudness: live GPU-vs-CPU bit-exact parity of the
    // K-weighting cascade and 100 ms hop powers. The fixture is fed in
    // blocks that cut hops in three, carries a NaN and an infinity, and
    // the trailing partial hop must stay uncounted on both sides.
    let loud_name = "Mastering loudness K-weighting/hop GPU parity (bit-exact)";
    let loud_sabotage = mastering_parity_sabotage("ABRAS_SABOTAGE_MASTERING_LOUDNESS");
    let loud_plan = {
        let mut plan = abras_cuda::mastering::LoudnessPlan {
            hop: 4_800,
            coeffs: abras_core::loudness::k_weighting_coefficients(48_000),
        };
        if loud_sabotage {
            // Sabotage leg: detune the head-shelf numerator by 0.1 %.
            plan.coeffs[0][0] *= 1.001;
        }
        plan
    };
    let hop = 4_800usize;
    let ln = hop * 3 + 1_234;
    let mut loud_l = Vec::with_capacity(ln);
    let mut loud_r = Vec::with_capacity(ln);
    for i in 0..ln {
        let t = i as f64 / 48_000.0;
        let base = 0.30 * (2.0 * std::f64::consts::PI * 997.0 * t).sin()
            + 0.12 * (2.0 * std::f64::consts::PI * 40.0 * t + 0.4).sin();
        loud_l.push(base);
        loud_r.push(0.8 * base);
    }
    loud_l[123] = f64::NAN;
    loud_r[4_567] = f64::INFINITY;
    match abras_cuda::mastering::CudaLoudness::new(rt, loud_plan) {
        Err(e) => out.push(fail("cuda", loud_name, e)),
        Ok(mut gpu) => {
            let cpu = abras_core::loudness::k_weighted_hop_powers(48_000, &loud_l, &loud_r);
            let mut gpu_powers = Vec::new();
            let mut push_err = None;
            for (cl, cr) in loud_l.chunks(1_000).zip(loud_r.chunks(1_000)) {
                match gpu.push(rt, cl, cr) {
                    Ok(v) => gpu_powers.extend(v),
                    Err(e) => {
                        push_err = Some(e);
                        break;
                    }
                }
            }
            match push_err {
                Some(e) => out.push(fail("cuda", loud_name, e)),
                None => {
                    let max_diff = cpu
                        .iter()
                        .zip(&gpu_powers)
                        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                    let ok = cpu.len() == gpu_powers.len() && cpu.len() == 3 && max_diff == 0.0;
                    let detail = format!(
                        "{ln} samples (3 full hops + 1 234-sample partial, NaN and \
                         inf injected): {} CPU hop powers, {} GPU; max |gpu-cpu| = \
                         {max_diff:e}",
                        cpu.len(),
                        gpu_powers.len()
                    );
                    let detail = if loud_sabotage {
                        format!(
                            "SABOTAGE ABRAS_SABOTAGE_MASTERING_LOUDNESS \
                             (b0 detuned 0.1 %): {detail}"
                        )
                    } else {
                        detail
                    };
                    out.push(with_metric(
                        if ok {
                            pass("cuda", loud_name, detail)
                        } else {
                            fail("cuda", loud_name, detail)
                        },
                        json!({
                            "samples": ln,
                            "hop": hop,
                            "cpu_hops": cpu.len(),
                            "gpu_hops": gpu_powers.len(),
                            "max_abs_diff": max_diff,
                            "sabotage": loud_sabotage,
                        }),
                    ));
                }
            }
        }
    }

    // 4k. Mastering transparent limiter: live GPU-vs-CPU parity of the
    // delivered stream including the flush tail. The fixture is scaled to
    // +0.8 dBFS so the limiter is engaged; the CPU contract fixes the
    // comparison at 1e-10 (the only non-bit-exact step is the dB-domain
    // channel-link blend, which the GPU evaluates as an exact product of
    // square roots).
    let lim_name = "Mastering transparent limiter GPU parity (x8, engaged)";
    let lim_sabotage = mastering_parity_sabotage("ABRAS_SABOTAGE_MASTERING_LIMITER");
    let lim_cfg = abras_core::limiter::Cfg {
        ceiling_db: -1.0,
        ..Default::default()
    };
    match mastering_limiter_plan(lim_cfg, 48_000, 2) {
        Err(e) => out.push(fail("cuda", lim_name, e)),
        Ok(mut plan) => {
            if lim_sabotage {
                // Sabotage leg: aim 0.05 dB lower and arrive twice as fast.
                plan.ceiling_lin *= 0.994_000_000_000_000_1;
                plan.atk_coef *= 0.5;
            }
            match abras_cuda::mastering::CudaLimiter::new(rt, plan) {
                Err(e) => out.push(fail("cuda", lim_name, e)),
                Ok(mut gpu) => {
                    let n = 48_000usize;
                    let t = |i: usize| i as f64 / 48_000.0;
                    let mut lim_l: Vec<f64> = (0..n)
                        .map(|i| {
                            0.55 * (2.0 * std::f64::consts::PI * 60.0 * t(i)).sin()
                                + 0.40 * (2.0 * std::f64::consts::PI * 997.0 * t(i) + 0.7).sin()
                                + 0.25 * (2.0 * std::f64::consts::PI * 3_150.0 * t(i) + 0.3).sin()
                        })
                        .collect();
                    let mut lim_r: Vec<f64> = (0..n)
                        .map(|i| {
                            0.55 * (2.0 * std::f64::consts::PI * 60.0 * t(i) + 0.15).sin()
                                + 0.40 * (2.0 * std::f64::consts::PI * 997.0 * t(i) + 0.9).sin()
                                + 0.25 * (2.0 * std::f64::consts::PI * 3_150.0 * t(i) + 0.5).sin()
                        })
                        .collect();
                    let peak = lim_l
                        .iter()
                        .chain(&lim_r)
                        .fold(0.0f64, |m, &v| m.max(v.abs()));
                    let scale = 10f64.powf(0.8 / 20.0) / peak;
                    for v in lim_l.iter_mut().chain(lim_r.iter_mut()) {
                        *v *= scale;
                    }
                    let mut cpu = abras_core::limiter::Limiter::enabled(lim_cfg, 48_000, 2);
                    let (mut cpu_l, mut cpu_r) = (Vec::new(), Vec::new());
                    let (mut dl, mut dr) = (lim_l.clone(), lim_r.clone());
                    for start in (0..n).step_by(512) {
                        let end = (start + 512).min(n);
                        let mut blk: [&mut [f64]; 2] = [&mut dl[start..end], &mut dr[start..end]];
                        cpu.process(&mut blk[..]);
                        cpu_l.extend_from_slice(&dl[start..end]);
                        cpu_r.extend_from_slice(&dr[start..end]);
                    }
                    let tail = cpu.flush();
                    cpu_l.extend_from_slice(&tail[0]);
                    cpu_r.extend_from_slice(&tail[1]);
                    let mut gpu_l = Vec::new();
                    let mut gpu_r = Vec::new();
                    let mut push_err = None;
                    for start in (0..n).step_by(512) {
                        let end = (start + 512).min(n);
                        let block = vec![lim_l[start..end].to_vec(), lim_r[start..end].to_vec()];
                        match gpu.process(rt, &block) {
                            Ok(v) => {
                                gpu_l.extend_from_slice(&v[0]);
                                gpu_r.extend_from_slice(&v[1]);
                            }
                            Err(e) => {
                                push_err = Some(e);
                                break;
                            }
                        }
                    }
                    if push_err.is_none() {
                        match gpu.flush(rt) {
                            Ok(v) => {
                                gpu_l.extend_from_slice(&v[0]);
                                gpu_r.extend_from_slice(&v[1]);
                            }
                            Err(e) => push_err = Some(e),
                        }
                    }
                    match push_err {
                        Some(e) => out.push(fail("cuda", lim_name, e)),
                        None => {
                            let max_diff = cpu_l
                                .iter()
                                .chain(&cpu_r)
                                .zip(gpu_l.iter().chain(&gpu_r))
                                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                            let report = cpu.report();
                            let engaged = report.max_gain_reduction_db > 0.0;
                            let ok = cpu_l.len() == gpu_l.len()
                                && cpu_r.len() == gpu_r.len()
                                && max_diff <= 1e-10
                                && engaged;
                            let detail = format!(
                                "{} + {} samples through CPU and GPU (512-frame blocks \
                             plus flush): max |gpu-cpu| = {max_diff:e} (tol 1e-10); \
                             CPU engaged {} frames, max gain reduction {:.3} dB, \
                             latency {}",
                                cpu_l.len(),
                                cpu_r.len(),
                                report.engaged_frames,
                                report.max_gain_reduction_db,
                                gpu.latency_samples()
                            );
                            let detail = if lim_sabotage {
                                format!(
                                    "SABOTAGE ABRAS_SABOTAGE_MASTERING_LIMITER \
                                 (ceiling -0.05 dB, attack 2x): {detail}"
                                )
                            } else {
                                detail
                            };
                            out.push(with_metric(
                                if ok {
                                    pass("cuda", lim_name, detail)
                                } else {
                                    fail("cuda", lim_name, detail)
                                },
                                json!({
                                    "samples_per_channel_cpu": cpu_l.len(),
                                    "samples_per_channel_gpu": gpu_l.len(),
                                    "max_abs_diff": max_diff,
                                    "tol": 1e-10,
                                    "engaged_frames": report.engaged_frames,
                                    "max_gain_reduction_db": report.max_gain_reduction_db,
                                    "latency_samples": gpu.latency_samples(),
                                    "sabotage": lim_sabotage,
                                }),
                            ));
                        }
                    }
                }
            }
        }
    }
    out
}

/// `cuda`: real CUDA `.cu` -> `.cubin` (`nvcc --fmad=false`) -> `cuobjdump --dump-sass`
/// zero-FMA audit across every kernel in `abras_cuda::ALL_CUDA_KERNELS` plus the
/// seven standalone kernels audited by their own `audit_multi_arch_*` entry points
/// (the gate asserts the union, 30/30 `.cu` files, against `crates/abras-cuda/kernels`), plus a
/// multi-architecture Ozaki-II Tensor Core SASS audit (`sm_120a`, `sm_120`, `sm_100`,
/// `sm_103`, `sm_90`, `sm_89`, `sm_86`, `sm_80`, `sm_75`), a `--fmad=true`
/// sabotage negative control, and live GPU-vs-CPU parity
/// verification for every production kernel when a physical NVIDIA GPU is present.
///
/// `require_cuda` (set by `--require-cuda`, by `--require-all` when this binary was
/// built with `--features cuda`, or by `ABRAS_REQUIRE_CUDA_TESTS`) makes a missing toolkit
/// or missing live GPU a FAIL instead of an informational note. A CUDA-enabled release
/// gate should not stay green on a host that never compiled or ran a kernel.
pub fn cuda(require_cuda: bool) -> Vec<Check> {
    let mut out = Vec::new();
    #[cfg(feature = "cuda")]
    {
        // 1. Kernel inventory first: `ALL_CUDA_KERNELS` stays at 23 (registered,
        //    shared-runtime kernels); seven standalone kernels own their `.cu` file
        //    and their own `audit_multi_arch_*` entry point. The gate asserts the
        //    union (23 + 7 = 30) against the on-disk `kernels/*.cu` set, so a new
        //    or removed kernel file cannot slip past the gate.
        let kernel_count = abras_cuda::ALL_CUDA_KERNELS.len();
        let standalone_count = CUDA_STANDALONE_KERNELS.len();
        let union_count = kernel_count + standalone_count;
        let inventory = cuda_kernel_inventory();

        // The standalone audits are consumed once: the master row below only
        // claims 30/30 when all seven are green, and their rows are pushed by
        // `push_multi_arch_audit` further down.
        let standalone_audits: [(&str, Result<abras_cuda::MultiArchSassAudit, String>); 7] = [
            (
                "Multi-arch BEM RHS SASS audit (every accepted target)",
                abras_cuda::bem_rhs::audit_multi_arch_bem_rhs_sass(),
            ),
            (
                "Multi-arch HOA bed encode SASS audit (every accepted target)",
                abras_cuda::hoa_bed_encode::audit_multi_arch_hoa_bed_encode_sass(),
            ),
            (
                "Multi-arch HOA encode SASS audit (every accepted target)",
                abras_cuda::hoa_encode::audit_multi_arch_hoa_encode_sass(),
            ),
            (
                "Multi-arch HOA SH evaluation SASS audit (every accepted target)",
                abras_cuda::hoa_sh::audit_multi_arch_hoa_sh_sass(),
            ),
            (
                "Multi-arch PAE routing-matrix SASS audit (every accepted target)",
                abras_cuda::pae_upmix::audit_multi_arch_pae_upmix_sass(),
            ),
            (
                "Multi-arch object-mix pan SASS audit (every accepted target)",
                abras_cuda::pan::audit_multi_arch_pan_mix_sass(),
            ),
            (
                "Multi-arch STN batch SASS audit (every accepted target)",
                abras_cuda::stn::audit_multi_arch_stn_sass(),
            ),
        ];
        let standalone_green = standalone_audits
            .iter()
            .filter(|(_, result)| match result {
                Ok(audit) => {
                    let counts: Vec<usize> =
                        audit.reports.iter().map(|r| r.sass_instructions).collect();
                    sass_reports_gate(&counts)
                }
                Err(_) => false,
            })
            .count();

        let kernel_label = format!(
            "{union_count}/{union_count} .cu kernels ({kernel_count} registered + \
             {standalone_count} standalone) nvcc --fmad=false PTX+SASS audit"
        );
        match abras_cuda::audit_all_cuda_kernels_sass(None) {
            Ok(reports) => {
                let total_instrs: usize = reports.iter().map(|r| r.sass_instructions).sum();
                let report_instrs: Vec<usize> =
                    reports.iter().map(|r| r.sass_instructions).collect();
                let used_arch = reports
                    .first()
                    .map(|r| r.arch.as_str())
                    .unwrap_or("unknown");
                let ozaki_opcodes = reports
                    .iter()
                    .find(|r| r.name == "ozaki2_blackwell_mma")
                    .map(|r| r.mma_opcodes.join(", "))
                    .unwrap_or_default();
                let mut inventory_problem = inventory.as_ref().err().cloned();
                if standalone_green != standalone_count {
                    inventory_problem = Some(format!(
                        "{}; standalone audits green {standalone_green}/{standalone_count}",
                        inventory_problem.unwrap_or_else(|| "inventory ok".to_owned())
                    ));
                }
                out.push(with_metric(
                    if cuda_kernel_audit_complete(reports.len())
                        && sass_reports_gate(&report_instrs)
                        && inventory_problem.is_none()
                    {
                        pass(
                            "cuda",
                            kernel_label.clone(),
                            format!(
                                "{union_count}/{union_count} .cu kernels ({kernel_count} registered + \
                                 {standalone_count} standalone) compiled ({used_arch}) & audited via \
                                 cuobjdump --dump-sass: {total_instrs} SASS instrs, 0 FMA [MMA: {}]",
                                if ozaki_opcodes.is_empty() { "none" } else { &ozaki_opcodes }
                            ),
                        )
                    } else {
                        fail(
                            "cuda",
                            kernel_label.clone(),
                            format!(
                                "registered reports={} (expected {kernel_count}), \
                                 instrs={total_instrs}{}",
                                reports.len(),
                                inventory_problem
                                    .as_deref()
                                    .map(|problem| format!("; {problem}"))
                                    .unwrap_or_default()
                            ),
                        )
                    },
                    json!({
                        "arch": used_arch,
                        "kernels": reports.len(),
                        "registered_kernels": kernel_count,
                        "standalone_kernels": standalone_count,
                        "union_kernels": union_count,
                        "standalone_audits_green": standalone_green,
                        "total_sass_instructions": total_instrs,
                        "fma_hits": 0,
                        "ozaki2_mma_opcodes": ozaki_opcodes,
                    }),
                ));

                // Push the seven standalone rows (already run above so the master
                // row's 30/30 claim could include them).
                for (label, result) in standalone_audits {
                    push_multi_arch_audit(&mut out, label, result);
                }

                // 2. Multi-architecture SASS verification for every auditor the crate
                //    ships, so each audited kernel has zero-FMA evidence on every target
                //    this toolkit accepts. Rejected targets are named SKIP lines.
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch Ozaki-II Tensor Core SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_ozaki2_sass_detailed(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch optimal-Q INT8/FP8/FP4 SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_optimal_q_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch FDN bin-transfer SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_fdn_bins_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch NUPOLA spectral MAC SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_nupola_mac_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch room-tail FDN/velvet SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_room_tail_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch FDTD 3-D SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_fdtd_3d_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch RLC-FDTD SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_fdtd_rlc_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch HOA raytrace SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_raytrace_hoa_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch Stockham FFT SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_stockham_fft_f64_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch CPU-order DIT FFT SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_fft_dit_f64_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch Goldilocks NTT SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_goldilocks_ntt_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch BEM matvec SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_bem_matvec_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch BEM ACA SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_bem_aca_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch pose-bus SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_pose_bus_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch PAE upmix decomposition SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_upmix_pae_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch MagLS diffuse-power SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_magls_diffuse_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch HOA rotation SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_hoa_rotate_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch true-peak detector SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_mastering_tp_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch loudness K-weighting + hop SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_mastering_loudness_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch transparent limiter SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_mastering_limiter_sass(),
                );
                // Registered kernels that had no multi-arch row yet.
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch BEM assembly SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_bem_assemble_sass(),
                );
                push_multi_arch_audit(
                    &mut out,
                    "Multi-arch HOA bed decode SASS audit (every accepted target)",
                    abras_cuda::audit_multi_arch_hoa_bed_decode_sass(),
                );

                // 3. Mandatory sabotage negative control (--fmad=true must trigger DFMA/FFMA catch)
                match abras_cuda::verify_sass_auditor_catches_fmad_sabotage(Some(used_arch)) {
                    Ok(hits) if sabotage_hits_gate(hits) => out.push(with_metric(
                        pass(
                            "cuda",
                            "CUDA SASS auditor --fmad=true sabotage control",
                            format!(
                                "sabotaged nvcc --fmad=true ({used_arch}) caught {hits} real DFMA/FFMA SASS hit(s)"
                            ),
                        ),
                        json!({ "arch": used_arch, "sabotage_fma_hits": hits }),
                    )),
                    Ok(hits) => out.push(with_metric(
                        fail(
                            "cuda",
                            "CUDA SASS auditor --fmad=true sabotage control",
                            format!(
                                "sabotage control caught 0 real DFMA/FFMA SASS hit(s) on {used_arch}; \
                                 the poisoned build or the auditor is not discriminating"
                            ),
                        ),
                        json!({ "arch": used_arch, "sabotage_fma_hits": hits }),
                    )),
                    Err(e) => out.push(fail(
                        "cuda",
                        "CUDA SASS auditor --fmad=true sabotage control",
                        e,
                    )),
                }
            }
            Err(e) => {
                if e.contains("not found")
                    || e.contains("not installed")
                    || e.contains("unavailable")
                {
                    if require_cuda {
                        out.push(fail(
                            "cuda",
                            kernel_label.clone(),
                            format!(
                                "CUDA-enabled build but no CUDA toolkit: {e} \
                                 (--require-all with the cuda feature / --require-cuda / \
                                 ABRAS_REQUIRE_CUDA_TESTS makes absence fatal)"
                            ),
                        ));
                    } else {
                        out.push(info(
                            "cuda",
                            kernel_label.clone(),
                            format!("CUDA toolkit probe: {e}"),
                        ));
                    }
                } else {
                    out.push(fail("cuda", kernel_label.clone(), e));
                }
            }
        }

        // 4. Live GPU runtime detection & all-kernel GPU-vs-CPU parity verification (when GPU attached)
        match abras_core::blackwell::shared_cuda_runtime() {
            Some(rt) => {
                let hw = abras_core::blackwell::cuda_hardware_summary()
                    .unwrap_or_else(|| format!("{} ({})", rt.info.name, rt.compiled_arch));
                // Hardware-identity metadata, not a verification row: emitted
                // into `env` so strict mode's env exemption covers it without a
                // special case (lead ruling 2026-12-04).
                out.push(info("env", "live NVIDIA GPU runtime", hw));

                // 4a. FDTD 3D live GPU-vs-CPU parity
                let geom = abras_core::room::RoomGeometry::from_preset(
                    abras_core::room::RoomPreset::ControlRoom,
                );
                let fdtd =
                    abras_core::room::FdtdSolver3d::for_room_budget(&geom, 344.0, 260.0, 4096);
                let src = (fdtd.nx / 2, fdtd.ny / 2, fdtd.nz / 2);
                let recs = [(fdtd.nx / 3, fdtd.ny / 2, fdtd.nz / 2)];
                let cpu_fdtd = fdtd.simulate(src, &recs, 32);
                match fdtd.simulate_on_cuda(&rt, src, &recs, 32) {
                    Ok(gpu_fdtd) => {
                        let shape_ok = same_shape(&cpu_fdtd, &gpu_fdtd);
                        let max_diff = if shape_ok {
                            cpu_fdtd[0]
                                .iter()
                                .zip(&gpu_fdtd[0])
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max)
                        } else {
                            f64::INFINITY
                        };
                        out.push(with_metric(
                            if shape_ok && max_diff < 1e-13 {
                                pass(
                                    "cuda",
                                    "Live GPU FDTD 3D zero-FMA parity",
                                    format!("max |gpu - cpu| = {max_diff:.3e} (< 1e-13)"),
                                )
                            } else {
                                fail(
                                    "cuda",
                                    "Live GPU FDTD 3D zero-FMA parity",
                                    format!(
                                        "max |gpu - cpu| = {max_diff:.3e} (>= 1e-13), receivers \
                                         cpu/gpu = {}/{}",
                                        cpu_fdtd.len(),
                                        gpu_fdtd.len()
                                    ),
                                )
                            },
                            json!({
                                "max_abs_diff": max_diff,
                                "receivers_cpu": cpu_fdtd.len(),
                                "receivers_gpu": gpu_fdtd.len(),
                            }),
                        ));
                    }
                    Err(e) => out.push(fail("cuda", "Live GPU FDTD 3D zero-FMA parity", e)),
                }

                // 4a2. Production-shaped FDTD: 65,610 voxels x 128 steps. The 4,096-voxel
                // toy above cannot catch a defect that only appears once the grid exceeds
                // a launch tile, an index width, or the production receiver count.
                let prod =
                    abras_core::room::FdtdSolver3d::for_room_budget(&geom, 344.0, 520.0, 65_000);
                let prod_src = (prod.nx / 2, prod.ny / 2, prod.nz / 2);
                let prod_recs = [
                    (prod.nx / 3, prod.ny / 3, prod.nz / 2),
                    (prod.nx / 3, 2 * prod.ny / 3, prod.nz / 2),
                ];
                let prod_steps = 128usize;
                let cpu_prod = prod.simulate(prod_src, &prod_recs, prod_steps);
                match prod.simulate_on_cuda(&rt, prod_src, &prod_recs, prod_steps) {
                    Ok(gpu_prod) => {
                        let shape_ok = same_shape(&cpu_prod, &gpu_prod);
                        let max_diff = if shape_ok {
                            cpu_prod
                                .iter()
                                .zip(&gpu_prod)
                                .flat_map(|(a, b)| a.iter().zip(b))
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max)
                        } else {
                            f64::INFINITY
                        };
                        let voxels = prod.nx * prod.ny * prod.nz;
                        out.push(with_metric(
                            if shape_ok && max_diff < 1e-13 {
                                pass(
                                    "cuda",
                                    "Live GPU FDTD production-grid parity",
                                    format!(
                                        "{voxels} voxels x {prod_steps} steps, max |gpu - cpu| = {max_diff:.3e} (< 1e-13)"
                                    ),
                                )
                            } else {
                                fail(
                                    "cuda",
                                    "Live GPU FDTD production-grid parity",
                                    format!(
                                        "{voxels} voxels x {prod_steps} steps, max |gpu - cpu| = {max_diff:.3e} (>= 1e-13), receivers cpu/gpu = {}/{}",
                                        cpu_prod.len(),
                                        gpu_prod.len()
                                    ),
                                )
                            },
                            json!({
                                "voxels": voxels,
                                "steps": prod_steps,
                                "max_abs_diff": max_diff,
                            }),
                        ));
                    }
                    Err(e) => out.push(fail("cuda", "Live GPU FDTD production-grid parity", e)),
                }

                // 4b. Ozaki-II CRT Tensor Core GEMM live parity across supported precisions
                let (m, k, n) = (19usize, 73usize, 13usize);
                let mut a_mat = vec![vec![0.0_f64; k]; m];
                let mut b_mat = vec![vec![0.0_f64; n]; k];
                let mut a_flat = vec![0.0_f64; m * k];
                let mut b_flat = vec![0.0_f64; k * n];
                for i in 0..m {
                    for t in 0..k {
                        let v = ((i * 17 + t * 13) as f64 * 0.13).sin() * 2.5;
                        a_mat[i][t] = v;
                        a_flat[i * k + t] = v;
                    }
                }
                for t in 0..k {
                    for j in 0..n {
                        let v = ((t * 11 + j * 23) as f64 * 0.19).cos() * 1.7;
                        b_mat[t][j] = v;
                        b_flat[t * n + j] = v;
                    }
                }
                let cpu_oz = abras_core::blackwell::ozaki2_crt_gemm(
                    &a_mat,
                    &b_mat,
                    abras_core::blackwell::TensorBackend::Fp4E2m1Base13,
                );
                let mut precisions = vec![
                    abras_cuda::CudaTensorPrecision::Auto,
                    abras_cuda::CudaTensorPrecision::Int8,
                    abras_cuda::CudaTensorPrecision::Fp16,
                ];
                let (maj, min) = rt.info.compute_capability;
                if maj * 10 + min >= 89 {
                    precisions.push(abras_cuda::CudaTensorPrecision::Fp8E4m3);
                }
                if maj * 10 + min >= 120 && rt.compiled_arch.ends_with('a') {
                    precisions.push(abras_cuda::CudaTensorPrecision::Nvfp4E2m1);
                }
                for req_p in precisions {
                    match rt.run_ozaki2_crt_gemm(&a_flat, &b_flat, m, k, n, req_p) {
                        Ok((gpu_c, used_p)) => {
                            let mut max_bwd = 0.0_f64;
                            for i in 0..m {
                                for j in 0..n {
                                    let ab_abs: f64 =
                                        (0..k).map(|t| a_mat[i][t].abs() * b_mat[t][j].abs()).sum();
                                    let err =
                                        (gpu_c[i * n + j] - cpu_oz[i][j]).abs() / ab_abs.max(1e-30);
                                    max_bwd = max_bwd.max(err);
                                }
                            }
                            let label = format!(
                                "Live GPU Ozaki-II CRT GEMM parity ({} -> {})",
                                req_p.short_tag(),
                                used_p.short_tag()
                            );
                            out.push(with_metric(
                                if max_bwd < 1e-13 {
                                    pass(
                                        "cuda",
                                        &label,
                                        format!("max backward err = {max_bwd:.3e} (< 1e-13)"),
                                    )
                                } else {
                                    fail(
                                        "cuda",
                                        &label,
                                        format!("max backward err = {max_bwd:.3e} >= 1e-13"),
                                    )
                                },
                                json!({ "precision": used_p.short_tag(), "max_backward_err": max_bwd }),
                            ));
                        }
                        Err(e) => out.push(fail(
                            "cuda",
                            format!("Live GPU Ozaki-II CRT GEMM parity ({})", req_p.short_tag()),
                            e,
                        )),
                    }
                }

                // 4c. Stockham FFT live GPU-vs-CPU parity
                let fft_n = 256usize;
                let plan = abras_core::fft::FftPlan::new(fft_n);
                let mut cpu_fft: Vec<abras_core::fft::Complex> = (0..fft_n)
                    .map(|i| {
                        abras_core::fft::Complex::new(
                            ((i as f64) * 0.17).sin(),
                            ((i as f64) * 0.29).cos(),
                        )
                    })
                    .collect();
                let in_re: Vec<f64> = cpu_fft.iter().map(|c| c.re).collect();
                let in_im: Vec<f64> = cpu_fft.iter().map(|c| c.im).collect();
                plan.forward(&mut cpu_fft);
                match rt.run_stockham_fft_f64(&in_re, &in_im, false) {
                    Ok((gr, gi)) if gr.len() != fft_n || gi.len() != fft_n => out.push(fail(
                        "cuda",
                        "Live GPU Stockham FFT FP64 parity",
                        format!(
                            "GPU returned {} re / {} im values, expected {fft_n} each; a short \
                             result would otherwise compare only its prefix",
                            gr.len(),
                            gi.len()
                        ),
                    )),
                    Ok((gr, gi)) => {
                        let max_diff = cpu_fft
                            .iter()
                            .enumerate()
                            .map(|(i, c)| (c.re - gr[i]).hypot(c.im - gi[i]))
                            .fold(0.0_f64, f64::max);
                        out.push(with_metric(
                            if max_diff < 1e-11 {
                                pass(
                                    "cuda",
                                    "Live GPU Stockham FFT FP64 parity",
                                    format!("max |gpu - cpu| = {max_diff:.3e} (< 1e-11)"),
                                )
                            } else {
                                fail(
                                    "cuda",
                                    "Live GPU Stockham FFT FP64 parity",
                                    format!("max |gpu - cpu| = {max_diff:.3e} >= 1e-11"),
                                )
                            },
                            json!({ "max_abs_diff": max_diff }),
                        ));
                        // The inverse path must also normalise by 1/N: the plus renderer's
                        // UPOLA loop drives `irfft_buf` through exactly this call.
                        match rt.run_stockham_fft_f64(&gr, &gi, true) {
                            Ok((rr, ri)) => {
                                let shape_ok = rr.len() == in_re.len() && ri.len() == in_im.len();
                                let round = if shape_ok {
                                    rr.iter()
                                        .zip(&in_re)
                                        .chain(ri.iter().zip(&in_im))
                                        .map(|(a, b)| (a - b).abs())
                                        .fold(0.0_f64, f64::max)
                                } else {
                                    f64::INFINITY
                                };
                                out.push(with_metric(
                                    if shape_ok && round < 1e-11 {
                                        pass(
                                            "cuda",
                                            "Live GPU Stockham FFT inverse round-trip",
                                            format!(
                                                "max |ifft(fft(x)) - x| = {round:.3e} (< 1e-11)"
                                            ),
                                        )
                                    } else {
                                        fail(
                                            "cuda",
                                            "Live GPU Stockham FFT inverse round-trip",
                                            format!(
                                                "max |ifft(fft(x)) - x| = {round:.3e} (>= 1e-11), \
                                                 GPU returned {}/{} values for {fft_n} inputs",
                                                rr.len(),
                                                ri.len()
                                            ),
                                        )
                                    },
                                    json!({ "max_abs_diff": round, "expected_samples": fft_n }),
                                ));
                            }
                            Err(e) => out.push(fail(
                                "cuda",
                                "Live GPU Stockham FFT inverse round-trip",
                                e,
                            )),
                        }
                    }
                    Err(e) => out.push(fail("cuda", "Live GPU Stockham FFT FP64 parity", e)),
                }

                // 4c2. Real-input/real-output wrappers the plus renderer drives.
                // The complex checks above never enter these device entry points.
                out.extend(stockham_real_fft_checks(&rt));

                // 4d. Goldilocks NTT live GPU-vs-CPU bit-exact (0 ULP) parity
                let ntt_ir: Vec<f64> = (0..32)
                    .map(|i| ((-0.08 * (i as f64)).exp()) * ((i as f64) * 0.3).cos() * 0.2)
                    .collect();
                let ntt_x: Vec<f64> = (0..256).map(|i| 0.6 * ((i as f64) * 0.11).sin()).collect();
                let conv = abras_core::ntt::NttOverlapAddConvolver::new(&ntt_ir);
                let cpu_ntt = conv.convolve_slice(&ntt_x);
                let gpu_ntt = conv.convolve_slice_with_cuda(&ntt_x, true);
                let bit_exact = cpu_ntt.len() == gpu_ntt.len()
                    && cpu_ntt
                        .iter()
                        .zip(&gpu_ntt)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                out.push(if bit_exact {
                    pass(
                        "cuda",
                        "Live GPU Goldilocks NTT bit-exact parity",
                        "0 ULP bit-identical to CPU Goldilocks NTT",
                    )
                } else {
                    fail(
                        "cuda",
                        "Live GPU Goldilocks NTT bit-exact parity",
                        format!(
                            "GPU Goldilocks NTT differed from CPU reference ({} vs {} samples)",
                            cpu_ntt.len(),
                            gpu_ntt.len()
                        ),
                    )
                });

                // 4d2. Direct NTT butterfly parity. `convolve_slice_with_cuda` silently falls
                // back to the CPU on any GPU error, so on its own it cannot prove the GPU
                // kernel ran; this check calls `run_goldilocks_ntt_transform` directly and
                // fails if the returned field elements differ.
                let ntt_plan = abras_core::ntt::NttPlan::new(256);
                let field_in: Vec<u64> = (0..256u64)
                    .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) % 0xFFFF_FFFF_0000_0001)
                    .collect();
                let mut cpu_field = field_in.clone();
                ntt_plan.forward(&mut cpu_field);
                match rt.run_goldilocks_ntt_transform(&field_in, ntt_plan.twiddles_fwd(), None) {
                    Ok(gpu_field) => {
                        let exact = cpu_field == gpu_field;
                        out.push(if exact {
                            pass(
                                "cuda",
                                "Live GPU Goldilocks NTT transform bit-exact parity",
                                "256-point forward NTT field elements identical to CPU",
                            )
                        } else {
                            fail(
                                "cuda",
                                "Live GPU Goldilocks NTT transform bit-exact parity",
                                "GPU NTT transform field elements differed from CPU",
                            )
                        });
                    }
                    Err(e) => out.push(fail(
                        "cuda",
                        "Live GPU Goldilocks NTT transform bit-exact parity",
                        e,
                    )),
                }

                // 4e. BEM complex matvec live GPU-vs-CPU parity
                let bem_n = 16usize;
                let mat_re: Vec<f64> = (0..bem_n * bem_n)
                    .map(|i| ((i as f64) * 0.13).sin())
                    .collect();
                let mat_im: Vec<f64> = (0..bem_n * bem_n)
                    .map(|i| ((i as f64) * 0.21).cos())
                    .collect();
                let xr: Vec<f64> = (0..bem_n).map(|i| ((i as f64) * 0.37).cos()).collect();
                let xi: Vec<f64> = (0..bem_n).map(|i| ((i as f64) * 0.43).sin()).collect();
                match rt.run_bem_matvec(&mat_re, &mat_im, &xr, &xi) {
                    Ok((gyr, gyi)) => {
                        let mut max_diff = 0.0_f64;
                        for r in 0..bem_n {
                            let mut sr = 0.0_f64;
                            let mut si = 0.0_f64;
                            for c in 0..bem_n {
                                let ar = mat_re[r * bem_n + c];
                                let ai = mat_im[r * bem_n + c];
                                sr += ar * xr[c] - ai * xi[c];
                                si += ar * xi[c] + ai * xr[c];
                            }
                            max_diff = max_diff.max((sr - gyr[r]).hypot(si - gyi[r]));
                        }
                        out.push(with_metric(
                            if max_diff < 1e-13 {
                                pass(
                                    "cuda",
                                    "Live GPU BEM complex matvec zero-FMA parity",
                                    format!("max |gpu - cpu| = {max_diff:.3e} (< 1e-13)"),
                                )
                            } else {
                                fail(
                                    "cuda",
                                    "Live GPU BEM complex matvec zero-FMA parity",
                                    format!("max |gpu - cpu| = {max_diff:.3e} >= 1e-13"),
                                )
                            },
                            json!({ "max_abs_diff": max_diff }),
                        ));
                    }
                    Err(e) => out.push(fail(
                        "cuda",
                        "Live GPU BEM complex matvec zero-FMA parity",
                        e,
                    )),
                }

                // 4e2. Production FMM-BEM reciprocal solve: CPU FMM operator vs cached GPU FMM
                {
                    use abras_core::bem::{FmmBemSolver, TriangleMesh};
                    let mesh = TriangleMesh::procedural_head_with_pinnae(0.0875, 3);
                    match FmmBemSolver::new_with_cuda(&mesh, true) {
                        Ok(solver) if !solver.solid_angle_diag_on_gpu => out.push(fail(
                            "cuda",
                            "Live GPU FMM-BEM reciprocal solve parity",
                            "FmmBemSolver::new_with_cuda(_, true) did not use the GPU \
                             solid-angle diagonal (silent CPU assembly)",
                        )),
                        Ok(solver) => {
                            let sources = [
                                [0.0, 0.0, 1.0],
                                [0.5, 0.5, 1.0],
                                [-0.5, 0.0, 1.0],
                                [0.0, 0.5, 1.0],
                            ];
                            let (f_hz, c_air) = (1_000.0_f64, 344.8_f64);
                            let cpu = solver.solve_reciprocal_hrtfs(
                                f_hz,
                                c_air,
                                &sources,
                                solver.left_ear_elem,
                                true,
                            );
                            let gpu = solver.solve_reciprocal_hrtfs_with_cuda(
                                f_hz,
                                c_air,
                                &sources,
                                solver.left_ear_elem,
                                true,
                                true,
                            );
                            let shape_ok = cpu.len() == gpu.len();
                            let max_diff = if shape_ok {
                                cpu.iter()
                                    .zip(&gpu)
                                    .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
                                    .fold(0.0_f64, f64::max)
                            } else {
                                f64::INFINITY
                            };
                            out.push(with_metric(
                                if shape_ok && max_diff < 1e-10 {
                                    pass(
                                        "cuda",
                                        "Live GPU FMM-BEM reciprocal solve parity",
                                        format!(
                                            "n={} elements, GPU solid-angle diag, max |gpu - cpu| = {max_diff:.3e} (< 1e-10)",
                                            solver.elements.len()
                                        ),
                                    )
                                } else {
                                    fail(
                                        "cuda",
                                        "Live GPU FMM-BEM reciprocal solve parity",
                                        format!(
                                            "n={} elements, max |gpu - cpu| = {max_diff:.3e} (>= 1e-10), CPU/GPU direction counts {}/{}",
                                            solver.elements.len(),
                                            cpu.len(),
                                            gpu.len()
                                        ),
                                    )
                                },
                                json!({
                                    "elements": solver.elements.len(),
                                    "gpu_solid_angle_diag": solver.solid_angle_diag_on_gpu,
                                    "max_abs_diff": max_diff,
                                    "frequency_hz": f_hz,
                                }),
                            ));
                        }
                        Err(e) => out.push(fail(
                            "cuda",
                            "Live GPU FMM-BEM reciprocal solve parity",
                            e.to_string(),
                        )),
                    }
                }

                // 4f. RayTrace HOA live GPU smoke & finite check
                match rt.run_raytrace_hoa_pass(
                    geom.dims_m,
                    [1.5, 2.0, 1.2],
                    geom.listener_m,
                    [0.82; 6],
                    256,
                    16,
                    344.0,
                    0.45,
                    0x6736_4D45,
                ) {
                    Ok((delays, energies, _dirs)) => {
                        let hits = delays
                            .iter()
                            .zip(&energies)
                            .filter(|&(&t, &e)| {
                                t > 0.0 && e > 0.0 && t.is_finite() && e.is_finite()
                            })
                            .count();
                        out.push(if hits > 0 {
                            pass(
                                "cuda",
                                "Live GPU RayTrace HOA zero-FMA kernel",
                                format!("traced 256x16 rays on GPU, recorded {hits} finite receiver hits"),
                            )
                        } else {
                            fail(
                                "cuda",
                                "Live GPU RayTrace HOA zero-FMA kernel",
                                "GPU raytracer recorded 0 receiver hits",
                            )
                        });
                    }
                    Err(e) => out.push(fail("cuda", "Live GPU RayTrace HOA zero-FMA kernel", e)),
                }

                // 4g. CPU-vs-GPU ray-traced HOA histogram: independent native CPU tracer
                // vs the zero-FMA CUDA kernel. The Monte Carlo streams differ, so the gate
                // is the measured sampling envelope of the physical aggregates (total W
                // energy, coarse temporal envelope, energy-weighted mean arrival time,
                // per-SH-order power), not bit identity.
                // Cell-level L1 is intentionally not gated: the 128x64-cell observable is
                // far sparser than the late-hit count, so independent streams disagree on
                // most fine cells even with identical physics.
                {
                    use abras_core::atmosphere::AtmosphereCfg;
                    use abras_core::hoa::HOA_CH;
                    use abras_core::room::{
                        raytrace_hoa_histogram, raytrace_hoa_histogram_on_cuda,
                    };

                    /// `(max_abs_cell, rel_w_total, band_l1, order_l1, mean_t_diff_s)`.
                    fn agreement(
                        cpu: &[[f64; HOA_CH]],
                        gpu: &[[f64; HOA_CH]],
                        n_bands: usize,
                        bin_dt_s: f64,
                    ) -> (f64, f64, f64, f64, f64) {
                        let n_bins = cpu.len();
                        let mut max_abs = 0.0_f64;
                        let mut w_cpu = 0.0_f64;
                        let mut w_gpu = 0.0_f64;
                        let mut tw_cpu = 0.0_f64;
                        let mut tw_gpu = 0.0_f64;
                        let mut e_cpu = [0.0_f64; HOA_CH];
                        let mut e_gpu = [0.0_f64; HOA_CH];
                        for (bin, (a, b)) in cpu.iter().zip(gpu).enumerate() {
                            for (c, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                                max_abs = max_abs.max((x - y).abs());
                                e_cpu[c] += x;
                                e_gpu[c] += y;
                            }
                            let t = (bin as f64 + 0.5) * bin_dt_s;
                            w_cpu += a[0];
                            w_gpu += b[0];
                            tw_cpu += t * a[0];
                            tw_gpu += t * b[0];
                        }
                        let mut band_cpu = vec![0.0_f64; n_bands];
                        let mut band_gpu = vec![0.0_f64; n_bands];
                        for (bin, (a, b)) in cpu.iter().zip(gpu).enumerate() {
                            let band = (bin * n_bands / n_bins.max(1)).min(n_bands - 1);
                            band_cpu[band] += a[0];
                            band_gpu[band] += b[0];
                        }
                        let sc: f64 = band_cpu.iter().sum();
                        let sg: f64 = band_gpu.iter().sum();
                        let band_l1 = band_cpu
                            .iter()
                            .zip(&band_gpu)
                            .map(|(a, b)| {
                                (a / sc.max(f64::MIN_POSITIVE) - b / sg.max(f64::MIN_POSITIVE))
                                    .abs()
                            })
                            .sum();
                        let mut p_cpu = [0.0_f64; 8];
                        let mut p_gpu = [0.0_f64; 8];
                        for n in 0..8usize {
                            for c in n * n..(n + 1) * (n + 1) {
                                p_cpu[n] += e_cpu[c] * e_cpu[c];
                                p_gpu[n] += e_gpu[c] * e_gpu[c];
                            }
                        }
                        let tc: f64 = p_cpu.iter().sum();
                        let tg: f64 = p_gpu.iter().sum();
                        let order_l1 = p_cpu
                            .iter()
                            .zip(&p_gpu)
                            .map(|(a, b)| {
                                (a / tc.max(f64::MIN_POSITIVE) - b / tg.max(f64::MIN_POSITIVE))
                                    .abs()
                            })
                            .sum();
                        (
                            max_abs,
                            (w_cpu - w_gpu).abs()
                                / w_cpu.abs().max(w_gpu.abs()).max(f64::MIN_POSITIVE),
                            band_l1,
                            order_l1,
                            (tw_cpu / w_cpu.max(f64::MIN_POSITIVE)
                                - tw_gpu / w_gpu.max(f64::MIN_POSITIVE))
                            .abs(),
                        )
                    }

                    const N_BANDS: usize = 8;
                    const SEEDS: [u64; 8] = [
                        0x6736_4D45_5241_5954,
                        0xCAFE_BABE,
                        0x5EED_1234,
                        0x0D15_EA5E,
                        0x0123_4567_89AB_CDEF,
                        0xA5A5_5A5A_5A5A_A5A5,
                        0x0BAD_C0DE_F00D_D00D,
                        0x1357_9BDF_2468_ACE0,
                    ];
                    // Measured worst over the 8 seeds at this exact configuration
                    // (ControlRoom, src [1.5, 2.0, 1.2], 65 536 rays x 24 bounces, 128
                    // bins of 2 ms; RTX 5070, 2026-11-28): rel W total = 0.0516,
                    // band L1 = 0.058, order L1 = 0.069. Bounds = 1.5 x measured max +
                    // 0.02 absolute margin for seed-to-seed Monte Carlo scatter.
                    const MAX_REL_W_TOTAL_TOL: f64 = 0.10;
                    const MAX_BAND_L1_TOL: f64 = 0.11;
                    const MAX_ORDER_L1_TOL: f64 = 0.13;
                    // Energy-weighted mean arrival time: worst of the 8 seeds measured
                    // 0.43 ms at this configuration, so the bound is 1.5 x 0.43 ms + 1.0 ms
                    // margin, rounded up to 1.7 ms. This pins the time axis the coarse
                    // band envelope leaves loose.
                    const MAX_MEAN_T_DIFF_TOL: f64 = 0.0017;

                    let atm = AtmosphereCfg::default();
                    let src = [1.5, 2.0, 1.2];
                    let (n_rays, bounces, bins, dt) = (65_536usize, 24usize, 128usize, 0.002_f64);
                    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    let mut detail = String::new();
                    let mut ok = true;
                    for &seed in &SEEDS {
                        let cpu = raytrace_hoa_histogram(
                            &geom, &atm, src, n_rays, bounces, bins, dt, seed,
                        );
                        // Direct kernel entry: fails instead of falling back, so a silent
                        // CPU run cannot masquerade as a GPU pass.
                        match raytrace_hoa_histogram_on_cuda(
                            &geom, &atm, src, n_rays, bounces, bins, dt, seed,
                        ) {
                            Err(e) => {
                                ok = false;
                                detail = format!(
                                    "direct GPU kernel path failed (no CPU fallback) for seed \
                                     {seed:#x}: {e}"
                                );
                                break;
                            }
                            Ok(gpu) if gpu.len() != cpu.len() => {
                                ok = false;
                                detail = format!(
                                    "GPU histogram has {} bins, CPU has {} (seed \
                                     {seed:#x}): a short result would otherwise score only \
                                     its prefix",
                                    gpu.len(),
                                    cpu.len()
                                );
                                break;
                            }
                            Ok(gpu) => {
                                let (m_abs, m_w, m_band, m_order, m_t) =
                                    agreement(&cpu, &gpu, N_BANDS, dt);
                                detail.push_str(&format!(
                                    "seed {seed:#x}: rel W {:.2}%, band L1 {:.3}, order L1 \
                                     {:.3}, mean t |d| {:.2} ms, max cell |d| {m_abs:.2e}; ",
                                    m_w * 100.0,
                                    m_band,
                                    m_order,
                                    m_t * 1e3
                                ));
                                worst.0 = worst.0.max(m_w);
                                worst.1 = worst.1.max(m_band);
                                worst.2 = worst.2.max(m_order);
                                worst.3 = worst.3.max(m_t);
                                if m_w >= MAX_REL_W_TOTAL_TOL
                                    || m_band >= MAX_BAND_L1_TOL
                                    || m_order >= MAX_ORDER_L1_TOL
                                    || m_t >= MAX_MEAN_T_DIFF_TOL
                                {
                                    ok = false;
                                }
                            }
                        }
                    }
                    let title = "Live CPU/GPU RayTrace HOA histogram tolerance parity";
                    detail.push_str(&format!(
                        "| worst of {} seeds: rel W {:.2}% (tol {:.0}%), band L1 {:.3} (tol \
                         {:.2}), order L1 {:.3} (tol {:.2}), mean t |d| {:.2} ms (tol {:.1} \
                         ms); {n_rays} rays x {bounces} bounces",
                        SEEDS.len(),
                        worst.0 * 100.0,
                        MAX_REL_W_TOTAL_TOL * 100.0,
                        worst.1,
                        MAX_BAND_L1_TOL,
                        worst.2,
                        MAX_ORDER_L1_TOL,
                        worst.3 * 1e3,
                        MAX_MEAN_T_DIFF_TOL * 1e3
                    ));
                    out.push(with_metric(
                        if ok {
                            pass("cuda", title, detail)
                        } else {
                            fail("cuda", title, detail)
                        },
                        json!({
                            "seeds": SEEDS.len(),
                            "rel_w_total_max": worst.0,
                            "band_l1_max": worst.1,
                            "order_l1_max": worst.2,
                            "mean_t_diff_ms_max": worst.3 * 1e3,
                            "tol_rel_w_total": MAX_REL_W_TOTAL_TOL,
                            "tol_band_l1": MAX_BAND_L1_TOL,
                            "tol_order_l1": MAX_ORDER_L1_TOL,
                            "tol_mean_t_diff_ms": MAX_MEAN_T_DIFF_TOL * 1e3,
                            "rays": n_rays,
                            "bounces": bounces,
                            "bins": bins,
                            "direct_kernel_path": true,
                        }),
                    ));
                }

                out.extend(mastering_stage_gpu_parity_checks(&rt));

                // 4h. End-to-end CLI render: CPU vs `--cuda` on the real production
                // entry point, asserting the stage report contains no CPU fallback.
                out.push(cuda_cli_end_to_end(require_cuda));
            }
            None => {
                if require_cuda {
                    out.push(fail(
                        "cuda",
                        "live NVIDIA GPU runtime",
                        "no live NVIDIA GPU detected; --require-all with the cuda feature / \
                         --require-cuda / ABRAS_REQUIRE_CUDA_TESTS makes GPU absence fatal, \
                         because the live parity checks cannot run",
                    ));
                } else {
                    out.push(info(
                        "env",
                        "live NVIDIA GPU runtime",
                        "no live NVIDIA GPU detected on this host (deterministic CPU f64 fallback active; all-kernel + multi-arch SASS audits ran via nvcc/cuobjdump)",
                    ));
                }
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        use abras_core::blackwell::{CudaAuditStatus, compile_and_audit_cuda_sass};
        if require_cuda {
            out.push(fail(
                "cuda",
                "--require-all / --require-cuda",
                "abras-verify was built without `--features cuda`; the only audit that can run \
                 here covers one kernel, so the CUDA gate cannot pass — rebuild with \
                 `--features cuda`, or drop --require-all in a CUDA-free build",
            ));
        }
        match compile_and_audit_cuda_sass("sm_75") {
            CudaAuditStatus::VerifiedSass {
                arch,
                sass_instructions,
            } => out.push(with_metric(
                pass(
                    "cuda",
                    "CUDA SASS zero-FMA audit (rebuild with --features cuda for every production kernel)",
                    format!(
                        "compiled Blackwell kernel ({arch}) via nvcc --fmad=false & audited {sass_instructions} SASS instrs (0 FMA)"
                    ),
                ),
                json!({ "arch": arch, "sass_instructions": sass_instructions }),
            )),
            CudaAuditStatus::ToolchainUnavailable {
                ptx_reference_instructions,
            } => out.push(info(
                "cuda",
                "CUDA SASS zero-FMA audit",
                format!(
                    "nvcc/cuobjdump not installed; verified {ptx_reference_instructions} reference PTX instrs (0 FMA)"
                ),
            )),
            CudaAuditStatus::Failed(msg) => out.push(fail(
                "cuda",
                "CUDA SASS zero-FMA audit",
                msg,
            )),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Boren et al. (ICAD 2015) coloration gate (H5)
// ---------------------------------------------------------------------------

/// Sum of the dB magnitudes of every enabled filter at each frequency.
///
/// A cascade's magnitude is the product of the stages' magnitudes, so the dB
/// responses add. The fixture filters are all valid at 48 kHz.
fn eq_correction_db(
    filters: &[abras_core::hptf::autoeq::EqFilter],
    freqs_hz: &[f64],
    sample_rate: f64,
) -> Vec<f64> {
    let mut response = vec![0.0; freqs_hz.len()];
    for filter in filters.iter().filter(|filter| filter.enabled) {
        let biquad = filter
            .biquad(sample_rate)
            .expect("coloration fixture filter must be valid");
        for (value, &freq_hz) in response.iter_mut().zip(freqs_hz) {
            *value += biquad
                .magnitude_db(freq_hz, sample_rate)
                .expect("fixture frequencies are below Nyquist");
        }
    }
    response
}

/// The H5 gate: a neutral EQ correction must pass the Boren coloration limits,
/// while the same correction plus one high-Q ringing peak must fail them.
///
/// Fixture: a smooth headphone-like baseline (broad 5 dB bass shelf, -3 dB at
/// 3 kHz, +2 dB at 8 kHz, all Q = 0.7). The neutral correction is the exact
/// inverse of those three filters, so its residual is 0 dB. The colored
/// correction adds +10 dB at 3 kHz with Q = 10, a narrow ring that the paper's
/// peak detector must catch.
///
/// `ABRAS_SABOTAGE_COLORATION=1` feeds the colored correction to the *neutral*
/// leg, so the check goes red and proves the gate is load-bearing.
fn coloration_gate(sabotage: bool) -> Check {
    use abras_core::coloration::{
        BROADBAND_ERROR_LIMIT_DB, ColorationMetrics, F_HIGH_HZ, F_LOW_HZ, PEAK_ERROR_LIMIT_DB,
        coloration_metrics,
    };
    use abras_core::hptf::autoeq::{EqFilter, FilterKind};

    const SAMPLE_RATE: f64 = 48_000.0;
    const POINTS: usize = 1025;

    let freqs: Vec<f64> = (0..POINTS)
        .map(|index| F_LOW_HZ * (F_HIGH_HZ / F_LOW_HZ).powf(index as f64 / (POINTS - 1) as f64))
        .collect();
    let peaking = |freq_hz: f64, gain_db: f64, q: f64| EqFilter {
        enabled: true,
        kind: FilterKind::Peaking,
        freq_hz,
        gain_db,
        q,
    };
    let shelf = |freq_hz: f64, gain_db: f64, q: f64| EqFilter {
        enabled: true,
        kind: FilterKind::LowShelfQ,
        freq_hz,
        gain_db,
        q,
    };

    let baseline = [
        shelf(150.0, 5.0, 0.7),
        peaking(3_000.0, -3.0, 0.7),
        peaking(8_000.0, 2.0, 0.7),
    ];
    let neutral = [
        shelf(150.0, -5.0, 0.7),
        peaking(3_000.0, 3.0, 0.7),
        peaking(8_000.0, -2.0, 0.7),
    ];
    let colored = [
        neutral[0].clone(),
        neutral[1].clone(),
        neutral[2].clone(),
        peaking(3_000.0, 10.0, 10.0),
    ];

    let baseline_db = eq_correction_db(&baseline, &freqs, SAMPLE_RATE);
    let neutral_db = eq_correction_db(&neutral, &freqs, SAMPLE_RATE);
    let colored_db = eq_correction_db(&colored, &freqs, SAMPLE_RATE);
    let target = vec![0.0; POINTS];
    let post = |correction: &[f64]| -> Vec<f64> {
        baseline_db
            .iter()
            .zip(correction)
            .map(|(baseline, correction)| baseline + correction)
            .collect()
    };
    let neutral_metrics = coloration_metrics(&freqs, &post(&neutral_db), &target)
        .expect("coloration fixture spectrum is valid");
    let colored_metrics = coloration_metrics(&freqs, &post(&colored_db), &target)
        .expect("coloration fixture spectrum is valid");

    let gated = if sabotage {
        colored_metrics
    } else {
        neutral_metrics
    };
    let neutral_ok = gated.passes_transparency_gate();
    let colored_rejected = !colored_metrics.passes_transparency_gate();
    let ok = neutral_ok && colored_rejected;

    let metrics_json = |metrics: &ColorationMetrics| {
        json!({
            "peak_error_db": metrics.peak_error_db,
            "notch_error_db": metrics.notch_error_db,
            "erb_error_db": metrics.erb_error_db,
            "broadband_error_db": metrics.broadband_error_db,
        })
    };
    let detail = format!(
        "neutral E_pk={:.3} E_n={:.3} E_ERB={:.3} E_br={:.3} dB; \
         +10 dB Q=10 ring E_pk={:.3} E_br={:.3} dB; gate E_pk<={:.2}, E_br<={:.2} dB{}",
        neutral_metrics.peak_error_db,
        neutral_metrics.notch_error_db,
        neutral_metrics.erb_error_db,
        neutral_metrics.broadband_error_db,
        colored_metrics.peak_error_db,
        colored_metrics.broadband_error_db,
        PEAK_ERROR_LIMIT_DB,
        BROADBAND_ERROR_LIMIT_DB,
        if sabotage {
            " [ABRAS_SABOTAGE_COLORATION: neutral leg fed the colored correction]"
        } else {
            ""
        }
    );
    let check = if ok {
        pass(
            "coloration",
            "Boren et al. (ICAD 2015) coloration gate on an EQ correction",
            detail,
        )
    } else {
        fail(
            "coloration",
            "Boren et al. (ICAD 2015) coloration gate on an EQ correction",
            detail,
        )
    };
    with_metric(
        check,
        json!({
            "peak_limit_db": PEAK_ERROR_LIMIT_DB,
            "broadband_limit_db": BROADBAND_ERROR_LIMIT_DB,
            "neutral": metrics_json(&neutral_metrics),
            "colored": metrics_json(&colored_metrics),
            "sabotage": sabotage,
        }),
    )
}

/// Run the H5 coloration gate. `ABRAS_SABOTAGE_COLORATION=1|true` turns it red in
/// unit-test and `--features test-support` builds; the shipped verifier always runs
/// the unsabotaged gate (form C, policy §1.3).
pub fn coloration() -> Vec<Check> {
    let sabotage = coloration_sabotage();
    vec![coloration_gate(sabotage)]
}

/// Form C reader for [`coloration`].
#[cfg(any(test, feature = "test-support"))]
fn coloration_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_COLORATION").as_deref(),
        Ok("1") | Ok("true")
    )
}

/// Release twin: no environment variable weakens the shipped verifier.
#[cfg(not(any(test, feature = "test-support")))]
fn coloration_sabotage() -> bool {
    false
}

// ---------------------------------------------------------------------------
// Ballistic display group: a meter's transient response must not depend on the
// rate at which the GUI asks for a frame.
// ---------------------------------------------------------------------------

/// Display frame rates the group measures: 20 fps (a slow console/GUI tick),
/// 60 fps (the GUI default) and 144 fps (a high-refresh panel).
const BALLISTIC_FPS: [f64; 3] = [20.0, 60.0, 144.0];

/// A sabotage switch local to this group, same affirmative-only semantics as
/// `ABRAS_SABOTAGE_COLORATION`.
fn ballistic_flag(name: &str) -> bool {
    matches!(std::env::var(name).as_deref(), Ok("1") | Ok("true"))
}

/// Linear amplitude -> dB, with silence at `-inf` (the follower's own input law).
fn ballistic_db(linear: f64) -> f64 {
    if linear.is_finite() && linear > 0.0 {
        20.0 * linear.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// One frame of a Hann-shaped burst envelope: `peak` at the centre, zero
/// outside `+-len/2`.
fn ballistic_burst(t: f64, center: f64, len: f64, peak: f64) -> f64 {
    let x = (t - center) / len;
    if x.abs() >= 0.5 {
        0.0
    } else {
        peak * (std::f64::consts::PI * (x + 0.5)).sin().powi(2)
    }
}

/// A transient shorter than a display frame is shown in the frame that contains
/// it, at all three frame rates.
///
/// The signal is modelled on a fine sub-frame grid (9600 samples per frame) and
/// each frame hands the follower its block maximum. The burst centre is placed
/// 0.37 of a frame past the frame edge, so a meter that only samples the signal
/// at frame boundaries misses it.
///
/// Sabotage: `ABRAS_SABOTAGE_VERIFY_BALLISTIC_ATTACK=1` samples the envelope
/// only at the frame boundary, the classic block-quantised meter; the burst is
/// then absent from every frame and the same-frame reading assertion goes red.
pub fn ballistic_attack() -> Check {
    const PEAK: f64 = 0.5;
    const BURST_S: f64 = 0.001;
    const SUB: usize = 9600;
    const WINDOW_S: f64 = 0.3;
    let sabotaged = ballistic_flag("ABRAS_SABOTAGE_VERIFY_BALLISTIC_ATTACK");
    let peak_db = ballistic_db(PEAK);

    let mut failures: Vec<String> = Vec::new();
    let mut metrics = serde_json::Map::new();
    let mut worst_err = 0.0_f64;
    for &fps in &BALLISTIC_FPS {
        let dt = 1.0 / fps;
        let frames = (WINDOW_S * fps).ceil() as usize + 1;
        // Put the burst centre exactly on a sub-frame sample so the block
        // maximum is the envelope peak, not a nearby grid point.
        let offset = (0.37 * SUB as f64).round() / SUB as f64;
        // Zero-based frame index that contains the burst centre.
        let burst_frame = (0.1 * fps).floor() as usize;
        let center = burst_frame as f64 * dt + offset * dt;
        let envelope = |t: f64| ballistic_burst(t, center, BURST_S, PEAK);

        let mut follower = abras_core::meter::PpmFollower::new(abras_core::meter::PPM_FLOOR_DB);
        let mut before = f64::NAN;
        let mut at = f64::NAN;
        let mut after = f64::NAN;
        for frame in 0..frames {
            let input = if sabotaged {
                // Boundary sample only: the inter-frame burst is invisible.
                envelope((frame + 1) as f64 * dt)
            } else {
                (0..SUB)
                    .map(|j| envelope(frame as f64 * dt + j as f64 * dt / SUB as f64))
                    .fold(0.0_f64, f64::max)
            };
            if frame == burst_frame {
                before = follower.db();
            }
            follower.update_linear(input as f32, dt);
            if frame == burst_frame {
                at = follower.db();
            } else if frame == burst_frame + 1 {
                after = follower.db();
            }
        }

        let attack_err = (at - peak_db).abs();
        worst_err = worst_err.max(attack_err);
        if before != abras_core::meter::PPM_FLOOR_DB {
            failures.push(format!(
                "{fps:.0} fps: pre-burst reading {before} dB is not the floor"
            ));
        }
        if attack_err.is_nan() || attack_err > 1e-6 {
            failures.push(format!(
                "{fps:.0} fps: burst frame reads {at} dB, want {peak_db} dB"
            ));
        }
        let want_after = peak_db - abras_core::meter::PPM_TYPE_II_DB_PER_S * dt;
        let after_err = (after - want_after).abs();
        if after_err.is_nan() || after_err > 1e-6 {
            failures.push(format!(
                "{fps:.0} fps: next frame reads {after} dB, want {want_after} dB"
            ));
        }
        metrics.insert(
            format!("{fps:.0}_fps"),
            json!({
                "frame_s": dt,
                "burst_frame": burst_frame,
                "burst_offset_in_frame": offset,
                "read_db": at,
                "attack_error_db": attack_err,
                "next_frame_db": after,
                "next_frame_fall_db": after - at,
            }),
        );
    }

    let detail = format!(
        "1 ms burst at 0.37 of a frame: same-frame reading max err {worst_err:.3e} dB \
         (peak {peak_db:.4} dB, floor {:.0} dB){}",
        abras_core::meter::PPM_FLOOR_DB,
        if sabotaged {
            " [ABRAS_SABOTAGE_VERIFY_BALLISTIC_ATTACK: frame-boundary sampling, burst dropped]"
        } else {
            ""
        }
    );
    let check = if failures.is_empty() {
        pass(
            "ballistic",
            "inter-frame transient attack at 20/60/144 fps",
            detail,
        )
    } else {
        fail(
            "ballistic",
            "inter-frame transient attack at 20/60/144 fps",
            format!("{}; {}", failures.join("; "), detail),
        )
    };
    with_metric(check, json!({ "rates": metrics, "sabotage": sabotaged }))
}

/// The PPM Type II fall is `-8.571 dB/s` at every display frame rate: 2.8 s
/// after a 0 dB peak the bar reads -24 dB whether the GUI asked 56, 168 or 403
/// times.
///
/// Sabotage: `ABRAS_SABOTAGE_VERIFY_BALLISTIC_FALL=1` withholds the wall-clock
/// interval, so the bar never moves and the rate assertion goes red. (The core
/// meter's own switch is compiled out of production builds by design; the
/// verifier carries its own leg, like `ABRAS_SABOTAGE_COLORATION`.)
pub fn ballistic_type_ii_fall() -> Check {
    const WINDOW_S: f64 = 2.8;
    let sabotaged = ballistic_flag("ABRAS_SABOTAGE_VERIFY_BALLISTIC_FALL");
    let rate = abras_core::meter::PPM_TYPE_II_DB_PER_S;

    let mut failures: Vec<String> = Vec::new();
    let mut metrics = serde_json::Map::new();
    let mut worst_err = 0.0_f64;
    let mut worst_rate_err = 0.0_f64;
    for &fps in &BALLISTIC_FPS {
        let dt = 1.0 / fps;
        let frames = (WINDOW_S * fps).round() as usize;
        // The sabotage leg withholds the wall-clock interval, the classic
        // "fall per frame count" bug: the bar cannot move at any frame rate.
        let step = if sabotaged { 0.0 } else { dt };
        let mut follower = abras_core::meter::PpmFollower::new(f64::NEG_INFINITY);
        follower.update_db(0.0, step);
        for _ in 0..frames {
            follower.update_db(f64::NEG_INFINITY, step);
        }
        let elapsed = frames as f64 * dt;
        let db = follower.db();
        let want = -rate * elapsed;
        let err = if db.is_finite() {
            (db - want).abs()
        } else {
            f64::INFINITY
        };
        worst_err = worst_err.max(err);
        // Implied fall rate is the frame-rate-independent quantity.
        let implied = if db.is_finite() && elapsed > 0.0 {
            -db / elapsed
        } else {
            f64::INFINITY
        };
        worst_rate_err = worst_rate_err.max((implied - rate).abs());
        if err.is_nan() || err > 1e-9 {
            failures.push(format!(
                "{fps:.0} fps: {db} dB after {elapsed:.4} s, want {want} dB"
            ));
        }
        metrics.insert(
            format!("{fps:.0}_fps"),
            json!({
                "frames": frames,
                "elapsed_s": elapsed,
                "read_db": db,
                "want_db": want,
                "implied_rate_db_per_s": implied,
                "error_db": err,
            }),
        );
    }

    let detail = format!(
        "fall over 2.8 s: max |read - (-24 dB)| = {worst_err:.3e} dB, \
         max |implied rate - {rate:.6}| = {worst_rate_err:.3e} dB/s{}",
        if sabotaged {
            " [ABRAS_SABOTAGE_VERIFY_BALLISTIC_FALL: no wall-clock interval, the bar cannot fall]"
        } else {
            ""
        }
    );
    let check = if failures.is_empty() {
        pass(
            "ballistic",
            "PPM Type II fall is frame-rate independent at 20/60/144 fps",
            detail,
        )
    } else {
        fail(
            "ballistic",
            "PPM Type II fall is frame-rate independent at 20/60/144 fps",
            format!("{}; {}", failures.join("; "), detail),
        )
    };
    with_metric(check, json!({ "rates": metrics, "sabotage": sabotaged }))
}

/// The independent peak hold keeps the tick at the peak through the 1.5 s
/// window at each frame rate, then releases it at the Type II rate.
///
/// The discrete follower can consume one extra frame before the first fall step
/// (the frame that brings `hold_left` to zero still holds), so the post-release
/// value is checked within 1.5 frames of the continuous law.
///
/// Sabotage: `ABRAS_SABOTAGE_VERIFY_BALLISTIC_HOLD=1` withholds the wall-clock
/// interval, so the tick never expires and the release assertion goes red.
pub fn ballistic_peak_hold() -> Check {
    let sabotaged = ballistic_flag("ABRAS_SABOTAGE_VERIFY_BALLISTIC_HOLD");
    let rate = abras_core::meter::PPM_TYPE_II_DB_PER_S;
    let hold_s = abras_core::meter::PPM_HOLD_S;

    let mut failures: Vec<String> = Vec::new();
    let mut metrics = serde_json::Map::new();
    let mut worst_err = 0.0_f64;
    for &fps in &BALLISTIC_FPS {
        let dt = 1.0 / fps;
        let step = if sabotaged { 0.0 } else { dt };
        let mut follower = abras_core::meter::PpmFollower::new(f64::NEG_INFINITY);
        follower.update_db(0.0, step);
        // One frame short of the window: the tick must still sit at the peak.
        let pre_frames = (hold_s * fps).round() as usize - 1;
        for _ in 0..pre_frames {
            follower.update_db(f64::NEG_INFINITY, step);
        }
        let pre_elapsed = pre_frames as f64 * dt;
        let held = follower.hold_db();
        if held != 0.0 {
            failures.push(format!(
                "{fps:.0} fps: hold reads {held} dB at {pre_elapsed:.4} s, want 0 dB"
            ));
        }
        // Exhaust the window and another second of fall.
        let fall_frames = (hold_s * fps).round() as usize - pre_frames + fps.round() as usize;
        for _ in 0..fall_frames {
            follower.update_db(f64::NEG_INFINITY, step);
        }
        let elapsed = pre_elapsed + fall_frames as f64 * dt;
        let released = follower.hold_db();
        let want = -rate * (elapsed - hold_s);
        let err = (released - want).abs();
        worst_err = worst_err.max(err);
        let tolerance = 1.5 * rate * dt + 1e-9;
        if err.is_nan() || err > tolerance || released >= 0.0 {
            failures.push(format!(
                "{fps:.0} fps: hold reads {released} dB at {elapsed:.4} s, want {want} dB \
                 (+-{tolerance:.4})"
            ));
        }
        metrics.insert(
            format!("{fps:.0}_fps"),
            json!({
                "pre_expiry_s": pre_elapsed,
                "held_db": held,
                "released_at_s": elapsed,
                "released_db": released,
                "want_db": want,
                "tolerance_db": tolerance,
            }),
        );
    }

    let detail = format!(
        "hold stays at 0 dB through {:.2} s and releases at {rate:.4} dB/s; \
         max |released - law| = {worst_err:.3e} dB{}",
        hold_s - 1.0 / 20.0,
        if sabotaged {
            " [ABRAS_SABOTAGE_VERIFY_BALLISTIC_HOLD: no wall-clock interval, the tick never releases]"
        } else {
            ""
        }
    );
    let check = if failures.is_empty() {
        pass(
            "ballistic",
            "peak hold holds 1.5 s at 20/60/144 fps",
            detail,
        )
    } else {
        fail(
            "ballistic",
            "peak hold holds 1.5 s at 20/60/144 fps",
            format!("{}; {}", failures.join("; "), detail),
        )
    };
    with_metric(check, json!({ "rates": metrics, "sabotage": sabotaged }))
}

/// A transient block inside a frame window survives the quiet blocks that
/// follow it, at every frame rate: the display latches the peak of the window,
/// not the last block, and keeps that latch across later frames.
///
/// The audio side observes 720 blocks per second; the display consumes one
/// reading per frame (36, 12 or 5 blocks). The transient is block 100, so its
/// distance from the end of its frame window differs at each rate, and a
/// last-frame display drops it in all three.
///
/// Sabotage: `ABRAS_SABOTAGE_VERIFY_BALLISTIC_LATCH=1` lets only the last block
/// of each frame reach the telemetry, the last-block bug this check exists to
/// catch; the quiet tail then hides the transient.
pub fn ballistic_window_latch() -> Check {
    const BLOCKS_PER_S: f64 = 720.0;
    const TRANSIENT_BLOCK: usize = 100;
    const LOUD: f32 = 0.5;
    const QUIET: f32 = 0.001;
    const WINDOW_S: f64 = 0.5;
    let sabotaged = ballistic_flag("ABRAS_SABOTAGE_VERIFY_BALLISTIC_LATCH");
    let loud_db = ballistic_db(f64::from(LOUD));

    let mut failures: Vec<String> = Vec::new();
    let mut metrics = serde_json::Map::new();
    let mut worst_err = 0.0_f64;
    for &fps in &BALLISTIC_FPS {
        let blocks_per_frame = (BLOCKS_PER_S / fps).round() as usize;
        let frames = (WINDOW_S * fps).ceil() as usize;
        let meters = abras_core::meter::LimiterMeters::default();
        let mut display = abras_core::meter::LimiterDisplay::default();
        let dt = 1.0 / fps;
        let mut transient_frame = None;
        let mut bar_at_transient = f64::NAN;
        for frame in 0..frames {
            let first = frame * blocks_per_frame;
            for block in first..first + blocks_per_frame {
                if sabotaged && block + 1 != first + blocks_per_frame {
                    continue; // only the last block of the frame is observed
                }
                let amp = if block == TRANSIENT_BLOCK {
                    LOUD
                } else {
                    QUIET
                };
                meters.observe(&[amp, amp], &[0.0, 0.0], &[amp * 0.8, amp * 0.8]);
            }
            if (first..first + blocks_per_frame).contains(&TRANSIENT_BLOCK) {
                transient_frame = Some(frame);
            }
            let reading = meters.take();
            display.consume(&reading, dt);
            if transient_frame == Some(frame) {
                bar_at_transient = display.input[0].db();
            }
        }
        let latched = display.peak_input_db(0);
        let err = (latched - loud_db).abs();
        worst_err = worst_err.max(err);
        if err.is_nan() || err > 1e-6 {
            failures.push(format!(
                "{fps:.0} fps: final input latch {latched} dB, want {loud_db} dB"
            ));
        }
        let bar_err = (bar_at_transient - loud_db).abs();
        if bar_err.is_nan() || bar_err > 1e-6 {
            failures.push(format!(
                "{fps:.0} fps: bar in the transient frame reads {bar_at_transient} dB, \
                 want {loud_db} dB"
            ));
        }
        metrics.insert(
            format!("{fps:.0}_fps"),
            json!({
                "blocks_per_frame": blocks_per_frame,
                "frames": frames,
                "transient_frame": transient_frame,
                "bar_at_transient_db": bar_at_transient,
                "latched_db": latched,
                "error_db": err,
            }),
        );
    }

    let detail = format!(
        "transient block 100 of a 0.5 s run followed by quiet blocks: final latch \
         max err {worst_err:.3e} dB (want {loud_db:.4} dB){}",
        if sabotaged {
            " [ABRAS_SABOTAGE_VERIFY_BALLISTIC_LATCH: only the last block of each frame is observed]"
        } else {
            ""
        }
    );
    let check = if failures.is_empty() {
        pass(
            "ballistic",
            "frame-window transient survives the last block at 20/60/144 fps",
            detail,
        )
    } else {
        fail(
            "ballistic",
            "frame-window transient survives the last block at 20/60/144 fps",
            format!("{}; {}", failures.join("; "), detail),
        )
    };
    with_metric(check, json!({ "rates": metrics, "sabotage": sabotaged }))
}

/// Run the ballistic group: attack, Type II fall, peak hold and the limiter
/// display's window latch, each at 20, 60 and 144 fps.
pub fn ballistic() -> Vec<Check> {
    vec![
        ballistic_attack(),
        ballistic_type_ii_fall(),
        ballistic_peak_hold(),
        ballistic_window_latch(),
    ]
}

// ---------------------------------------------------------------------------
// Docs group: live documentation claims must agree with the tree, and every
// audited operator spec must carry a testable acceptance block.
// ---------------------------------------------------------------------------

/// The repository root, from the verifier's own manifest directory.
fn docs_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

/// Backticked path citations rooted at a tree directory. A token such as
/// `` `crates/abras-core/src/bem.rs:12` `` yields `crates/abras-core/src/bem.rs`.
/// Placeholders (`<FILE>`, `*`, `$VAR`), prose fragments and bare filenames are
/// not citations and are ignored.
fn docs_path_citations(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else {
            break;
        };
        let raw = &after[..close];
        rest = &after[close + 1..];
        let token = raw
            .split(':')
            .next()
            .unwrap_or(raw)
            .trim_end_matches(['/', '.', ',', ';', ')']);
        let rooted = ["crates/", "docs/", "scripts/", "vendor/"]
            .iter()
            .any(|prefix| token.starts_with(prefix));
        if !rooted
            || token.contains(char::is_whitespace)
            || token.contains(['<', '>', '*', '?', '$', '{', '}', '|'])
        {
            continue;
        }
        out.push(token.to_string());
    }
    out
}

/// Every `## Acceptance (testable)`-style heading in a line, regardless of the
/// heading level the author chose.
fn docs_is_acceptance_heading(line: &str) -> bool {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('#') {
        return false;
    }
    trimmed
        .trim_start_matches('#')
        .trim_start()
        .to_ascii_lowercase()
        .starts_with("acceptance (testable)")
}

fn docs_heading_level(line: &str) -> usize {
    line.chars().take_while(|c| *c == '#').count()
}

/// Check one `## Implementation spec — ...` section for a non-empty
/// `Acceptance (testable)` block. The spec is located by a stable heading
/// prefix; a missing heading or a missing/empty block is an error, never a skip.
fn docs_acceptance_block(lines: &[&str], spec_prefix: &str) -> Result<usize, String> {
    let start = lines
        .iter()
        .position(|line| line.starts_with(spec_prefix))
        .ok_or_else(|| format!("spec heading `{spec_prefix}` not found"))?;
    // The section ends at the next level-2 heading that is not the acceptance
    // block itself (authors may write `## Acceptance (testable)` directly).
    let end = lines
        .iter()
        .enumerate()
        .skip(start + 1)
        .find(|(_, line)| line.starts_with("## ") && !docs_is_acceptance_heading(line))
        .map(|(i, _)| i)
        .unwrap_or(lines.len());
    let acceptance = (start + 1..end)
        .find(|&i| docs_is_acceptance_heading(lines[i]))
        .ok_or_else(|| {
            format!(
                "missing `## Acceptance (testable)` block in `{spec_prefix}` \
                 (section lines {}-{end})",
                start + 1
            )
        })?;
    // The body runs to the next heading at the same or a higher level.
    let level = docs_heading_level(lines[acceptance]);
    let body_end = (acceptance + 1..end)
        .find(|&i| {
            let l = docs_heading_level(lines[i]);
            l > 0 && l <= level
        })
        .unwrap_or(end);
    if !lines[acceptance + 1..body_end]
        .iter()
        .any(|line| !line.trim().is_empty())
    {
        return Err(format!(
            "`## Acceptance (testable)` block in `{spec_prefix}` is empty"
        ));
    }
    Ok(acceptance)
}

/// The operator specs the audit requires a testable acceptance block for
/// (item H2): the DTF/HyprEQ port, Easy Mode Master, and full Windows support.
/// The blocks are tracked in [`DOCS_SPEC_DOC`].
const DOCS_REQUIRED_SPECS: [(&str, &str); 3] = [
    (
        "## Implementation spec — binaural transducer coupling, DTF bridge, HyprEQ port",
        "HyprEQ",
    ),
    ("## Implementation spec — Easy Mode Master", "Easy Mode"),
    ("## Implementation spec — full Windows support", "Windows"),
];

/// The tracked document that carries the audited operator acceptance specs.
const DOCS_SPEC_DOC: &str = "docs/design/acceptance-specs.md";

fn docs_read(root: &std::path::Path, rel: &str) -> Result<String, String> {
    let path = root.join(rel);
    std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
}

/// README plus every top-level `docs/*.md`. Documents in subdirectories are
/// not scanned: design records under `docs/design/` are a log of past states
/// and legitimately cite paths as they were, so holding them to the current
/// tree would be a false claim.
fn docs_live_files(root: &std::path::Path) -> Result<Vec<String>, String> {
    let mut files = vec!["README.md".to_string()];
    let dir = root.join("docs");
    let entries = std::fs::read_dir(&dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "md") {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            files.push(format!("docs/{name}"));
        }
    }
    files.sort();
    Ok(files)
}

/// The claim scan: two halves that fail loudly.
///
/// 1. Every backticked tree path a live doc cites must exist. A stale crate
///    path (the crate rename left one behind, for example) is a
///    claim the tree contradicts.
/// 2. Every audited operator spec must carry a non-empty
///    `## Acceptance (testable)` block. A spec without one is not testable, and
///    a missing roadmap is a failure, never a skip.
///
/// Sabotage:
/// - `ABRAS_SABOTAGE_VERIFY_DOCS_CLAIMS=1` appends a citation of a path that
///   does not exist to each scanned document, so the scanner must report it.
/// - `ABRAS_SABOTAGE_VERIFY_DOCS_ACCEPTANCE=1` treats a found acceptance block
///   as empty, so the body requirement must reject it.
pub fn docs() -> Vec<Check> {
    docs_from_root(&docs_root())
}

/// Body of [`docs`], over an explicit root so the missing-fixture arm is
/// testable without touching the checkout.
fn docs_from_root(root: &std::path::Path) -> Vec<Check> {
    let mut out = Vec::new();

    let claim_sabotage = ballistic_flag("ABRAS_SABOTAGE_VERIFY_DOCS_CLAIMS");
    let files = match docs_live_files(root) {
        Ok(files) => files,
        Err(e) => {
            out.push(fail(
                "docs",
                "live doc set",
                format!("cannot enumerate live docs: {e}"),
            ));
            return out;
        }
    };
    for rel in &files {
        let text = match docs_read(root, rel) {
            Ok(text) => text,
            Err(e) => {
                out.push(fail("docs", format!("claim scan: {rel}"), e));
                continue;
            }
        };
        let mut citations = 0usize;
        let mut missing: Vec<String> = Vec::new();
        for (lineno, line) in text.lines().enumerate() {
            for token in docs_path_citations(line) {
                citations += 1;
                if !root.join(&token).exists() {
                    missing.push(format!("{}:{} {token}", lineno + 1, rel));
                }
            }
        }
        if claim_sabotage {
            citations += 1;
            missing.push(format!(
                "{}:{} crates/abras-sabotage-missing/src/lib.rs",
                text.lines().count() + 1,
                rel
            ));
        }
        let detail = if missing.is_empty() {
            format!("{citations} tree-path citations, all present")
        } else {
            let shown = missing
                .iter()
                .take(6)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ");
            format!(
                "{citations} tree-path citations, {} contradicted by the tree: {shown}{}",
                missing.len(),
                if missing.len() > 6 { "; ..." } else { "" }
            )
        };
        let check = if missing.is_empty() {
            pass("docs", format!("claim scan: {rel}"), detail)
        } else {
            fail("docs", format!("claim scan: {rel}"), detail)
        };
        out.push(with_metric(
            check,
            json!({ "citations": citations, "missing": missing }),
        ));
    }

    let acceptance_sabotage = ballistic_flag("ABRAS_SABOTAGE_VERIFY_DOCS_ACCEPTANCE");
    let spec_text = match docs_read(root, DOCS_SPEC_DOC) {
        Ok(text) => text,
        Err(e) => {
            for (_, label) in DOCS_REQUIRED_SPECS {
                out.push(fail(
                    "docs",
                    format!("acceptance block: {label} spec"),
                    format!("required spec document is missing: {e}"),
                ));
            }
            return out;
        }
    };
    let mut lines: Vec<&str> = spec_text.lines().collect();
    if acceptance_sabotage {
        // Blank every acceptance body in the scanned copy: a parser that only
        // looked for the heading would still pass, so the body check must fail.
        let mut i = 0;
        while i < lines.len() {
            if docs_is_acceptance_heading(lines[i]) {
                let level = docs_heading_level(lines[i]);
                let mut j = i + 1;
                while j < lines.len() {
                    let l = docs_heading_level(lines[j]);
                    if l > 0 && l <= level {
                        break;
                    }
                    lines[j] = "";
                    j += 1;
                }
                i = j;
            }
            i += 1;
        }
    }
    for (prefix, label) in DOCS_REQUIRED_SPECS {
        let check = match docs_acceptance_block(&lines, prefix) {
            Ok(heading) => {
                let first_body = (heading + 1..lines.len())
                    .find(|&i| !lines[i].trim().is_empty())
                    .map(|i| lines[i].trim())
                    .unwrap_or("");
                pass(
                    "docs",
                    format!("acceptance block: {label} spec"),
                    format!(
                        "`## Acceptance (testable)` present in {DOCS_SPEC_DOC} at line {}: \
                         {first_body}",
                        heading + 1
                    ),
                )
            }
            Err(e) => fail("docs", format!("acceptance block: {label} spec"), e),
        };
        out.push(with_metric(
            check,
            json!({ "spec": prefix, "document": DOCS_SPEC_DOC, "sabotage": acceptance_sabotage }),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage legs accept only an explicit affirmative (`1` or `true`). A gate or
    /// profiling matrix that exports every flag as `0`, `false`, or another value must
    /// not perturb a green run. `ABRAS_REQUIRE_CUDA_TESTS` keeps its historical lax
    /// semantics (any non-empty, non-`0` value demands the tests). Pure over the value
    /// so the semantics are testable without mutating the shared process environment.
    fn sabotage_flag_value(value: Option<&str>) -> bool {
        matches!(value, Some("1") | Some("true"))
    }

    #[cfg(feature = "cuda")]
    fn sabotage_flag(name: &str) -> bool {
        sabotage_flag_value(std::env::var(name).ok().as_deref())
    }

    /// Sabotage leg: restore the lax non-empty/non-`0` rule and the `false`/`stale`
    /// assertions go red, proving a gate matrix that exports `=0`/`=false` cannot
    /// perturb a green E2E run.
    #[test]
    fn sabotage_flag_semantics_require_an_explicit_affirmative() {
        assert!(!sabotage_flag_value(None));
        assert!(!sabotage_flag_value(Some("")));
        assert!(!sabotage_flag_value(Some("0")));
        assert!(!sabotage_flag_value(Some("false")));
        assert!(!sabotage_flag_value(Some("stale")));
        assert!(sabotage_flag_value(Some("1")));
        assert!(sabotage_flag_value(Some("true")));
    }

    /// `--audit-cochlea` decodes only the encodings its WAV decoder has arms for.
    /// An 8-bit PCM file used to fall through to `0.0` and still print a full
    /// externalization report, i.e. a measurement of silence; it must be rejected
    /// instead. Sabotage leg: `ABRAS_SABOTAGE_COCHLEA_WAV_ENC=1` makes the
    /// predicate accept everything and the `!supported` assertions go red.
    #[test]
    fn cochlea_wav_encoding_guard_rejects_undecodable_formats() {
        for (float, bits) in [
            (false, 16),
            (false, 24),
            (false, 32),
            (true, 32),
            (true, 64),
        ] {
            assert!(
                cochlea_wav_encoding_supported(float, bits),
                "float={float} bits={bits} has a decoder arm and must be accepted"
            );
        }
        for (float, bits) in [(false, 8), (false, 64), (true, 8), (true, 16), (true, 24)] {
            assert!(
                !cochlea_wav_encoding_supported(float, bits),
                "float={float} bits={bits} has no decoder arm and must be rejected"
            );
        }
    }

    /// Minimal RIFF/WAVE container around the given chunks, with the word-alignment
    /// pad byte a real writer emits after an odd-sized chunk.
    #[cfg(feature = "cuda")]
    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (id, data) in chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
            if data.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    /// Chunk walking must honour the declared sizes and the pad byte, and decode
    /// little-endian interleaved `f32` exactly.
    #[cfg(feature = "cuda")]
    #[test]
    fn parse_wav_f32_walks_chunks_and_decodes_samples() {
        let samples: Vec<f32> = vec![0.5, -0.25, 1.0e-3];
        let mut data = Vec::new();
        for s in &samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        // The 3-byte LIST chunk forces the alignment pad before `data`.
        let bytes = riff(&[(b"LIST", b"abc"), (b"data", &data)]);
        assert_eq!(parse_wav_f32(&bytes).expect("valid WAV"), samples);
    }

    /// A `data` chunk that claims more bytes than the file holds is a truncated
    /// render, not a short one. Clamping it to EOF would let two equally
    /// truncated CPU/GPU outputs compare equal and pass the parity gate.
    /// Sabotage leg: `ABRAS_SABOTAGE_WAV_TRUNCATED=1` disables the guard, the
    /// payload parses as one sample, and the `is_err` assertion goes red.
    #[cfg(feature = "cuda")]
    #[test]
    fn parse_wav_f32_rejects_a_truncated_data_chunk() {
        let bytes = riff(&[(b"data", &[0u8; 8])]);
        let truncated = &bytes[..bytes.len() - 4];
        let parsed = parse_wav_f32(truncated);
        assert!(
            parsed.is_err(),
            "truncated data chunk parsed as {:?} sample(s)",
            parsed.map(|v| v.len())
        );
    }

    /// A report shaped exactly as `cuda_report::print_summary` emits it.
    #[cfg(feature = "cuda")]
    fn stage_report(lines: &[&str]) -> String {
        lines
            .iter()
            .map(|l| format!("[cuda] stage {l}\n"))
            .collect()
    }

    /// The audit gate must demand one report per kernel in `ALL_CUDA_KERNELS`,
    /// not a frozen literal: a kernel added or removed moves the expected count
    /// with the array. The `23` assertion makes a kernel-set change visible here
    /// instead of silently shifting the pass threshold. Raised 20 -> 22 after
    /// `fft_dit_f64` and `hoa_bed_decode` joined the set in 6ffb193 (22/22,
    /// 131994 SASS instrs, 0 FMA), then 22 -> 23 for `bem_assemble` in 8829b6a
    /// (23/23, 133053 SASS instrs, 0 FMA). The inventory guard pins the seven
    /// standalone kernels and the on-disk `kernels/*.cu` set: 23 + 7 = 30.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_kernel_audit_complete_covers_every_production_kernel() {
        let expected = abras_cuda::ALL_CUDA_KERNELS.len();
        assert_eq!(
            expected, 23,
            "ALL_CUDA_KERNELS length changed; re-verify the zero-FMA SASS audit covers \
             the new kernel set before updating this expectation"
        );
        assert_eq!(
            CUDA_STANDALONE_KERNELS.len(),
            7,
            "the standalone kernel set changed; re-verify its multi-arch audit rows \
             and update this expectation"
        );
        let registered: Vec<&str> = abras_cuda::ALL_CUDA_KERNELS
            .iter()
            .map(|kernel| kernel.name)
            .collect();
        let (registered_count, standalone_count, disk_count) = cuda_kernel_inventory()
            .expect("the registered + standalone union must equal the tracked .cu set");
        assert_eq!(
            (registered_count, standalone_count, disk_count),
            (23, 7, 30),
            "kernel inventory changed; re-verify the cuda gate covers the new .cu files"
        );

        // Sabotage legs for the union guard: a missing or extra `.cu` stem must
        // be rejected, so the guard cannot pass vacuously.
        let mut disk: Vec<String> = registered
            .iter()
            .chain(CUDA_STANDALONE_KERNELS.iter())
            .map(|stem| (*stem).to_owned())
            .collect();
        disk.sort_unstable();
        assert_eq!(
            cuda_kernel_inventory_check(&registered, &CUDA_STANDALONE_KERNELS, &disk),
            Ok((23, 7, 30))
        );
        let mut missing = disk.clone();
        missing.pop();
        assert!(
            cuda_kernel_inventory_check(&registered, &CUDA_STANDALONE_KERNELS, &missing).is_err(),
            "a missing .cu file must fail the inventory guard"
        );
        let mut extra = disk;
        extra.push("stale_kernel".to_owned());
        assert!(
            cuda_kernel_inventory_check(&registered, &CUDA_STANDALONE_KERNELS, &extra).is_err(),
            "an unaccounted .cu file must fail the inventory guard"
        );

        assert!(
            cuda_kernel_audit_complete(expected),
            "{expected} reports (one per kernel) must satisfy the gate"
        );
        assert!(
            !cuda_kernel_audit_complete(expected - 1),
            "one missing kernel report must fail the gate"
        );
        assert!(
            !cuda_kernel_audit_complete(expected + 1),
            "extra reports must not be mistaken for the production set"
        );
        assert!(!cuda_kernel_audit_complete(0));
    }

    /// The e2e aggregates three invocation reports because no single plus
    /// configuration reaches every required stage. Each required stage must be
    /// a strict `GPU` sighting; a required-stage fallback (alone or mixed into
    /// a successful stage line) must fail the gate, while a documented
    /// non-required fallback (e.g. `magls-diffuse` below its measured
    /// crossover) must not.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_e2e_gate_requires_every_stage_the_invocations_exercise() {
        let room = stage_report(&[
            "fdtd: GPU (2 call(s); 65x54x32 voxels, 450 steps)",
            "raytrace-hoa-bands: GPU (4 call(s); 10 bands x 2048 rays x 48 bounces)",
            "fft: GPU (1 call(s))",
        ]);
        let room_ntt = stage_report(&[
            "fdtd: GPU (2 call(s); 65x54x32 voxels, 450 steps)",
            "raytrace-hoa-bands: GPU (4 call(s); 10 bands x 2048 rays x 48 bounces)",
            "ntt: GPU (8 call(s))",
        ]);
        let mesh = stage_report(&[
            "bem-head-mesh: GPU (1 call(s); solid angle on device)",
            "bem-solid-angle: GPU (1 call(s))",
            "bem-matvec: GPU (6 call(s))",
            "fft: GPU (1 call(s))",
        ]);

        let all = vec![room.clone(), room_ntt.clone(), mesh.clone()];
        assert_eq!(CUDA_E2E_REQUIRED_STAGES.len(), 7);
        assert!(
            missing_gpu_stages(&all).is_empty(),
            "all-GPU invocations reported missing stages: {:?}",
            missing_gpu_stages(&all)
        );
        let seen = gpu_stage_names(&all);
        for (label, accepted) in CUDA_E2E_REQUIRED_STAGES {
            assert!(
                stage_family_satisfied(label, accepted, &seen),
                "fixture must satisfy stage family {label}"
            );
        }
        assert_eq!(
            seen,
            vec![
                "bem-head-mesh",
                "bem-matvec",
                "bem-solid-angle",
                "fdtd",
                "fft",
                "ntt",
                "raytrace-hoa-bands"
            ]
        );
        assert_eq!(cpu_fallback_lines(&all), 0);

        // The production room render records `fdtd-beta` (per-voxel admittance),
        // not the uniform `fdtd`; it must satisfy the same FDTD family.
        // Sabotage leg: `ABRAS_SABOTAGE_E2E_STAGE_ALIAS=1` restores the
        // literal-only match and this assertion fails.
        let room_beta = stage_report(&[
            "fdtd-beta: GPU (2 call(s); per-voxel beta map (gpu))",
            "raytrace-hoa-bands: GPU (4 call(s))",
            "fft: GPU (1 call(s))",
        ]);
        let room_ntt_no_fdtd = stage_report(&[
            "raytrace-hoa-bands: GPU (4 call(s))",
            "ntt: GPU (8 call(s))",
        ]);
        let with_beta = vec![room_beta, room_ntt_no_fdtd, mesh.clone()];
        assert!(
            missing_gpu_stages(&with_beta).is_empty(),
            "fdtd-beta must satisfy the FDTD requirement: {:?}",
            missing_gpu_stages(&with_beta)
        );
        // No FDTD spelling at all still reports the family missing.
        let no_fdtd = vec![
            stage_report(&[
                "raytrace-hoa-bands: GPU (1 call(s))",
                "fft: GPU (1 call(s))",
            ]),
            stage_report(&["ntt: GPU (1 call(s))"]),
            mesh.clone(),
        ];
        assert_eq!(missing_gpu_stages(&no_fdtd), vec!["fdtd"]);

        // Dropping the head-mesh stage from the only invocation that can
        // produce it must fail even though the other six ran.
        let without_mesh = vec![
            room.clone(),
            room_ntt.clone(),
            stage_report(&[
                "bem-solid-angle: GPU (1 call(s))",
                "bem-matvec: GPU (6 call(s))",
                "fft: GPU (1 call(s))",
            ]),
        ];
        assert_eq!(missing_gpu_stages(&without_mesh), vec!["bem-head-mesh"]);

        // A CPU fallback is not a GPU sighting.
        let ntt_fell_back = vec![
            room.clone(),
            stage_report(&[
                "fdtd: GPU (2 call(s))",
                "raytrace-hoa-bands: GPU (4 call(s))",
                "ntt: CPU fallback (8 call(s); run_goldilocks_ntt_convolve failed: device lost)",
            ]),
            mesh.clone(),
        ];
        assert_eq!(missing_gpu_stages(&ntt_fell_back), vec!["ntt"]);
        assert_eq!(cpu_fallback_lines(&ntt_fell_back), 1);

        // A stage that ran on the GPU and then fell back prints one mixed
        // line. It must count as a fallback, and must not satisfy the gate.
        let mixed = stage_report(&["ntt: GPU (2 call(s)) + CPU fallback (1 call(s); device lost)"]);
        assert!(gpu_stage_name(&mixed).is_none());
        let mixed_all = vec![room.clone(), mixed, mesh.clone()];
        assert_eq!(missing_gpu_stages(&mixed_all), vec!["ntt"]);
        assert_eq!(cpu_fallback_lines(&mixed_all), 1);

        // The single-band tracer's stage name is a different code path and
        // must not satisfy the ten-band gate.
        let single_band = vec![stage_report(&[
            "fdtd: GPU (2 call(s))",
            "raytrace-hoa: GPU (1 call(s))",
            "fft: GPU (1 call(s))",
            "ntt: GPU (1 call(s))",
            "bem-head-mesh: GPU (1 call(s))",
            "bem-solid-angle: GPU (1 call(s))",
            "bem-matvec: GPU (1 call(s))",
        ])];
        assert_eq!(missing_gpu_stages(&single_band), vec!["raytrace-hoa-bands"]);

        // A fallback of a required stage fails even when the same stage also
        // ran on the GPU earlier: the mixed line is not a clean GPU sighting.
        let required_fallback = vec![stage_report(&[
            "fft: GPU (1 call(s)) + CPU fallback (1 call(s); device lost)",
        ])];
        assert_eq!(required_stage_fallbacks(&required_fallback), vec!["fft"]);

        // An `fdtd-beta` fallback belongs to the fdtd family unless the
        // test-only alias ablation is armed, matching the alias-aware
        // required-stage matching used for GPU sightings.
        let beta_fallback = vec![stage_report(&[
            "fdtd-beta: CPU fallback (2 call(s); per-voxel beta map failed)",
        ])];
        if e2e_stage_alias_sabotage() {
            assert!(
                required_stage_fallbacks(&beta_fallback).is_empty(),
                "with the alias ablation armed only the literal spelling maps to the fdtd family"
            );
        } else {
            assert_eq!(
                required_stage_fallbacks(&beta_fallback),
                vec!["fdtd"],
                "an fdtd-beta fallback must satisfy the fdtd family"
            );
        }

        // A fallback of a stage outside the required set is documented
        // behavior — the production case is magls-diffuse below its measured
        // GPU crossover — and must not fail the gate.
        let documented = vec![stage_report(&[
            "magls-diffuse: CPU fallback (1 call(s); below the measured GPU crossover: anchors=73 < 96)",
        ])];
        assert!(
            required_stage_fallbacks(&documented).is_empty(),
            "a non-required fallback must not gate: {:?}",
            required_stage_fallbacks(&documented)
        );

        // Sabotage: ABRAS_SABOTAGE_E2E_REQUIRED_FALLBACK=1 injects an `fft`
        // fallback into the aggregated reports, so this assertion reds naming
        // fft. The release build's twin returns false (no env-perturbable
        // verdict).
        let injected = e2e_gate_reports(all.clone());
        assert!(
            required_stage_fallbacks(&injected).is_empty(),
            "the required-stage fallback rule must stay green on the all-GPU fixture, got {:?}",
            required_stage_fallbacks(&injected)
        );
    }

    /// Every stage the e2e requires must have a production recording site: either a
    /// literal `record_gpu("<name>")` call, or a computed selector that names the stage
    /// as a literal and feeds the recorded `&'static str` into `record_gpu(stage, ..)`
    /// (`bem.rs` picks `bem-aca`/`bem-matvec` from the BEM operator variant that way).
    /// This is the production-reachability assertion that replaced the old synthetic
    /// report fixture: a requirement added without a producer turns this test red before
    /// the e2e can pass on a line no render emits. In particular `bem-head-mesh` is red
    /// until the head-mesh success path records its GPU execution.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_E2E_STAGE_SCAN=1` ignores the computed-selector form, so
    /// `bem-matvec` must turn the test red — the selector acceptance is load-bearing.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_e2e_required_stages_are_recorded_by_production_paths() {
        /// A stage recorded through a computed selector: accept it only in a file that
        /// contains the dynamic `record_gpu(stage,` call and binds the stage literal as
        /// a selector value (`("<stage>", ..)` tuple or `{"<stage>"}` branch), never from
        /// a bare mention in a comment or message string.
        fn computed_selector_names_stage(files: &[(&str, String)], stage: &str) -> bool {
            let tuple = format!("(\"{stage}\",");
            let branch = format!("{{\"{stage}\"}}");
            files.iter().any(|(_, text)| {
                text.contains("record_gpu(stage,")
                    && (text.contains(&tuple) || text.contains(&branch))
            })
        }

        let core = concat!(env!("CARGO_MANIFEST_DIR"), "/../abras-core/src");
        let files = [
            "lib.rs",
            "plus.rs",
            "room.rs",
            "bem.rs",
            "blackwell.rs",
            "ntt.rs",
        ];
        let per_file: Vec<(&str, String)> = files
            .iter()
            .map(|f| {
                let path = format!("{core}/{f}");
                let text =
                    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
                (*f, text.chars().filter(|c| !c.is_whitespace()).collect())
            })
            .collect();
        let sources: String = per_file.iter().map(|(_, s)| s.as_str()).collect();
        let sab = sabotage_flag("ABRAS_SABOTAGE_E2E_STAGE_SCAN");
        for (label, accepted) in CUDA_E2E_REQUIRED_STAGES {
            let recorded = accepted.iter().any(|stage| {
                let literal = format!("record_gpu(\"{stage}\"");
                sources.contains(&literal)
                    || (!sab && computed_selector_names_stage(&per_file, stage))
            });
            assert!(
                recorded,
                "required stage `{label}` (accepted spellings {accepted:?}) has no production \
                 recording site in lib.rs, plus.rs, room.rs, bem.rs, blackwell.rs, or ntt.rs: no \
                 literal `record_gpu(\"<spelling>\", ..)` and no computed `record_gpu(stage, ..)` \
                 selector naming an accepted spelling; no CLI invocation can observe it{}",
                if sab {
                    " (computed selectors ignored: ABRAS_SABOTAGE_E2E_STAGE_SCAN=1)"
                } else {
                    ""
                }
            );
        }
    }

    /// A missing end-to-end prerequisite is a visible SKIP by default and a FAIL under
    /// require, so `--require-cuda` / `ABRAS_REQUIRE_CUDA_TESTS` can never exit green on a
    /// render that never ran. Sabotage leg: make `cuda_prerequisite` always skip and the
    /// require arm goes red.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_prerequisite_is_a_fail_when_cuda_is_required() {
        let skipped = cuda_prerequisite(false, "probe", "ffmpeg not available".into());
        assert_eq!(skipped.status, Status::Skip);
        assert!(skipped.detail.contains("ffmpeg not available"));

        let failed = cuda_prerequisite(true, "probe", "ffmpeg not available".into());
        assert_eq!(failed.status, Status::Fail);
        assert!(failed.detail.contains("ffmpeg not available"));
    }

    /// The full CLI gate, including the sibling `abras` binary. Ignored by
    /// default because it spawns the CLI three times; the exact gate command is
    /// `cargo build -p abras-cli --features cuda && cargo test -p abras-verify
    /// --features cuda -- --ignored live_cuda_cli_end_to_end`.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "3 CLI renders; gate: cargo build -p abras-cli --features cuda && cargo test -p abras-verify --features cuda -- --ignored live_cuda_cli_end_to_end"]
    fn live_cuda_cli_end_to_end() {
        // Policy-routed, never a bare `return`: an explicitly run gate test must fail
        // loudly when the device or a prerequisite is missing (REQUIRE) instead of
        // passing without rendering anything.
        let Some(_rt) = live_cuda_or_skip("live_cuda_cli_end_to_end") else {
            return;
        };
        let c = cuda_cli_end_to_end(true);
        assert_eq!(c.status, Status::Pass, "{}: {}", c.name, c.detail);
    }

    /// The three mastering-stage live parity checks: green on a live GPU, and
    /// each stage turns red under its own env lever
    /// (`ABRAS_SABOTAGE_MASTERING_TP`, `..._LOUDNESS`, `..._LIMITER`).
    /// Gate: `cargo test -p abras-verify --features cuda --bin abras-verify \
    /// -- --ignored live_mastering_stage_gpu_parity`.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "live GPU; run with --ignored live_mastering_stage_gpu_parity"]
    fn live_mastering_stage_gpu_parity() {
        let Some(rt) = live_cuda_or_skip("live_mastering_stage_gpu_parity") else {
            return;
        };
        let checks = mastering_stage_gpu_parity_checks(&rt);
        assert_eq!(checks.len(), 3, "expected three mastering parity checks");
        for check in &checks {
            eprintln!(
                "[{}] {}: {}",
                check.status.label(),
                check.name,
                check.detail
            );
        }
        let failed: Vec<&Check> = checks.iter().filter(|c| c.status == Status::Fail).collect();
        assert!(
            failed.is_empty(),
            "mastering GPU parity failed: {:?}",
            failed.iter().map(|c| &c.detail).collect::<Vec<_>>()
        );
    }

    /// Live-runtime skip policy for the verifier's own CUDA tests: no device skips loudly,
    /// but `ABRAS_REQUIRE_CUDA_TESTS=1` turns the skip into a hard failure, matching the
    /// core/cuda test policy. Never a silent green under require=1.
    #[cfg(feature = "cuda")]
    fn live_cuda_or_skip(test_name: &str) -> Option<std::sync::Arc<abras_cuda::AbrasCudaRuntime>> {
        // Mirror `abras_core::cuda_test_policy` (crate-private there): the sabotage switch
        // must force the unavailable path so this policy is provable without a GPU, and the
        // skip/fail reason must name the switch instead of claiming missing hardware.
        let forced = sabotage_flag("ABRAS_SABOTAGE_CUDA_UNAVAILABLE");
        if !forced && let Some(rt) = abras_core::blackwell::shared_cuda_runtime() {
            return Some(rt);
        }
        let required = std::env::var("ABRAS_REQUIRE_CUDA_TESTS")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false);
        let reason = if forced {
            "forced unavailable by ABRAS_SABOTAGE_CUDA_UNAVAILABLE".to_string()
        } else {
            "no live CUDA runtime".to_string()
        };
        if required {
            panic!(
                "ABRAS_REQUIRE_CUDA_TESTS is set but CUDA test `{test_name}` cannot run: {reason}"
            );
        }
        eprintln!(
            "warning: skipping CUDA test `{test_name}`: {reason}; set \
             ABRAS_REQUIRE_CUDA_TESTS=1 to make this a hard failure"
        );
        None
    }

    /// The real-input/real-output helper drives the same device wrappers as
    /// the plus renderer. Run it live here so a defect in those entry points
    /// fails `cargo test`, not only the long CLI gate.
    #[cfg(feature = "cuda")]
    #[test]
    fn live_stockham_real_fft_checks_pass_on_this_host() {
        let Some(rt) = live_cuda_or_skip("live_stockham_real_fft_checks_pass_on_this_host") else {
            return;
        };
        let checks = stockham_real_fft_checks(&rt);
        assert_eq!(
            checks.len(),
            2,
            "real FFT coverage must include input and output"
        );
        for c in &checks {
            assert_eq!(c.status, Status::Pass, "{}: {}", c.name, c.detail);
        }
    }

    #[test]
    fn disassembly_lines_are_classified_by_shape_not_by_angle_brackets() {
        // GNU objdump on a function whose FMA loads its constant rip-relative.
        let fma =
            "    1194:\tvfmadd132sd 0xe6b(%rip),%xmm1,%xmm0        # 2008 <_IO_stdin_used+0x8>";
        assert_eq!(symbol_header(fma), None);
        assert_eq!(mnemonic(fma), "vfmadd132sd");
        assert_eq!(
            symbol_header("0000000000001190 <some_module_symbol>:"),
            Some("some_module_symbol")
        );
        assert_eq!(symbol_header("    11a0:\tcall   1050 <memcpy@plt>"), None);
        // llvm-objdump separates mnemonic and operands with a tab.
        assert_eq!(
            mnemonic("    1194:      \tvfmadd231sd\t%xmm2, %xmm1, %xmm0"),
            "vfmadd231sd"
        );
    }

    fn module_index(name: &str) -> usize {
        REQUIRED_MODULES
            .iter()
            .position(|(m, _)| *m == name)
            .unwrap()
    }

    #[test]
    fn module_patterns_are_length_prefixed_paths() {
        assert_eq!(module_pattern("stn"), "10abras_core3stn");
        assert_eq!(module_pattern("scattering"), "10abras_core10scattering");
        // Real v0 mangling, as the optimized build's rustc emits it.
        let v0 = "_RNvCs123_10abras_core3stn13StnDecomposer";
        assert!(v0.contains(&module_pattern("stn")), "{v0}");
        // Legacy `_ZN` mangling names the same components and must still match.
        let legacy = "_ZN10abras_core3stn13StnDecomposerE";
        assert!(legacy.contains(&module_pattern("stn")), "{legacy}");
        // The old `9abras_core` spelling (the old 9-character crate name's length) must
        // NOT match:
        // if the prefix length regresses, the guard has to go red rather than pass on
        // stale symbols that no longer exist.
        let stale = "_RNvCs123_9abras_core3stn4main";
        assert!(!stale.contains(&module_pattern("stn")), "{stale}");
    }

    #[test]
    fn module_parser_counts_blocks_instructions_and_fma() {
        // Synthetic objdump output: one stn block with a real FMA, one room block
        // without, one legacy-mangled ntt block, and one module outside the allowlist
        // that must be ignored.
        let txt = "\
0000000000001000 <_RNvCs123_10abras_core3stn4main>:
    1000:\tvmovsd %xmm0,%xmm1
    1004:\tvfmadd132sd %xmm2,%xmm1,%xmm0
    1008:\tret
0000000000002000 <_RNvCs123_10abras_core4room4main>:
    2000:\tret
0000000000003000 <_RNvCs123_10abras_core4bem4main>:
    3000:\tret
0000000000004000 <_ZN10abras_core3ntt12NttForwardE>:
    4000:\tret
";
        let stats = parse_module_stats(txt);
        let stn = stats[module_index("stn")];
        assert_eq!((stn.blocks, stn.instrs, stn.fma), (1, 3, 1));
        let room = stats[module_index("room")];
        assert_eq!((room.blocks, room.instrs, room.fma), (1, 1, 0));
        // Legacy `_ZN` mangling is still counted: rustc can emit either form across
        // toolchains, and a guard that only knew v0 would silently skip those blocks.
        let ntt = stats[module_index("ntt")];
        assert_eq!((ntt.blocks, ntt.instrs, ntt.fma), (1, 1, 0));
        // A module outside the allowlist must not be counted: exactly the three
        // allowlisted blocks above, whatever else the disassembly contains. If the
        // parser ever counted a symbol header or a label as an instruction, the 3
        // and 1 above would differ, so this test discriminates.
        assert_eq!(stats.len(), REQUIRED_MODULES.len());
        assert_eq!(stats.iter().map(|s| s.blocks).sum::<usize>(), 3);
    }

    /// Dekker's two-product: `p` is the rounded product and `e` is the exact
    /// residual, so `a*b == p + e` with no rounding. Needs no FMA, which is the
    /// point — it lets us show what a fused instruction would have kept.
    fn two_product(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        let split = 134_217_729.0f64; // 2^27 + 1
        let ca = split * a;
        let ah = ca - (ca - a);
        let al = a - ah;
        let cb = split * b;
        let bh = cb - (cb - b);
        let bl = b - bh;
        let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
        (p, e)
    }

    #[test]
    fn contraction_guard_is_not_vacuous() {
        let a = 1.0f64 + f64::EPSILON;
        let c = -(1.0f64 + 2.0 * f64::EPSILON);
        let (p, e) = two_product(a, a);
        // The guard's expression must have a genuinely non-zero discarded residual:
        // if this were zero, both fused and unfused would answer 0 and the guard
        // would be measuring nothing.
        assert!(e > 0.0, "residual of (1+2^-52)^2 is {e}, expected 2^-104");
        // Unfused: the product is rounded to p first, and p + c cancels exactly.
        assert_eq!(p + c, 0.0, "the unfused evaluation must be exactly zero");
        // The rounded product must be exactly 1+2^-51: that is what makes `p + c`
        // cancel to zero, and therefore what makes a non-zero answer proof of fusion.
        assert_eq!(
            p,
            1.0 + 2.0 * f64::EPSILON,
            "rounded product should be exactly 1+2^-51"
        );
        let checks = contraction();
        assert_eq!(checks.len(), 1);
        assert_eq!(
            checks[0].status,
            Status::Pass,
            "guard reported {:?}",
            checks[0].detail
        );
    }

    // -----------------------------------------------------------------------
    // localization check discrimination (one sabotage leg per check)
    // -----------------------------------------------------------------------

    /// Reversing the synthesised lateral grid must turn the feature check red:
    /// the measured ITD then increases where the check requires it to decrease.
    #[test]
    fn localization_feature_check_fails_on_a_reversed_lateral_grid() {
        let input = localization_input(true).expect("synthetic snowman set");
        let check = localization_feature_check(&input);
        assert_eq!(check.status, Status::Fail, "{}", check.detail);
    }

    /// A row-shuffled template set must not recover identity.
    #[test]
    fn localization_map_check_fails_on_shuffled_templates() {
        let input = localization_input(false).expect("synthetic snowman set");
        let check = localization_map_check(&input, true);
        assert_eq!(check.status, Status::Fail, "{}", check.detail);
    }

    /// Replacing the shuffled control pairing with the identity pairing collapses
    /// the discrimination margin, so the simulation check must fail.
    #[test]
    fn localization_simulation_check_fails_when_the_control_uses_the_true_pairing() {
        let input = localization_input(false).expect("synthetic snowman set");
        let check = localization_simulation_check(&input, true);
        assert_eq!(check.status, Status::Fail, "{}", check.detail);
    }

    /// Trials generated from the reference defaults must not show the NH16 fit
    /// improvement the gate requires.
    #[test]
    fn localization_fit_check_fails_when_trials_come_from_the_reference_defaults() {
        let input = localization_input(false).expect("synthetic snowman set");
        let check = localization_fit_check(&input, true);
        assert_eq!(check.status, Status::Fail, "{}", check.detail);
    }

    /// Swapping target and template moves the +2 dB shifted ILD away from the
    /// |1| dB denominator the exact JND identity was built on, so the li2020
    /// endpoints must fail.
    #[test]
    fn localization_li2020_check_fails_when_target_and_template_are_swapped() {
        let check = localization_li2020_check(true);
        assert_eq!(check.status, Status::Fail, "{}", check.detail);
    }

    /// The coloration gate must be green on the neutral correction: the
    /// residual is 0 dB and the +10 dB Q=10 ring is rejected by the peak limit.
    #[test]
    fn coloration_gate_is_green_on_a_neutral_correction() {
        let check = coloration_gate(false);
        assert_eq!(check.status, Status::Pass, "{}", check.detail);
    }

    /// Sabotage leg: feeding the colored correction to the neutral leg must
    /// turn the gate red, proving the peak-error limit is load-bearing.
    #[test]
    fn coloration_gate_is_red_when_the_colored_correction_is_gated_as_neutral() {
        let check = coloration_gate(true);
        assert_eq!(check.status, Status::Fail, "{}", check.detail);
    }

    /// F1: an undefined quadrant metric (`None`) must never pass the gate.
    #[test]
    fn quadrant_gate_requires_a_defined_metric() {
        assert!(!quadrant_gate(None, None));
        assert!(!quadrant_gate(None, Some(10.0)));
        assert!(!quadrant_gate(Some(10.0), None));
        // Defined and equal passes: the gate is `<=`, not `<`.
        assert!(quadrant_gate(Some(50.0), Some(50.0)));
        assert!(!quadrant_gate(Some(60.0), Some(40.0)));
        // `None` is what the core metric returns for an empty pairing.
        assert_eq!(
            abras_core::localization::quadrant_error_percent(&[], &[]),
            None
        );
    }

    /// F2 sabotage leg: `ABRAS_SABOTAGE_IIR_ZERO=1|true` zeroes the sequential
    /// reference, so this test goes red unless the reference is non-silent.
    #[test]
    fn iir_parity_requires_a_non_silent_reference() {
        let bq = iir_test_biquad();
        let signal = iir_test_signal();
        let y_seq = iir_sequential_reference(&bq, &signal);
        let peak = y_seq
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            iir_parity_gate(0.0, 0.0, peak),
            "sequential reference peak {peak:.3e} must exceed 1e-3"
        );
    }

    /// F3: a SASS audit is evidence only with reports that carry instructions.
    #[test]
    fn sass_reports_gate_rejects_vacuous_audits() {
        assert!(!sass_reports_gate(&[]));
        assert!(!sass_reports_gate(&[0]));
        assert!(!sass_reports_gate(&[12, 0]));
        assert!(sass_reports_gate(&[12]));
        assert!(sass_reports_gate(&[12, 7]));
    }

    /// F5: a module present in the verifier binary but absent from the shipped
    /// `abras` CLI must fail. `ABRAS_SABOTAGE_MODULE_PER_BINARY=1|true` disables
    /// the per-binary clause, turning this test red.
    #[test]
    fn module_presence_is_gated_per_binary() {
        let index = module_index("stn");
        let mut verify = vec![ModuleStat::default(); REQUIRED_MODULES.len()];
        verify[index].blocks = 1;
        let cli = vec![ModuleStat::default(); REQUIRED_MODULES.len()];
        let scans = vec![("verify", verify), ("abras cli", cli)];
        assert!(
            module_missing_from_cli(module_per_binary_gate(), &scans, index),
            "stn absent from the CLI row must be flagged"
        );
        // The same fixture with the module present in the CLI is not flagged.
        let mut verify_ok = vec![ModuleStat::default(); REQUIRED_MODULES.len()];
        verify_ok[index].blocks = 1;
        let mut cli_ok = vec![ModuleStat::default(); REQUIRED_MODULES.len()];
        cli_ok[index].blocks = 1;
        let scans_ok = vec![("verify", verify_ok), ("abras cli", cli_ok)];
        assert!(!module_missing_from_cli(
            module_per_binary_gate(),
            &scans_ok,
            index
        ));
    }

    /// F6/F7: tokens that survive only in `//` comments must not satisfy a
    /// kernel-source substring gate.
    #[test]
    fn source_substring_gates_ignore_comments() {
        let source = "// GOLDILOCKS_P goldilocks_ntt_stage __dmul_rn __dadd_rn\n\
                      __global__ void kernel() {}\n";
        let stripped = strip_line_comments(source);
        assert!(!stripped.contains("GOLDILOCKS_P"));
        assert!(!stripped.contains("goldilocks_ntt_stage"));
        assert!(!stripped.contains("__dmul_rn"));
        assert!(!stripped.contains("__dadd_rn"));
        assert!(stripped.contains("__global__ void kernel"));
    }

    /// F8: the shared externalization gate is strict at the margin, pinned on
    /// both sides of 0.30 (template 0.949/dry 0.65 = 0.299; 0.951/0.65 = 0.301).
    #[test]
    fn externalization_margin_boundary_is_pinned() {
        let dry = 0.65;
        assert!(!externalization_gate_passes(0.949, dry));
        assert!(externalization_gate_passes(0.951, dry));
        // The absolute template floor still applies on its own.
        assert!(!externalization_gate_passes(0.899, 0.10));
    }

    /// Row 6: the gate must consume the shared `EXT_TEMPLATE_LIMITED_DRY_GATE`
    /// constant (0.68), not the stale 0.60 literal. The AMT-measured dry in-head
    /// score is 0.652, which sits between the two thresholds.
    ///
    /// Sabotage leg: `ABRAS_SABOTAGE_DRY_GATE_LITERAL=1` restores the 0.60
    /// literal, so `externalization_dry_gate()` no longer equals the shared
    /// constant and the 0.652 pair is rejected — this test reds. Under the
    /// shipped constant it greens.
    #[test]
    fn dry_gate_consumes_the_shared_constant() {
        assert_eq!(
            externalization_dry_gate(),
            abras_core::externalization::EXT_TEMPLATE_LIMITED_DRY_GATE
        );
        // Measured: template 1.000, dry in-head 0.652.
        assert!(externalization_gate_passes(1.000, 0.652));
        // A dry score above the shared gate is still rejected.
        assert!(!externalization_gate_passes(1.000, 0.700));
    }

    /// F9: a sabotage control that caught nothing is not a pass.
    #[test]
    fn sabotage_control_requires_at_least_one_hit() {
        assert!(!sabotage_hits_gate(0));
        assert!(sabotage_hits_gate(1));
    }

    /// F10: a synthetic DNG parse error becomes one Fail check, not a panic.
    #[test]
    fn dng_parse_failure_becomes_a_fail_check() {
        let check = dng_parse_or_fail(b"this is not a DNG 1.7 file")
            .expect_err("garbage bytes must not parse");
        assert_eq!(check.status, Status::Fail);
        assert_eq!(check.group, "scan");
        assert!(check.detail.contains("parse_dng_bytes failed"));
    }

    /// The docs claim scanner must see a rooted path citation, ignore prose and
    /// placeholders, and tolerate a `:line` suffix. Sabotage leg for the gate:
    /// drop the `crates/` prefix in `docs_path_citations` and this test reds.
    #[test]
    fn docs_path_scanner_extracts_rooted_citations_only() {
        let line = "- see `crates/abras-core/src/bem.rs:12` and `docs/ABRAS_SCAN_FMM_BEM_NTT.md`, \
                    not `bem.rs` or `crates/<name>/src` or `crates/*/src`";
        let tokens = docs_path_citations(line);
        assert_eq!(
            tokens,
            vec![
                "crates/abras-core/src/bem.rs".to_string(),
                "docs/ABRAS_SCAN_FMM_BEM_NTT.md".to_string(),
            ],
            "only rooted, concrete citations are scanned"
        );
    }

    /// The acceptance parser requires both a heading and a non-empty body, and
    /// a spec without a block is an error, never a skip. Sabotage leg: accept an
    /// empty body and the third assertion reds.
    #[test]
    fn docs_acceptance_parser_requires_heading_and_body() {
        let spec = "## Implementation spec — Easy Mode Master";
        let missing = ["intro", spec, "body", "## Next"];
        assert!(docs_acceptance_block(&missing, spec).is_err());

        let empty = [spec, "body", "### Acceptance (testable)", "", "## Next"];
        assert!(
            docs_acceptance_block(&empty, spec).is_err(),
            "an empty acceptance block is not testable"
        );

        let present = [
            spec,
            "body",
            "### Acceptance (testable)",
            "- `abras-verify --group docs --require-all` passes",
            "## Next",
        ];
        assert_eq!(docs_acceptance_block(&present, spec), Ok(2));

        let absent_spec = docs_acceptance_block(&present, "## Implementation spec — Windows")
            .expect_err("a missing spec heading must fail loudly");
        assert!(absent_spec.contains("not found"), "{absent_spec}");
    }

    /// A missing docs fixture is a loud failure, never a skip: with no `docs/`
    /// directory the group still emits its `live doc set` check as FAIL.
    #[test]
    fn docs_group_fails_loudly_when_the_fixture_is_missing() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "abras-verify-docs-missing-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create an empty fixture root");
        let all = docs_from_root(&root);
        let _ = std::fs::remove_dir_all(&root);
        assert!(!all.is_empty(), "a missing fixture must still emit a check");
        assert!(
            all.iter().all(|c| c.status != Status::Skip),
            "a missing docs fixture must fail, not skip: {all:?}"
        );
        assert!(
            all.iter()
                .any(|c| c.status == Status::Fail && c.name == "live doc set"),
            "the missing docs directory must be a named failure: {all:?}"
        );
    }

    /// The docs group never skips: on the real tree every live doc is readable
    /// and every required spec carries an acceptance block.
    #[test]
    fn docs_group_is_green_on_the_live_tree() {
        let all = docs();
        let failed: Vec<&Check> = all.iter().filter(|c| c.status == Status::Fail).collect();
        for c in &failed {
            eprintln!("FAIL docs/{}: {}", c.name, c.detail);
        }
        assert!(
            failed.is_empty(),
            "{} of {} docs checks failed",
            failed.len(),
            all.len()
        );
        assert!(
            all.iter().all(|c| c.status != Status::Skip),
            "the docs group must never skip"
        );
        assert!(
            all.iter()
                .any(|c| c.name.starts_with("claim scan: README.md")),
            "README must be part of the scanned live-doc set"
        );
        assert!(
            all.iter()
                .any(|c| c.name == "acceptance block: Windows spec"),
            "the required operator specs must be checked by name"
        );
    }
}
