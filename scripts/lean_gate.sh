#!/usr/bin/env bash
# lean_gate.sh — Rust -> Lean 4 verification gate for the abras exact-NTT core.
#
# What this gate establishes, in order:
#
#   1. Forbidden-token scan.  No `sorry`, `admit`, `native_decide`,
#      `bv_decide`, `Lean.ofReduceBool` or `Lean.trustCompiler` occurs in the
#      handwritten Lean development (`lean/`) or in the extracted-proof
#      project (`crates/abras-verified-core/proofs/lean/`).  Comments are
#      stripped first, because module headers legitimately *name* the
#      forbidden tokens in prose.
#
#   1.5 Linked surface + dependency edge.  The verified crate is now the code
#      `abras-core` compiles, so the gate checks the link, not duplicated
#      bodies: every `pub const` / `pub fn` in
#      `crates/abras-verified-core/src/lib.rs` must be imported into
#      `crates/abras-core/src` as a `use abras_verified_core::...`, with no
#      local `fn`/`const` definition.  Two documented exceptions:
#      `mod_inv`, allowlisted only as the exact debug-guard wrapper whose
#      release path calls the verified function, and the S2-deferred
#      `late_bus_seed` / `synth_len` / `N_SYNTH`, whose production homes
#      (`room.rs`, `plus.rs`) are still body-paritied against the verified copy
#      (the DEFERRED set must partition the verified surface exactly, so it
#      cannot go stale).  The dependency edge itself must exist in
#      `crates/abras-core/Cargo.toml` and resolve in `cargo tree -p abras-core
#      -i abras-verified-core`.  The verified source must stay free of
#      `debug_assert!`: Aeneas models none, and the only debug guard lives in
#      the production wrapper.
#
#   2. Rust -> Lean translation.  `cargo hax into lean` is re-run, from
#      scratch, on a copy of `crates/abras-verified-core` (pins from
#      `hax.toml`: Charon nightly-2026.10.31, Aeneas build-2b9e3ea,
#      Lean v4.35.0).  The gate fails if the translation errors, if any
#      covered function (`mod_add`, `mod_sub`, `reduce128`, `mod_mul`,
#      `mod_pow`, `mod_inv`, `i64_to_field`, `field_to_i128`, plus the wave-13
#      `late_bus_seed`, `synth_len`, `butterfly`) disappears, or
#      if the regenerated
#      extraction differs from the committed one.  The copy lives under
#      `target/lean-gate/`, so the working tree is never touched.
#
#   3. `lake build` of the proof project.  On a fresh clone the gate runs
#      `lake update` and `lake exe cache get` first (network required, bounded).
#
#   4. Axiom audit against the 375-theorem Tier registry below (286 Tier A,
#      89 Tier B).  Every public theorem in
#      `AbrasVerifiedCore/Verification/` must be registered, every registered
#      name must exist, and `#print axioms` must stay within:
#        Tier A: `propext`, `Quot.sound` only.
#        Tier B: the above plus `Classical.choice`, only with a written
#                justification in the registry.
#      `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler` are always fatal.
#      This is the allowlist the user asked for: `Classical.choice` is never
#      silently tolerated, and every exception is visible in one place.
#
#   5. The pre-existing hand-written development gate
#      `lean/check_axioms.sh` (266 theorems, Mathlib-free, Lean v4.27.0).
#      It runs unconditionally; elan resolves the pinned `lean/lean-toolchain`
#      (v4.27.0) automatically, so no second toolchain has to be selected by
#      hand.  `HAND=<dir>` runs the gate against a copy (used by the sabotage
#      check, which needs a perturbed tree).  CI runs it as its own job too.
#
# Usage:
#   scripts/lean_gate.sh              normal gate, exit 0 only if all pass
#   scripts/lean_gate.sh --sabotage   self-test: prove the gate rejects both a
#                                     false lemma and a `sorry`
#
# Workspace-gate integration: add `scripts/lean_gate.sh` as a step/job in
# `.github/workflows/ci.yml` next to the existing `lean` job.  It is
# standalone (no arguments, no environment), so a job needs only elan, a Rust
# toolchain with cargo, `cargo install cargo-hax --version 0.5.0`, and network
# for the pinned Charon/Aeneas/Mathlib artifacts on first run.  See
# `crates/abras-verified-core/README.md` for the exact job snippet.
#
# Every external command is bounded with coreutils `timeout`.

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD

CRATE="$ROOT/crates/abras-verified-core"
PROOF="$CRATE/proofs/lean"
HAND=${HAND:-$ROOT/lean}

LAKE=${LAKE:-$HOME/.elan/bin/lake}
if [ ! -x "$LAKE" ]; then
  LAKE=$(command -v lake || true)
fi
CARGO=${CARGO:-$(command -v cargo || true)}

WORK="$ROOT/target/lean-gate"
REG="$WORK/registry.tsv"
PROBE="$PROOF/_AxiomAudit.lean"
OUT="$WORK/axioms.out"
LOG="$WORK/gate.log"

TRAP_FILES=(
  "$PROOF/_AxiomAudit.lean"
  "$PROOF/LeanGateSabotageControl.lean"
  "$PROOF/LeanGateSabotageFalse.lean"
  "$PROOF/LeanGateSabotageSorry.lean"
  "$PROOF/LeanGateSabotageLr4Control.lean"
  "$PROOF/LeanGateSabotageLr4Perturbed.lean"
)
cleanup() { rm -f "${TRAP_FILES[@]}"; }
trap cleanup EXIT

fail=0
note_fail() { echo "result: FAIL ($1)"; fail=1; }

# ---------------------------------------------------------------------------
# Toolchain identity.  Printed so the gate log records what produced a pass.
# The `lake-manifest.json` lock is checked against these same pins: Lake builds
# from the locked revision, so a stale lock would silently build a different
# Aeneas/hax-lean revision than the extraction pins without this check.
# ---------------------------------------------------------------------------
echo "== toolchain =="
echo "repo:            $ROOT"
if [ -z "$LAKE" ] || [ ! -x "$LAKE" ]; then
  echo "result: FAIL (no lake; install elan: https://leanprover-community.github.io/install/)" >&2
  exit 1
fi
if [ ! -f "$PROOF/lean-toolchain" ]; then
  echo "result: FAIL (missing $PROOF/lean-toolchain)" >&2
  exit 1
fi
echo "lean-toolchain:  $(cat "$PROOF/lean-toolchain")"
if ! ( cd "$PROOF" && timeout 60 "$LAKE" --version ) 2>&1 | sed 's/^/lake:            /'; then
  echo "result: FAIL (lake --version failed)" >&2
  exit 1
fi
if [ -z "$CARGO" ] || [ ! -x "$CARGO" ]; then
  echo "result: FAIL (no cargo; install rustup)" >&2
  exit 1
fi
if ! timeout 60 "$CARGO" hax --version 2>&1 | sed 's/^/cargo-hax:       /'; then
  echo "result: FAIL (cargo hax not installed: cargo install cargo-hax --version 0.5.0)" >&2
  exit 1
fi
if [ -f "$CRATE/hax.toml" ]; then
  sed 's/^/hax.toml:        /' "$CRATE/hax.toml"
fi

# check_manifest_lock: the proof project builds from the revision locked in
# `lake-manifest.json`, so that lock must agree with the lakefile.toml revs,
# the Lean toolchain, and hax.toml.  Override the manifest path with
# ABRAS_LEAN_GATE_MANIFEST (used by the sabotage leg to test a drifted copy).
check_manifest_lock() {
  python3 - "$PROOF" "$CRATE" "${ABRAS_LEAN_GATE_MANIFEST:-$PROOF/lake-manifest.json}" <<'PY'
import json
import sys
import tomllib
from pathlib import Path

proof, crate, manifest_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
try:
    lake = tomllib.loads((proof / "lakefile.toml").read_text(encoding="utf-8"))
    hax = tomllib.loads((crate / "hax.toml").read_text(encoding="utf-8"))
    toolchain = (proof / "lean-toolchain").read_text(encoding="utf-8").strip()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
except (OSError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
    print(f"MANIFEST LOCK DRIFT: cannot read the pinned metadata ({exc})")
    sys.exit(1)

requires = {r.get("name"): r for r in lake.get("require", [])}
packages = {p.get("name"): p for p in manifest.get("packages", [])}
tag = toolchain.split(":", 1)[1] if ":" in toolchain else toolchain

pins = {
    "aeneas": requires.get("aeneas", {}).get("rev"),
    "hax": requires.get("hax", {}).get("rev"),
    "mathlib": tag,
}
bad = False
for name in ("aeneas", "hax"):
    want = pins[name]
    got = packages.get(name, {}).get("inputRev")
    if want is None:
        print(f"MANIFEST LOCK DRIFT: lakefile.toml has no `{name}` rev pin")
        bad = True
    elif got != want:
        print(f"MANIFEST LOCK DRIFT: {name} inputRev {got!r} != lakefile pin {want!r}")
        bad = True
    else:
        locked = packages[name].get("rev", "?")
        print(f"manifest lock: {name} inputRev {got} == lakefile pin (rev {locked})")

got = packages.get("mathlib", {}).get("inputRev")
if got != pins["mathlib"]:
    print(f"MANIFEST LOCK DRIFT: mathlib inputRev {got!r} != Lean toolchain tag {pins['mathlib']!r}")
    bad = True
else:
    locked = packages["mathlib"].get("rev", "?")
    print(f"manifest lock: mathlib inputRev {got} == Lean toolchain tag (rev {locked})")

# hax.toml carries the extraction-side pins; it must agree with the same sources.
hax_tools = hax.get("tools", {})
hax_versions = hax.get("versions", {})
for label, got, want in (
    ("hax.toml aeneas", hax_tools.get("aeneas"), pins["aeneas"]),
    ("hax.toml hax-lean-lib", hax_versions.get("hax-lean-lib"), pins["hax"]),
    ("hax.toml lean", hax_versions.get("lean"), toolchain),
):
    if want is not None and got != want:
        print(f"MANIFEST LOCK DRIFT: {label} {got!r} != {want!r}")
        bad = True

sys.exit(1 if bad else 0)
PY
}

echo
echo "== manifest lock =="
if check_manifest_lock; then
  :
else
  echo "result: FAIL (lake-manifest.json disagrees with the pinned toolchain)"
  exit 1
fi
mkdir -p "$WORK"

# ---------------------------------------------------------------------------
# 1. Forbidden tokens.
# ---------------------------------------------------------------------------
scan_forbidden() {
  python3 - "$ROOT" <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
proof = root / "crates" / "abras-verified-core" / "proofs" / "lean"

TOKENS = [
    ("sorry",              r"\bsorry\b"),
    ("admit",              r"\badmit\b"),
    ("native_decide",      r"\bnative_decide\b"),
    ("bv_decide",          r"\bbv_decide\b"),
    ("Lean.ofReduceBool",  r"\bLean\.ofReduceBool\b"),
    ("Lean.trustCompiler", r"\bLean\.trustCompiler\b"),
]


def strip_comments(src: str) -> str:
    """Remove nested /- ... -/ blocks and -- line comments, keeping newlines."""
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if src.startswith("/-", i):
            depth += 1
            i += 2
            while i < n and depth:
                if src.startswith("/-", i):
                    depth += 1
                    i += 2
                elif src.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        out.append(src[i])
        i += 1
    return "".join(out)


paths = []
paths += sorted((root / "lean" / "Abras").glob("*.lean"))
paths += [root / "lean" / "Abras.lean"]
paths += sorted((proof / "AbrasVerifiedCore").rglob("*.lean"))
paths += sorted(proof.glob("*.lean"))
paths = sorted({p for p in paths if p.is_file()})

bad = False
for path in paths:
    code = strip_comments(path.read_text(encoding="utf-8"))
    for lineno, line in enumerate(code.splitlines(), 1):
        for name, pattern in TOKENS:
            if re.search(pattern, line):
                print(f"FORBIDDEN {name}: {path.relative_to(root)}:{lineno}: {line.strip()}")
                bad = True
if bad:
    print("result: FAIL (forbidden token in code)")
    sys.exit(1)
print(f"result: OK ({len(paths)} file(s), no forbidden token outside comments)")
PY
}

echo
echo "== 1/5  forbidden source tokens (comments stripped) =="
if ! scan_forbidden; then
  fail=1
fi

# ---------------------------------------------------------------------------
# 1.5a Linked surface: `abras-core` compiles the verified crate, so the field
#      core has no production copy to compare.  This checks the link instead:
#      every public item of the verified crate is imported into production,
#      the single local body (`mod_inv`) has exactly the debug-guard shape, and
#      the S2-deferred items are an explicit, non-stale set.
# ---------------------------------------------------------------------------
# check_linked_surface <verified lib.rs> <production src dir>
#
# Set ABRAS_LEAN_GATE_NTT_OVERRIDE to a file to scan it in place of
# crates/abras-core/src/ntt.rs (used by the sabotage leg; it never compiles).
check_linked_surface() {
  python3 - "$@" <<'PY'
import os
import pathlib
import re
import sys

verified_path = pathlib.Path(sys.argv[1])
src = pathlib.Path(sys.argv[2])

# Items whose production homes (room.rs / plus.rs) still hold a copy because
# stage S2 is held.  This is not a generic allowlist: the deferred set, the
# imported set and the allowlisted wrapper must partition the verified public
# surface exactly, so an entry here fails as stale the moment its production
# copy is moved or the verified item disappears.
DEFERRED = {"N_SYNTH", "late_bus_seed", "synth_len"}

# The one permitted local body: the debug-mode zero guard.  Its exact shape is
# checked below so it cannot silently grow a second implementation.
ALLOWED_LOCAL = {"mod_inv"}


def strip_comments(s: str) -> str:
    out = []
    i, n, depth = 0, len(s), 0
    while i < n:
        if s.startswith("/*", i):
            depth += 1
            i += 2
            while i < n and depth:
                if s.startswith("/*", i):
                    depth += 1
                    i += 2
                elif s.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    if s[i] == "\n":
                        out.append("\n")
                    i += 1
        elif s.startswith("//", i):
            while i < n and s[i] != "\n":
                i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def fn_body(src: str, name: str):
    m = re.search(r"\bfn\s+" + re.escape(name) + r"\b", src)
    if not m:
        return None
    start = src.find("{", m.end())
    if start < 0:
        return None
    depth = 0
    i = start
    while i < len(src):
        c = src[i]
        if c == '"':
            i += 1
            while i < len(src) and src[i] != '"':
                if src[i] == "\\":
                    i += 1
                i += 1
        elif c == "'":
            if i + 2 < len(src) and src[i + 2] == "'":
                i += 2
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1
    return None


ver = strip_comments(verified_path.read_text(encoding="utf-8"))

# The verified crate is the executed code now; a debug assertion would run in
# debug builds and is not modeled by Aeneas.  The one guard lives in the
# production wrapper.
if re.search(r"\bdebug_assert(?:_eq|_ne)?!", ver):
    print("LINKED SURFACE: the verified crate contains a debug_assert!; "
          "the extracted core must stay assert-free")
    sys.exit(1)

consts = set(re.findall(r"^\s*pub\s+const\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", ver, re.M))
fns = set(re.findall(r"^\s*pub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\b", ver, re.M))
items = consts | fns
if not items:
    print("LINKED SURFACE: no public items found in the verified crate; "
          "refusing a vacuous pass")
    sys.exit(2)

override = os.environ.get("ABRAS_LEAN_GATE_NTT_OVERRIDE")
prod = {}
for path in sorted(src.rglob("*.rs")):
    key = str(path.relative_to(src))
    real = pathlib.Path(override) if override and key == "ntt.rs" else path
    try:
        prod[key] = strip_comments(real.read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"LINKED SURFACE: cannot read {real}: {exc}")
        sys.exit(2)

imported = {}
for key, text in prod.items():
    for m in re.finditer(r"use\s+abras_verified_core::\{([^}]*)\}", text, re.S):
        for entry in m.group(1).split(","):
            entry = entry.strip()
            if not entry:
                continue
            name = entry.split(" as ")[0].strip()
            if name:
                imported.setdefault(name, set()).add(key)
    for m in re.finditer(r"use\s+abras_verified_core::([A-Za-z_][A-Za-z0-9_]*)\s*;", text):
        imported.setdefault(m.group(1), set()).add(key)

local = {}
for key, text in prod.items():
    for name in items:
        if re.search(r"\bfn\s+" + re.escape(name) + r"\b", text):
            local.setdefault(name, set()).add(key)

bad = False
covered = set(imported) | ALLOWED_LOCAL
for name in sorted(items - covered - DEFERRED):
    print(f"LINKED SURFACE MISSING: {name} is public in the verified crate but "
          f"is neither imported nor in the documented S2 DEFERRED set")
    bad = True
for name in sorted((covered | DEFERRED) - items):
    print(f"LINKED SURFACE STALE: {name} is imported or deferred but is not a "
          f"public item of the verified crate")
    bad = True
for name in sorted(DEFERRED & set(imported)):
    print(f"LINKED SURFACE STALE DEFERRAL: {name} is already imported but is "
          f"still listed as S2-deferred")
    bad = True
for name in sorted(DEFERRED & ALLOWED_LOCAL):
    print(f"LINKED SURFACE CONFLICT: {name} is both deferred and allowlisted")
    bad = True

for name in sorted(items - DEFERRED - ALLOWED_LOCAL):
    files = local.get(name)
    if files:
        print(f"LINKED SURFACE LOCAL COPY: {name} is defined in "
              f"{', '.join(sorted(files))}; import it from abras_verified_core instead")
        bad = True

if "butterfly" in items and not any(
    re.search(r"pub\s*\(\s*crate\s*\)\s*use\s+abras_verified_core::butterfly\s*;", text)
    for text in prod.values()
):
    print("LINKED SURFACE: butterfly must be imported as "
          "`pub(crate) use abras_verified_core::butterfly;`")
    bad = True

if "mod_inv" in items:
    homes = local.get("mod_inv", set())
    if len(homes) != 1:
        print(f"LINKED SURFACE WRAPPER: mod_inv must have exactly one local "
              f"definition, found {sorted(homes)}")
        bad = True
    else:
        key = next(iter(homes))
        text = prod[key]
        body = fn_body(text, "mod_inv")
        norm = re.sub(r"\s+", "", body) if body else ""
        sig = re.search(r"pub\s+fn\s+mod_inv\s*\(\s*a\s*:\s*u64\s*\)\s*->\s*u64", text)
        shape = re.compile(
            r'^\{debug_assert!\(!a\.is_multiple_of\(GOLDILOCKS_P\),'
            r'"[^"]*"\);abras_verified_core::mod_inv\(a\)\}$'
        )
        if not sig or not shape.match(norm):
            print(f"LINKED SURFACE WRAPPER: {key} mod_inv is not the exact "
                  f"debug-guard wrapper: {norm[:160]}")
            bad = True

if bad:
    sys.exit(1)

n_imported = len(items & set(imported))
print(f"LINKED SURFACE: OK ({len(items)} verified item(s): {n_imported} imported, "
      f"{len(items & ALLOWED_LOCAL)} allowlisted wrapper, "
      f"{len(items & DEFERRED)} deferred to S2)")
for name in sorted(items & set(imported)):
    print(f"  {name} <- {', '.join(sorted(imported[name]))}")
PY
}

# ---------------------------------------------------------------------------
# 1.5b Dependency edge: the runtime link is only real if Cargo resolves it.
# ---------------------------------------------------------------------------
# check_dependency_edge <abras-core Cargo.toml> [--require-tree]
# With --require-tree, additionally require `cargo tree -p abras-core -i
# abras-verified-core` to resolve the edge.  The sabotage leg passes a temp
# manifest without the dependency, so the manifest half must stand alone there
# (cargo tree always resolves the real workspace).
check_dependency_edge() {
  local manifest="$1"
  local require_tree="${2:-}"
  python3 - "$manifest" <<'PY'
import sys
import tomllib
from pathlib import Path

path = Path(sys.argv[1])
try:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
except (OSError, tomllib.TOMLDecodeError) as exc:
    print(f"DEPENDENCY EDGE: cannot read {path}: {exc}")
    sys.exit(1)
dep = data.get("dependencies", {}).get("abras-verified-core")
if dep is None:
    print(f"DEPENDENCY EDGE: {path} does not declare abras-verified-core "
          f"under [dependencies]")
    sys.exit(1)
if not isinstance(dep, dict) or dep.get("path") != "../abras-verified-core":
    print(f"DEPENDENCY EDGE: abras-verified-core must be a path dependency on "
          f"../abras-verified-core, found {dep!r}")
    sys.exit(1)
if dep.get("optional", False):
    print("DEPENDENCY EDGE: abras-verified-core must not be optional; it is "
          "the runtime implementation, not an alternate backend")
    sys.exit(1)
print(f"DEPENDENCY EDGE: {path}: abras-verified-core = "
      f'{{ path = "../abras-verified-core" }} (non-optional)')
PY
  rc=$?
  if [ "$rc" -ne 0 ]; then
    return 1
  fi
  if [ "$require_tree" = "--require-tree" ]; then
    if ! timeout 120 "$CARGO" tree -p abras-core -i abras-verified-core \
        > "$WORK/dependency-tree.log" 2>&1; then
      echo "DEPENDENCY EDGE: cargo tree -p abras-core -i abras-verified-core failed"
      sed 's/^/  /' "$WORK/dependency-tree.log" | head -20
      return 1
    fi
    if ! grep -q "abras-verified-core v" "$WORK/dependency-tree.log" \
        || ! grep -q "abras-core v" "$WORK/dependency-tree.log"; then
      echo "DEPENDENCY EDGE: cargo tree does not resolve abras-core -> abras-verified-core"
      sed 's/^/  /' "$WORK/dependency-tree.log" | head -20
      return 1
    fi
    echo "DEPENDENCY EDGE: cargo tree resolves the edge:"
    sed 's/^/  /' "$WORK/dependency-tree.log"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# 1.5c Source parity (S2-held only): `late_bus_seed` in `room.rs` and
#      `synth_len` + `N_SYNTH` in `plus.rs` still have production copies until
#      stage S2 moves them, so their bodies are compared against the verified
#      crate.  Comments and whitespace are stripped; any remaining difference
#      is a trust gap and fails the gate, naming the function.  The DEFERRED
#      set in check_linked_surface must shrink when S2 lands.
# ---------------------------------------------------------------------------
# check_source_parity <label> <production source> <verified source> <fn>...
#
# Compares each named function body and each shared constant between one
# production file and the verbatim copy in abras-verified-core/src/lib.rs,
# after stripping comments and whitespace.
check_source_parity() {
  python3 - "$@" <<'PY'
import os
import pathlib
import re
import sys

label, core_path, verified_path = sys.argv[1], sys.argv[2], sys.argv[3]
FUNCS = sys.argv[4:]

# Constants this pair must find declared in the production source.  Without
# this, a pair whose production file stops declaring a shared constant would
# silently skip its CONSTS check and pass vacuously (the plus.rs pair sets
# PARITY_REQUIRE_CONSTS=N_SYNTH).
REQUIRE_CONSTS = set(os.environ.get("PARITY_REQUIRE_CONSTS", "").split())

# A pair with no function list would loop zero times and pass vacuously; the
# wave-13 generalization makes that a realistic editing slip, so refuse it.
if not FUNCS:
    print(f"SOURCE PARITY: no functions requested for {label}; refusing a vacuous pass")
    sys.exit(2)

# Shared constants that must not drift between a production source and the
# extracted copy (the function-body comparison cannot see them).
CONSTS = {
    "N_SYNTH": r"const\s+N_SYNTH\s*:\s*usize\s*=\s*([0-9_]+)\s*;",
}

# Functions whose production body may carry `debug_assert!` statements that
# the extracted copy omits (see the phase 1.5 header).  The strip is applied
# to the production source only: the verified copy must stay assert-free.
STRIP_DEBUG_ASSERT = {"mod_inv"}


def strip_debug_asserts(s: str) -> str:
    """Remove `debug_assert!`/`_eq!`/`_ne!` invocations with their `;`."""
    out = []
    i, n = 0, len(s)
    toks = ("debug_assert_eq!", "debug_assert_ne!", "debug_assert!")
    while i < n:
        hit = next((t for t in toks if s.startswith(t, i)), None)
        if hit is None:
            out.append(s[i])
            i += 1
            continue
        j = i + len(hit)
        while j < n and s[j] in " \t\r\n":
            j += 1
        if j >= n or s[j] != "(":
            out.append(s[i])
            i += 1
            continue
        depth = 0
        while j < n:
            c = s[j]
            if c == '"':
                j += 1
                while j < n and s[j] != '"':
                    if s[j] == "\\":
                        j += 1
                    j += 1
                j += 1
                continue
            if c == "'" and j + 2 < n and s[j + 2] == "'":
                j += 3
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        while j < n and s[j] in " \t\r\n":
            j += 1
        if j < n and s[j] == ";":
            j += 1
        i = j
    return "".join(out)


def strip_comments(s: str) -> str:
    out = []
    i, n, depth = 0, len(s), 0
    while i < n:
        if s.startswith("/*", i):
            depth += 1
            i += 2
            while i < n and depth:
                if s.startswith("/*", i):
                    depth += 1
                    i += 2
                elif s.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    if s[i] == "\n":
                        out.append("\n")
                    i += 1
        elif s.startswith("//", i):
            while i < n and s[i] != "\n":
                i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def fn_body(src: str, name: str):
    m = re.search(r"\bfn\s+" + re.escape(name) + r"\b", src)
    if not m:
        return None
    start = src.find("{", m.end())
    if start < 0:
        return None
    depth = 0
    i = start
    while i < len(src):
        c = src[i]
        if c == '"':
            i += 1
            while i < len(src) and src[i] != '"':
                if src[i] == "\\":
                    i += 1
                i += 1
        elif c == "'":
            # char literal (lifetimes have no closing quote here)
            if i + 2 < len(src) and src[i + 2] == "'":
                i += 2
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1
    return None


core = strip_comments(pathlib.Path(core_path).read_text(encoding="utf-8"))
ver = strip_comments(pathlib.Path(verified_path).read_text(encoding="utf-8"))
bad = False
for fn in FUNCS:
    a, b = fn_body(core, fn), fn_body(ver, fn)
    if a is not None and fn in STRIP_DEBUG_ASSERT:
        a = strip_debug_asserts(a)
    if a is None or b is None:
        where = []
        if a is None:
            where.append("missing in " + core_path)
        if b is None:
            where.append("missing in " + verified_path)
        print(f"SOURCE PARITY MISSING: {fn} ({'; '.join(where)})")
        bad = True
        continue
    na = re.sub(r"\s+", "", a)
    nb = re.sub(r"\s+", "", b)
    if na != nb:
        k = 0
        while k < min(len(na), len(nb)) and na[k] == nb[k]:
            k += 1
        print(f"SOURCE PARITY MISMATCH: {fn} in {label} (first difference at char {k}; "
              f"{len(na)} vs {len(nb)} normalized chars)")
        print(f"  {label}: ...{na[max(0, k - 30):k + 30]}...")
        print(f"  verified-core: ...{nb[max(0, k - 30):k + 30]}...")
        bad = True
    else:
        print(f"SOURCE PARITY: {fn} identical in {label} ({len(na)} normalized chars)")
for cname, pat in CONSTS.items():
    ca = re.search(pat, core)
    if ca is None:
        # The production file for this pair does not declare the constant;
        # the verified copy's own declaration is covered by the pair that
        # does (plus.rs, which requires it via PARITY_REQUIRE_CONSTS so this
        # check cannot silently disappear if the declaration moves).
        if cname in REQUIRE_CONSTS:
            print(f"SOURCE PARITY MISSING CONST: {cname} (missing in {core_path})")
            bad = True
        continue
    cb = re.search(pat, ver)
    if cb is None:
        print(f"SOURCE PARITY MISSING CONST: {cname} (missing in {verified_path})")
        bad = True
    elif ca.group(1).replace("_", "") != cb.group(1).replace("_", ""):
        print(f"SOURCE PARITY CONST MISMATCH: {cname} in {label}: "
              f"{ca.group(1)} vs {cb.group(1)}")
        bad = True
    else:
        print(f"SOURCE PARITY: {cname} = {ca.group(1).replace('_', '')} in both ({label})")
sys.exit(1 if bad else 0)
PY
}

echo
echo "== 1.5/5  linked surface + dependency edge (abras-core compiles the verified crate) =="
section_ok=1
check_linked_surface "$CRATE/src/lib.rs" "$ROOT/crates/abras-core/src" \
  > "$WORK/linked-surface.log" 2>&1 || section_ok=0
check_dependency_edge "$ROOT/crates/abras-core/Cargo.toml" --require-tree \
  > "$WORK/dependency-edge.log" 2>&1 || section_ok=0
check_source_parity "room.rs" "$ROOT/crates/abras-core/src/room.rs" "$CRATE/src/lib.rs" \
  late_bus_seed > "$WORK/source-parity-room.log" 2>&1 || section_ok=0
PARITY_REQUIRE_CONSTS=N_SYNTH check_source_parity "plus.rs" \
  "$ROOT/crates/abras-core/src/plus.rs" "$CRATE/src/lib.rs" \
  synth_len > "$WORK/source-parity-plus.log" 2>&1 || section_ok=0
for log in linked-surface dependency-edge source-parity-room source-parity-plus; do
  sed 's/^/  /' "$WORK/$log.log"
done
if [ "$section_ok" -eq 1 ]; then
  echo "result: OK (every verified item imported; mod_inv wrapper allowlisted; dependency edge present; S2-held room.rs/plus.rs bodies paritied)"
else
  note_fail "the production NTT core is not linked to the verified crate"
fi

# ---------------------------------------------------------------------------
# Sabotage mode: prove the gate discriminates, then stop.
# ---------------------------------------------------------------------------
# Per-invocation bound for the sabotage leg's `lake env lean` checks.
# Loading the proof project's imports is I/O-bound on a cold page cache:
# measured failures at 300 s (2026-12-05 15:02 and 15:57), 900 s (16:38),
# and 1800 s (the step-4 axiom probe itself, 16:35-17:05 on the d354ae4
# tree).  Warm runs of the same import complete in about 5 min (14:20
# probe).  3600 s is 2x the largest failed bound; it is a floor derived
# from those failures, not a completed cold-cache measurement.
SABOTAGE_LEMMA_TIMEOUT=3600
if [ "${1:-}" = "--sabotage" ]; then
  echo
  echo "== sabotage =="
  if [ "$fail" -ne 0 ]; then
    echo "result: ABORT (tree is not clean before sabotage)"
    exit 1
  fi

  # The build must exist for `lake env lean` to import the proof module.
  if [ ! -f "$PROOF/.lake/build/lib/lean/AbrasVerifiedCore.olean" ]; then
    echo "building proof project first (no oleans present) ..."
    if ! ( cd "$PROOF" && timeout 1800 "$LAKE" build ) > "$LOG" 2>&1; then
      echo "result: FAIL (cannot build before sabotage)"
      tail -30 "$LOG"
      exit 1
    fi
  fi

  # (a) Control: a true lemma must compile.  Without this, the false-lemma
  #     check below could pass merely because imports are broken.
  cat > "$PROOF/LeanGateSabotageControl.lean" <<'EOF'
import AbrasVerifiedCore.Verification.Field
theorem lean_gate_sabotage_control : (1 : Nat) = 1 := by rfl
EOF
  if ( cd "$PROOF" && timeout "$SABOTAGE_LEMMA_TIMEOUT" "$LAKE" env lean LeanGateSabotageControl.lean ) > "$WORK/sabotage-control.log" 2>&1; then
    echo "control lemma: compiles (expected)"
  else
    echo "result: FAIL (control lemma did not compile; sabotage is inconclusive)"
    cat "$WORK/sabotage-control.log"
    exit 1
  fi

  # (b) A false lemma must be rejected by Lean.
  cat > "$PROOF/LeanGateSabotageFalse.lean" <<'EOF'
import AbrasVerifiedCore.Verification.Field
theorem lean_gate_sabotage_false : (1 : Nat) = 2 := by omega
EOF
  if ( cd "$PROOF" && timeout "$SABOTAGE_LEMMA_TIMEOUT" "$LAKE" env lean LeanGateSabotageFalse.lean ) > "$WORK/sabotage-false.log" 2>&1; then
    echo "result: FAIL (false lemma compiled; gate would be unsound)"
    cat "$WORK/sabotage-false.log"
    exit 1
  else
    echo "false lemma: rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-false.log" | head -5
  fi

  # (c) A `sorry` must be rejected by the token scan.
  cat > "$PROOF/LeanGateSabotageSorry.lean" <<'EOF'
theorem lean_gate_sabotage_sorry : True := by sorry
EOF
  if scan_forbidden > "$WORK/sabotage-sorry.log" 2>&1; then
    echo "result: FAIL (sorry was not caught by the token scan)"
    exit 1
  else
    echo "sorry: rejected by token scan (expected)"
    sed 's/^/  /' "$WORK/sabotage-sorry.log" | head -5
  fi
  rm -f "$PROOF/LeanGateSabotageSorry.lean"

  # (c') ... and the same scan passes once the file is gone.
  if ! scan_forbidden > "$WORK/sabotage-clean.log" 2>&1; then
    echo "result: FAIL (scan does not return to green after cleanup)"
    cat "$WORK/sabotage-clean.log"
    exit 1
  fi
  echo "clean tree: scan green again (expected)"

  # (d) The linked surface must reject a re-introduced local copy: a temp
  #     ntt.rs with a second `fn mod_add` must fail, naming the item.
  cp "$ROOT/crates/abras-core/src/ntt.rs" "$WORK/ntt-local-copy.rs"
  cat >> "$WORK/ntt-local-copy.rs" <<'EOF'

/// Re-introduced local copy, used only by the sabotage leg.
#[inline]
pub fn mod_add(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    let p = GOLDILOCKS_P as u128;
    if s >= p {
        (s - p) as u64
    } else {
        s as u64
    }
}
EOF
  if ABRAS_LEAN_GATE_NTT_OVERRIDE="$WORK/ntt-local-copy.rs" \
      check_linked_surface "$CRATE/src/lib.rs" "$ROOT/crates/abras-core/src" \
      > "$WORK/sabotage-local-copy.log" 2>&1; then
    echo "result: FAIL (a re-added local mod_add passed the linked-surface check)"
    exit 1
  else
    echo "linked surface: re-added local mod_add rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-local-copy.log" | head -10
  fi
  rm -f "$WORK/ntt-local-copy.rs"

  # (e) The allowlisted `mod_inv` wrapper cannot grow a second implementation:
  #     a temp ntt.rs whose wrapper computes the inverse locally must fail the
  #     shape check.
  cp "$ROOT/crates/abras-core/src/ntt.rs" "$WORK/ntt-wrapper-drift.rs"
  timeout 30 python3 - "$WORK/ntt-wrapper-drift.rs" <<'PY'
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
old = "abras_verified_core::mod_inv(a)"
new = "mod_pow(a, GOLDILOCKS_P - 2)"
if s.count(old) != 1:
    sys.exit(f"expected exactly one wrapped mod_inv call, found {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
PY
  if ABRAS_LEAN_GATE_NTT_OVERRIDE="$WORK/ntt-wrapper-drift.rs" \
      check_linked_surface "$CRATE/src/lib.rs" "$ROOT/crates/abras-core/src" \
      > "$WORK/sabotage-wrapper.log" 2>&1; then
    echo "result: FAIL (a mod_inv wrapper that no longer calls the verified function passed)"
    exit 1
  else
    echo "linked surface: drifted mod_inv wrapper rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-wrapper.log" | head -8
  fi
  rm -f "$WORK/ntt-wrapper-drift.rs"

  # (f) The dependency edge must exist: a temp Cargo.toml without the
  #     abras-verified-core path dependency must fail, and the real manifest
  #     must pass.  `cargo tree` always resolves the real workspace, so the
  #     temp copy exercises the manifest half; the normal run above adds the
  #     resolved-edge check.
  cp "$ROOT/crates/abras-core/Cargo.toml" "$WORK/Cargo.toml.no-edge"
  timeout 30 python3 - "$WORK/Cargo.toml.no-edge" <<'PY'
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
line = 'abras-verified-core = { path = "../abras-verified-core" }\n'
if line not in s:
    sys.exit("abras-verified-core path dependency not found in abras-core/Cargo.toml")
p.write_text(s.replace(line, "", 1), encoding="utf-8")
PY
  if check_dependency_edge "$WORK/Cargo.toml.no-edge" \
      > "$WORK/sabotage-edge.log" 2>&1; then
    echo "result: FAIL (a missing abras-verified-core dependency passed the edge check)"
    exit 1
  else
    echo "dependency edge: missing path dependency rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-edge.log" | head -6
  fi
  rm -f "$WORK/Cargo.toml.no-edge"
  if ! check_dependency_edge "$ROOT/crates/abras-core/Cargo.toml" \
      > "$WORK/sabotage-edge-clean.log" 2>&1; then
    echo "result: FAIL (the real dependency edge does not pass the check)"
    cat "$WORK/sabotage-edge-clean.log"
    exit 1
  fi
  echo "dependency edge: real manifest accepted (expected)"

  # (g) The wave-13 room kernel: an even stride in the extracted copy must be
  #     rejected by the room.rs parity pair (the frozen stride is odd, which is
  #     what makes the seed map injective).
  cp "$CRATE/src/lib.rs" "$WORK/parity-seed.rs"
  sed -i 's/const STRIDE: u64 = 0x9E37_79B9;/const STRIDE: u64 = 0x9E37_79BA;/' \
    "$WORK/parity-seed.rs"
  if check_source_parity "room.rs" "$ROOT/crates/abras-core/src/room.rs" \
      "$WORK/parity-seed.rs" late_bus_seed > "$WORK/sabotage-seed.log" 2>&1; then
    echo "result: FAIL (source parity did not catch a mutated late_bus_seed stride)"
    exit 1
  else
    echo "source parity: mutated late_bus_seed stride rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-seed.log" | head -8
  fi
  rm -f "$WORK/parity-seed.rs"

  # (h) The wave-13 synthesis-grid rule: a changed doubling must be rejected
  #     by the plus.rs parity pair.
  cp "$CRATE/src/lib.rs" "$WORK/parity-synth.rs"
  sed -i 's/let doubled = n_ir \* 2;/let doubled = n_ir * 2 + 1;/' \
    "$WORK/parity-synth.rs"
  if check_source_parity "plus.rs" "$ROOT/crates/abras-core/src/plus.rs" \
      "$WORK/parity-synth.rs" synth_len > "$WORK/sabotage-synth.log" 2>&1; then
    echo "result: FAIL (source parity did not catch a mutated synth_len body)"
    exit 1
  else
    echo "source parity: mutated synth_len body rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-synth.log" | head -8
  fi
  rm -f "$WORK/parity-synth.rs"

  # (j) Wave-13 kernel lemmas against the real modules: a true instance must
  #     compile, and a false variant in each package must be rejected.  This
  #     catches modules that build only because their statements are vacuous.
  cat > "$PROOF/LeanGateSabotageWave13Control.lean" <<'EOF'
import AbrasVerifiedCore.Verification.SeedGrid
import AbrasVerifiedCore.Verification.Butterfly
import AbrasVerifiedCore.Verification.Validation
import AbrasVerifiedCore.Verification.Pose
namespace abras_verified_core_verify
example : radiusOk 30 := by norm_num [radiusOk]
example : missing ["a", "b"] ["a"] = ["b"] := by decide
example : normSq (qmul (qz 0) (qz 0)) = 1 := by
  rw [normSq_mul, qz_normSq]; ring
example : qconj (qconj (qy 0)) = qy 0 := conj_conj _
end abras_verified_core_verify
EOF
  if ( cd "$PROOF" && timeout "$SABOTAGE_LEMMA_TIMEOUT" "$LAKE" env lean LeanGateSabotageWave13Control.lean ) \
      > "$WORK/sabotage-wave13-control.log" 2>&1; then
    echo "wave-13 control lemmas: compile (expected)"
  else
    echo "result: FAIL (wave-13 control lemmas did not compile; sabotage is inconclusive)"
    cat "$WORK/sabotage-wave13-control.log"
    exit 1
  fi
  rm -f "$PROOF/LeanGateSabotageWave13Control.lean"

  cat > "$PROOF/LeanGateSabotageWave13False.lean" <<'EOF'
import AbrasVerifiedCore.Verification.Validation
import AbrasVerifiedCore.Verification.Pose
namespace abras_verified_core_verify
example : radiusOk (299 / 10) := by norm_num [radiusOk]
example : normSq (qmul (qz 0) (qz 0)) = -1 := by
  rw [normSq_mul, qz_normSq]; ring
end abras_verified_core_verify
EOF
  if ( cd "$PROOF" && timeout "$SABOTAGE_LEMMA_TIMEOUT" "$LAKE" env lean LeanGateSabotageWave13False.lean ) \
      > "$WORK/sabotage-wave13-false.log" 2>&1; then
    echo "result: FAIL (wave-13 false variant compiled; gate would be unsound)"
    cat "$WORK/sabotage-wave13-false.log"
    exit 1
  else
    echo "wave-13 false variants: rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-wave13-false.log" | head -8
  fi
  rm -f "$PROOF/LeanGateSabotageWave13False.lean"

  # (j2) H15 LR4 stability: a true pole-modulus instance from the real module
  #      must compile, and a copy of the module with the denominator sign
  #      perturbed (`d0 = 1 + s k + k^2` -> `1 - s k + k^2`) must be rejected.
  #      The perturbed section is unstable (its pole modulus exceeds one for
  #      small k), so this shows the stability proof depends on the coefficient
  #      sign instead of passing vacuously.
  cat > "$PROOF/LeanGateSabotageLr4Control.lean" <<'EOF'
import AbrasVerifiedCore.Verification.Lr4Stability
namespace abras_verified_core_verify
example (k s : ℝ) (hk : 0 < k) (hs : s ^ 2 = 2) (hspos : 0 < s) :
    Cplx.normSq (lr4StabPolePlus k s) < 1 :=
  (lr4Stab_poles_lt_one hk hs hspos).1
example : lr4StabD0 1 2 = 4 := by norm_num [lr4StabD0]
end abras_verified_core_verify
EOF
  if ( cd "$PROOF" && timeout "$SABOTAGE_LEMMA_TIMEOUT" "$LAKE" env lean LeanGateSabotageLr4Control.lean ) \
      > "$WORK/sabotage-lr4-control.log" 2>&1; then
    echo "LR4 stability control: true pole bound compiles (expected)"
  else
    echo "result: FAIL (LR4 control lemma did not compile; sabotage is inconclusive)"
    cat "$WORK/sabotage-lr4-control.log"
    exit 1
  fi
  rm -f "$PROOF/LeanGateSabotageLr4Control.lean"

  cp "$PROOF/AbrasVerifiedCore/Verification/Lr4Stability.lean" \
    "$PROOF/LeanGateSabotageLr4Perturbed.lean"
  timeout 30 python3 - "$PROOF/LeanGateSabotageLr4Perturbed.lean" <<'PY'
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
old = "def lr4StabD0 (k s : ℝ) : ℝ := 1 + s * k + k ^ 2"
new = "def lr4StabD0 (k s : ℝ) : ℝ := 1 - s * k + k ^ 2"
if s.count(old) != 1:
    sys.exit(f"expected exactly one lr4StabD0 definition, found {s.count(old)}")
p.write_text(s.replace(old, new), encoding="utf-8")
PY
  if ( cd "$PROOF" && timeout "$SABOTAGE_LEMMA_TIMEOUT" "$LAKE" env lean LeanGateSabotageLr4Perturbed.lean ) \
      > "$WORK/sabotage-lr4-perturbed.log" 2>&1; then
    echo "result: FAIL (a sign-perturbed LR4 stability module compiled; the stability proof is vacuous)"
    cat "$WORK/sabotage-lr4-perturbed.log"
    exit 1
  else
    echo "LR4 stability: sign-perturbed denominator rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-lr4-perturbed.log" | head -8
  fi
  rm -f "$PROOF/LeanGateSabotageLr4Perturbed.lean"

  # (k) The wave-13 generalization: a pair invoked with no function list must
  #     not pass vacuously (the loop would run zero times and exit green).
  if check_source_parity "empty" "$ROOT/crates/abras-core/src/room.rs" "$CRATE/src/lib.rs" \
      > "$WORK/sabotage-empty.log" 2>&1; then
    echo "result: FAIL (an empty function list passed source parity)"
    exit 1
  else
    echo "source parity: empty function list rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-empty.log" | head -5
  fi

  # (l) A required shared constant that disappears from the production source
  #     must fail the plus.rs pair instead of silently skipping the check.
  cp "$ROOT/crates/abras-core/src/plus.rs" "$WORK/parity-const-core.rs"
  timeout 30 python3 - "$WORK/parity-const-core.rs" <<'PY'
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
line = "pub const N_SYNTH: usize = 16_384;\n"
if line not in s:
    sys.exit("N_SYNTH declaration not found in plus.rs")
p.write_text(s.replace(line, "", 1), encoding="utf-8")
PY
  if PARITY_REQUIRE_CONSTS=N_SYNTH check_source_parity "plus.rs" \
      "$WORK/parity-const-core.rs" "$CRATE/src/lib.rs" synth_len \
      > "$WORK/sabotage-const.log" 2>&1; then
    echo "result: FAIL (a missing required constant passed source parity)"
    exit 1
  else
    echo "source parity: missing required N_SYNTH declaration rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-const.log" | head -6
  fi
  rm -f "$WORK/parity-const-core.rs"

  # (m) The lake-manifest lock must be compared against the pins: a drifted
  #     copy must fail with the named message, and the real manifest must pass.
  cp "$PROOF/lake-manifest.json" "$WORK/manifest-drift.json"
  timeout 30 python3 - "$WORK/manifest-drift.json" <<'PY'
import json
import sys
path = sys.argv[1]
manifest = json.load(open(path, encoding="utf-8"))
for pkg in manifest.get("packages", []):
    if pkg.get("name") == "hax":
        pkg["inputRev"] = "v0.3.40"
        break
else:
    sys.exit("hax package not found in the manifest")
json.dump(manifest, open(path, "w", encoding="utf-8"))
PY
  if ABRAS_LEAN_GATE_MANIFEST="$WORK/manifest-drift.json" check_manifest_lock \
      > "$WORK/sabotage-manifest-drift.log" 2>&1; then
    echo "result: FAIL (a drifted lake-manifest.json passed the lock check)"
    exit 1
  else
    echo "manifest lock: drifted hax inputRev rejected (expected)"
    sed 's/^/  /' "$WORK/sabotage-manifest-drift.log" | head -6
  fi
  rm -f "$WORK/manifest-drift.json"
  if check_manifest_lock > "$WORK/sabotage-manifest-clean.log" 2>&1; then
    echo "manifest lock: real manifest accepted (expected)"
  else
    echo "result: FAIL (the real manifest does not pass the lock check)"
    cat "$WORK/sabotage-manifest-clean.log"
    exit 1
  fi

  echo
  echo "SABOTAGE: PASS (gate rejects a false lemma, a sorry, a re-added local field op, a drifted mod_inv wrapper, a missing dependency edge, the wave-13 room/synth body mutations, an empty parity function list, a missing required constant, a sign-perturbed LR4 stability module, and a drifted lake-manifest lock)"
  exit 0
fi

# ---------------------------------------------------------------------------
# 2. Rust -> Lean translation reproducibility.
# ---------------------------------------------------------------------------
echo
echo "== 2/5  Rust -> Lean translation (cargo hax into lean) =="
TR="$WORK/translation"
TRPROOF="$TR/proofs/lean"
rm -rf "$TR"
mkdir -p "$TR"
cp "$CRATE/Cargo.toml" "$CRATE/hax.toml" "$TR"/
cp -r "$CRATE/src" "$TR/src"

if ! ( cd "$TR" && timeout 1200 "$CARGO" hax into lean ) > "$WORK/hax.log" 2>&1; then
  note_fail "cargo hax into lean failed"
  tail -40 "$WORK/hax.log"
else
  echo "translation: hax exit 0"
  missing=""
  for fn in mod_add mod_sub reduce128 mod_mul mod_pow mod_inv i64_to_field field_to_i128 \
      late_bus_seed synth_len butterfly; do
    if ! grep -qE "^def ${fn}([[:space:](]|$)" "$TRPROOF/AbrasVerifiedCore/Extraction/Funs.lean"; then
      missing="$missing $fn"
    fi
  done
  if [ -n "$missing" ]; then
    note_fail "extraction lost covered function(s):$missing"
  else
    echo "coverage: all eleven covered functions present in Funs.lean"
  fi

  drift=0
  for rel in \
      AbrasVerifiedCore/Extraction.lean \
      AbrasVerifiedCore/Extraction/Funs.lean \
      AbrasVerifiedCore/Extraction/Types.lean \
      AbrasVerifiedCore/Extraction/FunsExternal.lean \
      AbrasVerifiedCore/Extraction/FunsExternal_Template.lean; do
    if [ ! -f "$TRPROOF/$rel" ]; then
      echo "TRANSLATION MISSING: $rel"
      drift=1
    elif ! cmp -s "$TRPROOF/$rel" "$PROOF/$rel"; then
      echo "TRANSLATION DRIFT: $rel"
      diff -u "$PROOF/$rel" "$TRPROOF/$rel" | head -80
      drift=1
    fi
  done
  if [ "$drift" -ne 0 ]; then
    note_fail "regenerated extraction differs from the committed extraction"
  else
    echo "reproducibility: committed extraction is byte-identical to a fresh run"
  fi
fi

# ---------------------------------------------------------------------------
# 3. lake build of the proof project.
# ---------------------------------------------------------------------------
echo
echo "== 3/5  lake build ($PROOF) =="
cd "$PROOF" || { echo "result: FAIL (missing proof project)" >&2; exit 1; }

if [ ! -d .lake/packages/mathlib ]; then
  echo "mathlib package absent: lake update (network, bounded 900s) ..."
  if ! timeout 900 "$LAKE" update > "$WORK/lake-update.log" 2>&1; then
    note_fail "lake update failed (see $WORK/lake-update.log)"
    tail -30 "$WORK/lake-update.log"
  fi
fi
if [ -d .lake/packages/mathlib ] && [ ! -d .lake/packages/mathlib/.lake/build/lib/lean ]; then
  echo "mathlib oleans absent: lake exe cache get (network, bounded 1800s) ..."
  if ! timeout 1800 "$LAKE" exe cache get > "$WORK/lake-cache.log" 2>&1; then
    note_fail "Mathlib cache download failed (see $WORK/lake-cache.log)"
    tail -30 "$WORK/lake-cache.log"
  fi
fi

if timeout 1800 "$LAKE" build > "$WORK/lake-build.log" 2>&1; then
  echo "result: OK (lake build exit 0)"
  grep -E "Build completed successfully|✔ \[[0-9]+/[0-9]+\]" "$WORK/lake-build.log" | tail -2 | sed 's/^/  /'
else
  note_fail "lake build failed"
  tail -40 "$WORK/lake-build.log"
fi

# ---------------------------------------------------------------------------
# 4. Axiom audit: coverage + `#print axioms` + Tier allowlist.
# ---------------------------------------------------------------------------
echo
echo "== 4/5  axiom audit (Tier A/B registry) =="

# Single source of truth for the audit.  Fields, tab-separated:
#   fully-qualified theorem name <TAB> tier (A|B) [<TAB> justification]
# Tier A = constructive (propext / Quot.sound only).
# Tier B = Classical.choice additionally allowed, and only with the written
#          justification below.  Never add an entry without one.
cat > "$REG" <<'EOF'
# name	tier	justification
abras_verified_core_verify.P_pos	A
abras_verified_core_verify.P_lt_two64	A
abras_verified_core_verify.P_lt_two128	A
abras_verified_core_verify.GOLDILOCKS_P_val	B	The statement is about the extracted `GOLDILOCKS_P` constant, whose generated body is a `U64` numeral; Aeneas's `OfNat U64` instance uses Classical.choice. The proof is `simp` unfolding, with no classical reasoning of its own.
abras_verified_core_verify.sub_lt_two64	A
abras_verified_core_verify.sub_lt_self	A
abras_verified_core_verify.add_lt_two64	A
abras_verified_core_verify.add_sub_eq	A
abras_verified_core_verify.sub_sub_eq	A
abras_verified_core_verify.add_sub_lt	A
abras_verified_core_verify.sub_sub_lt	A
abras_verified_core_verify.sub_lt_of_lt	A
abras_verified_core_verify.modAdd_zmod	A
abras_verified_core_verify.mod_add_correct	B	Classical.choice enters through the Aeneas/hax-generated `OfNat U64` instance used by the extracted U64 literals (`GOLDILOCKS_P` and the `0`/`2` constants), not through the proof: every tactic step is constructive Nat/omega reasoning. Bisected with #print axioms on the generated definitions and on literal/cast probes.
abras_verified_core_verify.mod_sub_correct	B	Same extraction-framework dependency as mod_add_correct: the `U64` literal instance in the generated definition is classical; the proof itself is constructive.
abras_verified_core_verify.reduce128_correct	B	Classical.choice enters through the extracted definitions the statement is about, not the proof: `#print axioms abras_verified_core.reduce128` already reports propext, Classical.choice, Quot.sound (the generated `OfNat U64` literal instances), while the pure Nat model `goldilocks.reduce128_spec`, which carries all the arithmetic, is constructive (propext, Quot.sound only). The branch analysis is `UScalar.val` projection plus Nat/omega reasoning.
abras_verified_core_verify.mod_mul_correct	B	Same extraction-framework dependency as reduce128_correct: the statement is about the extracted `mod_mul` (which calls the extracted `reduce128`), and `#print axioms abras_verified_core.mod_mul` is already propext, Classical.choice, Quot.sound. The proof itself is two cast rewrites plus `simpa` from reduce128_correct.
abras_verified_core_verify.mod_mul_correct_step	B	Local `@[step]` wrapper whose body is literally `mod_mul_correct a b`; the dependency is the extracted `mod_mul` definition's classical `OfNat U64` literals, identical to mod_mul_correct. No new reasoning is introduced.
abras_verified_core_verify.mod_mul_zmod	B	The statement is about the extracted `mod_mul`, whose generated definition already reports propext, Classical.choice, Quot.sound (Aeneas `OfNat U64` literals). The proof is one `spec_mono` from mod_mul_correct plus the `ZMod` cast lemmas (`ZMod.natCast_mod`, `Nat.cast_mul`).
abras_verified_core_verify.mod_pow_loop_spec	B	The statement is about the extracted `mod_pow_loop`, whose generated definition already reports propext, Classical.choice, Quot.sound (Aeneas `OfNat U64` literals and the `>>>` instance). The proof is the Aeneas loop rule `loop.spec_decr_nat` plus Nat/omega arithmetic; the pure arithmetic model it uses (`goldilocks.mod_pow_step`, `goldilocks.modPow_spec`) is Tier A (propext, Quot.sound only).
abras_verified_core_verify.mod_pow_correct	B	Same extraction-framework dependency as mod_pow_loop_spec: the statement is about the extracted `mod_pow`, whose generated definition is already propext, Classical.choice, Quot.sound (`OfNat U64` literals, `%`/`lift` instances). The proof itself composes `UScalar.rem_spec` with `mod_pow_loop_spec` and closes with `Nat.pow_mod`; no classical reasoning of its own.
abras_verified_core_verify.mod_pow_zmod	B	The statement is about the extracted `mod_pow` and so inherits the same classical `OfNat U64` literal instances as mod_pow_correct. The Mathlib ingredients are only the `ZMod P` cast lemmas (`ZMod.natCast_mod`, `Nat.cast_pow`); the proof is one `spec_mono` from mod_pow_correct plus two rewrites, with no classical reasoning of its own.
abras_verified_core_verify.mod_inv_correct	B	The statement is about the extracted `mod_inv`, whose generated definition carries the classical `OfNat U64` literal instance (`2#u64`) and the checked-subtraction instance. The proof steps that subtraction with `U64.sub_spec` (partialSpec lifted by `spec_of_partialSpec`; the underflow case is `omega` on numerals), then applies `mod_pow_correct`; no classical reasoning of its own.
abras_verified_core_verify.mod_inv_zmod	B	Same extraction-framework dependency as mod_inv_correct, whose statement it restates in `ZMod P` via one `spec_mono` plus the cast lemmas `ZMod.natCast_mod` and `Nat.cast_pow`. No classical reasoning of its own.
abras_verified_core_verify.mod_inv_zmod_mul_eq_one	B	The statement is about the extracted `mod_inv` (classical `OfNat U64` literals, as above). The new ingredient is Mathlib's Fermat's little theorem in `ZMod P` (`ZMod.pow_card_sub_one_eq_one`), whose proof goes through `Fintype.card_units`/`pow_card_eq_one` and is classical; the rest of the proof is `pow_add` arithmetic. The theorem is now unconditional: the `Fact P.Prime` instance is discharged by `goldilocks_prime` (registered below).
abras_verified_core_verify.i64_to_field_correct	B	The statement is about the extracted `i64_to_field`, whose generated definition already reports propext, Classical.choice, Quot.sound (`#print axioms abras_verified_core.i64_to_field`: Aeneas `OfNat U64`/cast/rem instances). Every Aeneas rule the proof steps through (`IScalar.cast_inBounds_spec`, `HNeg.hNeg.step`, `IScalar.hcast_inBounds_spec`, `UScalar.rem_spec`, `U64.sub_spec`, WP bind/mono) reports the same three axioms at source (probed); the Mathlib facts used (`ZMod.natCast_mod`, `Int.cast_neg`, `Nat.cast_sub`, `Nat.mod_lt`) are propext-only or axiom-free. No classical reasoning of its own: the branch analysis is Nat/Int/omega.
abras_verified_core_verify.field_to_i128_correct	B	The statement is about the extracted `field_to_i128`, whose generated definition already reports propext, Classical.choice, Quot.sound (`#print axioms abras_verified_core.field_to_i128`: Aeneas `OfNat U64`/cast instances). The Aeneas rules used (`UScalar.div_spec`, `UScalar.hcast_inBounds_spec`, `I128.sub_spec`, WP bind/mono) carry them at source (probed); the Mathlib facts used (`ZMod.natCast_self`, `Int.cast_sub`, `Nat.cast_sub`, `Nat.div_add_mod`) are propext-only or axiom-free. The explicit `v < P` hypothesis is the documented canonical-input invariant, not a choice source. No classical reasoning of its own.
abras_verified_core_verify.powModFuel_spec	A
abras_verified_core_verify.powModFuel_lt	A
abras_verified_core_verify.powModFuel_half	A
abras_verified_core_verify.zmod_seven_pow_eq	A
abras_verified_core_verify.seven_pow_half_mod	A
abras_verified_core_verify.seven_pow_half	A
abras_verified_core_verify.seven_pow_card_sub_one	A
abras_verified_core_verify.eq_of_prime_dvd_prime	A
abras_verified_core_verify.prime_dvd_goldilocks_lower	B	The statement is pure Nat/`ZMod r` arithmetic about P. Classical.choice enters through the Mathlib finite-field and order API used in the proof, not through any added assumption: `ZMod.pow_card_sub_one_eq_one`, `orderOf_dvd_iff_pow_eq_one`, `Nat.dvd_prime_pow` and `ZMod.natCast_eq_zero_iff` all report propext+Classical.choice+Quot.sound at source (probed with #print axioms). The kernel-evaluated congruence chain it consumes (`seven_pow_half`) is Tier A, and no native_decide is used.
abras_verified_core_verify.goldilocks_prime	B	The conclusion is `Nat.Prime P`. Classical.choice enters through the Mathlib API used to extract prime divisors and apply the order argument (`Nat.exists_prime_and_dvd`, `Nat.dvd_prime_pow`, `ZMod.pow_card_sub_one_eq_one`, `ZMod.natCast_eq_zero_iff`; each reports propext+Classical.choice+Quot.sound at source). The computation is a single closed `decide` on `powModFuel` plus `decide` on Nat numerals; no native_decide, no sorry.
abras_verified_core_verify.GOLDILOCKS_G_val	B	The statement is about the extracted `GOLDILOCKS_G` constant, whose generated definition already reports propext, Classical.choice, Quot.sound (Aeneas's `OfNat U64` literal instance; probed with #print axioms on the definition). The proof is `simp` unfolding, with no classical reasoning of its own.
abras_verified_core_verify.GOLDILOCKS_W32_val	B	The statement is about the extracted `GOLDILOCKS_W32` constant, whose generated definition already reports propext, Classical.choice, Quot.sound (Aeneas's `OfNat U64` literal instance; probed with #print axioms on the definition). The proof is `simp` unfolding, with no classical reasoning of its own.
abras_verified_core_verify.NTT_KERNEL_QBITS_val	B	The statement is about the extracted `NTT_KERNEL_QBITS` constant, whose generated definition already reports propext, Classical.choice, Quot.sound (Aeneas's `OfNat U32` literal instance; probed with #print axioms on the definition). The proof is `simp` unfolding, with no classical reasoning of its own.
abras_verified_core_verify.GOLDILOCKS_W32_formula	B	Same extraction-framework dependency as GOLDILOCKS_W32_val: the statement is about the extracted `GOLDILOCKS_W32`, whose generated definition is already propext+Classical.choice+Quot.sound. The computational content is one closed `decide` on the structural `powModFuel` evaluator (32-bit exponent); `decide` introduces no axioms and no native_decide is used.
abras_verified_core_verify.GOLDILOCKS_W32_primitive	B	The statement is about the extracted `GOLDILOCKS_W32` (generated definition already propext+Classical.choice+Quot.sound, as above). Classical.choice also enters through the Mathlib order API used in the proof: `orderOf_dvd_iff_pow_eq_one`, `Nat.dvd_prime_pow` and `ZMod.natCast_eq_zero_iff` each report propext+Classical.choice+Quot.sound at source (probed). The congruence chain it consumes (`zmod_seven_pow_eq`, `seven_pow_half`, `seven_pow_card_sub_one`) is Tier A, and the two closed `decide` congruences add no axioms.
abras_verified_core_verify.neg_one_ne_one_zmod	B	Pure `ZMod P` arithmetic: Classical.choice enters through Mathlib's `ZMod.natCast_eq_zero_iff` (probed: propext+Classical.choice+Quot.sound at source); the rest of the argument is Nat/omega reasoning. No extracted definition is involved.
abras_verified_core_verify.prime_dvd_goldilocks_sub_one	B	Pure Nat arithmetic. Classical.choice enters through the Mathlib Nat prime API (`Nat.Prime.dvd_mul`, `Nat.Prime.dvd_of_dvd_pow`, `Nat.dvd_prime_pow`; each probed propext+Classical.choice+Quot.sound at source). The two factorizations are closed `decide`s; `Nat.Prime 65537` is proved by `norm_num`'s trial-division certificate (kernel-checked, no native_decide).
abras_verified_core_verify.seven_pow_div_ne_one	B	Classical.choice enters through the Mathlib cast lemma `ZMod.natCast_eq_natCast_iff'` (probed: propext+Classical.choice+Quot.sound at source), not through the computational chain: `zmod_seven_pow_eq`, `powModFuel_spec` and `powModFuel_lt` are Tier A, and the `decide` residue check adds no axioms.
abras_verified_core_verify.GOLDILOCKS_G_generator	B	The statement is about the extracted `GOLDILOCKS_G` (generated definition already propext+Classical.choice+Quot.sound, as above). The proof also consumes Mathlib's order criterion `orderOf_eq_of_pow_and_pow_div_prime` (probed: the three axioms at source) and the helper theorems above, which carry the same dependencies. The six witness congruences are one Tier A `powModFuel` chain (q = 2, the Proth certificate) plus five closed `decide`s; no native_decide, no sorry.
# -- wave-13: frozen seeds, synthesis grid, butterfly, validation, pose --
abras_verified_core_verify.N_SYNTH_val	B	The statement is about the extracted `N_SYNTH` constant, whose generated body is a `Usize` numeral; Aeneas's `OfNat Usize` instance uses Classical.choice. The proof is `simp` unfolding, with no classical reasoning of its own.
abras_verified_core_verify.late_bus_seed_spec	B	The statement is about the extracted `late_bus_seed`, whose generated definition reports propext, Classical.choice, Quot.sound (Aeneas `OfNat U64` literal instances and the `wrapping_add` instance). The proof steps the checked multiply and the wrapping add with `step*`/`scalar_tac` plus two literal evaluations; no classical reasoning of its own.
abras_verified_core_verify.late_bus_seed_injective	B	Pure Nat arithmetic about the frozen model formula `seedNat`; no extracted definition appears in the statement. Classical.choice enters through the Mathlib `Nat.ModEq` cancellation API (`Nat.ModEq.cancel_right_of_coprime`, `Nat.ModEq.eq_of_lt_of_lt`; probed at source, three axioms). Stride coprimality is a closed `decide`; the proof adds no classical reasoning.
abras_verified_core_verify.synth_len_room	B	The statement is about the extracted `synth_len`, whose generated definition reports propext, Classical.choice, Quot.sound (Aeneas `OfNat Usize` literal instances and the checked-multiplication instances). The proof steps the two checked multiplications and the explicit `doubled >= floor` comparison with `step*`/`scalar_tac`; no classical reasoning of its own.
abras_verified_core_verify.synth_len_anechoic	B	Same extraction-framework dependency as synth_len_room: the statement is about the extracted `synth_len` (classical `OfNat Usize` literals and checked multiplications). The proof takes the false branch and closes with the production `scale <= 8` bound; no classical reasoning of its own.
abras_verified_core_verify.grid_strictMono	B	Pure ℚ arithmetic; no extracted definition appears in the statement. Classical.choice enters through the Mathlib ordered-field API used in the proof (`mul_lt_mul_of_pos_right`, `div_lt_div_of_pos_right` over ℚ; probed at source, three axioms). The Nat casts are `Nat.cast_lt`/`Nat.cast_pos`; no classical reasoning of its own.
abras_verified_core_verify.butterfly_fst_spec	B	The statement is about the extracted `butterfly`, whose generated definition and callees `mod_add`/`mod_sub`/`mod_mul` are Aeneas/hax-generated with `OfNat U64` literal instances already reported as propext, Classical.choice, Quot.sound (`#print axioms` on the definitions, probed). The proof composes `mod_mul_correct`/`mod_add_correct`/`mod_sub_correct` with `WP.spec_bind` and closes with `Nat.add_mod`; no classical reasoning of its own.
abras_verified_core_verify.butterfly_snd_spec	B	Same extraction-framework dependency as butterfly_fst_spec: the statement is about the extracted `butterfly` and its generated callees (classical `OfNat U64` literal instances). The proof is the same three `WP.spec_bind` compositions, closing by rewriting the two postconditions; no classical reasoning of its own.
abras_verified_core_verify.butterfly_inverse_general	A	Pure Nat model arithmetic (`modAdd`/`modSub`/`modMul`/`inv2` over `Spec/ButterflyModel.lean`); no extracted definition appears in the statement. The proof rewrites with `modAdd_spec`/`modSub_spec`/`modMul_spec` and closes with `omega`/`ring_nat`; constructive (propext, Quot.sound only, probed).
abras_verified_core_verify.ntt2_roundtrip	A	Pure Nat model identity: `ntt2` unfolds to the model butterfly with twiddle 1, and the proof applies the two inverse-butterfly lemmas; no extracted definition appears in the statement. Constructive Nat/omega reasoning (propext, Quot.sound only, probed).
abras_verified_core_verify.missing_keys_sound	A	Pure List/String reasoning over the model set difference (`List.mem_filter` plus `decide_eq_true`/`of_decide_eq_true`); no extracted definition and no Mathlib order/field API. The axiom probe reports propext only.
abras_verified_core_verify.missing_keys_complete	A	Same pure List/String model as missing_keys_sound (`List.mem_filter` membership, constructive); the axiom probe reports propext only.
abras_verified_core_verify.radius_ok_iff	A	Definitional equality of the model predicate `radiusOk` with the closed interval; the proof is `Iff.rfl` and the probe reports propext, Quot.sound only. No extracted definition is involved.
abras_verified_core_verify.radius_boundaries	B	Pure ℚ arithmetic about the model interval; no extracted definition appears in the statement. Classical.choice enters through the Mathlib `norm_num` evaluation of the ℚ numerals and division (probed at source, three axioms), not through any added assumption.
abras_verified_core_verify.normSq_mul	B	Euler's four-square identity over ℝ; no extracted definition appears in the statement. Classical.choice enters through the Mathlib real-field instance API used by `ring` (probed at source, three axioms); the proof is a single polynomial normalization and adds no classical reasoning of its own.
abras_verified_core_verify.conj_conj	B	Conjugation involution over ℝ; the proof is `cases` plus `simp [qconj]` (`neg_neg`). Classical.choice enters through the Mathlib real-number instance API used by the elaboration (probed at source, three axioms), not through any added assumption.
abras_verified_core_verify.from_ypr_unit	B	Unit norm of the Z-Y-X product: `normSq_mul` twice plus `Real.sin_sq_add_cos_sq` on each axis factor and a closing `ring`; no extracted definition appears in the statement. Classical.choice enters through the Mathlib real trig/field API (probed at source, three axioms).
# -- ported model theorems: lean/Abras/*.lean, audited here under the
#    same Tier A/B policy.  These prove the hand-transcribed exact
#    integer/rational models; the per-kernel Rust correspondence table
#    is in lean/README.md. --
Abras.BlackwellFp4.all_range	A
Abras.BlackwellFp4.base13_gemm_identity	A
Abras.BlackwellFp4.base13_product_identity	A
Abras.BlackwellFp4.encodeD_mem	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.BlackwellFp4.encodeD_reconstruct	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.BlackwellFp4.encodeD_unique	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.BlackwellFp4.fp8_product_identity	A
Abras.BlackwellFp4.fp8_split_exists	A
Abras.BlackwellFp4.isD_residue_injective	A
Abras.BlackwellFp4.remToD_correct	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.BlackwellFp4.remToD_mem	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.BlackwellFp4.remToD_mem_getD	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.BlackwellFp4.remToD_residues	B	Classical.choice enters through the `BEq Int` instance used by `==`/`isD` in the statement (probed: `#print axioms Abras.BlackwellFp4.isD` reports propext, Classical.choice, Quot.sound), not through the proof: the proof is kernel `decide`/`omega` over explicit Int lists.
Abras.Burst3d.K_cube	A
Abras.Burst3d.K_mul_w	A
Abras.Burst3d.K_skew	A
Abras.Burst3d.K_skew_all	A
Abras.Burst3d.K_sq	A
Abras.Burst3d.K_ww_zero	A
Abras.Burst3d.R_as_addM	A
Abras.Burst3d.R_gram_conditional	A
Abras.Burst3d.R_mul_w	A
Abras.Burst3d.R_sub_transpose	A
Abras.Burst3d.R_zero	A
Abras.Burst3d.delta_comm	A
Abras.Burst3d.gram_scalar	A
Abras.Burst3d.log_roundtrip	A
Abras.Burst3d.log_roundtrip_w0	A
Abras.Burst3d.log_roundtrip_w1	A
Abras.Burst3d.log_roundtrip_w2	A
Abras.Burst3d.mul_addM_addM	A
Abras.Burst3d.mul_add_left	A
Abras.Burst3d.mul_add_right	A
Abras.Burst3d.mul_idM_idM	A
Abras.Burst3d.mul_idM_left	A
Abras.Burst3d.mul_idM_right	A
Abras.Burst3d.mul_smul_left	A
Abras.Burst3d.mul_smul_right	A
Abras.Burst3d.mul_smul_smul	A
Abras.Burst3d.nat3_cases	A
Abras.Burst3d.transpose_R_as_addM	A
Abras.Burst3d.ww_K_zero	A
Abras.Burst3d.ww_ww	A
Abras.Crt.M_eq	A
Abras.Crt.M_lt_two128	A
Abras.Crt.M_pos	A
Abras.Crt.add_mod_right_cancel	A
Abras.Crt.all_range	A
Abras.Crt.cross_dvd_check	A
Abras.Crt.cross_dvd_of_ne	A
Abras.Crt.crtTerm_mod	A
Abras.Crt.crtX_spec	A
Abras.Crt.crt_exists	A
Abras.Crt.crt_unique	A
Abras.Crt.crt_unique_le	A
Abras.Crt.dvd_sub_of_mod_eq	A
Abras.Crt.foldl_add_congr	A
Abras.Crt.foldl_add_mod	A
Abras.Crt.foldl_coprime	A
Abras.Crt.foldl_mul_dvd	A
Abras.Crt.foldl_mul_eq	A
Abras.Crt.foldl_range_ite	A
Abras.Crt.getD_eq_getElem	A
Abras.Crt.inv_check	A
Abras.Crt.inv_check_of_lt	A
Abras.Crt.mAt_dvd_M_check	A
Abras.Crt.mAt_dvd_M_of_lt	A
Abras.Crt.mAt_eq_getElem	A
Abras.Crt.mAt_mem	A
Abras.Crt.mAt_pos_check	A
Abras.Crt.mAt_pos_of_lt	A
Abras.Crt.moduli_length	A
Abras.Crt.moduli_pairwise	A
Abras.Dng.base4_field0	A
Abras.Dng.base4_field1	A
Abras.Dng.base4_field2	A
Abras.Dng.base4_field3	A
Abras.Dng.div4_mul4_add_mod4	A
Abras.Dng.drop_of_length_eq	A
Abras.Dng.drop_padRow	A
Abras.Dng.pack16_be_byte_bounds	A
Abras.Dng.pack16_be_roundtrip	A
Abras.Dng.pack16_be_roundtrip_unbounded	A
Abras.Dng.pack16_le_byte_bounds	A
Abras.Dng.pack16_le_roundtrip	A
Abras.Dng.pack16_le_roundtrip_unbounded	A
Abras.Dng.packFrame_eq_flatMap	A
Abras.Dng.packFrame_length	A
Abras.Dng.packGroup_length	A
Abras.Dng.packRow_eq_flatMap	A
Abras.Dng.packRow_length	A
Abras.Dng.padRow_length	A
Abras.Dng.raw10_frame_byte_bounds	A
Abras.Dng.raw10_frame_roundtrip	A
Abras.Dng.raw10_group_byte_bounds	A
Abras.Dng.raw10_group_bytes_of_bounds	A
Abras.Dng.raw10_group_layout	A
Abras.Dng.raw10_group_lsb_fields	A
Abras.Dng.raw10_group_roundtrip	A
Abras.Dng.raw10_group_roundtrip_append	A
Abras.Dng.raw10_group_unpack_bounds	A
Abras.Dng.raw10_row_byte_bounds	A
Abras.Dng.raw10_row_roundtrip	A
Abras.Dng.raw10_row_roundtrip_unbounded	A
Abras.Dng.raw10_unpack_ignores_padding	A
Abras.Dng.take_of_length_eq	A
Abras.Dng.take_packRow	A
Abras.Dng.unpack16_be_bounds	A
Abras.Dng.unpack16_le_bounds	A
Abras.Dng.unpackGroup_cons	A
Abras.Dng.unpackGroup_packed	A
Abras.Fdn.fdn_gram	A
Abras.Fdn.hadamard_gram	A
Abras.Fdn.hadamard_transpose_mul	A
Abras.Fdn.householder_gram	A
Abras.Fdn.householder_symmetric	A
Abras.Fdn.vRaw_norm_sq	A
Abras.Goldilocks.K_eq	A
Abras.Goldilocks.P_eq	A
Abras.Goldilocks.P_gt_two63	A
Abras.Goldilocks.P_lt_two128	A
Abras.Goldilocks.P_lt_two64	A
Abras.Goldilocks.P_pos	A
Abras.Goldilocks.butterfly_inverse_fst	A
Abras.Goldilocks.butterfly_inverse_snd	A
Abras.Goldilocks.butterfly_inverse_snd_aux	A
Abras.Goldilocks.fieldToI128_i64ToField	A
Abras.Goldilocks.fieldToI128_range	A
Abras.Goldilocks.hiAllOf_lt	A
Abras.Goldilocks.hiOf_lt	A
Abras.Goldilocks.i64ToField_lt	A
Abras.Goldilocks.inv2_lt	A
Abras.Goldilocks.inv2_mul_two	A
Abras.Goldilocks.key_aux	A
Abras.Goldilocks.loOf_lt	A
Abras.Goldilocks.meq_mod	A
Abras.Goldilocks.midOf_lt	A
Abras.Goldilocks.mid_mul_K_lt	A
Abras.Goldilocks.modAdd_lt	A
Abras.Goldilocks.modAdd_spec	A
Abras.Goldilocks.modMul_lt	A
Abras.Goldilocks.modMul_one	A
Abras.Goldilocks.modMul_spec	A
Abras.Goldilocks.modSub_lt	A
Abras.Goldilocks.modSub_spec	A
Abras.Goldilocks.mul_lt_two128	A
Abras.Goldilocks.ntt2_roundtrip	A
Abras.Goldilocks.reduce128_spec	A
Abras.Goldilocks.reduce_key_identity	A
Abras.Goldilocks.resOf_lt	A
Abras.Goldilocks.resOf_meq_s	A
Abras.Goldilocks.sOf_lt	A
Abras.Goldilocks.sOf_meq	A
Abras.Goldilocks.sOf_mod	A
Abras.Goldilocks.tOf_lt	A
Abras.Goldilocks.two128_eq	A
Abras.Goldilocks.two64_eq	A
Abras.Goldilocks.two96_eq	A
Abras.Goldilocks.two_mul_inv2_mod	A
Abras.Hoa.LegEq.mul_ofNat_divNat	A
Abras.Hoa.fact_table	A
Abras.Hoa.frac_at_minus_one_num	A
Abras.Hoa.frac_at_one_num	A
Abras.Hoa.hoa_acn_index_inj	A
Abras.Hoa.hoa_acn_index_injective	A
Abras.Hoa.hoa_acn_index_range	A
Abras.Hoa.hoa_acn_index_range_mem	A
Abras.Hoa.hoa_acn_pairs_length	A
Abras.Hoa.hoa_channel_count	A
Abras.Hoa.hoa_order7_channels	A
Abras.Hoa.int_mul_two	A
Abras.Hoa.int_sub_mul	A
Abras.Hoa.legLoop_at_minus_one	A
Abras.Hoa.legLoop_at_one	A
Abras.Hoa.legLoop_recurrence	A
Abras.Hoa.legLoop_recurrence_fails_at_two	A
Abras.Hoa.legLoop_recurrence_iff	A
Abras.Hoa.legLoop_succ_succ	A
Abras.Hoa.legLoop_two_two	A
Abras.Hoa.leg_succ_succ	A
Abras.Hoa.legendre_at_minus_one	A
Abras.Hoa.legendre_at_one	A
Abras.Hoa.legendre_recurrence	A
Abras.Hoa.neg_one_pow_succ	A
Abras.Hoa.neg_one_pow_succ_succ	A
Abras.Hoa.taper_energy_identity	A
Abras.Hoa.taper_foldl_scaled	A
Abras.Hoa.taper_scaled_energy	A
Abras.Hoa.taper_unit_energy_eq	A
Abras.Kulisch.Acc.add_exact	A
Abras.Kulisch.Acc.add_neg_length	A
Abras.Kulisch.Acc.add_pos_length	A
Abras.Kulisch.B_eq	A
Abras.Kulisch.B_pos	A
Abras.Kulisch.bitpos_range	A
Abras.Kulisch.fp64_term_fits	A
Abras.Kulisch.kulisch_single_add_exact	A
Abras.Kulisch.length_addAt	A
Abras.Kulisch.length_addCarry	A
Abras.Kulisch.length_zeros	A
Abras.Kulisch.limbVal_addAt	A
Abras.Kulisch.limbVal_addCarry	A
Abras.Kulisch.limbVal_zeros	A
Abras.Kulisch.scaled_mant	A
Abras.Limiter.adaa2_delta_passband	A
Abras.Limiter.adaa2_div_guard	A
Abras.Limiter.adaa2_div_guard_cur	A
Abras.Limiter.adaa2_div_guard_prev	A
Abras.Limiter.adaa2_passband	A
Abras.Limiter.adaa2_passband_delta_zero	A
Abras.Limiter.ceiling_in_range	A
Abras.Limiter.gain_bounds	A
Abras.Limiter.gain_full_weight	A
Abras.Limiter.gain_num_le	A
Abras.Limiter.gain_zero_weight	A
Abras.Limiter.iabs_nonneg	A
Abras.Limiter.iabs_zero	A
Abras.Limiter.limiter_output_bound	A
Abras.Limiter.limiter_output_cross	A
Abras.MEq.add	A
Abras.MEq.mul	A
Abras.Stn.fuzzy_masks_unity	A
Abras.Stn.fuzzy_masks_zero_denom	A
Abras.Stn.maskTriple_sum	A
Abras.Stn.noiseTriple_sum	A
Abras.Stn.stn_masks_nonneg_residual	A
Abras.Stn.stn_masks_unity	A
Abras.Stn.stn_masks_unity_full	A
Abras.Upmix.ambient_rescale_conservation	A
Abras.Upmix.conj_conj	A
Abras.Upmix.conj_mul	A
Abras.Upmix.conj_neg	A
Abras.Upmix.cross_eq	A
Abras.Upmix.cross_neg	A
Abras.Upmix.dot_eq_re_mul_conj	A
Abras.Upmix.dot_neg_left	A
Abras.Upmix.mul_assoc	A
Abras.Upmix.mul_comm	A
Abras.Upmix.mul_neg_left	A
Abras.Upmix.normSq_add	A
Abras.Upmix.normSq_conj	A
Abras.Upmix.normSq_conj_mul	A
Abras.Upmix.normSq_mul	A
Abras.Upmix.normSq_neg	A
Abras.Upmix.normSq_neg_mul	A
Abras.Upmix.normSq_rotMinus	A
Abras.Upmix.normSq_rotPlus	A
Abras.Upmix.normSq_scale	A
Abras.Upmix.parseval_specific	A
Abras.Upmix.parseval_unit	A
Abras.Upmix.primary_energy	A
Abras.Upmix.rescale_energy	A
Abras.Upmix.v2_ip_zero	A
Abras.Upmix.v2_norm	A
Abras.Upmix.zero_branch_energy	A
Abras.cancel_add_mod	A
Abras.meq_refl	A
Abras.meq_symm	A
Abras.meq_trans	A
Abras.mod_add_mul_left	A
Abras.mod_add_mul_right	A
Abras.mod_add_mul_right'	A
Abras.mod_add_self_left	A
Abras.mod_add_self_right	A
Abras.mul_lt_mul_left_of_pos	A
Abras.two_pow_lt_two_pow	A
# H15 LR4-stability and companion ported modules (measured 2026-12-04; probe
# target/agent-logs/release/l1-h15-probe.out: 2 Tier A, 44 Tier B).
abras_verified_core_verify.Cplx.mul_assoc	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.mul_comm	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.normSq_mul	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.normSq_nonneg	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.normSq_ofReal	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.normSq_pow	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.normSq_sub_le	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.one_mul	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.Cplx.pow_succ'	B	Ported model theorem for the local `Cplx` structure. Classical.choice is inherited from the Mathlib real-arithmetic instances and the noncomputable definitions (`abs`, `sqrt`) used by `ring`/`norm_num`/`linarith`; the proof itself is a constructive real-component identity.
abras_verified_core_verify.lr4StabD0_pos	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_normSq_ratio_lt_one	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_pole_diff_ne_zero	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_pole_diff_normSq	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_pole_minus_normSq	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_pole_plus_normSq	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_pole_prod	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_pole_sum	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_poles_lt_one	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_update_bounded	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_update_step	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4Stab_update_step_minus	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4_den_ne_zero	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4_magnitude_flat	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4_num_abs_eq_den	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4_poly_identity	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.lr4_unit_inv_eq_conj	B	Ported model theorem about the LR4/Butterworth section. Classical.choice is inherited from the Mathlib instances for the reals that `field_simp`/`nlinarith`/`linear_combination` instantiate; the proof is real polynomial arithmetic with no classical case split of its own.
abras_verified_core_verify.fdn_gain_contraction	B	Ported model theorem evaluating a finite matrix expression over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.fdn_lossless_step_sq	B	Ported model theorem evaluating a finite matrix expression over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.fdn_matvec_energy	B	Ported model theorem evaluating a finite matrix expression over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.fdn_step_contraction	B	Ported model theorem evaluating a finite matrix expression over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.hoa_two_order_energy	B	Ported model theorem evaluating finite sums over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate them, not from classical reasoning in the proof.
abras_verified_core_verify.hoa_zrot_block_energy	B	Ported model theorem evaluating finite sums over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate them, not from classical reasoning in the proof.
abras_verified_core_verify.hoa_zrot_pair_energy	B	Ported model theorem evaluating finite sums over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used to evaluate them, not from classical reasoning in the proof.
abras_verified_core_verify.ozaki_accumulate_bound	B	Ported model theorem bounding finite sums and polynomials. Classical.choice is inherited from the Mathlib ordered/algebraic instances that `norm_num`/`nlinarith` instantiate, not from classical reasoning in the proof.
abras_verified_core_verify.ozaki_accumulate_bound_radius	B	Ported model theorem bounding finite sums and polynomials. Classical.choice is inherited from the Mathlib ordered/algebraic instances that `norm_num`/`nlinarith` instantiate, not from classical reasoning in the proof.
abras_verified_core_verify.ozaki_pool_filter_sound	B	Ported model theorem bounding finite sums and polynomials. Classical.choice is inherited from the Mathlib ordered/algebraic instances that `norm_num`/`nlinarith` instantiate, not from classical reasoning in the proof.
abras_verified_core_verify.ozaki_term_bound	B	Ported model theorem bounding finite sums and polynomials. Classical.choice is inherited from the Mathlib ordered/algebraic instances that `norm_num`/`nlinarith` instantiate, not from classical reasoning in the proof.
abras_verified_core_verify.aca_correction_col_entry	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.aca_correction_col_factor	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.aca_correction_row_entry	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.aca_correction_row_factor	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.aca_pivot_col_zero	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.aca_pivot_row_zero	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.aca_rank_one_exact	B	Ported model theorem checking entrywise matrix identities over `Fin` indices. Classical.choice is inherited from the `Fintype`/`Decidable` instances used for the finite sums, not from classical reasoning in the proof.
abras_verified_core_verify.ozaki_int8_kmax_holds	A
abras_verified_core_verify.ozaki_int8_kmax_tight	A
EOF

if ! python3 - "$PROOF" "$REG" "$PROBE" <<'PY'
import collections
import pathlib
import re
import sys

proof = pathlib.Path(sys.argv[1])
registry_path = pathlib.Path(sys.argv[2])
probe_path = pathlib.Path(sys.argv[3])

REGISTRY = []
for raw in registry_path.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    if len(parts) < 2:
        print(f"BAD REGISTRY LINE (need name<TAB>tier[<TAB>justification]): {raw!r}")
        sys.exit(1)
    name, tier = parts[0].strip(), parts[1].strip()
    justification = parts[2].strip() if len(parts) > 2 else ""
    if tier not in ("A", "B"):
        print(f"BAD TIER {tier!r} for {name}")
        sys.exit(1)
    if tier == "B" and not justification:
        print(f"TIER B WITHOUT JUSTIFICATION: {name}")
        sys.exit(1)
    REGISTRY.append((name, tier, justification))

names = [n for n, _, _ in REGISTRY]
dups = sorted(n for n, c in collections.Counter(names).items() if c > 1)
if dups:
    print("DUPLICATE registry entry(ies): " + ", ".join(dups))
    sys.exit(1)
registry_set = set(names)

# The README states the size of the audited surface: 375 theorems
# (286 Tier A / 89 Tier B).  The registry is its single source of truth,
# so freeze the size here too: deleting a theorem from both its source
# file and the registry would otherwise leave every check green over a
# smaller audited surface.
EXPECTED_TOTAL, EXPECTED_A, EXPECTED_B = 375, 286, 89
by_tier = collections.Counter(tier for _, tier, _ in REGISTRY)
if (len(REGISTRY), by_tier["A"], by_tier["B"]) != (EXPECTED_TOTAL, EXPECTED_A, EXPECTED_B):
    print(f"REGISTRY COUNT MISMATCH: {len(REGISTRY)} theorem(s) "
          f"(Tier A {by_tier['A']}, Tier B {by_tier['B']}); expected "
          f"{EXPECTED_TOTAL} ({EXPECTED_A} Tier A, {EXPECTED_B} Tier B)")
    sys.exit(1)


def strip_comments(src: str) -> str:
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if src.startswith("/-", i):
            depth += 1
            i += 2
            while i < n and depth:
                if src.startswith("/-", i):
                    depth += 1
                    i += 2
                elif src.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if src.startswith("--", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        out.append(src[i])
        i += 1
    return "".join(out)


DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)*(private\s+|protected\s+)?(theorem|lemma)\s+(\S+)")
NS = re.compile(r"^namespace\s+(\S+)\s*$")
SEC = re.compile(r"^section(?:\s+(\S+))?\s*$")
END = re.compile(r"^end(?:\s+(\S+))?\s*$")

files = sorted((proof / "AbrasVerifiedCore" / "Verification").rglob("*.lean"))
if not files:
    print("no verification sources found")
    sys.exit(1)

found = []
private = []
for path in files:
    stack = []
    code = strip_comments(path.read_text(encoding="utf-8"))
    for line in code.splitlines():
        m = NS.match(line)
        if m:
            stack.append(("ns", m.group(1)))
            continue
        m = SEC.match(line)
        if m:
            stack.append(("sec", m.group(1)))
            continue
        m = END.match(line)
        if m:
            name = m.group(1)
            if not stack:
                continue
            if name is None or stack[-1][1] == name:
                stack.pop()
            continue
        m = DECL.match(line)
        if m:
            line_ns = [n for kind, n in stack if kind == "ns" and n]
            full = ".".join(line_ns + [m.group(3)])
            if m.group(1):
                private.append(full)
            else:
                found.append(full)

found_set = set(found)
missing = sorted(found_set - registry_set)
stale = sorted(registry_set - found_set)
bad = False
if private:
    print("PRIVATE/PROTECTED declaration(s) cannot be audited by name:")
    for n in private:
        print("  " + n)
    bad = True
if missing:
    print("UNREGISTERED theorem(s) declared in the sources:")
    for n in missing:
        print("  " + n)
    bad = True
if stale:
    print("STALE registry name(s) with no declaration:")
    for n in stale:
        print("  " + n)
    bad = True
if bad:
    print("result: FAIL (coverage gap)")
    sys.exit(1)

probe = ["import AbrasVerifiedCore", ""]
probe += [f"#print axioms {n}" for n in sorted(names)]
probe_path.write_text("\n".join(probe) + "\n", encoding="utf-8")
print(f"coverage: OK ({len(names)} theorem(s): {by_tier['A']} Tier A, {by_tier['B']} Tier B; sources match the registry exactly)")
PY
then
  note_fail "axiom registry coverage failed"
fi

if [ "$fail" -eq 0 ]; then
  # a14 measured this probe at ~517 s cold vs ~5 s warm; 1800 matches the build/cache bounds.
  if timeout 1800 "$LAKE" env lean "$PROBE" > "$OUT" 2>&1; then
    if python3 - "$OUT" "$REG" <<'PY'
import collections
import re
import sys

out_path, registry_path = sys.argv[1], sys.argv[2]

registry = []
for raw in open(registry_path, encoding="utf-8"):
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("\t")
    name, tier = parts[0].strip(), parts[1].strip()
    justification = parts[2].strip() if len(parts) > 2 else ""
    registry.append((name, tier, justification))
by_name = {n: (t, j) for n, t, j in registry}

BASE = {"propext", "Quot.sound"}
CLASSICAL = {"Classical.choice"}
ALWAYS_FORBIDDEN = {"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"}

line_re = re.compile(
    r"^'(.*)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$"
)

seen = {}
bad_lines = []
pending = None
for raw in open(out_path, encoding="utf-8"):
    line = raw.strip()
    if not line:
        continue
    if line.startswith("warning:") or line.startswith("info:"):
        continue
    # Lean wraps long axiom lists over several lines.  Join the continuation
    # lines before matching, or an added axiom is only ever reported as
    # unparseable output instead of a named violation.
    if pending is not None:
        pending += " " + line
        if line.endswith("]"):
            line, pending = pending, None
        else:
            continue
    elif (line.startswith("'") and "depends on axioms:" in line
          and not line.endswith("]")):
        pending = line
        continue
    m = line_re.match(line)
    if not m:
        bad_lines.append(line)
        continue
    name = m.group(1)
    if name in seen:
        bad_lines.append("duplicate audit line for " + name)
        continue
    ax = m.group(2)
    seen[name] = [] if ax is None else [a.strip() for a in ax.split(",") if a.strip()]

if pending is not None:
    bad_lines.append("unterminated axiom list: " + pending)

bad = False
for line in bad_lines:
    print("UNEXPECTED audit output: " + line)
    bad = True

missing = [n for n, _, _ in registry if n not in seen]
unexpected = sorted(set(seen) - set(by_name))
if missing:
    print("MISSING axiom lines for: " + ", ".join(missing))
    bad = True
if unexpected:
    print("UNEXPECTED audited theorem(s): " + ", ".join(unexpected))
    bad = True

for name, tier, justification in registry:
    axioms = seen.get(name)
    if axioms is None:
        continue
    allowed = BASE | (CLASSICAL if tier == "B" else set())
    for ax in axioms:
        if ax in ALWAYS_FORBIDDEN or ax not in allowed:
            print(f"AXIOM VIOLATION: {name} (Tier {tier}) uses {ax}")
            bad = True
    shown = ", ".join(axioms) if axioms else "none"
    print(f"Tier {tier}  {name}: [{shown}]")

if bad:
    print("result: FAIL (axiom audit)")
    sys.exit(1)
classical_users = [n for n, ax in seen.items() if "Classical.choice" in ax]
print(f"result: OK ({len(seen)} theorem(s); Classical.choice confined to "
      f"{len(classical_users)} allowlisted Tier B theorem(s))")
for n in classical_users:
    print(f"  Tier B allowlist: {n} — {by_name[n][1]}")
PY
    then
      echo "raw #print axioms output:"
      sed 's/^/  /' "$OUT"
    else
      note_fail "axiom audit rejected the development"
    fi
  else
    note_fail "axiom probe did not elaborate"
    tail -30 "$OUT"
  fi
else
  echo "result: SKIPPED (an earlier check failed)"
fi

# ---------------------------------------------------------------------------
# 5. The pre-existing hand-written development gate.
# ---------------------------------------------------------------------------
echo
echo "== 5/5  hand-written development gate =="
# The development pins its own toolchain (lean/lean-toolchain).  CI relies on
# elan's proxy to auto-install it on the first `lake` call; do the same
# explicitly here so a fresh local checkout gets a bounded, named install step
# instead of a silent download inside check_axioms.sh.
if command -v elan >/dev/null 2>&1; then
  ( cd "$HAND" && timeout 900 elan toolchain install "$(cat lean-toolchain)" ) \
    > "$WORK/handwritten-install.log" 2>&1 ||
    note_fail "elan toolchain install failed (see $WORK/handwritten-install.log)"
fi
if ( cd "$HAND" && timeout 1800 ./check_axioms.sh ) > "$WORK/handwritten.log" 2>&1; then
  echo "result: OK (lean/check_axioms.sh exit 0)"
  tail -3 "$WORK/handwritten.log" | sed 's/^/  /'
else
  note_fail "lean/check_axioms.sh failed (see $WORK/handwritten.log)"
  tail -20 "$WORK/handwritten.log"
fi

echo
if [ "$fail" -eq 0 ]; then
  echo "LEAN GATE: PASS"
else
  echo "LEAN GATE: FAIL"
fi
exit "$fail"
