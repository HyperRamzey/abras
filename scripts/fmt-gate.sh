#!/usr/bin/env bash
# fmt-gate.sh — style_edition = "2027" formatting gate for this tree.
#
# Why this exists: on the `edition = "future"` workspace cargo-fmt aborts before
# checking any file:
#
#   failed to interpret `cargo metadata`'s json: unknown variant `future`,
#   expected one of `2015`, `2018`, `2021`, `2024`, `2027`, `2030`
#
# Direct rustfmt has no such problem: it still discovers rustfmt.toml and applies
# `style_edition = "2027"`; `--edition 2024` is only the parse edition (rustfmt has
# no `future` CLI edition), and every file parses under it.
#
# What it checks: `git ls-files '*.rs'`, one `rustfmt --check` per file with
# `--skip-children`, so each file is checked exactly once. Files reached only
# through a `#[rustfmt::skip] mod ...;` declaration are excluded from the file
# list below; as of 2026-12-05 no such declaration remains (the former
# `crates/abras-core/src/scan/tests.rs` opt-out was removed and the file
# formatted), so a green run reports 0 skipped. The mechanism stays for any
# future explicit opt-out.
#
# Exit codes: 0 clean, 1 formatting diffs (per-file list printed), 2 tool or
# parse error. Check-only: this script never writes a file.
#
# Usage: scripts/fmt-gate.sh [-v]
set -u -o pipefail

ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || {
    echo "fmt-gate: not inside a git repository" >&2
    exit 2
}
cd "$ROOT" || exit 2
CONFIG="$ROOT/rustfmt.toml"
if [ ! -f "$CONFIG" ]; then
    echo "fmt-gate: missing $CONFIG" >&2
    exit 2
fi
RUSTFMT=${RUSTFMT:-rustfmt}
if ! command -v "$RUSTFMT" >/dev/null 2>&1; then
    echo "fmt-gate: $RUSTFMT not found" >&2
    exit 2
fi

verbose=0
for arg in "$@"; do
    case "$arg" in
        -v | --verbose) verbose=1 ;;
        -h | --help) sed -n '2,30p' "$0"; exit 0 ;;
        *)
            echo "fmt-gate: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done
if [ "$verbose" = 1 ]; then
    "$RUSTFMT" --version >&2
    echo "fmt-gate: root=$ROOT config=$CONFIG" >&2
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/fmt-gate.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT
diffs="$work/diffs"   # path <TAB> hunks <TAB> added <TAB> removed
errors="$work/errors" # one block per file whose rustfmt run failed to produce a diff
: >"$diffs"
: >"$errors"

# Emit "C<TAB>path" for files to check and "S<TAB>path<TAB>declared-at" for files
# that are the target of a `#[rustfmt::skip] mod name;` declaration.
file_list() {
    git ls-files -z -- '*.rs' | python3 -c '
import os
import re
import sys

files = [p.decode() for p in sys.stdin.buffer.read().split(b"\0") if p]
fileset = set(files)
skip_re = re.compile(r"^\s*#\[rustfmt::skip\]\s*$")
inline_re = re.compile(
    r"^\s*#\[rustfmt::skip\]\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_]\w*)\s*;\s*$"
)
mod_re = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_]\w*)\s*;\s*$")
path_re = re.compile(r"^\s*#\[path\s*=\s*\"([^\"]+)\"\s*\]\s*$")


def is_target_root(p):
    base = os.path.basename(p)
    if base in ("lib.rs", "main.rs", "mod.rs", "build.rs"):
        return True
    parts = p.split("/")
    if any(x in ("tests", "benches", "examples") for x in parts[:-1]):
        return True
    return "bin" in parts[:-1]


skipped = {}
for f in files:
    try:
        with open(f, encoding="utf-8", errors="replace") as fh:
            text = fh.read().splitlines()
    except OSError:
        continue
    for i, line in enumerate(text):
        name = None
        declared_path = None
        m = inline_re.match(line)
        if m:
            name = m.group(1)
        elif skip_re.match(line):
            j = i + 1
            while j < len(text) and j <= i + 20:
                s = text[j]
                if not s.strip() or s.lstrip().startswith("//"):
                    j += 1
                    continue
                pm = path_re.match(s)
                if pm:
                    declared_path = pm.group(1)
                    j += 1
                    continue
                if s.lstrip().startswith("#["):
                    j += 1
                    continue
                break
            if j < len(text):
                mm = mod_re.match(text[j])
                if mm:
                    name = mm.group(1)
        if not name:
            continue
        d = os.path.dirname(f)
        if declared_path:
            cands = [os.path.normpath(os.path.join(d, declared_path))]
        else:
            base = d if is_target_root(f) else os.path.join(
                d, os.path.splitext(os.path.basename(f))[0]
            )
            cands = [
                os.path.normpath(os.path.join(base, name + ".rs")),
                os.path.normpath(os.path.join(base, name, "mod.rs")),
            ]
        for c in cands:
            if c in fileset:
                skipped[c] = "%s:%d" % (f, i + 1)
for f in files:
    if f in skipped:
        print("S\t%s\t%s" % (f, skipped[f]))
    else:
        print("C\t%s" % f)
'
}

check_files=()
skip_count=0
while IFS=$'\t' read -r tag path origin; do
    case "$tag" in
        C) check_files+=("$path") ;;
        S)
            skip_count=$((skip_count + 1))
            if [ "$verbose" = 1 ]; then
                echo "fmt-gate: skip $path (declared at $origin)" >&2
            fi
            ;;
    esac
done < <(file_list)

checked=${#check_files[@]}
diff_count=0
error_count=0
start=$SECONDS

for f in "${check_files[@]}"; do
    out=$("$RUSTFMT" --check --unstable-features --skip-children \
        --config-path "$CONFIG" --edition 2024 --color never "$f" 2>&1)
    rc=$?
    if [ "$rc" -eq 0 ]; then
        continue
    fi
    if printf '%s\n' "$out" | grep -q '^Diff in '; then
        hunks=$(printf '%s\n' "$out" | grep -c '^Diff in ' || true)
        added=$(printf '%s\n' "$out" | grep -c '^+' || true)
        removed=$(printf '%s\n' "$out" | grep -c '^-' || true)
        printf '%s\t%s\t%s\t%s\n' "$f" "$hunks" "$added" "$removed" >>"$diffs"
        diff_count=$((diff_count + 1))
    else
        {
            printf '===== %s (rustfmt rc=%s)\n' "$f" "$rc"
            printf '%s\n' "$out"
        } >>"$errors"
        error_count=$((error_count + 1))
    fi
done

elapsed=$((SECONDS - start))

if [ "$error_count" -gt 0 ]; then
    echo "fmt-gate: ERROR — $error_count file(s) could not be checked" >&2
    cat "$errors" >&2
    exit 2
fi

if [ "$diff_count" -gt 0 ]; then
    echo "fmt-gate: FAIL — $diff_count file(s) need style_edition 2027 formatting" >&2
    total_hunks=0
    total_added=0
    total_removed=0
    while IFS=$'\t' read -r path hunks added removed; do
        printf '  %s  (%s hunk(s), +%s/-%s)\n' "$path" "$hunks" "$added" "$removed" >&2
        total_hunks=$((total_hunks + hunks))
        total_added=$((total_added + added))
        total_removed=$((total_removed + removed))
    done <"$diffs"
    echo "fmt-gate: $diff_count file(s), $total_hunks hunk(s), +$total_added/-$total_removed" >&2
    if [ "$skip_count" -gt 0 ]; then
        echo "fmt-gate: $skip_count file(s) skipped via #[rustfmt::skip]" >&2
    fi
    exit 1
fi

echo "fmt-gate: OK — $checked file(s) checked, $skip_count skipped, ${elapsed}s"
exit 0
