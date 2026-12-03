#!/usr/bin/env bash
# ABRAS Plus golden gate — tracked and reproducible from a clean checkout.
#
# Everything this gate reads is tracked: this script, the input generator
# `scripts/plus_golden_inputs.py`, and the baseline
# `crates/abras-core/tests/fixtures/plus-golden.sha256`. It never reads the
# repository `target/` directory. The build and work caches default to
# ${TMPDIR:-/tmp}/abras-plus-golden-cache and can be moved with
# ABRAS_GOLDEN_CACHE, CARGO_TARGET_DIR and --work.
#
# The number that is pinned is `report.sha256` from `abras --sha256 --json`:
# the SHA-256 of the rendered f64 sample stream handed to the encoder. It is
# container-independent, so a WAV and a FLAC of one render share it, and it is
# exact — two runs are bit-identical iff their digests are equal.
#
# Modes (default --check):
#   --check        generate the fixtures, render the matrix twice (run1 must
#                  equal run2), compare run1 against the tracked baseline, and
#                  prove a one-byte input perturbation changes the hash.
#   --capture      re-pin the baseline from one render. Only on a frozen tree;
#                  refuses when any ABRAS_SABOTAGE_* switch is exported.
#   --sabotage     only the input-perturbation red leg.
#   --unit-switch  add the pinned-vector unit-test legs: green without the
#                  switch, red with ABRAS_SABOTAGE_PLUS_GOLDEN=1.
#   --bin PATH     use an existing `abras` binary (must be executable).
#   --work DIR     work directory (default: <cache>/work).
#
# The full gate, as wired at freeze:
#   scripts/plus-golden.sh --check --unit-switch
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE="$REPO_ROOT/crates/abras-core/tests/fixtures/plus-golden.sha256"
GENERATOR="$REPO_ROOT/scripts/plus_golden_inputs.py"

MODE=check
UNIT=0
BIN=""
WORK=""

die() { echo "plus-golden: $*" >&2; exit 1; }

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit "${1:-2}"; }

while (($#)); do
    case "$1" in
        --check) MODE=check; shift ;;
        --capture) MODE=capture; shift ;;
        --sabotage) MODE=sabotage; shift ;;
        --unit-switch) UNIT=1; shift ;;
        --bin) BIN="${2:?--bin needs a path}"; shift 2 ;;
        --work) WORK="${2:?--work needs a directory}"; shift 2 ;;
        -h|--help) usage 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

CACHE="${ABRAS_GOLDEN_CACHE:-${TMPDIR:-/tmp}/abras-plus-golden-cache}"
CARGO_DIR="${CARGO_TARGET_DIR:-$CACHE/cargo}"
WORK="${WORK:-$CACHE/work}"
mkdir -p "$CACHE" "$WORK" "$CARGO_DIR"
CARGO_DIR="$(cd -- "$CARGO_DIR" && pwd)"
WORK="$(cd -- "$WORK" && pwd)"

command -v jq >/dev/null || die "jq is required"
command -v python3 >/dev/null || die "python3 is required"
[[ -f "$GENERATOR" ]] || die "missing tracked generator: $GENERATOR"

resolve_bin() {
    if [[ -n "$BIN" ]]; then
        BIN="$(cd -- "$(dirname -- "$BIN")" && pwd)/$(basename -- "$BIN")"
        [[ -x "$BIN" ]] || die "binary not executable: $BIN"
        return
    fi
    echo "building abras (CARGO_TARGET_DIR=$CARGO_DIR)" >&2
    ( cd "$REPO_ROOT" && CARGO_TARGET_DIR="$CARGO_DIR" \
        timeout 3600 cargo build --release -p abras-cli --bin abras ) \
        > "$WORK/build.log" 2>&1 \
        || die "build failed; see $WORK/build.log"
    BIN="$CARGO_DIR/release/abras"
    [[ -x "$BIN" ]] || die "expected binary at $BIN"
}

generate_inputs() {
    rm -rf "$WORK/gen"
    mkdir -p "$WORK/gen"
    python3 -I "$GENERATOR" "$WORK/gen" > /dev/null \
        || die "input generation failed"
    [[ -f "$WORK/gen/input_stereo.wav" && -f "$WORK/gen/input_7_1.wav" ]] \
        || die "generator did not write both fixtures"
    IN_STEREO_SHA="$(sha256sum "$WORK/gen/input_stereo.wav" | cut -d' ' -f1)"
    IN_7_1_SHA="$(sha256sum "$WORK/gen/input_7_1.wav" | cut -d' ' -f1)"
    export IN_STEREO_SHA IN_7_1_SHA
}

render() { # label physics input outdir
    local label="$1" physics="$2" input="$3" outdir="$4"
    mkdir -p "$outdir/$label"
    timeout 900 "$BIN" --mode plus --plus-physics "$physics" --format wav \
        --depth f32 --threads 1 --block 4096 --queue 16 --sha256 --json \
        --quiet --force -o "$outdir/$label" "$input" \
        > "$outdir/$label.jsonl" 2> "$outdir/$label.err" \
        || { cat "$outdir/$label.err" >&2; die "render failed: $label"; }
    local hash
    hash="$(jq -r 'select(.report != null) | .report.sha256 // empty' \
        "$outdir/$label.jsonl" | tail -1)"
    [[ -n "$hash" ]] || { cat "$outdir/$label.jsonl" >&2; die "no report.sha256 for $label"; }
    printf '%s\t%s\n' "$label" "$hash"
}

run_matrix() { # outdir
    local out="$1"
    render plus-stereo brown-duda "$WORK/gen/input_stereo.wav" "$out"
    render plus-7_1 brown-duda "$WORK/gen/input_7_1.wav" "$out"
    render plus-3d-physics-7_1 hankel-magls "$WORK/gen/input_7_1.wav" "$out"
}

baseline_value() { # label -> sample-stream hash (empty when absent)
    awk -v label="$1" '$1 !~ /^#/ && $2 == label { print $1 }' "$BASELINE"
}

baseline_input() { # fixture name -> pinned input hash (empty when absent)
    awk -v name="$1" '$1 == "#" && $2 == "input" && $3 == name { print $4 }' "$BASELINE"
}

require_baseline() {
    [[ -f "$BASELINE" ]] || die \
        "missing tracked baseline $BASELINE; run --capture on a frozen tree (a missing baseline is a hard failure, never a skip)"
    local want
    want="$(baseline_input input_stereo.wav)"
    [[ "$IN_STEREO_SHA" == "$want" ]] || die \
        "input_stereo.wav drifted from the baseline (got $IN_STEREO_SHA, want ${want:-<none>})"
    want="$(baseline_input input_7_1.wav)"
    [[ "$IN_7_1_SHA" == "$want" ]] || die \
        "input_7_1.wav drifted from the baseline (got $IN_7_1_SHA, want ${want:-<none>})"
}

capture() {
    if env | grep -q '^ABRAS_SABOTAGE_'; then
        die "refusing to capture with an ABRAS_SABOTAGE_* switch exported"
    fi
    # Render first, then replace the tracked baseline with one rename: a failed
    # render must leave the old baseline intact, never a truncated header. The
    # temp file sits beside the baseline so the final mv is a same-filesystem
    # rename; the EXIT trap removes it on any failure path.
    local tmp
    command -v mktemp >/dev/null || die "mktemp is required for --capture"
    tmp="$(mktemp "$BASELINE.tmp.XXXXXX")" || die "cannot create a temp baseline beside $BASELINE"
    trap 'rm -f -- "$tmp"' EXIT
    {
        printf '# ABRAS Plus sample-stream SHA-256 baseline\n'
        printf '# captured_utc  %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf '# binary_sha256  %s\n' "$(sha256sum "$BIN" | cut -d' ' -f1)"
        printf '# git_head  %s\n' "$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
        printf '# input  input_stereo.wav  %s\n' "$IN_STEREO_SHA"
        printf '# input  input_7_1.wav  %s\n' "$IN_7_1_SHA"
    } > "$tmp"
    run_matrix "$WORK/run1" > "$WORK/capture.tsv"
    while IFS=$'\t' read -r label hash; do
        printf '%s  %s\n' "$hash" "$label" >> "$tmp"
    done < "$WORK/capture.tsv"
    mv -f "$tmp" "$BASELINE"
    trap - EXIT
    echo "BASELINE=$BASELINE"
}

check() {
    require_baseline
    run_matrix "$WORK/run1" > "$WORK/run1.tsv"
    run_matrix "$WORK/run2" > "$WORK/run2.tsv"
    diff -u "$WORK/run1.tsv" "$WORK/run2.tsv" > "$WORK/determinism.diff" \
        || die "run1 and run2 differ; the render is not deterministic (see $WORK/determinism.diff)"
    local fail=0 label hash want
    while IFS=$'\t' read -r label hash; do
        want="$(baseline_value "$label")"
        [[ -n "$want" ]] || die "baseline has no entry for $label"
        if [[ "$hash" == "$want" ]]; then
            printf 'OK   %s  %s\n' "$label" "$hash"
        else
            printf 'FAIL %s  got %s  want %s\n' "$label" "$hash" "$want" >&2
            fail=1
        fi
    done < "$WORK/run1.tsv"
    [[ "$fail" -eq 0 ]] || die "golden mismatch against $BASELINE"
}

sabotage() {
    local src="$WORK/gen/input_stereo.wav" dst="$WORK/gen/input_stereo_sabotaged.wav"
    python3 -I - "$src" "$dst" <<'PY'
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
b = bytearray(open(src, "rb").read())
assert b[:4] == b"RIFF" and b[8:12] == b"WAVE"
pos, data_off = 12, None
while pos + 8 <= len(b):
    cid = bytes(b[pos:pos + 4])
    size = struct.unpack("<I", b[pos + 4:pos + 8])[0]
    if cid == b"data":
        data_off = pos + 8
        break
    pos += 8 + size + (size & 1)
assert data_off is not None, "no data chunk"
# Flip the least-significant mantissa bit of one f32 sample (frame 1000, left).
off = data_off + 4 * 1000
b[off] ^= 1
open(dst, "wb").write(bytes(b))
PY
    local got want
    got="$(render plus-stereo-sabotaged brown-duda "$dst" "$WORK/sabotage" | cut -f2)"
    want="$(baseline_value plus-stereo)"
    [[ -n "$want" ]] || die "baseline has no plus-stereo entry"
    [[ "$got" != "$want" ]] || die \
        "a one-byte input perturbation did NOT change the sample hash; the gate does not discriminate"
    echo "SABOTAGE PASS: plus-stereo $want -> $got under a one-byte input perturbation"
}

unit_switch() {
    echo "unit-switch legs (CARGO_TARGET_DIR=$CARGO_DIR)" >&2
    local rc
    if ( cd "$REPO_ROOT" && CARGO_TARGET_DIR="$CARGO_DIR" \
        timeout 1800 cargo test --release -p abras-core --lib \
        plus_stereo_path_matches_the_pinned_golden_vector ) \
        > "$WORK/unit-green.log" 2>&1; then
        :
    else
        tail -40 "$WORK/unit-green.log" >&2
        die "pinned-vector unit test failed without the sabotage switch"
    fi
    set +e
    ( cd "$REPO_ROOT" && CARGO_TARGET_DIR="$CARGO_DIR" ABRAS_SABOTAGE_PLUS_GOLDEN=1 \
        timeout 1800 cargo test --release -p abras-core --lib \
        plus_stereo_path_matches_the_pinned_golden_vector ) \
        > "$WORK/unit-red.log" 2>&1
    rc=$?
    set -e
    [[ "$rc" -ne 0 ]] || die \
        "ABRAS_SABOTAGE_PLUS_GOLDEN=1 did not turn the pinned-vector test red"
    echo "UNIT_SWITCH PASS: green passes; ABRAS_SABOTAGE_PLUS_GOLDEN=1 turns it red"
}

resolve_bin
generate_inputs
case "$MODE" in
    capture) capture ;;
    check) require_baseline; check; sabotage ;;
    sabotage) require_baseline; sabotage ;;
esac
if [[ "$UNIT" -eq 1 ]]; then
    unit_switch
fi
echo "PLUS_GOLDEN PASS: mode=$MODE baseline=$BASELINE"
