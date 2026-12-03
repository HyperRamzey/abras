#!/usr/bin/env bash
# check-names.sh — P4/P7 brand-and-name gate for the abras tree.
#
# Fails when a banned legacy name survives in a tracked path, a tracked text
# file, a tracked binary fixture, or a release binary. The deny list is the
# refined P4 inventory (target/agent-logs/release/p4-inventory.md §4), not the
# coarser scrub.md list: `\bG6\b` does not match G64/G6P1/G6MF, and `Waves` is
# case-sensitive so "sound waves" prose is not caught.
#
# Nominative third-party names are deliberately NOT banned and therefore need
# no allowlist row: HUTUBS, OpenAIR, HeSuVi, Omniphony, harletty, VST3,
# Dolby Atmos / TrueHD (factual format names), "Pascal et al." in zbc.rs,
# Atmos_Track_01, refuse_unknown_mode.json.
#
# `sm_61` is also deliberately NOT banned: this is a brand/name gate, not an
# architecture gate. NVIDIA Pascal is outside the supported CUDA range (Turing
# `sm_75` and up); that policy is enforced by the capability table in
# crates/abras-core/src/blackwell.rs and its Pascal-claim test, not by a second
# name pattern that would also hit pressure units and citations.
#
# Tolerated checkout path: a release binary built in this checkout can embed the
# literal build path `/mnt/aosp/Projects/g6me` (`env!("CARGO_MANIFEST_DIR")`
# expands to a string literal, so `--remap-path-prefix` cannot rewrite it). Such
# a hit is ALLOWed only when every deny match on the line lies inside that
# literal path followed by `/` or end-of-line and no other deny token remains.
# Every tolerated hit is printed with the literal path (and counted in
# CHECKOUT_ALLOW=), never silently. A foreign path (`/home/x/g6me/...`,
# `/mnt/aosp/Projects/g6me-old/...`) still fails. Binary fixtures stay strict:
# token extraction keeps only the match, so the arm cannot discriminate there.
#
# Usage:
#   scripts/check-names.sh [--strict] [--require-binaries] [--no-binaries]
#                          [--root DIR] [--files-from FILE]
#                          [--allowlist FILE] [--binaries DIR]
#
#   --strict            include lead-owned README.md / AGENTS.md / LICENSE* /
#                       NOTICE (P8 readiness). Default excludes them and
#                       prints LEAD_OWNED_EXCLUDED=<n>.
#   --require-binaries  a missing release binary is a FAIL instead of a loud SKIP.
#   --no-binaries       skip the release-binary scan.
#   --root DIR          tree to scan (default: the repo containing this script).
#   --files-from FILE   scan exactly these repo-relative paths, one per line
#                       ("-" = stdin). P7 runs this on the frozen file list.
#   --allowlist FILE    replace the embedded allowlist. TSV rows:
#                       glob <TAB> ERE <TAB> reason. "glob" is a bash path glob;
#                       a hit is allowed only when its line also matches ERE.
#   --binaries DIR      release binary directory (default <root>/target/release).
#
# Exit: 0 clean, 1 gate failure, 2 usage or missing tool.
# When a release binary that would be scanned is present, `nm`, `strings` and
# `timeout` are required; a missing scanner is exit 2, because an unscanned
# binary reports zero hits and would otherwise look clean.
# Test protocol: run on a temp copy with a planted token, never on a tracked
# source; the script and its allowlist are excluded from their own scan.
set -uo pipefail

SELF=scripts/check-names.sh
# The literal build path this checkout is known by; see the header note. Not a
# general allowlist: only this exact path, only with a path boundary.
TOLERATED_CHECKOUT=/mnt/aosp/Projects/g6me

usage() {
    cat <<'USAGE'
Usage:
  scripts/check-names.sh [--strict] [--require-binaries] [--no-binaries]
                         [--root DIR] [--files-from FILE]
                         [--allowlist FILE] [--binaries DIR]

  --strict            include lead-owned README.md / AGENTS.md / LICENSE* / NOTICE
  --require-binaries  a missing release binary is a FAIL instead of a loud SKIP
  --no-binaries       skip the release-binary scan
  --root DIR          tree to scan (default: the repo containing this script)
  --files-from FILE   scan exactly these repo-relative paths, one per line ("-" = stdin)
  --allowlist FILE    replace the embedded allowlist (glob <TAB> ERE <TAB> reason)
  --binaries DIR      release binary directory (default <root>/target/release)
USAGE
}

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 2
STRICT=0
REQUIRE_BINARIES=0
DO_BINARIES=1
FILES_FROM=
ALLOW_FILE=
BINARIES=

while (($#)); do
    case "$1" in
        --strict) STRICT=1 ;;
        --require-binaries) REQUIRE_BINARIES=1 ;;
        --no-binaries) DO_BINARIES=0 ;;
        --root) ROOT=${2:?--root needs a directory}; shift ;;
        --files-from) FILES_FROM=${2:?--files-from needs a file}; shift ;;
        --allowlist) ALLOW_FILE=${2:?--allowlist needs a file}; shift ;;
        --binaries) BINARIES=${2:?--binaries needs a directory}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "check-names: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

ROOT=$(cd -- "$ROOT" && pwd) || { echo "check-names: bad root" >&2; exit 2; }
BINARIES=${BINARIES:-$ROOT/target/release}

# ---- deny list (P4 inventory §4) -------------------------------------------
DENY_CS=(
    'CMatrixEncoderEfxMod'
    'G6_Media_Encoder'
    'KSUSBAPO'
    'Sound Blaster'
    'G6P1'
    'G6MF'
    'G6MB'
    'G6\+'
    '\bG6\b'
    'Creative'
    'Smyth'
    'Realiser'
    '\bWaves\b'
    'g6-re'
    'SBX'
)
DENY_CI=( 'g6ct' 'g6me' )
CS_RE=$(IFS='|'; printf '%s' "${DENY_CS[*]}")
CI_RE=$(IFS='|'; printf '%s' "${DENY_CI[*]}")
ENV_RE='G6ME_[A-Z0-9_]+'

# ---- allowlist --------------------------------------------------------------
AG=(); AR=(); AW=()
if [[ -n "$ALLOW_FILE" ]]; then
    [[ -r "$ALLOW_FILE" ]] || { echo "check-names: allowlist not readable: $ALLOW_FILE" >&2; exit 2; }
    while IFS=$'\t' read -r g r w; do
        [[ -z "${g:-}" || "$g" == \#* ]] && continue
        AG+=("$g"); AR+=("$r"); AW+=("${w:-allowed}")
    done < "$ALLOW_FILE"
else
    # Embedded lead-owned defaults; pass --allowlist to replace this table.
    AG+=('NOTICE');      AR+=('Creative Commons');                    AW+=('CC BY 4.0 attribution (HUTUBS)')
fi

allow_match() { # path line -> reason on stdout, rc 0 if allowed
    local path=$1 line=$2 i
    (( ${#AG[@]} )) || return 1
    for i in "${!AG[@]}"; do
        # shellcheck disable=SC2053 # unquoted RHS is the glob
        if [[ "$path" == ${AG[$i]} ]] && printf '%s\n' "$line" | grep -qE -- "${AR[$i]}"; then
            printf '%s' "${AW[$i]}"
            return 0
        fi
    done
    return 1
}

classify() { # line -> first matching deny pattern (most specific order)
    local line=$1 p
    for p in "${DENY_CS[@]}"; do
        printf '%s\n' "$line" | grep -qE -- "$p" && { printf '%s' "$p"; return; }
    done
    for p in "${DENY_CI[@]}"; do
        printf '%s\n' "$line" | grep -qiE -- "$p" && { printf '%s' "$p"; return; }
    done
    printf '?'
}

# A line is tolerated only when stripping every occurrence of the literal
# checkout path (followed by `/` or end-of-line, so `g6me-old` is untouched)
# removes all deny matches. A line that did not contain the literal, or that
# still matches any deny pattern afterwards, is not tolerated.
tolerate_checkout() { # line -> rc 0 if only the tolerated checkout path matched
    local line=$1 stripped
    stripped=$(printf '%s\n' "$line" | sed -E "s#${TOLERATED_CHECKOUT}(/|\$)#\\1#g")
    [[ "$stripped" != "$line" ]] || return 1
    printf '%s\n' "$stripped" | grep -qE -- "$CS_RE" && return 1
    printf '%s\n' "$stripped" | grep -qiE -- "$CI_RE" && return 1
    return 0
}

# ---- file list --------------------------------------------------------------
FILES=()
if [[ -n "$FILES_FROM" ]]; then
    if [[ "$FILES_FROM" == - ]]; then
        while IFS= read -r f; do f=${f%$'\r'}; [[ -n "$f" ]] && FILES+=("$f"); done
    else
        [[ -r "$FILES_FROM" ]] || { echo "check-names: file list not readable: $FILES_FROM" >&2; exit 2; }
        while IFS= read -r f; do f=${f%$'\r'}; [[ -n "$f" ]] && FILES+=("$f"); done < "$FILES_FROM"
    fi
else
    command -v git >/dev/null 2>&1 || { echo "check-names: git not found and no --files-from" >&2; exit 2; }
    while IFS= read -r f; do FILES+=("$f"); done < <(git -C "$ROOT" ls-files)
fi
((${#FILES[@]})) || { echo "check-names: empty file list" >&2; exit 2; }

# Strip a leading ./, then split into the content-scan set (lead-owned filter,
# self-exclusion) and the path gate set (everything).
SCAN=(); LEAD_EXCLUDED=0
for f in "${FILES[@]}"; do
    f=${f#./}
    case "$f" in
        "$SELF"|scripts/check-names.allow) continue ;;
    esac
    if [[ -n "$ALLOW_FILE" && ( "$f" == "$ALLOW_FILE" || "$ROOT/$f" == "$ALLOW_FILE" ) ]]; then continue; fi
    case "$f" in
        README.md|AGENTS.md|LICENSE|LICENSE-*|NOTICE|docs/*|target/agent-logs/*)
            if (( ! STRICT )); then LEAD_EXCLUDED=$((LEAD_EXCLUDED + 1)); continue; fi ;;
    esac
    SCAN+=("$f")
done

FAIL=0; ALLOWED=0; PATH_HITS=0; ENV_HITS=0; BINFIX_HITS=0; BIN_HITS=0
CHECKOUT_ALLOW=0
declare -A PCOUNT=()
bump() { local k=$1; PCOUNT[$k]=$(( ${PCOUNT[$k]:-0} + 1 )); }

# Classify one raw release-binary hit line; tolerated checkout paths are printed
# and counted, anything else is a FAIL. Reads hit lines from stdin.
scan_binary_hits() { # name kind
    local name=$1 kind=$2 line pat
    while IFS= read -r line; do
        if tolerate_checkout "$line"; then
            printf 'ALLOW %s [%s: tolerated checkout path %s] %s\n' \
                "$name" "$kind" "$TOLERATED_CHECKOUT" "$line"
            ALLOWED=$((ALLOWED + 1)); CHECKOUT_ALLOW=$((CHECKOUT_ALLOW + 1))
        else
            pat=$(classify "$line")
            printf 'FAIL  %s [%s: %s] %s\n' "$name" "$kind" "$pat" "$line"
            BIN_HITS=$((BIN_HITS + 1)); FAIL=$((FAIL + 1)); bump 'binary:g6me|g6ct'
        fi
    done
}

printf 'NAMES GATE root=%s files=%d scan=%d strict=%d\n' "$ROOT" "${#FILES[@]}" "${#SCAN[@]}" "$STRICT"

# ---- 1. path gate -----------------------------------------------------------
for f in "${FILES[@]}"; do
    f=${f#./}
    # Lead-owned working records keep their archival names; the strict mode
    # scans them like any source file.
    if (( ! STRICT )); then
        case "$f" in
            README.md|AGENTS.md|LICENSE|LICENSE-*|NOTICE|docs/*|target/agent-logs/*) continue ;;
        esac
    fi
    if printf '%s\n' "$f" | grep -Eiq 'g6me|g6ct'; then
        printf 'FAIL  %s [legacy path component]\n' "$f"
        PATH_HITS=$((PATH_HITS + 1)); FAIL=$((FAIL + 1))
    fi
done

# ---- 2/3. content gate + env gate ------------------------------------------
for f in "${SCAN[@]}"; do
    p=$ROOT/$f
    if [[ ! -f "$p" ]]; then
        printf 'FAIL  %s [missing file]\n' "$f"
        FAIL=$((FAIL + 1)); continue
    fi
    # An unreadable file makes every grep come back empty, which looks exactly
    # like a clean scan; a file the gate cannot read is a failure, not a skip.
    if [[ ! -r "$p" ]]; then
        printf 'FAIL  %s [unreadable file]\n' "$f"
        FAIL=$((FAIL + 1)); continue
    fi
    # Both passes may hit the same line; key on the line number to avoid
    # double-counting a line that matches a case-sensitive and a -i pattern.
    while IFS= read -r hl; do
        lineno=${hl%%:*}
        line=${hl#*:}
        if [[ "$f" =~ ^(crates|scripts|packaging|\.github)/ ]] \
            && printf '%s\n' "$line" | grep -qE -- "$ENV_RE"; then
            printf 'FAIL  %s:%s [G6ME_ env lookup] %s\n' "$f" "$lineno" "$line"
            ENV_HITS=$((ENV_HITS + 1)); FAIL=$((FAIL + 1)); bump "$ENV_RE"
            continue
        fi
        pat=$(classify "$line")
        if why=$(allow_match "$f" "$line"); then
            printf 'ALLOW %s:%s [%s] %s\n' "$f" "$lineno" "$pat" "${why:-allowed}"
            ALLOWED=$((ALLOWED + 1))
        elif tolerate_checkout "$line"; then
            printf 'ALLOW %s:%s [tolerated checkout path %s] %s\n' \
                "$f" "$lineno" "$TOLERATED_CHECKOUT" "$line"
            ALLOWED=$((ALLOWED + 1)); CHECKOUT_ALLOW=$((CHECKOUT_ALLOW + 1))
        else
            printf 'FAIL  %s:%s [%s] %s\n' "$f" "$lineno" "$pat" "$line"
            FAIL=$((FAIL + 1)); bump "$pat"
        fi
    done < <({ grep -nI -E -- "$CS_RE" "$p" 2>/dev/null; grep -niI -E -- "$CI_RE" "$p" 2>/dev/null; } | sort -t: -k1,1n -u)
done

# ---- 4. binary fixture pass (renamed magics cannot survive in .bin files) ---
for f in "${SCAN[@]}"; do
    p=$ROOT/$f
    [[ -f "$p" ]] || continue
    grep -Iq . "$p" 2>/dev/null && continue   # text: already covered above
    hits=$(grep -aoE 'G6MF|G6MB|G6P1|g6me|g6ct' "$p" 2>/dev/null | sort | uniq -c)
    [[ -n "$hits" ]] || continue
    while read -r n tok; do
        printf 'FAIL  %s [binary fixture token %s x%s]\n' "$f" "$tok" "$n"
        BINFIX_HITS=$((BINFIX_HITS + 1)); FAIL=$((FAIL + 1)); bump "$tok"
    done <<< "$hits"
done

# ---- 5. release binary gate -------------------------------------------------
if (( ! DO_BINARIES )); then
    printf 'SKIP  release binaries (--no-binaries)\n'
else
    shopt -s nullglob
    BIN_LIST=( "$BINARIES/abras" "$BINARIES/abras-scan" "$BINARIES/abras-mcp" "$BINARIES/abras-gui" "$BINARIES"/libabras*.so* )
    shopt -u nullglob
    # A missing scanner would make every count come back empty, which looks
    # exactly like a clean binary. Require the tools whenever a binary that
    # would be scanned is present; absent binaries stay a loud SKIP.
    present=0
    for b in "${BIN_LIST[@]}"; do
        if [[ -f "$b" ]]; then present=1; break; fi
    done
    if (( present )); then
        for t in nm strings timeout; do
            command -v "$t" >/dev/null 2>&1 ||
                { echo "check-names: required tool not found: $t (release-binary scan)" >&2; exit 2; }
        done
    fi
    for b in "${BIN_LIST[@]}"; do
        name=${b#"$BINARIES"/}
        if [[ ! -f "$b" ]]; then
            if (( REQUIRE_BINARIES )); then
                printf 'FAIL  %s [missing release binary]\n' "$name"
                FAIL=$((FAIL + 1))
            else
                printf 'SKIP  %s [release binary absent; --require-binaries makes this a FAIL]\n' "$name"
            fi
            continue
        fi
        nm_hits=$(timeout 120 nm -g --defined-only "$b" 2>/dev/null | grep -Eic 'g6me|g6ct')
        str_hits=$(timeout 240 strings -a "$b" 2>/dev/null | grep -Eic 'g6me|g6ct')
        printf 'CHECK %s nm=%s strings=%s\n' "$name" "$nm_hits" "$str_hits"
        if (( nm_hits > 0 )); then
            scan_binary_hits "$name" nm \
                < <(timeout 120 nm -g --defined-only "$b" 2>/dev/null | grep -Ei 'g6me|g6ct')
        fi
        if (( str_hits > 0 )); then
            scan_binary_hits "$name" strings \
                < <(timeout 240 strings -a "$b" 2>/dev/null | grep -Ei 'g6me|g6ct')
        fi
    done
fi

# ---- summary ----------------------------------------------------------------
echo '--- summary ---'
for p in "${DENY_CS[@]}" "${DENY_CI[@]}" "$ENV_RE"; do
    printf '  %-24s %s\n' "$p" "${PCOUNT[$p]:-0}"
done
printf 'PATH_HITS=%d ENV_HITS=%d BINARY_FIXTURE_HITS=%d RELEASE_BINARY_HITS=%d\n' \
    "$PATH_HITS" "$ENV_HITS" "$BINFIX_HITS" "$BIN_HITS"
printf 'FAIL=%d ALLOW=%d LEAD_OWNED_EXCLUDED=%d\n' "$FAIL" "$ALLOWED" "$LEAD_EXCLUDED"
printf 'TOLERATED_CHECKOUT=%s CHECKOUT_ALLOW=%d\n' "$TOLERATED_CHECKOUT" "$CHECKOUT_ALLOW"
if (( FAIL == 0 )); then
    echo 'RESULT: PASS'
    exit 0
fi
echo 'RESULT: FAIL'
exit 1
