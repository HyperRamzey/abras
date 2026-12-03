#!/usr/bin/env bash
# check-patents.sh — patent-ledger release gate for the abras tree.
#
# Every patent identifier cited in tracked text (Rust comments, README/NOTICE,
# design docs) must have a status row in the ledger block of
# docs/PATENT_CLEAN_MASTERING_SUITE.md:
#
#     <!-- patent-ledger:begin -->
#     | Identifier | Status | Basis |
#     | `US1234567B2` | CLEAR | ... |
#     <!-- patent-ledger:end -->
#
# Status must be exactly BLOCKED, CLEAR or WATCHLIST. The gate fails when a
# cited identifier has no row, when a row is malformed, when a key is entered
# twice with different statuses, or when the ledger is missing/empty (a
# vacuous PASS is a FAIL). It never fetches anything and never opines on
# patent status: the dated ledger is the reviewed authority; this gate only
# keeps the tree from citing an identifier the ledger has not classified.
#
# Identifier normalisation: country prefix + digits, with spaces and thousands
# separators removed and the kind code dropped, so README's `US 5,930,373 A`,
# a source's `US5930373A` and a ledger row `US5930373A` are one key. PCT
# applications keep their `PCT/CCYYYY/NNNNNN` form.
#
# The ledger document itself is scanned only outside its ledger block: the
# block is the authority, not a citation site; prose in the same document is
# still checked. Binary/empty files are skipped, matching the text-citation
# scope of the gate.
#
# Usage:
#   scripts/check-patents.sh [--root DIR] [--files-from FILE] [--doc FILE]
#
#   --root DIR         tree to scan (default: the repo containing this script)
#   --files-from FILE  scan exactly these repo-relative paths, one per line
#                      ("-" = stdin); default: `git ls-files`
#   --doc FILE         ledger document, repo-relative (default:
#                      docs/PATENT_CLEAN_MASTERING_SUITE.md)
#
# Exit: 0 clean, 1 gate failure, 2 usage, missing tool or unreadable ledger.
set -uo pipefail

SELF=scripts/check-patents.sh
DOC_REL=docs/PATENT_CLEAN_MASTERING_SUITE.md
# Country prefixes with citable patent/publication numbers in this tree.
ID_RE='(PCT/[A-Z]{2}[0-9]{4}/[0-9]{6})|((US|EP|JP|CN|AU|WO|KR)[[:space:]]?[0-9][0-9,]{5,}([[:space:]]?[A-Z][0-9]?)?)'

usage() {
    cat <<'USAGE'
Usage:
  scripts/check-patents.sh [--root DIR] [--files-from FILE] [--doc FILE]

  --root DIR         tree to scan (default: the repo containing this script)
  --files-from FILE  scan exactly these repo-relative paths, one per line ("-" = stdin)
  --doc FILE         ledger document, repo-relative (default: docs/PATENT_CLEAN_MASTERING_SUITE.md)
USAGE
}

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 2
FILES_FROM=

while (($#)); do
    case "$1" in
        --root) ROOT=${2:?--root needs a directory}; shift ;;
        --files-from) FILES_FROM=${2:?--files-from needs a file}; shift ;;
        --doc) DOC_REL=${2:?--doc needs a path}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "check-patents: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

ROOT=$(cd -- "$ROOT" && pwd) || { echo "check-patents: bad root" >&2; exit 2; }
DOC_REL=${DOC_REL#./}
case "$DOC_REL" in
    "$ROOT"/*) DOC_REL=${DOC_REL#"$ROOT"/} ;;
esac
DOC=$ROOT/$DOC_REL
if [[ ! -f "$DOC" || ! -r "$DOC" ]]; then
    echo "check-patents: ledger not readable: $DOC_REL" >&2
    exit 2
fi

# ---- identifier normalisation ----------------------------------------------
normalize_id() { # $1=raw citation -> canonical key
    local raw=$1 id country rest digits
    id=${raw^^}
    if [[ "$id" == PCT/* ]]; then
        printf '%s' "$id"
        return
    fi
    id=${id//[ ,]/}
    country=${id:0:2}
    rest=${id:2}
    digits=$(printf '%s\n' "$rest" | grep -oE '^[0-9]+')
    if [[ -z "$digits" ]]; then
        printf '%s' "$id"
    else
        printf '%s%s' "$country" "$digits"
    fi
}

# ---- ledger ----------------------------------------------------------------
FAIL=0
MALFORMED=0
LEDGER_ROWS=0
declare -A STATUS=()
fail() { printf 'FAIL  %s\n' "$*"; FAIL=$((FAIL + 1)); }

BEGIN=$(grep -n -m1 'patent-ledger:begin' "$DOC" | cut -d: -f1)
END=$(grep -n -m1 'patent-ledger:end' "$DOC" | cut -d: -f1)
if [[ -z "$BEGIN" || -z "$END" || "$END" -le "$BEGIN" ]]; then
    fail "$DOC_REL [ledger markers missing or out of order]"
    BEGIN=0
    END=0
else
    while IFS= read -r line; do
        [[ "$line" == '|'* ]] || continue
        IFS='|' read -r -a cells <<< "$line"
        ident_raw=$(printf '%s' "${cells[1]:-}" | grep -oE '`[^`]+`' | head -n1 | tr -d '`')
        [[ -n "$ident_raw" ]] || continue   # header / separator / prose row
        status=$(printf '%s' "${cells[2]:-}" | tr -d ' `' | tr '[:lower:]' '[:upper:]')
        if [[ "$status" != BLOCKED && "$status" != CLEAR && "$status" != WATCHLIST ]]; then
            fail "$DOC_REL [ledger row $ident_raw has status '$status', expected BLOCKED/CLEAR/WATCHLIST]"
            MALFORMED=$((MALFORMED + 1))
            continue
        fi
        key=$(normalize_id "$ident_raw")
        if [[ -n "${STATUS[$key]:-}" && "${STATUS[$key]}" != "$status" ]]; then
            fail "$DOC_REL [ledger key $key: ${STATUS[$key]} vs $status]"
            MALFORMED=$((MALFORMED + 1))
        fi
        STATUS[$key]=$status
        LEDGER_ROWS=$((LEDGER_ROWS + 1))
    done < <(sed -n "$((BEGIN + 1)),$((END - 1))p" "$DOC")
fi
if (( LEDGER_ROWS == 0 )); then
    fail "$DOC_REL [ledger block has no status rows]"
fi

# ---- file list -------------------------------------------------------------
FILES=()
if [[ -n "$FILES_FROM" ]]; then
    if [[ "$FILES_FROM" == - ]]; then
        while IFS= read -r f; do f=${f%$'\r'}; [[ -n "$f" ]] && FILES+=("$f"); done
    else
        [[ -r "$FILES_FROM" ]] || { echo "check-patents: file list not readable: $FILES_FROM" >&2; exit 2; }
        while IFS= read -r f; do f=${f%$'\r'}; [[ -n "$f" ]] && FILES+=("$f"); done < "$FILES_FROM"
    fi
else
    command -v git >/dev/null 2>&1 || { echo "check-patents: git not found and no --files-from" >&2; exit 2; }
    while IFS= read -r f; do FILES+=("$f"); done < <(git -C "$ROOT" ls-files)
fi
((${#FILES[@]})) || { echo "check-patents: empty file list" >&2; exit 2; }

# ---- citation scan ---------------------------------------------------------
SCANNED=0
CITATION_HITS=0
UNIQUE=0
MISSING=0
declare -A SEEN=()

for f in "${FILES[@]}"; do
    f=${f#./}
    case "$f" in
        "$SELF"|target/*|.git/*) continue ;;
    esac
    p=$ROOT/$f
    if [[ ! -f "$p" ]]; then
        fail "$f [missing file]"
        continue
    fi
    if [[ ! -r "$p" ]]; then
        fail "$f [unreadable file]"
        continue
    fi
    grep -Iq . "$p" 2>/dev/null || continue   # binary or empty: not a text citation site
    SCANNED=$((SCANNED + 1))
    while IFS= read -r hl; do
        lineno=${hl%%:*}
        raw=${hl#*:}
        # The ledger block is the authority; skip its rows when the ledger
        # document itself is scanned, but keep checking its prose.
        if [[ "$f" == "$DOC_REL" ]] && (( lineno >= BEGIN && lineno <= END )); then
            continue
        fi
        key=$(normalize_id "$raw")
        CITATION_HITS=$((CITATION_HITS + 1))
        if [[ -z "${SEEN[$key]:-}" ]]; then
            SEEN[$key]="$f:$lineno"
            UNIQUE=$((UNIQUE + 1))
            if [[ -z "${STATUS[$key]:-}" ]]; then
                printf 'FAIL  %s:%s [cited %s, no ledger row]\n' "$f" "$lineno" "$key"
                MISSING=$((MISSING + 1))
                FAIL=$((FAIL + 1))
            fi
        fi
    done < <(grep -noE -- "$ID_RE" "$p" 2>/dev/null)
done

if (( UNIQUE == 0 )); then
    fail "no patent identifiers found; the citation rule would be vacuous"
fi

# ---- summary ---------------------------------------------------------------
BLOCKED=0; CLEAR=0; WATCHLIST=0
for k in "${!STATUS[@]}"; do
    case "${STATUS[$k]}" in
        BLOCKED) BLOCKED=$((BLOCKED + 1)) ;;
        CLEAR) CLEAR=$((CLEAR + 1)) ;;
        WATCHLIST) WATCHLIST=$((WATCHLIST + 1)) ;;
    esac
done

printf 'PATENTS GATE root=%s doc=%s files=%d scanned=%d\n' \
    "$ROOT" "$DOC_REL" "${#FILES[@]}" "$SCANNED"
printf 'LEDGER rows=%d blocked=%d clear=%d watchlist=%d malformed=%d\n' \
    "$LEDGER_ROWS" "$BLOCKED" "$CLEAR" "$WATCHLIST" "$MALFORMED"
printf 'CITED=%d UNIQUE=%d MISSING=%d\n' "$CITATION_HITS" "$UNIQUE" "$MISSING"
printf 'FAIL=%d\n' "$FAIL"
if (( FAIL == 0 )); then
    echo 'RESULT: PASS'
    exit 0
fi
echo 'RESULT: FAIL'
exit 1
