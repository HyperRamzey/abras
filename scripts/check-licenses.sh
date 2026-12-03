#!/usr/bin/env bash
# check-licenses.sh — P6/P7 license gate for the abras tree.
#
# Source mode (default), two rules:
#   L1  Every workspace member in the root workspace and in the
#       crates/abras-verified-core workspace resolves to AGPL-3.0-only via
#       `cargo metadata`. A missing license field is a FAIL (the
#       abras-verified-core manifest was still missing it at the P6 audit).
#   L2  No first-party stale MIT claim survives. Every `MIT` word in a tracked
#       text file is a FAIL unless an allowlist row matches both the path glob
#       and the line. The embedded table allows only third-party notices
#       (Colorless-FDN, VST 3 SDK, abi_stable, AutoEq) and dependency-license
#       records (miniz_oxide). The four known stale sites are found by content, not by
#       line number: bridge_api/README.md, abras-bridge/src/lib.rs,
#       abras-relay-protocol/src/lib.rs, and sofa.rs (the generated-SOFA
#       metadata plus its two pinned assertions).
#   A path in the scanned list that no longer exists on disk is a FAIL, never a
#   silent skip: a frozen P7 file list must not shrink quietly.
#
# Artefact mode: `--artifacts DIR` lists every AppImage / tarball / zip in DIR
# and requires LICENSE, NOTICE, LICENSE-COMMERCIAL.md,
# LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md and THIRD_PARTY_NOTICES.md inside
# each, and rejects working records or secret material by member name
# (AGENTS.md, .env, id_*, key and certificate files). AppImage inspection uses
# the type-2 squashfs offset and `unsquashfs -l`; the AppImage is never run.
#
# Usage:
#   scripts/check-licenses.sh [--root DIR] [--files-from FILE]
#                             [--allowlist FILE]
#   scripts/check-licenses.sh --artifacts DIR
#
#   --root DIR         tree to check (default: the repo containing this script)
#   --files-from FILE  stale-MIT scan over exactly these paths, one per line
#                      ("-" = stdin); default `git ls-files`
#   --allowlist FILE   replace the embedded MIT allowlist:
#                      glob <TAB> ERE <TAB> reason
#   --artifacts DIR    artefact-contents mode (no manifest/source checks)
#
# SPDX policy: manifest-only. 0 of 247 first-party code files carry a per-file
# SPDX header; `cargo metadata` is the authority. This gate does not demand
# headers (the p6 decision), and it does not accept a stale MIT claim either.
#
# Exit: 0 clean, 1 gate failure, 2 usage or missing tool.
set -uo pipefail

SELF=scripts/check-licenses.sh
AGPL='AGPL-3.0-only'

usage() {
    cat <<'USAGE'
Usage:
  scripts/check-licenses.sh [--root DIR] [--files-from FILE] [--allowlist FILE]
  scripts/check-licenses.sh --artifacts DIR

  --root DIR         tree to check (default: the repo containing this script)
  --files-from FILE  stale-MIT scan over exactly these paths ("-" = stdin)
  --allowlist FILE   replace the embedded MIT allowlist (glob <TAB> ERE <TAB> reason)
  --artifacts DIR    artefact-contents mode
USAGE
}

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 2
FILES_FROM=
ALLOW_FILE=
ARTIFACTS=

while (($#)); do
    case "$1" in
        --root) ROOT=${2:?--root needs a directory}; shift ;;
        --files-from) FILES_FROM=${2:?--files-from needs a file}; shift ;;
        --allowlist) ALLOW_FILE=${2:?--allowlist needs a file}; shift ;;
        --artifacts) ARTIFACTS=${2:?--artifacts needs a directory}; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "check-licenses: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

FAIL=0
pass() { printf 'OK    %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAIL=$((FAIL + 1)); }

# =============================================================================
# Artefact mode
# =============================================================================
if [[ -n "$ARTIFACTS" ]]; then
    [[ -d "$ARTIFACTS" ]] || { echo "check-licenses: not a directory: $ARTIFACTS" >&2; exit 2; }
    command -v tar >/dev/null 2>&1 || { echo "check-licenses: tar not found" >&2; exit 2; }
    command -v unzip >/dev/null 2>&1 || { echo "check-licenses: unzip not found" >&2; exit 2; }

    REQUIRED=( LICENSE NOTICE LICENSE-COMMERCIAL.md LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md THIRD_PARTY_NOTICES.md )
    shopt -s nullglob
    ART=( "$ARTIFACTS"/*.AppImage "$ARTIFACTS"/*.tar.gz "$ARTIFACTS"/*.tgz \
          "$ARTIFACTS"/*.tar.xz "$ARTIFACTS"/*.zip )
    shopt -u nullglob
    ((${#ART[@]})) || { echo "check-licenses: no artefacts found in $ARTIFACTS" >&2; exit 1; }

    list_entries() { # $1=artifact; stdout=entry list; rc 0
        local f=$1 off
        case "$f" in
            *.AppImage)
                command -v unsquashfs >/dev/null 2>&1 || return 3
                # type-2 magic at offset 8 is 'AI\x02'; the squashfs superblock
                # starts at the last 'hsqs' in the file. Never execute the image.
                if [[ "$(dd if="$f" bs=1 skip=8 count=3 2>/dev/null | od -An -tx1 | tr -d ' \n')" != "414902" ]]; then
                    return 4
                fi
                off=$(grep -abo 'hsqs' "$f" 2>/dev/null | tail -1 | cut -d: -f1)
                [[ -n "$off" ]] || return 4
                timeout 180 unsquashfs -o "$off" -l "$f" 2>/dev/null ;;
            *.zip) timeout 120 unzip -Z1 "$f" 2>/dev/null ;;
            *.tar.gz|*.tgz) timeout 120 tar -tzf "$f" 2>/dev/null ;;
            *.tar.xz) timeout 120 tar -tJf "$f" 2>/dev/null ;;
            *) return 5 ;;
        esac
    }

    APP=0; TARBALL=0; ZIP=0
    for a in "${ART[@]}"; do
        name=$(basename -- "$a")
        case "$name" in
            *.AppImage) kind=appimage; APP=$((APP + 1)) ;;
            *.zip) kind=zip; ZIP=$((ZIP + 1)) ;;
            *) kind=tarball; TARBALL=$((TARBALL + 1)) ;;
        esac
        entries=$(list_entries "$a"); rc=$?
        if (( rc != 0 )); then
            case $rc in
                3) fail "$name [$kind: unsquashfs not installed]" ;;
                4) fail "$name [$kind: cannot locate embedded squashfs]" ;;
                *) fail "$name [$kind: cannot list contents]" ;;
            esac
            continue
        fi
        count=$(printf '%s\n' "$entries" | sed '/^$/d' | wc -l)
        printf 'ARTIFACT %s kind=%s entries=%s\n' "$name" "$kind" "$count"
        # A release bundle must never carry working records or secret material.
        # The member list is the evidence, so reject these names outright rather
        # than relying on release.sh to have copied only the intended files.
        forbidden=$(printf '%s\n' "$entries" | awk -F/ '
            { n = tolower($NF)
              if (n == "agents.md" || n == ".env" || n ~ /^\.env\./ ||
                  n == ".netrc" || n ~ /^id_(rsa|ed25519|ecdsa)/ ||
                  n ~ /\.pem$/ || n ~ /\.key$/ || n ~ /\.p12$/ || n ~ /\.pfx$/)
                print $0 }')
        if [[ -n "$forbidden" ]]; then
            while IFS= read -r member; do
                fail "$name contains forbidden member: $member"
            done <<<"$forbidden"
        fi
        for req in "${REQUIRED[@]}"; do
            if printf '%s\n' "$entries" | awk -F/ -v r="$req" '$NF == r { found = 1 } END { exit !found }'; then
                pass "$name contains $req"
            else
                fail "$name is missing $req"
            fi
        done
    done
    printf 'KINDS appimage=%d tarball=%d zip=%d\n' "$APP" "$TARBALL" "$ZIP"
    printf 'FAIL=%d\n' "$FAIL"
    (( FAIL == 0 )) && { echo 'RESULT: PASS'; exit 0; }
    echo 'RESULT: FAIL'; exit 1
fi

# =============================================================================
# Source mode
# =============================================================================
command -v cargo >/dev/null 2>&1 || { echo "check-licenses: cargo not found" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "check-licenses: python3 not found" >&2; exit 2; }

metadata_members() { # $1=manifest -> "name<TAB>license<TAB>manifest_path"
    timeout 180 cargo metadata --no-deps --format-version 1 --manifest-path "$1" 2>/dev/null \
        | python3 -I -c '
import json, sys
d = json.load(sys.stdin)
ws = set(d["workspace_members"])
for p in d["packages"]:
    if p["id"] in ws:
        print("%s\t%s\t%s" % (p["name"], p.get("license") or "<none>", p["manifest_path"]))
'
}

check_workspace() { # $1=manifest, $2=label
    local manifest=$1 label=$2 out rc n=0
    if [[ ! -f "$manifest" ]]; then
        fail "$label manifest missing: $manifest"
        return
    fi
    out=$(metadata_members "$manifest"); rc=$?
    if (( rc != 0 )) || [[ -z "$out" ]]; then
        fail "$label cargo metadata failed: $manifest"
        return
    fi
    while IFS=$'\t' read -r pname plic ppath; do
        n=$((n + 1))
        if [[ "$plic" == "$AGPL" ]]; then
            pass "member $pname license=$plic"
        else
            fail "member $pname license=$plic ($ppath)"
        fi
    done <<< "$out"
    printf 'WORKSPACE %s members=%d\n' "$label" "$n"
}

check_workspace "$ROOT/Cargo.toml" root
check_workspace "$ROOT/crates/abras-verified-core/Cargo.toml" abras-verified-core

# ---- stale-MIT scan ---------------------------------------------------------
AG=(); AR=(); AW=()
if [[ -n "$ALLOW_FILE" ]]; then
    [[ -r "$ALLOW_FILE" ]] || { echo "check-licenses: allowlist not readable: $ALLOW_FILE" >&2; exit 2; }
    while IFS=$'\t' read -r g r w; do
        [[ -z "${g:-}" || "$g" == \#* ]] && continue
        AG+=("$g"); AR+=("$r"); AW+=("${w:-allowed}")
    done < "$ALLOW_FILE"
else
    AG+=('LICENSE-COMMERCIAL.md');      AR+=('MIT');  AW+=('third-party licence inventory (VST 3 SDK)')
    AG+=('NOTICE');                     AR+=('MIT');  AW+=('third-party notices (Colorless-FDN, VST 3 SDK)')
    AG+=('README.md');                  AR+=('Colorless-FDN'); AW+=('Colorless-FDN fixture attribution')
    AG+=('README.md');                  AR+=('AutoEq'); AW+=('AutoEq dataset attribution (MIT, third-party)')
    AG+=('crates/abras-core/Cargo.toml'); AR+=('miniz_oxide|MIT OR Zlib'); AW+=('dependency licence record')
    AG+=('crates/bridge_api/README.md');  AR+=('MIT/Apache-2\.0'); AW+=('abi_stable third-party licence')
    # AutoEq is MIT third-party data; the GUI credits it in source strings.
    AG+=('crates/abras-gui/src/net.rs');  AR+=('AutoEq|AUTOEQ_LICENSE'); AW+=('AutoEq dataset attribution (MIT, third-party)')
    AG+=('crates/abras-core/src/hptf_target.rs'); AR+=('AutoEq|Jaakko'); AW+=('AutoEq dataset attribution (MIT, third-party)')
    AG+=('crates/abras-gui/src/hptf_ui.rs');   AR+=('AutoEq|autoeq|AUTOEQ'); AW+=('AutoEq dataset attribution (MIT, third-party)')
    # Vendored AutoEq target-curve bundle (MIT, third-party): 5 sidecars, LICENSE, PROVENANCE.
    AG+=('crates/abras-core/assets/autoeq/*.csv.json'); AR+=('"license": "MIT"'); AW+=('AutoEq vendored sidecar licence (MIT, third-party)')
    AG+=('crates/abras-core/assets/autoeq/LICENSE'); AR+=('MIT'); AW+=('AutoEq MIT licence text (third-party)')
    AG+=('crates/abras-core/assets/autoeq/PROVENANCE.md'); AR+=('MIT'); AW+=('AutoEq provenance licence statement (MIT, third-party)')
    AG+=('crates/abras-relay-vst3/Cargo.toml'); AR+=('MIT/Apache'); AW+=('vst3 crate third-party licence record')
    AG+=('crates/abras-track-android/app/src/main/assets/models/README.md'); AR+=('MIT'); AW+=('Android tracker model third-party licences (YuNet, HFHPE)')
    AG+=('crates/abras-track-android/README.md'); AR+=('MIT'); AW+=('Android tracker model third-party licences (YuNet, HFHPE)')
    AG+=('crates/abras-track-android/.gitignore'); AR+=('MIT'); AW+=('Android tracker model third-party licence note')
    AG+=('crates/abras-track-android/app/src/main/assets/models/LICENSE-yunet'); AR+=('MIT'); AW+=('YuNet MIT licence text (third-party)')
    AG+=('crates/abras-track-android/app/src/test/java/com/abras/track/core/Phase3ProvisioningTest.kt'); AR+=('MIT'); AW+=('Android model third-party licence test comment')
    AG+=('scripts/fetch-android-models.sh'); AR+=('MIT'); AW+=('Android model third-party licence annotations')
    AG+=('README.md'); AR+=('YuNet'); AW+=('Android model third-party licence attribution (MIT, third-party)')
    # Working records cite third-party licences; the gate's rule is about stale
    # first-party claims, not third-party attribution in design docs.
    AG+=('docs/handoffs/roadmap-temp-2026-11-28.md'); AR+=('MIT'); AW+=('working record: third-party licence citations (CLAP, models)')
    AG+=('docs/handoffs/windows-relay-design-2026-12-02.md'); AR+=('MIT'); AW+=('working record: CLAP licence citation')
    AG+=('docs/handoffs/archive-roadmap-through-2026-12-01.md'); AR+=('MIT'); AW+=('working record: third-party licence citations')
    # Generated index of third-party licence obligations; every hit is a
    # third-party attribution, not a first-party claim.
    AG+=('docs/THIRD_PARTY_NOTICES.md'); AR+=('MIT'); AW+=('generated third-party licence index (third-party attribution)')
fi

allow_match() { # path line -> reason, rc 0
    local path=$1 line=$2 i
    (( ${#AG[@]} )) || return 1
    for i in "${!AG[@]}"; do
        # shellcheck disable=SC2053
        if [[ "$path" == ${AG[$i]} ]] && printf '%s\n' "$line" | grep -qE -- "${AR[$i]}"; then
            printf '%s' "${AW[$i]}"; return 0
        fi
    done
    return 1
}

FILES=()
if [[ -n "$FILES_FROM" ]]; then
    if [[ "$FILES_FROM" == - ]]; then
        while IFS= read -r f; do f=${f%$'\r'}; [[ -n "$f" ]] && FILES+=("$f"); done
    else
        [[ -r "$FILES_FROM" ]] || { echo "check-licenses: file list not readable: $FILES_FROM" >&2; exit 2; }
        while IFS= read -r f; do f=${f%$'\r'}; [[ -n "$f" ]] && FILES+=("$f"); done < "$FILES_FROM"
    fi
else
    command -v git >/dev/null 2>&1 || { echo "check-licenses: git not found and no --files-from" >&2; exit 2; }
    while IFS= read -r f; do FILES+=("$f"); done < <(git -C "$ROOT" ls-files)
fi
# A frozen P7 file list that is empty (a broken generator, a bad --files-from)
# would make the stale-MIT rule vacuous and still print PASS. Refuse it.
((${#FILES[@]})) || { echo "check-licenses: empty file list" >&2; exit 2; }

MIT_HITS=0; MIT_ALLOWED=0; MIT_FAIL=0; SCANNED=0
for f in "${FILES[@]}"; do
    f=${f#./}
    case "$f" in
        "$SELF"|Cargo.lock|target/*) continue ;;
    esac
    if [[ -n "$ALLOW_FILE" && ( "$f" == "$ALLOW_FILE" || "$ROOT/$f" == "$ALLOW_FILE" ) ]]; then continue; fi
    p=$ROOT/$f
    if [[ ! -f "$p" ]]; then
        fail "$f [missing file]"
        continue
    fi
    # An unreadable file makes the stale-MIT grep come back empty, which looks
    # exactly like a clean scan; a file the gate cannot read is a failure.
    if [[ ! -r "$p" ]]; then
        fail "$f [unreadable file]"
        continue
    fi
    grep -Iq . "$p" 2>/dev/null || continue
    SCANNED=$((SCANNED + 1))
    while IFS= read -r hl; do
        lineno=${hl%%:*}; line=${hl#*:}
        MIT_HITS=$((MIT_HITS + 1))
        if why=$(allow_match "$f" "$line"); then
            printf 'ALLOW %s:%s [MIT] %s\n' "$f" "$lineno" "${why:-allowed}"
            MIT_ALLOWED=$((MIT_ALLOWED + 1))
        else
            printf 'FAIL  %s:%s [stale MIT claim] %s\n' "$f" "$lineno" "$line"
            MIT_FAIL=$((MIT_FAIL + 1)); FAIL=$((FAIL + 1))
        fi
    done < <(grep -nIwE -- 'MIT' "$p" 2>/dev/null)
done

# A list that survives the exclusions but contains no scannable text (for
# example only Cargo.lock or only binaries) is the same vacuous PASS in a
# subtler form: the stale-MIT rule never ran.
if (( SCANNED == 0 )); then
    fail "no text file scanned; the stale-MIT rule would be vacuous"
fi

printf 'SPDX_POLICY=manifest-only (0/247 per-file headers; cargo metadata is authoritative)\n'
printf 'SCANNED=%d MIT_HITS=%d MIT_ALLOWED=%d MIT_FAIL=%d\n' "$SCANNED" "$MIT_HITS" "$MIT_ALLOWED" "$MIT_FAIL"
printf 'FAIL=%d\n' "$FAIL"
(( FAIL == 0 )) && { echo 'RESULT: PASS'; exit 0; }
echo 'RESULT: FAIL'; exit 1
