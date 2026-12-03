#!/usr/bin/env bash
# Copy the project's sources to the clipboard, each one annotated with its path.
#
#   scripts/grab-sources.sh                    # code + docs + build files (default)
#   scripts/grab-sources.sh --scan             # one pipeline only: scan | dsp | math | cuda
#   scripts/grab-sources.sh --dsp --math       # several pipelines, unioned
#   scripts/grab-sources.sh --list-pipelines   # print each preset's files and sizes
#   scripts/grab-sources.sh --stat             # show what would be copied, copy nothing
#   scripts/grab-sources.sh --code             # skip the prose (*.md)
#   scripts/grab-sources.sh --docs             # prose only
#   scripts/grab-sources.sh --data             # also include Cargo.lock and JSON fixtures
#   scripts/grab-sources.sh 'crates/abras-core/*' 'docs/*.md'   # restrict to path patterns
#   scripts/grab-sources.sh --numbers          # prefix every line with its line number
#   scripts/grab-sources.sh --out bundle.txt   # write a file instead of the clipboard
#
# Selection is from `git ls-files`, so nothing untracked and nothing under target/
# is ever included — `git add` a new file before bundling it. Binaries and files over
# 2 MB are skipped with a note on stderr. A named pipeline preset selects its files
# directly, any extension included (the Lean proofs and toolchain pin would otherwise
# be dropped); positional globs keep the extension rules, and giving both unions them.
# A preset pattern that matches no tracked file is an error (exit 1), so a renamed or
# deleted lane file cannot silently leave the bundle looking complete.
# Order is stable: the workspace manifest, then each crate's manifest and sources,
# scripts, packaging, CI, docs, and prose, so two runs of the same tree paste in the
# same order.
set -euo pipefail

cd "$(dirname "$0")/.."

max_bytes=$((2 * 1024 * 1024))
out=""
to_clipboard=1
numbers=0
stat_only=0
mode="all"
data=0
patterns=()
preset_globs=()
list_pipelines=0

# Named pipeline presets. Each preset is a set of globs over tracked paths; asking
# for one (or several) is a named way to ask for exactly that lane, with the same
# union semantics the positional globs use. Add a pipeline as one case below plus
# its name in pipeline_order.
pipeline_order=(scan dsp math cuda)
pipeline_globs() {
    case "$1" in
    scan)
        # 3D scan lane: burst physics, fiducial metric anchor, DNG ingest, mesh out,
        # and the anthropometric match / ear-to-skull graft that turn a capture into
        # a BEM head.
        printf '%s\n' \
            crates/abras-core/src/scan.rs \
            crates/abras-core/src/scan/tests.rs \
            crates/abras-core/src/burst3d.rs \
            crates/abras-core/src/apriltag36h11.rs \
            crates/abras-core/src/dng.rs \
            crates/abras-core/src/mesh_io.rs \
            crates/abras-core/src/anthropometry.rs \
            crates/abras-core/src/ear_graft.rs \
            crates/abras-core/src/retinex.rs \
            crates/abras-core/src/stand_to_ear.rs \
            crates/abras-core/src/lib.rs \
            crates/abras-core/src/error.rs \
            crates/abras-core/src/util.rs \
            crates/abras-cli/src/scan_main.rs \
            crates/abras-core/tests/card_detect_contract.rs \
            crates/abras-core/tests/anthropometry_contract.rs
        ;;
    dsp)
        # Audio lane: decode -> downmix -> upmix -> binaural -> encode, the room/BEM
        # renderer, HOA/MagLS, the profile sidecar and Easy Mode planner, and the
        # host crates.
        printf '%s\n' \
            crates/abras-core/src/pipeline.rs \
            crates/abras-core/src/profile_bundle.rs \
            crates/abras-core/src/batch.rs \
            crates/abras-core/src/dsp.rs \
            crates/abras-core/src/fft.rs \
            crates/abras-core/src/stn.rs \
            crates/abras-core/src/limiter.rs \
            crates/abras-core/src/loudness.rs \
            crates/abras-core/src/equal_loudness.rs \
            crates/abras-core/src/meter.rs \
            crates/abras-core/src/tp.rs \
            crates/abras-core/src/pcm.rs \
            crates/abras-core/src/wav.rs \
            crates/abras-core/src/mask.rs \
            crates/abras-core/src/upmix.rs \
            crates/abras-core/src/gpu_pan.rs \
            crates/abras-core/src/hoa.rs \
            crates/abras-core/src/gpu_hoa.rs \
            crates/abras-core/src/gpu_hoa_encode.rs \
            crates/abras-core/src/magls.rs \
            crates/abras-core/src/plus.rs \
            crates/abras-core/src/bem.rs \
            crates/abras-core/src/hrtf_dataset.rs \
            crates/abras-core/src/sofa.rs \
            crates/abras-core/src/pchip.rs \
            crates/abras-core/src/room.rs \
            'crates/abras-core/src/room/*' \
            crates/abras-core/src/scattering.rs \
            crates/abras-core/src/transducer.rs \
            crates/abras-core/src/externalization.rs \
            crates/abras-core/src/localization.rs \
            crates/abras-core/src/cochlea.rs \
            crates/abras-core/src/zbc.rs \
            crates/abras-core/src/unmask.rs \
            crates/abras-core/src/hptf.rs \
            crates/abras-core/src/hptf_target.rs \
            crates/abras-core/src/peq.rs \
            crates/abras-core/src/eq_ir.rs \
            crates/abras-core/src/atmosphere.rs \
            crates/abras-core/src/xtc.rs \
            crates/abras-core/src/enhance.rs \
            crates/abras-core/src/coloration.rs \
            crates/abras-core/src/vbe.rs \
            crates/abras-core/src/blackwell.rs \
            crates/abras-core/src/tracking.rs \
            crates/abras-core/src/monitor.rs \
            crates/abras-core/src/probe.rs \
            crates/abras-core/src/stage.rs \
            crates/abras-core/src/stages.rs \
            crates/abras-core/src/easy_mode.rs \
            crates/abras-core/src/easy_tuning.rs \
            crates/abras-core/src/perceptual_pref.rs \
            crates/abras-core/src/abx.rs \
            crates/abras-core/src/apo.rs \
            crates/abras-core/src/hesuvi.rs \
            crates/abras-core/src/child.rs \
            crates/abras-core/src/cuda_report.rs \
            crates/abras-core/src/lib.rs \
            crates/abras-core/src/error.rs \
            crates/abras-core/src/util.rs \
            crates/abras-core/tests/late_bus_contract.rs \
            crates/abras-core/tests/planar_render_contract.rs \
            crates/abras-core/tests/hoa_binaural_contract.rs \
            crates/abras-core/tests/stn_gpu_contract.rs \
            crates/abras-core/tests/hoa_gpu_stage_bench.rs \
            crates/abras-cli/src/main.rs \
            crates/abras-cli/tests/bridge_render.rs \
            crates/abras-cli/tests/hoa_binaural_cli.rs \
            crates/abras-cli/tests/spatial_container.rs \
            crates/abras-spatial/Cargo.toml \
            crates/abras-spatial/src/lib.rs \
            crates/abras-gui/src/export_ui.rs \
            crates/abras-gui/tests/export_ui.rs \
            crates/bridge_api/src/lib.rs \
            crates/abras-bridge/src/lib.rs \
            crates/abras-cuda/src/lib.rs \
            crates/abras-pan/src/lib.rs \
            'crates/abras-pipewire/src/*'
        ;;
    math)
        # Checked arithmetic: the exact NTT, the Aeneas/Lean core with its proofs
        # and pinned toolchain, the hand-written Lean development the gate's
        # forbidden-token scan also reads, the three parity-pinned production
        # sources the gate compares against the extracted copy (ntt.rs, room.rs,
        # plus.rs), the bit-exactness verifier, and the gate that runs the proofs.
        printf '%s\n' \
            crates/abras-core/src/ntt.rs \
            crates/abras-core/src/room.rs \
            crates/abras-core/src/plus.rs \
            crates/abras-verified-core/Cargo.toml \
            crates/abras-verified-core/hax.toml \
            crates/abras-verified-core/README.md \
            'crates/abras-verified-core/src/*' \
            'crates/abras-verified-core/proofs/lean/*' \
            crates/abras-verify/Cargo.toml \
            'crates/abras-verify/src/*' \
            'crates/abras-verify/tests/*' \
            'lean/*' \
            scripts/lean_gate.sh
        ;;
    cuda)
        # CUDA lane: the 30 standalone kernels and their host dispatcher, the
        # per-target tuning harness, the verifier's zero-FMA/parity audit, and the
        # exact GPU reference model the kernels are checked against.
        printf '%s\n' \
            crates/abras-cuda/Cargo.toml \
            'crates/abras-cuda/src/*' \
            'crates/abras-cuda/kernels/*' \
            'crates/abras-cuda/examples/*' \
            'crates/abras-cuda/tests/*.rs' \
            crates/abras-verify/src/main.rs \
            crates/abras-verify/src/checks.rs \
            crates/abras-core/src/blackwell.rs \
            crates/abras-core/src/cuda_report.rs
        ;;
    esac
}
is_pipeline() {
    local name
    for name in "${pipeline_order[@]}"; do
        [[ "$1" == "$name" ]] && return 0
    done
    return 1
}

while (($#)); do
    case "$1" in
        --stat) stat_only=1 ;;
        --code) mode="code" ;;
        --docs) mode="docs" ;;
        --data) data=1 ;;
        --numbers) numbers=1 ;;
        --list-pipelines) list_pipelines=1 ;;
        --out) shift; out="${1:?--out needs a path}"; to_clipboard=0 ;;
        -h | --help)
            awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
            exit 0
            ;;
        -*)
            if is_pipeline "${1#--}"; then
                while IFS= read -r g; do preset_globs+=("$g"); done < <(pipeline_globs "${1#--}")
            else
                echo "unknown option: $1" >&2
                exit 2
            fi
            ;;
        *) patterns+=("$1") ;;
    esac
    shift
done

# Writing the bundle over a tracked source would destroy the source before the
# bundle is even complete; the documented target is a scratch file. Refuse any
# --out that resolves to a tracked path (an absolute path inside the repo is
# made repo-relative first).
if [[ -n "$out" ]]; then
    case "$out" in
        "$PWD"/*) out_tracked=${out#"$PWD"/} ;;
        *) out_tracked=$out ;;
    esac
    if git ls-files --error-unmatch -- "$out_tracked" >/dev/null 2>&1; then
        echo "grab-sources: refusing to overwrite tracked file: $out" >&2
        exit 1
    fi
fi

# Extension sets. `c`/`h` are C sources and headers; `mjs` is the docs preview server; `yml`/`yaml` are the CI and release
# workflows; `desktop` is the launcher. `json` and `lock` are data, so they stay out
# until --data asks for them — with the one exception below.
code_exts=(rs c h sh mjs toml yml yaml desktop lean)
doc_exts=(md)
data_exts=(json lock)
# Files with no extension that are still part of the tree a reviewer needs.
name_allowlist=(LICENSE)
# Executables without an extension. AppRun is the AppImage entry point: shell, not prose.
code_names=(AppRun)
# JSON at these paths is configuration, not measurement data. package.json drives the
# docs preview server, so a reviewer needs it beside the code that serves it.
config_prefixes=(package.json)

# What a path must match to be selected, given the mode. Built once.
wanted=()
case "$mode" in
    code)
        for e in "${code_exts[@]}"; do wanted+=("*.$e"); done
        ;;
    docs)
        for e in "${doc_exts[@]}"; do wanted+=("*.$e"); done
        ;;
    *)
        for e in "${code_exts[@]}" "${doc_exts[@]}"; do wanted+=("*.$e"); done
        ;;
esac
if ((data)); then
    for e in "${data_exts[@]}"; do wanted+=("*.$e"); done
fi

# Order groups explicitly rather than alphabetically: a reader pastes this into a
# review, and "workspace manifest, core crate, then the crates that consume it" reads
# better than "AGENTS.md, Cargo.lock, Cargo.toml, ...". Core comes first because it is
# the DSP the other crates exist to drive.
order_groups=(
    "Cargo.toml"
    "crates/abras-core/Cargo.toml"
    "crates/abras-core/src/"
    "crates/abras-cli/Cargo.toml"
    "crates/abras-cli/src/"
    "crates/abras-gui/Cargo.toml"
    "crates/abras-gui/src/"
    "crates/abras-gui/testdata/"
    "crates/abras-verify/Cargo.toml"
    "crates/abras-verify/build.rs"
    "crates/abras-verify/src/"
    "vendor/"
    "scripts/"
    "packaging/"
    ".github/"
    "docs/"
    "package.json"
    "README.md"
    "AGENTS.md"
    "Cargo.lock"
    "LICENSE"
)

mapfile -t tracked < <(git ls-files)

in_group() {
    # Is $1 in the same order group as $2? Exact file, or under the directory.
    local path="$1" group="$2"
    case "$group" in
        */) [[ "${path#"$group"}" != "$path" ]] ;;
        *) [[ "$path" == "$group" ]] ;;
    esac
}
is_config() {
    # Is $1 configuration that ships with the code rather than measurement data?
    local path="$1" p
    for p in "${config_prefixes[@]}"; do
        [[ "$path" == "$p"* ]] && return 0
    done
    return 1
}
matches_ext() {
    local path="$1" e
    for e in "${wanted[@]}"; do
        # shellcheck disable=SC2053  # right-hand side is a pattern on purpose
        [[ "$path" == $e ]] && return 0
    done
    if [[ "$mode" != "docs" ]] && is_config "$path"; then
        return 0
    fi
    local base="${path##*/}"
    if [[ "$mode" != "docs" ]]; then
        for allowed in "${code_names[@]}"; do
            [[ "$base" == "$allowed" ]] && return 0
        done
    fi
    if [[ "$mode" != "code" ]]; then
        for allowed in "${name_allowlist[@]}"; do
            [[ "$base" == "$allowed" ]] && return 0
        done
    fi
    return 1
}

# The stable universe: every tracked file, in group order, before any extension
# filter. Pipeline presets and --list-pipelines select from this.
ordered=()
for group in "${order_groups[@]}"; do
    for f in "${tracked[@]}"; do
        in_group "$f" "$group" && ordered+=("$f")
    done
done
# Anything tracked that no group claims still belongs in the bundle; dropping it
# silently would hand a reviewer a tree that looks complete and is not.
for f in "${tracked[@]}"; do
    claimed=0
    for group in "${order_groups[@]}"; do
        if in_group "$f" "$group"; then
            claimed=1
            break
        fi
    done
    ((claimed)) && continue
    ordered+=("$f")
done

# A named preset that names a path no tracked file matches is stale (renamed,
# moved, or deleted since the list was written) and would silently hand a
# reviewer an incomplete lane. Say so instead of dropping it. Checked before
# --list-pipelines too, against every preset the listing reports: a listing
# that shrinks without an error is the same silent omission in reporting form.
# Limitation: this catches a declared pattern that matches nothing. It cannot
# catch the inverse -- a tracked file that no pattern names (the dsp/cuda/scan
# lists are explicit, so a new module stays invisible until a line is added).
# Proposed, not implemented: a per-lane manifest-coverage assertion that every
# tracked file under the lane's crate roots is either selected by the preset or
# named in an explicit exclusion list.
STALE=()
stale_globs() { # globs... -> STALE
    STALE=()
    local g f hit
    for g in "$@"; do
        hit=0
        for f in "${ordered[@]}"; do
            [[ "${f##*/}" == .* ]] && continue
            # shellcheck disable=SC2053
            if [[ "$f" == $g ]]; then hit=1; break; fi
        done
        ((hit)) || STALE+=("$g")
    done
}
require_fresh_presets() { # globs...
    (($#)) || return 0
    stale_globs "$@"
    if ((${#STALE[@]})); then
        echo "grab-sources: preset pattern(s) match no tracked file:" >&2
        printf '  %s\n' "${STALE[@]}" >&2
        exit 1
    fi
}
require_fresh_presets "${preset_globs[@]}"

if ((list_pipelines)); then
    for name in "${pipeline_order[@]}"; do
        mapfile -t globs < <(pipeline_globs "$name")
        require_fresh_presets "${globs[@]}"
        matches=()
        for f in "${ordered[@]}"; do
            # Dotfiles (.gitignore in the Lean tree) are bookkeeping, not sources.
            [[ "${f##*/}" == .* ]] && continue
            for g in "${globs[@]}"; do
                # shellcheck disable=SC2053  # right-hand side is a pattern on purpose
                if [[ "$f" == $g ]]; then
                    matches+=("$f")
                    break
                fi
            done
        done
        bytes=0
        for f in "${matches[@]}"; do
            bytes=$((bytes + $(wc -c <"$f")))
        done
        printf '%s: %d file(s), %d bytes\n' "$name" "${#matches[@]}" "$bytes"
        printf '  %s\n' "${matches[@]}"
    done
    exit 0
fi

# Mode-selected default: the extension rules, in the same group order.
picked=()
for f in "${ordered[@]}"; do
    if matches_ext "$f"; then
        picked+=("$f")
    fi
done

# Named presets select directly from the universe, any extension included;
# positional patterns restrict the extension-selected default. Given both, the
# result is their union. Matched with the shell's own globbing so
# `crates/abras-core/*` behaves the way it looks.
if ((${#preset_globs[@]} > 0 || ${#patterns[@]} > 0)); then
    declare -A keep=()
    if ((${#preset_globs[@]})); then
        for f in "${ordered[@]}"; do
            # Dotfiles are bookkeeping, not sources; presets select any extension.
            [[ "${f##*/}" == .* ]] && continue
            for g in "${preset_globs[@]}"; do
                # shellcheck disable=SC2053
                if [[ "$f" == $g ]]; then
                    keep["$f"]=1
                    break
                fi
            done
        done
    fi
    if ((${#patterns[@]})); then
        for f in "${picked[@]}"; do
            for p in "${patterns[@]}"; do
                # shellcheck disable=SC2053
                if [[ "$f" == $p ]]; then
                    keep["$f"]=1
                    break
                fi
            done
        done
    fi
    picked=()
    for f in "${ordered[@]}"; do
        if [[ -n "${keep[$f]:-}" ]]; then
            picked+=("$f")
        fi
    done
fi

# Drop unreadable, binary and oversized files, saying so on stderr.
final=()
skipped=0
for f in "${picked[@]}"; do
    if [[ ! -r "$f" ]]; then
        echo "skip (unreadable): $f" >&2
        skipped=$((skipped + 1))
        continue
    fi
    size=$(wc -c <"$f")
    if ((size > max_bytes)); then
        echo "skip (over 2 MB): $f ($size bytes)" >&2
        skipped=$((skipped + 1))
        continue
    fi
    if ! grep -qI '' "$f" 2>/dev/null; then
        echo "skip (binary): $f" >&2
        skipped=$((skipped + 1))
        continue
    fi
    final+=("$f")
done

if ((${#final[@]} == 0)); then
    echo "nothing selected" >&2
    exit 1
fi

total=0
for f in "${final[@]}"; do
    total=$((total + $(wc -c <"$f")))
done

{
    echo "selected: ${#final[@]} file(s), ${total} bytes"
    echo "branch  : $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
    if [[ -n "$(git status --porcelain)" ]]; then
        echo "tree    : DIRTY - the bundle contains working-tree contents, not HEAD"
    else
        echo "tree    : clean"
    fi
    ((skipped)) && echo "skipped : $skipped"
} >&2

if ((stat_only)); then
    printf '%s\n' "${final[@]}" >&2
    exit 0
fi

emit() {
    local f="$1"
    local lines size rel
    lines=$(wc -l <"$f")
    size=$(wc -c <"$f")
    rel="$f"
    printf '\n'
    printf '=%.0s' {1..78}
    printf '\nFILE: %s  (%s lines, %s bytes)\n' "$rel" "$lines" "$size"
    printf '=%.0s' {1..78}
    printf '\n'
    if ((numbers)); then
        nl -ba "$f"
    else
        cat "$f"
    fi
    # A trailing newline per file keeps the last line of one file from running into
    # the banner of the next when this is pasted into a fixed-width viewer.
    printf '\n'
}

header() {
    printf '=%.0s' {1..78}
    printf '\nabras sources  (%s @ %s%s)\n' \
        "$(git rev-parse --abbrev-ref HEAD)" \
        "$(git rev-parse --short HEAD)" \
        "$([[ -n "$(git status --porcelain)" ]] && echo ', working tree')"
    printf '%s file(s), %s bytes, generated %s\n' \
        "${#final[@]}" "$total" "$(date '+%Y-%m-%d %H:%M:%S %z')"
    printf 'Each block is one file, introduced by a FILE: line. No file was edited to\n'
    printf 'produce this; the tree is what it is.\n'
    printf '=%.0s' {1..78}
    printf '\n'
}

if [[ -n "$out" ]]; then
    {
        header
        for f in "${final[@]}"; do emit "$f"; done
    } >"$out"
    echo "wrote $out" >&2
    exit 0
fi

if ((to_clipboard)); then
    {
        header
        for f in "${final[@]}"; do emit "$f"; done
    } | if command -v wl-copy >/dev/null 2>&1 && [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        wl-copy
    elif command -v xclip >/dev/null 2>&1; then
        xclip -selection clipboard
    else
        echo "no wl-copy or xclip found; writing sources-bundle.txt instead" >&2
        cat >sources-bundle.txt
    fi
else
    {
        header
        for f in "${final[@]}"; do emit "$f"; done
    } | cat
fi
