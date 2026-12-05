#!/usr/bin/env bash
# Build distributable ABRAS artefacts: a Linux AppImage, a Linux tarball, and a
# Windows zip — all with the same, explicitly-pinned optimization set that
# scripts/build-optimized.sh proves bit-exact.
#
# Pinning matters more here than anywhere else in the repo. A release binary is the
# one build someone else's CPU has to run and someone else's archive has to stay
# identical to, so:
#
#   * `-C target-cpu=x86-64-v3`, never `native`. Arch's
#     /etc/makepkg.conf.d/rust.conf injects `native` into every Rust package build,
#     which would flavour these for the build machine and SIGILL on the next one;
#     RUSTFLAGS is set here so it wins over that file.
#   * thin LTO + one codegen unit + O3 + the unroller, the same set the verifier was
#     run against. v3 makes FMA reachable, and one FMA in the recursive biquad path
#     changes filter state, so the FMA guard below is re-run over *these* binaries,
#     Linux and Windows alike.
#   * `--locked`, so the resolve in Cargo.lock is the resolve that was tested.
#
# What is NOT bundled, on purpose:
#   * ffmpeg — a separate GPL-covered program, huge, and present on any desktop that
#     plays audio. ABRAS finds it on PATH; ABRAS_FFMPEG / ABRAS_FFPROBE override.
#   * OpenGL / Vulkan driver libraries — bundling a vendor GL against the target's
#     driver is the classic broken-AppImage story, so those stay with the system.
#   * abras-pipewire — the workspace build compiles it and CI's Linux job tests it, but
#     it is a PipeWire session daemon, not a desktop app: ldd shows it links the host's
#     libpipewire-0.3.so.0, and the crate pins the v0_3_65 API, so it needs a running
#     PipeWire >= 0.3.65 session that an AppImage cannot carry. The AppRun dispatch
#     maps `abras`/`abras-cli` to the CLI, `abras-scan` to the scanner and `abras-mcp`
#     to the MCP server; everything else goes to the GUI, so a bundled daemon would
#     also need a dispatch case and a service unit to be startable. Live playback stays a
#     host-package install; the GUI's offline renders do not need it, and the tarball
#     targets headless boxes where no session exists.
#
# CPU-only artefacts, on purpose. Nothing below enables the `cuda` feature, so the
# binaries that ship never need a GPU driver and never silently fall back to one: the
# GPU stages are an optional offload whose outputs must be bit-identical to their CPU
# counterparts. The CUDA surface is still compile-checked — the Linux lint leg runs the
# same `--features cuda` clippy as CI's Linux job — but live GPU parity (`abras-verify
# --group cuda`, and the parity tests under ABRAS_REQUIRE_CUDA_TESTS=1) is a hardware
# gate for a CUDA host, not a release-script gate. This script never sets
# ABRAS_REQUIRE_CUDA_TESTS: with no GPU that flag turns an unrunnable check into a hard
# failure. What guards the artefacts is the verifier on exactly these flags and the
# FMA guard on the finished binaries.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"

usage() {
  cat <<'EOF'
usage: scripts/release.sh [--check-packaging | --check-verify-groups [BIN] |
                           --check-pipewire | --check-late-bus]

With no flag, build and stage the full release into dist/: freeze gate, Linux
and Windows builds, AppImage, tarballs, Windows zip and checksums. A check
flag runs one gate against existing artefacts and exits without a build.

  --check-packaging          licence-conveyance self-check on dummy artefacts
  --check-verify-groups BIN  require every release group in BIN's --help
                             (default target/release/abras-verify)
  --check-pipewire           run only the live PipeWire daemon gate
  --check-late-bus           run only the release late-bus probes
  -h, --help                 print this text and exit
EOF
}

case "${1:-}" in
  ''|--check-packaging|--check-verify-groups|--check-pipewire|--check-late-bus) ;;
  -h|--help) usage; exit 0 ;;
  *)
    printf 'release.sh: unknown argument: %s\n' "$1" >&2
    usage >&2
    exit 2
    ;;
esac

./scripts/toolchain-update.sh

say() { printf '\n== %s\n' "$*"; }

# The executables every artefact ships, in one list: the staging tree, the
# AppImage, the Linux tarball, the Windows zip, the FMA guard and the packaging
# self-check all read it, so a binary the workspace builds cannot be left out of
# one path while the others carry it.
SHIP_BINS=(abras abras-gui abras-scan abras-mcp)
# Relay plugin payloads. Cargo names a cdylib after its package with `-`
# replaced by `_`, so `abras-relay-clap` builds `libabras_relay_clap.so` on
# Linux and `abras_relay_clap.dll` on Windows (`abras-relay-vst3` likewise).
# Both shells are workspace members, so the release build produces them; before
# this list they were built and never staged. They ride the plain Linux tarball
# (where a DAW host can install them); the AppImage stays the GUI bundle.
SHIP_LIBS=(libabras_relay_clap.so libabras_relay_vst3.so)
# `abras-wasapi-daemon` is the `[[bin]]` target in crates/abras-wasapi/Cargo.toml;
# it is a Windows product, so it ships in the zip only. The GNU target appends
# `.exe`.
SHIP_WIN=(abras.exe abras-gui.exe abras-scan.exe abras-mcp.exe abras-wasapi-daemon.exe)
SHIP_WIN_LIBS=(abras_relay_clap.dll abras_relay_vst3.dll)

# --------------------------------------------------- licence conveyance --------
# AGPL-3.0-only sections 4-6 require the licence to travel with every binary
# artefact, and this tree's LICENSE names three side-files it incorporates
# (NOTICE, LICENSE-COMMERCIAL.md, LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md). The
# generated third-party index is the fifth conveyance document: it is tracked at
# docs/THIRD_PARTY_NOTICES.md but ships at the artefact root like the others, so
# stage_licenses resolves its source separately. Stage all five through one
# function whose absence is fatal, and verify each staging tree before it is
# packed. `--check-packaging` runs the same functions on dummy artefacts.
LICENSE_FILES=(LICENSE NOTICE LICENSE-COMMERCIAL.md LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md THIRD_PARTY_NOTICES.md)
stage_licenses() {
  local dir=$1 f src
  for f in "${LICENSE_FILES[@]}"; do
    case "$f" in
      # Generated into docs/ from cargo metadata; packed flat at the artefact root.
      THIRD_PARTY_NOTICES.md) src="$here/docs/$f" ;;
      *) src="$here/$f" ;;
    esac
    [[ -f "$src" ]] || { echo "release.sh: required licence file missing: $src" >&2; exit 1; }
    install -m644 "$src" "$dir/"
  done
}
verify_licenses() {
  local dir=$1 f missing=0
  for f in "${LICENSE_FILES[@]}"; do
    [[ -f "$dir/$f" ]] || { echo "release.sh: staging tree $dir is missing $f" >&2; missing=1; }
  done
  ((missing == 0)) || exit 1
}

# Fixed mtime, ownership and order, `gzip -n` to drop the timestamp gzip would embed:
# an archive that differs per build machine cannot be checked by a user who downloads
# it twice from two mirrors, which is the entire point of publishing sha256sums.
tarball() {
  local dir=$1 out=$2; shift 2
  tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner \
    --mtime='UTC 1970-01-01' -C "$dir" -cf - "$@" | gzip -n >"$out"
}

# Deterministic zip: `zip` stores each file's mtime, so the same exes zipped an
# hour apart are different bytes. python's zipfile with a fixed timestamp is
# deterministic and always present. Every shipped executable or plugin library
# (passed by the caller) and the five licence files are re-checked inside the
# archive; a missing one is fatal.
make_windows_zip() {
  local w=$1 d=$2 v=$3
  shift 3
  (($#)) || { echo "make_windows_zip: no binaries named" >&2; exit 1; }
  python3 - "$w" "$d" "$v" "$here" "$@" <<'PY'
import pathlib, sys, zipfile
w, d, v, root = map(pathlib.Path, sys.argv[1:5])
exes = sys.argv[5:]
licences = ("LICENSE", "NOTICE", "LICENSE-COMMERCIAL.md",
            "LICENSE-EXCEPTION-CUDA-AND-PLUGINS.md", "THIRD_PARTY_NOTICES.md")
name = f"abras-{v}-windows-x86_64.zip"
for n in exes:
    if not (w / n).is_file():
        raise SystemExit(f"{name}: missing binary: {w / n}")
with zipfile.ZipFile(d / name, "w", zipfile.ZIP_DEFLATED) as z:
    def add(n, data, mode):
        info = zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = mode << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, data)
    for n in exes:
        add(n, (w / n).read_bytes(), 0o755)
    add("README-WINDOWS.txt", (d / "README-WINDOWS.txt").read_bytes(), 0o644)
    for n in licences:
        # The generated index is tracked under docs/ but packed at the zip root.
        p = (root / "docs" / n) if n == "THIRD_PARTY_NOTICES.md" else (root / n)
        if not p.is_file():
            raise SystemExit(f"{name}: required licence file missing: {p}")
        add(n, p.read_bytes(), 0o644)
with zipfile.ZipFile(d / name) as z:
    names = set(z.namelist())
missing = [n for n in (*exes, *licences) if n not in names]
if missing:
    raise SystemExit(f"{name}: missing member(s): {', '.join(missing)}")
PY
}

# The publish set: exactly the files release.yml uploads, and every archive must
# carry every binary it is supposed to. Without this, a missing or renamed
# artefact is certified by the licence gate (which inspects only what it finds)
# and hashed into sha256sums as if the release were complete.
verify_artefact_manifest() { # dist-dir version
  local d=$1 v=$2 f members app=()
  local expected=(
    "abras-$v-linux-x86_64.tar.gz"
    "abras-$v-linux-x86_64-desktop.tar.gz"
    "abras-$v-windows-x86_64.zip"
    "README-WINDOWS.txt"
  )
  for f in "${expected[@]}"; do
    [[ -f "$d/$f" ]] || { echo "release.sh: expected artefact missing: $d/$f" >&2; exit 1; }
  done
  shopt -s nullglob
  app=("$d"/*.AppImage)
  shopt -u nullglob
  ((${#app[@]} == 1)) ||
    { echo "release.sh: expected exactly one AppImage in $d, found ${#app[@]}" >&2; exit 1; }
  # Version-bearing on purpose: release.yml's upload glob is version-agnostic
  # (`dist/ABRAS-*.AppImage`), so without this a stale `ABRAS-<oldver>-*` left in
  # dist/ certifies the set and is published as if it were this build.
  [[ ${app[0]##*/} == "ABRAS-$v-"*.AppImage ]] ||
    { echo "release.sh: AppImage name does not match ABRAS-$v-*.AppImage: ${app[0]##*/}" >&2; exit 1; }
  members=$(tar -tzf "$d/abras-$v-linux-x86_64.tar.gz")
  # Licence members ship in both Linux tarballs (AGPL-3.0-only 4-6), so the
  # manifest asserts them here exactly as the --check-packaging path does.
  for f in "${SHIP_BINS[@]}" "${SHIP_LIBS[@]}" "${LICENSE_FILES[@]}"; do
    grep -qxF "$f" <<<"$members" ||
      { echo "release.sh: Linux tarball is missing $f" >&2; exit 1; }
  done
  members=$(tar -tzf "$d/abras-$v-linux-x86_64-desktop.tar.gz")
  for f in abras.desktop abras.svg "${LICENSE_FILES[@]}"; do
    grep -qxF "$f" <<<"$members" ||
      { echo "release.sh: desktop tarball is missing $f" >&2; exit 1; }
  done
  members=$(python3 -c 'import sys, zipfile; print("\n".join(zipfile.ZipFile(sys.argv[1]).namelist()))' \
    "$d/abras-$v-windows-x86_64.zip")
  # The licence set travels in the zip too (AGPL-3.0-only 4-6); make_windows_zip
  # already refuses to build a licence-less archive, and this is the check that
  # would catch a zip produced by any other path.
  for f in "${SHIP_WIN[@]}" "${SHIP_WIN_LIBS[@]}" "${LICENSE_FILES[@]}"; do
    grep -qxF "$f" <<<"$members" ||
      { echo "release.sh: Windows zip is missing $f" >&2; exit 1; }
  done
  printf '  %s\n' "$d/${expected[0]}" "$d/${expected[1]}" "$d/${expected[2]}" \
    "$d/${expected[3]}" "${app[0]}"
}

# ----------------------------------------------------- packaging self-check ----
# Exercises the staging and archive functions above on dummy artefacts, with no
# build, so licence conveyance is checkable in seconds. Every staging tree must
# contain all five files and every archive must carry them; the sabotage leg
# removes one file after staging and must be red.
if [[ ${1:-} == --check-packaging ]]; then
  say "packaging self-check (no build)"
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  doc="$tmp/AppDir/usr/share/doc/abras"
  bin="$tmp/bin"
  desk="$tmp/desktop"
  win="$tmp/win"
  out="$tmp/out"
  mkdir -p "$doc" "$bin" "$desk" "$win" "$out"
  for b in "${SHIP_BINS[@]}" "${SHIP_LIBS[@]}"; do
    printf 'dummy\n' >"$bin/$b"
  done
  for e in "${SHIP_WIN[@]}" "${SHIP_WIN_LIBS[@]}"; do
    printf 'dummy\n' >"$win/$e"
  done
  printf 'dummy\n' >"$out/README-WINDOWS.txt"
  cp packaging/linux/abras.desktop packaging/linux/abras.svg "$desk/"
  stage_licenses "$doc"
  stage_licenses "$bin"
  stage_licenses "$desk"
  if [[ ${ABRAS_SABOTAGE_RELEASE_LICENSE_MISSING:-0} == "1" || ${ABRAS_SABOTAGE_RELEASE_LICENSE_MISSING:-0} == "true" ]]; then
    rm -f "$bin/NOTICE"
    printf 'SABOTAGE: removed NOTICE from %s\n' "$bin"
  fi
  verify_licenses "$doc"
  verify_licenses "$bin"
  verify_licenses "$desk"
  # The member lists are what the real run packs; the sabotage legs drop one
  # name from a list while the file still exists, so the membership assertion
  # below — not tar/zip failing on a missing file — is what turns red.
  tar_bins=("${SHIP_BINS[@]}")
  tar_libs=("${SHIP_LIBS[@]}")
  win_exes=("${SHIP_WIN[@]}")
  win_libs=("${SHIP_WIN_LIBS[@]}")
  if [[ ${ABRAS_SABOTAGE_RELEASE_TARBALL_BIN_MISSING:-0} == "1" || ${ABRAS_SABOTAGE_RELEASE_TARBALL_BIN_MISSING:-0} == "true" ]]; then
    tar_bins=("${tar_bins[@]:1}")
    printf 'SABOTAGE: bin.tar.gz member list drops %s\n' "${SHIP_BINS[0]}"
  fi
  if [[ ${ABRAS_SABOTAGE_RELEASE_TARBALL_LIB_MISSING:-0} == "1" || ${ABRAS_SABOTAGE_RELEASE_TARBALL_LIB_MISSING:-0} == "true" ]]; then
    tar_libs=("${tar_libs[@]:1}")
    printf 'SABOTAGE: bin.tar.gz member list drops %s\n' "${SHIP_LIBS[0]}"
  fi
  if [[ ${ABRAS_SABOTAGE_RELEASE_ZIP_BIN_MISSING:-0} == "1" || ${ABRAS_SABOTAGE_RELEASE_ZIP_BIN_MISSING:-0} == "true" ]]; then
    win_exes=("${win_exes[@]:1}")
    printf 'SABOTAGE: Windows zip member list drops %s\n' "${SHIP_WIN[0]}"
  fi
  if [[ ${ABRAS_SABOTAGE_RELEASE_ZIP_LIB_MISSING:-0} == "1" || ${ABRAS_SABOTAGE_RELEASE_ZIP_LIB_MISSING:-0} == "true" ]]; then
    win_libs=("${win_libs[@]:1}")
    printf 'SABOTAGE: Windows zip member list drops %s\n' "${SHIP_WIN_LIBS[0]}"
  fi
  # Name the dummy artefacts exactly as the real ones, so the manifest check
  # below is the same code that guards the published set.
  printf 'dummy\n' >"$out/ABRAS-0.0.0-x86_64.AppImage"
  tarball "$bin" "$out/abras-0.0.0-linux-x86_64.tar.gz" \
    "${tar_bins[@]}" "${tar_libs[@]}" "${LICENSE_FILES[@]}"
  tarball "$desk" "$out/abras-0.0.0-linux-x86_64-desktop.tar.gz" abras.desktop abras.svg "${LICENSE_FILES[@]}"
  make_windows_zip "$win" "$out" "0.0.0" "${win_exes[@]}" "${win_libs[@]}"
  for a in abras-0.0.0-linux-x86_64.tar.gz abras-0.0.0-linux-x86_64-desktop.tar.gz; do
    # Capture the member list first: `tar | grep -q` under `pipefail` reports
    # 141 when grep exits on the match and tar takes SIGPIPE, which would look
    # like a missing member.
    members=$(tar -tzf "$out/$a")
    for f in "${LICENSE_FILES[@]}"; do
      grep -qx "$f" <<<"$members" ||
        { echo "packaging self-check: $a is missing $f" >&2; exit 1; }
    done
  done
  if [[ ${ABRAS_SABOTAGE_RELEASE_ARTEFACT_MISSING:-0} == "1" || ${ABRAS_SABOTAGE_RELEASE_ARTEFACT_MISSING:-0} == "true" ]]; then
    rm -f "$out/README-WINDOWS.txt"
    printf 'SABOTAGE: removed README-WINDOWS.txt from %s\n' "$out"
  fi
  # The same name/count/member check the real run applies to dist/; the
  # artefact-missing sabotage leg above must turn this red.
  verify_artefact_manifest "$out" "0.0.0"
  printf 'packaging self-check: PASS (%d binaries + %d plugin libs + %d licence files in the Linux tarball; %d binaries + %d plugin libs + %d licence files in the Windows zip; licences in the AppImage doc dir)\n' \
    "${#SHIP_BINS[@]}" "${#SHIP_LIBS[@]}" "${#LICENSE_FILES[@]}" \
    "${#SHIP_WIN[@]}" "${#SHIP_WIN_LIBS[@]}" "${#LICENSE_FILES[@]}"
  printf '  linux tarball: %s\n' "$(tar -tzf "$out/abras-0.0.0-linux-x86_64.tar.gz" | sort | tr '\n' ' ')"
  printf '  windows zip:   %s\n' "$(python3 -c 'import sys, zipfile; print("\n".join(zipfile.ZipFile(sys.argv[1]).namelist()))' \
    "$out/abras-0.0.0-windows-x86_64.zip" | sort | tr '\n' ' ')"
  exit 0
fi

# ---------------------------------------------------- late-bus release gate ----
# The `#[ignore]`d Stage-2/3 late-bus tests are skipped by the workspace suite
# and were run by no gate. The audit found 13 (6 + 4 + 3); the E17 lane keeps
# adding release-measurement probes under the same `e17_` family, and those are
# exactly the tests that would otherwise escape every gate, so the family filter
# carries them too. Every one owns a production-width case: a 2,176-filter x
# 64-HOA fold, two or three 17-channel engine renders, a timing probe, or an
# FDTD/direct-refresh design measurement. `--ignored` on the whole workspace
# would also run the unrelated ignored tests (e.g. the ControlRoom kernel-bank
# digest), so this gate names the family filters instead:
#
#   * --test late_bus_contract --ignored          6 tests
#   * --lib late_hoa_bus_ --ignored               4 tests (one needs CUDA)
#   * --lib e17_ --ignored                        the E17 probe family (3 audited)
#
# Env prerequisites:
#   * release profile: the budgets and tolerances are release numbers.
#   * ABRAS_REQUIRE_CUDA_TESTS: only the Stage-3 GPU dispatch contract and the
#     GPU hop bench consult it. Unset on a CPU-only host they print their skip
#     reason; any non-empty, non-`0` value on a CUDA host makes a missing
#     runtime/device a hard failure. Nothing else in this set needs a GPU.
#   * --test-threads=1: the fold tests each allocate ~544 MiB of filter spectra
#     and the CUDA legs share one process-wide device context.
# The tests read no external fixture and spawn no ffmpeg: their banks, folds
# and decoders are generated in-process, so there is nothing to go silently
# missing.
late_bus_gate() {
  local cuda=${ABRAS_REQUIRE_CUDA_TESTS:-unset (device legs skip loudly)}
  say "late-bus / E17 release probes (--ignored; ABRAS_REQUIRE_CUDA_TESTS=$cuda)"
  # 6: stage2_zero_bypass_is_bit_identical_to_binauralplus,
  #    stage2_fold_matches_bake_at_head_bin_frequencies,
  #    stage2_rotation_is_observable_at_yaw30,
  #    stage2_engage_disengage_fade_is_sample_continuous,
  #    stage3_gpu_dispatch_is_bit_identical_to_cpu,
  #    level_grid_decode_characterization.
  CARGO_TARGET_DIR=target-rel \
    cargo test --release --locked "${CARGO_CFG[@]}" -p abras-core --features cuda \
    --test late_bus_contract -- --ignored --nocapture --test-threads=1
  # 4: late_hoa_bus_bench_hops_fits_the_hop_budget (CUDA),
  #    late_hoa_bus_fold_matches_bake_at_world_space_width,
  #    late_hoa_bus_time_domain_at_world_space_width,
  #    late_hoa_bus_decode_grid_cost_probe. The filter cannot pull in the
  #    non-ignored engine tests: --ignored intersects it.
  CARGO_TARGET_DIR=target-rel \
    cargo test --release --locked "${CARGO_CFG[@]}" -p abras-core --features cuda \
    --lib late_hoa_bus_ -- --ignored --nocapture --test-threads=1
  # The E17 probe family: the audited three (e17_direct_early_synthesis_
  # cost_probe, e17_early_fold_rotation_cost_probe, e17_early_fold_build_probe)
  # plus any ignored E17 measurement probe added later. The runner names every
  # test it executes, so the membership is visible in the gate log.
  CARGO_TARGET_DIR=target-rel \
    cargo test --release --locked "${CARGO_CFG[@]}" -p abras-core --features cuda \
    --lib e17_ -- --ignored --nocapture --test-threads=1
}

# ------------------------------------------------- verifier group coverage ----
# `--require-all` fails on a SKIP but cannot notice a group the binary does not
# contain: `wanted()` only dispatches the groups in that build's GROUPS table, so
# a stale or partially built verifier prints a clean run while silently omitting
# a family (an older 2026-12-03 build knew fewer groups; no binaries are
# tracked). The list below is the release surface — the 14 groups in
# abras-verify's `const GROUPS: [&str; 14]` — in the verifier's own order;
# `--help` is generated from GROUPS, so this check also catches a help line that
# drifted from the accepted set. The full flow calls it on the just-built
# `$L/abras-verify`; `--check-verify-groups [BIN]` runs the same check against an
# existing build without a full release.
VERIFY_GROUPS=(contraction asm acoustics cochlea localization blackwell ntt bem
  scan mastering coloration ballistic docs cuda)
verify_gate_groups() {
  local bin=$1 help listed g missing=()
  [[ -x "$bin" ]] || { echo "release.sh: verifier not executable: $bin" >&2; exit 1; }
  help=$("$bin" --help) || { echo "release.sh: $bin --help failed" >&2; exit 1; }
  listed=$(printf '%s\n' "$help" | sed -n 's/^groups: //p')
  [[ -n "$listed" ]] || { echo "release.sh: $bin --help prints no 'groups:' line" >&2; exit 1; }
  for g in "${VERIFY_GROUPS[@]}"; do
    case " $listed " in
      *" $g "*) ;;
      *) missing+=("$g") ;;
    esac
  done
  if ((${#missing[@]})); then
    echo "release.sh: $bin is missing verified group(s): ${missing[*]}" >&2
    echo "release.sh: --require-all would silently skip them, not fail; rebuild abras-verify from this tree" >&2
    echo "release.sh: $bin --help lists: groups: $listed" >&2
    exit 1
  fi
  printf 'verifier groups: all %d present: %s\n' "${#VERIFY_GROUPS[@]}" "$listed"
}

# Dry-run check of the group surface on an existing build: no freeze gate, no
# compile. The default is where a plain release build lands; the full flow calls
# verify_gate_groups on target-rel's just-built binary instead.
if [[ ${1:-} == --check-verify-groups ]]; then
  verify_gate_groups "${2:-target/release/abras-verify}"
  exit 0
fi

# ------------------------------------------------- PipeWire live gate --------
# The daemon-backed CLI test is `#[ignore]`d so a plain `cargo test` never skips
# it silently; this release step runs it explicitly. Run that way, a missing
# `pipewire` binary is a hard failure naming the `ABRAS_PIPEWIRE_BIN` lookup
# (`crates/abras-pipewire/tests/cli.rs`), never a skip. The plain workspace
# suite leaves it ignored (22 passed / 1 ignored) and is not the gate.
pipewire_gate() {
  say "live PipeWire daemon (--ignored; ABRAS_PIPEWIRE_BIN=${ABRAS_PIPEWIRE_BIN:-unset -> pipewire from PATH})"
  ABRAS_REQUIRE_FFMPEG_TESTS=1 RUSTFLAGS="" \
    cargo test --locked -p abras-pipewire --features test-support --test cli -- --ignored
}

# Run only the live PipeWire gate, with the same command as the full flow.
if [[ ${1:-} == --check-pipewire ]]; then
  pipewire_gate
  exit 0
fi

# Tools the script cannot do without, named here so a missing one fails now rather
# than forty lines into a build: jq reads the version out of `cargo metadata`,
# python3 rewrites the PE header and builds the deterministic zip, objdump
# disassembles the artefacts for the FMA guard below, the mingw strip removes the
# COFF symbol table from the shipped Windows executables (the host `strip` either
# fails on a PE or quietly does nothing), curl fetches linuxdeploy when the
# `.abras-cache` copy is absent, and ffmpeg is the runtime renderer the workspace
# tests exercise (their require switch is set below, so an absent ffmpeg is a
# failure, not a skipped integration test).
for t in jq python3 objdump x86_64-w64-mingw32-strip curl ffmpeg; do
  command -v "$t" >/dev/null 2>&1 ||
    { echo "release.sh: required tool not found on PATH: $t" >&2; exit 1; }
done

# ------------------------------------------------------------- freeze gate ----
# plan.md P7 §5: the freeze gate is policy until this script runs it, and a tag
# is the wrong place to discover a failed gate. Every gate is a hard failure:
# check-names --strict is the brand/name scrub including lead-owned files (source
# tree only; the binaries that ship are scanned after the build, below),
# check-licenses enforces AGPL-3.0-only and refuses stale permissive-licence
# claims on the source tree, check-patents enforces the third-party
# patent-citation ledger (docs/PATENT_CLEAN_MASTERING_SUITE.md), lean_gate
# re-extracts the NTT core, re-proves the 375-theorem Tier A/B registry
# (286 A / 89 B) and runs the 266-theorem handwritten gate against how a clean
# checkout builds them (its own toolchain pins live in hax.toml), and every
# grab-sources preset must still select its lane.
say "freeze gate: names, licences, patents, notices, Lean proofs, source bundles"
scripts/check-names.sh --strict --no-binaries
scripts/check-licenses.sh
scripts/check-patents.sh
# The third-party index must match the resolved graph before anything is packed;
# a stale file here would ship an obsolete attribution list in every artefact.
scripts/gen-third-party-notices.sh --check
scripts/lean_gate.sh
for lane in scan dsp math cuda; do
  out=$(scripts/grab-sources.sh --stat --out /dev/null --"$lane" 2>&1) ||
    { printf '%s\n' "$out" >&2; exit 1; }
  printf '  %-4s %s\n' "$lane" "${out%%$'\n'*}"
done

# `--remap-path-prefix` because a Rust release binary keeps the source paths of every
# panic message in .rodata, and `strip --strip-all` does not remove them. Without this,
# the same commit compiled in /home/runner/work/abras/abras and in a checkout on /mnt
# are different bytes for a reason that has nothing to do with the program.
export RUSTFLAGS="-C target-cpu=x86-64-v3 -C opt-level=3 -C llvm-args=-unroll-threshold=1000"
RUSTFLAGS="$RUSTFLAGS --remap-path-prefix=$here=/build --remap-path-prefix=${HOME:-/root}/.cargo=/cargo"
# Symbols stay in while the verifier runs — its disassembly guard reads them — and are
# stripped from the copies that actually ship, below.
CARGO_CFG=(--config 'profile.release.lto="thin"' --config 'profile.release.codegen-units=1'
  --config 'profile.release.strip="none"')
V=$(cargo metadata --no-deps --format-version 1 |
  jq -r '.packages[] | select(.name=="abras-gui") | .version')
# An empty or null version silently produced `abras--linux-x86_64.tar.gz` and an
# AppImage name nothing downstream could match; refuse to build unnamed artefacts.
[[ -n "$V" && "$V" != "null" ]] ||
  { echo "release.sh: cannot read the abras-gui version from cargo metadata" >&2; exit 1; }
# Run only the late-bus release probes: same flags/env as the full gate, no
# build of the shipping artefacts.
if [[ ${1:-} == --check-late-bus ]]; then
  late_bus_gate
  exit 0
fi
# Two refusals on the build path only; every check mode exits above. Both guard
# against artefacts whose sha256sums.txt certifies them while nothing downstream
# can tell they are wrong.
#  * A tag run must carry the version its tag names: release.yml titles the release
#    from GITHUB_REF_NAME while the artefact names come from cargo metadata, so a
#    mismatched tag would publish `v0.6.0`-labelled assets named `abras-0.5.0-*`.
#  * A dirty tree builds bytes no tag describes. CI checkouts are clean; this guards
#    a local run. Only tracked modifications refuse: ignored and untracked files
#    cannot enter a Cargo build or the explicit staging lists.
if [[ ${GITHUB_REF_TYPE:-} == tag ]]; then
  [[ ${GITHUB_REF_NAME:-} == "v$V" ]] ||
    { echo "release.sh: tag ${GITHUB_REF_NAME:-<unset>} does not match the workspace version v$V" >&2; exit 1; }
fi
if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
  echo "release.sh: tracked files have uncommitted changes; refusing to build a release from a dirty tree" >&2
  git status --short --untracked-files=no >&2
  exit 1
fi
dist="$here/dist"
rm -rf "$dist"
mkdir -p "$dist"

# The driver stack stays outside the bundle; everything else gets copied in.
EXCLUDES=()
for l in 'libGL*' 'libEGL*' 'libGLES*' 'libvulkan*' 'libdrm*' 'libgbm*' 'libxshmfence*' \
  'libwayland-client*' 'libwayland-cursor*' 'libX11*' 'libXext*' 'libpthread*' 'libc.*' \
  'libm.*' 'libdl*' 'librt*' 'ld-linux*' 'libresolv*' 'libdbus*' 'libudev*'; do
  EXCLUDES+=(--exclude-library "$l")
done

# ---------------------------------------------------------------- lint ----------
# This script checked the numerics for every flavour it ships and the lints for none, which
# is how a constant read only by the Linux mount parser got as far as CI and failed the
# Windows job: `cargo build` does not enforce the dead-code lint, and a host clippy cannot
# see code behind a cfg the host compiles away. Lint each target before staging anything, so
# a tag is never the first place a target-specific warning is read.
say "lint every target we ship"
# `cargo fmt --check --all` cannot run here: cargo-fmt rejects `edition = "future"`
# in cargo metadata before it checks a single file. fmt-gate.sh drives the same
# rustfmt (so rustfmt.toml and style_edition = "2027" still apply) over every
# tracked .rs file and exits nonzero with the file list on any diff.
"$here/scripts/fmt-gate.sh"
cargo clippy --locked --workspace --all-targets -- -D warnings
# The second lint CI runs: the shipped artefacts are CPU-only, but the
# cfg(feature = "cuda") offload must still compile, so a GPU-only bit-rot shows up
# before a tag. abras-cuda is pure Rust over cudarc's dynamic loading — nothing here
# invokes nvcc, and no GPU is needed; only the feature has to be enabled.
cargo clippy --locked --workspace --all-targets --features cuda -- -D warnings
if rustup target list --installed 2>/dev/null | grep -qx x86_64-pc-windows-gnu; then
  cargo clippy --locked --workspace --all-targets --exclude abras-pipewire \
    --target x86_64-pc-windows-gnu -- -D warnings
else
  printf 'WARN  x86_64-pc-windows-gnu std is not installed; the Windows lint is CI-only\n'
  printf '      rustup target add x86_64-pc-windows-gnu\n'
fi

# ---------------------------------------------------------------- linux ---------
say "linux x86-64-v3"
CARGO_TARGET_DIR=target-rel cargo build --release --locked "${CARGO_CFG[@]}" --workspace
L=target-rel/release

# The source scan above runs before anything is built; this one scans the
# binaries that actually ship. --require-binaries makes a missing one fatal —
# the workspace build just produced abras, abras-scan, abras-mcp and abras-gui.
scripts/check-names.sh --strict --require-binaries --binaries "$L"

# ci.yml only triggers on pushes to main and on pull requests, so a release tag can
# point at a commit whose suite never ran. Gate on the exact Linux suite CI runs
# (same empty RUSTFLAGS as CI's workflow env, same workspace selection): the
# artefacts are CPU-only, and a throwaway debug build is cheaper than shipping one
# untested line.
# The Windows suite stays CI-only — this host compiles the PE but cannot run it.
say "the workspace test suite (what CI's Linux job runs)"
ABRAS_REQUIRE_FFMPEG_TESTS=1 RUSTFLAGS="" cargo test --locked --workspace --features test-support

# The workspace suite leaves the daemon-backed PipeWire CLI test #[ignore]d;
# the release needs the live path, so it is its own step (see pipewire_gate).
pipewire_gate

# The workspace suite skips every #[ignore]d test; the release-only late-bus
# probes are gated here by exact filter (see late_bus_gate).
late_bus_gate

# The just-built verifier must advertise every release group before its own
# --require-all is trusted: a short group table is a silent skip, not a failure.
verify_gate_groups "$L/abras-verify"

say "the numerical contract, for exactly these flags"
# GPU-less hosts (this tag runner included) have no nvcc/cuobjdump, so the cuda
# group's missing-toolkit Info row is fatal under --require-all. Gate on the 13
# host groups here; the cuda group runs on GPU hardware (master-setup --cuda,
# the operator's verifier runs) and the 14-group surface check above is unchanged.
verify_groups=(--require-all)
for g in contraction asm acoustics cochlea localization blackwell ntt bem \
  scan mastering coloration ballistic docs; do
  verify_groups+=(--group "$g")
done
"$L/abras-verify" "${verify_groups[@]}" | tail -3

# The tracked Plus golden gate, on the release binary itself: its inputs come from
# the tracked LCG generator and its baseline from the tracked fixture. The
# --unit-switch leg runs inside the workspace suite above; here only the
# end-to-end render hashes are compared, on the binary these flags produced.
say "the Plus golden gate, on the release binary"
scripts/plus-golden.sh --check --bin "$L/abras"

# What ships is stripped; what was verified keeps its symbols. Strip first, then
# assemble, so nothing ends up packing an unstripped binary by accident.
say "stage the shipping binaries (stripped)"
bin="$dist/bin"
mkdir -p "$bin"
for b in "${SHIP_BINS[@]}"; do
  install -m755 "$L/$b" "$bin/"
  strip --strip-all "$bin/$b"
done
# The relay cdylibs are ET_DYN payloads, not processes; they get the executable
# bit only because a .so conventionally carries it. `strip --strip-all` keeps
# the exported entry points (ModuleEntry/GetPluginFactory/...) and the dynamic
# symbol table.
for l in "${SHIP_LIBS[@]}"; do
  install -m755 "$L/$l" "$bin/"
  strip --strip-all "$bin/$l"
done
# The licence set stages next to the shipping binaries; the tarball below packs
# them together and verify_licenses fails the run if one is absent.
stage_licenses "$bin"
verify_licenses "$bin"

say "AppImage"
appdir="$dist/ABRAS-$V.AppDir"
mkdir -p "$appdir/usr/bin" "$appdir/usr/share/applications" \
  "$appdir/usr/share/icons/hicolor/scalable/apps" "$appdir/usr/share/doc/abras"
for b in "${SHIP_BINS[@]}"; do
  install -m755 "$bin/$b" "$appdir/usr/bin/"
done
cp packaging/linux/abras.desktop "$appdir/usr/share/applications/"
cp packaging/linux/abras.svg "$appdir/usr/share/icons/hicolor/scalable/apps/"
cp packaging/linux/AppRun "$appdir/AppRun"
chmod +x "$appdir/AppRun"
cp README.md "$appdir/usr/share/doc/abras/"
stage_licenses "$appdir/usr/share/doc/abras"
verify_licenses "$appdir/usr/share/doc/abras"
ln -sf usr/share/icons/hicolor/scalable/apps/abras.svg "$appdir/.DirIcon"

# Cached outside dist, which is only ever the thing you upload. The tool is pinned
# to a dated release and checked against its digest before it is executed. The old
# `continuous` URL is a moving asset: a release run executed whatever upstream had
# published that minute, and the AppImage it produced was then certified by
# sha256sums and uploaded. A cached copy that fails the digest is discarded and
# fetched again, so a stale or tampered `.abras-cache` is never executed.
# LINUXDEPLOY=... overrides the tool (a local build) and skips the digest check.
LINUXDEPLOY_URL=https://github.com/linuxdeploy/linuxdeploy/releases/download/1-alpha-20251107-1/linuxdeploy-x86_64.AppImage
LINUXDEPLOY_SHA256=c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d
if [[ -n ${LINUXDEPLOY:-} ]]; then
  tool=$LINUXDEPLOY
else
  tool=$here/.abras-cache/linuxdeploy
  if ! { [[ -x $tool ]] && echo "$LINUXDEPLOY_SHA256  $tool" | sha256sum -c - >/dev/null 2>&1; }; then
    rm -f "$tool"
    curl -sSfL -o "$tool" --create-dirs "$LINUXDEPLOY_URL"
    echo "$LINUXDEPLOY_SHA256  $tool" | sha256sum -c - ||
      { echo "release.sh: linuxdeploy failed its pinned digest check: $tool" >&2; exit 1; }
  fi
  chmod +x "$tool"
fi
# Run with dist as the working directory: linuxdeploy writes the AppImage to the CWD and
# names it after the desktop file's Name= ("ABRAS" ->
# ABRAS-<ver>-x86_64.AppImage), so globbing for a guessed name is how an
# AppImage gets quietly left behind in the source tree.
# SOURCE_DATE_EPOCH is honoured by the AppImage tooling, so the squashfs carries a
# fixed timestamp instead of the minute this machine happened to run.
# The build log goes to target/, outside dist, so dist is only ever the upload set
# (and the log survives a failed run for diagnosis).
(
  cd "$dist"
  SOURCE_DATE_EPOCH=0 LINUXDEPLOY_OUTPUT_VERSION=$V APPIMAGE_EXTRACT_AND_RUN=1 NO_STRIP=true \
    "$tool" --appdir "$appdir" "${EXCLUDES[@]}" \
    --desktop-file "$here/packaging/linux/abras.desktop" \
    --icon-file "$here/packaging/linux/abras.svg" \
    --output appimage >"$here/target/linuxdeploy.log" 2>&1
)
if ! compgen -G "$dist/*.AppImage" >/dev/null; then
  echo "linuxdeploy produced no AppImage; last lines of its log:" >&2
  tail -20 "$here/target/linuxdeploy.log" >&2
  exit 1
fi
printf '  %s\n' "$dist"/*.AppImage

say "linux tarball (for a headless box or a server, no FUSE needed)"
tarball "$bin" "$dist/abras-$V-linux-x86_64.tar.gz" \
  "${SHIP_BINS[@]}" "${SHIP_LIBS[@]}" "${LICENSE_FILES[@]}"
desk="$dist/desktop"
mkdir -p "$desk"
cp packaging/linux/abras.desktop packaging/linux/abras.svg "$desk/"
stage_licenses "$desk"
verify_licenses "$desk"
tarball "$desk" "$dist/abras-$V-linux-x86_64-desktop.tar.gz" \
  abras.desktop abras.svg "${LICENSE_FILES[@]}"

# -------------------------------------------------------------- windows ---------
say "windows x86_64-pc-windows-gnu, same flags"
# `--no-insert-timestamp`: GNU ld writes the link time into the PE header's
# TimeDateStamp, which is 4 bytes at 0x88 and also feeds the image checksum — the
# whole difference between two builds of the same commit was those bytes.
RUSTFLAGS="$RUSTFLAGS -C link-arg=-Wl,--no-insert-timestamp" \
  CARGO_TARGET_DIR=target-win cargo build --release --locked "${CARGO_CFG[@]}" \
  --target x86_64-pc-windows-gnu --workspace --exclude abras-pipewire
W=target-win/x86_64-pc-windows-gnu/release
# GNU strip stamps the *current time* into TimeDateStamp even when the link already
# zeroed it, so the two PE header fields are normalised afterwards: the timestamp, and
# the image checksum that covers it — 0 means "not computed", which a plain application
# is allowed to say, and leaving the old value would mean a checksum over bytes that are
# no longer there.
zero_pe_stamps() {
  python3 - "$1" <<'PY'
import struct, sys
with open(sys.argv[1], "r+b") as f:
    f.seek(0x3C)
    (pe_off,) = struct.unpack("<I", f.read(4))
    f.seek(pe_off)
    if f.read(4) != b"PE\x00\x00":
        raise SystemExit(f"{sys.argv[1]}: missing PE signature at {pe_off:#x}")
    # COFF FileHeader.TimeDateStamp (+8) and OptionalHeader.CheckSum (+88)
    for off in (pe_off + 8, pe_off + 88):
        f.seek(off)
        f.write(b"\x00\x00\x00\x00")
PY
}
for e in "${SHIP_WIN[@]}" "${SHIP_WIN_LIBS[@]}"; do
  [[ -f $W/$e ]] || { echo "missing $W/$e" >&2; exit 1; }
  # Keep a symbol-bearing copy for the FMA guard below: mingw's `strip` removes the
  # COFF symbol table, and the guard needs the enclosing symbol name to tell project
  # code from rustc's own libm fma shim. Stripping does not change .text, so the
  # instructions checked are the instructions shipped.
  cp "$W/$e" "$W/$e.unstripped"
  # Stripped by the mingw binutils, not the host's — the wrong `strip` on a PE either
  # fails or quietly does nothing. It is checked for at the top of the script; a
  # failed strip is fatal rather than shipping an unstripped executable.
  x86_64-w64-mingw32-strip --strip-all "$W/$e"
  zero_pe_stamps "$W/$e"
done

cat >"$dist/README-WINDOWS.txt" <<EOF
ABRAS $V — Windows

  abras.exe       command line:  abras -o out -j 4 folder
  abras-gui.exe   the window
  abras-scan.exe  photogrammetry: DNG/RAW10 captures -> watertight head mesh
  abras-mcp.exe   MCP server over stdio for automation (see README "Use")
  abras-wasapi-daemon.exe
                  system-audio daemon: default-endpoint loopback capture ->
                  Plus binaural render to headphones
  abras_relay_clap.dll / abras_relay_vst3.dll
                  relay plugin shells; install them in the form your DAW host
                  scans for (a .clap file / a .vst3 bundle)

Needs ffmpeg on PATH (or set ABRAS_FFMPEG / ABRAS_FFPROBE). It is not bundled: it is a
separate GPL program, and shipping it here would oblige this archive to carry its
sources too. Any recent build works (ffmpeg encodes 16- and 24-bit FLAC
directly). Test what you have with:

  abras.exe --caps

Built for x86-64-v3 (AVX2 and later: Haswell/Excavator 2013+). On an older CPU use a
generic build instead — cargo build --release --locked.
EOF

# Deterministic zip with the five licence files; `make_windows_zip` re-checks
# the archive members and fails if any is absent.
make_windows_zip "$W" "$dist" "$V" "${SHIP_WIN[@]}" "${SHIP_WIN_LIBS[@]}"

# The publish set is complete only if every expected name exists, exactly one
# AppImage is present, and each archive carries every shipped binary. This has
# to run before the licence scan and sha256sum: both certify whatever files they
# find, so a missing archive would otherwise be blessed as a complete release.
say "artefact manifest"
verify_artefact_manifest "$dist" "$V"

# ------------------------------------------------------------- the guard --------
say "FMA guard over the artefacts themselves"
# The verifier already scanned the DSP it was built from; this scans the binaries
# that actually ship, including the PE. An FMA in project code would mean the
# release build drifted from what was verified.
#
# rustc 1.100 links compiler-builtins' libm, whose x86 `fma` implementation
# (`fma_with_fma`) is compiled with `#[target_feature(enable = "fma")]`. Every
# binary that pulls in std's libm now carries `vfmaddsd` instructions that
# implement fused multiply-add *for libm* — they are not a contraction of project
# arithmetic (abras never calls `mul_add`; the only call in the tree is the
# abras-verify `fma_probe` control, which still fails this guard). So each FMA is
# attributed to its enclosing symbol and compiler-builtins' own routines are
# exempt; an FMA anywhere else is still fatal.
#
# abras-scan additionally pulls the JPEG XL decode crates jxl_color/jxl_render in
# through DNG/JXL support; all 803 of its non-libm FMA sit inside those crates'
# mangled symbols (measured 2026-12-01). That exemption is scoped per call to
# this one binary and to the `jxl_` symbol prefix, so the other binaries never
# get it and an FMA in abras-scan's own code is still fatal.
fma_scan() {
  local f=$1 scope=${2:-} ins fma exempt counts
  # A stripped binary disassembles fine, but a scan that decoded nothing would also
  # report zero FMA and look like a pass, so the instruction count is asserted too.
  ins=$(objdump -d --no-show-raw-insn "$f" 2>/dev/null | grep -cE '^ ' || true)
  counts=$(objdump -d --no-show-raw-insn "$f" 2>/dev/null | awk -v scope="$scope" '
    /^[0-9a-f]+ <.*>:/ { exempt = ($0 ~ /compiler_builtins/) || (scope != "" && $0 ~ scope) }
    /(vfmadd|vfmsub|vfnmadd|vfnmsub)[a-z0-9]*[ \t]/ { if (exempt) skipped++; else fma++ }
    END { print fma + 0, skipped + 0 }')
  fma=${counts%% *}
  exempt=${counts##* }
  printf '  %-46s ins=%-7s fma=%-3s exempt=%s\n' \
    "$(basename "$f" .unstripped)" "${ins:-0}" "${fma:-0}" "${exempt:-0}"
  ((ins > 1000)) || { echo "  could not disassemble $(basename "$f") — the guard is not running" >&2; exit 1; }
  ((fma == 0)) || { echo "  FMA in project code — do not release" >&2; exit 1; }
}
# Scan symbol-bearing copies: the staged AppImage/tarball binaries are stripped,
# and strip does not change .text, so these are the bytes that ship.
fma_scan "$L/abras"
fma_scan "$L/abras-gui"
fma_scan "$L/abras-scan" 'jxl_'
fma_scan "$L/abras-mcp"
for l in "${SHIP_LIBS[@]}"; do
  fma_scan "$L/$l"
done
fma_scan "$W/abras.exe.unstripped"
fma_scan "$W/abras-gui.exe.unstripped"
fma_scan "$W/abras-scan.exe.unstripped" 'jxl_'
fma_scan "$W/abras-mcp.exe.unstripped"
fma_scan "$W/abras-wasapi-daemon.exe.unstripped"
for e in "${SHIP_WIN_LIBS[@]}"; do
  fma_scan "$W/$e.unstripped"
done
for e in "${SHIP_WIN[@]}" "${SHIP_WIN_LIBS[@]}"; do
  rm -f "$W/$e.unstripped"
done

say "artefacts"
# Staging trees are not deliverables; drop them so `dist` is exactly what gets uploaded.
rm -rf "$bin" "$appdir" "$desk"
# Licence conveyance is a property of the archives, not of the functions that made
# them: check each AppImage/tarball/zip's members for the licence files and for
# working-record or secret-material names (AGENTS.md, .env, keys, certs).
scripts/check-licenses.sh --artifacts "$dist"
(
  cd "$dist"
  find . -maxdepth 1 -type f ! -name sha256sums.txt ! -name files.txt -printf '%P\n' |
    sort >files.txt
  # coreutils' sha256sum has no --files-from, and a glob would skip nothing but also
  # choke on the staging directories, so feed it the list.
  xargs -a files.txt -d '\n' sha256sum -- >sha256sums.txt
  while read -r f; do
    printf '  %8s  %s\n' "$(du -h --apparent-size -- "$f" | cut -f1)" "$f"
  done <files.txt
  rm -f files.txt
)
printf '\n  (cd dist && sha256sum -c sha256sums.txt)\n'
