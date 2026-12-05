#!/usr/bin/env bash
# One-command master setup for ABRAS on a fresh Linux host.
#
# Takes a fresh host to a working install and prints `ready`:
#   1. preflight: repo layout, version, required tools
#   2. detect: nvcc + NVIDIA device -> CUDA feature, else clean CPU fallback
#   3. build: the optimized x86-64-v3 flavour proven bit-exact by
#      scripts/build-optimized.sh (target-v3, thin LTO, one codegen unit)
#   4. verify: `abras-verify --require-all`; a failure stops the setup with a
#      non-zero exit *before* anything is installed
#   5. install: abras, abras-scan, abras-gui, abras-mcp (and abras-pipewire when
#      the daemon is enabled) into the prefix; every replaced file is kept as
#      `<name>.pre-<stamp>.bak`
#   6. daemon: write the systemd user unit for the PipeWire virtual sink
#      (skipped when the daemon is disabled, see --no-daemon)
#   7. profile: `abras-scan --burst` when --capture is given, then a
#      `abras-profile/2` bundle; otherwise the default synthesized-HRTF profile
#   8. daemon: enable/start the unit when this session runs PipeWire
#      (skipped when the daemon is disabled)
#   9. ready
#
# Every step is idempotent: a rerun rebuilds, re-verifies, and replaces the
# installed files with fresh backups of what was there. `--dry-run` prints the
# exact commands without executing any of them.
#
# Usage: scripts/master-setup.sh [--dry-run] [--yes] [--prefix DIR]
#                               [--cuda auto|on|off] [--capture DIR]
#                               [--ref-opcodes FILE] [--layout NAME]
#                               [--no-daemon] [--only-profile] [--mcp-hint]
#
# `--no-daemon` (or an existing <config>/abras/daemon-disabled marker) runs the
# offline renderer only: abras-pipewire, the unit and the enable/start steps are
# skipped, the marker is written so later reruns stay daemon-less, and any
# abras-pipewire binary or unit left behind by an earlier daemon-enabled install
# is removed (its .bak files are left alone). Delete the marker to re-enable the
# daemon.
#
# `--only-profile` runs step 7 alone against an existing install (used by the
# abras-mcp `profile_create` tool): it never builds, verifies or installs.
#   ABRAS_INSTALL_DIR             default prefix (~/.local/bin)
#   ABRAS_MASTER_SETUP_SKIP_BUILD=1|true   test hook: skip step 3 (binaries must exist)
#   ABRAS_MASTER_SETUP_VERIFY_BIN ABS test hook: verifier to run (absolute path)
#   ABRAS_MASTER_SETUP_LOG_DIR    default <repo>/target/agent-logs/master-setup
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"

# The unit's Documentation= must point at the checkout that owns the release,
# not at the worktree this script happens to run from: git-common-dir is the
# main checkout's .git even when this script lives in a linked worktree.
main_root=$here
if git_common=$(git -C "$here" rev-parse --path-format=absolute --git-common-dir 2>/dev/null); then
  candidate=$(dirname "$git_common")
  [[ $candidate = /* ]] && main_root=$candidate
fi

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

die() {
  echo "master-setup: $*" >&2
  exit 1
}

dry_run=0
assume_yes=0
mcp_hint=0
only_profile=0
no_daemon=0
prefix="${ABRAS_INSTALL_DIR:-${HOME:-}/.local/bin}"
cuda=auto
capture=""
ref_opcodes=""
layout=stereo

while (($#)); do
  case "$1" in
    --dry-run) dry_run=1; shift ;;
    --yes | -y) assume_yes=1; shift ;;
    --prefix)
      prefix=${2:?--prefix needs a directory}
      shift 2
      ;;
    --prefix=*) prefix=${1#*=}; shift ;;
    --cuda)
      cuda=${2:?--cuda needs auto, on or off}
      shift 2
      ;;
    --cuda=*) cuda=${1#*=}; shift ;;
    --capture)
      capture=${2:?--capture needs a directory}
      shift 2
      ;;
    --capture=*) capture=${1#*=}; shift ;;
    --ref-opcodes)
      ref_opcodes=${2:?--ref-opcodes needs a file}
      shift 2
      ;;
    --ref-opcodes=*) ref_opcodes=${1#*=}; shift ;;
    --layout)
      layout=${2:?--layout needs a name}
      shift 2
      ;;
    --layout=*) layout=${1#*=}; shift ;;
    --mcp-hint) mcp_hint=1; shift ;;
    --only-profile) only_profile=1; shift ;;
    --no-daemon) no_daemon=1; shift ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "master-setup: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Checked here, after --help has had its chance to exit, and before any step
# uses $HOME: the old check sat behind unguarded ${HOME} expansions, so an
# unset HOME died with bash's "unbound variable" instead of this message.
[[ -n ${HOME:-} && -d ${HOME:-} ]] || die "HOME is unset or not a directory"

case "$cuda" in auto | on | off) ;; *) die "--cuda must be auto, on or off" ;; esac
[[ $layout =~ ^[A-Za-z0-9._-]+$ ]] || die "--layout: invalid name: $layout"
[[ -n $prefix ]] || die "--prefix must not be empty"
# ExecStart= needs an absolute path. Resolve a relative --prefix against the
# repo now, which is also the cwd install runs from, so the unit and the
# installed files agree no matter where the caller stands.
[[ $prefix = /* ]] || prefix="$here/$prefix"
[[ -f Cargo.toml ]] || die "not an ABRAS repo root: $here"
version=$(sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n1)
: "${version:?could not read the workspace version from Cargo.toml}"
log_dir="${ABRAS_MASTER_SETUP_LOG_DIR:-$here/target/agent-logs/master-setup}"
config_home="${XDG_CONFIG_HOME:-${HOME:-}/.config}"
cache_dir="${XDG_CACHE_HOME:-${HOME:-}/.cache}/abras-setup"
mesh_out="$cache_dir/head.obj"
profile_out="$config_home/abras/profile.json"
unit_path="$config_home/systemd/user/abras-pipewire.service"
# Persisted operator choice: the daemon was removed on purpose. Honor it on
# every rerun so --prefix installs never resurrect the unit.
daemon_marker="$config_home/abras/daemon-disabled"
if [[ -e $daemon_marker ]]; then
  no_daemon=1
fi
verify_bin="${ABRAS_MASTER_SETUP_VERIFY_BIN:-}"
if [[ -n $verify_bin ]]; then
  [[ $verify_bin = /* ]] || die "ABRAS_MASTER_SETUP_VERIFY_BIN must be an absolute path"
  [[ -x $verify_bin ]] || die "ABRAS_MASTER_SETUP_VERIFY_BIN is not executable: $verify_bin"
fi
if [[ -n $capture ]]; then
  [[ -d $capture ]] || die "--capture: not a directory: $capture"
elif [[ -n $ref_opcodes ]]; then
  die "--ref-opcodes needs --capture (it configures the scan)"
fi
if [[ -n $ref_opcodes ]]; then
  [[ -f $ref_opcodes ]] || die "--ref-opcodes: not a file: $ref_opcodes"
fi

stamp=$(date +%Y%m%d_%H%M%S)

if ((mcp_hint)); then
  cat <<EOF
abras-mcp is installed at $prefix/abras-mcp and speaks MCP over stdio.
It is never started by the daemon or the GUI; point an MCP host at it, e.g.
(claude_desktop_config.json / another MCP client):

  {
    "mcpServers": {
      "abras": {
        "command": "$prefix/abras-mcp",
        "args": ["--repo", "$here"]
      }
    }
  }

Add "--enable-writes" to args to allow the mutating setup tools (next wave);
the server is read-only by default.
EOF
  exit 0
fi

run() {
  local rendered
  rendered=$(printf '%q ' "$@")
  if ((dry_run)); then
    echo "WOULD $rendered"
    return 0
  fi
  mkdir -p "$log_dir"
  printf '+ %s\n' "$rendered" | tee -a "$log_dir/commands.log"
  "$@"
}

total=9
step() { printf '\n== [%d/%d] %s\n' "$1" "$total" "$2"; }

# Quote one argv word for a systemd ExecStart= line. Words made only of path
# and flag characters pass through; anything else is double-quoted, with `\`
# and `"` escaped and `%` doubled so specifier expansion yields a literal `%`.
systemd_quote() {
  local s=$1
  if [[ $s =~ ^[A-Za-z0-9_./:@+-]+$ ]]; then
    printf '%s' "$s"
    return 0
  fi
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//%/%%}
  printf '"%s"' "$s"
}

first_run_profile() {
  step 7 "first-run profile ($profile_out)"
  if [[ -n $capture ]]; then
    printf 'capture: %s -> %s\n' "$capture" "$mesh_out"
    if ((dry_run)); then
      echo "WOULD install -d $cache_dir"
      if [[ -n $ref_opcodes ]]; then
        echo "WOULD $prefix/abras-scan --burst $capture --ref-opcodes $ref_opcodes --out $mesh_out"
      else
        echo "WOULD $prefix/abras-scan --burst $capture --out $mesh_out"
      fi
    else
      install -d "$cache_dir"
      if [[ -n $ref_opcodes ]]; then
        run "$prefix/abras-scan" --burst "$capture" --ref-opcodes "$ref_opcodes" --out "$mesh_out"
      else
        run "$prefix/abras-scan" --burst "$capture" --out "$mesh_out"
      fi
    fi
  else
    echo "no --capture: the default synthesized-HRTF profile will be written"
  fi
  if ((dry_run)); then
    if [[ -e $profile_out ]]; then
      echo "WOULD cp -a $profile_out $profile_out.pre-<stamp>.bak"
    fi
    if [[ -n $capture ]]; then
      echo "WOULD $prefix/abras --mode plus --head-mesh $mesh_out --profile-save $profile_out"
    else
      echo "WOULD $prefix/abras --mode plus --profile-save $profile_out"
    fi
  else
    install -d "$(dirname "$profile_out")"
    if [[ -e $profile_out ]]; then
      run cp -a "$profile_out" "$profile_out.pre-$stamp.bak"
    fi
    if [[ -n $capture ]]; then
      run "$prefix/abras" --mode plus --head-mesh "$mesh_out" --profile-save "$profile_out"
    else
      run "$prefix/abras" --mode plus --profile-save "$profile_out"
    fi
  fi
}

# Test hook: skip the build only for an explicit `1`/`true`. Presence alone
# (`=0`, `false`, empty) must not skip it.
skip_build() {
  [[ ${ABRAS_MASTER_SETUP_SKIP_BUILD:-0} == "1" || ${ABRAS_MASTER_SETUP_SKIP_BUILD:-0} == "true" ]]
}

step 1 "preflight"
printf 'repo:    %s\nversion: %s\nprefix:  %s\n' "$here" "$version" "$prefix"
[[ -f Cargo.lock ]] || die "Cargo.lock is missing; this is not a release checkout"
if ! skip_build && ((only_profile == 0)); then
  command -v cargo >/dev/null 2>&1 || die "cargo not found; install the Rust toolchain first"
fi
command -v install >/dev/null 2>&1 || die "install(1) not found"

if ((!dry_run && !assume_yes)); then
  [[ -t 0 ]] || die "stdin is not a terminal; pass --yes for a non-interactive run"
  read -r -p "Proceed with ABRAS $version setup (the build can take several minutes)? [y/N] " reply
  [[ $reply == [yY]* ]] || die "aborted"
fi

if ((only_profile)); then
  [[ -x $prefix/abras ]] || die "profile-only: $prefix/abras is not installed (run the full setup first)"
  if [[ -n $capture ]]; then
    [[ -x $prefix/abras-scan ]] || die "profile-only: $prefix/abras-scan is not installed (run the full setup first)"
  fi
  first_run_profile
  echo "profile: $profile_out"
  exit 0
fi

if ((no_daemon)); then
  if [[ -e $daemon_marker ]]; then
    echo "daemon: disabled (marker $daemon_marker)"
  elif ((dry_run)); then
    echo "WOULD mark the daemon disabled: $daemon_marker"
  else
    install -d "$(dirname "$daemon_marker")"
    : >"$daemon_marker"
    echo "daemon disabled: wrote $daemon_marker"
  fi
fi

step 2 "detect GPU acceleration"
cuda_available=0
if command -v nvcc >/dev/null 2>&1 &&
  { timeout 10 nvidia-smi -L >/dev/null 2>&1 || [[ -e /dev/nvidiactl ]]; }; then
  cuda_available=1
fi
use_cuda=0
case "$cuda" in
  auto)
    ((cuda_available)) && use_cuda=1
    ;;
  on)
    ((cuda_available)) || die "--cuda on but no working nvcc + NVIDIA device was found"
    use_cuda=1
    ;;
  off) use_cuda=0 ;;
esac
build_features=()
if ((use_cuda)); then
  build_features=(--features cuda)
fi
printf 'cuda: %s (nvcc+device: %s)\n' \
  "$( ((use_cuda)) && echo "enabled --features cuda" || echo "disabled, CPU path" )" \
  "$( ((cuda_available)) && echo yes || echo no )"

step 3 "optimized build"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target-v3}"
export RUSTFLAGS="-C target-cpu=x86-64-v3 -C opt-level=3 -C llvm-args=-unroll-threshold=1000"
lto=(--config 'profile.release.lto="thin"' --config 'profile.release.codegen-units=1')
if skip_build; then
  echo "ABRAS_MASTER_SETUP_SKIP_BUILD=1|true: skipping the build (test hook)"
else
  # Same nightly refresh the other build scripts run: rust-toolchain.toml floats
  # on the unversioned nightly channel, so a stale local toolchain would
  # otherwise compile here without the update release.sh/build-install.sh do.
  run ./scripts/toolchain-update.sh
  printf 'RUSTFLAGS=%q CARGO_TARGET_DIR=%q\n' "$RUSTFLAGS" "$CARGO_TARGET_DIR"
  run cargo build --release --locked "${lto[@]}" --workspace --bins "${build_features[@]}"
fi

# Same surface release.sh gates on: every group --require-all must collect has
# to be advertised by --help. A stub (e.g. /bin/true) prints no groups line and
# a stale build silently misses groups; both must stop the setup before install.
VERIFY_GROUPS=(contraction asm acoustics cochlea localization blackwell ntt bem
  scan mastering coloration ballistic docs cuda)
verify_gate_groups() {
  local bin=$1 help listed g missing=()
  [[ -x $bin ]] || die "verifier not executable: $bin"
  help=$("$bin" --help) || die "verifier --help failed: $bin"
  listed=$(printf '%s\n' "$help" | sed -n 's/^groups: //p')
  [[ -n $listed ]] || die "verifier $bin --help prints no 'groups:' line (stub or stale build)"
  for g in "${VERIFY_GROUPS[@]}"; do
    case " $listed " in
      *" $g "*) ;;
      *) missing+=("$g") ;;
    esac
  done
  if ((${#missing[@]})); then
    die "verifier $bin is missing verified group(s): ${missing[*]} (--require-all would silently skip them)"
  fi
  printf 'verifier groups: all %d present\n' "${#VERIFY_GROUPS[@]}"
}

step 4 "numerical contract (abras-verify --require-all)"
if [[ -z $verify_bin ]]; then
  # CARGO_TARGET_DIR may be absolute (cargo accepts both); only a relative one
  # is anchored at the repo. Unconditionally prefixing $here produced
  # $repo//abs/path, which no build ever writes.
  if [[ $CARGO_TARGET_DIR = /* ]]; then
    verify_bin="$CARGO_TARGET_DIR/release/abras-verify"
  else
    verify_bin="$here/$CARGO_TARGET_DIR/release/abras-verify"
  fi
fi
# The cuda group's single-kernel SASS audit needs nvcc/cuobjdump. A `--cuda off`
# install must not fail --require-all on the missing-toolkit informational row;
# gate on the 13 host groups instead. CUDA-enabled builds still run all 14.
verify_args=(--require-all)
if ((!use_cuda)); then
  for g in "${VERIFY_GROUPS[@]}"; do
    if [[ $g != cuda ]]; then
      verify_args+=(--group "$g")
    fi
  done
fi
if ((dry_run)); then
  echo "WOULD check verifier groups: $verify_bin --help"
  echo "WOULD $verify_bin ${verify_args[*]}  (log: $log_dir/verify.log)"
else
  verify_gate_groups "$verify_bin"
  mkdir -p "$log_dir"
  set +e
  "$verify_bin" "${verify_args[@]}" >"$log_dir/verify.log" 2>&1
  verify_status=$?
  set -e
  printf 'verify exit=%d\n' "$verify_status" >"$log_dir/verify.status"
  if ((verify_status != 0)); then
    echo "master-setup: verification FAILED (exit $verify_status); nothing was installed" >&2
    echo "log: $log_dir/verify.log" >&2
    tail -n 20 "$log_dir/verify.log" >&2 || true
    exit 1
  fi
  echo "verify: PASS ($(wc -l <"$log_dir/verify.log") log lines)"
fi

step 5 "install into $prefix"
bins=(abras abras-scan abras-gui abras-mcp)
if ((!no_daemon)); then
  bins=(abras abras-scan abras-gui abras-pipewire abras-mcp)
fi
if ((dry_run)); then
  for bin in "${bins[@]}"; do
    echo "WOULD install -m 0755 $CARGO_TARGET_DIR/release/$bin $prefix/$bin (backup: $prefix/$bin.pre-<stamp>.bak when present)"
  done
else
  install -d "$prefix"
  for bin in "${bins[@]}"; do
    src="$CARGO_TARGET_DIR/release/$bin"
    [[ -x $src ]] || die "missing built binary: $src"
    if [[ -e $prefix/$bin ]]; then
      run cp -a "$prefix/$bin" "$prefix/$bin.pre-$stamp.bak"
    fi
    run install -m 0755 "$src" "$prefix/$bin"
  done
fi

step 6 "daemon unit ($unit_path)"
if ((no_daemon)); then
  echo "daemon disabled: unit not written"
  # A previous daemon-enabled install leaves the daemon binary and the unit
  # behind; --no-daemon (or the marker) is the operator asking for them gone,
  # not merely asking not to add them. Only touch what is actually there, so a
  # daemon-less rerun stays idempotent and makes no systemctl calls.
  stale_bin="$prefix/abras-pipewire"
  if [[ -e $stale_bin ]]; then
    run rm -f "$stale_bin"
    ((dry_run)) || echo "removed stale daemon binary $stale_bin"
  fi
  if [[ -e $unit_path ]]; then
    if command -v systemctl >/dev/null 2>&1; then
      run systemctl --user disable --now abras-pipewire.service ||
        echo "warning: could not disable abras-pipewire.service; removing the unit file anyway" >&2
    fi
    run rm -f "$unit_path"
    ((dry_run)) || echo "removed daemon unit $unit_path"
    if command -v systemctl >/dev/null 2>&1; then
      run systemctl --user daemon-reload
    fi
  fi
else
  # ExecStart is argv, not a string: quote each word so a prefix (or mesh
  # path) containing spaces stays one executable/argument to systemd.
  unit_argv=("$prefix/abras-pipewire" --connect --layout "$layout")
  if [[ -n $capture ]]; then
    unit_argv+=(--head-mesh "$mesh_out")
  fi
  unit_exec=""
  for unit_arg in "${unit_argv[@]}"; do
    unit_exec+="$(systemd_quote "$unit_arg") "
  done
  unit_exec=${unit_exec% }
  unit_body=$(cat <<EOF
[Unit]
Description=ABRAS binaural renderer (PipeWire virtual sink)
Documentation=file://$main_root/README.md
After=pipewire.service wireplumber.service
Wants=pipewire.service
PartOf=pipewire.service

[Service]
Type=simple
ExecStart=$unit_exec
Restart=on-failure
RestartSec=2
Slice=session.slice

[Install]
WantedBy=pipewire.service
EOF
)
  if ((dry_run)); then
    echo "WOULD write $unit_path:"
    printf '%s\n' "$unit_body" | sed 's/^/    /'
  else
    install -d "$(dirname "$unit_path")"
    if [[ -e $unit_path ]]; then
      run cp -a "$unit_path" "$unit_path.pre-$stamp.bak"
    fi
    printf '%s\n' "$unit_body" >"$unit_path"
    echo "wrote $unit_path"
    if command -v systemctl >/dev/null 2>&1; then
      run systemctl --user daemon-reload
    else
      echo "warning: systemctl not found; unit written but not reloaded" >&2
    fi
  fi
fi

first_run_profile

step 8 "start daemon"
if ((no_daemon)); then
  echo "daemon disabled: enable/start skipped"
elif ! command -v systemctl >/dev/null 2>&1; then
  echo "warning: systemctl not found; unit installed but not started" >&2
elif ! systemctl --user is-active --quiet pipewire.service 2>/dev/null; then
  echo "warning: pipewire.service is not active in this session; enabling without starting" >&2
  run systemctl --user enable abras-pipewire.service
else
  run systemctl --user enable --now abras-pipewire.service
fi

step 9 "ready"
if ((dry_run)); then
  echo "WOULD report ready: ABRAS $version in $prefix (profile: $profile_out)"
else
  "$prefix/abras" --version
  echo "ready: ABRAS $version installed in $prefix"
  echo "profile: $profile_out"
  echo "logs:    $log_dir"
fi
