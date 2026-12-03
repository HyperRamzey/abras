#!/usr/bin/env bash
# Contract tests for scripts/master-setup.sh's installer gates.
#
# Everything runs inside a mktemp tree: HOME, XDG_CONFIG_HOME, XDG_CACHE_HOME,
# --prefix, CARGO_TARGET_DIR and ABRAS_MASTER_SETUP_LOG_DIR all point there, and
# a mock `systemctl` is first on PATH, so no real unit file is written and no
# real service is enabled, started, or restarted. The host is only read:
# `systemctl --user is-enabled` before/after (M3) and `systemd-analyze verify`
# on the generated temp unit (M7).
#
# Covered:
#   M3  daemon-disabled marker / --no-daemon: rerun never writes the unit,
#       never installs abras-pipewire, never calls systemctl
#   M5  verifier gate rejects a stub (no `groups:` line) and a verifier
#       missing a release group; a complete verifier is accepted
#   M6  an absolute CARGO_TARGET_DIR resolves the default verifier path
#   M7  a prefix with a space is quoted in ExecStart; a relative --prefix
#       becomes absolute in the unit
#   M8  --no-daemon removes a stale abras-pipewire binary and unit left by an
#       earlier daemon-enabled install; dry-run reports without changing
#       anything, and a second daemon-less run makes no systemctl calls
#
# Usage: scripts/master-setup-tests.sh
# Exit: 0 all pass, 1 any failure.
# ABRAS_MASTER_SETUP_TEST_SCRIPT=/abs/path overrides the script under test;
# used to run the red leg against the pre-fix script from git HEAD.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
setup="${ABRAS_MASTER_SETUP_TEST_SCRIPT:-$here/scripts/master-setup.sh}"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/abras-master-setup-tests.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

pass=0
fail=0
ok() { printf 'PASS %-44s %s\n' "$1" "${2:-}"; pass=$((pass + 1)); }
bad() { printf 'FAIL %-44s %s\n' "$1" "$2" >&2; fail=$((fail + 1)); }
expect() { # name condition...
  local name=$1
  shift
  if "$@"; then ok "$name"; else bad "$name" "assertion failed"; fi
}

for tool in timeout mktemp sed grep cp install systemd-analyze; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "master-setup-tests: missing required tool: $tool" >&2
    exit 1
  }
done
[[ -x /bin/true ]] || {
  echo "master-setup-tests: /bin/true is required for the M5 stub leg" >&2
  exit 1
}

base_path=$PATH
real_systemctl=$(command -v systemctl || true)
sys_state() {
  if [[ -z $real_systemctl ]]; then
    printf 'no-systemctl'
    return 0
  fi
  local out rc
  set +e
  out=$(timeout 10 "$real_systemctl" --user is-enabled abras-pipewire.service 2>&1)
  rc=$?
  set -e
  printf '%s rc=%d' "$out" "$rc"
}

# ---------------------------------------------------------------- fixtures --
mockbin="$tmp/mockbin"
mkdir -p "$mockbin"
cat >"$mockbin/systemctl" <<'SH'
#!/bin/sh
printf '%s\n' "$*" >>"${SYSTEMCTL_LOG:?}"
case "$*" in *is-active*) exit 0 ;; esac
exit 0
SH
chmod +x "$mockbin/systemctl"

VERIFY_GROUPS_LINE='groups: contraction asm acoustics cochlea localization blackwell ntt bem scan mastering coloration ballistic docs cuda'
good_verify="$tmp/good-abras-verify"
cat >"$good_verify" <<SH
#!/bin/sh
if [ "\${1:-}" = "--help" ]; then
  echo "$VERIFY_GROUPS_LINE"
  exit 0
fi
printf 'ran %s\n' "\$*" >>"\${VERIFY_MARK:?}"
exit 0
SH
chmod +x "$good_verify"

bad_verify="$tmp/bad-abras-verify" # complete --help minus cuda
cat >"$bad_verify" <<SH
#!/bin/sh
if [ "\${1:-}" = "--help" ]; then
  echo 'groups: contraction asm acoustics cochlea localization blackwell ntt bem scan mastering coloration ballistic docs'
  exit 0
fi
printf 'ran %s\n' "\$*" >>"\${VERIFY_MARK:?}"
exit 0
SH
chmod +x "$bad_verify"

stale_verify="$tmp/stale-abras-verify" # 12 groups: matches the real stale target-v3 surface
cat >"$stale_verify" <<SH
#!/bin/sh
if [ "\${1:-}" = "--help" ]; then
  echo 'groups: contraction asm acoustics cochlea localization blackwell ntt bem scan mastering coloration cuda'
  exit 0
fi
printf 'ran %s\n' "\$*" >>"\${VERIFY_MARK:?}"
exit 0
SH
chmod +x "$stale_verify"

make_target() { # $1=dir: dummy release/ with the five bins and a good verifier
  local dir=$1 b
  mkdir -p "$dir/release"
  for b in abras abras-scan abras-gui abras-pipewire abras-mcp; do
    printf '#!/bin/sh\necho "%s 0.5.0-beta.1"\n' "$b" >"$dir/release/$b"
    chmod +x "$dir/release/$b"
  done
  cp "$good_verify" "$dir/release/abras-verify"
}

reset_env() {
  rm -rf "$tmp/home" "$tmp/config" "$tmp/cache" "$tmp/logs" "$tmp/verify.mark"
  mkdir -p "$tmp/home" "$tmp/config"
  export HOME="$tmp/home"
  export XDG_CONFIG_HOME="$tmp/config"
  export XDG_CACHE_HOME="$tmp/cache"
  export ABRAS_MASTER_SETUP_LOG_DIR="$tmp/logs"
  export ABRAS_MASTER_SETUP_SKIP_BUILD=1
  export SYSTEMCTL_LOG="$tmp/systemctl.log"
  export VERIFY_MARK="$tmp/verify.mark"
  export PATH="$mockbin:$base_path"
  unset ABRAS_MASTER_SETUP_VERIFY_BIN CARGO_TARGET_DIR 2>/dev/null || true
  : >"$SYSTEMCTL_LOG"
}

run_setup() { # $1=log, rest=args; echoes the exit code
  local log=$1 rc=0
  shift
  timeout 120 bash "$setup" "$@" >"$log" 2>&1 || rc=$?
  printf '%s' "$rc"
}

marker_present() { [[ -e $tmp/config/abras/daemon-disabled ]]; }
unit_absent() { [[ ! -e $tmp/config/systemd/user/abras-pipewire.service ]]; }
no_systemctl_calls() { [[ ! -s $SYSTEMCTL_LOG ]]; }

# --------------------------------------------------------- M3: daemon-less --
reset_env
mkdir -p "$tmp/config/abras"
: >"$tmp/config/abras/daemon-disabled"
make_target "$tmp/t1"
export CARGO_TARGET_DIR="$tmp/t1"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$good_verify"
before=$(sys_state)
rc=$(run_setup "$tmp/t1.log" --yes --prefix "$tmp/p1")
after=$(sys_state)
expect "m3 marker run exits 0" test "$rc" -eq 0
expect "m3 marker keeps the unit absent" unit_absent
expect "m3 marker keeps abras-pipewire uninstalled" test ! -e "$tmp/p1/abras-pipewire"
expect "m3 marker still installs abras" test -x "$tmp/p1/abras"
expect "m3 marker makes no systemctl calls" no_systemctl_calls
expect "m3 systemctl is-enabled unchanged" test "$before" = "$after"

# --no-daemon writes the marker; the next plain run honors it.
reset_env
make_target "$tmp/t2"
export CARGO_TARGET_DIR="$tmp/t2"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$good_verify"
rc=$(run_setup "$tmp/t2a.log" --yes --no-daemon --prefix "$tmp/p2a")
expect "m3 --no-daemon run exits 0" test "$rc" -eq 0
expect "m3 --no-daemon writes the marker" marker_present
expect "m3 --no-daemon keeps pipewire uninstalled" test ! -e "$tmp/p2a/abras-pipewire"
expect "m3 --no-daemon keeps the unit absent" unit_absent
expect "m3 --no-daemon makes no systemctl calls" no_systemctl_calls
rc=$(run_setup "$tmp/t2b.log" --yes --prefix "$tmp/p2b")
expect "m3 rerun honors the marker" test "$rc" -eq 0
expect "m3 rerun keeps pipewire uninstalled" test ! -e "$tmp/p2b/abras-pipewire"
expect "m3 rerun keeps the unit absent" unit_absent
expect "m3 rerun makes no systemctl calls" no_systemctl_calls

# ------------------------------------------------------- M5: verifier gate --
reset_env
mkdir -p "$tmp/config/abras"
: >"$tmp/config/abras/daemon-disabled"
make_target "$tmp/t3"
export CARGO_TARGET_DIR="$tmp/t3"
export ABRAS_MASTER_SETUP_VERIFY_BIN=/bin/true
rc=$(run_setup "$tmp/t3.log" --yes --prefix "$tmp/p3")
expect "m5 stub verifier rejected" test "$rc" -ne 0
expect "m5 stub rejection names the groups check" grep -q "no 'groups:' line" "$tmp/t3.log"
expect "m5 stub rejection installs nothing" test ! -e "$tmp/p3/abras"

reset_env
mkdir -p "$tmp/config/abras"
: >"$tmp/config/abras/daemon-disabled"
make_target "$tmp/t4"
export CARGO_TARGET_DIR="$tmp/t4"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$bad_verify"
rc=$(run_setup "$tmp/t4.log" --yes --prefix "$tmp/p4")
expect "m5 missing group rejected" test "$rc" -ne 0
expect "m5 missing group names cuda" grep -qE 'missing verified group.*cuda' "$tmp/t4.log"
expect "m5 missing group installs nothing" test ! -e "$tmp/p4/abras"

reset_env
mkdir -p "$tmp/config/abras"
: >"$tmp/config/abras/daemon-disabled"
make_target "$tmp/t5"
export CARGO_TARGET_DIR="$tmp/t5"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$good_verify"
: >"$VERIFY_MARK"
rc=$(run_setup "$tmp/t5.log" --yes --prefix "$tmp/p5")
expect "m5 complete verifier accepted" test "$rc" -eq 0
expect "m5 complete verifier is run" grep -q 'ran --require-all' "$VERIFY_MARK"
expect "m5 complete verifier installs abras" test -x "$tmp/p5/abras"

# The real stale main-tree build advertises 12 groups (14 minus ballistic/docs).
reset_env
mkdir -p "$tmp/config/abras"
: >"$tmp/config/abras/daemon-disabled"
make_target "$tmp/t9"
export CARGO_TARGET_DIR="$tmp/t9"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$stale_verify"
rc=$(run_setup "$tmp/t9.log" --yes --prefix "$tmp/p9")
expect "m5 stale 12-group verifier rejected (exit 1)" test "$rc" -eq 1
expect "m5 stale rejection names missing groups" \
  grep -qE 'missing verified group.*ballistic docs' "$tmp/t9.log"
expect "m5 stale rejection installs nothing" test ! -e "$tmp/p9/abras"

# ------------------------------- M6: absolute CARGO_TARGET_DIR verifier path --
reset_env
mkdir -p "$tmp/config/abras"
: >"$tmp/config/abras/daemon-disabled"
make_target "$tmp/t6" # absolute path on purpose; no VERIFY_BIN override
export CARGO_TARGET_DIR="$tmp/t6"
: >"$VERIFY_MARK"
rc=$(run_setup "$tmp/t6.log" --yes --prefix "$tmp/p6")
expect "m6 absolute target dir run exits 0" test "$rc" -eq 0
expect "m6 default verifier path resolved" grep -q 'ran --require-all' "$VERIFY_MARK"
expect "m6 run installed abras" test -x "$tmp/p6/abras"

# ------------------------------------------ M7: ExecStart quoting / absolute --
reset_env
make_target "$tmp/t7"
export CARGO_TARGET_DIR="$tmp/t7"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$good_verify"
p7="$tmp/ABRAS install/bin"
rc=$(run_setup "$tmp/t7.log" --yes --prefix "$p7")
unit="$tmp/config/systemd/user/abras-pipewire.service"
expect "m7 space-prefix run exits 0" test "$rc" -eq 0
expect "m7 space-prefix writes the unit" test -f "$unit"
expect "m7 ExecStart quotes the prefix" \
  grep -qF "ExecStart=\"$p7/abras-pipewire\" --connect --layout stereo" "$unit"
verify_out=$(timeout 30 systemd-analyze verify "$unit" 2>&1 || true)
expect "m7 systemd-analyze accepts ExecStart" \
  bash -c '! grep -qiE "not executable|Neither a valid executable|is not an absolute path" <<<"$1"' _ "$verify_out"

reset_env
make_target "$tmp/t8"
export CARGO_TARGET_DIR="$tmp/t8"
rc=$(run_setup "$tmp/t8.log" --dry-run --yes --prefix rel-bin)
expect "m7 relative prefix becomes absolute" \
  grep -qF "ExecStart=$here/rel-bin/abras-pipewire --connect --layout stereo" "$tmp/t8.log"

# ------------------- M8: daemon-less removes a stale daemon install ----------
reset_env
make_target "$tmp/t10"
export CARGO_TARGET_DIR="$tmp/t10"
export ABRAS_MASTER_SETUP_VERIFY_BIN="$good_verify"
p10="$tmp/p10"
unit="$tmp/config/systemd/user/abras-pipewire.service"
mkdir -p "$p10" "$(dirname "$unit")"
printf '#!/bin/sh\n' >"$p10/abras-pipewire"
chmod +x "$p10/abras-pipewire"
printf '[Service]\nExecStart=/bin/true\n' >"$unit"

# Dry run reports the cleanup and changes nothing.
rc=$(run_setup "$tmp/t10d.log" --dry-run --yes --no-daemon --prefix "$p10")
expect "m8 dry-run exits 0" test "$rc" -eq 0
expect "m8 dry-run reports the stale binary" \
  grep -qF "WOULD rm -f $p10/abras-pipewire" "$tmp/t10d.log"
expect "m8 dry-run reports the unit removal" \
  grep -qF "WOULD rm -f $unit" "$tmp/t10d.log"
expect "m8 dry-run keeps the stale binary" test -e "$p10/abras-pipewire"
expect "m8 dry-run keeps the unit" test -e "$unit"

# The real run disables the unit, removes both, and installs the four offline bins.
: >"$SYSTEMCTL_LOG"
rc=$(run_setup "$tmp/t10.log" --yes --no-daemon --prefix "$p10")
expect "m8 stale-daemon run exits 0" test "$rc" -eq 0
expect "m8 removes the stale daemon binary" test ! -e "$p10/abras-pipewire"
expect "m8 removes the unit file" test ! -e "$unit"
expect "m8 installs the four offline bins" \
  bash -c 'for b in abras abras-scan abras-gui abras-mcp; do test -x "$1/$b" || exit 1; done' _ "$p10"
expect "m8 disables and stops the unit" \
  grep -qF -- '--user disable --now abras-pipewire.service' "$SYSTEMCTL_LOG"
expect "m8 reloads systemd after removal" \
  grep -qF -- '--user daemon-reload' "$SYSTEMCTL_LOG"
expect "m8 writes the marker" marker_present

# Idempotent: nothing left to remove, so no systemctl calls.
: >"$SYSTEMCTL_LOG"
rc=$(run_setup "$tmp/t10b.log" --yes --no-daemon --prefix "$p10")
expect "m8 idempotent rerun exits 0" test "$rc" -eq 0
expect "m8 idempotent rerun stays clean" test ! -e "$p10/abras-pipewire"
expect "m8 idempotent rerun makes no systemctl calls" no_systemctl_calls

# ----------------------------------------------------------------- summary --
printf '\n%d passed, %d failed\n' "$pass" "$fail"
((fail == 0)) || exit 1
