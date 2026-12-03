#!/usr/bin/env bash
# Refresh the floating nightly toolchain before a build.
#
# rust-toolchain.toml selects `channel = "nightly"`. rustup installs that channel
# when it is missing but does not re-check an installed one, so a local nightly can
# go stale. The build scripts call this first: if a newer nightly exists it is
# downloaded now, before anything is compiled. Offline builds keep the installed
# nightly (the refresh is best-effort, never fatal).
#
# Set ABRAS_SKIP_TOOLCHAIN_UPDATE=1 to skip (used by scripts that chain builds).
set -euo pipefail

if [ "${ABRAS_SKIP_TOOLCHAIN_UPDATE:-0}" = "1" ]; then
    exit 0
fi

if ! command -v rustup >/dev/null 2>&1; then
    echo "toolchain-update: rustup not found; using the installed toolchain" >&2
    exit 0
fi

timeout 120 rustup update nightly || {
    echo "toolchain-update: nightly refresh skipped (offline or rustup unavailable)" >&2
}
