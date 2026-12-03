#!/usr/bin/env bash
# Serialize ABRAS CUDA test execution on the single device.
#
# The CUDA runtime handle and the `cuda_report` counters are process-global;
# `fdn_stage_test_lock` only serializes stages inside one process. Two cargo
# test binaries (or two agents) that run parity tests at once can interleave
# device work and stage counters, so every GPU test invocation goes through
# this wrapper and holds an exclusive flock for the duration of the command.
#
# The wrapped exit status is the command's own: `exec "$@"` replaces this
# shell, so cargo's exit code reaches the caller unchanged.
#
# Usage:
#   scripts/cuda-parity-lock.sh cargo test --release -p abras-core \
#     --features cuda --lib <filter> -- --nocapture
#
#   ABRAS_CUDA_LOCK_FILE=/run/user/1000/abras-cuda.lock \
#     scripts/cuda-parity-lock.sh ...
#
# Environment:
#   ABRAS_CUDA_LOCK_FILE     lock path (default: $XDG_RUNTIME_DIR/abras-cuda-parity.lock,
#                            else /tmp/abras-cuda-parity.lock)
#   ABRAS_CUDA_LOCK_TIMEOUT  seconds to wait for the lock (default: 3600; 0 = fail at once)
set -euo pipefail

lock_file="${ABRAS_CUDA_LOCK_FILE:-${XDG_RUNTIME_DIR:-/tmp}/abras-cuda-parity.lock}"
lock_timeout="${ABRAS_CUDA_LOCK_TIMEOUT:-3600}"

exec 9>"${lock_file}"
if ! flock -w "${lock_timeout}" 9; then
    echo "cuda-parity-lock: timed out after ${lock_timeout}s waiting for ${lock_file}" >&2
    exit 75
fi

exec "$@"
