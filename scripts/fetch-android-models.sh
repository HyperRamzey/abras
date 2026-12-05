#!/usr/bin/env bash
# Provision the Phase 3 pose models for crates/abras-track-android.
#
# Installs into app/src/main/assets/models/:
#   face_detection_yunet_2026may.onnx   YuNet face detector (MIT, vendored with this repo)
#   LICENSE-yunet                       the upstream MIT licence text for YuNet
#   hfhpe_vitt_ypr_kappa_128.onnx       HFHPE ViT-T pose head (NOT redistributable)
#
# The HFHPE weights are not redistributed by the upstream repository or by this repo: the
# ViT-T student was distilled from DINOv3 (DINOv3 License), so the trained ONNX file stays
# out of git (.gitignore) and is fetched only into a local build tree.
#
# Usage:
#   scripts/fetch-android-models.sh            fetch missing or invalid files
#   scripts/fetch-android-models.sh --check    verify only; exit 2 if anything is missing
#   scripts/fetch-android-models.sh --force    re-download even when hashes already match
#
# Every download is bounded by curl --max-time and pinned by SHA-256. raw.githubusercontent
# serves the YuNet asset as a 131-byte Git LFS pointer, so the media host is used; the size
# and hash checks below reject a pointer even if the host changes behaviour.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODELS_DIR=${ABRAS_ANDROID_MODELS_DIR:-"$REPO_ROOT/crates/abras-track-android/app/src/main/assets/models"}

YUNET_NAME=face_detection_yunet_2026may.onnx
YUNET_SHA=ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0
YUNET_SIZE=229738
YUNET_URL=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx

YUNET_LICENSE_NAME=LICENSE-yunet
YUNET_LICENSE_SHA=c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958
YUNET_LICENSE_URL=https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE

# Release tag "weights" of PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation.
# The archive member is hfhpe_vitt_ypr_kappa_1x3x128x128.onnx; the profile key
# pose.pose_model expects the shorter hfhpe_vitt_ypr_kappa_128.onnx name, so it is renamed
# on install. The fixed 1x3x128x128 export matches PoseConfig.poseInputPx = 128.
HFHPE_TAR=vitt_distill_128_ypr_unified_v19_r180_lr2e4.tar.gz
HFHPE_TAR_SHA=90cc25f0977b2066481477ae1493bc8dd6e23a99fdb56523914650276a38dca6
HFHPE_TAR_URL=https://github.com/PINTO0309/High-Angle_Robust_Fast_Head_Pose_Estimation/releases/download/weights/$HFHPE_TAR
HFHPE_MEMBER=vitt_distill_128_ypr_unified_v19_r180_lr2e4/hfhpe_vitt_ypr_kappa_1x3x128x128.onnx
HFHPE_ONNX_SHA=6dc06f19d1cc89a2a72e8663bc246eeb5aaa4888dce914695794d79af00ceb66
HFHPE_NAME=hfhpe_vitt_ypr_kappa_128.onnx

usage() {
    cat <<'EOF'
Usage: scripts/fetch-android-models.sh [--check|--force]

  (no option)  fetch files that are missing or fail their SHA-256 pin
  --check      verify only; exit 2 if anything is missing or invalid
  --force      re-download even when the installed hashes already match

Installs into crates/abras-track-android/app/src/main/assets/models/:
  face_detection_yunet_2026may.onnx   YuNet face detector (MIT, vendored)
  LICENSE-yunet                       YuNet MIT licence text
  hfhpe_vitt_ypr_kappa_128.onnx       HFHPE pose head (NOT redistributable)

Override the destination with ABRAS_ANDROID_MODELS_DIR.
EOF
}

MODE=fetch
case "${1:-}" in
    "") ;;
    --check) MODE=check ;;
    --force) MODE=force ;;
    -h|--help) usage; exit 0 ;;
    *)
        echo "fetch-android-models: unknown argument '$1' (try --help)" >&2
        exit 2
        ;;
esac

for tool in curl sha256sum tar install stat; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "fetch-android-models: required tool '$tool' not found" >&2
        exit 2
    }
done

TMP=$(mktemp -d "${TMPDIR:-/tmp}/abras-android-models.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

verify() { # path expected-sha label
    local path=$1 expected=$2 label=$3 actual
    [[ -f "$path" ]] || { printf 'MISSING %s: %s\n' "$label" "$path"; return 1; }
    actual=$(sha256_of "$path")
    if [[ "$actual" != "$expected" ]]; then
        printf 'INVALID %s: sha256 %s != %s (%s bytes)\n' \
            "$label" "$actual" "$expected" "$(stat -c %s "$path")"
        return 1
    fi
    printf 'PASS    %s: sha256 %s (%s bytes)\n' \
        "$label" "$actual" "$(stat -c %s "$path")"
}

download() { # url dest label max-seconds
    local url=$1 dest=$2 label=$3 max_seconds=$4
    printf 'FETCH   %s <- %s\n' "$label" "$url"
    # Restrict both the initial URL and every redirect to HTTPS: the pins below cover the
    # bytes, not the transport, so a redirect to plain HTTP (or another scheme) must abort.
    curl --fail --silent --show-error --location \
        --proto '=https' --proto-redir '=https' \
        --retry 3 --retry-delay 2 --connect-timeout 20 --max-time "$max_seconds" \
        --output "$dest" "$url"
}

failures=0
note_failure() { failures=$((failures + 1)); }

# --check is read-only: a read-only checkout (no models dir yet) must report MISSING and
# exit 2, not fail with an EACCES from creating the destination directory.
if [[ $MODE != check ]]; then
    mkdir -p "$MODELS_DIR"
fi

# ---------------------------------------------------------------- YuNet (MIT)
yunet_path=$MODELS_DIR/$YUNET_NAME
if [[ $MODE != check ]] && { [[ $MODE == force ]] || ! verify "$yunet_path" "$YUNET_SHA" "yunet" >/dev/null 2>&1; }; then
    download "$YUNET_URL" "$TMP/$YUNET_NAME" "yunet" 180
    if [[ $(stat -c %s "$TMP/$YUNET_NAME") -ne $YUNET_SIZE ]]; then
        echo "fetch-android-models: yunet size $(stat -c %s "$TMP/$YUNET_NAME") != $YUNET_SIZE;" \
             "the host probably served a Git LFS pointer" >&2
        note_failure
    elif ! verify "$TMP/$YUNET_NAME" "$YUNET_SHA" "yunet (downloaded)"; then
        note_failure
    else
        install -m 0644 "$TMP/$YUNET_NAME" "$yunet_path"
        printf 'INSTALL yunet -> %s\n' "$yunet_path"
    fi
fi
verify "$yunet_path" "$YUNET_SHA" "yunet" || note_failure

license_path=$MODELS_DIR/$YUNET_LICENSE_NAME
if [[ $MODE != check ]] && { [[ $MODE == force ]] || ! verify "$license_path" "$YUNET_LICENSE_SHA" "yunet-license" >/dev/null 2>&1; }; then
    download "$YUNET_LICENSE_URL" "$TMP/LICENSE" "yunet-license" 60
    if verify "$TMP/LICENSE" "$YUNET_LICENSE_SHA" "yunet-license (downloaded)"; then
        install -m 0644 "$TMP/LICENSE" "$license_path"
        printf 'INSTALL yunet-license -> %s\n' "$license_path"
    else
        note_failure
    fi
fi
verify "$license_path" "$YUNET_LICENSE_SHA" "yunet-license" || note_failure

# ------------------------------------------------- HFHPE (not redistributable)
hfhpe_path=$MODELS_DIR/$HFHPE_NAME
if [[ $MODE != check ]] && { [[ $MODE == force ]] || ! verify "$hfhpe_path" "$HFHPE_ONNX_SHA" "hfhpe" >/dev/null 2>&1; }; then
    download "$HFHPE_TAR_URL" "$TMP/$HFHPE_TAR" "hfhpe-archive" 600
    if ! verify "$TMP/$HFHPE_TAR" "$HFHPE_TAR_SHA" "hfhpe-archive (downloaded)"; then
        note_failure
    else
        mkdir -p "$TMP/extract"
        tar -xzf "$TMP/$HFHPE_TAR" -C "$TMP/extract" "$HFHPE_MEMBER"
        if verify "$TMP/extract/$HFHPE_MEMBER" "$HFHPE_ONNX_SHA" "hfhpe (extracted)"; then
            install -m 0644 "$TMP/extract/$HFHPE_MEMBER" "$hfhpe_path"
            printf 'INSTALL hfhpe -> %s (not redistributable; do not commit)\n' "$hfhpe_path"
        else
            note_failure
        fi
    fi
fi
verify "$hfhpe_path" "$HFHPE_ONNX_SHA" "hfhpe" || note_failure

if (( failures > 0 )); then
    printf 'fetch-android-models: %d file(s) missing or invalid in %s\n' \
        "$failures" "$MODELS_DIR" >&2
    exit 2
fi

printf 'fetch-android-models: all Phase 3 assets ready in %s\n' "$MODELS_DIR"
