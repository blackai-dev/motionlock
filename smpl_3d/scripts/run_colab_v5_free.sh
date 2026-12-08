#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# MotionLock v5-free Colab GPU Runner — 100% Apache-2.0 / MIT (Zero SMPL-X, Zero GVHMR, Zero Registration).
# Usage:
#   ./smpl_3d/scripts/run_colab_v5_free.sh <video.mp4> <out_dir> [cam_mode]
set -euo pipefail

VIDEO_LOCAL="${1:?Usage: $0 <video_local> <out_dir> [cam_mode]}"
OUT_DIR="${2:?Usage: $0 <video_local> <out_dir> [cam_mode]}"
CAM_MODE="${3:-${CAM_MODE:-full_body_studio}}"

ANNY_PRESET="${ANNY_PRESET:-fitted}"
TARGET_FPS="${TARGET_FPS:-30}"
FOOT_START_FRAME="${FOOT_START_FRAME:-auto}"
CAMERA_CUT_WINDOW="${CAMERA_CUT_WINDOW:-auto}"
ALLOW_AIRBORNE="${ALLOW_AIRBORNE:-1}"
RENDER_SAMPLES="${RENDER_SAMPLES:-16}"
SKIP_BLENDER="${SKIP_BLENDER:-0}"
GPU_ORDER="${GPU_ORDER:-A100 L4 T4}"
MAX_ROUNDS="${MAX_ROUNDS:-6}"
ROUND_SLEEP="${ROUND_SLEEP:-30}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMPL_3D_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${OUT_DIR}"
SESSION="ml-v5free-$(date +%H%M%S)"
CREATED=0

cleanup() {
  local rc=$?
  echo ""
  echo "[v5-free] Tearing down Colab session '${SESSION}' (rc=${rc})..."
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
  colab sessions || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

for round in $(seq 1 "${MAX_ROUNDS}"); do
  for gpu in ${GPU_ORDER}; do
    echo "[v5-free] Round ${round}/${MAX_ROUNDS}: requesting GPU=${gpu}..."
    if COLAB_CLI_ASSIGN_RETRIES=0 colab new -s "${SESSION}" --gpu "${gpu}"; then
      echo "[v5-free] Acquired ${gpu} on session '${SESSION}'"
      CREATED=1
      break 2
    fi
    sleep 5
  done
  echo "[v5-free] GPUs busy in round ${round}; waiting ${ROUND_SLEEP}s..."
  sleep "${ROUND_SLEEP}"
done

if [[ "${CREATED}" -ne 1 ]]; then
  echo "[v5-free] FATAL: Could not acquire Colab GPU (${GPU_ORDER}) after ${MAX_ROUNDS} rounds." >&2
  exit 1
fi

upload_file() {
  local src="$1"
  local dst="$2"
  local attempt
  for attempt in 1 2 3; do
    echo "[v5-free] Uploading $(basename "${src}") -> ${dst} (try ${attempt}/3)"
    if colab upload -s "${SESSION}" "${src}" "${dst}"; then
      return 0
    fi
    sleep 3
  done
  echo "[v5-free] FATAL: Failed to upload ${src} after 3 attempts." >&2
  return 1
}

upload_file "${VIDEO_LOCAL}" "/content/input_30fps.mp4"
upload_file "${SMPL_3D_DIR}/colab_convert_anny.py" "/content/colab_convert_anny.py"
upload_file "${SMPL_3D_DIR}/colab_whitebox_v4_anny.py" "/content/colab_whitebox_v4_anny.py"
upload_file "${SMPL_3D_DIR}/blender_studio_anny.py" "/content/blender_studio_anny.py"
upload_file "${SMPL_3D_DIR}/colab_whitebox_v5_free.py" "/content/colab_whitebox_v5_free.py"

if [[ -f "${OUT_DIR}/v5_rtmpose_2d.npz" ]]; then
  upload_file "${OUT_DIR}/v5_rtmpose_2d.npz" "/content/v5_rtmpose_2d.npz"
fi
if [[ -f "${OUT_DIR}/v5_mediapipe_3d.npz" ]]; then
  upload_file "${OUT_DIR}/v5_mediapipe_3d.npz" "/content/v5_mediapipe_3d.npz"
fi

echo "[v5-free] Running colab_whitebox_v5_free.py (preset=${ANNY_PRESET}, cam=${CAM_MODE}, fps=${TARGET_FPS})..."
colab exec -s "${SESSION}" --timeout 1800 \
  --env "ANNY_PRESET=${ANNY_PRESET}" \
  --env "TARGET_FPS=${TARGET_FPS}" \
  --env "CAM_MODE=${CAM_MODE}" \
  --env "FOOT_START_FRAME=${FOOT_START_FRAME}" \
  --env "CAMERA_CUT_WINDOW=${CAMERA_CUT_WINDOW}" \
  --env "ALLOW_AIRBORNE=${ALLOW_AIRBORNE}" \
  --env "RENDER_SAMPLES=${RENDER_SAMPLES}" \
  --env "SKIP_BLENDER=${SKIP_BLENDER}" <<'PY'
import subprocess, sys
p = subprocess.Popen(
    [sys.executable, "-u", "/content/colab_whitebox_v5_free.py"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"colab_whitebox_v5_free.py exited with code {rc}")
PY

echo "[v5-free] Downloading deliverables -> ${OUT_DIR}"
for fname in v5_rtmpose_2d.npz v5_mediapipe_3d.npz diag_v5_free_overlay.png v5_free_qa_summary.json motionlock_v5_free_anny.npz motionlock_v5_free_anny.mp4; do
  colab download -s "${SESSION}" "/content/${fname}" "${OUT_DIR}/${fname}" || echo "[v5-free] WARN: optional/missing ${fname}"
done

if [[ ! -f "${OUT_DIR}/motionlock_v5_free_anny.npz" || ! -f "${OUT_DIR}/v5_free_qa_summary.json" ]]; then
  echo "[v5-free] FATAL: Required deliverables missing in ${OUT_DIR}" >&2
  exit 1
fi

echo "[v5-free] Completed -> ${OUT_DIR}"
