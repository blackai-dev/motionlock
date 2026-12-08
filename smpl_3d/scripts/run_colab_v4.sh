#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Generic MotionLock v0.6 (v4) Colab GPU Runner (A100 -> L4 -> T4 fallback + guaranteed VM teardown).
# Usage:
#   SMPLX_PATH=/path/to/SMPLX_NEUTRAL.npz ./smpl_3d/scripts/run_colab_v4.sh <video.mp4> <out_dir> [cached_hmr4d.pt] [cam_mode]
set -euo pipefail

VIDEO_LOCAL="${1:?Usage: SMPLX_PATH=/path/to/SMPLX_NEUTRAL.npz $0 <video_local> <out_dir> [cached_gvhmr_pt] [cam_mode]}"
OUT_DIR="${2:?Usage: SMPLX_PATH=/path/to/SMPLX_NEUTRAL.npz $0 <video_local> <out_dir> [cached_gvhmr_pt] [cam_mode]}"
CACHED_PT="${3:-}"
CAM_MODE="${4:-${CAM_MODE:-full_body_studio}}"

ANNY_PRESET="${ANNY_PRESET:-fitted}"
TARGET_FPS="${TARGET_FPS:-30}"
FOOT_START_FRAME="${FOOT_START_FRAME:-auto}"
CAMERA_CUT_WINDOW="${CAMERA_CUT_WINDOW:-auto}"
ALLOW_AIRBORNE="${ALLOW_AIRBORNE:-1}"
RENDER_SAMPLES="${RENDER_SAMPLES:-16}"
GPU_ORDER="${GPU_ORDER:-A100 L4 T4}"
MAX_ROUNDS="${MAX_ROUNDS:-6}"
ROUND_SLEEP="${ROUND_SLEEP:-30}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMPL_3D_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SMPLX_PATH="${SMPLX_PATH:-}"
if [[ -z "${SMPLX_PATH}" ]]; then
  echo "[v4-e2e] FATAL: Set SMPLX_PATH to your user-supplied SMPLX_NEUTRAL.npz file (or chunk directory)." >&2
  echo "         Register free at https://smpl-x.is.tue.mpg.de/ (never bundled in repo)." >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"
SESSION="ml-v4-$(date +%H%M%S)"
CREATED=0

cleanup() {
  local rc=$?
  echo ""
  echo "[v4-e2e] Tearing down Colab session '${SESSION}' (rc=${rc})..."
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
  colab sessions || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

for round in $(seq 1 "${MAX_ROUNDS}"); do
  for gpu in ${GPU_ORDER}; do
    echo "[v4-e2e] Round ${round}/${MAX_ROUNDS}: requesting GPU=${gpu}..."
    if COLAB_CLI_ASSIGN_RETRIES=0 colab new -s "${SESSION}" --gpu "${gpu}"; then
      echo "[v4-e2e] Acquired ${gpu} on session '${SESSION}'"
      CREATED=1
      break 2
    fi
    sleep 5
  done
  echo "[v4-e2e] GPUs busy in round ${round}; waiting ${ROUND_SLEEP}s..."
  sleep "${ROUND_SLEEP}"
done

if [[ "${CREATED}" -ne 1 ]]; then
  echo "[v4-e2e] FATAL: Could not acquire Colab GPU (${GPU_ORDER}) after ${MAX_ROUNDS} rounds." >&2
  exit 1
fi

upload_file() {
  local src="$1"
  local dst="$2"
  local attempt
  for attempt in 1 2 3; do
    echo "[v4-e2e] Uploading $(basename "${src}") -> ${dst} (try ${attempt}/3)"
    if colab upload -s "${SESSION}" "${src}" "${dst}"; then
      return 0
    fi
    sleep 3
  done
  echo "[v4-e2e] FATAL: Failed to upload ${src} after 3 attempts." >&2
  return 1
}

upload_smplx() {
  local path="$1"
  if [[ -d "${path}" ]]; then
    shopt -s nullglob
    for chunk in "${path}"/smplx_*.part.*; do
      upload_file "${chunk}" "/content/$(basename "${chunk}")"
    done
    shopt -u nullglob
  elif [[ -f "${path}" ]]; then
    upload_file "${path}" "/content/SMPLX_NEUTRAL.npz"
  else
    echo "[v4-e2e] FATAL: SMPLX_PATH does not exist: ${path}" >&2
    exit 2
  fi
}

upload_file "${VIDEO_LOCAL}" "/content/input_30fps.mp4"
upload_file "${SMPL_3D_DIR}/colab_convert_anny.py" "/content/colab_convert_anny.py"
upload_file "${SMPL_3D_DIR}/blender_studio_anny.py" "/content/blender_studio_anny.py"
upload_file "${SMPL_3D_DIR}/colab_whitebox_v4_anny.py" "/content/colab_whitebox_v4_anny.py"
upload_smplx "${SMPLX_PATH}"

if [[ -n "${CACHED_PT}" && -f "${CACHED_PT}" ]]; then
  upload_file "${CACHED_PT}" "/content/hmr4d_results.pt"
else
  upload_file "${SMPL_3D_DIR}/colab_extract_gvhmr.py" "/content/colab_extract_gvhmr.py"
  upload_file "${SMPL_3D_DIR}/import_rgbmocap_gvhmr.py" "/content/import_rgbmocap_gvhmr.py"
  upload_file "${SMPL_3D_DIR}/foot_contact_lock.py" "/content/foot_contact_lock.py"
fi

if [[ -f "${OUT_DIR}/v4_rtmpose_2d.npz" ]]; then
  upload_file "${OUT_DIR}/v4_rtmpose_2d.npz" "/content/v4_rtmpose_2d.npz"
fi

echo "[v4-e2e] Running colab_whitebox_v4_anny.py (preset=${ANNY_PRESET}, cam=${CAM_MODE}, fps=${TARGET_FPS})..."
colab exec -s "${SESSION}" --timeout 1800 \
  --env "ANNY_PRESET=${ANNY_PRESET}" \
  --env "TARGET_FPS=${TARGET_FPS}" \
  --env "CAM_MODE=${CAM_MODE}" \
  --env "FOOT_START_FRAME=${FOOT_START_FRAME}" \
  --env "CAMERA_CUT_WINDOW=${CAMERA_CUT_WINDOW}" \
  --env "ALLOW_AIRBORNE=${ALLOW_AIRBORNE}" \
  --env "RENDER_SAMPLES=${RENDER_SAMPLES}" <<'PY'
import subprocess, sys
p = subprocess.Popen(
    [sys.executable, "-u", "/content/colab_whitebox_v4_anny.py"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"colab_whitebox_v4_anny.py exited with code {rc}")
PY

echo "[v4-e2e] Downloading deliverables -> ${OUT_DIR}"
for fname in hmr4d_results.pt v4_rtmpose_2d.npz diag_v4_opt_overlay.png v4_qa_summary.json motionlock_v4_anny.npz motionlock_v4_anny.mp4; do
  colab download -s "${SESSION}" "/content/${fname}" "${OUT_DIR}/${fname}" || echo "[v4-e2e] WARN: optional/missing ${fname}"
done

if [[ ! -f "${OUT_DIR}/motionlock_v4_anny.npz" || ! -f "${OUT_DIR}/v4_qa_summary.json" ]]; then
  echo "[v4-e2e] FATAL: Required deliverables missing in ${OUT_DIR}" >&2
  exit 1
fi

echo "[v4-e2e] Completed -> ${OUT_DIR}"
