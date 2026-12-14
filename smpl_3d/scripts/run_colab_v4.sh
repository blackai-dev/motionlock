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
STATIC_CAM="${STATIC_CAM:-1}"
RENDER_SAMPLES="${RENDER_SAMPLES:-16}"
STUDIO_CAM_FOLLOW="${STUDIO_CAM_FOLLOW:-smooth}"
MANNEQUIN_COLOR="${MANNEQUIN_COLOR:-clay}"
FLOOR_MODE="${FLOOR_MODE:-grid}"
FACELESS_EGG_HEAD="${FACELESS_EGG_HEAD:-0}"
BODYKUN_JOINTS="${BODYKUN_JOINTS:-0}"
MAX_PERSONS="${MAX_PERSONS:-1}"
MIN_TRACK_RATIO="${MIN_TRACK_RATIO:-0.25}"
LOCAL_BLENDER="${LOCAL_BLENDER:-auto}" # auto (use local Blender when Colab GPU=T4) | 1 | 0
BLENDER_BIN_LOCAL="${BLENDER_BIN_LOCAL:-$(command -v blender || true)}"
CYCLES_BACKEND_LOCAL="${CYCLES_BACKEND_LOCAL:-AUTO}"
RES_W="${RES_W:-auto}"
RES_H="${RES_H:-auto}"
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
ACQUIRED_GPU=""

cleanup() {
  local rc=$?
  if [[ "${CREATED}" -eq 1 ]]; then
    echo ""
    echo "[v4-e2e] Tearing down Colab session '${SESSION}' (rc=${rc})..."
    colab stop -s "${SESSION}" >/dev/null 2>&1 || true
    colab sessions || true
    CREATED=0
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

for round in $(seq 1 "${MAX_ROUNDS}"); do
  for gpu in ${GPU_ORDER}; do
    echo "[v4-e2e] Round ${round}/${MAX_ROUNDS}: requesting GPU=${gpu}..."
    if COLAB_CLI_ASSIGN_RETRIES=0 colab new -s "${SESSION}" --gpu "${gpu}"; then
      echo "[v4-e2e] Acquired ${gpu} on session '${SESSION}'"
      CREATED=1
      ACQUIRED_GPU="${gpu}"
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

USE_LOCAL_BLENDER=0
if [[ "${LOCAL_BLENDER}" == "1" || "${LOCAL_BLENDER}" == "true" ]]; then
  if [[ -n "${BLENDER_BIN_LOCAL}" && -x "${BLENDER_BIN_LOCAL}" ]] && command -v ffmpeg >/dev/null 2>&1; then
    USE_LOCAL_BLENDER=1
  else
    echo "[v4-e2e] WARN: LOCAL_BLENDER=1 requested but local blender/ffmpeg missing; falling back to Colab Blender."
  fi
elif [[ "${LOCAL_BLENDER}" == "auto" && "${ACQUIRED_GPU}" == "T4" ]]; then
  if [[ -n "${BLENDER_BIN_LOCAL}" && -x "${BLENDER_BIN_LOCAL}" ]] && command -v ffmpeg >/dev/null 2>&1; then
    USE_LOCAL_BLENDER=1
    echo "[v4-e2e] Acquired T4 + local Blender detected (${BLENDER_BIN_LOCAL}) -> offloading Stage 5 Blender render locally!"
  fi
fi

upload_file() {
  local src="$1"
  local dst="$2"
  echo "[v4-e2e] Uploading $(basename "${src}") -> ${dst}"
  for attempt in 1 2 3; do
    if colab upload -s "${SESSION}" "${src}" "${dst}"; then
      return 0
    fi
    echo "[v4-e2e] WARN: upload attempt ${attempt}/3 failed for $(basename "${src}"); retrying in 3s..." >&2
    sleep 3
  done
  echo "[v4-e2e] FATAL: failed to upload ${src} after 3 attempts" >&2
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

echo "[v4-e2e] Running colab_whitebox_v4_anny.py (gpu=${ACQUIRED_GPU}, local_blender=${USE_LOCAL_BLENDER}, preset=${ANNY_PRESET}, max_persons=${MAX_PERSONS}, cam=${CAM_MODE}, follow=${STUDIO_CAM_FOLLOW}, color=${MANNEQUIN_COLOR}, egg=${FACELESS_EGG_HEAD}, bodykun=${BODYKUN_JOINTS}, fps=${TARGET_FPS})..."
colab exec -s "${SESSION}" --timeout 2400 \
  --env "ANNY_PRESET=${ANNY_PRESET}" \
  --env "MAX_PERSONS=${MAX_PERSONS}" \
  --env "MIN_TRACK_RATIO=${MIN_TRACK_RATIO}" \
  --env "TARGET_FPS=${TARGET_FPS}" \
  --env "CAM_MODE=${CAM_MODE}" \
  --env "STUDIO_CAM_FOLLOW=${STUDIO_CAM_FOLLOW}" \
  --env "MANNEQUIN_COLOR=${MANNEQUIN_COLOR}" \
  --env "FLOOR_MODE=${FLOOR_MODE}" \
  --env "FACELESS_EGG_HEAD=${FACELESS_EGG_HEAD}" \
  --env "BODYKUN_JOINTS=${BODYKUN_JOINTS}" \
  --env "FOOT_START_FRAME=${FOOT_START_FRAME}" \
  --env "CAMERA_CUT_WINDOW=${CAMERA_CUT_WINDOW}" \
  --env "ALLOW_AIRBORNE=${ALLOW_AIRBORNE}" \
  --env "STATIC_CAM=${STATIC_CAM}" \
  --env "RENDER_SAMPLES=${RENDER_SAMPLES}" \
  --env "SKIP_BLENDER=${USE_LOCAL_BLENDER}" <<'PYEOF'
import subprocess, sys
p = subprocess.Popen([sys.executable, "-u", "/content/colab_whitebox_v4_anny.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
sys.exit(p.wait())
PYEOF

echo "[v4-e2e] Downloading deliverables -> ${OUT_DIR}"
DOWNLOAD_LIST=(hmr4d_results.pt v4_rtmpose_2d.npz diag_v4_opt_overlay.png v4_qa_summary.json motionlock_v4_anny.npz)
if [[ "${USE_LOCAL_BLENDER}" -ne 1 ]]; then
  DOWNLOAD_LIST+=(motionlock_v4_anny.mp4)
fi
for fname in "${DOWNLOAD_LIST[@]}"; do
  colab download -s "${SESSION}" "/content/${fname}" "${OUT_DIR}/${fname}" || echo "[v4-e2e] WARN: optional/missing ${fname}"
done

# Release Colab VM immediately before local Blender render so zero GPU time is wasted
echo "[v4-e2e] Stopping Colab session '${SESSION}' now..."
colab stop -s "${SESSION}" >/dev/null 2>&1 || true
CREATED=0

if [[ "${USE_LOCAL_BLENDER}" -eq 1 ]]; then
  if [[ ! -f "${OUT_DIR}/motionlock_v4_anny.npz" ]]; then
    echo "[v4-e2e] FATAL: motionlock_v4_anny.npz missing; cannot run local Blender render." >&2
    exit 1
  fi
  # Resolve output resolution from NPZ cam_intrinsics when RES_W/RES_H=auto
  read -r LOCAL_W LOCAL_H LOCAL_FPS LOCAL_N_ACTORS < <(
    python3 - "${OUT_DIR}/motionlock_v4_anny.npz" "${RES_W}" "${RES_H}" "${TARGET_FPS}" <<'PYEOF'
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
rw, rh, fps_s = sys.argv[2], sys.argv[3], sys.argv[4]
ci = d["cam_intrinsics"] if "cam_intrinsics" in d else np.array([1000.0, 1000.0, 720.0, 1280.0])
src_w, src_h = int(round(float(ci[2]))), int(round(float(ci[3])))
w = src_w if rw == "auto" else int(rw)
h = src_h if rh == "auto" else int(rh)
fps = int(round(float(d["fps"][0]))) if "fps" in d else int(round(float(fps_s)))
n_act = int(d["n_actors"][0]) if "n_actors" in d else (int(d["actors_verts"].shape[0]) if "actors_verts" in d else 1)
print(w, h, fps, n_act)
PYEOF
  )
  LOCAL_COLOR="${MANNEQUIN_COLOR}"
  if [[ "${LOCAL_N_ACTORS}" -gt 1 && "${LOCAL_COLOR}" == "clay" ]]; then
    LOCAL_COLOR="auto"
  fi
  LOCAL_FRAMES_DIR="${OUT_DIR}/frames_local_blender"
  rm -rf "${LOCAL_FRAMES_DIR}" && mkdir -p "${LOCAL_FRAMES_DIR}"
  echo "[v4-e2e] Running local Blender (${BLENDER_BIN_LOCAL}, backend=${CYCLES_BACKEND_LOCAL}) ${LOCAL_W}x${LOCAL_H}@${LOCAL_FPS}fps actors=${LOCAL_N_ACTORS} color=${LOCAL_COLOR}..."
  SMPL_NPZ="${OUT_DIR}/motionlock_v4_anny.npz" \
  OUT_DIR="${LOCAL_FRAMES_DIR}" \
  RES_W="${LOCAL_W}" \
  RES_H="${LOCAL_H}" \
  FPS="${LOCAL_FPS}" \
  RENDER_SAMPLES="${RENDER_SAMPLES}" \
  CAM_MODE="${CAM_MODE}" \
  STUDIO_CAM_FOLLOW="${STUDIO_CAM_FOLLOW}" \
  MANNEQUIN_COLOR="${LOCAL_COLOR}" \
  FLOOR_MODE="${FLOOR_MODE}" \
  FACELESS_EGG_HEAD="${FACELESS_EGG_HEAD}" \
  BODYKUN_JOINTS="${BODYKUN_JOINTS}" \
  CYCLES_BACKEND="${CYCLES_BACKEND_LOCAL}" \
  "${BLENDER_BIN_LOCAL}" --background --python "${SMPL_3D_DIR}/blender_studio_anny.py"

  ffmpeg -y -framerate "${LOCAL_FPS}" -i "${LOCAL_FRAMES_DIR}/frame_%04d.png" \
    -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
    "${OUT_DIR}/motionlock_v4_anny.mp4"
fi

echo "[v4-e2e] Completed -> ${OUT_DIR}"
