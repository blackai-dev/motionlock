#!/usr/bin/env bash
# Safe wrapper for running a script on Google Colab GPU and guaranteeing VM teardown on exit/error/Ctrl+C.
# Usage:
#   ./colab_safe_run.sh --gpu L4 path/to/script.py [extra script args...]
#   ./colab_safe_run.sh --gpu T4 --download remote_file.wav:local_out.wav path/to/script.py
set -euo pipefail

GPU="T4"
SESSION="colab-$(date +%H%M%S)"
TIMEOUT="600"
declare -a UPLOAD_SPECS=()
declare -a DOWNLOAD_SPECS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU="$2"
      shift 2
      ;;
    --session)
      SESSION="$2"
      shift 2
      ;;
    --timeout)
      TIMEOUT="$2"
      shift 2
      ;;
    --upload)
      UPLOAD_SPECS+=("$2")
      shift 2
      ;;
    --download)
      DOWNLOAD_SPECS+=("$2")
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 [--gpu L4|T4] [--session NAME] [--timeout SEC] [--upload local:remote] [--download remote:local] <script.py>" >&2
  exit 2
fi

SCRIPT="$1"
shift

if [[ ! -f "$SCRIPT" ]]; then
  echo "Script not found: $SCRIPT" >&2
  exit 2
fi

cleanup() {
  local rc=$?
  echo ""
  echo "[colab_safe_run] Stopping session '${SESSION}' (exit code: ${rc})..."
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
  echo "[colab_safe_run] Active sessions check:"
  colab sessions || true
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[colab_safe_run] Creating Colab session '${SESSION}' on GPU=${GPU}..."
colab new -s "${SESSION}" --gpu "${GPU}"

for spec in "${UPLOAD_SPECS[@]}"; do
  LOCAL_UP="${spec%%:*}"
  REMOTE_UP="${spec#*:}"
  echo "[colab_safe_run] Uploading ${LOCAL_UP} -> ${REMOTE_UP}..."
  colab upload -s "${SESSION}" "${LOCAL_UP}" "${REMOTE_UP}"
done

echo "[colab_safe_run] Executing ${SCRIPT} (idle timeout=${TIMEOUT}s)..."
colab exec -s "${SESSION}" --timeout "${TIMEOUT}" -f "${SCRIPT}"

for spec in "${DOWNLOAD_SPECS[@]}"; do
  REMOTE_PATH="${spec%%:*}"
  LOCAL_PATH="${spec#*:}"
  mkdir -p "$(dirname "${LOCAL_PATH}")"
  echo "[colab_safe_run] Downloading ${REMOTE_PATH} -> ${LOCAL_PATH}..."
  colab download -s "${SESSION}" "${REMOTE_PATH}" "${LOCAL_PATH}"
done

echo "[colab_safe_run] Job finished cleanly; trap will now stop '${SESSION}'."
