---
name: motionlock-colab-whitebox
description: End-to-end Google Colab Antigravity CLI (agy) skill for MotionLock v0.7 (v5-free). Turns any uploaded real-world action or dance clip into a 100% commercial-free (MIT + Apache-2.0) NAVER ANNY 104-bone whole-body + 42-kpt two-hand 3D white-model MP4 with Blender 4.2 Cycles GPU rendering and visual QA — zero SMPL-X, zero GVHMR, zero registration, zero local GPU required.
---

# MotionLock Colab Whitebox (`v0.7` / `v5-free` + Antigravity CLI)

Run inside **Google Colab's built-in Antigravity CLI (`agy`)** on a free or paid Linux GPU runtime (T4 / L4 / A100) to turn any source video into a clean, world-grounded **100% commercial-free (MIT + Apache-2.0)** NAVER ANNY 3D white-model MP4 (`104` bones, `13,718` verts, 42-keypoint two-hand articulation) ready for MotionLock chaining or video-to-video reskinning.

## Prerequisites & License Guard

1. **GPU runtime required**: Check `nvidia-smi` first. If no GPU is attached, stop and ask the user to switch **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
2. **Zero registration & zero SMPL-X by default (`v5-free`)**:
   - The default `smpl_3d/colab_whitebox_v5_free.py` engine runs 100% on **Apache-2.0 + MIT** code and weights (`RTMPose-WholeBody` 133-kpt + `MediaPipe Pose Landmarker Heavy` 3D world prior + closed-form metric PnP / Theil-Sen floor leveling + native `NAVER ANNY v0.6` `topology="anny"` + `blender_studio_anny.py`).
   - **No MPI account or `SMPLX_NEUTRAL.npz` upload is required.**
   - Never commit `*.npz`, `*.pkl`, `*.pt`, or `*.task` model weights to git.
3. **Persistent storage**: Colab runtimes are ephemeral. Always write final outputs (`motionlock_v5_free_anny.npz`, `v5_free_qa_summary.json`, `diag_v5_free_overlay.png`, `motionlock_v5_free_anny.mp4`, `motionlock_v5_free_sheet.png`) to Google Drive when mounted at `/content/drive/MyDrive/motionlock/out/`.

## Step-by-Step Procedure (`v0.7` Default `v5-free` Path)

### Step 1: Preflight Check (GPU, Repo, Input Video)
1. Verify GPU and disk space:
   ```bash
   nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
   df -h /content
   ```
2. Ensure the MotionLock repo exists at `/content/motionlock`:
   ```bash
   if [ ! -d /content/motionlock ]; then
     git clone --depth 1 https://github.com/blackai-dev/motionlock.git /content/motionlock
   fi
   ```
3. Locate the user's input video (`INPUT_VIDEO`):
   - Check paths explicitly named by the user first, then check `/content/drive/MyDrive/motionlock/` and `/content/`.
   - If the video is missing, stop immediately and tell the user the exact path to upload or mount in Google Drive.

### Step 2: Clean & Normalize Source Clip (Black-Frame Check, Trim, & FPS Sync)
1. Inspect input video resolution, fps, duration, and detect black/fade frames that can destabilize tracking:
   ```bash
   ffprobe -v error -show_entries format=duration -show_entries stream=width,height,r_frame_rate -of default=nw=1 "$INPUT_VIDEO"
   ffmpeg -i "$INPUT_VIDEO" -vf "blackdetect=d=0.05:pix_th=0.10" -an -f null - 2>&1 | grep blackdetect || true
   ```
2. Normalize the source clip to a clean H.264 MP4 at `TARGET_FPS` (default `30`; use `24` if feeding directly into 24fps film chains) so 2D/3D tracking and Blender encoding stay frame-locked:
   - **With trim**:
     ```bash
     TARGET_FPS="${TARGET_FPS:-30}"
     CLIP_STEM="$(basename "$INPUT_VIDEO" | sed 's/\.[^.]*$//')"
     CLEAN_VIDEO="/content/${CLIP_STEM}_clean_${START_SEC//./p}_${END_SEC//./p}_${TARGET_FPS}fps.mp4"
     ffmpeg -y -v error -ss "$START_SEC" -to "$END_SEC" -i "$INPUT_VIDEO" \
       -vf "fps=${TARGET_FPS}" -c:v libx264 -crf 18 -pix_fmt yuv420p -an "$CLEAN_VIDEO"
     ```
   - **Without trim**:
     ```bash
     TARGET_FPS="${TARGET_FPS:-30}"
     CLIP_STEM="$(basename "$INPUT_VIDEO" | sed 's/\.[^.]*$//')"
     CLEAN_VIDEO="/content/${CLIP_STEM}_clean_full_${TARGET_FPS}fps.mp4"
     ffmpeg -y -v error -i "$INPUT_VIDEO" \
       -vf "fps=${TARGET_FPS}" -c:v libx264 -crf 18 -pix_fmt yuv420p -an "$CLEAN_VIDEO"
     ```

### Step 3: Zero-SMPL `v5-free` Whole-Body + 42-kpt Hand Optimization (Persist `.npz` Immediately!)
Run `smpl_3d/colab_whitebox_v5_free.py` with `--skip-blender` first so the 100% Apache-2.0 native ANNY `.npz` and QA diagnostics are backed up to Google Drive **before** Blender rendering starts:

```bash
ANNY_PRESET="${ANNY_PRESET:-idol_slim}"          # fitted | idol_slim | athletic_female | athletic_male | stylized_teen
CAM_MODE="${CAM_MODE:-full_body_studio}"         # full_body_studio | match_source_anim
TARGET_FPS="${TARGET_FPS:-30}"
ALLOW_AIRBORNE="${ALLOW_AIRBORNE:-1}"

python3 /content/motionlock/smpl_3d/colab_whitebox_v5_free.py \
  --input "$CLEAN_VIDEO" \
  --preset "$ANNY_PRESET" \
  --cam-mode "$CAM_MODE" \
  --fps "$TARGET_FPS" \
  --allow-airborne "$ALLOW_AIRBORNE" \
  --output-npz /content/motionlock_v5_free_anny.npz \
  --output-qa /content/v5_free_qa_summary.json \
  --output-overlay /content/diag_v5_free_overlay.png \
  --skip-blender
```

- **Persist `.npz` + QA diagnostics to Google Drive immediately before Blender starts** (so a free-tier T4 timeout or disconnect never wastes completed 3D optimization):
  ```bash
  DRIVE_OUT="/content/drive/MyDrive/motionlock/out/${CLIP_STEM:-run}"
  if [ -d /content/drive/MyDrive ]; then
    mkdir -p "$DRIVE_OUT"
    cp -f /content/motionlock_v5_free_anny.npz "$DRIVE_OUT/motionlock_v5_free_anny.npz"
    cp -f /content/v5_free_qa_summary.json "$DRIVE_OUT/v5_free_qa_summary.json" 2>/dev/null || true
    cp -f /content/diag_v5_free_overlay.png "$DRIVE_OUT/diag_v5_free_overlay.png" 2>/dev/null || true
    echo "[Saved immediately] $DRIVE_OUT/motionlock_v5_free_anny.npz"
  fi
  ```
- Inspect `/content/v5_free_qa_summary.json` (confirm `float_gt_3cm_frames == 0` for grounded clips and `pen_lt_m05cm_frames == 0`) and `/content/diag_v5_free_overlay.png` before rendering.
- **`.npz`-only fast exit**: If the user only needs the extracted 3D motion (to render locally), stop here and report `$DRIVE_OUT/motionlock_v5_free_anny.npz` (or `/content/motionlock_v5_free_anny.npz` when Drive is not mounted).

### Step 4: Headless Blender 4.2 Setup + Fast Keyframe QA
1. Install Blender 4.2.10 headless (skipped if already extracted):
   ```bash
   BLENDER_BIN="/content/blender-4.2.10-linux-x64/blender"
   if [ ! -x "$BLENDER_BIN" ]; then
     curl -fSL --retry 3 -o /content/blender-4.2.10.tar.xz \
       https://download.blender.org/release/Blender4.2/blender-4.2.10-linux-x64.tar.xz
     tar -xf /content/blender-4.2.10.tar.xz -C /content
     rm -f /content/blender-4.2.10.tar.xz
   fi
   "$BLENDER_BIN" --version
   ```
2. **Spot-check 3 keyframes first** (saves GPU minutes and verifies CUDA/GPU denoising + framing before full render):
   ```bash
   rm -rf /content/frames_qa && mkdir -p /content/frames_qa
   SMPL_NPZ="/content/motionlock_v5_free_anny.npz" \
   OUT_DIR="/content/frames_qa" \
   FPS="${TARGET_FPS:-30}" CAM_MODE="${CAM_MODE:-full_body_studio}" \
   RENDER_SAMPLES=12 SUBSURF_LEVELS=0 CYCLES_BACKEND=CUDA \
   ONLY_FRAMES="1,60,120" \
   "$BLENDER_BIN" --background --python-exit-code 1 --python /content/motionlock/smpl_3d/blender_studio_anny.py
   ```
   (Adjust `ONLY_FRAMES` so indices stay within `1..N_FRAMES`, e.g., start / middle / end.)
3. Visually inspect the rendered QA PNGs (check floor contact shadows, hand articulation, and full-body framing) before kicking off the full sequence.

### Step 5: Full Cycles GPU Render + Encode Whitebox MP4 + Contact Sheet
1. Render all frames into a clean per-run directory (`RENDER_SAMPLES=16` default, or `12` on free T4 for faster turnaround):
   ```bash
   FRAMES_DIR="/content/frames_v5_free_${CLIP_STEM:-run}"
   rm -rf "$FRAMES_DIR" && mkdir -p "$FRAMES_DIR"
   SMPL_NPZ="/content/motionlock_v5_free_anny.npz" \
   OUT_DIR="$FRAMES_DIR" \
   FPS="${TARGET_FPS:-30}" CAM_MODE="${CAM_MODE:-full_body_studio}" \
   RENDER_SAMPLES="${RENDER_SAMPLES:-16}" SUBSURF_LEVELS=0 CYCLES_BACKEND=CUDA \
   "$BLENDER_BIN" --background --python-exit-code 1 --python /content/motionlock/smpl_3d/blender_studio_anny.py
   ```
2. Encode muted H.264 white-model MP4:
   ```bash
   ffmpeg -y -v error -framerate "${TARGET_FPS:-30}" -i "$FRAMES_DIR/frame_%04d.png" \
     -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart -an \
     /content/motionlock_v5_free_anny.mp4
   ```
3. Build a 3×2 contact sheet for quick inspection using MotionLock's own CLI:
   ```bash
   cd /content/motionlock && python3 -m chain.cli sheet \
     /content/motionlock_v5_free_anny.mp4 \
     /content/motionlock_v5_free_sheet.png --cols 3 --rows 2
   ```

### Step 6: Persist Remaining Deliverables
- If Google Drive is mounted (`/content/drive/MyDrive`), copy `/content/motionlock_v5_free_anny.mp4` and `/content/motionlock_v5_free_sheet.png` into `/content/drive/MyDrive/motionlock/out/<clip_stem>/` (confirming `motionlock_v5_free_anny.npz` and QA diagnostics from Step 3 are already saved there).
- Report final resolution, frame count, duration, QA metrics, and exact saved paths to the user.
- Remind the user they can feed `motionlock_v5_free_anny.mp4` directly into MotionLock chaining (`chain.cli run`) or video-to-video reskinning.

---

## Optional Legacy / Research Pipelines (User-Supplied `SMPLX_NEUTRAL.npz`)

Only use these if the user explicitly asks to benchmark against GVHMR or convert an existing SMPL-X `.npz` (subject to upstream non-commercial research licenses):
- **GVHMR + ANNY v4 Research Bridge** (`docs/WHITEBOX_V4_MATH.md`):
  ```bash
  python3 /content/motionlock/smpl_3d/colab_whitebox_v4_anny.py \
    --input "$CLEAN_VIDEO" \
    --smplx-model "$SMPLX_NEUTRAL" \
    --preset idol_slim \
    --cam-mode full_body_studio \
    --output-npz /content/motionlock_v4_anny.npz \
    --output-mp4 /content/motionlock_v4_anny.mp4
  ```
- **Legacy v0.3 GVHMR + FootLock + 360° FPV Orbit** (`smpl_3d/colab_extract_gvhmr.py` + `smpl_3d/blender_smpl_fpv.py`) or **Post-Convert SMPL-X `.npz` → ANNY** (`smpl_3d/colab_convert_anny.py`). Always persist `.npz` to Drive immediately before Blender starts.
