---
name: motionlock-colab-whitebox
description: End-to-end Google Colab Antigravity CLI (agy) skill for MotionLock v0.3. Turns any uploaded real-world action clip into a world-grounded GVHMR + FootLock 3D SMPL white-model MP4 with Blender 4.2 Cycles GPU 360-degree FPV orbit rendering and contact-sheet visual QA — zero local GPU or setup required.
---

# MotionLock Colab Whitebox (`v0.3` + Antigravity CLI)

Run inside **Google Colab's built-in Antigravity CLI (`agy`)** on a free or paid Linux GPU runtime (T4 / L4 / A100) to turn any source video into a clean, world-grounded 3D SMPL white-model MP4 ready for MotionLock v0.4 chaining or video-to-video reskinning.

## Prerequisites & License Guard

1. **GPU runtime required**: Check `nvidia-smi` first. If no GPU is attached, stop and ask the user to switch **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
2. **SMPL-X body model (never bundled)**: `SMPLX_NEUTRAL.npz` cannot be redistributed in this repo due to official license terms. Ask the user to register and download it from <https://smpl-x.is.tue.mpg.de/> and place it once in Google Drive (recommended: `/content/drive/MyDrive/motionlock/SMPLX_NEUTRAL.npz`) or upload to `/content/SMPLX_NEUTRAL.npz`.
   - Never commit `*.npz`, `*.pkl`, or `*.pt` model weights to git.
3. **Persistent storage**: Colab runtimes are ephemeral. Always prefer reading `SMPLX_NEUTRAL.npz` and writing final outputs (`*.npz`, `*_whitebox.mp4`, `*_sheet.png`) to Google Drive when mounted at `/content/drive/MyDrive/motionlock/out/`.

## Step-by-Step Procedure

### Step 1: Preflight Check (GPU, Repo, Inputs)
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
3. Locate the user's input video (`INPUT_VIDEO`) and `SMPLX_NEUTRAL.npz` (`SMPLX_NEUTRAL`):
   - Check paths explicitly named by the user first, then check `/content/drive/MyDrive/motionlock/` and `/content/`.
   - If either file is missing, stop immediately and tell the user the exact path to upload or mount in Google Drive.

### Step 2: Clean & Normalize Source Clip (Black-Frame, Trim, & 24fps Normalization)
1. Inspect input video resolution, fps, duration, and detect black/fade frames that can collapse SMPL tracking:
   ```bash
   ffprobe -v error -show_entries format=duration -show_entries stream=width,height,r_frame_rate -of default=nw=1 "$INPUT_VIDEO"
   ffmpeg -i "$INPUT_VIDEO" -vf "blackdetect=d=0.05:pix_th=0.10" -an -f null - 2>&1 | grep blackdetect || true
   ```
2. Always normalize the source clip to a clean 24fps H.264 MP4 before GVHMR extraction so extraction, foot-contact velocity timing (`FPS=24`), and 24fps white-model encoding stay in sync (preventing slow-motion drift on 30fps/60fps inputs). Include the clip stem and trim bounds in the filename so distinct runs/trims never collide:
   - **With trim** (when black frames exist at the start/end, or when the user specifies a window — recommended 3–8s for Act 1 anchor choreography):
     ```bash
     CLIP_STEM="$(basename "$INPUT_VIDEO" | sed 's/\.[^.]*$//')"
     CLEAN_VIDEO="/content/${CLIP_STEM}_clean_${START_SEC//./p}_${END_SEC//./p}_24fps.mp4"
     ffmpeg -y -v error -ss "$START_SEC" -to "$END_SEC" -i "$INPUT_VIDEO" \
       -vf "fps=24" -c:v libx264 -crf 18 -pix_fmt yuv420p -an "$CLEAN_VIDEO"
     ```
   - **Without trim**:
     ```bash
     CLIP_STEM="$(basename "$INPUT_VIDEO" | sed 's/\.[^.]*$//')"
     CLEAN_VIDEO="/content/${CLIP_STEM}_clean_full_24fps.mp4"
     ffmpeg -y -v error -i "$INPUT_VIDEO" \
       -vf "fps=24" -c:v libx264 -crf 18 -pix_fmt yuv420p -an "$CLEAN_VIDEO"
     ```

### Step 3: World-Grounded GVHMR Extraction + Foot-Contact Lock (Persist `.npz` Immediately!)
Run MotionLock's MIT GVHMR wrapper (uses a pure-PyTorch `pytorch3d.transforms` shim — zero C++ compilation):

```bash
STATIC_CAM="${STATIC_CAM:-1}" # default 1 (recommended on Colab T4); 0 attempts SimpleVO with automatic fallback
FALLBACK_STATIC_CAM="${FALLBACK_STATIC_CAM:-1}" # set 0 to fail hard if pycolmap/SimpleVO is unavailable
INPUT_VIDEO="$CLEAN_VIDEO" \
SMPLX_NEUTRAL="$SMPLX_NEUTRAL" \
OUT_NPZ="/content/smpl_motion_gvhmr.npz" \
STATIC_CAM="$STATIC_CAM" \
FALLBACK_STATIC_CAM="$FALLBACK_STATIC_CAM" \
FPS=24 \
python3 /content/motionlock/smpl_3d/colab_extract_gvhmr.py
```

- **Caveat for `STATIC_CAM=0`**: Current Colab runtimes either omit `pycolmap` or ship a newer `pycolmap` API that differs from GVHMR's 2024 `SimpleVO` (`pycolmap.Camera` `TypeError`). By default (`FALLBACK_STATIC_CAM=1`), `colab_extract_gvhmr.py` logs a warning and falls back cleanly to `STATIC_CAM=1` instead of crashing.
- **Persist `.npz` to Google Drive immediately before Blender starts** (so a free-tier T4 timeout or disconnect during Blender never wastes completed GVHMR + FootLock work):
  ```bash
  DRIVE_OUT="/content/drive/MyDrive/motionlock/out/${CLIP_STEM:-run}"
  if [ -d /content/drive/MyDrive ]; then
    mkdir -p "$DRIVE_OUT"
    cp -f /content/smpl_motion_gvhmr.npz "$DRIVE_OUT/smpl_motion_gvhmr.npz"
    echo "[Saved immediately] $DRIVE_OUT/smpl_motion_gvhmr.npz"
  fi
  ```
- Verify `/content/smpl_motion_gvhmr.npz` exists and inspect its frame count before rendering.
- **Optional Step 3b — Upgrade White-Model Mesh to 2026 NAVER ANNY (Apache 2.0 + Semantic Body Sliders)**:
  Replace the 2019 SMPL-X mesh (`10,475` verts, non-commercial) with a cleaner, denser **2026 NAVER ANNY v0.6** mesh (`13,718` verts / `27,420` triangles, Apache 2.0, nipple-free default, smoother shoulder/torso deformation) while keeping GVHMR's exact floor contact and `.npz` schema:
  ```bash
  # Keep exact fitted actor proportions (~9mm PVE):
  python3 /content/motionlock/smpl_3d/colab_convert_anny.py \
    --input /content/smpl_motion_gvhmr.npz \
    --output /content/smpl_motion_anny.npz \
    --preset fitted

  # Or retarget the exact same choreography onto a different semantic body shape:
  # Presets: fitted | idol_slim | athletic_female | athletic_male | stylized_teen
  # Custom sliders (0.0–1.0): --gender --age --height --weight --muscle --proportions
  python3 /content/motionlock/smpl_3d/colab_convert_anny.py \
    --input /content/smpl_motion_gvhmr.npz \
    --output /content/smpl_motion_anny.npz \
    --preset idol_slim
  ```
  Then pass `/content/smpl_motion_anny.npz` straight into Step 4 Blender rendering (100% drop-in compatible).
- **Recommended Commercial-Free One-Shot Pipeline (`smpl_3d/colab_whitebox_v5_free.py` — Zero SMPL-X, Zero GVHMR)**:
  When the user does not have `SMPLX_NEUTRAL.npz` or needs **100% MIT / Apache-2.0 commercial freedom** (code + weights + mesh), skip `colab_extract_gvhmr.py` entirely and run the direct native ANNY 104-bone pipeline (`RTMPose-WholeBody` 133-kpt + `MediaPipe Pose Landmarker Heavy` 3D + closed-form metric PnP + native `ANNY` `topology="anny"`):
  ```bash
  python3 /content/motionlock/smpl_3d/colab_whitebox_v5_free.py \
    --input "$CLEAN_VIDEO" \
    --preset idol_slim \
    --cam-mode full_body_studio \
    --output-npz /content/motionlock_v5_free_anny.npz \
    --output-mp4 /content/motionlock_v5_free_anny.mp4
  ```
- **Optional Step 3c — Research GVHMR-Bridge v4 Whole-Body + 42-Keypoint Two-Hand Studio Pipeline**:
  When the source clip has half-body-to-full-body shot cuts, walk-ins with cropped feet, or intricate two-hand choreography (clapping, chest-rubbing, wrist flips), run the unified v4 gravity-world optimizer + studio renderer (`docs/WHITEBOX_V4_MATH.md`) to produce a 100% Apache-2.0 native ANNY `.npz` and studio MP4 in one shot:
  ```bash
  python3 /content/motionlock/smpl_3d/colab_whitebox_v4_anny.py \
    --input "$CLEAN_VIDEO" \
    --smplx-model "$SMPLX_NEUTRAL" \
    --preset idol_slim \
    --cam-mode full_body_studio \
    --output-npz /content/motionlock_v4_anny.npz \
    --output-mp4 /content/motionlock_v4_anny.mp4
  ```
  (Use `--cam-mode match_source_anim` to follow the source camera's animated framing 1:1 instead of the locked full-body studio tripod, or `--preset fitted | athletic_female | athletic_male | stylized_teen`.)
- **`.npz`-only fast exit**: If the user only needs the extracted 3D motion (to download and render locally on a faster desktop GPU), stop here and report `$DRIVE_OUT/smpl_motion_gvhmr.npz` if the Drive copy succeeded, or `/content/smpl_motion_gvhmr.npz` when Drive is not mounted.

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
2. **Spot-check 3 keyframes first** (saves GPU minutes and confirms OptiX/CUDA GPU + GPU denoiser timing before full render):
   ```bash
   rm -rf /content/frames_qa && mkdir -p /content/frames_qa
   SMPL_NPZ="/content/smpl_motion_gvhmr.npz" \
   OUT_DIR="/content/frames_qa" \
   FAST_T4=1 RES_W=1280 RES_H=720 RENDER_SAMPLES=12 \
   ONLY_FRAMES="1,60,115" \
   "$BLENDER_BIN" --background --python-exit-code 1 --python /content/motionlock/smpl_3d/blender_smpl_fpv.py
   ```
   (Adjust `ONLY_FRAMES` so indices stay within `1..N_FRAMES`, e.g., start / middle / end. Check the `[MotionLock 3D]` startup line to confirm `device=GPU` and `denoiser=OPTIX` or `OPENIMAGEDENOISE(GPU)` plus per-frame seconds.)
3. Visually inspect the rendered QA PNGs (check ground alignment, sword clearance, and full-body framing) before kicking off the full sequence.

### Step 5: Full Cycles GPU Render + Encode Whitebox MP4 + Contact Sheet
1. Render all frames into a clean per-run directory (avoiding leftover trailing PNGs from longer prior renders). On free Colab T4, keep `FAST_T4=1` (OptiX/GPU denoiser, adaptive sampling `0.04`, 3 bounces, no per-frame subsurf) and `RENDER_SAMPLES=12` (or drop to `RES_W=960 RES_H=540 RENDER_SAMPLES=8` for extra-fast previews; use `FAST_T4=0 RENDER_SAMPLES=24` on L4/A100 if maximum polish is desired):
   ```bash
   FRAMES_DIR="/content/frames_hd_${CLIP_STEM:-run}"
   rm -rf "$FRAMES_DIR" && mkdir -p "$FRAMES_DIR"
   SMPL_NPZ="/content/smpl_motion_gvhmr.npz" \
   OUT_DIR="$FRAMES_DIR" \
   FAST_T4=1 RES_W=1280 RES_H=720 RENDER_SAMPLES=12 \
   "$BLENDER_BIN" --background --python-exit-code 1 --python /content/motionlock/smpl_3d/blender_smpl_fpv.py
   ```
2. Encode muted 24fps H.264 white-model MP4 (matching MotionLock v0.3/v0.4 anchor expectations):
   ```bash
   ffmpeg -y -v error -framerate 24 -i "$FRAMES_DIR/frame_%04d.png" \
     -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart -an \
     /content/motionlock_whitebox_360.mp4
   ```
3. Build a 3×2 contact sheet for quick inspection using MotionLock's own CLI:
   ```bash
   cd /content/motionlock && python3 -m chain.cli sheet \
     /content/motionlock_whitebox_360.mp4 \
     /content/motionlock_whitebox_sheet.png --cols 3 --rows 2
   ```

### Step 6: Persist Remaining Deliverables
- If Google Drive is mounted (`/content/drive/MyDrive`), copy `/content/motionlock_whitebox_360.mp4` and `/content/motionlock_whitebox_sheet.png` into `/content/drive/MyDrive/motionlock/out/<clip_stem>/` (confirming `smpl_motion_gvhmr.npz` from Step 3 is already saved there).
- Report final resolution, frame count, duration, and exact saved paths to the user.
- Remind the user they can feed `motionlock_whitebox_360.mp4` directly into MotionLock v0.4 (`chain.cli run`) on macOS/Linux as the Act 1 physical anchor.
