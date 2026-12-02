<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock

**Deterministic 2D & 3D motion-reference toolkit to lock choreography, props, and 360° camera orbits in Google Flow (`Omni 1.2 Flash`) and Grok — zero paid API keys, pure MIT.**

[繁體中文說明](README.zh-TW.md) · [Prompt Templates](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![v0.3 GVHMR + FootLock](https://img.shields.io/badge/v0.3-GVHMR_+_FootLock-059669?style=flat-square)](#v03-world-grounded-gvhmr--foot-contact-lock-mac--linux--free-colab)
[![v0.2 3D SMPL](https://img.shields.io/badge/v0.2-3D_SMPL_+_Blender_360°-dc2626?style=flat-square)](#v02-real-video--3d-smpl--360-fpv-orbit)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#flow-omni-vs-grok-fast-benchmark)
[![Grok 720p](https://img.shields.io/badge/Grok_720p-Free_Tier-111827?style=flat-square)](#flow-omni-vs-grok-fast-benchmark)

<br>

<img src="assets/ep11_cover_5x2.jpg" width="760" alt="Left: Blender 3D SMPL White-Model | Center: World A Morning Bamboo Forest | Right: World B Moonlit Rain Courtyard">

*v0.2–v0.3: Static-camera martial-arts video → World-grounded 3D SMPL extraction (`GVHMR` + Foot-Contact Lock) → Blender Cycles 360° FPV orbit → multi-world reskinning on Google Flow Omni 1.2 Flash.*

</div>

---

## v0.3: World-Grounded GVHMR + Foot-Contact Lock (Mac / Linux / Free Colab)

Single-frame camera-space mocap (like NLF in v0.2) suffers from foot-sliding, flattened jumps, and wrist-angle drift on fast turns. **MotionLock v0.3** upgrades the extraction layer with a **100% pure-MIT** bridge to [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR) (SIGGRAPH Asia 2024) on free Google Colab GPU (no Windows required, no compiling `pytorch3d` from source) plus automatic ground-plane leveling and jump-preserving foot-contact locking:

<div align="center">
<img src="assets/ep12_nlf_vs_gvhmr.jpg" width="760" alt="Top: NLF vs GVHMR+FootLock White-Model | Bottom: Same Flow Omni 1.2 Flash Bamboo Output">
</div>

### Apples-to-Apples Benchmark (Same 5s Martial-Arts Clip + Same Flow Prompt & Ref)

| Metric | v0.2 NLF (Old) | v0.3 GVHMR + FootLock (New) | Improvement |
|---|---|---|---|
| Stance-foot horizontal slide (median) | `0.804 m/s` | `0.366 m/s` | **-54.5%** |
| Pelvis acceleration jitter (mean / p95) | `13.59 / 33.75 m/s²` | `4.75 / 10.31 m/s²` | **-65.0% / -69.5%** |
| Full-body 24-joint temporal jitter | `22.06 m/s²` | `14.49 m/s²` | **-34.3%** |
| True foot-lift / jump height | `0.000 m` (flattened) | `0.108 m` (preserved) | Auto-leveled `4.33°` floor tilt |
| Sword & final bow-stance alignment | Clips head mid-spin; lunge collapses | Zero clipping; sharp low bow-stance | Clean Omni 1.2 Flash transfer |

### New v0.3 Modules (`smpl_3d/`, 100% Pure-NumPy / MIT)
- `smpl_3d/colab_extract_gvhmr.py` — Runs GVHMR on Colab T4/L4 with a pure-PyTorch `pytorch3d.transforms` shim (zero C++ build) and outputs Blender-ready `smpl_motion_gvhmr.npz`.
- `smpl_3d/import_rgbmocap_gvhmr.py` — Converts GVHMR (`hmr4d_results.pt`), FlowHMR, or RGB MoCap SMPL/SMPL-X exports (`63` or `69` pose dims) straight into MotionLock's Blender Z-up contract (`--coord gvhmr`).
- `smpl_3d/foot_contact_lock.py` — Automatic IRLS ground-plane tilt leveling + stance-foot XY lock that preserves true airborne jumps.

### Setup Note (Body Models — Not Redistributed)
Per official license terms, this repo does **not** bundle `SMPL-X` or `SMPL` model files:
1. Register & download `SMPLX_NEUTRAL.npz` directly from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) (GVHMR is trained on `NEUTRAL`).
2. Upload your clip (`/content/input_clip.mp4`) and `SMPLX_NEUTRAL.npz` (`/content/SMPLX_NEUTRAL.npz`, or 25MB `smplx.part.*` chunks for Colab CLI) and run:
   ```bash
   INPUT_VIDEO=/content/input_clip.mp4 SMPLX_NEUTRAL=/content/SMPLX_NEUTRAL.npz \
     OUT_NPZ=/content/smpl_motion_gvhmr.npz python3 smpl_3d/colab_extract_gvhmr.py
   ```
3. Or apply foot-contact lock standalone to any existing MotionLock `.npz`:
   ```bash
   python3 smpl_3d/foot_contact_lock.py input.npz output_locked.npz --fps 24
   ```

---

## v0.2: Real Video → 3D SMPL → 360° FPV Orbit

Most "white-model → martial arts" clips online are actually 2D video-to-video passes washed into a gray mannequin — so your camera stays locked to the original source cuts.

**MotionLock v0.2 (`smpl_3d/`)** extracts true 3D human geometry (`SMPL`) from any ordinary static-tripod footage on a free Colab GPU, then renders an **invented 330°–360° low-angle FPV orbit** with a rigid silver-steel straight sword in Blender Cycles:

<div align="center">
<img src="assets/ep11_dual_world.gif" width="340" alt="Top: Blender 3D SMPL 360° FPV | Bottom: World A Bamboo Forest & World B Moonlit Rain Temple">
</div>

### Pipeline (3 Commands)

1. **Pre-slice cleanly** (filter black transition frames first so SMPL never collapses):
   ```bash
   ffmpeg -i source.mp4 -vf "blackdetect=d=0.05:pix_th=0.10" -an -f null -
   ffmpeg -ss 3.95 -to 9.20 -i source.mp4 -c:v libx264 -crf 18 -an input_clip.mp4
   ```
2. **Extract 3D SMPL on Colab GPU** (NeurIPS 2024 NLF TorchScript, zero dependency hell):
   ```bash
   INPUT_VIDEO=/content/input_clip.mp4 OUT_NPZ=/content/smpl_motion.npz \
     python3 smpl_3d/colab_extract_nlf_smpl.py
   ```
3. **Render 360° Low-Angle FPV White-Model in Blender 4.2 Cycles**:
   ```bash
   SMPL_NPZ=/content/smpl_motion.npz OUT_DIR=/content/frames_hd \
     blender -b --python smpl_3d/blender_smpl_fpv.py

   ffmpeg -y -framerate 24 -i /content/frames_hd/frame_%04d.png \
     -c:v libx264 -crf 17 -pix_fmt yuv420p -an smpl_360_fpv_mute.mp4
   ```

### Flow Omni vs. Grok Fast Benchmark (Same 3D White-Model + Same Hero Ref)

| Model / Cost | 360° Camera Lock | Pose & Sword Lock | Visual Texture / Bitrate | Native Audio | Best Use |
|---|---|---|---|---|---|
| **Google Flow `Omni 1.2 Flash`** (`15 cr`) | **Locks full 360° orbit** (+ pillar parallax) | **Exact start/end lunge sync** | Clean cinematic (~5–6 Mbps, slightly soft on fast motion) | Quiet (`-33` to `-40 dB`, boost in post) | **True 3D camera + multi-world reskinning** |
| **Grok Fast** (`$0 Free`) | Ignores 360° orbit (locks static frontal ref) | Improvises mid-clip choreography | **Razor-sharp 35mm film grain (~15.5 Mbps) + exact face** | Loud trailer SFX/BGM (`-21` to `-26 dB`) | High-sharpness frontal character shots |

---

## v0.1: 2D HTML5 Canvas Previs Engine (`previs.html` + `render_previs.py`)

Need fast 2-character blocking, hit-stop pauses, aerial trajectories, and side swaps with **0 GPU and 0 credits**? The original HTML5 Canvas workflow remains fully supported:

<div align="center">
<img src="assets/demo_triple.gif" width="440" alt="Top: MotionLock 2D Previs | Mid: Google Flow Omni 1.2 (18cr) | Bottom: Grok 720p (Free)">
</div>

### Side-by-Side Verification (6s Demo — Same 2D Previs + Same Keyframe)

| Beat | 3-Way Synced Frame (`MotionLock Previs` / `Google Flow 18cr` / `Grok Free`) |
|---|---|
| **1.6s — Center Clash & Hit-Stop** | ![Clash](assets/clash.jpg) |
| **3.0s — Aerial Somersault Cleave** | ![Aerial](assets/aerial.jpg) |
| **5.5s — Complete Side Swap (Swords Intact)** | ![Swap](assets/swap.jpg) |

### Quick Start (v0.1 2D Previs)

```bash
pip install playwright
python3 render_previs.py render previs.html -o out/previs_mute.mp4 --sheet out/previs_check_12.jpg

# Build a 2-way or 3-way synced comparison MP4 (handles mismatched fps & Grok mjpeg cover streams)
python3 render_previs.py compare \
  out/previs_mute.mp4 flow_output.mp4 grok_output.mp4 \
  -l "1. MotionLock Previs (Muted)" \
  -l "2. Google Flow Omni 1.2 (18cr | Audio)" \
  -l "3. Grok 720p (Free Tier)" \
  --audio-from 1 \
  -o out/triple_compare.mp4
```

See [PROMPTS.md](PROMPTS.md) for tested v0.1 & v0.2 prompts (including Dual-World Bamboo Forest + Moonlit Rain Courtyard templates).

## License

[MIT](LICENSE)
