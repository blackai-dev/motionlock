<div align="center">

<img src="assets/icon.svg" width="84" alt="MotionLock">

# MotionLock

**Deterministic 2D & 3D motion-reference toolkit to lock choreography, props, and 360° camera orbits in Google Flow (`Omni 1.2 Flash`) and Grok — zero paid API keys, pure MIT.**

[繁體中文說明](README.zh-TW.md) · [Prompt Templates](PROMPTS.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](LICENSE)
[![v0.2 3D SMPL](https://img.shields.io/badge/v0.2-3D_SMPL_+_Blender_360°-dc2626?style=flat-square)](#v02-real-video--3d-smpl--360-fpv-orbit)
[![Google Flow](https://img.shields.io/badge/Google_Flow-Omni_1.2-2563eb?style=flat-square)](#flow-omni-vs-grok-fast-benchmark)
[![Grok 720p](https://img.shields.io/badge/Grok_720p-Free_Tier-111827?style=flat-square)](#flow-omni-vs-grok-fast-benchmark)

<br>

<img src="assets/ep11_cover_5x2.jpg" width="760" alt="Left: Blender 3D SMPL White-Model | Center: World A Morning Bamboo Forest | Right: World B Moonlit Rain Courtyard">

*v0.2: One single static-camera martial-arts video → 3D SMPL extraction → Blender Cycles 360° FPV orbit → two completely different worlds (`15 credits` each on Google Flow Omni 1.2 Flash) locked to the exact same sword pose.*

</div>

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
